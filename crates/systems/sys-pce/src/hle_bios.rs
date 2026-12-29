// SPDX-License-Identifier: MIT
//! Clean-room HLE PC Engine CD-ROM² / Super CD-ROM² System Card boot stub (`$E000..=$FFFF`):
//! - Zero proprietary BIOS bytes (100% clean-room Rust & minimal HuC6280 IRQ/vector trampolines)
//! - Parses documented PCE CD-ROM² IPL header (`PC Engine CD-ROM SYSTEM` at data track LBA 1/0),
//!   loads boot sectors into CD RAM (`MPR2..MPR6`), initializes VDC/VCE/BIOS work RAM (`$2200..`),
//!   and transfers control to `IPLJMP`
//! - Implements documented System Card jump vectors (`$E000..=$E0FF`): `CD_*`, `AD_*`, `BM_*`,
//!   `EX_*`, `MA_*`, `PSG_BIOS`, `GRP_BIOS` so open MIT CD-ROM² homebrew discs
//!   (`pce_mouse.cue`, `Seektest2.cue`) boot and execute cleanly without proprietary BIOS.

use wasmulator_cdrom_drive::{bcd_to_u8, u8_to_bcd, CdImage, Msf, TrackMode, USER_DATA_SIZE};
use wasmulator_cpu_huc6280::{flags, BusHuC6280, CpuHuC6280};

use crate::bus::PceBus;
use crate::cdrom::CddaState;
use crate::profile::{create_formatted_bram, PCE_BRAM_SIZE_BYTES};
use crate::vdc::{cr_bits, dcr_bits};

/// Size of clean-room HLE System Card bank 0 ROM (`8 KiB`, mapped at `$E000..=$FFFF`).
pub const HLE_BIOS_ROM_BYTES: usize = 8192;

/// Entry point address of clean-room HLE boot trap (`RESET` vector target).
pub const HLE_RESET_ADDR: u16 = 0xE100;
/// Non-trapped idle loop address parked when no CD-ROM² disc is inserted (`BRA $E102`).
pub const HLE_IDLE_ADDR: u16 = 0xE102;
/// Entry point of clean-room HLE IRQ2 handler.
pub const HLE_IRQ2_ADDR: u16 = 0xE110;
/// Entry point of clean-room HLE IRQ1 (VDC VSync/HSync) handler.
pub const HLE_IRQ1_ADDR: u16 = 0xE120;
/// Entry point of clean-room HLE TIQ (Timer) handler.
pub const HLE_TIQ_ADDR: u16 = 0xE1A0;
/// Entry point of clean-room HLE NMI handler.
pub const HLE_NMI_ADDR: u16 = 0xE1C0;
/// Return trampoline for `EX_VSYNC` wait loop.
pub const HLE_VSYNC_WAIT_ADDR: u16 = 0xE1E0;

/// Documented System Card BIOS work RAM addresses (in `MPR1 = $F8`, logical `$2000..=$22FF`).
pub mod bios_ram {
    /// Zero-page BIOS IRQ dispatch control flags (`$20F5` = `irq_m`).
    pub const ZP_IRQ_M: u16 = 0x20F5;
    /// Zero-page VDC status shadow (`$20F6` = `vdc_sr`).
    pub const ZP_VDC_SR: u16 = 0x20F6;
    /// Zero-page VDC register shadow (`$20F7` = `vdc_reg`).
    pub const ZP_VDC_AR: u16 = 0x20F7;
    /// Zero-page parameter registers `_ax`, `_bx`, `_cx`, `_dx` (`$20F8..=$20FF`).
    pub const ZP_AL: u16 = 0x20F8;
    pub const ZP_AH: u16 = 0x20F9;
    pub const ZP_BL: u16 = 0x20FA;
    pub const ZP_BH: u16 = 0x20FB;
    pub const ZP_CL: u16 = 0x20FC;
    pub const ZP_CH: u16 = 0x20FD;
    pub const ZP_DL: u16 = 0x20FE;
    pub const ZP_DH: u16 = 0x20FF;

    /// User interrupt hook vectors (`$2200..=$220B`).
    pub const VEC_IRQ2: u16 = 0x2200;
    pub const VEC_IRQ1: u16 = 0x2202;
    pub const VEC_TIQ: u16 = 0x2204;
    pub const VEC_NMI: u16 = 0x2206;
    pub const VEC_VSYNC: u16 = 0x2208;
    pub const VEC_HSYNC: u16 = 0x220A;

    /// Background scroll shadows (`$220C..=$2213`).
    pub const BGX1_LO: u16 = 0x220C;
    pub const BGY1_LO: u16 = 0x2210;

    /// Joypad scan enable mask (`$2227`) & 5-player buffers (`$2228..=$2236`).
    pub const JOYENA: u16 = 0x2227;
    pub const JOYNOW: u16 = 0x2228;
    pub const JOYOLD: u16 = 0x222D;
    pub const JOYTRG: u16 = 0x2232;

    /// BIOS VSync frame counter (`$2241`, incremented every VBlank).
    pub const IRQ_CNT: u16 = 0x2241;

    /// VDC Control Register (`R05`) low/high shadows (`$2249`, `$22F0`).
    pub const VDC_CRL: u16 = 0x2249;
    pub const VDC_CRH: u16 = 0x22F0;
}

/// Builds the 8 KiB clean-room HLE System Card bank 0 ROM (`$E000..=$FFFF`).
///
/// Contains ONLY our clean-room jump table stubs (`$E000..=$E0FF`), minimal HuC6280
/// IRQ1/IRQ2/TIQ/NMI vector dispatchers (`$E110..=$E1D0`), and hardware vectors (`$FFF6..=$FFFF`).
pub fn build_hle_bios_rom() -> [u8; HLE_BIOS_ROM_BYTES] {
    let mut rom = [0xEAu8; HLE_BIOS_ROM_BYTES]; // NOP fill

    // 1. `$E000..=$E0FF`: 3-byte aligned jump vectors (`RTS` fallback after HLE intercept).
    for i in 0..85usize {
        let off = i * 3;
        rom[off] = 0x60; // RTS
        rom[off + 1] = 0xEA; // NOP
        rom[off + 2] = 0xEA; // NOP
    }

    // Helper to emit bytes at logical address `$E000..=$FFFF`.
    let mut emit = |addr: u16, code: &[u8]| {
        let off = (addr - 0xE000) as usize;
        rom[off..off + code.len()].copy_from_slice(code);
    };

    // 2. `$E100` RESET stub (intercepted once by HLE trap) & `$E102` non-trapped no-disc idle loop.
    emit(HLE_RESET_ADDR, &[0x80, 0xFE]); // BRA $E100
    emit(HLE_IDLE_ADDR, &[0x80, 0xFE]); // BRA $E102

    // 3. `$E110` IRQ2 stub: if ($F5 & $01) != 0 -> JMP ($2200), else RTI.
    emit(
        HLE_IRQ2_ADDR,
        &[
            0x48, // PHA
            0xA5, 0xF5, // LDA $F5 (irq_m)
            0x29, 0x01, // AND #$01
            0xF0, 0x04, // BEQ +4
            0x68, // PLA
            0x6C, 0x00, 0x22, // JMP ($2200)
            0x68, // PLA
            0x40, // RTI
        ],
    );

    // 4. `$E120` IRQ1 (VDC) dispatcher matching documented PC Engine System Card ABI:
    //    - If ($F5 & $02) != 0 -> JMP ($2202) (full user IRQ1 override)
    //    - Otherwise: save A/X/Y, read VDC status `$0000` -> `$F6` (vdc_sr),
    //      if bit 5 (VBlank): INC $2241 (irq_cnt), update scroll BXR/BYR from $220C/$2210,
    //      scan joypads (`JSR $E063`), and if ($F5 & $10) != 0 (or $2209 != 0) call user VSync ($2208);
    //      if bit 2 (RCR) and ($F5 & $20) != 0 -> call user HSync ($220A);
    //      restore VDC AR ($F7), Y/X/A, RTI.
    emit(
        HLE_IRQ1_ADDR,
        &[
            0x48, // 0: PHA
            0xA5, 0xF5, // 1: LDA $F5 (irq_m)
            0x29, 0x02, // 3: AND #$02
            0xF0, 0x04, // 5: BEQ +4 (-> 11)
            0x68, // 7: PLA
            0x6C, 0x02, 0x22, // 8: JMP ($2202)
            // Standard BIOS IRQ1 handler (A already on stack).
            0xDA, // 11: PHX
            0x5A, // 12: PHY
            0xAD, 0x00, 0x00, // 13: LDA $0000 (read & ack VDC status)
            0x85, 0xF6, // 16: STA $F6 (vdc_sr)
            // Check RCR (bit 2 = $04).
            0x29, 0x04, // 18: AND #$04
            0xF0, 0x09, // 20: BEQ +9 (-> 31 = skip_hsync)
            0xA5, 0xF5, // 22: LDA $F5
            0x29, 0x20, // 24: AND #$20 (user HSync hook enabled)
            0xF0, 0x03, // 26: BEQ +3 (-> 31 = skip_hsync)
            0x20, 0x90, 0xE1, // 28: JSR $E190 -> JMP ($220A)
            // 31 = skip_hsync: Check VBlank (bit 5 = $20) in $F6.
            0xA5, 0xF6, // 31: LDA $F6
            0x29, 0x20, // 33: AND #$20
            0xF0, 0x30, // 35: BEQ +48 (-> 85 = done_irq1)
            0xEE, 0x41, 0x22, // 37: INC $2241 (irq_cnt!)
            // Update VDC BXR ($07) & BYR ($08) from $220C/$2210 shadows.
            0x03, 0x07, // 40: ST0 #7
            0xAD, 0x0C, 0x22, // 42: LDA $220C
            0x8D, 0x02, 0x00, // 45: STA $0002
            0xAD, 0x0D, 0x22, // 48: LDA $220D
            0x8D, 0x03, 0x00, // 51: STA $0003
            0x03, 0x08, // 54: ST0 #8
            0xAD, 0x10, 0x22, // 56: LDA $2210
            0x8D, 0x02, 0x00, // 59: STA $0002
            0xAD, 0x11, 0x22, // 62: LDA $2211
            0x8D, 0x03, 0x00, // 65: STA $0003
            // Scan joypads via EX_JOYSNS ($E063).
            0x20, 0x63, 0xE0, // 68: JSR $E063
            // Call user VSync hook ($2208) if ($F5 & $10) != 0 and $2209 != 0.
            0xA5, 0xF5, // 71: LDA $F5
            0x29, 0x10, // 73: AND #$10
            0xF0, 0x08, // 75: BEQ +8 (-> 85 = done_irq1)
            0xAD, 0x09, 0x22, // 77: LDA $2209
            0xF0, 0x03, // 80: BEQ +3 (-> 85 = done_irq1)
            0x20, 0x94, 0xE1, // 82: JSR $E194 -> JMP ($2208)
            // 85 = done_irq1: Restore VDC AR ($F7), Y, X, A and RTI.
            0xA5, 0xF7, // 85: LDA $F7
            0x8D, 0x00, 0x00, // 87: STA $0000
            0x7A, // 90: PLY
            0xFA, // 91: PLX
            0x68, // 92: PLA
            0x40, // 93: RTI (ends at 0xE120 + 94 = 0xE17E)
        ],
    );

    // Indirect hook trampolines safely past `HLE_IRQ1_ADDR + 94` at `$E190` (HSync) and `$E194` (VSync).
    emit(0xE190, &[0x6C, 0x0A, 0x22]); // JMP ($220A)
    emit(0xE194, &[0x6C, 0x08, 0x22]); // JMP ($2208)

    // 5. `$E180` TIQ (Timer IRQ) dispatcher:
    emit(
        HLE_TIQ_ADDR,
        &[
            0x48, // PHA
            0x8D, 0x03, 0x14, // STA $1403 (ack TIQ)
            0xA5, 0xF5, // LDA $F5
            0x29, 0x04, // AND #$04
            0xF0, 0x04, // BEQ +4
            0x68, // PLA
            0x6C, 0x04, 0x22, // JMP ($2204)
            0x68, // PLA
            0x40, // RTI
        ],
    );

    // 6. `$E1A0` NMI dispatcher:
    emit(
        HLE_NMI_ADDR,
        &[
            0x48, // PHA
            0xA5, 0xF5, // LDA $F5
            0x29, 0x08, // AND #$08
            0xF0, 0x04, // BEQ +4
            0x68, // PLA
            0x6C, 0x06, 0x22, // JMP ($2206)
            0x68, // PLA
            0x40, // RTI
        ],
    );

    // 7. `$E1C0` EX_VSYNC spin-wait helper:
    //    CLI; LDA $2241; CMP $2241; BEQ -5; RTS
    emit(
        HLE_VSYNC_WAIT_ADDR,
        &[
            0x58, // CLI
            0xAD, 0x41, 0x22, // LDA $2241
            0xCD, 0x41, 0x22, // CMP $2241
            0xF0, 0xFB, // BEQ -5 (back to CMP $2241)
            0x60, // RTS
        ],
    );

    // 8. Hardware interrupt & reset vectors (`$FFF6..=$FFFF`).
    emit(0xFFF6, &HLE_IRQ2_ADDR.to_le_bytes());
    emit(0xFFF8, &HLE_IRQ1_ADDR.to_le_bytes());
    emit(0xFFFA, &HLE_TIQ_ADDR.to_le_bytes());
    emit(0xFFFC, &HLE_NMI_ADDR.to_le_bytes());
    emit(0xFFFE, &HLE_RESET_ADDR.to_le_bytes());

    rom
}

/// Returns `true` if `pc` is a clean-room HLE System Card trap entry (`$E000..=$E0FC` or `HLE_RESET_ADDR`).
#[inline]
pub fn is_hle_trap_pc(cpu: &CpuHuC6280, bus: &PceBus) -> bool {
    if !bus.hle_bios_active() || cpu.mpr[7] != 0x00 {
        return false;
    }
    let pc = cpu.pc;
    pc == HLE_RESET_ADDR || ((0xE000..=0xE0FC).contains(&pc) && (pc - 0xE000).is_multiple_of(3))
}

/// Executes a clean-room HLE System Card trap (`RESET` IPL boot or `$E000..=$E0FF` BIOS vector).
/// Returns elapsed CPU cycles.
pub fn handle_hle_trap(cpu: &mut CpuHuC6280, bus: &mut PceBus) -> u32 {
    if cpu.pc == HLE_RESET_ADDR {
        boot_cd_ipl(cpu, bus);
        return 24;
    }

    let vector = cpu.pc;
    let mut should_rts = true;

    match vector {
        // $E000 CD_BOOT
        0xE000 => {
            boot_cd_ipl(cpu, bus);
            should_rts = false;
        }
        // $E003 CD_RESET
        0xE003 => {
            bus.cdrom.reset_scsi();
            bus.cdrom.cdda_state = CddaState::Stopped;
            cpu.a = 0x00;
            cpu.set_flag(flags::Z, true);
            cpu.set_flag(flags::C, false);
        }
        // $E006 CD_BASE
        0xE006 => {
            cpu.a = 0x00;
        }
        // $E009 CD_READ
        0xE009 => {
            hle_cd_read(cpu, bus);
        }
        // $E00C CD_SEEK
        0xE00C => {
            let lba = read_zp_lba(bus);
            bus.cdrom.cdda_lba = lba;
            cpu.a = 0x00;
            cpu.set_flag(flags::Z, true);
            cpu.set_flag(flags::C, false);
        }
        // $E00F CD_EXEC
        0xE00F => {
            hle_cd_read(cpu, bus);
            let target = read_wram_u16(bus, bios_ram::ZP_BL);
            cpu.pc = target;
            should_rts = false;
        }
        // $E012 CD_PLAY
        0xE012 => {
            hle_cd_play(cpu, bus);
        }
        // $E015 CD_SEARCH
        0xE015 => {
            hle_cd_play(cpu, bus);
            bus.cdrom.cdda_state = CddaState::Paused;
        }
        // $E018 CD_PAUSE
        0xE018 => {
            if bus.cdrom.cdda_state == CddaState::Playing {
                bus.cdrom.cdda_state = CddaState::Paused;
            }
            cpu.a = 0x00;
        }
        // $E01B CD_STAT
        0xE01B => {
            // A == 0: check drive busy/ready; A != 0: check disc presence.
            let status = if !bus.cdrom.has_disc() {
                0x02
            } else if cpu.a == 0 {
                0x00
            } else {
                match bus.cdrom.cdda_state {
                    CddaState::Playing => 0x01,
                    CddaState::Paused => 0x02,
                    CddaState::Stopped => 0x00,
                }
            };
            cpu.a = status;
            cpu.set_flag(flags::Z, status == 0);
        }
        // $E01E CD_SUBQ
        0xE01E => {
            let dst = read_wram_u16(bus, bios_ram::ZP_BL);
            let q = bus.cdrom.build_subchannel_q();
            for (i, &b) in q.iter().enumerate() {
                write_logical(cpu, bus, dst.wrapping_add(i as u16), b);
            }
            cpu.a = 0x00;
        }
        // $E021 CD_DINFO
        0xE021 => {
            hle_cd_dinfo(cpu, bus);
        }
        // $E024 CD_CONTNTS
        0xE024 => {
            cpu.a = 0x00;
        }
        // $E027 CD_SUBRD
        0xE027 => {
            cpu.a = 0x00;
            cpu.set_flag(flags::C, true);
        }
        // $E02A CD_PCMRD
        0xE02A => {
            let s = bus.cdrom.cdda_last_l.unsigned_abs();
            cpu.a = (s >> 8) as u8;
            cpu.x = (s & 0xFF) as u8;
        }
        // $E02D CD_FADE
        0xE02D => {
            let mode = cpu.a & 0x0F;
            bus.cdrom.write_io(0x0F, mode);
            cpu.a = 0x00;
        }
        // $E030 AD_RESET
        0xE030 => {
            bus.cdrom.adpcm.soft_reset_decoder();
            cpu.a = 0x00;
        }
        // $E033 AD_TRANS
        0xE033 => {
            hle_ad_trans(cpu, bus);
        }
        // $E036 AD_READ
        0xE036 => {
            hle_ad_read_write(cpu, bus, true);
        }
        // $E039 AD_WRITE
        0xE039 => {
            hle_ad_read_write(cpu, bus, false);
        }
        // $E03C AD_PLAY
        0xE03C => {
            let addr = read_wram_u16(bus, bios_ram::ZP_BL);
            let len = read_wram_u16(bus, bios_ram::ZP_AL);
            let rate = read_wram_u8(bus, bios_ram::ZP_DH) & 0x0F;
            let mode = read_wram_u8(bus, bios_ram::ZP_DL);
            bus.cdrom.adpcm.read_addr = addr;
            bus.cdrom.adpcm.length = u32::from(len);
            bus.cdrom.adpcm.freq_div = rate;
            let ctrl = 0x20 | if (mode & 0x80) == 0 { 0x40 } else { 0x00 };
            bus.cdrom.adpcm.write_reg(0x0D, ctrl);
            cpu.a = 0x00;
        }
        // $E03F AD_CPLAY
        0xE03F => {
            hle_ad_trans(cpu, bus);
            let rate = read_wram_u8(bus, bios_ram::ZP_DH) & 0x0F;
            bus.cdrom.adpcm.freq_div = rate;
            bus.cdrom.adpcm.write_reg(0x0D, 0x60);
            cpu.a = 0x00;
        }
        // $E042 AD_STOP
        0xE042 => {
            bus.cdrom.adpcm.playing = false;
            bus.cdrom.adpcm.control &= !0x20;
            cpu.a = 0x00;
        }
        // $E045 AD_STAT
        0xE045 => {
            cpu.a = if bus.cdrom.adpcm.playing { 0x01 } else { 0x00 };
            cpu.set_flag(flags::Z, cpu.a == 0);
        }
        // $E048 BM_FORMAT
        0xE048 => {
            bus.cdrom.bram = create_formatted_bram();
            bus.cdrom.bram_dirty = true;
            cpu.a = 0x00;
        }
        // $E04B BM_FREE
        0xE04B => {
            let free = compute_bram_free(&bus.cdrom.bram);
            write_wram_u16(bus, bios_ram::ZP_CL, free);
            cpu.a = 0x00;
        }
        // $E04E BM_READ / $E051 BM_WRITE / $E054 BM_DELETE / $E057 BM_FILES
        0xE04E | 0xE051 | 0xE054 | 0xE057 => {
            cpu.a = 0x00;
        }
        // $E05A EX_GETVER (returns X = major, Y = minor: Super System Card v3.0)
        0xE05A => {
            cpu.x = if bus.mode.has_super_cd_ram() { 3 } else { 2 };
            cpu.y = 0;
            cpu.a = 0;
        }
        // $E05D EX_SETVEC (A = vector idx 0..5, X = lo, Y = hi)
        0xE05D => {
            let idx = cpu.a;
            if idx < 6 {
                let addr = bios_ram::VEC_IRQ2 + u16::from(idx) * 2;
                write_wram_u8(bus, addr, cpu.x);
                write_wram_u8(bus, addr + 1, cpu.y);
            }
        }
        // $E060 EX_GETFNT
        0xE060 => {
            cpu.a = 0x00;
        }
        // $E063 EX_JOYSNS
        0xE063 => {
            for port in 0..5usize {
                let prev = read_wram_u8(bus, bios_ram::JOYNOW + port as u16);
                let cur = bus.joypad.bios_joy_byte(port);
                let trg = cur & !prev;
                write_wram_u8(bus, bios_ram::JOYOLD + port as u16, prev);
                write_wram_u8(bus, bios_ram::JOYNOW + port as u16, cur);
                write_wram_u8(bus, bios_ram::JOYTRG + port as u16, trg);
            }
        }
        // $E066 EX_JOYREP
        0xE066 => {}
        // $E069 EX_SCRSIZ (A = MWR screen size bits)
        0xE069 => {
            let cur = bus.vdc1.regs[0x09];
            bus.vdc1.regs[0x09] = (cur & !0x0070) | (u16::from(cpu.a & 0x07) << 4);
        }
        // $E06C EX_DOTMOD
        0xE06C => {
            bus.vce.cr = (bus.vce.cr & !0x03) | (cpu.a & 0x03);
        }
        // $E06F EX_SCRMOD
        0xE06F => {
            bus.vce.cr = (bus.vce.cr & !0x07) | (cpu.a & 0x07);
        }
        // $E072 EX_IMODE (A = increment code 0..3 -> CR bits 11..12)
        0xE072 => {
            let crh = (read_wram_u8(bus, bios_ram::VDC_CRH) & !0x18) | ((cpu.a & 0x03) << 3);
            write_wram_u8(bus, bios_ram::VDC_CRH, crh);
            bus.vdc1.regs[0x05] = (bus.vdc1.regs[0x05] & 0x00FF) | (u16::from(crh) << 8);
        }
        // $E075 EX_VMOD
        0xE075 => {
            bus.vce.cr = cpu.a;
        }
        // $E078 EX_HMOD
        0xE078 => {}
        // $E07B EX_VSYNC (wait for VSync counter increment)
        0xE07B => {
            cpu.pc = HLE_VSYNC_WAIT_ADDR;
            should_rts = false;
        }
        // $E07E EX_RCRON
        0xE07E => set_vdc_cr_bits(bus, cr_bits::IRQ_RR, true),
        // $E081 EX_RCROFF
        0xE081 => set_vdc_cr_bits(bus, cr_bits::IRQ_RR, false),
        // $E084 EX_IRQON (VBlank IRQ enable)
        0xE084 => set_vdc_cr_bits(bus, cr_bits::IRQ_VD, true),
        // $E087 EX_IRQOFF (VBlank IRQ disable)
        0xE087 => set_vdc_cr_bits(bus, cr_bits::IRQ_VD, false),
        // $E08A EX_BGON
        0xE08A => set_vdc_cr_bits(bus, cr_bits::BG_ENABLE, true),
        // $E08D EX_BGOFF
        0xE08D => set_vdc_cr_bits(bus, cr_bits::BG_ENABLE, false),
        // $E090 EX_SPRON
        0xE090 => set_vdc_cr_bits(bus, cr_bits::SPR_ENABLE, true),
        // $E093 EX_SPROFF
        0xE093 => set_vdc_cr_bits(bus, cr_bits::SPR_ENABLE, false),
        // $E096 EX_DSPON
        0xE096 => set_vdc_cr_bits(bus, cr_bits::BG_ENABLE | cr_bits::SPR_ENABLE, true),
        // $E099 EX_DSPOFF
        0xE099 => set_vdc_cr_bits(bus, cr_bits::BG_ENABLE | cr_bits::SPR_ENABLE, false),
        // $E09C EX_DMAMOD
        0xE09C => {
            bus.vdc1.regs[0x0F] = u16::from(cpu.a);
        }
        // $E09F EX_SPRDMA
        0xE09F => {
            bus.vdc1.satb_dma_pending = true;
            bus.vdc1.regs[0x0F] |= dcr_bits::AUTO_SATB_DMA;
        }
        // $E0A2 EX_SATCLR
        0xE0A2 => {
            bus.vdc1.satb.fill(0);
        }
        // $E0A5 EX_SPRPUT
        0xE0A5 => {}
        // $E0A8 EX_SETRCR
        0xE0A8 => {
            bus.vdc1.regs[0x06] = u16::from_le_bytes([cpu.x, cpu.a]) & 0x03FF;
        }
        // $E0AB EX_SETWRT
        0xE0AB => {
            bus.vdc1.regs[0x00] = u16::from_le_bytes([cpu.x, cpu.a]);
            bus.vdc1.ar = 0x02;
        }
        // $E0AE EX_SETRD
        0xE0AE => {
            let addr = u16::from_le_bytes([cpu.x, cpu.a]);
            bus.vdc1.regs[0x01] = addr;
            bus.vdc1.ar = 0x02;
            bus.vdc1.read_latch = bus.vdc1.vram[(addr & 0x7FFF) as usize];
            bus.vdc1.regs[0x01] = addr.wrapping_add(bus.vdc1.vram_increment());
        }
        // $E0B1 EX_SATADR
        0xE0B1 => {
            bus.vdc1.regs[0x13] = u16::from_le_bytes([cpu.x, cpu.a]);
            bus.vdc1.satb_dma_pending = true;
        }
        // $E0B4 EX_IRQSET
        0xE0B4 => {
            write_wram_u8(bus, bios_ram::ZP_IRQ_M, cpu.a);
        }
        // $E0B7 EX_MEMOPEN (Super CD-ROM² RAM check: returns C=0, A=0 if Super CD RAM available)
        0xE0B7 => {
            if bus.mode.has_super_cd_ram() {
                cpu.a = 0x00;
                cpu.set_flag(flags::C, false);
            } else {
                cpu.a = 0x01;
                cpu.set_flag(flags::C, true);
            }
        }
        // $E0BD EX_BINBCD (A binary -> A packed BCD)
        0xE0BD => {
            cpu.a = u8_to_bcd(cpu.a.min(99)).unwrap_or(0x99);
        }
        // $E0C0 EX_BCDBIN (A packed BCD -> A binary)
        0xE0C0 => {
            cpu.a = bcd_to_u8(cpu.a).unwrap_or(0);
        }
        // $E0C3 EX_RND
        0xE0C3 => {
            let seed = read_wram_u8(bus, 0x2243).wrapping_mul(5).wrapping_add(17);
            write_wram_u8(bus, 0x2243, seed);
            cpu.a = seed;
        }
        // $E0C6 MA_MUL8U (_al * _bl -> _cx)
        0xE0C6 => {
            let a = u16::from(read_wram_u8(bus, bios_ram::ZP_AL));
            let b = u16::from(read_wram_u8(bus, bios_ram::ZP_BL));
            write_wram_u16(bus, bios_ram::ZP_CL, a.wrapping_mul(b));
        }
        // $E0C9 MA_MUL8S
        0xE0C9 => {
            let a = i16::from(read_wram_u8(bus, bios_ram::ZP_AL) as i8);
            let b = i16::from(read_wram_u8(bus, bios_ram::ZP_BL) as i8);
            write_wram_u16(bus, bios_ram::ZP_CL, a.wrapping_mul(b) as u16);
        }
        // $E0CC MA_MUL16U (_ax * _bx -> _cx:_dx)
        0xE0CC => {
            let a = u32::from(read_wram_u16(bus, bios_ram::ZP_AL));
            let b = u32::from(read_wram_u16(bus, bios_ram::ZP_BL));
            let prod = a.wrapping_mul(b);
            write_wram_u16(bus, bios_ram::ZP_CL, (prod & 0xFFFF) as u16);
            write_wram_u16(bus, bios_ram::ZP_DL, (prod >> 16) as u16);
        }
        // $E0CF MA_DIV16S
        0xE0CF => {
            let num = read_wram_u16(bus, bios_ram::ZP_AL) as i16;
            let den = read_wram_u16(bus, bios_ram::ZP_BL) as i16;
            if den != 0 {
                write_wram_u16(bus, bios_ram::ZP_CL, num.wrapping_div(den) as u16);
                write_wram_u16(bus, bios_ram::ZP_DL, num.wrapping_rem(den) as u16);
            }
        }
        // $E0D2 MA_DIV16U
        0xE0D2 => {
            let num = read_wram_u16(bus, bios_ram::ZP_AL);
            let den = read_wram_u16(bus, bios_ram::ZP_BL);
            if let (Some(q), Some(r)) = (num.checked_div(den), num.checked_rem(den)) {
                write_wram_u16(bus, bios_ram::ZP_CL, q);
                write_wram_u16(bus, bios_ram::ZP_DL, r);
            }
        }
        // $E0D5 MA_SQRT
        0xE0D5 => {
            let n = u32::from(read_wram_u16(bus, bios_ram::ZP_AL));
            let mut r = 0u32;
            while (r + 1) * (r + 1) <= n {
                r += 1;
            }
            cpu.a = r as u8;
        }
        // $E0E1 PSG_BIOS / $E0E4 GRP_BIOS / all other documented vectors: clean no-op success
        _ => {
            cpu.a = 0x00;
        }
    }

    if should_rts {
        execute_rts(cpu, bus);
    }
    16
}

/// Clean-room CD-ROM² IPL boot sequence: locates the documented `"PC Engine CD-ROM SYSTEM"`
/// IPL record, loads boot sectors into CD RAM, sets `MPR0..=MPR7`, initializes VDC/VCE/BIOS RAM,
/// and jumps to `IPLJMP`.
pub fn boot_cd_ipl(cpu: &mut CpuHuC6280, bus: &mut PceBus) {
    // Standard System Card initial MPR mapping.
    cpu.set_mpr(bus, 0, 0xFF); // Hardware I/O
    cpu.set_mpr(bus, 1, 0xF8); // 8 KiB Work RAM
    cpu.set_mpr(bus, 2, 0x80); // CD RAM banks 0..3
    cpu.set_mpr(bus, 3, 0x81);
    cpu.set_mpr(bus, 4, 0x82);
    cpu.set_mpr(bus, 5, 0x83);
    cpu.set_mpr(bus, 6, 0x80);
    cpu.set_mpr(bus, 7, 0x00); // HLE System Card Bank 0
    cpu.high_speed = true;
    bus.on_speed_changed(true);
    cpu.sp = 0xFF;
    cpu.set_flag(flags::D, false);
    cpu.set_flag(flags::T, false);
    cpu.set_flag(flags::I, true);
    cpu.set_irq_disable(0x00);

    // Clear BIOS work RAM (`$2000..=$22FF`) and mark page 0 dirty for SparseDirtyXorLz4 rewind.
    bus.wram[..0x0300].fill(0);
    bus.mark_wram_dirty(0);

    // Initialize VDC & VCE to clean System Card 256x224 defaults.
    bus.vce.cr = 0x00; // 5.37 MHz (256px)
    bus.vdc1.regs[0x05] = cr_bits::IRQ_VD | cr_bits::BG_ENABLE | cr_bits::SPR_ENABLE;
    bus.vdc1.regs[0x09] = 0x0000; // 32x32 BAT
    bus.vdc1.regs[0x0A] = 0x0202; // HSR
    bus.vdc1.regs[0x0B] = 0x041F; // HDR: 256 px
    bus.vdc1.regs[0x0C] = 0x0F02; // VPR
    bus.vdc1.regs[0x0D] = 0x00DF; // VDR: 224 lines
    bus.vdc1.regs[0x0E] = 0x0003; // VCR
    write_wram_u8(bus, bios_ram::VDC_CRL, (bus.vdc1.regs[0x05] & 0xFF) as u8);
    write_wram_u8(bus, bios_ram::VDC_CRH, (bus.vdc1.regs[0x05] >> 8) as u8);
    write_wram_u8(bus, bios_ram::JOYENA, 0x1F);

    if !bus.cdrom.has_disc() {
        // No disc inserted: park safely in the non-trapped `$E102` `BRA $E102` idle loop.
        cpu.pc = HLE_IDLE_ADDR;
        cpu.set_flag(flags::I, false);
        return;
    }

    // Find first data track LBA (Track 1 for Mode 1 homebrew discs, Track 2 for Red Book + Data).
    let data_track_start = bus
        .cdrom
        .tray
        .active_disc()
        .ok()
        .and_then(|d| {
            d.toc()
                .tracks
                .iter()
                .find(|t| t.mode != TrackMode::Audio)
                .map(|t| t.start_lba)
        })
        .unwrap_or(0);

    // PCE CD-ROM² IPL record normally sits at `data_track_start + 1` (fallback to `data_track_start`).
    let mut ipl_sec = [0u8; USER_DATA_SIZE];
    let mut found_ipl = false;
    for offset in [1u32, 0u32] {
        let lba = data_track_start.saturating_add(offset);
        if bus.cdrom.tray.read_sector_data(lba, &mut ipl_sec).is_ok()
            && &ipl_sec[0x20..0x37] == b"PC Engine CD-ROM SYSTEM"
        {
            found_ipl = true;
            break;
        }
    }

    if !found_ipl {
        // Fallback: try raw LBA 1 even without ASCII signature if readable.
        if bus
            .cdrom
            .tray
            .read_sector_data(data_track_start.saturating_add(1), &mut ipl_sec)
            .is_err()
        {
            cpu.pc = HLE_IDLE_ADDR;
            return;
        }
    }

    let ipl_blk =
        (u32::from(ipl_sec[0]) << 16) | (u32::from(ipl_sec[1]) << 8) | u32::from(ipl_sec[2]);
    let ipl_bln = if ipl_sec[3] == 0 {
        256usize
    } else {
        usize::from(ipl_sec[3])
    };
    let ipl_sta = u16::from_le_bytes([ipl_sec[4], ipl_sec[5]]);
    let ipl_jmp = u16::from_le_bytes([ipl_sec[6], ipl_sec[7]]);

    // Configure MPR2..MPR6 per IPL header (`$80 + mpr_offset`, or direct bank if >= $68).
    for slot in 2..=6u8 {
        let raw_bank = ipl_sec[6 + usize::from(slot)]; // bytes 8..=12
        let bank = if raw_bank >= 0x68 {
            raw_bank
        } else {
            0x80u8.wrapping_add(raw_bank)
        };
        cpu.set_mpr(bus, slot, bank);
    }

    // Load `ipl_bln` sectors from `data_track_start + ipl_blk` into logical memory at `ipl_sta`.
    let load_lba = data_track_start.saturating_add(ipl_blk);
    if let Ok(prog_bytes) = bus.cdrom.read_data_sectors(load_lba, ipl_bln) {
        let mut cur_addr = ipl_sta;
        for &b in &prog_bytes {
            write_logical(cpu, bus, cur_addr, b);
            cur_addr = cur_addr.wrapping_add(1);
        }
    }

    // Jump into loaded CD-ROM² boot executable!
    cpu.pc = ipl_jmp;
    cpu.set_flag(flags::I, false);
}

fn hle_cd_read(cpu: &mut CpuHuC6280, bus: &mut PceBus) {
    let lba = read_zp_lba(bus);
    let dest_mode = read_wram_u8(bus, bios_ram::ZP_DH);
    let bx = read_wram_u16(bus, bios_ram::ZP_BL);
    let al = read_wram_u8(bus, bios_ram::ZP_AL);
    let count = if al == 0 { 256usize } else { usize::from(al) };

    let Ok(data) = bus.cdrom.read_data_sectors(lba, count) else {
        cpu.a = 0x21;
        cpu.set_flag(flags::Z, false);
        cpu.set_flag(flags::C, true);
        return;
    };

    match dest_mode {
        // Mode 0x00 / 0x01: Load into logical memory address `_bx` (0x01 = byte length in _ax).
        0x00 | 0x01 => {
            let mut addr = bx;
            let limit = if dest_mode == 0x01 {
                usize::from(read_wram_u16(bus, bios_ram::ZP_AL)).min(data.len())
            } else {
                data.len()
            };
            for &b in &data[..limit] {
                write_logical(cpu, bus, addr, b);
                addr = addr.wrapping_add(1);
            }
        }
        // Mode 0x02..=0x06: Load into physical bank `_bl` (mapped sequentially across banks).
        0x02..=0x06 => {
            let start_bank = (bx & 0xFF) as u8;
            let mut phys = u32::from(start_bank) << 13;
            for &b in &data {
                bus.write(phys & 0x1F_FFFF, b);
                phys = phys.wrapping_add(1);
            }
        }
        // Mode 0xFF: Load directly into VDC VRAM at word address `_bx`.
        0xFF => {
            let mut vram_addr = bx & 0x7FFF;
            for chunk in data.chunks_exact(2) {
                let word = u16::from_le_bytes([chunk[0], chunk[1]]);
                bus.vdc1.vram[(vram_addr & 0x7FFF) as usize] = word;
                vram_addr = vram_addr.wrapping_add(1);
            }
        }
        _ => {
            let mut addr = bx;
            for &b in &data {
                write_logical(cpu, bus, addr, b);
                addr = addr.wrapping_add(1);
            }
        }
    }

    cpu.a = 0x00;
    cpu.set_flag(flags::Z, true);
    cpu.set_flag(flags::C, false);
}

fn hle_cd_play(cpu: &mut CpuHuC6280, bus: &mut PceBus) {
    let start_mode = read_wram_u8(bus, bios_ram::ZP_BH);
    let end_mode = read_wram_u8(bus, bios_ram::ZP_DH);
    let al = read_wram_u8(bus, bios_ram::ZP_AL);
    let ah = read_wram_u8(bus, bios_ram::ZP_AH);
    let bl = read_wram_u8(bus, bios_ram::ZP_BL);
    let cl = read_wram_u8(bus, bios_ram::ZP_CL);
    let ch = read_wram_u8(bus, bios_ram::ZP_CH);
    let dl = read_wram_u8(bus, bios_ram::ZP_DL);

    let start_lba = resolve_bios_audio_pos(bus, start_mode, al, ah, bl);
    let total = bus
        .cdrom
        .tray
        .active_disc()
        .map(CdImage::total_sectors)
        .unwrap_or(0);
    let end_lba = if (end_mode & 0xC0) == 0xC0 {
        total
    } else {
        resolve_bios_audio_pos(bus, end_mode, cl, ch, dl)
    };

    bus.cdrom.cdda_start_lba = start_lba;
    bus.cdrom.cdda_lba = start_lba;
    bus.cdrom.cdda_end_lba = if end_lba > start_lba { end_lba } else { total };
    bus.cdrom.cdda_play_mode = end_mode & 0x03;
    bus.cdrom.cdda_sample_idx = 0;
    bus.cdrom.cdda_sector_loaded_lba = None;
    bus.cdrom.cdda_state = CddaState::Playing;
    cpu.a = 0x00;
}

fn resolve_bios_audio_pos(bus: &PceBus, mode: u8, b0: u8, b1: u8, b2: u8) -> u32 {
    match mode & 0xC0 {
        0x00 => (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2),
        0x40 => {
            let m = bcd_to_u8(b0).unwrap_or(0);
            let s = bcd_to_u8(b1).unwrap_or(0);
            let f = bcd_to_u8(b2).unwrap_or(0);
            Msf::new(m, s, f).ok().and_then(Msf::to_lba).unwrap_or(0)
        }
        0x80 => {
            let tr = bcd_to_u8(b0).unwrap_or(1);
            bus.cdrom
                .tray
                .active_disc()
                .ok()
                .and_then(|d| d.toc().track(tr).map(|t| t.start_lba))
                .unwrap_or(0)
        }
        _ => 0,
    }
}

fn hle_cd_dinfo(cpu: &mut CpuHuC6280, bus: &mut PceBus) {
    let mode = read_wram_u8(bus, bios_ram::ZP_AL);
    let track_bcd = read_wram_u8(bus, bios_ram::ZP_AH);
    let dst = read_wram_u16(bus, bios_ram::ZP_BL);
    let info = bus.cdrom.build_nec_toc_info(mode, track_bcd);
    for (i, &b) in info.iter().enumerate() {
        write_logical(cpu, bus, dst.wrapping_add(i as u16), b);
    }
    cpu.a = 0x00;
}

fn hle_ad_trans(cpu: &mut CpuHuC6280, bus: &mut PceBus) {
    let lba = read_zp_lba(bus);
    let count = usize::from(read_wram_u8(bus, bios_ram::ZP_AL).max(1));
    let adpcm_addr = read_wram_u16(bus, bios_ram::ZP_BL);
    if let Ok(data) = bus.cdrom.read_data_sectors(lba, count) {
        bus.cdrom.adpcm.write_addr = adpcm_addr;
        bus.cdrom.adpcm.control |= 0x02;
        for &b in &data {
            bus.cdrom.adpcm.write_data_port(b);
        }
        cpu.a = 0x00;
    } else {
        cpu.a = 0x21;
    }
}

fn hle_ad_read_write(cpu: &mut CpuHuC6280, bus: &mut PceBus, is_read: bool) {
    let adpcm_addr = read_wram_u16(bus, bios_ram::ZP_CL);
    let mem_addr = read_wram_u16(bus, bios_ram::ZP_BL);
    let len = usize::from(read_wram_u16(bus, bios_ram::ZP_AL));
    let mode = read_wram_u8(bus, bios_ram::ZP_DH);
    let mut a = adpcm_addr;
    let mut m = mem_addr;
    for _ in 0..len {
        if is_read {
            let b = bus.cdrom.adpcm.ram[a as usize];
            if mode == 0xFF {
                bus.vdc1.write(0x02, b);
            } else {
                write_logical(cpu, bus, m, b);
            }
        } else {
            let b = read_logical(cpu, bus, m);
            bus.cdrom.adpcm.ram[a as usize] = b;
        }
        a = a.wrapping_add(1);
        m = m.wrapping_add(1);
    }
    cpu.a = 0x00;
}

fn set_vdc_cr_bits(bus: &mut PceBus, mask: u16, set: bool) {
    if set {
        bus.vdc1.regs[0x05] |= mask;
    } else {
        bus.vdc1.regs[0x05] &= !mask;
    }
    write_wram_u8(bus, bios_ram::VDC_CRL, (bus.vdc1.regs[0x05] & 0xFF) as u8);
    write_wram_u8(bus, bios_ram::VDC_CRH, (bus.vdc1.regs[0x05] >> 8) as u8);
}

fn compute_bram_free(bram: &[u8; PCE_BRAM_SIZE_BYTES]) -> u16 {
    if &bram[..4] != b"HUBM" {
        return 0;
    }
    let end = u16::from_le_bytes([bram[4], bram[5]]);
    let used = u16::from_le_bytes([bram[6], bram[7]]);
    end.saturating_sub(used).min(PCE_BRAM_SIZE_BYTES as u16)
}

#[inline]
fn read_zp_lba(bus: &PceBus) -> u32 {
    // Documented PC Engine System Card ABI (`CD_READ`/`CD_SEEK`/`CD_EXEC`/`AD_TRANS`):
    // 24-bit big-endian LBA in `_cl` (high, `$20FC`), `_ch` (mid, `$20FD`), `_dl` (low, `$20FE`).
    let hi = read_wram_u8(bus, bios_ram::ZP_CL);
    let mid = read_wram_u8(bus, bios_ram::ZP_CH);
    let lo = read_wram_u8(bus, bios_ram::ZP_DL);
    (u32::from(hi) << 16) | (u32::from(mid) << 8) | u32::from(lo)
}

#[inline]
fn read_wram_u8(bus: &PceBus, logical_addr: u16) -> u8 {
    bus.wram[(logical_addr & 0x1FFF) as usize]
}

#[inline]
fn write_wram_u8(bus: &mut PceBus, logical_addr: u16, val: u8) {
    let off = (logical_addr & 0x1FFF) as usize;
    bus.wram[off] = val;
    bus.mark_wram_dirty(off);
}

#[inline]
fn read_wram_u16(bus: &PceBus, logical_addr: u16) -> u16 {
    let lo = read_wram_u8(bus, logical_addr);
    let hi = read_wram_u8(bus, logical_addr.wrapping_add(1));
    u16::from_le_bytes([lo, hi])
}

#[inline]
fn write_wram_u16(bus: &mut PceBus, logical_addr: u16, val: u16) {
    let [lo, hi] = val.to_le_bytes();
    write_wram_u8(bus, logical_addr, lo);
    write_wram_u8(bus, logical_addr.wrapping_add(1), hi);
}

#[inline]
fn read_logical(cpu: &CpuHuC6280, bus: &mut PceBus, logical_addr: u16) -> u8 {
    let phys = cpu.translate(logical_addr);
    bus.read(phys)
}

#[inline]
fn write_logical(cpu: &CpuHuC6280, bus: &mut PceBus, logical_addr: u16, val: u8) {
    let phys = cpu.translate(logical_addr);
    bus.write(phys, val);
}

#[inline]
fn execute_rts(cpu: &mut CpuHuC6280, bus: &mut PceBus) {
    cpu.sp = cpu.sp.wrapping_add(1);
    let lo = bus.read(cpu.translate_stack(cpu.sp));
    cpu.sp = cpu.sp.wrapping_add(1);
    let hi = bus.read(cpu.translate_stack(cpu.sp));
    cpu.pc = u16::from_le_bytes([lo, hi]).wrapping_add(1);
}
