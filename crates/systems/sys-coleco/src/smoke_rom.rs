// SPDX-License-Identifier: MIT
//! Clean-room synthetic Zilog Z80A ColecoVision smoke cartridge builders matching ALL 5 required
//! verification cases in `tests/suites/coleco.toml`:
//! 1. `coleco-smoke-ntsc-tms9918a-modes-120f` ([`ColecoSmokeScenario::NtscTms9918aModes`])
//! 2. `coleco-smoke-pal-sn76489-overscan-120f` ([`ColecoSmokeScenario::PalSn76489Overscan`])
//! 3. `coleco-smoke-sgm-32k-ay8910-120f` ([`ColecoSmokeScenario::Sgm32kAy8910`])
//! 4. `coleco-smoke-megacart-eeprom-120f` ([`ColecoSmokeScenario::MegaCartEeprom`])
//! 5. `coleco-smoke-keypad-roller-hle-os7-180f` ([`ColecoSmokeScenario::KeypadRollerHleOs7`])
//!
//! 100% original clean-room Z80 machine code assembled programmatically (zero proprietary BIOS
//! or commercial software bytes).

use serde::{Deserialize, Serialize};

use crate::cartridge::COLECO_BANK_BYTES;
use crate::hle_os7::{os7_ram, os7_vec};
use crate::profile::{ColecoConfig, ColecoControllerMode, ColecoRegion};

/// Known Base Work RAM (`$7000..=$703F`) telemetry bytes written live by all clean-room smoke ROMs.
pub mod smoke_addrs {
    /// VBlank NMI counter (`u8`, incremented each VBlank NMI).
    pub const NMI_COUNT: u16 = 0x7000;
    /// Cumulative OR of observed VDP status flags (`F | 5S | C`).
    pub const VDP_STATUS_OR: u16 = 0x7001;
    /// Last VDP status byte read in NMI.
    pub const VDP_STATUS_LAST: u16 = 0x7002;
    /// Current TMS9918A video mode index (`0=G1, 1=G2, 2=MC, 3=Text`).
    pub const VIDEO_MODE_CUR: u16 = 0x7003;
    /// OS7 `$0069` region FPS byte read by guest (`60` NTSC / `50` PAL).
    pub const REGION_FPS: u16 = 0x7004;
    /// SGM 24 KiB linear RAM test pass marker (`0x53` on success).
    pub const SGM_24K_PASS: u16 = 0x7005;
    /// SGM 8 KiB `$0000` BIOS-overlay RAM test pass marker (`0x7F` on success).
    pub const SGM_8K_PASS: u16 = 0x7006;
    /// SGM AY-3-8910 `$52` register readback verification (`0xA5` on success).
    pub const SGM_AY_VERIFY: u16 = 0x7007;
    /// MegaCart bank-switch XOR digest across switched banks `0..=6`.
    pub const MEGACART_DIGEST: u16 = 0x7008;
    /// I²C `24C256` EEPROM write + readback verification byte (`0xC7` on success).
    pub const EEPROM_VERIFY: u16 = 0x7009;
    /// Cartridge 8 KiB SRAM write + readback verification byte (`0x5A` on success).
    pub const SRAM_VERIFY: u16 = 0x700A;
    /// HLE OS7 timer expiry counter (`TIME_MGR` / `TEST_SIGNAL`).
    pub const OS7_TIMER_HITS: u16 = 0x700B;
    /// Latest HLE OS7 `RAND_GEN` byte.
    pub const OS7_RAND_LAST: u16 = 0x700C;
    /// Cumulative XOR digest of polled P1 joystick & keypad reads.
    pub const P1_INPUT_DIGEST: u16 = 0x700D;
    /// Cumulative XOR digest of polled P2 joystick & keypad reads.
    pub const P2_INPUT_DIGEST: u16 = 0x700E;
    /// Roller / Spinner IRQ (`$801E`) hit count.
    pub const SPINNER_IRQS: u16 = 0x700F;
    /// Last decoded P1 keypad code (`DECODER` `$1F79`).
    pub const P1_KEY_DECODED: u16 = 0x7010;
    /// Last decoded P2 keypad code (`DECODER` `$1F79`).
    pub const P2_KEY_DECODED: u16 = 0x7011;
    /// HLE OS7 VRAM readback / pattern reflection verification (`0xAA` on success).
    pub const OS7_VRAM_VERIFY: u16 = 0x7012;
    /// Active frame counter incremented by main loop on each NMI.
    pub const FRAME_DONE: u16 = 0x7013;
}

/// The 5 required clean-room ColecoVision verification scenarios matching `tests/suites/coleco.toml`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColecoSmokeScenario {
    /// `coleco-smoke-ntsc-tms9918a-modes-120f`
    #[default]
    NtscTms9918aModes,
    /// `coleco-smoke-pal-sn76489-overscan-120f`
    PalSn76489Overscan,
    /// `coleco-smoke-sgm-32k-ay8910-120f`
    Sgm32kAy8910,
    /// `coleco-smoke-megacart-eeprom-120f`
    MegaCartEeprom,
    /// `coleco-smoke-keypad-roller-hle-os7-180f`
    KeypadRollerHleOs7,
}

impl ColecoSmokeScenario {
    /// Parses a `tests/suites/coleco.toml` case name into its corresponding [`ColecoSmokeScenario`].
    pub fn from_case_name(name: &str) -> Option<Self> {
        match name.trim() {
            "coleco-smoke-ntsc-tms9918a-modes-120f" => Some(Self::NtscTms9918aModes),
            "coleco-smoke-pal-sn76489-overscan-120f" => Some(Self::PalSn76489Overscan),
            "coleco-smoke-sgm-32k-ay8910-120f" => Some(Self::Sgm32kAy8910),
            "coleco-smoke-megacart-eeprom-120f" => Some(Self::MegaCartEeprom),
            "coleco-smoke-keypad-roller-hle-os7-180f" => Some(Self::KeypadRollerHleOs7),
            _ => None,
        }
    }
}

/// Maps any [`ColecoConfig`] deterministically to its matching default clean-room smoke scenario.
pub const fn scenario_for_config(config: ColecoConfig) -> ColecoSmokeScenario {
    match config.controller {
        ColecoControllerMode::Roller => ColecoSmokeScenario::KeypadRollerHleOs7,
        ColecoControllerMode::SuperAction => ColecoSmokeScenario::MegaCartEeprom,
        ColecoControllerMode::Standard => {
            if config.sgm {
                ColecoSmokeScenario::Sgm32kAy8910
            } else if matches!(config.region, ColecoRegion::Pal) {
                ColecoSmokeScenario::PalSn76489Overscan
            } else {
                ColecoSmokeScenario::NtscTms9918aModes
            }
        }
    }
}

// ============================================================================
// Minimal Clean-Room Z80 Macro-Assembler
// ============================================================================

struct AsmZ80 {
    base: u16,
    code: Vec<u8>,
}

#[allow(dead_code)]
impl AsmZ80 {
    fn new(base: u16) -> Self {
        Self {
            base,
            code: Vec::with_capacity(2048),
        }
    }

    #[inline]
    fn pc(&self) -> u16 {
        self.base.wrapping_add(self.code.len() as u16)
    }

    #[inline]
    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    #[inline]
    fn emit16(&mut self, w: u16) {
        self.code.extend_from_slice(&w.to_le_bytes());
    }

    fn patch16(&mut self, pos: usize, addr: u16) {
        let [lo, hi] = addr.to_le_bytes();
        self.code[pos] = lo;
        self.code[pos + 1] = hi;
    }

    fn nop(&mut self) {
        self.emit(&[0x00]);
    }
    fn di(&mut self) {
        self.emit(&[0xF3]);
    }
    fn ei(&mut self) {
        self.emit(&[0xFB]);
    }
    fn halt(&mut self) {
        self.emit(&[0x76]);
    }
    fn ret(&mut self) {
        self.emit(&[0xC9]);
    }
    fn retn(&mut self) {
        self.emit(&[0xED, 0x45]);
    }
    fn reti(&mut self) {
        self.emit(&[0xED, 0x4D]);
    }
    fn push_af(&mut self) {
        self.emit(&[0xF5]);
    }
    fn pop_af(&mut self) {
        self.emit(&[0xF1]);
    }
    fn push_bc(&mut self) {
        self.emit(&[0xC5]);
    }
    fn pop_bc(&mut self) {
        self.emit(&[0xC1]);
    }
    fn push_de(&mut self) {
        self.emit(&[0xD5]);
    }
    fn pop_de(&mut self) {
        self.emit(&[0xD1]);
    }
    fn push_hl(&mut self) {
        self.emit(&[0xE5]);
    }
    fn pop_hl(&mut self) {
        self.emit(&[0xE1]);
    }
    fn ld_a_n(&mut self, n: u8) {
        self.emit(&[0x3E, n]);
    }
    fn ld_b_n(&mut self, n: u8) {
        self.emit(&[0x06, n]);
    }
    fn ld_c_n(&mut self, n: u8) {
        self.emit(&[0x0E, n]);
    }
    fn ld_d_n(&mut self, n: u8) {
        self.emit(&[0x16, n]);
    }
    fn ld_e_n(&mut self, n: u8) {
        self.emit(&[0x1E, n]);
    }
    fn ld_bc_nn(&mut self, nn: u16) {
        self.emit(&[0x01]);
        self.emit16(nn);
    }
    fn ld_de_nn(&mut self, nn: u16) {
        self.emit(&[0x11]);
        self.emit16(nn);
    }
    fn ld_hl_nn(&mut self, nn: u16) {
        self.emit(&[0x21]);
        self.emit16(nn);
    }
    fn ld_a_mem(&mut self, nn: u16) {
        self.emit(&[0x3A]);
        self.emit16(nn);
    }
    fn ld_mem_a(&mut self, nn: u16) {
        self.emit(&[0x32]);
        self.emit16(nn);
    }
    fn ld_a_hl(&mut self) {
        self.emit(&[0x7E]);
    }
    fn ld_hl_a(&mut self) {
        self.emit(&[0x77]);
    }
    fn ld_b_a(&mut self) {
        self.emit(&[0x47]);
    }
    fn ld_c_a(&mut self) {
        self.emit(&[0x4F]);
    }
    fn ld_a_b(&mut self) {
        self.emit(&[0x78]);
    }
    fn ld_a_c(&mut self) {
        self.emit(&[0x79]);
    }
    fn ld_a_d(&mut self) {
        self.emit(&[0x7A]);
    }
    fn ld_a_e(&mut self) {
        self.emit(&[0x7B]);
    }
    fn ld_a_h(&mut self) {
        self.emit(&[0x7C]);
    }
    fn ld_a_l(&mut self) {
        self.emit(&[0x7D]);
    }
    fn inc_a(&mut self) {
        self.emit(&[0x3C]);
    }
    fn dec_a(&mut self) {
        self.emit(&[0x3D]);
    }
    fn inc_hl(&mut self) {
        self.emit(&[0x23]);
    }
    fn inc_b(&mut self) {
        self.emit(&[0x04]);
    }
    fn dec_b(&mut self) {
        self.emit(&[0x05]);
    }
    fn add_a_n(&mut self, n: u8) {
        self.emit(&[0xC6, n]);
    }
    fn add_a_b(&mut self) {
        self.emit(&[0x80]);
    }
    fn and_n(&mut self, n: u8) {
        self.emit(&[0xE6, n]);
    }
    fn or_n(&mut self, n: u8) {
        self.emit(&[0xF6, n]);
    }
    fn or_a(&mut self) {
        self.emit(&[0xB7]);
    }
    fn or_b(&mut self) {
        self.emit(&[0xB0]);
    }
    fn xor_a(&mut self) {
        self.emit(&[0xAF]);
    }
    fn xor_n(&mut self, n: u8) {
        self.emit(&[0xEE, n]);
    }
    fn xor_b(&mut self) {
        self.emit(&[0xA8]);
    }
    fn cp_n(&mut self, n: u8) {
        self.emit(&[0xFE, n]);
    }
    fn cp_b(&mut self) {
        self.emit(&[0xB8]);
    }
    fn rlca(&mut self) {
        self.emit(&[0x07]);
    }
    fn rrca(&mut self) {
        self.emit(&[0x0F]);
    }
    fn out_n_a(&mut self, port: u8) {
        self.emit(&[0xD3, port]);
    }
    fn in_a_n(&mut self, port: u8) {
        self.emit(&[0xDB, port]);
    }
    fn call(&mut self, addr: u16) {
        self.emit(&[0xCD]);
        self.emit16(addr);
    }
    fn jp(&mut self, addr: u16) {
        self.emit(&[0xC3]);
        self.emit16(addr);
    }
    fn jp_z(&mut self, addr: u16) {
        self.emit(&[0xCA]);
        self.emit16(addr);
    }
    fn jp_nz(&mut self, addr: u16) {
        self.emit(&[0xC2]);
        self.emit16(addr);
    }
    fn jp_c(&mut self, addr: u16) {
        self.emit(&[0xDA]);
        self.emit16(addr);
    }
    fn jp_nc(&mut self, addr: u16) {
        self.emit(&[0xD2]);
        self.emit16(addr);
    }
    fn jp_placeholder(&mut self, opcode: u8) -> usize {
        self.emit(&[opcode]);
        let pos = self.code.len();
        self.emit16(0);
        pos
    }
    fn djnz_to(&mut self, target_pc: u16) {
        let next_pc = self.pc().wrapping_add(2);
        let rel = (target_pc.wrapping_sub(next_pc) as i16) as i8;
        self.emit(&[0x10, rel as u8]);
    }

    /// Emits direct VDP register write (`OUT ($BF), val; OUT ($BF), 0x80|reg`).
    fn vdp_reg(&mut self, reg: u8, val: u8) {
        self.ld_a_n(val);
        self.out_n_a(0xBF);
        self.ld_a_n(0x80 | (reg & 0x07));
        self.out_n_a(0xBF);
    }

    /// Emits VDP VRAM write address setup (`OUT ($BF), lo; OUT ($BF), 0x40|hi`).
    fn vdp_set_write_addr(&mut self, addr: u16) {
        self.ld_a_n((addr & 0xFF) as u8);
        self.out_n_a(0xBF);
        self.ld_a_n(0x40 | (((addr >> 8) as u8) & 0x3F));
        self.out_n_a(0xBF);
    }

    /// Emits SN76489AN register write (`OUT ($FF), val`).
    fn psg(&mut self, val: u8) {
        self.ld_a_n(val);
        self.out_n_a(0xFF);
    }

    /// Emits SGM AY-3-8910 register write (`OUT ($50), reg; OUT ($51), val`).
    fn ay_reg(&mut self, reg: u8, val: u8) {
        self.ld_a_n(reg);
        self.out_n_a(0x50);
        self.ld_a_n(val);
        self.out_n_a(0x51);
    }

    /// Emits standard ColecoVision 36-byte header at `$8000` with patchable `START_GAME`, `INT`, `NMI`.
    fn emit_header(&mut self, fast_55aa: bool) -> (usize, usize, usize) {
        if fast_55aa {
            self.emit(&[0x55, 0xAA]);
        } else {
            self.emit(&[0xAA, 0x55]);
        }
        // $8002..$8009: LOCAL_SPR_TBL, SPRITE_ORDER, WORK_BUFFER, CONTROLLER_MAP
        self.emit16(0x7100);
        self.emit16(0x7180);
        self.emit16(0x7200);
        self.emit16(0x7280);
        // $800A..$800B: START_GAME
        let start_pos = self.code.len();
        self.emit16(0x8024);
        // $800C..$801D: RST 08..30 (RET; NOP; NOP)
        for _ in 0..6 {
            self.emit(&[0xC9, 0x00, 0x00]);
        }
        // $801E..$8020: INT (Mode 1) vector -> JP int_handler
        self.emit(&[0xC3]);
        let int_pos = self.code.len();
        self.emit16(0);
        // $8021..$8023: NMI (VBlank) vector -> JP nmi_handler
        self.emit(&[0xC3]);
        let nmi_pos = self.code.len();
        self.emit16(0);
        (start_pos, int_pos, nmi_pos)
    }

    /// Emits standard input polling snippet updating `P1_INPUT_DIGEST` / `P2_INPUT_DIGEST`.
    fn emit_poll_inputs(&mut self) {
        // Joystick mode ($C0)
        self.xor_a();
        self.out_n_a(0xC0);
        self.in_a_n(0xFC);
        self.ld_b_a();
        self.ld_a_mem(smoke_addrs::P1_INPUT_DIGEST);
        self.rlca();
        self.xor_b();
        self.ld_mem_a(smoke_addrs::P1_INPUT_DIGEST);

        self.in_a_n(0xFF);
        self.ld_b_a();
        self.ld_a_mem(smoke_addrs::P2_INPUT_DIGEST);
        self.rlca();
        self.xor_b();
        self.ld_mem_a(smoke_addrs::P2_INPUT_DIGEST);

        // Keypad mode ($80): read raw digest + decode P1 & P2 via authentic OS7 DECODER (H=port, L=1 -> H=fire, L=key).
        self.xor_a();
        self.out_n_a(0x80);
        self.in_a_n(0xFC);
        self.ld_b_a();
        self.ld_a_mem(smoke_addrs::P1_INPUT_DIGEST);
        self.rlca();
        self.xor_b();
        self.ld_mem_a(smoke_addrs::P1_INPUT_DIGEST);

        self.in_a_n(0xFF);
        self.ld_b_a();
        self.ld_a_mem(smoke_addrs::P2_INPUT_DIGEST);
        self.rlca();
        self.xor_b();
        self.ld_mem_a(smoke_addrs::P2_INPUT_DIGEST);

        self.ld_hl_nn(0x0001); // H = 0 (Port 1), L = 1 (Keypad segment)
        self.call(os7_vec::DECODER);
        self.ld_a_l();
        self.ld_mem_a(smoke_addrs::P1_KEY_DECODED);

        self.ld_hl_nn(0x0101); // H = 1 (Port 2), L = 1 (Keypad segment)
        self.call(os7_vec::DECODER);
        self.ld_a_l();
        self.ld_mem_a(smoke_addrs::P2_KEY_DECODED);

        // Back to Joystick mode
        self.xor_a();
        self.out_n_a(0xC0);
    }

    /// Emits an I²C START sequence (`SDA=1, SCL=1, SDA=0, SCL=0`) on `$FFC0/$FFD0/$FFE0/$FFF0`.
    fn emit_i2c_start(&mut self) {
        self.xor_a();
        self.ld_mem_a(0xFFF0); // SDA = 1
        self.ld_mem_a(0xFFD0); // SCL = 1
        self.ld_mem_a(0xFFE0); // SDA = 0 (START)
        self.ld_mem_a(0xFFC0); // SCL = 0
    }

    /// Emits an I²C STOP sequence (`SDA=0, SCL=1, SDA=1`) on `$FFC0/$FFD0/$FFE0/$FFF0`.
    fn emit_i2c_stop(&mut self) {
        self.xor_a();
        self.ld_mem_a(0xFFC0); // SCL = 0
        self.ld_mem_a(0xFFE0); // SDA = 0
        self.ld_mem_a(0xFFD0); // SCL = 1
        self.ld_mem_a(0xFFF0); // SDA = 1 (STOP)
    }

    /// Emits inline I²C send-byte of constant `val` + 9th ACK clock pulse.
    fn emit_i2c_write_const(&mut self, val: u8) {
        self.xor_a();
        for bit in (0..8).rev() {
            if ((val >> bit) & 1) != 0 {
                self.ld_mem_a(0xFFF0); // SDA = 1
            } else {
                self.ld_mem_a(0xFFE0); // SDA = 0
            }
            self.ld_mem_a(0xFFD0); // SCL = 1
            self.ld_mem_a(0xFFC0); // SCL = 0
        }
        // 9th clock (ACK)
        self.ld_mem_a(0xFFF0); // Release SDA
        self.ld_mem_a(0xFFD0); // SCL = 1
        self.ld_mem_a(0xFFC0); // SCL = 0
    }

    /// Emits inline I²C read-byte (returns read byte in `A`, sends NACK to stop).
    fn emit_i2c_read_byte_nack(&mut self) {
        self.ld_b_n(8);
        self.ld_c_n(0);
        let loop_pc = self.pc();
        self.ld_a_n(0);
        self.ld_mem_a(0xFFF0); // SDA = 1 (input)
        self.ld_mem_a(0xFFD0); // SCL = 1
        self.ld_a_mem(0xFF80); // Sample SDA bit 0
        self.and_n(0x01);
        self.ld_d_n(0);
        // C = (C << 1) | (A & 1)
        self.emit(&[0xCB, 0x21]); // SLA C
        self.emit(&[0xB1]); // OR C
        self.ld_c_a();
        self.xor_a();
        self.ld_mem_a(0xFFC0); // SCL = 0
        self.djnz_to(loop_pc);
        // 9th clock with SDA=1 (NACK)
        self.ld_mem_a(0xFFF0);
        self.ld_mem_a(0xFFD0);
        self.ld_mem_a(0xFFC0);
        self.ld_a_c();
    }
}

/// Builds the complete clean-room synthetic `.col` cartridge bytes for `scenario`.
pub fn build_smoke_rom(scenario: ColecoSmokeScenario) -> Vec<u8> {
    match scenario {
        ColecoSmokeScenario::NtscTms9918aModes => build_ntsc_tms9918a_modes_rom(),
        ColecoSmokeScenario::PalSn76489Overscan => build_pal_sn76489_overscan_rom(),
        ColecoSmokeScenario::Sgm32kAy8910 => build_sgm_32k_ay8910_rom(),
        ColecoSmokeScenario::MegaCartEeprom => build_megacart_eeprom_rom(),
        ColecoSmokeScenario::KeypadRollerHleOs7 => build_keypad_roller_hle_os7_rom(),
    }
}

/// Scenario 1 (`coleco-smoke-ntsc-tms9918a-modes-120f`):
/// Cycles through ALL 4 TMS9918A video modes (Graphics I -> Graphics II -> Multicolor -> Text)
/// with 6 sprites on one scanline (5th-sprite flag + collision latch), animated movement, and SN76489 chime.
fn build_ntsc_tms9918a_modes_rom() -> Vec<u8> {
    let mut a = AsmZ80::new(0x8000);
    let (start_pos, int_pos, nmi_pos) = a.emit_header(false);

    // INT handler (unused in this scenario)
    let int_pc = a.pc();
    a.patch16(int_pos, int_pc);
    a.ei();
    a.reti();

    // NMI handler: read VDP status, OR into VDP_STATUS_OR, increment NMI_COUNT.
    let nmi_pc = a.pc();
    a.patch16(nmi_pos, nmi_pc);
    a.push_af();
    a.push_bc();
    a.in_a_n(0xBF);
    a.ld_mem_a(smoke_addrs::VDP_STATUS_LAST);
    a.ld_b_a();
    a.ld_a_mem(smoke_addrs::VDP_STATUS_OR);
    a.or_b();
    a.ld_mem_a(smoke_addrs::VDP_STATUS_OR);
    a.ld_a_mem(smoke_addrs::NMI_COUNT);
    a.inc_a();
    a.ld_mem_a(smoke_addrs::NMI_COUNT);
    a.pop_bc();
    a.pop_af();
    a.retn();

    // START_GAME
    let start_pc = a.pc();
    a.patch16(start_pos, start_pc);

    // Record OS7 $0069 FPS byte
    a.ld_a_mem(0x0069);
    a.ld_mem_a(smoke_addrs::REGION_FPS);

    // Initialize Graphics I tables and upload clean-room font via OS7 vectors.
    a.call(os7_vec::MODE_1);
    a.call(os7_vec::LOAD_ASCII);

    // Populate Graphics I / II pattern & color tables in VRAM:
    // Graphics II colors @ $2000..$37FF (colorful stripes), Graphics I colors @ $2000..$201F.
    a.vdp_set_write_addr(0x2000);
    a.ld_b_n(0);
    let col_loop = a.pc();
    a.ld_a_b();
    a.and_n(0x0F);
    a.or_n(0xF0); // White fg on varying bg colors
    a.out_n_a(0xBE);
    a.djnz_to(col_loop);

    // Write Graphics II second & third pattern banks ($0800 and $1000) with diagonal checkerboard.
    a.vdp_set_write_addr(0x0800);
    a.ld_b_n(0);
    let pat2_loop = a.pc();
    a.ld_a_b();
    a.xor_n(0xAA);
    a.out_n_a(0xBE);
    a.djnz_to(pat2_loop);

    // Write Multicolor pattern blocks at pattern 1..16 ($0008..$0087) + Name Table ($1800..$1AFF).
    a.vdp_set_write_addr(0x1800);
    a.ld_b_n(0);
    let nt_loop = a.pc();
    a.ld_a_b();
    a.and_n(0x3F);
    a.add_a_n(0x20); // Printable ASCII ' '..'_'
    a.out_n_a(0xBE);
    a.out_n_a(0xBE);
    a.out_n_a(0xBE);
    a.djnz_to(nt_loop);

    // Sprite pattern 0 at $3800: solid 8×8 diamond/block.
    a.vdp_set_write_addr(0x3800);
    for byte in [0x3C, 0x7E, 0xFF, 0xFF, 0xFF, 0xFF, 0x7E, 0x3C] {
        a.ld_a_n(byte);
        a.out_n_a(0xBE);
    }

    // Populate 6 sprites on scanline Y=64 (triggers hardware 5th-sprite flag) + overlapping X (collision!).
    a.vdp_set_write_addr(0x1B00);
    let sprites: [(u8, u8, u8, u8); 6] = [
        (63, 40, 0, 8),  // Spr 0: red
        (63, 44, 0, 7),  // Spr 1: cyan (overlaps Spr 0 -> sets collision C bit!)
        (63, 80, 0, 11), // Spr 2: yellow
        (63, 112, 0, 3), // Spr 3: green
        (63, 144, 0, 5), // Spr 4: 5th sprite on line 64 -> sets 5S + index 4!
        (63, 176, 0, 13),
    ];
    for (y, x, pat, col) in sprites {
        for b in [y, x, pat, col] {
            a.ld_a_n(b);
            a.out_n_a(0xBE);
        }
    }
    a.ld_a_n(0xD0); // SAT terminator
    a.out_n_a(0xBE);

    // Enable display + VBlank NMI (R1 = 0xE0), dark blue backdrop (R7 = 0xF4).
    a.vdp_reg(7, 0xF4);
    a.vdp_reg(1, 0xE0);

    // Play cheerful SN76489 tone on ch 0.
    a.psg(0x88);
    a.psg(0x0E);
    a.psg(0x94);

    // Main loop: wait for each VBlank NMI, cycle TMS9918A modes every 24 frames, animate sprites & audio.
    let main_loop = a.pc();
    let wait_nmi = a.pc();
    a.ld_a_mem(smoke_addrs::NMI_COUNT);
    a.ld_b_a();
    a.ld_a_mem(smoke_addrs::FRAME_DONE);
    a.cp_b();
    a.jp_z(wait_nmi);

    a.ld_a_b();
    a.ld_mem_a(smoke_addrs::FRAME_DONE);

    // Poll P1 & P2 controllers
    a.emit_poll_inputs();

    // Update Sprite 0 X position in SAT ($1B01) using frame counter + P1 input digest
    a.vdp_set_write_addr(0x1B01);
    a.ld_a_mem(smoke_addrs::FRAME_DONE);
    a.add_a_n(32);
    a.out_n_a(0xBE);

    // Cycle all 4 TMS9918A modes across frames:
    // frames 0..29: Graphics I, 30..59: Graphics II, 60..89: Multicolor, 90..119: Text Mode
    a.ld_a_mem(smoke_addrs::FRAME_DONE);
    a.cp_n(30);
    let j_g1 = a.jp_placeholder(0xDA); // JP C, mode_g1
    a.cp_n(60);
    let j_g2 = a.jp_placeholder(0xDA); // JP C, mode_g2
    a.cp_n(90);
    let j_mc = a.jp_placeholder(0xDA); // JP C, mode_mc

    // Mode 3: Text Mode (40×24, R0=0x00, R1=0xF0)
    a.vdp_reg(0, 0x00);
    a.vdp_reg(1, 0xF0);
    a.vdp_reg(7, 0xF4);
    a.ld_a_n(3);
    a.ld_mem_a(smoke_addrs::VIDEO_MODE_CUR);
    let j_done_t = a.jp_placeholder(0xC3);

    // Mode 0: Graphics I (R0=0x00, R1=0xE0)
    let mode_g1 = a.pc();
    a.patch16(j_g1, mode_g1);
    a.vdp_reg(0, 0x00);
    a.vdp_reg(1, 0xE0);
    a.vdp_reg(3, 0x80);
    a.vdp_reg(4, 0x00);
    a.ld_a_n(0);
    a.ld_mem_a(smoke_addrs::VIDEO_MODE_CUR);
    let j_done_g1 = a.jp_placeholder(0xC3);

    // Mode 1: Graphics II (R0=0x02, R1=0xE0, R3=0xFF, R4=0x03)
    let mode_g2 = a.pc();
    a.patch16(j_g2, mode_g2);
    a.vdp_reg(0, 0x02);
    a.vdp_reg(1, 0xE0);
    a.vdp_reg(3, 0xFF);
    a.vdp_reg(4, 0x03);
    a.ld_a_n(1);
    a.ld_mem_a(smoke_addrs::VIDEO_MODE_CUR);
    let j_done_g2 = a.jp_placeholder(0xC3);

    // Mode 2: Multicolor (64×48, R0=0x00, R1=0xE8)
    let mode_mc = a.pc();
    a.patch16(j_mc, mode_mc);
    a.vdp_reg(0, 0x00);
    a.vdp_reg(1, 0xE8);
    a.vdp_reg(4, 0x00);
    a.ld_a_n(2);
    a.ld_mem_a(smoke_addrs::VIDEO_MODE_CUR);

    let after_mode = a.pc();
    a.patch16(j_done_t, after_mode);
    a.patch16(j_done_g1, after_mode);
    a.patch16(j_done_g2, after_mode);

    // Modulate SN76489 pitch subtly each frame
    a.ld_a_mem(smoke_addrs::FRAME_DONE);
    a.and_n(0x0F);
    a.or_n(0x80);
    a.out_n_a(0xFF);
    a.jp(main_loop);

    let mut rom = a.code;
    rom.resize(8 * 1024, 0xFF);
    rom
}

/// Scenario 2 (`coleco-smoke-pal-sn76489-overscan-120f`):
/// PAL 50 Hz + overscan border cycling + 8 sprites on one line (no-sprite-limit toggle) +
/// all 4 TI SN76489AN channels (3 square tones + white/periodic 15-bit LFSR noise).
fn build_pal_sn76489_overscan_rom() -> Vec<u8> {
    let mut a = AsmZ80::new(0x8000);
    let (start_pos, int_pos, nmi_pos) = a.emit_header(false);

    let int_pc = a.pc();
    a.patch16(int_pos, int_pc);
    a.ei();
    a.reti();

    let nmi_pc = a.pc();
    a.patch16(nmi_pos, nmi_pc);
    a.push_af();
    a.push_bc();
    a.in_a_n(0xBF);
    a.ld_mem_a(smoke_addrs::VDP_STATUS_LAST);
    a.ld_b_a();
    a.ld_a_mem(smoke_addrs::VDP_STATUS_OR);
    a.or_b();
    a.ld_mem_a(smoke_addrs::VDP_STATUS_OR);
    a.ld_a_mem(smoke_addrs::NMI_COUNT);
    a.inc_a();
    a.ld_mem_a(smoke_addrs::NMI_COUNT);
    a.pop_bc();
    a.pop_af();
    a.retn();

    let start_pc = a.pc();
    a.patch16(start_pos, start_pc);

    // Record PAL $0069 byte (50)
    a.ld_a_mem(0x0069);
    a.ld_mem_a(smoke_addrs::REGION_FPS);

    a.call(os7_vec::MODE_1);
    a.call(os7_vec::LOAD_ASCII);

    // Color table: bright cyan on dark blue
    a.vdp_set_write_addr(0x2000);
    a.ld_b_n(32);
    let cl = a.pc();
    a.ld_a_n(0x74);
    a.out_n_a(0xBE);
    a.djnz_to(cl);

    // Draw text banner into name table
    a.vdp_set_write_addr(0x1800 + 32 * 4 + 4);
    for &ch in b"PAL 50HZ SN76489 OVERSCAN" {
        a.ld_a_n(ch);
        a.out_n_a(0xBE);
    }

    // 8×8 sprite pattern 0
    a.vdp_set_write_addr(0x3800);
    for b in [0xFF, 0x81, 0xBD, 0xA5, 0xA5, 0xBD, 0x81, 0xFF] {
        a.ld_a_n(b);
        a.out_n_a(0xBE);
    }

    // Place 8 sprites on the same scanline Y=96 (all 8 render when sprite_limit=false!)
    a.vdp_set_write_addr(0x1B00);
    for i in 0..8u8 {
        for b in [95u8, 16 + i * 28, 0, (i % 14) + 2] {
            a.ld_a_n(b);
            a.out_n_a(0xBE);
        }
    }
    a.ld_a_n(0xD0);
    a.out_n_a(0xBE);

    // Start all 4 TI SN76489AN channels: 3 tones (major triad) + 15-bit LFSR white noise
    a.psg(0x8E);
    a.psg(0x0F);
    a.psg(0x93); // Tone 0
    a.psg(0xA6);
    a.psg(0x0C);
    a.psg(0xB4); // Tone 1
    a.psg(0xC2);
    a.psg(0x0A);
    a.psg(0xD5); // Tone 2
    a.psg(0xE5); // White noise /1024
    a.psg(0xF6); // Noise volume

    a.vdp_reg(7, 0x06); // Dark red overscan border
    a.vdp_reg(1, 0xE0); // Display on + NMI on

    let main_loop = a.pc();
    let wait_nmi = a.pc();
    a.ld_a_mem(smoke_addrs::NMI_COUNT);
    a.ld_b_a();
    a.ld_a_mem(smoke_addrs::FRAME_DONE);
    a.cp_b();
    a.jp_z(wait_nmi);

    a.ld_a_b();
    a.ld_mem_a(smoke_addrs::FRAME_DONE);
    a.emit_poll_inputs();

    // Cycle border color smoothly across frames (visible in 288×216 overscan!)
    a.ld_a_mem(smoke_addrs::FRAME_DONE);
    a.rrca();
    a.rrca();
    a.rrca();
    a.and_n(0x0E);
    a.or_n(0x01);
    a.out_n_a(0xBF);
    a.ld_a_n(0x87);
    a.out_n_a(0xBF);

    // Alternate white vs periodic noise every 32 frames
    a.ld_a_mem(smoke_addrs::FRAME_DONE);
    a.and_n(0x20);
    a.rrca();
    a.rrca();
    a.rrca();
    a.or_n(0xE1);
    a.out_n_a(0xFF);

    a.jp(main_loop);

    let mut rom = a.code;
    rom.resize(8 * 1024, 0xFF);
    rom
}

/// Scenario 3 (`coleco-smoke-sgm-32k-ay8910-120f`):
/// Enables Super Game Module 24 KiB RAM (`$53`) + tests 8 KiB `$0000` RAM overlay (`$7F`),
/// verifies non-mirrored linear RAM across `$2000..=$7FFF`, and plays dual SN76489 + AY-3-8910
/// (`$50/$51/$52`) with envelope & register readback verification.
fn build_sgm_32k_ay8910_rom() -> Vec<u8> {
    let mut a = AsmZ80::new(0x8000);
    let (start_pos, int_pos, nmi_pos) = a.emit_header(false);

    let int_pc = a.pc();
    a.patch16(int_pos, int_pc);
    a.ei();
    a.reti();

    let nmi_pc = a.pc();
    a.patch16(nmi_pos, nmi_pc);
    a.push_af();
    a.in_a_n(0xBF);
    a.ld_mem_a(smoke_addrs::VDP_STATUS_LAST);
    a.ld_a_mem(smoke_addrs::NMI_COUNT);
    a.inc_a();
    a.ld_mem_a(smoke_addrs::NMI_COUNT);
    a.pop_af();
    a.retn();

    let start_pc = a.pc();
    a.patch16(start_pos, start_pc);

    // 1. Enable SGM 24 KiB linear RAM via port $53 (bit 0 = 1)
    a.ld_a_n(0x01);
    a.out_n_a(0x53);

    a.ld_a_mem(0x0069);
    a.ld_mem_a(smoke_addrs::REGION_FPS);

    // Verify distinct non-mirrored writes at $2000, $4000, $6000, $6400
    a.ld_a_n(0x11);
    a.ld_mem_a(0x2000);
    a.ld_a_n(0x22);
    a.ld_mem_a(0x4000);
    a.ld_a_n(0x33);
    a.ld_mem_a(0x6000);
    a.ld_a_n(0x44);
    a.ld_mem_a(0x6400);

    a.ld_a_mem(0x2000);
    a.ld_b_a();
    a.ld_a_mem(0x4000);
    a.add_a_b();
    a.ld_b_a();
    a.ld_a_mem(0x6000);
    a.add_a_b();
    a.ld_b_a();
    a.ld_a_mem(0x6400);
    a.add_a_b(); // 0x11 + 0x22 + 0x33 + 0x44 = 0xAA
    a.cp_n(0xAA);
    let skip_24k = a.jp_placeholder(0xC2); // JP NZ
    a.ld_a_n(0x53);
    a.ld_mem_a(smoke_addrs::SGM_24K_PASS);
    let after_24k = a.pc();
    a.patch16(skip_24k, after_24k);

    // 2. Test SGM 8 KiB BIOS-overlay RAM at $0000..=$1FFF via port $7F (bit 1 = 0 -> RAM, bit 1 = 1 -> BIOS)
    a.ld_a_n(0x0D); // bit 1 = 0 -> enable SGM 8 KiB RAM at $0000..$1FFF
    a.out_n_a(0x7F);
    a.ld_a_n(0x7F);
    a.ld_mem_a(0x0100);
    a.ld_a_mem(0x0100);
    a.ld_b_a();
    a.ld_a_n(0x0F); // bit 1 = 1 -> restore OS7 BIOS ROM at $0000..$1FFF
    a.out_n_a(0x7F);
    a.ld_a_b();
    a.ld_mem_a(smoke_addrs::SGM_8K_PASS);

    // 3. Configure SGM AY-3-8910 PSG ($50 addr / $51 write / $52 read) + verify readback
    a.ay_reg(0, 0xA5); // Ch A fine tone = 0xA5
    a.ay_reg(1, 0x01); // Ch A coarse tone
    a.ay_reg(2, 0x40); // Ch B fine tone
    a.ay_reg(3, 0x02); // Ch B coarse tone
    a.ay_reg(4, 0x80); // Ch C fine tone
    a.ay_reg(5, 0x01); // Ch C coarse tone
    a.ay_reg(6, 0x0F); // Noise period
    a.ay_reg(7, 0x38); // Enable Tones A/B/C
    a.ay_reg(8, 0x10); // Ch A envelope mode
    a.ay_reg(9, 0x0C); // Ch B fixed volume
    a.ay_reg(10, 0x0B); // Ch C fixed volume
    a.ay_reg(11, 0x00);
    a.ay_reg(12, 0x10); // Envelope period
    a.ay_reg(13, 0x0E); // Alternating continuous triangle envelope

    // Verify AY register 0 readback via port $52
    a.ld_a_n(0x00);
    a.out_n_a(0x50);
    a.in_a_n(0x52);
    a.ld_mem_a(smoke_addrs::SGM_AY_VERIFY);

    // Also drive base SN76489AN for dual-chip mix
    a.psg(0x84);
    a.psg(0x12);
    a.psg(0x95);

    // Display SGM status banner via HLE OS7
    a.call(os7_vec::MODE_1);
    a.call(os7_vec::LOAD_ASCII);
    a.vdp_set_write_addr(0x2000);
    a.ld_b_n(32);
    let cl = a.pc();
    a.ld_a_n(0xB1); // Light yellow on black
    a.out_n_a(0xBE);
    a.djnz_to(cl);

    a.vdp_set_write_addr(0x1800 + 32 * 6 + 4);
    for &ch in b"SGM 32K RAM + AY-3-8910" {
        a.ld_a_n(ch);
        a.out_n_a(0xBE);
    }

    a.vdp_reg(7, 0x01);
    a.vdp_reg(1, 0xE0);

    let main_loop = a.pc();
    let wait_nmi = a.pc();
    a.ld_a_mem(smoke_addrs::NMI_COUNT);
    a.ld_b_a();
    a.ld_a_mem(smoke_addrs::FRAME_DONE);
    a.cp_b();
    a.jp_z(wait_nmi);

    a.ld_a_b();
    a.ld_mem_a(smoke_addrs::FRAME_DONE);
    a.emit_poll_inputs();

    // Sweep AY-3-8910 Channel B period each frame
    a.ld_a_n(2);
    a.out_n_a(0x50);
    a.ld_a_mem(smoke_addrs::FRAME_DONE);
    a.add_a_n(0x40);
    a.out_n_a(0x51);
    a.jp(main_loop);

    let mut rom = a.code;
    rom.resize(8 * 1024, 0xFF);
    rom
}

/// Scenario 4 (`coleco-smoke-megacart-eeprom-120f`):
/// 128 KiB (8 × 16 KiB banks) MegaCart with `$55AA` fast header in fixed bank 7 (`$8000..=$BFFF`),
/// switching banks `0..=6` via reads from `$FFC0..=$FFC6`, executing a real I²C write & readback
/// on the `24C256` serial EEPROM (`$FFC0/$FFD0/$FFE0/$FFF0/$FF80`), verifying Cartridge SRAM
/// (`$FF50` + `$E000`), and polling Super Action 4-button controllers.
fn build_megacart_eeprom_rom() -> Vec<u8> {
    // 8 banks × 16 KiB = 128 KiB MegaCart; banks 0..=6 hold unique signature bytes at `$C000`.
    let mut rom = vec![0xFFu8; 8 * COLECO_BANK_BYTES];
    for bank in 0..7usize {
        let off = bank * COLECO_BANK_BYTES;
        rom[off] = 0x10 + (bank as u8) * 0x11; // 0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76
    }

    // Assemble boot code in fixed last bank 7 (mapped at `$8000..=$BFFF`).
    let mut a = AsmZ80::new(0x8000);
    let (start_pos, int_pos, nmi_pos) = a.emit_header(true); // $55AA fast handoff!

    let int_pc = a.pc();
    a.patch16(int_pos, int_pc);
    a.ei();
    a.reti();

    let nmi_pc = a.pc();
    a.patch16(nmi_pos, nmi_pc);
    a.push_af();
    a.in_a_n(0xBF);
    a.ld_mem_a(smoke_addrs::VDP_STATUS_LAST);
    a.ld_a_mem(smoke_addrs::NMI_COUNT);
    a.inc_a();
    a.ld_mem_a(smoke_addrs::NMI_COUNT);
    a.pop_af();
    a.retn();

    let start_pc = a.pc();
    a.patch16(start_pos, start_pc);

    // 1. Exercise MegaCart bankswitching via reads of $FFC0..=$FFC6 and XOR signatures at $C000.
    a.xor_a();
    a.ld_mem_a(smoke_addrs::MEGACART_DIGEST);
    for bank in 0..7u16 {
        a.ld_a_mem(0xFFC0 + bank); // Latch bank `bank` into $C000..$FFFF
        a.ld_a_mem(0xC000); // Read signature byte from newly switched bank
        a.ld_b_a();
        a.ld_a_mem(smoke_addrs::MEGACART_DIGEST);
        a.xor_b();
        a.ld_mem_a(smoke_addrs::MEGACART_DIGEST);
    }

    // 2. Execute full I²C 24C256 EEPROM write (`0xC7` at word address `0x0012`) + readback!
    a.emit_i2c_start();
    a.emit_i2c_write_const(0xA0); // Device write
    a.emit_i2c_write_const(0x00); // Addr hi = 0x00
    a.emit_i2c_write_const(0x12); // Addr lo = 0x12
    a.emit_i2c_write_const(0xC7); // Payload = 0xC7
    a.emit_i2c_stop();

    // Random read at 0x0012: dummy write address -> repeated START -> device read
    a.emit_i2c_start();
    a.emit_i2c_write_const(0xA0);
    a.emit_i2c_write_const(0x00);
    a.emit_i2c_write_const(0x12);
    a.emit_i2c_start();
    a.emit_i2c_write_const(0xA1); // Device read
    a.emit_i2c_read_byte_nack();
    a.ld_mem_a(smoke_addrs::EEPROM_VERIFY); // Must equal 0xC7!
    a.emit_i2c_stop();

    // 3. Verify Cartridge SRAM window (`$FF50` enable + `$E000` write/readback + disable)
    a.ld_a_n(0x01);
    a.ld_mem_a(0xFF50);
    a.ld_a_n(0x5A);
    a.ld_mem_a(0xE000);
    a.ld_a_mem(0xE000);
    a.ld_mem_a(smoke_addrs::SRAM_VERIFY);
    a.xor_a();
    a.ld_mem_a(0xFF50);

    // 4. Initialize display via OS7 and show MegaCart/EEPROM status
    a.call(os7_vec::MODE_1);
    a.call(os7_vec::LOAD_ASCII);
    a.vdp_set_write_addr(0x2000);
    a.ld_b_n(32);
    let cl = a.pc();
    a.ld_a_n(0x31); // Light green on black
    a.out_n_a(0xBE);
    a.djnz_to(cl);

    a.vdp_set_write_addr(0x1800 + 32 * 5 + 4);
    for &ch in b"MEGACART 128K + 24C256" {
        a.ld_a_n(ch);
        a.out_n_a(0xBE);
    }

    a.vdp_reg(7, 0x0C);
    a.vdp_reg(1, 0xE0);

    let main_loop = a.pc();
    let wait_nmi = a.pc();
    a.ld_a_mem(smoke_addrs::NMI_COUNT);
    a.ld_b_a();
    a.ld_a_mem(smoke_addrs::FRAME_DONE);
    a.cp_b();
    a.jp_z(wait_nmi);

    a.ld_a_b();
    a.ld_mem_a(smoke_addrs::FRAME_DONE);
    a.emit_poll_inputs();
    a.jp(main_loop);

    let bank7_off = 7 * COLECO_BANK_BYTES;
    rom[bank7_off..bank7_off + a.code.len()].copy_from_slice(&a.code);
    rom
}

/// Scenario 5 (`coleco-smoke-keypad-roller-hle-os7-180f`):
/// Sustained 180-frame Clean-Room HLE OS7 BIOS vector suite (`MODE_1`, `LOAD_ASCII`, `FILL_VRAM`,
/// `WRITE_VRAM`, `READ_VRAM`, `REFLECT_HORIZONTAL`, `INIT_TIMER`, `REQUEST_SIGNAL`, `TIME_MGR`,
/// `TEST_SIGNAL`, `SOUND_INIT`, `PLAY_IT`, `SOUND_MAN`, `PLAY_SONGS`, `POLLER`, `DECODER`,
/// `UPDATE_SPINNER`, `RAND_GEN`) + Roller/Spinner IRQ (`$801E`) + 2P 12-key keypad decoding.
fn build_keypad_roller_hle_os7_rom() -> Vec<u8> {
    let mut a = AsmZ80::new(0x8000);
    let (start_pos, int_pos, nmi_pos) = a.emit_header(false);

    // INT (Mode 1) handler: counts Roller/Spinner hardware pulses and calls OS7 UPDATE_SPINNER!
    let int_pc = a.pc();
    a.patch16(int_pos, int_pc);
    a.push_af();
    a.push_hl();
    a.call(os7_vec::UPDATE_SPINNER);
    a.ld_a_mem(smoke_addrs::SPINNER_IRQS);
    a.inc_a();
    a.ld_mem_a(smoke_addrs::SPINNER_IRQS);
    a.pop_hl();
    a.pop_af();
    a.ei();
    a.reti();

    // NMI handler: calls OS7 READ_REGISTER, TIME_MGR, SOUND_MAN, PLAY_SONGS!
    let nmi_pc = a.pc();
    a.patch16(nmi_pos, nmi_pc);
    a.push_af();
    a.push_bc();
    a.push_de();
    a.push_hl();
    a.call(os7_vec::READ_REGISTER);
    a.ld_mem_a(smoke_addrs::VDP_STATUS_LAST);
    a.call(os7_vec::TIME_MGR);
    a.call(os7_vec::SOUND_MAN);
    a.call(os7_vec::PLAY_SONGS);
    a.ld_a_mem(smoke_addrs::NMI_COUNT);
    a.inc_a();
    a.ld_mem_a(smoke_addrs::NMI_COUNT);
    a.pop_hl();
    a.pop_de();
    a.pop_bc();
    a.pop_af();
    a.retn();

    // Sound table data in ROM (Tone 1 note stream + table entry)
    let song_data_pc = a.pc();
    // OS7 Tone 1 record: ctrl=0x40 (ch 1), freq_lo=0x90, (atten=3<<4)|freq_hi=0x31, dur=20
    a.emit(&[0x40, 0x90, 0x31, 20]);
    a.emit(&[0x40, 0x60, 0x41, 20]);
    a.emit(&[0x58]); // Loop back to song_data_pc
    a.emit16(song_data_pc);

    let sound_table_pc = a.pc();
    a.emit16(song_data_pc);
    a.emit16(0x7200);

    // START_GAME
    let start_pc = a.pc();
    a.patch16(start_pos, start_pc);

    // 1. OS7 VDP init + clean-room font + FILL_VRAM color table
    a.call(os7_vec::MODE_1);
    a.call(os7_vec::LOAD_ASCII);

    // FILL_VRAM: A=0xF5 (white on light blue), HL=$2000, DE=32
    a.ld_a_n(0xF5);
    a.ld_hl_nn(0x2000);
    a.ld_de_nn(32);
    a.call(os7_vec::FILL_VRAM);

    // Test WRITE_VRAM + REFLECT_HORIZONTAL + READ_VRAM (`0x55` reflected horizontally is `0xAA`!)
    // using authentic OS7 ABIs:
    // - WRITE_VRAM: HL = RAM src, DE = VRAM dst, BC = count
    // - REFLECT_HORIZONTAL: A = table_id (0 = Sprite Pattern Table @ $3800), DE = src idx, HL = dst idx, BC = count
    // - READ_VRAM: DE = VRAM src, HL = RAM dst, BC = count
    a.ld_a_n(0x55);
    a.ld_mem_a(0x7050);
    a.ld_hl_nn(0x7050);
    a.ld_de_nn(0x3800);
    a.ld_bc_nn(8);
    a.call(os7_vec::WRITE_VRAM);

    a.ld_a_n(0); // Table 0 (Sprite Pattern Generator Table @ $3800)
    a.ld_de_nn(0); // Source pattern 0 ($3800)
    a.ld_hl_nn(1); // Destination pattern 1 ($3808)
    a.ld_bc_nn(1); // 1 pattern
    a.call(os7_vec::REFLECT_HORIZONTAL);

    a.ld_de_nn(0x3808); // VRAM src
    a.ld_hl_nn(0x7058); // RAM dst
    a.ld_bc_nn(1);
    a.call(os7_vec::READ_VRAM);
    a.ld_a_mem(0x7058);
    a.ld_mem_a(smoke_addrs::OS7_VRAM_VERIFY); // Must equal 0xAA!

    // Write banner using OS7 INIT_WRITER + WRITER
    a.ld_hl_nn(0x1800);
    a.ld_de_nn(32 * 4 + 5);
    a.call(os7_vec::INIT_WRITER);
    for &ch in b"HLE OS7 + ROLLER KEYPAD" {
        a.ld_a_n(ch);
        a.call(os7_vec::WRITER);
    }

    // 2. Initialize OS7 software repeating timer (every 15 frames)
    a.call(os7_vec::INIT_TIMER);
    a.ld_a_n(1); // repeating = true
    a.ld_hl_nn(15); // 15 VBlanks
    a.call(os7_vec::REQUEST_SIGNAL);
    a.ld_mem_a(0x7060); // Store timer signal handle

    // 3. Initialize OS7 sound table player & start song 1
    a.ld_b_n(4);
    a.ld_hl_nn(sound_table_pc);
    a.call(os7_vec::SOUND_INIT);
    a.ld_b_n(1);
    a.call(os7_vec::PLAY_IT);

    // 4. Enable display + VBlank NMI via OS7 WRITE_REGISTER, enable Z80 maskable INT for Roller!
    a.ld_b_n(7);
    a.ld_c_n(0x05);
    a.call(os7_vec::WRITE_REGISTER);
    a.ld_b_n(1);
    a.ld_c_n(0xE0);
    a.call(os7_vec::WRITE_REGISTER);
    a.ei();

    let main_loop = a.pc();
    let wait_nmi = a.pc();
    a.ld_a_mem(smoke_addrs::NMI_COUNT);
    a.ld_b_a();
    a.ld_a_mem(smoke_addrs::FRAME_DONE);
    a.cp_b();
    a.jp_z(wait_nmi);

    a.ld_a_b();
    a.ld_mem_a(smoke_addrs::FRAME_DONE);

    // Call OS7 POLLER + RAND_GEN + TEST_SIGNAL every frame!
    a.call(os7_vec::POLLER);
    a.ld_a_mem(os7_ram::JOY_1);
    a.ld_b_a();
    a.ld_a_mem(os7_ram::KEY_1);
    a.xor_b();
    a.ld_b_a();
    a.ld_a_mem(smoke_addrs::P1_INPUT_DIGEST);
    a.rlca();
    a.xor_b();
    a.ld_mem_a(smoke_addrs::P1_INPUT_DIGEST);

    a.ld_a_mem(os7_ram::JOY_2);
    a.ld_b_a();
    a.ld_a_mem(os7_ram::KEY_2);
    a.xor_b();
    a.ld_b_a();
    a.ld_a_mem(smoke_addrs::P2_INPUT_DIGEST);
    a.rlca();
    a.xor_b();
    a.ld_mem_a(smoke_addrs::P2_INPUT_DIGEST);

    a.ld_a_mem(os7_ram::KEY_1);
    a.and_n(0x0F);
    a.ld_mem_a(smoke_addrs::P1_KEY_DECODED);
    a.ld_a_mem(os7_ram::KEY_2);
    a.and_n(0x0F);
    a.ld_mem_a(smoke_addrs::P2_KEY_DECODED);

    a.call(os7_vec::RAND_GEN);
    a.ld_mem_a(smoke_addrs::OS7_RAND_LAST);

    a.ld_a_mem(0x7060);
    a.call(os7_vec::TEST_SIGNAL);
    a.or_a();
    let no_timer = a.jp_placeholder(0xCA); // JP Z
    a.ld_a_mem(smoke_addrs::OS7_TIMER_HITS);
    a.inc_a();
    a.ld_mem_a(smoke_addrs::OS7_TIMER_HITS);
    let after_timer = a.pc();
    a.patch16(no_timer, after_timer);

    // Visualize live spinner X & RNG on screen name table
    a.vdp_set_write_addr(0x1800 + 32 * 8 + 10);
    a.ld_a_mem(os7_ram::PULSE_CNT_1);
    a.and_n(0x1F);
    a.add_a_n(0x30);
    a.out_n_a(0xBE);
    a.ld_a_mem(smoke_addrs::OS7_RAND_LAST);
    a.and_n(0x1F);
    a.add_a_n(0x41);
    a.out_n_a(0xBE);

    a.jp(main_loop);

    let mut rom = a.code;
    rom.resize(8 * 1024, 0xFF);
    rom
}
