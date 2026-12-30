// SPDX-License-Identifier: MIT
//! Clean-Room Sharp X68000 / X68030 HLE IPL ROM (`$FE0000..$FFFFFF`, 128 KiB) &
//! Human68k-compatible `TRAP #15` IOCS Dispatcher (zero proprietary Sharp ROM bytes).
//!
//! When no BYO `x68k-ipl` is mounted:
//! - Reset loads `SSP = $0000FE00`, `PC = $00FF0010` (`HLE_BOOT_ENTRY_PC`).
//! - At `HLE_BOOT_ENTRY_PC`, [`handle_hle_boot`] initializes default hardware, CPU exception
//!   vectors (`$000008..$0003FF`), the 256-entry IOCS jump vector table (`$000400..$0007FF`
//!   pointing to clean-room `RTS` stubs at `$00FF0400..$00FF07FF`), and the IOCS work area
//!   (`$000800..$000FFF`), then boots FDD0 -> FDD1 -> SASI/SCSI HDD0, or displays a clean-room
//!   standby screen with embedded JIS Kanji when no media is mounted.
//! - `TRAP #15` vectors cleanly to `HLE_IOCS_ENTRY_PC` (`$00FF0200`), dispatched by
//!   [`dispatch_hle_trap15`]: if the guest/OS hooked `$000400 + n*4`, execution chains seamlessly
//!   into the guest handler and returns via `RTS -> HLE_DUMMY_RTE_PC (RTE)`; otherwise the
//!   built-in clean-room HLE IOCS routine runs immediately before executing `RTE` at `$00FF0200`.
//! - Direct `JSR` calls to original saved IOCS vectors (`$00FF0400 + n*4`) are intercepted by
//!   [`handle_hle_iocs_stub`] before executing the `RTS` at that stub address.
//!
//! When a BYO 128 KiB `x68k-ipl` (such as `buffis/x68k-testipl`) is mounted, ALL HLE entry
//! intercepts are completely bypassed and the raw BYO ROM executes natively!

use serde::{Deserialize, Serialize};
use wasmulator_cpu_m68k::{BusM68k, CpuM68kCore};

use crate::bus::X68kBus;
use crate::cgrom::jis_16x16_cgrom_offset;
use crate::dmac::csr;
use crate::profile::{X68kProfile, X68K_IPL_ROM_BYTES};
use crate::storage::SASI_SECTOR_SIZE;
use crate::video::{CYNTHIA_RAM_BYTES, TVRAM_PLANE_BYTES};

/// Clean-room HLE IPL reset entry PC (`$00FF0010`, inside `$FF0000..$FFFFFF`).
pub const HLE_BOOT_ENTRY_PC: u32 = 0x00FF_0010;
/// Clean-room HLE `TRAP #15` IOCS handler PC (`$00FF0200`, contains `RTE`).
pub const HLE_IOCS_ENTRY_PC: u32 = 0x00FF_0200;
/// Clean-room HLE standby idle loop PC (`$00FF0210`: `STOP #$2000; BRA.S -6`).
pub const HLE_IDLE_LOOP_PC: u32 = 0x00FF_0210;
/// Clean-room HLE default dummy ISR PC (`$00FF0220`: `RTE`).
pub const HLE_DUMMY_RTE_PC: u32 = 0x00FF_0220;
/// Base address of 256 per-call clean-room HLE IOCS `RTS` stubs (`$00FF0400..$00FF07FF`, stride 4).
pub const HLE_IOCS_STUB_BASE: u32 = 0x00FF_0400;
/// Exclusive end address of the 256 clean-room HLE IOCS `RTS` stubs.
pub const HLE_IOCS_STUB_END: u32 = HLE_IOCS_STUB_BASE + 256 * 4;

/// FDD boot sector load address (`$002000`).
pub const FDD_BOOT_LOAD_ADDR: u32 = 0x0000_2000;
/// SASI/SCSI HDD IPL load address (`$002400`).
pub const HDD_BOOT_LOAD_ADDR: u32 = 0x0000_2400;
/// Standard X68000 SCSI `.hds` HD IPL byte offset (`Record 1 = 0x0400`).
pub const HDF_IPL_OFFSET: u64 = 0x0400;

/// ANSI/X68000 console escape-sequence parser phase.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum EscState {
    #[default]
    Normal,
    EscSeen,
    Csi,
}

/// Stateful clean-room HLE IOCS console/cursor/mode variables (serialized in SaveStates).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HleIocsState {
    pub crt_mode: i16,
    pub text_color: u8,
    pub cursor_col: u16,
    pub cursor_row: u16,
    pub console_cols: u16,
    pub console_rows: u16,
    pub cursor_visible: bool,
    pub booted: bool,
    /// Pending Shift-JIS lead byte when printing byte-by-byte via `_B_PUTC`.
    pub pending_sjis_lead: u8,
    /// Active boot device code returned by `_BOOTINF` (`$8E`): `$90`=FDD0, `$91`=FDD1, `$80`=HDD0.
    #[serde(default)]
    pub boot_info: u32,
    /// ANSI / X68000 escape sequence parser state for `_B_PUTC` / `_B_PRINT`.
    #[serde(default)]
    pub esc_state: EscState,
    #[serde(default)]
    pub esc_params: [u16; 4],
    #[serde(default)]
    pub esc_param_count: u8,
    #[serde(default)]
    pub esc_cur_val: u16,
    #[serde(default)]
    pub esc_has_digit: bool,
    #[serde(default)]
    pub esc_private: u8,
    #[serde(default)]
    pub text_reverse: bool,
    /// Deterministic 1/100th-second uptime tick counter for `_ONTIME` (`$7F`).
    #[serde(default)]
    pub ontime_ticks: u32,
    /// Current console window bounds (`_B_CONSOL`).
    #[serde(default)]
    pub console_top: u16,
    #[serde(default)]
    pub console_bottom: u16,
}

impl Default for HleIocsState {
    fn default() -> Self {
        Self::new()
    }
}

impl HleIocsState {
    pub const fn new() -> Self {
        Self {
            crt_mode: 0x0C,
            text_color: 7,
            cursor_col: 0,
            cursor_row: 0,
            console_cols: 64,
            console_rows: 32,
            cursor_visible: false,
            booted: false,
            pending_sjis_lead: 0,
            boot_info: 0,
            esc_state: EscState::Normal,
            esc_params: [0; 4],
            esc_param_count: 0,
            esc_cur_val: 0,
            esc_has_digit: false,
            esc_private: 0,
            text_reverse: false,
            ontime_ticks: 0,
            console_top: 0,
            console_bottom: 31,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

/// Builds a deterministic 128 KiB clean-room HLE IPL ROM (`$FE0000..$FFFFFF`).
///
/// Zero proprietary bytes: contains only standard reset vectors, valid `NOP`/`RTE`/`RTS`/`STOP`
/// stubs at well-known addresses, and clean-room ROM version metadata (`$FF0008`).
pub fn build_hle_ipl_rom(profile: X68kProfile) -> Vec<u8> {
    let mut rom = vec![0xFFu8; X68K_IPL_ROM_BYTES];
    let base = 0x10000usize; // $FF0000 offset within 128 KiB ROM ($FE0000..$FFFFFF)

    // $FF0000: Initial SSP ($0000FE00)
    rom[base..base + 4].copy_from_slice(&0x0000_FE00u32.to_be_bytes());
    // $FF0004: Initial PC ($00FF0010)
    rom[base + 4..base + 8].copy_from_slice(&HLE_BOOT_ENTRY_PC.to_be_bytes());
    // $FF0008: Clean-room IPL version signature (0x10 = X68000, 0x11 = XVI, 0x13 = X68030)
    let ver: u32 = match profile {
        X68kProfile::X68000Ace => 0x1090_0101,
        X68kProfile::X68000Xvi => 0x1191_0516,
        X68kProfile::X68030 => 0x1393_0331,
    };
    rom[base + 8..base + 12].copy_from_slice(&ver.to_be_bytes());

    // $FF0010: NOP ; BRA.S $FF0010 (intercepted cleanly by HLE boot hook before execution)
    rom[base + 0x10..base + 0x14].copy_from_slice(&[0x4E, 0x71, 0x60, 0xFC]);

    // $FF0200: RTE (TRAP #15 IOCS stub; HLE handler runs before this RTE executes)
    rom[base + 0x200..base + 0x202].copy_from_slice(&[0x4E, 0x73]);

    // $FF0210: STOP #$2000 ; BRA.S -6 (clean-room standby idle loop when no boot media is inserted)
    rom[base + 0x210..base + 0x216].copy_from_slice(&[0x4E, 0x72, 0x20, 0x00, 0x60, 0xFA]);

    // $FF0220: RTE (default exception / interrupt vector stub & hooked-IOCS return trampoline)
    rom[base + 0x220..base + 0x222].copy_from_slice(&[0x4E, 0x73]);

    // Clean-room identifier string at $FF0300 (strictly neutral MIT metadata)
    let id_str = b"WASMULATOR CLEAN-ROOM X68K HLE IPL\0";
    rom[base + 0x300..base + 0x300 + id_str.len()].copy_from_slice(id_str);

    // $FF0400..$FF07FF: 256 per-call `RTS ; NOP` stubs so Human68k/software can read, hook,
    // and chain original IOCS vectors in `$000400..$0007FF` cleanly.
    for n in 0..256usize {
        let off = base + 0x400 + n * 4;
        rom[off..off + 4].copy_from_slice(&[0x4E, 0x75, 0x4E, 0x71]); // RTS ; NOP
    }

    rom
}

/// Executes the clean-room HLE IPL boot sequence when `cpu.pc() == HLE_BOOT_ENTRY_PC` and
/// no BYO IPL ROM is mounted.
pub fn handle_hle_boot(cpu: &mut CpuM68kCore, bus: &mut X68kBus) {
    // 1) Disable reset ROM overlay & initialize CPU exception vectors ($000008..$0003FF)
    bus.disable_rom_overlay();
    for vec_num in 2..256u32 {
        let addr = vec_num * 4;
        let target = if vec_num == 47 {
            // Vector 47 ($0000BC) = TRAP #15 -> HLE IOCS dispatcher
            HLE_IOCS_ENTRY_PC
        } else {
            HLE_DUMMY_RTE_PC
        };
        write_bus_u32(bus, addr, target);
    }

    // Populate standard 256-entry IOCS jump vector table ($000400..$0007FF)
    for n in 0..256u32 {
        write_bus_u32(bus, 0x0000_0400 + n * 4, HLE_IOCS_STUB_BASE + n * 4);
    }

    // Initialize standard IOCS work area fields ($000800..$000FFF)
    // $000954..$00095A: Text clipping bounds (xmin, ymin, xmax, ymax)
    bus.write16(0x0000_0954, 0);
    bus.write16(0x0000_0956, 0);
    bus.write16(0x0000_0958, 511);
    bus.write16(0x0000_095A, 511);
    // $000960: GVRAM bytes per line; $000968..$00096E: GVRAM clipping bounds
    write_bus_u32(bus, 0x0000_0960, 1024);
    bus.write16(0x0000_0968, 0);
    bus.write16(0x0000_096A, 0);
    bus.write16(0x0000_096C, 511);
    bus.write16(0x0000_096E, 511);
    // $0009E6..$0009ED: FDD drive 0..3 status table (high bit $80 = media inserted & ready)
    sync_fdd_work_area(bus);
    // $000CB8/$000CBA: calibration wait counts; $000CBC: MPU type (0 = 68000, 3 = 68030)
    bus.write16(0x0000_0CB8, 0x0040);
    bus.write16(0x0000_0CBA, 0x0040);
    let mpu_type: u8 = match bus.config.profile {
        X68kProfile::X68030 => 3,
        _ => 0,
    };
    bus.write8(0x0000_0CBC, mpu_type);

    // Initialize default peripheral interrupt vector bases (MFP=$40, IOC=$60)
    // and start standard 100 Hz MFP Timer C (4 MHz / 200 / 200, vector $45).
    bus.mfp.vr = 0x40;
    bus.io_int.vector_base = 0x60;
    bus.mfp.write_reg(0x11, 200); // TCDR = 200
    bus.mfp.write_reg(0x0E, 0x70); // TCDCR Timer C = /200 prescaler -> 100 Hz
    bus.mfp.ierb |= 1 << 5;
    bus.mfp.imrb |= 1 << 5;

    // Initialize default 512x512 16-color display & console work area ($000970..$000977)
    apply_crtmod(bus, 0x0C);
    bus.hle_iocs.booted = true;

    // 2) Try booting FDD0 (Cyl 0, Head 0, Sec 1 -> $002000)
    if bus.fdc.is_mounted(0) {
        let mut sec = [0u8; 1024];
        if let Ok(n) = bus.fdc.read_sector_chs(0, 0, 0, 1, &mut sec) {
            if n > 0 && sec[0] != 0xFF && sec[0] != 0x00 {
                write_bus_slice(bus, FDD_BOOT_LOAD_ADDR, &sec[..n]);
                bus.hle_iocs.boot_info = 0x0000_0090;
                set_cpu_d(cpu, 4, 0x0000_9070);
                set_cpu_a(cpu, 1, FDD_BOOT_LOAD_ADDR);
                set_cpu_a(cpu, 7, 0x0000_FE00);
                set_cpu_sr(cpu, 0x2000);
                set_cpu_pc(cpu, bus, FDD_BOOT_LOAD_ADDR);
                return;
            }
        }
    }

    // 3) Try booting FDD1 (Cyl 0, Head 0, Sec 1 -> $002000)
    if bus.fdc.is_mounted(1) {
        let mut sec = [0u8; 1024];
        if let Ok(n) = bus.fdc.read_sector_chs(1, 0, 0, 1, &mut sec) {
            if n > 0 && sec[0] != 0xFF && sec[0] != 0x00 {
                write_bus_slice(bus, FDD_BOOT_LOAD_ADDR, &sec[..n]);
                bus.hle_iocs.boot_info = 0x0000_0091;
                set_cpu_d(cpu, 4, 0x0000_9170);
                set_cpu_a(cpu, 1, FDD_BOOT_LOAD_ADDR);
                set_cpu_a(cpu, 7, 0x0000_FE00);
                set_cpu_sr(cpu, 0x2000);
                set_cpu_pc(cpu, bus, FDD_BOOT_LOAD_ADDR);
                return;
            }
        }
    }

    // 4) Try booting SASI/SCSI HDD0 ("X68SCSI1" -> offset 0x0400, else SASI IPL at 0x0000 -> $002400)
    if bus.hdd.is_mounted() {
        let mut hdr = [0u8; 16];
        let mut ipl = [0u8; 1024];
        let loaded = if bus.hdd.read_bytes_at(0, &mut hdr).is_ok() && &hdr[0..8] == b"X68SCSI1" {
            bus.hdd.read_bytes_at(HDF_IPL_OFFSET, &mut ipl).is_ok()
        } else {
            bus.hdd.read_bytes_at(0, &mut ipl).is_ok()
        };
        if loaded {
            write_bus_slice(bus, HDD_BOOT_LOAD_ADDR, &ipl);
            bus.hle_iocs.boot_info = 0x0000_0080;
            set_cpu_d(cpu, 4, 0x0000_8000);
            set_cpu_a(cpu, 1, HDD_BOOT_LOAD_ADDR);
            set_cpu_a(cpu, 7, 0x0000_FE00);
            set_cpu_sr(cpu, 0x2000);
            set_cpu_pc(cpu, bus, HDD_BOOT_LOAD_ADDR);
            return;
        }
    }

    // 5) No bootable media mounted: draw clean-room standby screen with JIS Kanji & park in idle loop
    bus.hle_iocs.text_color = 7;
    bus.hle_iocs.cursor_col = 4;
    bus.hle_iocs.cursor_row = 4;
    iocs_print_bytes(bus, b"WASMULATOR X68000 / X68030 HLE IPL\r\n\r\n");
    bus.hle_iocs.text_color = 5;
    bus.hle_iocs.cursor_col = 4;
    iocs_print_bytes(bus, b"    INSERT .XDF / .DIM FLOPPY OR .HDF HDD\r\n");
    bus.hle_iocs.text_color = 6;
    bus.hle_iocs.cursor_col = 4;
    iocs_print_bytes(bus, b"    JIS KANJI CGROM: \x8a\xbf\x8e\x9a OK\r\n");
    set_cpu_pc(cpu, bus, HLE_IDLE_LOOP_PC);
}

/// Dispatches `TRAP #15` at `HLE_IOCS_ENTRY_PC` (`$00FF0200`).
///
/// Returns `true` when the call was chained into a guest-hooked IOCS vector in `$000400..$0007FF`
/// (caller must NOT fall through to `RTE` at `$FF0200`), or `false` when handled directly in HLE
/// (caller executes the `RTE` at `$FF0200` immediately).
pub fn dispatch_hle_trap15(cpu: &mut CpuM68kCore, bus: &mut X68kBus) -> bool {
    let call_num = (cpu.d()[0] & 0xFF) as u8;
    let default_stub = HLE_IOCS_STUB_BASE + u32::from(call_num) * 4;
    let vec_target = read_bus_u32(bus, 0x0000_0400 + u32::from(call_num) * 4);
    if vec_target != default_stub && vec_target != 0 && (vec_target & 1) == 0 {
        // Guest OS/program hooked this IOCS vector: push HLE_DUMMY_RTE_PC (RTE) as RTS return
        // address on SSP and jump to the hooked routine!
        let new_sp = cpu.a()[7].wrapping_sub(4);
        write_bus_u32(bus, new_sp, HLE_DUMMY_RTE_PC);
        set_cpu_a(cpu, 7, new_sp);
        set_cpu_pc(cpu, bus, vec_target);
        return true;
    }
    handle_hle_iocs_call(call_num, cpu, bus, true);
    false
}

/// Handles a direct `JSR` into a clean-room HLE IOCS stub (`$00FF0400 + call_num * 4`).
/// Falls through to execute the `RTS` instruction located at that stub address.
pub fn handle_hle_iocs_stub(call_num: u8, cpu: &mut CpuM68kCore, bus: &mut X68kBus) {
    handle_hle_iocs_call(call_num, cpu, bus, false);
}

/// Backwards-compatible entry point for direct `TRAP #15` IOCS execution.
pub fn handle_hle_iocs(cpu: &mut CpuM68kCore, bus: &mut X68kBus) {
    let call_num = (cpu.d()[0] & 0xFF) as u8;
    handle_hle_iocs_call(call_num, cpu, bus, true);
}

/// Executes Sharp X68000 IOCS routine `call_num` cleanly.
fn handle_hle_iocs_call(call_num: u8, cpu: &mut CpuM68kCore, bus: &mut X68kBus, via_trap15: bool) {
    let d1 = cpu.d()[1];
    let d2 = cpu.d()[2];
    let d3 = cpu.d()[3];
    let d4 = cpu.d()[4];
    let a1 = cpu.a()[1];
    let a2 = cpu.a()[2];

    match call_num {
        // $00 _B_KEYINP: read next key from MFP USART RX (or 0 if empty)
        0x00 => {
            let code = if (bus.mfp.rsr & 0x80) != 0 {
                let sc = bus.mfp.read_reg(0x17);
                u32::from(scancode_to_keyinp(sc, &bus.mfp.prev_kbd_matrix))
            } else {
                0
            };
            set_cpu_d(cpu, 0, code);
        }
        // $01 _B_KEYSNS: check if key is waiting
        0x01 => {
            let avail = if (bus.mfp.rsr & 0x80) != 0 {
                u32::from(scancode_to_keyinp(bus.mfp.udr_rx, &bus.mfp.prev_kbd_matrix))
            } else {
                0
            };
            set_cpu_d(cpu, 0, avail);
        }
        // $02 _B_SFTSNS: shift/ctrl/opt modifier status
        0x02 => {
            let mut bits = 0u32;
            let m = &bus.mfp.prev_kbd_matrix;
            if (m[14] & (1 << 0)) != 0 {
                bits |= 0x0001; // SHIFT ($70)
            }
            if (m[14] & (1 << 1)) != 0 {
                bits |= 0x0002; // CTRL ($71)
            }
            if (m[14] & (1 << 2)) != 0 {
                bits |= 0x0004; // OPT.1 ($72)
            }
            if (m[14] & (1 << 3)) != 0 {
                bits |= 0x0008; // OPT.2 ($73)
            }
            set_cpu_d(cpu, 0, bits);
        }
        // $04 _BITSNS: read 8-bit keyboard group bitmask (group 0..=14)
        0x04 => {
            let grp = (d1 & 0x0F) as usize;
            let val = if grp < 15 {
                u32::from(bus.mfp.prev_kbd_matrix[grp])
            } else {
                0
            };
            set_cpu_d(cpu, 0, val);
        }
        // $10 _CRTMOD: set/query CRT display mode
        0x10 => {
            let prev = i32::from(bus.hle_iocs.crt_mode) as u32;
            let req = (d1 as i16) as i32;
            if req >= 0 {
                apply_crtmod(bus, (req & 0x1F) as u8);
            }
            set_cpu_d(cpu, 0, prev);
        }
        // $11 _CONTRAST: set/query contrast (0..15, -1 query, -2 default)
        0x11 => {
            let prev = u32::from(bus.sys_port.contrast & 0x0F);
            let req = d1 as i32;
            if req == -2 {
                bus.sys_port.contrast = 15;
            } else if (0..=15).contains(&req) {
                bus.sys_port.contrast = req as u8;
            }
            set_cpu_d(cpu, 0, prev);
        }
        // $13 _TPALET / $14 _TPALET2: set/query Text palette entry (0..15)
        0x13 | 0x14 => {
            let idx = (d1 & 0x0F) as usize;
            let prev = u32::from(bus.video.tpal[idx]);
            let req = d2 as i32;
            if req == -2 {
                bus.video.reset_default_text_palette();
            } else if req >= 0 {
                bus.video.tpal[idx] = (d2 & 0xFFFF) as u16;
            }
            set_cpu_d(cpu, 0, prev);
        }
        // $15 _TCOLOR: set text color mask for graphics-style text calls
        0x15 => {
            bus.hle_iocs.text_color = (d1 & 0x0F) as u8;
            set_cpu_d(cpu, 0, 0);
        }
        // $16 _FNTADR: return physical CGROM address ($F00000+) of ANK or JIS glyph
        // Input: D1.W = char code (ANK or Shift-JIS), D2.W = size (6=6x12, 8=8x16/16x16, 12=12x24/24x24)
        // Output: D0.L = CGROM address, D1.W = bytes/row - 1, D2.W = rows - 1
        0x16 => {
            let ch = (d1 & 0xFFFF) as u16;
            let sz = (d2 & 0xFFFF) as u16;
            if ch < 0x0100 {
                let c = ch as u32;
                let (addr, bw, bh) = match sz {
                    7 => (0x00F3_B000 + c * 8, 0u32, 7u32),
                    _ => (0x00F3_A000 + c * 16, 0u32, 15u32),
                };
                set_cpu_d(cpu, 0, addr);
                set_cpu_d(cpu, 1, bw);
                set_cpu_d(cpu, 2, bh);
            } else {
                let jis = wasmulator_jis_font::sjis_to_jis(ch).unwrap_or(0x2121);
                let off = jis_16x16_cgrom_offset(jis).unwrap_or(0) as u32;
                set_cpu_d(cpu, 0, 0x00F0_0000 + off);
                set_cpu_d(cpu, 1, 1); // 2 bytes/row - 1
                set_cpu_d(cpu, 2, 15); // 16 rows - 1
            }
        }
        // $19 _FNTGET: decode ANK or JIS Kanji glyph from CGROM into struct _fntbuf at A1
        0x19 => {
            let size_code = (d1 >> 16) & 0xFFFF;
            let char_code = (d1 & 0xFFFF) as u16;
            let x_dots: u16;
            let y_dots: u16;
            let mut buf = [0u8; 72];
            let byte_len: usize;

            if char_code < 0x0100 {
                let c = char_code as u8;
                match size_code {
                    7 => {
                        x_dots = 8;
                        y_dots = 8;
                        let mut g = [0u8; 8];
                        bus.cgrom.read_ank_8x8(c, &mut g);
                        buf[..8].copy_from_slice(&g);
                        byte_len = 8;
                    }
                    _ => {
                        x_dots = 8;
                        y_dots = 16;
                        let mut g = [0u8; 16];
                        bus.cgrom.read_ank_8x16(c, &mut g);
                        buf[..16].copy_from_slice(&g);
                        byte_len = 16;
                    }
                }
            } else if size_code == 12 {
                x_dots = 24;
                y_dots = 24;
                let mut g = [0u8; 72];
                bus.cgrom.read_sjis_24x24(char_code, &mut g);
                buf[..72].copy_from_slice(&g);
                byte_len = 72;
            } else {
                x_dots = 16;
                y_dots = 16;
                let mut g = [0u8; 32];
                bus.cgrom.read_sjis_16x16(char_code, &mut g);
                buf[..32].copy_from_slice(&g);
                byte_len = 32;
            }

            bus.write16(a1, x_dots);
            bus.write16(a1.wrapping_add(2), y_dots);
            write_bus_slice(bus, a1.wrapping_add(4), &buf[..byte_len]);
            set_cpu_d(cpu, 0, (u32::from(x_dots) << 16) | u32::from(y_dots));
        }
        // $1D _B_CUROFF / $1E _B_CURON / $AE _OS_CURON / $AF _OS_CUROF
        0x1D | 0xAF => {
            bus.hle_iocs.cursor_visible = false;
            set_cpu_d(cpu, 0, 0);
        }
        0x1E | 0xAE => {
            bus.hle_iocs.cursor_visible = true;
            set_cpu_d(cpu, 0, 0);
        }
        // $20 _B_PUTC: draw 1 character (ANK, ESC sequence, or Shift-JIS word) onto TVRAM
        0x20 => {
            let ch = (d1 & 0xFFFF) as u16;
            if ch >= 0x0100 {
                iocs_putc_sjis(bus, ch);
            } else {
                iocs_putc_byte(bus, ch as u8);
            }
            let pos =
                (u32::from(bus.hle_iocs.cursor_col) << 16) | u32::from(bus.hle_iocs.cursor_row);
            set_cpu_d(cpu, 0, pos);
        }
        // $21 _B_PRINT: print NUL-terminated Shift-JIS/ESC string at A1 onto TVRAM
        0x21 => {
            let mut ptr = a1;
            let mut s = [0u8; 1024];
            let mut len = 0usize;
            while len < s.len() {
                let b = bus.read8(ptr);
                if b == 0 {
                    break;
                }
                s[len] = b;
                len += 1;
                ptr = ptr.wrapping_add(1);
            }
            iocs_print_bytes(bus, &s[..len]);
            let pos =
                (u32::from(bus.hle_iocs.cursor_col) << 16) | u32::from(bus.hle_iocs.cursor_row);
            set_cpu_d(cpu, 0, pos);
        }
        // $22 _B_COLOR: set/query text foreground color (0..15)
        0x22 => {
            let prev = u32::from(bus.hle_iocs.text_color);
            if (d1 as i16) >= 0 {
                bus.hle_iocs.text_color = (d1 & 0x0F) as u8;
            }
            set_cpu_d(cpu, 0, prev);
        }
        // $23 _B_LOCATE: set/query text cursor (D1 = col, D2 = row)
        0x23 => {
            let prev =
                (u32::from(bus.hle_iocs.cursor_col) << 16) | u32::from(bus.hle_iocs.cursor_row);
            let col = d1 as i16;
            let row = d2 as i16;
            if col >= 0 && row >= 0 {
                bus.hle_iocs.cursor_col =
                    (col as u16).min(bus.hle_iocs.console_cols.saturating_sub(1));
                bus.hle_iocs.cursor_row =
                    (row as u16).min(bus.hle_iocs.console_rows.saturating_sub(1));
            }
            set_cpu_d(cpu, 0, prev);
        }
        // $24 _B_DOWN_S: cursor down (scrolling if at bottom)
        0x24 => {
            advance_newline(bus);
            set_cpu_d(cpu, 0, 0);
        }
        // $25 _B_UP_S: cursor up
        0x25 => {
            bus.hle_iocs.cursor_row = bus.hle_iocs.cursor_row.saturating_sub(1);
            set_cpu_d(cpu, 0, 0);
        }
        // $26 _B_UP: cursor up by D1 rows
        0x26 => {
            let n = (d1 as u16).max(1);
            bus.hle_iocs.cursor_row = bus.hle_iocs.cursor_row.saturating_sub(n);
            set_cpu_d(cpu, 0, 0);
        }
        // $27 _B_DOWN: cursor down by D1 rows
        0x27 => {
            let n = (d1 as u16).max(1);
            bus.hle_iocs.cursor_row =
                (bus.hle_iocs.cursor_row + n).min(bus.hle_iocs.console_rows.saturating_sub(1));
            set_cpu_d(cpu, 0, 0);
        }
        // $28 _B_RIGHT: cursor right by D1 cols
        0x28 => {
            let n = (d1 as u16).max(1);
            bus.hle_iocs.cursor_col =
                (bus.hle_iocs.cursor_col + n).min(bus.hle_iocs.console_cols.saturating_sub(1));
            set_cpu_d(cpu, 0, 0);
        }
        // $29 _B_LEFT: cursor left by D1 cols
        0x29 => {
            let n = (d1 as u16).max(1);
            bus.hle_iocs.cursor_col = bus.hle_iocs.cursor_col.saturating_sub(n);
            set_cpu_d(cpu, 0, 0);
        }
        // $2A _B_CLR_ST: clear TVRAM (0=cursor->end, 1=start->cursor, 2=all)
        0x2A => {
            let mode = (d1 & 0xFFFF) as u16;
            if mode == 2 || (bus.hle_iocs.cursor_col == 0 && bus.hle_iocs.cursor_row == 0) {
                bus.video.tvram.fill(0);
                bus.hle_iocs.cursor_col = 0;
                bus.hle_iocs.cursor_row = 0;
            } else {
                clear_tvram_region(bus, mode);
            }
            set_cpu_d(cpu, 0, 0);
        }
        // $2B _B_ERA_ST: erase current line (0=cursor->EOL, 1=BOL->cursor, 2=whole line)
        0x2B => {
            clear_tvram_line(bus, (d1 & 0xFFFF) as u16);
            set_cpu_d(cpu, 0, 0);
        }
        // $2E _B_CONSOL: set text console window (D1 = (x<<16)|y, D2 = (w<<16)|h)
        0x2E => {
            let prev_xy = u32::from(bus.hle_iocs.console_top);
            let prev_wh =
                (u32::from(bus.hle_iocs.console_cols) << 16) | u32::from(bus.hle_iocs.console_rows);
            let top = (d1 & 0xFFFF) as u16;
            let cols = ((d2 >> 16) & 0xFFFF) as u16;
            let rows = (d2 & 0xFFFF) as u16;
            if cols > 0 && cols <= 128 {
                bus.hle_iocs.console_cols = cols;
            }
            if rows > 0 && rows <= 64 {
                bus.hle_iocs.console_top = top.min(63);
                bus.hle_iocs.console_rows = rows;
                bus.hle_iocs.console_bottom = (top + rows).saturating_sub(1).min(63);
            }
            sync_console_work_area(bus);
            set_cpu_d(cpu, 1, prev_xy);
            set_cpu_d(cpu, 2, prev_wh);
            set_cpu_d(cpu, 0, 0);
        }
        // $2F _B_PUTMES: draw colored string A1 at (D2, D3) with color/attr D1, width D4+1
        0x2F => {
            let fg_color = (d1 & 0x03) as u8;
            let color = if (d1 & 0x08) != 0 {
                if fg_color == 0 {
                    7
                } else {
                    fg_color
                }
            } else if (d1 & 0x0F) == 0 {
                7
            } else {
                (d1 & 0x07) as u8
            };
            let reverse = (d1 & 0x08) != 0;
            let mut col = (d2 as u16).min(bus.hle_iocs.console_cols.saturating_sub(1));
            let row = (d3 as u16).min(bus.hle_iocs.console_rows.saturating_sub(1));
            let max_cols = ((d4 & 0xFFFF) as usize).saturating_add(1).min(128);
            let mut ptr = a1;
            let mut drawn = 0usize;
            while drawn < max_cols && col < bus.hle_iocs.console_cols {
                let b = bus.read8(ptr);
                if b == 0 {
                    break;
                }
                ptr = ptr.wrapping_add(1);
                if is_sjis_lead(b) && drawn + 1 < max_cols && col + 1 < bus.hle_iocs.console_cols {
                    let b2 = bus.read8(ptr);
                    if b2 == 0 {
                        break;
                    }
                    ptr = ptr.wrapping_add(1);
                    let mut glyph = [0u8; 32];
                    bus.cgrom
                        .read_sjis_16x16((u16::from(b) << 8) | u16::from(b2), &mut glyph);
                    if reverse {
                        for g in &mut glyph {
                            *g = !*g;
                        }
                    }
                    blit_tvram_16x16(bus, usize::from(col), usize::from(row), &glyph, color);
                    col += 2;
                    drawn += 2;
                } else {
                    let mut glyph = [0u8; 16];
                    bus.cgrom.read_ank_8x16(b, &mut glyph);
                    if reverse {
                        for g in &mut glyph {
                            *g = !*g;
                        }
                    }
                    blit_tvram_8x16(bus, usize::from(col), usize::from(row), &glyph, color);
                    col += 1;
                    drawn += 1;
                }
            }
            set_cpu_d(cpu, 0, u32::from(col));
        }
        // $3B _JOYGET: read active-low joypad state from i8255 PPI Port A (0) or B (1)
        0x3B => {
            let port = (d1 & 1) as usize;
            let val = bus.ppi.read_joypad(port);
            set_cpu_d(cpu, 0, u32::from(val));
        }
        // $45 _B_WRITE: write sectors to FDD (`$90xx..$93xx`) or SASI/SCSI HDD (`$80xx..$8Fxx`)
        0x45 => {
            let res = iocs_disk_io(bus, (d1 & 0xFFFF) as u16, d2, d3, a1, true);
            set_cpu_d(cpu, 0, res);
        }
        // $46 _B_READ: read sectors from FDD (`$90xx..$93xx`) or SASI/SCSI HDD (`$80xx..$8Fxx`)
        0x46 => {
            let res = iocs_disk_io(bus, (d1 & 0xFFFF) as u16, d2, d3, a1, false);
            set_cpu_d(cpu, 0, res);
        }
        // $40 _B_SEEK / $41 _B_VERIFY / $42 _B_READDI / $47 _B_RECALI / $4A _B_READID / $4F _B_EJECT
        0x40..=0x43 | 0x47 | 0x4A | 0x4F => {
            set_cpu_d(cpu, 0, 0);
        }
        // $44 _B_DRVSNS: sense FDC ST3 drive status
        0x44 => {
            sync_fdd_work_area(bus);
            let pda = ((d1 >> 8) & 0xFF) as u8;
            let ready = if (pda & 0xFC) == 0x90 {
                bus.fdc.is_mounted(usize::from(pda & 3))
            } else if (pda & 0xF0) == 0x80 {
                bus.hdd.is_mounted()
            } else {
                false
            };
            set_cpu_d(cpu, 0, if ready { 0x20 } else { 0x00 });
        }
        // $4E _B_DRVCHK: check/control drive status (mode D2: 0=status, 8=eject check, 1..7/9=ctrl)
        0x4E => {
            sync_fdd_work_area(bus);
            let pda = ((d1 >> 8) & 0xFF) as u8;
            let mode = (d2 & 0xFFFF) as u16;
            let ready = if (pda & 0xFC) == 0x90 {
                bus.fdc.is_mounted(usize::from(pda & 3))
            } else if (pda & 0xF0) == 0x80 {
                bus.hdd.is_mounted()
            } else {
                false
            };
            let ret = match mode {
                0 => {
                    // Bit 1 = media inserted, Bit 2 = not ready
                    if ready {
                        0x02
                    } else {
                        0x04
                    }
                }
                8 => {
                    // Media-change check: positive (1) = unchanged, 0 = unknown/not ready
                    if ready {
                        0x01
                    } else {
                        0x00
                    }
                }
                _ => {
                    // Eject lock/unlock/LED/extended OS queries: 0 = OK when ready
                    if ready {
                        0x00
                    } else {
                        0x04
                    }
                }
            };
            set_cpu_d(cpu, 0, ret);
        }
        // $51 _DATEBCD: binary date -> BCD
        0x51 => {
            let dow = (d1 >> 16) & 0x07;
            let yr = ((d1 >> 9) & 0x7F) as u8;
            let mo = ((d1 >> 5) & 0x0F) as u8;
            let dy = (d1 & 0x1F) as u8;
            let bcd = (dow << 24)
                | (u32::from(bin_to_bcd(yr)) << 16)
                | (u32::from(bin_to_bcd(mo)) << 8)
                | u32::from(bin_to_bcd(dy));
            set_cpu_d(cpu, 0, bcd);
        }
        // $53 _TIMEBCD: binary time -> BCD
        0x53 => {
            let hr = ((d1 >> 16) & 0x1F) as u8;
            let mn = ((d1 >> 8) & 0x3F) as u8;
            let sc = (d1 & 0x3F) as u8;
            let bcd = (u32::from(bin_to_bcd(hr)) << 16)
                | (u32::from(bin_to_bcd(mn)) << 8)
                | u32::from(bin_to_bcd(sc));
            set_cpu_d(cpu, 0, bcd);
        }
        // $54 _BINDATEGET / $55 _DATEBIN / $56 _TIMEGET / $57 _TIMEBIN
        0x54 => set_cpu_d(cpu, 0, bus.rtc.iocs_bindate()),
        0x55 => {
            // BCD date (dow<<24 | yy<<16 | mm<<8 | dd) -> binary (dow<<16 | yy<<9 | mm<<5 | dd)
            let dow = (d1 >> 24) & 0x07;
            let yr = u32::from(bcd_to_bin(((d1 >> 16) & 0xFF) as u8));
            let mo = u32::from(bcd_to_bin(((d1 >> 8) & 0xFF) as u8));
            let dy = u32::from(bcd_to_bin((d1 & 0xFF) as u8));
            set_cpu_d(cpu, 0, (dow << 16) | (yr << 9) | (mo << 5) | dy);
        }
        0x56 => set_cpu_d(cpu, 0, bus.rtc.iocs_time_bcd()),
        0x57 => {
            // BCD time (hh<<16 | mm<<8 | ss) -> binary (hh<<16 | mm<<8 | ss)
            let hr = u32::from(bcd_to_bin(((d1 >> 16) & 0xFF) as u8));
            let mn = u32::from(bcd_to_bin(((d1 >> 8) & 0xFF) as u8));
            let sc = u32::from(bcd_to_bin((d1 & 0xFF) as u8));
            set_cpu_d(cpu, 0, (hr << 16) | (mn << 8) | sc);
        }
        // $60 _ADPCMOUT: start MSM6258 ADPCM playback via HD63450 DMAC Ch3
        0x60 => {
            let rate = ((d1 >> 8) & 0xFF) as u8;
            let pan = (d1 & 0x03) as u8;
            let len = d2.min(0xFFFF) as u16;
            start_hle_adpcm(bus, a1, len, rate, pan, 0, 0);
            set_cpu_d(cpu, 0, 0);
        }
        // $62 _ADPCMAOT (array chain) / $64 _ADPCMLOT (linked array chain)
        0x62 | 0x64 => {
            let rate = ((d1 >> 8) & 0xFF) as u8;
            let pan = (d1 & 0x03) as u8;
            let chain_mode = if call_num == 0x62 { 2 } else { 3 };
            let count = if call_num == 0x62 {
                (d2 & 0xFFFF) as u16
            } else {
                0
            };
            start_hle_adpcm(bus, a1, count, rate, pan, chain_mode, a1);
            set_cpu_d(cpu, 0, 0);
        }
        // $66 _ADPCMSNS: query ADPCM busy status
        0x66 => {
            let busy = if bus.dmac.channels[3].is_active() {
                0x02
            } else {
                0x00
            };
            set_cpu_d(cpu, 0, busy);
        }
        // $67 _ADPCMMOD: 0 = stop, 1 = pause, 2 = resume
        0x67 => {
            match d1 & 0xFFFF {
                0 => {
                    bus.dmac.channels[3].csr &= !csr::ACT;
                    bus.audio.adpcm.write_command(0x01);
                }
                1 => {
                    bus.dmac.channels[3].ccr |= 0x20; // HLT
                }
                2 => {
                    bus.dmac.channels[3].ccr &= !0x20;
                }
                _ => {}
            }
            set_cpu_d(cpu, 0, 0);
        }
        // $68 _OPMSET: write YM2151 register D1.B = val D2.B
        0x68 => {
            bus.audio.write_opm_addr((d1 & 0xFF) as u8);
            bus.audio.write_opm_data((d2 & 0xFF) as u8);
            bus.mfp.set_opm_irq(bus.audio.opm_irq_active());
            set_cpu_d(cpu, 0, 0);
        }
        // $69 _OPMSNS: read YM2151 status
        0x69 => {
            set_cpu_d(cpu, 0, u32::from(bus.audio.read_opm_status()));
        }
        // $6A _OPMINTST: register YM2151 OPM IRQ callback on MFP channel 3 (vector $43)
        0x6A => {
            if a1 != 0 {
                write_bus_u32(bus, 0x43 * 4, a1);
                bus.mfp.ierb |= 1 << 3;
                bus.mfp.imrb |= 1 << 3;
            } else {
                bus.mfp.ierb &= !(1 << 3);
                bus.mfp.imrb &= !(1 << 3);
                write_bus_u32(bus, 0x43 * 4, HLE_DUMMY_RTE_PC);
            }
            set_cpu_d(cpu, 0, 0);
        }
        // $6B _TIMERDST: register MFP Timer D callback (vector $44)
        0x6B => {
            if a1 != 0 {
                let prescale = ((d1 >> 8) & 0x07) as u8;
                let count = (d1 & 0xFF) as u8;
                write_bus_u32(bus, 0x44 * 4, a1);
                bus.mfp.write_reg(0x0E, bus.mfp.tcdcr & 0xF0);
                bus.mfp.write_reg(0x12, count);
                bus.mfp
                    .write_reg(0x0E, (bus.mfp.tcdcr & 0xF0) | (prescale & 0x07));
                bus.mfp.ierb |= 1 << 4;
                bus.mfp.imrb |= 1 << 4;
            } else {
                bus.mfp.ierb &= !(1 << 4);
                bus.mfp.imrb &= !(1 << 4);
                bus.mfp.write_reg(0x0E, bus.mfp.tcdcr & 0xF0);
            }
            set_cpu_d(cpu, 0, 0);
        }
        // $6C _VDISPST: register V-BLANK / V-DISP callback on MFP Timer A (vector $4D)
        0x6C => {
            if a1 != 0 {
                let vdisp_edge = (d1 & 0x0100) != 0;
                let count = (d1 & 0xFF) as u8;
                write_bus_u32(bus, 0x4D * 4, a1);
                // Configure MFP AER bit 4 (0 = falling edge V-BLANK, 1 = rising edge V-DISP)
                if vdisp_edge {
                    bus.mfp.aer |= 1 << 4;
                } else {
                    bus.mfp.aer &= !(1 << 4);
                }
                // Stop Timer A, load count directly into TADR, start Event Count Mode (0x08)
                bus.mfp.write_reg(0x0C, 0x00);
                bus.mfp.write_reg(0x0F, count);
                bus.mfp.write_reg(0x0C, 0x08);
                bus.mfp.iera |= 1 << 5;
                bus.mfp.imra |= 1 << 5;
            } else {
                bus.mfp.iera &= !(1 << 5);
                bus.mfp.imra &= !(1 << 5);
                bus.mfp.write_reg(0x0C, 0x00);
                write_bus_u32(bus, 0x4D * 4, HLE_DUMMY_RTE_PC);
            }
            set_cpu_d(cpu, 0, 0);
        }
        // $6D _CRTCRAS: register CRTC R09 raster compare callback on MFP GPIP6 (vector $4E)
        0x6D => {
            if a1 != 0 {
                bus.video.crtc_regs[9] = (d1 & 0x03FF) as u16;
                write_bus_u32(bus, 0x4E * 4, a1);
                bus.mfp.aer &= !(1 << 6); // Active-low /CIRQ falling edge
                bus.mfp.iera |= 1 << 6;
                bus.mfp.imra |= 1 << 6;
            } else {
                bus.mfp.iera &= !(1 << 6);
                bus.mfp.imra &= !(1 << 6);
                bus.video.crtc_regs[9] = 0;
                write_bus_u32(bus, 0x4E * 4, HLE_DUMMY_RTE_PC);
            }
            set_cpu_d(cpu, 0, 0);
        }
        // $6E _HSYNCST: register H-SYNC callback on MFP GPIP7 (vector $4F)
        0x6E => {
            if a1 != 0 {
                write_bus_u32(bus, 0x4F * 4, a1);
                bus.mfp.iera |= 1 << 7;
                bus.mfp.imra |= 1 << 7;
            } else {
                bus.mfp.iera &= !(1 << 7);
                bus.mfp.imra &= !(1 << 7);
                write_bus_u32(bus, 0x4F * 4, HLE_DUMMY_RTE_PC);
            }
            set_cpu_d(cpu, 0, 0);
        }
        // $74 _MS_GETDT: read relative mouse delta & buttons `(dx<<24)|(dy<<16)|(left<<8)|right`
        0x74 => {
            let (dx, dy, left, right) = bus.scc.take_mouse_delta();
            let packed = (u32::from(dx as u8) << 24)
                | (u32::from(dy as u8) << 16)
                | (if left { 0xFF00 } else { 0 })
                | (if right { 0x00FF } else { 0 });
            set_cpu_d(cpu, 0, packed);
        }
        // $7F _ONTIME: deterministic 1/100th-second ticks since boot
        0x7F => {
            set_cpu_d(cpu, 0, bus.hle_iocs.ontime_ticks);
            set_cpu_d(cpu, 1, 0);
        }
        // $80 _B_INTVCS: set CPU vector ($00..$FF) or IOCS vector ($100..$1FF) to A1, return prev
        0x80 => {
            let idx = d1 & 0x01FF;
            let vec_addr = idx * 4;
            let prev = read_bus_u32(bus, vec_addr);
            write_bus_u32(bus, vec_addr, a1);
            set_cpu_d(cpu, 0, prev);
        }
        // $81 _B_SUPER: switch between User and Supervisor mode cleanly
        0x81 => {
            if via_trap15 {
                let frame_len: u32 = match cpu {
                    CpuM68kCore::Mc68000(_) => 6,
                    CpuM68kCore::Mc68030(_) => 8,
                };
                let ssp = cpu.a()[7];
                let saved_sr = bus.read16(ssp);
                if a1 == 0 {
                    // Enter Supervisor mode from User mode (return old SSP, or 0 if already super)
                    if (saved_sr & 0x2000) != 0 {
                        set_cpu_d(cpu, 0, 0);
                    } else {
                        let old_ssp = ssp.wrapping_add(frame_len);
                        let usp = get_cpu_usp(cpu);
                        let new_ssp = usp.wrapping_sub(frame_len);
                        let mut frame = [0u8; 8];
                        read_bus_slice(bus, ssp, &mut frame[..frame_len as usize]);
                        let next_sr = saved_sr | 0x2000;
                        frame[0] = (next_sr >> 8) as u8;
                        frame[1] = next_sr as u8;
                        write_bus_slice(bus, new_ssp, &frame[..frame_len as usize]);
                        set_cpu_a(cpu, 7, new_ssp);
                        set_cpu_d(cpu, 0, old_ssp);
                    }
                } else {
                    // Return to User mode restoring SSP = A1
                    let new_usp = ssp.wrapping_add(frame_len);
                    let new_ssp = a1.wrapping_sub(frame_len);
                    let mut frame = [0u8; 8];
                    read_bus_slice(bus, ssp, &mut frame[..frame_len as usize]);
                    let next_sr = saved_sr & !0x2000;
                    frame[0] = (next_sr >> 8) as u8;
                    frame[1] = next_sr as u8;
                    write_bus_slice(bus, new_ssp, &frame[..frame_len as usize]);
                    set_cpu_usp(cpu, new_usp);
                    set_cpu_a(cpu, 7, new_ssp);
                    set_cpu_d(cpu, 0, 0);
                }
            } else {
                set_cpu_d(cpu, 0, 0);
            }
        }
        // $82 _B_BPEEK / $83 _B_WPEEK / $84 _B_LPEEK
        0x82 => {
            let v = u32::from(bus.read8(a1));
            let _ = bus.take_bus_error();
            set_cpu_d(cpu, 0, v);
            set_cpu_a(cpu, 1, a1.wrapping_add(1));
        }
        0x83 => {
            let v = u32::from(bus.read16(a1 & !1));
            let _ = bus.take_bus_error();
            set_cpu_d(cpu, 0, v);
            set_cpu_a(cpu, 1, a1.wrapping_add(2));
        }
        0x84 => {
            let v = read_bus_u32(bus, a1 & !1);
            let _ = bus.take_bus_error();
            set_cpu_d(cpu, 0, v);
            set_cpu_a(cpu, 1, a1.wrapping_add(4));
        }
        // $85 _B_MEMSTR: copy D1 bytes from A1 -> A2
        0x85 => {
            let count = d1.min(1024 * 1024);
            for i in 0..count {
                let b = bus.read8(a1.wrapping_add(i));
                bus.write8(a2.wrapping_add(i), b);
            }
            let _ = bus.take_bus_error();
            set_cpu_a(cpu, 1, a1.wrapping_add(count));
            set_cpu_a(cpu, 2, a2.wrapping_add(count));
            set_cpu_d(cpu, 0, 0);
        }
        // $86 _B_BPOKE / $87 _B_WPOKE / $88 _B_LPOKE
        0x86 => {
            bus.write8(a1, d1 as u8);
            let _ = bus.take_bus_error();
            set_cpu_a(cpu, 1, a1.wrapping_add(1));
            set_cpu_d(cpu, 0, 0);
        }
        0x87 => {
            bus.write16(a1 & !1, d1 as u16);
            let _ = bus.take_bus_error();
            set_cpu_a(cpu, 1, a1.wrapping_add(2));
            set_cpu_d(cpu, 0, 0);
        }
        0x88 => {
            write_bus_u32(bus, a1 & !1, d1);
            let _ = bus.take_bus_error();
            set_cpu_a(cpu, 1, a1.wrapping_add(4));
            set_cpu_d(cpu, 0, 0);
        }
        // $89 _B_MEMSET: copy D1 bytes from A2 -> A1
        0x89 => {
            let count = d1.min(1024 * 1024);
            for i in 0..count {
                let b = bus.read8(a2.wrapping_add(i));
                bus.write8(a1.wrapping_add(i), b);
            }
            let _ = bus.take_bus_error();
            set_cpu_a(cpu, 1, a1.wrapping_add(count));
            set_cpu_a(cpu, 2, a2.wrapping_add(count));
            set_cpu_d(cpu, 0, 0);
        }
        // $8E _BOOTINF: return boot device PDA (`$90`=FDD0, `$91`=FDD1, `$80`=SASI HDD0)
        0x8E => {
            set_cpu_d(cpu, 0, bus.hle_iocs.boot_info);
        }
        // $8F _ROMVER (and legacy alias $AC): return clean-room HLE ROM version (BCD YYMMDD)
        0x8F | 0xAC => {
            let ver = u32::from_be_bytes([
                bus.ipl_rom[0x10008],
                bus.ipl_rom[0x10009],
                bus.ipl_rom[0x1000A],
                bus.ipl_rom[0x1000B],
            ]);
            set_cpu_d(cpu, 0, ver);
        }
        // $90 _G_CLR_ON: clear GVRAM and enable graphic display
        0x90 => {
            bus.video.gvram.fill(0);
            bus.video.vicon_r2 |= 0x001F;
            set_cpu_d(cpu, 0, 0);
        }
        // $94 _GPALET: set/query Graphic palette entry (0..255)
        0x94 => {
            let idx = (d1 & 0xFF) as usize;
            let prev = u32::from(bus.video.gpal[idx]);
            let req = d2 as i32;
            if req == -2 {
                bus.video.gpal.fill(0);
            } else if req >= 0 {
                bus.video.gpal[idx] = (d2 & 0xFFFF) as u16;
            }
            set_cpu_d(cpu, 0, prev);
        }
        // $C0 _SP_INIT: initialize Cynthia sprites & BG
        0xC0 => {
            for spr in &mut bus.video.sprites {
                spr.x = 0;
                spr.y = 0;
                spr.attr = 0;
                spr.prio = 0;
            }
            bus.video.bg_ctrl &= !0x0200;
            set_cpu_d(cpu, 0, 0);
        }
        // $C1 _SP_ON: enable Cynthia sprite display
        0xC1 => {
            bus.video.bg_ctrl |= 0x0200;
            bus.video.vicon_r2 |= 0x0040;
            set_cpu_d(cpu, 0, 0);
        }
        // $C2 _SP_OFF: disable Cynthia sprite display
        0xC2 => {
            bus.video.bg_ctrl &= !0x0200;
            set_cpu_d(cpu, 0, 0);
        }
        // $C3 _SP_CGCLR: clear 16x16 PCG pattern D1 (0..255)
        0xC3 => {
            let code = (d1 & 0xFF) as usize;
            let off = code * 128;
            if off + 128 <= CYNTHIA_RAM_BYTES {
                bus.video.cynthia_ram[off..off + 128].fill(0);
            }
            set_cpu_d(cpu, 0, 0);
        }
        // $C4 _SP_DEFCG: define PCG pattern D1 from A1 (D2=0: 8x8 32B, D2=1: 16x16 128B)
        0xC4 => {
            let code = (d1 & 0xFF) as usize;
            let size = if (d2 & 1) == 0 { 32usize } else { 128usize };
            let off = (code * size) & (CYNTHIA_RAM_BYTES - 1);
            let mut tmp = [0u8; 128];
            read_bus_slice(bus, a1, &mut tmp[..size]);
            if off + size <= CYNTHIA_RAM_BYTES {
                bus.video.cynthia_ram[off..off + size].copy_from_slice(&tmp[..size]);
            }
            set_cpu_d(cpu, 0, 0);
        }
        // $C6 _SP_REGST: set sprite D1 (0..127) registers X=D2, Y=D3, Attr=D4, Prio=D5
        0xC6 => {
            let idx = (d1 & 0x7F) as usize;
            let d5 = cpu.d()[5];
            let spr = &mut bus.video.sprites[idx];
            spr.x = (d2 & 0x03FF) as u16;
            spr.y = (d3 & 0x03FF) as u16;
            spr.attr = (d4 & 0xFFFF) as u16;
            spr.prio = (d5 & 0x0003) as u16;
            set_cpu_d(cpu, 0, 0);
        }
        // $C7 _SP_REGGT: query sprite D1 registers
        0xC7 => {
            let idx = (d1 & 0x7F) as usize;
            let spr = bus.video.sprites[idx];
            set_cpu_d(cpu, 2, u32::from(spr.x));
            set_cpu_d(cpu, 3, u32::from(spr.y));
            set_cpu_d(cpu, 4, u32::from(spr.attr));
            set_cpu_d(cpu, 5, u32::from(spr.prio));
            set_cpu_d(cpu, 0, 0);
        }
        // $C8 _BGCTRLST: configure BG0 (D1=0) or BG1 (D1=1) area=D2, disp=D3
        0xC8 => {
            let bg = (d1 & 1) as u16;
            let area = (d2 & 3) as u16;
            let disp = (d3 & 1) as u16;
            if bg == 0 {
                bus.video.bg_ctrl = (bus.video.bg_ctrl & !0x0007) | (area << 1) | disp;
            } else {
                bus.video.bg_ctrl = (bus.video.bg_ctrl & !0x0038) | (area << 4) | (disp << 3);
            }
            set_cpu_d(cpu, 0, 0);
        }
        // $CA _BGTEXTCL: fill BG text area D1 (0/1) with tile word D2
        0xCA => {
            let base = if (d1 & 1) == 0 {
                0x4000usize
            } else {
                0x6000usize
            };
            let [hi, lo] = ((d2 & 0xFFFF) as u16).to_be_bytes();
            for chunk in bus.video.cynthia_ram[base..base + 0x2000].chunks_exact_mut(2) {
                chunk[0] = hi;
                chunk[1] = lo;
            }
            set_cpu_d(cpu, 0, 0);
        }
        // $CB _BGTEXTST: write BG tile word D4 to area D1 at (D2, D3)
        0xCB => {
            let base = if (d1 & 1) == 0 {
                0x4000usize
            } else {
                0x6000usize
            };
            let x = (d2 & 63) as usize;
            let y = (d3 & 63) as usize;
            let off = base + (y * 64 + x) * 2;
            let [hi, lo] = ((d4 & 0xFFFF) as u16).to_be_bytes();
            bus.video.cynthia_ram[off] = hi;
            bus.video.cynthia_ram[off + 1] = lo;
            set_cpu_d(cpu, 0, 0);
        }
        // $CD _BGSCRLST: set BG0/BG1 scroll (D1 = bg, D2 = x, D3 = y)
        0xCD => {
            let bg = (d1 & 1) as usize;
            bus.video.bg_scroll_x[bg] = (d2 & 0x03FF) as u16;
            bus.video.bg_scroll_y[bg] = (d3 & 0x03FF) as u16;
            set_cpu_d(cpu, 0, 0);
        }
        // Safe fallback for auxiliary IOCS calls
        _ => {
            set_cpu_d(cpu, 0, 0);
        }
    }
}

/// Programs CRTC + Vicon cleanly for IOCS `_CRTMOD(mode)`.
fn apply_crtmod(bus: &mut X68kBus, mode: u8) {
    let m = mode & 0x1F;
    bus.hle_iocs.crt_mode = i16::from(m);

    // Select resolution & GVRAM depth per standard Sharp X68000 _CRTMOD table:
    //  0..3:  1024x1024 (16c)
    //  4..7:  512x512 15kHz / 31kHz
    //  8..11: 512x512 256c / 65536c
    //  12:    512x512 16c 31kHz (standard Human68k graphics+text mode)
    //  14:    512x512 256c 31kHz
    //  15:    512x512 65536c 31kHz
    //  16:    768x512 16c text-priority 31kHz
    //  17..19: 256x256 modes (31kHz scan-doubled)
    let (h_start, h_end, v_end, r20, vicon_r0, cols, rows) = match m {
        0 | 1 => (0x0011, 0x0051, 0x0228, 0x0415, 0x0004, 64, 32),
        2 | 3 => (0x0006, 0x0026, 0x0228, 0x0410, 0x0004, 32, 16),
        4 | 5 => (0x0011, 0x0051, 0x0228, 0x0015, 0x0000, 64, 32),
        6 | 7 => (0x0006, 0x0026, 0x0228, 0x0010, 0x0000, 32, 16),
        8 | 9 => (0x0011, 0x0051, 0x0228, 0x0115, 0x0001, 64, 32),
        10 | 11 => (0x0006, 0x0026, 0x0228, 0x0110, 0x0001, 32, 16),
        13 => (0x0011, 0x0051, 0x0228, 0x0315, 0x0003, 64, 32),
        14 | 15 => (0x0006, 0x0026, 0x0228, 0x0310, 0x0003, 32, 16),
        16 => (0x001B, 0x007B, 0x0228, 0x0016, 0x0000, 96, 32),
        17 => (0x0006, 0x0026, 0x0228, 0x0010, 0x0000, 32, 16),
        18 => (0x0006, 0x0026, 0x0228, 0x0110, 0x0001, 32, 16),
        19 => (0x0006, 0x0026, 0x0228, 0x0310, 0x0003, 32, 16),
        _ => (0x0011, 0x0051, 0x0228, 0x0015, 0x0000, 64, 32), // Mode 12 ($0C) compatible 512x512 16c
    };

    let crtc_vals: [u16; 21] = [
        0x005B, 0x0009, h_start, h_end, 0x0237, 0x0005, 0x0028, v_end, 0x001B, 0x0000, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, r20,
    ];
    for (i, &val) in crtc_vals.iter().enumerate() {
        bus.video.crtc_regs[i] = val;
    }
    bus.video.vicon_r0 = vicon_r0;
    bus.video.vicon_r1 = 0x06E4; // SP > TX > GR
    bus.video.vicon_r2 = 0x0021; // Text ON (bit 5) + GP0 ON (bit 0)
                                 // Configure Cynthia Sprite/BG resolution to match CRTC mode (256px uses 8x8 BG tiles!)
    bus.video.bg_ctrl = 0x0000;
    if cols <= 32 {
        bus.video.sp_htotal = 0x0025;
        bus.video.sp_hdisp = 0x0004;
        bus.video.sp_vdisp = 0x0028;
        bus.video.sp_res = 0x0010; // 31kHz 256x256 -> 8x8 BG tiles
    } else if cols >= 96 {
        bus.video.sp_htotal = 0x0089;
        bus.video.sp_hdisp = 0x001B;
        bus.video.sp_vdisp = 0x0028;
        bus.video.sp_res = 0x0016; // 31kHz 768x512
    } else {
        bus.video.sp_htotal = 0x005B;
        bus.video.sp_hdisp = 0x0011;
        bus.video.sp_vdisp = 0x0028;
        bus.video.sp_res = 0x0015; // 31kHz 512x512 -> 16x16 BG tiles
    }
    bus.video.update_active_geometry();

    bus.hle_iocs.console_cols = cols;
    bus.hle_iocs.console_rows = rows;
    bus.hle_iocs.console_top = 0;
    bus.hle_iocs.console_bottom = rows.saturating_sub(1);
    bus.hle_iocs.cursor_col = 0;
    bus.hle_iocs.cursor_row = 0;
    sync_console_work_area(bus);
}

/// Synchronizes standard X68000 IOCS console work area (`$000970..$000977`).
#[inline]
fn sync_console_work_area(bus: &mut X68kBus) {
    bus.write16(0x0000_0970, bus.hle_iocs.console_cols.saturating_sub(1));
    bus.write16(0x0000_0972, bus.hle_iocs.console_rows.saturating_sub(1));
    bus.write16(0x0000_0974, bus.hle_iocs.cursor_col);
    bus.write16(0x0000_0976, bus.hle_iocs.cursor_row);
}

/// Synchronizes standard X68000 IOCS FDD drive status work area (`$0009E6..$0009ED`).
#[inline]
fn sync_fdd_work_area(bus: &mut X68kBus) {
    for drive in 0..4usize {
        let stat: u16 = if bus.fdc.is_mounted(drive) {
            0x8000 // Bit 7 of high byte = media inserted & ready (2HD)
        } else {
            0x0000
        };
        bus.write16(0x0000_09E6 + (drive as u32) * 2, stat);
    }
}

#[inline]
const fn bin_to_bcd(v: u8) -> u8 {
    let clamped = if v > 99 { 99 } else { v };
    ((clamped / 10) << 4) | (clamped % 10)
}

#[inline]
const fn bcd_to_bin(v: u8) -> u8 {
    ((v >> 4) & 0x0F)
        .saturating_mul(10)
        .saturating_add(v & 0x0F)
}

/// Starts OKI MSM6258 ADPCM playback via HD63450 DMAC Channel 3.
fn start_hle_adpcm(
    bus: &mut X68kBus,
    addr: u32,
    count: u16,
    rate: u8,
    pan: u8,
    chain_mode: u8,
    bar: u32,
) {
    // Map X68k IOCS rate (0=3.9kHz, 1=5.2kHz, 2=7.8kHz, 3=10.4kHz, 4=15.6kHz) to PPI Port C + OPM CT2
    let (clk_4mhz, div_bits) = match rate {
        0 => (true, 0x00u8),
        1 => (true, 0x04u8),
        2 => (true, 0x08u8),
        3 => (false, 0x04u8),
        _ => (false, 0x08u8),
    };
    let pan_bits = match pan & 3 {
        0 => 0x03u8, // mute both (active-low bits 1..0)
        1 => 0x02u8, // L only
        2 => 0x01u8, // R only
        _ => 0x00u8, // L+R
    };
    let port_c = (bus.ppi.port_c & 0xF0) | div_bits | pan_bits;
    bus.ppi.port_c = port_c;
    bus.audio.adpcm.set_clock(if clk_4mhz {
        wasmulator_sound_opm::Msm6258Clock::Clk4Mhz
    } else {
        wasmulator_sound_opm::Msm6258Clock::Clk8Mhz
    });
    bus.audio.adpcm.set_x68k_ppi_port_c(port_c);
    bus.audio.adpcm.write_command(0x01); // Reset
    bus.audio.adpcm.write_command(0x02); // Play

    let ch = &mut bus.dmac.channels[3];
    ch.csr = 0x00;
    ch.cer = 0x00;
    ch.ocr = 0x32 | ((chain_mode & 0x03) << 2); // Mem->Dev, 8-bit, external req
    ch.scr = 0x04; // MAR++
    ch.dar = 0x00E9_2003;
    if chain_mode >= 2 {
        ch.mar = 0;
        ch.mtc = 0;
        ch.bar = bar;
        ch.btc = count;
    } else {
        ch.mar = addr;
        ch.mtc = count;
    }
    ch.ccr = 0x80; // STR
    ch.csr = csr::ACT;
}

/// Executes IOCS `_B_READ` (`write == false`) or `_B_WRITE` (`write == true`) for both FDD and SASI/SCSI HDD.
fn iocs_disk_io(
    bus: &mut X68kBus,
    pda_mode: u16,
    sector_addr: u32,
    byte_len: u32,
    buf_addr: u32,
    is_write: bool,
) -> u32 {
    if byte_len == 0 {
        return 0;
    }
    let pda = (pda_mode >> 8) as u8;
    // Allow full-disk reads (up to 4 MiB) so large multi-track game loads never truncate.
    let total_bytes = (byte_len as usize).min(4 * 1024 * 1024);

    if (pda & 0xFC) == 0x90 {
        // Floppy Drive 0..=3: sector_addr = (N << 24) | (C << 16) | (H << 8) | R
        let drive = usize::from(pda & 0x03);
        let n_code = ((sector_addr >> 24) & 0xFF) as u8;
        let mut cyl = ((sector_addr >> 16) & 0xFF) as u8;
        let mut head = ((sector_addr >> 8) & 0xFF) as u8;
        let mut sec_r = (sector_addr & 0xFF) as u8;
        let sec_size = (128usize << (n_code.min(4) as usize)).min(1024);
        let max_sec: u8 = if sec_size >= 1024 {
            8
        } else if sec_size == 512 {
            15
        } else {
            16
        };
        let mut done = 0usize;
        let mut tmp = [0u8; 1024];

        while done < total_bytes {
            let chunk = (total_bytes - done).min(sec_size);
            if is_write {
                read_bus_slice(bus, buf_addr.wrapping_add(done as u32), &mut tmp[..chunk]);
                if bus
                    .fdc
                    .write_sector_chs(drive, cyl, head, sec_r, &tmp[..sec_size])
                    .is_err()
                {
                    return 0x7000_0000;
                }
            } else {
                if bus
                    .fdc
                    .read_sector_chs(drive, cyl, head, sec_r, &mut tmp[..sec_size])
                    .is_err()
                {
                    return 0x7000_0000;
                }
                write_bus_slice(bus, buf_addr.wrapping_add(done as u32), &tmp[..chunk]);
            }
            done += chunk;
            sec_r = sec_r.wrapping_add(1);
            if sec_r > max_sec {
                sec_r = 1;
                head ^= 1;
                if head == 0 {
                    cyl = cyl.wrapping_add(1);
                }
            }
        }
        0
    } else if (pda & 0xF0) == 0x80 {
        // SASI / SCSI HDD Drive 0: sector_addr = 21-bit 256-byte LBA!
        let byte_offset = u64::from(sector_addr & 0x001F_FFFF) * (SASI_SECTOR_SIZE as u64);
        let mut buf = vec![0u8; total_bytes];
        if is_write {
            read_bus_slice(bus, buf_addr, &mut buf);
            if bus.hdd.write_bytes_at(byte_offset, &buf).is_err() {
                return 0x7000_0000;
            }
        } else {
            if bus.hdd.read_bytes_at(byte_offset, &mut buf).is_err() {
                return 0x7000_0000;
            }
            write_bus_slice(bus, buf_addr, &buf);
        }
        0
    } else {
        0x7000_0000
    }
}

/// Prints a Shift-JIS / ANSI-ESC byte slice to TVRAM using the active CGROM (`jis-font` or BYO).
fn iocs_print_bytes(bus: &mut X68kBus, bytes: &[u8]) {
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if bus.hle_iocs.esc_state == EscState::Normal
            && bus.hle_iocs.pending_sjis_lead == 0
            && is_sjis_lead(b)
            && i + 1 < bytes.len()
        {
            let sjis = (u16::from(b) << 8) | u16::from(bytes[i + 1]);
            iocs_putc_sjis(bus, sjis);
            i += 2;
        } else {
            iocs_putc_byte(bus, b);
            i += 1;
        }
    }
}

#[inline]
const fn is_sjis_lead(b: u8) -> bool {
    (b >= 0x81 && b <= 0x9F) || (b >= 0xE0 && b <= 0xEF)
}

fn iocs_putc_byte(bus: &mut X68kBus, b: u8) {
    // Handle ANSI / X68000 console ESC sequences cleanly!
    match bus.hle_iocs.esc_state {
        EscState::EscSeen => {
            if b == b'[' {
                bus.hle_iocs.esc_state = EscState::Csi;
                bus.hle_iocs.esc_params = [0; 4];
                bus.hle_iocs.esc_param_count = 0;
                bus.hle_iocs.esc_cur_val = 0;
                bus.hle_iocs.esc_has_digit = false;
                bus.hle_iocs.esc_private = 0;
                return;
            } else if b == b'*' {
                bus.hle_iocs.esc_state = EscState::Normal;
                bus.video.tvram.fill(0);
                bus.hle_iocs.cursor_col = 0;
                bus.hle_iocs.cursor_row = 0;
                return;
            } else {
                bus.hle_iocs.esc_state = EscState::Normal;
                return;
            }
        }
        EscState::Csi => {
            if b.is_ascii_digit() {
                bus.hle_iocs.esc_cur_val = bus
                    .hle_iocs
                    .esc_cur_val
                    .saturating_mul(10)
                    .saturating_add(u16::from(b - b'0'));
                bus.hle_iocs.esc_has_digit = true;
                return;
            } else if b == b';' {
                let idx = usize::from(bus.hle_iocs.esc_param_count);
                if idx < 4 {
                    bus.hle_iocs.esc_params[idx] = bus.hle_iocs.esc_cur_val;
                    bus.hle_iocs.esc_param_count += 1;
                }
                bus.hle_iocs.esc_cur_val = 0;
                bus.hle_iocs.esc_has_digit = false;
                return;
            } else if b == b'>' || b == b'?' || b == b'=' {
                bus.hle_iocs.esc_private = b;
                return;
            } else {
                if bus.hle_iocs.esc_has_digit || bus.hle_iocs.esc_param_count > 0 {
                    let idx = usize::from(bus.hle_iocs.esc_param_count);
                    if idx < 4 {
                        bus.hle_iocs.esc_params[idx] = bus.hle_iocs.esc_cur_val;
                        bus.hle_iocs.esc_param_count += 1;
                    }
                }
                execute_csi_sequence(bus, b);
                bus.hle_iocs.esc_state = EscState::Normal;
                return;
            }
        }
        EscState::Normal => {}
    }

    if bus.hle_iocs.pending_sjis_lead != 0 {
        let sjis = (u16::from(bus.hle_iocs.pending_sjis_lead) << 8) | u16::from(b);
        bus.hle_iocs.pending_sjis_lead = 0;
        iocs_putc_sjis(bus, sjis);
        return;
    }
    if b == 0x1B {
        bus.hle_iocs.esc_state = EscState::EscSeen;
        return;
    }
    if is_sjis_lead(b) {
        bus.hle_iocs.pending_sjis_lead = b;
        return;
    }
    match b {
        0x07 => {} // BEL
        0x08 => {
            bus.hle_iocs.cursor_col = bus.hle_iocs.cursor_col.saturating_sub(1);
        }
        b'\t' => {
            bus.hle_iocs.cursor_col = ((bus.hle_iocs.cursor_col + 8) & !7)
                .min(bus.hle_iocs.console_cols.saturating_sub(1));
        }
        b'\n' => advance_newline(bus),
        0x0B => {
            // VT / Home cursor on X68000 console
            bus.hle_iocs.cursor_col = 0;
            bus.hle_iocs.cursor_row = 0;
        }
        0x0C | 0x1A => {
            // FF / SUB: Clear screen & home cursor (standard Human68k / X68000 console)
            bus.video.tvram.fill(0);
            bus.hle_iocs.cursor_col = 0;
            bus.hle_iocs.cursor_row = 0;
        }
        b'\r' => bus.hle_iocs.cursor_col = 0,
        _ => {
            let mut glyph = [0u8; 16];
            bus.cgrom.read_ank_8x16(b, &mut glyph);
            if bus.hle_iocs.text_reverse {
                for g in &mut glyph {
                    *g = !*g;
                }
            }
            blit_tvram_8x16(
                bus,
                usize::from(bus.hle_iocs.cursor_col),
                usize::from(bus.hle_iocs.cursor_row),
                &glyph,
                bus.hle_iocs.text_color,
            );
            bus.hle_iocs.cursor_col += 1;
            if bus.hle_iocs.cursor_col >= bus.hle_iocs.console_cols {
                bus.hle_iocs.cursor_col = 0;
                advance_newline(bus);
            }
        }
    }
}

fn execute_csi_sequence(bus: &mut X68kBus, cmd: u8) {
    let p0 = bus.hle_iocs.esc_params[0];
    let p1 = bus.hle_iocs.esc_params[1];
    let count = usize::from(bus.hle_iocs.esc_param_count);

    match cmd {
        b'H' | b'f' => {
            // Cursor position (1-based row;col)
            let row = p0.saturating_sub(1);
            let col = p1.saturating_sub(1);
            bus.hle_iocs.cursor_row = row.min(bus.hle_iocs.console_rows.saturating_sub(1));
            bus.hle_iocs.cursor_col = col.min(bus.hle_iocs.console_cols.saturating_sub(1));
        }
        b'A' => {
            bus.hle_iocs.cursor_row = bus.hle_iocs.cursor_row.saturating_sub(p0.max(1));
        }
        b'B' => {
            bus.hle_iocs.cursor_row = (bus.hle_iocs.cursor_row + p0.max(1))
                .min(bus.hle_iocs.console_rows.saturating_sub(1));
        }
        b'C' => {
            bus.hle_iocs.cursor_col = (bus.hle_iocs.cursor_col + p0.max(1))
                .min(bus.hle_iocs.console_cols.saturating_sub(1));
        }
        b'D' => {
            bus.hle_iocs.cursor_col = bus.hle_iocs.cursor_col.saturating_sub(p0.max(1));
        }
        b'J' => {
            if p0 == 2 {
                bus.video.tvram.fill(0);
                bus.hle_iocs.cursor_col = 0;
                bus.hle_iocs.cursor_row = 0;
            } else {
                clear_tvram_region(bus, p0);
            }
        }
        b'K' => {
            clear_tvram_line(bus, p0);
        }
        b'm' => {
            let n = count.max(1);
            for i in 0..n {
                let code = if count == 0 {
                    0
                } else {
                    bus.hle_iocs.esc_params[i]
                };
                match code {
                    0 => {
                        bus.hle_iocs.text_reverse = false;
                        bus.hle_iocs.text_color = 7;
                    }
                    1 => bus.hle_iocs.text_color = 7,
                    7 => bus.hle_iocs.text_reverse = true,
                    30..=37 => {
                        const ANSI_TO_X68K: [u8; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
                        bus.hle_iocs.text_color = ANSI_TO_X68K[(code - 30) as usize];
                    }
                    40 => bus.hle_iocs.text_reverse = false,
                    41..=47 => {
                        const ANSI_TO_X68K: [u8; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
                        bus.hle_iocs.text_reverse = true;
                        bus.hle_iocs.text_color = ANSI_TO_X68K[(code - 40) as usize];
                    }
                    _ => {}
                }
            }
        }
        b'l' if bus.hle_iocs.esc_private == b'>' && p0 == 5 => {
            bus.hle_iocs.cursor_visible = false;
        }
        b'h' if bus.hle_iocs.esc_private == b'>' && p0 == 5 => {
            bus.hle_iocs.cursor_visible = true;
        }
        _ => {}
    }
}

fn iocs_putc_sjis(bus: &mut X68kBus, sjis: u16) {
    if bus.hle_iocs.cursor_col + 2 > bus.hle_iocs.console_cols {
        bus.hle_iocs.cursor_col = 0;
        advance_newline(bus);
    }
    let mut glyph = [0u8; 32];
    bus.cgrom.read_sjis_16x16(sjis, &mut glyph);
    if bus.hle_iocs.text_reverse {
        for g in &mut glyph {
            *g = !*g;
        }
    }
    blit_tvram_16x16(
        bus,
        usize::from(bus.hle_iocs.cursor_col),
        usize::from(bus.hle_iocs.cursor_row),
        &glyph,
        bus.hle_iocs.text_color,
    );
    bus.hle_iocs.cursor_col += 2;
    if bus.hle_iocs.cursor_col >= bus.hle_iocs.console_cols {
        bus.hle_iocs.cursor_col = 0;
        advance_newline(bus);
    }
}

fn advance_newline(bus: &mut X68kBus) {
    if bus.hle_iocs.cursor_row + 1 < bus.hle_iocs.console_rows {
        bus.hle_iocs.cursor_row += 1;
    } else {
        // Scroll TVRAM up by 16 scanlines across all 4 planes
        let shift_bytes = 16 * 128;
        let visible_bytes = usize::from(bus.hle_iocs.console_rows) * 16 * 128;
        for plane in 0..4usize {
            let base = plane * TVRAM_PLANE_BYTES;
            bus.video
                .tvram
                .copy_within(base + shift_bytes..base + visible_bytes, base);
            bus.video.tvram[base + visible_bytes - shift_bytes..base + visible_bytes].fill(0);
        }
    }
}

fn clear_tvram_line(bus: &mut X68kBus, mode: u16) {
    let row = usize::from(bus.hle_iocs.cursor_row);
    let col = usize::from(bus.hle_iocs.cursor_col);
    let cols = usize::from(bus.hle_iocs.console_cols).min(128);
    let (start_c, end_c) = match mode {
        0 => (col, cols),
        1 => (0, (col + 1).min(cols)),
        _ => (0, cols),
    };
    let base_y = row * 16;
    if base_y + 16 > 1024 || start_c >= end_c {
        return;
    }
    for dy in 0..16usize {
        let row_off = (base_y + dy) * 128;
        for plane in 0..4usize {
            let base = plane * TVRAM_PLANE_BYTES + row_off;
            bus.video.tvram[base + start_c..base + end_c].fill(0);
        }
    }
}

fn clear_tvram_region(bus: &mut X68kBus, mode: u16) {
    let cur_row = bus.hle_iocs.cursor_row;
    let total_rows = bus.hle_iocs.console_rows;
    match mode {
        0 => {
            clear_tvram_line(bus, 0);
            for r in (cur_row + 1)..total_rows {
                let base_y = usize::from(r) * 16;
                for plane in 0..4usize {
                    let base = plane * TVRAM_PLANE_BYTES + base_y * 128;
                    bus.video.tvram[base..base + 16 * 128].fill(0);
                }
            }
        }
        1 => {
            for r in 0..cur_row {
                let base_y = usize::from(r) * 16;
                for plane in 0..4usize {
                    let base = plane * TVRAM_PLANE_BYTES + base_y * 128;
                    bus.video.tvram[base..base + 16 * 128].fill(0);
                }
            }
            clear_tvram_line(bus, 1);
        }
        _ => {
            bus.video.tvram.fill(0);
        }
    }
}

fn blit_tvram_8x16(bus: &mut X68kBus, col: usize, row: usize, glyph: &[u8; 16], color: u8) {
    let base_y = row * 16;
    if col >= 128 || base_y + 16 > 1024 {
        return;
    }
    for (dy, &bits) in glyph.iter().enumerate() {
        let off = (base_y + dy) * 128 + col;
        for plane in 0..4usize {
            let idx = plane * TVRAM_PLANE_BYTES + off;
            if ((color >> plane) & 1) != 0 {
                bus.video.tvram[idx] = bits;
            } else {
                bus.video.tvram[idx] = 0;
            }
        }
    }
}

fn blit_tvram_16x16(bus: &mut X68kBus, col: usize, row: usize, glyph: &[u8; 32], color: u8) {
    let base_y = row * 16;
    if col + 1 >= 128 || base_y + 16 > 1024 {
        return;
    }
    for dy in 0..16usize {
        let left = glyph[dy * 2];
        let right = glyph[dy * 2 + 1];
        let off = (base_y + dy) * 128 + col;
        for plane in 0..4usize {
            let idx = plane * TVRAM_PLANE_BYTES + off;
            if ((color >> plane) & 1) != 0 {
                bus.video.tvram[idx] = left;
                bus.video.tvram[idx + 1] = right;
            } else {
                bus.video.tvram[idx] = 0;
                bus.video.tvram[idx + 1] = 0;
            }
        }
    }
}

/// Converts a raw X68000 keyboard make scancode (`$01..=$73`) into IOCS `_B_KEYINP` `(sc<<8)|ascii`.
fn scancode_to_keyinp(sc: u8, matrix: &[u8; 16]) -> u16 {
    if (sc & 0x80) != 0 {
        return 0; // Ignore break codes
    }
    let shifted = (matrix[14] & 1) != 0;
    let ascii: u8 = match sc {
        0x01 => 0x1B, // ESC
        0x02..=0x0A => b'0' + (sc - 1),
        0x0B => b'0',
        0x0F => 0x08, // BS
        0x10 => 0x09, // TAB
        0x11 => {
            if shifted {
                b'Q'
            } else {
                b'q'
            }
        }
        0x12 => {
            if shifted {
                b'W'
            } else {
                b'w'
            }
        }
        0x13 => {
            if shifted {
                b'E'
            } else {
                b'e'
            }
        }
        0x14 => {
            if shifted {
                b'R'
            } else {
                b'r'
            }
        }
        0x15 => {
            if shifted {
                b'T'
            } else {
                b't'
            }
        }
        0x16 => {
            if shifted {
                b'Y'
            } else {
                b'y'
            }
        }
        0x17 => {
            if shifted {
                b'U'
            } else {
                b'u'
            }
        }
        0x18 => {
            if shifted {
                b'I'
            } else {
                b'i'
            }
        }
        0x19 => {
            if shifted {
                b'O'
            } else {
                b'o'
            }
        }
        0x1A => {
            if shifted {
                b'P'
            } else {
                b'p'
            }
        }
        0x1D => b'\r', // Return
        0x1E => {
            if shifted {
                b'A'
            } else {
                b'a'
            }
        }
        0x1F => {
            if shifted {
                b'S'
            } else {
                b's'
            }
        }
        0x20 => {
            if shifted {
                b'D'
            } else {
                b'd'
            }
        }
        0x21 => {
            if shifted {
                b'F'
            } else {
                b'f'
            }
        }
        0x22 => {
            if shifted {
                b'G'
            } else {
                b'g'
            }
        }
        0x23 => {
            if shifted {
                b'H'
            } else {
                b'h'
            }
        }
        0x24 => {
            if shifted {
                b'J'
            } else {
                b'j'
            }
        }
        0x25 => {
            if shifted {
                b'K'
            } else {
                b'k'
            }
        }
        0x26 => {
            if shifted {
                b'L'
            } else {
                b'l'
            }
        }
        0x2A => {
            if shifted {
                b'Z'
            } else {
                b'z'
            }
        }
        0x2B => {
            if shifted {
                b'X'
            } else {
                b'x'
            }
        }
        0x2C => {
            if shifted {
                b'C'
            } else {
                b'c'
            }
        }
        0x2D => {
            if shifted {
                b'V'
            } else {
                b'v'
            }
        }
        0x2E => {
            if shifted {
                b'B'
            } else {
                b'b'
            }
        }
        0x2F => {
            if shifted {
                b'N'
            } else {
                b'n'
            }
        }
        0x30 => {
            if shifted {
                b'M'
            } else {
                b'm'
            }
        }
        0x35 => b' ',
        _ => 0,
    };
    (u16::from(sc) << 8) | u16::from(ascii)
}

// ---- Clean CPU & Bus Helpers ----

#[inline]
fn set_cpu_d(cpu: &mut CpuM68kCore, reg: usize, val: u32) {
    match cpu {
        CpuM68kCore::Mc68000(c) => c.d[reg] = val,
        CpuM68kCore::Mc68030(c) => c.d[reg] = val,
    }
}

#[inline]
fn set_cpu_a(cpu: &mut CpuM68kCore, reg: usize, val: u32) {
    match cpu {
        CpuM68kCore::Mc68000(c) => {
            c.a[reg] = val;
            if reg == 7 {
                c.sync_stack_pointers();
            }
        }
        CpuM68kCore::Mc68030(c) => {
            c.a[reg] = val;
            if reg == 7 {
                c.sync_stack_pointers();
            }
        }
    }
}

#[inline]
fn set_cpu_sr(cpu: &mut CpuM68kCore, sr: u16) {
    match cpu {
        CpuM68kCore::Mc68000(c) => c.set_sr(sr),
        CpuM68kCore::Mc68030(c) => c.set_sr(sr),
    }
}

#[inline]
fn get_cpu_usp(cpu: &CpuM68kCore) -> u32 {
    match cpu {
        CpuM68kCore::Mc68000(c) => c.usp(),
        CpuM68kCore::Mc68030(c) => c.usp(),
    }
}

#[inline]
fn set_cpu_usp(cpu: &mut CpuM68kCore, val: u32) {
    match cpu {
        CpuM68kCore::Mc68000(c) => c.set_usp(val),
        CpuM68kCore::Mc68030(c) => c.set_usp(val),
    }
}

#[inline]
fn set_cpu_pc(cpu: &mut CpuM68kCore, bus: &mut X68kBus, pc: u32) {
    match cpu {
        CpuM68kCore::Mc68000(c) => {
            let _ = c.set_pc_and_prefetch(bus, pc);
        }
        CpuM68kCore::Mc68030(c) => {
            let _ = c.set_pc_and_prefetch(bus, pc);
        }
    }
}

#[inline]
fn write_bus_u32(bus: &mut X68kBus, addr: u32, val: u32) {
    bus.write16(addr, (val >> 16) as u16);
    bus.write16(addr.wrapping_add(2), val as u16);
}

#[inline]
fn read_bus_u32(bus: &mut X68kBus, addr: u32) -> u32 {
    let hi = u32::from(bus.read16(addr));
    let lo = u32::from(bus.read16(addr.wrapping_add(2)));
    (hi << 16) | lo
}

#[inline]
fn write_bus_slice(bus: &mut X68kBus, addr: u32, data: &[u8]) {
    for (i, &b) in data.iter().enumerate() {
        bus.write8(addr.wrapping_add(i as u32), b);
    }
}

#[inline]
fn read_bus_slice(bus: &mut X68kBus, addr: u32, out: &mut [u8]) {
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = bus.read8(addr.wrapping_add(i as u32));
    }
}
