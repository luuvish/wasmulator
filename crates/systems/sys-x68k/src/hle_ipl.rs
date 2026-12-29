// SPDX-License-Identifier: MIT
//! Clean-Room Sharp X68000 / X68030 HLE IPL ROM (`$FE0000..$FFFFFF`, 128 KiB) &
//! Human68k-compatible `TRAP #15` IOCS Dispatcher (zero proprietary Sharp ROM bytes).
//!
//! When no BYO `x68k-ipl` is mounted:
//! - Reset loads `SSP = $0000FE00`, `PC = $00FF0010` (`HLE_BOOT_ENTRY_PC`).
//! - At `HLE_BOOT_ENTRY_PC`, [`handle_hle_boot`] initializes default hardware & vectors,
//!   boots FDD0 -> FDD1 -> SASI/SCSI HDD0 (`"X68SCSI1"` HD IPL at `0x0400` -> `$002400`),
//!   or displays a clean-room standby screen with embedded JIS Kanji when no media is mounted.
//! - `TRAP #15` vectors cleanly to `HLE_IOCS_ENTRY_PC` (`$00FF0200`), intercepted by
//!   [`handle_hle_iocs`] before executing the `RTE` at `$00FF0200`.
//!
//! When a BYO 128 KiB `x68k-ipl` (such as `buffis/x68k-testipl`) is mounted, BOTH HLE entry
//! intercepts are completely bypassed and the raw BYO ROM executes natively!

use serde::{Deserialize, Serialize};
use wasmulator_cpu_m68k::{BusM68k, CpuM68kCore};

use crate::bus::X68kBus;
use crate::profile::{X68kProfile, X68K_IPL_ROM_BYTES};
use crate::storage::SASI_SECTOR_SIZE;
use crate::video::TVRAM_PLANE_BYTES;

/// Clean-room HLE IPL reset entry PC (`$00FF0010`, inside `$FF0000..$FFFFFF`).
pub const HLE_BOOT_ENTRY_PC: u32 = 0x00FF_0010;
/// Clean-room HLE `TRAP #15` IOCS handler PC (`$00FF0200`, contains `RTE`).
pub const HLE_IOCS_ENTRY_PC: u32 = 0x00FF_0200;
/// Clean-room HLE standby idle loop PC (`$00FF0210`: `STOP #$2000; BRA.S -6`).
pub const HLE_IDLE_LOOP_PC: u32 = 0x00FF_0210;
/// Clean-room HLE default dummy ISR PC (`$00FF0220`: `RTE`).
pub const HLE_DUMMY_RTE_PC: u32 = 0x00FF_0220;

/// FDD boot sector load address (`$002000`).
pub const FDD_BOOT_LOAD_ADDR: u32 = 0x0000_2000;
/// SASI/SCSI HDD IPL load address (`$002400`).
pub const HDD_BOOT_LOAD_ADDR: u32 = 0x0000_2400;
/// Standard X68000 HDF HD IPL byte offset (`Record 1 = 0x0400`).
pub const HDF_IPL_OFFSET: u64 = 0x0400;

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
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

/// Builds a deterministic 128 KiB clean-room HLE IPL ROM (`$FE0000..$FFFFFF`).
///
/// Zero proprietary bytes: contains only standard reset vectors, valid `NOP`/`RTE`/`STOP`
/// stubs at well-known addresses, and clean-room ROM version metadata (`$FF0008`).
pub fn build_hle_ipl_rom(profile: X68kProfile) -> Vec<u8> {
    let mut rom = vec![0xFFu8; X68K_IPL_ROM_BYTES];
    let base = 0x10000usize; // $FF0000 offset within 128 KiB ROM ($FE0000..$FFFFFF)

    // $FF0000: Initial SSP ($0000FE00)
    rom[base..base + 4].copy_from_slice(&0x0000_FE00u32.to_be_bytes());
    // $FF0004: Initial PC ($00FF0010)
    rom[base + 4..base + 8].copy_from_slice(&HLE_BOOT_ENTRY_PC.to_be_bytes());
    // $FF0008: Clean-room IPL version signature (0x10 = X68000, 0x13 = X68030)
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

    // $FF0220: RTE (default exception / interrupt vector stub)
    rom[base + 0x220..base + 0x222].copy_from_slice(&[0x4E, 0x73]);

    // Clean-room identifier string at $FF0300 (strictly neutral MIT metadata)
    let id_str = b"WASMULATOR CLEAN-ROOM X68K HLE IPL\0";
    rom[base + 0x300..base + 0x300 + id_str.len()].copy_from_slice(id_str);

    rom
}

/// Executes the clean-room HLE IPL boot sequence when `cpu.pc() == HLE_BOOT_ENTRY_PC` and
/// no BYO IPL ROM is mounted.
pub fn handle_hle_boot(cpu: &mut CpuM68kCore, bus: &mut X68kBus) {
    // 1) Disable reset ROM overlay & set up clean exception vectors in low RAM ($000008..$0003FF)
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

    // Also initialize standard IOCS work area pointers & default 512x512 16-color display
    apply_crtmod(bus, 0x0C);
    bus.hle_iocs.booted = true;

    // 2) Try booting FDD0 (Cyl 0, Head 0, Sec 1 -> $002000)
    if bus.fdc.is_mounted(0) {
        let mut sec = [0u8; 1024];
        if let Ok(n) = bus.fdc.read_sector_chs(0, 0, 0, 1, &mut sec) {
            if n > 0 {
                write_bus_slice(bus, FDD_BOOT_LOAD_ADDR, &sec[..n]);
                set_cpu_d(cpu, 4, 0x0000_9070);
                set_cpu_a(cpu, 1, FDD_BOOT_LOAD_ADDR);
                set_cpu_a(cpu, 7, 0x0000_FE00);
                set_cpu_pc(cpu, bus, FDD_BOOT_LOAD_ADDR);
                return;
            }
        }
    }

    // 3) Try booting FDD1 (Cyl 0, Head 0, Sec 1 -> $002000)
    if bus.fdc.is_mounted(1) {
        let mut sec = [0u8; 1024];
        if let Ok(n) = bus.fdc.read_sector_chs(1, 0, 0, 1, &mut sec) {
            if n > 0 {
                write_bus_slice(bus, FDD_BOOT_LOAD_ADDR, &sec[..n]);
                set_cpu_d(cpu, 4, 0x0000_9170);
                set_cpu_a(cpu, 1, FDD_BOOT_LOAD_ADDR);
                set_cpu_a(cpu, 7, 0x0000_FE00);
                set_cpu_pc(cpu, bus, FDD_BOOT_LOAD_ADDR);
                return;
            }
        }
    }

    // 4) Try booting SASI/SCSI HDD0 ("X68SCSI1" header -> HD IPL at offset 0x0400 -> $002400)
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
            set_cpu_d(cpu, 4, 0x0000_8000);
            set_cpu_a(cpu, 1, HDD_BOOT_LOAD_ADDR);
            set_cpu_a(cpu, 7, 0x0000_FE00);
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
    // Shift-JIS: "ディスクを挿入してください" (Insert Disk)
    iocs_print_bytes(bus, b"    INSERT .XDF / .DIM FLOPPY OR .HDF HDD\r\n");
    bus.hle_iocs.text_color = 6;
    bus.hle_iocs.cursor_col = 4;
    iocs_print_bytes(bus, b"    JIS KANJI CGROM: \x8a\xbf\x8e\x9a OK\r\n");
    set_cpu_pc(cpu, bus, HLE_IDLE_LOOP_PC);
}

/// Handles a Sharp X68000 `TRAP #15` IOCS call when `cpu.pc() == HLE_IOCS_ENTRY_PC` (and no BYO IPL).
/// Returns immediately so the `RTE` instruction at `$FF0200` pops SR/PC cleanly back to the caller.
pub fn handle_hle_iocs(cpu: &mut CpuM68kCore, bus: &mut X68kBus) {
    let call_num = (cpu.d()[0] & 0xFF) as u8;
    let d1 = cpu.d()[1];
    let d2 = cpu.d()[2];
    let d3 = cpu.d()[3];
    let a1 = cpu.a()[1];

    match call_num {
        // $00 _B_KEYINP: read next key from MFP USART RX if available
        0x00 => {
            let code = if (bus.mfp.rsr & 0x80) != 0 {
                u32::from(bus.mfp.read_reg(0x17))
            } else {
                0
            };
            set_cpu_d(cpu, 0, code);
        }
        // $01 _B_KEYSNS: check if key is waiting
        0x01 => {
            let avail = if (bus.mfp.rsr & 0x80) != 0 {
                u32::from(bus.mfp.udr_rx) | 0x0100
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
        // $10 _CRTMOD: set/query CRT display mode
        0x10 => {
            let prev = i32::from(bus.hle_iocs.crt_mode) as u32;
            let req = (d1 as i16) as i32;
            if req >= 0 {
                apply_crtmod(bus, req as u8);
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
        // $1D _B_CUROFF / $1E _B_CURON
        0x1D => {
            bus.hle_iocs.cursor_visible = false;
            set_cpu_d(cpu, 0, 0);
        }
        0x1E => {
            bus.hle_iocs.cursor_visible = true;
            set_cpu_d(cpu, 0, 0);
        }
        // $20 _B_PUTC: draw 1 character (ANK or Shift-JIS word) onto TVRAM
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
        // $21 _B_PRINT: print NUL-terminated Shift-JIS string at A1 onto TVRAM
        0x21 => {
            let mut ptr = a1;
            let mut s = [0u8; 512];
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
        // $2A _B_CLR_ST: clear TVRAM
        0x2A => {
            bus.video.tvram.fill(0);
            bus.hle_iocs.cursor_col = 0;
            bus.hle_iocs.cursor_row = 0;
            set_cpu_d(cpu, 0, 0);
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
        // $42 _B_VERIFY / $43 _B_READDI / $47 _B_RECALI / $4E _B_DRVSNS
        0x42 | 0x47 => {
            set_cpu_d(cpu, 0, 0);
        }
        0x4E => {
            let pda = ((d1 >> 8) & 0xFF) as u8;
            let ready = if (pda & 0xFC) == 0x90 {
                bus.fdc.is_mounted(usize::from(pda & 3))
            } else if (pda & 0xF0) == 0x80 {
                bus.hdd.is_mounted()
            } else {
                false
            };
            set_cpu_d(cpu, 0, if ready { 0x02 } else { 0x80 });
        }
        // $54 _BINDATEGET / $56 _TIMEGET
        0x54 => set_cpu_d(cpu, 0, bus.rtc.iocs_bindate()),
        0x56 => set_cpu_d(cpu, 0, bus.rtc.iocs_time_bcd()),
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
        // $74 _MS_GETDT: read relative mouse delta & buttons `(dx<<24)|(dy<<16)|(left<<8)|right`
        0x74 => {
            let (dx, dy, left, right) = bus.scc.take_mouse_delta();
            let packed = (u32::from(dx as u8) << 24)
                | (u32::from(dy as u8) << 16)
                | (if left { 0xFF00 } else { 0 })
                | (if right { 0x00FF } else { 0 });
            set_cpu_d(cpu, 0, packed);
        }
        // $80 _B_INTVCS: set exception vector D1.W to A1, returning previous vector in D0
        0x80 => {
            let vec_addr = (d1 & 0xFF) * 4;
            let prev = read_bus_u32(bus, vec_addr);
            write_bus_u32(bus, vec_addr, a1);
            set_cpu_d(cpu, 0, prev);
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
        // $AC _ROMVER: return clean-room HLE ROM version
        0xAC => {
            let ver = u32::from_be_bytes([
                bus.ipl_rom[0x10008],
                bus.ipl_rom[0x10009],
                bus.ipl_rom[0x1000A],
                bus.ipl_rom[0x1000B],
            ]);
            set_cpu_d(cpu, 0, ver);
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
    //  17..19: 256x256 modes
    let (h_end, v_end, r20, vicon_r0, cols, rows) = match m {
        0..=3 => (0x0051, 0x0228, 0x0415, 0x0004, 64, 32),
        14 => (0x0051, 0x0228, 0x0115, 0x0001, 64, 32),
        15 => (0x0051, 0x0228, 0x0315, 0x0003, 64, 32),
        16 => (0x0071, 0x0228, 0x0016, 0x0000, 96, 32),
        17 => (0x0031, 0x0128, 0x0000, 0x0000, 32, 16),
        18 => (0x0031, 0x0128, 0x0100, 0x0001, 32, 16),
        19 => (0x0031, 0x0128, 0x0300, 0x0003, 32, 16),
        _ => (0x0051, 0x0228, 0x0015, 0x0000, 64, 32), // Mode 12 ($0C) default 512x512 16c
    };

    let crtc_vals: [u16; 21] = [
        0x005B, 0x0009, 0x0011, h_end, 0x0237, 0x0005, 0x0028, v_end, 0x001B, 0x0000, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, r20,
    ];
    for (i, &val) in crtc_vals.iter().enumerate() {
        bus.video.crtc_regs[i] = val;
    }
    bus.video.vicon_r0 = vicon_r0;
    bus.video.vicon_r1 = 0x06E4; // SP > TX > GR
    bus.video.vicon_r2 = 0x0021; // Text ON (bit 5) + GP0 ON (bit 0)
    bus.video.update_active_geometry();

    bus.hle_iocs.console_cols = cols;
    bus.hle_iocs.console_rows = rows;
    bus.hle_iocs.cursor_col = 0;
    bus.hle_iocs.cursor_row = 0;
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
    let total_bytes = (byte_len as usize).min(256 * 1024);

    if (pda & 0xFC) == 0x90 {
        // Floppy Drive 0..=3: sector_addr = (N << 24) | (C << 16) | (H << 8) | R
        let drive = usize::from(pda & 0x03);
        let n_code = ((sector_addr >> 24) & 0xFF) as u8;
        let mut cyl = ((sector_addr >> 16) & 0xFF) as u8;
        let mut head = ((sector_addr >> 8) & 0xFF) as u8;
        let mut sec_r = (sector_addr & 0xFF) as u8;
        let sec_size = (128usize << (n_code.min(4) as usize)).min(1024);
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
            // Advance CHS (8 sectors/track, 2 heads)
            sec_r = sec_r.wrapping_add(1);
            if sec_r > 8 {
                sec_r = 1;
                head ^= 1;
                if head == 0 {
                    cyl = cyl.wrapping_add(1);
                }
            }
        }
        0
    } else if (pda & 0xF0) == 0x80 {
        // SASI / SCSI HDD Drive 0: sector_addr = 256-byte LBA!
        let byte_offset = u64::from(sector_addr) * (SASI_SECTOR_SIZE as u64);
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

/// Prints a Shift-JIS byte slice to TVRAM using the active CGROM (`jis-font` or BYO).
fn iocs_print_bytes(bus: &mut X68kBus, bytes: &[u8]) {
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if is_sjis_lead(b) && i + 1 < bytes.len() {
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
    if bus.hle_iocs.pending_sjis_lead != 0 {
        let sjis = (u16::from(bus.hle_iocs.pending_sjis_lead) << 8) | u16::from(b);
        bus.hle_iocs.pending_sjis_lead = 0;
        iocs_putc_sjis(bus, sjis);
        return;
    }
    if is_sjis_lead(b) {
        bus.hle_iocs.pending_sjis_lead = b;
        return;
    }
    match b {
        b'\r' => bus.hle_iocs.cursor_col = 0,
        b'\n' => advance_newline(bus),
        b'\t' => {
            bus.hle_iocs.cursor_col = ((bus.hle_iocs.cursor_col + 8) & !7)
                .min(bus.hle_iocs.console_cols.saturating_sub(1));
        }
        0x08 => {
            bus.hle_iocs.cursor_col = bus.hle_iocs.cursor_col.saturating_sub(1);
        }
        _ => {
            let mut glyph = [0u8; 16];
            bus.cgrom.read_ank_8x16(b, &mut glyph);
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

fn iocs_putc_sjis(bus: &mut X68kBus, sjis: u16) {
    if bus.hle_iocs.cursor_col + 2 > bus.hle_iocs.console_cols {
        bus.hle_iocs.cursor_col = 0;
        advance_newline(bus);
    }
    let mut glyph = [0u8; 32];
    bus.cgrom.read_sjis_16x16(sjis, &mut glyph);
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
