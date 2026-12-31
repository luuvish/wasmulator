// SPDX-License-Identifier: MIT
//! Clean-room SNK Neo Geo Pocket / Color HLE BIOS (`$FF0000..=$FFFFFF`, 64 KiB):
//! - ZERO proprietary SNK BIOS bytes!
//! - Populates documented `$006F80..=$006FFF` BIOS system variables and RAM interrupt vector table
//!   (`$6FB8..=$6FFF`), dispatches cartridge entry at `$20001C`.
//! - Original clean-room 8×8 bitmap font loaded via `VECT_SYSFONTSET` (vector `0x05`).
//! - Full 32-entry System Vector Table handling via BOTH `SWI 1` (`RW3 & 0x1F` = vector index) and
//!   direct `CALL` through `$FFFE00 + vector * 4`: `VECT_SHUTDOWN` (`0x00`), `VECT_CLOCKGEARSET`
//!   (`0x01`), `VECT_RTCGET` (`0x02`), `VECT_INTLVSET` (`0x04`), `VECT_SYSFONTSET` (`0x05`),
//!   `VECT_FLASHWRITE` (`0x06`), `VECT_FLASHALLERS` (`0x07`), `VECT_FLASHERS` (`0x08`),
//!   `VECT_ALARMSET` (`0x09`), `VECT_ALARMDOWNSET` (`0x0B`), `VECT_FLASHPROTECT` (`0x0D`),
//!   `VECT_GEMODESET` (`0x0E`), and local loopback `VECT_COM*` serial stubs (`0x10..=0x1A`).

use alloc::vec;
use alloc::vec::Vec;
use wasmulator_cpu_tlcs900h::{ClockGear, CpuTlcs900h, IrqSource, Tlcs900hBus, ADDR_MASK};

use crate::bus::NgpBus;
use crate::profile::{NgpEffectiveModel, NGP_BIOS_BYTES};

/// Well-known documented BIOS RAM system variable & user interrupt vector addresses (`$6F80..$6FFF`).
pub mod bios_ram {
    /// Main battery voltage 10-bit ADC word (`0x03FF` = full).
    pub const BATTERY_VOLTAGE: u32 = 0x0000_6F80;
    /// Live BIOS-maintained 1P Controller Status mirror (bits `0..=6` = Up..Option, active-HIGH).
    pub const CONTROLLER_STATUS: u32 = 0x0000_6F82;
    /// User boot reason (`0x40` = power-on startup, `0x01` = alarm).
    pub const USER_BOOT: u32 = 0x0000_6F84;
    /// User shutdown status.
    pub const USER_SHUTDOWN: u32 = 0x0000_6F85;
    /// User answer / status byte.
    pub const USER_ANSWER: u32 = 0x0000_6F86;
    /// BIOS language setting (`0` = Japanese, `1` = English).
    pub const LANGUAGE: u32 = 0x0000_6F87;
    /// OS Version (`0x00` = Mono NGP K1GE, `0x10` = Color NGPC K2GE).
    pub const OS_VERSION: u32 = 0x0000_6F91;
    /// Hardware color capability flag (`0x00` = Mono, `0x10` = Color).
    pub const MACHINE_COLOR: u32 = 0x0000_6F95;

    /// RAM User Interrupt Vector Table (`18 × 32-bit LE` pointers, `$6FB8..=$6FFF`).
    pub const VEC_SWI3: u32 = 0x0000_6FB8;
    pub const VEC_SWI4: u32 = 0x0000_6FBC;
    pub const VEC_SWI5: u32 = 0x0000_6FC0;
    pub const VEC_SWI6: u32 = 0x0000_6FC4;
    pub const VEC_INT0: u32 = 0x0000_6FC8;
    pub const VEC_VBLANK: u32 = 0x0000_6FCC;
    pub const VEC_Z80: u32 = 0x0000_6FD0;
    pub const VEC_TIMER0: u32 = 0x0000_6FD4;
    pub const VEC_TIMER1: u32 = 0x0000_6FD8;
    pub const VEC_TIMER2: u32 = 0x0000_6FDC;
    pub const VEC_TIMER3: u32 = 0x0000_6FE0;
    pub const VEC_SER_TX: u32 = 0x0000_6FE4;
    pub const VEC_SER_RX: u32 = 0x0000_6FE8;
    /// Reserved user vector slot on real SNK hardware (pre-filled with `RETI` stub).
    pub const VEC_RESERVED: u32 = 0x0000_6FEC;
    pub const VEC_DMA0: u32 = 0x0000_6FF0;
    pub const VEC_DMA1: u32 = 0x0000_6FF4;
    pub const VEC_DMA2: u32 = 0x0000_6FF8;
    pub const VEC_DMA3: u32 = 0x0000_6FFC;
}

/// Documented SNK Neo Geo Pocket System Vector Table numbers (`$FFFE00 + (vec & 0x1F) * 4`).
/// Reserved hardware slots (`0x03`, `0x0A`, `0x0C`, `0x0F`, `0x1B..=0x1F`) are preserved in place
/// so every call matches real SNK BIOS silicon indices 1:1.
pub mod sys_vec {
    pub const SHUTDOWN: u8 = 0x00;
    pub const CLOCKGEARSET: u8 = 0x01;
    pub const RTCGET: u8 = 0x02;
    // 0x03: reserved
    pub const INTLVSET: u8 = 0x04;
    pub const SYSFONTSET: u8 = 0x05;
    pub const FLASHWRITE: u8 = 0x06;
    pub const FLASHALLERS: u8 = 0x07;
    pub const FLASHERS: u8 = 0x08;
    pub const ALARMSET: u8 = 0x09;
    // 0x0A: reserved
    pub const ALARMDOWNSET: u8 = 0x0B;
    // 0x0C: reserved
    pub const FLASHPROTECT: u8 = 0x0D;
    pub const GEMODESET: u8 = 0x0E;
    // 0x0F: reserved
    pub const COMINIT: u8 = 0x10;
    pub const COMSENDSTART: u8 = 0x11;
    pub const COMRECIVESTART: u8 = 0x12;
    pub const COMCREATEDATA: u8 = 0x13;
    pub const COMGETDATA: u8 = 0x14;
    pub const COMONRTS: u8 = 0x15;
    pub const COMOFFRTS: u8 = 0x16;
    pub const COMSENDSTATUS: u8 = 0x17;
    pub const COMRECIVESTATUS: u8 = 0x18;
    pub const COMCREATEBUFDATA: u8 = 0x19;
    pub const COMGETBUFDATA: u8 = 0x1A;
    // 0x1B..=0x1F: reserved
    pub const COUNT: u8 = 32;
}

/// Clean-room HLE BIOS address of the default `RETI` (`0x07`) interrupt handler stub.
pub const HLE_RETI_STUB_ADDR: u32 = 0x00FF_00F0;
/// Clean-room HLE BIOS address of the idle `HALT; JR T, -3` loop (used when no cart is loaded).
pub const HLE_IDLE_LOOP_ADDR: u32 = 0x00FF_0100;
/// Base address of direct-call HLE vector stubs (`$FF0200 + vec * 8`: `SWI 2; RET`).
pub const HLE_CALL_STUB_BASE: u32 = 0x00FF_0200;
/// Stride in bytes between consecutive direct-call HLE vector stubs.
pub const HLE_CALL_STUB_STRIDE: u32 = 8;
/// Base address of the documented System Vector Table (`$FFFE00`).
pub const HLE_SYS_VECTOR_TABLE_ADDR: u32 = 0x00FF_FE00;

/// Bank 3 register codes used by SNK NGP BIOS system calls (`RFP = 3`).
mod bank3 {
    pub const RA3: u8 = 0x30;
    pub const RW3: u8 = 0x31;
    pub const RC3: u8 = 0x34;
    pub const RB3: u8 = 0x35;
    pub const BC3: u8 = 0x34;
    pub const XDE3: u8 = 0x38;
    pub const XHL3: u8 = 0x3C;
}

/// Original clean-room 8×8 1bpp bitmap font for printable ASCII `0x20..=0x7F` (96 glyphs × 8 rows).
/// Authored from scratch in pure MIT Rust — zero proprietary font or BIOS data!
#[rustfmt::skip]
const ASCII_FONT_8X8: [[u8; 8]; 96] = [
    [0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00], // ' ' (0x20)
    [0x18,0x18,0x18,0x18,0x18,0x00,0x18,0x00], // '!'
    [0x66,0x66,0x24,0x00,0x00,0x00,0x00,0x00], // '"'
    [0x24,0x7E,0x24,0x24,0x7E,0x24,0x00,0x00], // '#'
    [0x18,0x3E,0x58,0x3C,0x1A,0x7C,0x18,0x00], // '$'
    [0x62,0x64,0x08,0x10,0x26,0x46,0x00,0x00], // '%'
    [0x38,0x44,0x38,0x4C,0x48,0x36,0x00,0x00], // '&'
    [0x18,0x18,0x30,0x00,0x00,0x00,0x00,0x00], // '\''
    [0x0C,0x18,0x30,0x30,0x30,0x18,0x0C,0x00], // '('
    [0x30,0x18,0x0C,0x0C,0x0C,0x18,0x30,0x00], // ')'
    [0x00,0x24,0x18,0x7E,0x18,0x24,0x00,0x00], // '*'
    [0x00,0x18,0x18,0x7E,0x18,0x18,0x00,0x00], // '+'
    [0x00,0x00,0x00,0x00,0x18,0x18,0x30,0x00], // ','
    [0x00,0x00,0x00,0x7E,0x00,0x00,0x00,0x00], // '-'
    [0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00], // '.'
    [0x02,0x04,0x08,0x10,0x20,0x40,0x00,0x00], // '/'
    [0x3C,0x66,0x6E,0x76,0x66,0x66,0x3C,0x00], // '0' (0x30)
    [0x18,0x38,0x18,0x18,0x18,0x18,0x7E,0x00], // '1'
    [0x3C,0x66,0x06,0x1C,0x30,0x60,0x7E,0x00], // '2'
    [0x3C,0x66,0x06,0x1C,0x06,0x66,0x3C,0x00], // '3'
    [0x0C,0x1C,0x3C,0x6C,0x7E,0x0C,0x0C,0x00], // '4'
    [0x7E,0x60,0x7C,0x06,0x06,0x66,0x3C,0x00], // '5'
    [0x3C,0x60,0x7C,0x66,0x66,0x66,0x3C,0x00], // '6'
    [0x7E,0x06,0x0C,0x18,0x30,0x30,0x30,0x00], // '7'
    [0x3C,0x66,0x66,0x3C,0x66,0x66,0x3C,0x00], // '8'
    [0x3C,0x66,0x66,0x3E,0x06,0x0C,0x38,0x00], // '9'
    [0x00,0x18,0x18,0x00,0x18,0x18,0x00,0x00], // ':'
    [0x00,0x18,0x18,0x00,0x18,0x18,0x30,0x00], // ';'
    [0x0C,0x18,0x30,0x60,0x30,0x18,0x0C,0x00], // '<'
    [0x00,0x00,0x7E,0x00,0x7E,0x00,0x00,0x00], // '='
    [0x30,0x18,0x0C,0x06,0x0C,0x18,0x30,0x00], // '>'
    [0x3C,0x66,0x0C,0x18,0x18,0x00,0x18,0x00], // '?'
    [0x3C,0x66,0x6E,0x6A,0x6E,0x60,0x3C,0x00], // '@' (0x40)
    [0x18,0x3C,0x66,0x66,0x7E,0x66,0x66,0x00], // 'A'
    [0x7C,0x66,0x66,0x7C,0x66,0x66,0x7C,0x00], // 'B'
    [0x3C,0x66,0x60,0x60,0x60,0x66,0x3C,0x00], // 'C'
    [0x78,0x6C,0x66,0x66,0x66,0x6C,0x78,0x00], // 'D'
    [0x7E,0x60,0x60,0x7C,0x60,0x60,0x7E,0x00], // 'E'
    [0x7E,0x60,0x60,0x7C,0x60,0x60,0x60,0x00], // 'F'
    [0x3C,0x66,0x60,0x6E,0x66,0x66,0x3E,0x00], // 'G'
    [0x66,0x66,0x66,0x7E,0x66,0x66,0x66,0x00], // 'H'
    [0x3C,0x18,0x18,0x18,0x18,0x18,0x3C,0x00], // 'I'
    [0x1E,0x0C,0x0C,0x0C,0x6C,0x6C,0x38,0x00], // 'J'
    [0x66,0x6C,0x78,0x70,0x78,0x6C,0x66,0x00], // 'K'
    [0x60,0x60,0x60,0x60,0x60,0x60,0x7E,0x00], // 'L'
    [0x63,0x77,0x7F,0x6B,0x63,0x63,0x63,0x00], // 'M'
    [0x66,0x76,0x7E,0x7E,0x6E,0x66,0x66,0x00], // 'N'
    [0x3C,0x66,0x66,0x66,0x66,0x66,0x3C,0x00], // 'O'
    [0x7C,0x66,0x66,0x7C,0x60,0x60,0x60,0x00], // 'P' (0x50)
    [0x3C,0x66,0x66,0x66,0x6A,0x6C,0x36,0x00], // 'Q'
    [0x7C,0x66,0x66,0x7C,0x6C,0x66,0x66,0x00], // 'R'
    [0x3C,0x66,0x60,0x3C,0x06,0x66,0x3C,0x00], // 'S'
    [0x7E,0x18,0x18,0x18,0x18,0x18,0x18,0x00], // 'T'
    [0x66,0x66,0x66,0x66,0x66,0x66,0x3C,0x00], // 'U'
    [0x66,0x66,0x66,0x66,0x66,0x3C,0x18,0x00], // 'V'
    [0x63,0x63,0x63,0x6B,0x7F,0x77,0x63,0x00], // 'W'
    [0x66,0x66,0x3C,0x18,0x3C,0x66,0x66,0x00], // 'X'
    [0x66,0x66,0x66,0x3C,0x18,0x18,0x18,0x00], // 'Y'
    [0x7E,0x06,0x0C,0x18,0x30,0x60,0x7E,0x00], // 'Z'
    [0x3C,0x30,0x30,0x30,0x30,0x30,0x3C,0x00], // '['
    [0x40,0x20,0x10,0x08,0x04,0x02,0x00,0x00], // '\\'
    [0x3C,0x0C,0x0C,0x0C,0x0C,0x0C,0x3C,0x00], // ']'
    [0x18,0x3C,0x66,0x00,0x00,0x00,0x00,0x00], // '^'
    [0x00,0x00,0x00,0x00,0x00,0x00,0x7E,0x00], // '_'
    [0x30,0x18,0x0C,0x00,0x00,0x00,0x00,0x00], // '`' (0x60)
    [0x00,0x00,0x3C,0x06,0x3E,0x66,0x3E,0x00], // 'a'
    [0x60,0x60,0x7C,0x66,0x66,0x66,0x7C,0x00], // 'b'
    [0x00,0x00,0x3C,0x60,0x60,0x60,0x3C,0x00], // 'c'
    [0x06,0x06,0x3E,0x66,0x66,0x66,0x3E,0x00], // 'd'
    [0x00,0x00,0x3C,0x66,0x7E,0x60,0x3C,0x00], // 'e'
    [0x1C,0x30,0x7C,0x30,0x30,0x30,0x30,0x00], // 'f'
    [0x00,0x00,0x3E,0x66,0x66,0x3E,0x06,0x3C], // 'g'
    [0x60,0x60,0x7C,0x66,0x66,0x66,0x66,0x00], // 'h'
    [0x18,0x00,0x38,0x18,0x18,0x18,0x3C,0x00], // 'i'
    [0x0C,0x00,0x1C,0x0C,0x0C,0x0C,0x6C,0x38], // 'j'
    [0x60,0x60,0x66,0x6C,0x78,0x6C,0x66,0x00], // 'k'
    [0x38,0x18,0x18,0x18,0x18,0x18,0x3C,0x00], // 'l'
    [0x00,0x00,0x66,0x7F,0x6B,0x63,0x63,0x00], // 'm'
    [0x00,0x00,0x7C,0x66,0x66,0x66,0x66,0x00], // 'n'
    [0x00,0x00,0x3C,0x66,0x66,0x66,0x3C,0x00], // 'o'
    [0x00,0x00,0x7C,0x66,0x66,0x7C,0x60,0x60], // 'p' (0x70)
    [0x00,0x00,0x3E,0x66,0x66,0x3E,0x06,0x06], // 'q'
    [0x00,0x00,0x7C,0x66,0x60,0x60,0x60,0x00], // 'r'
    [0x00,0x00,0x3E,0x60,0x3C,0x06,0x7C,0x00], // 's'
    [0x30,0x30,0x7C,0x30,0x30,0x30,0x1C,0x00], // 't'
    [0x00,0x00,0x66,0x66,0x66,0x66,0x3E,0x00], // 'u'
    [0x00,0x00,0x66,0x66,0x66,0x3C,0x18,0x00], // 'v'
    [0x00,0x00,0x63,0x63,0x6B,0x7F,0x36,0x00], // 'w'
    [0x00,0x00,0x66,0x3C,0x18,0x3C,0x66,0x00], // 'x'
    [0x00,0x00,0x66,0x66,0x66,0x3E,0x06,0x3C], // 'y'
    [0x00,0x00,0x7E,0x0C,0x18,0x30,0x7E,0x00], // 'z'
    [0x0E,0x18,0x18,0x70,0x18,0x18,0x0E,0x00], // '{'
    [0x18,0x18,0x18,0x00,0x18,0x18,0x18,0x00], // '|'
    [0x70,0x18,0x18,0x0E,0x18,0x18,0x70,0x00], // '}'
    [0x36,0x6C,0x00,0x00,0x00,0x00,0x00,0x00], // '~'
    [0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x00], // solid block (0x7F)
];

/// Returns an original clean-room 8×8 1bpp glyph bitmap for character code `ch` (`0..=255`).
pub const fn clean_room_font_glyph(ch: u8) -> [u8; 8] {
    if ch >= 0x20 && ch <= 0x7F {
        ASCII_FONT_8X8[(ch - 0x20) as usize]
    } else if ch == 0x00 {
        [0x00; 8]
    } else if ch == 0x01 {
        // Solid filled block
        [0xFF; 8]
    } else if ch == 0x02 {
        // Checkerboard tile
        [0xAA, 0x55, 0xAA, 0x55, 0xAA, 0x55, 0xAA, 0x55]
    } else if ch == 0x03 {
        // Framed box
        [0xFF, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0xFF]
    } else if ch == 0x04 {
        // Diamond
        [0x18, 0x3C, 0x7E, 0xFF, 0xFF, 0x7E, 0x3C, 0x18]
    } else if ch == 0x10 {
        // Right arrow
        [0x10, 0x18, 0x1C, 0xFE, 0xFE, 0x1C, 0x18, 0x10]
    } else if ch == 0x11 {
        // Left arrow
        [0x08, 0x18, 0x38, 0x7F, 0x7F, 0x38, 0x18, 0x08]
    } else if ch == 0x1E {
        // Up arrow
        [0x18, 0x3C, 0x7E, 0xFF, 0x18, 0x18, 0x18, 0x18]
    } else if ch == 0x1F {
        // Down arrow
        [0x18, 0x18, 0x18, 0x18, 0xFF, 0x7E, 0x3C, 0x18]
    } else {
        // Subtle geometric border glyph for extended indices
        [0x7E, 0x42, 0x5A, 0x5A, 0x5A, 0x5A, 0x42, 0x7E]
    }
}

/// Builds the 64 KiB clean-room HLE BIOS ROM mapped at `$FF0000..=$FFFFFF`.
///
/// Contains ZERO proprietary SNK code: only tiny clean-room TLCS-900/H trampolines (`RETI`,
/// idle `HALT` loop, direct-call `SWI 2; RET` vector stubs at `$FF0200..`), the `$FFFE00`
/// System Vector Table, and the `$FFFF00` hardware exception vector table.
pub fn build_clean_room_hle_bios() -> Vec<u8> {
    let mut rom = vec![0xFFu8; NGP_BIOS_BYTES];

    // `$FF00F0`: default interrupt return stub -> `RETI` (`0x07`)
    rom[0x00F0] = 0x07;

    // `$FF0100`: idle wait loop -> `HALT; JR T, -3` (`0x05, 0x68, 0xFD`)
    rom[0x0100] = 0x05;
    rom[0x0101] = 0x68;
    rom[0x0102] = 0xFD;

    // `$FF0200 + v * 8`: direct-call HLE vector stubs -> `SWI 2` (`0xFA`), `RET` (`0x0E`)
    for v in 0..sys_vec::COUNT {
        let off = 0x0200 + usize::from(v) * (HLE_CALL_STUB_STRIDE as usize);
        rom[off] = 0xFA; // SWI 2 -> intercepted by HLE dispatcher via PC
        rom[off + 1] = 0x0E; // RET
        rom[off + 2] = 0x00; // NOP

        // `$FFFE00 + v * 4`: 32-bit LE pointer to `$FF0200 + v * 8`
        let tbl_off = 0xFE00 + usize::from(v) * 4;
        let stub_addr = HLE_CALL_STUB_BASE + u32::from(v) * HLE_CALL_STUB_STRIDE;
        rom[tbl_off..tbl_off + 4].copy_from_slice(&stub_addr.to_le_bytes());
    }

    // `$FFFF00..=$FFFF9F`: Hardware interrupt & reset vector table
    // Vector 0 (Reset) -> `$FF0100`; all other vectors -> `$FF00F0` (`RETI`)
    rom[0xFF00..0xFF04].copy_from_slice(&HLE_IDLE_LOOP_ADDR.to_le_bytes());
    for vec_idx in 1..40usize {
        let off = 0xFF00 + vec_idx * 4;
        rom[off..off + 4].copy_from_slice(&HLE_RETI_STUB_ADDR.to_le_bytes());
    }

    rom
}

/// Maps a TMP95C061 hardware interrupt vector code (`0x00..=0x20`) to its documented NGP RAM
/// user interrupt vector address (`$6FB8..=$6FFF`), if redirected by NGP BIOS.
#[inline]
pub const fn ram_user_vector_for_irq(vector: u8) -> Option<u32> {
    match vector {
        0x03 => Some(bios_ram::VEC_SWI3),
        0x04 => Some(bios_ram::VEC_SWI4),
        0x05 => Some(bios_ram::VEC_SWI5),
        0x06 => Some(bios_ram::VEC_SWI6),
        0x0A => Some(bios_ram::VEC_INT0),
        0x0B => Some(bios_ram::VEC_VBLANK),
        0x0C => Some(bios_ram::VEC_Z80),
        0x10 => Some(bios_ram::VEC_TIMER0),
        0x11 => Some(bios_ram::VEC_TIMER1),
        0x12 => Some(bios_ram::VEC_TIMER2),
        0x13 => Some(bios_ram::VEC_TIMER3),
        0x18 => Some(bios_ram::VEC_SER_RX),
        0x19 => Some(bios_ram::VEC_SER_TX),
        0x1D => Some(bios_ram::VEC_DMA0),
        0x1E => Some(bios_ram::VEC_DMA1),
        0x1F => Some(bios_ram::VEC_DMA2),
        0x20 => Some(bios_ram::VEC_DMA3),
        _ => None,
    }
}

/// Populates `$006F80..=$006FFF` BIOS system variables, RAM interrupt vectors, initial clean-room
/// 8×8 font tiles, CPU stack/SR, and dispatches directly to cartridge entry `$20001C`.
pub fn boot_hle_bios(cpu: &mut CpuTlcs900h, bus: &mut NgpBus) {
    let eff = bus.effective_model();
    let os_ver = eff.os_version_byte();
    let lang = bus.config.language.bios_byte();

    // Populate documented BIOS RAM variables `$6F80..=$6FFF`
    bus.write16(bios_ram::BATTERY_VOLTAGE, 0x03FF);
    bus.write8(bios_ram::CONTROLLER_STATUS, bus.input_bits & 0x7F);
    bus.write8(bios_ram::USER_BOOT, 0x40);
    bus.write8(bios_ram::USER_SHUTDOWN, 0x00);
    bus.write8(bios_ram::USER_ANSWER, 0x00);
    bus.write8(bios_ram::LANGUAGE, lang);
    bus.write8(bios_ram::OS_VERSION, os_ver);
    bus.write8(bios_ram::MACHINE_COLOR, os_ver);

    // Pre-populate all 18 RAM user interrupt vectors (`$6FB8..=$6FFF`, including reserved `$6FEC`)
    // with the HLE `RETI` stub.
    let mut vec_addr = bios_ram::VEC_SWI3;
    while vec_addr <= bios_ram::VEC_DMA3 {
        bus.write32(vec_addr, HLE_RETI_STUB_ADDR);
        vec_addr += 4;
    }

    // Load default clean-room 8×8 font (fg = color 3, bg = color 0) into `$A000..=$AFFF`
    install_sysfont(bus, 0x03);

    // Match real SNK BIOS cartridge handoff: sound chip latch `$B8 = 0x55` enabled and PPU
    // VBlank IRQ (`$8000 = 0x80`) + `INT4` VBlank priority `4` (`INTE45 = 0x04`) pre-armed.
    bus.write8(0x0000_00B8, 0x55);
    bus.ppu.irq_ctrl = 0x80;

    // Configure initial TLCS-900/H state for cartridge entry handoff
    let entry_pc = if bus.cart.is_loaded() {
        let candidate = bus.cart.header.entry_pc & ADDR_MASK;
        if (0x0020_0000..0x0040_0000).contains(&candidate)
            || (0x0080_0000..0x00A0_0000).contains(&candidate)
        {
            candidate
        } else {
            0x0020_0040
        }
    } else {
        HLE_IDLE_LOOP_ADDR
    };

    cpu.reset_to(entry_pc);
    cpu.set_internal_sfr_decode(true);
    cpu.set_xsp(0x0000_6C00);
    cpu.set_iff(0);
    cpu.set_rfp(0);
    cpu.periph.intc.set_priority(IrqSource::Int4, 4);
}

/// Expands 256 clean-room 8×8 1bpp font glyphs into PPU Character RAM `$A000..=$AFFF`.
/// Uses literal `fg = ra3 & 0x03` and `bg = (ra3 >> 4) & 0x03` (including `0x00` to clear).
pub fn install_sysfont(bus: &mut NgpBus, ra3: u8) {
    let fg = u16::from(ra3 & 0x03);
    let bg = u16::from((ra3 >> 4) & 0x03);

    for ch in 0u16..256u16 {
        let glyph = clean_room_font_glyph(ch as u8);
        let tile_base = usize::from(ch) * 16;
        for (row_idx, &bits) in glyph.iter().enumerate() {
            let mut word = 0u16;
            for px in 0..8usize {
                let c = if (bits & (0x80u8 >> px)) != 0 { fg } else { bg };
                word |= c << (14 - px * 2);
            }
            let [lo, hi] = word.to_le_bytes();
            let off = tile_base + row_idx * 2;
            bus.ppu.char_ram[off] = lo;
            bus.ppu.char_ram[off + 1] = hi;
        }
    }
}

/// Dispatches a Clean-Room HLE BIOS syscall (`SWI 1` or direct `CALL` to `$FFFE00 + vec * 4`).
pub fn handle_hle_trap(cpu: &mut CpuTlcs900h, bus: &mut NgpBus, swi_num: u8) {
    let vec_num = match swi_num {
        1 => cpu.regs.read8(bank3::RW3, cpu.rfp()) & 0x1F,
        2 => {
            // Direct call stub at `$FF0200 + v * 8`: `PC` now points right past `0xFA`
            let stub_pc = cpu.pc().wrapping_sub(1);
            if stub_pc >= HLE_CALL_STUB_BASE {
                let idx = (stub_pc - HLE_CALL_STUB_BASE) / HLE_CALL_STUB_STRIDE;
                if idx < u32::from(sys_vec::COUNT) {
                    idx as u8
                } else {
                    0xFF
                }
            } else {
                0xFF
            }
        }
        _ => return,
    };
    dispatch_vector(cpu, bus, vec_num);
}

/// Executes documented NGP BIOS System Vector `vec_num` (`0x00..=0x1F`) cleanly against `cpu` and `bus`.
pub fn dispatch_vector(cpu: &mut CpuTlcs900h, bus: &mut NgpBus, vec_num: u8) {
    let rfp = cpu.rfp();
    match vec_num {
        sys_vec::SHUTDOWN => {
            bus.shutdown_requested = true;
            bus.write8(bios_ram::USER_SHUTDOWN, 0x01);
            cpu.halted = true;
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::CLOCKGEARSET => {
            let gear_bits = cpu.regs.read8(bank3::RB3, rfp);
            let speedup = cpu.regs.read8(bank3::RC3, rfp);
            cpu.set_clock_gear(ClockGear::from_bits(gear_bits));
            bus.clock_gear_speedup = speedup;
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::RTCGET => {
            let dst = cpu.regs.read32(bank3::XHL3, rfp) & ADDR_MASK;
            let bcd = bus.rtc.to_bios_bcd_bytes();
            for (i, &b) in bcd.iter().enumerate() {
                bus.write8(dst.wrapping_add(i as u32), b);
            }
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::INTLVSET => {
            let level = cpu.regs.read8(bank3::RB3, rfp) & 0x07;
            let src_idx = cpu.regs.read8(bank3::RC3, rfp);
            // Valid maskable priorities are 0 (disable) through 6; level 7 is prohibited.
            if level <= 6 {
                if let Some(src) = intlv_source_from_code(src_idx) {
                    cpu.periph.intc.set_priority(src, level);
                }
            }
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::SYSFONTSET => {
            let ra3 = cpu.regs.read8(bank3::RA3, rfp);
            install_sysfont(bus, ra3);
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::FLASHWRITE => {
            let chip_id = cpu.regs.read8(bank3::RA3, rfp) & 0x01;
            let page_count = u32::from(cpu.regs.read16(bank3::BC3, rfp));
            let src_addr = cpu.regs.read32(bank3::XHL3, rfp) & ADDR_MASK;
            let dst_off = cpu.regs.read32(bank3::XDE3, rfp) & 0x001F_FFFF;
            let byte_len = page_count.saturating_mul(256);
            let mut ok = bus.cart.chip(chip_id).is_present();
            if ok {
                for i in 0..byte_len {
                    let b = bus.read8(src_addr.wrapping_add(i));
                    if !bus
                        .cart
                        .chip_mut(chip_id)
                        .program_byte(dst_off.wrapping_add(i), b)
                    {
                        ok = false;
                        break;
                    }
                }
            }
            cpu.regs
                .write8(bank3::RA3, rfp, if ok { 0x00 } else { 0xFF });
        }
        sys_vec::FLASHALLERS => {
            let chip_id = cpu.regs.read8(bank3::RA3, rfp) & 0x01;
            let ok = bus.cart.chip(chip_id).is_present();
            if ok {
                bus.cart.chip_mut(chip_id).erase_all();
            }
            cpu.regs
                .write8(bank3::RA3, rfp, if ok { 0x00 } else { 0xFF });
        }
        sys_vec::FLASHERS => {
            let chip_id = cpu.regs.read8(bank3::RA3, rfp) & 0x01;
            let block_idx = cpu.regs.read8(bank3::RB3, rfp);
            let ok = bus.cart.chip_mut(chip_id).erase_block(block_idx);
            cpu.regs
                .write8(bank3::RA3, rfp, if ok { 0x00 } else { 0xFF });
        }
        sys_vec::ALARMSET => {
            let src = cpu.regs.read32(bank3::XHL3, rfp) & ADDR_MASK;
            let day = bus.read8(src);
            let hour = bus.read8(src.wrapping_add(1));
            let min = bus.read8(src.wrapping_add(2));
            bus.rtc.set_alarm_bcd(day, hour, min);
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::ALARMDOWNSET => {
            let src = cpu.regs.read32(bank3::XHL3, rfp) & ADDR_MASK;
            let day = bus.read8(src);
            let hour = bus.read8(src.wrapping_add(1));
            let min = bus.read8(src.wrapping_add(2));
            bus.rtc.set_alarm_down_bcd(day, hour, min);
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::FLASHPROTECT => {
            // Matches VECT_FLASHERS convention: RA3 = chip (0/1), RB3 = erase block index.
            let chip_id = cpu.regs.read8(bank3::RA3, rfp) & 0x01;
            let block_idx = cpu.regs.read8(bank3::RB3, rfp);
            let chip = bus.cart.chip_mut(chip_id);
            if chip.is_present() && block_idx < chip.block_count() {
                chip.protect_block(block_idx);
                cpu.regs.write8(bank3::RA3, rfp, 0x00);
            } else {
                cpu.regs.write8(bank3::RA3, rfp, 0xFF);
            }
        }
        sys_vec::GEMODESET => {
            let mode = cpu.regs.read8(bank3::RA3, rfp) & 0x80;
            if bus.effective_model() == NgpEffectiveModel::Color {
                bus.ppu.k2ge_mode = mode;
            }
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::COMINIT => {
            bus.com_loopback_clear();
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::COMSENDSTART
        | sys_vec::COMRECIVESTART
        | sys_vec::COMONRTS
        | sys_vec::COMOFFRTS => {
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::COMCREATEDATA => {
            let byte = cpu.regs.read8(bank3::RB3, rfp);
            bus.com_loopback_push(byte);
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::COMGETDATA => {
            if let Some(byte) = bus.com_loopback_pop() {
                cpu.regs.write8(bank3::RB3, rfp, byte);
                cpu.regs.write8(bank3::RA3, rfp, 0x00);
            } else {
                cpu.regs.write8(bank3::RA3, rfp, 0x01);
            }
        }
        sys_vec::COMSENDSTATUS => {
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::COMRECIVESTATUS => {
            let status = if bus.com_loopback_is_empty() {
                0x01
            } else {
                0x00
            };
            cpu.regs.write8(bank3::RA3, rfp, status);
        }
        sys_vec::COMCREATEBUFDATA => {
            let count = cpu.regs.read8(bank3::RB3, rfp);
            let src = cpu.regs.read32(bank3::XHL3, rfp) & ADDR_MASK;
            for i in 0..u32::from(count) {
                let b = bus.read8(src.wrapping_add(i));
                bus.com_loopback_push(b);
            }
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        sys_vec::COMGETBUFDATA => {
            let count = cpu.regs.read8(bank3::RB3, rfp);
            let dst = cpu.regs.read32(bank3::XHL3, rfp) & ADDR_MASK;
            let mut got = 0u8;
            for i in 0..u32::from(count) {
                if let Some(b) = bus.com_loopback_pop() {
                    bus.write8(dst.wrapping_add(i), b);
                    got += 1;
                } else {
                    break;
                }
            }
            cpu.regs.write8(bank3::RB3, rfp, got);
            cpu.regs.write8(bank3::RA3, rfp, 0x00);
        }
        _ => {
            cpu.regs.write8(bank3::RA3, rfp, 0xFF);
        }
    }
}

#[inline]
const fn intlv_source_from_code(code: u8) -> Option<IrqSource> {
    // Documented SNK BIOS `VECT_INTLVSET` (`RC3`) interrupt source codes (`0..=9`).
    // VBlank (`INT4`) is pre-configured to level 4 by BIOS and is not addressable via `RC3`.
    match code {
        0 => Some(IrqSource::Int0),
        1 => Some(IrqSource::Int5),
        2 => Some(IrqSource::Timer0),
        3 => Some(IrqSource::Timer1),
        4 => Some(IrqSource::Timer2),
        5 => Some(IrqSource::Timer3),
        6 => Some(IrqSource::Dma0End),
        7 => Some(IrqSource::Dma1End),
        8 => Some(IrqSource::Dma2End),
        9 => Some(IrqSource::Dma3End),
        _ => None,
    }
}
