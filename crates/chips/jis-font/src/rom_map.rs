// SPDX-License-Identifier: MIT
//! Hardware Kanji ROM address mappers for NEC PC-8801 and NEC PC-9801.
//!
//! ## NEC PC-8801 Kanji ROM Address Layout (`$E8`/`$E9` Level 1, `$EC`/`$ED` Level 2)
//! Each 128 KiB Kanji ROM exposes a 16-bit word address (`0x0000..=0xFFFF`, low byte on
//! `$E8`/`$EC`, high byte on `$E9`/`$ED`), returning a `(left, right)` byte pair:
//! - **Level 1 (`level2 = false`)**:
//!   - `0x0000..=0x07FF`: Half-width 8x16 ANK (`code = addr >> 3`, `pair = addr & 7`,
//!     returning `(odd_row, even_row)` matching `$E9`/`$E8` hardware readback).
//!   - `0x0800..=0x0BFF`: Quarter-width 8x8 ANK (`code = (addr >> 2) & 0xFF`, `pair = addr & 3`,
//!     returning `(odd_row, even_row)`).
//!   - `0x0C00..=0x0FFF`: Unmapped `(0, 0)`.
//!   - `0x1000..=0x3FFF`: JIS Non-Kanji (`0x2020..=0x277F`, Ku 1..7),
//!     `A15..14 = 00`, `A13..12 = L[6:5]`, `A11..9 = H[2:0]`, `A8..4 = L[4:0]`, `A3..0 = row`.
//!   - `0x4000..=0xFFFF`: JIS Level 1 Kanji (`0x3020..=0x4F7F`, Ku 16..47),
//!     `A15..14 = L[6:5]`, `A13..9 = H[4:0]`, `A8..4 = L[4:0]`, `A3..0 = row`.
//! - **Level 2 (`level2 = true`)**:
//!   - `0x0000..=0x0FFF`: Unmapped `(0, 0)`.
//!   - `0x1000..=0x3FFF`: JIS Level 2 Kanji Part 2 (`0x7020..=0x777F`, Ku 80..84),
//!     `A15..14 = 00`, `A13..12 = L[6:5]`, `A11..9 = H[2:0]`, `A8..4 = L[4:0]`, `A3..0 = row`.
//!   - `0x4000..=0xFFFF`: JIS Level 2 Kanji Part 1 (`0x5020..=0x6F7F`, Ku 48..79),
//!     `A15..14 = L[6:5]`, `A13 = H[5]`, `A12..9 = H[3:0]`, `A8..4 = L[4:0]`, `A3..0 = row`.

use crate::ank::{ank_8x16_row, ank_8x8_row};
use crate::kanji::decode_jis_row;

/// Maps a 16-bit JIS / PC-88 internal code to `(level2, base_word_addr)` for row 0.
///
/// Supports half-width ANK (`0x0000..=0x00FF`), quarter-width ANK (`0x0100..=0x01FF`),
/// JIS Non-Kanji (`0x2020..=0x277F`), Level 1 Kanji (`0x3020..=0x4F7F`), and Level 2
/// Kanji (`0x5020..=0x777F`). Add `row` (`0..=15` for Kanji, `0..=7` for 8x16 ANK,
/// `0..=3` for 8x8 ANK) to the returned base address.
#[inline]
pub const fn pc88_jis_to_rom_addr(jis: u16) -> Option<(bool, u16)> {
    let hi = (jis >> 8) as u8;
    let lo = (jis & 0xFF) as u8;

    if hi == 0x00 {
        return Some((false, (lo as u16) << 3));
    }
    if hi == 0x01 {
        return Some((false, 0x0800 | ((lo as u16) << 2)));
    }
    if lo < 0x20 || lo > 0x7F {
        return None;
    }

    let lo_hi = ((lo >> 5) & 0x03) as u16; // 1, 2, or 3
    let lo_lo = ((lo & 0x1F) as u16) << 4;

    if hi >= 0x20 && hi <= 0x27 {
        let addr = (lo_hi << 12) | (((hi & 0x07) as u16) << 9) | lo_lo;
        Some((false, addr))
    } else if hi >= 0x30 && hi <= 0x4F {
        let addr = (lo_hi << 14) | (((hi & 0x1F) as u16) << 9) | lo_lo;
        Some((false, addr))
    } else if hi >= 0x50 && hi <= 0x6F {
        let h5 = (((hi >> 5) & 0x01) << 4) | (hi & 0x0F);
        let addr = (lo_hi << 14) | ((h5 as u16) << 9) | lo_lo;
        Some((true, addr))
    } else if hi >= 0x70 && hi <= 0x77 {
        let addr = (lo_hi << 12) | (((hi & 0x07) as u16) << 9) | lo_lo;
        Some((true, addr))
    } else {
        None
    }
}

/// Converts a NEC PC-8801 Kanji ROM `(level2, rom_addr)` into `(jis_code, row)` for full-width
/// JIS X 0208 regions (`0x1000..=0xFFFF`).
///
/// Returns `None` for the ANK / quarter-width / unmapped regions (`0x0000..=0x0FFF`).
#[inline]
pub const fn pc88_rom_addr_to_jis(level2: bool, rom_addr: u32) -> Option<(u16, u8)> {
    let addr = (rom_addr & 0xFFFF) as u16;
    let row = (addr & 0x0F) as u8;
    let lo_lo = ((addr >> 4) & 0x1F) as u8;

    if addr < 0x1000 {
        return None;
    }

    if addr < 0x4000 {
        let lo_hi = ((addr >> 12) & 0x03) as u8;
        let lo = (lo_hi << 5) | lo_lo;
        let h3 = ((addr >> 9) & 0x07) as u8;
        let hi = if level2 { 0x70 | h3 } else { 0x20 | h3 };
        return Some((((hi as u16) << 8) | (lo as u16), row));
    }

    let lo_hi = ((addr >> 14) & 0x03) as u8;
    let lo = (lo_hi << 5) | lo_lo;
    let h5 = ((addr >> 9) & 0x1F) as u8;
    let hi = if level2 {
        0x50 + h5
    } else if h5 >= 0x10 {
        0x20 | h5
    } else {
        0x40 | h5
    };
    Some((((hi as u16) << 8) | (lo as u16), row))
}

/// Reads a `(left, right)` 8-pixel byte pair from the NEC PC-8801 Kanji ROM.
///
/// - `level2 = false`: Level 1 Kanji ROM (ports `$E8` right / `$E9` left), handling
///   half-width ANK (`0x0000..=0x07FF`), quarter-width ANK (`0x0800..=0x0BFF`),
///   JIS Non-Kanji (`0x1000..=0x3FFF`), and JIS Level 1 Kanji (`0x4000..=0xFFFF`).
/// - `level2 = true`: Level 2 Kanji ROM (ports `$EC` right / `$ED` left), handling
///   JIS Level 2 Kanji (`0x1000..=0x3FFF` for Ku 80..84 and `0x4000..=0xFFFF` for Ku 48..79).
///
/// Unmapped ROM slots return `(0, 0)`.
#[inline]
pub fn pc88_kanji_rom_read(level2: bool, rom_addr: u32) -> (u8, u8) {
    let addr = (rom_addr & 0xFFFF) as u16;
    if !level2 {
        if addr < 0x0800 {
            let code = ((addr >> 3) & 0xFF) as u8;
            let pair = (addr & 0x07) as u8;
            let even_row = ank_8x16_row(code, pair * 2);
            let odd_row = ank_8x16_row(code, pair * 2 + 1);
            // PC-88 hardware returns odd row on left port ($E9) and even row on right port ($E8).
            return (odd_row, even_row);
        }
        if addr < 0x0C00 {
            let code = ((addr >> 2) & 0xFF) as u8;
            let pair = (addr & 0x03) as u8;
            let even_row = ank_8x8_row(code, pair * 2);
            let odd_row = ank_8x8_row(code, pair * 2 + 1);
            return (odd_row, even_row);
        }
        if addr < 0x1000 {
            return (0, 0);
        }
    } else if addr < 0x1000 {
        return (0, 0);
    }

    let Some((jis, row)) = pc88_rom_addr_to_jis(level2, addr as u32) else {
        return (0, 0);
    };
    decode_jis_row(jis, row).unwrap_or((0, 0))
}

/// Converts NEC PC-9801 CG-ROM register port values (`$A1` high byte of PC-98
/// internal character code, `$A3` low byte of PC-98 internal character code) to a
/// 16-bit ANK (`0x0000..=0x00FF`) or standard 7-bit JIS X 0208 code (`(jis_hi << 8) | jis_lo`).
///
/// On authentic PC-9801 hardware, CG ports match the 16-bit TVRAM character word layout:
/// - **ANK (`8x16`)**: `$A1 = 0x00`, `$A3 = ank_code` (`0x00..=0xFF`).
/// - **JIS Kanji (`16x16`)**: `$A1 = jis_lo` (`0x21..=0x7E`), `$A3 = jis_hi - 0x20` (`0x01..=0x5F`).
#[inline]
pub const fn pc98_cg_port_to_jis(port_a1: u8, port_a3: u8) -> u16 {
    if port_a1 == 0 {
        port_a3 as u16
    } else {
        let jis_hi = (port_a3 & 0x7F).wrapping_add(0x20);
        let jis_lo = port_a1 & 0x7F;
        ((jis_hi as u16) << 8) | (jis_lo as u16)
    }
}

/// Reads a single 8-pixel byte from the NEC PC-9801 / X68000 CG-ROM font view.
///
/// - When `jis_code <= 0x00FF`: reads 8x16 ANK (`!right_half`) or `0` (`right_half`).
/// - Otherwise: reads the left (`!right_half`) or right (`right_half`) 8 pixels of row
///   `row & 0x0F` of the JIS X 0208 16x16 glyph (`0` if unmapped).
#[inline]
pub fn pc98_cg_read(jis_code: u16, row: u8, right_half: bool) -> u8 {
    let r = row & 0x0F;
    if jis_code <= 0x00FF {
        if right_half {
            0
        } else {
            ank_8x16_row(jis_code as u8, r)
        }
    } else {
        match decode_jis_row(jis_code, r) {
            Some((left, right)) => {
                if right_half {
                    right
                } else {
                    left
                }
            }
            None => 0,
        }
    }
}
