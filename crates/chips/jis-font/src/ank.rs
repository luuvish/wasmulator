// SPDX-License-Identifier: MIT
//! 8x8 and 8x16 ANK, JIS X 0201 half-width Katakana, and PC-88/PC-98 semigraphics accessors.

use crate::data_ank::{ANK_8X16, ANK_8X8};

/// Returns the 8x8 bitmap (8 rows, MSB-first) for a single-byte ANK character code.
///
/// Covers ASCII / JIS X 0201 Roman (`0x20..=0x7E`), JIS X 0201 half-width Katakana
/// (`0xA1..=0xDF`), and PC-88/PC-98 box-drawing & semigraphics (`0x80..=0x9F`, `0xE0..=0xFF`).
#[inline]
pub const fn ank_8x8(code: u8) -> [u8; 8] {
    ANK_8X8[code as usize]
}

/// Returns a single row (`0..=7`, masked to 3 bits) of the 8x8 ANK glyph.
#[inline]
pub const fn ank_8x8_row(code: u8, row: u8) -> u8 {
    ANK_8X8[code as usize][(row & 0x07) as usize]
}

/// Returns the 8x16 bitmap (16 rows, MSB-first) for a single-byte ANK character code.
///
/// Covers ASCII / JIS X 0201 Roman (`0x20..=0x7E`), JIS X 0201 half-width Katakana
/// (`0xA1..=0xDF`), and PC-88/PC-98 box-drawing & semigraphics (`0x80..=0x9F`, `0xE0..=0xFF`).
#[inline]
pub const fn ank_8x16(code: u8) -> [u8; 16] {
    ANK_8X16[code as usize]
}

/// Returns a single row (`0..=15`, masked to 4 bits) of the 8x16 ANK glyph.
#[inline]
pub const fn ank_8x16_row(code: u8, row: u8) -> u8 {
    ANK_8X16[code as usize][(row & 0x0F) as usize]
}
