// SPDX-License-Identifier: MIT
//! Clean-room embedded permissive 16x16 JIS X 0208 Kanji & 8x8/8x16 ANK bitmap font crate.
//!
//! Designed for shared reuse across `wasmulator` retro-PC systems including NEC PC-8801,
//! Sharp X68000, NEC PC-9801, and Fujitsu FM Towns. Zero external crate dependencies,
//! `#![no_std]`, `#![forbid(unsafe_code)]`, and O(1) zero-allocation glyph decoding.
//!
//! ## Font Provenance & Licensing
//! - **16x16 JIS X 0208-1990 Kanji, Kana & Symbols** (`6,879` glyphs across Non-Kanji
//!   Ku 1..8, Level 1 Kanji Ku 16..47, and Level 2 Kanji Ku 48..84) and **8x16 JIS X 0201
//!   Roman & Half-Width Katakana** are derived from the verified **Public Domain**
//!   **Shinonome Font Family v0.9.11p1** (`shnmk16.bdf` and `shnm8x16r.bdf`), originally
//!   designed by Yasuyuki Furukawa (2000) and maintained by `/efont/` (The Electronic Font
//!   Open Laboratory, `http://openlab.ring.gr.jp/efont/`). Upstream `LICENSE` and BDF
//!   `COPYRIGHT "Public Domain"` headers explicitly dedicate all font data to the Public
//!   Domain with unrestricted modification, format conversion, embedding, and redistribution.
//! - **8x8 ANK** (`0x20..=0x7E`, `0xA1..=0xDF`) and **PC-88/PC-98 box-drawing & semigraphics**
//!   (`0x80..=0x9F`, `0xE0..=0xFF`) are original clean-room bitmaps authored for `wasmulator`
//!   under the MIT License.

#![no_std]
#![forbid(unsafe_code)]

pub mod ank;
mod data_ank;
mod data_jis_l1_left;
mod data_jis_l1_right;
mod data_jis_l2_left;
mod data_jis_l2_right;
mod data_jis_masks;
pub mod kanji;
pub mod rom_map;

pub use ank::{ank_8x16, ank_8x16_row, ank_8x8, ank_8x8_row};
pub use kanji::{
    decode_jis_16x16, decode_jis_row, has_jis_glyph, jis_16x16, jis_to_sjis, kuten_16x16,
    sjis_to_jis, FALLBACK_GLYPH_16X16, JIS_GLYPH_COUNT, JIS_L1_COUNT, JIS_L2_COUNT,
    JIS_NON_KANJI_COUNT,
};
pub use rom_map::{
    fmtowns_font16_read, fmtowns_jis_to_rom_offset, fmtowns_rom_offset_to_jis,
    pc88_jis_to_rom_addr, pc88_kanji_rom_read, pc88_rom_addr_to_jis, pc98_cg_port_to_jis,
    pc98_cg_read, FMTOWNS_ANK16_ROM_OFFSET, FMTOWNS_ANK8_ROM_OFFSET, FMTOWNS_FONT16_ROM_SIZE,
};
