// SPDX-License-Identifier: MIT
//! Sharp X68000 / X68030 768 KiB Character Generator ROM (`$F00000..$FBFFFF`) backed by
//! clean-room embedded `wasmulator-jis-font` (zero extra RAM allocation) with seamless
//! override when an optional local 768 KiB BYO `x68k-cgrom` image is mounted.
//!
//! Sharp X68000 CGROM physical offset map (`offset = addr - 0xF00000`):
//! - `0x00000..0x05DFF`: 16×16 JIS Non-Kanji (Ku 1..8, 94 chars/row × 32 B)
//! - `0x05E00..0x1D5FF`: 16×16 JIS Level 1 Kanji (Ku 16..47, 94 chars/row × 32 B)
//! - `0x1D600..0x39FFF`: 16×16 JIS Level 2 Kanji (Ku 48..84, 94 chars/row × 32 B)
//! - `0x3A000..0x3AFFF`: 8×16 ANK (256 chars × 16 B)
//! - `0x3B000..0x3B7FF`: 8×8 ANK (256 chars × 8 B)
//! - `0x3B800..0x3BFFF`: 8×8 ANK mirror / half-size ANK
//! - `0x3C000..0x3FFFF`: 6×12 / 12×12 auxiliary ANK
//! - `0x40000..0xBFFFF`: 24×24 JIS Kanji & ANK (synthesized on-the-fly from 16×16 `jis-font`)

use wasmulator_jis_font::{ank_8x16_row, ank_8x8_row, decode_jis_row, sjis_to_jis};

use crate::profile::X68K_CGROM_BYTES;

const NON_KANJI_BASE: usize = 0x00000;
const L1_KANJI_BASE: usize = 0x05E00;
const L2_KANJI_BASE: usize = 0x1D600;
const ANK_8X16_BASE: usize = 0x3A000;
const ANK_8X8_BASE: usize = 0x3B000;
const ANK_8X8_MIRROR: usize = 0x3B800;
const KANJI_24_NON_BASE: usize = 0x40000;
const KANJI_24_L1_BASE: usize = 0x4D380;
const KANJI_24_L2_BASE: usize = 0x82E80;

/// Sharp X68000 CGROM controller: zero-allocation embedded `jis-font` synthesis or BYO 768 KiB ROM.
#[derive(Clone, Debug, Default)]
pub struct X68kCgrom {
    byo_rom: Option<Vec<u8>>,
}

impl X68kCgrom {
    pub const fn new() -> Self {
        Self { byo_rom: None }
    }

    #[inline]
    pub fn has_byo(&self) -> bool {
        self.byo_rom.is_some()
    }

    pub fn mount_byo(&mut self, bytes: Vec<u8>) {
        debug_assert_eq!(bytes.len(), X68K_CGROM_BYTES);
        self.byo_rom = Some(bytes);
    }

    pub fn clear_byo(&mut self) {
        self.byo_rom = None;
    }

    /// Reads one byte from CGROM at `offset` (`0..0xC0000`, mapped at `$F00000..$FBFFFF`).
    #[inline]
    pub fn read8(&self, offset: usize) -> u8 {
        if offset >= X68K_CGROM_BYTES {
            return 0xFF;
        }
        if let Some(rom) = self.byo_rom.as_deref() {
            return rom[offset];
        }
        synthesize_cgrom_byte(offset)
    }

    /// Reads one big-endian 16-bit word from CGROM at even `offset`.
    #[inline]
    pub fn read16(&self, offset: usize) -> u16 {
        let hi = self.read8(offset);
        let lo = self.read8(offset.wrapping_add(1));
        u16::from_be_bytes([hi, lo])
    }

    /// Fetches an 8×8 ANK glyph (8 rows × 1 byte) from active CGROM (BYO or embedded `jis-font`).
    pub fn read_ank_8x8(&self, code: u8, out: &mut [u8; 8]) {
        let base = ANK_8X8_BASE + usize::from(code) * 8;
        for (row, dst) in out.iter_mut().enumerate() {
            *dst = self.read8(base + row);
        }
    }

    /// Fetches an 8×16 ANK glyph (16 rows × 1 byte) from active CGROM (BYO or embedded `jis-font`).
    pub fn read_ank_8x16(&self, code: u8, out: &mut [u8; 16]) {
        let base = ANK_8X16_BASE + usize::from(code) * 16;
        for (row, dst) in out.iter_mut().enumerate() {
            *dst = self.read8(base + row);
        }
    }

    /// Fetches a 16×16 JIS Kanji glyph (16 rows × 2 bytes) for 7-bit JIS code `jis`.
    pub fn read_jis_16x16(&self, jis: u16, out: &mut [u8; 32]) -> bool {
        if let Some(base) = jis_16x16_cgrom_offset(jis) {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = self.read8(base + i);
            }
            true
        } else {
            out.fill(0);
            false
        }
    }

    /// Fetches a 16×16 Shift-JIS glyph (16 rows × 2 bytes) for Shift-JIS code `sjis`.
    pub fn read_sjis_16x16(&self, sjis: u16, out: &mut [u8; 32]) -> bool {
        let Some(jis) = sjis_to_jis(sjis) else {
            out.fill(0);
            return false;
        };
        self.read_jis_16x16(jis, out)
    }

    /// Fetches a 24×24 Shift-JIS glyph (24 rows × 3 bytes = 72 bytes).
    pub fn read_sjis_24x24(&self, sjis: u16, out: &mut [u8; 72]) -> bool {
        let Some(jis) = sjis_to_jis(sjis) else {
            out.fill(0);
            return false;
        };
        let Some(base) = jis_24x24_cgrom_offset(jis) else {
            out.fill(0);
            return false;
        };
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = self.read8(base + i);
        }
        true
    }
}

/// Maps 7-bit JIS X 0208 code (`0x2121..=0x7426`) to its 16×16 CGROM byte offset.
#[inline]
pub const fn jis_16x16_cgrom_offset(jis: u16) -> Option<usize> {
    let hi = (jis >> 8) as u8;
    let lo = (jis & 0xFF) as u8;
    if hi < 0x21 || hi > 0x74 || lo < 0x21 || lo > 0x7E {
        return None;
    }
    let ku = (hi - 0x20) as usize;
    let ten = (lo - 0x20) as usize;
    if ku <= 8 {
        Some(NON_KANJI_BASE + ((ku - 1) * 94 + (ten - 1)) * 32)
    } else if ku >= 16 && ku <= 47 {
        Some(L1_KANJI_BASE + ((ku - 16) * 94 + (ten - 1)) * 32)
    } else if ku >= 48 && ku <= 84 {
        Some(L2_KANJI_BASE + ((ku - 48) * 94 + (ten - 1)) * 32)
    } else {
        None
    }
}

/// Maps 7-bit JIS X 0208 code (`0x2121..=0x7426`) to its 24×24 CGROM byte offset.
#[inline]
pub const fn jis_24x24_cgrom_offset(jis: u16) -> Option<usize> {
    let hi = (jis >> 8) as u8;
    let lo = (jis & 0xFF) as u8;
    if hi < 0x21 || hi > 0x74 || lo < 0x21 || lo > 0x7E {
        return None;
    }
    let ku = (hi - 0x20) as usize;
    let ten = (lo - 0x20) as usize;
    if ku <= 8 {
        Some(KANJI_24_NON_BASE + ((ku - 1) * 94 + (ten - 1)) * 72)
    } else if ku >= 16 && ku <= 47 {
        Some(KANJI_24_L1_BASE + ((ku - 16) * 94 + (ten - 1)) * 72)
    } else if ku >= 48 && ku <= 84 {
        Some(KANJI_24_L2_BASE + ((ku - 48) * 94 + (ten - 1)) * 72)
    } else {
        None
    }
}

/// Synthesizes any byte in the 768 KiB X68000 CGROM space on-the-fly from `wasmulator-jis-font`.
fn synthesize_cgrom_byte(offset: usize) -> u8 {
    if offset < L1_KANJI_BASE {
        // 16x16 Non-Kanji (Ku 1..=8)
        let glyph = offset >> 5;
        let ku = (glyph / 94) + 1;
        let ten = (glyph % 94) + 1;
        if ku <= 8 {
            let jis = (((ku + 0x20) as u16) << 8) | ((ten + 0x20) as u16);
            let row = ((offset >> 1) & 0x0F) as u8;
            if let Some((l, r)) = decode_jis_row(jis, row) {
                return if (offset & 1) == 0 { l } else { r };
            }
        }
        0
    } else if offset < L2_KANJI_BASE {
        // 16x16 Level 1 Kanji (Ku 16..=47)
        let rel = offset - L1_KANJI_BASE;
        let glyph = rel >> 5;
        let ku = (glyph / 94) + 16;
        let ten = (glyph % 94) + 1;
        if ku <= 47 {
            let jis = (((ku + 0x20) as u16) << 8) | ((ten + 0x20) as u16);
            let row = ((rel >> 1) & 0x0F) as u8;
            if let Some((l, r)) = decode_jis_row(jis, row) {
                return if (rel & 1) == 0 { l } else { r };
            }
        }
        0
    } else if offset < ANK_8X16_BASE {
        // 16x16 Level 2 Kanji (Ku 48..=84)
        let rel = offset - L2_KANJI_BASE;
        let glyph = rel >> 5;
        let ku = (glyph / 94) + 48;
        let ten = (glyph % 94) + 1;
        if ku <= 84 {
            let jis = (((ku + 0x20) as u16) << 8) | ((ten + 0x20) as u16);
            let row = ((rel >> 1) & 0x0F) as u8;
            if let Some((l, r)) = decode_jis_row(jis, row) {
                return if (rel & 1) == 0 { l } else { r };
            }
        }
        0
    } else if offset < ANK_8X8_BASE {
        // 8x16 ANK (256 x 16 B)
        let rel = offset - ANK_8X16_BASE;
        let code = (rel >> 4) as u8;
        let row = (rel & 0x0F) as u8;
        ank_8x16_row(code, row)
    } else if offset < ANK_8X8_MIRROR {
        // 8x8 ANK (256 x 8 B)
        let rel = offset - ANK_8X8_BASE;
        let code = (rel >> 3) as u8;
        let row = (rel & 0x07) as u8;
        ank_8x8_row(code, row)
    } else if offset < 0x3C000 {
        // 8x8 ANK mirror
        let rel = offset - ANK_8X8_MIRROR;
        let code = (rel >> 3) as u8;
        let row = (rel & 0x07) as u8;
        ank_8x8_row(code, row)
    } else if offset < KANJI_24_NON_BASE {
        // 12x12 / 6x12 area: derive cleanly from 8x16 ANK
        let rel = offset - 0x3C000;
        let code = ((rel / 12) & 0xFF) as u8;
        let row = ((rel % 12) * 16 / 12) as u8;
        ank_8x16_row(code, row)
    } else {
        // 24x24 Kanji area ($F40000..$FBFFFF): nearest-neighbor 1.5x scale from 16x16 jis-font
        let (ku_base, rel) = if offset < KANJI_24_L1_BASE {
            (1usize, offset - KANJI_24_NON_BASE)
        } else if offset < KANJI_24_L2_BASE {
            (16usize, offset - KANJI_24_L1_BASE)
        } else {
            (48usize, offset - KANJI_24_L2_BASE)
        };
        let glyph = rel / 72;
        let within = rel % 72;
        let ku = ku_base + (glyph / 94);
        let ten = (glyph % 94) + 1;
        if ku > 84 {
            return 0;
        }
        let jis = (((ku + 0x20) as u16) << 8) | ((ten + 0x20) as u16);
        let row24 = within / 3;
        let byte_col = within % 3;
        let src_row = ((row24 * 16) / 24).min(15) as u8;
        let Some((l, r)) = decode_jis_row(jis, src_row) else {
            return 0;
        };
        let row16 = (u16::from(l) << 8) | u16::from(r);
        let mut out_byte = 0u8;
        for bit in 0..8usize {
            let x24 = byte_col * 8 + bit;
            let x16 = (x24 * 16) / 24;
            if ((row16 >> (15 - x16)) & 1) != 0 {
                out_byte |= 0x80 >> bit;
            }
        }
        out_byte
    }
}
