// SPDX-License-Identifier: MIT
//! O(1) zero-allocation JIS X 0208 16x16 glyph decoder and Shift-JIS <-> JIS converters.

use crate::data_jis_l1_left::L1_LEFT_DATA;
use crate::data_jis_l1_right::L1_RIGHT_DATA;
use crate::data_jis_l2_left::L2_LEFT_DATA;
use crate::data_jis_l2_right::L2_RIGHT_DATA;
use crate::data_jis_masks::{
    L1_LEFT_CHUNKS, L1_LEFT_MASKS, L1_RIGHT_CHUNKS, L1_RIGHT_MASKS, L2_LEFT_CHUNKS, L2_LEFT_MASKS,
    L2_RIGHT_CHUNKS, L2_RIGHT_MASKS, NK_KU_BASES, NK_KU_MASKS,
};

/// Number of Non-Kanji glyphs (Ku 1..=8: symbols, Latin, Greek, Cyrillic, Kana, box-drawing).
pub const JIS_NON_KANJI_COUNT: usize = 524;

/// Number of Level 1 table entries (524 Non-Kanji + 2,965 Level 1 Kanji across Ku 1..=47).
pub const JIS_L1_COUNT: usize = 3_489;

/// Number of Level 2 Kanji glyphs (Ku 48..=84).
pub const JIS_L2_COUNT: usize = 3_390;

/// Total number of embedded JIS X 0208 16x16 glyphs.
pub const JIS_GLYPH_COUNT: usize = JIS_L1_COUNT + JIS_L2_COUNT;

/// Clean hollow 14x14 fallback box returned when decoding an unmapped JIS code.
pub const FALLBACK_GLYPH_16X16: [u8; 32] = [
    0x00, 0x00, // row 0
    0x7F, 0xFE, // row 1
    0x40, 0x02, // row 2
    0x40, 0x02, // row 3
    0x40, 0x02, // row 4
    0x40, 0x02, // row 5
    0x40, 0x02, // row 6
    0x40, 0x02, // row 7
    0x40, 0x02, // row 8
    0x40, 0x02, // row 9
    0x40, 0x02, // row 10
    0x40, 0x02, // row 11
    0x40, 0x02, // row 12
    0x40, 0x02, // row 13
    0x7F, 0xFE, // row 14
    0x00, 0x00, // row 15
];

/// Maps a 7-bit JIS X 0208 code (`0x2121..=0x7426`) to `(is_level2, dense_index)` in O(1).
#[inline]
const fn jis_to_slot(jis: u16) -> Option<(bool, usize)> {
    let hi = (jis >> 8) as u8;
    let lo = (jis & 0xFF) as u8;
    if hi < 0x21 || hi > 0x74 || lo < 0x21 || lo > 0x7E {
        return None;
    }
    let ku = (hi - 0x20) as usize;
    let ten = (lo - 0x20) as usize;

    if ku <= 8 {
        let mask = NK_KU_MASKS[ku - 1];
        let bit = 1u128 << (ten - 1);
        if (mask & bit) == 0 {
            return None;
        }
        let within = (mask & (bit - 1)).count_ones() as usize;
        Some((false, NK_KU_BASES[ku - 1] as usize + within))
    } else if ku >= 16 && ku <= 47 {
        if ku == 47 && ten > 51 {
            return None;
        }
        let idx = JIS_NON_KANJI_COUNT + (ku - 16) * 94 + (ten - 1);
        Some((false, idx))
    } else if ku >= 48 && ku <= 84 {
        if ku == 84 && ten > 6 {
            return None;
        }
        let idx = (ku - 48) * 94 + (ten - 1);
        Some((true, idx))
    } else {
        None
    }
}

/// Reads a single byte from a little-endian packed `u64` slice without unsafe code.
#[inline]
const fn read_packed_byte(words: &[u64], byte_offset: usize) -> u8 {
    ((words[byte_offset >> 3] >> ((byte_offset & 7) << 3)) & 0xFF) as u8
}

/// Computes the byte offset in `data` for glyph `idx` in O(1) (at most 15 popcnt steps).
#[inline]
fn plane_glyph_offset(masks: &[u16], chunks: &[u16], idx: usize) -> usize {
    let chunk = idx >> 4;
    let base = chunk << 4;
    let mut off = chunks[chunk] as usize;
    let mut j = base;
    while j < idx {
        off += masks[j].count_ones() as usize;
        j += 1;
    }
    off
}

/// Decodes one 8x16 half-plane into interleaved rows (`out[row * 2 + col]`).
#[inline]
fn decode_half_plane(
    masks: &[u16],
    chunks: &[u16],
    data: &[u64],
    idx: usize,
    col: usize,
    out: &mut [u8; 32],
) {
    let mut off = plane_glyph_offset(masks, chunks, idx);
    let mask = masks[idx];
    let mut prev = 0u8;
    let mut row = 0usize;
    while row < 16 {
        if (mask & (1u16 << row)) != 0 {
            prev = read_packed_byte(data, off);
            off += 1;
        }
        out[row * 2 + col] = prev;
        row += 1;
    }
}

/// Decodes a single row (`0..=15`) of one 8x16 half-plane in O(1).
#[inline]
fn decode_half_row(masks: &[u16], chunks: &[u16], data: &[u64], idx: usize, row: u8) -> u8 {
    let mask = masks[idx];
    // Bits 0..=row that are set indicate byte updates up to and including `row`.
    let up_to_mask = mask & ((2u32 << row) - 1) as u16;
    let count = up_to_mask.count_ones() as usize;
    if count == 0 {
        return 0;
    }
    let off = plane_glyph_offset(masks, chunks, idx) + count - 1;
    read_packed_byte(data, off)
}

/// Returns `true` if `jis` (`0x2121..=0x7426`) is a valid mapped JIS X 0208 glyph.
#[inline]
pub const fn has_jis_glyph(jis: u16) -> bool {
    jis_to_slot(jis).is_some()
}

/// Decodes a 16x16 JIS X 0208 glyph into `out` (16 rows x 2 bytes, MSB-first).
///
/// Returns `true` if `jis` is mapped (including `0x2121` ideographic space), or writes
/// [`FALLBACK_GLYPH_16X16`] and returns `false` when unmapped.
#[inline]
pub fn decode_jis_16x16(jis: u16, out: &mut [u8; 32]) -> bool {
    let Some((is_l2, idx)) = jis_to_slot(jis) else {
        *out = FALLBACK_GLYPH_16X16;
        return false;
    };
    if is_l2 {
        decode_half_plane(L2_LEFT_MASKS, L2_LEFT_CHUNKS, L2_LEFT_DATA, idx, 0, out);
        decode_half_plane(L2_RIGHT_MASKS, L2_RIGHT_CHUNKS, L2_RIGHT_DATA, idx, 1, out);
    } else {
        decode_half_plane(L1_LEFT_MASKS, L1_LEFT_CHUNKS, L1_LEFT_DATA, idx, 0, out);
        decode_half_plane(L1_RIGHT_MASKS, L1_RIGHT_CHUNKS, L1_RIGHT_DATA, idx, 1, out);
    }
    true
}

/// Decodes a single scanline row (`0..=15`) of a mapped JIS X 0208 glyph as `(left, right)`.
///
/// Returns `None` if `jis` is unmapped. Faster than decoding all 16 rows when servicing
/// hardware Kanji ROM I/O port reads one scanline at a time.
#[inline]
pub fn decode_jis_row(jis: u16, row: u8) -> Option<(u8, u8)> {
    let (is_l2, idx) = jis_to_slot(jis)?;
    let r = row & 0x0F;
    if is_l2 {
        let left = decode_half_row(L2_LEFT_MASKS, L2_LEFT_CHUNKS, L2_LEFT_DATA, idx, r);
        let right = decode_half_row(L2_RIGHT_MASKS, L2_RIGHT_CHUNKS, L2_RIGHT_DATA, idx, r);
        Some((left, right))
    } else {
        let left = decode_half_row(L1_LEFT_MASKS, L1_LEFT_CHUNKS, L1_LEFT_DATA, idx, r);
        let right = decode_half_row(L1_RIGHT_MASKS, L1_RIGHT_CHUNKS, L1_RIGHT_DATA, idx, r);
        Some((left, right))
    }
}

/// Decodes and returns a 16x16 JIS X 0208 glyph (16 rows x 2 bytes, MSB-first).
///
/// Returns [`FALLBACK_GLYPH_16X16`] if `jis` is unmapped.
#[inline]
pub fn jis_16x16(jis: u16) -> [u8; 32] {
    let mut out = [0u8; 32];
    decode_jis_16x16(jis, &mut out);
    out
}

/// Decodes and returns a 16x16 JIS X 0208 glyph by 1-based Ku-Ten coordinates (`1..=94`).
///
/// Returns [`FALLBACK_GLYPH_16X16`] if `(ku, ten)` is out of range or unmapped.
#[inline]
pub fn kuten_16x16(ku: u8, ten: u8) -> [u8; 32] {
    if ku == 0 || ku > 94 || ten == 0 || ten > 94 {
        return FALLBACK_GLYPH_16X16;
    }
    let jis = (((ku + 0x20) as u16) << 8) | ((ten + 0x20) as u16);
    jis_16x16(jis)
}

/// Converts a 2-byte Shift-JIS code (`0x8140..=0x9FFC`, `0xE040..=0xEFFC`) to 7-bit JIS X 0208.
///
/// Returns `None` if `sjis` is outside the standard JIS X 0208 94x94 Ku-Ten Shift-JIS range
/// (including invalid trail byte `0x7F`).
#[inline]
pub const fn sjis_to_jis(sjis: u16) -> Option<u16> {
    let s1 = (sjis >> 8) as u8;
    let s2 = (sjis & 0xFF) as u8;

    let lead_valid = (s1 >= 0x81 && s1 <= 0x9F) || (s1 >= 0xE0 && s1 <= 0xEF);
    let trail_valid = (s2 >= 0x40 && s2 <= 0x7E) || (s2 >= 0x80 && s2 <= 0xFC);
    if !lead_valid || !trail_valid {
        return None;
    }

    let adjusted_s1 = if s1 <= 0x9F { s1 - 0x71 } else { s1 - 0xB1 };
    let (j1, j2) = if s2 >= 0x9F {
        ((adjusted_s1 << 1) + 2, s2 - 0x7E)
    } else {
        let sub = if s2 >= 0x80 { 0x20 } else { 0x1F };
        ((adjusted_s1 << 1) + 1, s2 - sub)
    };

    Some(((j1 as u16) << 8) | (j2 as u16))
}

/// Converts a 7-bit JIS X 0208 code (`0x2121..=0x7E7E`) to 2-byte Shift-JIS.
///
/// Returns `None` if either byte is outside `0x21..=0x7E`.
#[inline]
pub const fn jis_to_sjis(jis: u16) -> Option<u16> {
    let j1 = (jis >> 8) as u8;
    let j2 = (jis & 0xFF) as u8;
    if j1 < 0x21 || j1 > 0x7E || j2 < 0x21 || j2 > 0x7E {
        return None;
    }

    let s1 = ((j1 - 0x21) >> 1) + if j1 <= 0x5E { 0x81 } else { 0xC1 };
    let s2 = if (j1 & 1) == 1 {
        j2 + if j2 < 0x60 { 0x1F } else { 0x20 }
    } else {
        j2 + 0x7E
    };

    Some(((s1 as u16) << 8) | (s2 as u16))
}
