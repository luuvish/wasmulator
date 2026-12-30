// SPDX-License-Identifier: MIT
//! PowerVR2 `8 MiB` Video RAM (64-bit linear view & 32-bit bank-interleaved view),
//! dirty-page tracking, deterministic `no_std` math helpers, and 64-bit `xxhash64`
//! content hashing for texture deduplication.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Total Dreamcast PowerVR2 Video RAM size (`8 MiB = 0x0080_0000` bytes).
pub const PVR2_VRAM_BYTES: usize = 8 * 1024 * 1024;
/// Byte address mask within `8 MiB` VRAM.
pub const PVR2_VRAM_MASK: u32 = (PVR2_VRAM_BYTES as u32) - 1;
/// Dirty-page granularity (`4 KiB` = `2048` pages across `8 MiB` VRAM).
pub const VRAM_PAGE_SHIFT: u32 = 12;
/// Number of `u64` words in the 2048-page dirty bitmap (`2048 / 64 = 32`).
pub const VRAM_DIRTY_WORDS: usize = (PVR2_VRAM_BYTES >> VRAM_PAGE_SHIFT) / 64;

/// Maps an offset in the Dreamcast 32-bit VRAM area (`0x0500_0000..0x057F_FFFF`) into
/// the native 64-bit linear VRAM byte offset (`0x0400_0000..0x047F_FFFF`).
///
/// Dreamcast's 8 MiB SGRAM consists of two 4 MiB 32-bit banks interleaved every 32-bit
/// dword in the 64-bit area, while the 32-bit area exposes Bank 0 at `0x000000..0x3FFFFF`
/// and Bank 1 at `0x400000..0x7FFFFF`.
#[inline]
pub const fn map_32bit_to_64bit(addr: u32) -> usize {
    let a = addr & PVR2_VRAM_MASK;
    (((a & 0x003F_FFFC) << 1) | ((a & 0x0040_0000) >> 20) | (a & 3)) as usize
}

/// Inverse mapping: maps a native 64-bit linear VRAM byte offset into the 32-bit area offset.
#[inline]
pub const fn map_64bit_to_32bit(addr: u32) -> usize {
    let a = addr & PVR2_VRAM_MASK;
    (((a & 0x007F_FFF8) >> 1) | ((a & 0x0000_0004) << 20) | (a & 3)) as usize
}

/// Deterministic `no_std` IEEE-754 power of two `2.0^exp` (`exp` in `-126..=127`).
#[inline]
pub const fn pow2_i32(exp: i32) -> f32 {
    let biased = if exp < -126 {
        1
    } else if exp > 127 {
        254
    } else {
        (exp + 127) as u32
    };
    f32::from_bits(biased << 23)
}

/// Deterministic `no_std` `floor(x)` without requiring `std` or `libm`.
#[inline]
pub fn floor_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let i = x as i64;
    let f = i as f32;
    if x < f {
        (i - 1) as f32
    } else {
        f
    }
}

/// Deterministic `no_std` `ceil(x)` without requiring `std` or `libm`.
#[inline]
pub fn ceil_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let i = x as i64;
    let f = i as f32;
    if x > f {
        (i + 1) as f32
    } else {
        f
    }
}

/// Deterministic `no_std` `fract(x) = x - floor(x)` in `[0.0, 1.0)`.
#[inline]
pub fn fract_f32(x: f32) -> f32 {
    x - floor_f32(x)
}

/// Deterministic `no_std` base-2 logarithm `log2(x)` for positive finite `f32`
/// (bit-exact across native & WASM without `std`/`libm`).
#[inline]
pub fn log2_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return -126.0;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000); // [1.0, 2.0)
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    // (2 / ln(2)) * y * (1 + y^2/3 + y^4/5)
    let frac = 2.885_39 * y * (1.0 + y2 * (0.333_333_34 + y2 * 0.2));
    exp as f32 + frac
}

/// Deterministic `no_std` rounding of normalized `[0.0, 1.0]` float into `u8`.
#[inline]
pub fn norm_to_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    (c * 255.0 + 0.5) as u8
}

/// Deterministic 64-bit `xxhash64` (clean-room safe Rust, `no_std`, bit-exact across native & WASM).
pub fn xxhash64(data: &[u8], seed: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    let round = |acc: u64, input: u64| -> u64 {
        acc.wrapping_add(input.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1)
    };
    let merge_round = |mut acc: u64, val: u64| -> u64 {
        let v = round(0, val);
        acc ^= v;
        acc.wrapping_mul(P1).wrapping_add(P4)
    };
    let read_u64 = |b: &[u8]| -> u64 {
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    };
    let read_u32 = |b: &[u8]| -> u32 { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) };

    let len = data.len();
    let mut i = 0usize;
    let mut h64: u64;

    if len >= 32 {
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);

        while i + 32 <= len {
            v1 = round(v1, read_u64(&data[i..i + 8]));
            v2 = round(v2, read_u64(&data[i + 8..i + 16]));
            v3 = round(v3, read_u64(&data[i + 16..i + 24]));
            v4 = round(v4, read_u64(&data[i + 24..i + 32]));
            i += 32;
        }

        h64 = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h64 = merge_round(h64, v1);
        h64 = merge_round(h64, v2);
        h64 = merge_round(h64, v3);
        h64 = merge_round(h64, v4);
    } else {
        h64 = seed.wrapping_add(P5);
    }

    h64 = h64.wrapping_add(len as u64);

    while i + 8 <= len {
        let k1 = round(0, read_u64(&data[i..i + 8]));
        h64 ^= k1;
        h64 = h64.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        i += 8;
    }

    if i + 4 <= len {
        let k1 = u64::from(read_u32(&data[i..i + 4])).wrapping_mul(P1);
        h64 ^= k1;
        h64 = h64.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        i += 4;
    }

    while i < len {
        h64 ^= u64::from(data[i]).wrapping_mul(P5);
        h64 = h64.rotate_left(11).wrapping_mul(P1);
        i += 1;
    }

    h64 ^= h64 >> 33;
    h64 = h64.wrapping_mul(P2);
    h64 ^= h64 >> 29;
    h64 = h64.wrapping_mul(P3);
    h64 ^= h64 >> 32;
    h64
}

/// PowerVR2 `8 MiB` Video RAM backing store with 64-bit linear & 32-bit interleaved views
/// and 4 KiB dirty-page tracking.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Pvr2Vram {
    /// Native 64-bit linear 8 MiB VRAM storage (`0x0400_0000..0x047F_FFFF`).
    pub data: Vec<u8>,
    /// Monotonic write generation counter (bumped on VRAM writes for cache coherency).
    pub write_epoch: u64,
    /// 2048-bit dirty-page bitmap (one bit per 4 KiB page; skipped in SaveStates).
    #[cfg_attr(feature = "serde", serde(skip))]
    dirty_pages: [u64; VRAM_DIRTY_WORDS],
}

impl Default for Pvr2Vram {
    fn default() -> Self {
        Self::new()
    }
}

impl Pvr2Vram {
    /// Allocates a zero-initialized `8 MiB` VRAM bank.
    pub fn new() -> Self {
        Self {
            data: vec![0u8; PVR2_VRAM_BYTES],
            write_epoch: 0,
            dirty_pages: [0u64; VRAM_DIRTY_WORDS],
        }
    }

    /// Clears all `8 MiB` of VRAM to zero and resets dirty-page tracking.
    pub fn reset(&mut self) {
        self.data.fill(0);
        self.write_epoch = 0;
        self.dirty_pages = [0u64; VRAM_DIRTY_WORDS];
    }

    /// Restores invariants after `serde` deserialization (guarantees exact `8 MiB` size).
    pub fn post_load_restore(&mut self) {
        if self.data.len() != PVR2_VRAM_BYTES {
            self.data.resize(PVR2_VRAM_BYTES, 0);
        }
        self.dirty_pages = [u64::MAX; VRAM_DIRTY_WORDS];
    }

    #[inline]
    fn mark_dirty(&mut self, offset64: usize) {
        let page = (offset64 & (PVR2_VRAM_BYTES - 1)) >> VRAM_PAGE_SHIFT;
        self.dirty_pages[page >> 6] |= 1u64 << (page & 63);
        self.write_epoch = self.write_epoch.wrapping_add(1);
    }

    /// Marks all pages overlapping `[offset64, offset64 + len)` dirty.
    pub fn mark_range_dirty(&mut self, offset64: usize, len: usize) {
        if len == 0 {
            return;
        }
        let start_page = (offset64 & (PVR2_VRAM_BYTES - 1)) >> VRAM_PAGE_SHIFT;
        let end_page = (offset64.saturating_add(len - 1) & (PVR2_VRAM_BYTES - 1)) >> VRAM_PAGE_SHIFT;
        if start_page <= end_page {
            for p in start_page..=end_page {
                self.dirty_pages[p >> 6] |= 1u64 << (p & 63);
            }
        } else {
            for p in start_page..(PVR2_VRAM_BYTES >> VRAM_PAGE_SHIFT) {
                self.dirty_pages[p >> 6] |= 1u64 << (p & 63);
            }
            for p in 0..=end_page {
                self.dirty_pages[p >> 6] |= 1u64 << (p & 63);
            }
        }
        self.write_epoch = self.write_epoch.wrapping_add(1);
    }

    /// Returns true if any 4 KiB page overlapping `[offset64, offset64 + len)` is dirty.
    pub fn is_range_dirty(&self, offset64: usize, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let start_page = (offset64 & (PVR2_VRAM_BYTES - 1)) >> VRAM_PAGE_SHIFT;
        let end_page = (offset64.saturating_add(len - 1) & (PVR2_VRAM_BYTES - 1)) >> VRAM_PAGE_SHIFT;
        if start_page <= end_page {
            for p in start_page..=end_page {
                if (self.dirty_pages[p >> 6] & (1u64 << (p & 63))) != 0 {
                    return true;
                }
            }
            false
        } else {
            true
        }
    }

    /// Clears all dirty-page flags.
    pub fn clear_dirty_pages(&mut self) {
        self.dirty_pages = [0u64; VRAM_DIRTY_WORDS];
    }

    // ---- 64-bit Linear VRAM Area (`0x0400_0000..0x047F_FFFF`) ----

    #[inline]
    pub fn read64_u8(&self, addr: u32) -> u8 {
        self.data[(addr & PVR2_VRAM_MASK) as usize]
    }

    #[inline]
    pub fn read64_u16(&self, addr: u32) -> u16 {
        let off = (addr & PVR2_VRAM_MASK & !1) as usize;
        u16::from_le_bytes([self.data[off], self.data[off + 1]])
    }

    #[inline]
    pub fn read64_u32(&self, addr: u32) -> u32 {
        let off = (addr & PVR2_VRAM_MASK & !3) as usize;
        u32::from_le_bytes([
            self.data[off],
            self.data[off + 1],
            self.data[off + 2],
            self.data[off + 3],
        ])
    }

    #[inline]
    pub fn write64_u8(&mut self, addr: u32, val: u8) {
        let off = (addr & PVR2_VRAM_MASK) as usize;
        self.data[off] = val;
        self.mark_dirty(off);
    }

    #[inline]
    pub fn write64_u16(&mut self, addr: u32, val: u16) {
        let off = (addr & PVR2_VRAM_MASK & !1) as usize;
        let b = val.to_le_bytes();
        self.data[off] = b[0];
        self.data[off + 1] = b[1];
        self.mark_dirty(off);
    }

    #[inline]
    pub fn write64_u32(&mut self, addr: u32, val: u32) {
        let off = (addr & PVR2_VRAM_MASK & !3) as usize;
        let b = val.to_le_bytes();
        self.data[off..off + 4].copy_from_slice(&b);
        self.mark_dirty(off);
    }

    /// Bulk-writes a slice into the 64-bit linear VRAM area (wrapping safely at `8 MiB`).
    pub fn write64_slice(&mut self, addr: u32, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        let start = (addr & PVR2_VRAM_MASK) as usize;
        let first_len = src.len().min(PVR2_VRAM_BYTES - start);
        self.data[start..start + first_len].copy_from_slice(&src[..first_len]);
        self.mark_range_dirty(start, first_len);
        if first_len < src.len() {
            let rem = &src[first_len..];
            let rem_len = rem.len().min(PVR2_VRAM_BYTES);
            self.data[..rem_len].copy_from_slice(&rem[..rem_len]);
            self.mark_range_dirty(0, rem_len);
        }
    }

    // ---- 32-bit Bank-Interleaved VRAM Area (`0x0500_0000..0x057F_FFFF`) ----

    #[inline]
    pub fn read32_area_u8(&self, addr: u32) -> u8 {
        self.data[map_32bit_to_64bit(addr)]
    }

    #[inline]
    pub fn read32_area_u16(&self, addr: u32) -> u16 {
        let off = map_32bit_to_64bit(addr & !1);
        u16::from_le_bytes([self.data[off], self.data[off + 1]])
    }

    #[inline]
    pub fn read32_area_u32(&self, addr: u32) -> u32 {
        let off = map_32bit_to_64bit(addr & !3);
        u32::from_le_bytes([
            self.data[off],
            self.data[off + 1],
            self.data[off + 2],
            self.data[off + 3],
        ])
    }

    #[inline]
    pub fn write32_area_u8(&mut self, addr: u32, val: u8) {
        let off = map_32bit_to_64bit(addr);
        self.data[off] = val;
        self.mark_dirty(off);
    }

    #[inline]
    pub fn write32_area_u16(&mut self, addr: u32, val: u16) {
        let off = map_32bit_to_64bit(addr & !1);
        let b = val.to_le_bytes();
        self.data[off] = b[0];
        self.data[off + 1] = b[1];
        self.mark_dirty(off);
    }

    #[inline]
    pub fn write32_area_u32(&mut self, addr: u32, val: u32) {
        let off = map_32bit_to_64bit(addr & !3);
        let b = val.to_le_bytes();
        self.data[off..off + 4].copy_from_slice(&b);
        self.mark_dirty(off);
    }
}
