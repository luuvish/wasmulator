// SPDX-License-Identifier: MIT
//! Hitachi SH7604 (SH-2) **`4 KiB` Unified 4-Way Set-Associative Cache** and
//! **`2 KiB` Cache-as-RAM Scratchpad (`0xC000_0000..=0xC000_07FF`)**.
//!
//! Hardware geometry per Hitachi SH7604 Hardware Manual Section 8:
//! - `64` sets (`addr[9:4]`) × `4` ways × `16` bytes per line = `4096` bytes.
//! - Write-through, write-no-allocate policy on `0x0000_0000..=0x1FFF_FFFF`.
//! - Cache-through bypass on `0x2000_0000..=0x3FFF_FFFF`.
//! - Associative purge on `0x4000_0000..=0x5FFF_FFFF`.
//! - Direct Address Array R/W on `0x6000_0000..=0x7FFF_FFFF` (way selected by `CCR.W1:W0`).
//! - Direct Data Array R/W on `0xC000_0000..=0xDFFF_FFFF` (`addr & 0xFFF`):
//!   - When `CCR.TW == 1` (Two-Way mode), Ways `0..=1` (`0xC000_0000..=0xC000_07FF`)
//!     operate as **`2 KiB` zero-wait Scratchpad RAM** untouched by cache replacement
//!     or `CCR.CP` cache purge, while Ways `2..=3` operate as a 2-way cache.
//! - True 6-bit per-set LRU replacement matching SH7604 Table 8.3.

use crate::Sh2Bus;

/// Number of cache sets (`64`, indexed by `addr[9:4]`).
pub const CACHE_SETS: usize = 64;

/// Number of associativity ways (`4`).
pub const CACHE_WAYS: usize = 4;

/// Bytes per cache line (`16`).
pub const CACHE_LINE_BYTES: usize = 16;

/// Total size of the SH7604 unified cache data array (`4 KiB`).
pub const CACHE_DATA_SIZE: usize = CACHE_SETS * CACHE_WAYS * CACHE_LINE_BYTES;

/// Size of the SH7604 Cache-as-RAM Scratchpad (`2 KiB`: Ways `0` and `1` at `0xC000_0000..=0xC000_07FF`).
pub const SCRATCHPAD_SIZE: usize = CACHE_DATA_SIZE / 2;

/// SH7604 Cache Control Register (`CCR`, `0xFFFF_FE92`) bit definitions.
pub mod ccr_bit {
    /// Cache Enable (`bit 0`).
    pub const CE: u8 = 1 << 0;
    /// Instruction Replacement Disable (`bit 1`).
    pub const ID: u8 = 1 << 1;
    /// Data Replacement Disable (`bit 2`).
    pub const OD: u8 = 1 << 2;
    /// Two-Way Mode (`bit 3`: Ways 0..1 = 2 KiB Scratchpad RAM, Ways 2..3 = 2-way cache).
    pub const TW: u8 = 1 << 3;
    /// Cache Purge (`bit 4`, write-only self-clearing; clears all valid & LRU bits).
    pub const CP: u8 = 1 << 4;
    /// Address Array Way select bits `W1:W0` (`bits 7..=6`).
    pub const WAY_SHIFT: u8 = 6;
    pub const WAY_MASK: u8 = 0xC0;
    /// Stored architectural bits (excludes self-clearing `CP` and reserved bit 5).
    pub const STORED_MASK: u8 = 0xCF;
}

/// Tag & valid/LRU metadata for one cache set (`4` ways).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CacheSetMeta {
    /// 19-bit physical tags (`PA[28:10]`) for Ways `0..=3`.
    pub tags: [u32; CACHE_WAYS],
    /// Bitmask of valid ways (`bit w` = Way `w` valid).
    pub valid_mask: u8,
    /// 6-bit true-LRU age matrix (`bits 5..=0`).
    pub lru: u8,
}

impl CacheSetMeta {
    pub const EMPTY: Self = Self {
        tags: [0; CACHE_WAYS],
        valid_mask: 0,
        lru: 0,
    };

    /// Update 6-bit true-LRU bits on access to `way` (Hitachi SH7604 Table 8.3).
    #[inline(always)]
    pub fn touch_lru(&mut self, way: usize) {
        self.lru = match way {
            0 => self.lru & 0b000_111,
            1 => (self.lru | 0b100_000) & 0b111_001,
            2 => (self.lru | 0b010_100) & 0b111_110,
            _ => (self.lru | 0b001_011) & 0b111_111,
        };
    }

    /// Select LRU replacement victim way (`0..=3` in 4-way mode; `2..=3` in Two-Way mode).
    #[inline(always)]
    pub const fn lru_victim(&self, two_way: bool) -> usize {
        if two_way {
            if (self.lru & 0b000_001) != 0 {
                2
            } else {
                3
            }
        } else if (self.lru & 0b111_000) == 0b111_000 {
            0
        } else if (self.lru & 0b100_110) == 0b000_110 {
            1
        } else if (self.lru & 0b010_101) == 0b000_001 {
            2
        } else {
            3
        }
    }
}

#[cfg(feature = "serde")]
mod serde_helpers {
    use super::{CacheSetMeta, CACHE_DATA_SIZE, CACHE_SETS};
    use serde::de::{SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};

    pub fn serialize_sets<S: Serializer>(
        arr: &[CacheSetMeta; CACHE_SETS],
        s: S,
    ) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeTuple;
        let mut tup = s.serialize_tuple(CACHE_SETS)?;
        for item in arr {
            tup.serialize_element(item)?;
        }
        tup.end()
    }

    pub fn deserialize_sets<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<[CacheSetMeta; CACHE_SETS], D::Error> {
        struct SetsVisitor;
        impl<'de> Visitor<'de> for SetsVisitor {
            type Value = [CacheSetMeta; CACHE_SETS];
            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("a 64-entry SH-2 cache set array")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [CacheSetMeta::EMPTY; CACHE_SETS];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }
        d.deserialize_tuple(CACHE_SETS, SetsVisitor)
    }

    pub fn serialize_data<S: Serializer>(
        arr: &[u8; CACHE_DATA_SIZE],
        s: S,
    ) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(arr)
    }

    pub fn deserialize_data<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<[u8; CACHE_DATA_SIZE], D::Error> {
        struct BytesVisitor;
        impl<'de> Visitor<'de> for BytesVisitor {
            type Value = [u8; CACHE_DATA_SIZE];
            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("a 4096-byte SH-2 cache data array")
            }
            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                if v.len() != CACHE_DATA_SIZE {
                    return Err(E::invalid_length(v.len(), &self));
                }
                let mut out = [0u8; CACHE_DATA_SIZE];
                out.copy_from_slice(v);
                Ok(out)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [0u8; CACHE_DATA_SIZE];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }
        d.deserialize_bytes(BytesVisitor)
    }
}

/// Complete Hitachi SH7604 `4 KiB` unified cache and `2 KiB` scratchpad RAM state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Sh2Cache {
    /// Cache Control Register (`0xFFFF_FE92`).
    pub ccr: u8,
    /// `64`-set tag, valid-bit, and 6-bit LRU metadata.
    #[cfg_attr(
        feature = "serde",
        serde(
            serialize_with = "serde_helpers::serialize_sets",
            deserialize_with = "serde_helpers::deserialize_sets"
        )
    )]
    pub sets: [CacheSetMeta; CACHE_SETS],
    /// `4 KiB` big-endian data array laid out directly as `(way << 10) | (set << 4) | byte`.
    ///
    /// Ways `0..=1` (`0..2048`) form the `2 KiB` Scratchpad RAM (`0xC000_0000..=0xC000_07FF`)
    /// when `CCR.TW == 1`.
    #[cfg_attr(
        feature = "serde",
        serde(
            serialize_with = "serde_helpers::serialize_data",
            deserialize_with = "serde_helpers::deserialize_data"
        )
    )]
    pub data: [u8; CACHE_DATA_SIZE],
}

impl Default for Sh2Cache {
    fn default() -> Self {
        Self::new()
    }
}

impl Sh2Cache {
    /// Construct power-on reset SH7604 cache state (disabled, invalidated, zeroed).
    pub const fn new() -> Self {
        Self {
            ccr: 0,
            sets: [CacheSetMeta::EMPTY; CACHE_SETS],
            data: [0; CACHE_DATA_SIZE],
        }
    }

    #[inline(always)]
    pub const fn enabled(&self) -> bool {
        (self.ccr & ccr_bit::CE) != 0
    }

    #[inline(always)]
    pub const fn two_way_mode(&self) -> bool {
        (self.ccr & ccr_bit::TW) != 0
    }

    #[inline(always)]
    pub const fn data_replace_disabled(&self) -> bool {
        (self.ccr & ccr_bit::OD) != 0
    }

    #[inline(always)]
    pub const fn addr_array_way(&self) -> usize {
        ((self.ccr >> ccr_bit::WAY_SHIFT) & 3) as usize
    }

    /// Write `CCR` (`0xFFFF_FE92`). Returns `true` if `CP` (Cache Purge) was triggered.
    #[inline]
    pub fn write_ccr(&mut self, val: u8) -> bool {
        self.ccr = val & ccr_bit::STORED_MASK;
        if (val & ccr_bit::CP) != 0 {
            self.purge_all();
            true
        } else {
            false
        }
    }

    /// Purge all valid and LRU bits across all 64 sets (preserving `data` / 2 KiB Scratchpad!).
    #[inline]
    pub fn purge_all(&mut self) {
        for set in &mut self.sets {
            set.valid_mask = 0;
            set.lru = 0;
        }
    }

    /// Associative purge (`0x4000_0000..=0x5FFF_FFFF`): invalidates any matching tag
    /// in set `addr[9:4]` without modifying LRU or data bytes.
    #[inline]
    pub fn associative_purge(&mut self, addr: u32) {
        let set_idx = ((addr >> 4) & 0x3F) as usize;
        let tag = (addr >> 10) & 0x7_FFFF;
        let set = &mut self.sets[set_idx];
        for w in 0..CACHE_WAYS {
            if (set.valid_mask & (1 << w)) != 0 && set.tags[w] == tag {
                set.valid_mask &= !(1 << w);
            }
        }
    }

    /// Direct Address Array read (`0x6000_0000..=0x7FFF_FFFF`):
    /// returns `(tag[28:10] << 10) | (lru[5:0] << 4) | (valid << 2)`.
    #[inline]
    pub fn read_addr_array(&self, addr: u32) -> u32 {
        let set_idx = ((addr >> 4) & 0x3F) as usize;
        let way = self.addr_array_way();
        let set = &self.sets[set_idx];
        let v = u32::from((set.valid_mask >> way) & 1);
        (set.tags[way] << 10) | (u32::from(set.lru & 0x3F) << 4) | (v << 2)
    }

    /// Direct Address Array write (`0x6000_0000..=0x7FFF_FFFF`):
    /// updates tag, LRU, and valid bit for `(entry = addr[9:4], way = CCR.W1:W0)`.
    #[inline]
    pub fn write_addr_array(&mut self, addr: u32, val: u32) {
        let set_idx = ((addr >> 4) & 0x3F) as usize;
        let way = self.addr_array_way();
        let set = &mut self.sets[set_idx];
        set.tags[way] = (val >> 10) & 0x7_FFFF;
        set.lru = ((val >> 4) & 0x3F) as u8;
        if (val & 4) != 0 {
            set.valid_mask |= 1 << way;
        } else {
            set.valid_mask &= !(1 << way);
        }
    }

    // ---- Direct Data Array / 2 KiB Scratchpad (`0xC000_0000..=0xDFFF_FFFF`) ----

    #[inline(always)]
    pub fn data_array_read8(&self, offset: u32) -> u8 {
        self.data[(offset as usize) & (CACHE_DATA_SIZE - 1)]
    }

    #[inline(always)]
    pub fn data_array_read16(&self, offset: u32) -> u16 {
        let o = (offset as usize) & (CACHE_DATA_SIZE - 2);
        u16::from_be_bytes([self.data[o], self.data[o + 1]])
    }

    #[inline(always)]
    pub fn data_array_read32(&self, offset: u32) -> u32 {
        let o = (offset as usize) & (CACHE_DATA_SIZE - 4);
        u32::from_be_bytes([
            self.data[o],
            self.data[o + 1],
            self.data[o + 2],
            self.data[o + 3],
        ])
    }

    #[inline(always)]
    pub fn data_array_write8(&mut self, offset: u32, val: u8) {
        self.data[(offset as usize) & (CACHE_DATA_SIZE - 1)] = val;
    }

    #[inline(always)]
    pub fn data_array_write16(&mut self, offset: u32, val: u16) {
        let o = (offset as usize) & (CACHE_DATA_SIZE - 2);
        self.data[o..o + 2].copy_from_slice(&val.to_be_bytes());
    }

    #[inline(always)]
    pub fn data_array_write32(&mut self, offset: u32, val: u32) {
        let o = (offset as usize) & (CACHE_DATA_SIZE - 4);
        self.data[o..o + 4].copy_from_slice(&val.to_be_bytes());
    }

    // ---- Cached Area (`0x0000_0000..=0x1FFF_FFFF`) Lookup, Fill & Write-Through ----

    #[inline(always)]
    fn find_way(&self, set_idx: usize, tag: u32) -> Option<usize> {
        let set = &self.sets[set_idx];
        let start_way = if self.two_way_mode() { 2 } else { 0 };
        let mut w = start_way;
        while w < CACHE_WAYS {
            if (set.valid_mask & (1 << w)) != 0 && set.tags[w] == tag {
                return Some(w);
            }
            w += 1;
        }
        None
    }

    #[inline]
    fn fill_line<B: Sh2Bus>(&mut self, paddr: u32, set_idx: usize, tag: u32, bus: &mut B) -> usize {
        let two_way = self.two_way_mode();
        let way = self.sets[set_idx].lru_victim(two_way);
        let line_base = paddr & !0xF;
        let dst_base = (way << 10) | (set_idx << 4);
        for i in 0..4u32 {
            let word = bus.read32(line_base | (i << 2));
            let off = dst_base + ((i as usize) << 2);
            self.data[off..off + 4].copy_from_slice(&word.to_be_bytes());
        }
        let set = &mut self.sets[set_idx];
        set.tags[way] = tag;
        set.valid_mask |= 1 << way;
        set.touch_lru(way);
        way
    }

    /// Cached 8-bit read from `paddr` (`0x0000_0000..=0x1FFF_FFFF`, `CCR.CE == 1`).
    #[inline]
    pub fn read8<B: Sh2Bus>(&mut self, paddr: u32, bus: &mut B) -> u8 {
        let p = paddr & 0x1FFF_FFFF;
        let set_idx = ((p >> 4) & 0x3F) as usize;
        let tag = (p >> 10) & 0x7_FFFF;
        if let Some(way) = self.find_way(set_idx, tag) {
            self.sets[set_idx].touch_lru(way);
            return self.data[(way << 10) | (set_idx << 4) | ((p & 0xF) as usize)];
        }
        if self.data_replace_disabled() {
            return bus.read8(p);
        }
        let way = self.fill_line(p, set_idx, tag, bus);
        self.data[(way << 10) | (set_idx << 4) | ((p & 0xF) as usize)]
    }

    /// Cached 16-bit big-endian read from 2-byte aligned `paddr` (`CCR.CE == 1`).
    #[inline]
    pub fn read16<B: Sh2Bus>(&mut self, paddr: u32, bus: &mut B) -> u16 {
        let p = paddr & 0x1FFF_FFFF;
        let set_idx = ((p >> 4) & 0x3F) as usize;
        let tag = (p >> 10) & 0x7_FFFF;
        let way = if let Some(w) = self.find_way(set_idx, tag) {
            self.sets[set_idx].touch_lru(w);
            w
        } else if self.data_replace_disabled() {
            return bus.read16(p);
        } else {
            self.fill_line(p, set_idx, tag, bus)
        };
        let off = (way << 10) | (set_idx << 4) | ((p & 0xE) as usize);
        u16::from_be_bytes([self.data[off], self.data[off + 1]])
    }

    /// Cached 32-bit big-endian read from 4-byte aligned `paddr` (`CCR.CE == 1`).
    #[inline]
    pub fn read32<B: Sh2Bus>(&mut self, paddr: u32, bus: &mut B) -> u32 {
        let p = paddr & 0x1FFF_FFFF;
        let set_idx = ((p >> 4) & 0x3F) as usize;
        let tag = (p >> 10) & 0x7_FFFF;
        let way = if let Some(w) = self.find_way(set_idx, tag) {
            self.sets[set_idx].touch_lru(w);
            w
        } else if self.data_replace_disabled() {
            return bus.read32(p);
        } else {
            self.fill_line(p, set_idx, tag, bus)
        };
        let off = (way << 10) | (set_idx << 4) | ((p & 0xC) as usize);
        u32::from_be_bytes([
            self.data[off],
            self.data[off + 1],
            self.data[off + 2],
            self.data[off + 3],
        ])
    }

    /// Cached 8-bit write-through to `paddr` (`CCR.CE == 1`, write-no-allocate).
    #[inline]
    pub fn write8<B: Sh2Bus>(&mut self, paddr: u32, val: u8, bus: &mut B) {
        let p = paddr & 0x1FFF_FFFF;
        let set_idx = ((p >> 4) & 0x3F) as usize;
        let tag = (p >> 10) & 0x7_FFFF;
        if let Some(way) = self.find_way(set_idx, tag) {
            self.sets[set_idx].touch_lru(way);
            self.data[(way << 10) | (set_idx << 4) | ((p & 0xF) as usize)] = val;
        }
        bus.write8(p, val);
    }

    /// Cached 16-bit big-endian write-through to `paddr` (`CCR.CE == 1`, write-no-allocate).
    #[inline]
    pub fn write16<B: Sh2Bus>(&mut self, paddr: u32, val: u16, bus: &mut B) {
        let p = paddr & 0x1FFF_FFFF;
        let set_idx = ((p >> 4) & 0x3F) as usize;
        let tag = (p >> 10) & 0x7_FFFF;
        if let Some(way) = self.find_way(set_idx, tag) {
            self.sets[set_idx].touch_lru(way);
            let off = (way << 10) | (set_idx << 4) | ((p & 0xE) as usize);
            self.data[off..off + 2].copy_from_slice(&val.to_be_bytes());
        }
        bus.write16(p, val);
    }

    /// Cached 32-bit big-endian write-through to `paddr` (`CCR.CE == 1`, write-no-allocate).
    #[inline]
    pub fn write32<B: Sh2Bus>(&mut self, paddr: u32, val: u32, bus: &mut B) {
        let p = paddr & 0x1FFF_FFFF;
        let set_idx = ((p >> 4) & 0x3F) as usize;
        let tag = (p >> 10) & 0x7_FFFF;
        if let Some(way) = self.find_way(set_idx, tag) {
            self.sets[set_idx].touch_lru(way);
            let off = (way << 10) | (set_idx << 4) | ((p & 0xC) as usize);
            self.data[off..off + 4].copy_from_slice(&val.to_be_bytes());
        }
        bus.write32(p, val);
    }
}
