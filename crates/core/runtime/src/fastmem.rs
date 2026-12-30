// SPDX-License-Identifier: MIT
//! 4 KiB Fastmem page table with Copy-on-Write ROM cheat pages and branchless Dirty-Page tracking.

use wasmulator_core_api::{CheatEntry, CheatKind};

/// 4 KiB page shift (`1 << 12 = 4096`).
pub const PAGE_SHIFT: usize = 12;
/// 4 KiB Fastmem page size in bytes.
pub const PAGE_SIZE: usize = 1 << PAGE_SHIFT;
/// Offset mask within a 4 KiB page (`0x0FFF`).
pub const PAGE_MASK: usize = PAGE_SIZE - 1;

/// Compact write-watch bitset tracking modified 4 KiB guest pages with zero hot-loop allocation.
///
/// Powers both O(dirty) Rewind XOR-delta snapshots and self-modifying-code invalidation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirtyPageBitset {
    words: Vec<u64>,
    num_pages: usize,
}

impl DirtyPageBitset {
    /// Allocates a bitset covering `num_pages` 4 KiB pages (all initialized clean).
    pub fn new(num_pages: usize) -> Self {
        let word_count = num_pages.div_ceil(64);
        Self {
            words: vec![0u64; word_count],
            num_pages,
        }
    }

    /// Allocates a bitset covering `byte_len` bytes rounded up to 4 KiB pages.
    pub fn for_byte_len(byte_len: usize) -> Self {
        Self::new(byte_len.div_ceil(PAGE_SIZE))
    }

    #[inline(always)]
    pub const fn num_pages(&self) -> usize {
        self.num_pages
    }

    #[inline(always)]
    pub fn word_len(&self) -> usize {
        self.words.len()
    }

    #[inline(always)]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Marks `page_idx` dirty using a branchless bitwise OR when within range.
    #[inline(always)]
    pub fn mark_dirty(&mut self, page_idx: usize) {
        let word_idx = page_idx >> 6;
        let bit = 1u64 << (page_idx & 63);
        if let Some(word) = self.words.get_mut(word_idx) {
            *word |= bit;
        }
    }

    /// Marks the 4 KiB page containing `addr` dirty.
    #[inline(always)]
    pub fn mark_addr_dirty(&mut self, addr: u32) {
        self.mark_dirty((addr as usize) >> PAGE_SHIFT);
    }

    /// Marks every tracked page dirty (e.g. after hard reset or SaveState load).
    pub fn mark_all_dirty(&mut self) {
        if self.num_pages == 0 {
            return;
        }
        self.words.fill(u64::MAX);
        let rem = self.num_pages & 63;
        if rem != 0 {
            if let Some(last) = self.words.last_mut() {
                *last = (1u64 << rem) - 1;
            }
        }
    }

    #[inline(always)]
    pub fn is_dirty(&self, page_idx: usize) -> bool {
        let word_idx = page_idx >> 6;
        self.words
            .get(word_idx)
            .map(|&w| (w & (1u64 << (page_idx & 63))) != 0)
            .unwrap_or(false)
    }

    /// Clears all dirty bits without deallocating.
    #[inline]
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Copies all dirty bit words into `out` (zero-padding any extra `out` words) and clears
    /// internal dirty bits.
    pub fn take_into(&mut self, out: &mut [u64]) {
        let copy_len = out.len().min(self.words.len());
        out[..copy_len].copy_from_slice(&self.words[..copy_len]);
        if out.len() > copy_len {
            out[copy_len..].fill(0);
        }
        self.words.fill(0);
    }

    /// Counts total dirty pages via hardware `popcnt`.
    pub fn count_dirty(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Invokes `f(page_idx)` for every set bit in `words` in ascending page order (`O(dirty)`).
    pub fn for_each_dirty_bit(words: &[u64], mut f: impl FnMut(usize)) {
        for (word_idx, &mut_word) in words.iter().enumerate() {
            let mut w = mut_word;
            let base = word_idx << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                f(base + tz);
                w &= w - 1;
            }
        }
    }

    /// Iterates over every dirty page index in ascending order (`O(dirty)`).
    pub fn dirty_pages(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.count_dirty());
        Self::for_each_dirty_bit(&self.words, |p| out.push(p));
        out
    }
}

/// Backing classification for a single 4 KiB Fastmem virtual page.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PageKind {
    Unmapped,
    /// Writable RAM page backed by `ram[backing_offset..backing_offset + 4096]`.
    Ram {
        backing_offset: usize,
        dirty_page_index: usize,
    },
    /// Read-only ROM page backed by `rom[backing_offset..backing_offset + 4096]`.
    Rom {
        backing_offset: usize,
    },
    /// Copy-on-Write ROM page patched by active ROM compare-and-replace cheats.
    CowRom {
        cow_page_index: usize,
        original_rom_offset: usize,
    },
    /// Memory-mapped I/O page dispatched to system register handlers.
    Mmio {
        handler_id: u16,
    },
}

/// Single entry in [`FastmemPageTable`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PageEntry {
    pub kind: PageKind,
}

impl Default for PageEntry {
    #[inline]
    fn default() -> Self {
        Self {
            kind: PageKind::Unmapped,
        }
    }
}

/// 4 KiB Fastmem page table supporting RAM/ROM/MMIO mapping, Copy-on-Write ROM cheat pages, and
/// integrated [`DirtyPageBitset`] write-watching.
#[derive(Clone, Debug)]
pub struct FastmemPageTable {
    pages: Vec<PageEntry>,
    cow_pool: Vec<[u8; PAGE_SIZE]>,
    dirty: DirtyPageBitset,
}

impl FastmemPageTable {
    /// Creates a page table covering `virtual_pages` 4 KiB pages (e.g., `16` for 64 KiB 6502/Z80,
    /// `4096` for 16 MiB SNES) and tracking `dirty_ram_pages` writable RAM pages.
    pub fn new(virtual_pages: usize, dirty_ram_pages: usize) -> Self {
        Self {
            pages: vec![PageEntry::default(); virtual_pages],
            cow_pool: Vec::new(),
            dirty: DirtyPageBitset::new(dirty_ram_pages),
        }
    }

    #[inline(always)]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    #[inline(always)]
    pub fn dirty_bitset(&self) -> &DirtyPageBitset {
        &self.dirty
    }

    #[inline(always)]
    pub fn dirty_bitset_mut(&mut self) -> &mut DirtyPageBitset {
        &mut self.dirty
    }

    #[inline(always)]
    pub fn entry(&self, virtual_page: usize) -> PageEntry {
        self.pages.get(virtual_page).copied().unwrap_or_default()
    }

    /// Maps virtual page `virtual_page` to writable RAM at `backing_offset`.
    #[inline]
    pub fn map_ram_page(
        &mut self,
        virtual_page: usize,
        backing_offset: usize,
        dirty_page_index: usize,
    ) {
        if let Some(slot) = self.pages.get_mut(virtual_page) {
            slot.kind = PageKind::Ram {
                backing_offset,
                dirty_page_index,
            };
        }
    }

    /// Maps virtual page `virtual_page` to read-only ROM at `backing_offset`.
    #[inline]
    pub fn map_rom_page(&mut self, virtual_page: usize, backing_offset: usize) {
        if let Some(slot) = self.pages.get_mut(virtual_page) {
            slot.kind = PageKind::Rom { backing_offset };
        }
    }

    /// Maps virtual page `virtual_page` to MMIO handler `handler_id`.
    #[inline]
    pub fn map_mmio_page(&mut self, virtual_page: usize, handler_id: u16) {
        if let Some(slot) = self.pages.get_mut(virtual_page) {
            slot.kind = PageKind::Mmio { handler_id };
        }
    }

    /// Unmaps a single virtual page.
    #[inline]
    pub fn unmap_page(&mut self, virtual_page: usize) {
        if let Some(slot) = self.pages.get_mut(virtual_page) {
            slot.kind = PageKind::Unmapped;
        }
    }

    /// Fast read for RAM, ROM, or CoW-patched ROM pages (`None` signals MMIO or Unmapped).
    ///
    /// Notice zero cheat branching occurs in this hot path: active ROM cheats are pre-baked into
    /// CoW pages when `apply_rom_cheats` is invoked.
    #[inline(always)]
    pub fn read_u8(&self, addr: u32, ram: &[u8], rom: &[u8]) -> Option<u8> {
        let page_idx = (addr as usize) >> PAGE_SHIFT;
        let offset = (addr as usize) & PAGE_MASK;
        match self.pages.get(page_idx)?.kind {
            PageKind::Ram { backing_offset, .. } => ram.get(backing_offset + offset).copied(),
            PageKind::Rom { backing_offset } => rom.get(backing_offset + offset).copied(),
            PageKind::CowRom { cow_page_index, .. } => {
                self.cow_pool.get(cow_page_index).map(|p| p[offset])
            }
            PageKind::Mmio { .. } | PageKind::Unmapped => None,
        }
    }

    /// Fast write to a RAM page, automatically setting its dirty-page bit.
    ///
    /// Returns `true` if handled as RAM, or `false` if ROM/MMIO/Unmapped (caller handles MMIO or
    /// ignores ROM writes).
    #[inline(always)]
    pub fn write_u8(&mut self, addr: u32, value: u8, ram: &mut [u8]) -> bool {
        let page_idx = (addr as usize) >> PAGE_SHIFT;
        let offset = (addr as usize) & PAGE_MASK;
        if let Some(entry) = self.pages.get(page_idx) {
            if let PageKind::Ram {
                backing_offset,
                dirty_page_index,
            } = entry.kind
            {
                if let Some(slot) = ram.get_mut(backing_offset + offset) {
                    *slot = value;
                    self.dirty.mark_dirty(dirty_page_index);
                    return true;
                }
            }
        }
        false
    }

    /// Restores every Copy-on-Write patched ROM page back to its original `PageKind::Rom` entry.
    pub fn clear_rom_cheats(&mut self) {
        for entry in &mut self.pages {
            if let PageKind::CowRom {
                original_rom_offset,
                ..
            } = entry.kind
            {
                entry.kind = PageKind::Rom {
                    backing_offset: original_rom_offset,
                };
            }
        }
        self.cow_pool.clear();
    }

    /// Applies active `CheatKind::RomCompareReplace` entries onto mapped ROM pages using
    /// Copy-on-Write 4 KiB pages.
    ///
    /// Returns the number of ROM cheat patches applied.
    pub fn apply_rom_cheats(&mut self, rom: &[u8], cheats: &[CheatEntry]) -> usize {
        self.clear_rom_cheats();
        let mut applied = 0usize;

        for entry in cheats {
            if !entry.enabled {
                continue;
            }
            let CheatKind::RomCompareReplace {
                addr,
                value,
                compare,
            } = entry.kind
            else {
                continue;
            };
            let page_idx = (addr as usize) >> PAGE_SHIFT;
            let offset = (addr as usize) & PAGE_MASK;
            let Some(page_entry) = self.pages.get(page_idx).copied() else {
                continue;
            };

            match page_entry.kind {
                PageKind::Rom { backing_offset } => {
                    let Some(&orig_byte) = rom.get(backing_offset + offset) else {
                        continue;
                    };
                    if let Some(expected) = compare {
                        if orig_byte != expected {
                            continue;
                        }
                    }
                    let mut cow_page = [0u8; PAGE_SIZE];
                    let avail = rom.len().saturating_sub(backing_offset).min(PAGE_SIZE);
                    cow_page[..avail].copy_from_slice(&rom[backing_offset..backing_offset + avail]);
                    cow_page[offset] = value;
                    let cow_idx = self.cow_pool.len();
                    self.cow_pool.push(cow_page);
                    self.pages[page_idx].kind = PageKind::CowRom {
                        cow_page_index: cow_idx,
                        original_rom_offset: backing_offset,
                    };
                    applied += 1;
                }
                PageKind::CowRom {
                    cow_page_index,
                    original_rom_offset,
                } => {
                    let Some(&orig_byte) = rom.get(original_rom_offset + offset) else {
                        continue;
                    };
                    if let Some(expected) = compare {
                        if orig_byte != expected {
                            continue;
                        }
                    }
                    if let Some(cow_page) = self.cow_pool.get_mut(cow_page_index) {
                        cow_page[offset] = value;
                        applied += 1;
                    }
                }
                _ => {}
            }
        }

        applied
    }

    /// Number of currently allocated Copy-on-Write patched 4 KiB ROM pages.
    #[inline]
    pub fn cow_page_count(&self) -> usize {
        self.cow_pool.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_page_bitset_marks_iterates_and_takes() {
        let mut bs = DirtyPageBitset::new(130);
        bs.mark_dirty(0);
        bs.mark_dirty(63);
        bs.mark_dirty(64);
        bs.mark_dirty(129);
        assert_eq!(bs.count_dirty(), 4);
        assert_eq!(bs.dirty_pages(), vec![0, 63, 64, 129]);

        let mut out = [0u64; 3];
        bs.take_into(&mut out);
        assert_eq!(bs.count_dirty(), 0);
        let mut collected = Vec::new();
        DirtyPageBitset::for_each_dirty_bit(&out, |p| collected.push(p));
        assert_eq!(collected, vec![0, 63, 64, 129]);
    }

    #[test]
    fn fastmem_ram_dirty_and_cow_rom_cheats() {
        let mut ram = vec![0u8; PAGE_SIZE * 2];
        let mut rom = vec![0xAAu8; PAGE_SIZE * 4];
        rom[0x123] = 0x55;

        let mut pt = FastmemPageTable::new(16, 2);
        pt.map_ram_page(0, 0, 0);
        pt.map_ram_page(1, PAGE_SIZE, 1);
        pt.map_rom_page(8, 0); // 0x8000..0x8FFF -> rom[0..4096]
        pt.map_mmio_page(2, 1);

        // RAM write marks dirty page 1 only.
        assert!(pt.write_u8(0x1042, 0x77, &mut ram));
        assert_eq!(pt.read_u8(0x1042, &ram, &rom), Some(0x77));
        assert_eq!(pt.dirty_bitset().dirty_pages(), vec![1]);

        // MMIO returns None on read_u8 and false on write_u8.
        assert_eq!(pt.read_u8(0x2000, &ram, &rom), None);
        assert!(!pt.write_u8(0x2000, 1, &mut ram));

        // Apply matching ROM compare-replace cheat.
        let cheats = vec![
            CheatEntry {
                id: 1,
                name: String::from("Match"),
                raw_code: String::from("TEST"),
                enabled: true,
                kind: CheatKind::RomCompareReplace {
                    addr: 0x8123,
                    value: 0x99,
                    compare: Some(0x55),
                },
            },
            CheatEntry {
                id: 2,
                name: String::from("Mismatch"),
                raw_code: String::from("TEST2"),
                enabled: true,
                kind: CheatKind::RomCompareReplace {
                    addr: 0x8124,
                    value: 0x11,
                    compare: Some(0x00), // actual ROM byte is 0xAA
                },
            },
        ];

        assert_eq!(pt.apply_rom_cheats(&rom, &cheats), 1);
        assert_eq!(pt.cow_page_count(), 1);
        assert_eq!(pt.read_u8(0x8123, &ram, &rom), Some(0x99));
        assert_eq!(pt.read_u8(0x8124, &ram, &rom), Some(0xAA));
        // Underlying ROM buffer remains completely untouched.
        assert_eq!(rom[0x123], 0x55);

        // Clearing restores original ROM page mapping.
        pt.clear_rom_cheats();
        assert_eq!(pt.cow_page_count(), 0);
        assert_eq!(pt.read_u8(0x8123, &ram, &rom), Some(0x55));
    }
}
