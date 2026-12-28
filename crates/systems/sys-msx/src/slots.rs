// SPDX-License-Identifier: MIT
//! Clean-room MSX 4×4 Primary/Expanded Slot Router, 256 KiB..4 MiB Memory Mapper (`$FC..=$FF`),
//! JIS Kanji ROM I/O (`$D8..=$DB`), Korean Hangul ROM Slot (Daewoo/Zemmix style), and 4 KiB
//! [`FastmemPageTable`] + Dirty-Page bitset integration.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::CoreError;
use wasmulator_runtime_common::{FastmemPageTable, PAGE_SIZE};

use crate::megarom::{Cartridge, CartridgeSaveState, MapperKind};
use crate::profile::{MsxConfig, MsxProfile};

/// Size of one MSX memory page / mapper segment (16 KiB).
pub const MSX_PAGE_SIZE: usize = 16 * 1024;
/// Number of 4 KiB Fastmem pages per 16 KiB MSX page.
const FASTMEM_PAGES_PER_MSX_PAGE: usize = MSX_PAGE_SIZE / PAGE_SIZE;
/// Minimum system RAM size (64 KiB = 4 × 16 KiB segments).
pub const MIN_RAM_BYTES: usize = 64 * 1024;
/// Maximum MSX2/MSX2+ Memory Mapper RAM size (4 MiB = 256 × 16 KiB segments).
pub const MAX_RAM_BYTES: usize = 4 * 1024 * 1024;

/// Korean Hangul ROM device mounted in a dedicated subslot (Daewoo CPC-300/400 / Zemmix / Qnix layout).
///
/// - `<= 16 KiB`: inspects the `"AB"` ROM header — maps to Page 2 (`$8000..=$BFFF`) if its
///   `INIT`/`STATEMENT`/`DEVICE`/`TEXT` vector targets `$8000..=$BFFF` (e.g. Qnix `Msxhan.rom`),
///   otherwise Page 1 (`$4000..=$7FFF`).
/// - `32 KiB`: flat at `$4000..=$BFFF`.
/// - `> 32 KiB` (e.g. 128 KiB / 256 KiB Korean Hangul BIOS/Font ROM): 2 × 16 KiB switchable banks
///   at `$4000..=$7FFF` (switched by writes to `$6000..=$6FFF`) and `$8000..=$BFFF` (switched by
///   writes to `$7000..=$7FFF`).
#[derive(Clone, Debug)]
pub struct HangulRomDevice {
    rom: Vec<u8>,
    small_base: u16,
    bank0: u8,
    bank1: u8,
}

/// Computes the load base (`$4000` or `$8000`) for a `<= 16 KiB` Hangul ROM from its `"AB"` header.
fn compute_hangul_small_base(rom: &[u8]) -> u16 {
    if rom.len() <= MSX_PAGE_SIZE && rom.len() >= 6 && &rom[0..2] == b"AB" {
        for off in [2usize, 4, 6, 8] {
            if off + 2 <= rom.len() {
                let vec = u16::from_le_bytes([rom[off], rom[off + 1]]);
                if vec != 0 {
                    return if (0x8000..=0xBFFF).contains(&vec) {
                        0x8000
                    } else {
                        0x4000
                    };
                }
            }
        }
    }
    0x4000
}

impl HangulRomDevice {
    pub fn new(rom: Vec<u8>) -> Self {
        let small_base = compute_hangul_small_base(&rom);
        Self {
            rom,
            small_base,
            bank0: 0,
            bank1: 1,
        }
    }

    pub fn reset(&mut self) {
        self.bank0 = 0;
        self.bank1 = 1;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rom.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rom.is_empty()
    }

    #[inline]
    pub const fn banks(&self) -> (u8, u8) {
        (self.bank0, self.bank1)
    }

    #[inline]
    pub fn set_banks(&mut self, bank0: u8, bank1: u8) {
        self.bank0 = bank0;
        self.bank1 = bank1;
    }

    pub fn read(&self, addr: u16) -> u8 {
        if self.rom.is_empty() {
            return 0xFF;
        }
        if self.rom.len() <= MSX_PAGE_SIZE {
            let base = self.small_base;
            if addr >= base && addr < base.saturating_add(MSX_PAGE_SIZE as u16) {
                return self
                    .rom
                    .get((addr - base) as usize)
                    .copied()
                    .unwrap_or(0xFF);
            }
            return 0xFF;
        }
        if self.rom.len() <= 32768 {
            if (0x4000..=0xBFFF).contains(&addr) {
                return self
                    .rom
                    .get((addr - 0x4000) as usize)
                    .copied()
                    .unwrap_or(0xFF);
            }
            return 0xFF;
        }
        let num_banks = (self.rom.len() / MSX_PAGE_SIZE).max(1);
        match addr {
            0x4000..=0x7FFF => {
                let b = (self.bank0 as usize) % num_banks;
                self.rom
                    .get(b * MSX_PAGE_SIZE + (addr as usize & 0x3FFF))
                    .copied()
                    .unwrap_or(0xFF)
            }
            0x8000..=0xBFFF => {
                let b = (self.bank1 as usize) % num_banks;
                self.rom
                    .get(b * MSX_PAGE_SIZE + (addr as usize & 0x3FFF))
                    .copied()
                    .unwrap_or(0xFF)
            }
            _ => 0xFF,
        }
    }

    pub fn write(&mut self, addr: u16, value: u8) {
        if self.rom.len() <= 32768 {
            return;
        }
        match addr {
            0x6000..=0x6FFF => self.bank0 = value,
            0x7000..=0x7FFF => self.bank1 = value,
            _ => {}
        }
    }
}

/// Device mounted inside a single `(primary_slot, subslot)` address space.
#[derive(Clone, Debug, Default)]
pub enum SlotDevice {
    #[default]
    Empty,
    /// Fixed BIOS or expansion ROM occupying `page_count` × 16 KiB pages starting at `base_page`.
    Rom {
        data: Vec<u8>,
        base_page: u8,
        page_count: u8,
    },
    /// Page-granular fixed ROM bank allowing non-overlapping ROMs to share a single slot/subslot
    /// (e.g. Slot 0 Main BIOS at pages 0..=1 + C-BIOS Logo at page 2; Slot 3-1 Sub BIOS at page 0
    /// + FM-PAC BIOS at page 1).
    RomPages([Option<Vec<u8>>; 4]),
    /// Flat unmapped 64 KiB RAM (MSX1) backed by `SlotManager::ram`.
    PlainRam,
    /// MSX2/MSX2+ Memory Mapper (64 KiB..4 MiB) controlled by I/O ports `$FC..=$FF`.
    MemoryMapper,
    /// Removable MSX Cartridge / MegaROM / SCC / SCC+ / Game Master 2.
    Cartridge(Box<Cartridge>),
    /// Dedicated Korean Hangul ROM (Daewoo/Zemmix banked layout).
    HangulRom(HangulRomDevice),
}

impl SlotDevice {
    /// Creates a fixed ROM device covering `base_page..base_page + pages`.
    pub fn rom(data: Vec<u8>, base_page: u8) -> Self {
        let page_count = data.len().div_ceil(MSX_PAGE_SIZE).min(4) as u8;
        Self::Rom {
            data,
            base_page,
            page_count,
        }
    }
}

/// Serializable SaveState snapshot for [`SlotManager`] excluding main RAM and SCC audio state
/// (stored separately in the `"RAM"` and `"SCC"` SaveState sections).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotsMapperState {
    pub expanded: [bool; 4],
    pub primary_slot: u8,
    pub subslot_regs: [u8; 4],
    pub mapper_regs: [u8; 4],
    pub kanji1_addr: u32,
    pub kanji2_addr: u32,
    pub hangul_banks: Vec<(u8, u8, u8, u8)>,
    pub cart_states: Vec<(u8, u8, CartridgeSaveState)>,
}

/// Serializable SaveState snapshot for [`SlotManager`] (guest RAM, slot/mapper registers, Kanji
/// cursors, Hangul banks, and cartridge guest states).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotsSaveState {
    pub primary_slot: u8,
    pub subslot_regs: [u8; 4],
    pub mapper_regs: [u8; 4],
    pub ram: Vec<u8>,
    pub kanji1_addr: u32,
    pub kanji2_addr: u32,
    pub hangul_banks: Vec<(u8, u8, u8, u8)>,
    pub cart_states: Vec<(u8, u8, CartridgeSaveState)>,
}

/// Canonical MSX 4×4 Slot/Subslot Router + Memory Mapper + Kanji/Hangul + 4 KiB Fastmem.
#[derive(Clone, Debug)]
pub struct SlotManager {
    /// Whether each primary slot `0..=3` is expanded into 4 subslots (`$FFFF` register active).
    expanded: [bool; 4],
    /// Mounted device table `slots[primary][subslot]`.
    slots: [[SlotDevice; 4]; 4],
    /// Primary slot select register (PPI Port A `$A8`).
    primary_slot: u8,
    /// Per-primary-slot secondary (subslot) select registers (`$FFFF` when page 3 selects that slot).
    subslot_regs: [u8; 4],
    /// Memory Mapper segment registers for Z80 pages `0..=3` (`$FC..=$FF`).
    mapper_regs: [u8; 4],
    /// Contiguous system RAM buffer (`64 KiB..=4 MiB`).
    ram: Vec<u8>,
    /// Number of 16 KiB RAM segments (`ram.len() / 16384`, `4..=256`).
    ram_segments: usize,
    /// 16-entry 4 KiB Fastmem page table with integrated Dirty-Page bitset for Rewind.
    fastmem: FastmemPageTable,
    /// Optional JIS Level 1 (128 KiB) + Level 2 (+128 KiB) Kanji font ROM.
    kanji_rom: Vec<u8>,
    /// Current 17-bit byte address inside JIS Level 1 Kanji ROM (`$D8`/`$D9`).
    kanji1_addr: u32,
    /// Current 17-bit byte address inside JIS Level 2 Kanji ROM (`$DA`/`$DB`).
    kanji2_addr: u32,
    /// Number of 16 KiB pages occupied by the currently mounted Sub BIOS (`0`, `1`, or `2`).
    sub_bios_pages: u8,
    /// Active `(primary, subslot)` hosting the internal FM-PAC BIOS (`(3, 1)` for 16 KiB Sub BIOS,
    /// automatically relocated to `(2, 1)` when a 32 KiB Sub BIOS such as Korean `Msx2ext.rom`
    /// occupies Pages 0..=1 of Slot `3-1`).
    fmpac_slot: Option<(u8, u8)>,
    /// Active `(primary, subslot)` hosting the Korean Hangul ROM (`(3, 3)` by default, or
    /// unexpanded `(2, 0)` on MSX1 when a `<= 16 KiB` Page-2 ROM such as Qnix `Msxhan.rom` is
    /// mounted without Cart B so its unexpanded `CALSLT` hook stack depth matches IQ-1000 hardware).
    hangul_slot: Option<(u8, u8)>,
}

impl SlotManager {
    /// Builds a [`SlotManager`] configured for the given [`MsxProfile`] and RAM size in KiB.
    pub fn for_profile(profile: MsxProfile, ram_kib: usize) -> Self {
        let mut cfg = MsxConfig::for_profile(profile);
        cfg.ram_kib = ram_kib;
        let norm_kib = cfg.normalized_ram_kib();
        let ram_bytes = (norm_kib * 1024).clamp(MIN_RAM_BYTES, MAX_RAM_BYTES);
        let ram_segments = ram_bytes / MSX_PAGE_SIZE;
        let dirty_pages = ram_bytes / PAGE_SIZE;

        // Primary Slot 0 MUST remain unexpanded (standard MSX hardware & C-BIOS v0.38 layout:
        // Main BIOS at Slot 0 Pages 0..=1, C-BIOS Logo at Slot 0 Page 2).
        // Slot 3 is expanded on MSX2/MSX2+/Korean profiles (3-0 RAM/Mapper, 3-1 Sub+FM-PAC,
        // 3-2 Disk/FDC, 3-3 Hangul).
        let expanded = match profile {
            MsxProfile::Msx1 => [false, false, false, false],
            MsxProfile::Msx2
            | MsxProfile::Msx2Plus
            | MsxProfile::KoreanMsx2
            | MsxProfile::KoreanMsx2Plus => [false, false, false, true],
        };

        let mut mgr = Self {
            expanded,
            slots: Default::default(),
            primary_slot: 0x00,
            subslot_regs: [0x00; 4],
            mapper_regs: [3, 2, 1, 0],
            ram: vec![0u8; ram_bytes],
            ram_segments,
            fastmem: FastmemPageTable::new(16, dirty_pages),
            kanji_rom: Vec::new(),
            kanji1_addr: 0,
            kanji2_addr: 0,
            sub_bios_pages: 0,
            fmpac_slot: None,
            hangul_slot: None,
        };

        // Mount RAM in standard MSX slot 3-0 (MemoryMapper on MSX2/2+, PlainRam on MSX1).
        mgr.slots[3][0] = if profile.has_memory_mapper() {
            SlotDevice::MemoryMapper
        } else {
            SlotDevice::PlainRam
        };

        mgr.reset(true);
        mgr
    }

    /// Resets slot registers, memory mapper defaults, Kanji cursors, cartridges, and (on hard
    /// reset) system RAM.
    pub fn reset(&mut self, hard: bool) {
        self.primary_slot = 0x00;
        self.subslot_regs = [0x00; 4];
        let seg_mask = (self.ram_segments - 1) as u8;
        self.mapper_regs = [3 & seg_mask, 2 & seg_mask, 1 & seg_mask, 0];
        self.kanji1_addr = 0;
        self.kanji2_addr = 0;

        if hard {
            self.ram.fill(0);
            self.fastmem.dirty_bitset_mut().mark_all_dirty();
        }

        for pri in &mut self.slots {
            for dev in pri {
                match dev {
                    SlotDevice::Cartridge(cart) => cart.reset(),
                    SlotDevice::HangulRom(hr) => hr.reset(),
                    _ => {}
                }
            }
        }
        self.rebuild_fastmem();
    }

    /// Configures whether primary slot `primary` (`0..=3`) is expanded.
    pub fn set_expanded(&mut self, primary: u8, expanded: bool) {
        if primary < 4 && self.expanded[primary as usize] != expanded {
            self.expanded[primary as usize] = expanded;
            self.rebuild_fastmem();
        }
    }

    #[inline]
    pub const fn is_expanded(&self, primary: u8) -> bool {
        if primary < 4 {
            self.expanded[primary as usize]
        } else {
            false
        }
    }

    /// Mounts a [`SlotDevice`] into `(primary, subslot)`.
    pub fn mount_device(&mut self, primary: u8, subslot: u8, device: SlotDevice) {
        if primary < 4 && subslot < 4 {
            let sub = if self.expanded[primary as usize] {
                subslot as usize
            } else {
                0
            };
            self.slots[primary as usize][sub] = device;
            self.rebuild_fastmem();
        }
    }

    /// Returns a reference to the device mounted at `(primary, subslot)`.
    #[inline]
    pub fn device(&self, primary: u8, subslot: u8) -> Option<&SlotDevice> {
        let p = usize::from(primary);
        let s = if *self.expanded.get(p)? {
            usize::from(subslot)
        } else {
            0
        };
        self.slots.get(p)?.get(s)
    }

    /// Returns a mutable reference to the device mounted at `(primary, subslot)`.
    #[inline]
    pub fn device_mut(&mut self, primary: u8, subslot: u8) -> Option<&mut SlotDevice> {
        let p = usize::from(primary);
        let s = if *self.expanded.get(p)? {
            usize::from(subslot)
        } else {
            0
        };
        self.slots.get_mut(p)?.get_mut(s)
    }

    /// Overlays fixed ROM bytes into 16 KiB pages starting at `base_page` inside
    /// `(primary, subslot)` without disturbing unrelated pages in the same slot/subslot.
    fn mount_rom_overlay(
        &mut self,
        primary: u8,
        subslot: u8,
        base_page: u8,
        clear_span: u8,
        rom: Vec<u8>,
    ) {
        if primary >= 4 || subslot >= 4 || base_page >= 4 {
            return;
        }
        let p = usize::from(primary);
        let s = if self.expanded[p] {
            usize::from(subslot)
        } else {
            0
        };

        let mut pages = match core::mem::take(&mut self.slots[p][s]) {
            SlotDevice::RomPages(existing) => existing,
            SlotDevice::Rom {
                data,
                base_page: eb,
                page_count: ec,
            } => {
                let mut arr: [Option<Vec<u8>>; 4] = Default::default();
                for i in 0..usize::from(ec) {
                    let idx = usize::from(eb) + i;
                    if idx < 4 {
                        let start = i * MSX_PAGE_SIZE;
                        let end = (start + MSX_PAGE_SIZE).min(data.len());
                        if start < end {
                            arr[idx] = Some(data[start..end].to_vec());
                        }
                    }
                }
                arr
            }
            _ => Default::default(),
        };

        let base = usize::from(base_page);
        let clear_end = (base + usize::from(clear_span)).min(4);
        for slot_page in &mut pages[base..clear_end] {
            *slot_page = None;
        }

        let page_count = rom.len().div_ceil(MSX_PAGE_SIZE).min(4 - base);
        for i in 0..page_count {
            let start = i * MSX_PAGE_SIZE;
            let end = (start + MSX_PAGE_SIZE).min(rom.len());
            if start < end {
                pages[base + i] = Some(rom[start..end].to_vec());
            }
        }

        self.slots[p][s] = SlotDevice::RomPages(pages);
        self.rebuild_fastmem();
    }

    /// Clears `clear_span` fixed 16 KiB pages starting at `base_page` inside `(primary, subslot)`
    /// without disturbing unrelated pages in the same slot/subslot.
    fn clear_rom_overlay(&mut self, primary: u8, subslot: u8, base_page: u8, clear_span: u8) {
        if primary >= 4 || subslot >= 4 || base_page >= 4 {
            return;
        }
        let p = usize::from(primary);
        let s = if self.expanded[p] {
            usize::from(subslot)
        } else {
            0
        };

        let base = usize::from(base_page);
        let clear_end = (base + usize::from(clear_span)).min(4);
        match &mut self.slots[p][s] {
            SlotDevice::RomPages(pages) => {
                for slot_page in &mut pages[base..clear_end] {
                    *slot_page = None;
                }
                if pages.iter().all(Option::is_none) {
                    self.slots[p][s] = SlotDevice::Empty;
                }
            }
            SlotDevice::Rom {
                base_page: eb,
                page_count: ec,
                ..
            } => {
                let rom_start = usize::from(*eb);
                let rom_end = rom_start + usize::from(*ec);
                if rom_start >= base && rom_end <= clear_end {
                    self.slots[p][s] = SlotDevice::Empty;
                }
            }
            _ => {}
        }
        self.rebuild_fastmem();
    }

    /// Convenience helper: mounts Main BIOS (32 KiB at `$0000..=$7FFF`, pages `0..=1`) in
    /// unexpanded Primary Slot `0` without disturbing C-BIOS Logo ROM in page `2`.
    pub fn mount_main_bios(&mut self, rom: Vec<u8>) {
        self.mount_rom_overlay(0, 0, 0, 2, rom);
    }

    /// Clears Main BIOS pages (`0..=1`) in Primary Slot `0` without disturbing page `2`.
    pub fn clear_main_bios(&mut self) {
        self.clear_rom_overlay(0, 0, 0, 2);
    }

    /// Convenience helper: mounts C-BIOS Logo ROM (16 KiB at `$8000..=$BFFF`, page `2`) in
    /// unexpanded Primary Slot `0` alongside Main BIOS (NEVER expands Slot 0).
    pub fn mount_cbios_logo(&mut self, rom: Vec<u8>) {
        self.mount_rom_overlay(0, 0, 2, 1, rom);
    }

    /// Clears C-BIOS Logo ROM (page `2`) in Primary Slot `0` without disturbing Main BIOS.
    pub fn clear_cbios_logo(&mut self) {
        self.clear_rom_overlay(0, 0, 2, 1);
    }

    /// Extracts raw page `page_idx` bytes from a `RomPages` device inside `(primary, subslot)`.
    fn extract_rom_page(&self, primary: usize, subslot: usize, page_idx: usize) -> Option<Vec<u8>> {
        match &self.slots[primary][subslot] {
            SlotDevice::RomPages(pages) => pages.get(page_idx).and_then(|p| p.clone()),
            _ => None,
        }
    }

    /// Convenience helper: mounts FM-PAC / MSX-MUSIC BIOS (16 KiB at `$4000..=$7FFF`, page `1`).
    ///
    /// Placed in Slot `3-1` Page 1 alongside a standard 16 KiB Sub BIOS (Page 0), or
    /// automatically placed in expanded Slot `2-1` Page 1 whenever a 32 KiB Sub BIOS (such as
    /// Korean `msx2extk/Msx2ext.rom`) occupies Pages `0..=1` of Slot `3-1`, ensuring Cart A
    /// (`1-0`), Cart B (`2-0`), FM-PAC (`2-1`), Sub BIOS (`3-1`), Disk BIOS (`3-2`), and Hangul
    /// ROM (`3-3`) all coexist with zero collisions.
    pub fn mount_fmpac_bios(&mut self, rom: Vec<u8>) {
        self.clear_fmpac_bios();
        if self.sub_bios_pages > 1 {
            self.relocate_hangul_to_slot_3_3();
            self.set_expanded(2, true);
            self.mount_rom_overlay(2, 1, 1, 1, rom);
            self.fmpac_slot = Some((2, 1));
        } else {
            self.set_expanded(3, true);
            self.mount_rom_overlay(3, 1, 1, 1, rom);
            self.fmpac_slot = Some((3, 1));
        }
    }

    /// Clears FM-PAC BIOS from whichever slot (`3-1` or `2-1`) currently hosts it without
    /// disturbing a 32 KiB Sub BIOS occupying Slot `3-1` Page `1`.
    pub fn clear_fmpac_bios(&mut self) {
        if let Some((pri, sub)) = self.fmpac_slot.take() {
            self.clear_rom_overlay(pri, sub, 1, 1);
            if pri == 2
                && matches!(self.slots[2][1], SlotDevice::Empty)
                && matches!(self.slots[2][2], SlotDevice::Empty)
                && matches!(self.slots[2][3], SlotDevice::Empty)
            {
                self.set_expanded(2, false);
            }
        }
    }

    /// Convenience helper: mounts MSX2/2+ Sub BIOS (16 KiB Page 0 or 32 KiB Pages `0..=1`) in
    /// expanded Slot `3-1`. If a 32 KiB Sub BIOS is mounted while FM-PAC BIOS occupies Slot `3-1`
    /// Page 1, FM-PAC is automatically relocated to Slot `2-1` Page 1 without clobbering either ROM.
    pub fn mount_sub_bios(&mut self, rom: Vec<u8>) {
        self.set_expanded(3, true);
        let pages = rom.len().div_ceil(MSX_PAGE_SIZE).min(2) as u8;
        if pages > 1 && self.fmpac_slot == Some((3, 1)) {
            if let Some(fmpac_bytes) = self.extract_rom_page(3, 1, 1) {
                self.clear_rom_overlay(3, 1, 1, 1);
                self.relocate_hangul_to_slot_3_3();
                self.set_expanded(2, true);
                self.mount_rom_overlay(2, 1, 1, 1, fmpac_bytes);
                self.fmpac_slot = Some((2, 1));
            }
        }
        let clear_span = if self.fmpac_slot == Some((3, 1)) {
            1
        } else {
            self.sub_bios_pages.max(pages).max(2)
        };
        self.mount_rom_overlay(3, 1, 0, clear_span, rom);
        self.sub_bios_pages = pages;
    }

    /// Clears Sub BIOS (Pages `0..=1`, or Page `0` only if FM-PAC shares Page `1` of Slot `3-1`).
    pub fn clear_sub_bios(&mut self) {
        let clear_span = if self.fmpac_slot == Some((3, 1)) {
            1
        } else {
            2
        };
        self.clear_rom_overlay(3, 1, 0, clear_span);
        self.sub_bios_pages = 0;
    }

    /// Convenience helper: mounts Disk BIOS (16 KiB at `$4000..=$7FFF`, page `1`) in Slot `3-2`.
    pub fn mount_disk_bios(&mut self, rom: Vec<u8>) {
        self.set_expanded(3, true);
        self.mount_rom_overlay(3, 2, 1, 1, rom);
    }

    /// Clears Disk BIOS from Slot `3-2`.
    pub fn clear_disk_bios(&mut self) {
        if self.expanded[3] {
            self.mount_device(3, 2, SlotDevice::Empty);
        }
    }

    /// Relocates a Hangul ROM temporarily parked in unexpanded Slot `2-0` into expanded Slot `3-3`
    /// before Slot `2` is used by Cart B or expanded for FM-PAC.
    fn relocate_hangul_to_slot_3_3(&mut self) {
        if self.hangul_slot == Some((2, 0)) {
            let prev = core::mem::replace(&mut self.slots[2][0], SlotDevice::Empty);
            if matches!(prev, SlotDevice::HangulRom(_)) {
                self.set_expanded(3, true);
                self.mount_device(3, 3, prev);
                self.hangul_slot = Some((3, 3));
            } else {
                self.slots[2][0] = prev;
                self.hangul_slot = None;
            }
        }
    }

    /// Convenience helper: mounts Korean Hangul ROM (Daewoo/Zemmix layout).
    ///
    /// - On MSX2/MSX2+ (or whenever Slot `3` is expanded, Slot `2` is occupied, or the ROM is
    ///   `> 16 KiB` / Page-1), mounts in expanded Slot `3-3`.
    /// - On unexpanded MSX1 with an empty Slot `2`, a `<= 16 KiB` Page-2 Hangul ROM (such as
    ///   Qnix `Msxhan.rom` on Daewoo IQ-1000) mounts in unexpanded Slot `2-0` so its unexpanded
    ///   `CALSLT` stack-unwind hook matches real hardware; if Cart B is later mounted, it
    ///   automatically relocates to Slot `3-3`.
    pub fn mount_hangul_rom(&mut self, rom: Vec<u8>) {
        self.clear_hangul_rom();
        let dev = HangulRomDevice::new(rom);
        if !self.expanded[3]
            && !self.expanded[2]
            && matches!(self.slots[2][0], SlotDevice::Empty)
            && dev.len() <= MSX_PAGE_SIZE
            && dev.small_base == 0x8000
        {
            self.mount_device(2, 0, SlotDevice::HangulRom(dev));
            self.hangul_slot = Some((2, 0));
        } else {
            self.set_expanded(3, true);
            self.mount_device(3, 3, SlotDevice::HangulRom(dev));
            self.hangul_slot = Some((3, 3));
        }
    }

    /// Clears Korean Hangul ROM from whichever slot currently hosts it.
    pub fn clear_hangul_rom(&mut self) {
        if let Some((pri, sub)) = self.hangul_slot.take() {
            if matches!(
                self.slots[pri as usize][sub as usize],
                SlotDevice::HangulRom(_)
            ) {
                self.mount_device(pri, sub, SlotDevice::Empty);
            }
        }
    }

    /// Convenience helper: mounts JIS Kanji ROM (128 KiB JIS-1 or 256 KiB JIS-1+JIS-2) for `$D8..=$DB`.
    pub fn mount_kanji_rom(&mut self, rom: Vec<u8>) {
        self.kanji_rom = rom;
        self.kanji1_addr = 0;
        self.kanji2_addr = 0;
    }

    /// Clears JIS Kanji ROM.
    pub fn clear_kanji_rom(&mut self) {
        self.kanji_rom.clear();
        self.kanji1_addr = 0;
        self.kanji2_addr = 0;
    }

    /// Mounts a cartridge into Cartridge Slot A (Primary Slot `1`).
    pub fn mount_cartridge_a(&mut self, cart: Cartridge) {
        self.mount_device(1, 0, SlotDevice::Cartridge(Box::new(cart)));
    }

    /// Mounts a cartridge into Cartridge Slot B (Primary Slot `2`).
    pub fn mount_cartridge_b(&mut self, cart: Cartridge) {
        self.relocate_hangul_to_slot_3_3();
        self.mount_device(2, 0, SlotDevice::Cartridge(Box::new(cart)));
    }

    /// Ejects Cartridge Slot A.
    pub fn eject_cartridge_a(&mut self) {
        self.mount_device(1, 0, SlotDevice::Empty);
    }

    /// Ejects Cartridge Slot B.
    pub fn eject_cartridge_b(&mut self) {
        if matches!(self.slots[2][0], SlotDevice::Cartridge(_)) {
            self.mount_device(2, 0, SlotDevice::Empty);
        }
    }

    /// Returns the cartridge in Slot A (if mounted).
    pub fn cartridge_a(&self) -> Option<&Cartridge> {
        match &self.slots[1][0] {
            SlotDevice::Cartridge(c) => Some(c),
            _ => None,
        }
    }

    /// Returns a mutable reference to the cartridge in Slot A (if mounted).
    pub fn cartridge_a_mut(&mut self) -> Option<&mut Cartridge> {
        match &mut self.slots[1][0] {
            SlotDevice::Cartridge(c) => Some(c),
            _ => None,
        }
    }

    /// Returns the cartridge in Slot B (if mounted).
    pub fn cartridge_b(&self) -> Option<&Cartridge> {
        match &self.slots[2][0] {
            SlotDevice::Cartridge(c) => Some(c),
            _ => None,
        }
    }

    /// Returns a mutable reference to the cartridge in Slot B (if mounted).
    pub fn cartridge_b_mut(&mut self) -> Option<&mut Cartridge> {
        match &mut self.slots[2][0] {
            SlotDevice::Cartridge(c) => Some(c),
            _ => None,
        }
    }

    /// Removes and returns the cartridge in Slot A (useful when rebuilding slots on profile change).
    pub fn take_cartridge_a(&mut self) -> Option<Cartridge> {
        let prev = core::mem::replace(&mut self.slots[1][0], SlotDevice::Empty);
        self.rebuild_fastmem();
        match prev {
            SlotDevice::Cartridge(c) => Some(*c),
            _ => None,
        }
    }

    /// Removes and returns the cartridge in Slot B (useful when rebuilding slots on profile change).
    pub fn take_cartridge_b(&mut self) -> Option<Cartridge> {
        if !matches!(self.slots[2][0], SlotDevice::Cartridge(_)) {
            return None;
        }
        let prev = core::mem::replace(&mut self.slots[2][0], SlotDevice::Empty);
        self.rebuild_fastmem();
        match prev {
            SlotDevice::Cartridge(c) => Some(*c),
            _ => None,
        }
    }

    /// Returns `true` if any mounted cartridge contains an SCC or SCC+ sound chip.
    #[inline]
    pub fn has_scc_cartridge(&self) -> bool {
        self.cartridge_a().is_some_and(|c| c.scc().is_some())
            || self.cartridge_b().is_some_and(|c| c.scc().is_some())
    }

    /// Returns `true` if a mounted Panasonic FM-PAC cartridge has enabled OPLL I/O (`$7C`/`$7D`)
    /// via register `$7FF6` bit 0.
    #[inline]
    pub fn has_fmpac_cartridge_io_enabled(&self) -> bool {
        self.cartridge_a()
            .is_some_and(Cartridge::fmpac_opll_io_enabled)
            || self
                .cartridge_b()
                .is_some_and(Cartridge::fmpac_opll_io_enabled)
    }

    /// Returns `true` if Page 1 (`$4000..=$7FFF`) currently routes to a mounted `FmPac` cartridge.
    #[inline]
    pub fn is_active_fmpac_cartridge_page1(&self) -> bool {
        let (pri, sub) = self.active_slot_for_page(1);
        matches!(
            &self.slots[pri][sub],
            SlotDevice::Cartridge(cart) if cart.mapper() == MapperKind::FmPac
        )
    }

    /// Marks the 4 KiB RAM dirty page containing byte offset `ram_offset`.
    #[inline]
    pub fn mark_ram_dirty(&mut self, ram_offset: usize) {
        if ram_offset < self.ram.len() {
            self.fastmem
                .dirty_bitset_mut()
                .mark_dirty(ram_offset / PAGE_SIZE);
        }
    }

    /// Hot-path Fastmem RAM read (`Some(byte)` on RAM page hit, `None` on MMIO/ROM/Cart/Subslot).
    #[inline(always)]
    pub fn read_fastmem(&self, addr: u16) -> Option<u8> {
        self.fastmem.read_u8(u32::from(addr), &self.ram, &[])
    }

    /// Hot-path Fastmem RAM write (`true` on RAM page hit with automatic DirtyPage mark).
    #[inline(always)]
    pub fn write_fastmem(&mut self, addr: u16, value: u8) -> bool {
        self.fastmem.write_u8(u32::from(addr), value, &mut self.ram)
    }

    /// Returns current Memory Mapper segment registers (`$FC..=$FF`).
    #[inline]
    pub const fn mapper_regs(&self) -> [u8; 4] {
        self.mapper_regs
    }

    /// Returns current primary/subslot register array (`[slot0..slot3]`).
    #[inline]
    pub const fn subslot_regs(&self) -> [u8; 4] {
        self.subslot_regs
    }

    /// Returns the currently active `(primary_slot, subslot)` for Z80 16 KiB page `page` (`0..=3`).
    #[inline(always)]
    pub const fn active_slot_for_page(&self, page: usize) -> (usize, usize) {
        let shift = (page & 3) * 2;
        let pri = ((self.primary_slot >> shift) & 0x03) as usize;
        let sub = if self.expanded[pri] {
            ((self.subslot_regs[pri] >> shift) & 0x03) as usize
        } else {
            0
        };
        (pri, sub)
    }

    /// Updates the primary slot select register (mirrored from PPI Port A `$A8`) and refreshes
    /// the 4 KiB Fastmem page table.
    #[inline]
    pub fn write_primary_slot(&mut self, value: u8) {
        if self.primary_slot != value {
            self.primary_slot = value;
            self.rebuild_fastmem();
        }
    }

    #[inline]
    pub const fn primary_slot(&self) -> u8 {
        self.primary_slot
    }

    #[inline]
    pub const fn subslot_reg(&self, primary: usize) -> u8 {
        self.subslot_regs[primary & 3]
    }

    #[inline]
    pub const fn ram_len(&self) -> usize {
        self.ram.len()
    }

    #[inline]
    pub fn ram(&self) -> &[u8] {
        &self.ram
    }

    #[inline]
    pub fn ram_mut(&mut self) -> &mut [u8] {
        &mut self.ram
    }

    #[inline]
    pub fn fastmem(&self) -> &FastmemPageTable {
        &self.fastmem
    }

    #[inline]
    pub fn fastmem_mut(&mut self) -> &mut FastmemPageTable {
        &mut self.fastmem
    }

    /// Drains the Fastmem 4 KiB Dirty-Page bitset into `out_bitset` (for O(dirty) Rewind).
    #[inline]
    pub fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.fastmem.dirty_bitset_mut().take_into(out_bitset);
    }

    /// Reads a Memory Mapper port (`$FC..=$FF`). Unused upper bits read back as `1`.
    #[inline]
    pub fn read_mapper(&self, port: u8) -> u8 {
        let page = (port & 0x03) as usize;
        let mask = (self.ram_segments - 1) as u8;
        (self.mapper_regs[page] & mask) | !mask
    }

    /// Writes a Memory Mapper port (`$FC..=$FF`) selecting a 16 KiB RAM segment (`0..256`).
    #[inline]
    pub fn write_mapper(&mut self, port: u8, value: u8) {
        let page = (port & 0x03) as usize;
        let seg = value & ((self.ram_segments - 1) as u8);
        if self.mapper_regs[page] != seg {
            self.mapper_regs[page] = seg;
            self.rebuild_fastmem_for_page(page);
        }
    }

    /// Writes to the JIS Kanji ROM I/O ports (`$D8..=$DB`).
    pub fn write_kanji(&mut self, port: u8, value: u8) {
        let bits = u32::from(value & 0x3F);
        match port {
            0xD8 => {
                // JIS Level 1 low 6 bits (bits 10..5), resets glyph byte offset (bits 4..0) to 0.
                self.kanji1_addr = (self.kanji1_addr & 0x1F800) | (bits << 5);
            }
            0xD9 => {
                // JIS Level 1 high 6 bits (bits 16..11), resets glyph byte offset to 0.
                self.kanji1_addr = (self.kanji1_addr & 0x007E0) | (bits << 11);
            }
            0xDA => {
                // JIS Level 2 low 6 bits (bits 10..5).
                self.kanji2_addr = (self.kanji2_addr & 0x1F800) | (bits << 5);
            }
            0xDB => {
                // JIS Level 2 high 6 bits (bits 16..11).
                self.kanji2_addr = (self.kanji2_addr & 0x007E0) | (bits << 11);
            }
            _ => {}
        }
    }

    /// Reads from the JIS Kanji ROM I/O ports (`$D9` = JIS-1, `$DB` = JIS-2) with 32-byte glyph
    /// auto-increment.
    pub fn read_kanji(&mut self, port: u8) -> u8 {
        match port {
            0xD9 => {
                let idx = self.kanji1_addr as usize;
                let byte = self.kanji_rom.get(idx).copied().unwrap_or(0xFF);
                self.kanji1_addr = (self.kanji1_addr & !0x1F) | ((self.kanji1_addr + 1) & 0x1F);
                byte
            }
            0xDB => {
                let idx = 0x20000 + self.kanji2_addr as usize;
                let byte = self.kanji_rom.get(idx).copied().unwrap_or(0xFF);
                self.kanji2_addr = (self.kanji2_addr & !0x1F) | ((self.kanji2_addr + 1) & 0x1F);
                byte
            }
            _ => 0xFF,
        }
    }

    /// Rebuilds all 16 Fastmem 4 KiB page entries from current slot & memory mapper state.
    pub fn rebuild_fastmem(&mut self) {
        for page in 0..4 {
            self.rebuild_fastmem_for_page(page);
        }
    }

    fn rebuild_fastmem_for_page(&mut self, page: usize) {
        let (pri, sub) = self.active_slot_for_page(page);
        let base_vpage = page * FASTMEM_PAGES_PER_MSX_PAGE;
        let is_ram_backing = match &self.slots[pri][sub] {
            SlotDevice::PlainRam => Some(page * MSX_PAGE_SIZE),
            SlotDevice::MemoryMapper => {
                let seg = (self.mapper_regs[page] as usize) % self.ram_segments;
                Some(seg * MSX_PAGE_SIZE)
            }
            _ => None,
        };

        if let Some(ram_base) = is_ram_backing {
            for sub_p in 0..FASTMEM_PAGES_PER_MSX_PAGE {
                let vpage = base_vpage + sub_p;
                // Virtual page 15 ($F000..=$FFFF) must route through MMIO whenever primary slot
                // for page 3 is expanded so reads/writes at $FFFF hit the subslot register!
                if vpage == 15 && self.expanded[pri] {
                    self.fastmem.map_mmio_page(vpage, 3);
                } else {
                    let backing_offset = ram_base + sub_p * PAGE_SIZE;
                    let dirty_idx = backing_offset / PAGE_SIZE;
                    self.fastmem.map_ram_page(vpage, backing_offset, dirty_idx);
                }
            }
        } else {
            for sub_p in 0..FASTMEM_PAGES_PER_MSX_PAGE {
                self.fastmem.map_mmio_page(base_vpage + sub_p, page as u16);
            }
        }
    }

    /// Fast hot-path Z80 memory read (`0x0000..=0xFFFF`). Zero allocations, zero `dyn` dispatch.
    #[inline(always)]
    pub fn read(&self, addr: u16) -> u8 {
        // Fast path: 4 KiB Fastmem RAM hit.
        if let Some(byte) = self.fastmem.read_u8(u32::from(addr), &self.ram, &[]) {
            return byte;
        }
        self.read_slow(addr)
    }

    /// Reads from a non-Fastmem address (ROM, Cartridge, Hangul ROM, or expanded `$FFFF`).
    #[inline]
    pub fn read_non_fastmem(&self, addr: u16) -> u8 {
        self.read_slow(addr)
    }

    /// Side-effect-free peek for debugger / disassembly views.
    #[inline]
    pub fn peek(&self, addr: u16) -> u8 {
        self.read(addr)
    }

    #[cold]
    fn read_slow(&self, addr: u16) -> u8 {
        let page = (addr >> 14) as usize;
        let (pri, sub) = self.active_slot_for_page(page);

        // Reading $FFFF in an expanded primary slot returns the bitwise complement of its subslot
        // select register (`!subslot_regs[pri]`).
        if addr == 0xFFFF && self.expanded[pri] {
            return !self.subslot_regs[pri];
        }

        match &self.slots[pri][sub] {
            SlotDevice::Empty => 0xFF,
            SlotDevice::Rom {
                data,
                base_page,
                page_count,
            } => {
                let base = usize::from(*base_page);
                let count = usize::from(*page_count);
                if page >= base && page < base + count {
                    let off = (page - base) * MSX_PAGE_SIZE + (addr as usize & 0x3FFF);
                    data.get(off).copied().unwrap_or(0xFF)
                } else {
                    0xFF
                }
            }
            SlotDevice::RomPages(pages) => match &pages[page] {
                Some(data) => data.get(addr as usize & 0x3FFF).copied().unwrap_or(0xFF),
                None => 0xFF,
            },
            SlotDevice::PlainRam => {
                let off = page * MSX_PAGE_SIZE + (addr as usize & 0x3FFF);
                self.ram.get(off).copied().unwrap_or(0xFF)
            }
            SlotDevice::MemoryMapper => {
                let seg = (self.mapper_regs[page] as usize) % self.ram_segments;
                let off = seg * MSX_PAGE_SIZE + (addr as usize & 0x3FFF);
                self.ram.get(off).copied().unwrap_or(0xFF)
            }
            SlotDevice::Cartridge(cart) => cart.read(addr),
            SlotDevice::HangulRom(hr) => hr.read(addr),
        }
    }

    /// Fast hot-path Z80 memory write (`0x0000..=0xFFFF`). Zero allocations, zero `dyn` dispatch.
    #[inline(always)]
    pub fn write(&mut self, addr: u16, value: u8) {
        // Super Lode Runner snoops bus writes to $0000 regardless of active page 0 slot.
        if addr == 0x0000 {
            self.snoop_super_lode_runner(value);
        }
        // Fast path: 4 KiB Fastmem RAM hit (automatically updates DirtyPageBitset).
        if self.fastmem.write_u8(u32::from(addr), value, &mut self.ram) {
            return;
        }
        self.write_slow(addr, value);
    }

    #[inline(never)]
    fn snoop_super_lode_runner(&mut self, value: u8) {
        for slot in [1usize, 2usize] {
            if let SlotDevice::Cartridge(cart) = &mut self.slots[slot][0] {
                cart.snoop_page0_write(0x0000, value);
            }
        }
    }

    #[cold]
    fn write_slow(&mut self, addr: u16, value: u8) {
        let page = (addr >> 14) as usize;
        let (pri, sub) = self.active_slot_for_page(page);

        // Writing $FFFF in an expanded primary slot updates that primary slot's subslot register
        // without touching underlying RAM at $FFFF.
        if addr == 0xFFFF && self.expanded[pri] {
            if self.subslot_regs[pri] != value {
                self.subslot_regs[pri] = value;
                self.rebuild_fastmem();
            }
            return;
        }

        match &mut self.slots[pri][sub] {
            SlotDevice::PlainRam => {
                let off = page * MSX_PAGE_SIZE + (addr as usize & 0x3FFF);
                if let Some(cell) = self.ram.get_mut(off) {
                    *cell = value;
                    self.fastmem.dirty_bitset_mut().mark_dirty(off / PAGE_SIZE);
                }
            }
            SlotDevice::MemoryMapper => {
                let seg = (self.mapper_regs[page] as usize) % self.ram_segments;
                let off = seg * MSX_PAGE_SIZE + (addr as usize & 0x3FFF);
                if let Some(cell) = self.ram.get_mut(off) {
                    *cell = value;
                    self.fastmem.dirty_bitset_mut().mark_dirty(off / PAGE_SIZE);
                }
            }
            SlotDevice::Cartridge(cart) => cart.write(addr, value),
            SlotDevice::HangulRom(hr) => hr.write(addr, value),
            SlotDevice::Empty | SlotDevice::Rom { .. } | SlotDevice::RomPages(_) => {}
        }
    }

    /// Ticks any mounted cartridge audio chips (SCC / SCC+) and returns their summed sample.
    #[inline]
    pub fn tick_cartridge_audio(&mut self, z80_cycles: u32) -> f32 {
        let mut sum = 0.0f32;
        for pri in &mut self.slots {
            for dev in pri {
                if let SlotDevice::Cartridge(cart) = dev {
                    sum += cart.tick_audio(z80_cycles);
                }
            }
        }
        sum
    }

    /// Captures deterministic SaveState of slot/mapper registers, Kanji cursors, Hangul banks,
    /// and cartridge mapper/SRAM states (excluding main RAM and SCC audio state which are saved
    /// in their dedicated `"RAM"` and `"SCC"` sections).
    pub fn save_mapper_state(&self) -> SlotsMapperState {
        let mut hangul_banks = Vec::new();
        let mut cart_states = Vec::new();
        for (p, pri) in self.slots.iter().enumerate() {
            for (s, dev) in pri.iter().enumerate() {
                match dev {
                    SlotDevice::HangulRom(hr) => {
                        let (b0, b1) = hr.banks();
                        hangul_banks.push((p as u8, s as u8, b0, b1));
                    }
                    SlotDevice::Cartridge(cart) => {
                        let mut cs = cart.save_state();
                        cs.scc = None;
                        cart_states.push((p as u8, s as u8, cs));
                    }
                    _ => {}
                }
            }
        }
        SlotsMapperState {
            expanded: self.expanded,
            primary_slot: self.primary_slot,
            subslot_regs: self.subslot_regs,
            mapper_regs: self.mapper_regs,
            kanji1_addr: self.kanji1_addr,
            kanji2_addr: self.kanji2_addr,
            hangul_banks,
            cart_states,
        }
    }

    /// Restores slot/mapper state alongside raw RAM bytes (and preserves cartridge SCC until
    /// `"SCC"` section restores it).
    pub fn load_mapper_state(
        &mut self,
        state: SlotsMapperState,
        ram_bytes: &[u8],
    ) -> Result<(), CoreError> {
        if ram_bytes.len() != self.ram.len() {
            return Err(CoreError::InvalidState(format!(
                "MSX RAM size mismatch in SaveState: expected {} bytes, got {}",
                self.ram.len(),
                ram_bytes.len()
            )));
        }
        self.expanded = state.expanded;
        self.primary_slot = state.primary_slot;
        self.subslot_regs = state.subslot_regs;
        self.mapper_regs = state.mapper_regs;
        self.ram.copy_from_slice(ram_bytes);
        self.kanji1_addr = state.kanji1_addr;
        self.kanji2_addr = state.kanji2_addr;

        for (p, s, b0, b1) in state.hangul_banks {
            if let Some(SlotDevice::HangulRom(hr)) = self.device_mut(p, s) {
                hr.set_banks(b0, b1);
            }
        }
        for (p, s, mut cs) in state.cart_states {
            if let Some(SlotDevice::Cartridge(cart)) = self.device_mut(p, s) {
                // Keep current SCC option shape; the `"SCC"` SaveState section overwrites it next.
                cs.scc = cart.scc().cloned();
                cart.load_state(cs)?;
            }
        }
        self.rebuild_fastmem();
        self.fastmem.dirty_bitset_mut().mark_all_dirty();
        Ok(())
    }

    /// Captures deterministic SaveState of RAM, slot/mapper registers, Kanji cursors, Hangul banks,
    /// and mounted cartridge states.
    pub fn save_state(&self) -> SlotsSaveState {
        let mut hangul_banks = Vec::new();
        let mut cart_states = Vec::new();
        for (p, pri) in self.slots.iter().enumerate() {
            for (s, dev) in pri.iter().enumerate() {
                match dev {
                    SlotDevice::HangulRom(hr) => {
                        let (b0, b1) = hr.banks();
                        hangul_banks.push((p as u8, s as u8, b0, b1));
                    }
                    SlotDevice::Cartridge(cart) => {
                        cart_states.push((p as u8, s as u8, cart.save_state()));
                    }
                    _ => {}
                }
            }
        }
        SlotsSaveState {
            primary_slot: self.primary_slot,
            subslot_regs: self.subslot_regs,
            mapper_regs: self.mapper_regs,
            ram: self.ram.clone(),
            kanji1_addr: self.kanji1_addr,
            kanji2_addr: self.kanji2_addr,
            hangul_banks,
            cart_states,
        }
    }

    /// Restores deterministic SaveState and rebuilds Fastmem + marks dirty pages.
    pub fn load_state(&mut self, state: SlotsSaveState) -> Result<(), CoreError> {
        if state.ram.len() != self.ram.len() {
            return Err(CoreError::InvalidState(format!(
                "MSX RAM size mismatch in SaveState: expected {} bytes, got {}",
                self.ram.len(),
                state.ram.len()
            )));
        }
        self.primary_slot = state.primary_slot;
        self.subslot_regs = state.subslot_regs;
        self.mapper_regs = state.mapper_regs;
        self.ram.copy_from_slice(&state.ram);
        self.kanji1_addr = state.kanji1_addr;
        self.kanji2_addr = state.kanji2_addr;

        for (p, s, b0, b1) in state.hangul_banks {
            if let Some(SlotDevice::HangulRom(hr)) = self.device_mut(p, s) {
                hr.set_banks(b0, b1);
            }
        }
        for (p, s, cs) in state.cart_states {
            if let Some(SlotDevice::Cartridge(cart)) = self.device_mut(p, s) {
                cart.load_state(cs)?;
            }
        }
        self.rebuild_fastmem();
        self.fastmem.dirty_bitset_mut().mark_all_dirty();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::megarom::MapperKind;

    #[test]
    fn expanded_4x4_slot_and_ffff_complement_routing() {
        let mut slots = SlotManager::for_profile(MsxProfile::Msx2Plus, 512);
        let mut main_bios = vec![0x11u8; 32768];
        main_bios[0x0000] = 0xAA;
        let mut sub_bios = vec![0x22u8; 16384];
        sub_bios[0x0000] = 0xBB;
        let mut disk_bios = vec![0x33u8; 16384];
        disk_bios[0x0000] = 0xCC;

        slots.mount_main_bios(main_bios);
        slots.mount_sub_bios(sub_bios);
        slots.mount_disk_bios(disk_bios);

        // Default primary slot = 0x00 (all pages slot 0-0 -> Main BIOS at pages 0..1)
        assert_eq!(slots.read(0x0000), 0xAA);

        // Switch page 3 to expanded Slot 3 (0b11_00_00_00 = 0xC0) so $FFFF controls Slot 3 subslots!
        slots.write_primary_slot(0xC0);
        // Set Slot 3 subslots: page 0 = sub 1 (Sub BIOS), page 1 = sub 2 (Disk BIOS), page 3 = sub 0 (RAM)
        // subslot reg = 0b00_00_10_01 = 0x09
        slots.write(0xFFFF, 0x09);
        // Reading $FFFF MUST return bitwise complement (!0x09 == 0xF6)
        assert_eq!(slots.read(0xFFFF), !0x09u8);

        // Now select primary slot 3 on all 4 pages (0xFF)
        slots.write_primary_slot(0xFF);
        assert_eq!(slots.read(0x0000), 0xBB); // Slot 3-1 Sub BIOS
        assert_eq!(slots.read(0x4000), 0xCC); // Slot 3-2 Disk BIOS
        assert_eq!(slots.read(0xFFFF), !0x09u8);

        // Writing $FFFE writes RAM in Slot 3-0 (NOT $FFFF subslot reg)
        slots.write(0xFFFE, 0x77);
        assert_eq!(slots.read(0xFFFE), 0x77);
        assert_eq!(slots.read(0xFFFF), !0x09u8);
    }

    #[test]
    fn memory_mapper_4mib_and_dirty_page_bitset() {
        let mut slots = SlotManager::for_profile(MsxProfile::Msx2Plus, 4096);
        assert_eq!(slots.ram_len(), MAX_RAM_BYTES);

        // Select Slot 3-0 (Memory Mapper) across all 4 pages
        slots.write_primary_slot(0xFF);
        slots.write(0xFFFF, 0x00);
        // Clear dirty bits from reset
        let mut dirty = vec![0u64; 16]; // 1024 pages / 64 = 16 u64 words
        slots.take_dirty_pages(&mut dirty);

        // Map segment 0 into page 0 ($FC), segment 255 into page 1 ($FD)
        slots.write_mapper(0xFC, 0);
        slots.write_mapper(0xFD, 255);
        assert_eq!(slots.read_mapper(0xFC), 0);
        assert_eq!(slots.read_mapper(0xFD), 255);

        // Write distinct bytes to segment 0 and segment 255 (top of 4 MiB!)
        slots.write(0x0042, 0x12);
        slots.write(0x4042, 0x34);
        assert_eq!(slots.read(0x0042), 0x12);
        assert_eq!(slots.read(0x4042), 0x34);

        // Switch page 0 to segment 255 -> reads 0x34
        slots.write_mapper(0xFC, 255);
        assert_eq!(slots.read(0x0042), 0x34);

        // Verify DirtyPageBitset recorded page 0 (seg 0 offset 0) and page 1020 (seg 255 * 4)
        slots.take_dirty_pages(&mut dirty);
        let mut pages = Vec::new();
        wasmulator_runtime_common::DirtyPageBitset::for_each_dirty_bit(&dirty, |p| pages.push(p));
        assert_eq!(pages, vec![0, 255 * 4]);
    }

    #[test]
    fn korean_hangul_rom_slot_kanji_io_and_savestate() {
        let mut slots = SlotManager::for_profile(MsxProfile::KoreanMsx2Plus, 512);

        // 128 KiB Korean Hangul ROM (8 × 16 KiB banks)
        let mut hangul = vec![0u8; 128 * 1024];
        for b in 0..8usize {
            hangul[b * MSX_PAGE_SIZE] = 0xA0 + b as u8;
        }
        slots.mount_hangul_rom(hangul);

        // Select Slot 3-3 (Hangul ROM) on pages 1 & 2, Slot 3-0 on page 3
        slots.write_primary_slot(0xFF);
        slots.write(0xFFFF, 0b00_11_11_00);
        assert_eq!(slots.read(0x4000), 0xA0); // bank 0
        assert_eq!(slots.read(0x8000), 0xA1); // bank 1
                                              // Switch Hangul ROM banks via $6000 and $7000
        slots.write(0x6000, 5);
        slots.write(0x7000, 7);
        assert_eq!(slots.read(0x4000), 0xA5);
        assert_eq!(slots.read(0x8000), 0xA7);

        // Mount 256 KiB Kanji ROM (JIS-1 + JIS-2) and verify $D8..=$DB addressing + 32-byte wrap
        let mut kanji = vec![0u8; 256 * 1024];
        // Glyph at high=1, low=2 -> addr = (1<<11) | (2<<5) = 0x0840
        kanji[0x0840] = 0x55;
        kanji[0x0841] = 0x66;
        // JIS-2 glyph at high=2, low=3 -> offset 0x20000 + (2<<11) + (3<<5) = 0x21060
        kanji[0x21060] = 0x99;
        slots.mount_kanji_rom(kanji);

        slots.write_kanji(0xD8, 2);
        slots.write_kanji(0xD9, 1);
        assert_eq!(slots.read_kanji(0xD9), 0x55);
        assert_eq!(slots.read_kanji(0xD9), 0x66);
        slots.write_kanji(0xDA, 3);
        slots.write_kanji(0xDB, 2);
        assert_eq!(slots.read_kanji(0xDB), 0x99);

        // Mount Cartridge A and verify SaveState round-trip
        let cart =
            Cartridge::from_bytes_with_mapper(vec![0x44u8; 32768], MapperKind::Plain).unwrap();
        slots.mount_cartridge_a(cart);

        let snap = slots.save_state();
        let bytes = postcard::to_allocvec(&snap).expect("serialize SlotsSaveState");
        let decoded: SlotsSaveState =
            postcard::from_bytes(&bytes).expect("deserialize SlotsSaveState");

        slots.reset(true);
        slots.load_state(decoded).unwrap();
        assert_eq!(slots.read(0x4000), 0xA5);
        assert_eq!(slots.read(0x8000), 0xA7);
    }

    #[test]
    fn msx1_unexpanded_ffff_and_super_lode_runner_snoop_and_256k_mapper_mask() {
        // MSX1: Slot 3 is unexpanded plain 64 KiB RAM -> $FFFF is normal RAM, NOT subslot reg!
        let mut msx1 = SlotManager::for_profile(MsxProfile::Msx1, 64);
        assert!(!msx1.is_expanded(3));
        msx1.write_primary_slot(0xFF);
        msx1.write(0xFFFF, 0x5A);
        assert_eq!(msx1.read(0xFFFF), 0x5A);

        // Super Lode Runner mounted in Cart A (Slot 1), page 0 mapped to BIOS (Slot 0):
        // bus write to $0000 still switches SLR bank at $8000..=$BFFF!
        let mut slr_rom = vec![0u8; 64 * 1024];
        for b in 0..4usize {
            slr_rom[b * 16384] = 0xD0 + b as u8;
        }
        let slr = Cartridge::from_bytes_with_mapper(slr_rom, MapperKind::SuperLodeRunner).unwrap();
        msx1.mount_cartridge_a(slr);
        // Page 0 = Slot 0 (BIOS), Page 2 = Slot 1 (Cart A)
        msx1.write_primary_slot(0b00_01_00_00);
        assert_eq!(msx1.read(0x8000), 0xD0);
        msx1.write(0x0000, 2); // snooped even though Page 0 is Slot 0!
        assert_eq!(msx1.read(0x8000), 0xD2);

        // MSX2 256 KiB Memory Mapper: unused upper 4 bits read back as 1 (0xF0)
        let mut msx2 = SlotManager::for_profile(MsxProfile::Msx2, 256);
        msx2.write_mapper(0xFC, 0x05);
        assert_eq!(msx2.read_mapper(0xFC), 0xF5);
    }

    #[test]
    fn slot0_stays_unexpanded_with_cbios_logo_and_slot3_coexists_with_sub_fmpac_disk_hangul() {
        for profile in [
            MsxProfile::Msx1,
            MsxProfile::Msx2,
            MsxProfile::Msx2Plus,
            MsxProfile::KoreanMsx2,
            MsxProfile::KoreanMsx2Plus,
        ] {
            let mut slots = SlotManager::for_profile(profile, profile.default_ram_kib());
            assert!(
                !slots.is_expanded(0),
                "{profile:?}: Primary Slot 0 must default to unexpanded"
            );
            assert!(
                !slots.is_expanded(1) && !slots.is_expanded(2),
                "{profile:?}: Cartridge slots 1 and 2 must default to unexpanded"
            );
            assert_eq!(
                slots.is_expanded(3),
                profile != MsxProfile::Msx1,
                "{profile:?}: Slot 3 expansion mismatch"
            );

            // Mount C-BIOS Logo BEFORE Main BIOS, then Main BIOS, then verify Slot 0 Pages 0..=2!
            let mut logo = vec![0x22u8; 16384];
            logo[0] = b'L';
            let mut main = vec![0x11u8; 32768];
            main[0] = b'M';
            main[0x4000] = b'N';

            slots.mount_cbios_logo(logo.clone());
            assert!(
                !slots.is_expanded(0),
                "{profile:?}: mount_cbios_logo must NEVER expand Slot 0"
            );
            slots.mount_main_bios(main.clone());
            assert!(
                !slots.is_expanded(0),
                "{profile:?}: mount_main_bios must NEVER expand Slot 0"
            );

            // Default primary_slot == 0x00 -> all pages read Slot 0
            assert_eq!(slots.read(0x0000), b'M');
            assert_eq!(slots.read(0x4000), b'N');
            assert_eq!(slots.read(0x8000), b'L');
            assert_eq!(slots.read(0xC000), 0xFF);
            // Slot 0 is unexpanded -> writing $FFFF must NOT turn $FFFF into a subslot register!
            slots.write(0xFFFF, 0x01);
            assert_eq!(slots.read(0xFFFF), 0xFF);
            assert_eq!(slots.read(0x0000), b'M');

            // Re-mounting logo after main must preserve Main BIOS at $0000..=$7FFF!
            logo[0] = b'G';
            slots.mount_cbios_logo(logo);
            assert_eq!(slots.read(0x0000), b'M');
            assert_eq!(slots.read(0x4000), b'N');
            assert_eq!(slots.read(0x8000), b'G');

            // Mount Sub BIOS (3-1 page 0), FM-PAC (3-1 page 1), Disk (3-2 page 1), Hangul (3-3 pages 1..2)
            let mut fmpac = vec![0x44u8; 16384];
            fmpac[0] = b'F';
            let mut sub = vec![0x33u8; 16384];
            sub[0] = b'S';
            let mut disk = vec![0x55u8; 16384];
            disk[0] = b'D';
            let mut hangul = vec![0x66u8; 32768];
            hangul[0] = b'H';
            hangul[0x4000] = b'K';

            // Mount FM-PAC BEFORE Sub BIOS to verify order independence in Slot 3-1
            slots.mount_fmpac_bios(fmpac);
            assert!(
                !slots.is_expanded(0),
                "{profile:?}: mount_fmpac_bios must NEVER expand Slot 0"
            );
            assert!(slots.is_expanded(3));
            slots.mount_sub_bios(sub);
            slots.mount_disk_bios(disk);
            slots.mount_hangul_rom(hangul);

            // Switch all pages to Primary Slot 3 (0xFF)
            slots.write_primary_slot(0xFF);
            // Subslots of Slot 3: Page 0 = 3-1 (Sub), Page 1 = 3-1 (FM-PAC), Page 2 = 3-3 (Hangul), Page 3 = 3-0 (RAM)
            slots.write(0xFFFF, 0b00_11_01_01);
            assert_eq!(slots.read(0x0000), b'S', "Slot 3-1 Page 0 = Sub BIOS");
            assert_eq!(slots.read(0x4000), b'F', "Slot 3-1 Page 1 = FM-PAC BIOS");
            assert_eq!(slots.read(0x8000), b'K', "Slot 3-3 Page 2 = Hangul ROM");

            // Check Disk BIOS in Slot 3-2 Page 1 and Hangul Page 1 in Slot 3-3
            slots.write(0xFFFF, 0b00_00_10_00);
            assert_eq!(slots.read(0x4000), b'D', "Slot 3-2 Page 1 = Disk BIOS");
            slots.write(0xFFFF, 0b00_11_11_00);
            assert_eq!(slots.read(0x4000), b'H', "Slot 3-3 Page 1 = Hangul ROM");
            assert_eq!(slots.read(0x8000), b'K', "Slot 3-3 Page 2 = Hangul ROM");

            // Check Slot 3-0 Main RAM still intact
            slots.write(0xFFFF, 0x00);
            slots.write(0xC123, 0x9A);
            assert_eq!(slots.read(0xC123), 0x9A);
        }
    }

    #[test]
    fn kor1_page2_hangul_rom_and_kor2_32k_sub_fmpac_coexistence() {
        // KOR-1: <= 16 KiB Hangul ROM with "AB" header pointing to $8000..=$BFFF maps to Page 2.
        let mut han_p2 = vec![0x11u8; 16384];
        han_p2[0..6].copy_from_slice(&[b'A', b'B', 0x10, 0x80, 0xCC, 0x80]);
        let dev_p2 = HangulRomDevice::new(han_p2.clone());
        assert_eq!(dev_p2.read(0x4000), 0xFF);
        assert_eq!(dev_p2.read(0x8000), b'A');
        assert_eq!(dev_p2.read(0x8001), b'B');

        // <= 16 KiB Hangul ROM pointing to $4000..=$7FFF still maps to Page 1.
        let mut han_p1 = vec![0x22u8; 16384];
        han_p1[0..4].copy_from_slice(&[b'A', b'B', 0x10, 0x40]);
        let dev_p1 = HangulRomDevice::new(han_p1);
        assert_eq!(dev_p1.read(0x4000), b'A');
        assert_eq!(dev_p1.read(0x8000), 0xFF);

        // On unexpanded MSX1, Page-2 16 KiB Hangul ROM mounts in unexpanded Slot 2-0 (keeping
        // Slot 3 unexpanded for Qnix Msxhan.rom's unexpanded CALSLT hook) and auto-relocates to
        // Slot 3-3 if Cart B is mounted.
        let mut msx1 = SlotManager::for_profile(MsxProfile::Msx1, 64);
        msx1.mount_hangul_rom(han_p2);
        assert!(!msx1.is_expanded(3), "Slot 3 stays unexpanded on MSX1");
        msx1.write_primary_slot(0b00_10_00_00); // Page 2 = Slot 2
        assert_eq!(msx1.read(0x8000), b'A');
        let cart_b_rom = vec![0xBBu8; 16384];
        msx1.mount_cartridge_b(Cartridge::from_bytes_auto(cart_b_rom).unwrap());
        assert!(msx1.is_expanded(3), "Hangul relocated to Slot 3-3");
        msx1.write_primary_slot(0b11_11_11_00); // Page 2 = Slot 3, Page 3 = Slot 3
        msx1.write(0xFFFF, 0b00_11_00_00); // Page 2 = 3-3 (Hangul), Page 3 = 3-0 (RAM)
        assert_eq!(msx1.read(0x8000), b'A');

        // KOR-2: 32 KiB Korean Sub-ROM (3-1 Pages 0..=1) + 16 KiB FM-PAC (auto-placed in 2-1 Page 1)
        // + Cart A (1-0) + Cart B (2-0) + Disk (3-2) + 32 KiB Hangul (3-3) all coexist with zero
        // collision in BOTH mount orders, and clear_sub_bios() clears both Page 0 & Page 1!
        for fmpac_first in [false, true] {
            let mut slots = SlotManager::for_profile(MsxProfile::KoreanMsx2, 128);
            let mut sub32 = vec![0x30u8; 32768];
            sub32[0] = b'0';
            sub32[0x4000] = b'1';
            let mut fmpac = vec![0x40u8; 16384];
            fmpac[0] = b'F';
            let mut disk = vec![0x50u8; 16384];
            disk[0] = b'D';
            let mut han32 = vec![0x60u8; 32768];
            han32[0] = b'H';
            han32[0x4000] = b'K';
            let mut cart_a = vec![0xA0u8; 16384];
            cart_a[0] = b'A';
            let mut cart_b = vec![0xB0u8; 16384];
            cart_b[0] = b'B';

            if fmpac_first {
                slots.mount_fmpac_bios(fmpac);
                slots.mount_sub_bios(sub32);
            } else {
                slots.mount_sub_bios(sub32);
                slots.mount_fmpac_bios(fmpac);
            }
            slots.mount_disk_bios(disk);
            slots.mount_hangul_rom(han32);
            slots.mount_cartridge_a(Cartridge::from_bytes_auto(cart_a).unwrap());
            slots.mount_cartridge_b(Cartridge::from_bytes_auto(cart_b).unwrap());

            // Verify 32 KiB Sub-ROM occupies Slot 3-1 Pages 0 AND 1 untouched!
            slots.write_primary_slot(0xFF);
            slots.write(0xFFFF, 0b00_00_01_01); // Page 0=3-1, Page 1=3-1
            assert_eq!(
                slots.read(0x0000),
                b'0',
                "Sub-ROM Page 0 (fmpac_first={fmpac_first})"
            );
            assert_eq!(
                slots.read(0x4000),
                b'1',
                "Sub-ROM Page 1 (fmpac_first={fmpac_first})"
            );

            // Verify Disk (3-2) and 32 KiB Hangul (3-3)
            slots.write(0xFFFF, 0b00_11_10_00); // Page 1=3-2, Page 2=3-3
            assert_eq!(slots.read(0x4000), b'D');
            assert_eq!(slots.read(0x8000), b'K');

            // Verify Cart A (1-0)
            slots.write_primary_slot(0b11_00_01_00); // Page 1 = Slot 1
            assert_eq!(slots.read(0x4000), b'A');

            // Verify Cart B (2-0) AND FM-PAC (2-1) in expanded Slot 2!
            assert!(slots.is_expanded(2));
            slots.write_primary_slot(0b10_00_10_00); // Page 1 = Slot 2, Page 3 = Slot 2
            slots.write(0xFFFF, 0b00_00_00_00); // Page 1 = 2-0 (Cart B)
            assert_eq!(slots.read(0x4000), b'B', "Cart B in Slot 2-0");
            slots.write(0xFFFF, 0b00_00_01_00); // Page 1 = 2-1 (FM-PAC)
            assert_eq!(slots.read(0x4000), b'F', "FM-PAC in Slot 2-1");

            // Verify clear_sub_bios() clears BOTH Page 0 and Page 1 of Slot 3-1 without harming FM-PAC
            slots.clear_sub_bios();
            slots.write_primary_slot(0xFF);
            slots.write(0xFFFF, 0b00_00_01_01);
            assert_eq!(slots.read(0x0000), 0xFF, "Sub-ROM Page 0 cleared");
            assert_eq!(slots.read(0x4000), 0xFF, "Sub-ROM Page 1 cleared");
            slots.write_primary_slot(0b10_00_10_00);
            slots.write(0xFFFF, 0b00_00_01_00);
            assert_eq!(
                slots.read(0x4000),
                b'F',
                "FM-PAC still intact after clear_sub_bios"
            );
        }
    }
}
