// SPDX-License-Identifier: MIT
//! Static-dispatch NES mapper enum covering all 20+ Phase 1 mappers plus cartridge RAM/ROM container.

pub mod mmc1;
pub mod mmc2_4;
pub mod mmc3;
pub mod mmc5;
pub mod simple;
pub mod sunsoft_namco;
pub mod vrc;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::CoreError;

use crate::cartridge::{CartridgeData, CartridgeHeader, Mirroring};
use mmc1::Mmc1;
use mmc2_4::Mmc24;
use mmc3::{Mmc3, Mmc3Variant};
use mmc5::Mmc5;
use simple::{AxRom, BnRomNina001, Camerica, CnRom, ColorDreams, GxRom, Nrom, UxRom};
use sunsoft_namco::{Namco163, SunsoftFme7};
use vrc::{Vrc24, Vrc6, Vrc7};

/// How a single 4 KiB PRG virtual page (`$8000..=$FFFF`, pages `8..=15`) maps into backing storage.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PrgPageMapping {
    /// Mapped directly into `Cartridge::prg_rom` at byte offset (eligible for Fastmem + CoW cheats).
    Rom(usize),
    /// Mapped into `Cartridge::prg_ram` at byte offset (used by MMC5 PRG-RAM-in-ROM-space).
    Ram(usize),
}

/// Computes wrapped byte offset for `bank` of size `bank_size` within a buffer of `total_len` bytes.
#[inline(always)]
pub fn bank_offset(bank: usize, bank_size: usize, total_len: usize) -> usize {
    if total_len == 0 || bank_size == 0 {
        return 0;
    }
    let count = (total_len / bank_size).max(1);
    (bank % count) * bank_size
}

/// Static-dispatch enum implementing all 20+ v1 NES mappers with zero `dyn` indirection.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Mapper {
    Nrom(Nrom),
    Mmc1(Mmc1),
    UxRom(UxRom),
    CnRom(CnRom),
    Mmc3(Mmc3),
    Mmc5(Mmc5),
    AxRom(AxRom),
    Mmc24(Mmc24),
    ColorDreams(ColorDreams),
    Namco163(Namco163),
    Vrc24(Vrc24),
    Vrc6(Vrc6),
    BnRomNina001(BnRomNina001),
    GxRom(GxRom),
    SunsoftFme7(SunsoftFme7),
    Camerica(Camerica),
    Vrc7(Box<Vrc7>),
}

impl Mapper {
    /// Instantiates the concrete mapper for `header.mapper_id`.
    pub fn from_header(header: &CartridgeHeader) -> Result<Self, CoreError> {
        match header.mapper_id {
            0 => Ok(Self::Nrom(Nrom::new(header))),
            1 => Ok(Self::Mmc1(Mmc1::new(header))),
            2 => Ok(Self::UxRom(UxRom::new(header))),
            3 => Ok(Self::CnRom(CnRom::new(header))),
            4 => Ok(Self::Mmc3(Mmc3::new(header, Mmc3Variant::Standard))),
            5 => Ok(Self::Mmc5(Mmc5::new())),
            7 => Ok(Self::AxRom(AxRom::new())),
            9 => Ok(Self::Mmc24(Mmc24::new(header, false))),
            10 => Ok(Self::Mmc24(Mmc24::new(header, true))),
            11 => Ok(Self::ColorDreams(ColorDreams::new(header))),
            19 => Ok(Self::Namco163(Namco163::new(header))),
            21 | 22 | 23 | 25 => Ok(Self::Vrc24(Vrc24::new(header))),
            24 => Ok(Self::Vrc6(Vrc6::new(header, false))),
            26 => Ok(Self::Vrc6(Vrc6::new(header, true))),
            34 => Ok(Self::BnRomNina001(BnRomNina001::new(header))),
            66 => Ok(Self::GxRom(GxRom::new(header))),
            69 => Ok(Self::SunsoftFme7(SunsoftFme7::new(header))),
            71 => Ok(Self::Camerica(Camerica::new(header))),
            85 => Ok(Self::Vrc7(Box::new(Vrc7::new(header)))),
            118 => Ok(Self::Mmc3(Mmc3::new(header, Mmc3Variant::TxSrom))),
            119 => Ok(Self::Mmc3(Mmc3::new(header, Mmc3Variant::TqRom))),
            206 => Ok(Self::Mmc3(Mmc3::new(header, Mmc3Variant::DxRom))),
            other => Err(CoreError::UnsupportedMapper(u32::from(other))),
        }
    }

    /// Returns `true` if this mapper clocks CPU-cycle counters or expansion audio.
    #[inline(always)]
    pub const fn needs_cpu_clock(&self) -> bool {
        matches!(
            self,
            Self::Mmc5(_)
                | Self::Namco163(_)
                | Self::Vrc24(_)
                | Self::Vrc6(_)
                | Self::SunsoftFme7(_)
                | Self::Vrc7(_)
        )
    }

    /// Returns `true` if this mapper synthesizes expansion audio.
    #[inline(always)]
    pub const fn has_expansion_audio(&self) -> bool {
        matches!(
            self,
            Self::Mmc5(_)
                | Self::Namco163(_)
                | Self::Vrc6(_)
                | Self::SunsoftFme7(_)
                | Self::Vrc7(_)
        )
    }

    /// Returns `true` if this mapper asserts the CPU IRQ line.
    #[inline(always)]
    pub fn irq_pending(&self) -> bool {
        match self {
            Self::Mmc3(m) => m.irq_pending(),
            Self::Mmc5(m) => m.irq_pending(),
            Self::Namco163(m) => m.irq_pending(),
            Self::Vrc24(m) => m.irq_pending(),
            Self::Vrc6(m) => m.irq_pending(),
            Self::SunsoftFme7(m) => m.irq_pending(),
            Self::Vrc7(m) => m.irq_pending(),
            _ => false,
        }
    }

    /// Clocks mapper CPU-cycle counters and expansion audio chips.
    #[inline]
    pub fn step_cpu_cycles(&mut self, cpu_cycles: u32) {
        match self {
            Self::Mmc5(m) => m.step_audio(cpu_cycles),
            Self::Namco163(m) => m.step_cycles(cpu_cycles),
            Self::Vrc24(m) => m.step_cycles(cpu_cycles),
            Self::Vrc6(m) => m.step_cycles(cpu_cycles),
            Self::SunsoftFme7(m) => m.step_cycles(cpu_cycles),
            Self::Vrc7(m) => m.step_cycles(cpu_cycles),
            _ => {}
        }
    }

    /// Returns current mixed expansion audio sample (0.0 for mappers without expansion audio).
    #[inline]
    pub fn expansion_audio_sample(&self) -> f32 {
        match self {
            Self::Mmc5(m) => m.audio_sample(),
            Self::Namco163(m) => m.audio_sample(),
            Self::Vrc6(m) => m.audio_sample(),
            Self::SunsoftFme7(m) => m.audio_sample(),
            Self::Vrc7(m) => m.audio_sample(),
            _ => 0.0,
        }
    }

    /// Observes a PPU address bus access (for MMC3 A12 scanline IRQ filtering).
    #[inline]
    pub fn observe_ppu_addr(&mut self, addr: u16, ppu_total_dots: u64) {
        if let Self::Mmc3(m) = self {
            m.observe_ppu_addr(addr, ppu_total_dots);
        }
    }

    /// Notifies mapper of a visible/pre-render scanline transition (for MMC5 scanline IRQ).
    #[inline]
    pub fn notify_scanline(&mut self, scanline: u16, rendering_enabled: bool) {
        if let Self::Mmc5(m) = self {
            m.notify_scanline(scanline, rendering_enabled);
        }
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        match self {
            Self::Nrom(m) => m.mirroring(),
            Self::Mmc1(m) => m.mirroring(),
            Self::UxRom(m) => m.mirroring(),
            Self::CnRom(m) => m.mirroring(),
            Self::Mmc3(m) => m.mirroring(),
            Self::Mmc5(m) => m.mirroring(),
            Self::AxRom(m) => m.mirroring(),
            Self::Mmc24(m) => m.mirroring(),
            Self::ColorDreams(m) => m.mirroring(),
            Self::Namco163(m) => m.mirroring(),
            Self::Vrc24(m) => m.mirroring(),
            Self::Vrc6(m) => m.mirroring(),
            Self::BnRomNina001(m) => m.mirroring(),
            Self::GxRom(m) => m.mirroring(),
            Self::SunsoftFme7(m) => m.mirroring(),
            Self::Camerica(m) => m.mirroring(),
            Self::Vrc7(m) => m.mirroring(),
        }
    }

    /// Resolves a `$8000..=$FFFF` 4 KiB page (`8..=15`) mapping for the Fastmem page table.
    pub fn prg_page_mapping(
        &self,
        page_4k: usize,
        prg_rom_len: usize,
        prg_ram_len: usize,
    ) -> PrgPageMapping {
        match self {
            Self::Nrom(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::Mmc1(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::UxRom(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::CnRom(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::Mmc3(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::Mmc5(m) => m.prg_page_mapping(page_4k, prg_rom_len, prg_ram_len),
            Self::AxRom(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::Mmc24(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::ColorDreams(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::Namco163(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::Vrc24(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::Vrc6(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::BnRomNina001(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::GxRom(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::SunsoftFme7(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::Camerica(m) => m.prg_page_mapping(page_4k, prg_rom_len),
            Self::Vrc7(m) => m.prg_page_mapping(page_4k, prg_rom_len),
        }
    }
}

/// Complete mounted NES cartridge: immutable ROM buffers, mutable RAM buffers, and `Mapper`.
#[derive(Clone, Debug)]
pub struct Cartridge {
    pub header: CartridgeHeader,
    pub fingerprint: [u8; 32],
    pub prg_rom: Vec<u8>,
    pub chr_mem: Vec<u8>,
    pub chr_is_ram: bool,
    pub prg_ram: Vec<u8>,
    pub prg_ram_dirty: bool,
    pub mapper: Mapper,
}

/// Serializable mutable cartridge state stored inside SaveState section `"MAPPER"`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CartridgeSaveState {
    pub mapper_id: u16,
    pub mapper: Mapper,
    pub prg_ram: Vec<u8>,
    /// Populated only when `chr_is_ram == true` to keep SaveStates compact.
    pub chr_ram: Vec<u8>,
}

impl Cartridge {
    /// Instantiates a [`Cartridge`] from parsed [`CartridgeData`].
    pub fn from_data(data: CartridgeData) -> Result<Self, CoreError> {
        let mapper = Mapper::from_header(&data.header)?;
        let chr_is_ram = data.chr_rom.is_empty();
        let chr_mem = if chr_is_ram {
            vec![0u8; data.header.chr_ram_bytes.max(8 * 1024)]
        } else {
            data.chr_rom
        };
        let mut prg_ram = vec![0u8; data.header.total_prg_ram_bytes()];
        if let Some(trainer) = data.trainer {
            let start = 0x1000; // $7000 inside $6000..$7FFF
            if prg_ram.len() >= start + 512 {
                prg_ram[start..start + 512].copy_from_slice(&trainer);
            }
        }

        Ok(Self {
            header: data.header,
            fingerprint: data.fingerprint,
            prg_rom: data.prg_rom,
            chr_mem,
            chr_is_ram,
            prg_ram,
            prg_ram_dirty: false,
            mapper,
        })
    }

    /// Resets mapper registers cleanly (preserving battery-backed PRG-RAM on soft reset, clearing
    /// volatile RAM only when `hard && !has_battery`).
    pub fn reset(&mut self, hard: bool) {
        if let Ok(fresh) = Mapper::from_header(&self.header) {
            self.mapper = fresh;
        }
        if hard && !self.header.has_battery {
            self.prg_ram.fill(0);
        }
        if hard && self.chr_is_ram {
            self.chr_mem.fill(0);
        }
    }

    /// Reads CPU expansion space (`$4020..=$7FFF`).
    pub fn cpu_read_low(&mut self, addr: u16, open_bus: u8) -> u8 {
        if addr < 0x6000 {
            return match &mut self.mapper {
                Mapper::Mmc5(m) => m.cpu_read_ex(addr, open_bus).unwrap_or(open_bus),
                Mapper::Namco163(m) => m.cpu_read_ex(addr).unwrap_or(open_bus),
                _ => open_bus,
            };
        }
        // $6000..=$7FFF
        match &self.mapper {
            Mapper::Mmc1(m) => {
                if m.prg_ram_enabled() && !self.prg_ram.is_empty() {
                    let off = m.prg_ram_offset(addr, self.prg_ram.len());
                    self.prg_ram[off]
                } else {
                    open_bus
                }
            }
            Mapper::Mmc3(m) => {
                if m.prg_ram_readable() && !self.prg_ram.is_empty() {
                    self.prg_ram[usize::from(addr & 0x1FFF) % self.prg_ram.len()]
                } else {
                    open_bus
                }
            }
            Mapper::Mmc5(m) => {
                if !self.prg_ram.is_empty() {
                    let off = m.prg_ram_offset_6000(addr, self.prg_ram.len());
                    self.prg_ram[off]
                } else {
                    open_bus
                }
            }
            Mapper::SunsoftFme7(m) => m.read_6000(addr, &self.prg_rom, &self.prg_ram, open_bus),
            Mapper::Vrc6(m) => {
                if m.prg_ram_enabled() && !self.prg_ram.is_empty() {
                    self.prg_ram[usize::from(addr & 0x1FFF) % self.prg_ram.len()]
                } else {
                    open_bus
                }
            }
            Mapper::Vrc7(m) => {
                if m.prg_ram_enabled() && !self.prg_ram.is_empty() {
                    self.prg_ram[usize::from(addr & 0x1FFF) % self.prg_ram.len()]
                } else {
                    open_bus
                }
            }
            _ => {
                if !self.prg_ram.is_empty() {
                    self.prg_ram[usize::from(addr & 0x1FFF) % self.prg_ram.len()]
                } else {
                    open_bus
                }
            }
        }
    }

    /// Side-effect-free peek of `$4020..=$7FFF`.
    pub fn cpu_peek_low(&self, addr: u16) -> u8 {
        if addr < 0x6000 {
            return match &self.mapper {
                Mapper::Mmc5(m) => m.cpu_peek_ex(addr).unwrap_or(0),
                Mapper::Namco163(m) => m.cpu_peek_ex(addr).unwrap_or(0),
                _ => 0,
            };
        }
        match &self.mapper {
            Mapper::Mmc1(m) => {
                if m.prg_ram_enabled() && !self.prg_ram.is_empty() {
                    self.prg_ram[m.prg_ram_offset(addr, self.prg_ram.len())]
                } else {
                    0
                }
            }
            Mapper::Mmc5(m) => {
                if !self.prg_ram.is_empty() {
                    self.prg_ram[m.prg_ram_offset_6000(addr, self.prg_ram.len())]
                } else {
                    0
                }
            }
            Mapper::SunsoftFme7(m) => m.read_6000(addr, &self.prg_rom, &self.prg_ram, 0),
            _ => {
                if !self.prg_ram.is_empty() {
                    self.prg_ram[usize::from(addr & 0x1FFF) % self.prg_ram.len()]
                } else {
                    0
                }
            }
        }
    }

    /// Writes CPU space `$4020..=$FFFF`. Returns `true` if PRG Fastmem mappings changed.
    pub fn cpu_write(&mut self, addr: u16, val: u8, cpu_cycle: u64) -> bool {
        // First handle PRG-RAM writes in $6000..=$7FFF (note: NINA-001 also decodes $7FFD..$7FFF!).
        if (0x6000..=0x7FFF).contains(&addr) {
            let mut prg_changed = false;
            match &mut self.mapper {
                Mapper::BnRomNina001(m) => {
                    prg_changed = m.cpu_write(addr, val);
                    if !self.prg_ram.is_empty() {
                        let idx = usize::from(addr & 0x1FFF) % self.prg_ram.len();
                        self.prg_ram[idx] = val;
                        self.prg_ram_dirty = true;
                    }
                }
                Mapper::Mmc1(m) => {
                    if m.prg_ram_enabled() && !self.prg_ram.is_empty() {
                        let off = m.prg_ram_offset(addr, self.prg_ram.len());
                        self.prg_ram[off] = val;
                        self.prg_ram_dirty = true;
                    }
                }
                Mapper::Mmc3(m) => {
                    if m.prg_ram_writable() && !self.prg_ram.is_empty() {
                        let idx = usize::from(addr & 0x1FFF) % self.prg_ram.len();
                        self.prg_ram[idx] = val;
                        self.prg_ram_dirty = true;
                    }
                }
                Mapper::Mmc5(m) => {
                    if m.prg_ram_writable() && !self.prg_ram.is_empty() {
                        let off = m.prg_ram_offset_6000(addr, self.prg_ram.len());
                        self.prg_ram[off] = val;
                        self.prg_ram_dirty = true;
                    }
                }
                Mapper::SunsoftFme7(m) => {
                    if m.write_6000(addr, val, &mut self.prg_ram) {
                        self.prg_ram_dirty = true;
                    }
                }
                Mapper::Vrc6(m) => {
                    if m.prg_ram_enabled() && !self.prg_ram.is_empty() {
                        let idx = usize::from(addr & 0x1FFF) % self.prg_ram.len();
                        self.prg_ram[idx] = val;
                        self.prg_ram_dirty = true;
                    }
                }
                Mapper::Vrc7(m) => {
                    if m.prg_ram_enabled() && !self.prg_ram.is_empty() {
                        let idx = usize::from(addr & 0x1FFF) % self.prg_ram.len();
                        self.prg_ram[idx] = val;
                        self.prg_ram_dirty = true;
                    }
                }
                _ => {
                    if !self.prg_ram.is_empty() {
                        let idx = usize::from(addr & 0x1FFF) % self.prg_ram.len();
                        self.prg_ram[idx] = val;
                        self.prg_ram_dirty = true;
                    }
                }
            }
            return prg_changed;
        }

        // MMC5 allows writing PRG-RAM mapped into $8000..=$DFFF when write-protect is unlocked.
        if addr >= 0x8000 {
            if let Mapper::Mmc5(m) = &self.mapper {
                let page_4k = usize::from(addr >> 12);
                if let PrgPageMapping::Ram(base) =
                    m.prg_page_mapping(page_4k, self.prg_rom.len(), self.prg_ram.len())
                {
                    if m.prg_ram_writable() && !self.prg_ram.is_empty() {
                        let off = (base + usize::from(addr & 0x0FFF)) % self.prg_ram.len();
                        self.prg_ram[off] = val;
                        self.prg_ram_dirty = true;
                    }
                }
            }
        }

        match &mut self.mapper {
            Mapper::Nrom(_) => false,
            Mapper::Mmc1(m) => m.cpu_write(addr, val, cpu_cycle),
            Mapper::UxRom(m) => m.cpu_write(addr, val),
            Mapper::CnRom(m) => m.cpu_write(addr, val),
            Mapper::Mmc3(m) => m.cpu_write(addr, val),
            Mapper::Mmc5(m) => m.cpu_write(addr, val),
            Mapper::AxRom(m) => m.cpu_write(addr, val),
            Mapper::Mmc24(m) => m.cpu_write(addr, val),
            Mapper::ColorDreams(m) => m.cpu_write(addr, val),
            Mapper::Namco163(m) => m.cpu_write(addr, val),
            Mapper::Vrc24(m) => m.cpu_write(addr, val),
            Mapper::Vrc6(m) => m.cpu_write(addr, val),
            Mapper::BnRomNina001(m) => m.cpu_write(addr, val),
            Mapper::GxRom(m) => m.cpu_write(addr, val),
            Mapper::SunsoftFme7(m) => m.cpu_write(addr, val),
            Mapper::Camerica(m) => m.cpu_write(addr, val),
            Mapper::Vrc7(m) => m.cpu_write(addr, val),
        }
    }

    /// Reads a CHR pattern byte (`$0000..=$1FFF`), updating MMC2/MMC4 latches when `is_ppu_fetch`.
    #[inline]
    pub fn read_chr(
        &mut self,
        addr: u16,
        ciram: &[u8],
        mmc5_bg_set: bool,
        is_ppu_fetch: bool,
    ) -> u8 {
        let val = self.peek_chr(addr, ciram, mmc5_bg_set);
        if is_ppu_fetch {
            if let Mapper::Mmc24(m) = &mut self.mapper {
                m.notify_chr_read(addr);
            }
        }
        val
    }

    /// Side-effect-free CHR read (`$0000..=$1FFF`).
    #[inline]
    pub fn peek_chr(&self, addr: u16, ciram: &[u8], mmc5_bg_set: bool) -> u8 {
        let len = self.chr_mem.len();
        if len == 0 {
            return 0;
        }
        match &self.mapper {
            Mapper::Mmc3(m) => m.read_chr(addr, &self.chr_mem),
            Mapper::Namco163(m) => m.read_chr(addr, &self.chr_mem, ciram),
            Mapper::Mmc5(m) => {
                let off = m.chr_offset(addr, len, mmc5_bg_set);
                self.chr_mem.get(off).copied().unwrap_or(0)
            }
            Mapper::Mmc1(m) => self.chr_mem[m.chr_offset(addr, len)],
            Mapper::CnRom(m) => self.chr_mem[m.chr_offset(addr, len)],
            Mapper::Mmc24(m) => self.chr_mem[m.chr_offset_peek(addr, len)],
            Mapper::ColorDreams(m) => self.chr_mem[m.chr_offset(addr, len)],
            Mapper::Vrc24(m) => self.chr_mem[m.chr_offset(addr, len)],
            Mapper::Vrc6(m) => self.chr_mem[m.chr_offset(addr, len)],
            Mapper::BnRomNina001(m) => self.chr_mem[m.chr_offset(addr, len)],
            Mapper::GxRom(m) => self.chr_mem[m.chr_offset(addr, len)],
            Mapper::SunsoftFme7(m) => self.chr_mem[m.chr_offset(addr, len)],
            Mapper::Vrc7(m) => self.chr_mem[m.chr_offset(addr, len)],
            Mapper::Nrom(_) | Mapper::UxRom(_) | Mapper::AxRom(_) | Mapper::Camerica(_) => {
                self.chr_mem[usize::from(addr & 0x1FFF) % len]
            }
        }
    }

    /// Reads CHR from an explicit 4 KiB bank (used by MMC5 Extended Attributes and Split Screen).
    #[inline]
    pub fn read_chr_4k_bank(&self, bank_4k: u16, addr_in_4k: u16) -> u8 {
        if self.chr_mem.is_empty() {
            return 0;
        }
        let off = bank_offset(usize::from(bank_4k), 4 * 1024, self.chr_mem.len())
            + usize::from(addr_in_4k & 0x0FFF);
        self.chr_mem.get(off).copied().unwrap_or(0)
    }

    /// Writes CHR (`$0000..=$1FFF`) if backed by CHR-RAM, TQROM RAM bank, or Namco 163 CIRAM.
    pub fn write_chr(&mut self, addr: u16, val: u8, ciram: &mut [u8]) {
        match &mut self.mapper {
            Mapper::Mmc3(m) => m.write_chr(addr, val, &mut self.chr_mem, self.chr_is_ram),
            Mapper::Namco163(m) => {
                m.write_chr(addr, val, &mut self.chr_mem, self.chr_is_ram, ciram)
            }
            _ => {
                if !self.chr_is_ram || self.chr_mem.is_empty() {
                    return;
                }
                let len = self.chr_mem.len();
                let off = match &self.mapper {
                    Mapper::Mmc1(m) => m.chr_offset(addr, len),
                    Mapper::CnRom(m) => m.chr_offset(addr, len),
                    Mapper::Mmc5(m) => m.chr_offset(addr, len, false),
                    Mapper::Mmc24(m) => m.chr_offset_peek(addr, len),
                    Mapper::ColorDreams(m) => m.chr_offset(addr, len),
                    Mapper::Vrc24(m) => m.chr_offset(addr, len),
                    Mapper::Vrc6(m) => m.chr_offset(addr, len),
                    Mapper::BnRomNina001(m) => m.chr_offset(addr, len),
                    Mapper::GxRom(m) => m.chr_offset(addr, len),
                    Mapper::SunsoftFme7(m) => m.chr_offset(addr, len),
                    Mapper::Vrc7(m) => m.chr_offset(addr, len),
                    _ => usize::from(addr & 0x1FFF) % len,
                };
                if let Some(cell) = self.chr_mem.get_mut(off) {
                    *cell = val;
                }
            }
        }
    }

    /// Reads nametable byte (`$2000..=$2FFF`) honoring MMC5, Namco 163, TxSROM, and mirroring.
    #[inline]
    pub fn read_nametable(&self, addr: u16, ciram: &[u8]) -> u8 {
        match &self.mapper {
            Mapper::Mmc5(m) => m.read_nametable(addr, ciram),
            Mapper::Namco163(m) => m.read_nametable(addr, &self.chr_mem, ciram),
            Mapper::Mmc3(m) => ciram[m.map_nametable_addr(addr) & 0x0FFF],
            _ => ciram[self.mapper.mirroring().map_nametable_addr(addr) & 0x0FFF],
        }
    }

    /// Writes nametable byte (`$2000..=$2FFF`).
    #[inline]
    pub fn write_nametable(&mut self, addr: u16, val: u8, ciram: &mut [u8]) {
        match &mut self.mapper {
            Mapper::Mmc5(m) => m.write_nametable(addr, val, ciram),
            Mapper::Namco163(m) => m.write_nametable(addr, val, ciram),
            Mapper::Mmc3(m) => {
                let idx = m.map_nametable_addr(addr) & 0x0FFF;
                ciram[idx] = val;
            }
            _ => {
                let idx = self.mapper.mirroring().map_nametable_addr(addr) & 0x0FFF;
                ciram[idx] = val;
            }
        }
    }

    pub fn save_state(&self) -> CartridgeSaveState {
        CartridgeSaveState {
            mapper_id: self.header.mapper_id,
            mapper: self.mapper.clone(),
            prg_ram: self.prg_ram.clone(),
            chr_ram: if self.chr_is_ram {
                self.chr_mem.clone()
            } else {
                Vec::new()
            },
        }
    }

    pub fn load_state(&mut self, state: CartridgeSaveState) -> Result<(), CoreError> {
        if state.mapper_id != self.header.mapper_id {
            return Err(CoreError::InvalidState(format!(
                "mapper mismatch on load_state: expected {}, got {}",
                self.header.mapper_id, state.mapper_id
            )));
        }
        self.mapper = state.mapper;
        if state.prg_ram.len() == self.prg_ram.len() {
            self.prg_ram.copy_from_slice(&state.prg_ram);
        } else {
            self.prg_ram = state.prg_ram;
        }
        if self.chr_is_ram && !state.chr_ram.is_empty() {
            if state.chr_ram.len() == self.chr_mem.len() {
                self.chr_mem.copy_from_slice(&state.chr_ram);
            } else {
                self.chr_mem = state.chr_ram;
            }
        }
        Ok(())
    }
}
