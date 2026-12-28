// SPDX-License-Identifier: MIT
//! MMC3 family mappers:
//! - Mapper 4: MMC3 (TxROM) with exact A12 rising-edge filter & scanline IRQ counter
//! - Mapper 118: TxSROM (MMC3 with CHR bit-7 nametable mirroring control)
//! - Mapper 119: TQROM (MMC3 with mixed CHR-ROM and 8 KiB CHR-RAM)
//! - Mapper 206: DxROM / Namco 108 (simplified MMC3 subset, no IRQ or mode swap)

use serde::{Deserialize, Serialize};

use crate::cartridge::{CartridgeHeader, Mirroring};
use crate::mappers::{bank_offset, PrgPageMapping};

/// Hardware variant inside the MMC3 mapper family.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mmc3Variant {
    /// Standard Sharp MMC3B/C (Mapper 4).
    Standard,
    /// TxSROM (Mapper 118): CHR bank bit 7 drives CIRAM A10.
    TxSrom,
    /// TQROM (Mapper 119): CHR bank bit 6 selects 8 KiB on-cart CHR-RAM vs CHR-ROM.
    TqRom,
    /// DxROM / Namco 108 (Mapper 206): fixed mode 0, no IRQ, fixed header mirroring.
    DxRom,
}

/// Minimum PPU dots A12 must stay low before a rising edge clocks the MMC3 IRQ counter.
/// Corresponds to 3 M2 cycles (~9-12 PPU dots), rejecting intra-scanline sprite fetch pulses
/// while clocking once per scanline and on manual `$2006` A12 toggles.
const A12_FILTER_MIN_LOW_DOTS: u64 = 10;

/// Unified MMC3 / TxSROM / TQROM / DxROM state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mmc3 {
    variant: Mmc3Variant,
    bank_select: u8,
    regs: [u8; 8],
    mirroring: Mirroring,
    four_screen: bool,
    prg_ram_enabled: bool,
    prg_ram_write_protect: bool,
    irq_latch: u8,
    irq_counter: u8,
    irq_reload: bool,
    irq_enabled: bool,
    irq_pending: bool,
    /// Alternate Sharp MMC3A / MMC6 revision flag (`false` = standard Rev B default).
    rev_a_behavior: bool,
    /// Last PPU total dot counter when PPU address bit 12 (`A12`) was observed high (`1`).
    last_a12_high_dot: u64,
    a12_prev: bool,
    /// Dedicated 8 KiB CHR-RAM used by Mapper 119 (TQROM) when bank bit 6 is set.
    tqrom_chr_ram: Vec<u8>,
}

impl Mmc3 {
    pub fn new(header: &CartridgeHeader, variant: Mmc3Variant) -> Self {
        let tqrom_chr_ram = if variant == Mmc3Variant::TqRom {
            vec![0u8; 8 * 1024]
        } else {
            Vec::new()
        };
        Self {
            variant,
            bank_select: 0,
            regs: [0, 2, 4, 5, 6, 7, 0, 1],
            mirroring: header.mirroring,
            four_screen: header.mirroring == Mirroring::FourScreen,
            // Power-on enabled so Blargg $6000 test ROMs writing $6000 immediately work.
            prg_ram_enabled: true,
            prg_ram_write_protect: false,
            irq_latch: 0,
            irq_counter: 0,
            irq_reload: false,
            irq_enabled: false,
            irq_pending: false,
            rev_a_behavior: false,
            last_a12_high_dot: 0,
            a12_prev: false,
            tqrom_chr_ram,
        }
    }

    #[inline]
    pub fn variant(&self) -> Mmc3Variant {
        self.variant
    }

    #[inline]
    pub fn set_rev_a_behavior(&mut self, rev_a: bool) {
        self.rev_a_behavior = rev_a;
    }

    #[inline]
    pub fn prg_ram_readable(&self) -> bool {
        self.prg_ram_enabled
    }

    #[inline]
    pub fn prg_ram_writable(&self) -> bool {
        self.prg_ram_enabled && !self.prg_ram_write_protect
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.irq_pending
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        if addr < 0x8000 {
            return false;
        }
        let even = (addr & 1) == 0;
        if self.variant == Mmc3Variant::DxRom {
            // DxROM / Namco 108 only decodes $8000..$9FFF (bits 0..2 of bank select).
            if addr <= 0x9FFF {
                if even {
                    self.bank_select = val & 0x07;
                } else {
                    let idx = usize::from(self.bank_select & 0x07);
                    self.regs[idx] = match idx {
                        0 | 1 => val & 0x3E,
                        2..=5 => val & 0x3F,
                        _ => val & 0x0F,
                    };
                    return idx >= 6;
                }
            }
            return false;
        }

        match addr & 0xE001 {
            0x8000 => {
                let prev_prg_mode = self.bank_select & 0x40;
                self.bank_select = val;
                (val & 0x40) != prev_prg_mode
            }
            0x8001 => {
                let idx = usize::from(self.bank_select & 0x07);
                self.regs[idx] = match idx {
                    0 | 1 => val & 0xFE,
                    6 | 7 => val & 0x3F,
                    _ => val,
                };
                idx >= 6
            }
            0xA000 => {
                if !self.four_screen && self.variant != Mmc3Variant::TxSrom {
                    self.mirroring = if (val & 0x01) != 0 {
                        Mirroring::Horizontal
                    } else {
                        Mirroring::Vertical
                    };
                }
                false
            }
            0xA001 => {
                self.prg_ram_enabled = (val & 0x80) != 0;
                self.prg_ram_write_protect = (val & 0x40) != 0;
                false
            }
            0xC000 => {
                self.irq_latch = val;
                false
            }
            0xC001 => {
                self.irq_counter = 0;
                self.irq_reload = true;
                false
            }
            0xE000 => {
                self.irq_enabled = false;
                self.irq_pending = false;
                false
            }
            0xE001 => {
                self.irq_enabled = true;
                false
            }
            _ => false,
        }
    }

    /// Observes PPU address line A12 at `ppu_total_dots` and clocks the scanline IRQ counter
    /// on filtered rising edges (`0 -> 1` after A12 remained low for `>= A12_FILTER_MIN_LOW_DOTS`).
    #[inline]
    pub fn observe_ppu_addr(&mut self, addr: u16, ppu_total_dots: u64) {
        if self.variant == Mmc3Variant::DxRom {
            return;
        }
        let a12 = (addr & 0x1000) != 0;
        if a12 {
            if !self.a12_prev
                && ppu_total_dots.saturating_sub(self.last_a12_high_dot) >= A12_FILTER_MIN_LOW_DOTS
            {
                self.clock_irq_counter();
            }
            self.last_a12_high_dot = ppu_total_dots;
        }
        self.a12_prev = a12;
    }

    /// Directly clocks the MMC3 IRQ counter (used by both A12 edge filter and unit tests).
    pub fn clock_irq_counter(&mut self) {
        let prev = self.irq_counter;
        let reloaded = self.irq_reload;

        if self.irq_counter == 0 || self.irq_reload {
            self.irq_counter = self.irq_latch;
            self.irq_reload = false;
        } else {
            self.irq_counter -= 1;
        }

        if self.irq_counter == 0 && self.irq_enabled {
            if self.rev_a_behavior {
                // Sharp MMC3A / MMC6: only asserts IRQ when counter decremented 1->0 or reloaded 0.
                if prev != 0 || reloaded {
                    self.irq_pending = true;
                }
            } else {
                // Standard Sharp MMC3B/C: asserts IRQ whenever counter reaches 0.
                self.irq_pending = true;
            }
        }
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let bank8_count = (prg_rom_len / (8 * 1024)).max(1);
        let second_last = bank8_count.saturating_sub(2);
        let last = bank8_count.saturating_sub(1);
        let prg_mode = self.variant != Mmc3Variant::DxRom && (self.bank_select & 0x40) != 0;
        let sub = (page_4k & 1) * 4096;

        let bank = match page_4k {
            8 | 9 => {
                if prg_mode {
                    second_last
                } else {
                    usize::from(self.regs[6])
                }
            }
            10 | 11 => usize::from(self.regs[7]),
            12 | 13 => {
                if prg_mode {
                    usize::from(self.regs[6])
                } else {
                    second_last
                }
            }
            _ => last,
        };
        PrgPageMapping::Rom(bank_offset(bank, 8 * 1024, prg_rom_len) + sub)
    }

    #[inline]
    fn raw_chr_bank_1k(&self, slot: usize) -> u8 {
        let chr_invert = self.variant != Mmc3Variant::DxRom && (self.bank_select & 0x80) != 0;
        let effective_slot = if chr_invert { slot ^ 4 } else { slot };
        match effective_slot {
            0 => self.regs[0] & 0xFE,
            1 => (self.regs[0] & 0xFE) | 1,
            2 => self.regs[1] & 0xFE,
            3 => (self.regs[1] & 0xFE) | 1,
            4 => self.regs[2],
            5 => self.regs[3],
            6 => self.regs[4],
            _ => self.regs[5],
        }
    }

    /// Reads CHR byte handling TQROM mixed CHR-RAM/CHR-ROM transparently.
    #[inline]
    pub fn read_chr(&self, addr: u16, chr_mem: &[u8]) -> u8 {
        let slot = usize::from((addr >> 10) & 0x07);
        let inner = usize::from(addr & 0x03FF);
        let bank = self.raw_chr_bank_1k(slot);
        if self.variant == Mmc3Variant::TqRom && (bank & 0x40) != 0 {
            let ram_idx = (usize::from(bank & 0x07) << 10) | inner;
            self.tqrom_chr_ram[ram_idx & 0x1FFF]
        } else {
            let masked_bank = if self.variant == Mmc3Variant::TqRom {
                usize::from(bank & 0x3F)
            } else {
                usize::from(bank)
            };
            let off = bank_offset(masked_bank, 1024, chr_mem.len()) + inner;
            chr_mem.get(off).copied().unwrap_or(0)
        }
    }

    /// Writes CHR byte when cartridge uses CHR-RAM or TQROM RAM bank (`bit 6 == 1`).
    #[inline]
    pub fn write_chr(&mut self, addr: u16, val: u8, chr_mem: &mut [u8], chr_is_ram: bool) {
        let slot = usize::from((addr >> 10) & 0x07);
        let inner = usize::from(addr & 0x03FF);
        let bank = self.raw_chr_bank_1k(slot);
        if self.variant == Mmc3Variant::TqRom && (bank & 0x40) != 0 {
            let ram_idx = (usize::from(bank & 0x07) << 10) | inner;
            self.tqrom_chr_ram[ram_idx & 0x1FFF] = val;
        } else if chr_is_ram && !chr_mem.is_empty() {
            let off = bank_offset(usize::from(bank), 1024, chr_mem.len()) + inner;
            if let Some(cell) = chr_mem.get_mut(off) {
                *cell = val;
            }
        }
    }

    /// Maps nametable address (`$2000..=$2FFF`) to CIRAM offset, supporting TxSROM (Mapper 118)
    /// CHR bit-7 per-quadrant nametable selection.
    #[inline]
    pub fn map_nametable_addr(&self, addr: u16) -> usize {
        if self.variant == Mmc3Variant::TxSrom {
            let nt = usize::from((addr >> 10) & 0x03);
            let chr_invert = (self.bank_select & 0x80) != 0;
            // In TxSROM, CIRAM A10 is wired to CHR A17 (bit 7 of the bank register selected
            // by PPU A11..A10 mirrored through the MMC3 CHR inversion mode).
            let raw_reg = if !chr_invert {
                match nt {
                    0 | 1 => self.regs[0],
                    _ => self.regs[1],
                }
            } else {
                self.regs[2 + nt]
            };
            let table = usize::from((raw_reg >> 7) & 1);
            (table << 10) | usize::from(addr & 0x03FF)
        } else {
            self.mirroring.map_nametable_addr(addr)
        }
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}
