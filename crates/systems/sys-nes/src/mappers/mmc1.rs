// SPDX-License-Identifier: MIT
//! Mapper 1: Nintendo MMC1 (SxROM / SUROM / SOROM / SXROM).

use serde::{Deserialize, Serialize};

use crate::cartridge::{CartridgeHeader, Mirroring};
use crate::mappers::{bank_offset, PrgPageMapping};

/// MMC1 (Mapper 1) with 5-bit serial shift register, consecutive-cycle write filter,
/// PRG/CHR banking modes, mirroring control, PRG-RAM enable/banking, and SUROM 512 KiB support.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mmc1 {
    shift_reg: u8,
    shift_count: u8,
    control: u8,
    chr_bank0: u8,
    chr_bank1: u8,
    prg_bank: u8,
    last_write_cycle: u64,
    mirroring: Mirroring,
}

impl Mmc1 {
    pub fn new(header: &CartridgeHeader) -> Self {
        Self {
            shift_reg: 0,
            shift_count: 0,
            // Power-on default: PRG mode 3 (fix last bank at $C000).
            control: 0x0C,
            chr_bank0: 0,
            chr_bank1: 0,
            prg_bank: 0,
            last_write_cycle: u64::MAX,
            mirroring: header.mirroring,
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8, cpu_cycle: u64) -> bool {
        if addr < 0x8000 {
            return false;
        }
        // Ignore back-to-back writes on consecutive CPU cycles (e.g. RMW instructions).
        let consecutive =
            self.last_write_cycle != u64::MAX && cpu_cycle.wrapping_sub(self.last_write_cycle) <= 1;
        self.last_write_cycle = cpu_cycle;
        if consecutive {
            return false;
        }

        if (val & 0x80) != 0 {
            self.shift_reg = 0;
            self.shift_count = 0;
            self.control |= 0x0C;
            return true;
        }

        self.shift_reg |= (val & 0x01) << self.shift_count;
        self.shift_count += 1;
        if self.shift_count < 5 {
            return false;
        }

        let reg_val = self.shift_reg & 0x1F;
        self.shift_reg = 0;
        self.shift_count = 0;

        match addr {
            0x8000..=0x9FFF => {
                self.control = reg_val;
                self.mirroring = match reg_val & 0x03 {
                    0 => Mirroring::SingleScreenLower,
                    1 => Mirroring::SingleScreenUpper,
                    2 => Mirroring::Vertical,
                    _ => Mirroring::Horizontal,
                };
                true
            }
            0xA000..=0xBFFF => {
                self.chr_bank0 = reg_val;
                true // SUROM/SXROM may alter high PRG/PRG-RAM bank via CHR0.
            }
            0xC000..=0xDFFF => {
                self.chr_bank1 = reg_val;
                false
            }
            0xE000..=0xFFFF => {
                self.prg_bank = reg_val;
                true
            }
            _ => false,
        }
    }

    #[inline]
    pub fn prg_ram_enabled(&self) -> bool {
        (self.prg_bank & 0x10) == 0
    }

    #[inline]
    pub fn prg_ram_offset(&self, addr: u16, prg_ram_len: usize) -> usize {
        let bank = if prg_ram_len >= 32 * 1024 {
            usize::from((self.chr_bank0 >> 2) & 0x03)
        } else if prg_ram_len >= 16 * 1024 {
            usize::from((self.chr_bank0 >> 3) & 0x01)
        } else {
            0
        };
        bank_offset(bank, 8 * 1024, prg_ram_len) + usize::from(addr & 0x1FFF)
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let prg_mode = (self.control >> 2) & 0x03;
        // SUROM: CHR0 bit 4 selects upper/lower 256 KiB outer PRG bank when PRG > 256 KiB.
        let outer_256k = if prg_rom_len > 256 * 1024 {
            usize::from((self.chr_bank0 >> 4) & 0x01) * (256 * 1024)
        } else {
            0
        };
        let window_len = prg_rom_len.clamp(1, 256 * 1024);
        let bank16_count = (window_len / (16 * 1024)).max(1);
        let bank = usize::from(self.prg_bank & 0x0F);

        let local_offset = match prg_mode {
            0 | 1 => {
                // 32 KiB mode: ignore bit 0 of bank number.
                let b32 = (bank & !1) % bank16_count;
                let base = b32 * 16 * 1024;
                (base + (page_4k - 8) * 4096) % window_len
            }
            2 => {
                // Fix first 16 KiB at $8000, switch 16 KiB at $C000.
                let sub = (page_4k & 3) * 4096;
                if page_4k < 12 {
                    sub
                } else {
                    ((bank % bank16_count) * 16 * 1024) + sub
                }
            }
            _ => {
                // Fix last 16 KiB at $C000, switch 16 KiB at $8000.
                let sub = (page_4k & 3) * 4096;
                if page_4k < 12 {
                    ((bank % bank16_count) * 16 * 1024) + sub
                } else {
                    ((bank16_count - 1) * 16 * 1024) + sub
                }
            }
        };

        PrgPageMapping::Rom((outer_256k + local_offset) % prg_rom_len.max(1))
    }

    #[inline]
    pub fn chr_offset(&self, addr: u16, chr_len: usize) -> usize {
        let chr_mode_4k = (self.control & 0x10) != 0;
        if chr_mode_4k {
            if addr < 0x1000 {
                bank_offset(usize::from(self.chr_bank0), 4 * 1024, chr_len)
                    + usize::from(addr & 0x0FFF)
            } else {
                bank_offset(usize::from(self.chr_bank1), 4 * 1024, chr_len)
                    + usize::from(addr & 0x0FFF)
            }
        } else {
            let bank8 = usize::from(self.chr_bank0 >> 1);
            bank_offset(bank8, 8 * 1024, chr_len) + usize::from(addr & 0x1FFF)
        }
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}
