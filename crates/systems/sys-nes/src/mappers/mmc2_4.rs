// SPDX-License-Identifier: MIT
//! Mappers 9 (MMC2 / PxROM) and 10 (MMC4 / FxROM) with automatic CHR tile `$FD`/`$FE` latches.

use serde::{Deserialize, Serialize};

use crate::cartridge::{CartridgeHeader, Mirroring};
use crate::mappers::{bank_offset, PrgPageMapping};

/// Unified MMC2 (Mapper 9) and MMC4 (Mapper 10) implementation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mmc24 {
    is_mmc4: bool,
    prg_bank: u8,
    chr_fd_0: u8,
    chr_fe_0: u8,
    chr_fd_1: u8,
    chr_fe_1: u8,
    /// `false` = `$FD`, `true` = `$FE`.
    latch0_fe: bool,
    latch1_fe: bool,
    mirroring: Mirroring,
}

impl Mmc24 {
    pub fn new(header: &CartridgeHeader, is_mmc4: bool) -> Self {
        Self {
            is_mmc4,
            prg_bank: 0,
            chr_fd_0: 0,
            chr_fe_0: 0,
            chr_fd_1: 0,
            chr_fe_1: 0,
            latch0_fe: true,
            latch1_fe: true,
            mirroring: header.mirroring,
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        match addr {
            0xA000..=0xAFFF => {
                self.prg_bank = val & 0x0F;
                true
            }
            0xB000..=0xBFFF => {
                self.chr_fd_0 = val & 0x1F;
                false
            }
            0xC000..=0xCFFF => {
                self.chr_fe_0 = val & 0x1F;
                false
            }
            0xD000..=0xDFFF => {
                self.chr_fd_1 = val & 0x1F;
                false
            }
            0xE000..=0xEFFF => {
                self.chr_fe_1 = val & 0x1F;
                false
            }
            0xF000..=0xFFFF => {
                self.mirroring = if (val & 0x01) != 0 {
                    Mirroring::Horizontal
                } else {
                    Mirroring::Vertical
                };
                false
            }
            _ => false,
        }
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        if self.is_mmc4 {
            // MMC4: 16 KiB switchable at $8000..$BFFF, fixed last 16 KiB at $C000..$FFFF.
            let sub = (page_4k & 3) * 4096;
            if page_4k < 12 {
                let base = bank_offset(usize::from(self.prg_bank), 16 * 1024, prg_rom_len);
                PrgPageMapping::Rom(base + sub)
            } else {
                let last = (prg_rom_len / (16 * 1024)).saturating_sub(1);
                let base = bank_offset(last, 16 * 1024, prg_rom_len);
                PrgPageMapping::Rom(base + sub)
            }
        } else {
            // MMC2: 8 KiB switchable at $8000..$9FFF, last 3 × 8 KiB fixed at $A000..$FFFF.
            let sub = (page_4k & 1) * 4096;
            let bank8_count = (prg_rom_len / (8 * 1024)).max(1);
            let bank = match page_4k {
                8 | 9 => usize::from(self.prg_bank),
                10 | 11 => bank8_count.saturating_sub(3),
                12 | 13 => bank8_count.saturating_sub(2),
                _ => bank8_count.saturating_sub(1),
            };
            let base = bank_offset(bank, 8 * 1024, prg_rom_len);
            PrgPageMapping::Rom(base + sub)
        }
    }

    /// Computes CHR offset using the *current* latch state (side-effect-free for peek/read).
    #[inline]
    pub fn chr_offset_peek(&self, addr: u16, chr_len: usize) -> usize {
        let bank = if addr < 0x1000 {
            if self.latch0_fe {
                self.chr_fe_0
            } else {
                self.chr_fd_0
            }
        } else if self.latch1_fe {
            self.chr_fe_1
        } else {
            self.chr_fd_1
        };
        bank_offset(usize::from(bank), 4 * 1024, chr_len) + usize::from(addr & 0x0FFF)
    }

    /// Updates the `$FD`/`$FE` latches *after* a PPU pattern fetch at `addr`.
    #[inline]
    pub fn notify_chr_read(&mut self, addr: u16) {
        if self.is_mmc4 {
            match addr {
                0x0FD8..=0x0FDF => self.latch0_fe = false,
                0x0FE8..=0x0FEF => self.latch0_fe = true,
                0x1FD8..=0x1FDF => self.latch1_fe = false,
                0x1FE8..=0x1FEF => self.latch1_fe = true,
                _ => {}
            }
        } else {
            match addr {
                0x0FD8 => self.latch0_fe = false,
                0x0FE8 => self.latch0_fe = true,
                0x1FD8..=0x1FDF => self.latch1_fe = false,
                0x1FE8..=0x1FEF => self.latch1_fe = true,
                _ => {}
            }
        }
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}
