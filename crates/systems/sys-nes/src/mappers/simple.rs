// SPDX-License-Identifier: MIT
//! Simple discrete-logic NES mappers:
//! - Mapper 0: NROM
//! - Mapper 2: UxROM
//! - Mapper 3: CNROM
//! - Mapper 7: AxROM
//! - Mapper 11: Color Dreams
//! - Mapper 34: BNROM / NINA-001
//! - Mapper 66: GxROM
//! - Mapper 71: Camerica / Codemasters

use serde::{Deserialize, Serialize};

use crate::cartridge::{CartridgeHeader, Mirroring};
use crate::mappers::{bank_offset, PrgPageMapping};

/// Mapper 0 (NROM): 16/32 KiB PRG-ROM, 8 KiB CHR-ROM/RAM, optional 8 KiB PRG-RAM.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Nrom {
    mirroring: Mirroring,
}

impl Nrom {
    pub fn new(header: &CartridgeHeader) -> Self {
        Self {
            mirroring: header.mirroring,
        }
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let addr_offset = (page_4k - 8) * 4096;
        let offset = if prg_rom_len <= 16 * 1024 {
            addr_offset & 0x3FFF
        } else {
            addr_offset % prg_rom_len.max(1)
        };
        PrgPageMapping::Rom(offset)
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}

/// Mapper 2 (UxROM): 16 KiB switchable PRG at `$8000`, fixed last 16 KiB at `$C000`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UxRom {
    prg_bank: u8,
    mirroring: Mirroring,
}

impl UxRom {
    pub fn new(header: &CartridgeHeader) -> Self {
        Self {
            prg_bank: 0,
            mirroring: header.mirroring,
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        if addr >= 0x8000 {
            self.prg_bank = val;
            return true;
        }
        false
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let sub = (page_4k & 3) * 4096;
        if page_4k < 12 {
            let base = bank_offset(usize::from(self.prg_bank), 16 * 1024, prg_rom_len);
            PrgPageMapping::Rom(base + sub)
        } else {
            let last_bank = (prg_rom_len / (16 * 1024)).saturating_sub(1);
            let base = bank_offset(last_bank, 16 * 1024, prg_rom_len);
            PrgPageMapping::Rom(base + sub)
        }
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}

/// Mapper 3 (CNROM): Fixed 16/32 KiB PRG, 8 KiB switchable CHR-ROM.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CnRom {
    chr_bank: u8,
    mirroring: Mirroring,
}

impl CnRom {
    pub fn new(header: &CartridgeHeader) -> Self {
        Self {
            chr_bank: 0,
            mirroring: header.mirroring,
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        if addr >= 0x8000 {
            self.chr_bank = val;
        }
        false
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let addr_offset = (page_4k - 8) * 4096;
        let offset = if prg_rom_len <= 16 * 1024 {
            addr_offset & 0x3FFF
        } else {
            addr_offset % prg_rom_len.max(1)
        };
        PrgPageMapping::Rom(offset)
    }

    #[inline]
    pub fn chr_offset(&self, addr: u16, chr_len: usize) -> usize {
        bank_offset(usize::from(self.chr_bank), 8 * 1024, chr_len) + usize::from(addr & 0x1FFF)
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}

/// Mapper 7 (AxROM): 32 KiB PRG bank + single-screen nametable select.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AxRom {
    prg_bank: u8,
    mirroring: Mirroring,
}

impl Default for AxRom {
    fn default() -> Self {
        Self::new()
    }
}

impl AxRom {
    pub fn new() -> Self {
        Self {
            prg_bank: 0,
            mirroring: Mirroring::SingleScreenLower,
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        if addr >= 0x8000 {
            self.prg_bank = val & 0x07;
            self.mirroring = if (val & 0x10) != 0 {
                Mirroring::SingleScreenUpper
            } else {
                Mirroring::SingleScreenLower
            };
            return true;
        }
        false
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let sub = (page_4k - 8) * 4096;
        let base = bank_offset(usize::from(self.prg_bank), 32 * 1024, prg_rom_len);
        PrgPageMapping::Rom(base + sub)
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}

/// Mapper 11 (Color Dreams): Low 2 bits = 32 KiB PRG bank, high 4 bits = 8 KiB CHR bank.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColorDreams {
    prg_bank: u8,
    chr_bank: u8,
    mirroring: Mirroring,
}

impl ColorDreams {
    pub fn new(header: &CartridgeHeader) -> Self {
        Self {
            prg_bank: 0,
            chr_bank: 0,
            mirroring: header.mirroring,
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        if addr >= 0x8000 {
            self.prg_bank = val & 0x03;
            self.chr_bank = (val >> 4) & 0x0F;
            return true;
        }
        false
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let sub = (page_4k - 8) * 4096;
        let base = bank_offset(usize::from(self.prg_bank), 32 * 1024, prg_rom_len);
        PrgPageMapping::Rom(base + sub)
    }

    #[inline]
    pub fn chr_offset(&self, addr: u16, chr_len: usize) -> usize {
        bank_offset(usize::from(self.chr_bank), 8 * 1024, chr_len) + usize::from(addr & 0x1FFF)
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}

/// Mapper 34: BNROM (32 KiB PRG at `$8000..$FFFF`) or NINA-001 (`$7FFD`/`$7FFE`/`$7FFF`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BnRomNina001 {
    is_nina001: bool,
    prg_bank: u8,
    chr_bank0: u8,
    chr_bank1: u8,
    mirroring: Mirroring,
}

impl BnRomNina001 {
    pub fn new(header: &CartridgeHeader) -> Self {
        let is_nina001 = match header.submapper_id {
            1 => true,
            2 => false,
            _ => header.chr_rom_bytes > 8 * 1024,
        };
        Self {
            is_nina001,
            prg_bank: 0,
            chr_bank0: 0,
            chr_bank1: 1,
            mirroring: header.mirroring,
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        if self.is_nina001 {
            match addr {
                0x7FFD => {
                    self.prg_bank = val & 0x01;
                    return true;
                }
                0x7FFE => {
                    self.chr_bank0 = val & 0x0F;
                }
                0x7FFF => {
                    self.chr_bank1 = val & 0x0F;
                }
                _ => {}
            }
            false
        } else if addr >= 0x8000 {
            self.prg_bank = val;
            true
        } else {
            false
        }
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let sub = (page_4k - 8) * 4096;
        let base = bank_offset(usize::from(self.prg_bank), 32 * 1024, prg_rom_len);
        PrgPageMapping::Rom(base + sub)
    }

    #[inline]
    pub fn chr_offset(&self, addr: u16, chr_len: usize) -> usize {
        if self.is_nina001 {
            let bank = if addr < 0x1000 {
                self.chr_bank0
            } else {
                self.chr_bank1
            };
            bank_offset(usize::from(bank), 4 * 1024, chr_len) + usize::from(addr & 0x0FFF)
        } else {
            usize::from(addr & 0x1FFF) % chr_len.max(1)
        }
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}

/// Mapper 66 (GxROM): Bits 4..5 = 32 KiB PRG bank, bits 0..1 = 8 KiB CHR bank.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GxRom {
    prg_bank: u8,
    chr_bank: u8,
    mirroring: Mirroring,
}

impl GxRom {
    pub fn new(header: &CartridgeHeader) -> Self {
        Self {
            prg_bank: 0,
            chr_bank: 0,
            mirroring: header.mirroring,
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        if addr >= 0x8000 {
            self.prg_bank = (val >> 4) & 0x03;
            self.chr_bank = val & 0x03;
            return true;
        }
        false
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let sub = (page_4k - 8) * 4096;
        let base = bank_offset(usize::from(self.prg_bank), 32 * 1024, prg_rom_len);
        PrgPageMapping::Rom(base + sub)
    }

    #[inline]
    pub fn chr_offset(&self, addr: u16, chr_len: usize) -> usize {
        bank_offset(usize::from(self.chr_bank), 8 * 1024, chr_len) + usize::from(addr & 0x1FFF)
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}

/// Mapper 71 (Camerica / Codemasters): UxROM PRG switch at `$C000..$FFFF` + Fire Hawk single-screen
/// mirroring control at `$9000..$9FFF`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Camerica {
    prg_bank: u8,
    mirroring: Mirroring,
    fire_hawk_mirroring: bool,
}

impl Camerica {
    pub fn new(header: &CartridgeHeader) -> Self {
        Self {
            prg_bank: 0,
            mirroring: header.mirroring,
            fire_hawk_mirroring: header.submapper_id == 1,
        }
    }

    pub fn cpu_write(&mut self, addr: u16, val: u8) -> bool {
        match addr {
            0x9000..=0x9FFF => {
                // Submapper 1 (Fire Hawk) and any ROM writing `$9000..$9FFF` toggles 1-screen NT.
                self.fire_hawk_mirroring = true;
                self.mirroring = if (val & 0x10) != 0 {
                    Mirroring::SingleScreenUpper
                } else {
                    Mirroring::SingleScreenLower
                };
                false
            }
            0xC000..=0xFFFF => {
                self.prg_bank = val & 0x0F;
                true
            }
            _ => false,
        }
    }

    pub fn prg_page_mapping(&self, page_4k: usize, prg_rom_len: usize) -> PrgPageMapping {
        let sub = (page_4k & 3) * 4096;
        if page_4k < 12 {
            let base = bank_offset(usize::from(self.prg_bank), 16 * 1024, prg_rom_len);
            PrgPageMapping::Rom(base + sub)
        } else {
            let last_bank = (prg_rom_len / (16 * 1024)).saturating_sub(1);
            let base = bank_offset(last_bank, 16 * 1024, prg_rom_len);
            PrgPageMapping::Rom(base + sub)
        }
    }

    #[inline]
    pub fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}
