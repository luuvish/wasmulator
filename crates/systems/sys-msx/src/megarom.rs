// SPDX-License-Identifier: MIT
//! Clean-room MSX cartridge / MegaROM mapper implementations, auto-detection heuristic, SHA-256
//! ROM fingerprinting, Konami SCC/SCC+ integration, Game Master 2 battery-backed 8 KiB SRAM, and
//! deterministic `serde` SaveState support.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::CoreError;
use wasmulator_runtime_common::sha256;

use crate::scc::{Scc, SccVariant};

/// Game Master 2 battery-backed SRAM size (8 KiB).
pub const GM2_SRAM_SIZE: usize = 8 * 1024;
/// SCC+ Sound Cartridge built-in RAM size (64 KiB = 8 × 8 KiB banks).
pub const SCC_PLUS_RAM_SIZE: usize = 64 * 1024;

/// Supported MSX cartridge / MegaROM mapper types.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MapperKind {
    /// Standard unbanked 8K / 16K / 32K / 48K / 64K ROM.
    #[default]
    Plain,
    /// Konami without SCC (Konami4): 4 × 8 KiB banks (`$6000`, `$8000`, `$A000`).
    Konami,
    /// Konami with SCC (Konami5): 4 × 8 KiB banks (`$5000`, `$7000`, `$9000`, `$B000`) + SCC.
    KonamiScc,
    /// Konami SCC+ / Sound Cartridge: 4 × 8 KiB banks + `$BFFE`/`$BFFF` mode + RAM/ROM + SCC+.
    KonamiSccPlus,
    /// ASCII 8 KiB MegaROM: 4 × 8 KiB banks (`$6000`, `$6800`, `$7000`, `$7800`).
    Ascii8,
    /// ASCII 16 KiB MegaROM: 2 × 16 KiB banks (`$6000`, `$7000`).
    Ascii16,
    /// Irem R-Type: 2 × 16 KiB banks (bank 0 fixed to page 15, bank 1 via `$7000..=$7FFF`).
    RType,
    /// dB-SOFT Cross Blaim: 64 KiB ROM switched via `$4045` (`$4000..=$7FFF` fixed to bank 0).
    CrossBlaim,
    /// Flat 64 KiB linear ROM spanning `$0000..=$FFFF` with no bank switching.
    Linear,
    /// Irem Super Lode Runner: 16 KiB bank at `$8000..=$BFFF` switched by bus write to `$0000`.
    SuperLodeRunner,
    /// Konami Game Master 2: 4 × 8 KiB banks + 8 KiB battery-backed SRAM (`$6000`/`$8000`/`$A000`).
    GameMaster2,
    /// MSX-DOS2 64 KiB ROM: 4 × 16 KiB banks at `$4000..=$7FFF` switched via `$6000..=$6FFF`.
    MsxDos2,
    /// Panasonic FM-PAC 64 KiB cartridge: 4 × 16 KiB banks (`$7FF7`), OPLL enable (`$7FF6`),
    /// OPLL MMIO (`$7FF4`/`$7FF5`), and 8 KiB battery-backed SRAM (`$5FFE`/`$5FFF` = `0x4D`/`0x69`).
    FmPac,
}

impl MapperKind {
    /// Parses a case-insensitive mapper slug for CLI / UI override.
    pub fn from_slug(slug: &str) -> Option<Self> {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("plain") {
            Some(Self::Plain)
        } else if s.eq_ignore_ascii_case("konami") || s.eq_ignore_ascii_case("konami4") {
            Some(Self::Konami)
        } else if s.eq_ignore_ascii_case("konamiscc")
            || s.eq_ignore_ascii_case("konami-scc")
            || s.eq_ignore_ascii_case("konami5")
            || s.eq_ignore_ascii_case("scc")
        {
            Some(Self::KonamiScc)
        } else if s.eq_ignore_ascii_case("konamisccplus")
            || s.eq_ignore_ascii_case("konami-scc+")
            || s.eq_ignore_ascii_case("scc+")
            || s.eq_ignore_ascii_case("sccplus")
        {
            Some(Self::KonamiSccPlus)
        } else if s.eq_ignore_ascii_case("ascii8") {
            Some(Self::Ascii8)
        } else if s.eq_ignore_ascii_case("ascii16") {
            Some(Self::Ascii16)
        } else if s.eq_ignore_ascii_case("rtype") || s.eq_ignore_ascii_case("r-type") {
            Some(Self::RType)
        } else if s.eq_ignore_ascii_case("crossblaim") || s.eq_ignore_ascii_case("cross-blaim") {
            Some(Self::CrossBlaim)
        } else if s.eq_ignore_ascii_case("linear") {
            Some(Self::Linear)
        } else if s.eq_ignore_ascii_case("superloderunner")
            || s.eq_ignore_ascii_case("super-lode-runner")
        {
            Some(Self::SuperLodeRunner)
        } else if s.eq_ignore_ascii_case("gamemaster2")
            || s.eq_ignore_ascii_case("game-master-2")
            || s.eq_ignore_ascii_case("gm2")
        {
            Some(Self::GameMaster2)
        } else if s.eq_ignore_ascii_case("msxdos2") || s.eq_ignore_ascii_case("msx-dos2") {
            Some(Self::MsxDos2)
        } else if s.eq_ignore_ascii_case("fmpac") || s.eq_ignore_ascii_case("fm-pac") {
            Some(Self::FmPac)
        } else {
            None
        }
    }
}

/// Guest-only SaveState snapshot for [`Cartridge`] (excludes static ROM image bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeSaveState {
    pub mapper: MapperKind,
    pub banks: [u8; 4],
    pub scc_enabled: bool,
    pub scc: Option<Scc>,
    pub sram: Vec<u8>,
    pub scc_plus_ram: Vec<u8>,
}

/// Mounted MSX cartridge (Plain, MegaROM, SCC/SCC+, Game Master 2, etc.).
#[derive(Clone, Debug)]
pub struct Cartridge {
    rom: Vec<u8>,
    fingerprint: [u8; 32],
    mapper: MapperKind,
    plain_base: u16,
    banks: [u8; 4],
    scc_enabled: bool,
    scc: Option<Scc>,
    /// Battery-backed 8 KiB SRAM for Game Master 2.
    sram: Vec<u8>,
    sram_dirty: bool,
    /// Built-in writable RAM for SCC+ Sound Cartridge.
    scc_plus_ram: Vec<u8>,
}

impl Cartridge {
    /// Creates a cartridge from raw ROM bytes using automatic MegaROM mapper detection.
    pub fn from_bytes_auto(rom: Vec<u8>) -> Result<Self, CoreError> {
        if rom.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "MSX cartridge ROM is empty",
            )));
        }
        let mapper = detect_mapper(&rom);
        Self::from_bytes_with_mapper(rom, mapper)
    }

    /// Creates a cartridge from raw ROM bytes with an explicitly selected [`MapperKind`].
    pub fn from_bytes_with_mapper(rom: Vec<u8>, mapper: MapperKind) -> Result<Self, CoreError> {
        if rom.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "MSX cartridge ROM is empty",
            )));
        }
        let fingerprint = sha256(&rom);
        let plain_base = compute_plain_base(&rom);
        let scc = match mapper {
            MapperKind::KonamiScc => Some(Scc::new(SccVariant::Scc)),
            MapperKind::KonamiSccPlus => Some(Scc::new(SccVariant::SccPlus)),
            _ => None,
        };
        let sram = if matches!(mapper, MapperKind::GameMaster2 | MapperKind::FmPac) {
            vec![0u8; GM2_SRAM_SIZE]
        } else {
            Vec::new()
        };
        let scc_plus_ram = if mapper == MapperKind::KonamiSccPlus {
            vec![0u8; SCC_PLUS_RAM_SIZE]
        } else {
            Vec::new()
        };
        let mut cart = Self {
            rom,
            fingerprint,
            mapper,
            plain_base,
            banks: [0; 4],
            scc_enabled: false,
            scc,
            sram,
            sram_dirty: false,
            scc_plus_ram,
        };
        cart.reset();
        Ok(cart)
    }

    /// Resets volatile bank registers and embedded SCC state (preserves battery-backed GM2 SRAM).
    pub fn reset(&mut self) {
        self.banks = match self.mapper {
            MapperKind::Konami
            | MapperKind::KonamiScc
            | MapperKind::KonamiSccPlus
            | MapperKind::GameMaster2 => [0, 1, 2, 3],
            MapperKind::Ascii8 | MapperKind::Ascii16 | MapperKind::MsxDos2 | MapperKind::FmPac => {
                [0, 0, 0, 0]
            }
            MapperKind::RType => [0x0F, 0, 0, 0],
            MapperKind::CrossBlaim => [0, 1, 0, 0],
            MapperKind::Plain | MapperKind::Linear | MapperKind::SuperLodeRunner => [0, 0, 0, 0],
        };
        self.scc_enabled = false;
        if let Some(scc) = self.scc.as_mut() {
            scc.reset();
        }
        if !self.scc_plus_ram.is_empty() {
            self.scc_plus_ram.fill(0);
        }
    }

    #[inline]
    pub const fn mapper(&self) -> MapperKind {
        self.mapper
    }

    #[inline]
    pub const fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    #[inline]
    pub fn rom_len(&self) -> usize {
        self.rom.len()
    }

    #[inline]
    pub fn banks(&self) -> [u8; 4] {
        self.banks
    }

    #[inline]
    pub fn scc(&self) -> Option<&Scc> {
        self.scc.as_ref()
    }

    #[inline]
    pub fn scc_mut(&mut self) -> Option<&mut Scc> {
        self.scc.as_mut()
    }

    /// Returns whether this cartridge carries battery-backed SRAM (Game Master 2 or FM-PAC).
    #[inline]
    pub fn has_battery_sram(&self) -> bool {
        !self.sram.is_empty()
    }

    /// Returns `true` if this is a Panasonic FM-PAC cartridge whose OPLL I/O ports (`$7C`/`$7D`)
    /// are enabled via `$7FF6` bit 0.
    #[inline]
    pub const fn fmpac_opll_io_enabled(&self) -> bool {
        matches!(self.mapper, MapperKind::FmPac) && (self.banks[1] & 0x01) != 0
    }

    #[inline]
    const fn is_fmpac_sram_active(&self) -> bool {
        self.banks[2] == 0x4D && self.banks[3] == 0x69
    }

    /// Read-only view of Game Master 2 battery-backed 8 KiB SRAM.
    #[inline]
    pub fn sram(&self) -> Option<&[u8]> {
        if self.sram.is_empty() {
            None
        } else {
            Some(&self.sram)
        }
    }

    /// Loads external battery-backed SRAM contents into this cartridge (if supported).
    pub fn load_sram(&mut self, data: &[u8]) {
        if !self.sram.is_empty() {
            let n = data.len().min(self.sram.len());
            self.sram[..n].copy_from_slice(&data[..n]);
            self.sram_dirty = false;
        }
    }

    #[inline]
    pub const fn is_sram_dirty(&self) -> bool {
        self.sram_dirty
    }

    #[inline]
    pub fn clear_sram_dirty(&mut self) {
        self.sram_dirty = false;
    }

    /// Advances embedded SCC / SCC+ audio state by `z80_cycles` and returns its normalized sample.
    #[inline]
    pub fn tick_audio(&mut self, z80_cycles: u32) -> f32 {
        if let Some(scc) = self.scc.as_mut() {
            scc.tick(z80_cycles);
            scc.sample_f32()
        } else {
            0.0
        }
    }

    /// Helper for Super Lode Runner bus-snooped writes to `$0000` (which occur even when page 0
    /// maps BIOS/RAM in another slot).
    #[inline]
    pub fn snoop_page0_write(&mut self, addr: u16, value: u8) {
        if self.mapper == MapperKind::SuperLodeRunner && addr == 0x0000 {
            self.banks[0] = value;
        }
    }

    #[inline]
    fn read_rom_8k(&self, bank: u8, offset: u16) -> u8 {
        let num_banks = (self.rom.len() / 8192).max(1);
        let b = (bank as usize) % num_banks;
        let idx = b * 8192 + (offset as usize & 0x1FFF);
        self.rom.get(idx).copied().unwrap_or(0xFF)
    }

    #[inline]
    fn read_rom_16k(&self, bank: u8, offset: u16) -> u8 {
        let num_banks = (self.rom.len() / 16384).max(1);
        let b = (bank as usize) % num_banks;
        let idx = b * 16384 + (offset as usize & 0x3FFF);
        self.rom.get(idx).copied().unwrap_or(0xFF)
    }

    /// Reads one byte from this cartridge at Z80 address `addr` (`0x0000..=0xFFFF`).
    pub fn read(&self, addr: u16) -> u8 {
        match self.mapper {
            MapperKind::Plain => self.read_plain(addr),
            MapperKind::Linear => self
                .rom
                .get((addr as usize) % self.rom.len())
                .copied()
                .unwrap_or(0xFF),
            MapperKind::Konami => {
                if (0x4000..0xC000).contains(&addr) {
                    let region = ((addr - 0x4000) >> 13) as usize;
                    let bank = if region == 0 { 0 } else { self.banks[region] };
                    self.read_rom_8k(bank, addr)
                } else {
                    0xFF
                }
            }
            MapperKind::KonamiScc => {
                if self.scc_enabled && (0x9800..=0x9FFF).contains(&addr) {
                    return self
                        .scc
                        .as_ref()
                        .map_or(0xFF, |s| s.read_scc(addr - 0x9800));
                }
                if (0x4000..0xC000).contains(&addr) {
                    let region = ((addr - 0x4000) >> 13) as usize;
                    self.read_rom_8k(self.banks[region], addr)
                } else {
                    0xFF
                }
            }
            MapperKind::KonamiSccPlus => self.read_scc_plus(addr),
            MapperKind::Ascii8 => {
                if (0x4000..0xC000).contains(&addr) {
                    let region = ((addr - 0x4000) >> 13) as usize;
                    self.read_rom_8k(self.banks[region], addr)
                } else {
                    0xFF
                }
            }
            MapperKind::Ascii16 => match addr {
                0x4000..=0x7FFF => self.read_rom_16k(self.banks[0], addr),
                0x8000..=0xBFFF => self.read_rom_16k(self.banks[1], addr),
                _ => 0xFF,
            },
            MapperKind::RType => match addr {
                0x4000..=0x7FFF => self.read_rom_16k(0x0F, addr),
                0x8000..=0xBFFF => self.read_rom_16k(self.banks[1], addr),
                _ => 0xFF,
            },
            MapperKind::CrossBlaim => match addr {
                0x4000..=0x7FFF => self.read_rom_16k(0, addr),
                0x8000..=0xBFFF => self.read_rom_16k(self.banks[1], addr),
                0x0000..=0x3FFF | 0xC000..=0xFFFF => {
                    if self.banks[1] >= 2 {
                        self.read_rom_16k(self.banks[1], addr)
                    } else {
                        0xFF
                    }
                }
            },
            MapperKind::SuperLodeRunner => {
                if (0x8000..=0xBFFF).contains(&addr) {
                    self.read_rom_16k(self.banks[0], addr)
                } else {
                    0xFF
                }
            }
            MapperKind::GameMaster2 => {
                if !(0x4000..0xC000).contains(&addr) {
                    return 0xFF;
                }
                let region = ((addr - 0x4000) >> 13) as usize;
                if region == 0 {
                    return self.read_rom_8k(0, addr);
                }
                let reg = self.banks[region];
                if (reg & 0x10) != 0 {
                    // 8 KiB SRAM split into two 4 KiB halves selected by bit 5, mirrored in 8 KiB.
                    let half = ((reg >> 5) & 1) as usize;
                    let idx = half * 4096 + (addr as usize & 0x0FFF);
                    self.sram.get(idx).copied().unwrap_or(0xFF)
                } else {
                    self.read_rom_8k(reg & 0x0F, addr)
                }
            }
            MapperKind::MsxDos2 => {
                if (0x4000..=0x7FFF).contains(&addr) {
                    self.read_rom_16k(self.banks[0] & 0x03, addr)
                } else {
                    0xFF
                }
            }
            MapperKind::FmPac => {
                if !(0x4000..=0x7FFF).contains(&addr) {
                    return 0xFF;
                }
                match addr {
                    0x7FF6 => self.banks[1] & 0x11,
                    0x7FF7 => self.banks[0] & 0x03,
                    _ if self.is_fmpac_sram_active() => match addr {
                        0x4000..=0x5FFD => self
                            .sram
                            .get((addr - 0x4000) as usize)
                            .copied()
                            .unwrap_or(0xFF),
                        0x5FFE => 0x4D,
                        0x5FFF => 0x69,
                        _ => 0xFF,
                    },
                    _ => self.read_rom_16k(self.banks[0] & 0x03, addr),
                }
            }
        }
    }

    /// Writes one byte to this cartridge at Z80 address `addr` (bank switching, SCC, SRAM, etc.).
    pub fn write(&mut self, addr: u16, value: u8) {
        match self.mapper {
            MapperKind::Plain | MapperKind::Linear => {}
            MapperKind::Konami => match addr {
                0x6000..=0x7FFF => self.banks[1] = value,
                0x8000..=0x9FFF => self.banks[2] = value,
                0xA000..=0xBFFF => self.banks[3] = value,
                _ => {}
            },
            MapperKind::KonamiScc => {
                if self.scc_enabled && (0x9800..=0x9FFF).contains(&addr) {
                    if let Some(scc) = self.scc.as_mut() {
                        scc.write_scc(addr - 0x9800, value);
                    }
                    return;
                }
                match addr {
                    0x5000..=0x57FF => self.banks[0] = value,
                    0x7000..=0x77FF => self.banks[1] = value,
                    0x9000..=0x97FF => {
                        self.banks[2] = value;
                        self.scc_enabled = (value & 0x3F) == 0x3F;
                    }
                    0xB000..=0xB7FF => self.banks[3] = value,
                    _ => {}
                }
            }
            MapperKind::KonamiSccPlus => self.write_scc_plus(addr, value),
            MapperKind::Ascii8 => match addr {
                0x6000..=0x67FF => self.banks[0] = value,
                0x6800..=0x6FFF => self.banks[1] = value,
                0x7000..=0x77FF => self.banks[2] = value,
                0x7800..=0x7FFF => self.banks[3] = value,
                _ => {}
            },
            MapperKind::Ascii16 => match addr {
                0x6000..=0x67FF => self.banks[0] = value,
                0x7000..=0x77FF => self.banks[1] = value,
                _ => {}
            },
            MapperKind::RType => {
                if (0x7000..=0x7FFF).contains(&addr) {
                    self.banks[1] = if (value & 0x10) != 0 {
                        0x10 | (value & 0x07)
                    } else {
                        value & 0x0F
                    };
                }
            }
            MapperKind::CrossBlaim => {
                if (0x4000..=0x7FFF).contains(&addr) {
                    let b = value & 0x03;
                    self.banks[1] = if b == 0 { 1 } else { b };
                }
            }
            MapperKind::SuperLodeRunner => {
                if addr == 0x0000 {
                    self.banks[0] = value;
                }
            }
            MapperKind::GameMaster2 => match addr {
                0x6000..=0x6FFF => self.banks[1] = value,
                0x8000..=0x8FFF => self.banks[2] = value,
                0xA000..=0xAFFF => self.banks[3] = value,
                // SRAM writes occur through $B000..=$BFFF when bank 3 has SRAM selected.
                0xB000..=0xBFFF if (self.banks[3] & 0x10) != 0 => {
                    let half = ((self.banks[3] >> 5) & 1) as usize;
                    let idx = half * 4096 + (addr as usize & 0x0FFF);
                    if let Some(cell) = self.sram.get_mut(idx) {
                        *cell = value;
                        self.sram_dirty = true;
                    }
                }
                _ => {}
            },
            MapperKind::MsxDos2 => {
                if (0x6000..=0x6FFF).contains(&addr) {
                    self.banks[0] = value & 0x03;
                }
            }
            MapperKind::FmPac => match addr {
                0x5FFE => {
                    self.banks[2] = value;
                    if self.is_fmpac_sram_active() && self.sram.len() >= 0x2000 {
                        self.sram[0x1FFE] = 0x4D;
                        self.sram[0x1FFF] = 0x69;
                    }
                }
                0x5FFF => {
                    self.banks[3] = value;
                    if self.is_fmpac_sram_active() && self.sram.len() >= 0x2000 {
                        self.sram[0x1FFE] = 0x4D;
                        self.sram[0x1FFF] = 0x69;
                    }
                }
                0x4000..=0x5FFD if self.is_fmpac_sram_active() => {
                    if let Some(cell) = self.sram.get_mut((addr - 0x4000) as usize) {
                        *cell = value;
                        self.sram_dirty = true;
                    }
                }
                0x7FF6 => self.banks[1] = value & 0x11,
                0x7FF7 => self.banks[0] = value & 0x03,
                _ => {}
            },
        }
    }

    fn read_plain(&self, addr: u16) -> u8 {
        let len = self.rom.len();
        if len >= 65536 {
            return self.rom[addr as usize];
        }
        let base = self.plain_base as usize;
        let a = addr as usize;
        if len <= 8192 {
            // 8 KiB ROM mirrored across its 16 KiB page.
            if a >= base && a < base + 16384 {
                return self.rom[(a - base) % len];
            }
            return 0xFF;
        }
        if a >= base && a < base + len {
            self.rom[a - base]
        } else {
            0xFF
        }
    }

    fn read_scc_plus(&self, addr: u16) -> u8 {
        if !(0x4000..0xC000).contains(&addr) {
            return 0xFF;
        }
        let Some(scc) = self.scc.as_ref() else {
            return 0xFF;
        };
        let region = ((addr - 0x4000) >> 13) as usize;
        let plus_mode = scc.is_scc_plus_mode();

        // SCC compatibility window at $9800..=$9FFF
        if !plus_mode
            && !scc.is_ram_bank(2)
            && (self.banks[2] & 0x3F) == 0x3F
            && (0x9800..=0x9FFF).contains(&addr)
        {
            return scc.read_scc(addr - 0x9800);
        }
        // SCC+ native window at $B800..=$BFFF
        if plus_mode
            && !scc.is_ram_bank(3)
            && (self.banks[3] & 0x80) != 0
            && (0xB800..=0xBFFF).contains(&addr)
        {
            return scc.read_scc_plus(addr - 0xB800);
        }

        if scc.is_ram_bank(region) {
            let num_ram_banks = (self.scc_plus_ram.len() / 8192).max(1);
            let b = (self.banks[region] as usize) % num_ram_banks;
            let idx = b * 8192 + (addr as usize & 0x1FFF);
            self.scc_plus_ram.get(idx).copied().unwrap_or(0xFF)
        } else {
            self.read_rom_8k(self.banks[region], addr)
        }
    }

    fn write_scc_plus(&mut self, addr: u16, value: u8) {
        if addr == 0xBFFE || addr == 0xBFFF {
            if let Some(scc) = self.scc.as_mut() {
                scc.write_mode(value);
            }
            return;
        }
        if !(0x4000..0xC000).contains(&addr) {
            return;
        }
        let region = ((addr - 0x4000) >> 13) as usize;
        let (plus_mode, is_ram, ram_bank2, ram_bank3) = match self.scc.as_ref() {
            Some(s) => (
                s.is_scc_plus_mode(),
                s.is_ram_bank(region),
                s.is_ram_bank(2),
                s.is_ram_bank(3),
            ),
            None => return,
        };

        if !plus_mode
            && !ram_bank2
            && (self.banks[2] & 0x3F) == 0x3F
            && (0x9800..=0x9FFF).contains(&addr)
        {
            if let Some(scc) = self.scc.as_mut() {
                scc.write_scc(addr - 0x9800, value);
            }
            return;
        }
        if plus_mode
            && !ram_bank3
            && (self.banks[3] & 0x80) != 0
            && (0xB800..=0xBFFD).contains(&addr)
        {
            if let Some(scc) = self.scc.as_mut() {
                scc.write_scc_plus(addr - 0xB800, value);
            }
            return;
        }

        if is_ram {
            let num_ram_banks = (self.scc_plus_ram.len() / 8192).max(1);
            let b = (self.banks[region] as usize) % num_ram_banks;
            let idx = b * 8192 + (addr as usize & 0x1FFF);
            if let Some(cell) = self.scc_plus_ram.get_mut(idx) {
                *cell = value;
            }
            return;
        }

        match addr {
            0x5000..=0x57FF => self.banks[0] = value,
            0x7000..=0x77FF => self.banks[1] = value,
            0x9000..=0x97FF => self.banks[2] = value,
            0xB000..=0xB7FF => self.banks[3] = value,
            _ => {}
        }
    }

    /// Captures deterministic SaveState (guest mapper/SCC/SRAM state without ROM duplication).
    pub fn save_state(&self) -> CartridgeSaveState {
        CartridgeSaveState {
            mapper: self.mapper,
            banks: self.banks,
            scc_enabled: self.scc_enabled,
            scc: self.scc.clone(),
            sram: self.sram.clone(),
            scc_plus_ram: self.scc_plus_ram.clone(),
        }
    }

    /// Restores SaveState into this mounted cartridge.
    pub fn load_state(&mut self, state: CartridgeSaveState) -> Result<(), CoreError> {
        if state.mapper != self.mapper {
            return Err(CoreError::InvalidState(format!(
                "cartridge mapper mismatch in SaveState: mounted {:?}, state {:?}",
                self.mapper, state.mapper
            )));
        }
        self.banks = state.banks;
        self.scc_enabled = state.scc_enabled;
        self.scc = state.scc;
        if !self.sram.is_empty() && state.sram.len() == self.sram.len() {
            self.sram.copy_from_slice(&state.sram);
        }
        if !self.scc_plus_ram.is_empty() && state.scc_plus_ram.len() == self.scc_plus_ram.len() {
            self.scc_plus_ram.copy_from_slice(&state.scc_plus_ram);
        }
        Ok(())
    }
}

/// Computes the Z80 load base address (`$0000`, `$4000`, or `$8000`) for a Plain MSX ROM.
fn compute_plain_base(rom: &[u8]) -> u16 {
    let len = rom.len();
    if len >= 65536 {
        return 0x0000;
    }
    if len > 32768 {
        // 48 KiB ROM: check if MSX cartridge header "AB" sits at offset 0x4000 -> base $0000.
        if rom.get(0x4000..0x4002) == Some(b"AB") && rom.get(0..2) != Some(b"AB") {
            return 0x0000;
        }
        return 0x4000;
    }
    if len <= 16384 && rom.len() >= 4 && &rom[0..2] == b"AB" {
        let init = u16::from_le_bytes([rom[2], rom[3]]);
        if (0x8000..0xC000).contains(&init) {
            return 0x8000;
        }
        if init > 0 && init < 0x4000 {
            return 0x0000;
        }
    }
    if len == 32768 && rom.get(0..2) != Some(b"AB") && rom.get(0x4000..0x4002) == Some(b"AB") {
        return 0x0000;
    }
    0x4000
}

/// Returns `true` if `rom` carries an MSX-AUDIO (Y8950) cartridge BIOS header or signature.
pub fn is_msx_audio_bios_rom(rom: &[u8]) -> bool {
    rom.get(0x80..0x85) == Some(b"AUDIO")
        || rom.get(0x4080..0x4085) == Some(b"AUDIO")
        || rom.windows(9).any(|w| w == b"MSX-AUDIO")
        || rom.windows(5).any(|w| w == b"Y8950")
}

/// Clean-room MSX MegaROM auto-detection heuristic inspecting ROM size, known hardware headers
/// (FM-PAC, Game Master 2), and full-ROM Z80 `LD (nn), A` (`0x32 lo hi`) bank-switch instruction
/// frequency.
pub fn detect_mapper(rom: &[u8]) -> MapperKind {
    let len = rom.len();
    if len <= 32 * 1024 {
        return MapperKind::Plain;
    }

    // Panasonic FM-PAC 64 KiB cartridge ("PAC2OPLL" / "APRLOPLL" header at +0x18).
    if len == 64 * 1024
        && (matches!(rom.get(0x18..0x20), Some(b"PAC2OPLL" | b"APRLOPLL"))
            || rom[..256].windows(8).any(|w| w == b"PAC2OPLL"))
    {
        return MapperKind::FmPac;
    }

    // Scan Z80 `LD (nn), A` (0x32, lo, hi) bank-switch writes across the ENTIRE ROM so MegaROMs
    // whose early pages use register-indirect switching (e.g. Hydlide 3) are detected accurately.
    let scan_end = len;
    let mut hits_0000 = 0u32;
    let mut hits_4045 = 0u32;
    let mut hits_5000 = 0u32;
    let mut hits_6000 = 0u32;
    let mut hits_6800 = 0u32;
    let mut hits_7000 = 0u32;
    let mut hits_7800 = 0u32;
    let mut hits_8000 = 0u32;
    let mut hits_9000 = 0u32;
    let mut hits_a000 = 0u32;
    let mut hits_b000 = 0u32;
    let mut hits_bffe = 0u32;

    if scan_end >= 3 {
        let mut i = 0usize;
        while i + 2 < scan_end {
            if rom[i] == 0x32 {
                let addr = u16::from_le_bytes([rom[i + 1], rom[i + 2]]);
                match addr {
                    0x0000 => hits_0000 += 1,
                    0x4045 => hits_4045 += 1,
                    0x5000 => hits_5000 += 1,
                    0x6000 => hits_6000 += 1,
                    0x6800 => hits_6800 += 1,
                    0x7000 => hits_7000 += 1,
                    0x7800 => hits_7800 += 1,
                    0x8000 => hits_8000 += 1,
                    0x9000 => hits_9000 += 1,
                    0xA000 => hits_a000 += 1,
                    0xB000 => hits_b000 += 1,
                    0xBFFE | 0xBFFF => hits_bffe += 1,
                    _ => {}
                }
            }
            i += 1;
        }
    }

    let total_bank_hits = hits_5000
        + hits_6000
        + hits_6800
        + hits_7000
        + hits_7800
        + hits_8000
        + hits_9000
        + hits_a000
        + hits_b000;

    // 48 KiB or 64 KiB ROM checks (never classify <= 64 KiB ROMs as SuperLodeRunner!)
    if len <= 64 * 1024 {
        if hits_4045 > 0 && total_bank_hits == 0 {
            return MapperKind::CrossBlaim;
        }
        if len == 64 * 1024 && hits_6000 > 0 && (hits_7000 + hits_8000 + hits_9000 + hits_a000) == 0
        {
            return MapperKind::MsxDos2;
        }
        if total_bank_hits == 0 {
            if len == 64 * 1024
                && rom.get(0..2) != Some(b"AB")
                && rom.get(0x4000..0x4002) != Some(b"AB")
            {
                return MapperKind::Linear;
            }
            return MapperKind::Plain;
        }
    }

    // Super Lode Runner: 128 KiB ROM with "AB" header targeting Page 2 ($8000..=$BFFF) and
    // dominant `LD ($0000), A` bus-snooped bank writes.
    if len == 128 * 1024 && rom.get(0..2) == Some(b"AB") && rom.len() >= 10 {
        let has_page2_vec = [2usize, 4, 6, 8].into_iter().any(|off| {
            let v = u16::from_le_bytes([rom[off], rom[off + 1]]);
            (0x8000..=0xBFFF).contains(&v)
        });
        if has_page2_vec && hits_0000 >= 4 && hits_0000 > total_bank_hits * 2 {
            return MapperKind::SuperLodeRunner;
        }
    }

    // R-Type signature: 384 KiB ROM with dominant $7000 switching
    if len == 384 * 1024 && hits_9000 == 0 && hits_8000 == 0 && hits_7000 > (hits_6800 + hits_7800)
    {
        return MapperKind::RType;
    }

    // Game Master 2: 128 KiB Konami mapper + 8 KiB battery-backed SRAM
    if len == 128 * 1024
        && (rom.windows(5).any(|w| w == b"RC755")
            || rom.windows(21).any(|w| w == b"--SRAM\0DISK\0UTILITY--")
            || rom.windows(21).any(|w| w == b"--SRAM DISK UTILITY--")
            || (rom.windows(11).any(|w| w == b"GAME MASTER")
                && rom.windows(4).any(|w| w == b"SRAM"))
            || (hits_6000 > 0 && hits_8000 > 0 && hits_a000 > 0 && hits_b000 > 0 && hits_9000 == 0))
    {
        return MapperKind::GameMaster2;
    }

    // Konami SCC+ when $BFFE/$BFFF mode register is written alongside SCC bank switches
    if hits_bffe > 0 && (hits_9000 > 0 || hits_b000 > 0) {
        return MapperKind::KonamiSccPlus;
    }

    // Score standard MegaROM mappers (resilient to incidental byte hits across large 256K-1M ROMs).
    let score_konami_scc = if hits_9000 > 0 {
        hits_5000 * 2 + hits_7000 + hits_9000 * 3 + hits_b000 * 2
    } else {
        0
    };
    let score_konami = if hits_8000 > 0
        && hits_a000 > 0
        && (hits_8000 + hits_a000) > (hits_6800 + hits_7800) * 2
    {
        hits_6000 + hits_8000 * 3 + hits_a000 * 3
    } else {
        0
    };
    let score_ascii8 = hits_6000 + hits_6800 * 3 + hits_7000 + hits_7800 * 3;
    let ascii16_base = hits_6000 + hits_7000;
    let score_ascii16 =
        if hits_6800 == 0 && hits_7800 == 0 && ascii16_base > (hits_8000 + hits_9000) * 2 {
            ascii16_base * 2
        } else {
            0
        };

    let mut best = MapperKind::Ascii8;
    let mut best_score = score_ascii8;
    if score_ascii16 > best_score {
        best = MapperKind::Ascii16;
        best_score = score_ascii16;
    }
    if score_konami > best_score {
        best = MapperKind::Konami;
        best_score = score_konami;
    }
    if score_konami_scc > best_score {
        best = MapperKind::KonamiScc;
        best_score = score_konami_scc;
    }
    if best_score == 0 {
        // Fallback when a >64 KiB ROM has no obvious LD (nn), A instructions (e.g. LD (HL), A).
        if len == 384 * 1024 {
            MapperKind::RType
        } else {
            MapperKind::Ascii8
        }
    } else {
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scc::scc_mode_bits;

    fn make_banked_rom(num_banks: usize, bank_size: usize) -> Vec<u8> {
        let mut rom = vec![0u8; num_banks * bank_size];
        for b in 0..num_banks {
            rom[b * bank_size] = b as u8;
            rom[b * bank_size + 1] = (b as u8) ^ 0xA5;
        }
        rom
    }

    #[test]
    fn plain_8k_16k_32k_48k_64k_and_linear() {
        // 16 KiB with "AB" header and init at $4010
        let mut r16 = vec![0x11u8; 16384];
        r16[0] = b'A';
        r16[1] = b'B';
        r16[2] = 0x10;
        r16[3] = 0x40;
        let c16 = Cartridge::from_bytes_auto(r16).unwrap();
        assert_eq!(c16.mapper(), MapperKind::Plain);
        assert_eq!(c16.read(0x4000), b'A');
        assert_eq!(c16.read(0x8000), 0xFF);

        // 16 KiB with init at $8010
        let mut r16_hi = vec![0x22u8; 16384];
        r16_hi[0] = b'A';
        r16_hi[1] = b'B';
        r16_hi[2] = 0x10;
        r16_hi[3] = 0x80;
        let c16_hi = Cartridge::from_bytes_auto(r16_hi).unwrap();
        assert_eq!(c16_hi.read(0x8000), b'A');
        assert_eq!(c16_hi.read(0x4000), 0xFF);

        // 64 KiB Linear
        let mut r64 = vec![0x33u8; 65536];
        r64[0x0005] = 0xAA;
        r64[0xF123] = 0xBB;
        let c64 = Cartridge::from_bytes_with_mapper(r64, MapperKind::Linear).unwrap();
        assert_eq!(c64.read(0x0005), 0xAA);
        assert_eq!(c64.read(0xF123), 0xBB);
    }

    #[test]
    fn konami_scc_scc_plus_ascii8_ascii16_switching() {
        // Konami4
        let rom = make_banked_rom(16, 8192);
        let mut k4 = Cartridge::from_bytes_with_mapper(rom.clone(), MapperKind::Konami).unwrap();
        k4.write(0x6000, 5);
        k4.write(0x8000, 9);
        k4.write(0xA000, 14);
        assert_eq!(k4.read(0x4000), 0); // bank 0 fixed
        assert_eq!(k4.read(0x6000), 5);
        assert_eq!(k4.read(0x8000), 9);
        assert_eq!(k4.read(0xA000), 14);

        // Konami SCC (bank 2 = 0x3F enables SCC at $9800..=$9FFF)
        let mut k5 = Cartridge::from_bytes_with_mapper(rom.clone(), MapperKind::KonamiScc).unwrap();
        k5.write(0x5000, 3);
        k5.write(0x9000, 0x3F);
        k5.write(0x9800, 0x7F);
        assert_eq!(k5.read(0x4000), 3);
        assert_eq!(k5.read(0x9800), 0x7F);

        // Konami SCC+ (mode $BFFE bit 5 = SCC+ mode, bit 0 = RAM bank 0)
        let mut kp =
            Cartridge::from_bytes_with_mapper(rom.clone(), MapperKind::KonamiSccPlus).unwrap();
        kp.write(
            0xBFFE,
            scc_mode_bits::SCC_PLUS_MODE | scc_mode_bits::RAM_BANK0,
        );
        kp.write(0xB000, 0x80); // enable SCC+ at $B800..=$BFFD
        kp.write(0xB880, 0x42); // ch 4 independent wave
        assert_eq!(kp.read(0xB880), 0x42);
        kp.write(0x4010, 0x99); // write to RAM bank 0
        assert_eq!(kp.read(0x4010), 0x99);

        // ASCII8
        let mut a8 = Cartridge::from_bytes_with_mapper(rom, MapperKind::Ascii8).unwrap();
        a8.write(0x6000, 2);
        a8.write(0x6800, 4);
        a8.write(0x7000, 6);
        a8.write(0x7800, 8);
        assert_eq!(a8.read(0x4000), 2);
        assert_eq!(a8.read(0x6000), 4);
        assert_eq!(a8.read(0x8000), 6);
        assert_eq!(a8.read(0xA000), 8);

        // ASCII16
        let rom16 = make_banked_rom(8, 16384);
        let mut a16 = Cartridge::from_bytes_with_mapper(rom16, MapperKind::Ascii16).unwrap();
        a16.write(0x6000, 3);
        a16.write(0x7000, 7);
        assert_eq!(a16.read(0x4000), 3);
        assert_eq!(a16.read(0x8000), 7);
    }

    #[test]
    fn rtype_crossblaim_slr_msxdos2_and_gm2_sram() {
        // R-Type (24 × 16 KiB = 384 KiB)
        let rtype_rom = make_banked_rom(24, 16384);
        let mut rt = Cartridge::from_bytes_with_mapper(rtype_rom, MapperKind::RType).unwrap();
        assert_eq!(rt.read(0x4000), 15);
        rt.write(0x7000, 0x15); // 0x10 | 5 = bank 21
        assert_eq!(rt.read(0x8000), 21);

        // Cross Blaim (4 × 16 KiB)
        let cb_rom = make_banked_rom(4, 16384);
        let mut cb = Cartridge::from_bytes_with_mapper(cb_rom, MapperKind::CrossBlaim).unwrap();
        cb.write(0x4045, 2);
        assert_eq!(cb.read(0x4000), 0);
        assert_eq!(cb.read(0x8000), 2);
        assert_eq!(cb.read(0x0000), 2);
        assert_eq!(cb.read(0xC000), 2);

        // Super Lode Runner ($0000 snooped bank switch)
        let slr_rom = make_banked_rom(4, 16384);
        let mut slr =
            Cartridge::from_bytes_with_mapper(slr_rom, MapperKind::SuperLodeRunner).unwrap();
        slr.snoop_page0_write(0x0000, 3);
        assert_eq!(slr.read(0x8000), 3);

        // MSX-DOS2 (4 × 16 KiB at $4000..$7FFF)
        let dos_rom = make_banked_rom(4, 16384);
        let mut dos = Cartridge::from_bytes_with_mapper(dos_rom, MapperKind::MsxDos2).unwrap();
        dos.write(0x6000, 2);
        assert_eq!(dos.read(0x4000), 2);

        // Game Master 2 with 8 KiB battery-backed SRAM (two 4 KiB halves)
        let gm2_rom = make_banked_rom(16, 8192);
        let mut gm2 = Cartridge::from_bytes_with_mapper(gm2_rom, MapperKind::GameMaster2).unwrap();
        assert!(gm2.has_battery_sram());
        assert!(!gm2.is_sram_dirty());
        // Select SRAM half 0 in bank 3 (0x10) and write to $B123
        gm2.write(0xA000, 0x10);
        gm2.write(0xB123, 0x5A);
        assert!(gm2.is_sram_dirty());
        assert_eq!(gm2.read(0xA123), 0x5A); // mirrored in $A000..$AFFF
        assert_eq!(gm2.read(0xB123), 0x5A);
        // Select SRAM half 1 (0x30) in bank 3 and write distinct byte
        gm2.write(0xA000, 0x30);
        gm2.write(0xB123, 0xC3);
        assert_eq!(gm2.read(0xB123), 0xC3);
        // Map half 0 into bank 2 ($8000..$9FFF) and verify persistence
        gm2.write(0x8000, 0x10);
        assert_eq!(gm2.read(0x8123), 0x5A);

        // SaveState round-trip
        let snap = gm2.save_state();
        let bytes = postcard::to_allocvec(&snap).expect("serialize CartridgeSaveState");
        let decoded: CartridgeSaveState =
            postcard::from_bytes(&bytes).expect("deserialize CartridgeSaveState");
        gm2.reset();
        gm2.load_state(decoded).unwrap();
        assert_eq!(gm2.read(0x8123), 0x5A);
        assert_eq!(gm2.read(0xB123), 0xC3);
    }

    #[test]
    fn auto_detect_heuristics_classify_mappers() {
        // Konami SCC ROM (128 KiB) containing LD ($9000), A and LD ($B000), A
        let mut rom_scc = vec![0u8; 128 * 1024];
        rom_scc[0..9].copy_from_slice(&[0x32, 0x00, 0x90, 0x32, 0x00, 0xB0, 0x32, 0x00, 0x50]);
        assert_eq!(detect_mapper(&rom_scc), MapperKind::KonamiScc);

        // Konami SCC+ ROM containing LD ($BFFE), A + LD ($9000), A
        let mut rom_sccp = vec![0u8; 128 * 1024];
        rom_sccp[0..6].copy_from_slice(&[0x32, 0xFE, 0xBF, 0x32, 0x00, 0x90]);
        assert_eq!(detect_mapper(&rom_sccp), MapperKind::KonamiSccPlus);

        // Konami4 ROM containing LD ($6000), A + LD ($8000), A + LD ($A000), A
        let mut rom_k4 = vec![0u8; 128 * 1024];
        rom_k4[0..9].copy_from_slice(&[0x32, 0x00, 0x60, 0x32, 0x00, 0x80, 0x32, 0x00, 0xA0]);
        assert_eq!(detect_mapper(&rom_k4), MapperKind::Konami);

        // ASCII8 ROM containing LD ($6800), A + LD ($7800), A
        let mut rom_a8 = vec![0u8; 128 * 1024];
        rom_a8[0..6].copy_from_slice(&[0x32, 0x00, 0x68, 0x32, 0x00, 0x78]);
        assert_eq!(detect_mapper(&rom_a8), MapperKind::Ascii8);

        // ASCII16 ROM containing only LD ($6000), A + LD ($7000), A
        let mut rom_a16 = vec![0u8; 128 * 1024];
        rom_a16[0..6].copy_from_slice(&[0x32, 0x00, 0x60, 0x32, 0x00, 0x70]);
        assert_eq!(detect_mapper(&rom_a16), MapperKind::Ascii16);

        // Cross Blaim (64 KiB + LD ($4045), A)
        let mut rom_cb = vec![0u8; 64 * 1024];
        rom_cb[0..3].copy_from_slice(&[0x32, 0x45, 0x40]);
        assert_eq!(detect_mapper(&rom_cb), MapperKind::CrossBlaim);

        // Super Lode Runner (128 KiB, "AB" with Page-2 vector + dominant LD ($0000), A)
        let mut rom_slr = vec![0u8; 128 * 1024];
        rom_slr[0..2].copy_from_slice(b"AB");
        rom_slr[8..10].copy_from_slice(&0x8010u16.to_le_bytes()); // TEXT = $8010 (Page 2)
        for k in 0..6 {
            rom_slr[16 + k * 3..16 + k * 3 + 3].copy_from_slice(&[0x32, 0x00, 0x00]);
        }
        assert_eq!(detect_mapper(&rom_slr), MapperKind::SuperLodeRunner);

        // 64 KiB ROM with "AB" at +0x4000 and an incidental LD ($0000), A must detect Plain (NOT SuperLodeRunner!)
        let mut rom_painter = vec![0u8; 64 * 1024];
        rom_painter[0x4000..0x4002].copy_from_slice(b"AB");
        rom_painter[0x4020..0x4023].copy_from_slice(&[0x32, 0x00, 0x00]);
        assert_eq!(detect_mapper(&rom_painter), MapperKind::Plain);

        // R-Type (384 KiB + LD ($7000), A)
        let mut rom_rt = vec![0u8; 384 * 1024];
        rom_rt[0..3].copy_from_slice(&[0x32, 0x00, 0x70]);
        assert_eq!(detect_mapper(&rom_rt), MapperKind::RType);

        // MSX-DOS2 (64 KiB + LD ($6000), A)
        let mut rom_dos = vec![0u8; 64 * 1024];
        rom_dos[0..3].copy_from_slice(&[0x32, 0x00, 0x60]);
        assert_eq!(detect_mapper(&rom_dos), MapperKind::MsxDos2);
    }

    #[test]
    fn auto_detect_full_rom_gm2_fmpac_msxaudio_and_fmpac_banking_sram() {
        // MAP-2: 512 KiB ROM with LD ($6800), A / LD ($7800), A only past the first 64 KiB
        // (matching Hydlide 3 layout) must detect Ascii8, not Ascii16.
        let mut rom_512 = vec![0u8; 512 * 1024];
        rom_512[0x0010..0x0016].copy_from_slice(&[0x32, 0x00, 0x60, 0x32, 0x00, 0x70]);
        rom_512[0x18000..0x18006].copy_from_slice(&[0x32, 0x00, 0x68, 0x32, 0x00, 0x78]);
        assert_eq!(detect_mapper(&rom_512), MapperKind::Ascii8);

        // R-Type (384 KiB) with dominant LD ($7000), A and incidental LD ($6800), A stays RType.
        let mut rom_rt = vec![0u8; 384 * 1024];
        for i in 0..8 {
            rom_rt[i * 4..i * 4 + 3].copy_from_slice(&[0x32, 0x00, 0x70]);
        }
        rom_rt[0x20000..0x20003].copy_from_slice(&[0x32, 0x00, 0x68]);
        assert_eq!(detect_mapper(&rom_rt), MapperKind::RType);

        // MAP-3: 128 KiB Game Master 2 detection via NUL-delimited or space-delimited utility string.
        let mut rom_gm2_nul = vec![0u8; 128 * 1024];
        rom_gm2_nul[0x4100..0x4115].copy_from_slice(b"--SRAM\0DISK\0UTILITY--");
        assert_eq!(detect_mapper(&rom_gm2_nul), MapperKind::GameMaster2);

        let mut rom_gm2_spc = vec![0u8; 128 * 1024];
        rom_gm2_spc[0x4100..0x4115].copy_from_slice(b"--SRAM DISK UTILITY--");
        assert_eq!(detect_mapper(&rom_gm2_spc), MapperKind::GameMaster2);

        // AUD-1: 64 KiB FM-PAC cartridge detection ("PAC2OPLL" / "APRLOPLL"), banking, OPLL enable,
        // and 8 KiB battery SRAM unlock ($5FFE/$5FFF = 0x4D/0x69) + SaveState round-trip.
        let mut rom_fmpac = make_banked_rom(4, 16384);
        rom_fmpac[0x0018..0x0020].copy_from_slice(b"PAC2OPLL");
        rom_fmpac[0x0030..0x0033].copy_from_slice(&[0x32, 0x00, 0x00]); // incidental $0000 hit
        assert_eq!(detect_mapper(&rom_fmpac), MapperKind::FmPac);
        assert_eq!(MapperKind::from_slug("fmpac"), Some(MapperKind::FmPac));
        assert_eq!(MapperKind::from_slug("fm-pac"), Some(MapperKind::FmPac));

        let mut fp = Cartridge::from_bytes_auto(rom_fmpac).unwrap();
        assert_eq!(fp.mapper(), MapperKind::FmPac);
        assert!(fp.has_battery_sram());
        assert!(!fp.fmpac_opll_io_enabled());
        assert_eq!(fp.read(0x4000), 0); // bank 0
        fp.write(0x7FF7, 2);
        assert_eq!(fp.read(0x4000), 2); // bank 2
        assert_eq!(fp.read(0x7FF7), 2);
        fp.write(0x7FF6, 0x01); // enable OPLL I/O ($7C/$7D)
        assert!(fp.fmpac_opll_io_enabled());
        assert_eq!(fp.read(0x7FF6), 0x01);

        // Unlock 8 KiB SRAM via $5FFE=0x4D, $5FFF=0x69 and write/read SRAM bytes
        fp.write(0x5FFE, 0x4D);
        fp.write(0x5FFF, 0x69);
        assert_eq!(fp.read(0x5FFE), 0x4D);
        assert_eq!(fp.read(0x5FFF), 0x69);
        fp.write(0x4123, 0xA7);
        assert!(fp.is_sram_dirty());
        assert_eq!(fp.read(0x4123), 0xA7);

        // SaveState round-trip preserves FM-PAC bank, OPLL enable, SRAM unlock & data
        let snap = fp.save_state();
        let enc = postcard::to_allocvec(&snap).expect("serialize FmPac state");
        let dec: CartridgeSaveState = postcard::from_bytes(&enc).expect("deserialize FmPac state");
        fp.reset();
        fp.load_state(dec).unwrap();
        assert!(fp.fmpac_opll_io_enabled());
        assert_eq!(fp.read(0x7FF7), 2);
        assert_eq!(fp.read(0x4123), 0xA7);

        // Locking SRAM restores ROM reads at $4000..=$5FFD
        fp.write(0x5FFE, 0x00);
        assert_eq!(fp.read(0x4000), 2);

        // AUD-2: MSX-AUDIO BIOS cartridge detection helper
        let mut msxaudio = vec![0u8; 128 * 1024];
        msxaudio[0x0080..0x0085].copy_from_slice(b"AUDIO");
        assert!(is_msx_audio_bios_rom(&msxaudio));
        assert!(!is_msx_audio_bios_rom(&vec![0u8; 32 * 1024]));
    }
}
