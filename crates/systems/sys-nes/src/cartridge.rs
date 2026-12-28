// SPDX-License-Identifier: MIT
//! iNES 1.0 and NES 2.0 cartridge loader, mirroring modes, and battery PRG-RAM management.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError};
use wasmulator_runtime_common::sha256;

/// Canonical 4-byte iNES / NES 2.0 header magic (`"NES\x1A"`).
pub const INES_MAGIC: [u8; 4] = [0x4E, 0x45, 0x53, 0x1A];

/// Nametable mirroring arrangement controlled by cartridge wiring or mapper registers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mirroring {
    #[default]
    Horizontal,
    Vertical,
    SingleScreenLower,
    SingleScreenUpper,
    FourScreen,
}

impl Mirroring {
    /// Maps a PPU nametable address (`$2000..=$2FFF`) into a 4 KiB CIRAM/four-screen offset.
    #[inline(always)]
    pub const fn map_nametable_addr(self, addr: u16) -> usize {
        let offset = (addr & 0x0FFF) as usize;
        let table = (offset >> 10) & 3;
        let inner = offset & 0x03FF;
        let mapped_table = match self {
            Self::Horizontal => match table {
                0 | 1 => 0,
                _ => 1,
            },
            Self::Vertical => table & 1,
            Self::SingleScreenLower => 0,
            Self::SingleScreenUpper => 1,
            Self::FourScreen => table,
        };
        (mapped_table << 10) | inner
    }
}

/// Parsed iNES 1.0 or NES 2.0 cartridge header metadata.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeHeader {
    pub is_nes2: bool,
    pub mapper_id: u16,
    pub submapper_id: u8,
    pub prg_rom_bytes: usize,
    pub chr_rom_bytes: usize,
    pub prg_ram_bytes: usize,
    pub prg_nvram_bytes: usize,
    pub chr_ram_bytes: usize,
    pub mirroring: Mirroring,
    pub has_battery: bool,
    pub has_trainer: bool,
    pub is_pal: bool,
}

impl CartridgeHeader {
    /// Parses a 16-byte iNES 1.0 or NES 2.0 header.
    pub fn parse(raw: &[u8]) -> Result<Self, CoreError> {
        if raw.len() < 16 {
            return Err(CoreError::InvalidMedia(String::from(
                "NES ROM shorter than 16-byte iNES header",
            )));
        }
        if raw[0..4] != INES_MAGIC {
            return Err(CoreError::InvalidMedia(String::from(
                "missing iNES magic header (NES\\x1A)",
            )));
        }

        let flags6 = raw[6];
        let flags7 = raw[7];
        let is_nes2 = (flags7 & 0x0C) == 0x08;

        let mirroring = if (flags6 & 0x08) != 0 {
            Mirroring::FourScreen
        } else if (flags6 & 0x01) != 0 {
            Mirroring::Vertical
        } else {
            Mirroring::Horizontal
        };
        let has_battery = (flags6 & 0x02) != 0;
        let has_trainer = (flags6 & 0x04) != 0;

        if is_nes2 {
            let mapper_id = u16::from(flags6 >> 4)
                | (u16::from(flags7 & 0xF0))
                | (u16::from(raw[8] & 0x0F) << 8);
            let submapper_id = (raw[8] >> 4) & 0x0F;

            let prg_msb = raw[9] & 0x0F;
            let prg_rom_bytes = decode_nes2_rom_size(raw[4], prg_msb, 16 * 1024)?;

            let chr_msb = (raw[9] >> 4) & 0x0F;
            let chr_rom_bytes = decode_nes2_rom_size(raw[5], chr_msb, 8 * 1024)?;

            let prg_ram_bytes = decode_nes2_ram_shift(raw[10] & 0x0F);
            let prg_nvram_bytes = decode_nes2_ram_shift((raw[10] >> 4) & 0x0F);
            let chr_ram_bytes = decode_nes2_ram_shift(raw[11] & 0x0F)
                .max(decode_nes2_ram_shift((raw[11] >> 4) & 0x0F));
            let is_pal = (raw[12] & 0x03) == 1;

            Ok(Self {
                is_nes2: true,
                mapper_id,
                submapper_id,
                prg_rom_bytes,
                chr_rom_bytes,
                prg_ram_bytes,
                prg_nvram_bytes,
                chr_ram_bytes: if chr_rom_bytes == 0 && chr_ram_bytes == 0 {
                    8 * 1024
                } else {
                    chr_ram_bytes
                },
                mirroring,
                has_battery: has_battery || prg_nvram_bytes > 0,
                has_trainer,
                is_pal,
            })
        } else {
            // Classic iNES 1.0: guard against archaic "DiskDude!" garbage in bytes 7..15.
            let dirty_header = raw[12..16].iter().any(|&b| b != 0);
            let mapper_hi = if dirty_header { 0 } else { flags7 & 0xF0 };
            let mapper_id = u16::from((flags6 >> 4) | mapper_hi);

            let prg_banks = usize::from(raw[4]).max(1);
            let prg_rom_bytes = prg_banks * 16 * 1024;
            let chr_rom_bytes = usize::from(raw[5]) * 8 * 1024;

            // Default 8 KiB PRG-RAM for iNES 1.0 (many test ROMs & Blargg suites rely on
            // writable $6000..$7FFF even when header byte 8 == 0!).
            let prg_ram_units = if !dirty_header && raw[8] > 0 {
                usize::from(raw[8])
            } else {
                1
            };
            let prg_ram_bytes = prg_ram_units * 8 * 1024;
            let chr_ram_bytes = if chr_rom_bytes == 0 { 8 * 1024 } else { 0 };
            let is_pal = !dirty_header && (raw[9] & 0x01) != 0;

            Ok(Self {
                is_nes2: false,
                mapper_id,
                submapper_id: 0,
                prg_rom_bytes,
                chr_rom_bytes,
                prg_ram_bytes,
                prg_nvram_bytes: if has_battery { prg_ram_bytes } else { 0 },
                chr_ram_bytes,
                mirroring,
                has_battery,
                has_trainer,
                is_pal,
            })
        }
    }

    /// Total writable PRG-RAM size allocated for this cartridge (minimum 8 KiB for mapper compatibility).
    pub fn total_prg_ram_bytes(&self) -> usize {
        let sum = self.prg_ram_bytes.saturating_add(self.prg_nvram_bytes);
        if self.mapper_id == 5 {
            // MMC5 games commonly use up to 64 KiB of PRG-RAM.
            sum.max(64 * 1024)
        } else if self.mapper_id == 1 {
            // MMC1 SXROM/SOROM support up to 32 KiB PRG-RAM.
            sum.max(8 * 1024)
        } else if sum > 0 {
            sum
        } else {
            8 * 1024
        }
    }
}

fn decode_nes2_rom_size(lsb: u8, msb: u8, unit_bytes: usize) -> Result<usize, CoreError> {
    if msb == 0x0F {
        let exp = (lsb >> 2) & 0x3F;
        let mult = usize::from(lsb & 0x03) * 2 + 1;
        if exp >= 26 {
            return Err(CoreError::InvalidMedia(String::from(
                "NES 2.0 ROM exponent out of range",
            )));
        }
        Ok((1usize << exp).saturating_mul(mult))
    } else {
        let count = usize::from(lsb) | (usize::from(msb) << 8);
        Ok(count.saturating_mul(unit_bytes))
    }
}

#[inline]
fn decode_nes2_ram_shift(shift: u8) -> usize {
    if shift == 0 {
        0
    } else {
        64usize << shift.min(15)
    }
}

/// Loaded raw ROM buffers and parsed header ready to instantiate a mapper.
#[derive(Clone, Debug)]
pub struct CartridgeData {
    pub header: CartridgeHeader,
    pub prg_rom: Vec<u8>,
    pub chr_rom: Vec<u8>,
    pub trainer: Option<[u8; 512]>,
    pub fingerprint: [u8; 32],
}

impl CartridgeData {
    /// Parses a complete `.nes` byte buffer (iNES 1.0 or NES 2.0).
    pub fn from_ines_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let header = CartridgeHeader::parse(bytes)?;
        let fingerprint = sha256(bytes);

        let mut cursor = 16usize;
        let trainer = if header.has_trainer {
            if bytes.len() < cursor + 512 {
                return Err(CoreError::InvalidMedia(String::from(
                    "NES ROM truncated inside 512-byte trainer",
                )));
            }
            let mut tr = [0u8; 512];
            tr.copy_from_slice(&bytes[cursor..cursor + 512]);
            cursor += 512;
            Some(tr)
        } else {
            None
        };

        if header.prg_rom_bytes == 0 {
            return Err(CoreError::InvalidMedia(String::from(
                "NES ROM has zero PRG-ROM bytes",
            )));
        }

        // Pad truncated trailing bytes cleanly if a tiny homebrew omits zero padding,
        // while rejecting completely missing PRG data.
        if cursor >= bytes.len() {
            return Err(CoreError::InvalidMedia(String::from(
                "NES ROM missing PRG-ROM payload",
            )));
        }
        let mut prg_rom = vec![0u8; header.prg_rom_bytes];
        let prg_avail = (bytes.len() - cursor).min(header.prg_rom_bytes);
        prg_rom[..prg_avail].copy_from_slice(&bytes[cursor..cursor + prg_avail]);
        cursor = cursor.saturating_add(prg_avail);

        let mut chr_rom = Vec::new();
        if header.chr_rom_bytes > 0 {
            chr_rom.resize(header.chr_rom_bytes, 0);
            if cursor < bytes.len() {
                let chr_avail = (bytes.len() - cursor).min(header.chr_rom_bytes);
                chr_rom[..chr_avail].copy_from_slice(&bytes[cursor..cursor + chr_avail]);
            }
        }

        Ok(Self {
            header,
            prg_rom,
            chr_rom,
            trainer,
            fingerprint,
        })
    }

    /// Reads an entire `.nes` image from a synchronous [`BlockStorage`].
    pub fn from_storage(storage: &mut dyn BlockStorage) -> Result<Self, CoreError> {
        let bytes = storage.read_all()?;
        Self::from_ines_bytes(&bytes)
    }
}

/// Battery-backed save RAM persistence handle attached to media slot 1.
pub struct BatterySaveSlot {
    storage: Box<dyn BlockStorage>,
}

impl BatterySaveSlot {
    pub fn new(storage: Box<dyn BlockStorage>) -> Self {
        Self { storage }
    }

    /// Loads existing battery RAM bytes from host storage into `prg_ram`.
    pub fn load_into(&mut self, prg_ram: &mut [u8]) -> Result<(), CoreError> {
        let len = (self.storage.len() as usize).min(prg_ram.len());
        if len > 0 {
            self.storage.read_exact_at(0, &mut prg_ram[..len])?;
        }
        Ok(())
    }

    /// Writes dirty `prg_ram` bytes back to host storage and flushes.
    pub fn flush_from(&mut self, prg_ram: &[u8]) -> Result<(), CoreError> {
        if !self.storage.is_writable() {
            return Ok(());
        }
        let len = (self.storage.len() as usize).min(prg_ram.len());
        if len > 0 {
            self.storage.write_at(0, &prg_ram[..len])?;
            self.storage.flush()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_ines1_and_nes2_headers() {
        // iNES 1.0: Mapper 4 (MMC3), 256 KiB PRG, 128 KiB CHR, Vertical, Battery
        let mut h1 = [0u8; 16];
        h1[0..4].copy_from_slice(&INES_MAGIC);
        h1[4] = 16; // 16 * 16 KiB = 256 KiB
        h1[5] = 16; // 16 * 8 KiB = 128 KiB
        h1[6] = (4 << 4) | 0x03; // Vertical + Battery
        let parsed1 = CartridgeHeader::parse(&h1).unwrap();
        assert!(!parsed1.is_nes2);
        assert_eq!(parsed1.mapper_id, 4);
        assert_eq!(parsed1.prg_rom_bytes, 256 * 1024);
        assert_eq!(parsed1.chr_rom_bytes, 128 * 1024);
        assert_eq!(parsed1.mirroring, Mirroring::Vertical);
        assert!(parsed1.has_battery);

        // NES 2.0: Mapper 85 (VRC7), Submapper 2, 128 KiB PRG, CHR-RAM 8 KiB, PRG-NVRAM 8 KiB
        let mut h2 = [0u8; 16];
        h2[0..4].copy_from_slice(&INES_MAGIC);
        h2[4] = 8; // 128 KiB PRG
        h2[5] = 0; // CHR-RAM
        h2[6] = (85 & 0x0F) << 4;
        h2[7] = (85 & 0xF0) | 0x08; // NES 2.0 identifier
        h2[8] = 2 << 4; // submapper 2
        h2[10] = 7 << 4; // 64 << 7 = 8192 bytes PRG-NVRAM
        h2[11] = 7; // 64 << 7 = 8192 bytes CHR-RAM
        let parsed2 = CartridgeHeader::parse(&h2).unwrap();
        assert!(parsed2.is_nes2);
        assert_eq!(parsed2.mapper_id, 85);
        assert_eq!(parsed2.submapper_id, 2);
        assert_eq!(parsed2.prg_rom_bytes, 128 * 1024);
        assert_eq!(parsed2.chr_rom_bytes, 0);
        assert_eq!(parsed2.chr_ram_bytes, 8 * 1024);
        assert_eq!(parsed2.prg_nvram_bytes, 8 * 1024);
        assert!(parsed2.has_battery);
    }

    #[test]
    fn mirroring_address_mapping() {
        assert_eq!(Mirroring::Horizontal.map_nametable_addr(0x2005), 0x0005);
        assert_eq!(Mirroring::Horizontal.map_nametable_addr(0x2405), 0x0005);
        assert_eq!(Mirroring::Horizontal.map_nametable_addr(0x2805), 0x0405);
        assert_eq!(Mirroring::Horizontal.map_nametable_addr(0x2C05), 0x0405);

        assert_eq!(Mirroring::Vertical.map_nametable_addr(0x2005), 0x0005);
        assert_eq!(Mirroring::Vertical.map_nametable_addr(0x2405), 0x0405);
        assert_eq!(Mirroring::Vertical.map_nametable_addr(0x2805), 0x0005);
        assert_eq!(Mirroring::Vertical.map_nametable_addr(0x2C05), 0x0405);

        assert_eq!(
            Mirroring::SingleScreenLower.map_nametable_addr(0x2FFF),
            0x03FF
        );
        assert_eq!(
            Mirroring::SingleScreenUpper.map_nametable_addr(0x2000),
            0x0400
        );
        assert_eq!(Mirroring::FourScreen.map_nametable_addr(0x2C12), 0x0C12);
    }
}
