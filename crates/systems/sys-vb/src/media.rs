// SPDX-License-Identifier: MIT
//! Clean-room Nintendo Virtual Boy cartridge ROM loader (`.vb`, `.vboy`, `.bin`),
//! power-of-two 27-bit Region 7 mirroring (`$0700_0000..$07FF_FFFF`, up to `16 MiB`),
//! standard footer metadata inspection, and Copy-on-Write 4 KiB ROM cheat overlay.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use wasmulator_core_api::{CheatEntry, CheatKind, CoreError};
use wasmulator_runtime::{sha256, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE};

/// Minimum padded cartridge ROM size (`4 KiB` = 1 Fastmem page).
pub const VB_MIN_ROM_BYTES: usize = 4096;

/// Maximum Virtual Boy Region 7 addressable cartridge ROM size (`16 MiB`).
pub const VB_MAX_ROM_BYTES: usize = 16 * 1024 * 1024;

/// Offset of the standard Virtual Boy cartridge footer relative to ROM end (`-0x220`).
pub const VB_FOOTER_OFFSET_FROM_END: usize = 0x220;

/// Parsed standard Virtual Boy cartridge footer metadata (strictly neutral, zero game titles/hashes).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VbRomHeaderInfo {
    /// 20-byte ASCII title field at `end - 0x220` (trimmed).
    pub title: String,
    /// 2-byte maker code at `end - 0x207`.
    pub maker_code: [u8; 2],
    /// 4-byte game code at `end - 0x205`.
    pub game_code: [u8; 4],
    /// 1-byte ROM version at `end - 0x201`.
    pub rom_version: u8,
    /// True if built-in clean-room synthetic smoke ROM is active.
    pub is_synthetic_smoke: bool,
}

/// Loaded Virtual Boy cartridge ROM image (never serialized into `WMLT` SaveStates).
#[derive(Clone, Debug)]
pub struct VbCartridge {
    /// Raw mounted bytes (kept for `export_media(0)` and deterministic fingerprinting).
    pub raw_bytes: Vec<u8>,
    /// Power-of-two mirrored ROM storage (`4 KiB..=16 MiB`).
    pub rom: Vec<u8>,
    /// Bitmask `rom.len() - 1` for branchless Region 7 mirroring (`addr & rom_mask`).
    pub rom_mask: usize,
    /// Parsed cartridge footer metadata.
    pub header: VbRomHeaderInfo,
    /// SHA-256 fingerprint of the mounted cartridge bytes.
    pub fingerprint: [u8; 32],
    /// Copy-on-Write patched 4 KiB ROM pages for active `CheatKind::RomCompareReplace` cheats.
    cow_pages: BTreeMap<usize, [u8; PAGE_SIZE]>,
}

impl VbCartridge {
    /// Builds the cartridge around the built-in clean-room synthetic V810 smoke ROM.
    pub fn synthetic_smoke() -> Self {
        let bytes = crate::smoke_rom::build_synthetic_smoke_rom();
        let mut cart = Self::from_bytes(&bytes).unwrap_or_else(|_| unreachable!());
        cart.header.is_synthetic_smoke = true;
        cart
    }

    /// Parses and loads a `.vb` / `.vboy` / `.bin` cartridge image (empty slice loads synthetic smoke ROM).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        if bytes.is_empty() {
            return Ok(Self::synthetic_smoke());
        }
        if bytes.len() > VB_MAX_ROM_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "Virtual Boy ROM exceeds 16 MiB Region 7 limit ({} bytes)",
                bytes.len()
            )));
        }

        let fingerprint = sha256(bytes);
        let padded_len = bytes.len().max(VB_MIN_ROM_BYTES).next_power_of_two();
        let mut rom = if bytes.len() == padded_len {
            bytes.to_vec()
        } else {
            let mut buf = vec![0xFFu8; padded_len];
            buf[..bytes.len()].copy_from_slice(bytes);
            // If a non-power-of-two image carries a VB vector/footer tail at its end, mirror
            // the trailing 0x220-byte footer+vector block to the top of the padded ROM so
            // hardware reset (`$FFFF_FFF0`) resolves cleanly.
            if bytes.len() >= VB_FOOTER_OFFSET_FROM_END {
                let tail_src = bytes.len() - VB_FOOTER_OFFSET_FROM_END;
                let tail_dst = padded_len - VB_FOOTER_OFFSET_FROM_END;
                buf[tail_dst..].copy_from_slice(&bytes[tail_src..]);
            }
            buf
        };

        // Ensure ROM length is strictly a valid power of two.
        if rom.len() < VB_MIN_ROM_BYTES || !rom.len().is_power_of_two() {
            rom.resize(VB_MIN_ROM_BYTES, 0xFF);
        }

        let header = parse_vb_footer(&rom);
        let rom_mask = rom.len() - 1;

        Ok(Self {
            raw_bytes: bytes.to_vec(),
            rom,
            rom_mask,
            header,
            fingerprint,
            cow_pages: BTreeMap::new(),
        })
    }

    /// Rebuilds Copy-on-Write 4 KiB ROM cheat pages for active `RomCompareReplace` entries.
    pub fn sync_rom_cheats(&mut self, cheats: &[CheatEntry]) {
        self.cow_pages.clear();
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
            let rom_off = (addr as usize) & self.rom_mask;
            let orig = self.rom[rom_off];
            if let Some(expected) = compare {
                if orig != expected {
                    continue;
                }
            }
            let page_idx = rom_off >> PAGE_SHIFT;
            let page_off = rom_off & PAGE_MASK;
            let base = page_idx << PAGE_SHIFT;
            let page = self.cow_pages.entry(page_idx).or_insert_with(|| {
                let mut copy = [0u8; PAGE_SIZE];
                copy.copy_from_slice(&self.rom[base..base + PAGE_SIZE]);
                copy
            });
            page[page_off] = value;
        }
    }

    /// Reads 1 byte from Region 7 mirrored ROM (`addr & rom_mask`).
    #[inline(always)]
    pub fn read8(&self, addr: u32) -> u8 {
        let off = (addr as usize) & self.rom_mask;
        if !self.cow_pages.is_empty() {
            if let Some(page) = self.cow_pages.get(&(off >> PAGE_SHIFT)) {
                return page[off & PAGE_MASK];
            }
        }
        self.rom[off]
    }

    /// Reads little-endian 16-bit halfword from Region 7 mirrored ROM.
    #[inline(always)]
    pub fn read16(&self, addr: u32) -> u16 {
        let off = ((addr & !1) as usize) & self.rom_mask;
        if !self.cow_pages.is_empty() {
            let b0 = self.read8(addr & !1);
            let b1 = self.read8((addr & !1).wrapping_add(1));
            return u16::from_le_bytes([b0, b1]);
        }
        u16::from_le_bytes([self.rom[off], self.rom[(off + 1) & self.rom_mask]])
    }

    /// Reads little-endian 32-bit word from Region 7 mirrored ROM.
    #[inline(always)]
    pub fn read32(&self, addr: u32) -> u32 {
        let aligned = addr & !3;
        let off = (aligned as usize) & self.rom_mask;
        if !self.cow_pages.is_empty() {
            return u32::from_le_bytes([
                self.read8(aligned),
                self.read8(aligned.wrapping_add(1)),
                self.read8(aligned.wrapping_add(2)),
                self.read8(aligned.wrapping_add(3)),
            ]);
        }
        if off + 3 <= self.rom_mask {
            u32::from_le_bytes([
                self.rom[off],
                self.rom[off + 1],
                self.rom[off + 2],
                self.rom[off + 3],
            ])
        } else {
            u32::from_le_bytes([
                self.rom[off],
                self.rom[(off + 1) & self.rom_mask],
                self.rom[(off + 2) & self.rom_mask],
                self.rom[(off + 3) & self.rom_mask],
            ])
        }
    }
}

/// Parses the standard Virtual Boy cartridge footer at `rom.len() - 0x220`.
pub fn parse_vb_footer(rom: &[u8]) -> VbRomHeaderInfo {
    if rom.len() < VB_FOOTER_OFFSET_FROM_END {
        return VbRomHeaderInfo::default();
    }
    let base = rom.len() - VB_FOOTER_OFFSET_FROM_END;
    let raw_title = &rom[base..base + 20];
    let mut title = String::new();
    for &b in raw_title {
        if b == 0 {
            break;
        }
        if (0x20..=0x7E).contains(&b) {
            title.push(b as char);
        }
    }
    let trimmed = String::from(title.trim());

    VbRomHeaderInfo {
        title: trimmed,
        maker_code: [rom[base + 25], rom[base + 26]],
        game_code: [
            rom[base + 27],
            rom[base + 28],
            rom[base + 29],
            rom[base + 30],
        ],
        rom_version: rom[base + 31],
        is_synthetic_smoke: false,
    }
}
