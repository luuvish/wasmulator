// SPDX-License-Identifier: MIT
//! PC Engine / TurboGrafx-16 & SuperGrafx HuCard ROM loader & mappers:
//! - Automatic 512-byte copier header stripping
//! - Automatic US TurboGrafx-16 bit-swapped data-bus ROM detection & de-swapping
//! - Standard HuCard up to 1 MiB (including 384 KiB 3-Mbit split mirror & 768 KiB mirror)
//! - Street Fighter II 2.5 MiB bank-switched mapper (`$00_1FF0..=$00_1FF3`)
//! - Populous 32 KiB on-card RAM (`$40..=$43`)
//! - Ten no Koe Bank battery-backed BRAM bank switcher (`$40..=$43`)

use serde::{Deserialize, Serialize};
use wasmulator_core_api::CoreError;
use wasmulator_runtime_common::sha256;

/// HuCard 8 KiB bank size.
pub const HUCARD_BANK_BYTES: usize = 8192;
/// Populous on-card RAM size (`32 KiB`, banks `$40..=$43`).
pub const POPULOUS_RAM_BYTES: usize = 32 * 1024;
/// Ten no Koe Bank total battery RAM size (`8 KiB` = 4 × 2 KiB banks).
pub const TENNOKOE_BANK_RAM_BYTES: usize = 8 * 1024;

/// Detected HuCard mapper variant.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum HuCardMapper {
    /// Standard linear/mirrored HuCard up to 1 MiB (including 384 KiB & 768 KiB split layouts).
    #[default]
    Standard = 0,
    /// Street Fighter II' Champion Edition 2.5 MiB mapper (`$00_1FF0..=$00_1FF3` selects upper 512 KiB bank).
    StreetFighter2 = 1,
    /// Populous 512 KiB ROM + 32 KiB on-card SRAM mapped at physical banks `$40..=$43`.
    Populous = 2,
    /// Ten no Koe Bank ROM + bank-switched 4×2 KiB BRAM banks.
    TenNoKoeBank = 3,
}

/// Serializable HuCard mutable runtime state (excludes immutable ROM bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HuCardSaveState {
    pub mapper: HuCardMapper,
    pub sf2_bank: u8,
    pub tennokoe_bank: u8,
    pub populous_ram: Vec<u8>,
    pub tennokoe_ram: Vec<u8>,
}

/// Loaded HuCard ROM & mapper state.
#[derive(Clone, Debug)]
pub struct HuCard {
    /// Raw de-headered, un-bit-swapped ROM bytes (always non-empty, padded to 8 KiB multiple).
    pub rom: Vec<u8>,
    /// Number of 8 KiB banks in `rom`.
    pub num_banks: usize,
    /// Detected mapper type.
    pub mapper: HuCardMapper,
    /// Whether a 512-byte copier header was stripped on load.
    pub stripped_copier_header: bool,
    /// Whether US TG-16 bit-swapping was detected and reversed on load.
    pub was_bit_swapped: bool,
    /// Whether the ROM exhibits SuperGrafx hardware hints (`.sgx` or VPC/SGX probes).
    pub is_sgx_hint: bool,
    /// Street Fighter II upper-512 KiB bank latch (`0..=3`).
    pub sf2_bank: u8,
    /// Ten no Koe Bank selected BRAM page (`0..=3`).
    pub tennokoe_bank: u8,
    /// Populous 32 KiB on-card RAM (allocated only for `HuCardMapper::Populous`).
    pub populous_ram: Vec<u8>,
    /// Ten no Koe Bank 8 KiB BRAM (allocated only for `HuCardMapper::TenNoKoeBank`).
    pub tennokoe_ram: Vec<u8>,
    /// Deterministic SHA-256 fingerprint of normalized ROM bytes.
    pub fingerprint: [u8; 32],
}

impl HuCard {
    /// Loads a HuCard ROM image from raw bytes, automatically stripping any 512-byte copier
    /// header, detecting US TG-16 bit-swapped ROMs, and classifying the mapper.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, CoreError> {
        if raw.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "HuCard ROM image is empty",
            )));
        }

        let stripped_copier_header = raw.len() > 512 && (raw.len() % HUCARD_BANK_BYTES) == 512;
        let payload = if stripped_copier_header {
            &raw[512..]
        } else {
            raw
        };

        if payload.len() < HUCARD_BANK_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "HuCard ROM too small ({} bytes; expected at least 8 KiB)",
                payload.len()
            )));
        }
        if payload.len() > 4 * 1024 * 1024 {
            return Err(CoreError::InvalidMedia(format!(
                "HuCard ROM exceeds 4 MiB maximum ({} bytes)",
                payload.len()
            )));
        }

        // Pad to an exact multiple of 8 KiB if needed.
        let padded_len = payload.len().next_multiple_of(HUCARD_BANK_BYTES);
        let mut rom = vec![0xFFu8; padded_len];
        rom[..payload.len()].copy_from_slice(payload);

        // Detect US TurboGrafx-16 bit-reversed ROM dumps.
        let was_bit_swapped = detect_bit_swapped_rom(&rom);
        if was_bit_swapped {
            for b in &mut rom {
                *b = b.reverse_bits();
            }
        }

        let num_banks = rom.len() / HUCARD_BANK_BYTES;
        let mapper = detect_mapper(&rom);
        let populous_ram = if mapper == HuCardMapper::Populous {
            vec![0u8; POPULOUS_RAM_BYTES]
        } else {
            Vec::new()
        };
        let tennokoe_ram = if mapper == HuCardMapper::TenNoKoeBank {
            vec![0u8; TENNOKOE_BANK_RAM_BYTES]
        } else {
            Vec::new()
        };

        let fingerprint = sha256(&rom);

        Ok(Self {
            rom,
            num_banks,
            mapper,
            stripped_copier_header,
            was_bit_swapped,
            is_sgx_hint: false,
            sf2_bank: 0,
            tennokoe_bank: 0,
            populous_ram,
            tennokoe_ram,
            fingerprint,
        })
    }

    /// Resets volatile mapper bank registers (preserving battery-backed RAM if any).
    pub fn reset(&mut self, hard: bool) {
        self.sf2_bank = 0;
        self.tennokoe_bank = 0;
        if hard && self.mapper == HuCardMapper::Populous {
            self.populous_ram.fill(0);
        }
    }

    /// Maps an 8 KiB physical HuCard bank (`0x00..=0x7F`) to a byte offset inside `self.rom`,
    /// or returns `None` if that bank maps to on-card RAM or open bus.
    #[inline]
    pub fn map_rom_bank_offset(&self, bank: u8) -> Option<usize> {
        if bank >= 0x80 || self.num_banks == 0 {
            return None;
        }
        let b = bank as usize;
        match self.mapper {
            HuCardMapper::StreetFighter2 => {
                if b < 0x40 {
                    // Fixed lower 512 KiB (banks $00..=$3F).
                    Some((b % self.num_banks) * HUCARD_BANK_BYTES)
                } else {
                    // Switchable upper 512 KiB window (banks $40..=$7F).
                    let upper_bank = 0x40 + (self.sf2_bank as usize) * 0x40 + (b - 0x40);
                    Some((upper_bank % self.num_banks) * HUCARD_BANK_BYTES)
                }
            }
            HuCardMapper::Populous => {
                // Banks $40..=$43 are 32 KiB on-card SRAM.
                if (0x40..=0x43).contains(&b) {
                    return None;
                }
                let idx = if b < self.num_banks {
                    b
                } else {
                    b % self.num_banks
                };
                Some(idx * HUCARD_BANK_BYTES)
            }
            HuCardMapper::TenNoKoeBank => {
                if (0x40..=0x43).contains(&b) {
                    return None;
                }
                let idx = if b < self.num_banks {
                    b
                } else {
                    b % self.num_banks
                };
                Some(idx * HUCARD_BANK_BYTES)
            }
            HuCardMapper::Standard => {
                let mapped_bank = if self.num_banks == 48 {
                    // Exact 384 KiB (3 Mbit) dual-chip HuCard layout:
                    // A19=0 ($00..=$3F) mirrors lower 256 KiB ($00..=$1F),
                    // A19=1 ($40..=$7F) mirrors upper 128 KiB ($20..=$2F).
                    if b < 0x40 {
                        b & 0x1F
                    } else {
                        0x20 + (b & 0x0F)
                    }
                } else if self.num_banks == 96 {
                    // Exact 768 KiB (6 Mbit) dual-chip HuCard layout:
                    // A19=0 ($00..=$3F) maps lower 512 KiB ($00..=$3F),
                    // A19=1 ($40..=$7F) mirrors upper 256 KiB ($40..=$5F).
                    if b < 0x40 {
                        b
                    } else {
                        0x40 + (b & 0x1F)
                    }
                } else if b < self.num_banks {
                    b
                } else if self.num_banks.is_power_of_two() {
                    b & (self.num_banks - 1)
                } else {
                    b % self.num_banks
                };
                Some(mapped_bank * HUCARD_BANK_BYTES)
            }
        }
    }

    /// Reads one byte from HuCard space (`phys_addr` in `0x00_0000..=0x0F_FFFF`).
    #[inline]
    pub fn read(&self, phys_addr: u32) -> u8 {
        let bank = ((phys_addr >> 13) & 0xFF) as u8;
        let off = (phys_addr & 0x1FFF) as usize;

        if self.mapper == HuCardMapper::Populous && (0x40..=0x43).contains(&bank) {
            let ram_off = ((bank - 0x40) as usize) * HUCARD_BANK_BYTES + off;
            return self.populous_ram.get(ram_off).copied().unwrap_or(0xFF);
        }

        if self.mapper == HuCardMapper::TenNoKoeBank && (0x40..=0x43).contains(&bank) {
            let ram_off = (self.tennokoe_bank as usize) * 2048 + (off & 0x07FF);
            return self.tennokoe_ram.get(ram_off).copied().unwrap_or(0xFF);
        }

        if let Some(base) = self.map_rom_bank_offset(bank) {
            self.rom.get(base + off).copied().unwrap_or(0xFF)
        } else {
            0xFF
        }
    }

    /// Handles a write to HuCard physical space (`phys_addr` in `0x00_0000..=0x0F_FFFF`).
    /// Returns `true` if a bank switch occurred (signaling Fastmem MMU remap).
    #[inline]
    pub fn write(&mut self, phys_addr: u32, val: u8) -> bool {
        let bank = ((phys_addr >> 13) & 0xFF) as u8;
        let off = (phys_addr & 0x1FFF) as usize;

        match self.mapper {
            HuCardMapper::StreetFighter2 => {
                // Street Fighter II bank select: write to `$00_1FF0..=$00_1FF3`.
                if bank == 0x00 && (0x1FF0..=0x1FF3).contains(&off) {
                    let next = (off & 0x03) as u8;
                    if next != self.sf2_bank {
                        self.sf2_bank = next;
                        return true;
                    }
                }
                false
            }
            HuCardMapper::Populous => {
                if (0x40..=0x43).contains(&bank) {
                    let ram_off = ((bank - 0x40) as usize) * HUCARD_BANK_BYTES + off;
                    if let Some(slot) = self.populous_ram.get_mut(ram_off) {
                        *slot = val;
                    }
                }
                false
            }
            HuCardMapper::TenNoKoeBank => {
                if (0x40..=0x43).contains(&bank) {
                    if off == 0x1FFE {
                        self.tennokoe_bank = val & 0x03;
                    } else {
                        let ram_off = (self.tennokoe_bank as usize) * 2048 + (off & 0x07FF);
                        if let Some(slot) = self.tennokoe_ram.get_mut(ram_off) {
                            *slot = val;
                        }
                    }
                }
                false
            }
            HuCardMapper::Standard => false,
        }
    }

    pub fn save_state(&self) -> HuCardSaveState {
        HuCardSaveState {
            mapper: self.mapper,
            sf2_bank: self.sf2_bank,
            tennokoe_bank: self.tennokoe_bank,
            populous_ram: self.populous_ram.clone(),
            tennokoe_ram: self.tennokoe_ram.clone(),
        }
    }

    pub fn load_state(&mut self, st: &HuCardSaveState) {
        self.sf2_bank = st.sf2_bank & 0x03;
        self.tennokoe_bank = st.tennokoe_bank & 0x03;
        if self.populous_ram.len() == st.populous_ram.len() {
            self.populous_ram.copy_from_slice(&st.populous_ram);
        }
        if self.tennokoe_ram.len() == st.tennokoe_ram.len() {
            self.tennokoe_ram.copy_from_slice(&st.tennokoe_ram);
        }
    }
}

/// Returns `true` if `opcode` is a common HuC6280 reset entry instruction.
fn is_plausible_boot_opcode(op: u8) -> bool {
    matches!(
        op,
        0x78 // SEI
        | 0xD8 // CLD
        | 0xD4 // CSH
        | 0x54 // CSL
        | 0xA9 // LDA #imm
        | 0xA2 // LDX #imm
        | 0xA0 // LDY #imm
        | 0x4C // JMP abs
        | 0x53 // TAM
        | 0x64 // STZ zp
        | 0x9C // STZ abs
        | 0x62 // CLA
        | 0x82 // CLX
        | 0xC2 // CLY
        | 0x03 // ST0
        | 0x20 // JSR
    )
}

/// Clean-room heuristic detecting bit-reversed US TurboGrafx-16 HuCard dumps.
///
/// On US TG-16 HuCards, D0..D7 were reversed on the cartridge pinout. Checking the reset
/// vector at `$1FFE..=$1FFF` in bank 0 and the entry opcode cleanly distinguishes bit-swapped
/// dumps from standard PC Engine / homebrew ROMs without false positives.
fn detect_bit_swapped_rom(rom: &[u8]) -> bool {
    if rom.len() < HUCARD_BANK_BYTES {
        return false;
    }
    let raw_rst = u16::from_le_bytes([rom[0x1FFE], rom[0x1FFF]]);
    let rev_rst = u16::from_le_bytes([rom[0x1FFE].reverse_bits(), rom[0x1FFF].reverse_bits()]);

    let raw_in_bank0 = raw_rst >= 0xE000;
    let rev_in_bank0 = rev_rst >= 0xE000;

    let raw_op = rom[(raw_rst & 0x1FFF) as usize];
    let rev_op = rom[(rev_rst & 0x1FFF) as usize].reverse_bits();

    let raw_valid = raw_in_bank0 && is_plausible_boot_opcode(raw_op);
    let rev_valid = rev_in_bank0 && is_plausible_boot_opcode(rev_op);

    // Trigger bit-unswap only when raw fails validation and reversed succeeds cleanly.
    !raw_valid && rev_valid
}

/// Classifies HuCard mapper from normalized ROM size and documented header signatures.
fn detect_mapper(rom: &[u8]) -> HuCardMapper {
    // Street Fighter II' Champion Edition is > 1 MiB (specifically 2.5 MiB = 2,621,440 bytes).
    if rom.len() > 1024 * 1024 {
        return HuCardMapper::StreetFighter2;
    }
    // Populous (512 KiB) embeds ASCII "POPULOUS" in bank 0 around `$1F26`.
    if rom.len() == 512 * 1024 && rom[0x1F00..0x2000].windows(8).any(|w| w == b"POPULOUS") {
        return HuCardMapper::Populous;
    }
    // Ten no Koe Bank embeds ASCII "TEN NO KOE" / "TENNOKOE" in bank 0.
    if rom[..HUCARD_BANK_BYTES]
        .windows(8)
        .any(|w| w == b"TENNOKOE")
    {
        return HuCardMapper::TenNoKoeBank;
    }
    HuCardMapper::Standard
}
