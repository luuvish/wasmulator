// SPDX-License-Identifier: MIT
//! Clean-room SNES cartridge loader: `.smc` 512-byte copier header stripping, LoROM / HiROM /
//! ExHiROM header scoring, FastROM & region detection, full v1 coprocessor classification,
//! non-power-of-2 ROM mirroring, and battery SRAM management.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use wasmulator_core_api::{BlockStorage, CoreError};
use wasmulator_runtime_common::sha256;

use crate::profile::SnesRegion;

/// Copier header size (`.smc` / `.swc` / `.fig` 512-byte header prefix).
pub const COPIER_HEADER_BYTES: usize = 512;
/// Minimum valid SNES ROM payload size (32 KiB for a single LoROM bank with header at `$7FC0`).
pub const MIN_SNES_ROM_BYTES: usize = 0x8000;

/// Detected SNES ROM address-bus mapping mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MappingMode {
    /// Mode 20 / LoROM: 32 KiB ROM chunks mapped at `$8000..=$FFFF` (`$7FC0` header).
    #[default]
    LoRom,
    /// Mode 21 / HiROM: 64 KiB linear ROM banks (`$FFC0` header).
    HiRom,
    /// Mode 25 / ExHiROM: up to 8 MiB ROM (`$40FFC0` header mapped at `$00:FFC0`).
    ExHiRom,
}

impl MappingMode {
    /// Byte offset inside the stripped ROM image where this mapping's internal header lives.
    #[inline]
    pub const fn header_offset(self) -> usize {
        match self {
            Self::LoRom => 0x00_7FC0,
            Self::HiRom => 0x00_FFC0,
            Self::ExHiRom => 0x40_FFC0,
        }
    }
}

/// Detected cartridge enhancement coprocessor.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CoprocessorKind {
    #[default]
    None,
    Dsp1,
    Dsp1B,
    Dsp2,
    Dsp3,
    Dsp4,
    SuperFx1,
    SuperFx2,
    Sa1,
    Cx4,
    Sdd1,
    Obc1,
    /// Explicitly deferred v2 enhancement chips (`"SPC7110"`, `"ST010"`, `"ST018"`, `"SGB"`, `"S-RTC"`).
    UnsupportedV2(&'static str),
}

impl CoprocessorKind {
    /// Returns `true` if this coprocessor is supported in Phase 3 v1 (or no coprocessor).
    #[inline]
    pub const fn is_supported_v1(self) -> bool {
        !matches!(self, Self::UnsupportedV2(_))
    }

    /// Canonical short name for UI/debug output.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Dsp1 => "DSP-1",
            Self::Dsp1B => "DSP-1B",
            Self::Dsp2 => "DSP-2",
            Self::Dsp3 => "DSP-3",
            Self::Dsp4 => "DSP-4",
            Self::SuperFx1 => "SuperFX (GSU-1)",
            Self::SuperFx2 => "SuperFX 2 (GSU-2)",
            Self::Sa1 => "SA-1",
            Self::Cx4 => "Cx4",
            Self::Sdd1 => "S-DD1",
            Self::Obc1 => "OBC1",
            Self::UnsupportedV2(tag) => tag,
        }
    }
}

impl Serialize for CoprocessorKind {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let (tag, label): (u8, &str) = match *self {
            Self::None => (0, ""),
            Self::Dsp1 => (1, ""),
            Self::Dsp1B => (2, ""),
            Self::Dsp2 => (3, ""),
            Self::Dsp3 => (4, ""),
            Self::Dsp4 => (5, ""),
            Self::SuperFx1 => (6, ""),
            Self::SuperFx2 => (7, ""),
            Self::Sa1 => (8, ""),
            Self::Cx4 => (9, ""),
            Self::Sdd1 => (10, ""),
            Self::Obc1 => (11, ""),
            Self::UnsupportedV2(name) => (12, name),
        };
        (tag, label).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CoprocessorKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (tag, label): (u8, String) = Deserialize::deserialize(deserializer)?;
        Ok(match tag {
            0 => Self::None,
            1 => Self::Dsp1,
            2 => Self::Dsp1B,
            3 => Self::Dsp2,
            4 => Self::Dsp3,
            5 => Self::Dsp4,
            6 => Self::SuperFx1,
            7 => Self::SuperFx2,
            8 => Self::Sa1,
            9 => Self::Cx4,
            10 => Self::Sdd1,
            11 => Self::Obc1,
            12 => {
                let static_name: &'static str = match label.as_str() {
                    "SPC7110" => "SPC7110",
                    "ST010" => "ST010",
                    "ST011" => "ST011",
                    "ST018" => "ST018",
                    "SGB" => "SGB",
                    "S-RTC" => "S-RTC",
                    _ => "UnsupportedV2",
                };
                Self::UnsupportedV2(static_name)
            }
            _ => Self::None,
        })
    }
}

/// Parsed internal SNES cartridge header metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeHeader {
    pub title: String,
    pub game_code: [u8; 4],
    pub mapping: MappingMode,
    pub fast_rom: bool,
    pub map_mode_byte: u8,
    pub chipset_byte: u8,
    pub rom_size_byte: u8,
    pub sram_size_byte: u8,
    pub expansion_ram_byte: u8,
    pub country_code: u8,
    pub developer_id: u8,
    pub version: u8,
    pub checksum_complement: u16,
    pub checksum: u16,
    pub reset_vector: u16,
    pub region: SnesRegion,
    pub coprocessor: CoprocessorKind,
    pub has_battery: bool,
    pub sram_bytes: usize,
    pub expansion_ram_bytes: usize,
    pub has_copier_header: bool,
    pub header_score: i32,
}

/// Computes the exact SNES hardware ROM checksum (summing bytes across mirrored non-power-of-2
/// ROM images into a 16-bit unsigned accumulator).
pub fn compute_snes_checksum(rom: &[u8]) -> u16 {
    if rom.is_empty() {
        return 0;
    }
    if rom.len().is_power_of_two() {
        let mut sum = 0u32;
        for &b in rom {
            sum = sum.wrapping_add(u32::from(b));
        }
        return (sum & 0xFFFF) as u16;
    }
    let high_pow2 = 1usize << (usize::BITS - 1 - rom.len().leading_zeros());
    let rem = &rom[high_pow2..];
    let mut sum = 0u32;
    for &b in &rom[..high_pow2] {
        sum = sum.wrapping_add(u32::from(b));
    }
    if !rem.is_empty() {
        let mut rem_sum = 0u32;
        for &b in rem {
            rem_sum = rem_sum.wrapping_add(u32::from(b));
        }
        // Standard SNES checksum repeats the remainder block until filling `high_pow2`.
        let repeat = (high_pow2 / rem.len()).max(1);
        sum = sum.wrapping_add(rem_sum.wrapping_mul(repeat as u32));
    }
    (sum & 0xFFFF) as u16
}

/// Mirrors a linear ROM byte offset into any power-of-2 or non-power-of-2 ROM length
/// matching real SNES cartridge address-line decoding (e.g., 1.5 MiB, 2.5 MiB, 3 MiB, 6 MiB).
#[inline]
pub fn mirror_rom_offset(offset: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    if len.is_power_of_two() {
        return offset & (len - 1);
    }
    let mut base = 0usize;
    let mut rem_len = len;
    let mut off = offset;
    while rem_len > 0 {
        let high_pow2 = 1usize << (usize::BITS - 1 - rem_len.leading_zeros());
        if rem_len == high_pow2 {
            return base + (off & (high_pow2 - 1));
        }
        let next_pow2 = high_pow2 << 1;
        off &= next_pow2 - 1;
        if off < high_pow2 {
            return base + off;
        }
        base += high_pow2;
        off -= high_pow2;
        rem_len -= high_pow2;
    }
    0
}

/// Maps SNES header country code (`$FFD9`) to NTSC or PAL video timing.
#[inline]
pub const fn region_from_country_code(country: u8) -> SnesRegion {
    match country {
        // Japan (0), North America (1), South Korea (13), Canada (15), Brazil (16)
        0x00 | 0x01 | 0x0D | 0x0F | 0x10 => SnesRegion::Ntsc,
        // Europe / PAL territories (2..=12, 14, 17)
        0x02..=0x0C | 0x0E | 0x11 => SnesRegion::Pal,
        _ => SnesRegion::Ntsc,
    }
}

/// Strips an optional 512-byte `.smc` copier header if present.
///
/// Returns `(rom_slice, has_copier_header)`.
pub fn strip_copier_header(raw: &[u8]) -> Result<(&[u8], bool), CoreError> {
    if raw.len() >= MIN_SNES_ROM_BYTES + COPIER_HEADER_BYTES && (raw.len() & 0x3FF) == 0x200 {
        Ok((&raw[COPIER_HEADER_BYTES..], true))
    } else if raw.len() >= MIN_SNES_ROM_BYTES {
        Ok((raw, false))
    } else {
        Err(CoreError::InvalidMedia(format!(
            "SNES ROM too small: {} bytes (minimum {} bytes)",
            raw.len(),
            MIN_SNES_ROM_BYTES
        )))
    }
}

fn decode_title(raw: &[u8]) -> String {
    let mut s = String::with_capacity(21);
    for &b in raw {
        if (0x20..=0x7E).contains(&b) {
            s.push(b as char);
        } else if b == 0 {
            break;
        }
    }
    s.trim_end().to_string()
}

fn score_candidate(rom: &[u8], mapping: MappingMode, computed_checksum: u16) -> Option<i32> {
    let base = mapping.header_offset();
    if base + 0x40 > rom.len() {
        return None;
    }
    let h = &rom[base..base + 0x40];
    let mut score = 0i32;

    let map_mode = h[0x15];
    let chipset = h[0x16];
    let rom_size = h[0x17];
    let sram_size = h[0x18];
    let country = h[0x19];
    let dev_id = h[0x1A];
    let complement = u16::from_le_bytes([h[0x1C], h[0x1D]]);
    let checksum = u16::from_le_bytes([h[0x1E], h[0x1F]]);
    let reset_vec = u16::from_le_bytes([h[0x3C], h[0x3D]]);

    // 1. Reset vector must point into bank $00 ROM space ($8000..=$FFFF).
    if reset_vec < 0x8000 {
        score -= 20;
    } else {
        score += 4;
        let reset_rom_off = match mapping {
            MappingMode::LoRom => usize::from(reset_vec & 0x7FFF),
            MappingMode::HiRom => usize::from(reset_vec),
            MappingMode::ExHiRom => 0x40_0000 | usize::from(reset_vec),
        };
        let opcode = rom[mirror_rom_offset(reset_rom_off, rom.len())];
        match opcode {
            // Very common SNES reset prologues: SEI, CLC, REP, SEP, STZ, JMP, JML
            0x78 | 0x18 => score += 8,
            0xC2 | 0xE2 | 0x9C | 0x4C | 0x5C | 0x20 | 0x22 | 0xA9 | 0xA2 | 0xA0 | 0xAD | 0xAF => {
                score += 4;
            }
            // Unlikely reset instructions: BRK, COP, WDM, STP, $FF
            0x00 | 0x02 | 0x42 | 0xDB | 0xFF => score -= 8,
            _ => {}
        }
    }

    // 2. Checksum and bitwise complement verification.
    if (checksum ^ complement) == 0xFFFF && checksum != 0x0000 && checksum != 0xFFFF {
        score += 8;
        if checksum == computed_checksum {
            score += 8;
        }
    } else if checksum.wrapping_add(complement) == 0xFFFF {
        score += 4;
    }

    // 3. Map mode byte ($FFD5) matching the candidate offset.
    let mode_base = map_mode & 0xEF; // Ignore FastROM bit 4.
    match mapping {
        MappingMode::LoRom => {
            if matches!(mode_base, 0x20 | 0x22 | 0x23) {
                score += 8;
            } else if (map_mode & 0xE1) == 0x20 {
                score += 4;
            } else {
                score -= 2;
            }
        }
        MappingMode::HiRom => {
            if matches!(mode_base, 0x21 | 0x2A) {
                score += 8;
            } else if (map_mode & 0xE1) == 0x21 {
                score += 4;
            } else {
                score -= 2;
            }
        }
        MappingMode::ExHiRom => {
            if mode_base == 0x25 {
                score += 10;
                if rom.len() > 0x40_0000 {
                    score += 4;
                }
            } else {
                score -= 6;
            }
        }
    }

    // 4. ASCII / half-width Shift-JIS title plausibility.
    let printable_count = h[0x00..0x15]
        .iter()
        .filter(|&&b| (0x20..=0x7E).contains(&b) || (0xA1..=0xDF).contains(&b))
        .count();
    if printable_count == 21 {
        score += 4;
    } else if printable_count >= 16 {
        score += 2;
    } else if printable_count < 6 {
        score -= 4;
    }

    // 5. ROM / SRAM size / country / chipset sanity.
    if (0x05..=0x0D).contains(&rom_size) {
        score += 2;
        let expected_bytes = 1024usize << rom_size;
        if expected_bytes >= rom.len() / 2 && expected_bytes <= rom.len().saturating_mul(2) {
            score += 2;
        }
    } else if rom_size > 0x0F {
        score -= 4;
    }

    if sram_size <= 0x08 {
        score += 2;
    } else if sram_size > 0x0A {
        score -= 4;
    }

    if country <= 0x14 {
        score += 2;
    }
    if (chipset & 0x0F) <= 0x06 || chipset == 0x1A {
        score += 2;
    }
    if dev_id == 0x33 {
        score += 2;
    }

    Some(score)
}

fn contains_ascii_ci(haystack: &str, needle: &str) -> bool {
    haystack
        .to_ascii_uppercase()
        .contains(&needle.to_ascii_uppercase())
}

struct CoprocProbe<'a> {
    rom_len: usize,
    map_mode: u8,
    chipset: u8,
    dev_id: u8,
    sub_type: u8,
    exp_ram_bytes: usize,
    title: &'a str,
    game_code: &'a [u8; 4],
}

fn detect_coprocessor(p: &CoprocProbe<'_>) -> CoprocessorKind {
    let mode_base = p.map_mode & 0xEF;
    let hi = p.chipset >> 4;
    let lo = p.chipset & 0x0F;

    // Map-mode-specific chips first (SPC7110, S-DD1, SA-1).
    if mode_base == 0x2A {
        return CoprocessorKind::UnsupportedV2("SPC7110");
    }
    if mode_base == 0x22 || (hi == 0x04 && (3..=6).contains(&lo)) {
        return CoprocessorKind::Sdd1;
    }
    if mode_base == 0x23 || (hi == 0x03 && (2..=6).contains(&lo)) {
        return CoprocessorKind::Sa1;
    }

    // SuperFX / GSU uses chipset $13, $14, $15, or $1A (GSU-2 with battery RAM).
    if hi == 0x01 && ((3..=6).contains(&lo) || p.chipset == 0x1A) {
        let is_fx2 = p.chipset == 0x1A
            || p.rom_len > 1024 * 1024
            || p.exp_ram_bytes >= 64 * 1024
            || contains_ascii_ci(p.title, "SFX2")
            || contains_ascii_ci(p.title, "GSU2")
            || contains_ascii_ci(p.title, "SUPERFX2");
        return if is_fx2 {
            CoprocessorKind::SuperFx2
        } else {
            CoprocessorKind::SuperFx1
        };
    }

    // Standard cartridges without enhancement chip (lo in 0..=2).
    if lo < 3 {
        return CoprocessorKind::None;
    }

    match hi {
        // NEC uPD77C25 math/projection/logic DSP family (DSP-1 / 1B / 2 / 3 / 4).
        0x00 => {
            if p.dev_id == 0x33 {
                match p.sub_type {
                    0x01 => return CoprocessorKind::Dsp1B,
                    0x02 => return CoprocessorKind::Dsp2,
                    0x03 => return CoprocessorKind::Dsp3,
                    0x04 => return CoprocessorKind::Dsp4,
                    _ => {}
                }
            }
            if contains_ascii_ci(p.title, "DSP-1B")
                || contains_ascii_ci(p.title, "DSP1B")
                || contains_ascii_ci(p.title, "BALLZ 3D")
            {
                CoprocessorKind::Dsp1B
            } else if contains_ascii_ci(p.title, "DSP-2")
                || contains_ascii_ci(p.title, "DSP2")
                || contains_ascii_ci(p.title, "DUNGEON MASTER")
            {
                CoprocessorKind::Dsp2
            } else if contains_ascii_ci(p.title, "DSP-3")
                || contains_ascii_ci(p.title, "DSP3")
                || contains_ascii_ci(p.title, "SD GUNDAM GX")
            {
                CoprocessorKind::Dsp3
            } else if contains_ascii_ci(p.title, "DSP-4")
                || contains_ascii_ci(p.title, "DSP4")
                || contains_ascii_ci(p.title, "TOP GEAR 3000")
                || contains_ascii_ci(p.title, "TG 3000")
                || &p.game_code[0..3] == b"A39"
            {
                CoprocessorKind::Dsp4
            } else {
                CoprocessorKind::Dsp1
            }
        }
        // OBC1 sprite OAM helper ASIC.
        0x02 => CoprocessorKind::Obc1,
        // S-RTC (real-time clock).
        0x05 => CoprocessorKind::UnsupportedV2("S-RTC"),
        // Super Game Boy / Other expansion.
        0x0E => CoprocessorKind::UnsupportedV2("SGB"),
        // Custom coprocessor identified via extended sub-type byte at header_base - 1.
        0x0F => match p.sub_type {
            0x10 => CoprocessorKind::Cx4,
            0x00 => CoprocessorKind::UnsupportedV2("SPC7110"),
            0x01 => CoprocessorKind::UnsupportedV2("ST010"),
            0x02 => CoprocessorKind::UnsupportedV2("ST018"),
            _ => CoprocessorKind::UnsupportedV2("Custom"),
        },
        _ => CoprocessorKind::None,
    }
}

fn parse_header_at(
    rom: &[u8],
    mapping: MappingMode,
    has_copier_header: bool,
    score: i32,
) -> CartridgeHeader {
    let base = mapping.header_offset();
    let h = &rom[base..base + 0x40];

    let title = decode_title(&h[0x00..0x15]);
    let map_mode_byte = h[0x15];
    let fast_rom = (map_mode_byte & 0x10) != 0;
    let chipset_byte = h[0x16];
    let rom_size_byte = h[0x17];
    let sram_size_byte = h[0x18];
    let country_code = h[0x19];
    let developer_id = h[0x1A];
    let version = h[0x1B];
    let checksum_complement = u16::from_le_bytes([h[0x1C], h[0x1D]]);
    let checksum = u16::from_le_bytes([h[0x1E], h[0x1F]]);
    let reset_vector = u16::from_le_bytes([h[0x3C], h[0x3D]]);

    // Extended header resides 16 bytes immediately preceding `$7FC0`/`$FFC0`/`$40FFC0`.
    let (game_code, expansion_ram_byte, sub_type) = if base >= 0x10 {
        let ext = &rom[base - 0x10..base];
        let mut code = [0u8; 4];
        code.copy_from_slice(&ext[2..6]);
        (code, ext[0x0D], ext[0x0F])
    } else {
        ([0u8; 4], 0, 0)
    };

    let sram_bytes = if sram_size_byte == 0 || sram_size_byte > 8 {
        0
    } else {
        1024usize << sram_size_byte
    };

    let expansion_ram_bytes = if developer_id == 0x33 && (1..=8).contains(&expansion_ram_byte) {
        1024usize << expansion_ram_byte
    } else {
        0
    };

    let coprocessor = detect_coprocessor(&CoprocProbe {
        rom_len: rom.len(),
        map_mode: map_mode_byte,
        chipset: chipset_byte,
        dev_id: developer_id,
        sub_type,
        exp_ram_bytes: expansion_ram_bytes,
        title: &title,
        game_code: &game_code,
    });

    // Battery flag per SNES chipset byte: low nibble 2, 5, 6, or SuperFX2 $1A.
    let lo = chipset_byte & 0x0F;
    let has_battery = matches!(lo, 2 | 5 | 6) || chipset_byte == 0x1A;

    // For SuperFX/SA-1 carts that allocate BW-RAM / GSU-RAM in expansion_ram_byte when sram_bytes == 0.
    let effective_sram_bytes = if sram_bytes > 0 {
        sram_bytes
    } else if expansion_ram_bytes > 0 && has_battery {
        expansion_ram_bytes
    } else if matches!(
        coprocessor,
        CoprocessorKind::SuperFx1 | CoprocessorKind::SuperFx2
    ) && matches!(chipset_byte, 0x14 | 0x15 | 0x1A)
    {
        if coprocessor == CoprocessorKind::SuperFx2 {
            64 * 1024
        } else {
            32 * 1024
        }
    } else {
        0
    };

    CartridgeHeader {
        title,
        game_code,
        mapping,
        fast_rom,
        map_mode_byte,
        chipset_byte,
        rom_size_byte,
        sram_size_byte,
        expansion_ram_byte,
        country_code,
        developer_id,
        version,
        checksum_complement,
        checksum,
        reset_vector,
        region: region_from_country_code(country_code),
        coprocessor,
        has_battery,
        sram_bytes: effective_sram_bytes,
        expansion_ram_bytes,
        has_copier_header,
        header_score: score,
    }
}

/// Loaded SNES cartridge image with parsed metadata, mirrored ROM accessors, and battery SRAM.
#[derive(Clone, Debug)]
pub struct Cartridge {
    pub header: CartridgeHeader,
    rom: Vec<u8>,
    sram: Vec<u8>,
    sram_dirty: bool,
    fingerprint: [u8; 32],
}

impl Cartridge {
    /// Parses a `.sfc` or `.smc` SNES ROM image from raw bytes.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, CoreError> {
        let (rom_slice, has_copier_header) = strip_copier_header(raw)?;
        let computed_checksum = compute_snes_checksum(rom_slice);

        let candidates = [MappingMode::LoRom, MappingMode::HiRom, MappingMode::ExHiRom];
        let mut best: Option<(MappingMode, i32)> = None;
        for mapping in candidates {
            if let Some(score) = score_candidate(rom_slice, mapping, computed_checksum) {
                match best {
                    None => best = Some((mapping, score)),
                    Some((_, best_score)) if score > best_score => best = Some((mapping, score)),
                    _ => {}
                }
            }
        }

        let (mapping, score) = best.ok_or_else(|| {
            CoreError::InvalidMedia(String::from("unable to locate valid SNES ROM header"))
        })?;
        let header = parse_header_at(rom_slice, mapping, has_copier_header, score);
        let fingerprint = sha256(rom_slice);
        let sram = vec![0u8; header.sram_bytes];

        Ok(Self {
            header,
            rom: rom_slice.to_vec(),
            sram,
            sram_dirty: false,
            fingerprint,
        })
    }

    /// Reads and parses a SNES cartridge from a synchronous [`BlockStorage`].
    pub fn from_storage(storage: &mut dyn BlockStorage) -> Result<Self, CoreError> {
        let raw = storage.read_all()?;
        Self::from_bytes(&raw)
    }

    /// Returns the SHA-256 fingerprint of the stripped ROM payload (`.smc` header excluded).
    #[inline]
    pub const fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    /// Returns the raw stripped ROM slice.
    #[inline]
    pub fn rom(&self) -> &[u8] {
        &self.rom
    }

    /// Reads a ROM byte using the cartridge's detected mapping mode.
    #[inline]
    pub fn read_rom(&self, bank: u8, addr: u16) -> u8 {
        match self.header.mapping {
            MappingMode::LoRom => self.read_rom_lorom(bank, addr),
            MappingMode::HiRom => self.read_rom_hirom(bank, addr),
            MappingMode::ExHiRom => self.read_rom_exhirom(bank, addr),
        }
    }

    /// Reads a byte using SNES **LoROM** addressing (`A15` omitted; 32 KiB per bank).
    #[inline]
    pub fn read_rom_lorom(&self, bank: u8, addr: u16) -> u8 {
        let linear = (usize::from(bank & 0x7F) << 15) | usize::from(addr & 0x7FFF);
        self.rom[mirror_rom_offset(linear, self.rom.len())]
    }

    /// Reads a byte using SNES **HiROM** addressing (64 KiB linear banks).
    #[inline]
    pub fn read_rom_hirom(&self, bank: u8, addr: u16) -> u8 {
        let linear = (usize::from(bank & 0x3F) << 16) | usize::from(addr);
        self.rom[mirror_rom_offset(linear, self.rom.len())]
    }

    /// Reads a byte using SNES **ExHiROM** addressing:
    /// - Banks `$80..=$FF` (`bit 7 = 1`) map the lower 4 MiB (`0x00_0000..=0x3F_FFFF`).
    /// - Banks `$00..=$7D` (`bit 7 = 0`) map the upper 4 MiB (`0x40_0000..=0x7F_FFFF`), placing
    ///   file offset `$40FFC0` at `$00:FFC0`.
    #[inline]
    pub fn read_rom_exhirom(&self, bank: u8, addr: u16) -> u8 {
        let a22 = usize::from((bank & 0x80) == 0) << 22;
        let linear = a22 | (usize::from(bank & 0x3F) << 16) | usize::from(addr);
        self.rom[mirror_rom_offset(linear, self.rom.len())]
    }

    /// Returns an immutable slice of cartridge SRAM (empty if the cartridge has no SRAM).
    #[inline]
    pub fn sram(&self) -> &[u8] {
        &self.sram
    }

    /// Returns a mutable slice of cartridge SRAM and marks SRAM dirty.
    #[inline]
    pub fn sram_mut(&mut self) -> &mut [u8] {
        if !self.sram.is_empty() {
            self.sram_dirty = true;
        }
        &mut self.sram
    }

    /// Reads a byte from cartridge SRAM with hardware address mirroring (`0xFF` if no SRAM).
    #[inline]
    pub fn read_sram(&self, offset: usize) -> u8 {
        if self.sram.is_empty() {
            0xFF
        } else {
            self.sram[offset % self.sram.len()]
        }
    }

    /// Writes a byte to cartridge SRAM with hardware address mirroring and marks SRAM dirty.
    #[inline]
    pub fn write_sram(&mut self, offset: usize, val: u8) {
        if !self.sram.is_empty() {
            let idx = offset % self.sram.len();
            if self.sram[idx] != val {
                self.sram[idx] = val;
                self.sram_dirty = true;
            }
        }
    }

    /// Returns `true` if SRAM has been written since load or the last flush.
    #[inline]
    pub const fn sram_dirty(&self) -> bool {
        self.sram_dirty
    }

    /// Clears the SRAM dirty flag after persisting to host storage.
    #[inline]
    pub fn clear_sram_dirty(&mut self) {
        self.sram_dirty = false;
    }

    /// Loads saved SRAM bytes (e.g., `.srm`/`.sav` or SaveState `CART_SRAM`) into cartridge SRAM.
    pub fn load_sram(&mut self, data: &[u8]) {
        if self.sram.is_empty() {
            return;
        }
        self.sram.fill(0);
        let len = data.len().min(self.sram.len());
        self.sram[..len].copy_from_slice(&data[..len]);
        self.sram_dirty = false;
    }

    /// Exports a copy of the current cartridge SRAM buffer.
    pub fn export_sram(&self) -> Vec<u8> {
        self.sram.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRomSpec<'a> {
        size: usize,
        mapping: MappingMode,
        title: &'a str,
        map_mode: u8,
        chipset: u8,
        sram_size_byte: u8,
        country: u8,
        dev_id: u8,
        sub_type: u8,
        exp_ram_byte: u8,
        game_code: [u8; 4],
    }

    /// Synthesizes a clean-room test SNES ROM with an authentic internal header and valid checksum.
    fn make_test_rom(spec: &TestRomSpec<'_>) -> Vec<u8> {
        let mut rom = vec![0xEAu8; spec.size]; // NOP fill
        let base = spec.mapping.header_offset();

        // Extended header bytes (base - 16 .. base)
        if base >= 0x10 {
            rom[base - 0x0E..base - 0x0A].copy_from_slice(&spec.game_code);
            rom[base - 0x03] = spec.exp_ram_byte;
            rom[base - 0x01] = spec.sub_type;
        }

        // Standard header title (21 bytes space-padded)
        rom[base..base + 21].fill(b' ');
        let tbytes = spec.title.as_bytes();
        let tlen = tbytes.len().min(21);
        rom[base..base + tlen].copy_from_slice(&tbytes[..tlen]);

        rom[base + 0x15] = spec.map_mode;
        rom[base + 0x16] = spec.chipset;
        let rom_size_pow = ((spec.size / 1024).next_power_of_two().trailing_zeros()) as u8;
        rom[base + 0x17] = rom_size_pow;
        rom[base + 0x18] = spec.sram_size_byte;
        rom[base + 0x19] = spec.country;
        rom[base + 0x1A] = spec.dev_id;
        rom[base + 0x1B] = 0x00;

        // Reset vector pointing to $8000 with SEI ($78)
        let reset_vec = 0x8000u16;
        rom[base + 0x3C..base + 0x3E].copy_from_slice(&reset_vec.to_le_bytes());
        let reset_off = match spec.mapping {
            MappingMode::LoRom => 0x0000,
            MappingMode::HiRom => 0x8000,
            MappingMode::ExHiRom => 0x40_8000,
        };
        rom[reset_off] = 0x78; // SEI

        // Zero checksum fields before computing exact checksum + complement.
        rom[base + 0x1C] = 0xFF;
        rom[base + 0x1D] = 0xFF;
        rom[base + 0x1E] = 0x00;
        rom[base + 0x1F] = 0x00;
        let checksum = compute_snes_checksum(&rom);
        let complement = !checksum;
        rom[base + 0x1C..base + 0x1E].copy_from_slice(&complement.to_le_bytes());
        rom[base + 0x1E..base + 0x20].copy_from_slice(&checksum.to_le_bytes());
        rom
    }

    #[test]
    fn copier_header_strip_and_fingerprint_parity() {
        let sfc = make_test_rom(&TestRomSpec {
            size: 64 * 1024,
            mapping: MappingMode::LoRom,
            title: "LOROM FAST TEST",
            map_mode: 0x30,       // Fast LoROM
            chipset: 0x02,        // ROM + RAM + Battery
            sram_size_byte: 0x03, // 8 KiB SRAM
            country: 0x01,        // North America (NTSC)
            dev_id: 0x33,
            sub_type: 0x00,
            exp_ram_byte: 0x00,
            game_code: *b"TEST",
        });
        let mut smc = vec![0u8; COPIER_HEADER_BYTES];
        smc.extend_from_slice(&sfc);

        let c_sfc = Cartridge::from_bytes(&sfc).unwrap();
        let c_smc = Cartridge::from_bytes(&smc).unwrap();

        assert!(!c_sfc.header.has_copier_header);
        assert!(c_smc.header.has_copier_header);
        assert_eq!(c_sfc.fingerprint(), c_smc.fingerprint());
        assert_eq!(c_sfc.header.mapping, MappingMode::LoRom);
        assert!(c_sfc.header.fast_rom);
        assert_eq!(c_sfc.header.region, SnesRegion::Ntsc);
        assert_eq!(c_sfc.header.sram_bytes, 8192);
        assert!(c_sfc.header.has_battery);
        assert_eq!(c_sfc.header.coprocessor, CoprocessorKind::None);
    }

    #[test]
    fn auto_detect_lorom_hirom_exhirom_and_pal() {
        let hirom = make_test_rom(&TestRomSpec {
            size: 128 * 1024,
            mapping: MappingMode::HiRom,
            title: "HIROM PAL TEST",
            map_mode: 0x21, // Slow HiROM
            chipset: 0x02,
            sram_size_byte: 0x03,
            country: 0x02, // Europe (PAL)
            dev_id: 0x01,
            sub_type: 0x00,
            exp_ram_byte: 0x00,
            game_code: *b"0000",
        });
        let c_hi = Cartridge::from_bytes(&hirom).unwrap();
        assert_eq!(c_hi.header.mapping, MappingMode::HiRom);
        assert!(!c_hi.header.fast_rom);
        assert_eq!(c_hi.header.region, SnesRegion::Pal);

        // 6 MiB ExHiROM (non-power-of-2!)
        let mut exhi = make_test_rom(&TestRomSpec {
            size: 6 * 1024 * 1024,
            mapping: MappingMode::ExHiRom,
            title: "EXHIROM 6MB TEST",
            map_mode: 0x35, // Fast ExHiROM
            chipset: 0x02,
            sram_size_byte: 0x03,
            country: 0x00, // Japan (NTSC)
            dev_id: 0x33,
            sub_type: 0x00,
            exp_ram_byte: 0x00,
            game_code: *b"EXHI",
        });
        exhi[0x00_0005] = 0xAA; // Lower 4 MiB byte
        exhi[0x40_0005] = 0xBB; // Upper 2 MiB byte
        let c_ex = Cartridge::from_bytes(&exhi).unwrap();
        assert_eq!(c_ex.header.mapping, MappingMode::ExHiRom);
        assert!(c_ex.header.fast_rom);
        assert_eq!(c_ex.read_rom_exhirom(0xC0, 0x0005), 0xAA);
        assert_eq!(c_ex.read_rom_exhirom(0x40, 0x0005), 0xBB);
        // Mirroring inside upper 2 MiB (bank $60 mirrors $40 in 6 MiB ROM)
        assert_eq!(c_ex.read_rom_exhirom(0x60, 0x0005), 0xBB);
    }

    #[test]
    fn non_power_of_two_rom_mirroring() {
        // 3 MiB = 2 MiB + 1 MiB -> offsets in [3 MiB..4 MiB) mirror [2 MiB..3 MiB)
        let len_3m = 3 * 1024 * 1024;
        assert_eq!(mirror_rom_offset(0x05_1234, len_3m), 0x05_1234);
        assert_eq!(mirror_rom_offset(0x25_1234, len_3m), 0x25_1234);
        assert_eq!(mirror_rom_offset(0x35_1234, len_3m), 0x25_1234);
        assert_eq!(mirror_rom_offset(0x45_1234, len_3m), 0x05_1234);

        // 1.5 MiB = 1 MiB + 512 KiB -> [1.5 MiB..2 MiB) mirrors [1 MiB..1.5 MiB)
        let len_1_5m = 0x18_0000;
        assert_eq!(mirror_rom_offset(0x19_0001, len_1_5m), 0x11_0001);
        assert_eq!(mirror_rom_offset(0x01_0001, len_1_5m), 0x01_0001);
    }

    #[test]
    fn detect_all_coprocessors_and_v2_deferrals() {
        struct Case<'a> {
            spec: TestRomSpec<'a>,
            expected: CoprocessorKind,
        }
        let mk =
            |title, mapping, size, map_mode, chipset, dev_id, sub_type, game_code, expected| Case {
                spec: TestRomSpec {
                    size,
                    mapping,
                    title,
                    map_mode,
                    chipset,
                    sram_size_byte: 0x03,
                    country: 0x01,
                    dev_id,
                    sub_type,
                    exp_ram_byte: 0x05,
                    game_code,
                },
                expected,
            };

        let cases = [
            mk(
                "DSP1 CART",
                MappingMode::LoRom,
                0x10000,
                0x20,
                0x03,
                0x01,
                0x00,
                *b"0000",
                CoprocessorKind::Dsp1,
            ),
            mk(
                "BALLZ 3D",
                MappingMode::LoRom,
                0x10000,
                0x20,
                0x03,
                0x33,
                0x01,
                *b"AB3E",
                CoprocessorKind::Dsp1B,
            ),
            mk(
                "DUNGEON MASTER",
                MappingMode::LoRom,
                0x10000,
                0x20,
                0x05,
                0x01,
                0x00,
                *b"0000",
                CoprocessorKind::Dsp2,
            ),
            mk(
                "SD GUNDAM GX",
                MappingMode::LoRom,
                0x10000,
                0x20,
                0x05,
                0x01,
                0x00,
                *b"0000",
                CoprocessorKind::Dsp3,
            ),
            mk(
                "TOP GEAR 3000",
                MappingMode::LoRom,
                0x10000,
                0x20,
                0x03,
                0x33,
                0x00,
                *b"A39E",
                CoprocessorKind::Dsp4,
            ),
            mk(
                "SFX1 TEST",
                MappingMode::LoRom,
                0x80000,
                0x20,
                0x14,
                0x33,
                0x00,
                *b"SFX1",
                CoprocessorKind::SuperFx1,
            ),
            mk(
                "SFX2 TEST",
                MappingMode::LoRom,
                0x200000,
                0x20,
                0x1A,
                0x33,
                0x00,
                *b"SFX2",
                CoprocessorKind::SuperFx2,
            ),
            mk(
                "SA1 TEST",
                MappingMode::LoRom,
                0x10000,
                0x23,
                0x35,
                0x33,
                0x00,
                *b"SA1T",
                CoprocessorKind::Sa1,
            ),
            mk(
                "CX4 TEST",
                MappingMode::LoRom,
                0x10000,
                0x20,
                0xF3,
                0x33,
                0x10,
                *b"CX4T",
                CoprocessorKind::Cx4,
            ),
            mk(
                "SDD1 TEST",
                MappingMode::LoRom,
                0x10000,
                0x32,
                0x45,
                0x33,
                0x00,
                *b"SDD1",
                CoprocessorKind::Sdd1,
            ),
            mk(
                "OBC1 TEST",
                MappingMode::LoRom,
                0x10000,
                0x20,
                0x25,
                0x33,
                0x00,
                *b"OBC1",
                CoprocessorKind::Obc1,
            ),
            mk(
                "SPC7110 TEST",
                MappingMode::HiRom,
                0x20000,
                0x3A,
                0xF5,
                0x33,
                0x00,
                *b"7110",
                CoprocessorKind::UnsupportedV2("SPC7110"),
            ),
            mk(
                "ST010 TEST",
                MappingMode::LoRom,
                0x10000,
                0x30,
                0xF6,
                0x33,
                0x01,
                *b"ST10",
                CoprocessorKind::UnsupportedV2("ST010"),
            ),
            mk(
                "SGB TEST",
                MappingMode::LoRom,
                0x10000,
                0x20,
                0xE3,
                0x33,
                0x00,
                *b"SGB1",
                CoprocessorKind::UnsupportedV2("SGB"),
            ),
        ];

        for case in &cases {
            let rom = make_test_rom(&case.spec);
            let cart = Cartridge::from_bytes(&rom).unwrap();
            assert_eq!(
                cart.header.coprocessor, case.expected,
                "mismatch for {}",
                case.spec.title
            );
            // Verify CoprocessorKind serde round-trip
            let enc = postcard::to_allocvec(&cart.header.coprocessor).unwrap();
            let dec: CoprocessorKind = postcard::from_bytes(&enc).unwrap();
            assert_eq!(dec, case.expected);
        }
    }

    #[test]
    fn sram_read_write_dirty_and_export() {
        let rom = make_test_rom(&TestRomSpec {
            size: 64 * 1024,
            mapping: MappingMode::LoRom,
            title: "SRAM TEST",
            map_mode: 0x20,
            chipset: 0x02,
            sram_size_byte: 0x01, // 2 KiB SRAM
            country: 0x01,
            dev_id: 0x01,
            sub_type: 0x00,
            exp_ram_byte: 0x00,
            game_code: *b"0000",
        });
        let mut cart = Cartridge::from_bytes(&rom).unwrap();
        assert_eq!(cart.sram().len(), 2048);
        assert!(!cart.sram_dirty());

        cart.write_sram(0x10, 0x5A);
        assert!(cart.sram_dirty());
        assert_eq!(cart.read_sram(0x10), 0x5A);
        // Mirrored offset wraps modulo 2048
        assert_eq!(cart.read_sram(0x10 + 2048), 0x5A);

        let exported = cart.export_sram();
        assert_eq!(exported[0x10], 0x5A);

        cart.clear_sram_dirty();
        assert!(!cart.sram_dirty());

        let mut replacement = vec![0u8; 2048];
        replacement[0x20] = 0xA5;
        cart.load_sram(&replacement);
        assert!(!cart.sram_dirty());
        assert_eq!(cart.read_sram(0x10), 0x00);
        assert_eq!(cart.read_sram(0x20), 0xA5);
    }
}
