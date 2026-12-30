// SPDX-License-Identifier: MIT
//! Nintendo 64 Cartridge ROM loader (`.z64` big-endian, `.v64` byte-swapped, `.n64` word-swapped
//! automatic endianness normalization over streaming [`BlockStorage`]), clean-room CIC-6101..6106
//! IPL3 checksum variant detection, save type auto-detection, 32 KiB SRAM, and full 128 KiB
//! MX29L1100 FlashRAM command state machine.

use std::cell::RefCell;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CheatEntry, CheatKind, CoreError};
use wasmulator_runtime::Sha256;

use crate::profile::{N64SaveType, N64_FLASHRAM_SIZE_BYTES, N64_SRAM_SIZE_BYTES};

/// Native big-endian `.z64` PI Domain 1 header magic (`0x80 0x37 0x12 0x40`).
pub const Z64_MAGIC: [u8; 4] = [0x80, 0x37, 0x12, 0x40];
/// Byte-swapped `.v64` (16-bit pair swapped) header magic (`0x37 0x80 0x40 0x12`).
pub const V64_MAGIC: [u8; 4] = [0x37, 0x80, 0x40, 0x12];
/// Little-endian word-swapped `.n64` (32-bit reversed) header magic (`0x40 0x12 0x37 0x80`).
pub const N64_MAGIC: [u8; 4] = [0x40, 0x12, 0x37, 0x80];

/// Minimum valid cartridge ROM header + IPL3 boot region size (`4 KiB`).
pub const N64_MIN_ROM_BYTES: u64 = 0x1000;

/// Detected ROM file endianness format.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RomEndian {
    /// Big-endian native N64 layout (`.z64`: `80 37 12 40`).
    #[default]
    Z64,
    /// 16-bit byte-swapped layout (`.v64`: `37 80 40 12`).
    V64,
    /// 32-bit little-endian word-swapped layout (`.n64`: `40 12 37 80`).
    N64,
}

impl RomEndian {
    /// Detects ROM endianness from its first 4 header bytes.
    pub fn detect(magic: [u8; 4]) -> Option<Self> {
        if magic == Z64_MAGIC {
            Some(Self::Z64)
        } else if magic == V64_MAGIC {
            Some(Self::V64)
        } else if magic == N64_MAGIC {
            Some(Self::N64)
        } else {
            None
        }
    }

    /// Normalizes a 4-byte-aligned buffer in place into native `.z64` big-endian order.
    pub fn normalize_in_place(self, buf: &mut [u8]) {
        match self {
            Self::Z64 => {}
            Self::V64 => {
                for pair in buf.chunks_exact_mut(2) {
                    pair.swap(0, 1);
                }
            }
            Self::N64 => {
                for word in buf.chunks_exact_mut(4) {
                    word.reverse();
                }
            }
        }
    }
}

/// Publicly documented N64 CIC boot variant (modeled cleanly without proprietary security keys).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CicVariant {
    Cic6101,
    #[default]
    Cic6102,
    Cic6103,
    Cic6105,
    Cic6106,
}

impl CicVariant {
    /// Detects a known retail CIC boot variant (`Cic6101..Cic6106`) from standard IEEE CRC32 of
    /// the `0x0040..0x1000` IPL3 region. Returns `None` for custom or open-source IPL3 images.
    pub fn try_detect_from_ipl3(ipl3: &[u8]) -> Option<Self> {
        match ieee_crc32(ipl3) {
            0x6170_A4A1 => Some(Self::Cic6101),
            0x90BB_6CB5 => Some(Self::Cic6102),
            0x0B05_0EE0 => Some(Self::Cic6103),
            0x98BC_2C86 => Some(Self::Cic6105),
            0xACC8_580A => Some(Self::Cic6106),
            _ => None,
        }
    }

    /// Detects the CIC boot variant from standard IEEE CRC32 of the `0x0040..0x1000` IPL3 region,
    /// falling back to `Cic6102` when a custom/open-source IPL3 is present.
    pub fn detect_from_ipl3(ipl3: &[u8]) -> Self {
        Self::try_detect_from_ipl3(ipl3).unwrap_or(Self::Cic6102)
    }

    /// Public HLE PIF boot seed byte placed in `$s6` (`r22`) and `osCicId`.
    #[inline]
    pub const fn boot_seed(self) -> u8 {
        match self {
            Self::Cic6101 => 0x3F,
            Self::Cic6102 => 0x3F,
            Self::Cic6103 => 0x78,
            Self::Cic6105 => 0x91,
            Self::Cic6106 => 0x85,
        }
    }

    /// Effective initial PC adjustment subtracted from header `boot_pc` (`0x08..0x0C`) by IPL3.
    #[inline]
    pub const fn pc_adjustment(self) -> u32 {
        match self {
            Self::Cic6103 => 0x0010_0000,
            Self::Cic6106 => 0x0020_0000,
            Self::Cic6101 | Self::Cic6102 | Self::Cic6105 => 0,
        }
    }

    /// Returns the effective entry virtual address (`KSEG0`) given the header's `boot_pc`.
    #[inline]
    pub const fn effective_boot_pc(self, header_boot_pc: u32) -> u32 {
        header_boot_pc.wrapping_sub(self.pc_adjustment())
    }
}

/// Standard IEEE 802.3 CRC32 (used strictly to identify public IPL3 CIC boot variants).
pub fn ieee_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Parsed 64-byte Nintendo 64 cartridge ROM header (`0x0000..0x0040`, normalized big-endian).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RomHeader {
    pub pi_bsd_dom1_config: u32,
    pub clock_rate: u32,
    pub boot_pc: u32,
    pub release: u32,
    pub crc1: u32,
    pub crc2: u32,
    pub title: String,
    pub game_code: [u8; 4],
    pub country_code: u8,
    pub rom_version: u8,
    /// Optional explicit save type parsed from the Advanced Homebrew ROM Header (`0x3C..0x3F`).
    pub homebrew_save_type: Option<N64SaveType>,
}

impl Default for RomHeader {
    fn default() -> Self {
        Self {
            pi_bsd_dom1_config: 0x8037_1240,
            clock_rate: 0x0000_000F,
            boot_pc: 0x8000_0400,
            release: 0x0000_1444,
            crc1: 0,
            crc2: 0,
            title: String::from("WASMULATOR N64"),
            game_code: *b"N64E",
            country_code: b'E',
            rom_version: 0,
            homebrew_save_type: None,
        }
    }
}

impl RomHeader {
    /// Parses a normalized big-endian 64-byte cartridge header.
    pub fn parse(hdr: &[u8; 64]) -> Self {
        let rd32 = |off: usize| -> u32 {
            u32::from_be_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]])
        };
        let title_bytes = &hdr[0x20..0x34];
        let title: String = title_bytes
            .iter()
            .map(|&b| if (0x20..=0x7E).contains(&b) { b as char } else { ' ' })
            .collect::<String>()
            .trim()
            .to_string();

        let game_code = [hdr[0x3B], hdr[0x3C], hdr[0x3D], hdr[0x3E]];
        let country_code = hdr[0x3E];
        let rom_version = hdr[0x3F];

        // Public Advanced N64 Homebrew Header specification:
        // bytes 0x3C..0x3E == b"ED" -> upper nibble of 0x3F encodes save hardware.
        let homebrew_save_type = if hdr[0x3C] == b'E' && hdr[0x3D] == b'D' {
            match (rom_version >> 4) & 0x0F {
                0 => Some(N64SaveType::None),
                1 => Some(N64SaveType::Eeprom4k),
                2 => Some(N64SaveType::Eeprom16k),
                3 | 4 | 6 => Some(N64SaveType::Sram32k),
                5 => Some(N64SaveType::FlashRam128k),
                _ => None,
            }
        } else {
            None
        };

        Self {
            pi_bsd_dom1_config: rd32(0x00),
            clock_rate: rd32(0x04),
            boot_pc: rd32(0x08),
            release: rd32(0x0C),
            crc1: rd32(0x10),
            crc2: rd32(0x14),
            title,
            game_code,
            country_code,
            rom_version,
            homebrew_save_type,
        }
    }

    /// Returns `true` when the cartridge country code (`0x3E`) specifies PAL (`50.00 Hz`) timing.
    #[inline]
    pub const fn is_pal(&self) -> bool {
        matches!(
            self.country_code,
            b'D' | b'F' | b'H' | b'I' | b'L' | b'P' | b'S' | b'U' | b'W' | b'X' | b'Y' | b'Z'
        )
    }
}

/// Streaming Cartridge ROM backing (supports arbitrary sizes up to 64+ MiB via [`BlockStorage`],
/// automatic `.z64`/`.v64`/`.n64` endianness normalization, and CoW ROM cheat byte patches).
pub struct CartridgeRom {
    storage: Option<RefCell<Box<dyn BlockStorage>>>,
    pub endian: RomEndian,
    pub rom_len: u64,
    pub header: RomHeader,
    pub cic: CicVariant,
    /// `true` when the `0x0040..0x1000` IPL3 CRC32 matches a known retail CIC (`6101..6106`).
    pub has_known_cic: bool,
    /// `true` when the `0x0040..min(rom_len, 0x1000)` IPL3 region contains executable code.
    pub has_ipl3_code: bool,
    pub fingerprint: [u8; 32],
    /// Sparse Copy-on-Write ROM cheat byte patches keyed by big-endian ROM offset.
    rom_patches: BTreeMap<u32, u8>,
}

impl Default for CartridgeRom {
    fn default() -> Self {
        Self::empty()
    }
}

impl CartridgeRom {
    pub fn empty() -> Self {
        Self {
            storage: None,
            endian: RomEndian::Z64,
            rom_len: 0,
            header: RomHeader::default(),
            cic: CicVariant::Cic6102,
            has_known_cic: false,
            has_ipl3_code: false,
            fingerprint: [0u8; 32],
            rom_patches: BTreeMap::new(),
        }
    }

    /// Returns `true` when the cartridge must execute its custom IPL3 directly from SP DMEM
    /// (`0xFFFF_FFFF_A400_0040`) instead of skipping IPL3 via fast HLE post-IPL3 boot:
    /// - 4 KiB (or smaller) intros whose entire program lives in `0x0040..0x1000`, OR
    /// - Custom/non-retail IPL3 images whose header `boot_pc` is not a valid 4-byte-aligned
    ///   KSEG0/KSEG1 RDRAM entry address.
    #[inline]
    pub const fn should_run_ipl3(&self) -> bool {
        if !self.has_ipl3_code {
            return false;
        }
        if self.rom_len <= N64_MIN_ROM_BYTES {
            return true;
        }
        if !self.has_known_cic {
            let eff_pc = self.cic.effective_boot_pc(self.header.boot_pc);
            let valid_rdram_kseg = (eff_pc & 3) == 0
                && ((eff_pc >= 0x8000_0000 && eff_pc < 0x8080_0000)
                    || (eff_pc >= 0xA000_0000 && eff_pc < 0xA080_0000));
            return !valid_rdram_kseg;
        }
        false
    }

    /// Opens and validates a `.z64`, `.v64`, or `.n64` cartridge image from [`BlockStorage`],
    /// computing its normalized big-endian SHA-256 fingerprint in 64 KiB streaming chunks.
    pub fn open(mut storage: Box<dyn BlockStorage>) -> Result<Self, CoreError> {
        let rom_len = storage.len();
        if rom_len < 64 {
            return Err(CoreError::InvalidMedia(format!(
                "N64 cartridge image too small ({rom_len} bytes; minimum 64-byte header required)"
            )));
        }
        let mut magic = [0u8; 4];
        storage.read_exact_at(0, &mut magic)?;
        let endian = RomEndian::detect(magic).ok_or_else(|| {
            CoreError::UnsupportedFormat(format!(
                "unrecognized N64 ROM magic {:02X} {:02X} {:02X} {:02X} (expected .z64/.v64/.n64)",
                magic[0], magic[1], magic[2], magic[3]
            ))
        })?;

        let mut hdr = [0u8; 64];
        storage.read_exact_at(0, &mut hdr)?;
        endian.normalize_in_place(&mut hdr);
        let header = RomHeader::parse(&hdr);

        // Read IPL3 (0x0040..0x1000) if present to detect CIC-6101..6106.
        let ipl3_len = rom_len.min(N64_MIN_ROM_BYTES).saturating_sub(64) as usize;
        let mut ipl3 = vec![0u8; ipl3_len];
        if ipl3_len > 0 {
            let aligned = ipl3_len & !3;
            if aligned > 0 {
                storage.read_exact_at(64, &mut ipl3[..aligned])?;
                endian.normalize_in_place(&mut ipl3[..aligned]);
            }
        }
        let has_ipl3_code = ipl3.iter().any(|&b| b != 0);
        let detected_cic = if ipl3_len == 0x0FC0 {
            CicVariant::try_detect_from_ipl3(&ipl3)
        } else {
            None
        };
        let has_known_cic = detected_cic.is_some();
        let cic = detected_cic.unwrap_or(CicVariant::Cic6102);

        // Compute normalized big-endian SHA-256 fingerprint in 64 KiB streaming chunks so
        // `.z64`, `.v64`, and `.n64` representations of the same ROM share one fingerprint.
        let mut hasher = Sha256::new();
        let mut chunk = vec![0u8; 64 * 1024];
        let mut off = 0u64;
        while off < rom_len {
            let n = ((rom_len - off) as usize).min(chunk.len());
            let slice = &mut chunk[..n];
            storage.read_exact_at(off, slice)?;
            let aligned = n & !3;
            endian.normalize_in_place(&mut slice[..aligned]);
            hasher.update(slice);
            off += n as u64;
        }
        let fingerprint = hasher.finalize();

        Ok(Self {
            storage: Some(RefCell::new(storage)),
            endian,
            rom_len,
            header,
            cic,
            has_known_cic,
            has_ipl3_code,
            fingerprint,
            rom_patches: BTreeMap::new(),
        })
    }

    #[inline]
    pub fn is_loaded(&self) -> bool {
        self.storage.is_some() && self.rom_len > 0
    }

    /// Refreshes CoW ROM compare-and-replace cheat patches without mutating underlying storage.
    pub fn sync_rom_cheats(&mut self, entries: &[CheatEntry]) {
        self.rom_patches.clear();
        for entry in entries {
            if !entry.enabled {
                continue;
            }
            if let CheatKind::RomCompareReplace {
                addr,
                value,
                compare,
            } = entry.kind
            {
                let off = addr & 0x0FFF_FFFF;
                if u64::from(off) >= self.rom_len {
                    continue;
                }
                if let Some(expected) = compare {
                    if self.read_raw_u8_be(off) != expected {
                        continue;
                    }
                }
                self.rom_patches.insert(off, value);
            }
        }
    }

    fn read_raw_u8_be(&self, offset: u32) -> u8 {
        let Some(ref storage) = self.storage else {
            return 0;
        };
        let off64 = u64::from(offset);
        if off64 >= self.rom_len {
            return 0;
        }
        let word_base = off64 & !3;
        let lane = (off64 & 3) as usize;
        let mut word = [0u8; 4];
        let avail = (self.rom_len - word_base).min(4) as usize;
        let mut storage = storage.borrow_mut();
        if storage.read_at(word_base, &mut word[..avail]).is_err() {
            return 0;
        }
        self.endian.normalize_in_place(&mut word);
        word[lane]
    }

    /// Reads one normalized big-endian byte at cartridge ROM `offset` (honoring CoW ROM cheats).
    #[inline]
    pub fn read_u8_be(&self, offset: u32) -> u8 {
        if let Some(&patched) = self.rom_patches.get(&offset) {
            return patched;
        }
        self.read_raw_u8_be(offset)
    }

    /// Reads one normalized big-endian 32-bit word at `offset` (4-byte aligned).
    pub fn read_u32_be(&self, offset: u32) -> u32 {
        let mut buf = [0u8; 4];
        self.read_bytes_be(offset, &mut buf);
        u32::from_be_bytes(buf)
    }

    /// Bulk-reads normalized big-endian bytes starting at `offset` into `dst`.
    /// Out-of-bounds tail bytes follow N64 open-bus convention (`0`).
    pub fn read_bytes_be(&self, offset: u32, dst: &mut [u8]) {
        if dst.is_empty() {
            return;
        }
        let Some(ref storage) = self.storage else {
            dst.fill(0);
            return;
        };
        let start = u64::from(offset);
        if start >= self.rom_len {
            dst.fill(0);
            return;
        }

        let avail = (self.rom_len - start).min(dst.len() as u64) as usize;
        if avail < dst.len() {
            dst[avail..].fill(0);
        }

        let mut storage = storage.borrow_mut();
        // Fast aligned path when both start and length are 4-byte aligned.
        if (start & 3) == 0 && (avail & 3) == 0 {
            if storage.read_exact_at(start, &mut dst[..avail]).is_ok() {
                self.endian.normalize_in_place(&mut dst[..avail]);
            } else {
                dst[..avail].fill(0);
            }
        } else {
            // Read aligned word envelope in 4 KiB chunks and slice out exact requested range.
            let mut written = 0usize;
            let mut scratch = [0u8; 4096];
            while written < avail {
                let cur = start + written as u64;
                let aligned_start = cur & !3;
                let lead = (cur - aligned_start) as usize;
                let need = (avail - written).min(scratch.len() - lead);
                let read_len = ((lead + need + 3) & !3).min((self.rom_len - aligned_start) as usize);
                let read_padded = (read_len + 3) & !3;
                scratch[..read_padded].fill(0);
                if storage
                    .read_at(aligned_start, &mut scratch[..read_len])
                    .is_ok()
                {
                    self.endian.normalize_in_place(&mut scratch[..read_padded]);
                    dst[written..written + need].copy_from_slice(&scratch[lead..lead + need]);
                } else {
                    dst[written..written + need].fill(0);
                }
                written += need;
            }
        }
        drop(storage);

        // Apply any CoW ROM patches overlapping `[offset .. offset + avail)`.
        if !self.rom_patches.is_empty() {
            let end = offset.saturating_add(avail as u32);
            for (&p_addr, &val) in self.rom_patches.range(offset..end) {
                let idx = (p_addr - offset) as usize;
                if idx < avail {
                    dst[idx] = val;
                }
            }
        }
    }
}

/// Clean-room 128 KiB MX29L1100 FlashRAM command state machine.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlashRamMode {
    #[default]
    Idle,
    Status,
    ReadArray,
    EraseSector,
    EraseChip,
    WriteBuffer,
    WritePage,
}

/// Complete 128 KiB FlashRAM state (fully serializable for SaveStates).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlashRam {
    pub data: Vec<u8>,
    pub mode: FlashRamMode,
    pub status: u64,
    pub erase_offset: usize,
    pub write_page: usize,
    pub write_buf: Vec<u8>,
    pub dirty: bool,
}

impl Default for FlashRam {
    fn default() -> Self {
        Self::new()
    }
}

impl FlashRam {
    /// Standard MX29L1100 1 Mbit FlashRAM Silicon ID / Status (`0x1111_8001_00C2_001D`).
    pub const DEFAULT_STATUS: u64 = 0x1111_8001_00C2_001D;

    pub fn new() -> Self {
        Self {
            data: vec![0xFFu8; N64_FLASHRAM_SIZE_BYTES],
            mode: FlashRamMode::Idle,
            status: Self::DEFAULT_STATUS,
            erase_offset: 0,
            write_page: 0,
            write_buf: vec![0xFFu8; 128],
            dirty: false,
        }
    }

    pub fn load_bytes(&mut self, bytes: &[u8]) {
        self.data.resize(N64_FLASHRAM_SIZE_BYTES, 0xFF);
        let n = bytes.len().min(N64_FLASHRAM_SIZE_BYTES);
        self.data[..n].copy_from_slice(&bytes[..n]);
        if n < N64_FLASHRAM_SIZE_BYTES {
            self.data[n..].fill(0xFF);
        }
        self.dirty = false;
    }

    /// Reads the upper 32-bit FlashRAM status word (`0x0800_0000`).
    #[inline]
    pub const fn read_status_u32(&self) -> u32 {
        (self.status >> 32) as u32
    }

    /// Processes a 32-bit command written to `0x0801_0000`.
    pub fn write_command(&mut self, cmd: u32) {
        match cmd >> 24 {
            0x4B => {
                // Select 16 KiB erase sector (128-byte page index in low 16 bits)
                self.erase_offset = ((cmd & 0xFFFF) as usize) * 128;
            }
            0x78 => {
                // Arm Sector Erase (executed on 0xD2)
                self.mode = FlashRamMode::EraseSector;
                self.status = 0x1111_8008_00C2_001D;
            }
            0x3C => {
                // Arm Chip Erase (executed on 0xD2)
                self.mode = FlashRamMode::EraseChip;
                self.status = 0x1111_8008_00C2_001D;
            }
            0xB4 => {
                // Enter 128-byte Write Buffer load mode (next PI RD DMA fills `write_buf`)
                self.mode = FlashRamMode::WriteBuffer;
            }
            0xA5 => {
                // Select target 128-byte page for programming (executed on 0xD2)
                self.write_page = (cmd & 0xFFFF) as usize;
                self.mode = FlashRamMode::WritePage;
                self.status = 0x1111_8004_00C2_001D;
            }
            0xD2 => {
                // Execute armed Erase or Page Program operation
                match self.mode {
                    FlashRamMode::EraseSector => {
                        let start = self.erase_offset & !(0x4000 - 1);
                        let end = (start + 0x4000).min(self.data.len());
                        if start < end {
                            self.data[start..end].fill(0xFF);
                            self.dirty = true;
                        }
                        self.mode = FlashRamMode::Idle;
                        self.status = Self::DEFAULT_STATUS;
                    }
                    FlashRamMode::EraseChip => {
                        self.data.fill(0xFF);
                        self.dirty = true;
                        self.mode = FlashRamMode::Idle;
                        self.status = Self::DEFAULT_STATUS;
                    }
                    FlashRamMode::WritePage => {
                        let start = self.write_page * 128;
                        let end = (start + 128).min(self.data.len());
                        if start < end {
                            let len = end - start;
                            // Real FlashRAM programming ANDs buffered data into erased 0xFF cells,
                            // or directly commits when cleanly overwritten; standard N64 games erase
                            // prior to writing, and direct copy also handles un-erased writes safely.
                            self.data[start..end].copy_from_slice(&self.write_buf[..len]);
                            self.dirty = true;
                        }
                        self.mode = FlashRamMode::Idle;
                        self.status = Self::DEFAULT_STATUS;
                    }
                    _ => {
                        self.mode = FlashRamMode::Idle;
                        self.status = Self::DEFAULT_STATUS;
                    }
                }
            }
            0xE1 => {
                self.mode = FlashRamMode::Status;
                self.status = Self::DEFAULT_STATUS;
            }
            0xF0 => {
                self.mode = FlashRamMode::ReadArray;
                self.status = Self::DEFAULT_STATUS;
            }
            _ => {}
        }
    }

    /// Reads bytes via PI DMA (`Cart -> RDRAM`) according to current FlashRAM mode.
    pub fn dma_read(&self, cart_offset: u32, dst: &mut [u8]) {
        match self.mode {
            FlashRamMode::Status => {
                let st_bytes = self.status.to_be_bytes();
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = st_bytes[i & 7];
                }
            }
            FlashRamMode::ReadArray | FlashRamMode::Idle => {
                // Hardware MX29L1100 maps PI Domain 2 halfword offsets (`cart_offset * 2`) to
                // the 128 KiB byte array when `cart_offset < 0x10000`.
                let base = ((cart_offset & 0xFFFF) as usize) * 2;
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = self.data.get(base + i).copied().unwrap_or(0xFF);
                }
            }
            _ => dst.fill(0xFF),
        }
    }

    /// Writes bytes via PI DMA (`RDRAM -> Cart`) into the 128-byte FlashRAM write buffer.
    pub fn dma_write(&mut self, cart_offset: u32, src: &[u8]) {
        if self.mode == FlashRamMode::WriteBuffer {
            let base = (cart_offset & 0x7F) as usize;
            let n = src.len().min(128usize.saturating_sub(base));
            self.write_buf[base..base + n].copy_from_slice(&src[..n]);
        }
    }
}

/// Cartridge Domain 2 persistent save storage (32 KiB SRAM + 128 KiB FlashRAM).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartSave {
    pub save_type: N64SaveType,
    pub sram: Vec<u8>,
    pub sram_dirty: bool,
    pub flash: FlashRam,
    /// `true` once FlashRAM mode is selected or commanded via `0x0801_0000`.
    pub use_flash: bool,
}

impl Default for CartSave {
    fn default() -> Self {
        Self::new(N64SaveType::Eeprom16k)
    }
}

impl CartSave {
    pub fn new(save_type: N64SaveType) -> Self {
        Self {
            save_type,
            sram: vec![0xFFu8; N64_SRAM_SIZE_BYTES],
            sram_dirty: false,
            flash: FlashRam::new(),
            use_flash: matches!(save_type, N64SaveType::FlashRam128k),
        }
    }

    pub fn set_save_type(&mut self, save_type: N64SaveType) {
        self.save_type = save_type;
        if save_type == N64SaveType::FlashRam128k {
            self.use_flash = true;
        } else if save_type == N64SaveType::Sram32k {
            self.use_flash = false;
        }
    }

    pub fn load_sram(&mut self, bytes: &[u8]) {
        self.sram.resize(N64_SRAM_SIZE_BYTES, 0xFF);
        let n = bytes.len().min(N64_SRAM_SIZE_BYTES);
        self.sram[..n].copy_from_slice(&bytes[..n]);
        if n < N64_SRAM_SIZE_BYTES {
            self.sram[n..].fill(0xFF);
        }
        self.sram_dirty = false;
        self.use_flash = false;
        self.save_type = N64SaveType::Sram32k;
    }

    pub fn load_flash(&mut self, bytes: &[u8]) {
        self.flash.load_bytes(bytes);
        self.use_flash = true;
        self.save_type = N64SaveType::FlashRam128k;
    }

    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.sram_dirty || self.flash.dirty
    }

    /// Direct CPU read from Domain 2 (`0x0800_0000..=0x0801_FFFF`).
    pub fn cpu_read_u32(&self, offset: u32) -> u32 {
        if self.use_flash {
            if (offset & 0x0001_FFFF) < 4 {
                return self.flash.read_status_u32();
            }
            let mut b = [0u8; 4];
            self.flash.dma_read(offset, &mut b);
            u32::from_be_bytes(b)
        } else {
            let idx = (offset as usize) & (N64_SRAM_SIZE_BYTES - 1);
            let b0 = self.sram.get(idx).copied().unwrap_or(0xFF);
            let b1 = self.sram.get((idx + 1) & (N64_SRAM_SIZE_BYTES - 1)).copied().unwrap_or(0xFF);
            let b2 = self.sram.get((idx + 2) & (N64_SRAM_SIZE_BYTES - 1)).copied().unwrap_or(0xFF);
            let b3 = self.sram.get((idx + 3) & (N64_SRAM_SIZE_BYTES - 1)).copied().unwrap_or(0xFF);
            u32::from_be_bytes([b0, b1, b2, b3])
        }
    }

    /// Direct CPU write to Domain 2 (`0x0800_0000..=0x0801_FFFF`).
    pub fn cpu_write_u32(&mut self, offset: u32, val: u32) {
        if (offset & 0x0001_FFFF) == 0x0001_0000 {
            self.use_flash = true;
            self.save_type = N64SaveType::FlashRam128k;
            self.flash.write_command(val);
            return;
        }
        if self.use_flash {
            self.flash.dma_write(offset, &val.to_be_bytes());
        } else {
            let idx = (offset as usize) & (N64_SRAM_SIZE_BYTES - 1);
            let bytes = val.to_be_bytes();
            for (i, &b) in bytes.iter().enumerate() {
                let pos = (idx + i) & (N64_SRAM_SIZE_BYTES - 1);
                if let Some(slot) = self.sram.get_mut(pos) {
                    *slot = b;
                }
            }
            self.sram_dirty = true;
            if self.save_type != N64SaveType::FlashRam128k {
                self.save_type = N64SaveType::Sram32k;
            }
        }
    }

    /// PI DMA read (`Domain 2 -> RDRAM`).
    pub fn dma_read(&self, offset: u32, dst: &mut [u8]) {
        if self.use_flash {
            self.flash.dma_read(offset, dst);
        } else {
            let base = (offset as usize) & (N64_SRAM_SIZE_BYTES - 1);
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = self.sram[(base + i) & (N64_SRAM_SIZE_BYTES - 1)];
            }
        }
    }

    /// PI DMA write (`RDRAM -> Domain 2`).
    pub fn dma_write(&mut self, offset: u32, src: &[u8]) {
        if self.use_flash {
            self.flash.dma_write(offset, src);
        } else {
            let base = (offset as usize) & (N64_SRAM_SIZE_BYTES - 1);
            for (i, &b) in src.iter().enumerate() {
                self.sram[(base + i) & (N64_SRAM_SIZE_BYTES - 1)] = b;
            }
            self.sram_dirty = true;
            self.save_type = N64SaveType::Sram32k;
        }
    }
}
