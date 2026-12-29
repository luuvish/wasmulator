// SPDX-License-Identifier: MIT
//! Clean-room NDS cartridge header parser, 64 KiB LRU chunked ROM streaming (`BlockStorage`),
//! Gamecard ROM command protocol (`ROMCTRL`/`AUXSPICNT`), and auto-detected SPI Save Backup
//! controller (EEPROM 512B/8K/64K, Flash 256K/512K/1M/8M, FRAM 32K).
//!
//! Strictly clean-room MIT: **zero proprietary Blowfish keytables or encrypted BIOS/ROM bytes**.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError, MemoryBlockStorage, StorageError};
use wasmulator_runtime_common::{
    sha256, LruBlockCache, LruCacheStats, DEFAULT_WASM_CACHE_BLOCKS, LRU_BLOCK_SIZE,
};

/// Minimum valid NDS ROM header size (`0x200` bytes).
pub const NDS_HEADER_BYTES: usize = 0x200;
/// Maximum single hardware Gamecard transfer block (`16 KiB`).
pub const MAX_GAMECARD_TRANSFER_BYTES: usize = 0x4000;
/// Secure area start offset in cartridge ROM (`16 KiB`).
pub const SECURE_AREA_OFFSET: u32 = 0x4000;
/// Secure area end offset in cartridge ROM (`32 KiB`).
pub const SECURE_AREA_END: u32 = 0x8000;
/// Standard decrypted secure-area signature (`"encryObj"`).
const ENCRY_OBJ_MARKER: [u8; 8] = *b"encryObj";
/// Standard ARM9 decrypted secure-area placeholder (`0xE7FFDEFF` × 2).
const DECRYPTED_PLACEHOLDER_MARKER: [u8; 8] = [0xFF, 0xDE, 0xFF, 0xE7, 0xFF, 0xDE, 0xFF, 0xE7];
/// DeSmuME `.dsv` trailing footer signature prefix.
const DSV_FOOTER_MARKER: &[u8] = b"|<--Snip Above Here";

/// Computes standard NDS/Modbus CRC-16 (reflected polynomial `0xA001`) starting from `initial`.
#[inline]
pub fn crc16_nds(mut crc: u16, data: &[u8]) -> u16 {
    for &byte in data {
        crc ^= byte as u16;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xA001;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
}

/// Zero-overhead newtype allowing `Box<dyn BlockStorage>` to be wrapped in [`LruBlockCache`].
pub struct BoxedBlockStorage(pub Box<dyn BlockStorage>);

impl BoxedBlockStorage {
    #[inline]
    pub fn new(inner: Box<dyn BlockStorage>) -> Self {
        Self(inner)
    }

    #[inline]
    pub fn into_inner(self) -> Box<dyn BlockStorage> {
        self.0
    }
}

impl BlockStorage for BoxedBlockStorage {
    #[inline]
    fn len(&self) -> u64 {
        self.0.len()
    }

    #[inline]
    fn is_writable(&self) -> bool {
        self.0.is_writable()
    }

    #[inline]
    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        self.0.read_at(offset, out)
    }

    #[inline]
    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        self.0.write_at(offset, data)
    }

    #[inline]
    fn flush(&mut self) -> Result<(), StorageError> {
        self.0.flush()
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        self.0.is_dirty()
    }
}

/// Secure Area inspection status (strictly marker/CRC based — zero Blowfish keys).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SecureAreaStatus {
    /// Homebrew or ROM whose ARM9 binary lies outside `0x4000..0x8000`.
    None,
    /// ROM has a secure area (`0x4000..0x8000`) that is already decrypted (`"encryObj"`,
    /// standard placeholder, or matching `secure_area_crc`).
    Decrypted,
    /// ROM secure area appears encrypted and requires local user BYO-BIOS to decrypt.
    Encrypted,
}

/// Parsed NDS cartridge header (`0x000..0x200`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NdsHeader {
    pub title: [u8; 12],
    pub gamecode: [u8; 4],
    pub maker: [u8; 2],
    pub unitcode: u8,
    pub encryption_seed_select: u8,
    pub device_capacity: u8,
    pub rom_version: u8,
    pub autostart: u8,
    pub arm9_rom_offset: u32,
    pub arm9_entry: u32,
    pub arm9_ram_addr: u32,
    pub arm9_size: u32,
    pub arm7_rom_offset: u32,
    pub arm7_entry: u32,
    pub arm7_ram_addr: u32,
    pub arm7_size: u32,
    pub fnt_offset: u32,
    pub fnt_size: u32,
    pub fat_offset: u32,
    pub fat_size: u32,
    pub arm9_overlay_offset: u32,
    pub arm9_overlay_size: u32,
    pub arm7_overlay_offset: u32,
    pub arm7_overlay_size: u32,
    pub port_normal_setting: u32,
    pub port_key1_setting: u32,
    pub icon_banner_offset: u32,
    pub secure_area_crc: u16,
    pub secure_area_delay: u16,
    pub arm9_autoload_hook: u32,
    pub arm7_autoload_hook: u32,
    pub secure_area_disable: u64,
    pub total_used_rom_size: u32,
    pub header_size: u32,
    pub nintendo_logo_crc: u16,
    pub header_crc16: u16,
    pub computed_header_crc16: u16,
    pub header_crc_valid: bool,
    pub secure_area_status: SecureAreaStatus,
    pub media_fingerprint: [u8; 32],
}

impl NdsHeader {
    /// Parses a 512-byte NDS ROM header (`0x000..0x200`) and optional 16 KiB secure area slice
    /// (`0x4000..0x8000`) to classify encryption status without any Blowfish keytables.
    pub fn parse(raw: &[u8], secure_area_16k: Option<&[u8]>) -> Result<Self, CoreError> {
        if raw.len() < NDS_HEADER_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "NDS ROM too small: {} bytes (minimum {NDS_HEADER_BYTES})",
                raw.len()
            )));
        }

        let r16 = |off: usize| u16::from_le_bytes([raw[off], raw[off + 1]]);
        let r32 =
            |off: usize| u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        let r64 = |off: usize| {
            u64::from_le_bytes([
                raw[off],
                raw[off + 1],
                raw[off + 2],
                raw[off + 3],
                raw[off + 4],
                raw[off + 5],
                raw[off + 6],
                raw[off + 7],
            ])
        };

        let mut title = [0u8; 12];
        title.copy_from_slice(&raw[0x000..0x00C]);
        let mut gamecode = [0u8; 4];
        gamecode.copy_from_slice(&raw[0x00C..0x010]);
        let mut maker = [0u8; 2];
        maker.copy_from_slice(&raw[0x010..0x012]);

        let arm9_rom_offset = r32(0x020);
        let secure_area_crc = r16(0x06C);
        let header_crc16 = r16(0x15E);
        let computed_header_crc16 = crc16_nds(0xFFFF, &raw[0x000..0x15E]);
        let header_crc_valid = header_crc16 == computed_header_crc16;

        let secure_area_status = if (SECURE_AREA_OFFSET..SECURE_AREA_END).contains(&arm9_rom_offset)
        {
            match secure_area_16k {
                Some(area) if area.len() >= 8 => {
                    let head8 = &area[0..8];
                    let has_marker =
                        head8 == ENCRY_OBJ_MARKER || head8 == DECRYPTED_PLACEHOLDER_MARKER;
                    let crc_matches = if area.len() >= 0x4000 {
                        let start = (arm9_rom_offset - SECURE_AREA_OFFSET) as usize;
                        let slice = area.get(start..0x4000).unwrap_or(area);
                        crc16_nds(0xFFFF, slice) == secure_area_crc
                    } else {
                        false
                    };
                    if has_marker || crc_matches {
                        SecureAreaStatus::Decrypted
                    } else {
                        SecureAreaStatus::Encrypted
                    }
                }
                _ => SecureAreaStatus::Encrypted,
            }
        } else {
            SecureAreaStatus::None
        };

        let media_fingerprint = sha256(&raw[0x000..NDS_HEADER_BYTES]);

        Ok(Self {
            title,
            gamecode,
            maker,
            unitcode: raw[0x012],
            encryption_seed_select: raw[0x013],
            device_capacity: raw[0x014],
            rom_version: raw[0x01E],
            autostart: raw[0x01F],
            arm9_rom_offset,
            arm9_entry: r32(0x024),
            arm9_ram_addr: r32(0x028),
            arm9_size: r32(0x02C),
            arm7_rom_offset: r32(0x030),
            arm7_entry: r32(0x034),
            arm7_ram_addr: r32(0x038),
            arm7_size: r32(0x03C),
            fnt_offset: r32(0x040),
            fnt_size: r32(0x044),
            fat_offset: r32(0x048),
            fat_size: r32(0x04C),
            arm9_overlay_offset: r32(0x050),
            arm9_overlay_size: r32(0x054),
            arm7_overlay_offset: r32(0x058),
            arm7_overlay_size: r32(0x05C),
            port_normal_setting: r32(0x060),
            port_key1_setting: r32(0x064),
            icon_banner_offset: r32(0x068),
            secure_area_crc,
            secure_area_delay: r16(0x06E),
            arm9_autoload_hook: r32(0x070),
            arm7_autoload_hook: r32(0x074),
            secure_area_disable: r64(0x078),
            total_used_rom_size: r32(0x080),
            header_size: r32(0x084),
            nintendo_logo_crc: r16(0x15C),
            header_crc16,
            computed_header_crc16,
            header_crc_valid,
            secure_area_status,
            media_fingerprint,
        })
    }

    /// Returns the trimmed ASCII game title.
    pub fn title_str(&self) -> String {
        let end = self
            .title
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.title.len());
        String::from_utf8_lossy(&self.title[..end])
            .trim()
            .to_string()
    }

    /// Returns the 4-character ASCII gamecode.
    pub fn gamecode_str(&self) -> String {
        String::from_utf8_lossy(&self.gamecode).to_string()
    }

    /// Nominal cartridge chip capacity in bytes (`128 KiB << device_capacity`, capped at 512 MiB).
    #[inline]
    pub const fn declared_chip_size_bytes(&self) -> u64 {
        let shift = if self.device_capacity > 12 {
            12
        } else {
            self.device_capacity
        };
        (128u64 * 1024u64) << shift
    }

    /// Returns `true` if the cartridge has an encrypted Secure Area requiring BYO-BIOS.
    #[inline]
    pub const fn is_secure_area_encrypted(&self) -> bool {
        matches!(self.secure_area_status, SecureAreaStatus::Encrypted)
    }
}

/// Supported NDS SPI cartridge save backup chip types.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SaveBackupType {
    /// Undetermined until a `.sav`/`.dsv` is mounted or first SPI backup command arrives.
    #[default]
    Auto,
    /// Explicitly no save backup chip.
    None,
    /// 512-byte EEPROM (1-byte address + opcode bit 3 as address bit 8, 16-byte page).
    Eeprom512,
    /// 8 KiB EEPROM (2-byte address, 32-byte page).
    Eeprom8K,
    /// 64 KiB EEPROM (2-byte address, 128-byte page).
    Eeprom64K,
    /// 256 KiB Flash (3-byte address, 256-byte page, JEDEC `0x20 0x40 0x12`).
    Flash256K,
    /// 512 KiB Flash (3-byte address, 256-byte page, JEDEC `0x20 0x40 0x13`).
    Flash512K,
    /// 1 MiB Flash (3-byte address, 256-byte page, JEDEC `0x20 0x40 0x14`).
    Flash1M,
    /// 8 MiB Flash (3-byte address, 256-byte page, JEDEC `0x20 0x40 0x17`).
    Flash8M,
    /// 32 KiB FRAM (2-byte address, instant byte/page overwrite).
    Fram32K,
}

impl SaveBackupType {
    /// Storage capacity in bytes.
    #[inline]
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::Auto | Self::None => 0,
            Self::Eeprom512 => 512,
            Self::Eeprom8K => 8 * 1024,
            Self::Fram32K => 32 * 1024,
            Self::Eeprom64K => 64 * 1024,
            Self::Flash256K => 256 * 1024,
            Self::Flash512K => 512 * 1024,
            Self::Flash1M => 1024 * 1024,
            Self::Flash8M => 8 * 1024 * 1024,
        }
    }

    /// Number of address bytes expected after READ/WRITE/ERASE opcodes.
    #[inline]
    pub const fn address_bytes(self) -> u8 {
        match self {
            Self::Auto | Self::None => 0,
            Self::Eeprom512 => 1,
            Self::Eeprom8K | Self::Fram32K | Self::Eeprom64K => 2,
            Self::Flash256K | Self::Flash512K | Self::Flash1M | Self::Flash8M => 3,
        }
    }

    /// Page write wrap boundary in bytes.
    #[inline]
    pub const fn page_size(self) -> usize {
        match self {
            Self::Eeprom512 => 16,
            Self::Eeprom8K => 32,
            Self::Eeprom64K => 128,
            Self::Fram32K => 32 * 1024,
            Self::Flash256K | Self::Flash512K | Self::Flash1M | Self::Flash8M => 256,
            Self::Auto | Self::None => 1,
        }
    }

    /// Returns `true` for Flash devices supporting JEDEC ID & sector/page erase.
    #[inline]
    pub const fn is_flash(self) -> bool {
        matches!(
            self,
            Self::Flash256K | Self::Flash512K | Self::Flash1M | Self::Flash8M
        )
    }

    /// Standard 3-byte JEDEC ID (`RDID` `0x9F`) for Flash chips (`None` for EEPROM/FRAM).
    #[inline]
    pub const fn jedec_id(self) -> Option<[u8; 3]> {
        match self {
            Self::Flash256K => Some([0x20, 0x40, 0x12]),
            Self::Flash512K => Some([0x20, 0x40, 0x13]),
            Self::Flash1M => Some([0x20, 0x40, 0x14]),
            Self::Flash8M => Some([0x20, 0x40, 0x17]),
            _ => None,
        }
    }

    /// Infers the matching save chip type from a raw save file length.
    pub const fn from_size_bytes(len: usize) -> Self {
        match len {
            0 => Self::Auto,
            1..=512 => Self::Eeprom512,
            513..=8_192 => Self::Eeprom8K,
            8_193..=32_768 => Self::Fram32K,
            32_769..=65_536 => Self::Eeprom64K,
            65_537..=262_144 => Self::Flash256K,
            262_145..=524_288 => Self::Flash512K,
            524_289..=1_048_576 => Self::Flash1M,
            _ => Self::Flash8M,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum SpiState {
    #[default]
    Idle,
    ReadStatus,
    WriteStatus,
    ReadId,
    ReadAddr,
    ReadData,
    WriteAddr {
        /// `true` for Flash `PP` (0x02, AND-program), `false` for `PW` (0x0A) or EEPROM/FRAM overwrite.
        and_program: bool,
    },
    WriteData {
        and_program: bool,
    },
    PageEraseAddr,
    SectorEraseAddr,
    DeepPowerDown,
    /// Deferred CS-framed auto-detection for `0x03` READ while `chip_type == SaveBackupType::Auto`.
    AutoDetectRead {
        bytes_after_opcode: u32,
    },
    /// Deferred CS-framed auto-detection for `0x02`/`0x0A` WRITE while `chip_type == SaveBackupType::Auto`.
    AutoDetectWrite {
        opcode: u8,
    },
}

/// Maximum buffered bytes during a single deferred `AutoDetectWrite` CS frame (64 KiB + 4B addr).
const MAX_AUTO_WRITE_BUF_BYTES: usize = 64 * 1024 + 4;

/// Auto-detected NDS cartridge SPI Save Backup controller.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpiBackup {
    chip_type: SaveBackupType,
    data: Vec<u8>,
    status_reg: u8,
    state: SpiState,
    cmd_opcode: u8,
    addr_accum: u32,
    addr_bytes_remaining: u8,
    id_index: u8,
    dirty: bool,
    /// `true` when `chip_type` was inferred from `SaveBackupType::Auto`, enabling Flash capacity
    /// auto-growth (`512K -> 1M -> 8M`) and 32K FRAM continuous-write refinement.
    auto_detected: bool,
    /// Buffered command bytes after opcode during `SpiState::AutoDetectWrite`.
    auto_write_buf: Vec<u8>,
    /// Number of payload bytes written within the active `WriteData` CS frame.
    write_bytes_in_cmd: u32,
}

impl Default for SpiBackup {
    fn default() -> Self {
        Self::new(SaveBackupType::Auto)
    }
}

impl SpiBackup {
    /// Creates a new SPI backup controller with `0xFF`-initialized memory.
    pub fn new(chip_type: SaveBackupType) -> Self {
        let size = chip_type.size_bytes();
        Self {
            chip_type,
            data: vec![0xFFu8; size],
            status_reg: 0,
            state: SpiState::Idle,
            cmd_opcode: 0,
            addr_accum: 0,
            addr_bytes_remaining: 0,
            id_index: 0,
            dirty: false,
            auto_detected: false,
            auto_write_buf: Vec::new(),
            write_bytes_in_cmd: 0,
        }
    }

    #[inline]
    pub const fn chip_type(&self) -> SaveBackupType {
        self.chip_type
    }

    #[inline]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Clears the dirty flag and returns its previous value.
    #[inline]
    pub fn take_dirty(&mut self) -> bool {
        let prev = self.dirty;
        self.dirty = false;
        prev
    }

    /// Explicitly sets or resizes the save backup chip type, preserving existing bytes.
    pub fn set_chip_type(&mut self, chip_type: SaveBackupType) {
        self.chip_type = chip_type;
        self.auto_detected = false;
        self.auto_write_buf.clear();
        let target = chip_type.size_bytes();
        if self.data.len() != target {
            self.data.resize(target, 0xFF);
        }
    }

    fn lock_auto_chip(&mut self, chip_type: SaveBackupType) {
        self.chip_type = chip_type;
        self.auto_detected = true;
        let target = chip_type.size_bytes();
        if self.data.len() != target {
            self.data.resize(target, 0xFF);
        }
    }

    /// Auto-grows an auto-detected Flash chip (`Flash512K -> Flash1M -> Flash8M`) if an accessed
    /// address exceeds the currently allocated capacity.
    fn maybe_grow_auto_flash(&mut self, addr: u32) {
        if !self.auto_detected || !self.chip_type.is_flash() {
            return;
        }
        let addr_usize = addr as usize;
        if addr_usize < self.data.len() {
            return;
        }
        let next = if addr_usize < SaveBackupType::Flash1M.size_bytes() {
            SaveBackupType::Flash1M
        } else if addr_usize < SaveBackupType::Flash8M.size_bytes() {
            SaveBackupType::Flash8M
        } else {
            return;
        };
        let target = next.size_bytes();
        if target > self.data.len() {
            self.chip_type = next;
            self.data.resize(target, 0xFF);
        }
    }

    /// Infers chip type from the total byte count following a `0x03` READ opcode in `Auto` mode.
    fn infer_from_read_len(bytes_after_opcode: u32) -> Option<SaveBackupType> {
        match bytes_after_opcode {
            0 | 1 => None,
            // 1-byte addr + 1-byte data is the only valid 2-byte READ sequence.
            2 => Some(SaveBackupType::Eeprom512),
            // 3 bytes cannot be Flash (3B addr + 0 data); 2-byte addr + 1-byte data is EEPROM/FRAM.
            3 => Some(SaveBackupType::Eeprom64K),
            n => match n % 4 {
                1 => Some(SaveBackupType::Eeprom512),
                2 => Some(SaveBackupType::Eeprom64K),
                3 => Some(SaveBackupType::Flash512K),
                _ => None,
            },
        }
    }

    /// Infers chip type from buffered bytes following a `0x02`/`0x0A` WRITE opcode in `Auto` mode.
    fn infer_from_write(opcode: u8, payload: &[u8]) -> Option<SaveBackupType> {
        let n = payload.len();
        if n <= 1 {
            return None;
        }
        if opcode == 0x0A {
            // `0x0A` is either EEPROM512 high-half write (1B addr + 1..=16B data -> len 2..=17)
            // or Flash `PW` Page Write (3B addr + 1..=256B data -> len 4..=259).
            if n > 17 || n % 4 == 3 || n == 4 {
                Some(SaveBackupType::Flash512K)
            } else {
                Some(SaveBackupType::Eeprom512)
            }
        } else {
            // `0x02`: WRITE (EEPROM/FRAM) or `PP` Page Program (Flash).
            match n {
                2 => Some(SaveBackupType::Eeprom512),
                3 => Some(SaveBackupType::Eeprom64K),
                4 => Some(SaveBackupType::Flash512K),
                _ => match n % 4 {
                    1 if n <= 17 => Some(SaveBackupType::Eeprom512),
                    2 if n > 130 && n <= 32 * 1024 + 2 => Some(SaveBackupType::Fram32K),
                    2 => Some(SaveBackupType::Eeprom64K),
                    3 => Some(SaveBackupType::Flash512K),
                    _ => Some(SaveBackupType::Flash512K),
                },
            }
        }
    }

    /// Loads raw `.sav` or DeSmuME `.dsv` backup bytes, auto-detecting chip capacity.
    pub fn load_save(&mut self, raw: &[u8]) {
        let trimmed = strip_dsv_footer(raw);
        if trimmed.is_empty() {
            return;
        }
        let detected = SaveBackupType::from_size_bytes(trimmed.len());
        self.set_chip_type(detected);
        let copy_len = trimmed.len().min(self.data.len());
        self.data[..copy_len].copy_from_slice(&trimmed[..copy_len]);
        if copy_len < self.data.len() {
            self.data[copy_len..].fill(0xFF);
        }
        self.dirty = false;
    }

    /// Exports the current save backup memory as raw `.sav` bytes.
    pub fn export_save(&self) -> Vec<u8> {
        self.data.clone()
    }

    /// Deasserts chip-select (called when `AUXSPICNT` bit 6 = Hold CS is 0 after a byte transfer).
    pub fn release_cs(&mut self) {
        match self.state {
            SpiState::AutoDetectRead { bytes_after_opcode } => {
                self.state = SpiState::Idle;
                if self.chip_type == SaveBackupType::Auto {
                    if let Some(inferred) = Self::infer_from_read_len(bytes_after_opcode) {
                        self.lock_auto_chip(inferred);
                    }
                }
            }
            SpiState::AutoDetectWrite { opcode } => {
                let buf = core::mem::take(&mut self.auto_write_buf);
                self.state = SpiState::Idle;
                if self.chip_type == SaveBackupType::Auto {
                    if let Some(inferred) = Self::infer_from_write(opcode, &buf) {
                        self.lock_auto_chip(inferred);
                        // Replay buffered CS-framed write through the concrete chip state machine.
                        self.status_reg |= 0x02;
                        let _ = self.transfer_byte(opcode, true);
                        for (idx, &byte) in buf.iter().enumerate() {
                            let hold = idx + 1 < buf.len();
                            let _ = self.transfer_byte(byte, hold);
                        }
                        return;
                    }
                }
                self.status_reg &= !0x02;
            }
            SpiState::WriteStatus
            | SpiState::WriteAddr { .. }
            | SpiState::WriteData { .. }
            | SpiState::PageEraseAddr
            | SpiState::SectorEraseAddr => {
                // Hardware clears WEL (bit 1) after write/erase cycle finishes.
                self.status_reg &= !0x02;
                self.write_bytes_in_cmd = 0;
                self.state = SpiState::Idle;
            }
            SpiState::DeepPowerDown => {
                // Stay powered down until RDP (0xAB).
            }
            _ => {
                self.state = SpiState::Idle;
            }
        }
    }

    /// Transfers one SPI byte (`MOSI -> MISO`). Call [`Self::release_cs`] afterwards if `hold_cs == false`.
    pub fn transfer_byte(&mut self, tx: u8, hold_cs: bool) -> u8 {
        if self.chip_type == SaveBackupType::None {
            return 0xFF;
        }

        let rx = match self.state {
            SpiState::DeepPowerDown => {
                if tx == 0xAB {
                    self.state = SpiState::Idle;
                }
                0xFF
            }
            SpiState::Idle => {
                self.cmd_opcode = tx;
                self.addr_accum = 0;
                self.id_index = 0;
                self.write_bytes_in_cmd = 0;
                match tx {
                    // WREN: Write Enable
                    0x06 => {
                        self.status_reg |= 0x02;
                        0xFF
                    }
                    // WRDI: Write Disable
                    0x04 => {
                        self.status_reg &= !0x02;
                        0xFF
                    }
                    // RDSR: Read Status Register
                    0x05 => {
                        self.state = SpiState::ReadStatus;
                        0xFF
                    }
                    // WRSR: Write Status Register
                    0x01 => {
                        self.state = SpiState::WriteStatus;
                        0xFF
                    }
                    // RDID: JEDEC ID (Flash-only)
                    0x9F => {
                        if self.chip_type == SaveBackupType::Auto {
                            self.lock_auto_chip(SaveBackupType::Flash512K);
                        }
                        self.state = SpiState::ReadId;
                        0xFF
                    }
                    // READ (0x03) or EEPROM512 high-half READ (0x0B)
                    0x03 | 0x0B => {
                        if tx == 0x0B {
                            if self.chip_type == SaveBackupType::Auto {
                                self.lock_auto_chip(SaveBackupType::Eeprom512);
                            }
                            if self.chip_type != SaveBackupType::Eeprom512 {
                                0xFF
                            } else {
                                self.addr_accum = 0x100;
                                self.addr_bytes_remaining = self.chip_type.address_bytes();
                                self.state = SpiState::ReadAddr;
                                0xFF
                            }
                        } else if self.chip_type == SaveBackupType::Auto {
                            // Blank Auto memory always reads as 0xFF; defer chip detection until CS release.
                            self.state = SpiState::AutoDetectRead {
                                bytes_after_opcode: 0,
                            };
                            0xFF
                        } else {
                            self.addr_bytes_remaining = self.chip_type.address_bytes();
                            self.state = SpiState::ReadAddr;
                            0xFF
                        }
                    }
                    // PP/WRITE (0x02) or PW/EEPROM512 high-half WRITE (0x0A)
                    0x02 | 0x0A => {
                        if (self.status_reg & 0x02) == 0 {
                            // WEL must be set to write.
                            0xFF
                        } else if self.chip_type == SaveBackupType::Auto {
                            // Buffer command bytes until CS release, then infer width and replay.
                            self.auto_write_buf.clear();
                            self.state = SpiState::AutoDetectWrite { opcode: tx };
                            0xFF
                        } else {
                            let is_eeprom512 = self.chip_type == SaveBackupType::Eeprom512;
                            if is_eeprom512 && (tx & 0x08) != 0 {
                                self.addr_accum = 0x100;
                            }
                            let and_program = self.chip_type.is_flash() && tx == 0x02;
                            self.addr_bytes_remaining = self.chip_type.address_bytes();
                            self.state = SpiState::WriteAddr { and_program };
                            0xFF
                        }
                    }
                    // PE: Page Erase (256 B, Flash-only)
                    0xDB => {
                        if self.chip_type == SaveBackupType::Auto {
                            self.lock_auto_chip(SaveBackupType::Flash512K);
                        }
                        if self.chip_type.is_flash() && (self.status_reg & 0x02) != 0 {
                            self.addr_bytes_remaining = self.chip_type.address_bytes();
                            self.state = SpiState::PageEraseAddr;
                        }
                        0xFF
                    }
                    // SE: Sector Erase (64 KiB, Flash-only)
                    0xD8 => {
                        if self.chip_type == SaveBackupType::Auto {
                            self.lock_auto_chip(SaveBackupType::Flash512K);
                        }
                        if self.chip_type.is_flash() && (self.status_reg & 0x02) != 0 {
                            self.addr_bytes_remaining = self.chip_type.address_bytes();
                            self.state = SpiState::SectorEraseAddr;
                        }
                        0xFF
                    }
                    // BE: Bulk/Chip Erase (Flash-only)
                    0xC7 => {
                        if self.chip_type == SaveBackupType::Auto {
                            self.lock_auto_chip(SaveBackupType::Flash512K);
                        }
                        if self.chip_type.is_flash() && (self.status_reg & 0x02) != 0 {
                            self.data.fill(0xFF);
                            self.dirty = true;
                            self.status_reg &= !0x02;
                        }
                        0xFF
                    }
                    // DPD: Deep Power-Down
                    0xB9 => {
                        self.state = SpiState::DeepPowerDown;
                        0xFF
                    }
                    // RDP: Release Deep Power-Down
                    0xAB => 0xFF,
                    _ => 0xFF,
                }
            }
            SpiState::AutoDetectRead { bytes_after_opcode } => {
                self.state = SpiState::AutoDetectRead {
                    bytes_after_opcode: bytes_after_opcode.saturating_add(1),
                };
                0xFF
            }
            SpiState::AutoDetectWrite { .. } => {
                if self.auto_write_buf.len() < MAX_AUTO_WRITE_BUF_BYTES {
                    self.auto_write_buf.push(tx);
                }
                0xFF
            }
            SpiState::ReadStatus => {
                // Bit 0 (WIP) is always 0 (instant completion); bit 1 = WEL; bits 2..3,7 writable.
                self.status_reg & 0x8E
            }
            SpiState::WriteStatus => {
                if (self.status_reg & 0x02) != 0 {
                    self.status_reg = (self.status_reg & 0x02) | (tx & 0x8C);
                }
                0xFF
            }
            SpiState::ReadId => {
                if let Some(id) = self.chip_type.jedec_id() {
                    let b = if (self.id_index as usize) < id.len() {
                        id[self.id_index as usize]
                    } else {
                        0x00
                    };
                    self.id_index = self.id_index.saturating_add(1);
                    b
                } else {
                    0xFF
                }
            }
            SpiState::ReadAddr => {
                self.push_address_byte(tx);
                if self.addr_bytes_remaining == 0 {
                    self.maybe_grow_auto_flash(self.addr_accum);
                    self.state = SpiState::ReadData;
                }
                0xFF
            }
            SpiState::ReadData => {
                self.maybe_grow_auto_flash(self.addr_accum);
                if self.data.is_empty() {
                    0xFF
                } else {
                    let mask = self.data.len() - 1;
                    let idx = (self.addr_accum as usize) & mask;
                    let byte = self.data[idx];
                    self.addr_accum = self.addr_accum.wrapping_add(1);
                    byte
                }
            }
            SpiState::WriteAddr { and_program } => {
                self.push_address_byte(tx);
                if self.addr_bytes_remaining == 0 {
                    self.maybe_grow_auto_flash(self.addr_accum);
                    self.write_bytes_in_cmd = 0;
                    self.state = SpiState::WriteData { and_program };
                }
                0xFF
            }
            SpiState::WriteData { and_program } => {
                if self.write_bytes_in_cmd > 0 {
                    if self.auto_detected && self.chip_type == SaveBackupType::Eeprom64K {
                        // Crossing a 128-byte page boundary in a single `0x02` CS frame is invalid
                        // on real 64K EEPROM and indicates a 32K FRAM continuous write.
                        if (self.addr_accum & 0x7F) == 0x7F
                            && (self.addr_accum as usize) + 1 < SaveBackupType::Fram32K.size_bytes()
                            && self.data[SaveBackupType::Fram32K.size_bytes()..]
                                .iter()
                                .all(|&b| b == 0xFF)
                        {
                            self.chip_type = SaveBackupType::Fram32K;
                            self.data.resize(SaveBackupType::Fram32K.size_bytes(), 0xFF);
                            self.addr_accum = self.addr_accum.wrapping_add(1);
                        } else {
                            let page_size = self.chip_type.page_size();
                            let page_mask = page_size - 1;
                            let page_base = (self.addr_accum as usize) & !page_mask;
                            let in_page = ((self.addr_accum as usize) + 1) & page_mask;
                            self.addr_accum = (page_base | in_page) as u32;
                        }
                    } else {
                        let page_size = self.chip_type.page_size();
                        let page_mask = page_size - 1;
                        let page_base = (self.addr_accum as usize) & !page_mask;
                        let in_page = ((self.addr_accum as usize) + 1) & page_mask;
                        self.addr_accum = (page_base | in_page) as u32;
                    }
                }
                if !self.data.is_empty() {
                    let total_mask = self.data.len() - 1;
                    let idx = (self.addr_accum as usize) & total_mask;
                    let new_val = if and_program { self.data[idx] & tx } else { tx };
                    if self.data[idx] != new_val {
                        self.data[idx] = new_val;
                        self.dirty = true;
                    }
                    self.write_bytes_in_cmd = self.write_bytes_in_cmd.saturating_add(1);
                }
                0xFF
            }
            SpiState::PageEraseAddr => {
                self.push_address_byte(tx);
                if self.addr_bytes_remaining == 0 {
                    self.maybe_grow_auto_flash(self.addr_accum);
                    if !self.data.is_empty() {
                        let base = ((self.addr_accum as usize) & !0xFF) % self.data.len();
                        let end = (base + 256).min(self.data.len());
                        self.data[base..end].fill(0xFF);
                        self.dirty = true;
                        self.status_reg &= !0x02;
                        self.state = SpiState::Idle;
                    }
                }
                0xFF
            }
            SpiState::SectorEraseAddr => {
                self.push_address_byte(tx);
                if self.addr_bytes_remaining == 0 {
                    self.maybe_grow_auto_flash(self.addr_accum);
                    if !self.data.is_empty() {
                        let base = ((self.addr_accum as usize) & !0xFFFF) % self.data.len();
                        let end = (base + 0x10000).min(self.data.len());
                        self.data[base..end].fill(0xFF);
                        self.dirty = true;
                        self.status_reg &= !0x02;
                        self.state = SpiState::Idle;
                    }
                }
                0xFF
            }
        };

        if !hold_cs {
            self.release_cs();
        }
        rx
    }

    #[inline]
    fn push_address_byte(&mut self, byte: u8) {
        if self.chip_type == SaveBackupType::Eeprom512 {
            // Preserve bit 8 set from opcode bit 3 (`0x0B`/`0x0A`).
            self.addr_accum = (self.addr_accum & 0x100) | (byte as u32);
        } else {
            self.addr_accum = (self.addr_accum << 8) | (byte as u32);
        }
        self.addr_bytes_remaining = self.addr_bytes_remaining.saturating_sub(1);
    }
}

/// Strips a trailing DeSmuME `.dsv` metadata footer if present.
pub fn strip_dsv_footer(raw: &[u8]) -> &[u8] {
    if raw.len() >= DSV_FOOTER_MARKER.len() {
        // Footer is typically the final ~122 bytes; search the last 256 bytes.
        let search_start = raw.len().saturating_sub(256);
        let tail = &raw[search_start..];
        if let Some(pos) = tail
            .windows(DSV_FOOTER_MARKER.len())
            .position(|w| w == DSV_FOOTER_MARKER)
        {
            return &raw[..search_start + pos];
        }
    }
    raw
}

/// Serializable guest-only cartridge runtime & SPI save state (ROM media stays external).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeState {
    pub auxspicnt: u16,
    pub auxspidata: u8,
    pub romctrl: u32,
    pub cmd: [u8; 8],
    pub transfer_pos: usize,
    pub transfer_len: usize,
    pub transfer_rom_offset: u64,
    pub active_cmd: u8,
    pub spi_backup: SpiBackup,
}

impl Default for CartridgeState {
    fn default() -> Self {
        Self {
            auxspicnt: 0,
            auxspidata: 0xFF,
            romctrl: 0,
            cmd: [0; 8],
            transfer_pos: 0,
            transfer_len: 0,
            transfer_rom_offset: 0,
            active_cmd: 0,
            spi_backup: SpiBackup::default(),
        }
    }
}

/// Streaming NDS Gamecard + SPI Save Backup controller.
///
/// Backed by [`LruBlockCache`] (64 KiB blocks) over `Box<dyn BlockStorage>` so ROMs up to
/// 512 MiB boot instantaneously without copying the whole image into RAM.
pub struct NdsCartridge {
    storage: LruBlockCache<BoxedBlockStorage>,
    header: NdsHeader,
    rom_len: u64,
    chip_id: u32,
    state: CartridgeState,
    /// Pre-allocated 16 KiB Gamecard DMA transfer buffer (zero hot-path allocations).
    transfer_buf: [u8; MAX_GAMECARD_TRANSFER_BYTES],
}

impl NdsCartridge {
    /// Mounts an NDS ROM from any synchronous [`BlockStorage`] using the default 16 MiB
    /// (256 × 64 KiB) LRU block cache.
    pub fn from_storage(storage: Box<dyn BlockStorage>) -> Result<Self, CoreError> {
        Self::from_storage_with_cache_blocks(storage, DEFAULT_WASM_CACHE_BLOCKS)
    }

    /// Mounts an NDS ROM with an explicit 64 KiB LRU cache block count.
    pub fn from_storage_with_cache_blocks(
        storage: Box<dyn BlockStorage>,
        max_cache_blocks: usize,
    ) -> Result<Self, CoreError> {
        let rom_len = storage.len();
        if rom_len < NDS_HEADER_BYTES as u64 {
            return Err(CoreError::InvalidMedia(format!(
                "NDS ROM too small: {rom_len} bytes (minimum {NDS_HEADER_BYTES})"
            )));
        }

        let mut cache = LruBlockCache::with_block_size(
            BoxedBlockStorage::new(storage),
            LRU_BLOCK_SIZE,
            max_cache_blocks,
        );

        let mut raw_header = [0u8; NDS_HEADER_BYTES];
        cache.read_exact_at(0, &mut raw_header)?;

        let arm9_rom_offset = u32::from_le_bytes([
            raw_header[0x020],
            raw_header[0x021],
            raw_header[0x022],
            raw_header[0x023],
        ]);
        let secure_area = if (SECURE_AREA_OFFSET..SECURE_AREA_END).contains(&arm9_rom_offset)
            && rom_len >= SECURE_AREA_OFFSET as u64 + 8
        {
            let avail = (rom_len - SECURE_AREA_OFFSET as u64).min(0x4000) as usize;
            let mut buf = vec![0u8; avail];
            cache.read_exact_at(SECURE_AREA_OFFSET as u64, &mut buf)?;
            Some(buf)
        } else {
            None
        };

        let header = NdsHeader::parse(&raw_header, secure_area.as_deref())?;
        let chip_id = compute_chip_id(rom_len.max(header.declared_chip_size_bytes()));

        Ok(Self {
            storage: cache,
            header,
            rom_len,
            chip_id,
            state: CartridgeState::default(),
            transfer_buf: [0xFFu8; MAX_GAMECARD_TRANSFER_BYTES],
        })
    }

    /// Convenience constructor mounting an in-memory ROM `Vec<u8>`.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, CoreError> {
        Self::from_storage(Box::new(MemoryBlockStorage::new_read_only(bytes)))
    }

    #[inline]
    pub fn header(&self) -> &NdsHeader {
        &self.header
    }

    #[inline]
    pub const fn rom_len(&self) -> u64 {
        self.rom_len
    }

    /// Enforces clean-room policy: encrypted Secure Area ROMs require local user BYO-BIOS
    /// (`nds-bios7` / `nds-bios9`) because zero proprietary Blowfish keytables are committed.
    pub fn require_decrypted_or_bios(&self, has_byo_bios: bool) -> Result<(), CoreError> {
        if self.header.is_secure_area_encrypted() && !has_byo_bios {
            return Err(CoreError::EncryptedMediaUnsupported(
                "encrypted NDS Secure Area requires local BYO nds-bios7/nds-bios9 firmware",
            ));
        }
        Ok(())
    }

    #[inline]
    pub const fn chip_id(&self) -> u32 {
        self.chip_id
    }

    #[inline]
    pub fn cache_stats(&self) -> LruCacheStats {
        self.storage.stats()
    }

    #[inline]
    pub fn spi_backup(&self) -> &SpiBackup {
        &self.state.spi_backup
    }

    #[inline]
    pub fn spi_backup_mut(&mut self) -> &mut SpiBackup {
        &mut self.state.spi_backup
    }

    #[inline]
    pub fn load_save(&mut self, bytes: &[u8]) {
        self.state.spi_backup.load_save(bytes);
    }

    #[inline]
    pub fn export_save(&self) -> Vec<u8> {
        self.state.spi_backup.export_save()
    }

    /// Captures guest-only cartridge & SPI save state for `.wstate` serialization.
    pub fn snapshot(&self) -> CartridgeState {
        self.state.clone()
    }

    /// Restores guest-only cartridge & SPI save state and refills any in-flight transfer buffer.
    pub fn restore(&mut self, state: CartridgeState) {
        self.state = state;
        if self.state.transfer_len > 0 && self.state.transfer_len <= MAX_GAMECARD_TRANSFER_BYTES {
            self.fill_transfer_buffer(
                self.state.active_cmd,
                self.state.transfer_rom_offset,
                self.state.transfer_len,
            );
        }
    }

    /// Reads ROM bytes synchronously through the 64 KiB LRU block cache (0xFF past EOF).
    pub fn read_rom_bytes(&mut self, offset: u64, out: &mut [u8]) -> Result<(), StorageError> {
        read_rom_from_cache(&mut self.storage, self.rom_len, offset, out)
    }

    /// Reads `AUXSPICNT` (`$0400_01A0`).
    #[inline]
    pub const fn read_auxspicnt(&self) -> u16 {
        // Bit 7 (SPI Busy) is always 0 because transfers complete synchronously.
        self.state.auxspicnt & !0x0080
    }

    /// Writes `AUXSPICNT` (`$0400_01A0`).
    ///
    /// Note: on NDS hardware, clearing bit 6 (Hold CS) while remaining in SPI mode instructs the
    /// controller to deassert CS *after* the next `AUXSPIDATA` transfer completes; CS is released
    /// immediately only if the slot or SPI mode itself is disabled.
    #[inline]
    pub fn write_auxspicnt(&mut self, val: u16) {
        let was_spi = (self.state.auxspicnt & ((1 << 15) | (1 << 13))) == ((1 << 15) | (1 << 13));
        self.state.auxspicnt = val & 0xE043;
        let now_spi = (self.state.auxspicnt & ((1 << 15) | (1 << 13))) == ((1 << 15) | (1 << 13));
        if was_spi && !now_spi {
            self.state.spi_backup.release_cs();
        }
    }

    /// Reads `AUXSPIDATA` (`$0400_01A2`).
    #[inline]
    pub const fn read_auxspidata(&self) -> u8 {
        self.state.auxspidata
    }

    /// Writes `AUXSPIDATA` (`$0400_01A2`), executing a synchronous SPI backup byte transfer
    /// when `AUXSPICNT` Slot Enable (bit 15) and SPI Mode (bit 13) are active.
    pub fn write_auxspidata(&mut self, tx: u8) {
        let enabled = (self.state.auxspicnt & (1 << 15)) != 0;
        let spi_mode = (self.state.auxspicnt & (1 << 13)) != 0;
        if enabled && spi_mode {
            let hold_cs = (self.state.auxspicnt & (1 << 6)) != 0;
            self.state.auxspidata = self.state.spi_backup.transfer_byte(tx, hold_cs);
        } else {
            self.state.auxspidata = 0xFF;
        }
    }

    /// Reads `ROMCTRL` (`$0400_01A4`).
    #[inline]
    pub const fn read_romctrl(&self) -> u32 {
        self.state.romctrl
    }

    /// Writes a byte to the 8-byte Gamecard command register (`$0400_01A8..$0400_01AF`).
    #[inline]
    pub fn write_cmd_byte(&mut self, idx: usize, val: u8) {
        if idx < 8 {
            self.state.cmd[idx] = val;
        }
    }

    /// Reads a byte from the 8-byte Gamecard command register.
    #[inline]
    pub const fn read_cmd_byte(&self, idx: usize) -> u8 {
        if idx < 8 {
            self.state.cmd[idx]
        } else {
            0
        }
    }

    /// Writes the lower 32-bit half of the Gamecard command (`$0400_01A8`).
    #[inline]
    pub fn write_cmd_lo(&mut self, val: u32) {
        self.state.cmd[0..4].copy_from_slice(&val.to_le_bytes());
    }

    /// Writes the upper 32-bit half of the Gamecard command (`$0400_01AC`).
    #[inline]
    pub fn write_cmd_hi(&mut self, val: u32) {
        self.state.cmd[4..8].copy_from_slice(&val.to_le_bytes());
    }

    /// Writes `ROMCTRL` (`$0400_01A4`). Returns `true` if a zero-length command immediately raises
    /// the Gamecard transfer-complete IRQ.
    pub fn write_romctrl(&mut self, val: u32) -> bool {
        // Bit 23 (DRQ) is read-only from CPU; preservewritable control bits.
        self.state.romctrl = (val & !(1 << 23)) | (self.state.romctrl & (1 << 23));

        let start = (val & (1 << 31)) != 0;
        let slot_enabled = (self.state.auxspicnt & (1 << 15)) != 0;
        if !start || !slot_enabled {
            return false;
        }

        let size_code = (val >> 24) & 0x07;
        let transfer_len = match size_code {
            0 => 0,
            1..=6 => 0x100usize << size_code,
            7 => 4,
            _ => 0,
        };

        self.state.active_cmd = self.state.cmd[0];
        self.state.transfer_pos = 0;
        self.state.transfer_len = transfer_len.min(MAX_GAMECARD_TRANSFER_BYTES);

        if self.state.transfer_len == 0 {
            self.state.romctrl &= !((1 << 31) | (1 << 23));
            return (self.state.auxspicnt & (1 << 14)) != 0;
        }

        let rom_off = match self.state.active_cmd {
            0x00 => 0,
            0xB7 => {
                let raw_addr = u32::from_be_bytes([
                    self.state.cmd[1],
                    self.state.cmd[2],
                    self.state.cmd[3],
                    self.state.cmd[4],
                ]);
                // Hardware redirects unencrypted 0xB7 reads below 0x8000 to 0x8000 + (addr & 0x1FF).
                let effective = if raw_addr < SECURE_AREA_END {
                    SECURE_AREA_END + (raw_addr & 0x1FF)
                } else {
                    raw_addr
                };
                effective as u64
            }
            _ => 0,
        };

        self.state.transfer_rom_offset = rom_off;
        self.fill_transfer_buffer(self.state.active_cmd, rom_off, self.state.transfer_len);
        // Set Busy (bit 31) and Data-Word Ready (bit 23).
        self.state.romctrl |= (1 << 31) | (1 << 23);
        false
    }

    fn fill_transfer_buffer(&mut self, opcode: u8, rom_offset: u64, len: usize) {
        let len = len.min(MAX_GAMECARD_TRANSFER_BYTES);
        match opcode {
            // Dummy command: returns 0xFF bytes.
            0x9F => {
                self.transfer_buf[..len].fill(0xFF);
            }
            // Header read (0x0000..0x0FFF mirrored every 4 KiB).
            0x00 => {
                let mut done = 0;
                while done < len {
                    let chunk = (len - done).min(0x1000);
                    let _ = read_rom_from_cache(
                        &mut self.storage,
                        self.rom_len,
                        0,
                        &mut self.transfer_buf[done..done + chunk],
                    );
                    done += chunk;
                }
            }
            // Chip ID (0x90 or 0xB8).
            0x90 | 0xB8 => {
                let id_bytes = self.chip_id.to_le_bytes();
                for chunk in self.transfer_buf[..len].chunks_exact_mut(4) {
                    chunk.copy_from_slice(&id_bytes);
                }
            }
            // Unencrypted ROM data read (0xB7).
            0xB7 => {
                let _ = read_rom_from_cache(
                    &mut self.storage,
                    self.rom_len,
                    rom_offset,
                    &mut self.transfer_buf[..len],
                );
            }
            _ => {
                self.transfer_buf[..len].fill(0xFF);
            }
        }
    }

    /// Reads the next 32-bit word from `GAMECARD_DATA` (`$0410_0010`).
    /// Returns `(word, transfer_complete_irq)`.
    pub fn read_gamecard_data(&mut self) -> (u32, bool) {
        if (self.state.romctrl & (1 << 23)) == 0
            || self.state.transfer_pos >= self.state.transfer_len
        {
            return (0xFFFF_FFFF, false);
        }

        let pos = self.state.transfer_pos;
        let word = u32::from_le_bytes([
            self.transfer_buf[pos],
            self.transfer_buf[pos + 1],
            self.transfer_buf[pos + 2],
            self.transfer_buf[pos + 3],
        ]);
        self.state.transfer_pos += 4;

        let mut irq = false;
        if self.state.transfer_pos >= self.state.transfer_len {
            self.state.romctrl &= !((1 << 31) | (1 << 23));
            self.state.transfer_len = 0;
            self.state.transfer_pos = 0;
            irq = (self.state.auxspicnt & (1 << 14)) != 0;
        }
        (word, irq)
    }

    /// Returns `true` when `ROMCTRL` Data-Word Ready (DRQ, bit 23) is asserted.
    #[inline]
    pub const fn data_ready(&self) -> bool {
        (self.state.romctrl & (1 << 23)) != 0
    }

    /// Returns the current byte cursor within the active Gamecard transfer buffer.
    #[inline]
    pub const fn transfer_pos(&self) -> usize {
        self.state.transfer_pos
    }
}

fn read_rom_from_cache(
    cache: &mut LruBlockCache<BoxedBlockStorage>,
    rom_len: u64,
    offset: u64,
    out: &mut [u8],
) -> Result<(), StorageError> {
    if out.is_empty() {
        return Ok(());
    }
    if offset >= rom_len {
        out.fill(0xFF);
        return Ok(());
    }
    let avail = (rom_len - offset).min(out.len() as u64) as usize;
    if avail > 0 {
        cache.read_exact_at(offset, &mut out[..avail])?;
    }
    if avail < out.len() {
        out[avail..].fill(0xFF);
    }
    Ok(())
}

/// Computes a standard NDS cartridge 32-bit chip ID from total chip capacity in bytes.
pub const fn compute_chip_id(size_bytes: u64) -> u32 {
    // Byte 0: manufacturer ID (0xC2 standard).
    // Byte 1: size encoding (<=128 MiB: (MiB - 1); 256 MiB: 0xFF; 512 MiB: 0xFE).
    let size_mb = size_bytes.div_ceil(1024 * 1024);
    let size_code: u8 = if size_mb <= 1 {
        0x00
    } else if size_mb <= 128 {
        (size_mb - 1) as u8
    } else if size_mb <= 256 {
        0xFF
    } else {
        0xFE
    };
    0x0000_00C2 | ((size_code as u32) << 8)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic >64 MiB virtual BlockStorage that generates deterministic bytes on demand
    /// without allocating 128 MiB in RAM — proves instant chunked LRU streaming!
    struct VirtualLargeRom {
        total_len: u64,
        header: [u8; NDS_HEADER_BYTES],
        read_calls: u64,
    }

    impl VirtualLargeRom {
        fn new(total_len: u64) -> Self {
            let mut header = [0u8; NDS_HEADER_BYTES];
            header[0x000..0x009].copy_from_slice(b"BIGROM128");
            header[0x00C..0x010].copy_from_slice(b"NBGE");
            header[0x010..0x012].copy_from_slice(b"01");
            header[0x014] = 10; // 128 KiB << 10 = 128 MiB
                                // Homebrew arm9 offset outside 0x4000..0x8000 -> SecureAreaStatus::None
            header[0x020..0x024].copy_from_slice(&0x0000_8000u32.to_le_bytes());
            header[0x024..0x028].copy_from_slice(&0x0200_0000u32.to_le_bytes());
            header[0x028..0x02C].copy_from_slice(&0x0200_0000u32.to_le_bytes());
            header[0x02C..0x030].copy_from_slice(&0x0001_0000u32.to_le_bytes());
            header[0x030..0x034].copy_from_slice(&0x0002_0000u32.to_le_bytes());
            header[0x034..0x038].copy_from_slice(&0x0238_0000u32.to_le_bytes());
            header[0x038..0x03C].copy_from_slice(&0x0238_0000u32.to_le_bytes());
            header[0x03C..0x040].copy_from_slice(&0x0000_4000u32.to_le_bytes());
            let crc = crc16_nds(0xFFFF, &header[0x000..0x15E]);
            header[0x15E..0x160].copy_from_slice(&crc.to_le_bytes());
            Self {
                total_len,
                header,
                read_calls: 0,
            }
        }

        #[inline]
        fn byte_at(&self, offset: u64) -> u8 {
            if offset < NDS_HEADER_BYTES as u64 {
                self.header[offset as usize]
            } else {
                ((offset >> 16) ^ (offset.wrapping_mul(31) >> 3)) as u8
            }
        }
    }

    impl BlockStorage for VirtualLargeRom {
        fn len(&self) -> u64 {
            self.total_len
        }

        fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
            self.read_calls += 1;
            if offset > self.total_len {
                return Err(StorageError::OutOfBounds {
                    offset,
                    len: out.len(),
                    capacity: self.total_len,
                });
            }
            let avail = (self.total_len - offset).min(out.len() as u64) as usize;
            for (i, dst) in out[..avail].iter_mut().enumerate() {
                *dst = self.byte_at(offset + i as u64);
            }
            Ok(avail)
        }
    }

    #[test]
    fn large_128mib_rom_streams_through_lru_and_gamecard_commands() {
        let total = 128u64 * 1024 * 1024;
        let virtual_rom = VirtualLargeRom::new(total);
        let mut cart =
            NdsCartridge::from_storage_with_cache_blocks(Box::new(virtual_rom), 4).unwrap();

        assert_eq!(cart.header().title_str(), "BIGROM128");
        assert_eq!(cart.header().gamecode_str(), "NBGE");
        assert!(cart.header().header_crc_valid);
        assert_eq!(cart.header().secure_area_status, SecureAreaStatus::None);
        assert_eq!(cart.header().declared_chip_size_bytes(), total);
        assert_eq!(cart.cache_stats().resident_blocks, 1); // Only block 0 loaded at mount!

        // Enable slot + IRQ in AUXSPICNT
        cart.write_auxspicnt((1 << 15) | (1 << 14));

        // 0x9F dummy read (512 bytes: size code 1)
        cart.write_cmd_lo(0x9F);
        cart.write_cmd_hi(0);
        assert!(!cart.write_romctrl((1 << 31) | (1 << 24)));
        assert!(cart.data_ready());
        let (w0, irq0) = cart.read_gamecard_data();
        assert_eq!(w0, 0xFFFF_FFFF);
        assert!(!irq0);

        // Drain rest of 0x9F
        let mut last_irq = false;
        for _ in 1..(512 / 4) {
            let (_, irq) = cart.read_gamecard_data();
            last_irq = irq;
        }
        assert!(last_irq);
        assert!(!cart.data_ready());

        // 0x90 chip ID read (4 bytes: size code 7)
        cart.write_cmd_lo(0x90);
        cart.write_cmd_hi(0);
        cart.write_romctrl((1 << 31) | (7 << 24));
        let (id, irq) = cart.read_gamecard_data();
        assert_eq!(id, cart.chip_id());
        assert_eq!(id, 0x0000_7FC2);
        assert!(irq);

        // 0x00 header read (512 bytes)
        cart.write_cmd_lo(0x00);
        cart.write_cmd_hi(0);
        cart.write_romctrl((1 << 31) | (1 << 24));
        let (hdr_w0, _) = cart.read_gamecard_data();
        assert_eq!(&hdr_w0.to_le_bytes(), b"BIGR");

        // 0xB7 unencrypted read deep at 100 MiB offset (0x0640_0000)
        let target_addr: u32 = 0x0640_0100;
        let be = target_addr.to_be_bytes();
        cart.write_cmd_byte(0, 0xB7);
        cart.write_cmd_byte(1, be[0]);
        cart.write_cmd_byte(2, be[1]);
        cart.write_cmd_byte(3, be[2]);
        cart.write_cmd_byte(4, be[3]);
        cart.write_romctrl((1 << 31) | (1 << 24)); // 512 bytes
        let (deep_w, _) = cart.read_gamecard_data();
        let ref_rom = VirtualLargeRom::new(total);
        let expected = u32::from_le_bytes([
            ref_rom.byte_at(target_addr as u64),
            ref_rom.byte_at(target_addr as u64 + 1),
            ref_rom.byte_at(target_addr as u64 + 2),
            ref_rom.byte_at(target_addr as u64 + 3),
        ]);
        assert_eq!(deep_w, expected);
        assert!(cart.cache_stats().resident_blocks <= 4);
    }

    #[test]
    fn secure_area_detection_without_blowfish_keys() {
        // Decrypted secure area with "encryObj" marker
        let mut rom_dec = vec![0u8; 0x8000];
        rom_dec[0x020..0x024].copy_from_slice(&0x4000u32.to_le_bytes());
        rom_dec[0x4000..0x4008].copy_from_slice(b"encryObj");
        let cart_dec = NdsCartridge::from_bytes(rom_dec).unwrap();
        assert_eq!(
            cart_dec.header().secure_area_status,
            SecureAreaStatus::Decrypted
        );
        assert!(!cart_dec.header().is_secure_area_encrypted());
        assert!(cart_dec.require_decrypted_or_bios(false).is_ok());

        // Encrypted secure area (random bytes, mismatched CRC)
        let mut rom_enc = vec![0u8; 0x8000];
        rom_enc[0x020..0x024].copy_from_slice(&0x4000u32.to_le_bytes());
        rom_enc[0x06C..0x06E].copy_from_slice(&0x1234u16.to_le_bytes());
        rom_enc[0x4000..0x4008].copy_from_slice(&[0x99, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22]);
        let cart_enc = NdsCartridge::from_bytes(rom_enc).unwrap();
        assert_eq!(
            cart_enc.header().secure_area_status,
            SecureAreaStatus::Encrypted
        );
        assert!(cart_enc.header().is_secure_area_encrypted());
        assert!(matches!(
            cart_enc.require_decrypted_or_bios(false),
            Err(CoreError::EncryptedMediaUnsupported(_))
        ));
        assert!(cart_enc.require_decrypted_or_bios(true).is_ok());
    }

    #[test]
    fn spi_backup_eeprom_flash_fram_and_dsv_round_trip() {
        // 1. Flash 512K: JEDEC RDID, WREN, PP, READ, PW, SE, BE
        let mut flash = SpiBackup::new(SaveBackupType::Flash512K);
        // RDID
        flash.transfer_byte(0x9F, true);
        let id = [
            flash.transfer_byte(0x00, true),
            flash.transfer_byte(0x00, true),
            flash.transfer_byte(0x00, false),
        ];
        assert_eq!(id, [0x20, 0x40, 0x13]);

        // WREN + RDSR
        flash.transfer_byte(0x06, false);
        flash.transfer_byte(0x05, true);
        assert_eq!(flash.transfer_byte(0x00, false) & 0x02, 0x02);

        // Page Program (0x02) at 0x010002
        flash.transfer_byte(0x02, true);
        flash.transfer_byte(0x01, true);
        flash.transfer_byte(0x00, true);
        flash.transfer_byte(0x02, true);
        flash.transfer_byte(0xAB, true);
        flash.transfer_byte(0xCD, false);
        assert!(flash.is_dirty());

        // READ (0x03) at 0x010002
        flash.transfer_byte(0x03, true);
        flash.transfer_byte(0x01, true);
        flash.transfer_byte(0x00, true);
        flash.transfer_byte(0x02, true);
        assert_eq!(flash.transfer_byte(0x00, true), 0xAB);
        assert_eq!(flash.transfer_byte(0x00, false), 0xCD);

        // Sector Erase (0xD8) clears sector 0x010000
        flash.transfer_byte(0x06, false);
        flash.transfer_byte(0xD8, true);
        flash.transfer_byte(0x01, true);
        flash.transfer_byte(0x00, true);
        flash.transfer_byte(0x00, false);
        assert_eq!(flash.data()[0x010002], 0xFF);

        // 2. EEPROM 512B high-half addressing via opcode bit 3 (0x0A / 0x0B)
        let mut eep = SpiBackup::new(SaveBackupType::Eeprom512);
        eep.transfer_byte(0x06, false);
        eep.transfer_byte(0x0A, true); // write high half (0x100 + 0x05)
        eep.transfer_byte(0x05, true);
        eep.transfer_byte(0x5A, false);
        eep.transfer_byte(0x0B, true); // read high half (0x100 + 0x05)
        eep.transfer_byte(0x05, true);
        assert_eq!(eep.transfer_byte(0x00, false), 0x5A);

        // 3. FRAM 32K + .dsv footer stripping + serde round-trip
        let mut raw_dsv = vec![0x33u8; 32 * 1024];
        raw_dsv[42] = 0x7E;
        raw_dsv.extend_from_slice(b"|<--Snip Above Here to create a raw sav");
        let mut fram = SpiBackup::default();
        fram.load_save(&raw_dsv);
        assert_eq!(fram.chip_type(), SaveBackupType::Fram32K);
        assert_eq!(fram.export_save().len(), 32 * 1024);
        assert_eq!(fram.export_save()[42], 0x7E);

        let encoded = postcard::to_allocvec(&fram).unwrap();
        let decoded: SpiBackup = postcard::from_bytes(&encoded).unwrap();
        assert_eq!(decoded, fram);
    }

    fn spi_tx_frame(spi: &mut SpiBackup, bytes: &[u8]) -> Vec<u8> {
        let mut rx = Vec::with_capacity(bytes.len());
        for (i, &b) in bytes.iter().enumerate() {
            let hold = i + 1 < bytes.len();
            rx.push(spi.transfer_byte(b, hold));
        }
        rx
    }

    #[test]
    fn spi_backup_auto_deferred_cs_detection_and_write_verify_roundtrips() {
        // 1. Auto READ (0x03) detects Eeprom512 (1B addr: % 4 == 1), Eeprom64K (2B addr: % 4 == 2),
        //    and Flash512K (3B addr: % 4 == 3), returning 0xFF while blank and deferring on % 4 == 0.
        let mut e512_r = SpiBackup::default();
        assert_eq!(e512_r.chip_type(), SaveBackupType::Auto);
        let rx = spi_tx_frame(&mut e512_r, &[0x03, 0x10, 0, 0, 0, 0]); // 1B addr + 4B data -> 5
        assert_eq!(&rx[2..], &[0xFF; 4]);
        assert_eq!(e512_r.chip_type(), SaveBackupType::Eeprom512);

        let mut e64k_r = SpiBackup::default();
        // Ambiguous 4-byte READ (e.g. 2B+2B or 3B+1B): returns 0xFF and stays Auto until unambiguous.
        let rx_amb = spi_tx_frame(&mut e64k_r, &[0x03, 0x00, 0x10, 0, 0]);
        assert_eq!(&rx_amb[3..], &[0xFF; 2]);
        assert_eq!(e64k_r.chip_type(), SaveBackupType::Auto);
        // 2B addr + 16B data (18 % 4 == 2) locks Eeprom64K (covers 8K EEPROM, 32K FRAM, 64K EEPROM).
        let mut read_16 = vec![0x03, 0xF7, 0x30];
        read_16.extend_from_slice(&[0u8; 16]);
        let rx_e64 = spi_tx_frame(&mut e64k_r, &read_16);
        assert!(rx_e64[3..].iter().all(|&b| b == 0xFF));
        assert_eq!(e64k_r.chip_type(), SaveBackupType::Eeprom64K);

        // EEPROM 0x02 overwrites directly (turning 0 bits back to 1 without AND-masking!).
        spi_tx_frame(&mut e64k_r, &[0x06]);
        spi_tx_frame(&mut e64k_r, &[0x02, 0xF7, 0x30, 0x12, 0x34, 0x56, 0x78]);
        spi_tx_frame(&mut e64k_r, &[0x06]);
        spi_tx_frame(&mut e64k_r, &[0x02, 0xF7, 0x30, 0xFE, 0xDC, 0xBA, 0x98]);
        let ver = spi_tx_frame(&mut e64k_r, &[0x03, 0xF7, 0x30, 0, 0, 0, 0]);
        assert_eq!(&ver[3..], &[0xFE, 0xDC, 0xBA, 0x98]);

        let mut fl_r = SpiBackup::default();
        let rx_fl = spi_tx_frame(&mut fl_r, &[0x03, 0x00, 0x10, 0x00, 0, 0, 0, 0]); // 3B + 4B -> 7
        assert_eq!(&rx_fl[4..], &[0xFF; 4]);
        assert_eq!(fl_r.chip_type(), SaveBackupType::Flash512K);

        // 2. Auto WRITE (0x02 / 0x0A) buffers until release_cs(), infers width, resizes, and replays!
        // 2a. Eeprom512 via 0x0A high-half write (1B addr + 4B payload -> len 5 <= 17, % 4 == 1)
        let mut e512_w = SpiBackup::default();
        spi_tx_frame(&mut e512_w, &[0x06]);
        spi_tx_frame(&mut e512_w, &[0x0A, 0x20, 0xA1, 0xB2, 0xC3, 0xD4]);
        assert_eq!(e512_w.chip_type(), SaveBackupType::Eeprom512);
        let ver512 = spi_tx_frame(&mut e512_w, &[0x0B, 0x20, 0, 0, 0, 0]);
        assert_eq!(&ver512[2..], &[0xA1, 0xB2, 0xC3, 0xD4]);

        // 2b. Eeprom64K via 0x02 CARD_WriteAndVerifyBackup (2B addr 0xF700 + 128B full page -> len 130)
        //     followed by NitroSDK page-split write across 128B boundary at 0xF730 (80B + 48B).
        let mut e64k_w = SpiBackup::default();
        spi_tx_frame(&mut e64k_w, &[0x06]);
        let mut write_128 = vec![0x02, 0xF7, 0x00];
        let payload_128: Vec<u8> = (0..128u8).map(|i| i.wrapping_mul(3) ^ 0x5A).collect();
        write_128.extend_from_slice(&payload_128);
        spi_tx_frame(&mut e64k_w, &write_128);
        assert_eq!(e64k_w.chip_type(), SaveBackupType::Eeprom64K);
        let mut read_128 = vec![0x03, 0xF7, 0x00];
        read_128.extend_from_slice(&[0u8; 128]);
        let ver64 = spi_tx_frame(&mut e64k_w, &read_128);
        assert_eq!(&ver64[3..], payload_128.as_slice());

        // Cross-page NitroSDK write at 0xF730 (80B to 0xF730..0xF77F + 48B to 0xF780..0xF7AF)
        let split_payload: Vec<u8> = (0..128u8).map(|i| i.wrapping_mul(7) ^ 0xA5).collect();
        spi_tx_frame(&mut e64k_w, &[0x06]);
        let mut part1 = vec![0x02, 0xF7, 0x30];
        part1.extend_from_slice(&split_payload[..80]);
        spi_tx_frame(&mut e64k_w, &part1);
        spi_tx_frame(&mut e64k_w, &[0x06]);
        let mut part2 = vec![0x02, 0xF7, 0x80];
        part2.extend_from_slice(&split_payload[80..]);
        spi_tx_frame(&mut e64k_w, &part2);
        let mut read_split = vec![0x03, 0xF7, 0x30];
        read_split.extend_from_slice(&[0u8; 128]);
        let ver_split = spi_tx_frame(&mut e64k_w, &read_split);
        assert_eq!(&ver_split[3..], split_payload.as_slice());

        // 2c. Short 1-byte WRITEs: 1B+1B -> Eeprom512, 2B+1B -> Eeprom64K, 3B+1B -> Flash512K
        let mut w1 = SpiBackup::default();
        spi_tx_frame(&mut w1, &[0x06]);
        spi_tx_frame(&mut w1, &[0x02, 0x07, 0x42]);
        assert_eq!(w1.chip_type(), SaveBackupType::Eeprom512);
        assert_eq!(w1.data()[0x07], 0x42);

        let mut w2 = SpiBackup::default();
        spi_tx_frame(&mut w2, &[0x06]);
        spi_tx_frame(&mut w2, &[0x02, 0x01, 0x23, 0x77]);
        assert_eq!(w2.chip_type(), SaveBackupType::Eeprom64K);
        assert_eq!(w2.data()[0x0123], 0x77);

        // 2d. FRAM 32K: auto-detected via >128B continuous write after initial READ
        let mut fram_auto = SpiBackup::default();
        spi_tx_frame(&mut fram_auto, &[0x03, 0x00, 0x00, 0, 0, 0, 0]);
        assert_eq!(fram_auto.chip_type(), SaveBackupType::Eeprom64K);
        spi_tx_frame(&mut fram_auto, &[0x06]);
        let mut fram_wr = vec![0x02, 0x00, 0x00];
        let payload_256: Vec<u8> = (0..=255u8).collect();
        fram_wr.extend_from_slice(&payload_256);
        spi_tx_frame(&mut fram_auto, &fram_wr);
        assert_eq!(fram_auto.chip_type(), SaveBackupType::Fram32K);
        assert_eq!(&fram_auto.data()[..256], payload_256.as_slice());

        // 2e. Flash512K via 0x0A PW (3B addr + 32B payload -> len 35 > 17) & 0x02 PP AND-masking
        let mut fl_w = SpiBackup::default();
        spi_tx_frame(&mut fl_w, &[0x06]);
        let mut fl_pw = vec![0x0A, 0x01, 0x23, 0x00];
        fl_pw.extend_from_slice(&[0xF0u8; 32]);
        spi_tx_frame(&mut fl_w, &fl_pw);
        assert_eq!(fl_w.chip_type(), SaveBackupType::Flash512K);
        assert_eq!(&fl_w.data()[0x012300..0x012320], &[0xF0u8; 32]);
        // Flash 0x02 PP clears bits (`0xF0 & 0x3C == 0x30`), while Flash 0x0A PW overwrites directly.
        spi_tx_frame(&mut fl_w, &[0x06]);
        spi_tx_frame(&mut fl_w, &[0x02, 0x01, 0x23, 0x00, 0x3C]);
        assert_eq!(fl_w.data()[0x012300], 0x30);
        spi_tx_frame(&mut fl_w, &[0x06]);
        spi_tx_frame(&mut fl_w, &[0x0A, 0x01, 0x23, 0x00, 0xAA]);
        assert_eq!(fl_w.data()[0x012300], 0xAA);

        // 3. Flash-only opcodes + auto-growth (Flash512K -> Flash1M -> Flash8M)
        let mut fl_grow = SpiBackup::default();
        let id = spi_tx_frame(&mut fl_grow, &[0x9F, 0, 0, 0]);
        assert_eq!(&id[1..], &[0x20, 0x40, 0x13]);
        assert_eq!(fl_grow.chip_type(), SaveBackupType::Flash512K);

        spi_tx_frame(&mut fl_grow, &[0x06]);
        spi_tx_frame(&mut fl_grow, &[0x0A, 0x09, 0x00, 0x10, 0x55]); // 576 KiB -> Flash1M
        assert_eq!(fl_grow.chip_type(), SaveBackupType::Flash1M);
        assert_eq!(fl_grow.data()[0x090010], 0x55);

        spi_tx_frame(&mut fl_grow, &[0x06]);
        spi_tx_frame(&mut fl_grow, &[0x0A, 0x20, 0x00, 0x20, 0x99]); // 2 MiB -> Flash8M
        assert_eq!(fl_grow.chip_type(), SaveBackupType::Flash8M);
        assert_eq!(fl_grow.data()[0x090010], 0x55);
        assert_eq!(fl_grow.data()[0x200020], 0x99);
    }
}
