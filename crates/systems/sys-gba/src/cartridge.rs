// SPDX-License-Identifier: MIT
//! Clean-room GBA Cartridge loader (`<= 32 MiB`), header parser, auto-detected Save Backup
//! hardware (SRAM 32 KiB, EEPROM 512 B / 8 KiB serial protocol, Flash 64 KiB / 128 KiB with
//! Macronix / Sanyo / SST / Panasonic chip IDs and JEDEC erase/write/bank commands), and
//! cartridge GPIO Seiko S-3511A deterministic RTC (`0x0800_00C4..=0x0800_00C8`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError};
use wasmulator_runtime_common::sha256;

/// Maximum supported GBA Game Pak ROM size (`32 MiB`).
pub const MAX_GBA_ROM_BYTES: usize = 32 * 1024 * 1024;
/// Standard GBA cartridge header length (`192` bytes).
pub const GBA_HEADER_BYTES: usize = 0xC0;

/// Battery-backed SRAM size (`32 KiB`).
pub const SRAM_BYTES: usize = 32 * 1024;
/// Small serial EEPROM size (`512` bytes, 6-bit block address).
pub const EEPROM_512_BYTES: usize = 512;
/// Large serial EEPROM size (`8 KiB`, 14-bit block address).
pub const EEPROM_8K_BYTES: usize = 8 * 1024;
/// Single-bank Flash save size (`64 KiB`).
pub const FLASH_64K_BYTES: usize = 64 * 1024;
/// Dual-bank Flash save size (`128 KiB`).
pub const FLASH_128K_BYTES: usize = 128 * 1024;

/// Optional 16-byte magic-tagged RTC footer appended to exported save bytes when RTC is active.
const RTC_SAVE_FOOTER_MAGIC: [u8; 8] = *b"WMLTRTC1";
const RTC_SAVE_FOOTER_BYTES: usize = 16;

/// Parsed GBA cartridge header (`0x00..0xC0`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GbaHeader {
    pub title: String,
    pub game_code: [u8; 4],
    pub maker_code: [u8; 2],
    pub fixed_val: u8,
    pub version: u8,
    pub complement: u8,
    pub complement_valid: bool,
}

impl GbaHeader {
    /// Parses a GBA ROM header slice (gracefully handles small homebrew images `< 0xC0` bytes).
    pub fn parse(rom: &[u8]) -> Self {
        if rom.len() < 0xBE {
            return Self::default();
        }
        let raw_title = &rom[0xA0..0xAC];
        let end = raw_title
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw_title.len());
        let title: String = raw_title[..end]
            .iter()
            .map(|&b| {
                if b.is_ascii_graphic() || b == b' ' {
                    b as char
                } else {
                    ' '
                }
            })
            .collect::<String>()
            .trim_end()
            .to_string();

        let game_code = [rom[0xAC], rom[0xAD], rom[0xAE], rom[0xAF]];
        let maker_code = [rom[0xB0], rom[0xB1]];
        let fixed_val = rom[0xB2];
        let version = rom[0xBC];
        let complement = rom[0xBD];

        let mut chk: u8 = 0;
        for &b in &rom[0xA0..0xBD] {
            chk = chk.wrapping_sub(b);
        }
        chk = chk.wrapping_sub(0x19);

        Self {
            title,
            game_code,
            maker_code,
            fixed_val,
            version,
            complement,
            complement_valid: chk == complement,
        }
    }

    /// Returns the 4-byte ASCII game code as a lossy string.
    pub fn game_code_str(&self) -> String {
        self.game_code
            .iter()
            .map(|&b| if b.is_ascii_graphic() { b as char } else { '.' })
            .collect()
    }
}

/// Auto-detected GBA cartridge save backup media kind.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SaveType {
    /// Undetected at load time: resolves dynamically on first SRAM, Flash JEDEC, or EEPROM DMA3 access.
    #[default]
    Auto,
    Sram32K,
    EepromAuto,
    Eeprom512,
    Eeprom8K,
    Flash64K,
    Flash128K,
}

/// Supported JEDEC Flash manufacturer/device chip IDs.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlashChipId {
    /// SST 39VF512 (`64 KiB`: manufacturer `0xBF`, device `0xD4`).
    Sst64K,
    /// Panasonic MN63F805MNP (`64 KiB`: manufacturer `0x32`, device `0x1B`).
    Panasonic64K,
    /// Macronix MX29L512 (`64 KiB`: manufacturer `0xC2`, device `0x1C`).
    Macronix64K,
    /// Macronix MX29L010 (`128 KiB`: manufacturer `0xC2`, device `0x09`).
    Macronix128K,
    /// Sanyo LE26FV10N1TS (`128 KiB`: manufacturer `0x62`, device `0x13`).
    Sanyo128K,
}

impl FlashChipId {
    /// Returns `(manufacturer_id, device_id)`.
    #[inline]
    pub const fn ids(self) -> (u8, u8) {
        match self {
            Self::Sst64K => (0xBF, 0xD4),
            Self::Panasonic64K => (0x32, 0x1B),
            Self::Macronix64K => (0xC2, 0x1C),
            Self::Macronix128K => (0xC2, 0x09),
            Self::Sanyo128K => (0x62, 0x13),
        }
    }

    /// Total capacity in bytes (`64 KiB` or `128 KiB`).
    #[inline]
    pub const fn capacity_bytes(self) -> usize {
        match self {
            Self::Sst64K | Self::Panasonic64K | Self::Macronix64K => FLASH_64K_BYTES,
            Self::Macronix128K | Self::Sanyo128K => FLASH_128K_BYTES,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum FlashState {
    #[default]
    Ready,
    Cmd1,
    Cmd2,
    ErasePrep,
    EraseCmd1,
    EraseCmd2,
    WriteByte,
    BankSwitch,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum EepromPhase {
    #[default]
    Idle,
    Receiving,
    Reading,
}

/// Deterministic clean-room Seiko S-3511A 3-wire Serial RTC wired through GBA GPIO
/// (`0x0800_00C4` Data, `0x0800_00C6` Direction, `0x0800_00C8` Control).
///
/// Advances strictly from emulated frames (`tick_frame`, zero host wall-clock reads) so
/// SaveStates, Rewind, and `.wmov` replays are 100% bit-exact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GbaGpioRtc {
    pub enabled: bool,
    pub data_out: u8,
    pub direction: u8,
    pub control: u8,
    pub status: u8,
    pub guest_seconds: u64,
    pub sub_frames: u8,
    pub dirty: bool,
    // S-3511A serial shift state
    cs_high: bool,
    sck_high: bool,
    bit_count: u8,
    cur_byte: u8,
    cmd: u8,
    data_idx: u8,
    data_len: u8,
    reading: bool,
    out_bit: u8,
    data_buf: [u8; 8],
}

impl Default for GbaGpioRtc {
    fn default() -> Self {
        Self::new(false)
    }
}

impl GbaGpioRtc {
    /// Creates a new deterministic GBA GPIO + Seiko S-3511A RTC instance.
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            data_out: 0,
            direction: 0,
            control: 0,
            status: 0x40, // 24-hour mode enabled (bit 6 = 1 on S-3511A GBA RTC status)
            guest_seconds: 0,
            sub_frames: 0,
            dirty: false,
            cs_high: false,
            sck_high: false,
            bit_count: 0,
            cur_byte: 0,
            cmd: 0,
            data_idx: 0,
            data_len: 0,
            reading: false,
            out_bit: 0,
            data_buf: [0; 8],
        }
    }

    /// Advances the deterministic guest RTC by one emulated frame (~59.73 fps -> 60 frames/sec).
    #[inline]
    pub fn tick_frame(&mut self) {
        if !self.enabled {
            return;
        }
        self.sub_frames += 1;
        if self.sub_frames >= 60 {
            self.sub_frames = 0;
            self.guest_seconds = self.guest_seconds.wrapping_add(1);
            self.dirty = true;
        }
    }

    /// Returns `true` when GPIO register reads override ROM at `0x0800_00C4..=0x0800_00C8`.
    #[inline]
    pub const fn readable(&self) -> bool {
        self.enabled && (self.control & 1) != 0
    }

    #[inline]
    const fn to_bcd(v: u8) -> u8 {
        ((v / 10) << 4) | (v % 10)
    }

    #[inline]
    const fn from_bcd(b: u8) -> u8 {
        let lo = b & 0x0F;
        let lo_clamped = if lo > 9 { 9 } else { lo };
        ((b >> 4) & 0x0F).saturating_mul(10) + lo_clamped
    }

    /// Formats deterministic guest date/time as 7 BCD bytes: `[YY, MM, DD, DOW, HH, MM, SS]`.
    pub fn datetime_bcd(&self) -> [u8; 7] {
        // Deterministic base epoch: 2026-01-01 (Thursday = 4) 12:00:00
        let total = 12 * 3600 + self.guest_seconds;
        let sec = (total % 60) as u8;
        let min = ((total / 60) % 60) as u8;
        let hour = ((total / 3600) % 24) as u8;
        let days = total / 86_400;
        let dow = ((4 + days) % 7) as u8;
        let day = (1 + (days % 28)) as u8;
        let month = (1 + ((days / 28) % 12)) as u8;
        let year = (26 + ((days / 336) % 74)) as u8;
        let hour_reg = if (self.status & 0x40) != 0 {
            Self::to_bcd(hour) | if hour >= 12 { 0x80 } else { 0 }
        } else {
            let h12 = if hour.is_multiple_of(12) {
                12
            } else {
                hour % 12
            };
            Self::to_bcd(h12) | if hour >= 12 { 0x80 } else { 0 }
        };
        [
            Self::to_bcd(year),
            Self::to_bcd(month),
            Self::to_bcd(day),
            dow,
            hour_reg,
            Self::to_bcd(min),
            Self::to_bcd(sec),
        ]
    }

    /// Reads one of the 3 GPIO registers (`0xC4`, `0xC6`, `0xC8`).
    pub fn read_reg16(&self, addr: u32) -> u16 {
        match addr & 0x01FF_FFFE {
            0x0000_00C4 => {
                // Pin 0 = SCK, Pin 1 = SIO, Pin 2 = CS
                let in_mask = !self.direction & 0x0F;
                let out_mask = self.direction & 0x0F;
                let sio_in = (self.out_bit & 1) << 1;
                u16::from((self.data_out & out_mask) | (sio_in & in_mask))
            }
            0x0000_00C6 => u16::from(self.direction & 0x0F),
            0x0000_00C8 => u16::from(self.control & 0x01),
            _ => 0,
        }
    }

    /// Writes one of the 3 GPIO registers (`0xC4`, `0xC6`, `0xC8`).
    pub fn write_reg16(&mut self, addr: u32, val: u16) {
        self.enabled = true;
        match addr & 0x01FF_FFFE {
            0x0000_00C4 => {
                let raw = (val & 0x0F) as u8;
                self.data_out = raw;
                self.step_pins(raw);
            }
            0x0000_00C6 => self.direction = (val & 0x0F) as u8,
            0x0000_00C8 => self.control = (val & 0x01) as u8,
            _ => {}
        }
    }

    fn step_pins(&mut self, val: u8) {
        let sck = (val & 0x01) != 0;
        let sio = (val >> 1) & 0x01;
        let cs = (val & 0x04) != 0;

        if !cs {
            self.cs_high = false;
            self.sck_high = sck;
            self.bit_count = 0;
            self.cur_byte = 0;
            self.cmd = 0;
            self.data_idx = 0;
            self.data_len = 0;
            self.reading = false;
            self.out_bit = 0;
            return;
        }

        if !self.cs_high {
            // CS rising edge starts a fresh transaction.
            self.cs_high = true;
            self.sck_high = sck;
            self.bit_count = 0;
            self.cur_byte = 0;
            self.cmd = 0;
            self.data_idx = 0;
            self.data_len = 0;
            self.reading = false;
            self.out_bit = 0;
            return;
        }

        let sck_rising = !self.sck_high && sck;
        let sck_falling = self.sck_high && !sck;
        self.sck_high = sck;

        if sck_falling && self.cmd != 0 && self.reading {
            // Drive next LSB-first output bit onto SIO on falling clock edge.
            let byte = self
                .data_buf
                .get(self.data_idx as usize)
                .copied()
                .unwrap_or(0);
            self.out_bit = (byte >> self.bit_count) & 1;
        }

        if sck_rising {
            if self.cmd == 0 {
                // Command byte clocked MSB-first (`0110_CCCR`) or LSB-first (`RCCC_0110`).
                self.cur_byte = (self.cur_byte << 1) | sio;
                self.bit_count += 1;
                if self.bit_count == 8 {
                    let raw = self.cur_byte;
                    let decoded = if (raw & 0xF0) == 0x60 {
                        raw
                    } else if (raw & 0x0F) == 0x06 {
                        raw.reverse_bits()
                    } else {
                        raw
                    };
                    self.start_command(decoded);
                    self.bit_count = 0;
                    self.cur_byte = 0;
                }
            } else if self.reading {
                let byte = self
                    .data_buf
                    .get(self.data_idx as usize)
                    .copied()
                    .unwrap_or(0);
                self.out_bit = (byte >> self.bit_count) & 1;
                self.bit_count += 1;
                if self.bit_count == 8 {
                    self.bit_count = 0;
                    self.data_idx = self.data_idx.saturating_add(1);
                }
            } else if self.data_idx < self.data_len {
                // Data bytes are transferred LSB-first on S-3511A.
                self.cur_byte |= sio << self.bit_count;
                self.bit_count += 1;
                if self.bit_count == 8 {
                    self.data_buf[self.data_idx as usize] = self.cur_byte;
                    self.data_idx += 1;
                    self.bit_count = 0;
                    self.cur_byte = 0;
                    if self.data_idx >= self.data_len {
                        self.finish_write_command();
                    }
                }
            }
        }
    }

    fn start_command(&mut self, cmd: u8) {
        self.cmd = cmd;
        self.reading = (cmd & 1) != 0;
        self.data_idx = 0;
        let reg_id = (cmd >> 1) & 7;
        match reg_id {
            // 0x60/0x61: Reset
            0 => {
                self.status = 0x40;
                self.data_len = 0;
            }
            // 0x62/0x63: Status register (1 byte)
            1 => {
                self.data_len = 1;
                self.data_buf[0] = self.status;
            }
            // 0x64/0x65: Date & Time (7 bytes BCD)
            2 => {
                self.data_len = 7;
                let dt = self.datetime_bcd();
                self.data_buf[..7].copy_from_slice(&dt);
            }
            // 0x66/0x67: Time only (3 bytes BCD: HH, MM, SS)
            3 => {
                self.data_len = 3;
                let dt = self.datetime_bcd();
                self.data_buf[0..3].copy_from_slice(&dt[4..7]);
            }
            // 0x68..0x6F: Alarm/IRQ control stubs
            _ => {
                self.data_len = 1;
                self.data_buf[0] = 0;
            }
        }
        if self.reading && self.data_len > 0 {
            self.out_bit = self.data_buf[0] & 1;
        }
    }

    fn finish_write_command(&mut self) {
        let reg_id = (self.cmd >> 1) & 7;
        match reg_id {
            1 => {
                // Status register write (preserve 24-hour/IRQ flags, clear power-off bit 7)
                self.status = self.data_buf[0] & 0x6A;
                self.dirty = true;
            }
            2 => {
                // Set deterministic clock from written BCD `[YY, MM, DD, DOW, HH, MM, SS]`
                let hh = u64::from(Self::from_bcd(self.data_buf[4] & 0x3F).min(23));
                let mm = u64::from(Self::from_bcd(self.data_buf[5] & 0x7F).min(59));
                let ss = u64::from(Self::from_bcd(self.data_buf[6] & 0x7F).min(59));
                let cur_day = (12 * 3600 + self.guest_seconds) / 86_400;
                let target_total = cur_day * 86_400 + hh * 3600 + mm * 60 + ss;
                self.guest_seconds = target_total.saturating_sub(12 * 3600);
                self.sub_frames = 0;
                self.dirty = true;
            }
            3 => {
                // Set time-of-day `[HH, MM, SS]`
                let hh = u64::from(Self::from_bcd(self.data_buf[0] & 0x3F).min(23));
                let mm = u64::from(Self::from_bcd(self.data_buf[1] & 0x7F).min(59));
                let ss = u64::from(Self::from_bcd(self.data_buf[2] & 0x7F).min(59));
                let cur_day = (12 * 3600 + self.guest_seconds) / 86_400;
                let target_total = cur_day * 86_400 + hh * 3600 + mm * 60 + ss;
                self.guest_seconds = target_total.saturating_sub(12 * 3600);
                self.sub_frames = 0;
                self.dirty = true;
            }
            _ => {}
        }
    }
}

/// Pure guest-only serializable cartridge save + RTC snapshot (ROM bytes stay external!).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeState {
    pub save_type: SaveType,
    pub flash_chip: FlashChipId,
    pub save_data: Vec<u8>,
    pub save_dirty: bool,
    flash_state: FlashState,
    flash_id_mode: bool,
    flash_bank: u8,
    eeprom_phase: EepromPhase,
    eeprom_addr_bits: u8,
    eeprom_bits: Vec<u8>,
    eeprom_read_addr: usize,
    eeprom_read_bit: u8,
    pub gpio_rtc: GbaGpioRtc,
}

/// Complete GBA Game Pak cartridge (ROM image, header, save backup media, GPIO RTC).
#[derive(Clone, Debug)]
pub struct GbaCartridge {
    rom: Vec<u8>,
    header: GbaHeader,
    fingerprint: [u8; 32],
    state: CartridgeState,
}

impl GbaCartridge {
    /// Loads a GBA cartridge from a [`BlockStorage`] source (`1..=32 MiB`).
    pub fn from_storage(storage: &mut dyn BlockStorage) -> Result<Self, CoreError> {
        let len = storage.len() as usize;
        if len == 0 || len > MAX_GBA_ROM_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "invalid GBA ROM size: {len} bytes (expected 1..={MAX_GBA_ROM_BYTES})"
            )));
        }
        let rom = storage.read_all()?;
        Self::from_rom_bytes(rom)
    }

    /// Loads a GBA cartridge directly from raw `.gba` ROM bytes (`1..=32 MiB`).
    pub fn from_rom_bytes(rom: Vec<u8>) -> Result<Self, CoreError> {
        if rom.is_empty() || rom.len() > MAX_GBA_ROM_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "invalid GBA ROM size: {} bytes (expected 1..={MAX_GBA_ROM_BYTES})",
                rom.len()
            )));
        }
        let fingerprint = sha256(&rom);
        let header = GbaHeader::parse(&rom);
        let (save_type, flash_chip, has_rtc) = detect_cartridge_hardware(&rom);
        let save_data = init_save_buffer(save_type);

        Ok(Self {
            rom,
            header,
            fingerprint,
            state: CartridgeState {
                save_type,
                flash_chip,
                save_data,
                save_dirty: false,
                flash_state: FlashState::Ready,
                flash_id_mode: false,
                flash_bank: 0,
                eeprom_phase: EepromPhase::Idle,
                eeprom_addr_bits: match save_type {
                    SaveType::Eeprom512 => 6,
                    SaveType::Eeprom8K => 14,
                    _ => 0,
                },
                eeprom_bits: Vec::new(),
                eeprom_read_addr: 0,
                eeprom_read_bit: 0,
                gpio_rtc: GbaGpioRtc::new(has_rtc),
            },
        })
    }

    #[inline]
    pub fn rom(&self) -> &[u8] {
        &self.rom
    }

    #[inline]
    pub const fn header(&self) -> &GbaHeader {
        &self.header
    }

    #[inline]
    pub const fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    #[inline]
    pub const fn save_type(&self) -> SaveType {
        self.state.save_type
    }

    #[inline]
    pub const fn flash_chip(&self) -> FlashChipId {
        self.state.flash_chip
    }

    /// Explicitly configures the Flash chip ID (e.g. for testing Macronix/Sanyo/SST/Panasonic).
    pub fn set_flash_chip(&mut self, chip: FlashChipId) {
        self.state.flash_chip = chip;
        self.state.save_type = if chip.capacity_bytes() == FLASH_128K_BYTES {
            SaveType::Flash128K
        } else {
            SaveType::Flash64K
        };
        self.state.save_data.resize(chip.capacity_bytes(), 0xFF);
    }

    #[inline]
    pub fn save_data(&self) -> &[u8] {
        &self.state.save_data
    }

    #[inline]
    pub fn save_data_mut(&mut self) -> &mut [u8] {
        &mut self.state.save_data
    }

    #[inline]
    pub const fn gpio_rtc(&self) -> &GbaGpioRtc {
        &self.state.gpio_rtc
    }

    #[inline]
    pub fn gpio_rtc_mut(&mut self) -> &mut GbaGpioRtc {
        &mut self.state.gpio_rtc
    }

    /// Returns `true` if battery RAM / Flash / EEPROM or RTC has unpersisted changes.
    #[inline]
    pub const fn is_persistent_dirty(&self) -> bool {
        self.state.save_dirty || self.state.gpio_rtc.dirty
    }

    /// Clears dirty flags after successful host flush.
    #[inline]
    pub fn clear_persistent_dirty(&mut self) {
        self.state.save_dirty = false;
        self.state.gpio_rtc.dirty = false;
    }

    /// Advances deterministic RTC clock by 1 emulated frame.
    #[inline]
    pub fn tick_rtc_frame(&mut self) {
        self.state.gpio_rtc.tick_frame();
    }

    /// Snapshots pure guest-only cartridge save/RTC state for `WMLT` SaveStates.
    pub fn snapshot(&self) -> CartridgeState {
        self.state.clone()
    }

    /// Restores pure guest-only cartridge save/RTC state from `WMLT` SaveStates.
    pub fn restore(&mut self, state: CartridgeState) {
        self.state = state;
    }

    /// Exports persistent save bytes (standard raw `.sav`, plus 16-byte `WMLTRTC1` trailer
    /// only when cartridge GPIO RTC is active so RTC progression persists across reloads).
    pub fn export_save(&self) -> Vec<u8> {
        let mut out = self.state.save_data.clone();
        if self.state.gpio_rtc.enabled {
            out.extend_from_slice(&RTC_SAVE_FOOTER_MAGIC);
            out.extend_from_slice(&self.state.gpio_rtc.guest_seconds.to_le_bytes());
        }
        out
    }

    /// Loads persistent save bytes from host `.sav` storage, automatically detecting
    /// standard raw sizes (`512`, `8192`, `32768`, `65536`, `131072`) and optional `WMLTRTC1` footer.
    pub fn load_save(&mut self, raw: &[u8]) {
        let payload = if raw.len() >= RTC_SAVE_FOOTER_BYTES
            && raw[raw.len() - RTC_SAVE_FOOTER_BYTES..raw.len() - 8] == RTC_SAVE_FOOTER_MAGIC
        {
            let secs = u64::from_le_bytes(raw[raw.len() - 8..].try_into().unwrap());
            self.state.gpio_rtc.enabled = true;
            self.state.gpio_rtc.guest_seconds = secs;
            self.state.gpio_rtc.sub_frames = 0;
            self.state.gpio_rtc.dirty = false;
            &raw[..raw.len() - RTC_SAVE_FOOTER_BYTES]
        } else {
            raw
        };

        if payload.is_empty() {
            return;
        }

        match payload.len() {
            EEPROM_512_BYTES => {
                self.state.save_type = SaveType::Eeprom512;
                self.state.eeprom_addr_bits = 6;
                self.state.save_data = payload.to_vec();
            }
            EEPROM_8K_BYTES => {
                self.state.save_type = SaveType::Eeprom8K;
                self.state.eeprom_addr_bits = 14;
                self.state.save_data = payload.to_vec();
            }
            SRAM_BYTES => {
                if matches!(self.state.save_type, SaveType::Auto | SaveType::Sram32K) {
                    self.state.save_type = SaveType::Sram32K;
                    self.state.save_data = payload.to_vec();
                } else {
                    let n = payload.len().min(self.state.save_data.len());
                    self.state.save_data[..n].copy_from_slice(&payload[..n]);
                }
            }
            FLASH_64K_BYTES => {
                self.state.save_type = SaveType::Flash64K;
                if self.state.flash_chip.capacity_bytes() != FLASH_64K_BYTES {
                    self.state.flash_chip = FlashChipId::Panasonic64K;
                }
                self.state.save_data = payload.to_vec();
            }
            FLASH_128K_BYTES => {
                self.state.save_type = SaveType::Flash128K;
                if self.state.flash_chip.capacity_bytes() != FLASH_128K_BYTES {
                    self.state.flash_chip = FlashChipId::Macronix128K;
                }
                self.state.save_data = payload.to_vec();
            }
            _ => {
                let n = payload.len().min(self.state.save_data.len());
                self.state.save_data[..n].copy_from_slice(&payload[..n]);
            }
        }
        self.state.save_dirty = false;
    }

    // ---- ROM & GPIO Bus Access (`0x0800_0000..0x0DFF_FFFF`) ----

    /// Returns `true` if `addr` falls inside the EEPROM access window (`0x0D00_0000..` for
    /// `<= 16 MiB` ROMs, or `0x0DFF_FF00..` for `> 16 MiB` ROMs).
    #[inline]
    pub fn is_eeprom_addr(&self, addr: u32) -> bool {
        if !matches!(
            self.state.save_type,
            SaveType::EepromAuto | SaveType::Eeprom512 | SaveType::Eeprom8K | SaveType::Auto
        ) {
            return false;
        }
        let in_window = if self.rom.len() <= 16 * 1024 * 1024 {
            (0x0D00_0000..0x0E00_0000).contains(&addr)
        } else {
            (0x0DFF_FF00..0x0E00_0000).contains(&addr)
        };
        in_window
            && (matches!(
                self.state.save_type,
                SaveType::EepromAuto | SaveType::Eeprom512 | SaveType::Eeprom8K
            ) || addr >= 0x0DFF_FF00)
    }

    #[inline]
    pub fn read_rom_u8(&self, addr: u32) -> u8 {
        let off = (addr as usize) & 0x01FF_FFFF;
        if (0xC4..=0xC9).contains(&off) && self.state.gpio_rtc.readable() {
            let h = self.state.gpio_rtc.read_reg16(addr);
            return if (addr & 1) != 0 {
                (h >> 8) as u8
            } else {
                h as u8
            };
        }
        if off < self.rom.len() {
            self.rom[off]
        } else {
            // Unmapped Game Pak ROM returns lower 16 bits of halfword address `(addr >> 1)`
            let half = ((addr >> 1) & 0xFFFF) as u16;
            if (addr & 1) != 0 {
                (half >> 8) as u8
            } else {
                half as u8
            }
        }
    }

    #[inline]
    pub fn read_rom_u16(&self, addr: u32) -> u16 {
        let aligned = addr & !1;
        let off = (aligned as usize) & 0x01FF_FFFF;
        if matches!(off, 0xC4 | 0xC6 | 0xC8) && self.state.gpio_rtc.readable() {
            return self.state.gpio_rtc.read_reg16(aligned);
        }
        if off + 1 < self.rom.len() {
            u16::from_le_bytes([self.rom[off], self.rom[off + 1]])
        } else if off < self.rom.len() {
            u16::from(self.rom[off])
        } else {
            ((aligned >> 1) & 0xFFFF) as u16
        }
    }

    #[inline]
    pub fn read_rom_u32(&self, addr: u32) -> u32 {
        let aligned = addr & !3;
        let lo = u32::from(self.read_rom_u16(aligned));
        let hi = u32::from(self.read_rom_u16(aligned.wrapping_add(2)));
        lo | (hi << 16)
    }

    #[inline]
    pub fn write_rom_u16(&mut self, addr: u32, val: u16) {
        let off = (addr as usize) & 0x01FF_FFFE;
        if matches!(off, 0xC4 | 0xC6 | 0xC8) {
            self.state.gpio_rtc.write_reg16(addr, val);
        }
    }

    // ---- Serial EEPROM DMA3 Protocol (`0x0D00_0000..0x0DFF_FFFF`) ----

    /// Begins a DMA3 write transfer of `word_count` 16-bit bit-words to EEPROM.
    pub fn eeprom_begin_dma_write(&mut self, word_count: u32) {
        if matches!(self.state.save_type, SaveType::Auto | SaveType::EepromAuto) {
            if word_count == 9 || word_count == 73 {
                self.state.save_type = SaveType::Eeprom512;
                self.state.eeprom_addr_bits = 6;
                self.state.save_data.resize(EEPROM_512_BYTES, 0xFF);
            } else if word_count == 17 || word_count == 81 {
                self.state.save_type = SaveType::Eeprom8K;
                self.state.eeprom_addr_bits = 14;
                self.state.save_data.resize(EEPROM_8K_BYTES, 0xFF);
            }
        }
        self.state.eeprom_phase = EepromPhase::Receiving;
        self.state.eeprom_bits.clear();
    }

    /// Shifts one bit (`val & 1`) into EEPROM during DMA3 write.
    pub fn eeprom_write_bit(&mut self, val: u16) {
        if self.state.eeprom_phase != EepromPhase::Receiving {
            self.state.eeprom_phase = EepromPhase::Receiving;
            self.state.eeprom_bits.clear();
        }
        self.state.eeprom_bits.push((val & 1) as u8);
    }

    /// Finalizes a DMA3 write bitstream (handles both Read Request `11` and Write Request `10`).
    pub fn eeprom_end_dma_write(&mut self) {
        if self.state.eeprom_phase != EepromPhase::Receiving {
            return;
        }
        let bits = &self.state.eeprom_bits;
        if bits.len() < 9 || bits[0] != 1 {
            self.state.eeprom_phase = EepromPhase::Idle;
            self.state.eeprom_bits.clear();
            return;
        }

        // Resolve address width if still auto
        let addr_bits = if self.state.eeprom_addr_bits == 6 || self.state.eeprom_addr_bits == 14 {
            self.state.eeprom_addr_bits as usize
        } else if bits.len() == 9 || bits.len() == 73 {
            self.state.save_type = SaveType::Eeprom512;
            self.state.eeprom_addr_bits = 6;
            self.state.save_data.resize(EEPROM_512_BYTES, 0xFF);
            6
        } else {
            self.state.save_type = SaveType::Eeprom8K;
            self.state.eeprom_addr_bits = 14;
            self.state.save_data.resize(EEPROM_8K_BYTES, 0xFF);
            14
        };

        let is_read = bits[1] == 1;
        let mut block = 0usize;
        for &b in bits.iter().skip(2).take(addr_bits) {
            block = (block << 1) | usize::from(b);
        }
        let block_mask = if addr_bits == 6 { 0x3F } else { 0x3FF };
        let byte_off = (block & block_mask) * 8;

        if is_read {
            self.state.eeprom_read_addr = byte_off;
            self.state.eeprom_read_bit = 0;
            self.state.eeprom_phase = EepromPhase::Reading;
        } else if bits.len() >= 2 + addr_bits + 64 {
            let data_start = 2 + addr_bits;
            if byte_off + 8 <= self.state.save_data.len() {
                for byte_i in 0..8 {
                    let mut val = 0u8;
                    for bit_i in 0..8 {
                        val = (val << 1) | bits[data_start + byte_i * 8 + bit_i];
                    }
                    self.state.save_data[byte_off + byte_i] = val;
                }
                self.state.save_dirty = true;
            }
            self.state.eeprom_phase = EepromPhase::Idle;
        } else {
            self.state.eeprom_phase = EepromPhase::Idle;
        }
        self.state.eeprom_bits.clear();
    }

    /// Reads one 16-bit halfword from EEPROM (returns `1` ready when idle; 4 dummy `0` bits
    /// followed by 64 MSB-first data bits when reading).
    pub fn eeprom_read_u16(&mut self) -> u16 {
        if self.state.eeprom_phase != EepromPhase::Reading {
            return 1; // Ready status
        }
        let pos = self.state.eeprom_read_bit;
        self.state.eeprom_read_bit = pos.saturating_add(1);
        if pos < 4 {
            return 0; // 4 ignored dummy bits
        }
        let data_bit = (pos - 4) as usize;
        if data_bit >= 64 {
            self.state.eeprom_phase = EepromPhase::Idle;
            return 1;
        }
        let byte_idx = self.state.eeprom_read_addr + (data_bit >> 3);
        let shift = 7 - (data_bit & 7);
        let byte = self.state.save_data.get(byte_idx).copied().unwrap_or(0xFF);
        if data_bit == 63 {
            self.state.eeprom_phase = EepromPhase::Idle;
        }
        u16::from((byte >> shift) & 1)
    }

    // ---- SRAM / Flash 8-bit Save Bus (`0x0E00_0000..0x0FFF_FFFF`) ----

    /// Reads one byte from SRAM (`32 KiB`) or Flash (`64 KiB` / `128 KiB`).
    pub fn read_save_u8(&self, addr: u32) -> u8 {
        match self.state.save_type {
            SaveType::Flash64K | SaveType::Flash128K => {
                let off = (addr as usize) & 0xFFFF;
                if self.state.flash_id_mode {
                    let (mfr, dev) = self.state.flash_chip.ids();
                    return match off {
                        0x0000 => mfr,
                        0x0001 => dev,
                        _ => 0xFF,
                    };
                }
                let bank_off = if self.state.save_type == SaveType::Flash128K {
                    usize::from(self.state.flash_bank & 1) * FLASH_64K_BYTES
                } else {
                    0
                };
                self.state
                    .save_data
                    .get(bank_off + off)
                    .copied()
                    .unwrap_or(0xFF)
            }
            SaveType::EepromAuto | SaveType::Eeprom512 | SaveType::Eeprom8K => 0xFF,
            SaveType::Auto | SaveType::Sram32K => {
                let off = (addr as usize) & (SRAM_BYTES - 1);
                self.state.save_data.get(off).copied().unwrap_or(0xFF)
            }
        }
    }

    /// Writes one byte to SRAM (`32 KiB`) or Flash (`64 KiB` / `128 KiB` JEDEC state machine).
    pub fn write_save_u8(&mut self, addr: u32, val: u8) {
        let off = (addr as usize) & 0xFFFF;

        // Auto-promote `SaveType::Auto` to Flash64K if a JEDEC command prefix (`0xAA` at `0x5555`) arrives.
        if self.state.save_type == SaveType::Auto && off == 0x5555 && val == 0xAA {
            self.state.save_type = SaveType::Flash64K;
            self.state.flash_chip = FlashChipId::Panasonic64K;
            self.state.save_data.resize(FLASH_64K_BYTES, 0xFF);
        }

        match self.state.save_type {
            SaveType::Flash64K | SaveType::Flash128K => self.write_flash_u8(off, val),
            SaveType::EepromAuto | SaveType::Eeprom512 | SaveType::Eeprom8K => {}
            SaveType::Auto | SaveType::Sram32K => {
                self.state.save_type = SaveType::Sram32K;
                if self.state.save_data.len() < SRAM_BYTES {
                    self.state.save_data.resize(SRAM_BYTES, 0xFF);
                }
                let sram_off = (addr as usize) & (SRAM_BYTES - 1);
                self.state.save_data[sram_off] = val;
                self.state.save_dirty = true;
            }
        }
    }

    fn write_flash_u8(&mut self, off: usize, val: u8) {
        match self.state.flash_state {
            FlashState::WriteByte => {
                let bank_off = if self.state.save_type == SaveType::Flash128K {
                    usize::from(self.state.flash_bank & 1) * FLASH_64K_BYTES
                } else {
                    0
                };
                if let Some(slot) = self.state.save_data.get_mut(bank_off + off) {
                    *slot = val;
                    self.state.save_dirty = true;
                }
                self.state.flash_state = FlashState::Ready;
            }
            FlashState::BankSwitch => {
                if off == 0x0000 {
                    // Auto-expand to 128 KiB if a Flash64K ROM invokes bank 1 cleanly.
                    if (val & 1) != 0 && self.state.save_data.len() < FLASH_128K_BYTES {
                        self.state.save_type = SaveType::Flash128K;
                        self.state.flash_chip = FlashChipId::Macronix128K;
                        self.state.save_data.resize(FLASH_128K_BYTES, 0xFF);
                    }
                    self.state.flash_bank = val & 1;
                }
                self.state.flash_state = FlashState::Ready;
            }
            FlashState::Ready => {
                if off == 0x5555 && val == 0xAA {
                    self.state.flash_state = FlashState::Cmd1;
                } else if val == 0xF0 {
                    self.state.flash_id_mode = false;
                }
            }
            FlashState::Cmd1 => {
                if off == 0x2AAA && val == 0x55 {
                    self.state.flash_state = FlashState::Cmd2;
                } else {
                    self.state.flash_state = FlashState::Ready;
                }
            }
            FlashState::Cmd2 => {
                if off == 0x5555 {
                    match val {
                        0x90 => {
                            self.state.flash_id_mode = true;
                            self.state.flash_state = FlashState::Ready;
                        }
                        0xF0 => {
                            self.state.flash_id_mode = false;
                            self.state.flash_state = FlashState::Ready;
                        }
                        0x80 => {
                            self.state.flash_state = FlashState::ErasePrep;
                        }
                        0xA0 => {
                            self.state.flash_state = FlashState::WriteByte;
                        }
                        0xB0 => {
                            self.state.flash_state = FlashState::BankSwitch;
                        }
                        _ => {
                            self.state.flash_state = FlashState::Ready;
                        }
                    }
                } else {
                    self.state.flash_state = FlashState::Ready;
                }
            }
            FlashState::ErasePrep => {
                if off == 0x5555 && val == 0xAA {
                    self.state.flash_state = FlashState::EraseCmd1;
                } else {
                    self.state.flash_state = FlashState::Ready;
                }
            }
            FlashState::EraseCmd1 => {
                if off == 0x2AAA && val == 0x55 {
                    self.state.flash_state = FlashState::EraseCmd2;
                } else {
                    self.state.flash_state = FlashState::Ready;
                }
            }
            FlashState::EraseCmd2 => {
                if off == 0x5555 && val == 0x10 {
                    // Full chip erase
                    self.state.save_data.fill(0xFF);
                    self.state.save_dirty = true;
                } else if val == 0x30 {
                    // 4 KiB sector erase within active bank
                    let sector = (off >> 12) & 0x0F;
                    let bank_off = if self.state.save_type == SaveType::Flash128K {
                        usize::from(self.state.flash_bank & 1) * FLASH_64K_BYTES
                    } else {
                        0
                    };
                    let start = bank_off + sector * 0x1000;
                    let end = (start + 0x1000).min(self.state.save_data.len());
                    if start < end {
                        self.state.save_data[start..end].fill(0xFF);
                        self.state.save_dirty = true;
                    }
                }
                self.state.flash_state = FlashState::Ready;
            }
        }
    }
}

fn init_save_buffer(save_type: SaveType) -> Vec<u8> {
    let size = match save_type {
        SaveType::Auto | SaveType::Sram32K => SRAM_BYTES,
        SaveType::EepromAuto | SaveType::Eeprom8K => EEPROM_8K_BYTES,
        SaveType::Eeprom512 => EEPROM_512_BYTES,
        SaveType::Flash64K => FLASH_64K_BYTES,
        SaveType::Flash128K => FLASH_128K_BYTES,
    };
    vec![0xFFu8; size]
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// Auto-detects GBA cartridge save hardware and Seiko S-3511A RTC from standard SDK ID strings.
fn detect_cartridge_hardware(rom: &[u8]) -> (SaveType, FlashChipId, bool) {
    let has_rtc = contains_bytes(rom, b"SIIRTC_V");
    if contains_bytes(rom, b"FLASH1M_V") {
        (SaveType::Flash128K, FlashChipId::Macronix128K, has_rtc)
    } else if contains_bytes(rom, b"FLASH512_V") || contains_bytes(rom, b"FLASH_V") {
        (SaveType::Flash64K, FlashChipId::Panasonic64K, has_rtc)
    } else if contains_bytes(rom, b"EEPROM_V") {
        (SaveType::EepromAuto, FlashChipId::Panasonic64K, has_rtc)
    } else if contains_bytes(rom, b"SRAM_V") || contains_bytes(rom, b"SRAM_F_V") {
        (SaveType::Sram32K, FlashChipId::Panasonic64K, has_rtc)
    } else {
        (SaveType::Auto, FlashChipId::Panasonic64K, has_rtc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rom_with_tag(tag: &[u8]) -> Vec<u8> {
        let mut rom = vec![0u8; 0x400];
        rom[0xA0..0xAA].copy_from_slice(b"GBA_TEST  ");
        rom[0xAC..0xB0].copy_from_slice(b"WMLT");
        rom[0xB0..0xB2].copy_from_slice(b"01");
        rom[0xB2] = 0x96;
        let mut chk = 0u8;
        for &b in &rom[0xA0..0xBD] {
            chk = chk.wrapping_sub(b);
        }
        rom[0xBD] = chk.wrapping_sub(0x19);
        rom[0x200..0x200 + tag.len()].copy_from_slice(tag);
        rom
    }

    #[test]
    fn header_parsing_and_save_auto_detection() {
        let sram_cart = GbaCartridge::from_rom_bytes(make_rom_with_tag(b"SRAM_V113")).unwrap();
        assert_eq!(sram_cart.header().title, "GBA_TEST");
        assert_eq!(sram_cart.header().game_code_str(), "WMLT");
        assert!(sram_cart.header().complement_valid);
        assert_eq!(sram_cart.save_type(), SaveType::Sram32K);

        let f64 = GbaCartridge::from_rom_bytes(make_rom_with_tag(b"FLASH512_V131")).unwrap();
        assert_eq!(f64.save_type(), SaveType::Flash64K);

        let f128 =
            GbaCartridge::from_rom_bytes(make_rom_with_tag(b"FLASH1M_V103\0SIIRTC_V001")).unwrap();
        assert_eq!(f128.save_type(), SaveType::Flash128K);
        assert!(f128.gpio_rtc().enabled);

        let eep = GbaCartridge::from_rom_bytes(make_rom_with_tag(b"EEPROM_V124")).unwrap();
        assert_eq!(eep.save_type(), SaveType::EepromAuto);
    }

    #[test]
    fn flash_128k_id_erase_write_and_bank_switch() {
        let mut cart = GbaCartridge::from_rom_bytes(make_rom_with_tag(b"FLASH1M_V103")).unwrap();
        // Verify Sanyo & Macronix IDs
        cart.set_flash_chip(FlashChipId::Sanyo128K);
        cart.write_save_u8(0x0E00_5555, 0xAA);
        cart.write_save_u8(0x0E00_2AAA, 0x55);
        cart.write_save_u8(0x0E00_5555, 0x90);
        assert_eq!(cart.read_save_u8(0x0E00_0000), 0x62);
        assert_eq!(cart.read_save_u8(0x0E00_0001), 0x13);
        cart.write_save_u8(0x0E00_5555, 0xAA);
        cart.write_save_u8(0x0E00_2AAA, 0x55);
        cart.write_save_u8(0x0E00_5555, 0xF0);

        // Write byte in bank 0
        cart.write_save_u8(0x0E00_5555, 0xAA);
        cart.write_save_u8(0x0E00_2AAA, 0x55);
        cart.write_save_u8(0x0E00_5555, 0xA0);
        cart.write_save_u8(0x0E00_0010, 0x42);
        assert_eq!(cart.read_save_u8(0x0E00_0010), 0x42);

        // Switch to bank 1 and write different byte at same offset
        cart.write_save_u8(0x0E00_5555, 0xAA);
        cart.write_save_u8(0x0E00_2AAA, 0x55);
        cart.write_save_u8(0x0E00_5555, 0xB0);
        cart.write_save_u8(0x0E00_0000, 1);
        assert_eq!(cart.read_save_u8(0x0E00_0010), 0xFF);
        cart.write_save_u8(0x0E00_5555, 0xAA);
        cart.write_save_u8(0x0E00_2AAA, 0x55);
        cart.write_save_u8(0x0E00_5555, 0xA0);
        cart.write_save_u8(0x0E00_0010, 0x99);
        assert_eq!(cart.read_save_u8(0x0E00_0010), 0x99);

        // Sector erase sector 0 of bank 1 -> clears 0x99 back to 0xFF without touching bank 0!
        cart.write_save_u8(0x0E00_5555, 0xAA);
        cart.write_save_u8(0x0E00_2AAA, 0x55);
        cart.write_save_u8(0x0E00_5555, 0x80);
        cart.write_save_u8(0x0E00_5555, 0xAA);
        cart.write_save_u8(0x0E00_2AAA, 0x55);
        cart.write_save_u8(0x0E00_0000, 0x30);
        assert_eq!(cart.read_save_u8(0x0E00_0010), 0xFF);

        // Switch back to bank 0 -> 0x42 intact!
        cart.write_save_u8(0x0E00_5555, 0xAA);
        cart.write_save_u8(0x0E00_2AAA, 0x55);
        cart.write_save_u8(0x0E00_5555, 0xB0);
        cart.write_save_u8(0x0E00_0000, 0);
        assert_eq!(cart.read_save_u8(0x0E00_0010), 0x42);
    }

    #[test]
    fn eeprom_512b_and_8k_serial_round_trip() {
        let mut cart = GbaCartridge::from_rom_bytes(make_rom_with_tag(b"EEPROM_V124")).unwrap();
        // Write 8 bytes (`0x0123_4567_89AB_CDEF`) to block 5 with 6-bit address (73 bits -> 512 B)
        let payload = 0x0123_4567_89AB_CDEFu64;
        cart.eeprom_begin_dma_write(73);
        cart.eeprom_write_bit(1);
        cart.eeprom_write_bit(0); // Write
        for b in (0..6).rev() {
            cart.eeprom_write_bit(((5u16) >> b) & 1);
        }
        for b in (0..64).rev() {
            cart.eeprom_write_bit(((payload >> b) & 1) as u16);
        }
        cart.eeprom_write_bit(0); // Stop
        cart.eeprom_end_dma_write();
        assert_eq!(cart.save_type(), SaveType::Eeprom512);
        assert!(cart.is_persistent_dirty());

        // Read block 5 back (9 bits)
        cart.eeprom_begin_dma_write(9);
        cart.eeprom_write_bit(1);
        cart.eeprom_write_bit(1); // Read
        for b in (0..6).rev() {
            cart.eeprom_write_bit(((5u16) >> b) & 1);
        }
        cart.eeprom_write_bit(0);
        cart.eeprom_end_dma_write();

        for _ in 0..4 {
            assert_eq!(cart.eeprom_read_u16(), 0);
        }
        let mut out = 0u64;
        for _ in 0..64 {
            out = (out << 1) | u64::from(cart.eeprom_read_u16() & 1);
        }
        assert_eq!(out, payload);
    }

    #[test]
    fn gpio_seiko_s3511a_rtc_reads_deterministic_datetime_and_persists() {
        let mut cart =
            GbaCartridge::from_rom_bytes(make_rom_with_tag(b"FLASH1M_V103\0SIIRTC_V001")).unwrap();
        // Tick 120 frames (+2 seconds) -> 2026-01-01 12:00:02
        for _ in 0..120 {
            cart.tick_rtc_frame();
        }
        // Enable GPIO read/write control (`0x0800_00C8 = 1`) and output direction (`0x0800_00C6 = 7`)
        cart.write_rom_u16(0x0800_00C8, 1);
        cart.write_rom_u16(0x0800_00C6, 7);
        // Assert CS=0 then CS=1
        cart.write_rom_u16(0x0800_00C4, 0x01);
        cart.write_rom_u16(0x0800_00C4, 0x05);
        // Clock command 0x65 (Read DateTime, MSB-first: 0110_0101)
        let cmd = 0x65u8;
        for bit in (0..8).rev() {
            let sio = ((cmd >> bit) & 1) << 1;
            cart.write_rom_u16(0x0800_00C4, u16::from(0x04 | sio)); // SCK=0
            cart.write_rom_u16(0x0800_00C4, u16::from(0x05 | sio)); // SCK=1
        }
        // Switch SIO (pin 1) to input (`direction = 5`: SCK out, CS out, SIO in)
        cart.write_rom_u16(0x0800_00C6, 5);
        let mut bytes = [0u8; 7];
        for dst in &mut bytes {
            let mut b = 0u8;
            for bit in 0..8 {
                cart.write_rom_u16(0x0800_00C4, 0x04); // SCK=0
                cart.write_rom_u16(0x0800_00C4, 0x05); // SCK=1
                let pin = (cart.read_rom_u16(0x0800_00C4) >> 1) & 1;
                b |= (pin as u8) << bit;
            }
            *dst = b;
        }
        // 2026-01-01 (Thu=4) 12:00:02 (24h PM bit 7 set on hour)
        assert_eq!(bytes[0], 0x26);
        assert_eq!(bytes[1], 0x01);
        assert_eq!(bytes[2], 0x01);
        assert_eq!(bytes[3], 0x04);
        assert_eq!(bytes[4] & 0x3F, 0x12);
        assert_eq!(bytes[5], 0x00);
        assert_eq!(bytes[6], 0x02);

        // Save export + reload into fresh cartridge preserves RTC timestamp!
        let saved = cart.export_save();
        let mut cart2 =
            GbaCartridge::from_rom_bytes(make_rom_with_tag(b"FLASH1M_V103\0SIIRTC_V001")).unwrap();
        cart2.load_save(&saved);
        assert_eq!(cart2.gpio_rtc().guest_seconds, 2);
    }
}
