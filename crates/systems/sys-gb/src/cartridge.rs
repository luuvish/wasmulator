// SPDX-License-Identifier: MIT
//! Clean-room Game Boy / Game Boy Color cartridge header parser, Memory Bank Controllers
//! (`ROM Only`, `MBC1`/`MBC1M`, `MBC2`, `MBC3`/`MBC30` + 48-byte RTC, `MBC5` + Rumble,
//! `HuC1`, `MMM01`), and battery SRAM + RTC persistence.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError, StorageError};
use wasmulator_runtime_common::sha256;

/// Standard 48-byte little-endian MBC3 RTC binary persistence footer size
/// matching `apps/web/src/storage/opfs-store.ts` (`GB_MBC3_RTC_BYTES`).
pub const MBC3_RTC_BYTES: usize = 48;

/// Dot/T-cycles per wall-clock second (`4.194304 MHz`).
const CYCLES_PER_SECOND: u32 = 4_194_304;

/// Supported Game Boy / Game Boy Color Memory Bank Controller families.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MbcKind {
    RomOnly,
    Mbc1 { multicart: bool },
    Mbc2,
    Mbc3 { mbc30: bool },
    Mbc5,
    HuC1,
    Mmm01,
}

/// Parsed cartridge header metadata (`$0100..=$014F`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeHeader {
    pub title: String,
    pub cgb_flag: u8,
    pub sgb_flag: u8,
    pub cartridge_type: u8,
    pub mbc_kind: MbcKind,
    pub has_ram: bool,
    pub has_battery: bool,
    pub has_rtc: bool,
    pub has_rumble: bool,
    pub rom_size_bytes: usize,
    pub ram_size_bytes: usize,
    pub old_licensee: u8,
    pub new_licensee: [u8; 2],
    pub header_checksum: u8,
    pub title_checksum: u8,
}

impl CartridgeHeader {
    /// Parses a Game Boy / Game Boy Color ROM header (`>= 0x0150` bytes).
    pub fn parse(rom: &[u8]) -> Result<Self, CoreError> {
        if rom.len() < 0x0150 {
            return Err(CoreError::InvalidMedia(format!(
                "GB/GBC ROM too small ({} bytes, minimum 336 bytes)",
                rom.len()
            )));
        }

        // Real MMM01 multicarts store their boot menu header in the final 32 KiB (`len - 0x8000`)
        // with cartridge type `0x0B..=0x0D` and a valid `$0134..=$014C` header checksum.
        let hdr_base = if rom.len() >= 65_536 && !matches!(rom[0x0147], 0x0B..=0x0D) {
            let tail = rom.len() - 0x8000;
            if matches!(rom[tail + 0x0147], 0x0B..=0x0D) {
                let chk = rom[tail + 0x0134..=tail + 0x014C]
                    .iter()
                    .fold(0u8, |acc, &b| acc.wrapping_sub(b).wrapping_sub(1));
                if chk == rom[tail + 0x014D] {
                    tail
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            0
        };
        let hdr = &rom[hdr_base..];

        let cgb_flag = hdr[0x0143];
        let sgb_flag = hdr[0x0146];
        let cartridge_type = hdr[0x0147];
        let rom_code = hdr[0x0148];
        let ram_code = hdr[0x0149];
        let old_licensee = hdr[0x014B];
        let new_licensee = [hdr[0x0144], hdr[0x0145]];
        let header_checksum = hdr[0x014D];

        let title_end = if (cgb_flag & 0x80) != 0 {
            0x0143
        } else {
            0x0144
        };
        let mut title = String::new();
        for &b in &hdr[0x0134..title_end] {
            if b == 0 {
                break;
            }
            if (0x20..=0x7E).contains(&b) {
                title.push(b as char);
            }
        }
        let title_checksum = hdr[0x0134..0x0144]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));

        let rom_size_bytes = match rom_code {
            0x00..=0x08 => 32_768usize << rom_code,
            0x52 => 72 * 16_384,
            0x53 => 80 * 16_384,
            0x54 => 96 * 16_384,
            _ => rom.len().max(32_768),
        };

        let (mut mbc_kind, has_ram, has_battery, has_rtc, has_rumble) = match cartridge_type {
            0x00 => (MbcKind::RomOnly, false, false, false, false),
            0x08 => (MbcKind::RomOnly, true, false, false, false),
            0x09 => (MbcKind::RomOnly, true, true, false, false),

            0x01 => (
                MbcKind::Mbc1 { multicart: false },
                false,
                false,
                false,
                false,
            ),
            0x02 => (
                MbcKind::Mbc1 { multicart: false },
                true,
                false,
                false,
                false,
            ),
            0x03 => (MbcKind::Mbc1 { multicart: false }, true, true, false, false),

            0x05 => (MbcKind::Mbc2, true, false, false, false),
            0x06 => (MbcKind::Mbc2, true, true, false, false),

            0x0B => (MbcKind::Mmm01, false, false, false, false),
            0x0C => (MbcKind::Mmm01, true, false, false, false),
            0x0D => (MbcKind::Mmm01, true, true, false, false),

            0x0F => (MbcKind::Mbc3 { mbc30: false }, false, true, true, false),
            0x10 => (MbcKind::Mbc3 { mbc30: false }, true, true, true, false),
            0x11 => (MbcKind::Mbc3 { mbc30: false }, false, false, false, false),
            0x12 => (MbcKind::Mbc3 { mbc30: false }, true, false, false, false),
            0x13 => (MbcKind::Mbc3 { mbc30: false }, true, true, false, false),

            0x19 => (MbcKind::Mbc5, false, false, false, false),
            0x1A => (MbcKind::Mbc5, true, false, false, false),
            0x1B => (MbcKind::Mbc5, true, true, false, false),
            0x1C => (MbcKind::Mbc5, false, false, false, true),
            0x1D => (MbcKind::Mbc5, true, false, false, true),
            0x1E => (MbcKind::Mbc5, true, true, false, true),

            0xFF => (MbcKind::HuC1, true, true, false, false),

            other => {
                return Err(CoreError::UnsupportedMapper(u32::from(other)));
            }
        };

        let mut ram_size_bytes = if matches!(mbc_kind, MbcKind::Mbc2) {
            512
        } else {
            match ram_code {
                0x00 => 0,
                0x01 => 2_048,
                0x02 => 8_192,
                0x03 => 32_768,
                0x04 => 131_072,
                0x05 => 65_536,
                _ => {
                    if has_ram {
                        8_192
                    } else {
                        0
                    }
                }
            }
        };

        // Some test ROMs (e.g. Blargg $A000 suites) omit ram_code or declare MBC1/ROM+RAM
        // while writing $A000..$BFFF. Allocate 8 KiB when `has_ram` is declared and ram_code == 0.
        if has_ram && ram_size_bytes == 0 {
            ram_size_bytes = 8_192;
        }

        // Detect MBC1M 1 MiB (64-bank) multicart: checks for repeated header logo at banks 0x10/0x20/0x30.
        if matches!(mbc_kind, MbcKind::Mbc1 { .. }) && is_mbc1m_multicart(rom) {
            mbc_kind = MbcKind::Mbc1 { multicart: true };
        }

        // Detect MBC30 (>2 MiB ROM or 64 KiB RAM).
        if matches!(mbc_kind, MbcKind::Mbc3 { .. })
            && (rom.len() > 2 * 1024 * 1024 || ram_size_bytes >= 65_536)
        {
            mbc_kind = MbcKind::Mbc3 { mbc30: true };
        }

        Ok(Self {
            title: title.trim().to_string(),
            cgb_flag,
            sgb_flag,
            cartridge_type,
            mbc_kind,
            has_ram,
            has_battery,
            has_rtc,
            has_rumble,
            rom_size_bytes,
            ram_size_bytes,
            old_licensee,
            new_licensee,
            header_checksum,
            title_checksum,
        })
    }
}

/// Heuristic for MBC1M 1 MiB multicarts: bank `0x10`, `0x20`, `0x30` carry valid sub-cart headers
/// whose `$0104..$0134` graphic block matches bank 0 (at least 2 of the 3 sub-banks match).
fn is_mbc1m_multicart(rom: &[u8]) -> bool {
    if rom.len() != 1024 * 1024 {
        return false;
    }
    let bank0_logo = &rom[0x0104..0x0134];
    let mut matches = 0u8;
    for bank in [0x10usize, 0x20, 0x30] {
        let base = bank * 0x4000;
        if &rom[base + 0x0104..base + 0x0134] == bank0_logo {
            matches += 1;
        }
    }
    matches >= 2
}

/// MBC3 Real-Time Clock state matching the 48-byte little-endian OPFS binary layout.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mbc3Rtc {
    pub seconds: u8,
    pub minutes: u8,
    pub hours: u8,
    pub days_low: u8,
    pub days_high: u8,
    pub latched_seconds: u8,
    pub latched_minutes: u8,
    pub latched_hours: u8,
    pub latched_days_low: u8,
    pub latched_days_high: u8,
    /// Persisted Unix epoch timestamp (seconds) matching `opfs-store.ts`.
    pub timestamp_unix_sec: u64,
    /// Sub-second 4.194304 MHz cycle accumulator for deterministic clock advancement.
    pub subsec_cycles: u32,
    /// Previous write to `$6000..=$7FFF` for `0x00 -> 0x01` latch edge detection.
    pub latch_prev: u8,
}

impl Mbc3Rtc {
    /// Returns `true` when the RTC halt flag (bit 6 of `DH`) is set.
    #[inline]
    pub const fn is_halted(&self) -> bool {
        (self.days_high & 0x40) != 0
    }

    /// Advances the live RTC counters by `dot_cycles` (at `4.194304 MHz`) when not halted.
    /// Returns `true` if at least one whole second elapsed.
    #[inline]
    pub fn tick_cycles(&mut self, dot_cycles: u32) -> bool {
        if self.is_halted() {
            return false;
        }
        self.subsec_cycles += dot_cycles;
        let mut advanced = false;
        while self.subsec_cycles >= CYCLES_PER_SECOND {
            self.subsec_cycles -= CYCLES_PER_SECOND;
            self.advance_seconds(1);
            advanced = true;
        }
        advanced
    }

    /// Advances the live RTC registers by `secs` seconds.
    pub fn advance_seconds(&mut self, secs: u64) {
        if self.is_halted() || secs == 0 {
            return;
        }
        self.timestamp_unix_sec = self.timestamp_unix_sec.saturating_add(secs);
        for _ in 0..secs.min(86_400 * 1024) {
            self.seconds = (self.seconds + 1) & 0x3F;
            if self.seconds == 60 {
                self.seconds = 0;
                self.minutes = (self.minutes + 1) & 0x3F;
                if self.minutes == 60 {
                    self.minutes = 0;
                    self.hours = (self.hours + 1) & 0x1F;
                    if self.hours == 24 {
                        self.hours = 0;
                        let days =
                            (u16::from(self.days_high & 0x01) << 8) | u16::from(self.days_low);
                        let next_days = days + 1;
                        if next_days >= 512 {
                            self.days_low = 0;
                            self.days_high = (self.days_high & !0x01) | 0x80; // set day carry bit 7
                        } else {
                            self.days_low = (next_days & 0xFF) as u8;
                            self.days_high =
                                (self.days_high & !0x01) | (((next_days >> 8) & 0x01) as u8);
                        }
                    }
                }
            }
        }
    }

    /// Latches live RTC registers into latched readback registers.
    pub fn latch(&mut self) {
        self.latched_seconds = self.seconds & 0x3F;
        self.latched_minutes = self.minutes & 0x3F;
        self.latched_hours = self.hours & 0x1F;
        self.latched_days_low = self.days_low;
        self.latched_days_high = self.days_high & 0xC1;
    }

    /// Reads latched RTC register `0x08..=0x0C`.
    pub fn read_reg(&self, reg: u8) -> u8 {
        match reg {
            0x08 => self.latched_seconds & 0x3F,
            0x09 => self.latched_minutes & 0x3F,
            0x0A => self.latched_hours & 0x1F,
            0x0B => self.latched_days_low,
            0x0C => self.latched_days_high & 0xC1,
            _ => 0xFF,
        }
    }

    /// Writes live RTC register `0x08..=0x0C`.
    pub fn write_reg(&mut self, reg: u8, val: u8) {
        match reg {
            0x08 => {
                self.seconds = val & 0x3F;
                self.subsec_cycles = 0;
            }
            0x09 => self.minutes = val & 0x3F,
            0x0A => self.hours = val & 0x1F,
            0x0B => self.days_low = val,
            0x0C => self.days_high = val & 0xC1,
            _ => {}
        }
    }

    /// Encodes the 48-byte little-endian RTC persistence binary payload matching `opfs-store.ts`.
    pub fn to_bytes_48(&self) -> [u8; MBC3_RTC_BYTES] {
        let mut out = [0u8; MBC3_RTC_BYTES];
        out[0..4].copy_from_slice(&u32::from(self.seconds & 0x3F).to_le_bytes());
        out[4..8].copy_from_slice(&u32::from(self.minutes & 0x3F).to_le_bytes());
        out[8..12].copy_from_slice(&u32::from(self.hours & 0x1F).to_le_bytes());
        out[12..16].copy_from_slice(&u32::from(self.days_low).to_le_bytes());
        out[16..20].copy_from_slice(&u32::from(self.days_high & 0xC1).to_le_bytes());
        out[20..24].copy_from_slice(&u32::from(self.latched_seconds & 0x3F).to_le_bytes());
        out[24..28].copy_from_slice(&u32::from(self.latched_minutes & 0x3F).to_le_bytes());
        out[28..32].copy_from_slice(&u32::from(self.latched_hours & 0x1F).to_le_bytes());
        out[32..36].copy_from_slice(&u32::from(self.latched_days_low).to_le_bytes());
        out[36..40].copy_from_slice(&u32::from(self.latched_days_high & 0xC1).to_le_bytes());
        out[40..48].copy_from_slice(&self.timestamp_unix_sec.to_le_bytes());
        out
    }

    /// Decodes a 48-byte little-endian RTC persistence binary payload.
    pub fn from_bytes_48(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < MBC3_RTC_BYTES {
            return None;
        }
        let rd_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let mut ts_arr = [0u8; 8];
        ts_arr.copy_from_slice(&bytes[40..48]);
        Some(Self {
            seconds: (rd_u32(0) & 0x3F) as u8,
            minutes: (rd_u32(4) & 0x3F) as u8,
            hours: (rd_u32(8) & 0x1F) as u8,
            days_low: (rd_u32(12) & 0xFF) as u8,
            days_high: (rd_u32(16) & 0xC1) as u8,
            latched_seconds: (rd_u32(20) & 0x3F) as u8,
            latched_minutes: (rd_u32(24) & 0x3F) as u8,
            latched_hours: (rd_u32(28) & 0x1F) as u8,
            latched_days_low: (rd_u32(32) & 0xFF) as u8,
            latched_days_high: (rd_u32(36) & 0xC1) as u8,
            timestamp_unix_sec: u64::from_le_bytes(ts_arr),
            subsec_cycles: 0,
            latch_prev: 0,
        })
    }
}

/// Serializable mutable cartridge state (MBC registers, SRAM, RTC — excludes immutable ROM bytes).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CartridgeSaveState {
    pub ram: Vec<u8>,
    pub ram_enabled: bool,
    pub rom_bank: u16,
    pub ram_bank: u8,
    pub banking_mode: u8,
    pub rtc: Mbc3Rtc,
    pub rumble_active: bool,
    pub rumble_active_dots: u32,
    pub huc1_ir_mode: bool,
    pub huc1_ir_led: bool,
    pub mmm01_mapped: bool,
    pub mmm01_rom_base: u16,
    pub mmm01_rom_mask: u8,
    pub mmm01_ram_base: u8,
    pub mmm01_ram_mask: u8,
    pub mmm01_mux_mode: bool,
    pub ram_dirty: bool,
}

/// Mounted writable host persistence slot (`Slot 1`: `.sav` + optional 48-byte `.rtc` tail).
pub struct BatterySaveSlot {
    storage: Box<dyn BlockStorage>,
}

impl BatterySaveSlot {
    pub fn new(storage: Box<dyn BlockStorage>) -> Self {
        Self { storage }
    }

    pub fn load_into_cart(&mut self, cart: &mut Cartridge) -> Result<(), CoreError> {
        let raw = self.storage.read_all()?;
        cart.import_save_bytes(&raw);
        Ok(())
    }

    pub fn flush_from_cart(&mut self, cart: &Cartridge) -> Result<(), CoreError> {
        if !self.storage.is_writable() {
            return Ok(());
        }
        let payload = cart.export_save_bytes();
        if payload.is_empty() {
            return Ok(());
        }
        // Write full payload first so growable storage (e.g. CLI `--save` starting at 0 B or
        // expanding to append a 48-byte MBC3 RTC tail) can grow. Only fall back to clamping on
        // fixed-capacity buffers that report `StorageError::OutOfBounds`.
        let mut written = 0usize;
        while written < payload.len() {
            match self.storage.write_at(written as u64, &payload[written..]) {
                Ok(0) => break,
                Ok(n) => written += n,
                Err(StorageError::OutOfBounds { .. }) => {
                    let max_len = (self.storage.len() as usize).min(payload.len());
                    while written < max_len {
                        let n = self
                            .storage
                            .write_at(written as u64, &payload[written..max_len])?;
                        if n == 0 {
                            break;
                        }
                        written += n;
                    }
                    break;
                }
                Err(err) => return Err(CoreError::from(err)),
            }
        }
        self.storage.flush()?;
        Ok(())
    }
}

/// Complete GB / GBC cartridge with immutable ROM, MBC banking state, battery SRAM, RTC, and rumble.
pub struct Cartridge {
    pub header: CartridgeHeader,
    pub rom: Vec<u8>,
    pub ram: Vec<u8>,
    pub fingerprint: [u8; 32],
    pub num_rom_banks: usize,
    pub num_ram_banks: usize,

    // MBC registers
    pub ram_enabled: bool,
    pub rom_bank: u16,
    pub ram_bank: u8,
    pub banking_mode: u8,

    // MBC3 RTC
    pub rtc: Mbc3Rtc,

    // MBC5 Rumble
    pub rumble_active: bool,
    pub rumble_active_dots: u32,

    // HuC1 IR mode
    pub huc1_ir_mode: bool,
    pub huc1_ir_led: bool,

    // MMM01 state
    pub mmm01_mapped: bool,
    pub mmm01_rom_base: u16,
    pub mmm01_rom_mask: u8,
    pub mmm01_ram_base: u8,
    pub mmm01_ram_mask: u8,
    pub mmm01_mux_mode: bool,

    pub ram_dirty: bool,
}

impl Cartridge {
    /// Constructs a cartridge from raw `.gb`/`.gbc` bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let header = CartridgeHeader::parse(bytes)?;
        let fingerprint = sha256(bytes);

        // Pad ROM to at least 32 KiB (multiple of 16 KiB banks) for clean Fastmem 4 KiB pages.
        let padded_len = bytes.len().max(32_768).next_multiple_of(16_384);
        let mut rom = vec![0xFFu8; padded_len];
        rom[..bytes.len()].copy_from_slice(bytes);

        let num_rom_banks = (rom.len() / 16_384).max(2);
        let ram_len = header.ram_size_bytes;
        let num_ram_banks = if ram_len == 0 {
            0
        } else if matches!(header.mbc_kind, MbcKind::Mbc2) {
            1
        } else {
            (ram_len / 8_192).max(1)
        };

        let mut cart = Self {
            header,
            rom,
            ram: vec![0xFFu8; ram_len],
            fingerprint,
            num_rom_banks,
            num_ram_banks,
            ram_enabled: false,
            rom_bank: 1,
            ram_bank: 0,
            banking_mode: 0,
            rtc: Mbc3Rtc::default(),
            rumble_active: false,
            rumble_active_dots: 0,
            huc1_ir_mode: false,
            huc1_ir_led: false,
            mmm01_mapped: false,
            mmm01_rom_base: 0,
            mmm01_rom_mask: 0,
            mmm01_ram_base: 0,
            mmm01_ram_mask: 0,
            mmm01_mux_mode: false,
            ram_dirty: false,
        };
        cart.reset(true);
        Ok(cart)
    }

    /// Loads a cartridge directly from a [`BlockStorage`] handle.
    pub fn from_storage(storage: &mut dyn BlockStorage) -> Result<Self, CoreError> {
        let raw = storage.read_all()?;
        Self::from_bytes(&raw)
    }

    /// Resets volatile MBC registers (preserving battery-backed RAM & RTC on soft reset).
    pub fn reset(&mut self, hard: bool) {
        self.ram_enabled = false;
        self.rom_bank = match self.header.mbc_kind {
            MbcKind::Mbc1 { .. } => 0,
            MbcKind::Mbc5 => 1,
            _ => 1,
        };
        self.ram_bank = 0;
        self.banking_mode = 0;
        self.rumble_active = false;
        self.rumble_active_dots = 0;
        self.huc1_ir_mode = false;
        self.huc1_ir_led = false;
        self.mmm01_mapped = false;
        self.mmm01_rom_base = 0;
        self.mmm01_rom_mask = 0;
        self.mmm01_ram_base = 0;
        self.mmm01_ram_mask = 0;
        self.mmm01_mux_mode = false;
        if hard && !self.header.has_battery {
            self.ram.fill(0xFF);
            self.rtc = Mbc3Rtc::default();
            self.ram_dirty = false;
        }
    }

    /// Advances MBC3 RTC and accumulates MBC5 rumble duty over `dot_cycles`.
    #[inline]
    pub fn tick_dots(&mut self, dot_cycles: u32) {
        if self.header.has_rtc && self.rtc.tick_cycles(dot_cycles) {
            self.ram_dirty = true;
        }
        if self.header.has_rumble && self.rumble_active {
            self.rumble_active_dots = self.rumble_active_dots.saturating_add(dot_cycles);
        }
    }

    /// Consumes per-frame MBC5 rumble motor duty and returns `(low, high)` intensity in `0..=255`.
    pub fn take_frame_rumble(&mut self) -> [u8; 2] {
        if !self.header.has_rumble {
            return [0, 0];
        }
        let dots = self.rumble_active_dots;
        self.rumble_active_dots = 0;
        if dots == 0 && !self.rumble_active {
            return [0, 0];
        }
        // Any active pulse during the frame drives crisp haptic response scaled by frame duty.
        let scaled = ((u64::from(dots) * 255) / 70_224).clamp(64, 255) as u8;
        [scaled, scaled]
    }

    /// Computes the active ROM bank numbers `(bank_0000, bank_4000)` for `$0000..=$3FFF` and
    /// `$4000..=$7FFF`. Used by both direct reads and Fastmem 4 KiB ROM page mapping.
    #[inline]
    pub fn active_rom_banks(&self) -> (usize, usize) {
        let mask_bank = |b: usize| -> usize { b % self.num_rom_banks };
        match self.header.mbc_kind {
            MbcKind::RomOnly => (0, mask_bank(1)),
            MbcKind::Mbc1 { multicart } => {
                let low5 = (self.rom_bank & 0x1F) as usize;
                let low_eff = if low5 == 0 { 1 } else { low5 };
                let high2 = (self.ram_bank & 0x03) as usize;
                if multicart {
                    let b0 = if self.banking_mode == 1 {
                        mask_bank(high2 << 4)
                    } else {
                        0
                    };
                    let b1 = mask_bank((high2 << 4) | (low_eff & 0x0F));
                    (b0, b1)
                } else {
                    let b0 = if self.banking_mode == 1 {
                        mask_bank(high2 << 5)
                    } else {
                        0
                    };
                    let b1 = mask_bank((high2 << 5) | low_eff);
                    (b0, b1)
                }
            }
            MbcKind::Mbc2 => {
                let b = (self.rom_bank & 0x0F) as usize;
                let b1 = if b == 0 { 1 } else { b };
                (0, mask_bank(b1))
            }
            MbcKind::Mbc3 { mbc30 } => {
                let mask = if mbc30 { 0xFF } else { 0x7F };
                let b = (self.rom_bank & mask) as usize;
                let b1 = if b == 0 { 1 } else { b };
                (0, mask_bank(b1))
            }
            MbcKind::Mbc5 => {
                // MBC5 allows bank 0 in $4000..$7FFF!
                (0, mask_bank((self.rom_bank & 0x1FF) as usize))
            }
            MbcKind::HuC1 => {
                let b = (self.rom_bank & 0x3F) as usize;
                let b1 = if b == 0 { 1 } else { b };
                (0, mask_bank(b1))
            }
            MbcKind::Mmm01 => {
                if !self.mmm01_mapped {
                    let base = self.num_rom_banks.saturating_sub(2);
                    (mask_bank(base), mask_bank(base + 1))
                } else {
                    let sub_mask = usize::from(self.mmm01_rom_mask);
                    let base = usize::from(self.mmm01_rom_base);
                    let low = (self.rom_bank as usize) & sub_mask;
                    let low_eff = if low == 0 { 1 } else { low };
                    (mask_bank(base), mask_bank((base & !sub_mask) | low_eff))
                }
            }
        }
    }

    /// Returns the active ROM byte offset for virtual 4 KiB page `page` (`0..=7`).
    #[inline]
    pub fn rom_page_offset(&self, page: usize) -> usize {
        let (b0, b1) = self.active_rom_banks();
        if page < 4 {
            b0 * 0x4000 + page * 0x1000
        } else {
            b1 * 0x4000 + (page - 4) * 0x1000
        }
    }

    /// Direct side-effect-free ROM read (`$0000..=$7FFF`).
    #[inline]
    pub fn read_rom(&self, addr: u16) -> u8 {
        let (b0, b1) = self.active_rom_banks();
        let off = if addr < 0x4000 {
            b0 * 0x4000 + usize::from(addr)
        } else {
            b1 * 0x4000 + usize::from(addr - 0x4000)
        };
        self.rom.get(off).copied().unwrap_or(0xFF)
    }

    /// Handles MBC register writes to `$0000..=$7FFF`. Returns `true` if ROM mapping changed.
    pub fn write_rom_control(&mut self, addr: u16, val: u8) -> bool {
        let prev_banks = self.active_rom_banks();
        match self.header.mbc_kind {
            MbcKind::RomOnly => {}
            MbcKind::Mbc1 { .. } => match addr {
                0x0000..=0x1FFF => {
                    self.ram_enabled = (val & 0x0F) == 0x0A;
                }
                0x2000..=0x3FFF => {
                    self.rom_bank = u16::from(val & 0x1F);
                }
                0x4000..=0x5FFF => {
                    self.ram_bank = val & 0x03;
                }
                0x6000..=0x7FFF => {
                    self.banking_mode = val & 0x01;
                }
                _ => {}
            },
            MbcKind::Mbc2 => {
                if addr < 0x4000 {
                    if (addr & 0x0100) == 0 {
                        self.ram_enabled = (val & 0x0F) == 0x0A;
                    } else {
                        self.rom_bank = u16::from(val & 0x0F);
                    }
                }
            }
            MbcKind::Mbc3 { mbc30 } => match addr {
                0x0000..=0x1FFF => {
                    self.ram_enabled = (val & 0x0F) == 0x0A;
                }
                0x2000..=0x3FFF => {
                    let mask = if mbc30 { 0xFF } else { 0x7F };
                    self.rom_bank = u16::from(val & mask);
                }
                0x4000..=0x5FFF => {
                    self.ram_bank = val;
                }
                0x6000..=0x7FFF => {
                    if self.header.has_rtc && self.rtc.latch_prev == 0x00 && val == 0x01 {
                        self.rtc.latch();
                    }
                    self.rtc.latch_prev = val;
                }
                _ => {}
            },
            MbcKind::Mbc5 => match addr {
                0x0000..=0x1FFF => {
                    // MBC5 requires exact `0x0A` (actually lower 4 bits == 0x0A per Pan Docs).
                    self.ram_enabled = (val & 0x0F) == 0x0A;
                }
                0x2000..=0x2FFF => {
                    self.rom_bank = (self.rom_bank & 0x100) | u16::from(val);
                }
                0x3000..=0x3FFF => {
                    self.rom_bank = (self.rom_bank & 0x0FF) | (u16::from(val & 0x01) << 8);
                }
                0x4000..=0x5FFF => {
                    if self.header.has_rumble {
                        self.rumble_active = (val & 0x08) != 0;
                        self.ram_bank = val & 0x07;
                    } else {
                        self.ram_bank = val & 0x0F;
                    }
                }
                _ => {}
            },
            MbcKind::HuC1 => match addr {
                0x0000..=0x1FFF => {
                    self.huc1_ir_mode = val == 0x0E;
                    self.ram_enabled = !self.huc1_ir_mode;
                }
                0x2000..=0x3FFF => {
                    self.rom_bank = u16::from(val & 0x3F);
                }
                0x4000..=0x5FFF => {
                    self.ram_bank = val & 0x03;
                }
                _ => {}
            },
            MbcKind::Mmm01 => match addr {
                0x0000..=0x1FFF => {
                    if !self.mmm01_mapped {
                        if (val & 0x40) != 0 {
                            self.mmm01_mapped = true;
                        }
                        self.mmm01_ram_mask = (val & 0x30) >> 4;
                    } else {
                        self.ram_enabled = (val & 0x0F) == 0x0A;
                    }
                }
                0x2000..=0x3FFF => {
                    if !self.mmm01_mapped {
                        self.mmm01_rom_base = (self.mmm01_rom_base & 0x1E0) | u16::from(val & 0x1F);
                        // High 2 bits set ROM bank mask size.
                        let mask_bits = (val >> 5) & 0x03;
                        self.mmm01_rom_mask = match mask_bits {
                            0 => 0x01,
                            1 => 0x03,
                            2 => 0x07,
                            _ => 0x1F,
                        };
                    } else {
                        self.rom_bank = u16::from(val & 0x7F);
                    }
                }
                0x4000..=0x5FFF => {
                    if !self.mmm01_mapped {
                        self.mmm01_ram_base = val & 0x03;
                        self.mmm01_rom_base =
                            (self.mmm01_rom_base & 0x01F) | (u16::from((val >> 4) & 0x03) << 5);
                    } else {
                        self.ram_bank = val & 0x03;
                    }
                }
                0x6000..=0x7FFF => {
                    if !self.mmm01_mapped {
                        self.mmm01_mux_mode = (val & 0x01) != 0;
                    } else {
                        self.banking_mode = val & 0x01;
                    }
                }
                _ => {}
            },
        }
        self.active_rom_banks() != prev_banks
    }

    /// Reads external cartridge RAM or MBC3 RTC / HuC1 IR at `$A000..=$BFFF`.
    pub fn read_ram(&self, addr: u16) -> u8 {
        let offset = usize::from(addr - 0xA000);
        match self.header.mbc_kind {
            MbcKind::RomOnly => {
                if self.ram.is_empty() {
                    0xFF
                } else {
                    self.ram[offset % self.ram.len()]
                }
            }
            MbcKind::Mbc1 { multicart } => {
                if !self.ram_enabled || self.ram.is_empty() {
                    return 0xFF;
                }
                let bank = if self.banking_mode == 1 && !multicart && self.num_ram_banks > 1 {
                    usize::from(self.ram_bank & 0x03) % self.num_ram_banks
                } else {
                    0
                };
                let idx = (bank * 0x2000 + offset) % self.ram.len();
                self.ram[idx]
            }
            MbcKind::Mbc2 => {
                if !self.ram_enabled {
                    return 0xFF;
                }
                // 512 × 4-bit built-in RAM, upper 4 bits always read 1.
                (self.ram[offset & 0x01FF] & 0x0F) | 0xF0
            }
            MbcKind::Mbc3 { mbc30 } => {
                if !self.ram_enabled {
                    return 0xFF;
                }
                if (0x08..=0x0C).contains(&self.ram_bank) {
                    return if self.header.has_rtc {
                        self.rtc.read_reg(self.ram_bank)
                    } else {
                        0xFF
                    };
                }
                let bank_limit = if mbc30 { 0x07 } else { 0x03 };
                if self.ram.is_empty() || self.ram_bank > bank_limit {
                    return 0xFF;
                }
                let bank = usize::from(self.ram_bank) % self.num_ram_banks.max(1);
                let idx = (bank * 0x2000 + offset) % self.ram.len();
                self.ram[idx]
            }
            MbcKind::Mbc5 => {
                if !self.ram_enabled || self.ram.is_empty() {
                    return 0xFF;
                }
                let bank = usize::from(self.ram_bank) % self.num_ram_banks.max(1);
                let idx = (bank * 0x2000 + offset) % self.ram.len();
                self.ram[idx]
            }
            MbcKind::HuC1 => {
                if self.huc1_ir_mode {
                    // 0xC0 = no IR light detected; 0xC1 = IR light detected.
                    return 0xC0;
                }
                if self.ram.is_empty() {
                    return 0xFF;
                }
                let bank = usize::from(self.ram_bank & 0x03) % self.num_ram_banks.max(1);
                let idx = (bank * 0x2000 + offset) % self.ram.len();
                self.ram[idx]
            }
            MbcKind::Mmm01 => {
                if !self.ram_enabled || self.ram.is_empty() {
                    return 0xFF;
                }
                let bank = (usize::from(self.mmm01_ram_base) + usize::from(self.ram_bank & 0x03))
                    % self.num_ram_banks.max(1);
                let idx = (bank * 0x2000 + offset) % self.ram.len();
                self.ram[idx]
            }
        }
    }

    /// Writes external cartridge RAM or MBC3 RTC / HuC1 IR at `$A000..=$BFFF`.
    /// Returns `Some(sram_byte_index)` if backing SRAM was modified (for Dirty-Page tracking).
    pub fn write_ram(&mut self, addr: u16, val: u8) -> Option<usize> {
        let offset = usize::from(addr - 0xA000);
        match self.header.mbc_kind {
            MbcKind::RomOnly => {
                if self.ram.is_empty() {
                    return None;
                }
                let idx = offset % self.ram.len();
                self.ram[idx] = val;
                self.ram_dirty = true;
                Some(idx)
            }
            MbcKind::Mbc1 { multicart } => {
                if !self.ram_enabled || self.ram.is_empty() {
                    return None;
                }
                let bank = if self.banking_mode == 1 && !multicart && self.num_ram_banks > 1 {
                    usize::from(self.ram_bank & 0x03) % self.num_ram_banks
                } else {
                    0
                };
                let idx = (bank * 0x2000 + offset) % self.ram.len();
                self.ram[idx] = val;
                self.ram_dirty = true;
                Some(idx)
            }
            MbcKind::Mbc2 => {
                if !self.ram_enabled {
                    return None;
                }
                let idx = offset & 0x01FF;
                self.ram[idx] = (val & 0x0F) | 0xF0;
                self.ram_dirty = true;
                Some(idx)
            }
            MbcKind::Mbc3 { mbc30 } => {
                if !self.ram_enabled {
                    return None;
                }
                if (0x08..=0x0C).contains(&self.ram_bank) {
                    if self.header.has_rtc {
                        self.rtc.write_reg(self.ram_bank, val);
                        self.ram_dirty = true;
                    }
                    return None;
                }
                let bank_limit = if mbc30 { 0x07 } else { 0x03 };
                if self.ram.is_empty() || self.ram_bank > bank_limit {
                    return None;
                }
                let bank = usize::from(self.ram_bank) % self.num_ram_banks.max(1);
                let idx = (bank * 0x2000 + offset) % self.ram.len();
                self.ram[idx] = val;
                self.ram_dirty = true;
                Some(idx)
            }
            MbcKind::Mbc5 => {
                if !self.ram_enabled || self.ram.is_empty() {
                    return None;
                }
                let bank = usize::from(self.ram_bank) % self.num_ram_banks.max(1);
                let idx = (bank * 0x2000 + offset) % self.ram.len();
                self.ram[idx] = val;
                self.ram_dirty = true;
                Some(idx)
            }
            MbcKind::HuC1 => {
                if self.huc1_ir_mode {
                    self.huc1_ir_led = (val & 0x01) != 0;
                    return None;
                }
                if self.ram.is_empty() {
                    return None;
                }
                let bank = usize::from(self.ram_bank & 0x03) % self.num_ram_banks.max(1);
                let idx = (bank * 0x2000 + offset) % self.ram.len();
                self.ram[idx] = val;
                self.ram_dirty = true;
                Some(idx)
            }
            MbcKind::Mmm01 => {
                if !self.ram_enabled || self.ram.is_empty() {
                    return None;
                }
                let bank = (usize::from(self.mmm01_ram_base) + usize::from(self.ram_bank & 0x03))
                    % self.num_ram_banks.max(1);
                let idx = (bank * 0x2000 + offset) % self.ram.len();
                self.ram[idx] = val;
                self.ram_dirty = true;
                Some(idx)
            }
        }
    }

    /// Reads SRAM directly at an explicit bank and offset (used by GameShark `80..=8F` cheats).
    pub fn read_sram_banked(&self, bank: u8, offset_in_8k: usize) -> u8 {
        if self.ram.is_empty() {
            return 0xFF;
        }
        let idx = (usize::from(bank) * 0x2000 + (offset_in_8k & 0x1FFF)) % self.ram.len();
        if matches!(self.header.mbc_kind, MbcKind::Mbc2) {
            (self.ram[idx & 0x01FF] & 0x0F) | 0xF0
        } else {
            self.ram[idx]
        }
    }

    /// Writes SRAM directly at an explicit bank and offset (used by GameShark `80..=8F` cheats).
    pub fn write_sram_banked(&mut self, bank: u8, offset_in_8k: usize, val: u8) -> Option<usize> {
        if self.ram.is_empty() {
            return None;
        }
        let idx = if matches!(self.header.mbc_kind, MbcKind::Mbc2) {
            offset_in_8k & 0x01FF
        } else {
            (usize::from(bank) * 0x2000 + (offset_in_8k & 0x1FFF)) % self.ram.len()
        };
        self.ram[idx] = if matches!(self.header.mbc_kind, MbcKind::Mbc2) {
            (val & 0x0F) | 0xF0
        } else {
            val
        };
        self.ram_dirty = true;
        Some(idx)
    }

    /// Exports battery SRAM plus optional 48-byte MBC3 RTC tail matching `opfs-store.ts`.
    pub fn export_save_bytes(&self) -> Vec<u8> {
        if !self.header.has_battery && !self.header.has_rtc && self.ram.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(
            self.ram.len()
                + if self.header.has_rtc {
                    MBC3_RTC_BYTES
                } else {
                    0
                },
        );
        out.extend_from_slice(&self.ram);
        if self.header.has_rtc {
            out.extend_from_slice(&self.rtc.to_bytes_48());
        }
        out
    }

    /// Imports battery SRAM and/or 48-byte MBC3 RTC payload matching `opfs-store.ts::unpackGbBatteryAndRtc`.
    pub fn import_save_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        // Standalone 48-byte MBC3 `.rtc` import (no valid GB SRAM size is 48 B):
        // update RTC state while preserving any existing battery SRAM intact.
        if self.header.has_rtc && bytes.len() == MBC3_RTC_BYTES {
            if let Some(rtc) = Mbc3Rtc::from_bytes_48(bytes) {
                self.rtc = rtc;
            }
            return;
        }
        if self.ram.is_empty() && self.header.has_rtc && bytes.len() >= MBC3_RTC_BYTES {
            if let Some(rtc) = Mbc3Rtc::from_bytes_48(&bytes[..MBC3_RTC_BYTES]) {
                self.rtc = rtc;
            }
            self.ram_dirty = false;
            return;
        }
        let copy_len = bytes.len().min(self.ram.len());
        self.ram[..copy_len].copy_from_slice(&bytes[..copy_len]);
        if self.header.has_rtc && bytes.len() >= self.ram.len() + MBC3_RTC_BYTES {
            let tail = &bytes[self.ram.len()..self.ram.len() + MBC3_RTC_BYTES];
            if let Some(rtc) = Mbc3Rtc::from_bytes_48(tail) {
                self.rtc = rtc;
            }
        }
        self.ram_dirty = false;
    }

    /// Captures mutable cartridge state for SaveStates.
    pub fn save_state(&self) -> CartridgeSaveState {
        CartridgeSaveState {
            ram: self.ram.clone(),
            ram_enabled: self.ram_enabled,
            rom_bank: self.rom_bank,
            ram_bank: self.ram_bank,
            banking_mode: self.banking_mode,
            rtc: self.rtc,
            rumble_active: self.rumble_active,
            rumble_active_dots: self.rumble_active_dots,
            huc1_ir_mode: self.huc1_ir_mode,
            huc1_ir_led: self.huc1_ir_led,
            mmm01_mapped: self.mmm01_mapped,
            mmm01_rom_base: self.mmm01_rom_base,
            mmm01_rom_mask: self.mmm01_rom_mask,
            mmm01_ram_base: self.mmm01_ram_base,
            mmm01_ram_mask: self.mmm01_ram_mask,
            mmm01_mux_mode: self.mmm01_mux_mode,
            ram_dirty: self.ram_dirty,
        }
    }

    /// Restores mutable cartridge state from a SaveState snapshot.
    pub fn load_state(&mut self, state: CartridgeSaveState) -> Result<(), CoreError> {
        if state.ram.len() != self.ram.len() {
            return Err(CoreError::InvalidState(format!(
                "cartridge SRAM size mismatch: state has {} B, mounted cartridge has {} B",
                state.ram.len(),
                self.ram.len()
            )));
        }
        self.ram = state.ram;
        self.ram_enabled = state.ram_enabled;
        self.rom_bank = state.rom_bank;
        self.ram_bank = state.ram_bank;
        self.banking_mode = state.banking_mode;
        self.rtc = state.rtc;
        self.rumble_active = state.rumble_active;
        self.rumble_active_dots = state.rumble_active_dots;
        self.huc1_ir_mode = state.huc1_ir_mode;
        self.huc1_ir_led = state.huc1_ir_led;
        self.mmm01_mapped = state.mmm01_mapped;
        self.mmm01_rom_base = state.mmm01_rom_base;
        self.mmm01_rom_mask = state.mmm01_rom_mask;
        self.mmm01_ram_base = state.mmm01_ram_base;
        self.mmm01_ram_mask = state.mmm01_ram_mask;
        self.mmm01_mux_mode = state.mmm01_mux_mode;
        self.ram_dirty = state.ram_dirty;
        Ok(())
    }
}
