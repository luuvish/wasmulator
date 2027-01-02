// SPDX-License-Identifier: MIT
//! Clean-room ColecoVision Cartridge Loader, MegaCart Bankswitching (`$FFC0..=$FFFF`, up to 1 MiB),
//! Activision PCB Bankswitching (`$FF80..=$FFB0`), I²C Serial EEPROM (`24C08` 1 KiB / `24C256`
//! 32 KiB), Battery-Backed Cartridge SRAM (`8 KiB`), Copy-on-Write ROM Cheat Overlay, and
//! Persistent Save Slot (`Slot 1 = SAVE`) adapter.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CheatKind, CheatTable, CoreError, StorageError};
use wasmulator_runtime::sha256;

/// Maximum supported ColecoVision cartridge ROM size (`1 MiB` = 64 × 16 KiB MegaCart banks).
pub const COLECO_MAX_ROM_BYTES: usize = 1024 * 1024;
/// Standard flat ColecoVision cartridge window (`32 KiB`, `$8000..=$FFFF`).
pub const COLECO_STANDARD_ROM_BYTES: usize = 32 * 1024;
/// MegaCart 16 KiB bank size.
pub const COLECO_BANK_BYTES: usize = 16 * 1024;
/// Battery-backed cartridge SRAM capacity (`8 KiB`).
pub const COLECO_CART_SRAM_BYTES: usize = 8 * 1024;
/// 24C08 I²C Serial EEPROM capacity (`1 KiB`).
pub const EEPROM_24C08_BYTES: usize = 1024;
/// 24C256 I²C Serial EEPROM capacity (`32 KiB`).
pub const EEPROM_24C256_BYTES: usize = 32 * 1024;

/// ColecoVision cartridge header boot signature (`$8000..$8001`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColecoHeaderKind {
    /// `$AA $55`: Standard ColecoVision cartridge (OS7 initializes VDP/font before `START_GAME`).
    StandardAa55 = 0,
    /// `$55 $AA`: Fast/skip-title cartridge (OS7 jumps directly to `START_GAME`).
    Fast55Aa = 1,
    /// No ColecoVision cartridge header present.
    #[default]
    None = 2,
}

/// Supported ColecoVision cartridge mapper architectures.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColecoMapperKind {
    /// Flat `<= 32 KiB` cartridge ROM (`$8000..=$FFFF`).
    #[default]
    Standard = 0,
    /// MegaCart (`> 32 KiB` up to `1 MiB`): fixed 16 KiB lower bank (`$8000..=$BFFF`) +
    /// switchable 16 KiB upper bank (`$C000..=$FFFF`) via reads from `$FFC0..=$FFFF`, with
    /// optional I²C EEPROM (`$FF80` read / `$FFC0..$FFF0` writes) and optional SRAM (`$FF50`).
    MegaCart = 1,
    /// Activision / CollectorVision PCB: fixed lower 16 KiB bank + `$FF80/$FF90/$FFA0/$FFB0`
    /// bank writes + I²C serial EEPROM (`24C08` / `24C256`) on `$FF80` / `$FFC0..$FFF0`.
    ActivisionEeprom = 2,
    /// Battery-backed 8 KiB Cartridge SRAM PCB (`$E000..=$FFFF` when SRAM window enabled).
    CartSram = 3,
}

impl ColecoMapperKind {
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Standard => "Standard (<=32 KiB)",
            Self::MegaCart => "MegaCart ($FFC0-$FFFF)",
            Self::ActivisionEeprom => "Activision PCB + I2C EEPROM",
            Self::CartSram => "Cartridge SRAM PCB",
        }
    }

    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::MegaCart => "megacart",
            Self::ActivisionEeprom => "activision",
            Self::CartSram => "sram",
        }
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("standard") || s.eq_ignore_ascii_case("flat") {
            Some(Self::Standard)
        } else if s.eq_ignore_ascii_case("megacart") || s.eq_ignore_ascii_case("mega") {
            Some(Self::MegaCart)
        } else if s.eq_ignore_ascii_case("activision")
            || s.eq_ignore_ascii_case("activision-eeprom")
            || s.eq_ignore_ascii_case("eeprom")
        {
            Some(Self::ActivisionEeprom)
        } else if s.eq_ignore_ascii_case("sram") || s.eq_ignore_ascii_case("cart-sram") {
            Some(Self::CartSram)
        } else {
            None
        }
    }
}

/// Supported ColecoVision cartridge serial I²C EEPROM chip models.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColecoEepromKind {
    /// Microchip/Atmel `24C08` (`1 KiB`, 2 bank bits in I²C device address + 8-bit word address).
    X24c08 = 0,
    /// Microchip/Atmel `24C256` (`32 KiB`, 15-bit 2-byte big-endian word address).
    #[default]
    X24c256 = 1,
}

impl ColecoEepromKind {
    #[inline]
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::X24c08 => EEPROM_24C08_BYTES,
            Self::X24c256 => EEPROM_24C256_BYTES,
        }
    }

    #[inline]
    pub const fn is_16bit_addr(self) -> bool {
        matches!(self, Self::X24c256)
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::X24c08 => "24C08 (1 KiB)",
            Self::X24c256 => "24C256 (32 KiB)",
        }
    }

    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::X24c08 => "24c08",
            Self::X24c256 => "24c256",
        }
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("24c08")
            || s.eq_ignore_ascii_case("x24c08")
            || s.eq_ignore_ascii_case("1k")
        {
            Some(Self::X24c08)
        } else if s.eq_ignore_ascii_case("24c256")
            || s.eq_ignore_ascii_case("x24c256")
            || s.eq_ignore_ascii_case("32k")
        {
            Some(Self::X24c256)
        } else {
            None
        }
    }
}

// ============================================================================
// Clean-Room I²C Serial EEPROM State Machine (24C08 / 24C256)
// ============================================================================

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum I2cState {
    #[default]
    Standby = 0,
    DeviceByte = 1,
    WordAddrHi = 2,
    WordAddrLo = 3,
    WriteData = 4,
    ReadData = 5,
    WaitStop = 6,
}

/// Clean-room I²C Serial EEPROM (`24C08` 1 KiB & `24C256` 32 KiB) for ColecoVision save PCBs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColecoI2cEeprom {
    pub kind: ColecoEepromKind,
    pub data: Vec<u8>,
    pub dirty: bool,
    pub used: bool,
    state: I2cState,
    scl: bool,
    sda_in: bool,
    sda_out: bool,
    shift_reg: u8,
    bit_count: u8,
    word_addr: u16,
    rw_read: bool,
}

impl Default for ColecoI2cEeprom {
    fn default() -> Self {
        Self::new(ColecoEepromKind::X24c256)
    }
}

impl ColecoI2cEeprom {
    /// Creates an erased (`0xFF`) I²C EEPROM in standby state.
    pub fn new(kind: ColecoEepromKind) -> Self {
        Self {
            kind,
            data: vec![0xFFu8; kind.size_bytes()],
            dirty: false,
            used: false,
            state: I2cState::Standby,
            scl: true,
            sda_in: true,
            sda_out: true,
            shift_reg: 0,
            bit_count: 0,
            word_addr: 0,
            rw_read: false,
        }
    }

    /// Reconfigures EEPROM capacity (`24C08` vs `24C256`), preserving existing bytes where possible.
    pub fn set_kind(&mut self, kind: ColecoEepromKind) {
        if self.kind != kind {
            self.kind = kind;
            self.data.resize(kind.size_bytes(), 0xFF);
            self.reset_bus();
        }
    }

    /// Resets I²C bus lines and protocol FSM while preserving stored non-volatile bytes.
    pub fn reset_bus(&mut self) {
        self.state = I2cState::Standby;
        self.scl = true;
        self.sda_in = true;
        self.sda_out = true;
        self.shift_reg = 0;
        self.bit_count = 0;
        self.rw_read = false;
    }

    /// Loads persisted save bytes into EEPROM storage.
    pub fn load_bytes(&mut self, bytes: &[u8]) {
        self.data.fill(0xFF);
        let n = bytes.len().min(self.data.len());
        self.data[..n].copy_from_slice(&bytes[..n]);
        self.dirty = false;
        self.used = !bytes.is_empty();
    }

    /// Drives the I²C `SCL` line (`false = low`, `true = high`).
    #[inline]
    pub fn set_scl(&mut self, new_scl: bool) {
        self.used = true;
        self.drive_pins(new_scl, self.sda_in);
    }

    /// Drives the I²C `SDA` input line (`false = low`, `true = high`).
    #[inline]
    pub fn set_sda(&mut self, new_sda: bool) {
        self.used = true;
        self.drive_pins(self.scl, new_sda);
    }

    /// Drives both `(scl, sda)` pins atomically and steps the I²C FSM on edges.
    pub fn drive_pins(&mut self, new_scl: bool, new_sda: bool) {
        let prev_scl = self.scl;
        let prev_sda = self.sda_in;

        // START / STOP detection occurs on SDA transition while SCL remains HIGH.
        if prev_scl && new_scl {
            if prev_sda && !new_sda {
                // START condition (SDA 1 -> 0 while SCL = 1)
                self.state = I2cState::DeviceByte;
                self.shift_reg = 0;
                self.bit_count = 0;
                self.sda_out = true;
                self.scl = new_scl;
                self.sda_in = new_sda;
                return;
            }
            if !prev_sda && new_sda {
                // STOP condition (SDA 0 -> 1 while SCL = 1)
                self.state = I2cState::Standby;
                self.sda_out = true;
                self.bit_count = 0;
                self.scl = new_scl;
                self.sda_in = new_sda;
                return;
            }
        }

        // Rising edge of SCL: sample incoming bit from master (or master ACK during read).
        if !prev_scl && new_scl {
            match self.state {
                I2cState::Standby | I2cState::WaitStop => {}
                I2cState::DeviceByte
                | I2cState::WordAddrHi
                | I2cState::WordAddrLo
                | I2cState::WriteData => {
                    if self.bit_count < 8 {
                        self.shift_reg = (self.shift_reg << 1) | u8::from(new_sda);
                        self.bit_count += 1;
                    } else {
                        self.bit_count = 9;
                    }
                }
                I2cState::ReadData => {
                    if self.bit_count < 8 {
                        self.bit_count += 1;
                    } else {
                        self.bit_count = 9;
                        if new_sda {
                            // Master NACK ends sequential read
                            self.state = I2cState::WaitStop;
                        }
                    }
                }
            }
        }

        // Falling edge of SCL: commit bytes, drive ACK, or shift next read bit onto SDA.
        if prev_scl && !new_scl {
            match self.state {
                I2cState::Standby | I2cState::WaitStop => {
                    self.sda_out = true;
                }
                I2cState::DeviceByte => {
                    if self.bit_count == 8 {
                        let byte = self.shift_reg;
                        // Standard 24Cxx I2C device address prefix is `1010_xxx_R/W`.
                        if (byte & 0xF0) == 0xA0 {
                            self.rw_read = (byte & 0x01) != 0;
                            if !self.kind.is_16bit_addr() {
                                let bank = u16::from((byte >> 1) & 0x03);
                                self.word_addr = (bank << 8) | (self.word_addr & 0x00FF);
                            }
                            self.sda_out = false; // ACK
                        } else {
                            self.sda_out = true; // NACK for non-EEPROM address
                            self.state = I2cState::WaitStop;
                        }
                    } else if self.bit_count >= 9 {
                        self.bit_count = 0;
                        self.shift_reg = 0;
                        if self.rw_read {
                            self.state = I2cState::ReadData;
                            self.load_read_byte();
                        } else if self.kind.is_16bit_addr() {
                            self.state = I2cState::WordAddrHi;
                            self.sda_out = true;
                        } else {
                            self.state = I2cState::WordAddrLo;
                            self.sda_out = true;
                        }
                    }
                }
                I2cState::WordAddrHi => {
                    if self.bit_count == 8 {
                        self.word_addr =
                            ((u16::from(self.shift_reg) << 8) | (self.word_addr & 0x00FF)) & 0x7FFF;
                        self.sda_out = false; // ACK
                    } else if self.bit_count >= 9 {
                        self.bit_count = 0;
                        self.shift_reg = 0;
                        self.state = I2cState::WordAddrLo;
                        self.sda_out = true;
                    }
                }
                I2cState::WordAddrLo => {
                    if self.bit_count == 8 {
                        self.word_addr = (self.word_addr & 0xFF00) | u16::from(self.shift_reg);
                        self.sda_out = false; // ACK
                    } else if self.bit_count >= 9 {
                        self.bit_count = 0;
                        self.shift_reg = 0;
                        self.state = I2cState::WriteData;
                        self.sda_out = true;
                    }
                }
                I2cState::WriteData => {
                    if self.bit_count == 8 {
                        let mask = self.data.len() - 1;
                        let idx = usize::from(self.word_addr) & mask;
                        if self.data[idx] != self.shift_reg {
                            self.data[idx] = self.shift_reg;
                            self.dirty = true;
                        }
                        // Page-write address wrap (16-byte page on 24C08, 64-byte page on 24C256).
                        let page_mask = if self.kind.is_16bit_addr() {
                            0x003Fu16
                        } else {
                            0x000Fu16
                        };
                        let page_base = self.word_addr & !page_mask;
                        let next_off = (self.word_addr.wrapping_add(1)) & page_mask;
                        self.word_addr = page_base | next_off;
                        self.sda_out = false; // ACK
                    } else if self.bit_count >= 9 {
                        self.bit_count = 0;
                        self.shift_reg = 0;
                        self.sda_out = true;
                    }
                }
                I2cState::ReadData => {
                    if self.bit_count < 8 {
                        self.sda_out = (self.shift_reg & (0x80 >> self.bit_count)) != 0;
                    } else if self.bit_count == 8 {
                        self.sda_out = true; // Release SDA for master ACK/NACK
                    } else {
                        self.bit_count = 0;
                        self.word_addr = self.word_addr.wrapping_add(1);
                        self.load_read_byte();
                    }
                }
            }
        }

        self.scl = new_scl;
        self.sda_in = new_sda;
    }

    #[inline]
    fn load_read_byte(&mut self) {
        let mask = self.data.len() - 1;
        let idx = usize::from(self.word_addr) & mask;
        self.shift_reg = self.data[idx];
        self.sda_out = (self.shift_reg & 0x80) != 0;
    }

    /// Reads the current live open-drain wired-AND `SDA` pin state (`true = high`, `false = low`).
    #[inline]
    pub const fn read_sda(&self) -> bool {
        self.sda_in && self.sda_out
    }

    /// Returns current `(scl, sda_in, sda_out)` line telemetry for `DebugInspector`.
    #[inline]
    pub const fn pin_levels(&self) -> (bool, bool, bool) {
        (self.scl, self.sda_in, self.sda_out)
    }
}

// ============================================================================
// Persistent Battery Save Slot Adapter (`Slot 1 = SAVE`)
// ============================================================================

/// Writable host [`BlockStorage`] adapter for `media_slots::SAVE` (`1`).
pub struct BatterySaveSlot {
    storage: Box<dyn BlockStorage>,
}

impl BatterySaveSlot {
    pub fn new(storage: Box<dyn BlockStorage>) -> Self {
        Self { storage }
    }

    pub fn load_into_cart(&mut self, cart: &mut ColecoCartridge) -> Result<(), CoreError> {
        let raw = self.storage.read_all()?;
        if !raw.is_empty() {
            cart.import_save_bytes(&raw);
        }
        Ok(())
    }

    pub fn flush_from_cart(&mut self, cart: &ColecoCartridge) -> Result<(), CoreError> {
        if !self.storage.is_writable() {
            return Ok(());
        }
        let payload = cart.export_save_bytes();
        if payload.is_empty() {
            return Ok(());
        }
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

// ============================================================================
// Cartridge SaveState (Excludes Immutable ROM Bytes)
// ============================================================================

/// Guest-only mutable cartridge state serialized inside `"CARTRIDGE"` SaveState section.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColecoCartridgeState {
    pub mapper: ColecoMapperKind,
    pub fixed_bank: u8,
    pub upper_bank: u8,
    pub eeprom_active: bool,
    pub eeprom: ColecoI2cEeprom,
    pub sram_capable: bool,
    pub sram_enabled: bool,
    pub sram_used: bool,
    pub sram_dirty: bool,
    pub sram: Vec<u8>,
}

/// Decoded ColecoVision cartridge header metadata.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColecoCartHeader {
    pub kind: ColecoHeaderKind,
    pub start_game_pc: u16,
    pub detected_mapper: ColecoMapperKind,
    pub fixed_bank: u8,
    pub num_16k_banks: u8,
}

/// Complete ColecoVision cartridge owning immutable ROM bytes, MegaCart/Activision banking,
/// I²C `24C08`/`24C256` serial EEPROM, battery-backed 8 KiB SRAM, and CoW ROM cheat patches.
pub struct ColecoCartridge {
    pub header: ColecoCartHeader,
    pub rom: Vec<u8>,
    pub fingerprint: [u8; 32],
    pub mapper: ColecoMapperKind,
    pub num_16k_banks: usize,
    /// Fixed lower 16 KiB bank mapped at `$8000..=$BFFF` (`num_16k_banks - 1` for MegaCart, `0` for bank-0 PCBs).
    pub fixed_bank: u8,
    /// Switchable upper 16 KiB bank mapped at `$C000..=$FFFF`.
    pub upper_bank: u8,

    /// True when I²C EEPROM hardware is present (Activision PCB, explicit override, or EEPROM save).
    pub eeprom_active: bool,
    pub eeprom: ColecoI2cEeprom,

    /// True when `$FF50` 8 KiB Cartridge SRAM hardware is present (`CartSram` PCB or SRAM save).
    pub sram_capable: bool,
    /// Battery-backed 8 KiB cartridge SRAM (`$E000..=$FFFF` when `sram_enabled`).
    pub sram: Vec<u8>,
    pub sram_enabled: bool,
    pub sram_used: bool,
    pub sram_dirty: bool,

    /// Copy-on-Write ROM compare-and-replace patches `(physical_offset, replacement, optional_compare)`.
    rom_cheats: Vec<(usize, u8, Option<u8>)>,
}

impl ColecoCartridge {
    /// Parses raw `.col` / `.rom` / `.bin` cartridge bytes (`<= 1 MiB`) and auto-detects mapper.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, CoreError> {
        if raw.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "empty ColecoVision cartridge image",
            )));
        }
        if raw.len() > COLECO_MAX_ROM_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "ColecoVision cartridge exceeds 1 MiB MegaCart limit ({} bytes)",
                raw.len()
            )));
        }

        let rom = raw.to_vec();
        let fingerprint = sha256(&rom);
        let header = inspect_coleco_header(&rom);
        let num_16k_banks = rom.len().div_ceil(COLECO_BANK_BYTES).max(1);

        let mut cart = Self {
            header,
            rom,
            fingerprint,
            mapper: header.detected_mapper,
            num_16k_banks,
            fixed_bank: header.fixed_bank,
            upper_bank: 0,
            eeprom_active: matches!(header.detected_mapper, ColecoMapperKind::ActivisionEeprom),
            eeprom: ColecoI2cEeprom::new(ColecoEepromKind::X24c256),
            sram_capable: matches!(header.detected_mapper, ColecoMapperKind::CartSram),
            sram: vec![0u8; COLECO_CART_SRAM_BYTES],
            sram_enabled: matches!(header.detected_mapper, ColecoMapperKind::CartSram),
            sram_used: false,
            sram_dirty: false,
            rom_cheats: Vec::new(),
        };
        cart.reset();
        Ok(cart)
    }

    /// Power-of-two EPROM bank mask (`next_power_of_two(num_16k_banks) - 1`).
    #[inline]
    pub const fn bank_mask(&self) -> u8 {
        (self.num_16k_banks.next_power_of_two() - 1) as u8
    }

    /// Enables combined MegaCart + I²C EEPROM + `$FF50` SRAM peripherals for the built-in
    /// synthetic `MegaCartEeprom` smoke workload.
    pub fn enable_smoke_combo(&mut self) {
        self.eeprom_active = true;
        self.sram_capable = true;
    }

    /// Resets volatile banking registers and I²C bus lines while preserving persistent EEPROM/SRAM.
    pub fn reset(&mut self) {
        self.upper_bank = if (self.mapper == ColecoMapperKind::Standard || self.fixed_bank == 0)
            && self.num_16k_banks > 1
        {
            1
        } else {
            0
        };
        self.eeprom.reset_bus();
        self.sram_enabled = matches!(self.mapper, ColecoMapperKind::CartSram);
    }

    /// Overrides the active mapper architecture (preserving persistent save bytes).
    pub fn set_mapper(&mut self, mapper: ColecoMapperKind) {
        self.mapper = mapper;
        self.sram_capable = matches!(mapper, ColecoMapperKind::CartSram);
        match mapper {
            ColecoMapperKind::ActivisionEeprom => {
                self.eeprom_active = true;
                if self.num_16k_banks > 1 && detect_header_at(&self.rom, 0) != ColecoHeaderKind::None
                {
                    self.fixed_bank = 0;
                }
            }
            ColecoMapperKind::CartSram => {
                self.eeprom_active = false;
            }
            ColecoMapperKind::Standard => {
                self.fixed_bank = 0;
                if !self.eeprom.used && !self.eeprom.dirty {
                    self.eeprom_active = false;
                }
            }
            ColecoMapperKind::MegaCart => {
                self.fixed_bank = self.header.fixed_bank;
                if !self.eeprom.used && !self.eeprom.dirty {
                    self.eeprom_active = false;
                }
            }
        }
        self.reset();
    }

    /// Selects the I²C EEPROM chip model (`24C08` 1 KiB or `24C256` 32 KiB) and activates EEPROM pins.
    pub fn set_eeprom_kind(&mut self, kind: ColecoEepromKind) {
        self.eeprom.set_kind(kind);
        self.eeprom_active = true;
    }

    /// Returns whether EEPROM or cartridge SRAM has unsaved writes.
    #[inline]
    pub const fn is_persistent_dirty(&self) -> bool {
        self.eeprom.dirty || self.sram_dirty
    }

    /// Clears persistent dirty flags after a successful host save flush.
    #[inline]
    pub fn clear_persistent_dirty(&mut self) {
        self.eeprom.dirty = false;
        self.sram_dirty = false;
    }

    /// Synchronizes CoW `ROM:` compare-and-replace cheats from [`CheatTable`].
    pub fn sync_rom_cheats(&mut self, cheats: &CheatTable) {
        self.rom_cheats.clear();
        for entry in cheats.entries() {
            if !entry.enabled {
                continue;
            }
            if let CheatKind::RomCompareReplace {
                addr,
                value,
                compare,
            } = entry.kind
            {
                let phys = if self.rom.len() <= COLECO_STANDARD_ROM_BYTES
                    && (0x8000..=0xFFFF).contains(&addr)
                {
                    (addr - 0x8000) as usize
                } else {
                    addr as usize
                };
                if phys < self.rom.len() {
                    self.rom_cheats.push((phys, value, compare));
                }
            }
        }
    }

    #[inline(always)]
    fn apply_rom_cheat(&self, phys: usize, raw: u8) -> u8 {
        if self.rom_cheats.is_empty() {
            return raw;
        }
        let mut out = raw;
        for &(addr, val, cmp) in &self.rom_cheats {
            if addr == phys && cmp.is_none_or(|c| c == raw) {
                out = val;
            }
        }
        out
    }

    #[inline(always)]
    fn read_rom_16k(&self, bank: usize, offset: usize) -> u8 {
        // Power-of-two EPROM masking: unpopulated upper banks read open-bus `0xFF`.
        let b = bank & usize::from(self.bank_mask());
        let phys = (b << 14) | (offset & 0x3FFF);
        if phys < self.rom.len() {
            self.apply_rom_cheat(phys, self.rom[phys])
        } else {
            0xFF
        }
    }

    #[inline]
    fn write_eeprom_pins(&mut self, addr: u16) -> bool {
        match addr {
            0xFFC0..=0xFFCF => {
                self.eeprom.set_scl(false);
                true
            }
            0xFFD0..=0xFFDF => {
                self.eeprom.set_scl(true);
                true
            }
            0xFFE0..=0xFFEF => {
                self.eeprom.set_sda(false);
                true
            }
            0xFFF0..=0xFFFF => {
                self.eeprom.set_sda(true);
                true
            }
            _ => false,
        }
    }

    /// Side-effect-free peek of cartridge address space (`$8000..=$FFFF`) for disassemblers & debugger.
    pub fn peek(&self, addr: u16) -> u8 {
        if addr < 0x8000 {
            return 0xFF;
        }
        if self.sram_enabled && addr >= 0xE000 {
            return self.sram[usize::from(addr & 0x1FFF)];
        }
        if self.eeprom_active && addr == 0xFF80 {
            return u8::from(self.eeprom.read_sda());
        }
        let rel = usize::from(addr - 0x8000);
        match self.mapper {
            ColecoMapperKind::Standard | ColecoMapperKind::CartSram => {
                if rel < self.rom.len() {
                    self.apply_rom_cheat(rel, self.rom[rel])
                } else {
                    0xFF
                }
            }
            ColecoMapperKind::MegaCart | ColecoMapperKind::ActivisionEeprom => {
                if addr < 0xC000 {
                    self.read_rom_16k(usize::from(self.fixed_bank), rel)
                } else {
                    self.read_rom_16k(usize::from(self.upper_bank), rel)
                }
            }
        }
    }

    /// Reads one byte from cartridge address space (`$8000..=$FFFF`), triggering MegaCart `$FFC0..=$FFFF`
    /// bankswitching and Activision `$FF80` I²C SDA reads.
    #[inline]
    pub fn read(&mut self, addr: u16) -> u8 {
        if addr < 0x8000 {
            return 0xFF;
        }
        if self.sram_enabled && addr >= 0xE000 {
            return self.sram[usize::from(addr & 0x1FFF)];
        }
        if self.eeprom_active && addr == 0xFF80 {
            return u8::from(self.eeprom.read_sda());
        }

        match self.mapper {
            ColecoMapperKind::Standard | ColecoMapperKind::CartSram => {
                let rel = usize::from(addr - 0x8000);
                if rel < self.rom.len() {
                    self.apply_rom_cheat(rel, self.rom[rel])
                } else {
                    0xFF
                }
            }
            ColecoMapperKind::MegaCart => {
                if addr >= 0xFFC0 {
                    self.upper_bank = (addr as u8) & 0x3F & self.bank_mask();
                }
                let rel = usize::from(addr - 0x8000);
                if addr < 0xC000 {
                    self.read_rom_16k(usize::from(self.fixed_bank), rel)
                } else {
                    self.read_rom_16k(usize::from(self.upper_bank), rel)
                }
            }
            ColecoMapperKind::ActivisionEeprom => {
                let rel = usize::from(addr - 0x8000);
                if addr < 0xC000 {
                    self.read_rom_16k(usize::from(self.fixed_bank), rel)
                } else {
                    self.read_rom_16k(usize::from(self.upper_bank), rel)
                }
            }
        }
    }

    /// Writes to cartridge address space (`$8000..=$FFFF`), strictly gated by active mapper:
    /// - `Standard`: read-only ROM (except explicit EEPROM override if enabled)
    /// - `CartSram`: `$FF50` SRAM window enable + `$E000..=$FFFF` 8 KiB SRAM writes
    /// - `ActivisionEeprom`: `$FF80/$FF90/$FFA0/$FFB0` bank select + `$FFC0..=$FFFF` I²C EEPROM pins
    /// - `MegaCart`: write-based `$FFC0..=$FFFF` bank select (or I²C EEPROM pins when EEPROM enabled;
    ///   `$FF50`/SRAM gated strictly to `sram_capable`)
    pub fn write(&mut self, addr: u16, val: u8) {
        if addr < 0x8000 {
            return;
        }
        match self.mapper {
            ColecoMapperKind::Standard => {
                if self.eeprom_active {
                    let _ = self.write_eeprom_pins(addr);
                }
            }
            ColecoMapperKind::CartSram => {
                if addr == 0xFF50 {
                    self.sram_enabled = (val & 0x01) != 0;
                    return;
                }
                if self.sram_enabled && addr >= 0xE000 {
                    let off = usize::from(addr & 0x1FFF);
                    if self.sram[off] != val {
                        self.sram[off] = val;
                        self.sram_dirty = true;
                    }
                    self.sram_used = true;
                }
            }
            ColecoMapperKind::ActivisionEeprom => {
                if self.write_eeprom_pins(addr) {
                    return;
                }
                if self.num_16k_banks > 1 && matches!(addr, 0xFF80..=0xFFBF) {
                    let bank = match addr & 0xFFF0 {
                        0xFF80 => 0u8,
                        0xFF90 => 1u8,
                        0xFFA0 => 2u8,
                        0xFFB0 => 3u8,
                        _ => self.upper_bank,
                    };
                    self.upper_bank = bank & self.bank_mask();
                }
            }
            ColecoMapperKind::MegaCart => {
                if self.sram_capable && addr == 0xFF50 {
                    self.sram_enabled = (val & 0x01) != 0;
                    return;
                }
                if addr >= 0xFFC0 {
                    if self.eeprom_active {
                        let _ = self.write_eeprom_pins(addr);
                    } else if !self.sram_enabled {
                        self.upper_bank = (addr as u8) & 0x3F & self.bank_mask();
                    }
                    return;
                }
                if self.sram_enabled && addr >= 0xE000 {
                    let off = usize::from(addr & 0x1FFF);
                    if self.sram[off] != val {
                        self.sram[off] = val;
                        self.sram_dirty = true;
                    }
                    self.sram_used = true;
                }
            }
        }
    }

    /// Exports persistent save bytes for `media_slots::SAVE` (`1`) / OPFS persistence.
    pub fn export_save_bytes(&self) -> Vec<u8> {
        if self.mapper == ColecoMapperKind::CartSram && !self.eeprom.used && !self.eeprom.dirty {
            return self.sram.clone();
        }
        if self.eeprom_active || self.eeprom.used || self.eeprom.dirty {
            self.eeprom.data.clone()
        } else if self.sram_used || self.sram_dirty {
            self.sram.clone()
        } else {
            Vec::new()
        }
    }

    /// Imports persistent save bytes from `media_slots::SAVE` (`1`) / OPFS persistence.
    pub fn import_save_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if bytes.len() == EEPROM_24C08_BYTES {
            self.eeprom.set_kind(ColecoEepromKind::X24c08);
            self.eeprom.load_bytes(bytes);
            self.eeprom_active = true;
        } else if bytes.len() == EEPROM_24C256_BYTES {
            self.eeprom.set_kind(ColecoEepromKind::X24c256);
            self.eeprom.load_bytes(bytes);
            self.eeprom_active = true;
        } else if bytes.len() == COLECO_CART_SRAM_BYTES || bytes.len() == 2048 {
            self.sram.fill(0);
            let n = bytes.len().min(self.sram.len());
            self.sram[..n].copy_from_slice(&bytes[..n]);
            self.sram_capable = true;
            self.sram_used = true;
            self.sram_dirty = false;
        } else if bytes.len() < EEPROM_24C08_BYTES {
            self.eeprom.set_kind(ColecoEepromKind::X24c08);
            self.eeprom.load_bytes(bytes);
            self.eeprom_active = true;
        } else {
            self.eeprom.set_kind(ColecoEepromKind::X24c256);
            self.eeprom.load_bytes(bytes);
            self.eeprom_active = true;
        }
    }

    pub fn save_state(&self) -> ColecoCartridgeState {
        ColecoCartridgeState {
            mapper: self.mapper,
            fixed_bank: self.fixed_bank,
            upper_bank: self.upper_bank,
            eeprom_active: self.eeprom_active,
            eeprom: self.eeprom.clone(),
            sram_capable: self.sram_capable,
            sram_enabled: self.sram_enabled,
            sram_used: self.sram_used,
            sram_dirty: self.sram_dirty,
            sram: self.sram.clone(),
        }
    }

    pub fn load_state(&mut self, state: &ColecoCartridgeState) {
        self.mapper = state.mapper;
        let mask = self.bank_mask();
        self.fixed_bank = state.fixed_bank & mask;
        self.upper_bank = state.upper_bank & mask;
        self.eeprom_active = state.eeprom_active;
        self.eeprom = state.eeprom.clone();
        self.sram_capable = state.sram_capable;
        self.sram_enabled = state.sram_enabled;
        self.sram_used = state.sram_used;
        self.sram_dirty = state.sram_dirty;
        if state.sram.len() == COLECO_CART_SRAM_BYTES {
            self.sram.copy_from_slice(&state.sram);
        }
    }
}

#[inline]
fn detect_header_at(rom: &[u8], offset: usize) -> ColecoHeaderKind {
    if offset + 2 > rom.len() {
        return ColecoHeaderKind::None;
    }
    match (rom[offset], rom[offset + 1]) {
        (0xAA, 0x55) => ColecoHeaderKind::StandardAa55,
        (0x55, 0xAA) => ColecoHeaderKind::Fast55Aa,
        _ => ColecoHeaderKind::None,
    }
}

/// Inspects a raw ColecoVision ROM image to detect header signature, entry PC, and mapper kind.
pub fn inspect_coleco_header(rom: &[u8]) -> ColecoCartHeader {
    let num_16k_banks = rom.len().div_ceil(COLECO_BANK_BYTES).max(1);
    if rom.len() <= COLECO_STANDARD_ROM_BYTES {
        let kind = detect_header_at(rom, 0);
        let start_game_pc = if rom.len() >= 12 {
            u16::from_le_bytes([rom[0x0A], rom[0x0B]])
        } else {
            0x8000
        };
        return ColecoCartHeader {
            kind,
            start_game_pc,
            detected_mapper: ColecoMapperKind::Standard,
            fixed_bank: 0,
            num_16k_banks: num_16k_banks as u8,
        };
    }

    // MegaCart (> 32 KiB): authentic Bryan Edewaard MegaCart places the fixed boot bank in the
    // LAST 16 KiB bank (`num_16k_banks - 1`).
    // Activision PCB (up to 64 KiB = 4 banks): places the fixed boot bank in bank 0 (`offset 0`)
    // and does NOT bankswitch on `$FFC0..=$FFFF` reads.
    let last_bank = num_16k_banks - 1;
    let last_off = last_bank * COLECO_BANK_BYTES;
    let last_kind = detect_header_at(rom, last_off);
    let first_kind = detect_header_at(rom, 0);

    let (fixed_bank, kind, base_off, detected_mapper) = if last_kind != ColecoHeaderKind::None {
        (last_bank as u8, last_kind, last_off, ColecoMapperKind::MegaCart)
    } else if first_kind != ColecoHeaderKind::None && num_16k_banks <= 4 {
        (0u8, first_kind, 0usize, ColecoMapperKind::ActivisionEeprom)
    } else if first_kind != ColecoHeaderKind::None {
        (0u8, first_kind, 0usize, ColecoMapperKind::MegaCart)
    } else {
        (
            last_bank as u8,
            ColecoHeaderKind::None,
            last_off,
            ColecoMapperKind::MegaCart,
        )
    };

    let start_game_pc = if base_off + 12 <= rom.len() {
        u16::from_le_bytes([rom[base_off + 0x0A], rom[base_off + 0x0B]])
    } else {
        0x8000
    };

    ColecoCartHeader {
        kind,
        start_game_pc,
        detected_mapper,
        fixed_bank,
        num_16k_banks: num_16k_banks as u8,
    }
}
