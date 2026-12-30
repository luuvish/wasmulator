// SPDX-License-Identifier: MIT
//! Clean-room Sega Master System / Game Gear / SG-1000 cartridge loader, header inspector,
//! hardware mapper suite, 93C46 Microwire serial EEPROM, and battery save persistence.
//!
//! Supported mappers (auto-detected via clean-room header & opcode heuristics or explicit override):
//! - **Standard Sega Mapper** (`$FFFC..$FFFF` 16 KiB banks + up to 32 KiB battery SRAM at `$8000` / `$C000`)
//! - **Game Gear Serial 93C46 EEPROM** (`$FFFC` bit 7 / bit 3 mapping 64×16-bit Microwire EEPROM at `$8000`)
//! - **Codemasters Mapper** (`$0000`/`$4000`/`$8000` 16 KiB banks + Ernie Els Golf 8 KiB RAM at `$A000..$BFFF`)
//! - **Korean `$A000` Mapper** (`$A000` slot-2 16 KiB bank)
//! - **Korean MSX-style 4×8 KiB Mapper** (`$0000..$0003` 8 KiB banks)
//! - **Korean Janggun Mapper** (`$4000`/`$6000`/`$8000`/`$A000` 8 KiB banks + bit-6 bit-reversal + `$FFFE`/`$FFFF`)
//! - **Korean Nemesis Mapper** (`$0000..$0003` 8 KiB banks with last 8 KiB bank fixed at `$0000..$1FFF`)
//! - **4Pak All Action** (`$3FFE`/`$7FFF`/`$BFFF` 16 KiB banks with `(reg0 & 0x30) + reg2` slot 2)
//! - **SG-1000** (flat 32/48 KiB + Dahjee Type A/B 8 KiB RAM, `$8000` 8 KiB RAM, and Terebi Oekaki tablet)

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError, StorageError};
use wasmulator_runtime_common::sha256;

use crate::profile::SmsEffectiveProfile;

/// Maximum Sega battery SRAM capacity (`2 × 16 KiB = 32 KiB`).
pub const SEGA_SRAM_BYTES: usize = 32 * 1024;
/// Codemasters / SG-1000 cartridge RAM capacity (`8 KiB`).
pub const CART_RAM_8K_BYTES: usize = 8 * 1024;
/// Microwire 93C46 EEPROM capacity (`64 × 16-bit words = 128 bytes`).
pub const EEPROM_93C46_BYTES: usize = 128;

/// Supported SMS / Game Gear / SG-1000 cartridge mapper kinds.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MapperKind {
    #[default]
    Sega = 0,
    SegaEeprom93c46 = 1,
    Codemasters = 2,
    KoreanA000 = 3,
    KoreanMsx = 4,
    KoreanJanggun = 5,
    Nemesis = 6,
    FourPak = 7,
    Sg1000 = 8,
}

/// Optional SG-1000 cartridge RAM / drawing tablet extension mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Sg1000RamMode {
    /// Standard flat SG-1000 ROM (up to 48 KiB).
    #[default]
    None = 0,
    /// Dahjee Type A: 8 KiB RAM at `0x2000..=0x3FFF`.
    Ram2000 = 1,
    /// 8 KiB RAM at `0x8000..=0x9FFF` (32 KiB ROM + 8 KiB RAM carts).
    Ram8000 = 2,
    /// Dahjee Type B: 8 KiB RAM overriding `0xC000..=0xDFFF` (replaces 1 KiB SG-1000 WRAM).
    RamC000 = 3,
    /// Terebi Oekaki drawing tablet memory-mapped I/O (`0x6000`/`0x8000`/`0xA000`).
    TerebiOekaki = 4,
}

/// Parsed clean-room cartridge metadata extracted from ROM bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmsCartHeader {
    pub has_tmr_sega: bool,
    pub header_offset: usize,
    pub checksum: u16,
    pub product_code: u32,
    pub version: u8,
    pub region_code: u8,
    pub rom_size_code: u8,
    pub has_codemasters_header: bool,
    pub detected_profile: SmsEffectiveProfile,
    pub detected_mapper: MapperKind,
    pub sg_ram_mode: Sg1000RamMode,
}

// ============================================================================
// Microwire 93C46 64×16-Bit (128-Byte) Serial EEPROM
// ============================================================================

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum EepromState {
    #[default]
    Idle,
    Opcode,
    ReadData,
    WriteData,
    WriteAllData,
    Done,
}

/// Clean-room Microwire 93C46 serial EEPROM (`64 × 16-bit = 128 bytes`) used by Game Gear sports carts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Eeprom93c46 {
    words: Vec<u16>,
    state: EepromState,
    cs: bool,
    clk: bool,
    di: bool,
    do_pin: bool,
    write_enabled: bool,
    shift_reg: u32,
    bits_remaining: u8,
    addr: u8,
    read_word: u16,
    pub dirty: bool,
}

impl Default for Eeprom93c46 {
    fn default() -> Self {
        Self::new()
    }
}

impl Eeprom93c46 {
    /// Creates an erased (all `0xFFFF`) 93C46 EEPROM in standby state.
    pub fn new() -> Self {
        Self {
            words: vec![0xFFFF; 64],
            state: EepromState::Idle,
            cs: false,
            clk: false,
            di: false,
            do_pin: true,
            write_enabled: false,
            shift_reg: 0,
            bits_remaining: 0,
            addr: 0,
            read_word: 0,
            dirty: false,
        }
    }

    /// Resets serial bus lines and command FSM while preserving stored EEPROM contents.
    pub fn reset_bus(&mut self) {
        self.state = EepromState::Idle;
        self.cs = false;
        self.clk = false;
        self.di = false;
        self.do_pin = true;
        self.shift_reg = 0;
        self.bits_remaining = 0;
    }

    /// Writes the Game Gear `$8000` EEPROM line register (`bit 0 = DI`, `bit 1 = CLK`, `bit 2 = CS`).
    pub fn write_lines(&mut self, val: u8) {
        let new_di = (val & 0x01) != 0;
        let new_clk = (val & 0x02) != 0;
        let new_cs = (val & 0x04) != 0;

        if !new_cs {
            // CS low returns 93C46 to standby immediately.
            self.cs = false;
            self.clk = new_clk;
            self.di = new_di;
            self.state = EepromState::Idle;
            self.shift_reg = 0;
            self.bits_remaining = 0;
            self.do_pin = true;
            return;
        }

        let rising_clk = new_clk && !self.clk;
        self.cs = true;
        self.clk = new_clk;
        self.di = new_di;

        if rising_clk {
            self.on_clock_rising();
        }
    }

    /// Reads the Game Gear `$8000` EEPROM line register (`bit 0 = DO`, `bit 1 = CLK`, `bit 2 = CS`).
    #[inline]
    pub const fn read_lines(&self) -> u8 {
        let mut out = 0u8;
        if self.do_pin {
            out |= 0x01;
        }
        if self.clk {
            out |= 0x02;
        }
        if self.cs {
            out |= 0x04;
        }
        out
    }

    fn on_clock_rising(&mut self) {
        match self.state {
            EepromState::Idle => {
                if self.di {
                    self.state = EepromState::Opcode;
                    self.shift_reg = 0;
                    self.bits_remaining = 8; // 2-bit opcode + 6-bit address
                }
            }
            EepromState::Opcode => {
                self.shift_reg = (self.shift_reg << 1) | u32::from(self.di);
                self.bits_remaining = self.bits_remaining.saturating_sub(1);
                if self.bits_remaining == 0 {
                    let opcode = ((self.shift_reg >> 6) & 0x03) as u8;
                    let addr = (self.shift_reg & 0x3F) as u8;
                    self.addr = addr;
                    match opcode {
                        0b10 => {
                            // READ: output leading dummy 0 bit, then 16 data bits MSB-first.
                            self.read_word = self.words[usize::from(addr)];
                            self.do_pin = false;
                            self.bits_remaining = 16;
                            self.state = EepromState::ReadData;
                        }
                        0b01 => {
                            // WRITE: clock in 16 data bits MSB-first.
                            self.shift_reg = 0;
                            self.bits_remaining = 16;
                            self.state = EepromState::WriteData;
                        }
                        0b11 => {
                            // ERASE single word to 0xFFFF.
                            if self.write_enabled {
                                self.words[usize::from(addr)] = 0xFFFF;
                                self.dirty = true;
                            }
                            self.do_pin = true;
                            self.state = EepromState::Done;
                        }
                        _ => {
                            // 0b00: EWDS / WRAL / ERAL / EWEN selected by A5..A4.
                            match (addr >> 4) & 0x03 {
                                0b00 => {
                                    self.write_enabled = false;
                                    self.do_pin = true;
                                    self.state = EepromState::Done;
                                }
                                0b11 => {
                                    self.write_enabled = true;
                                    self.do_pin = true;
                                    self.state = EepromState::Done;
                                }
                                0b10 => {
                                    if self.write_enabled {
                                        self.words.fill(0xFFFF);
                                        self.dirty = true;
                                    }
                                    self.do_pin = true;
                                    self.state = EepromState::Done;
                                }
                                _ => {
                                    // 0b01: WRAL (write 16-bit word to all 64 addresses).
                                    self.shift_reg = 0;
                                    self.bits_remaining = 16;
                                    self.state = EepromState::WriteAllData;
                                }
                            }
                        }
                    }
                }
            }
            EepromState::ReadData => {
                self.do_pin = (self.read_word & 0x8000) != 0;
                self.read_word <<= 1;
                self.bits_remaining = self.bits_remaining.saturating_sub(1);
                if self.bits_remaining == 0 {
                    // 93C46 supports sequential reads across consecutive word addresses.
                    self.addr = (self.addr + 1) & 0x3F;
                    self.read_word = self.words[usize::from(self.addr)];
                    self.bits_remaining = 16;
                }
            }
            EepromState::WriteData => {
                self.shift_reg = (self.shift_reg << 1) | u32::from(self.di);
                self.bits_remaining = self.bits_remaining.saturating_sub(1);
                if self.bits_remaining == 0 {
                    if self.write_enabled {
                        self.words[usize::from(self.addr)] = (self.shift_reg & 0xFFFF) as u16;
                        self.dirty = true;
                    }
                    self.do_pin = true;
                    self.state = EepromState::Done;
                }
            }
            EepromState::WriteAllData => {
                self.shift_reg = (self.shift_reg << 1) | u32::from(self.di);
                self.bits_remaining = self.bits_remaining.saturating_sub(1);
                if self.bits_remaining == 0 {
                    if self.write_enabled {
                        let val = (self.shift_reg & 0xFFFF) as u16;
                        self.words.fill(val);
                        self.dirty = true;
                    }
                    self.do_pin = true;
                    self.state = EepromState::Done;
                }
            }
            EepromState::Done => {
                self.do_pin = true;
            }
        }
    }

    /// Exports all 64 words as 128 little-endian bytes.
    pub fn export_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(EEPROM_93C46_BYTES);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Imports up to 128 little-endian bytes into the 64-word EEPROM array.
    pub fn import_bytes(&mut self, bytes: &[u8]) {
        for (i, chunk) in bytes.chunks_exact(2).take(64).enumerate() {
            self.words[i] = u16::from_le_bytes([chunk[0], chunk[1]]);
        }
        self.dirty = false;
    }

    /// Direct read helper for unit tests / debugging.
    #[inline]
    pub fn word(&self, addr: usize) -> u16 {
        self.words.get(addr).copied().unwrap_or(0xFFFF)
    }
}

// ============================================================================
// Persistent Battery Save Slot Adapter (`Slot 1 = SAVE`)
// ============================================================================

/// Writable host `BlockStorage` adapter for Slot 1 (SRAM / 93C46 EEPROM persistence).
pub struct BatterySaveSlot {
    storage: Box<dyn BlockStorage>,
}

impl BatterySaveSlot {
    pub fn new(storage: Box<dyn BlockStorage>) -> Self {
        Self { storage }
    }

    pub fn load_into_cart(&mut self, cart: &mut Cartridge) -> Result<(), CoreError> {
        let raw = self.storage.read_all()?;
        if !raw.is_empty() {
            cart.import_save_bytes(&raw);
        }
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
pub struct CartridgeSaveState {
    pub mapper: MapperKind,
    pub sg_ram_mode: Sg1000RamMode,
    pub ram_ctrl: u8,
    pub rom_banks: [u8; 4],
    pub janggun_rev: [bool; 4],
    pub fourpak_raw_bank2: u8,
    pub cm_ram_enabled: bool,
    pub eeprom_mode: bool,
    pub sram_used: bool,
    pub ram_dirty: bool,
    pub sram: Vec<u8>,
    pub eeprom: Eeprom93c46,
    pub terebi_latch: u8,
    pub terebi_x: u8,
    pub terebi_y: u8,
    pub terebi_pressed: bool,
}

// ============================================================================
// Cartridge Core & All Mappers
// ============================================================================

/// Complete SMS / Game Gear / SG-1000 cartridge owning immutable ROM and mutable mapper/save state.
pub struct Cartridge {
    pub header: SmsCartHeader,
    pub rom: Vec<u8>,
    pub sram: Vec<u8>,
    pub eeprom: Eeprom93c46,
    pub fingerprint: [u8; 32],
    pub num_16k_banks: usize,
    pub num_8k_banks: usize,

    pub mapper: MapperKind,
    pub sg_ram_mode: Sg1000RamMode,
    pub ram_ctrl: u8,
    /// Active ROM bank registers:
    /// - 16 KiB mappers (`Sega`, `Codemasters`, `KoreanA000`, `FourPak`): `rom_banks[0..3]`
    /// - 8 KiB mappers (`KoreanMsx`, `KoreanJanggun`, `Nemesis`): `rom_banks[0..4]` for `$4000/$6000/$8000/$A000`
    pub rom_banks: [u8; 4],
    /// Per-8 KiB-slot bit-reversal flags for `MapperKind::KoreanJanggun`.
    pub janggun_rev: [bool; 4],
    /// Raw `$BFFF` register value for `MapperKind::FourPak` (`slot2 = (bank0 & 0x30) + raw_bank2`).
    pub fourpak_raw_bank2: u8,
    /// Ernie Els Golf 8 KiB RAM enable flag (`$4000` write bit 7 on `MapperKind::Codemasters`).
    pub cm_ram_enabled: bool,
    /// True once Game Gear 93C46 EEPROM is active (`MapperKind::SegaEeprom93c46` or `$FFFC` bit 7).
    pub eeprom_mode: bool,
    /// True if SRAM was written or loaded from Slot 1.
    pub sram_used: bool,
    /// True if persistent SRAM or EEPROM has unsaved guest writes.
    pub ram_dirty: bool,

    // Terebi Oekaki drawing tablet registers (SG-1000 extension)
    pub terebi_latch: u8,
    pub terebi_x: u8,
    pub terebi_y: u8,
    pub terebi_pressed: bool,
}

impl Cartridge {
    /// Parses raw `.sms`/`.gg`/`.sg` bytes (stripping optional 512-byte copier headers),
    /// inspects headers/heuristics, and initializes the cartridge.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, CoreError> {
        if raw.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "empty SMS/GG/SG-1000 ROM image",
            )));
        }

        // Strip standard 512-byte copier header if present.
        let body = if raw.len() > 512 && (raw.len() % 1024) == 512 {
            &raw[512..]
        } else {
            raw
        };

        if body.is_empty() || body.len() > 8 * 1024 * 1024 {
            return Err(CoreError::InvalidMedia(format!(
                "invalid SMS/GG/SG-1000 ROM size ({} bytes)",
                body.len()
            )));
        }

        let rom = body.to_vec();
        let fingerprint = sha256(&rom);
        let header = inspect_cartridge_header(&rom);

        let num_16k_banks = rom.len().div_ceil(16 * 1024).max(1);
        let num_8k_banks = rom.len().div_ceil(8 * 1024).max(1);
        let mapper = header.detected_mapper;
        let sg_ram_mode = header.sg_ram_mode;
        let eeprom_mode = mapper == MapperKind::SegaEeprom93c46;

        let mut cart = Self {
            header,
            rom,
            sram: vec![0u8; SEGA_SRAM_BYTES],
            eeprom: Eeprom93c46::new(),
            fingerprint,
            num_16k_banks,
            num_8k_banks,
            mapper,
            sg_ram_mode,
            ram_ctrl: 0,
            rom_banks: [0, 1, 2, 3],
            janggun_rev: [false; 4],
            fourpak_raw_bank2: 2,
            cm_ram_enabled: false,
            eeprom_mode,
            sram_used: false,
            ram_dirty: false,
            terebi_latch: 0,
            terebi_x: 0x80,
            terebi_y: 0x60,
            terebi_pressed: false,
        };
        cart.reset();
        Ok(cart)
    }

    /// Loads a cartridge from a `BlockStorage` handle.
    pub fn from_storage(storage: &mut dyn BlockStorage) -> Result<Self, CoreError> {
        let bytes = storage.read_all()?;
        Self::from_bytes(&bytes)
    }

    /// Overrides the active mapper kind and resets banking registers (preserves SRAM/EEPROM).
    pub fn set_mapper(&mut self, mapper: MapperKind) {
        self.mapper = mapper;
        if mapper == MapperKind::SegaEeprom93c46 {
            self.eeprom_mode = true;
        }
        self.reset();
    }

    /// Overrides the SG-1000 cartridge RAM extension mode.
    pub fn set_sg_ram_mode(&mut self, mode: Sg1000RamMode) {
        self.sg_ram_mode = mode;
    }

    /// Resets volatile mapper registers to power-on state while preserving battery SRAM/EEPROM.
    pub fn reset(&mut self) {
        self.ram_ctrl = 0;
        self.janggun_rev = [false; 4];
        self.cm_ram_enabled = false;
        self.terebi_latch = 0;
        self.eeprom.reset_bus();

        match self.mapper {
            MapperKind::Sega | MapperKind::SegaEeprom93c46 | MapperKind::KoreanA000 => {
                self.rom_banks = [0, 1, 2, 0];
            }
            MapperKind::Codemasters => {
                self.rom_banks = [0, 1, 0, 0];
            }
            MapperKind::FourPak => {
                self.rom_banks = [0, 1, 2, 0];
                self.fourpak_raw_bank2 = 2;
            }
            MapperKind::KoreanMsx | MapperKind::KoreanJanggun | MapperKind::Nemesis => {
                // Default four 8 KiB slots ($4000, $6000, $8000, $A000) to consecutive banks.
                self.rom_banks = [2, 3, 4, 5];
            }
            MapperKind::Sg1000 => {
                self.rom_banks = [0, 1, 2, 0];
            }
        }
    }

    /// Returns whether battery SRAM or 93C46 EEPROM has unsaved changes.
    #[inline]
    pub const fn is_persistent_dirty(&self) -> bool {
        self.ram_dirty || self.eeprom.dirty
    }

    /// Clears the persistent dirty flags after a successful host save flush.
    #[inline]
    pub fn clear_persistent_dirty(&mut self) {
        self.ram_dirty = false;
        self.eeprom.dirty = false;
    }

    /// Returns whether the cartridge overrides `$C000..=$FFFF` System Work RAM
    /// (Sega mapper `$FFFC` bit 4 or SG-1000 Dahjee Type B).
    #[inline]
    pub const fn overrides_system_ram(&self) -> bool {
        (matches!(self.mapper, MapperKind::Sega | MapperKind::SegaEeprom93c46)
            && (self.ram_ctrl & 0x10) != 0)
            || (matches!(self.mapper, MapperKind::Sg1000)
                && matches!(self.sg_ram_mode, Sg1000RamMode::RamC000))
    }

    /// Reads a byte from cartridge RAM mapped over `$C000..=$FFFF` when [`Self::overrides_system_ram`] is true.
    #[inline]
    pub fn read_system_ram_override(&self, addr: u16) -> u8 {
        match self.mapper {
            MapperKind::Sega | MapperKind::SegaEeprom93c46 => {
                // Lower 8 KiB of SRAM bank 0 mirrored across $C000..$FFFF.
                self.sram[usize::from(addr & 0x1FFF)]
            }
            MapperKind::Sg1000 => self.sram[usize::from(addr & 0x1FFF)],
            _ => 0xFF,
        }
    }

    /// Writes a byte to cartridge RAM mapped over `$C000..=$FFFF` when [`Self::overrides_system_ram`] is true.
    #[inline]
    pub fn write_system_ram_override(&mut self, addr: u16, val: u8) {
        let off = usize::from(addr & 0x1FFF);
        self.sram[off] = val;
        self.sram_used = true;
        self.ram_dirty = true;
    }

    /// Helper: reads from raw ROM at a 16 KiB bank + 14-bit offset with safe modulo wrapping.
    #[inline(always)]
    fn read_rom_16k(&self, bank: usize, offset: usize) -> u8 {
        let b = bank % self.num_16k_banks;
        let idx = (b << 14) | (offset & 0x3FFF);
        if idx < self.rom.len() {
            self.rom[idx]
        } else {
            self.rom[idx % self.rom.len()]
        }
    }

    /// Helper: reads from raw ROM at an 8 KiB bank + 13-bit offset with safe modulo wrapping.
    #[inline(always)]
    fn read_rom_8k(&self, bank: usize, offset: usize) -> u8 {
        let b = bank % self.num_8k_banks;
        let idx = (b << 13) | (offset & 0x1FFF);
        if idx < self.rom.len() {
            self.rom[idx]
        } else {
            self.rom[idx % self.rom.len()]
        }
    }

    /// Computes Sega mapper bank-shift offset from `$FFFC` bits 0..1.
    #[inline(always)]
    const fn sega_bank_shift(&self) -> u8 {
        match self.ram_ctrl & 0x03 {
            1 => 24,
            2 => 16,
            3 => 8,
            _ => 0,
        }
    }

    /// Returns whether `$8000` is currently routed to the Game Gear 93C46 EEPROM.
    #[inline(always)]
    const fn eeprom_mapped_at_8000(&self) -> bool {
        self.eeprom_mode && (self.ram_ctrl & 0x88) != 0
    }

    /// Reads one byte from cartridge address space (`0x0000..=0xBFFF`).
    #[inline]
    pub fn read(&self, addr: u16) -> u8 {
        let a = usize::from(addr);
        match self.mapper {
            MapperKind::Sega | MapperKind::SegaEeprom93c46 => {
                if a < 0x0400 {
                    // First 1 KiB is always fixed to ROM bank 0 for Z80 vectors ($0000/$0038/$0066).
                    return self.rom[a % self.rom.len()];
                }
                let shift = self.sega_bank_shift();
                match a >> 14 {
                    0 => {
                        let bank = usize::from(self.rom_banks[0].wrapping_add(shift));
                        self.read_rom_16k(bank, a)
                    }
                    1 => {
                        let bank = usize::from(self.rom_banks[1].wrapping_add(shift));
                        self.read_rom_16k(bank, a)
                    }
                    _ => {
                        if self.eeprom_mapped_at_8000() && addr == 0x8000 {
                            return self.eeprom.read_lines();
                        }
                        if (self.ram_ctrl & 0x08) != 0 && !self.eeprom_mode {
                            let sram_bank = usize::from((self.ram_ctrl >> 2) & 0x01);
                            return self.sram[(sram_bank << 14) | (a & 0x3FFF)];
                        }
                        let bank = usize::from(self.rom_banks[2].wrapping_add(shift));
                        self.read_rom_16k(bank, a)
                    }
                }
            }
            MapperKind::Codemasters => {
                if self.cm_ram_enabled && (0xA000..=0xBFFF).contains(&a) {
                    return self.sram[a & 0x1FFF];
                }
                let slot = (a >> 14).min(2);
                self.read_rom_16k(usize::from(self.rom_banks[slot]), a)
            }
            MapperKind::KoreanA000 => match a >> 14 {
                0 => self.read_rom_16k(0, a),
                1 => self.read_rom_16k(1, a),
                _ => self.read_rom_16k(usize::from(self.rom_banks[2]), a),
            },
            MapperKind::KoreanMsx => {
                if a < 0x4000 {
                    self.read_rom_16k(0, a)
                } else {
                    let slot = (a - 0x4000) >> 13; // 0..=3 ($4000,$6000,$8000,$A000)
                    self.read_rom_8k(usize::from(self.rom_banks[slot]), a)
                }
            }
            MapperKind::KoreanJanggun => {
                if a < 0x4000 {
                    self.read_rom_16k(0, a)
                } else {
                    let slot = (a - 0x4000) >> 13;
                    let byte = self.read_rom_8k(usize::from(self.rom_banks[slot]), a);
                    if self.janggun_rev[slot] {
                        byte.reverse_bits()
                    } else {
                        byte
                    }
                }
            }
            MapperKind::Nemesis => {
                if a < 0x2000 {
                    // First 8 KiB fixed to last 8 KiB bank of ROM.
                    self.read_rom_8k(self.num_8k_banks.saturating_sub(1), a)
                } else if a < 0x4000 {
                    self.read_rom_8k(1, a)
                } else {
                    let slot = (a - 0x4000) >> 13;
                    self.read_rom_8k(usize::from(self.rom_banks[slot]), a)
                }
            }
            MapperKind::FourPak => {
                let slot = (a >> 14).min(2);
                self.read_rom_16k(usize::from(self.rom_banks[slot]), a)
            }
            MapperKind::Sg1000 => match self.sg_ram_mode {
                Sg1000RamMode::Ram2000 if (0x2000..=0x3FFF).contains(&a) => self.sram[a & 0x1FFF],
                Sg1000RamMode::Ram8000 if (0x8000..=0x9FFF).contains(&a) => self.sram[a & 0x1FFF],
                Sg1000RamMode::TerebiOekaki if a == 0x8000 => {
                    if self.terebi_pressed {
                        0x00
                    } else {
                        0x01
                    }
                }
                Sg1000RamMode::TerebiOekaki if a == 0xA000 => {
                    if (self.terebi_latch & 0x01) != 0 {
                        self.terebi_y
                    } else {
                        self.terebi_x
                    }
                }
                _ => {
                    if a < self.rom.len() {
                        self.rom[a]
                    } else if self.rom.len() <= 0x8000 && a < 0x8000 {
                        self.rom[a % self.rom.len()]
                    } else {
                        0xFF
                    }
                }
            },
        }
    }

    /// Handles writes to cartridge address space (`0x0000..=0xBFFF`).
    /// Returns `Some(sram_byte_offset)` if cartridge SRAM was written (for dirty-page tracking).
    pub fn write(&mut self, addr: u16, val: u8) -> Option<usize> {
        let a = usize::from(addr);
        match self.mapper {
            MapperKind::Sega | MapperKind::SegaEeprom93c46 => {
                if self.eeprom_mapped_at_8000() && addr == 0x8000 {
                    self.eeprom.write_lines(val);
                    return None;
                }
                if (0x8000..=0xBFFF).contains(&a)
                    && (self.ram_ctrl & 0x08) != 0
                    && !self.eeprom_mode
                {
                    let sram_bank = usize::from((self.ram_ctrl >> 2) & 0x01);
                    let off = (sram_bank << 14) | (a & 0x3FFF);
                    self.sram[off] = val;
                    self.sram_used = true;
                    self.ram_dirty = true;
                    return Some(off);
                }
                None
            }
            MapperKind::Codemasters => {
                if self.cm_ram_enabled && (0xA000..=0xBFFF).contains(&a) {
                    let off = a & 0x1FFF;
                    self.sram[off] = val;
                    self.sram_used = true;
                    self.ram_dirty = true;
                    return Some(off);
                }
                match a & 0xC000 {
                    0x0000 => self.rom_banks[0] = val & 0x7F,
                    0x4000 => {
                        self.rom_banks[1] = val & 0x7F;
                        self.cm_ram_enabled = (val & 0x80) != 0;
                    }
                    0x8000 => self.rom_banks[2] = val & 0x7F,
                    _ => {}
                }
                None
            }
            MapperKind::KoreanA000 => {
                if addr == 0xA000 {
                    self.rom_banks[2] = val;
                }
                None
            }
            MapperKind::KoreanMsx | MapperKind::Nemesis => {
                match addr {
                    // Korean MSX-style 4×8 KiB register mapping:
                    // $0000 -> $8000, $0001 -> $A000, $0002 -> $4000, $0003 -> $6000
                    0x0000 => self.rom_banks[2] = val,
                    0x0001 => self.rom_banks[3] = val,
                    0x0002 => self.rom_banks[0] = val,
                    0x0003 => self.rom_banks[1] = val,
                    _ => {}
                }
                None
            }
            MapperKind::KoreanJanggun => {
                match addr {
                    0x4000 => {
                        self.rom_banks[0] = val & 0x3F;
                        self.janggun_rev[0] = (val & 0x40) != 0;
                    }
                    0x6000 => {
                        self.rom_banks[1] = val & 0x3F;
                        self.janggun_rev[1] = (val & 0x40) != 0;
                    }
                    0x8000 => {
                        self.rom_banks[2] = val & 0x3F;
                        self.janggun_rev[2] = (val & 0x40) != 0;
                    }
                    0xA000 => {
                        self.rom_banks[3] = val & 0x3F;
                        self.janggun_rev[3] = (val & 0x40) != 0;
                    }
                    _ => {}
                }
                None
            }
            MapperKind::FourPak => {
                match addr {
                    0x3FFE => {
                        self.rom_banks[0] = val;
                        self.rom_banks[2] = (val & 0x30).wrapping_add(self.fourpak_raw_bank2);
                    }
                    0x7FFF => {
                        self.rom_banks[1] = val;
                    }
                    0xBFFF => {
                        self.fourpak_raw_bank2 = val;
                        self.rom_banks[2] = (self.rom_banks[0] & 0x30).wrapping_add(val);
                    }
                    _ => {}
                }
                None
            }
            MapperKind::Sg1000 => match self.sg_ram_mode {
                Sg1000RamMode::Ram2000 if (0x2000..=0x3FFF).contains(&a) => {
                    let off = a & 0x1FFF;
                    self.sram[off] = val;
                    self.sram_used = true;
                    self.ram_dirty = true;
                    Some(off)
                }
                Sg1000RamMode::Ram8000 if (0x8000..=0x9FFF).contains(&a) => {
                    let off = a & 0x1FFF;
                    self.sram[off] = val;
                    self.sram_used = true;
                    self.ram_dirty = true;
                    Some(off)
                }
                Sg1000RamMode::TerebiOekaki if addr == 0x6000 => {
                    self.terebi_latch = val;
                    None
                }
                _ => None,
            },
        }
    }

    /// Handles mirrored mapper register writes at `$FFFC..=$FFFF` (always also written to WRAM by bus).
    pub fn write_mapper_high(&mut self, addr: u16, val: u8, is_game_gear: bool) {
        match self.mapper {
            MapperKind::Sega | MapperKind::SegaEeprom93c46 => match addr {
                0xFFFC => {
                    self.ram_ctrl = val;
                    if (val & 0x80) != 0
                        && (is_game_gear || self.mapper == MapperKind::SegaEeprom93c46)
                    {
                        self.eeprom_mode = true;
                        self.eeprom.reset_bus();
                    }
                }
                0xFFFD => self.rom_banks[0] = val,
                0xFFFE => self.rom_banks[1] = val,
                0xFFFF => self.rom_banks[2] = val,
                _ => {}
            },
            MapperKind::KoreanJanggun => match addr {
                0xFFFE => {
                    let base = (val & 0x1F) << 1;
                    let rev = (val & 0x40) != 0;
                    self.rom_banks[0] = base;
                    self.rom_banks[1] = base.wrapping_add(1);
                    self.janggun_rev[0] = rev;
                    self.janggun_rev[1] = rev;
                }
                0xFFFF => {
                    let base = (val & 0x1F) << 1;
                    let rev = (val & 0x40) != 0;
                    self.rom_banks[2] = base;
                    self.rom_banks[3] = base.wrapping_add(1);
                    self.janggun_rev[2] = rev;
                    self.janggun_rev[3] = rev;
                }
                _ => {}
            },
            _ => {}
        }
    }

    /// Exports persistent save bytes (128 B for 93C46 EEPROM, 8 KiB for Codemasters/SG-1000 RAM,
    /// or 32 KiB for Sega battery SRAM; empty if no save storage has been used).
    pub fn export_save_bytes(&self) -> Vec<u8> {
        if self.eeprom_mode || self.mapper == MapperKind::SegaEeprom93c46 {
            return self.eeprom.export_bytes();
        }
        if !self.sram_used {
            return Vec::new();
        }
        match self.mapper {
            MapperKind::Codemasters | MapperKind::Sg1000 => self.sram[..CART_RAM_8K_BYTES].to_vec(),
            _ => self.sram.clone(),
        }
    }

    /// Imports persistent save bytes from Slot 1 (`SAVE`).
    pub fn import_save_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if bytes.len() == EEPROM_93C46_BYTES
            && (self.eeprom_mode
                || self.mapper == MapperKind::SegaEeprom93c46
                || self.header.detected_profile.is_game_gear())
        {
            self.eeprom_mode = true;
            self.eeprom.import_bytes(bytes);
            self.ram_dirty = false;
            return;
        }
        let n = bytes.len().min(self.sram.len());
        self.sram[..n].copy_from_slice(&bytes[..n]);
        self.sram_used = true;
        self.ram_dirty = false;
    }

    /// Captures guest-only SaveState snapshot (excluding immutable ROM bytes).
    pub fn save_state(&self) -> CartridgeSaveState {
        CartridgeSaveState {
            mapper: self.mapper,
            sg_ram_mode: self.sg_ram_mode,
            ram_ctrl: self.ram_ctrl,
            rom_banks: self.rom_banks,
            janggun_rev: self.janggun_rev,
            fourpak_raw_bank2: self.fourpak_raw_bank2,
            cm_ram_enabled: self.cm_ram_enabled,
            eeprom_mode: self.eeprom_mode,
            sram_used: self.sram_used,
            ram_dirty: self.ram_dirty,
            sram: self.sram.clone(),
            eeprom: self.eeprom.clone(),
            terebi_latch: self.terebi_latch,
            terebi_x: self.terebi_x,
            terebi_y: self.terebi_y,
            terebi_pressed: self.terebi_pressed,
        }
    }

    /// Restores guest-only SaveState snapshot onto this mounted cartridge.
    pub fn load_state(&mut self, state: CartridgeSaveState) -> Result<(), CoreError> {
        self.mapper = state.mapper;
        self.sg_ram_mode = state.sg_ram_mode;
        self.ram_ctrl = state.ram_ctrl;
        self.rom_banks = state.rom_banks;
        self.janggun_rev = state.janggun_rev;
        self.fourpak_raw_bank2 = state.fourpak_raw_bank2;
        self.cm_ram_enabled = state.cm_ram_enabled;
        self.eeprom_mode = state.eeprom_mode;
        self.sram_used = state.sram_used;
        self.ram_dirty = state.ram_dirty;
        if state.sram.len() == self.sram.len() {
            self.sram.copy_from_slice(&state.sram);
        } else {
            self.sram.fill(0);
            let n = state.sram.len().min(self.sram.len());
            self.sram[..n].copy_from_slice(&state.sram[..n]);
        }
        self.eeprom = state.eeprom;
        self.terebi_latch = state.terebi_latch;
        self.terebi_x = state.terebi_x;
        self.terebi_y = state.terebi_y;
        self.terebi_pressed = state.terebi_pressed;
        Ok(())
    }
}

// ============================================================================
// Clean-Room Header & Mapper Auto-Detection
// ============================================================================

/// Inspects standard `"TMR SEGA"` header, Codemasters checksum header, and Z80 opcode patterns
/// to cleanly auto-detect hardware profile and cartridge mapper without commercial hash tables.
pub fn inspect_cartridge_header(rom: &[u8]) -> SmsCartHeader {
    let mut hdr = SmsCartHeader::default();

    // 1. Check standard "TMR SEGA" header at $7FF0, $3FF0, or $1FF0.
    for &off in &[0x7FF0usize, 0x3FF0, 0x1FF0] {
        if rom.len() >= off + 16 && &rom[off..off + 8] == b"TMR SEGA" {
            hdr.has_tmr_sega = true;
            hdr.header_offset = off;
            hdr.checksum = u16::from_le_bytes([rom[off + 10], rom[off + 11]]);
            let b12 = u32::from(rom[off + 12]);
            let b13 = u32::from(rom[off + 13]);
            let b14 = u32::from(rom[off + 14]);
            hdr.product_code = ((b14 >> 4) << 16) | (b13 << 8) | b12;
            hdr.version = (b14 & 0x0F) as u8;
            let b15 = rom[off + 15];
            hdr.region_code = b15 >> 4;
            hdr.rom_size_code = b15 & 0x0F;
            hdr.detected_profile = match hdr.region_code {
                3 => SmsEffectiveProfile::SmsJapanFm,
                5..=7 => SmsEffectiveProfile::GameGear,
                _ => SmsEffectiveProfile::SmsNtsc,
            };
            hdr.detected_mapper = MapperKind::Sega;
            return hdr;
        }
    }

    // 2. Check Codemasters header at $7FE0..$7FFF (16-bit LE checksum + two's complement inverse).
    if rom.len() >= 0x8000 {
        let banks = usize::from(rom[0x7FE0]);
        if banks >= 2 && banks * 16384 == rom.len() {
            let stored_chk = u16::from_le_bytes([rom[0x7FE6], rom[0x7FE7]]);
            let stored_inv = u16::from_le_bytes([rom[0x7FE8], rom[0x7FE9]]);
            if stored_chk.wrapping_add(stored_inv) == 0 {
                let mut sum = 0u16;
                for chunk in rom[..0x7FE0].chunks_exact(2) {
                    sum = sum.wrapping_add(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
                for chunk in rom[0x8000..].chunks_exact(2) {
                    sum = sum.wrapping_add(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
                if sum == stored_chk {
                    hdr.has_codemasters_header = true;
                    hdr.checksum = stored_chk;
                    hdr.detected_mapper = MapperKind::Codemasters;
                    hdr.detected_profile = if has_gg_port_access(rom, true) {
                        SmsEffectiveProfile::GameGear
                    } else {
                        SmsEffectiveProfile::SmsNtsc
                    };
                    return hdr;
                }
            }
        }
    }

    // 3. No standard header: inspect Z80 store/I/O instructions for mapper and system profile.
    let scan_len = rom.len().min(64 * 1024);
    let scan = &rom[..scan_len];

    let count_ld_abs = |addr: u16| -> usize {
        let [lo, hi] = addr.to_le_bytes();
        scan.windows(3)
            .filter(|w| w[0] == 0x32 && w[1] == lo && w[2] == hi)
            .count()
    };

    let sega_hits =
        count_ld_abs(0xFFFC) + count_ld_abs(0xFFFD) + count_ld_abs(0xFFFE) + count_ld_abs(0xFFFF);
    let fourpak_hits = count_ld_abs(0x3FFE) + count_ld_abs(0x7FFF) + count_ld_abs(0xBFFF);
    let k_a000_hits = count_ld_abs(0xA000);
    let k_msx_hits =
        count_ld_abs(0x0000) + count_ld_abs(0x0001) + count_ld_abs(0x0002) + count_ld_abs(0x0003);
    let janggun_hits =
        count_ld_abs(0x4000) + count_ld_abs(0x6000) + count_ld_abs(0x8000) + count_ld_abs(0xA000);
    let cm_hits = count_ld_abs(0x0000) + count_ld_abs(0x4000) + count_ld_abs(0x8000);

    if rom.len() > 48 * 1024 {
        if fourpak_hits >= 2 && sega_hits == 0 {
            hdr.detected_mapper = MapperKind::FourPak;
        } else if k_msx_hits >= 2 && sega_hits == 0 {
            // Nemesis stores its boot code (typically DI/JP) in the last 8 KiB bank.
            let last_bank = rom.len().saturating_sub(8 * 1024);
            if rom.len() == 128 * 1024
                && matches!(rom[last_bank], 0xF3 | 0xC3 | 0x31)
                && !matches!(rom[0], 0xF3 | 0xC3)
            {
                hdr.detected_mapper = MapperKind::Nemesis;
            } else {
                hdr.detected_mapper = MapperKind::KoreanMsx;
            }
        } else if count_ld_abs(0x4000) > 0
            && count_ld_abs(0x6000) > 0
            && count_ld_abs(0x8000) > 0
            && count_ld_abs(0xA000) > 0
            && sega_hits == 0
        {
            hdr.detected_mapper = MapperKind::KoreanJanggun;
        } else if k_a000_hits >= 1 && sega_hits == 0 && janggun_hits == k_a000_hits {
            hdr.detected_mapper = MapperKind::KoreanA000;
        } else if cm_hits >= 3 && sega_hits == 0 {
            hdr.detected_mapper = MapperKind::Codemasters;
        } else {
            hdr.detected_mapper = MapperKind::Sega;
        }

        hdr.detected_profile = if has_gg_port_access(rom, true) {
            SmsEffectiveProfile::GameGear
        } else {
            SmsEffectiveProfile::SmsNtsc
        };
        return hdr;
    }

    // 4. <= 48 KiB headerless ROM: distinguish GG vs SMS Mode 4 vs SG-1000 TMS9918A.
    // Note: SG-1000 mirrors 1 KiB WRAM up to $FFFF so SG-1000 ROMs may store normal RAM variables
    // at $FFFC..$FFFF; never classify <= 48 KiB headerless ROMs as SMS from $FFFC..$FFFF alone.
    let mode4_or_cram = has_mode4_or_cram_writes(rom);
    if has_gg_port_access(rom, mode4_or_cram) {
        hdr.detected_profile = SmsEffectiveProfile::GameGear;
        hdr.detected_mapper = MapperKind::Sega;
    } else if mode4_or_cram {
        hdr.detected_profile = SmsEffectiveProfile::SmsNtsc;
        hdr.detected_mapper = MapperKind::Sega;
    } else {
        hdr.detected_profile = SmsEffectiveProfile::Sg1000;
        hdr.detected_mapper = MapperKind::Sg1000;
        hdr.sg_ram_mode = Sg1000RamMode::None;
    }
    hdr
}

/// Checks for genuine Game Gear exclusive Z80 I/O sequences (`LD A,imm / XOR A; OUT ($06),A`
/// stereo pan or `IN A,($00)` followed by a Start/region bit test in a Mode 4 ROM) without
/// false-positiving on arbitrary 2-byte patterns inside SG-1000 tile/map data.
fn has_gg_port_access(rom: &[u8], has_mode4: bool) -> bool {
    let scan = &rom[..rom.len().min(32 * 1024)];
    // `LD A, imm; OUT ($06), A` or `XOR A; OUT ($06), A` (GG stereo pan register $06).
    let out_06_imm = scan
        .windows(4)
        .any(|w| w[0] == 0x3E && w[2] == 0xD3 && w[3] == 0x06);
    let out_06_xor = scan
        .windows(3)
        .any(|w| w[0] == 0xAF && w[1] == 0xD3 && w[2] == 0x06);
    if out_06_imm || out_06_xor {
        return true;
    }
    if !has_mode4 {
        return false;
    }
    // `IN A, ($00)` immediately followed by bit-test/mask/rotate/compare/complement.
    scan.windows(3).any(|w| {
        w[0] == 0xDB
            && w[1] == 0x00
            && matches!(w[2], 0x07 | 0x17 | 0x2F | 0xCB | 0xE6 | 0xF6 | 0xFE)
    })
}

/// Checks for genuine SMS Mode 4 / CRAM / `$3E`/`$3F` Z80 code sequences without matching
/// TMS9918A SG-1000 register writes (such as `LD A, $E0; OUT ($BF), A; LD A, $81; OUT ($BF), A`).
fn has_mode4_or_cram_writes(rom: &[u8]) -> bool {
    let scan = &rom[..rom.len().min(32 * 1024)];

    // 1. `XOR A; OUT ($BF), A; LD A, $C0..$FF; OUT ($BF), A` (CRAM address 0 write).
    if scan.windows(7).any(|w| {
        w[0] == 0xAF
            && w[1] == 0xD3
            && w[2] == 0xBF
            && w[3] == 0x3E
            && (w[4] & 0xC0) == 0xC0
            && w[5] == 0xD3
            && w[6] == 0xBF
    }) {
        return true;
    }

    // 2. `LD A, lo (< $40); OUT ($BF), A; LD A, $C0..$FF; OUT ($BF), A` (CRAM write)
    //    or `LD A, val (M4 bit 2 set); OUT ($BF), A; LD A, $80; OUT ($BF), A` (R0 Mode 4 write).
    if scan.windows(8).any(|w| {
        w[0] == 0x3E
            && w[2] == 0xD3
            && w[3] == 0xBF
            && w[4] == 0x3E
            && w[6] == 0xD3
            && w[7] == 0xBF
            && ((w[1] < 0x40 && (w[5] & 0xC0) == 0xC0) || ((w[1] & 0x04) != 0 && w[5] == 0x80))
    }) {
        return true;
    }

    // 3. `OR $C0; OUT ($BF), A` (SMS CRAM write helper) or `LD A, imm; OUT ($3E/$3F), A`.
    if scan.windows(4).any(|w| {
        (w[0] == 0xF6 && w[1] == 0xC0 && w[2] == 0xD3 && w[3] == 0xBF)
            || (w[0] == 0x3E && w[2] == 0xD3 && matches!(w[3], 0x3E | 0x3F))
    }) {
        return true;
    }

    // 4. SMS 11-register VDP init loop (`LD B, 11; LD C, $80` or `LD B, $80; LD C, 11`;
    //    TMS9918A only has 8 registers R0..R7).
    scan.windows(4)
        .any(|w| w == [0x06, 0x0B, 0x0E, 0x80] || w == [0x06, 0x80, 0x0E, 0x0B])
}

/// Computes the standard Sega Master System / Game Gear ROM header checksum over `rom_bytes`
/// excluding the 16-byte header region at `header_offset`.
pub fn compute_sega_checksum(rom: &[u8], header_offset: usize) -> u16 {
    let mut sum = 0u16;
    for (i, &b) in rom.iter().enumerate() {
        if i >= header_offset && i < header_offset + 16 {
            continue;
        }
        sum = sum.wrapping_add(u16::from(b));
    }
    sum
}
