// SPDX-License-Identifier: MIT
//! Sega Mega Drive / Genesis Cartridge subsystem:
//! - Raw `.md`/`.gen`/`.bin` and interleaved `.smd` (512B header + 16 KiB deinterleave) loading
//! - Cartridge header parsing (`0x100..=0x1FF`) and auto-region detection (old `J`/`U`/`E` + hex mask)
//! - Standard ROM up to 4 MiB + **SSF2** bank switching (`$A130F3..=$A130FF`, up to 32 MiB)
//! - Battery-backed SRAM / FRAM (`0x200000..=0x3FFFFF` + `$A130F1` latch, odd/even/16-bit modes)
//! - Complete clean-room I2C Serial **EEPROM** (`24C01`, `24C02`, `24C04`, `24C08`, `24C16`, `24C65`)
//!   supporting Sega, Acclaim (Mode A/B), EA, and Codemasters pin layouts
//! - Clean-room **SVP** (Samsung SSP1601 DSP) auto-detection and integration
//! - Zero-overhead Copy-on-Write ROM cheat overlay (`CheatKind::RomCompareReplace`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CheatEntry, CheatKind, CoreError};
use wasmulator_runtime::sha256;

use crate::profile::MdEffectiveRegion;
use crate::svp::{SvpCore, SvpSaveState};

/// Size of an `.smd` copier header in bytes.
const SMD_HEADER_BYTES: usize = 512;
/// Size of each interleaved `.smd` block in bytes (`16 KiB`).
const SMD_BLOCK_BYTES: usize = 16_384;
/// Size of one SSF2 ROM bank (`512 KiB`).
pub const SSF2_BANK_BYTES: usize = 512 * 1024;

/// SRAM bus access width/byte-lane mode decoded from header byte `0x1B2`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SramAccessMode {
    /// Odd byte lanes only (`addr & 1 == 1`; most common Mega Drive battery SRAM).
    #[default]
    OddBytes = 0,
    /// Even byte lanes only (`addr & 1 == 0`).
    EvenBytes = 1,
    /// Full 16-bit big-endian word SRAM (both even and odd lanes).
    Word16 = 2,
}

/// Supported Mega Drive serial I2C EEPROM chip capacities.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EepromKind {
    /// 128 bytes (`24C01`, 7-bit word address in control byte).
    X24C01 = 0,
    /// 256 bytes (`24C02`, device byte + 8-bit word address).
    X24C02 = 1,
    /// 512 bytes (`24C04`, 1 bank bit in device byte + 8-bit word address).
    X24C04 = 2,
    /// 1024 bytes (`24C08`, 2 bank bits in device byte + 8-bit word address).
    X24C08 = 3,
    /// 2048 bytes (`24C16`, 3 bank bits in device byte + 8-bit word address).
    X24C16 = 4,
    /// 8192 bytes (`24C65`, device byte + 13-bit 2-byte word address).
    X24C65 = 5,
}

impl EepromKind {
    /// Capacity of this EEPROM in bytes.
    #[inline]
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::X24C01 => 128,
            Self::X24C02 => 256,
            Self::X24C04 => 512,
            Self::X24C08 => 1024,
            Self::X24C16 => 2048,
            Self::X24C65 => 8192,
        }
    }

    /// True if this chip uses the compact 7-bit `24C01` single-header-byte protocol.
    #[inline]
    const fn is_7bit_mode(self) -> bool {
        matches!(self, Self::X24C01)
    }

    /// True if this chip uses a 16-bit (2-byte) word address (`24C65`).
    #[inline]
    const fn is_16bit_addr(self) -> bool {
        matches!(self, Self::X24C65)
    }
}

/// Hardware pin wiring profile mapping 68000 addresses & bits to I2C `SDA` and `SCL` lines.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EepromWiring {
    /// Sega standard (`$200001` write bit 0 = SDA, bit 1 = SCL; read `$200001` bit 0 = SDA).
    Sega = 0,
    /// Acclaim 16-bit Mode A (`$200001` bit 0 = SDA, `$200000` bit 0 = SCL; read `$200001` bit 0 = SDA).
    AcclaimA = 1,
    /// Acclaim 8-bit Mode B (`$200001` bit 0 = SDA, bit 1 = SCL; read `$200001` bit 0 = SDA).
    AcclaimB = 2,
    /// EA (`$200001` bit 7 = SDA, bit 6 = SCL; read `$200001` bit 7 = SDA).
    Ea = 3,
    /// Codemasters (`$300000` write bit 0 = SDA, bit 1 = SCL; read `$380001` bit 7 = SDA).
    Codemasters = 4,
}

/// Explicit configuration for attaching a serial I2C EEPROM.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EepromConfig {
    pub kind: EepromKind,
    pub wiring: EepromWiring,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum I2cState {
    #[default]
    Standby = 0,
    /// Receiving the first byte after START (device control byte, or 7-bit addr + R/W on 24C01).
    DeviceByte = 1,
    /// Receiving high byte of 16-bit word address (`24C65`).
    WordAddrHi = 2,
    /// Receiving low byte of word address (`24C02`..`24C65`).
    WordAddrLo = 3,
    /// Writing sequential data bytes from master to EEPROM.
    WriteData = 4,
    /// Reading sequential data bytes from EEPROM to master.
    ReadData = 5,
    /// Waiting for STOP condition.
    WaitStop = 6,
}

/// Clean-room I2C Serial EEPROM state machine (`24C01`..`24C65`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SerialEeprom {
    pub config: EepromConfig,
    pub data: Vec<u8>,
    pub dirty: bool,
    state: I2cState,
    scl: bool,
    sda_in: bool,
    sda_out: bool,
    shift_reg: u8,
    bit_count: u8,
    word_addr: u16,
    rw_read: bool,
}

impl SerialEeprom {
    pub fn new(config: EepromConfig) -> Self {
        Self {
            config,
            data: vec![0xFFu8; config.kind.size_bytes()],
            dirty: false,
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

    pub fn load_bytes(&mut self, bytes: &[u8]) {
        self.data.fill(0xFF);
        let n = bytes.len().min(self.data.len());
        self.data[..n].copy_from_slice(&bytes[..n]);
        self.dirty = false;
    }

    /// Drives the I2C `(scl, sda)` pins and advances the protocol state machine on edges.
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
                        // 9th clock (ACK cycle sampled): finish byte handling
                        self.bit_count = 9;
                    }
                }
                I2cState::ReadData => {
                    if self.bit_count < 8 {
                        self.bit_count += 1;
                    } else {
                        // 9th clock: master drives ACK (0 = continue reading) or NACK (1 = stop)
                        self.bit_count = 9;
                        if new_sda {
                            self.state = I2cState::WaitStop;
                        }
                    }
                }
            }
        }

        // Falling edge of SCL: update SDA output (ACK or next read bit) and commit completed bytes.
        if prev_scl && !new_scl {
            match self.state {
                I2cState::Standby | I2cState::WaitStop => {
                    self.sda_out = true;
                }
                I2cState::DeviceByte => {
                    if self.bit_count == 8 {
                        self.commit_device_byte();
                        self.sda_out = false; // Drive ACK low for 9th clock
                    } else if self.bit_count >= 9 {
                        self.bit_count = 0;
                        self.shift_reg = 0;
                        if self.config.kind.is_7bit_mode() {
                            if self.rw_read {
                                self.state = I2cState::ReadData;
                                self.load_read_byte();
                            } else {
                                self.state = I2cState::WriteData;
                                self.sda_out = true;
                            }
                        } else if self.rw_read {
                            self.state = I2cState::ReadData;
                            self.load_read_byte();
                        } else if self.config.kind.is_16bit_addr() {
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
                        self.word_addr = (u16::from(self.shift_reg) << 8) | (self.word_addr & 0xFF);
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
                        let idx = (usize::from(self.word_addr)) & mask;
                        if self.data[idx] != self.shift_reg {
                            self.data[idx] = self.shift_reg;
                            self.dirty = true;
                        }
                        self.word_addr = self.word_addr.wrapping_add(1);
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
                        // Release SDA so master can drive ACK/NACK on 9th clock
                        self.sda_out = true;
                    } else {
                        // Master ACKed: advance address and load next byte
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

    fn commit_device_byte(&mut self) {
        let byte = self.shift_reg;
        self.rw_read = (byte & 0x01) != 0;
        if self.config.kind.is_7bit_mode() {
            self.word_addr = u16::from(byte >> 1);
        } else {
            // Upper address bank bits inside device select byte for 24C04/24C08/24C16
            let bank_mask = match self.config.kind {
                EepromKind::X24C04 => 0x01u16,
                EepromKind::X24C08 => 0x03u16,
                EepromKind::X24C16 => 0x07u16,
                _ => 0x00u16,
            };
            if bank_mask != 0 {
                let bank = (u16::from(byte >> 1)) & bank_mask;
                self.word_addr = (bank << 8) | (self.word_addr & 0x00FF);
            }
        }
    }

    fn load_read_byte(&mut self) {
        let mask = self.data.len() - 1;
        let idx = usize::from(self.word_addr) & mask;
        self.shift_reg = self.data[idx];
        self.sda_out = (self.shift_reg & 0x80) != 0;
    }

    /// Reads current live `SDA` output bit (`true` = high, `false` = low).
    #[inline]
    pub const fn read_sda(&self) -> bool {
        self.sda_out
    }

    /// Handles a 68000 bus write to EEPROM control addresses according to `self.config.wiring`.
    pub fn write_bus(&mut self, addr: u32, val: u8) -> bool {
        match self.config.wiring {
            EepromWiring::Sega | EepromWiring::AcclaimB => {
                if addr == 0x20_0001 {
                    let sda = (val & 0x01) != 0;
                    let scl = (val & 0x02) != 0;
                    self.drive_pins(scl, sda);
                    return true;
                }
            }
            EepromWiring::AcclaimA => {
                if addr == 0x20_0000 {
                    let scl = (val & 0x01) != 0;
                    self.drive_pins(scl, self.sda_in);
                    return true;
                } else if addr == 0x20_0001 {
                    let sda = (val & 0x01) != 0;
                    self.drive_pins(self.scl, sda);
                    return true;
                }
            }
            EepromWiring::Ea => {
                if addr == 0x20_0001 {
                    let sda = (val & 0x80) != 0;
                    let scl = (val & 0x40) != 0;
                    self.drive_pins(scl, sda);
                    return true;
                }
            }
            EepromWiring::Codemasters => {
                if addr == 0x30_0000 {
                    let sda = (val & 0x01) != 0;
                    let scl = (val & 0x02) != 0;
                    self.drive_pins(scl, sda);
                    return true;
                }
            }
        }
        false
    }

    /// Handles a 68000 bus read from EEPROM data addresses according to `self.config.wiring`.
    pub fn read_bus(&self, addr: u32) -> Option<u8> {
        match self.config.wiring {
            EepromWiring::Sega | EepromWiring::AcclaimA | EepromWiring::AcclaimB => {
                if addr == 0x20_0001 {
                    return Some(u8::from(self.read_sda()));
                }
            }
            EepromWiring::Ea => {
                if addr == 0x20_0001 {
                    return Some(if self.read_sda() { 0x80 } else { 0x00 });
                }
            }
            EepromWiring::Codemasters => {
                if addr == 0x38_0001 {
                    return Some(if self.read_sda() { 0x80 } else { 0x00 });
                }
            }
        }
        None
    }
}

/// Parsed Mega Drive cartridge header metadata (`0x100..=0x1FF`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MdCartHeader {
    pub console: String,
    pub product_code: String,
    pub detected_region: MdEffectiveRegion,
    pub has_sram: bool,
    pub sram_battery: bool,
    pub sram_mode: SramAccessMode,
    pub sram_start: u32,
    pub sram_end: u32,
    pub has_eeprom: bool,
    pub ssf2_mapper: bool,
    pub has_svp: bool,
}

/// Guest-only SaveState snapshot of mutable cartridge state (ZERO ROM bytes!).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeSaveState {
    pub ssf2_banks: [u8; 8],
    pub sram_enabled: bool,
    pub sram_write_protect: bool,
    pub sram: Vec<u8>,
    pub eeprom: Option<SerialEeprom>,
    pub svp: Option<SvpSaveState>,
}

/// Active Copy-on-Write ROM cheat entry (sorted by address for fast lookup).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct RomCheatPatch {
    addr: u32,
    value: u8,
    compare: Option<u8>,
}

/// Loaded Sega Mega Drive / Genesis Cartridge with SSF2, SRAM, EEPROM, SVP, and CoW cheats.
pub struct MdCartridge {
    /// Deinterleaved raw big-endian ROM bytes.
    pub rom: Vec<u8>,
    /// SHA-256 fingerprint of normalized ROM bytes.
    pub fingerprint: [u8; 32],
    /// Parsed header metadata.
    pub header: MdCartHeader,
    /// SSF2 512 KiB ROM bank selectors (`slots 0..=7`).
    pub ssf2_banks: [u8; 8],
    /// Whether SSF2 bank switching is active.
    pub ssf2_enabled: bool,
    /// `$A130F1` bit 0: SRAM mapped over `0x200000..=0x3FFFFF`.
    pub sram_enabled: bool,
    /// `$A130F1` bit 1: SRAM write-protected.
    pub sram_write_protect: bool,
    /// SRAM byte storage (empty when cartridge has no SRAM).
    pub sram: Vec<u8>,
    /// SRAM address mapping mode (`OddBytes`, `EvenBytes`, or `Word16`).
    pub sram_mode: SramAccessMode,
    /// Inclusive SRAM start address (`0x200000`).
    pub sram_start: u32,
    /// Inclusive SRAM end address.
    pub sram_end: u32,
    /// Dirty flag for battery SRAM writes.
    pub sram_dirty: bool,
    /// Optional attached serial I2C EEPROM.
    pub eeprom: Option<SerialEeprom>,
    /// Optional clean-room SVP (Samsung SSP1601) DSP coprocessor.
    pub svp: Option<SvpCore>,
    /// Optional host-mounted writable save storage (Slot 1).
    pub save_storage: Option<Box<dyn BlockStorage>>,
    /// Active Copy-on-Write ROM cheat patches (fast-checked via `!rom_cheats.is_empty()`).
    rom_cheats: Vec<RomCheatPatch>,
}

impl MdCartridge {
    /// Constructs a cartridge from raw `.md`/`.gen`/`.bin` or `.smd` bytes.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, CoreError> {
        if raw.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "Mega Drive cartridge ROM image is empty",
            )));
        }
        let mut rom = deinterleave_smd_if_needed(raw);
        if (rom.len() & 1) != 0 {
            rom.push(0xFF);
        }
        let fingerprint = sha256(&rom);
        let header = parse_cart_header(&rom);

        let sram_size = if header.has_sram && !header.has_eeprom {
            compute_sram_byte_len(header.sram_start, header.sram_end, header.sram_mode)
        } else {
            0
        };
        let sram = vec![0xFFu8; sram_size];
        // Cartridges <= 2 MiB with SRAM expose SRAM immediately without needing `$A130F1` write.
        let sram_enabled = header.has_sram && !header.has_eeprom && rom.len() <= 0x20_0000;

        let eeprom = if header.has_eeprom {
            Some(SerialEeprom::new(EepromConfig {
                kind: EepromKind::X24C01,
                wiring: EepromWiring::Sega,
            }))
        } else {
            None
        };

        let svp = if header.has_svp {
            Some(SvpCore::new())
        } else {
            None
        };

        Ok(Self {
            rom,
            fingerprint,
            ssf2_enabled: header.ssf2_mapper,
            sram_mode: header.sram_mode,
            sram_start: header.sram_start,
            sram_end: header.sram_end,
            header,
            ssf2_banks: [0, 1, 2, 3, 4, 5, 6, 7],
            sram_enabled,
            sram_write_protect: false,
            sram,
            sram_dirty: false,
            eeprom,
            svp,
            save_storage: None,
            rom_cheats: Vec::new(),
        })
    }

    /// Resets volatile mapper/SVP state while preserving ROM and battery SRAM/EEPROM contents.
    pub fn reset(&mut self) {
        self.ssf2_banks = [0, 1, 2, 3, 4, 5, 6, 7];
        self.sram_enabled =
            self.header.has_sram && self.eeprom.is_none() && self.rom.len() <= 0x20_0000;
        self.sram_write_protect = false;
        if let Some(svp) = self.svp.as_mut() {
            svp.reset();
        }
    }

    /// Explicitly attaches/reconfigures a serial I2C EEPROM on this cartridge.
    pub fn attach_eeprom(&mut self, config: EepromConfig) {
        self.eeprom = Some(SerialEeprom::new(config));
        self.sram.clear();
        self.sram_enabled = false;
    }

    /// Explicitly enables the clean-room SVP (SSP1601) coprocessor on this cartridge.
    pub fn enable_svp(&mut self) {
        if self.svp.is_none() {
            self.svp = Some(SvpCore::new());
        }
    }

    /// Updates the CoW ROM cheat overlay table without mutating original ROM bytes.
    pub fn sync_rom_cheats(&mut self, entries: &[CheatEntry]) {
        self.rom_cheats.clear();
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
                self.rom_cheats.push(RomCheatPatch {
                    addr: addr & 0x00FF_FFFF,
                    value,
                    compare,
                });
            }
        }
        self.rom_cheats.sort_by_key(|p| p.addr);
    }

    /// Writes `$A130F1` SRAM control latch (`bit 0 = enable`, `bit 1 = write-protect`).
    #[inline]
    pub fn write_sram_control(&mut self, val: u8) {
        self.sram_enabled = (val & 0x01) != 0;
        self.sram_write_protect = (val & 0x02) != 0;
    }

    /// Writes SSF2 512 KiB bank register `slot` (`1..=7`, corresponding to `$A130F3..=$A130FF`).
    #[inline]
    pub fn write_ssf2_bank(&mut self, slot: usize, bank: u8) {
        if (1..8).contains(&slot) {
            self.ssf2_enabled = true;
            self.ssf2_banks[slot] = bank & 0x3F;
        }
    }

    /// Length of normalized cartridge ROM in bytes.
    #[inline]
    pub fn rom_len(&self) -> usize {
        self.rom.len()
    }

    /// Returns `true` if battery SRAM is currently mapped and covers 68000 bus address `addr`.
    #[inline]
    pub fn sram_active_at(&self, addr: u32) -> bool {
        self.sram_enabled
            && !self.sram.is_empty()
            && addr >= self.sram_start
            && addr <= self.sram_end
    }

    /// Reads 1 byte directly from linear cartridge ROM at `offset` (wrapping cleanly over
    /// `self.rom.len()` and applying any active CoW ROM cheat overlay), bypassing SRAM/EEPROM/SVP.
    ///
    /// Designed for Sega 32X SH-2 ROM space (`0x02000000..=0x023FFFFF`) and 68000 1 MiB bank
    /// window (`0x880000..=0x9FFFFF`).
    #[inline]
    pub fn read_rom8(&self, offset: u32) -> u8 {
        if self.rom.is_empty() {
            return 0xFF;
        }
        let off = (offset as usize) % self.rom.len();
        let orig = self.rom[off];
        self.apply_rom_cheat_byte(offset & 0x00FF_FFFF, orig)
    }

    /// Reads a big-endian 16-bit word directly from linear cartridge ROM at `offset` with CoW
    /// ROM cheat overlay applied.
    #[inline]
    pub fn read_rom16(&self, offset: u32) -> u16 {
        if self.rom.is_empty() {
            return 0xFFFF;
        }
        let a = offset & !1;
        if self.rom_cheats.is_empty() {
            let off = (a as usize) % self.rom.len();
            if off + 1 < self.rom.len() {
                return u16::from_be_bytes([self.rom[off], self.rom[off + 1]]);
            }
        }
        u16::from_be_bytes([self.read_rom8(a), self.read_rom8(a.wrapping_add(1))])
    }

    /// Reads a big-endian 32-bit longword directly from linear cartridge ROM at `offset` with CoW
    /// ROM cheat overlay applied (for 32-bit SH-2 fetches/reads).
    #[inline]
    pub fn read_rom32(&self, offset: u32) -> u32 {
        let a = offset & !3;
        let hi = u32::from(self.read_rom16(a));
        let lo = u32::from(self.read_rom16(a.wrapping_add(2)));
        (hi << 16) | lo
    }

    /// Translates a 24-bit 68000 cartridge address (`0x000000..=0x3FFFFF`) into a ROM byte offset.
    #[inline]
    fn resolve_rom_offset(&self, addr: u32) -> usize {
        if self.rom.is_empty() {
            return 0;
        }
        let raw_off = if self.ssf2_enabled {
            let slot = ((addr >> 19) & 0x07) as usize;
            let bank = usize::from(self.ssf2_banks[slot]);
            (bank << 19) | ((addr as usize) & (SSF2_BANK_BYTES - 1))
        } else {
            (addr as usize) & 0x003F_FFFF
        };
        if raw_off < self.rom.len() {
            raw_off
        } else {
            raw_off % self.rom.len()
        }
    }

    #[inline]
    fn apply_rom_cheat_byte(&self, bus_addr: u32, orig: u8) -> u8 {
        if self.rom_cheats.is_empty() {
            return orig;
        }
        let mut out = orig;
        if let Ok(mut idx) = self.rom_cheats.binary_search_by_key(&bus_addr, |p| p.addr) {
            // Walk back to first duplicate entry if multiple cheats target the same byte.
            while idx > 0 && self.rom_cheats[idx - 1].addr == bus_addr {
                idx -= 1;
            }
            while idx < self.rom_cheats.len() && self.rom_cheats[idx].addr == bus_addr {
                let p = self.rom_cheats[idx];
                if p.compare.is_none_or(|c| c == orig) {
                    out = p.value;
                }
                idx += 1;
            }
        }
        out
    }

    #[inline]
    fn sram_index(&self, addr: u32) -> Option<usize> {
        if !self.sram_enabled || self.sram.is_empty() {
            return None;
        }
        if addr < self.sram_start || addr > self.sram_end {
            return None;
        }
        let rel = (addr - self.sram_start) as usize;
        let idx = match self.sram_mode {
            SramAccessMode::OddBytes => {
                if (addr & 1) == 0 {
                    return None;
                }
                rel >> 1
            }
            SramAccessMode::EvenBytes => {
                if (addr & 1) != 0 {
                    return None;
                }
                rel >> 1
            }
            SramAccessMode::Word16 => rel,
        };
        Some(idx % self.sram.len())
    }

    /// Reads 1 byte from cartridge space (`0x000000..=0x3FFFFF`).
    #[inline]
    pub fn read8(&self, addr: u32) -> u8 {
        // 1. SVP DRAM / Cell translation windows (`0x300000..=0x3AFFFF`)
        if let Some(svp) = self.svp.as_ref() {
            match addr {
                0x30_0000..=0x31_FFFF => return svp.read_dram8(addr - 0x30_0000),
                0x39_0000..=0x39_FFFF => {
                    let w = svp.read_cell1_16((addr - 0x39_0000) & !1);
                    return if (addr & 1) == 0 {
                        (w >> 8) as u8
                    } else {
                        w as u8
                    };
                }
                0x3A_0000..=0x3A_FFFF => {
                    let w = svp.read_cell2_16((addr - 0x3A_0000) & !1);
                    return if (addr & 1) == 0 {
                        (w >> 8) as u8
                    } else {
                        w as u8
                    };
                }
                _ => {}
            }
        }

        // 2. Serial I2C EEPROM read
        if let Some(eeprom) = self.eeprom.as_ref() {
            if let Some(b) = eeprom.read_bus(addr) {
                return b;
            }
        }

        // 3. Battery SRAM read
        if self.sram_enabled && addr >= self.sram_start && addr <= self.sram_end {
            if let Some(idx) = self.sram_index(addr) {
                return self.sram[idx];
            }
            return 0xFF;
        }

        // 4. ROM (+ optional CoW cheat overlay)
        let off = self.resolve_rom_offset(addr);
        let orig = self.rom.get(off).copied().unwrap_or(0xFF);
        self.apply_rom_cheat_byte(addr, orig)
    }

    /// Reads a big-endian 16-bit word from an even cartridge address (`0x000000..=0x3FFFFF`).
    #[inline]
    pub fn read16(&self, addr: u32) -> u16 {
        // Fast path: standard ROM without SVP/EEPROM/SRAM/cheats in the active window
        if self.svp.is_none()
            && self.eeprom.is_none()
            && (!self.sram_enabled || addr < self.sram_start || addr > self.sram_end)
            && self.rom_cheats.is_empty()
        {
            let off = self.resolve_rom_offset(addr);
            if off + 1 < self.rom.len() {
                return u16::from_be_bytes([self.rom[off], self.rom[off + 1]]);
            }
        }

        if let Some(svp) = self.svp.as_ref() {
            match addr {
                0x30_0000..=0x31_FFFF => return svp.read_dram16(addr - 0x30_0000),
                0x39_0000..=0x39_FFFF => return svp.read_cell1_16(addr - 0x39_0000),
                0x3A_0000..=0x3A_FFFF => return svp.read_cell2_16(addr - 0x3A_0000),
                _ => {}
            }
        }

        let hi = self.read8(addr);
        let lo = self.read8(addr.wrapping_add(1));
        u16::from_be_bytes([hi, lo])
    }

    /// Writes 1 byte to cartridge space (`0x000000..=0x3FFFFF`).
    #[inline]
    pub fn write8(&mut self, addr: u32, val: u8) {
        if let Some(svp) = self.svp.as_mut() {
            if (0x30_0000..=0x31_FFFF).contains(&addr) {
                svp.write_dram8(addr - 0x30_0000, val);
                return;
            }
        }

        if let Some(eeprom) = self.eeprom.as_mut() {
            if eeprom.write_bus(addr, val) {
                return;
            }
        }

        if !self.sram_write_protect {
            if let Some(idx) = self.sram_index(addr) {
                if self.sram[idx] != val {
                    self.sram[idx] = val;
                    self.sram_dirty = true;
                }
            }
        }
    }

    /// Writes a big-endian 16-bit word to an even cartridge address (`0x000000..=0x3FFFFF`).
    #[inline]
    pub fn write16(&mut self, addr: u32, val: u16) {
        if let Some(svp) = self.svp.as_mut() {
            if (0x30_0000..=0x31_FFFF).contains(&addr) {
                svp.write_dram16(addr - 0x30_0000, val);
                return;
            }
        }
        let [hi, lo] = val.to_be_bytes();
        self.write8(addr, hi);
        self.write8(addr.wrapping_add(1), lo);
    }

    /// Returns `true` if battery-backed SRAM or EEPROM has unpersisted writes.
    #[inline]
    pub fn is_save_dirty(&self) -> bool {
        self.sram_dirty || self.eeprom.as_ref().is_some_and(|e| e.dirty)
    }

    /// Mounts a persistent save medium (Slot 1) and loads any existing bytes into SRAM/EEPROM.
    pub fn mount_save_storage(
        &mut self,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        let bytes = storage.read_all()?;
        if !bytes.is_empty() {
            if let Some(eeprom) = self.eeprom.as_mut() {
                eeprom.load_bytes(&bytes);
            } else {
                if self.sram.is_empty() {
                    self.sram = vec![0xFFu8; bytes.len().clamp(256, 65536)];
                    self.sram_start = 0x20_0000;
                    self.sram_end = 0x20_0000 + (self.sram.len() as u32 * 2).saturating_sub(1);
                }
                let n = bytes.len().min(self.sram.len());
                self.sram[..n].copy_from_slice(&bytes[..n]);
                self.sram_dirty = false;
            }
        }
        self.save_storage = Some(storage);
        Ok(())
    }

    /// Exports current battery save bytes (`EEPROM` or `SRAM`).
    pub fn export_save_bytes(&self) -> Vec<u8> {
        if let Some(eeprom) = self.eeprom.as_ref() {
            eeprom.data.clone()
        } else {
            self.sram.clone()
        }
    }

    /// Flushes dirty SRAM/EEPROM bytes back into mounted Slot 1 `BlockStorage`.
    pub fn flush_save_storage(&mut self) -> Result<(), CoreError> {
        if !self.is_save_dirty() {
            return Ok(());
        }
        let payload = self.export_save_bytes();
        if let Some(storage) = self.save_storage.as_mut() {
            if !payload.is_empty() && storage.is_writable() {
                let _ = storage.write_at(0, &payload)?;
                storage.flush()?;
            }
        }
        self.sram_dirty = false;
        if let Some(eeprom) = self.eeprom.as_mut() {
            eeprom.dirty = false;
        }
        Ok(())
    }

    pub fn save_state(&self) -> CartridgeSaveState {
        CartridgeSaveState {
            ssf2_banks: self.ssf2_banks,
            sram_enabled: self.sram_enabled,
            sram_write_protect: self.sram_write_protect,
            sram: self.sram.clone(),
            eeprom: self.eeprom.clone(),
            svp: self.svp.as_ref().map(SvpCore::save_state),
        }
    }

    pub fn load_state(&mut self, st: &CartridgeSaveState) {
        self.ssf2_banks = st.ssf2_banks;
        self.sram_enabled = st.sram_enabled;
        self.sram_write_protect = st.sram_write_protect;
        if !st.sram.is_empty() {
            if self.sram.len() == st.sram.len() {
                self.sram.copy_from_slice(&st.sram);
            } else {
                self.sram = st.sram.clone();
            }
        }
        if let Some(ep) = st.eeprom.as_ref() {
            self.eeprom = Some(ep.clone());
        }
        if let (Some(svp), Some(svp_st)) = (self.svp.as_mut(), st.svp.as_ref()) {
            svp.load_state(svp_st);
        }
    }
}

/// Detects whether `raw` is a 512B-headered interleaved `.smd` dump and deinterleaves each
/// 16 KiB block (`[odd 8 KiB | even 8 KiB]` -> big-endian linear ROM).
pub fn deinterleave_smd_if_needed(raw: &[u8]) -> Vec<u8> {
    if !is_smd_format(raw) {
        return raw.to_vec();
    }
    let payload = &raw[SMD_HEADER_BYTES..];
    let blocks = payload.len() / SMD_BLOCK_BYTES;
    let mut out = vec![0u8; blocks * SMD_BLOCK_BYTES];

    for b in 0..blocks {
        let src = &payload[b * SMD_BLOCK_BYTES..(b + 1) * SMD_BLOCK_BYTES];
        let dst = &mut out[b * SMD_BLOCK_BYTES..(b + 1) * SMD_BLOCK_BYTES];
        let odd = &src[0..8192];
        let even = &src[8192..16384];
        for i in 0..8192 {
            dst[i * 2] = even[i];
            dst[i * 2 + 1] = odd[i];
        }
    }
    out
}

/// Returns `true` when `raw` carries a valid Super Magic Drive `.smd` 512-byte copier header.
pub fn is_smd_format(raw: &[u8]) -> bool {
    if raw.len() < SMD_HEADER_BYTES + SMD_BLOCK_BYTES {
        return false;
    }
    if !(raw.len() - SMD_HEADER_BYTES).is_multiple_of(SMD_BLOCK_BYTES) {
        return false;
    }
    raw[8] == 0xAA && raw[9] == 0xBB && (raw[10] == 0x06 || raw[10] == 0x07 || raw[1] == 0x03)
}

/// Detects region from the 16-byte Mega Drive ROM header region field (`0x1F0..=0x1FF`).
///
/// Supports both classic ASCII characters (`'U'`, `'J'`, `'E'`) and new-style single hex
/// bitmasks (`bit 0` = Japan, `bit 2` = Americas, `bit 3` = Europe).
pub fn detect_region_from_header(field: &[u8]) -> MdEffectiveRegion {
    let trimmed = core::str::from_utf8(field)
        .unwrap_or("")
        .trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
    if trimmed.is_empty() {
        return MdEffectiveRegion::NtscU;
    }

    // New-style single hex digit bitmask (`0..=F`) when not `'E'` alone (which is old Europe!).
    if trimmed.len() == 1 {
        let ch = trimmed.as_bytes()[0].to_ascii_uppercase();
        if ch == b'J' {
            return MdEffectiveRegion::NtscJ;
        }
        if ch == b'U' {
            return MdEffectiveRegion::NtscU;
        }
        if ch == b'E' {
            return MdEffectiveRegion::Pal;
        }
        if let Some(mask) = hex_nibble(ch) {
            if (mask & 0x04) != 0 {
                return MdEffectiveRegion::NtscU;
            }
            if (mask & 0x01) != 0 {
                return MdEffectiveRegion::NtscJ;
            }
            if (mask & 0x08) != 0 {
                return MdEffectiveRegion::Pal;
            }
        }
    }

    let up = trimmed.to_ascii_uppercase();
    if up.contains('U') {
        MdEffectiveRegion::NtscU
    } else if up.contains('J') {
        MdEffectiveRegion::NtscJ
    } else if up.contains('E') {
        MdEffectiveRegion::Pal
    } else {
        MdEffectiveRegion::NtscU
    }
}

#[inline]
const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_cart_header(rom: &[u8]) -> MdCartHeader {
    if rom.len() < 0x200 {
        return MdCartHeader {
            console: String::new(),
            product_code: String::new(),
            detected_region: MdEffectiveRegion::NtscU,
            has_sram: false,
            sram_battery: false,
            sram_mode: SramAccessMode::OddBytes,
            sram_start: 0x20_0000,
            sram_end: 0x20_FFFF,
            has_eeprom: false,
            ssf2_mapper: rom.len() > 0x40_0000,
            has_svp: false,
        };
    }

    let console = ascii_field(&rom[0x100..0x110]);
    let domestic_title = ascii_field(&rom[0x120..0x150]);
    let product_code = ascii_field(&rom[0x180..0x18E]);
    let detected_region = detect_region_from_header(&rom[0x1F0..0x200]);

    let ssf2_mapper = rom.len() > 0x40_0000 || console.starts_with("SEGA SSF");
    let has_svp = console.contains("SVP")
        || domestic_title.starts_with("SVP ")
        || product_code.contains("SVP")
        || product_code.contains("MK-1229")
        || product_code.contains("G-7001")
        || product_code.contains("T-12056");

    let mut has_sram = false;
    let mut sram_battery = false;
    let mut sram_mode = SramAccessMode::OddBytes;
    let mut sram_start = 0x20_0000u32;
    let mut sram_end = 0x20_3FFFu32;
    let mut has_eeprom = false;

    if rom[0x1B0] == b'R' && rom[0x1B1] == b'A' {
        let flags = rom[0x1B2];
        let start =
            u32::from_be_bytes([rom[0x1B4], rom[0x1B5], rom[0x1B6], rom[0x1B7]]) & 0xFF_FFFF;
        let end = u32::from_be_bytes([rom[0x1B8], rom[0x1B9], rom[0x1BA], rom[0x1BB]]) & 0xFF_FFFF;

        if (flags & 0x08) != 0 && start == end && start == 0x20_0001 {
            has_eeprom = true;
        } else if end >= start && start >= 0x20_0000 && end <= 0x3F_FFFF {
            has_sram = true;
            sram_battery = (flags & 0x40) != 0;
            sram_mode = match flags & 0x18 {
                0x00 => SramAccessMode::Word16,
                0x10 => SramAccessMode::EvenBytes,
                _ => SramAccessMode::OddBytes,
            };
            sram_start = start & !1;
            sram_end = end | 1;
        }
    }

    MdCartHeader {
        console,
        product_code,
        detected_region,
        has_sram,
        sram_battery,
        sram_mode,
        sram_start,
        sram_end,
        has_eeprom,
        ssf2_mapper,
        has_svp,
    }
}

fn ascii_field(slice: &[u8]) -> String {
    slice
        .iter()
        .map(|&b| {
            if b.is_ascii_graphic() || b == b' ' {
                b as char
            } else {
                ' '
            }
        })
        .collect::<String>()
        .trim()
        .to_string()
}

fn compute_sram_byte_len(start: u32, end: u32, mode: SramAccessMode) -> usize {
    let span = end.saturating_sub(start).saturating_add(1) as usize;
    let raw_bytes = match mode {
        SramAccessMode::Word16 => span,
        SramAccessMode::OddBytes | SramAccessMode::EvenBytes => span.div_ceil(2),
    };
    raw_bytes.clamp(256, 65536).next_power_of_two()
}
