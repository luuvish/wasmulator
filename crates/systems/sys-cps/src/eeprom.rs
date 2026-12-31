// SPDX-License-Identifier: MIT
//! Clean-room 93C46 Serial Microwire EEPROM (`128` bytes = `64 × 16-bit` words) and
//! `8 KiB` Board NVRAM persistence subsystem for Capcom CPS-1 / CPS-2.
//!
//! Implements the standard 4-wire Microwire 93C46 protocol (`CS`, `CLK`, `DI`, `DO`):
//! - `10_AAAAAA` (`READ`): emits 1 dummy `0` bit followed by 16 bits MSB-first on `DO`.
//! - `01_AAAAAA` (`WRITE`): shifts in 16 bits MSB-first and writes `words[addr]` if write-enabled.
//! - `11_AAAAAA` (`ERASE`): erases `words[addr]` to `0xFFFF` if write-enabled.
//! - `00_11xxxx` (`EWEN`): enables write/erase operations.
//! - `00_00xxxx` (`EWDS`): disables write/erase operations.
//! - `00_10xxxx` (`ERAL`): erases all 64 words to `0xFFFF` if write-enabled.
//! - `00_01xxxx` (`WRAL`): shifts in 16 bits and writes to all 64 words if write-enabled.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError, StorageError};

/// Size of the 93C46 Serial EEPROM in bytes (`64 × 16-bit` words = `128` bytes).
pub const CPS_EEPROM_BYTES: usize = 128;
/// Number of 16-bit words in the 93C46 Serial EEPROM (`64`).
pub const CPS_EEPROM_WORDS: usize = 64;
/// Size of optional Board NVRAM in bytes (`8 KiB`).
pub const CPS_BOARD_NVRAM_BYTES: usize = 8192;

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum EepromPhase {
    #[default]
    WaitStart = 0,
    ReadCmd = 1,
    ShiftOutRead = 2,
    ShiftInWrite = 3,
    ShiftInWriteAll = 4,
    /// Command completed; ignore any stray clocks while `CS` remains HIGH until `CS` drops LOW.
    WaitCsLow = 5,
}

/// Guest-only deterministic SaveState snapshot of [`CpsEeprom93C46`] + Board NVRAM.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpsEepromSaveState {
    pub data: Vec<u8>,
    pub nvram: Vec<u8>,
    pub write_enabled: bool,
    pub cs_line: bool,
    pub clk_line: bool,
    pub di_line: bool,
    pub do_line: bool,
    phase: EepromPhase,
    bit_count: u8,
    cmd_shift: u16,
    data_shift: u16,
    active_addr: u8,
    pub dirty: bool,
    pub nvram_used: bool,
}

/// Clean-room 93C46 Serial EEPROM (`128` bytes) + `8 KiB` Board NVRAM controller.
pub struct CpsEeprom93C46 {
    /// Big-endian 128-byte backing store (`64 × 16-bit` words).
    pub data: [u8; CPS_EEPROM_BYTES],
    /// Optional 8 KiB Board NVRAM for arcade settings / high-score tables.
    pub nvram: Box<[u8; CPS_BOARD_NVRAM_BYTES]>,
    pub write_enabled: bool,
    pub cs_line: bool,
    pub clk_line: bool,
    pub di_line: bool,
    pub do_line: bool,
    phase: EepromPhase,
    bit_count: u8,
    cmd_shift: u16,
    data_shift: u16,
    active_addr: u8,
    pub dirty: bool,
    pub nvram_used: bool,
    pub storage: Option<Box<dyn BlockStorage>>,
}

impl Default for CpsEeprom93C46 {
    fn default() -> Self {
        Self::new()
    }
}

impl CpsEeprom93C46 {
    /// Constructs a factory-blank 93C46 EEPROM (`0xFF` erased state) and zeroed 8 KiB NVRAM.
    pub fn new() -> Self {
        Self {
            data: [0xFFu8; CPS_EEPROM_BYTES],
            nvram: Box::new([0u8; CPS_BOARD_NVRAM_BYTES]),
            write_enabled: false,
            cs_line: false,
            clk_line: false,
            di_line: false,
            do_line: true,
            phase: EepromPhase::WaitStart,
            bit_count: 0,
            cmd_shift: 0,
            data_shift: 0,
            active_addr: 0,
            dirty: false,
            nvram_used: false,
            storage: None,
        }
    }

    /// Resets serial protocol lines/state while preserving persisted EEPROM and NVRAM contents.
    pub fn reset_interface(&mut self) {
        self.write_enabled = false;
        self.cs_line = false;
        self.clk_line = false;
        self.di_line = false;
        self.do_line = true;
        self.phase = EepromPhase::WaitStart;
        self.bit_count = 0;
        self.cmd_shift = 0;
        self.data_shift = 0;
        self.active_addr = 0;
    }

    /// Reads a 16-bit big-endian word at `word_addr` (`0..64`).
    #[inline]
    pub fn read_word(&self, word_addr: u8) -> u16 {
        let idx = usize::from(word_addr & 0x3F) * 2;
        u16::from_be_bytes([self.data[idx], self.data[idx + 1]])
    }

    /// Writes a 16-bit big-endian word at `word_addr` (`0..64`) and marks EEPROM dirty.
    #[inline]
    pub fn write_word(&mut self, word_addr: u8, val: u16) {
        let idx = usize::from(word_addr & 0x3F) * 2;
        let [hi, lo] = val.to_be_bytes();
        if self.data[idx] != hi || self.data[idx + 1] != lo {
            self.data[idx] = hi;
            self.data[idx + 1] = lo;
            self.dirty = true;
        }
    }

    /// Reads a byte from the 8 KiB Board NVRAM.
    #[inline]
    pub fn read_nvram(&self, offset: usize) -> u8 {
        self.nvram[offset & (CPS_BOARD_NVRAM_BYTES - 1)]
    }

    /// Writes a byte to the 8 KiB Board NVRAM and marks persistent storage dirty.
    #[inline]
    pub fn write_nvram(&mut self, offset: usize, val: u8) {
        let idx = offset & (CPS_BOARD_NVRAM_BYTES - 1);
        self.nvram_used = true;
        if self.nvram[idx] != val {
            self.nvram[idx] = val;
            self.dirty = true;
        }
    }

    /// Returns the current serial data-out (`DO`) pin state (`true` = high/ready).
    #[inline]
    pub const fn read_do(&self) -> bool {
        self.do_line
    }

    /// Updates the 3 Microwire input pins (`CS`, `CLK`, `DI`) and advances the 93C46 state
    /// machine on every `CLK` rising edge while `CS` is high.
    pub fn write_pins(&mut self, cs: bool, clk: bool, di: bool) {
        let prev_clk = self.clk_line;
        self.di_line = di;
        self.clk_line = clk;

        if !cs {
            // CS falling or low: reset command decoder and drive DO high (ready).
            self.cs_line = false;
            self.phase = EepromPhase::WaitStart;
            self.bit_count = 0;
            self.cmd_shift = 0;
            self.data_shift = 0;
            self.do_line = true;
            return;
        }

        if !self.cs_line {
            // Fresh CS rising edge starts a new transaction.
            self.cs_line = true;
            self.phase = EepromPhase::WaitStart;
            self.bit_count = 0;
            self.cmd_shift = 0;
            self.data_shift = 0;
            self.do_line = true;
        }

        // Advance only on rising edge of CLK while CS is asserted.
        if !prev_clk && clk {
            self.on_clock_rising_edge(di);
        }
    }

    fn on_clock_rising_edge(&mut self, di: bool) {
        let bit = u16::from(di);
        match self.phase {
            EepromPhase::WaitStart => {
                if di {
                    self.phase = EepromPhase::ReadCmd;
                    self.bit_count = 0;
                    self.cmd_shift = 0;
                }
            }
            EepromPhase::ReadCmd => {
                self.cmd_shift = (self.cmd_shift << 1) | bit;
                self.bit_count += 1;
                if self.bit_count == 8 {
                    let opcode = (self.cmd_shift >> 6) & 0x03;
                    let addr = (self.cmd_shift & 0x3F) as u8;
                    self.active_addr = addr;
                    match opcode {
                        0b10 => {
                            // READ: dummy 0 bit now on DO, then 16 data bits MSB-first on subsequent edges.
                            self.data_shift = self.read_word(addr);
                            self.do_line = false;
                            self.bit_count = 0;
                            self.phase = EepromPhase::ShiftOutRead;
                        }
                        0b01 => {
                            // WRITE: shift in 16 data bits MSB-first.
                            self.data_shift = 0;
                            self.bit_count = 0;
                            self.phase = EepromPhase::ShiftInWrite;
                        }
                        0b11 => {
                            // ERASE single word to 0xFFFF if write-enabled.
                            if self.write_enabled {
                                self.write_word(addr, 0xFFFF);
                            }
                            self.do_line = true;
                            self.phase = EepromPhase::WaitCsLow;
                        }
                        _ => {
                            // Extended opcode `00`: top 2 address bits select EWDS/WRAL/ERAL/EWEN.
                            match (addr >> 4) & 0x03 {
                                0b00 => {
                                    // EWDS
                                    self.write_enabled = false;
                                    self.phase = EepromPhase::WaitCsLow;
                                }
                                0b01 => {
                                    // WRAL
                                    self.data_shift = 0;
                                    self.bit_count = 0;
                                    self.phase = EepromPhase::ShiftInWriteAll;
                                }
                                0b10 => {
                                    // ERAL
                                    if self.write_enabled {
                                        for w in 0..CPS_EEPROM_WORDS as u8 {
                                            self.write_word(w, 0xFFFF);
                                        }
                                    }
                                    self.do_line = true;
                                    self.phase = EepromPhase::WaitCsLow;
                                }
                                _ => {
                                    // EWEN (`00_11xxxx`)
                                    self.write_enabled = true;
                                    self.phase = EepromPhase::WaitCsLow;
                                }
                            }
                        }
                    }
                }
            }
            EepromPhase::ShiftOutRead => {
                self.do_line = (self.data_shift & 0x8000) != 0;
                self.data_shift <<= 1;
                self.bit_count += 1;
                if self.bit_count >= 16 {
                    // Auto-increment address for sequential reads when CS stays high.
                    self.active_addr = self.active_addr.wrapping_add(1) & 0x3F;
                    self.data_shift = self.read_word(self.active_addr);
                    self.bit_count = 0;
                }
            }
            EepromPhase::ShiftInWrite => {
                self.data_shift = (self.data_shift << 1) | bit;
                self.bit_count += 1;
                if self.bit_count == 16 {
                    if self.write_enabled {
                        self.write_word(self.active_addr, self.data_shift);
                    }
                    self.do_line = true;
                    self.phase = EepromPhase::WaitCsLow;
                }
            }
            EepromPhase::ShiftInWriteAll => {
                self.data_shift = (self.data_shift << 1) | bit;
                self.bit_count += 1;
                if self.bit_count == 16 {
                    if self.write_enabled {
                        for w in 0..CPS_EEPROM_WORDS as u8 {
                            self.write_word(w, self.data_shift);
                        }
                    }
                    self.do_line = true;
                    self.phase = EepromPhase::WaitCsLow;
                }
            }
            EepromPhase::WaitCsLow => {
                // Command already completed; remain idle/ready until CS drops LOW.
                self.do_line = true;
            }
        }
    }

    /// Exports persistent bytes (`128` bytes when only 93C46 EEPROM is active, or
    /// `128 + 8192 = 8320` bytes when Board NVRAM has been written).
    pub fn export_persistent_bytes(&self) -> Vec<u8> {
        if self.nvram_used {
            let mut out = Vec::with_capacity(CPS_EEPROM_BYTES + CPS_BOARD_NVRAM_BYTES);
            out.extend_from_slice(&self.data);
            out.extend_from_slice(self.nvram.as_slice());
            out
        } else {
            self.data.to_vec()
        }
    }

    /// Loads persisted EEPROM (`128` bytes) and optional Board NVRAM (`8192` bytes).
    pub fn load_persistent_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let eep_n = bytes.len().min(CPS_EEPROM_BYTES);
        self.data[..eep_n].copy_from_slice(&bytes[..eep_n]);
        if bytes.len() > CPS_EEPROM_BYTES {
            let nv_bytes = &bytes[CPS_EEPROM_BYTES..];
            let nv_n = nv_bytes.len().min(CPS_BOARD_NVRAM_BYTES);
            self.nvram[..nv_n].copy_from_slice(&nv_bytes[..nv_n]);
            self.nvram_used = true;
        }
        self.dirty = false;
    }

    /// Mounts a host writable [`BlockStorage`] for slot 1 (`EEPROM`) and loads initial data.
    pub fn mount_storage(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let existing = storage.read_all()?;
        if !existing.is_empty() {
            self.load_persistent_bytes(&existing);
        }
        self.storage = Some(storage);
        self.dirty = false;
        Ok(())
    }

    /// Flushes dirty EEPROM / Board NVRAM writes back to mounted [`BlockStorage`].
    ///
    /// Attempts to write the full persistent payload (`128` B EEPROM-only or `8320` B EEPROM +
    /// Board NVRAM) first so growable host storage expands automatically, falling back to the
    /// storage's fixed capacity only on [`StorageError::OutOfBounds`].
    pub fn flush_storage(&mut self) -> Result<(), CoreError> {
        if !self.dirty {
            return Ok(());
        }
        let bytes = self.export_persistent_bytes();
        if let Some(storage) = self.storage.as_mut() {
            if storage.is_writable() && !bytes.is_empty() {
                match storage.write_at(0, &bytes) {
                    Ok(_) => {
                        storage.flush()?;
                    }
                    Err(StorageError::OutOfBounds { .. }) => {
                        let write_len = bytes.len().min(storage.len() as usize);
                        if write_len > 0 {
                            storage.write_at(0, &bytes[..write_len])?;
                            storage.flush()?;
                        }
                    }
                    Err(err) => return Err(CoreError::from(err)),
                }
            }
        }
        self.dirty = false;
        Ok(())
    }

    pub fn save_state(&self) -> CpsEepromSaveState {
        CpsEepromSaveState {
            data: self.data.to_vec(),
            nvram: if self.nvram_used {
                self.nvram.to_vec()
            } else {
                vec![]
            },
            write_enabled: self.write_enabled,
            cs_line: self.cs_line,
            clk_line: self.clk_line,
            di_line: self.di_line,
            do_line: self.do_line,
            phase: self.phase,
            bit_count: self.bit_count,
            cmd_shift: self.cmd_shift,
            data_shift: self.data_shift,
            active_addr: self.active_addr,
            dirty: self.dirty,
            nvram_used: self.nvram_used,
        }
    }

    pub fn load_state(&mut self, st: &CpsEepromSaveState) {
        self.data.fill(0xFF);
        let eep_n = st.data.len().min(CPS_EEPROM_BYTES);
        self.data[..eep_n].copy_from_slice(&st.data[..eep_n]);
        self.nvram.fill(0);
        if !st.nvram.is_empty() {
            let nv_n = st.nvram.len().min(CPS_BOARD_NVRAM_BYTES);
            self.nvram[..nv_n].copy_from_slice(&st.nvram[..nv_n]);
        }
        self.write_enabled = st.write_enabled;
        self.cs_line = st.cs_line;
        self.clk_line = st.clk_line;
        self.di_line = st.di_line;
        self.do_line = st.do_line;
        self.phase = st.phase;
        self.bit_count = st.bit_count;
        self.cmd_shift = st.cmd_shift;
        self.data_shift = st.data_shift;
        self.active_addr = st.active_addr;
        self.dirty = st.dirty;
        self.nvram_used = st.nvram_used;
    }
}
