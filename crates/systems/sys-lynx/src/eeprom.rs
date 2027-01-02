// SPDX-License-Identifier: MIT
//! Clean-room Microchip Microwire 3-wire Serial EEPROM (`93C46` / `93C56` / `93C66` / `93C76` /
//! `93C86`) in both 16-bit and 8-bit organizations for Atari Lynx cartridges.
//!
//! Hardware pin interface on Atari Lynx cartridges:
//! - `CS` (Chip Select): Cartridge counter pin `A7` (`(counter & 0x80) != 0`).
//! - `CLK` (Serial Clock): Cartridge counter pin `A1` (`(counter & 0x02) != 0`, rising edge).
//! - `DI` (Data In): Mikey `IODAT` bit 4 (`AUDIN`) when `IODIR` bit 4 = `1` (output).
//! - `DO` (Data Out): Mikey `IODAT` bit 4 (`AUDIN`) when `IODIR` bit 4 = `0` (input).

use serde::{Deserialize, Serialize};

/// Supported Microchip `93Cxx` Microwire serial EEPROM chip types decoded from `.lnx` byte 60.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LynxEepromType {
    /// No EEPROM fitted on cartridge.
    #[default]
    None = 0,
    /// `93C46`: 128 bytes (`64 × 16-bit` or `128 × 8-bit`).
    E93C46 = 1,
    /// `93C56`: 256 bytes (`128 × 16-bit` or `256 × 8-bit`).
    E93C56 = 2,
    /// `93C66`: 512 bytes (`256 × 16-bit` or `512 × 8-bit`).
    E93C66 = 3,
    /// `93C76`: 1024 bytes (`512 × 16-bit` or `1024 × 8-bit`).
    E93C76 = 4,
    /// `93C86`: 2048 bytes (`1024 × 16-bit` or `2048 × 8-bit`).
    E93C86 = 5,
}

impl LynxEepromType {
    /// Decodes `.lnx` header byte 60 into `(LynxEepromType, is_8bit)`.
    ///
    /// - Bits `2..0`: `0=None`, `1=93C46`, `2=93C56`, `3=93C66`, `4=93C76`, `5=93C86`.
    /// - Bit `6` (`0x40`): `0 = 16-bit` organization, `1 = 8-bit` organization.
    /// - Bit `7` (`0x80`): `1 = SD / disabled` (no real Microwire chip).
    #[inline]
    pub const fn from_lnx_byte(raw: u8) -> (Self, bool) {
        if (raw & 0x80) != 0 {
            return (Self::None, false);
        }
        let is_8bit = (raw & 0x40) != 0;
        let ty = match raw & 0x07 {
            1 => Self::E93C46,
            2 => Self::E93C56,
            3 => Self::E93C66,
            4 => Self::E93C76,
            5 => Self::E93C86,
            _ => Self::None,
        };
        (ty, is_8bit)
    }

    /// Total storage capacity in bytes (`0`, `128`, `256`, `512`, `1024`, or `2048`).
    #[inline]
    pub const fn byte_len(self) -> usize {
        match self {
            Self::None => 0,
            Self::E93C46 => 128,
            Self::E93C56 => 256,
            Self::E93C66 => 512,
            Self::E93C76 => 1024,
            Self::E93C86 => 2048,
        }
    }

    /// Microwire serial address field bit width for this chip and organization (`8-bit` vs `16-bit`).
    #[inline]
    pub const fn addr_bits(self, is_8bit: bool) -> u8 {
        match (self, is_8bit) {
            (Self::None, _) => 0,
            (Self::E93C46, false) => 6,
            (Self::E93C46, true) => 7,
            (Self::E93C56, false) | (Self::E93C66, false) => 8,
            (Self::E93C56, true) | (Self::E93C66, true) => 9,
            (Self::E93C76, false) | (Self::E93C86, false) => 10,
            (Self::E93C76, true) | (Self::E93C86, true) => 11,
        }
    }

    /// Human-readable chip name for telemetry/debug inspection.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::E93C46 => "93C46",
            Self::E93C56 => "93C56",
            Self::E93C66 => "93C66",
            Self::E93C76 => "93C76",
            Self::E93C86 => "93C86",
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum EepromPhase {
    #[default]
    Idle,
    Busy,
    WaitStart,
    ShiftCmd,
    ShiftOut,
    ShiftIn,
    Done,
}

/// Number of `CS`/`CLK` status polls returning `DO = 0` (busy) after a write/erase programming
/// cycle starts when `CS` drops.
const EEPROM_BUSY_POLLS: u8 = 3;
/// Self-timed internal programming duration in `4 MHz` CPU cycles before `DO` rises to `1` (ready).
const EEPROM_BUSY_CPU_CYCLES: u16 = 256;

/// Serializable guest-only snapshot of [`LynxEeprom`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LynxEepromState {
    pub chip: LynxEepromType,
    pub is_8bit: bool,
    pub data: Vec<u8>,
    pub write_enabled: bool,
    pub dirty: bool,
    phase: EepromPhase,
    last_cs: bool,
    last_clk: bool,
    data_in: bool,
    data_out: bool,
    shift_reg: u32,
    bits_left: u8,
    current_addr: u16,
    write_all: bool,
    write_pending_busy: bool,
    busy_polls: u8,
    busy_cycles: u16,
}

/// Clean-room Atari Lynx `93C46`–`93C86` Microwire serial EEPROM controller.
#[derive(Clone, Debug)]
pub struct LynxEeprom {
    pub chip: LynxEepromType,
    pub is_8bit: bool,
    pub data: Vec<u8>,
    pub write_enabled: bool,
    pub dirty: bool,
    phase: EepromPhase,
    last_cs: bool,
    last_clk: bool,
    data_in: bool,
    data_out: bool,
    shift_reg: u32,
    bits_left: u8,
    current_addr: u16,
    write_all: bool,
    write_pending_busy: bool,
    busy_polls: u8,
    busy_cycles: u16,
}

impl Default for LynxEeprom {
    fn default() -> Self {
        Self::new(LynxEepromType::None, false)
    }
}

impl LynxEeprom {
    /// Creates an erased (`0xFF`-filled) `93Cxx` EEPROM controller.
    pub fn new(chip: LynxEepromType, is_8bit: bool) -> Self {
        Self {
            chip,
            is_8bit,
            data: vec![0xFFu8; chip.byte_len()],
            write_enabled: false,
            dirty: false,
            phase: EepromPhase::Idle,
            last_cs: false,
            last_clk: false,
            data_in: false,
            data_out: true,
            shift_reg: 0,
            bits_left: 0,
            current_addr: 0,
            write_all: false,
            write_pending_busy: false,
            busy_polls: 0,
            busy_cycles: 0,
        }
    }

    #[inline]
    pub const fn is_present(&self) -> bool {
        !matches!(self.chip, LynxEepromType::None)
    }

    #[inline]
    pub const fn data_bits(&self) -> u8 {
        if self.is_8bit {
            8
        } else {
            16
        }
    }

    /// Resets serial protocol state while preserving persistent cell contents.
    pub fn reset_interface(&mut self) {
        self.write_enabled = false;
        self.phase = EepromPhase::Idle;
        self.last_cs = false;
        self.last_clk = false;
        self.data_in = false;
        self.data_out = true;
        self.shift_reg = 0;
        self.bits_left = 0;
        self.current_addr = 0;
        self.write_all = false;
        self.write_pending_busy = false;
        self.busy_polls = 0;
        self.busy_cycles = 0;
    }

    /// Returns `true` while an internal `93Cxx` self-timed write/erase cycle is in progress.
    #[inline]
    pub const fn is_busy(&self) -> bool {
        self.busy_polls > 0 && self.busy_cycles > 0
    }

    /// Advances the self-timed internal programming timer by `cpu_cycles` (`4 MHz`), transitioning
    /// `DO` from `0` (busy) to `1` (ready) once programming finishes.
    #[inline]
    pub fn step_cpu_cycles(&mut self, cpu_cycles: u32) {
        if self.busy_cycles == 0 {
            return;
        }
        let dec = cpu_cycles.min(u32::from(u16::MAX)) as u16;
        self.busy_cycles = self.busy_cycles.saturating_sub(dec);
        if self.busy_cycles == 0 {
            self.busy_polls = 0;
            if self.phase == EepromPhase::Busy {
                self.data_out = true;
                self.phase = EepromPhase::WaitStart;
            }
        }
    }

    /// Returns the current `DO` output logic level (`true` = high / ready, `false` = low).
    #[inline]
    pub const fn output_bit(&self) -> bool {
        self.data_out
    }

    /// Updates `DI` input level from Mikey `AUDIN` (`IODAT` bit 4 when `IODIR` bit 4 = `1`).
    #[inline]
    pub fn set_data_in(&mut self, bit: bool) {
        self.data_in = bit;
    }

    /// Updates `CS` (`A7 = counter & 0x80`) and `CLK` (`A1 = counter & 0x02`) from the cartridge
    /// address counter.
    #[inline]
    pub fn process_counter(&mut self, counter: u16) {
        if !self.is_present() {
            return;
        }
        let cs = (counter & 0x0080) != 0;
        let clk = (counter & 0x0002) != 0;
        self.update_pins(cs, clk, self.data_in);
    }

    /// Directly drives `(cs, clk, di)` pins (used both by `process_counter` and unit tests).
    pub fn update_pins(&mut self, cs: bool, clk: bool, di: bool) {
        if !self.is_present() {
            return;
        }
        self.data_in = di;

        // Chip-select edge detection.
        if !cs {
            if self.last_cs {
                if self.write_pending_busy {
                    // Self-timed internal programming begins on CS falling edge.
                    self.write_pending_busy = false;
                    self.busy_polls = EEPROM_BUSY_POLLS;
                    self.busy_cycles = EEPROM_BUSY_CPU_CYCLES;
                }
                self.phase = EepromPhase::Idle;
                self.data_out = true;
                self.shift_reg = 0;
                self.bits_left = 0;
            }
            self.last_cs = false;
            self.last_clk = clk;
            return;
        }

        if !self.last_cs {
            // CS rising edge starts status polling (if programming is active) or a new command.
            self.shift_reg = 0;
            self.bits_left = 0;
            if self.is_busy() {
                self.phase = EepromPhase::Busy;
                self.data_out = false; // DO = 0 signals BUSY on 93Cxx!
                self.busy_polls = self.busy_polls.saturating_sub(1);
                if self.busy_polls == 0 {
                    self.busy_cycles = 0;
                }
            } else {
                self.busy_polls = 0;
                self.busy_cycles = 0;
                self.phase = EepromPhase::WaitStart;
                self.data_out = true; // DO = 1 signals READY!
            }
        }
        self.last_cs = true;

        // Sample / advance on CLK rising edge (`0 -> 1`).
        let clk_rising = clk && !self.last_clk;
        self.last_clk = clk;
        if !clk_rising {
            return;
        }

        let addr_bits = self.chip.addr_bits(self.is_8bit);
        let data_bits = self.data_bits();

        match self.phase {
            EepromPhase::Idle => {}
            EepromPhase::Busy => {
                if self.is_busy() {
                    self.busy_polls = self.busy_polls.saturating_sub(1);
                    if self.busy_polls == 0 {
                        self.busy_cycles = 0;
                    }
                    self.data_out = false;
                } else {
                    self.busy_polls = 0;
                    self.busy_cycles = 0;
                    self.data_out = true;
                    self.phase = EepromPhase::WaitStart;
                }
            }
            EepromPhase::WaitStart => {
                if di {
                    self.phase = EepromPhase::ShiftCmd;
                    self.shift_reg = 0;
                    self.bits_left = 2 + addr_bits;
                }
            }
            EepromPhase::ShiftCmd => {
                self.shift_reg = (self.shift_reg << 1) | u32::from(di);
                self.bits_left = self.bits_left.saturating_sub(1);
                if self.bits_left == 0 {
                    let addr_mask = (1u32 << addr_bits) - 1;
                    let addr = (self.shift_reg & addr_mask) as u16;
                    let op = ((self.shift_reg >> addr_bits) & 0x03) as u8;
                    self.current_addr = addr;

                    match op {
                        0b10 => {
                            // READ: Microwire emits a dummy 0 bit right after the last address bit,
                            // then shifts out `data_bits` MSB-first on subsequent rising edges.
                            let val = self.read_cell(addr);
                            self.shift_reg = u32::from(val);
                            self.bits_left = data_bits;
                            self.data_out = false;
                            self.phase = EepromPhase::ShiftOut;
                        }
                        0b01 => {
                            // WRITE single cell.
                            self.shift_reg = 0;
                            self.bits_left = data_bits;
                            self.write_all = false;
                            self.phase = EepromPhase::ShiftIn;
                        }
                        0b11 => {
                            // ERASE single cell (to 0xFF / 0xFFFF).
                            if self.write_enabled {
                                self.write_cell(addr, if self.is_8bit { 0xFF } else { 0xFFFF });
                                self.write_pending_busy = true;
                            }
                            self.data_out = true;
                            self.phase = EepromPhase::Done;
                        }
                        0b00 => {
                            let ext = (addr >> (addr_bits.saturating_sub(2))) & 0x03;
                            match ext {
                                0b00 => {
                                    // EWDS (Erase/Write Disable).
                                    self.write_enabled = false;
                                    self.data_out = true;
                                    self.phase = EepromPhase::Done;
                                }
                                0b11 => {
                                    // EWEN (Erase/Write Enable).
                                    self.write_enabled = true;
                                    self.data_out = true;
                                    self.phase = EepromPhase::Done;
                                }
                                0b10 => {
                                    // ERAL (Erase All).
                                    if self.write_enabled {
                                        for b in &mut self.data {
                                            if *b != 0xFF {
                                                *b = 0xFF;
                                                self.dirty = true;
                                            }
                                        }
                                        self.write_pending_busy = true;
                                    }
                                    self.data_out = true;
                                    self.phase = EepromPhase::Done;
                                }
                                0b01 => {
                                    // WRAL (Write All).
                                    self.shift_reg = 0;
                                    self.bits_left = data_bits;
                                    self.write_all = true;
                                    self.phase = EepromPhase::ShiftIn;
                                }
                                _ => {
                                    self.phase = EepromPhase::Done;
                                }
                            }
                        }
                        _ => {
                            self.phase = EepromPhase::Done;
                        }
                    }
                }
            }
            EepromPhase::ShiftOut => {
                if self.bits_left == 0 {
                    // Sequential read wraps automatically to next cell while CS remains high.
                    let cells = self.cell_count().max(1) as u16;
                    self.current_addr = self.current_addr.wrapping_add(1) % cells;
                    self.shift_reg = u32::from(self.read_cell(self.current_addr));
                    self.bits_left = data_bits;
                }
                let bit_pos = self.bits_left - 1;
                self.data_out = ((self.shift_reg >> bit_pos) & 1) != 0;
                self.bits_left -= 1;
            }
            EepromPhase::ShiftIn => {
                self.shift_reg = (self.shift_reg << 1) | u32::from(di);
                self.bits_left = self.bits_left.saturating_sub(1);
                if self.bits_left == 0 {
                    if self.write_enabled {
                        let val = self.shift_reg as u16;
                        if self.write_all {
                            let count = self.cell_count();
                            for c in 0..count {
                                self.write_cell(c as u16, val);
                            }
                        } else {
                            self.write_cell(self.current_addr, val);
                        }
                        self.write_pending_busy = true;
                    }
                    self.data_out = true;
                    self.phase = EepromPhase::Done;
                }
            }
            EepromPhase::Done => {
                self.data_out = true;
            }
        }
    }

    #[inline]
    pub fn cell_count(&self) -> usize {
        if self.is_8bit {
            self.data.len()
        } else {
            self.data.len() / 2
        }
    }

    /// Reads a byte (8-bit mode) or little-endian 16-bit word (16-bit mode) from `cell_addr`.
    #[inline]
    pub fn read_cell(&self, cell_addr: u16) -> u16 {
        let count = self.cell_count();
        if count == 0 {
            return 0xFFFF;
        }
        let idx = usize::from(cell_addr) % count;
        if self.is_8bit {
            u16::from(self.data[idx])
        } else {
            let off = idx * 2;
            u16::from_le_bytes([self.data[off], self.data[off + 1]])
        }
    }

    /// Writes a byte (8-bit mode) or little-endian 16-bit word (16-bit mode) to `cell_addr`.
    #[inline]
    pub fn write_cell(&mut self, cell_addr: u16, val: u16) {
        let count = self.cell_count();
        if count == 0 {
            return;
        }
        let idx = usize::from(cell_addr) % count;
        if self.is_8bit {
            let b = val as u8;
            if self.data[idx] != b {
                self.data[idx] = b;
                self.dirty = true;
            }
        } else {
            let off = idx * 2;
            let [lo, hi] = val.to_le_bytes();
            if self.data[off] != lo || self.data[off + 1] != hi {
                self.data[off] = lo;
                self.data[off + 1] = hi;
                self.dirty = true;
            }
        }
    }

    /// Loads raw persistent EEPROM bytes from storage (Slot 1).
    pub fn load_raw_bytes(&mut self, raw: &[u8]) {
        if self.data.is_empty() {
            return;
        }
        self.data.fill(0xFF);
        let n = raw.len().min(self.data.len());
        self.data[..n].copy_from_slice(&raw[..n]);
        self.dirty = false;
    }

    pub fn save_state(&self) -> LynxEepromState {
        LynxEepromState {
            chip: self.chip,
            is_8bit: self.is_8bit,
            data: self.data.clone(),
            write_enabled: self.write_enabled,
            dirty: self.dirty,
            phase: self.phase,
            last_cs: self.last_cs,
            last_clk: self.last_clk,
            data_in: self.data_in,
            data_out: self.data_out,
            shift_reg: self.shift_reg,
            bits_left: self.bits_left,
            current_addr: self.current_addr,
            write_all: self.write_all,
            write_pending_busy: self.write_pending_busy,
            busy_polls: self.busy_polls,
            busy_cycles: self.busy_cycles,
        }
    }

    pub fn load_state(&mut self, st: &LynxEepromState) {
        self.chip = st.chip;
        self.is_8bit = st.is_8bit;
        self.data = st.data.clone();
        self.write_enabled = st.write_enabled;
        self.dirty = st.dirty;
        self.phase = st.phase;
        self.last_cs = st.last_cs;
        self.last_clk = st.last_clk;
        self.data_in = st.data_in;
        self.data_out = st.data_out;
        self.shift_reg = st.shift_reg;
        self.bits_left = st.bits_left;
        self.current_addr = st.current_addr;
        self.write_all = st.write_all;
        self.write_pending_busy = st.write_pending_busy;
        self.busy_polls = st.busy_polls;
        self.busy_cycles = st.busy_cycles;
    }
}
