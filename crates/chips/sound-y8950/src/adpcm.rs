// SPDX-License-Identifier: MIT
//! 4-bit Yamaha Delta-T ADPCM playback, recording, and sample RAM engine for Y8950.
//!
//! Implements the Yamaha Y8950 ADPCM codec with:
//! - Up to 256 KiB internal sample RAM (configurable power-of-two size)
//! - Start/Stop address registers (`$09..=$0C`), 16-bit Delta-N frequency step (`$10..=$11`)
//! - 8-bit linear level control (`$12`) and Delta-N linear sample interpolation
//! - External RAM playback, recording, CPU-driven playback, and `$0F` RAM read/write
//! - `EOS`, `BRDY`, and `BUSY` status flag generation

use alloc::vec;
use alloc::vec::Vec;

/// Default ADPCM sample RAM size: 256 KiB (full Y8950 external DRAM space).
pub const DEFAULT_ADPCM_RAM_SIZE: usize = 256 * 1024;

/// Minimum allowed Delta-T step size.
pub const ADPCM_STEP_MIN: i32 = 127;

/// Maximum allowed Delta-T step size.
pub const ADPCM_STEP_MAX: i32 = 24_576;

/// Yamaha Delta-T ADPCM step-size scale factors in 1/64 fixed-point (`scale / 64`).
///
/// Corresponds to `[0.90, 0.90, 0.90, 0.90, 1.20, 1.60, 2.00, 2.40]`.
pub const STEP_SCALE: [i32; 8] = [57, 57, 57, 57, 77, 102, 128, 153];

/// Status flag bit for End of Sample (`EOS`).
pub const FLAG_EOS: u8 = 0x10;

/// Status flag bit for Buffer Ready (`BRDY`).
pub const FLAG_BRDY: u8 = 0x08;

/// Decode a single 4-bit Delta-T ADPCM nibble against `(signal, step)`.
///
/// Updates `signal` (clamped to `-32768..=32767`) and `step` (clamped to `127..=24576`)
/// in place, and returns the newly decoded 16-bit signed sample.
#[inline]
pub fn decode_nibble(nibble: u8, signal: &mut i32, step: &mut i32) -> i16 {
    let mag = i32::from(nibble & 0x07);
    let delta = ((2 * mag + 1) * *step) >> 3;
    if (nibble & 0x08) != 0 {
        *signal = (*signal - delta).clamp(-32_768, 32_767);
    } else {
        *signal = (*signal + delta).clamp(-32_768, 32_767);
    }
    *step = ((*step * STEP_SCALE[mag as usize]) >> 6).clamp(ADPCM_STEP_MIN, ADPCM_STEP_MAX);
    *signal as i16
}

/// Encode a single 16-bit signed PCM sample into a 4-bit Delta-T ADPCM nibble.
///
/// Updates `(signal, step)` using the exact decoder transition so encoder and decoder
/// remain bit-exact synchronized.
#[inline]
pub fn encode_sample(input: i16, signal: &mut i32, step: &mut i32) -> u8 {
    let diff = i32::from(input) - *signal;
    let sign = if diff < 0 { 0x08u8 } else { 0x00u8 };
    let abs_diff = diff.abs();
    let cur_step = (*step).max(ADPCM_STEP_MIN);
    let mag = ((abs_diff * 4) / cur_step).min(7) as u8;
    let nibble = sign | mag;
    let _ = decode_nibble(nibble, signal, step);
    nibble
}

/// Complete Yamaha Y8950 4-bit Delta-T ADPCM engine state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdpcmEngine {
    /// Control 1 register (`$07`: START, REC, MEM_DATA, REPEAT, SP_OFF, RESET).
    pub ctrl1: u8,
    /// Control 2 lower nibble (`$08` bits 3..0: DA/AD, 64K, ROM, RAM_TYPE).
    pub ctrl2: u8,
    /// 16-bit Start Address register (`$09`/`$0A`).
    pub start_addr: u16,
    /// 16-bit Stop Address register (`$0B`/`$0C`).
    pub stop_addr: u16,
    /// 11-bit ADC/recording prescaler (`$0D`/`$0E`).
    pub prescale: u16,
    /// 16-bit Delta-N frequency step (`$10`/`$11`).
    pub delta_n: u16,
    /// 8-bit linear volume level (`$12`: `0` = silent, `255` = max).
    pub level: u8,

    /// Active playback/recording byte address inside sample RAM.
    pub current_addr: u32,
    /// Next nibble selector (`false` = high nibble `7..4`, `true` = low nibble `3..0`).
    pub nibble_low: bool,
    /// Byte latch for recording high nibble before committing full byte to RAM.
    pub rec_byte_latch: u8,
    /// Pending CPU-driven playback/recording data byte (`$0F` when `MEM_DATA == 0`).
    pub cpu_data_byte: u8,
    /// Whether `cpu_data_byte` holds valid unconsumed data (CPU-driven playback).
    pub cpu_data_valid: bool,
    /// Remaining dummy reads on external RAM read mode (`$07 = 0x20`, starts at 2).
    pub read_dummy_count: u8,
    /// Last latched RAM read byte.
    pub read_latch: u8,

    /// 16-bit Delta-N fractional phase accumulator (`0..65536`).
    pub phase_accum: u32,
    /// Current decoded 16-bit ADPCM sample (`-32768..=32767`).
    pub signal: i32,
    /// Previous decoded 16-bit ADPCM sample for linear interpolation.
    pub prev_signal: i32,
    /// Current Delta-T step size (`127..=24576`).
    pub step: i32,
    /// External ADC input sample for ADPCM recording mode.
    pub adc_input: i16,
    /// Whether ADPCM playback or recording is actively running.
    pub busy: bool,
    /// Most recent volume-scaled output sample.
    pub last_output: i16,

    /// Internal sample RAM (power-of-two size, up to 256 KiB).
    pub ram: Vec<u8>,
}

impl Default for AdpcmEngine {
    fn default() -> Self {
        Self::new(DEFAULT_ADPCM_RAM_SIZE)
    }
}

impl AdpcmEngine {
    /// Create a new ADPCM engine with `ram_size` bytes of zeroed sample RAM.
    ///
    /// `ram_size` is clamped to `[1024, 262_144]` and rounded up to a power of two.
    pub fn new(ram_size: usize) -> Self {
        let clamped = ram_size.clamp(1024, DEFAULT_ADPCM_RAM_SIZE);
        let size = clamped.next_power_of_two().min(DEFAULT_ADPCM_RAM_SIZE);
        Self {
            ctrl1: 0,
            ctrl2: 0,
            start_addr: 0,
            stop_addr: 0,
            prescale: 0,
            delta_n: 0,
            level: 0,
            current_addr: 0,
            nibble_low: false,
            rec_byte_latch: 0,
            cpu_data_byte: 0,
            cpu_data_valid: false,
            read_dummy_count: 0,
            read_latch: 0,
            phase_accum: 0,
            signal: 0,
            prev_signal: 0,
            step: ADPCM_STEP_MIN,
            adc_input: 0,
            busy: false,
            last_output: 0,
            ram: vec![0u8; size],
        }
    }

    /// Reset ADPCM control and synthesis state, clearing sample RAM to zero.
    pub fn reset(&mut self) {
        let ram_len = self.ram.len();
        *self = Self::new(ram_len);
    }

    /// Byte-address bit shift for `start_addr` / `stop_addr`:
    /// - `64K` mode (`ctrl2` bit 2 = 1): shift 0 (1 byte per register unit, 64 KiB range)
    /// - `256K` / ROM mode (`ctrl2` bit 2 = 0): shift 2 (4 bytes per register unit, 256 KiB range)
    #[inline]
    pub const fn addr_shift(&self) -> u32 {
        if (self.ctrl2 & 0x04) != 0 && (self.ctrl2 & 0x02) == 0 {
            0
        } else {
            2
        }
    }

    /// Compute the effective byte start address in RAM.
    #[inline]
    pub const fn start_byte_addr(&self) -> u32 {
        (self.start_addr as u32) << self.addr_shift()
    }

    /// Compute the effective inclusive byte stop address in RAM.
    #[inline]
    pub const fn stop_byte_addr(&self) -> u32 {
        let shift = self.addr_shift();
        ((self.stop_addr as u32) << shift) | ((1u32 << shift) - 1)
    }

    #[inline]
    fn ram_mask(&self) -> usize {
        self.ram.len().saturating_sub(1)
    }

    #[inline]
    pub const fn is_busy(&self) -> bool {
        self.busy
    }

    /// Handle write to `$07` (ADPCM Control 1). Returns any status flag bits (`FLAG_BRDY`) to raise.
    pub fn write_ctrl1(&mut self, val: u8) -> u8 {
        self.ctrl1 = val;
        if (val & 0x01) != 0 {
            // Bit 0: RESET — halt engine and reset codec state cleanly.
            self.ctrl1 &= !0x81;
            self.busy = false;
            self.signal = 0;
            self.prev_signal = 0;
            self.step = ADPCM_STEP_MIN;
            self.phase_accum = 0;
            self.nibble_low = false;
            self.cpu_data_valid = false;
            self.last_output = 0;
            return 0;
        }

        let start = (val & 0x80) != 0;
        let rec = (val & 0x40) != 0;
        let mem_data = (val & 0x20) != 0;

        self.current_addr = self.start_byte_addr();
        self.nibble_low = false;
        self.rec_byte_latch = 0;
        self.read_dummy_count = 2;
        self.read_latch = 0;
        self.phase_accum = 0;
        self.signal = 0;
        self.prev_signal = 0;
        self.step = ADPCM_STEP_MIN;

        if start {
            self.busy = true;
            if !mem_data && !rec {
                // CPU-driven playback needs an initial byte via $0F.
                self.cpu_data_valid = false;
                return FLAG_BRDY;
            }
            0
        } else {
            self.busy = false;
            self.last_output = 0;
            if mem_data && rec {
                // External RAM write mode: immediately ready for CPU writes to $0F.
                FLAG_BRDY
            } else {
                0
            }
        }
    }

    /// Handle write to `$08` lower nibble (`ctrl2`).
    pub fn write_ctrl2(&mut self, val: u8) {
        self.ctrl2 = val & 0x0F;
    }

    pub fn write_start_lo(&mut self, val: u8) {
        self.start_addr = (self.start_addr & 0xFF00) | u16::from(val);
        if !self.busy {
            self.current_addr = self.start_byte_addr();
            self.read_dummy_count = 2;
        }
    }

    pub fn write_start_hi(&mut self, val: u8) {
        self.start_addr = (self.start_addr & 0x00FF) | (u16::from(val) << 8);
        if !self.busy {
            self.current_addr = self.start_byte_addr();
            self.read_dummy_count = 2;
        }
    }

    pub fn write_stop_lo(&mut self, val: u8) {
        self.stop_addr = (self.stop_addr & 0xFF00) | u16::from(val);
    }

    pub fn write_stop_hi(&mut self, val: u8) {
        self.stop_addr = (self.stop_addr & 0x00FF) | (u16::from(val) << 8);
    }

    pub fn write_prescale_lo(&mut self, val: u8) {
        self.prescale = (self.prescale & 0x0700) | u16::from(val);
    }

    pub fn write_prescale_hi(&mut self, val: u8) {
        self.prescale = (self.prescale & 0x00FF) | (u16::from(val & 0x07) << 8);
    }

    pub fn write_delta_n_lo(&mut self, val: u8) {
        self.delta_n = (self.delta_n & 0xFF00) | u16::from(val);
    }

    pub fn write_delta_n_hi(&mut self, val: u8) {
        self.delta_n = (self.delta_n & 0x00FF) | (u16::from(val) << 8);
    }

    pub fn write_level(&mut self, val: u8) {
        self.level = val;
    }

    /// Write a byte to register `$0F` (ADPCM Data).
    ///
    /// Returns any status flags (`FLAG_BRDY`, `FLAG_EOS`) raised by the access.
    pub fn write_data_reg(&mut self, val: u8) -> u8 {
        let start = (self.ctrl1 & 0x80) != 0;
        let rec = (self.ctrl1 & 0x40) != 0;
        let mem_data = (self.ctrl1 & 0x20) != 0;

        if !start && mem_data && rec {
            // External RAM write via $0F (ignored if ROM mode bit 1 in ctrl2 is set).
            if (self.ctrl2 & 0x02) == 0 && !self.ram.is_empty() {
                let idx = (self.current_addr as usize) & self.ram_mask();
                self.ram[idx] = val;
            }
            let stop = self.stop_byte_addr();
            let mut flags = FLAG_BRDY;
            if self.current_addr >= stop {
                flags |= FLAG_EOS;
                self.current_addr = self.start_byte_addr();
            } else {
                self.current_addr = self.current_addr.wrapping_add(1);
            }
            return flags;
        }

        if start && !mem_data && !rec {
            // CPU-driven ADPCM playback feed.
            self.cpu_data_byte = val;
            self.cpu_data_valid = true;
            return 0;
        }

        0
    }

    /// Read a byte from register `$0F` (ADPCM Data).
    ///
    /// Returns `(byte, status_flags)`. External RAM read mode (`$07 = 0x20`) implements
    /// the Y8950 2-byte dummy read prefetch pipeline.
    pub fn read_data_reg(&mut self) -> (u8, u8) {
        let start = (self.ctrl1 & 0x80) != 0;
        let rec = (self.ctrl1 & 0x40) != 0;
        let mem_data = (self.ctrl1 & 0x20) != 0;

        if !start && mem_data && !rec {
            if self.read_dummy_count > 0 {
                self.read_dummy_count -= 1;
                return (self.read_latch, FLAG_BRDY);
            }
            let byte = if self.ram.is_empty() {
                0
            } else {
                let idx = (self.current_addr as usize) & self.ram_mask();
                self.ram[idx]
            };
            self.read_latch = byte;
            let stop = self.stop_byte_addr();
            let mut flags = FLAG_BRDY;
            if self.current_addr >= stop {
                flags |= FLAG_EOS;
                self.current_addr = self.start_byte_addr();
            } else {
                self.current_addr = self.current_addr.wrapping_add(1);
            }
            return (byte, flags);
        }

        if start && !mem_data && rec {
            // CPU-driven recording data read.
            return (self.cpu_data_byte, 0);
        }

        (self.read_latch, 0)
    }

    /// Return current PCM data byte (`$1A` read: upper 8 bits of decoded signal).
    #[inline]
    pub const fn pcm_data_byte(&self) -> u8 {
        ((self.signal >> 8) & 0xFF) as u8
    }

    /// Advance the ADPCM engine by one FM sample clock (`~49,716 Hz`).
    ///
    /// Returns `(signed_output_sample, status_flags_to_raise)`.
    pub fn clock_sample(&mut self) -> (i16, u8) {
        if !self.busy {
            self.last_output = 0;
            return (0, 0);
        }

        let rec = (self.ctrl1 & 0x40) != 0;
        let mem_data = (self.ctrl1 & 0x20) != 0;
        let repeat = (self.ctrl1 & 0x10) != 0;
        let sp_off = (self.ctrl1 & 0x08) != 0;

        let mut flags = 0u8;
        self.phase_accum = self.phase_accum.wrapping_add(u32::from(self.delta_n));

        while self.phase_accum >= 0x1_0000 {
            self.phase_accum -= 0x1_0000;
            self.prev_signal = self.signal;

            if rec {
                // Recording: encode external ADC input into 4-bit ADPCM nibble.
                let nibble = encode_sample(self.adc_input, &mut self.signal, &mut self.step);
                if mem_data {
                    if !self.nibble_low {
                        self.rec_byte_latch = nibble << 4;
                        self.nibble_low = true;
                    } else {
                        let packed = self.rec_byte_latch | (nibble & 0x0F);
                        if (self.ctrl2 & 0x02) == 0 && !self.ram.is_empty() {
                            let idx = (self.current_addr as usize) & self.ram_mask();
                            self.ram[idx] = packed;
                        }
                        self.nibble_low = false;
                        if self.current_addr >= self.stop_byte_addr() {
                            flags |= FLAG_EOS;
                            if repeat {
                                self.current_addr = self.start_byte_addr();
                                self.signal = 0;
                                self.prev_signal = 0;
                                self.step = ADPCM_STEP_MIN;
                            } else {
                                self.busy = false;
                                self.ctrl1 &= !0x80;
                                break;
                            }
                        } else {
                            self.current_addr = self.current_addr.wrapping_add(1);
                        }
                    }
                } else if !self.nibble_low {
                    self.rec_byte_latch = nibble << 4;
                    self.nibble_low = true;
                } else {
                    self.cpu_data_byte = self.rec_byte_latch | (nibble & 0x0F);
                    self.nibble_low = false;
                    flags |= FLAG_BRDY;
                }
            } else if mem_data {
                // Playback from internal ADPCM sample RAM.
                let byte = if self.ram.is_empty() {
                    0
                } else {
                    let idx = (self.current_addr as usize) & self.ram_mask();
                    self.ram[idx]
                };
                let nibble = if !self.nibble_low {
                    self.nibble_low = true;
                    (byte >> 4) & 0x0F
                } else {
                    self.nibble_low = false;
                    let n = byte & 0x0F;
                    let _ = decode_nibble(n, &mut self.signal, &mut self.step);
                    if self.current_addr >= self.stop_byte_addr() {
                        flags |= FLAG_EOS;
                        if repeat {
                            self.current_addr = self.start_byte_addr();
                            self.signal = 0;
                            self.prev_signal = 0;
                            self.step = ADPCM_STEP_MIN;
                        } else {
                            self.busy = false;
                            self.ctrl1 &= !0x80;
                            break;
                        }
                    } else {
                        self.current_addr = self.current_addr.wrapping_add(1);
                    }
                    continue;
                };
                let _ = decode_nibble(nibble, &mut self.signal, &mut self.step);
            } else if self.cpu_data_valid {
                // CPU-driven ADPCM playback via $0F.
                let nibble = if !self.nibble_low {
                    self.nibble_low = true;
                    (self.cpu_data_byte >> 4) & 0x0F
                } else {
                    self.nibble_low = false;
                    self.cpu_data_valid = false;
                    flags |= FLAG_BRDY;
                    self.cpu_data_byte & 0x0F
                };
                let _ = decode_nibble(nibble, &mut self.signal, &mut self.step);
            }
        }

        if sp_off || rec {
            self.last_output = 0;
            return (0, flags);
        }

        // Exact 16-bit integer linear interpolation between previous and current ADPCM sample.
        // Widen to i64 so full-scale -32768 <-> +32767 swings (|delta| <= 65535) * frac (<= 65535)
        // never overflow i32 in debug or release builds.
        let frac = i64::from(self.phase_accum & 0xFFFF);
        let prev = i64::from(self.prev_signal);
        let curr = i64::from(self.signal);
        let interp = prev + (((curr - prev) * frac) >> 16);
        let scaled = ((interp * i64::from(self.level)) >> 9).clamp(-32_768, 32_767) as i16;
        self.last_output = scaled;
        (scaled, flags)
    }
}
