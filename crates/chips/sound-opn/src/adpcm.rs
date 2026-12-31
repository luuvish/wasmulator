// SPDX-License-Identifier: MIT
//! Clean-room Yamaha OPN Delta-T ADPCM-B engines:
//! - [`AdpcmB`]: YM2608 (OPNA) 4-bit Delta-T ADPCM-B with 256 KiB external DRAM (Port 1 `$00..=$0F`)
//! - [`Ym2610AdpcmB`]: YM2610 (OPNB) 4-bit Delta-T ADPCM-B streaming zero-copy from external
//!   24-bit V-ROM via [`AdpcmRomRead`] (Port 0 `$10..=$1B`, 256-byte address units)
//!
//! Pure `#![no_std]` (`alloc` for 256 KiB RAM only on YM2608), `#![forbid(unsafe_code)]`,
//! zero `dyn`, deterministic integer arithmetic, and zero heap allocations during sample generation.

use alloc::vec;
use alloc::vec::Vec;

/// Zero-copy external V-ROM byte reader for YM2610 ADPCM-A and ADPCM-B streaming.
///
/// Uses monomorphized static dispatch (zero `dyn`, zero heap allocation) so systems such as
/// Neo Geo (`sys-neogeo`) can stream `>64 MiB` V-ROMs directly through a 64 KiB `BlockStorage`
/// LRU cache without copying sample ROMs into the sound chip or SaveStates.
pub trait AdpcmRomRead {
    /// Read one byte from 24-bit V-ROM byte address `addr`.
    fn read_byte(&mut self, addr: u32) -> u8;
}

/// Null V-ROM reader returning `0x00` for every address (used by [`crate::OpnChip::step_sample`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct NoAdpcmRom;

impl AdpcmRomRead for NoAdpcmRom {
    #[inline]
    fn read_byte(&mut self, _addr: u32) -> u8 {
        0
    }
}

impl AdpcmRomRead for () {
    #[inline]
    fn read_byte(&mut self, _addr: u32) -> u8 {
        0
    }
}

impl AdpcmRomRead for &[u8] {
    #[inline]
    fn read_byte(&mut self, addr: u32) -> u8 {
        self.get(addr as usize).copied().unwrap_or(0)
    }
}

impl<T: AdpcmRomRead> AdpcmRomRead for &mut T {
    #[inline]
    fn read_byte(&mut self, addr: u32) -> u8 {
        (**self).read_byte(addr)
    }
}

/// Full YM2608 external ADPCM-B DRAM capacity: 256 KiB (`262,144` bytes).
pub const ADPCM_RAM_SIZE: usize = 256 * 1024;

/// Minimum Yamaha Delta-T ADPCM quantizer step size.
pub const ADPCM_STEP_MIN: i32 = 127;

/// Maximum Yamaha Delta-T ADPCM quantizer step size.
pub const ADPCM_STEP_MAX: i32 = 24_576;

/// Yamaha Delta-T step-size adaptation scale factors in 1/64 fixed-point:
/// `[0.89, 0.89, 0.89, 0.89, 1.20, 1.59, 2.00, 2.39]`.
pub const STEP_SCALE: [i32; 8] = [57, 57, 57, 57, 77, 102, 128, 153];

/// Extended status flag bit 2: End of Sample (`EOS`).
pub const FLAG_EOS: u8 = 0x04;
/// Extended status flag bit 3: Buffer Ready (`BRDY`).
pub const FLAG_BRDY: u8 = 0x08;
/// Extended status flag bit 4: Zero / Limit address reached (`ZERO`).
pub const FLAG_ZERO: u8 = 0x10;

/// Decode a single 4-bit Yamaha Delta-T ADPCM nibble against `(signal, step)`.
///
/// Updates `signal` (`-32768..=32767`) and `step` (`127..=24576`) in place and returns
/// the newly decoded signed 16-bit PCM sample.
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

/// Encode a single signed 16-bit PCM sample into a 4-bit Yamaha Delta-T ADPCM nibble.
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

/// YM2608 4-bit Delta-T ADPCM-B playback, recording, and 256 KiB external DRAM state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdpcmB {
    /// Port 1 `$00`: Control 1 (`START, REC, MEM_DATA, REPEAT, SP_OFF, -, -, RESET`).
    pub ctrl1: u8,
    /// Port 1 `$01`: Control 2 (`L, R, -, -, SAMPLE, DA/AD, ROM, RAM_TYPE`).
    pub ctrl2: u8,
    /// Port 1 `$02/$03`: 16-bit Start Address register.
    pub start_addr: u16,
    /// Port 1 `$04/$05`: 16-bit Stop Address register.
    pub stop_addr: u16,
    /// Port 1 `$06/$07`: 11-bit ADC/recording prescaler.
    pub prescale: u16,
    /// Port 1 `$09/$0A`: 16-bit Delta-N pitch increment (`freq = delta_n / 65536 * Fs`).
    pub delta_n: u16,
    /// Port 1 `$0B`: 8-bit linear volume level (`0` = silent, `255` = max).
    pub level: u8,
    /// Port 1 `$0C/$0D`: 16-bit Limit Address register (defaults to `0xFFFF`).
    pub limit_addr: u16,

    /// Current byte cursor inside external DRAM (`0..262144`).
    pub current_addr: u32,
    /// Next nibble selector (`false` = high nibble `7..4`, `true` = low nibble `3..0`).
    pub nibble_low: bool,
    /// Temporary byte latch for packing recorded high/low nibbles.
    pub rec_byte_latch: u8,
    /// Pending CPU-driven playback/record data byte (`$08` when `MEM_DATA == 0`).
    pub cpu_data_byte: u8,
    /// True when `cpu_data_byte` holds unconsumed CPU-fed playback data.
    pub cpu_data_valid: bool,
    /// Remaining dummy prefetch reads in external DRAM read mode (`$00 = 0x20`, starts at 2).
    pub read_dummy_count: u8,
    /// Last latched DRAM read byte.
    pub read_latch: u8,

    /// 16-bit Delta-N fractional phase accumulator (`0..65536`).
    pub phase_accum: u32,
    /// Current decoded 16-bit signed ADPCM sample (`-32768..=32767`).
    pub signal: i32,
    /// Previous decoded 16-bit signed ADPCM sample for linear interpolation.
    pub prev_signal: i32,
    /// Current Delta-T quantizer step size (`127..=24576`).
    pub step: i32,
    /// External ADC input sample for ADPCM recording mode.
    pub adc_input: i16,
    /// True while ADPCM playback or recording is actively running (`PCM_BSY` bit 5).
    pub busy: bool,
    /// Most recent volume-scaled stereo output `(L, R)`.
    pub last_output: (i16, i16),

    /// 256 KiB external ADPCM-B DRAM (allocated only for `OpnVariant::Ym2608`).
    pub ram: Vec<u8>,
}

impl Default for AdpcmB {
    fn default() -> Self {
        Self::new()
    }
}

impl AdpcmB {
    /// Create a fresh YM2608 ADPCM-B engine with zeroed 256 KiB external DRAM.
    pub fn new() -> Self {
        Self {
            ctrl1: 0,
            ctrl2: 0xC0, // Default L+R enabled, ×1-bit DRAM mode
            start_addr: 0,
            stop_addr: 0,
            prescale: 0,
            delta_n: 0,
            level: 0,
            limit_addr: 0xFFFF,
            current_addr: 0,
            nibble_low: false,
            rec_byte_latch: 0,
            cpu_data_byte: 0,
            cpu_data_valid: false,
            read_dummy_count: 2,
            read_latch: 0,
            phase_accum: 0,
            signal: 0,
            prev_signal: 0,
            step: ADPCM_STEP_MIN,
            adc_input: 0,
            busy: false,
            last_output: (0, 0),
            ram: vec![0u8; ADPCM_RAM_SIZE],
        }
    }

    /// Reset control state and clear all 256 KiB of external DRAM.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Ensure RAM is normalized to exact `ADPCM_RAM_SIZE` after loading a snapshot.
    pub fn normalize_ram(&mut self) {
        if self.ram.len() != ADPCM_RAM_SIZE {
            self.ram.resize(ADPCM_RAM_SIZE, 0);
        }
    }

    /// Byte-address shift for Start/Stop/Limit registers based on `$01` bit 0 (`RAM_TYPE`):
    /// - `RAM_TYPE == 0` (×1-bit DRAM): shift `2` (`4` bytes per register unit)
    /// - `RAM_TYPE == 1` (×8-bit DRAM/ROM, PC-8801MA 256 KiB): shift `5` (`32` bytes per unit)
    #[inline]
    pub const fn addr_shift(&self) -> u32 {
        if (self.ctrl2 & 0x01) != 0 {
            5
        } else {
            2
        }
    }

    /// Effective byte start address in external DRAM.
    #[inline]
    pub const fn start_byte_addr(&self) -> u32 {
        (self.start_addr as u32) << self.addr_shift()
    }

    /// Effective inclusive byte stop address in external DRAM.
    #[inline]
    pub const fn stop_byte_addr(&self) -> u32 {
        let shift = self.addr_shift();
        ((self.stop_addr as u32) << shift) | ((1u32 << shift) - 1)
    }

    /// Effective inclusive byte limit address in external DRAM.
    #[inline]
    pub const fn limit_byte_addr(&self) -> u32 {
        let shift = self.addr_shift();
        ((self.limit_addr as u32) << shift) | ((1u32 << shift) - 1)
    }

    #[inline]
    const fn ram_mask() -> usize {
        ADPCM_RAM_SIZE - 1
    }

    /// Return `true` while ADPCM playback or recording is active (`PCM_BSY`).
    #[inline]
    pub const fn is_busy(&self) -> bool {
        self.busy
    }

    /// Write Port 1 `$00` (Control 1). Returns any status flag bits (`FLAG_BRDY`) to raise.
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
            self.last_output = (0, 0);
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
                // CPU-driven playback waits for an initial data byte on `$08`.
                self.cpu_data_valid = false;
                return FLAG_BRDY;
            }
            0
        } else {
            self.busy = false;
            self.last_output = (0, 0);
            if mem_data && rec {
                // External DRAM write mode is immediately ready for `$08` writes.
                FLAG_BRDY
            } else {
                0
            }
        }
    }

    /// Write Port 1 `$01` (Control 2: L/R pan & memory organization).
    pub fn write_ctrl2(&mut self, val: u8) {
        let prev_ram_type = self.ctrl2 & 0x01;
        self.ctrl2 = val & 0xCF;
        if !self.busy && (self.ctrl2 & 0x01) != prev_ram_type {
            self.current_addr = self.start_byte_addr();
            self.read_dummy_count = 2;
        }
    }

    /// Write Port 1 `$02` (Start Address low byte).
    pub fn write_start_lo(&mut self, val: u8) {
        self.start_addr = (self.start_addr & 0xFF00) | u16::from(val);
        if !self.busy {
            self.current_addr = self.start_byte_addr();
            self.read_dummy_count = 2;
        }
    }

    /// Write Port 1 `$03` (Start Address high byte).
    pub fn write_start_hi(&mut self, val: u8) {
        self.start_addr = (self.start_addr & 0x00FF) | (u16::from(val) << 8);
        if !self.busy {
            self.current_addr = self.start_byte_addr();
            self.read_dummy_count = 2;
        }
    }

    /// Write Port 1 `$04` (Stop Address low byte).
    pub fn write_stop_lo(&mut self, val: u8) {
        self.stop_addr = (self.stop_addr & 0xFF00) | u16::from(val);
    }

    /// Write Port 1 `$05` (Stop Address high byte).
    pub fn write_stop_hi(&mut self, val: u8) {
        self.stop_addr = (self.stop_addr & 0x00FF) | (u16::from(val) << 8);
    }

    /// Write Port 1 `$06` (Prescale low byte).
    pub fn write_prescale_lo(&mut self, val: u8) {
        self.prescale = (self.prescale & 0x0700) | u16::from(val);
    }

    /// Write Port 1 `$07` (Prescale high bits).
    pub fn write_prescale_hi(&mut self, val: u8) {
        self.prescale = (self.prescale & 0x00FF) | (u16::from(val & 0x07) << 8);
    }

    /// Write Port 1 `$09` (Delta-N low byte).
    pub fn write_delta_n_lo(&mut self, val: u8) {
        self.delta_n = (self.delta_n & 0xFF00) | u16::from(val);
    }

    /// Write Port 1 `$0A` (Delta-N high byte).
    pub fn write_delta_n_hi(&mut self, val: u8) {
        self.delta_n = (self.delta_n & 0x00FF) | (u16::from(val) << 8);
    }

    /// Write Port 1 `$0B` (Level control).
    pub fn write_level(&mut self, val: u8) {
        self.level = val;
    }

    /// Write Port 1 `$0C` (Limit Address low byte).
    pub fn write_limit_lo(&mut self, val: u8) {
        self.limit_addr = (self.limit_addr & 0xFF00) | u16::from(val);
    }

    /// Write Port 1 `$0D` (Limit Address high byte).
    pub fn write_limit_hi(&mut self, val: u8) {
        self.limit_addr = (self.limit_addr & 0x00FF) | (u16::from(val) << 8);
    }

    #[inline]
    fn advance_addr(&mut self) -> (bool, bool) {
        let hit_stop = self.current_addr == self.stop_byte_addr();
        let hit_limit = self.current_addr == self.limit_byte_addr();
        if hit_limit {
            self.current_addr = 0;
        } else {
            self.current_addr = (self.current_addr.wrapping_add(1)) & (Self::ram_mask() as u32);
        }
        (hit_stop, hit_limit)
    }

    /// Write Port 1 `$08` (ADPCM Data).
    ///
    /// Returns extended status flag bits (`FLAG_BRDY`, `FLAG_EOS`, `FLAG_ZERO`) raised.
    pub fn write_data_reg(&mut self, val: u8) -> u8 {
        let start = (self.ctrl1 & 0x80) != 0;
        let rec = (self.ctrl1 & 0x40) != 0;
        let mem_data = (self.ctrl1 & 0x20) != 0;

        if !start && mem_data && rec {
            // External DRAM write via `$08` (ignored when ROM mode bit 1 is set).
            if (self.ctrl2 & 0x02) == 0 && self.ram.len() == ADPCM_RAM_SIZE {
                let idx = (self.current_addr as usize) & Self::ram_mask();
                self.ram[idx] = val;
            }
            let (hit_stop, hit_limit) = self.advance_addr();
            let mut flags = FLAG_BRDY;
            if hit_limit {
                flags |= FLAG_ZERO;
            }
            if hit_stop {
                flags |= FLAG_EOS;
                self.current_addr = self.start_byte_addr();
            }
            return flags;
        }

        if start && !mem_data && !rec {
            // CPU-driven playback feed.
            self.cpu_data_byte = val;
            self.cpu_data_valid = true;
            return 0;
        }

        0
    }

    /// Read Port 1 `$08` (ADPCM Data).
    ///
    /// Returns `(byte, status_flags)`. External DRAM read mode (`$00 = 0x20`) implements
    /// the YM2608 2-byte dummy read prefetch pipeline.
    pub fn read_data_reg(&mut self) -> (u8, u8) {
        let start = (self.ctrl1 & 0x80) != 0;
        let rec = (self.ctrl1 & 0x40) != 0;
        let mem_data = (self.ctrl1 & 0x20) != 0;

        if !start && mem_data && !rec {
            if self.read_dummy_count > 0 {
                self.read_dummy_count -= 1;
                return (self.read_latch, FLAG_BRDY);
            }
            let byte = if self.ram.len() == ADPCM_RAM_SIZE {
                let idx = (self.current_addr as usize) & Self::ram_mask();
                self.ram[idx]
            } else {
                0
            };
            self.read_latch = byte;
            let (hit_stop, hit_limit) = self.advance_addr();
            let mut flags = FLAG_BRDY;
            if hit_limit {
                flags |= FLAG_ZERO;
            }
            if hit_stop {
                flags |= FLAG_EOS;
                self.current_addr = self.start_byte_addr();
            }
            return (byte, flags);
        }

        if start && !mem_data && rec {
            return (self.cpu_data_byte, 0);
        }

        (self.read_latch, 0)
    }

    /// Return current decoded upper PCM byte (`$0F` read).
    #[inline]
    pub const fn pcm_data_byte(&self) -> u8 {
        ((self.signal >> 8) & 0xFF) as u8
    }

    /// Advance the ADPCM-B engine by one FM sample clock (`55,467 Hz` @ 7.9872 MHz).
    ///
    /// Returns `((left_i16, right_i16), status_flags_to_raise)`.
    pub fn clock_sample(&mut self) -> ((i16, i16), u8) {
        if !self.busy {
            self.last_output = (0, 0);
            return ((0, 0), 0);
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
                let nibble = encode_sample(self.adc_input, &mut self.signal, &mut self.step);
                if mem_data {
                    if !self.nibble_low {
                        self.rec_byte_latch = nibble << 4;
                        self.nibble_low = true;
                    } else {
                        let packed = self.rec_byte_latch | (nibble & 0x0F);
                        if (self.ctrl2 & 0x02) == 0 && self.ram.len() == ADPCM_RAM_SIZE {
                            let idx = (self.current_addr as usize) & Self::ram_mask();
                            self.ram[idx] = packed;
                        }
                        self.nibble_low = false;
                        let (hit_stop, hit_limit) = self.advance_addr();
                        if hit_limit {
                            flags |= FLAG_ZERO;
                        }
                        if hit_stop {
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
                let byte = if self.ram.len() == ADPCM_RAM_SIZE {
                    let idx = (self.current_addr as usize) & Self::ram_mask();
                    self.ram[idx]
                } else {
                    0
                };
                if !self.nibble_low {
                    self.nibble_low = true;
                    let nibble = (byte >> 4) & 0x0F;
                    let _ = decode_nibble(nibble, &mut self.signal, &mut self.step);
                } else {
                    self.nibble_low = false;
                    let nibble = byte & 0x0F;
                    let _ = decode_nibble(nibble, &mut self.signal, &mut self.step);
                    let (hit_stop, hit_limit) = self.advance_addr();
                    if hit_limit {
                        flags |= FLAG_ZERO;
                    }
                    if hit_stop {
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
                    }
                }
            } else if self.cpu_data_valid {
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
            self.last_output = (0, 0);
            return ((0, 0), flags);
        }

        // Exact 16-bit integer linear interpolation between `prev_signal` and `signal`.
        let frac = i64::from(self.phase_accum & 0xFFFF);
        let prev = i64::from(self.prev_signal);
        let curr = i64::from(self.signal);
        let interp = prev + (((curr - prev) * frac) >> 16);
        let scaled = ((interp * i64::from(self.level)) >> 8).clamp(-32_768, 32_767) as i16;

        let left = if (self.ctrl2 & 0x80) != 0 { scaled } else { 0 };
        let right = if (self.ctrl2 & 0x40) != 0 { scaled } else { 0 };
        self.last_output = (left, right);
        ((left, right), flags)
    }
}

/// Compact zero-allocation YM2610 (OPNB) 1-channel Delta-T ADPCM-B streaming engine.
///
/// Implements YM2610 Port 0 registers `$10..=$1B` reading directly from an external 24-bit
/// V-ROM via [`AdpcmRomRead`] (never embeds V-ROM bytes in snapshots):
/// - `$10`: Control (`bit 7 = START`, `bit 4 = REPEAT`, `bit 0 = RESET`)
/// - `$11`: Stereo Pan (`bit 7 = Left`, `bit 6 = Right`)
/// - `$12/$13`: 16-bit Start Address (`start_addr << 8`, 256-byte units)
/// - `$14/$15`: 16-bit End Address (`(end_addr << 8) | 0xFF`, 256-byte units)
/// - `$19/$1A`: 16-bit Delta-N pitch increment (`freq = delta_n / 65536 * 55,555.56 Hz`)
/// - `$1B`: 8-bit linear volume level (`0` = silent, `255` = max)
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Ym2610AdpcmB {
    /// Port 0 `$10`: Control (`bit 7 = START`, `bit 4 = REPEAT`, `bit 0 = RESET`).
    pub ctrl: u8,
    /// Port 0 `$11` bit 7: Left stereo output enable.
    pub pan_left: bool,
    /// Port 0 `$11` bit 6: Right stereo output enable.
    pub pan_right: bool,
    /// Port 0 `$12/$13`: 16-bit Start Address in 256-byte units.
    pub start_addr: u16,
    /// Port 0 `$14/$15`: 16-bit End Address in 256-byte units.
    pub end_addr: u16,
    /// Port 0 `$19/$1A`: 16-bit Delta-N pitch increment.
    pub delta_n: u16,
    /// Port 0 `$1B`: 8-bit linear volume level (`0` = silent, `255` = max).
    pub level: u8,

    /// Current 24-bit byte cursor in external V-ROM (`0..=0xFF_FFFF`).
    pub current_addr: u32,
    /// Latched V-ROM byte holding high (`7..4`) and low (`3..0`) nibbles.
    pub byte_latch: u8,
    /// Next nibble selector (`false` = high nibble `7..4`, `true` = low nibble `3..0`).
    pub nibble_low: bool,
    /// 16-bit fractional Delta-N phase accumulator (`0..65536`).
    pub phase_accum: u32,
    /// Current decoded 16-bit signed Delta-T sample (`-32768..=32767`).
    pub signal: i32,
    /// Previous decoded 16-bit signed sample for exact integer linear interpolation.
    pub prev_signal: i32,
    /// Current Delta-T quantizer step size (`127..=24576`).
    pub step: i32,
    /// True while playback is active.
    pub busy: bool,
    /// Most recent volume-scaled stereo output `(left, right)`.
    pub last_output: (i16, i16),
}

impl Default for Ym2610AdpcmB {
    fn default() -> Self {
        Self::new()
    }
}

impl Ym2610AdpcmB {
    /// Construct a fresh YM2610 ADPCM-B streaming engine in power-on reset state.
    pub const fn new() -> Self {
        Self {
            ctrl: 0,
            pan_left: false,
            pan_right: false,
            start_addr: 0,
            end_addr: 0,
            delta_n: 0,
            level: 0,
            current_addr: 0,
            byte_latch: 0,
            nibble_low: false,
            phase_accum: 0,
            signal: 0,
            prev_signal: 0,
            step: ADPCM_STEP_MIN,
            busy: false,
            last_output: (0, 0),
        }
    }

    /// Reset all control registers and decoder state to power-on defaults.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Effective 24-bit byte start address in V-ROM (`start_addr << 8`).
    #[inline]
    pub const fn start_byte_addr(&self) -> u32 {
        (self.start_addr as u32) << 8
    }

    /// Effective inclusive 24-bit byte end address in V-ROM (`(end_addr << 8) | 0xFF`).
    #[inline]
    pub const fn end_byte_addr(&self) -> u32 {
        ((self.end_addr as u32) << 8) | 0xFF
    }

    /// Return `true` while ADPCM-B playback is actively running.
    #[inline]
    pub const fn is_busy(&self) -> bool {
        self.busy
    }

    /// Write a YM2610 Port 0 ADPCM-B register (`$10..=$1B`).
    pub fn write_reg(&mut self, reg: u8, val: u8) {
        match reg {
            0x10 => {
                if (val & 0x01) != 0 {
                    // Bit 0: RESET — halt playback and reset codec state cleanly.
                    self.ctrl = 0;
                    self.busy = false;
                    self.signal = 0;
                    self.prev_signal = 0;
                    self.step = ADPCM_STEP_MIN;
                    self.phase_accum = 0;
                    self.byte_latch = 0;
                    self.nibble_low = false;
                    self.last_output = (0, 0);
                } else {
                    self.ctrl = val & 0x90;
                    if (val & 0x80) != 0 {
                        // Bit 7: START — begin playback from configured 24-bit start address.
                        self.current_addr = self.start_byte_addr();
                        self.byte_latch = 0;
                        self.nibble_low = false;
                        self.phase_accum = 0;
                        self.signal = 0;
                        self.prev_signal = 0;
                        self.step = ADPCM_STEP_MIN;
                        self.busy = true;
                    } else {
                        // Clearing START (bit 7 = 0) stops active playback immediately.
                        self.busy = false;
                        self.last_output = (0, 0);
                    }
                }
            }
            0x11 => {
                self.pan_left = (val & 0x80) != 0;
                self.pan_right = (val & 0x40) != 0;
            }
            0x12 => {
                self.start_addr = (self.start_addr & 0xFF00) | u16::from(val);
            }
            0x13 => {
                self.start_addr = (self.start_addr & 0x00FF) | (u16::from(val) << 8);
            }
            0x14 => {
                self.end_addr = (self.end_addr & 0xFF00) | u16::from(val);
            }
            0x15 => {
                self.end_addr = (self.end_addr & 0x00FF) | (u16::from(val) << 8);
            }
            0x19 => {
                self.delta_n = (self.delta_n & 0xFF00) | u16::from(val);
            }
            0x1A => {
                self.delta_n = (self.delta_n & 0x00FF) | (u16::from(val) << 8);
            }
            0x1B => {
                self.level = val;
            }
            _ => {}
        }
    }

    /// Advance YM2610 ADPCM-B by one FM sample clock (`55,555.56 Hz` @ `8 MHz`).
    ///
    /// Returns `((left_i16, right_i16), hit_eos)`.
    pub fn clock_sample(&mut self, rom: &mut impl AdpcmRomRead) -> ((i16, i16), bool) {
        if !self.busy {
            self.last_output = (0, 0);
            return ((0, 0), false);
        }

        let repeat = (self.ctrl & 0x10) != 0;
        let mut hit_eos = false;
        self.phase_accum = self.phase_accum.wrapping_add(u32::from(self.delta_n));

        while self.phase_accum >= 0x1_0000 {
            self.phase_accum -= 0x1_0000;
            self.prev_signal = self.signal;

            if !self.nibble_low {
                self.byte_latch = rom.read_byte(self.current_addr);
                self.nibble_low = true;
                let nibble = (self.byte_latch >> 4) & 0x0F;
                let _ = decode_nibble(nibble, &mut self.signal, &mut self.step);
            } else {
                self.nibble_low = false;
                let nibble = self.byte_latch & 0x0F;
                let _ = decode_nibble(nibble, &mut self.signal, &mut self.step);
                if self.current_addr == self.end_byte_addr() {
                    hit_eos = true;
                    if repeat {
                        self.current_addr = self.start_byte_addr();
                        self.signal = 0;
                        self.prev_signal = 0;
                        self.step = ADPCM_STEP_MIN;
                    } else {
                        self.busy = false;
                        self.ctrl &= !0x80;
                        break;
                    }
                } else {
                    self.current_addr = self.current_addr.wrapping_add(1) & 0x00FF_FFFF;
                }
            }
        }

        // Exact 16-bit integer linear interpolation between `prev_signal` and `signal`.
        let frac = i64::from(self.phase_accum & 0xFFFF);
        let prev = i64::from(self.prev_signal);
        let curr = i64::from(self.signal);
        let interp = prev + (((curr - prev) * frac) >> 16);
        let scaled = ((interp * i64::from(self.level)) >> 8).clamp(-32_768, 32_767) as i16;

        let left = if self.pan_left { scaled } else { 0 };
        let right = if self.pan_right { scaled } else { 0 };
        self.last_output = (left, right);
        ((left, right), hit_eos)
    }
}
