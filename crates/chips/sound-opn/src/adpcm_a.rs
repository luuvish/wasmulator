// SPDX-License-Identifier: MIT
//! Clean-room Yamaha YM2610 (OPNB) 6-channel fixed-rate `18.5185 kHz` ADPCM-A engine.
//!
//! Implements YM2610 Port 1 registers `$00..=$2F`:
//! - `$00`: Key-On (`bit 7 = 0`) / Key-Off Dump (`bit 7 = 1`) for channels `0..=5` (`bits 5..0`)
//! - `$01`: 6-bit Master Total Level (`ATL`, `bits 5..0`: `63` = `0 dB` loudest, `0` = silent)
//! - `$08..=$0D`: Per-channel stereo pan (`bit 7 = L`, `bit 6 = R`) and 5-bit Channel Level
//!   (`IL`, `bits 4..0`: `31` = `0 dB` loudest, `0` = `-23.25 dB`)
//! - `$10..=$15` / `$18..=$1D`: 16-bit Start Address (`start_addr << 8`, 256-byte units)
//! - `$20..=$25` / `$28..=$2D`: 16-bit End Address (`(end_addr << 8) | 0xFF`, 256-byte units)
//!
//! Hardware addressing wraps the 20-bit byte offset within each 1 MiB bank while preserving
//! the upper 4 bank bits (`bits 23..20`) of the 24-bit V-ROM address space.
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn`, and zero heap allocations.

use crate::adpcm::AdpcmRomRead;
use crate::tables::atten_to_linear_12;

/// Number of YM2610 ADPCM-A sample playback channels.
pub const ADPCM_A_CHANNEL_COUNT: usize = 6;

/// Minimum signed 12-bit ADPCM-A accumulator value (`-2048`).
pub const ADPCM_A_ACC_MIN: i32 = -2048;

/// Maximum signed 12-bit ADPCM-A accumulator value (`+2047`).
pub const ADPCM_A_ACC_MAX: i32 = 2047;

/// Yamaha YM2610 ADPCM-A 49-entry quantization step size table (`16..=1552`, ~`16 * 1.1^n`).
#[rustfmt::skip]
pub const ADPCM_A_STEP_TABLE: [i32; 49] = [
      16,   17,   19,   21,   23,   25,   28,   31,
      34,   37,   41,   45,   50,   55,   60,   66,
      73,   80,   88,   97,  107,  118,  130,  143,
     157,  173,  190,  209,  230,  253,  279,  307,
     337,  371,  408,  449,  494,  544,  598,  658,
     724,  796,  876,  963, 1060, 1166, 1282, 1411,
    1552,
];

/// Yamaha YM2610 ADPCM-A step-index adjustment table indexed by 3-bit nibble magnitude (`0..=7`).
pub const ADPCM_A_STEP_INC: [i8; 8] = [-1, -1, -1, -1, 2, 5, 7, 9];

/// Decode a single 4-bit YM2610 ADPCM-A nibble against `(accumulator, step_index)`.
///
/// Updates `accumulator` (wrapping signed 12-bit `-2048..=2047`, matching YM2610 silicon) and
/// `step_index` (clamped to `0..=48`) in place, returning the newly decoded 12-bit signed sample.
#[inline]
pub fn decode_adpcm_a_nibble(nibble: u8, accumulator: &mut i32, step_index: &mut u8) -> i16 {
    let mag = usize::from(nibble & 0x07);
    let idx = usize::from((*step_index).min(48));
    let step = ADPCM_A_STEP_TABLE[idx];
    let delta = ((2 * (mag as i32) + 1) * step) >> 3;
    let next = if (nibble & 0x08) != 0 {
        accumulator.wrapping_sub(delta)
    } else {
        accumulator.wrapping_add(delta)
    };
    *accumulator = (next << 20) >> 20;
    let next_idx = (idx as i32 + i32::from(ADPCM_A_STEP_INC[mag])).clamp(0, 48) as u8;
    *step_index = next_idx;
    *accumulator as i16
}

/// Encode a signed 12-bit PCM sample (`-2048..=2047`) into a 4-bit YM2610 ADPCM-A nibble.
#[inline]
pub fn encode_adpcm_a_sample(input: i16, accumulator: &mut i32, step_index: &mut u8) -> u8 {
    let target = i32::from(input).clamp(ADPCM_A_ACC_MIN, ADPCM_A_ACC_MAX);
    let diff = target - *accumulator;
    let sign = if diff < 0 { 0x08u8 } else { 0x00u8 };
    let abs_diff = diff.abs();
    let step = ADPCM_A_STEP_TABLE[usize::from((*step_index).min(48))];
    let mut mag = ((abs_diff * 4) / step).min(7) as u8;
    // Prevent wrapping past the 12-bit signed boundary while encoding.
    while mag > 0 {
        let delta = ((2 * i32::from(mag) + 1) * step) >> 3;
        let cand = if sign != 0 {
            *accumulator - delta
        } else {
            *accumulator + delta
        };
        if (ADPCM_A_ACC_MIN..=ADPCM_A_ACC_MAX).contains(&cand) {
            break;
        }
        mag -= 1;
    }
    let nibble = sign | mag;
    let _ = decode_adpcm_a_nibble(nibble, accumulator, step_index);
    nibble
}

/// State and parameters of a single YM2610 ADPCM-A playback channel.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdpcmAChannel {
    /// Left stereo pan enable (`$08..$0D` bit 7).
    pub pan_left: bool,
    /// Right stereo pan enable (`$08..$0D` bit 6).
    pub pan_right: bool,
    /// 5-bit channel volume level (`$08..$0D` bits `4..0`: `31` = `0 dB`, `0` = `-23.25 dB`).
    pub level: u8,
    /// 16-bit start address register in 256-byte units (`$10..$15` lo, `$18..$1D` hi).
    pub start_addr: u16,
    /// 16-bit end address register in 256-byte units (`$20..$25` lo, `$28..$2D` hi).
    pub end_addr: u16,

    /// True while this channel is actively decoding and playing from V-ROM.
    pub active: bool,
    /// Current 24-bit byte cursor inside external V-ROM (`0..=0xFF_FFFF`).
    pub current_addr: u32,
    /// Latched V-ROM byte holding both high (`7..4`) and low (`3..0`) nibbles.
    pub byte_latch: u8,
    /// Next nibble selector (`false` = high nibble `7..4`, `true` = low nibble `3..0`).
    pub nibble_low: bool,
    /// 12-bit signed wrapping ADPCM-A accumulator (`-2048..=2047`).
    pub accumulator: i32,
    /// 49-entry step-table index (`0..=48`).
    pub step_index: u8,
    /// Most recent attenuated signed channel output before stereo pan routing.
    pub last_output: i32,
}

impl Default for AdpcmAChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl AdpcmAChannel {
    /// Construct a silent ADPCM-A channel in power-on reset state.
    pub const fn new() -> Self {
        Self {
            pan_left: false,
            pan_right: false,
            level: 0,
            start_addr: 0,
            end_addr: 0,
            active: false,
            current_addr: 0,
            byte_latch: 0,
            nibble_low: false,
            accumulator: 0,
            step_index: 0,
            last_output: 0,
        }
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

    /// Start playback from `start_byte_addr()`, resetting decoder state cleanly.
    #[inline]
    pub fn key_on(&mut self) {
        self.active = true;
        self.current_addr = self.start_byte_addr();
        self.byte_latch = 0;
        self.nibble_low = false;
        self.accumulator = 0;
        self.step_index = 0;
        self.last_output = 0;
    }

    /// Immediately dump/halt playback (`$00` bit 7 = 1); does not assert EOS.
    #[inline]
    pub fn key_off(&mut self) {
        self.active = false;
        self.accumulator = 0;
        self.last_output = 0;
    }
}

/// Complete 6-channel Yamaha YM2610 ADPCM-A sample engine (zero heap allocations).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdpcmA {
    /// 6-bit Master Total Level (`$01` bits `5..0`: `63` = `0 dB` max, `0` = silent).
    pub total_level: u8,
    /// Six independent 4-bit ADPCM-A sample playback channels (`0..=5`).
    pub channels: [AdpcmAChannel; ADPCM_A_CHANNEL_COUNT],
    /// 3-sample divider stepping ADPCM-A at `1/3` FM sample rate (`18.5185 kHz` @ `8 MHz`).
    pub clock_prescaler: u8,
    /// Most recent mixed stereo output `(left, right)`.
    pub last_mix: (i32, i32),
}

impl Default for AdpcmA {
    fn default() -> Self {
        Self::new()
    }
}

impl AdpcmA {
    /// Construct a new 6-channel YM2610 ADPCM-A engine in power-on reset state.
    pub const fn new() -> Self {
        Self {
            total_level: 0,
            channels: [AdpcmAChannel::new(); ADPCM_A_CHANNEL_COUNT],
            clock_prescaler: 0,
            last_mix: (0, 0),
        }
    }

    /// Reset all 6 channels, total level, and clock divider to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Write a YM2610 Port 1 ADPCM-A register (`$00..=$2F`).
    pub fn write_reg(&mut self, reg: u8, val: u8) {
        match reg {
            0x00 => {
                let dump = (val & 0x80) != 0;
                for (i, ch) in self.channels.iter_mut().enumerate() {
                    if (val & (1u8 << i)) != 0 {
                        if dump {
                            ch.key_off();
                        } else {
                            ch.key_on();
                        }
                    }
                }
            }
            0x01 => {
                self.total_level = val & 0x3F;
            }
            0x08..=0x0D => {
                let ch = &mut self.channels[usize::from(reg - 0x08)];
                ch.pan_left = (val & 0x80) != 0;
                ch.pan_right = (val & 0x40) != 0;
                ch.level = val & 0x1F;
            }
            0x10..=0x15 => {
                let ch = &mut self.channels[usize::from(reg - 0x10)];
                ch.start_addr = (ch.start_addr & 0xFF00) | u16::from(val);
            }
            0x18..=0x1D => {
                let ch = &mut self.channels[usize::from(reg - 0x18)];
                ch.start_addr = (ch.start_addr & 0x00FF) | (u16::from(val) << 8);
            }
            0x20..=0x25 => {
                let ch = &mut self.channels[usize::from(reg - 0x20)];
                ch.end_addr = (ch.end_addr & 0xFF00) | u16::from(val);
            }
            0x28..=0x2D => {
                let ch = &mut self.channels[usize::from(reg - 0x28)];
                ch.end_addr = (ch.end_addr & 0x00FF) | (u16::from(val) << 8);
            }
            _ => {}
        }
    }

    /// Advance ADPCM-A by one FM sample clock (`55,555.56 Hz` @ `8 MHz`).
    ///
    /// Decodes one 4-bit nibble per active channel every 3 FM samples (`18,518.52 Hz`) and
    /// holds the attenuated sample between ticks. Returns `((left, right), eos_flags)` where
    /// `eos_flags` bits `0..=5` report channels that reached their end address on this tick.
    pub fn step_fm_sample(&mut self, rom: &mut impl AdpcmRomRead) -> ((i32, i32), u8) {
        let tick = self.clock_prescaler == 0;
        self.clock_prescaler += 1;
        if self.clock_prescaler >= 3 {
            self.clock_prescaler = 0;
        }

        let mut mix_l: i32 = 0;
        let mut mix_r: i32 = 0;
        let mut eos_flags: u8 = 0;
        let master_atten = u32::from(63 - (self.total_level & 0x3F));

        for (idx, ch) in self.channels.iter_mut().enumerate() {
            if !ch.active {
                ch.last_output = 0;
                continue;
            }

            if tick {
                let nibble = if !ch.nibble_low {
                    ch.byte_latch = rom.read_byte(ch.current_addr);
                    ch.nibble_low = true;
                    (ch.byte_latch >> 4) & 0x0F
                } else {
                    ch.nibble_low = false;
                    let low = ch.byte_latch & 0x0F;
                    let end_off = ch.end_byte_addr() & 0x0F_FFFF;
                    let cur_off = ch.current_addr & 0x0F_FFFF;
                    if cur_off == end_off {
                        ch.active = false;
                        eos_flags |= 1u8 << idx;
                    } else {
                        // Hardware 1 MiB bank-boundary wrap: preserve upper 4 bank bits (23..20),
                        // wrap the lower 20-bit counter within the active 1 MiB bank.
                        let bank = ch.current_addr & 0xF0_0000;
                        let next_off = cur_off.wrapping_add(1) & 0x0F_FFFF;
                        ch.current_addr = bank | next_off;
                    }
                    low
                };
                let _ = decode_adpcm_a_nibble(nibble, &mut ch.accumulator, &mut ch.step_index);
            }

            let ch_atten = u32::from(31 - (ch.level & 0x1F));
            let total_atten_steps = master_atten + ch_atten;
            let out = if total_atten_steps >= 63 {
                0
            } else {
                // -0.75 dB/step -> 32 units/step in 4.8 log2 format; max ~±8164 at 0 dB.
                let gain = atten_to_linear_12(total_atten_steps << 5);
                (ch.accumulator * gain) >> 10
            };
            ch.last_output = out;

            if ch.pan_left {
                mix_l += out;
            }
            if ch.pan_right {
                mix_r += out;
            }
        }

        self.last_mix = (mix_l, mix_r);
        ((mix_l, mix_r), eos_flags)
    }
}
