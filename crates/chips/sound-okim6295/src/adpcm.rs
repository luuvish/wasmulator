// SPDX-License-Identifier: MIT
//! Clean-room Dialogic / OKI MSM6295 4-bit ADPCM codec and volume attenuation tables.
//!
//! Pure integer fixed-point arithmetic (`#![no_std]`, `#![forbid(unsafe_code)]`) matching
//! the OKI MSM6295 hardware decoder:
//! - Exact 49-entry step-size quantizer table (`16..=1552`, `floor(16 * (11/10)^i)`).
//! - Exact 3-bit magnitude index-delta table (`[-1, -1, -1, -1, 2, 4, 6, 8]`).
//! - 12-bit signed clamped accumulator (`-2048..=+2047`).
//! - **MSB-nibble-first** byte packing (bits `7..4` decoded first, bits `3..0` decoded second),
//!   distinct from the LSB-first OKI MSM6258.
//! - Exact 10-step OKI MSM6295 attenuation table (`0x0..=0x8` from `0.0 dB` to `-24.0 dB`,
//!   `0x9..=0xF` muted).

/// Minimum 12-bit signed ADPCM accumulator output (`-2048`).
pub const OKIM6295_SIGNAL_MIN: i32 = -2048;

/// Maximum 12-bit signed ADPCM accumulator output (`+2047`).
pub const OKIM6295_SIGNAL_MAX: i32 = 2047;

/// Maximum valid index into [`OKIM6295_STEP_SIZES`] (`48`).
pub const OKIM6295_MAX_STEP_INDEX: u8 = 48;

/// Exact 49-entry OKI MSM6295 ADPCM quantizer step-size table:
/// `floor(16 * (11 / 10)^i)` for `i = 0..=48`.
#[rustfmt::skip]
pub const OKIM6295_STEP_SIZES: [i32; 49] = [
      16,   17,   19,   21,   23,   25,   28,   31,   34,   37,
      41,   45,   50,   55,   60,   66,   73,   80,   88,   97,
     107,  118,  130,  143,  157,  173,  190,  209,  230,  253,
     279,  307,  337,  371,  408,  449,  494,  544,  598,  658,
     724,  796,  876,  963, 1060, 1166, 1282, 1411, 1552,
];

/// OKI MSM6295 step-index delta table indexed by 3-bit nibble magnitude (`nibble & 0x07`).
pub const OKIM6295_INDEX_SHIFT: [i8; 8] = [-1, -1, -1, -1, 2, 4, 6, 8];

/// Fixed-point denominator for [`OKIM6295_VOLUME_TABLE`] (`32` = `0.0 dB` unity gain).
pub const OKIM6295_VOLUME_SCALE: i32 = 0x20;

/// Standard OKI MSM6295 4-bit volume attenuation weights in Q5 fixed-point (`32 = 0.0 dB`).
///
/// Matches the OKI MSM6295 datasheet attenuation steps:
/// - `0x0`: `32/32` (` 0.0 dB`)
/// - `0x1`: `22/32` (`-3.2 dB`)
/// - `0x2`: `16/32` (`-6.0 dB`)
/// - `0x3`: `11/32` (`-9.2 dB`)
/// - `0x4`: ` 8/32` (`-12.0 dB`)
/// - `0x5`: ` 6/32` (`-14.5 dB`)
/// - `0x6`: ` 4/32` (`-18.0 dB`)
/// - `0x7`: ` 3/32` (`-20.5 dB`)
/// - `0x8`: ` 2/32` (`-24.0 dB`)
/// - `0x9..=0xF`: `0/32` (muted)
pub const OKIM6295_VOLUME_TABLE: [i32; 16] = [
    0x20, 0x16, 0x10, 0x0B, 0x08, 0x06, 0x04, 0x03, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Decode a single 4-bit OKI MSM6295 ADPCM nibble against `(signal, step_index)`.
///
/// Uses exact hardware barrel-shifter delta evaluation:
/// `delta = (step >> 3) + b0*(step >> 2) + b1*(step >> 1) + b2*step`, negated when bit 3 is set.
/// Clamps `signal` to `[-2048, +2047]` and `step_index` to `0..=48`, returning the 12-bit signed
/// PCM sample.
#[inline]
pub fn decode_nibble(nibble: u8, signal: &mut i32, step_index: &mut u8) -> i16 {
    let idx = usize::from((*step_index).min(OKIM6295_MAX_STEP_INDEX));
    let step = OKIM6295_STEP_SIZES[idx];

    let mut delta = step >> 3;
    if (nibble & 0x01) != 0 {
        delta += step >> 2;
    }
    if (nibble & 0x02) != 0 {
        delta += step >> 1;
    }
    if (nibble & 0x04) != 0 {
        delta += step;
    }
    if (nibble & 0x08) != 0 {
        delta = -delta;
    }

    *signal = (*signal + delta).clamp(OKIM6295_SIGNAL_MIN, OKIM6295_SIGNAL_MAX);
    let next_idx = (i32::from(*step_index)
        + i32::from(OKIM6295_INDEX_SHIFT[(nibble & 0x07) as usize]))
    .clamp(0, i32::from(OKIM6295_MAX_STEP_INDEX));
    *step_index = next_idx as u8;
    *signal as i16
}

/// Encode a single 12-bit signed PCM sample (`-2048..=+2047`) into a 4-bit OKI MSM6295 nibble.
///
/// Advances `(signal, step_index)` in lockstep via [`decode_nibble`] so encoder and decoder
/// remain bit-exact synchronized.
#[inline]
pub fn encode_nibble(sample_12bit: i16, signal: &mut i32, step_index: &mut u8) -> u8 {
    let target = i32::from(sample_12bit).clamp(OKIM6295_SIGNAL_MIN, OKIM6295_SIGNAL_MAX);
    let diff = target - *signal;
    let sign = if diff < 0 { 0x08u8 } else { 0x00u8 };
    let mut rem = diff.abs();
    let step = OKIM6295_STEP_SIZES[usize::from((*step_index).min(OKIM6295_MAX_STEP_INDEX))];

    let mut mag = 0u8;
    if rem >= step {
        mag |= 0x04;
        rem -= step;
    }
    if rem >= (step >> 1) {
        mag |= 0x02;
        rem -= step >> 1;
    }
    if rem >= (step >> 2) {
        mag |= 0x01;
    }

    let nibble = sign | mag;
    let _ = decode_nibble(nibble, signal, step_index);
    nibble
}

/// Decode one OKI MSM6295 ROM byte into two 12-bit signed samples (**MSB nibble first**).
#[inline]
pub fn decode_byte(byte: u8, signal: &mut i32, step_index: &mut u8) -> [i16; 2] {
    let s0 = decode_nibble((byte >> 4) & 0x0F, signal, step_index);
    let s1 = decode_nibble(byte & 0x0F, signal, step_index);
    [s0, s1]
}

/// Encode two 12-bit signed samples into one OKI MSM6295 ROM byte (**MSB nibble first**).
#[inline]
pub fn encode_pair(s0: i16, s1: i16, signal: &mut i32, step_index: &mut u8) -> u8 {
    let hi = encode_nibble(s0, signal, step_index) & 0x0F;
    let lo = encode_nibble(s1, signal, step_index) & 0x0F;
    (hi << 4) | lo
}

/// Per-channel OKI MSM6295 4-bit ADPCM codec state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OkiAdpcmState {
    /// 12-bit signed PCM accumulator (`-2048..=+2047`).
    pub signal: i32,
    /// Current quantizer index into [`OKIM6295_STEP_SIZES`] (`0..=48`).
    pub step_index: u8,
}

impl OkiAdpcmState {
    /// Create a freshly reset ADPCM state (`signal = 0`, `step_index = 0`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            signal: 0,
            step_index: 0,
        }
    }

    /// Reset accumulator and step index to `0`.
    #[inline]
    pub fn reset(&mut self) {
        self.signal = 0;
        self.step_index = 0;
    }

    /// Decode one 4-bit ADPCM nibble and return the updated 12-bit signed PCM sample.
    #[inline]
    pub fn decode_nibble(&mut self, nibble: u8) -> i16 {
        decode_nibble(nibble, &mut self.signal, &mut self.step_index)
    }

    /// Encode one 12-bit signed PCM sample into a 4-bit ADPCM nibble.
    #[inline]
    pub fn encode_nibble(&mut self, sample_12bit: i16) -> u8 {
        encode_nibble(sample_12bit, &mut self.signal, &mut self.step_index)
    }

    /// Decode one ROM byte (**MSB nibble first**) into two 12-bit signed PCM samples.
    #[inline]
    pub fn decode_byte(&mut self, byte: u8) -> [i16; 2] {
        decode_byte(byte, &mut self.signal, &mut self.step_index)
    }

    /// Encode two 12-bit signed PCM samples into one ROM byte (**MSB nibble first**).
    #[inline]
    pub fn encode_pair(&mut self, s0: i16, s1: i16) -> u8 {
        encode_pair(s0, s1, &mut self.signal, &mut self.step_index)
    }
}
