// SPDX-License-Identifier: MIT
//! Clean-room Yamaha AICA 4-bit ADPCM codec (decoder & test encoder).
//!
//! Dreamcast AICA stores 4-bit Yamaha ADPCM samples packed two per byte, with the
//! even sample in the low nibble (`bits 3:0`) and the odd sample in the high nibble
//! (`bits 7:4`). Each nibble consists of a sign bit (`bit 3`, `1` = negative) and a
//! 3-bit magnitude (`bits 2:0`), updating a running predictor `sample` and adaptive
//! quantizer `step` in `[127, 24576]`.

use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Initial Yamaha AICA ADPCM step size on channel key-on (`0x007F`).
pub const ADPCM_STEP_INIT: i32 = 127;
/// Minimum clamped Yamaha AICA ADPCM step size (`0x007F`).
pub const ADPCM_STEP_MIN: i32 = 127;
/// Maximum clamped Yamaha AICA ADPCM step size (`0x6000`).
pub const ADPCM_STEP_MAX: i32 = 24_576;

/// Step-size scale multipliers (`Q8`, `256 = 1.0`) indexed by magnitude `nibble & 7`.
pub const ADPCM_SCALE_TABLE: [i32; 8] = [
    230, 230, 230, 230, // 0..3: ~0.8984x
    307, // 4: ~1.1992x
    409, // 5: ~1.5977x
    512, // 6: 2.0000x
    614, // 7: ~2.3984x
];

/// Stateful Yamaha AICA 4-bit ADPCM decoder.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AdpcmState {
    /// Current 16-bit clamped predictor value (`-32768..=32767`).
    pub sample: i32,
    /// Current adaptive quantizer step size (`127..=24576`).
    pub step: i32,
}

impl Default for AdpcmState {
    fn default() -> Self {
        Self::new()
    }
}

impl AdpcmState {
    /// Construct a fresh ADPCM decoder in hardware key-on reset state (`sample = 0, step = 127`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            sample: 0,
            step: ADPCM_STEP_INIT,
        }
    }

    /// Reset decoder state to hardware key-on defaults (`sample = 0, step = 127`).
    #[inline]
    pub fn reset(&mut self) {
        self.sample = 0;
        self.step = ADPCM_STEP_INIT;
    }

    /// Decode a single 4-bit Yamaha AICA ADPCM nibble (`0..=15`) and return the resulting `i16`.
    #[inline]
    pub fn decode_nibble(&mut self, nibble: u8) -> i16 {
        let nib = nibble & 0x0F;
        let mag = (nib & 0x07) as usize;
        let delta = ((2 * (mag as i32) + 1) * self.step) >> 3;
        if (nib & 0x08) != 0 {
            self.sample -= delta;
        } else {
            self.sample += delta;
        }
        self.sample = self.sample.clamp(-32768, 32767);
        self.step =
            ((self.step * ADPCM_SCALE_TABLE[mag]) >> 8).clamp(ADPCM_STEP_MIN, ADPCM_STEP_MAX);
        self.sample as i16
    }
}

/// Encode a slice of 16-bit signed PCM samples into packed Yamaha AICA 4-bit ADPCM bytes
/// (low nibble = even sample, high nibble = odd sample).
///
/// Uses the exact inverse quantizer paired with [`AdpcmState::decode_nibble`] so decoded
/// audio tracks the source PCM cleanly.
pub fn encode_yamaha_adpcm(pcm: &[i16]) -> Vec<u8> {
    let mut state = AdpcmState::new();
    let mut out = Vec::with_capacity(pcm.len().div_ceil(2));
    let mut pending_lo: Option<u8> = None;

    for &target in pcm {
        let diff = i32::from(target) - state.sample;
        let sign_bit = if diff < 0 { 0x08u8 } else { 0x00u8 };
        let abs_diff = diff.abs();

        // Pick magnitude 0..=7 whose delta = ((2*mag + 1) * step) >> 3 best approximates abs_diff.
        let init_mag = ((abs_diff * 4) / state.step.max(1)).clamp(0, 7) as u8;
        // Refine by checking immediate neighbors for minimum reconstruction error.
        let mut best_mag = init_mag;
        let mut best_err = i32::MAX;
        let start = init_mag.saturating_sub(1);
        let end = (init_mag + 1).min(7);
        for cand in start..=end {
            let delta = ((2 * i32::from(cand) + 1) * state.step) >> 3;
            let cand_sample = if sign_bit != 0 {
                (state.sample - delta).clamp(-32768, 32767)
            } else {
                (state.sample + delta).clamp(-32768, 32767)
            };
            let err = (i32::from(target) - cand_sample).abs();
            if err < best_err {
                best_err = err;
                best_mag = cand;
            }
        }

        let nibble = sign_bit | best_mag;
        let _ = state.decode_nibble(nibble);

        if let Some(lo) = pending_lo.take() {
            out.push((lo & 0x0F) | ((nibble & 0x0F) << 4));
        } else {
            pending_lo = Some(nibble);
        }
    }

    if let Some(lo) = pending_lo {
        out.push(lo & 0x0F);
    }

    out
}

/// Decode `sample_count` samples from packed Yamaha AICA 4-bit ADPCM bytes.
pub fn decode_yamaha_adpcm(data: &[u8], sample_count: usize) -> Vec<i16> {
    let mut state = AdpcmState::new();
    let mut out = Vec::with_capacity(sample_count);
    for idx in 0..sample_count {
        let byte = data.get(idx >> 1).copied().unwrap_or(0);
        let nib = if (idx & 1) == 0 {
            byte & 0x0F
        } else {
            byte >> 4
        };
        out.push(state.decode_nibble(nib));
    }
    out
}
