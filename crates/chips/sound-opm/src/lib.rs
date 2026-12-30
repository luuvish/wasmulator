// SPDX-License-Identifier: MIT
//! Clean-room Yamaha YM2151 (OPM) 8-channel 4-operator FM synthesizer and
//! OKI MSM6258 4-bit ADPCM voice synthesizer crate for Sharp X68000 / X68030
//! (`crates/systems/sys-x68k`) and arcade hosts.
//!
//! - `#![no_std]` (optional `alloc`, `std`, and `serde` features)
//! - `#![forbid(unsafe_code)]`
//! - Zero `dyn` dispatch and zero heap allocations in sample-generation hot loops
//! - Pure integer fixed-point synthesis for bit-exact cross-target determinism (CLI & WASM)
//! - Native X68000 YM2151 clock (`4.000 MHz` -> `62,500 Hz` internal output rate) and
//!   OKI MSM6258 ADPCM (`3.9` / `5.2` / `7.8` / `10.4` / `15.6 kHz` from `4 MHz` / `8 MHz`
//!   master clocks), ready to mix directly into `wasmulator-runtime`'s 16-tap+ SIMD Sinc DRC resampler.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod msm6258;
pub mod opm;
pub mod tables;

use core::fmt;

#[cfg(feature = "alloc")]
pub use msm6258::{decode_adpcm_vec, encode_pcm12_vec};
pub use msm6258::{
    decode_byte, decode_nibble, encode_nibble, encode_pair, AdpcmPan, Msm6258, Msm6258Clock,
    Msm6258Divider, Msm6258Mode, Msm6258Snapshot, MSM6258_CLOCK_4MHZ, MSM6258_CLOCK_8MHZ,
    MSM6258_CMD_PLAY, MSM6258_CMD_RECORD, MSM6258_CMD_STOP, MSM6258_FIFO_CAPACITY,
    MSM6258_INDEX_SHIFT, MSM6258_STATE_BYTES, MSM6258_STATUS_IDLE, MSM6258_STATUS_READY,
    MSM6258_STEP_SIZES,
};
pub use opm::{
    EgState, LfoWaveform, OpmChannel, OpmOperator, OpmSnapshot, Ym2151, EG_SILENCE,
    OPM_CHANNEL_COUNT, OPM_CLOCKS_PER_SAMPLE, STATUS_BUSY, STATUS_TIMER_A, STATUS_TIMER_B,
    YM2151_ARCADE_CLOCK_HZ, YM2151_STATE_BYTES, YM2151_X68K_CLOCK_HZ, YM2151_X68K_SAMPLE_RATE_HZ,
};

/// Error returned when decoding a binary SaveState blob via `from_bytes` / `from_slice`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StateError {
    /// Input byte slice length did not match the expected fixed snapshot size.
    InvalidLength { expected: usize, actual: usize },
    /// Snapshot header magic bytes did not match the expected chip signature.
    InvalidMagic,
    /// Snapshot format version is unsupported.
    UnsupportedVersion(u8),
    /// A serialized enum discriminant or bounded field was out of range.
    CorruptField(&'static str),
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidLength { expected, actual } => {
                write!(
                    f,
                    "invalid state byte length: expected {expected}, got {actual}"
                )
            }
            Self::InvalidMagic => f.write_str("invalid state magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported state format version {v}"),
            Self::CorruptField(field) => write!(f, "corrupt state field: {field}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for StateError {}

/// Mix stereo 16-bit YM2151 and MSM6258 samples with saturating arithmetic.
///
/// `adpcm_gain_q8` scales the ADPCM contribution in `0..=256` (`128` ≈ `0.5x`, `256` = `1.0x`).
#[inline]
pub fn mix_stereo_i16(opm: (i16, i16), adpcm: (i16, i16), adpcm_gain_q8: u16) -> (i16, i16) {
    let gain = i32::from(adpcm_gain_q8.min(512));
    let l = i32::from(opm.0) + ((i32::from(adpcm.0) * gain) >> 8);
    let r = i32::from(opm.1) + ((i32::from(adpcm.1) * gain) >> 8);
    (
        l.clamp(-32_768, 32_767) as i16,
        r.clamp(-32_768, 32_767) as i16,
    )
}

/// Mix stereo normalized `f32` YM2151 and MSM6258 samples, clamped to `[-1.0, 1.0]`.
#[inline]
pub fn mix_stereo_f32(opm: (f32, f32), adpcm: (f32, f32), adpcm_gain: f32) -> (f32, f32) {
    let l = (opm.0 + adpcm.0 * adpcm_gain).clamp(-1.0, 1.0);
    let r = (opm.1 + adpcm.1 * adpcm_gain).clamp(-1.0, 1.0);
    (l, r)
}
