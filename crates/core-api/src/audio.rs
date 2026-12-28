// SPDX-License-Identifier: MIT
//! Canonical 48 kHz stereo `f32` audio sink contract.

use alloc::vec::Vec;

/// Canonical host audio output sample rate in Hz.
pub const CANONICAL_SAMPLE_RATE_HZ: u32 = 48_000;

/// Allocation-free audio sample consumer supplied to [`crate::Machine::run_frame`].
pub trait AudioSink {
    /// Target output sample rate in Hz (defaults to `48_000` Hz).
    #[inline]
    fn sample_rate_hz(&self) -> u32 {
        CANONICAL_SAMPLE_RATE_HZ
    }

    /// Pushes interleaved stereo `f32` samples (`[L0, R0, L1, R1, ...]`).
    ///
    /// Implementations MUST NOT allocate on the heap during calls in hot loops.
    fn push_stereo_f32(&mut self, samples: &[f32]);

    /// Reports the host audio ring buffer fill ratio in `[0.0, 1.0]` for Dynamic Rate Control.
    ///
    /// A value of `0.5` indicates nominal watermark (zero DRC skew).
    #[inline]
    fn buffer_fill_ratio(&self) -> f32 {
        0.5
    }
}

/// Discards all pushed audio samples (used during headless benchmarks, fast-forward, and rewind).
#[derive(Copy, Clone, Debug, Default)]
pub struct NullAudioSink {
    sample_rate_hz: u32,
    frames_seen: u32,
}

impl NullAudioSink {
    #[inline]
    pub const fn new() -> Self {
        Self {
            sample_rate_hz: CANONICAL_SAMPLE_RATE_HZ,
            frames_seen: 0,
        }
    }

    #[inline]
    pub const fn with_sample_rate(sample_rate_hz: u32) -> Self {
        Self {
            sample_rate_hz,
            frames_seen: 0,
        }
    }

    #[inline]
    pub const fn frames_seen(&self) -> u32 {
        self.frames_seen
    }

    #[inline]
    pub fn reset_count(&mut self) {
        self.frames_seen = 0;
    }
}

impl AudioSink for NullAudioSink {
    #[inline]
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    #[inline]
    fn push_stereo_f32(&mut self, samples: &[f32]) {
        self.frames_seen = self.frames_seen.saturating_add((samples.len() / 2) as u32);
    }
}

/// Zero-allocation audio sink writing directly into a pre-allocated linear-memory `f32` slice.
pub struct SliceAudioSink<'a> {
    dst: &'a mut [f32],
    written: usize,
    dropped: usize,
    sample_rate_hz: u32,
    fill_ratio: f32,
}

impl<'a> SliceAudioSink<'a> {
    #[inline]
    pub fn new(dst: &'a mut [f32], sample_rate_hz: u32, fill_ratio: f32) -> Self {
        Self {
            dst,
            written: 0,
            dropped: 0,
            sample_rate_hz,
            fill_ratio: fill_ratio.clamp(0.0, 1.0),
        }
    }

    /// Number of interleaved `f32` samples written (`2 * stereo_frames`).
    #[inline]
    pub const fn written_samples(&self) -> usize {
        self.written
    }

    /// Number of stereo frames written.
    #[inline]
    pub const fn written_frames(&self) -> u32 {
        (self.written / 2) as u32
    }

    /// Number of interleaved `f32` samples dropped due to slice capacity exhaustion.
    #[inline]
    pub const fn dropped_samples(&self) -> usize {
        self.dropped
    }
}

impl<'a> AudioSink for SliceAudioSink<'a> {
    #[inline]
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    #[inline]
    fn push_stereo_f32(&mut self, samples: &[f32]) {
        // Keep stereo frame alignment (even number of samples).
        let aligned_len = samples.len() & !1;
        let remaining = (self.dst.len().saturating_sub(self.written)) & !1;
        let to_copy = aligned_len.min(remaining);
        if to_copy > 0 {
            self.dst[self.written..self.written + to_copy].copy_from_slice(&samples[..to_copy]);
            self.written += to_copy;
        }
        self.dropped = self.dropped.saturating_add(aligned_len - to_copy);
    }

    #[inline]
    fn buffer_fill_ratio(&self) -> f32 {
        self.fill_ratio
    }
}

/// Reusable pre-allocated `Vec<f32>` audio sink for CLI capture and unit tests.
#[derive(Clone, Debug)]
pub struct VecAudioSink {
    samples: Vec<f32>,
    sample_rate_hz: u32,
    fill_ratio: f32,
}

impl VecAudioSink {
    pub fn with_capacity_frames(stereo_frames: usize) -> Self {
        Self {
            samples: Vec::with_capacity(stereo_frames * 2),
            sample_rate_hz: CANONICAL_SAMPLE_RATE_HZ,
            fill_ratio: 0.5,
        }
    }

    #[inline]
    pub fn set_sample_rate_hz(&mut self, rate: u32) {
        self.sample_rate_hz = rate;
    }

    #[inline]
    pub fn set_fill_ratio(&mut self, ratio: f32) {
        self.fill_ratio = ratio.clamp(0.0, 1.0);
    }

    #[inline]
    pub fn clear(&mut self) {
        self.samples.clear();
    }

    #[inline]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    #[inline]
    pub fn frames(&self) -> usize {
        self.samples.len() / 2
    }
}

impl Default for VecAudioSink {
    fn default() -> Self {
        Self::with_capacity_frames(2048)
    }
}

impl AudioSink for VecAudioSink {
    #[inline]
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    #[inline]
    fn push_stereo_f32(&mut self, samples: &[f32]) {
        let aligned = samples.len() & !1;
        self.samples.extend_from_slice(&samples[..aligned]);
    }

    #[inline]
    fn buffer_fill_ratio(&self) -> f32 {
        self.fill_ratio
    }
}
