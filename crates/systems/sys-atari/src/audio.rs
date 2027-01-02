// SPDX-License-Identifier: MIT
//! Unified Atari 2600/7800 audio mixer bridging TIA 2-channel polynomial audio and optional
//! Atari 7800 cartridge POKEY 4-channel audio into `wasmulator-runtime`'s 16-tap+ SIMD
//! windowed-Sinc 48 kHz [`DrcResampler`] with zero hot-loop heap allocations.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};

/// Intermediate oversampled audio sample rate (`96 kHz` -> `2×` canonical 48 kHz) fed into
/// `DrcResampler` for alias-free TIA + POKEY output.
pub const ATARI_INTERMEDIATE_RATE_HZ: u32 = 96_000;

/// Serializable SaveState snapshot of [`AtariAudio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AtariAudioState {
    pub resampler: DrcResamplerSnapshot,
    pub sample_accum: u64,
    pub source_clock_hz: u32,
    pub dc_prev_in: f32,
    pub dc_prev_out: f32,
    pub pending_samples: Vec<f32>,
}

/// Atari 2600/7800 TIA + POKEY mixer & 48 kHz Sinc DRC resampler.
#[derive(Clone, Debug)]
pub struct AtariAudio {
    resampler: DrcResampler,
    sample_accum: u64,
    source_clock_hz: u32,
    /// First-order DC blocker state (keeps unipolar TIA/POKEY DAC offsets centered cleanly).
    dc_prev_in: f32,
    dc_prev_out: f32,
    /// Pre-allocated per-frame intermediate `96 kHz` mono sample queue.
    pending_samples: Vec<f32>,
}

impl AtariAudio {
    pub fn new(source_clock_hz: u32) -> Self {
        let resampler = DrcResampler::new(DrcConfig::new(
            f64::from(ATARI_INTERMEDIATE_RATE_HZ),
            f64::from(CANONICAL_SAMPLE_RATE_HZ),
        ));
        Self {
            resampler,
            sample_accum: 0,
            source_clock_hz: source_clock_hz.max(1),
            dc_prev_in: 0.0,
            dc_prev_out: 0.0,
            pending_samples: Vec::with_capacity(2048),
        }
    }

    pub fn reset(&mut self, source_clock_hz: u32) {
        self.source_clock_hz = source_clock_hz.max(1);
        self.resampler.reset();
        self.sample_accum = 0;
        self.dc_prev_in = 0.0;
        self.dc_prev_out = 0.0;
        self.pending_samples.clear();
    }

    #[inline]
    pub fn set_source_clock_hz(&mut self, source_clock_hz: u32) {
        self.source_clock_hz = source_clock_hz.max(1);
    }

    /// Advances the sample clock by `source_ticks` ticks of `source_clock_hz`, emitting `96 kHz`
    /// samples of `mixed_sample` into the pre-allocated queue.
    #[inline]
    pub fn push_ticks(&mut self, source_ticks: u32, mixed_sample: f32) {
        if source_ticks == 0 {
            return;
        }
        self.sample_accum += u64::from(source_ticks) * u64::from(ATARI_INTERMEDIATE_RATE_HZ);
        let denom = u64::from(self.source_clock_hz);
        while self.sample_accum >= denom {
            self.sample_accum -= denom;
            // Gentle 1st-order DC high-pass filter (fc ~ 12 Hz @ 96 kHz)
            let y = mixed_sample - self.dc_prev_in + 0.9992 * self.dc_prev_out;
            self.dc_prev_in = mixed_sample;
            self.dc_prev_out = y;
            if self.pending_samples.len() < 4096 {
                self.pending_samples.push(y.clamp(-1.0, 1.0));
            }
        }
    }

    /// Flushes all buffered `96 kHz` samples through the 16-tap+ SIMD Sinc [`DrcResampler`] into
    /// `sink` and returns the number of stereo output frames produced.
    pub fn flush_to_sink(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        struct CountingSink<'a> {
            inner: &'a mut dyn AudioSink,
            frames: u32,
        }
        impl AudioSink for CountingSink<'_> {
            fn sample_rate_hz(&self) -> u32 {
                self.inner.sample_rate_hz()
            }
            fn push_stereo_f32(&mut self, samples: &[f32]) {
                self.frames = self.frames.saturating_add((samples.len() / 2) as u32);
                self.inner.push_stereo_f32(samples);
            }
            fn buffer_fill_ratio(&self) -> f32 {
                self.inner.buffer_fill_ratio()
            }
        }

        let host_rate = sink.sample_rate_hz().max(8_000);
        self.resampler.set_rates(
            f64::from(ATARI_INTERMEDIATE_RATE_HZ),
            f64::from(host_rate),
        );
        self.resampler.update_drc(drc_fill_ratio);

        let mut counting = CountingSink {
            inner: sink,
            frames: 0,
        };
        for &s in &self.pending_samples {
            self.resampler.push_mono(s, &mut counting);
        }
        self.pending_samples.clear();
        self.resampler.flush(&mut counting);
        counting.frames
    }

    pub fn save_state(&self) -> AtariAudioState {
        AtariAudioState {
            resampler: self.resampler.snapshot(),
            sample_accum: self.sample_accum,
            source_clock_hz: self.source_clock_hz,
            dc_prev_in: self.dc_prev_in,
            dc_prev_out: self.dc_prev_out,
            pending_samples: self.pending_samples.clone(),
        }
    }

    pub fn load_state(&mut self, s: &AtariAudioState) {
        self.resampler.restore(&s.resampler);
        self.sample_accum = s.sample_accum;
        self.source_clock_hz = s.source_clock_hz.max(1);
        self.dc_prev_in = if s.dc_prev_in.is_finite() {
            s.dc_prev_in
        } else {
            0.0
        };
        self.dc_prev_out = if s.dc_prev_out.is_finite() {
            s.dc_prev_out
        } else {
            0.0
        };
        self.pending_samples.clear();
        self.pending_samples.extend_from_slice(&s.pending_samples);
    }
}
