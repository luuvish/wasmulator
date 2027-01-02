// SPDX-License-Identifier: MIT
//! Commodore 64 audio subsystem bridging [`wasmulator_sound_sid::Sid`] (`MOS 6581` / `MOS 8580` +
//! `digi_boost`, `POTX`/`POTY`) to `wasmulator-runtime`'s 16-tap+ SIMD windowed-Sinc 48 kHz
//! [`DrcResampler`] with bit-exact deterministic SaveState snapshots.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_sid::{Sid, SidModel, SidSnapshot};

use crate::profile::C64Region;

/// Intermediate 2× oversampled boxcar-decimated SID sample rate fed into `DrcResampler` (`96 kHz`).
pub const C64_SID_INTERMEDIATE_RATE_HZ: u32 = 96_000;

/// Deterministic serializable SaveState snapshot of [`C64Audio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct C64AudioState {
    pub sid: SidSnapshot,
    pub resampler: DrcResamplerSnapshot,
    pub pending_samples: Vec<f32>,
}

/// Commodore 64 SID + 48 kHz SIMD windowed-Sinc DRC audio subsystem.
#[derive(Clone, Debug)]
pub struct C64Audio {
    pub sid: Sid,
    resampler: DrcResampler,
    /// Pre-allocated per-frame intermediate `96 kHz` mono sample queue (zero hot-loop allocs).
    pending_samples: Vec<f32>,
}

impl C64Audio {
    pub fn new(region: C64Region, model: SidModel, digi_boost: bool) -> Self {
        let sid = Sid::new(model, region.clock_hz()).with_digi_boost(digi_boost);
        let resampler = DrcResampler::new(DrcConfig::new(
            f64::from(C64_SID_INTERMEDIATE_RATE_HZ),
            f64::from(CANONICAL_SAMPLE_RATE_HZ),
        ));
        Self {
            sid,
            resampler,
            pending_samples: Vec::with_capacity(2048),
        }
    }

    pub fn reset(&mut self) {
        self.sid.reset();
        self.resampler.reset();
        self.pending_samples.clear();
    }

    pub fn set_region(&mut self, region: C64Region) {
        self.sid.set_clock_hz(region.clock_hz());
    }

    pub fn set_sid_config(&mut self, model: SidModel, digi_boost: bool) {
        self.sid.set_model(model);
        self.sid.set_digi_boost(digi_boost);
    }

    /// Steps the SID by `cycles` exact Φ2 clock cycles and buffers any emitted `96 kHz` samples.
    #[inline]
    pub fn step_cycles(&mut self, cycles: u32) {
        if cycles == 0 {
            return;
        }
        let out = &mut self.pending_samples;
        self.sid
            .step_cycles_to_rate_f32(cycles, C64_SID_INTERMEDIATE_RATE_HZ, |sample| {
                if out.len() < 4096 {
                    out.push(sample);
                }
            });
    }

    /// Steps the SID by **1 exact Φ2 clock cycle** and buffers any emitted `96 kHz` sample.
    #[inline]
    pub fn step_cycle(&mut self) {
        self.step_cycles(1);
    }

    /// Flushes all buffered intermediate SID samples through the 16-tap SIMD Sinc [`DrcResampler`]
    /// into `sink` and returns the number of stereo frames produced.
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
            f64::from(C64_SID_INTERMEDIATE_RATE_HZ),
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

    pub fn save_state(&self) -> C64AudioState {
        C64AudioState {
            sid: self.sid.save_snapshot(),
            resampler: self.resampler.snapshot(),
            pending_samples: self.pending_samples.clone(),
        }
    }

    pub fn load_state(&mut self, state: &C64AudioState) {
        self.sid.load_snapshot(&state.sid);
        self.sid.sanitize();
        self.resampler.restore(&state.resampler);
        self.pending_samples.clear();
        self.pending_samples
            .extend_from_slice(&state.pending_samples);
    }
}
