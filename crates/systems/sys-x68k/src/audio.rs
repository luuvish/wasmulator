// SPDX-License-Identifier: MIT
//! Sharp X68000 / X68030 audio subsystem:
//! - Yamaha YM2151 (OPM, 4.000 MHz -> `62,500 Hz` internal stereo rate)
//! - OKI MSM6258 4-bit ADPCM (`4/8 MHz`, `/1024 /768 /512` -> `3.9`–`15.625 kHz`, DMAC Ch3 driven)
//! - Mixed into `runtime-common`'s 16-tap+ SIMD windowed-Sinc 48 kHz `DrcResampler`.
//!
//! Zero heap allocations and zero `dyn` dispatch in sample-generation hot loops.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime_common::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_opm::{
    mix_stereo_f32, Msm6258, Msm6258Clock, Msm6258Snapshot, OpmSnapshot, Ym2151,
    OPM_CLOCKS_PER_SAMPLE, YM2151_X68K_CLOCK_HZ, YM2151_X68K_SAMPLE_RATE_HZ,
};

/// Pre-allocated stereo sample buffer capacity (4096 stereo frames = 8192 `f32` values).
const SAMPLE_BUF_CAPACITY: usize = 8192;

/// 1st-order DC-blocking high-pass filter coefficient at 62.5 kHz (`fc ≈ 25 Hz`).
const DC_BLOCK_ALPHA: f32 = 0.9975;

/// ADPCM mix gain relative to YM2151 full scale (`0.65` preserves clean headroom with 8-ch FM).
const ADPCM_MIX_GAIN: f32 = 0.65;

/// Serializable deterministic SaveState snapshot of [`X68kAudio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct X68kAudioState {
    pub opm: OpmSnapshot,
    pub adpcm: Msm6258Snapshot,
    pub resampler: DrcResamplerSnapshot,
    pub periph_accum: u32,
    pub hp_prev_in_l: f32,
    pub hp_prev_in_r: f32,
    pub hp_prev_out_l: f32,
    pub hp_prev_out_r: f32,
    pub sample_buf: Vec<f32>,
}

/// Thin zero-cost wrapper counting stereo frames emitted into an [`AudioSink`] and clamping
/// windowed-Sinc overshoot strictly to `[-1.0, 1.0]`.
struct CountingAudioSink<'a> {
    inner: &'a mut dyn AudioSink,
    frames_written: u32,
}

impl AudioSink for CountingAudioSink<'_> {
    #[inline]
    fn sample_rate_hz(&self) -> u32 {
        self.inner.sample_rate_hz()
    }

    #[inline]
    fn buffer_fill_ratio(&self) -> f32 {
        self.inner.buffer_fill_ratio()
    }

    #[inline]
    fn push_stereo_f32(&mut self, samples: &[f32]) {
        self.frames_written = self
            .frames_written
            .saturating_add((samples.len() / 2) as u32);
        let mut clamped = [0.0f32; 256];
        for chunk in samples.chunks(clamped.len()) {
            let n = chunk.len();
            for (dst, &s) in clamped[..n].iter_mut().zip(chunk.iter()) {
                *dst = if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
            }
            self.inner.push_stereo_f32(&clamped[..n]);
        }
    }
}

/// Unified Sharp X68000 / X68030 audio engine (`Ym2151` + `Msm6258` + 48 kHz Sinc DRC).
pub struct X68kAudio {
    pub opm: Ym2151,
    pub adpcm: Msm6258,
    /// Remainder of 4.000 MHz peripheral clock cycles modulo `OPM_CLOCKS_PER_SAMPLE` (`64`).
    periph_accum: u32,
    hp_prev_in_l: f32,
    hp_prev_in_r: f32,
    hp_prev_out_l: f32,
    hp_prev_out_r: f32,
    resampler: DrcResampler,
    sample_buf: Vec<f32>,
}

impl Default for X68kAudio {
    fn default() -> Self {
        Self::new()
    }
}

impl X68kAudio {
    pub fn new() -> Self {
        let opm = Ym2151::new(YM2151_X68K_CLOCK_HZ);
        let adpcm = Msm6258::new();
        Self {
            opm,
            adpcm,
            periph_accum: 0,
            hp_prev_in_l: 0.0,
            hp_prev_in_r: 0.0,
            hp_prev_out_l: 0.0,
            hp_prev_out_r: 0.0,
            resampler: DrcResampler::new(DrcConfig::new(
                f64::from(YM2151_X68K_SAMPLE_RATE_HZ),
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
            sample_buf: Vec::with_capacity(SAMPLE_BUF_CAPACITY),
        }
    }

    pub fn reset(&mut self) {
        self.opm.reset();
        self.adpcm.reset();
        self.periph_accum = 0;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.resampler.reset();
        self.sample_buf.clear();
    }

    /// Writes YM2151 OPM address latch (`$E90001`).
    #[inline]
    pub fn write_opm_addr(&mut self, addr: u8) {
        self.opm.write_address(addr);
    }

    /// Writes YM2151 OPM data register (`$E90003`) and syncs `CT2` -> MSM6258 4 MHz/8 MHz clock.
    #[inline]
    pub fn write_opm_data(&mut self, val: u8) {
        self.opm.write_data(val);
        // On X68000, OPM CT2 (`$1B` bit 6 -> ct_pins bit 0) selects MSM6258 clock:
        // CT2 = 0 -> 8 MHz (7.8/10.4/15.6 kHz), CT2 = 1 -> 4 MHz (3.9/5.2/7.8 kHz).
        let ct2 = (self.opm.ct1_ct2() & 0x01) != 0;
        self.adpcm.set_clock(if ct2 {
            Msm6258Clock::Clk4Mhz
        } else {
            Msm6258Clock::Clk8Mhz
        });
    }

    /// Reads YM2151 OPM status (`$E90003`: BUSY + Timer A/B flags).
    #[inline]
    pub const fn read_opm_status(&self) -> u8 {
        self.opm.read_status()
    }

    /// Returns `true` when YM2151 Timer A or Timer B IRQ is active.
    #[inline]
    pub const fn opm_irq_active(&self) -> bool {
        self.opm.irq_active()
    }

    /// Advances YM2151 OPM and OKI MSM6258 by `periph_cycles` (4.000 MHz ticks), servicing
    /// HD63450 DMAC Channel 3 byte requests via the monomorphized zero-`dyn` `fetch_adpcm_dma`
    /// callback whenever the MSM6258 needs a byte.
    #[inline]
    pub fn advance_periph_cycles<F>(&mut self, periph_cycles: u32, mut fetch_adpcm_dma: F)
    where
        F: FnMut() -> Option<u8>,
    {
        if periph_cycles == 0 {
            return;
        }
        self.periph_accum = self.periph_accum.wrapping_add(periph_cycles);
        while self.periph_accum >= OPM_CLOCKS_PER_SAMPLE {
            self.periph_accum -= OPM_CLOCKS_PER_SAMPLE;
            let opm_s = self.opm.step_sample_f32();
            let adpcm_i16 = self.adpcm.step_opm_sample_with_dma(&mut fetch_adpcm_dma);
            let adpcm_s = (
                f32::from(adpcm_i16.0) / 32_768.0,
                f32::from(adpcm_i16.1) / 32_768.0,
            );
            let (raw_l, raw_r) = mix_stereo_f32(opm_s, adpcm_s, ADPCM_MIX_GAIN);

            // Light 1st-order DC blocker to keep baseline centered cleanly.
            let out_l = (raw_l - self.hp_prev_in_l) + DC_BLOCK_ALPHA * self.hp_prev_out_l;
            let out_r = (raw_r - self.hp_prev_in_r) + DC_BLOCK_ALPHA * self.hp_prev_out_r;
            self.hp_prev_in_l = raw_l;
            self.hp_prev_in_r = raw_r;
            self.hp_prev_out_l = out_l;
            self.hp_prev_out_r = out_r;

            if self.sample_buf.len() + 2 <= SAMPLE_BUF_CAPACITY {
                self.sample_buf.push(out_l.clamp(-1.0, 1.0));
                self.sample_buf.push(out_r.clamp(-1.0, 1.0));
            }
        }
    }

    /// Resamples accumulated native 62.5 kHz stereo audio into `sink` (48 kHz canonical) via
    /// the 16-tap+ SIMD windowed-Sinc DRC resampler. Returns stereo frames written.
    pub fn flush_to_sink(&mut self, sink: &mut dyn AudioSink) -> u32 {
        let out_rate = f64::from(sink.sample_rate_hz().max(8_000));
        self.resampler
            .set_rates(f64::from(YM2151_X68K_SAMPLE_RATE_HZ), out_rate);
        self.resampler.update_drc(sink.buffer_fill_ratio());
        if self.sample_buf.is_empty() {
            return 0;
        }
        let mut counting = CountingAudioSink {
            inner: sink,
            frames_written: 0,
        };
        for pair in self.sample_buf.chunks_exact(2) {
            self.resampler.push_stereo(pair[0], pair[1], &mut counting);
        }
        self.resampler.flush(&mut counting);
        self.sample_buf.clear();
        counting.frames_written
    }

    pub fn save_state(&self) -> X68kAudioState {
        X68kAudioState {
            opm: self.opm.save_snapshot(),
            adpcm: self.adpcm.save_snapshot(),
            resampler: self.resampler.snapshot(),
            periph_accum: self.periph_accum,
            hp_prev_in_l: self.hp_prev_in_l,
            hp_prev_in_r: self.hp_prev_in_r,
            hp_prev_out_l: self.hp_prev_out_l,
            hp_prev_out_r: self.hp_prev_out_r,
            sample_buf: self.sample_buf.clone(),
        }
    }

    pub fn load_state(&mut self, state: &X68kAudioState) {
        self.opm.load_snapshot(&state.opm);
        self.adpcm.load_snapshot(&state.adpcm);
        self.resampler.restore(&state.resampler);
        self.periph_accum = state.periph_accum;
        self.hp_prev_in_l = state.hp_prev_in_l;
        self.hp_prev_in_r = state.hp_prev_in_r;
        self.hp_prev_out_l = state.hp_prev_out_l;
        self.hp_prev_out_r = state.hp_prev_out_r;
        self.sample_buf.clear();
        let copy_len = state.sample_buf.len().min(SAMPLE_BUF_CAPACITY);
        self.sample_buf
            .extend_from_slice(&state.sample_buf[..copy_len]);
    }
}
