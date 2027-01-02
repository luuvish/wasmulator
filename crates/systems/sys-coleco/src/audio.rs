// SPDX-License-Identifier: MIT
//! Unified ColecoVision Audio Subsystem:
//! - Base **TI SN76489AN** (`wasmulator-sound-sn76489`, `Sn76489Variant::TiSn76489` with authentic
//!   15-bit `0x0003` tapped LFSR white/periodic noise, 3 square tone channels on `$E0..=$FF`).
//! - Optional **Super Game Module (SGM) AY-3-8910** (`wasmulator-sound-psg`, `PsgVariant::Ay38910`
//!   clocked at `Z80_CLOCK / 2` on ports `$50` addr / `$51` data write / `$52` data read).
//! - Mixed through a 1st-order DC-blocking high-pass filter into `wasmulator-runtime`'s
//!   **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler** (`DrcResampler`).
//!
//! Zero heap allocations and zero dynamic dispatch in per-sample / per-frame hot loops.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_psg::{Psg, PsgVariant};
use wasmulator_sound_sn76489::{Sn76489, VOLUME_LUT_F32};

use crate::profile::ColecoRegion;

/// Z80 cycles per intermediate mix sample pushed into `DrcResampler`.
/// `32` Z80 cycles = `2` exact `/16` TI SN76489AN ticks and `2` exact `/8` SGM AY-3-8910 ticks
/// (`3,579,545 / 32 ≈ 111,860.8 Hz` NTSC / `3,546,893 / 32 ≈ 110,840.4 Hz` PAL), placing a
/// mathematical boxcar spectral null directly on `period = 1` (`111.86 kHz`) so ultrasonic PCM
/// carrier waves average cleanly to `+0.5 * vol` with zero 12.43 kHz aliasing.
pub const AUDIO_STEP_CYCLES: u32 = 32;

/// Pre-allocated mono sample buffer capacity (4096 samples covers >1.8 full PAL frames with zero realloc).
const SAMPLE_BUF_CAPACITY: usize = 4096;

/// 1st-order DC-blocking high-pass filter coefficient at ~111.86 kHz (`fc ≈ 32.0 Hz`).
const DC_BLOCK_ALPHA: f32 = 0.9982;

/// Balanced mix gain for base TI SN76489AN PSG (unipolar `[0, 1]`, matching AY-3-8910 levels).
const GAIN_SN76489: f32 = 0.50;
/// Balanced mix gain for optional SGM AY-3-8910 PSG (unipolar `[0, 1]`).
const GAIN_AY8910: f32 = 0.45;

/// Computes authentic unipolar TI SN76489AN output in `[0.0, 1.0]`.
///
/// On real TI SN76489AN silicon, each channel DAC pulls between `0` and `+vol` (unipolar), so
/// `period = 1` toggling at `111.86 kHz` averages to `+0.5 * vol`, enabling authentic 4-bit
/// volume-DAC PCM speech playback after the analog / DC-blocking filter while matching AY-3-8910
/// unipolar levels.
#[inline]
pub fn sn76489_unipolar_mono(sn: &Sn76489) -> f32 {
    let tones = sn.tone_outputs();
    let mut sum = 0.0f32;
    if tones[0] {
        sum += VOLUME_LUT_F32[usize::from(sn.volume(0) & 0x0F)];
    }
    if tones[1] {
        sum += VOLUME_LUT_F32[usize::from(sn.volume(1) & 0x0F)];
    }
    if tones[2] {
        sum += VOLUME_LUT_F32[usize::from(sn.volume(2) & 0x0F)];
    }
    if sn.noise_output() {
        sum += VOLUME_LUT_F32[usize::from(sn.volume(3) & 0x0F)];
    }
    sum * 0.25
}

/// Thin zero-cost wrapper counting stereo output frames emitted to `AudioSink`.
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
        self.inner.push_stereo_f32(samples);
    }
}

/// Guest-only deterministic SaveState snapshot of [`ColecoAudio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColecoAudioState {
    pub sn76489: Sn76489,
    pub ay8910: Psg,
    pub region: ColecoRegion,
    pub sgm_enabled: bool,
    pub ay_active: bool,
    pub ay_half_cycle: u8,
    pub sn_tick_phase: u8,
    pub ay_tick_phase: u8,
    pub step_accum: u32,
    pub sn_accum: f32,
    pub ay_accum: f32,
    pub hp_prev_in: f32,
    pub hp_prev_out: f32,
    pub resampler: DrcResamplerSnapshot,
    pub sample_buf: Vec<f32>,
}

/// Complete ColecoVision SN76489AN + optional SGM AY-3-8910 audio subsystem.
pub struct ColecoAudio {
    pub sn76489: Sn76489,
    pub ay8910: Psg,
    pub region: ColecoRegion,
    pub sgm_enabled: bool,
    /// Lazy flag avoiding AY-3-8910 stepping when SGM is disabled or AY has not been written yet.
    pub ay_active: bool,
    /// 1-bit `/2` clock remainder dividing `3.58 MHz` Z80 clock to `1.79 MHz` AY-3-8910 clock.
    ay_half_cycle: u8,
    /// Current Z80-cycle phase (`0..16`) inside the SN76489AN `/16` prescaler.
    sn_tick_phase: u8,
    /// Current Z80-cycle phase (`0..16`) inside the AY-3-8910 `/2 * /8 = /16` prescaler.
    ay_tick_phase: u8,
    step_accum: u32,
    /// Cycle-weighted unipolar SN76489AN integral within the current `AUDIO_STEP_CYCLES` window.
    sn_accum: f32,
    /// Cycle-weighted unipolar AY-3-8910 integral within the current `AUDIO_STEP_CYCLES` window.
    ay_accum: f32,
    hp_prev_in: f32,
    hp_prev_out: f32,
    resampler: DrcResampler,
    sample_buf: Vec<f32>,
}

impl ColecoAudio {
    /// Creates a new ColecoVision audio mixer for `region` and `sgm_enabled`.
    pub fn new(region: ColecoRegion, sgm_enabled: bool) -> Self {
        let in_rate = f64::from(region.z80_clock_hz()) / f64::from(AUDIO_STEP_CYCLES);
        Self {
            sn76489: Sn76489::new_ti(),
            ay8910: Psg::new(PsgVariant::Ay38910),
            region,
            sgm_enabled,
            ay_active: false,
            ay_half_cycle: 0,
            sn_tick_phase: 0,
            ay_tick_phase: 0,
            step_accum: 0,
            sn_accum: 0.0,
            ay_accum: 0.0,
            hp_prev_in: 0.0,
            hp_prev_out: 0.0,
            resampler: DrcResampler::new(DrcConfig::new(
                in_rate,
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
            sample_buf: Vec::with_capacity(SAMPLE_BUF_CAPACITY),
        }
    }

    /// Resets SN76489AN, SGM AY-3-8910, DC-blocker, and DRC resampler to power-on silence.
    pub fn reset(&mut self, region: ColecoRegion, sgm_enabled: bool) {
        self.region = region;
        self.sgm_enabled = sgm_enabled;
        self.sn76489 = Sn76489::new_ti();
        self.ay8910.reset();
        self.ay_active = false;
        self.ay_half_cycle = 0;
        self.sn_tick_phase = 0;
        self.ay_tick_phase = 0;
        self.step_accum = 0;
        self.sn_accum = 0.0;
        self.ay_accum = 0.0;
        self.hp_prev_in = 0.0;
        self.hp_prev_out = 0.0;
        let in_rate = f64::from(region.z80_clock_hz()) / f64::from(AUDIO_STEP_CYCLES);
        self.resampler
            .set_rates(in_rate, f64::from(CANONICAL_SAMPLE_RATE_HZ));
        self.resampler.reset();
        self.sample_buf.clear();
    }

    /// Writes a byte to the base TI SN76489AN (`$E0..=$FF`).
    #[inline]
    pub fn write_sn76489(&mut self, val: u8) {
        self.sn76489.write(val);
    }

    /// Silences all 4 TI SN76489AN channels (equivalent to OS7 `TURN_OFF_SOUND`).
    #[inline]
    pub fn silence_sn76489(&mut self) {
        self.sn76489.write(0x9F);
        self.sn76489.write(0xBF);
        self.sn76489.write(0xDF);
        self.sn76489.write(0xFF);
    }

    /// Writes the SGM AY-3-8910 register address latch (`$50`).
    #[inline]
    pub fn write_ay_addr(&mut self, val: u8) {
        if self.sgm_enabled {
            self.ay_active = true;
            self.ay8910.write_address(val);
        }
    }

    /// Writes data to the latched SGM AY-3-8910 register (`$51`).
    #[inline]
    pub fn write_ay_data(&mut self, val: u8) {
        if self.sgm_enabled {
            self.ay_active = true;
            self.ay8910.write_data(val);
        }
    }

    /// Reads data from the latched SGM AY-3-8910 register (`$52`).
    #[inline]
    pub fn read_ay_data(&self) -> u8 {
        if self.sgm_enabled {
            self.ay8910.read_data()
        } else {
            0xFF
        }
    }

    /// Advances SN76489AN and optional SGM AY-3-8910 by `z80_cycles`, integrating per internal
    /// `/16` PSG tick across each 32-cycle window before DC-blocking and buffering.
    #[inline]
    pub fn advance_cycles(&mut self, mut z80_cycles: u32) {
        if z80_cycles == 0 {
            return;
        }
        let run_ay = self.sgm_enabled && self.ay_active;
        const INV_STEP: f32 = 1.0 / (AUDIO_STEP_CYCLES as f32);

        while z80_cycles > 0 {
            let until_sample = AUDIO_STEP_CYCLES - self.step_accum;
            let until_sn_tick = 16u32 - u32::from(self.sn_tick_phase);
            let mut step = z80_cycles.min(until_sample).min(until_sn_tick);
            if run_ay {
                let until_ay_tick = 16u32 - u32::from(self.ay_tick_phase);
                step = step.min(until_ay_tick);
            }
            z80_cycles -= step;

            // Integrate constant PSG levels across `step` cycles (exact cycle-weighted boxcar).
            let w = step as f32;
            self.sn_accum += sn76489_unipolar_mono(&self.sn76489) * w;
            if run_ay {
                self.ay_accum += self.ay8910.sample_f32() * w;
            }

            // Advance SN76489AN and AY-3-8910 across `step` cycles.
            self.sn76489.step_cycles(step);
            self.sn_tick_phase = ((u32::from(self.sn_tick_phase) + step) & 15) as u8;
            if run_ay {
                let total_half = u32::from(self.ay_half_cycle) + step;
                let ay_cycles = total_half >> 1;
                self.ay_half_cycle = (total_half & 1) as u8;
                if ay_cycles > 0 {
                    self.ay8910.step_cycles(ay_cycles);
                }
                self.ay_tick_phase = ((u32::from(self.ay_tick_phase) + step) & 15) as u8;
            }

            self.step_accum += step;
            if self.step_accum >= AUDIO_STEP_CYCLES {
                self.step_accum = 0;

                let sn = self.sn_accum * INV_STEP * GAIN_SN76489;
                let ay = if run_ay {
                    self.ay_accum * INV_STEP * GAIN_AY8910
                } else {
                    0.0
                };
                self.sn_accum = 0.0;
                self.ay_accum = 0.0;
                let raw = sn + ay;

                // 1st-order DC-blocking high-pass filter centers unipolar SN76489 & AY-3-8910 outputs.
                let hp = raw - self.hp_prev_in + DC_BLOCK_ALPHA * self.hp_prev_out;
                self.hp_prev_in = raw;
                self.hp_prev_out = hp;

                if self.sample_buf.len() < self.sample_buf.capacity() {
                    self.sample_buf.push(hp.clamp(-1.0, 1.0));
                }
            }
        }
    }

    /// Resamples all buffered intermediate mono samples through the 16-tap+ SIMD windowed-Sinc
    /// [`DrcResampler`] into `sink`, returning stereo output frame count produced.
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let in_rate = f64::from(self.region.z80_clock_hz()) / f64::from(AUDIO_STEP_CYCLES);
        let out_rate = f64::from(sink.sample_rate_hz().max(8_000));
        self.resampler.set_rates(in_rate, out_rate);
        self.resampler.update_drc(drc_fill_ratio);

        let mut counting = CountingAudioSink {
            inner: sink,
            frames_written: 0,
        };
        if !self.sample_buf.is_empty() {
            for &s in &self.sample_buf {
                self.resampler.push_mono(s, &mut counting);
            }
            self.resampler.flush(&mut counting);
            self.sample_buf.clear();
        }
        counting.frames_written
    }

    /// Captures guest-only deterministic SaveState snapshot.
    pub fn save_state(&self) -> ColecoAudioState {
        ColecoAudioState {
            sn76489: self.sn76489.clone(),
            ay8910: self.ay8910.clone(),
            region: self.region,
            sgm_enabled: self.sgm_enabled,
            ay_active: self.ay_active,
            ay_half_cycle: self.ay_half_cycle,
            sn_tick_phase: self.sn_tick_phase,
            ay_tick_phase: self.ay_tick_phase,
            step_accum: self.step_accum,
            sn_accum: self.sn_accum,
            ay_accum: self.ay_accum,
            hp_prev_in: self.hp_prev_in,
            hp_prev_out: self.hp_prev_out,
            resampler: self.resampler.snapshot(),
            sample_buf: self.sample_buf.clone(),
        }
    }

    /// Restores guest-only deterministic SaveState snapshot.
    pub fn load_state(&mut self, state: &ColecoAudioState) {
        self.sn76489 = state.sn76489.clone();
        self.ay8910 = state.ay8910.clone();
        self.region = state.region;
        self.sgm_enabled = state.sgm_enabled;
        self.ay_active = state.ay_active;
        self.ay_half_cycle = state.ay_half_cycle & 1;
        self.sn_tick_phase = state.sn_tick_phase & 15;
        self.ay_tick_phase = state.ay_tick_phase & 15;
        self.step_accum = state.step_accum.min(AUDIO_STEP_CYCLES - 1);
        self.sn_accum = state.sn_accum;
        self.ay_accum = state.ay_accum;
        self.hp_prev_in = state.hp_prev_in;
        self.hp_prev_out = state.hp_prev_out;
        self.resampler.restore(&state.resampler);
        self.sample_buf.clear();
        let n = state.sample_buf.len().min(self.sample_buf.capacity());
        self.sample_buf.extend_from_slice(&state.sample_buf[..n]);
    }
}
