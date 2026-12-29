// SPDX-License-Identifier: MIT
//! Unified Sega Master System / Game Gear / SG-1000 Audio Mixer:
//! - **SN76489 / Sega DCSG PSG** (`wasmulator-sound-sn76489`) with Game Gear `$06` stereo panning
//! - **Yamaha YM2413 (OPLL) FM Sound Unit** (`wasmulator-sound-opll`) on ports `$F0`/`$F1`/`$F2`
//! - Routed through `wasmulator-runtime-common`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**
//!
//! Zero heap allocations and zero dynamic dispatch in per-sample / per-frame hot paths.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime_common::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_opll::{Opll, OpllVariant};
use wasmulator_sound_sn76489::{Sn76489, DEFAULT_STEREO_PAN};

use crate::profile::{SmsEffectiveProfile, SmsFmMode, SMS_NTSC_Z80_CLOCK_HZ};

/// Z80 cycles per intermediate stereo mix sample pushed into `DrcResampler`.
/// `3,579,545 / 36 ≈ 99,431.8 Hz` (NTSC) / `3,546,895 / 36 ≈ 98,524.9 Hz` (PAL) (~2.07× 48 kHz).
pub const AUDIO_STEP_CYCLES: u32 = 36;

/// Pre-allocated stereo sample buffer capacity (4096 stereo frames = 8192 `f32` values).
const SAMPLE_BUF_CAPACITY: usize = 8192;

/// 1st-order DC-blocking high-pass filter coefficient at ~99.4 kHz (`fc ≈ 31.6 Hz`).
const DC_BLOCK_ALPHA: f32 = 0.9980;

/// Balanced mix gain for SN76489 PSG channels.
const GAIN_PSG: f32 = 0.48;
/// Balanced mix gain for YM2413 FM Sound Unit (matching Japanese SMS balance vs PSG).
const GAIN_OPLL: f32 = 0.65;

/// Thin zero-cost wrapper counting stereo output frames pushed to `AudioSink`.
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

/// Guest-only SaveState snapshot for [`SmsAudio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmsAudioSaveState {
    pub psg: Sn76489,
    pub opll: Opll,
    pub profile: SmsEffectiveProfile,
    pub fm_mode: SmsFmMode,
    pub fm_probed: bool,
    pub opll_active: bool,
    pub fm_audio_ctrl: u8,
    pub step_accum: u32,
    pub hp_prev_in_l: f32,
    pub hp_prev_in_r: f32,
    pub hp_prev_out_l: f32,
    pub hp_prev_out_r: f32,
    pub resampler: DrcResamplerSnapshot,
    pub sample_buf: Vec<f32>,
}

/// Complete SMS / Game Gear / SG-1000 audio subsystem.
pub struct SmsAudio {
    pub psg: Sn76489,
    pub opll: Opll,
    pub profile: SmsEffectiveProfile,
    pub fm_mode: SmsFmMode,
    /// True once guest software probes `$F2` in `Auto` mode on SMS NTSC/PAL.
    pub fm_probed: bool,
    /// Lazy activation flag: avoids stepping YM2413 when no FM registers have been written.
    pub opll_active: bool,
    /// Port `$F2` audio control register (`0=PSG`, `1=FM`, `2=Mute`, `3=PSG+FM`).
    pub fm_audio_ctrl: u8,

    step_accum: u32,
    hp_prev_in_l: f32,
    hp_prev_in_r: f32,
    hp_prev_out_l: f32,
    hp_prev_out_r: f32,
    resampler: DrcResampler,
    sample_buf: Vec<f32>,
}

impl SmsAudio {
    /// Creates a new audio subsystem for `profile` and `fm_mode`.
    pub fn new(profile: SmsEffectiveProfile, fm_mode: SmsFmMode) -> Self {
        let psg = if profile.is_sg1000() {
            Sn76489::new_ti()
        } else {
            Sn76489::new_sega()
        };
        let in_rate = f64::from(profile.z80_clock_hz()) / f64::from(AUDIO_STEP_CYCLES);
        Self {
            psg,
            opll: Opll::new(OpllVariant::Ym2413),
            profile,
            fm_mode,
            fm_probed: false,
            opll_active: false,
            fm_audio_ctrl: 0x00,
            step_accum: 0,
            hp_prev_in_l: 0.0,
            hp_prev_in_r: 0.0,
            hp_prev_out_l: 0.0,
            hp_prev_out_r: 0.0,
            resampler: DrcResampler::new(DrcConfig::new(
                in_rate,
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
            sample_buf: Vec::with_capacity(SAMPLE_BUF_CAPACITY),
        }
    }

    /// Resets PSG, YM2413, FM control, filters, and DRC resampler to power-on state.
    pub fn reset(&mut self, profile: SmsEffectiveProfile) {
        self.profile = profile;
        self.psg = if profile.is_sg1000() {
            Sn76489::new_ti()
        } else {
            Sn76489::new_sega()
        };
        self.psg.write_stereo(DEFAULT_STEREO_PAN);
        self.opll.reset();
        self.fm_probed = false;
        self.opll_active = false;
        self.fm_audio_ctrl = 0x00;
        self.step_accum = 0;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        let in_rate = f64::from(profile.z80_clock_hz()) / f64::from(AUDIO_STEP_CYCLES);
        self.resampler
            .set_rates(in_rate, f64::from(CANONICAL_SAMPLE_RATE_HZ));
        self.resampler.reset();
        self.sample_buf.clear();
    }

    /// Updates FM Sound Unit host policy (`Auto`, `On`, `Off`).
    #[inline]
    pub fn set_fm_mode(&mut self, mode: SmsFmMode) {
        self.fm_mode = mode;
        if mode == SmsFmMode::Off {
            self.opll_active = false;
        }
    }

    /// Returns `true` if the YM2413 FM Sound Unit hardware is currently present/visible.
    #[inline]
    pub const fn fm_hardware_present(&self) -> bool {
        if !self.profile.supports_fm_unit() {
            return false;
        }
        match self.fm_mode {
            SmsFmMode::Off => false,
            SmsFmMode::On => true,
            SmsFmMode::Auto => self.profile.is_japan() || self.fm_probed,
        }
    }

    /// Writes a byte to the SN76489 PSG port (`$7E`/`$7F`).
    #[inline]
    pub fn write_psg(&mut self, val: u8) {
        self.psg.write(val);
    }

    /// Writes the Game Gear stereo panning register (`$06`). Ignored on non-GG profiles.
    #[inline]
    pub fn write_gg_stereo(&mut self, val: u8) {
        if self.profile.is_game_gear() {
            self.psg.write_stereo(val);
        }
    }

    /// Writes the YM2413 address latch port (`$F0`).
    #[inline]
    pub fn write_fm_addr(&mut self, val: u8) {
        if self.fm_hardware_present() {
            self.opll_active = true;
            self.opll.write_address(val);
        }
    }

    /// Writes the YM2413 data port (`$F1`).
    #[inline]
    pub fn write_fm_data(&mut self, val: u8) {
        if self.fm_hardware_present() {
            self.opll_active = true;
            self.opll.write_data(val);
        }
    }

    /// Writes the Japanese SMS FM Sound Unit audio control port (`$F2`).
    /// - `0` (`0b00`): PSG only
    /// - `1` (`0b01`): FM only
    /// - `2` (`0b10`): Mute both
    /// - `3` (`0b11`): PSG + FM both enabled
    #[inline]
    pub fn write_fm_ctrl(&mut self, val: u8) {
        if !self.profile.supports_fm_unit() || self.fm_mode == SmsFmMode::Off {
            return;
        }
        if self.fm_mode == SmsFmMode::Auto {
            self.fm_probed = true;
        }
        self.fm_audio_ctrl = val & 0x03;
    }

    /// Reads port `$F2`: returns `fm_audio_ctrl & 0x03` when FM Sound Unit is present, else `0xFF`.
    #[inline]
    pub const fn read_fm_ctrl(&self) -> u8 {
        if self.fm_hardware_present() {
            self.fm_audio_ctrl & 0x03
        } else {
            0xFF
        }
    }

    /// Advances PSG + YM2413 by `z80_cycles` and appends mixed stereo samples every `36` cycles.
    #[inline]
    pub fn advance_cycles(&mut self, mut z80_cycles: u32) {
        if z80_cycles == 0 {
            return;
        }

        let fm_present = self.fm_hardware_present();
        let psg_out_enabled = !fm_present || matches!(self.fm_audio_ctrl & 0x03, 0 | 3);
        let fm_out_enabled = fm_present && (self.fm_audio_ctrl & 0x01) != 0;
        let run_opll = fm_present && self.opll_active;

        while z80_cycles > 0 {
            let until_sample = AUDIO_STEP_CYCLES - self.step_accum;
            let step = z80_cycles.min(until_sample);
            z80_cycles -= step;

            self.psg.step_cycles(step);
            if run_opll {
                self.opll.step_cycles(step);
            }

            self.step_accum += step;
            if self.step_accum >= AUDIO_STEP_CYCLES {
                self.step_accum = 0;

                let (psg_l, psg_r) = if psg_out_enabled {
                    let (l, r) = self.psg.sample_stereo_f32();
                    (l * GAIN_PSG, r * GAIN_PSG)
                } else {
                    (0.0, 0.0)
                };

                let fm_s = if run_opll && fm_out_enabled {
                    self.opll.current_sample_f32() * GAIN_OPLL
                } else {
                    0.0
                };

                let raw_l = psg_l + fm_s;
                let raw_r = psg_r + fm_s;

                // 1st-order DC-blocking high-pass filter removes flat-high PCM DC offset cleanly.
                let hp_l = raw_l - self.hp_prev_in_l + DC_BLOCK_ALPHA * self.hp_prev_out_l;
                self.hp_prev_in_l = raw_l;
                self.hp_prev_out_l = hp_l;

                let hp_r = raw_r - self.hp_prev_in_r + DC_BLOCK_ALPHA * self.hp_prev_out_r;
                self.hp_prev_in_r = raw_r;
                self.hp_prev_out_r = hp_r;

                if self.sample_buf.len() + 2 <= self.sample_buf.capacity() {
                    self.sample_buf.push(hp_l.clamp(-1.0, 1.0));
                    self.sample_buf.push(hp_r.clamp(-1.0, 1.0));
                }
            }
        }
    }

    /// Resamples all buffered intermediate stereo samples through the 16-tap+ SIMD windowed-Sinc
    /// `DrcResampler` directly into `sink`, returning exact stereo output frame count.
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let in_rate = f64::from(self.profile.z80_clock_hz()) / f64::from(AUDIO_STEP_CYCLES);
        let out_rate = f64::from(sink.sample_rate_hz().max(8_000));
        self.resampler.set_rates(in_rate, out_rate);
        self.resampler.update_drc(drc_fill_ratio);

        let mut counting = CountingAudioSink {
            inner: sink,
            frames_written: 0,
        };
        if !self.sample_buf.is_empty() {
            for pair in self.sample_buf.chunks_exact(2) {
                self.resampler.push_stereo(pair[0], pair[1], &mut counting);
            }
            self.resampler.flush(&mut counting);
            self.sample_buf.clear();
        }
        counting.frames_written
    }

    /// Intermediate sample rate helper (NTSC default).
    #[inline]
    pub fn intermediate_sample_rate_hz(&self) -> f64 {
        f64::from(self.profile.z80_clock_hz().max(SMS_NTSC_Z80_CLOCK_HZ / 2))
            / f64::from(AUDIO_STEP_CYCLES)
    }

    /// Captures guest-only deterministic SaveState snapshot.
    pub fn save_state(&self) -> SmsAudioSaveState {
        SmsAudioSaveState {
            psg: self.psg.clone(),
            opll: self.opll.clone(),
            profile: self.profile,
            fm_mode: self.fm_mode,
            fm_probed: self.fm_probed,
            opll_active: self.opll_active,
            fm_audio_ctrl: self.fm_audio_ctrl,
            step_accum: self.step_accum,
            hp_prev_in_l: self.hp_prev_in_l,
            hp_prev_in_r: self.hp_prev_in_r,
            hp_prev_out_l: self.hp_prev_out_l,
            hp_prev_out_r: self.hp_prev_out_r,
            resampler: self.resampler.snapshot(),
            sample_buf: self.sample_buf.clone(),
        }
    }

    /// Restores guest-only deterministic SaveState snapshot.
    pub fn load_state(&mut self, state: SmsAudioSaveState) {
        self.psg = state.psg;
        self.opll = state.opll;
        self.profile = state.profile;
        self.fm_mode = state.fm_mode;
        self.fm_probed = state.fm_probed;
        self.opll_active = state.opll_active;
        self.fm_audio_ctrl = state.fm_audio_ctrl & 0x03;
        self.step_accum = state.step_accum.min(AUDIO_STEP_CYCLES - 1);
        self.hp_prev_in_l = state.hp_prev_in_l;
        self.hp_prev_in_r = state.hp_prev_in_r;
        self.hp_prev_out_l = state.hp_prev_out_l;
        self.hp_prev_out_r = state.hp_prev_out_r;
        self.resampler.restore(&state.resampler);
        self.sample_buf.clear();
        let copy_len = state.sample_buf.len().min(self.sample_buf.capacity());
        self.sample_buf
            .extend_from_slice(&state.sample_buf[..copy_len]);
    }
}
