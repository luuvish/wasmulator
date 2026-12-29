// SPDX-License-Identifier: MIT
//! NEC PC-8801 audio subsystem: Yamaha YM2203 (OPN) / YM2608 (OPNA Sound Board II) +
//! hardware beeper (`$40` bit 5 2.4 kHz tone + bit 7 1-bit click) mixed into
//! `runtime-common`'s 16-tap+ SIMD windowed-Sinc 48 kHz `DrcResampler`.
//!
//! Zero heap allocations and zero `dyn` dispatch in sample-generation hot loops.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime_common::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_opn::{OpnChip, OpnSnapshot, OpnVariant};
use wasmulator_sound_psg::PsgIoPorts;

use crate::profile::Pc88Profile;

/// Pre-allocated stereo sample buffer capacity (4096 stereo frames = 8192 `f32` values).
const SAMPLE_BUF_CAPACITY: usize = 8192;

/// 1st-order DC-blocking high-pass filter coefficient at ~55.47 kHz (`fc ≈ 26 Hz`).
const DC_BLOCK_ALPHA: f32 = 0.9970;

/// Gain applied to PC-8801 2.4 kHz beep / 1-bit sing speaker.
const BEEP_GAIN: f32 = 0.22;

/// Fixed-point 2400 Hz beep half-period phase step scaled by 256 (`55466.67 / 4800 ≈ 11.555` samples).
const BEEP_HALF_PERIOD_FP8: u32 = 2_958;

/// Serializable deterministic SaveState snapshot of [`Pc88Audio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pc88AudioState {
    pub opn: OpnSnapshot,
    pub resampler: DrcResamplerSnapshot,
    pub beep_on: bool,
    pub sing_bit: bool,
    pub beep_phase_fp8: u32,
    pub beep_high: bool,
    pub hp_prev_in_l: f32,
    pub hp_prev_in_r: f32,
    pub hp_prev_out_l: f32,
    pub hp_prev_out_r: f32,
    pub sample_buf: Vec<f32>,
}

/// Thin zero-cost wrapper counting stereo frames emitted into an [`AudioSink`].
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
        // Zero-allocation post-resampler safety clamp so windowed-Sinc overshoot never exceeds
        // [-1.0, 1.0] or emits non-finite values.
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

/// Unified PC-8801 audio engine owning `OpnChip` (`Ym2203` or `Ym2608`), beeper, and `DrcResampler`.
pub struct Pc88Audio {
    pub opn: OpnChip,
    beep_on: bool,
    sing_bit: bool,
    beep_phase_fp8: u32,
    beep_high: bool,
    hp_prev_in_l: f32,
    hp_prev_in_r: f32,
    hp_prev_out_l: f32,
    hp_prev_out_r: f32,
    resampler: DrcResampler,
    sample_buf: Vec<f32>,
}

impl Pc88Audio {
    /// Creates a new audio subsystem matching `profile` (`Ym2203` @ 4 MHz or `Ym2608` @ 8 MHz).
    pub fn new(profile: Pc88Profile) -> Self {
        let opn = OpnChip::new(profile.opn_variant(), profile.opn_clock_hz());
        let native_rate = opn.sample_rate_hz();
        Self {
            opn,
            beep_on: false,
            sing_bit: false,
            beep_phase_fp8: 0,
            beep_high: false,
            hp_prev_in_l: 0.0,
            hp_prev_in_r: 0.0,
            hp_prev_out_l: 0.0,
            hp_prev_out_r: 0.0,
            resampler: DrcResampler::new(DrcConfig::new(
                native_rate,
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
            sample_buf: Vec::with_capacity(SAMPLE_BUF_CAPACITY),
        }
    }

    /// Reconfigures the OPN variant/clock for `profile` and resets audio state.
    pub fn reconfigure(&mut self, profile: Pc88Profile) {
        self.opn = OpnChip::new(profile.opn_variant(), profile.opn_clock_hz());
        self.beep_on = false;
        self.sing_bit = false;
        self.beep_phase_fp8 = 0;
        self.beep_high = false;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.resampler.reset();
        self.resampler.set_rates(
            self.opn.sample_rate_hz(),
            f64::from(CANONICAL_SAMPLE_RATE_HZ),
        );
        self.sample_buf.clear();
    }

    /// Resets sound chip, beeper, and resampler deterministically.
    pub fn reset(&mut self) {
        self.opn.reset();
        self.beep_on = false;
        self.sing_bit = false;
        self.beep_phase_fp8 = 0;
        self.beep_high = false;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.resampler.reset();
        self.sample_buf.clear();
    }

    /// Returns the active OPN chip variant (`Ym2203` or `Ym2608`).
    #[inline]
    pub const fn variant(&self) -> OpnVariant {
        self.opn.variant()
    }

    /// Updates port `$40` beeper bits (`bit 5` = 2.4 kHz beep tone, `bit 7` = 1-bit sing click).
    #[inline]
    pub fn set_beeper(&mut self, beep_on: bool, sing_bit: bool) {
        self.beep_on = beep_on;
        self.sing_bit = sing_bit;
    }

    /// Returns `true` when the OPN/OPNA timer or ADPCM IRQ line is currently asserted.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.opn.irq_pending()
    }

    /// Writes OPN/OPNA Port 0 address register (`$44`).
    #[inline]
    pub fn write_port0_addr(&mut self, addr: u8) {
        self.opn.write_addr_port0(addr);
    }

    /// Writes OPN/OPNA Port 0 data register (`$45`).
    #[inline]
    pub fn write_port0_data<I: PsgIoPorts>(&mut self, val: u8, io: &mut I) {
        self.opn.write_data_port0(val, io);
    }

    /// Reads OPN/OPNA Port 0 primary status (`$44`).
    #[inline]
    pub const fn read_port0_status(&self) -> u8 {
        self.opn.read_status()
    }

    /// Reads OPN/OPNA Port 0 data (`$45`: SSG registers + joypad/mouse I/O + YM2608 `$FF` ID).
    #[inline]
    pub fn read_port0_data<I: PsgIoPorts>(&mut self, io: &mut I) -> u8 {
        self.opn.read_data_port0(io)
    }

    /// Writes YM2608 OPNA Port 1 address register (`$46`, no-op on YM2203).
    #[inline]
    pub fn write_port1_addr(&mut self, addr: u8) {
        self.opn.write_addr_port1(addr);
    }

    /// Writes YM2608 OPNA Port 1 data register (`$47`, no-op on YM2203).
    #[inline]
    pub fn write_port1_data<I: PsgIoPorts>(&mut self, val: u8, io: &mut I) {
        self.opn.write_data_port1(val, io);
    }

    /// Reads YM2608 OPNA Port 1 extended status (`$46`; returns `0xFF` on YM2203 for hardware detection).
    #[inline]
    pub fn read_port1_status(&self) -> u8 {
        if matches!(self.opn.variant(), OpnVariant::Ym2608) {
            self.opn.read_status_ext()
        } else {
            0xFF
        }
    }

    /// Reads YM2608 OPNA Port 1 data register (`$47`; returns `0xFF` on YM2203).
    #[inline]
    pub fn read_port1_data(&mut self) -> u8 {
        if matches!(self.opn.variant(), OpnVariant::Ym2608) {
            self.opn.read_data_port1()
        } else {
            0xFF
        }
    }

    /// Advances OPN/OPNA and beeper by `master_cycles` (1:1 with active Main CPU clock:
    /// `3.9936 MHz` on `Mk2Sr` YM2203, `7.9872 MHz` on `Ma` YM2608).
    ///
    /// Zero heap allocations and zero dynamic dispatch in the hot loop.
    #[inline]
    pub fn advance_cycles<I: PsgIoPorts>(&mut self, master_cycles: u32, io: &mut I) {
        if master_cycles == 0 {
            return;
        }
        let beep_on = self.beep_on;
        let sing_bit = self.sing_bit;
        let mut beep_phase = self.beep_phase_fp8;
        let mut beep_high = self.beep_high;
        let mut hp_in_l = self.hp_prev_in_l;
        let mut hp_in_r = self.hp_prev_in_r;
        let mut hp_out_l = self.hp_prev_out_l;
        let mut hp_out_r = self.hp_prev_out_r;
        let buf = &mut self.sample_buf;

        self.opn.step_cycles(master_cycles, io, |opn_l, opn_r| {
            let mut beep_s = 0.0f32;
            if beep_on {
                beep_phase += 256;
                if beep_phase >= BEEP_HALF_PERIOD_FP8 {
                    beep_phase -= BEEP_HALF_PERIOD_FP8;
                    beep_high = !beep_high;
                }
                beep_s += if beep_high { BEEP_GAIN } else { -BEEP_GAIN };
            } else {
                beep_phase = 0;
                beep_high = false;
            }
            if sing_bit {
                beep_s += BEEP_GAIN;
            }

            let raw_l = opn_l + beep_s;
            let raw_r = opn_r + beep_s;

            let out_l = raw_l - hp_in_l + DC_BLOCK_ALPHA * hp_out_l;
            hp_in_l = raw_l;
            hp_out_l = out_l;

            let out_r = raw_r - hp_in_r + DC_BLOCK_ALPHA * hp_out_r;
            hp_in_r = raw_r;
            hp_out_r = out_r;

            if buf.len() + 2 <= buf.capacity() {
                buf.push(out_l.clamp(-1.0, 1.0));
                buf.push(out_r.clamp(-1.0, 1.0));
            }
        });

        self.beep_phase_fp8 = beep_phase;
        self.beep_high = beep_high;
        self.hp_prev_in_l = hp_in_l;
        self.hp_prev_in_r = hp_in_r;
        self.hp_prev_out_l = hp_out_l;
        self.hp_prev_out_r = hp_out_r;
    }

    /// Resamples all buffered stereo frames through the 16-tap+ SIMD windowed-Sinc `DrcResampler`
    /// into `sink`, returning the exact count of output stereo frames written.
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let out_rate = f64::from(sink.sample_rate_hz().max(8_000));
        self.resampler
            .set_rates(self.opn.sample_rate_hz(), out_rate);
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

    /// Captures deterministic audio SaveState.
    pub fn save_state(&self) -> Pc88AudioState {
        Pc88AudioState {
            opn: self.opn.save_snapshot(),
            resampler: self.resampler.snapshot(),
            beep_on: self.beep_on,
            sing_bit: self.sing_bit,
            beep_phase_fp8: self.beep_phase_fp8,
            beep_high: self.beep_high,
            hp_prev_in_l: self.hp_prev_in_l,
            hp_prev_in_r: self.hp_prev_in_r,
            hp_prev_out_l: self.hp_prev_out_l,
            hp_prev_out_r: self.hp_prev_out_r,
            sample_buf: self.sample_buf.clone(),
        }
    }

    /// Restores deterministic audio SaveState.
    pub fn load_state(&mut self, state: &Pc88AudioState) {
        self.opn.load_snapshot(&state.opn);
        self.resampler.restore(&state.resampler);
        self.beep_on = state.beep_on;
        self.sing_bit = state.sing_bit;
        self.beep_phase_fp8 = state.beep_phase_fp8;
        self.beep_high = state.beep_high;
        self.hp_prev_in_l = state.hp_prev_in_l;
        self.hp_prev_in_r = state.hp_prev_in_r;
        self.hp_prev_out_l = state.hp_prev_out_l;
        self.hp_prev_out_r = state.hp_prev_out_r;
        self.sample_buf.clear();
        let n = state.sample_buf.len().min(self.sample_buf.capacity());
        self.sample_buf.extend_from_slice(&state.sample_buf[..n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::VecAudioSink;
    use wasmulator_sound_psg::NoIoPorts;

    #[test]
    fn opn_and_opna_produce_48khz_audio_and_timer_irq() {
        for profile in [Pc88Profile::Mk2Sr, Pc88Profile::Ma] {
            let mut audio = Pc88Audio::new(profile);
            let mut io = NoIoPorts;

            // Configure SSG Ch A audible tone and Timer A short overflow
            audio.write_port0_addr(0x00);
            audio.write_port0_data(0x80, &mut io);
            audio.write_port0_addr(0x01);
            audio.write_port0_data(0x00, &mut io);
            audio.write_port0_addr(0x07);
            audio.write_port0_data(0x3E, &mut io);
            audio.write_port0_addr(0x08);
            audio.write_port0_data(0x0F, &mut io);

            audio.write_port0_addr(0x24);
            audio.write_port0_data(0xFF, &mut io);
            audio.write_port0_addr(0x25);
            audio.write_port0_data(0x00, &mut io);
            audio.write_port0_addr(0x27);
            audio.write_port0_data(0x05, &mut io); // Enable + Load Timer A

            let frame_cycles = profile.cycles_per_frame(crate::profile::Pc88BootMode::V2);
            audio.advance_cycles(frame_cycles, &mut io);
            assert!(audio.irq_pending(), "Timer A IRQ must fire for {profile:?}");

            let mut sink = VecAudioSink::with_capacity_frames(2048);
            let frames = audio.flush_audio(&mut sink, 0.5);
            // ~55.42 Hz frame -> ~866 stereo frames at 48 kHz
            assert!(
                (850..=890).contains(&frames),
                "expected ~866 stereo frames at 48 kHz, got {frames}"
            );
            assert!(
                sink.samples().iter().any(|&s| s.abs() > 0.02),
                "audio output must be audible"
            );
        }
    }
}
