// SPDX-License-Identifier: MIT
//! Sega Mega Drive / Genesis audio subsystem:
//! - Yamaha YM2612 (OPN2) via `wasmulator-sound-opn` (`OpnVariant::Ym2612`, 6 FM channels,
//!   LFO, stereo panning, Ch3 special mode, Ch6 8-bit PCM DAC, optional discrete ladder effect)
//! - Sega DCSG PSG via `wasmulator-sound-sn76489` (`Sn76489::new_sega()`, 3 square + 1 noise)
//! - Master-clock catch-up mixer feeding `wasmulator-runtime`'s 16-tap+ SIMD windowed-Sinc
//!   48 kHz [`DrcResampler`] with zero per-frame/per-sample heap allocations.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_opn::{NoIoPorts, OpnChip, OpnSnapshot, OpnVariant};
use wasmulator_sound_sn76489::{Sn76489, Sn76489Snapshot};

use crate::profile::{MdEffectiveRegion, MD_M68K_CLOCK_DIV, MD_Z80_CLOCK_DIV};

/// Master clock cycles per internal YM2612 sample (`144 * 7 = 1008` master clocks).
pub const MD_MASTER_CYCLES_PER_FM_SAMPLE: u32 = 144 * MD_M68K_CLOCK_DIV;

/// Pre-allocated native stereo sample ring capacity (`4096` stereo frames = `8192` `f32`s).
const SAMPLE_BUF_CAPACITY: usize = 8192;

/// 1st-order DC-blocking high-pass filter coefficient at ~53.27 kHz (`fc ≈ 25 Hz`).
const DC_BLOCK_ALPHA: f32 = 0.9970;

/// Relative PSG gain vs YM2612 stereo mix (authentic Mega Drive FM:PSG balance).
const PSG_MIX_GAIN: f32 = 0.28;

/// Guest-only deterministic SaveState snapshot of [`MdAudio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MdAudioSaveState {
    pub ym2612: OpnSnapshot,
    pub psg: Sn76489Snapshot,
    pub resampler: DrcResamplerSnapshot,
    pub master_accum: u32,
    pub psg_master_accum: u32,
    pub hp_prev_in_l: f32,
    pub hp_prev_in_r: f32,
    pub hp_prev_out_l: f32,
    pub hp_prev_out_r: f32,
    pub sample_buf: Vec<f32>,
}

/// Zero-allocation frame-counting adapter over [`AudioSink`].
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

/// Unified Mega Drive YM2612 + SN76489 audio engine with 48 kHz SIMD Sinc DRC resampling.
pub struct MdAudio {
    pub ym2612: OpnChip,
    pub psg: Sn76489,
    master_accum: u32,
    psg_master_accum: u32,
    hp_prev_in_l: f32,
    hp_prev_in_r: f32,
    hp_prev_out_l: f32,
    hp_prev_out_r: f32,
    ext_l: f32,
    ext_r: f32,
    resampler: DrcResampler,
    sample_buf: Vec<f32>,
}

impl MdAudio {
    /// Creates a new Mega Drive audio subsystem configured for `region` and `ym2612_ladder`.
    pub fn new(region: MdEffectiveRegion, ym2612_ladder: bool) -> Self {
        let mut ym2612 = OpnChip::new(OpnVariant::Ym2612, region.m68k_clock_hz());
        ym2612.set_ladder_effect(ym2612_ladder);
        let native_rate = ym2612.sample_rate_hz();
        Self {
            ym2612,
            psg: Sn76489::new_sega(),
            master_accum: 0,
            psg_master_accum: 0,
            hp_prev_in_l: 0.0,
            hp_prev_in_r: 0.0,
            hp_prev_out_l: 0.0,
            hp_prev_out_r: 0.0,
            ext_l: 0.0,
            ext_r: 0.0,
            resampler: DrcResampler::new(DrcConfig::new(
                native_rate,
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
            sample_buf: Vec::with_capacity(SAMPLE_BUF_CAPACITY),
        }
    }

    /// Reconfigures YM2612 clock & resampler native rate when NTSC/PAL region changes.
    pub fn reconfigure_region(&mut self, region: MdEffectiveRegion) {
        let ladder = self.ym2612.ladder_effect();
        self.ym2612 = OpnChip::new(OpnVariant::Ym2612, region.m68k_clock_hz());
        self.ym2612.set_ladder_effect(ladder);
        self.psg.reset();
        self.master_accum = 0;
        self.psg_master_accum = 0;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.ext_l = 0.0;
        self.ext_r = 0.0;
        self.resampler.reset();
        self.resampler.set_rates(
            self.ym2612.sample_rate_hz(),
            f64::from(CANONICAL_SAMPLE_RATE_HZ),
        );
        self.sample_buf.clear();
    }

    /// Resets YM2612, PSG, DC-blocker, and DRC resampler to deterministic power-on state.
    pub fn reset(&mut self) {
        self.ym2612.reset();
        self.psg.reset();
        self.master_accum = 0;
        self.psg_master_accum = 0;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.ext_l = 0.0;
        self.ext_r = 0.0;
        self.resampler.reset();
        self.sample_buf.clear();
    }

    /// Resets only the YM2612 (invoked when 68k asserts Z80/YM2612 `/RESET` at `$A11200`).
    #[inline]
    pub fn reset_ym2612(&mut self) {
        self.ym2612.reset();
    }

    /// Toggles discrete YM2612 9-bit DAC crossover ladder quantization.
    #[inline]
    pub fn set_ym2612_ladder(&mut self, enabled: bool) {
        self.ym2612.set_ladder_effect(enabled);
    }

    #[inline]
    pub const fn ym2612_ladder(&self) -> bool {
        self.ym2612.ladder_effect()
    }

    /// Writes a YM2612 port register (`port = 0..=3`: Addr0, Data0, Addr1, Data1).
    #[inline]
    pub fn write_ym2612(&mut self, port: u8, val: u8) {
        let mut io = NoIoPorts;
        match port & 3 {
            0 => self.ym2612.write_addr_port0(val),
            1 => self.ym2612.write_data_port0(val, &mut io),
            2 => self.ym2612.write_addr_port1(val),
            _ => self.ym2612.write_data_port1(val, &mut io),
        }
    }

    /// Reads YM2612 status register (mirrored across all 4 port addresses on YM2612).
    #[inline]
    pub const fn read_ym2612_status(&self) -> u8 {
        self.ym2612.read_status()
    }

    /// Writes one byte to the Sega DCSG SN76489 PSG port (`$C00011` / Z80 `$7F11`).
    #[inline]
    pub fn write_psg(&mut self, val: u8) {
        self.psg.write(val);
    }

    /// Native internal YM2612+PSG sample rate in Hz (`~53,267 Hz` NTSC / `~52,781 Hz` PAL).
    #[inline]
    pub fn native_sample_rate_hz(&self) -> f64 {
        self.ym2612.sample_rate_hz()
    }

    /// Latches an external stereo `f32` audio input (such as Sega 32X dual-channel PWM DAC output)
    /// to be summed alongside YM2612 + SN76489 during subsequent [`Self::advance_master_cycles`]
    /// calls. Callers persisting external audio state should re-apply the latched level after
    /// [`Self::load_state`].
    #[inline]
    pub fn set_external_stereo_f32(&mut self, left: f32, right: f32) {
        self.ext_l = left;
        self.ext_r = right;
    }

    /// Latches an external signed 16-bit stereo PCM input (`i16` normalized by `1 / 32768.0`)
    /// alongside YM2612 + SN76489.
    #[inline]
    pub fn set_external_stereo_i16(&mut self, left: i16, right: i16) {
        self.ext_l = f32::from(left) / 32768.0;
        self.ext_r = f32::from(right) / 32768.0;
    }

    /// Returns the currently latched external stereo `f32` input `(left, right)`.
    #[inline]
    pub const fn external_stereo_f32(&self) -> (f32, f32) {
        (self.ext_l, self.ext_r)
    }

    /// Steps YM2612 + SN76489 by exactly one native FM sample (`MD_MASTER_CYCLES_PER_FM_SAMPLE`)
    /// and returns the pre-DC-block stereo `(left, right)` `f32` sample without enqueueing it.
    #[inline]
    pub fn step_native_sample_raw(&mut self) -> (f32, f32) {
        let mut io = NoIoPorts;
        let (fm_l, fm_r) = self.ym2612.step_sample(&mut io);

        // Advance SN76489 by exact `1008 / 15 = 67.2` PSG input clocks per YM2612 sample.
        self.psg_master_accum += MD_MASTER_CYCLES_PER_FM_SAMPLE;
        let psg_cyc = self.psg_master_accum / MD_Z80_CLOCK_DIV;
        self.psg_master_accum %= MD_Z80_CLOCK_DIV;
        let (psg_l, psg_r) = self.psg.tick_stereo_f32(psg_cyc);

        (fm_l + psg_l * PSG_MIX_GAIN, fm_r + psg_r * PSG_MIX_GAIN)
    }

    /// Steps YM2612 + SN76489 by exactly one native FM sample (`MD_MASTER_CYCLES_PER_FM_SAMPLE`),
    /// applies the DC-blocking filter, and returns the clamped stereo `(left, right)` `f32` sample
    /// so composite engines (e.g. `sys-32x`) can mix MD + external audio into one resampler.
    #[inline]
    pub fn step_native_sample(&mut self) -> (f32, f32) {
        let (raw_l, raw_r) = self.step_native_sample_raw();
        let out_l = raw_l - self.hp_prev_in_l + DC_BLOCK_ALPHA * self.hp_prev_out_l;
        self.hp_prev_in_l = raw_l;
        self.hp_prev_out_l = out_l;

        let out_r = raw_r - self.hp_prev_in_r + DC_BLOCK_ALPHA * self.hp_prev_out_r;
        self.hp_prev_in_r = raw_r;
        self.hp_prev_out_r = out_r;

        (out_l.clamp(-1.0, 1.0), out_r.clamp(-1.0, 1.0))
    }

    /// Applies the DC-blocking high-pass filter to a pre-mixed native stereo sample (e.g.
    /// YM2612 + PSG + 32X PWM) and enqueues it for [`Self::flush_audio`]'s `DrcResampler`.
    #[inline]
    pub fn push_dc_blocked_native_sample(&mut self, raw_l: f32, raw_r: f32) {
        let out_l = raw_l - self.hp_prev_in_l + DC_BLOCK_ALPHA * self.hp_prev_out_l;
        self.hp_prev_in_l = raw_l;
        self.hp_prev_out_l = out_l;

        let out_r = raw_r - self.hp_prev_in_r + DC_BLOCK_ALPHA * self.hp_prev_out_r;
        self.hp_prev_in_r = raw_r;
        self.hp_prev_out_r = out_r;

        if self.sample_buf.len() + 2 <= self.sample_buf.capacity() {
            self.sample_buf.push(out_l.clamp(-1.0, 1.0));
            self.sample_buf.push(out_r.clamp(-1.0, 1.0));
        }
    }

    /// Enqueues an already-mixed, DC-blocked native-rate stereo `f32` sample into the
    /// [`DrcResampler`] input buffer for [`Self::flush_audio`].
    #[inline]
    pub fn push_mixed_native_sample(&mut self, left: f32, right: f32) {
        if self.sample_buf.len() + 2 <= self.sample_buf.capacity() {
            self.sample_buf.push(left.clamp(-1.0, 1.0));
            self.sample_buf.push(right.clamp(-1.0, 1.0));
        }
    }

    /// Advances YM2612 and SN76489 together by `master_cycles` (`53.69 MHz` NTSC / `53.20 MHz` PAL),
    /// summing the currently latched external stereo input (zero on base Mega Drive).
    ///
    /// Zero heap allocations and zero dynamic dispatch in the hot loop.
    #[inline]
    pub fn advance_master_cycles(&mut self, master_cycles: u32) {
        let (ext_l, ext_r) = (self.ext_l, self.ext_r);
        self.advance_master_cycles_with_mixer(master_cycles, || (ext_l, ext_r));
    }

    /// Advances YM2612 and SN76489 by `master_cycles`, summing a constant external stereo `f32`
    /// sample `(ext_l, ext_r)` into every native FM tick before the DC-blocker & `DrcResampler`.
    #[inline]
    pub fn advance_master_cycles_with_external(
        &mut self,
        master_cycles: u32,
        ext_l: f32,
        ext_r: f32,
    ) {
        self.advance_master_cycles_with_mixer(master_cycles, || (ext_l, ext_r));
    }

    /// Advances YM2612 and SN76489 by `master_cycles`, summing a constant external stereo `i16`
    /// sample `(ext_l, ext_r)` (normalized by `1 / 32768.0`) before the DC-blocker & `DrcResampler`.
    #[inline]
    pub fn advance_master_cycles_with_external_i16(
        &mut self,
        master_cycles: u32,
        ext_l: i16,
        ext_r: i16,
    ) {
        self.advance_master_cycles_with_external(
            master_cycles,
            f32::from(ext_l) / 32768.0,
            f32::from(ext_r) / 32768.0,
        );
    }

    /// Advances YM2612 and SN76489 by `master_cycles`, invoking `external_sample` once per native
    /// FM sample (`MD_MASTER_CYCLES_PER_FM_SAMPLE` master cycles) to obtain an external stereo
    /// `f32` sample (such as Sega 32X dual-channel PWM) mixed directly into the DC-blocker and
    /// 48 kHz [`DrcResampler`]. Zero heap allocations and zero dynamic dispatch.
    #[inline]
    pub fn advance_master_cycles_with_mixer<F>(
        &mut self,
        master_cycles: u32,
        mut external_sample: F,
    ) where
        F: FnMut() -> (f32, f32),
    {
        if master_cycles == 0 {
            return;
        }
        let total = self.master_accum.saturating_add(master_cycles);
        let samples = total / MD_MASTER_CYCLES_PER_FM_SAMPLE;
        self.master_accum = total % MD_MASTER_CYCLES_PER_FM_SAMPLE;
        if samples == 0 {
            return;
        }

        let mut io = NoIoPorts;
        let mut psg_accum = self.psg_master_accum;
        let mut hp_in_l = self.hp_prev_in_l;
        let mut hp_in_r = self.hp_prev_in_r;
        let mut hp_out_l = self.hp_prev_out_l;
        let mut hp_out_r = self.hp_prev_out_r;
        let buf = &mut self.sample_buf;

        for _ in 0..samples {
            let (fm_l, fm_r) = self.ym2612.step_sample(&mut io);

            // Advance SN76489 by exact `1008 / 15 = 67.2` PSG input clocks per YM2612 sample.
            psg_accum += MD_MASTER_CYCLES_PER_FM_SAMPLE;
            let psg_cyc = psg_accum / MD_Z80_CLOCK_DIV;
            psg_accum %= MD_Z80_CLOCK_DIV;
            let (psg_l, psg_r) = self.psg.tick_stereo_f32(psg_cyc);

            let (ext_l, ext_r) = external_sample();
            let mut raw_l = fm_l + psg_l * PSG_MIX_GAIN;
            let mut raw_r = fm_r + psg_r * PSG_MIX_GAIN;
            if ext_l != 0.0 {
                raw_l += ext_l;
            }
            if ext_r != 0.0 {
                raw_r += ext_r;
            }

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
        }

        self.psg_master_accum = psg_accum;
        self.hp_prev_in_l = hp_in_l;
        self.hp_prev_in_r = hp_in_r;
        self.hp_prev_out_l = hp_out_l;
        self.hp_prev_out_r = hp_out_r;
    }

    /// Resamples buffered native YM2612+PSG stereo audio through the 16-tap+ SIMD windowed-Sinc
    /// [`DrcResampler`] into `sink`, returning stereo frames produced.
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let out_rate = f64::from(sink.sample_rate_hz().max(8_000));
        self.resampler
            .set_rates(self.ym2612.sample_rate_hz(), out_rate);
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

    pub fn save_state(&self) -> MdAudioSaveState {
        MdAudioSaveState {
            ym2612: self.ym2612.save_snapshot(),
            psg: self.psg.snapshot(),
            resampler: self.resampler.snapshot(),
            master_accum: self.master_accum,
            psg_master_accum: self.psg_master_accum,
            hp_prev_in_l: self.hp_prev_in_l,
            hp_prev_in_r: self.hp_prev_in_r,
            hp_prev_out_l: self.hp_prev_out_l,
            hp_prev_out_r: self.hp_prev_out_r,
            sample_buf: self.sample_buf.clone(),
        }
    }

    pub fn load_state(&mut self, st: &MdAudioSaveState) {
        self.ym2612.load_snapshot(&st.ym2612);
        self.psg.restore(&st.psg);
        self.resampler.restore(&st.resampler);
        self.master_accum = st.master_accum;
        self.psg_master_accum = st.psg_master_accum;
        self.hp_prev_in_l = st.hp_prev_in_l;
        self.hp_prev_in_r = st.hp_prev_in_r;
        self.hp_prev_out_l = st.hp_prev_out_l;
        self.hp_prev_out_r = st.hp_prev_out_r;
        self.sample_buf.clear();
        let n = st.sample_buf.len().min(self.sample_buf.capacity());
        self.sample_buf.extend_from_slice(&st.sample_buf[..n]);
    }
}
