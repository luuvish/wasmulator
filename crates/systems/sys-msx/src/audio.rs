// SPDX-License-Identifier: MIT
//! Unified MSX Audio Mixer (PSG + SCC/SCC+ + OPLL + Y8950 + OPL4 + PPI Key-Click) routed through
//! the shared 16-tap+ SIMD windowed-Sinc 48 kHz Dynamic Rate Control resampler (`DrcResampler`).
//!
//! - Zero heap allocations and zero `dyn` dispatch in per-sample / per-frame hot loops.
//! - Disabled or untouched expansion chips (OPLL, Y8950, OPL4) incur zero CPU cost until enabled
//!   and written by guest software.
//! - Exposes OPL4 runtime wavebank loading (`load_opl4_wavebank`, `opl4_wavebank_loaded`) and
//!   deterministic per-chip SaveState snapshots (`PSG`, `SCC`, `OPLL`, `Y8950`, `OPL4`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime_common::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_opl4::{Opl4, Opl4SaveState};
use wasmulator_sound_opll::{Opll, OpllVariant};
use wasmulator_sound_psg::{Psg, PsgIoPorts, PsgVariant};
use wasmulator_sound_y8950::Y8950;

use crate::profile::{MsxConfig, MsxProfile, MSX_Z80_CLOCK_HZ};
use crate::scc::Scc;
use crate::slots::SlotManager;

/// Z80 cycles per intermediate stereo mix sample pushed into the 16-tap Sinc `DrcResampler`.
/// `3,579,545 Hz / 36 = 99,431.805... Hz` (~2.07× oversampling of 48 kHz; cleanly anti-aliases
/// PSG & SCC harmonics while batching OPLL/Y8950/OPL4 efficiently).
pub const AUDIO_STEP_CYCLES: u32 = 36;

/// Exact intermediate stereo mix rate in Hz fed to `DrcResampler`.
pub const INTERMEDIATE_SAMPLE_RATE_HZ: f64 = (MSX_Z80_CLOCK_HZ as f64) / (AUDIO_STEP_CYCLES as f64);

/// Pre-allocated stereo sample buffer capacity (4096 stereo frames = 8192 `f32` values).
/// Covers >2 full PAL frames without ever reallocating.
const SAMPLE_BUF_CAPACITY: usize = 8192;

/// 1st-order DC-blocking high-pass coefficient at ~99.4 kHz (`fc ≈ 31.6 Hz`).
const DC_BLOCK_ALPHA: f32 = 0.9980;

// Balanced channel mix gains (prevents clipping when PSG + SCC + FM + PCM play together).
const GAIN_PSG: f32 = 0.35;
const GAIN_KEY_CLICK: f32 = 0.20;
const GAIN_SCC: f32 = 0.35;
const GAIN_OPLL: f32 = 0.70;
const GAIN_Y8950: f32 = 0.38;
const GAIN_OPL4: f32 = 0.42;

/// Serializable SaveState payload for the `"PSG"` section (PSG chip + mixer/DRC resampler state).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PsgSectionState {
    pub psg: Psg,
    pub resampler: DrcResamplerSnapshot,
    pub psg_half_cycle: u8,
    pub step_accum: u32,
    pub hp_prev_in_l: f32,
    pub hp_prev_in_r: f32,
    pub hp_prev_out_l: f32,
    pub hp_prev_out_r: f32,
    pub sample_buf: Vec<f32>,
}

/// Serializable SaveState payload for the `"SCC"` section (Cart A / Cart B SCC or SCC+ chips).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SccSectionState {
    pub cart_a_scc: Option<Scc>,
    pub cart_b_scc: Option<Scc>,
}

/// Serializable SaveState payload for the `"OPLL"` section (YM2413 MSX-MUSIC / FM-PAC).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpllSectionState {
    pub opll: Opll,
    pub enabled: bool,
    pub active: bool,
}

/// Serializable SaveState payload for the `"Y8950"` section (MSX-AUDIO FM + ADPCM + Timers).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Y8950SectionState {
    pub y8950: Y8950,
    pub enabled: bool,
    pub active: bool,
}

/// Serializable SaveState payload for the `"OPL4"` section (MoonSound FM + Wave SRAM, excluding
/// immutable wavebank ROM bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Opl4SectionState {
    pub opl4: Opl4SaveState,
    pub enabled: bool,
    pub active: bool,
}

/// Thin zero-cost wrapper counting exact stereo output frames emitted to `AudioSink`.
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

/// Unified MSX audio subsystem owning PSG, OPLL, Y8950, OPL4, and the 16-tap SIMD Sinc DRC resampler.
pub struct MsxAudioMixer {
    pub psg: Psg,
    pub opll: Opll,
    pub y8950: Y8950,
    pub opl4: Opl4,

    opll_enabled: bool,
    opll_active: bool,
    y8950_enabled: bool,
    y8950_active: bool,
    opl4_enabled: bool,
    opl4_active: bool,

    /// Exact Z80-to-PSG `/2` clock remainder (`0` or `1`).
    psg_half_cycle: u8,
    /// Exact cycle progress within the current `AUDIO_STEP_CYCLES` (36-cycle) mix period.
    step_accum: u32,

    // Stereo 1st-order DC-blocking high-pass filter state
    hp_prev_in_l: f32,
    hp_prev_in_r: f32,
    hp_prev_out_l: f32,
    hp_prev_out_r: f32,

    resampler: DrcResampler,
    sample_buf: Vec<f32>,
}

impl MsxAudioMixer {
    /// Creates a new MSX audio mixer configured for `config`.
    pub fn new(config: MsxConfig) -> Self {
        let psg_variant = match config.profile {
            MsxProfile::Msx1 => PsgVariant::Ay38910,
            MsxProfile::Msx2
            | MsxProfile::Msx2Plus
            | MsxProfile::KoreanMsx2
            | MsxProfile::KoreanMsx2Plus => PsgVariant::Ym2149,
        };
        Self {
            psg: Psg::new(psg_variant),
            opll: Opll::new(OpllVariant::Ym2413),
            y8950: Y8950::new(),
            opl4: Opl4::new(),
            opll_enabled: config.enable_fmpac,
            opll_active: false,
            y8950_enabled: config.enable_msx_audio,
            y8950_active: false,
            opl4_enabled: config.enable_moonsound,
            opl4_active: false,
            psg_half_cycle: 0,
            step_accum: 0,
            hp_prev_in_l: 0.0,
            hp_prev_in_r: 0.0,
            hp_prev_out_l: 0.0,
            hp_prev_out_r: 0.0,
            resampler: DrcResampler::new(DrcConfig::new(
                INTERMEDIATE_SAMPLE_RATE_HZ,
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
            sample_buf: Vec::with_capacity(SAMPLE_BUF_CAPACITY),
        }
    }

    /// Resets all sound chips and resampler state (preserves OPL4 immutable wavebank ROM & enables).
    pub fn reset(&mut self) {
        self.psg.reset();
        self.opll.reset();
        self.y8950.reset();
        self.opl4.reset();
        self.opll_active = false;
        self.y8950_active = false;
        self.opl4_active = false;
        self.psg_half_cycle = 0;
        self.step_accum = 0;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.resampler.reset();
        self.sample_buf.clear();
    }

    // ---- Expansion chip enable controls & OPL4 wavebank ----

    #[inline]
    pub const fn opll_enabled(&self) -> bool {
        self.opll_enabled
    }

    #[inline]
    pub fn set_opll_enabled(&mut self, enabled: bool) {
        self.opll_enabled = enabled;
        if !enabled {
            self.opll_active = false;
        }
    }

    #[inline]
    pub const fn y8950_enabled(&self) -> bool {
        self.y8950_enabled
    }

    #[inline]
    pub fn set_y8950_enabled(&mut self, enabled: bool) {
        self.y8950_enabled = enabled;
        if !enabled {
            self.y8950_active = false;
        }
    }

    #[inline]
    pub const fn opl4_enabled(&self) -> bool {
        self.opl4_enabled
    }

    #[inline]
    pub fn set_opl4_enabled(&mut self, enabled: bool) {
        self.opl4_enabled = enabled;
        if !enabled {
            self.opl4_active = false;
        }
    }

    /// Loads an immutable runtime PCM wavebank (user BYO `yrw801` or CC0/MIT open wavebank).
    pub fn load_opl4_wavebank(&mut self, data: &[u8]) {
        self.opl4.load_wavebank(data);
    }

    /// Unloads any runtime OPL4 wavebank ROM (FM continues normally; ROM PCM emits safe silence).
    pub fn unload_opl4_wavebank(&mut self) {
        self.opl4.unload_wavebank();
    }

    /// Returns `true` when an OPL4 PCM wavebank is loaded.
    #[inline]
    pub fn opl4_wavebank_loaded(&self) -> bool {
        self.opl4.wavebank_loaded()
    }

    /// Returns `true` if guest software attempted ROM PCM playback while no wavebank was loaded.
    #[inline]
    pub const fn opl4_missing_wavebank_notice(&self) -> bool {
        self.opl4.missing_wavebank_notice()
    }

    /// Composite IRQ line asserted by Y8950 (MSX-AUDIO) or OPL4 (MoonSound) timers / ADPCM.
    #[inline(always)]
    pub const fn irq_pending(&self) -> bool {
        (self.y8950_enabled && self.y8950_active && self.y8950.irq_pending())
            || (self.opl4_enabled && self.opl4_active && self.opl4.irq_pending())
    }

    // ---- Register I/O Helpers (called after catching up audio cycles) ----

    #[inline]
    pub fn write_psg_addr(&mut self, val: u8) {
        self.psg.write_address(val);
    }

    #[inline]
    pub fn write_psg_data<I: PsgIoPorts>(&mut self, val: u8, io: &mut I) {
        self.psg.write_data_with_io(val, io);
    }

    #[inline]
    pub fn read_psg_data<I: PsgIoPorts>(&self, io: &mut I) -> u8 {
        self.psg.read_data_with_io(io)
    }

    #[inline]
    pub fn write_opll_addr(&mut self, val: u8) {
        if self.opll_enabled {
            self.opll_active = true;
            self.opll.write_address(val);
        }
    }

    #[inline]
    pub fn write_opll_data(&mut self, val: u8) {
        if self.opll_enabled {
            self.opll_active = true;
            self.opll.write_data(val);
        }
    }

    #[inline]
    pub fn write_y8950_addr(&mut self, val: u8) {
        if self.y8950_enabled {
            self.y8950_active = true;
            self.y8950.write_address(val);
        }
    }

    #[inline]
    pub fn write_y8950_data(&mut self, val: u8) {
        if self.y8950_enabled {
            self.y8950_active = true;
            self.y8950.write_data(val);
        }
    }

    #[inline]
    pub fn read_y8950_status(&self) -> u8 {
        if self.y8950_enabled {
            self.y8950.read_status()
        } else {
            0xFF
        }
    }

    #[inline]
    pub fn read_y8950_data(&mut self) -> u8 {
        if self.y8950_enabled {
            self.y8950_active = true;
            self.y8950.read_data()
        } else {
            0xFF
        }
    }

    #[inline]
    pub fn write_opl4_fm1_addr(&mut self, val: u8) {
        if self.opl4_enabled {
            self.opl4_active = true;
            self.opl4.write_fm1_address(val);
        }
    }

    #[inline]
    pub fn write_opl4_fm1_data(&mut self, val: u8) {
        if self.opl4_enabled {
            self.opl4_active = true;
            self.opl4.write_fm1_data(val);
        }
    }

    #[inline]
    pub fn write_opl4_fm2_addr(&mut self, val: u8) {
        if self.opl4_enabled {
            self.opl4_active = true;
            self.opl4.write_fm2_address(val);
        }
    }

    #[inline]
    pub fn write_opl4_fm2_data(&mut self, val: u8) {
        if self.opl4_enabled {
            self.opl4_active = true;
            self.opl4.write_fm2_data(val);
        }
    }

    #[inline]
    pub fn read_opl4_status(&self) -> u8 {
        if self.opl4_enabled {
            self.opl4.read_status()
        } else {
            0xFF
        }
    }

    #[inline]
    pub fn write_opl4_wave_addr(&mut self, val: u8) {
        if self.opl4_enabled {
            self.opl4_active = true;
            self.opl4.write_wave_address(val);
        }
    }

    #[inline]
    pub fn write_opl4_wave_data(&mut self, val: u8) {
        if self.opl4_enabled {
            self.opl4_active = true;
            self.opl4.write_wave_data(val);
        }
    }

    #[inline]
    pub fn read_opl4_wave_data(&mut self) -> u8 {
        if self.opl4_enabled {
            self.opl4_active = true;
            self.opl4.read_wave_data()
        } else {
            0xFF
        }
    }

    // ---- Cycle Stepping & Mixing Hot Path (Zero Heap Alloc, Zero Dyn Dispatch) ----

    /// Advances all active sound chips by `z80_cycles` and appends mixed stereo samples to the
    /// pre-allocated frame buffer every `AUDIO_STEP_CYCLES` (36 Z80 cycles).
    #[inline]
    pub fn advance_cycles(
        &mut self,
        mut z80_cycles: u32,
        slots: &mut SlotManager,
        key_click_sample: f32,
    ) {
        if z80_cycles == 0 {
            return;
        }
        let has_scc = slots.has_scc_cartridge();
        let run_opll = self.opll_enabled && self.opll_active;
        let run_y8950 = self.y8950_enabled && self.y8950_active;
        let run_opl4 = self.opl4_enabled && self.opl4_active;

        while z80_cycles > 0 {
            let until_sample = AUDIO_STEP_CYCLES - self.step_accum;
            let step = z80_cycles.min(until_sample);
            z80_cycles -= step;

            // PSG runs at Z80_CLOCK / 2 = 1.7897725 MHz with exact odd-cycle carry.
            let psg_total = u32::from(self.psg_half_cycle) + step;
            let psg_cycles = psg_total >> 1;
            self.psg_half_cycle = (psg_total & 1) as u8;
            if psg_cycles > 0 {
                self.psg.step_cycles(psg_cycles);
            }

            let scc_sample = if has_scc {
                slots.tick_cartridge_audio(step)
            } else {
                0.0
            };

            if run_opll {
                self.opll.step_cycles(step);
            }
            if run_y8950 {
                self.y8950.step_cycles(step);
            }
            if run_opl4 {
                self.opl4.step_msx_cycles(step);
            }

            self.step_accum += step;
            if self.step_accum >= AUDIO_STEP_CYCLES {
                self.step_accum = 0;

                let psg_s = self.psg.sample_f32() * GAIN_PSG;
                let click_s = key_click_sample * GAIN_KEY_CLICK;
                let scc_s = if has_scc { scc_sample * GAIN_SCC } else { 0.0 };
                let opll_s = if run_opll {
                    self.opll.current_sample_f32() * GAIN_OPLL
                } else {
                    0.0
                };
                let y8950_s = if run_y8950 {
                    self.y8950.current_sample_f32() * GAIN_Y8950
                } else {
                    0.0
                };
                let (opl4_l, opl4_r) = if run_opl4 {
                    let (l, r) = self.opl4.current_sample_stereo_f32();
                    (l * GAIN_OPL4, r * GAIN_OPL4)
                } else {
                    (0.0, 0.0)
                };

                let mono = psg_s + click_s + scc_s + opll_s + y8950_s;
                let raw_l = mono + opl4_l;
                let raw_r = mono + opl4_r;

                // 1st-order DC-blocking high-pass filter removes unipolar PSG / key-click bias.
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

    /// Resamples all buffered intermediate stereo samples for the frame through the 16-tap+ SIMD
    /// windowed-Sinc `DrcResampler` directly into `sink`, returning exact output stereo frame count.
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let out_rate = f64::from(sink.sample_rate_hz().max(8_000));
        self.resampler
            .set_rates(INTERMEDIATE_SAMPLE_RATE_HZ, out_rate);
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

    // ---- Deterministic SaveState Snapshots (5 Dedicated Sections) ----

    pub fn save_psg_section(&self) -> PsgSectionState {
        PsgSectionState {
            psg: self.psg.clone(),
            resampler: self.resampler.snapshot(),
            psg_half_cycle: self.psg_half_cycle,
            step_accum: self.step_accum,
            hp_prev_in_l: self.hp_prev_in_l,
            hp_prev_in_r: self.hp_prev_in_r,
            hp_prev_out_l: self.hp_prev_out_l,
            hp_prev_out_r: self.hp_prev_out_r,
            sample_buf: self.sample_buf.clone(),
        }
    }

    pub fn load_psg_section(&mut self, state: PsgSectionState) {
        self.psg = state.psg;
        self.resampler.restore(&state.resampler);
        self.psg_half_cycle = state.psg_half_cycle & 1;
        self.step_accum = state.step_accum.min(AUDIO_STEP_CYCLES.saturating_sub(1));
        self.hp_prev_in_l = state.hp_prev_in_l;
        self.hp_prev_in_r = state.hp_prev_in_r;
        self.hp_prev_out_l = state.hp_prev_out_l;
        self.hp_prev_out_r = state.hp_prev_out_r;
        self.sample_buf.clear();
        let copy_len = state.sample_buf.len().min(self.sample_buf.capacity());
        self.sample_buf
            .extend_from_slice(&state.sample_buf[..copy_len]);
    }

    pub fn save_scc_section(slots: &SlotManager) -> SccSectionState {
        SccSectionState {
            cart_a_scc: slots.cartridge_a().and_then(|c| c.scc().cloned()),
            cart_b_scc: slots.cartridge_b().and_then(|c| c.scc().cloned()),
        }
    }

    pub fn load_scc_section(slots: &mut SlotManager, state: SccSectionState) {
        if let (Some(cart), Some(scc)) = (slots.cartridge_a_mut(), state.cart_a_scc) {
            if let Some(dst) = cart.scc_mut() {
                *dst = scc;
            }
        }
        if let (Some(cart), Some(scc)) = (slots.cartridge_b_mut(), state.cart_b_scc) {
            if let Some(dst) = cart.scc_mut() {
                *dst = scc;
            }
        }
    }

    pub fn save_opll_section(&self) -> OpllSectionState {
        OpllSectionState {
            opll: self.opll.clone(),
            enabled: self.opll_enabled,
            active: self.opll_active,
        }
    }

    pub fn load_opll_section(&mut self, state: OpllSectionState) {
        self.opll = state.opll;
        self.opll_enabled = state.enabled;
        self.opll_active = state.active;
    }

    pub fn save_y8950_section(&self) -> Y8950SectionState {
        Y8950SectionState {
            y8950: self.y8950.clone(),
            enabled: self.y8950_enabled,
            active: self.y8950_active,
        }
    }

    pub fn load_y8950_section(&mut self, state: Y8950SectionState) {
        self.y8950 = state.y8950;
        self.y8950_enabled = state.enabled;
        self.y8950_active = state.active;
    }

    pub fn save_opl4_section(&self) -> Opl4SectionState {
        Opl4SectionState {
            opl4: self.opl4.save_state(),
            enabled: self.opl4_enabled,
            active: self.opl4_active,
        }
    }

    pub fn load_opl4_section(&mut self, state: Opl4SectionState) {
        // Preserves any mounted immutable OPL4 wavebank ROM while restoring all guest state & SRAM!
        self.opl4.load_state(&state.opl4);
        self.opl4_enabled = state.enabled;
        self.opl4_active = state.active;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::VecAudioSink;
    use wasmulator_sound_psg::NoIoPorts;

    #[test]
    fn audio_mixer_emits_48khz_stereo_and_preserves_opl4_wavebank_on_savestate() {
        let mut cfg = MsxConfig::for_profile(MsxProfile::Msx2Plus);
        cfg.enable_fmpac = true;
        cfg.enable_msx_audio = true;
        cfg.enable_moonsound = true;
        let mut mixer = MsxAudioMixer::new(cfg);
        let mut slots = SlotManager::for_profile(cfg.profile, cfg.ram_kib);

        // Configure PSG Channel A 440 Hz tone
        let mut io = NoIoPorts;
        mixer.write_psg_addr(0);
        mixer.write_psg_data(0xFE, &mut io);
        mixer.write_psg_addr(1);
        mixer.write_psg_data(0x00, &mut io);
        mixer.write_psg_addr(7);
        mixer.write_psg_data(0x3E, &mut io);
        mixer.write_psg_addr(8);
        mixer.write_psg_data(0x0E, &mut io);

        // Load synthetic OPL4 wavebank and confirm wavebank_loaded
        assert!(!mixer.opl4_wavebank_loaded());
        mixer.load_opl4_wavebank(&vec![0x12u8; 4096]);
        assert!(mixer.opl4_wavebank_loaded());

        // Advance 1 NTSC frame (59,736 Z80 cycles) -> ~800 stereo 48 kHz frames
        mixer.advance_cycles(59_736, &mut slots, 0.0);
        let mut sink = VecAudioSink::with_capacity_frames(2048);
        let frames = mixer.flush_audio(&mut sink, 0.5);
        assert!(
            (795..=805).contains(&frames),
            "expected ~800 stereo frames for 1 NTSC frame, got {frames}"
        );
        assert!(sink.samples().iter().any(|&s| s.abs() > 0.01));

        // SaveState round-trip preserves loaded OPL4 wavebank
        let opl4_sec = mixer.save_opl4_section();
        mixer.reset();
        mixer.load_opl4_section(opl4_sec);
        assert!(mixer.opl4_wavebank_loaded());
    }
}
