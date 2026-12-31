// SPDX-License-Identifier: MIT
//! Capcom CPS-1 / CPS-2 unified audio engine:
//! - **CPS-1**: Yamaha YM2151 OPM (`3.579545 MHz` -> `55,930.39 Hz` stereo) +
//!   OKI MSM6295 (`1.000 MHz`, datasheet-accurate `OkiPin7::High` = `/132` -> `7575.76 Hz`).
//! - **CPS-1 QSound & CPS-2**: 100% clean-room HLE [`QSoundDsp`] (`24,038.46 Hz` stereo,
//!   16-ch PCM + 3-ch ADPCM + 33-position spatial panning + toggleable echo/reverb).
//! - Resamples cleanly through `wasmulator-runtime`'s 16-tap+ SIMD windowed-Sinc 48 kHz
//!   [`DrcResampler`] with zero heap allocations and zero `dyn` dispatch in hot loops.

use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_okim6295::{
    OkiM6295, OkiM6295Snapshot, OkiPin7, OkiRomRead, OKIM6295_CPS1_CLOCK_HZ,
};
use wasmulator_sound_opm::{OpmSnapshot, Ym2151, OPM_CLOCKS_PER_SAMPLE, YM2151_ARCADE_CLOCK_HZ};

use crate::profile::{CpsEffectiveBoard, CPS1_OKI_CLOCK_HZ, CPS1_Z80_CLOCK_HZ};
use crate::qsound::{QSoundDsp, QSoundSnapshot, QSOUND_SAMPLE_RATE_HZ};

/// Internal YM2151 OPM stereo output sample rate on CPS-1 (`3_579_545 / 64 = 55_930.390625 Hz`).
pub const CPS1_OPM_SAMPLE_RATE_HZ: f64 =
    (YM2151_ARCADE_CLOCK_HZ as f64) / (OPM_CLOCKS_PER_SAMPLE as f64);

/// Pre-allocated native stereo sample buffer capacity (`4096` stereo frames = `8192` `f32`s).
const SAMPLE_BUF_CAPACITY: usize = 8192;

/// 1st-order DC-blocking high-pass filter coefficient (`fc ≈ 25 Hz`).
const DC_BLOCK_ALPHA: f32 = 0.9970;

/// Relative OKI MSM6295 mix gain alongside YM2151 FM on CPS-1.
const OKI_MIX_GAIN: f32 = 0.72;

/// Zero-allocation, modulo-mirroring [`OkiRomRead`] adapter for CPS-1 OKI MSM6295 sample ROMs.
///
/// Mirrors banked addresses past the end of `sample_rom` cleanly instead of returning silence
/// if a 256 KiB CPS-1 board writes a non-zero `$F006` bank select.
pub(crate) struct WrappingOkiRom<'a>(pub &'a [u8]);

impl OkiRomRead for WrappingOkiRom<'_> {
    #[inline]
    fn read_byte(&mut self, addr: u32) -> u8 {
        if self.0.is_empty() {
            0
        } else {
            self.0[(addr as usize) % self.0.len()]
        }
    }
}

/// Deterministic guest-only SaveState snapshot of [`CpsAudio`] (zero sample ROM bytes!).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpsAudioSaveState {
    pub board: CpsEffectiveBoard,
    pub opm: OpmSnapshot,
    pub oki: OkiM6295Snapshot,
    pub qsound: QSoundSnapshot,
    pub resampler: DrcResamplerSnapshot,
    pub opm_clock_accum: u64,
    pub oki_clock_accum: u64,
    pub qsound_clock_accum: u64,
    pub hp_prev_in_l: f32,
    pub hp_prev_in_r: f32,
    pub hp_prev_out_l: f32,
    pub hp_prev_out_r: f32,
    pub sample_buf: Vec<f32>,
}

/// Zero-allocation frame-counting & clamping wrapper over [`AudioSink`].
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

/// Unified CPS-1 (`YM2151 + OKI MSM6295`) and CPS-1 QSound / CPS-2 (`HLE QSound`) audio engine.
pub struct CpsAudio {
    pub board: CpsEffectiveBoard,
    pub opm: Ym2151,
    pub oki: OkiM6295,
    pub qsound: QSoundDsp,
    opm_clock_accum: u64,
    oki_clock_accum: u64,
    qsound_clock_accum: u64,
    hp_prev_in_l: f32,
    hp_prev_in_r: f32,
    hp_prev_out_l: f32,
    hp_prev_out_r: f32,
    resampler: DrcResampler,
    sample_buf: Vec<f32>,
}

impl CpsAudio {
    /// Creates a new CPS audio subsystem configured for `board` and `qsound_echo`.
    pub fn new(board: CpsEffectiveBoard, qsound_echo: bool) -> Self {
        let opm = Ym2151::new(YM2151_ARCADE_CLOCK_HZ);
        // Datasheet-accurate CPS-1 default: 1.0 MHz, Pin 7 High = /132 -> 7575.76 Hz.
        let oki = OkiM6295::with_pin7(OKIM6295_CPS1_CLOCK_HZ, OkiPin7::High);
        let qsound = QSoundDsp::new(qsound_echo);
        let native_rate = Self::native_rate_for_board(board);
        Self {
            board,
            opm,
            oki,
            qsound,
            opm_clock_accum: 0,
            oki_clock_accum: 0,
            qsound_clock_accum: 0,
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

    #[inline]
    pub const fn native_rate_for_board(board: CpsEffectiveBoard) -> f64 {
        if board.uses_qsound() {
            QSOUND_SAMPLE_RATE_HZ
        } else {
            CPS1_OPM_SAMPLE_RATE_HZ
        }
    }

    #[inline]
    pub const fn native_sample_rate_hz(&self) -> f64 {
        Self::native_rate_for_board(self.board)
    }

    /// Switches hardware audio topology when effective board changes (`Cps1` <-> `Cps1Qsound`/`Cps2`).
    pub fn reconfigure_board(&mut self, board: CpsEffectiveBoard) {
        if self.board == board {
            return;
        }
        self.board = board;
        self.reset();
        self.resampler.set_rates(
            Self::native_rate_for_board(board),
            f64::from(CANONICAL_SAMPLE_RATE_HZ),
        );
    }

    /// Resets all sound chips, fractional clock accumulators, DC blocker, and DRC resampler.
    pub fn reset(&mut self) {
        self.opm.reset();
        self.oki.reset();
        self.qsound.reset();
        self.opm_clock_accum = 0;
        self.oki_clock_accum = 0;
        self.qsound_clock_accum = 0;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.resampler.reset();
        self.sample_buf.clear();
    }

    #[inline]
    pub fn set_qsound_echo(&mut self, enabled: bool) {
        self.qsound.set_echo_enabled(enabled);
    }

    #[inline]
    pub const fn opm_irq_active(&self) -> bool {
        self.opm.irq_active()
    }

    /// Advances the active audio chips by `m68k_cycles` of the active board's 68000 clock.
    ///
    /// Zero heap allocations and zero dynamic dispatch in the hot loop.
    #[inline]
    pub fn advance_m68k_cycles(&mut self, m68k_cycles: u32, sample_rom: &[u8]) {
        if m68k_cycles == 0 {
            return;
        }
        let m68k_hz = u64::from(self.board.m68k_clock_hz());

        if self.board.uses_qsound() {
            // QSound native output rate = 60_000_000 / 2496 Hz.
            const QSOUND_NUM: u64 = 60_000_000;
            const QSOUND_DIV: u64 = 2496;
            let step = m68k_hz * QSOUND_DIV;
            self.qsound_clock_accum = self
                .qsound_clock_accum
                .saturating_add(u64::from(m68k_cycles) * QSOUND_NUM);
            let samples = (self.qsound_clock_accum / step) as u32;
            self.qsound_clock_accum %= step;
            if samples == 0 {
                return;
            }
            for _ in 0..samples {
                let (raw_l, raw_r) = self.qsound.step_sample(sample_rom);
                self.push_dc_blocked(raw_l, raw_r);
            }
        } else {
            // CPS-1: YM2151 OPM @ 3.579545 MHz (/64 per sample) + OKI MSM6295 @ 1.0 MHz (/132).
            let opm_step = m68k_hz * u64::from(OPM_CLOCKS_PER_SAMPLE);
            self.opm_clock_accum = self
                .opm_clock_accum
                .saturating_add(u64::from(m68k_cycles) * u64::from(CPS1_Z80_CLOCK_HZ));
            let opm_samples = (self.opm_clock_accum / opm_step) as u32;
            self.opm_clock_accum %= opm_step;
            if opm_samples == 0 {
                return;
            }

            let mut rom_view = WrappingOkiRom(sample_rom);
            let oki_per_opm_num = u64::from(OPM_CLOCKS_PER_SAMPLE) * u64::from(CPS1_OKI_CLOCK_HZ);
            let oki_den = u64::from(CPS1_Z80_CLOCK_HZ);

            for _ in 0..opm_samples {
                let (opm_l, opm_r) = self.opm.step_sample_f32();

                self.oki_clock_accum = self.oki_clock_accum.saturating_add(oki_per_opm_num);
                let oki_clks = (self.oki_clock_accum / oki_den) as u32;
                self.oki_clock_accum %= oki_den;
                if oki_clks > 0 {
                    let _ = self.oki.step_cycles_hold(oki_clks, &mut rom_view);
                }
                let oki_s = self.oki.current_sample_f32() * OKI_MIX_GAIN;

                let raw_l = (opm_l + oki_s).clamp(-1.0, 1.0);
                let raw_r = (opm_r + oki_s).clamp(-1.0, 1.0);
                self.push_dc_blocked(raw_l, raw_r);
            }
        }
    }

    #[inline]
    fn push_dc_blocked(&mut self, raw_l: f32, raw_r: f32) {
        let out_l = (raw_l - self.hp_prev_in_l) + DC_BLOCK_ALPHA * self.hp_prev_out_l;
        self.hp_prev_in_l = raw_l;
        self.hp_prev_out_l = out_l;

        let out_r = (raw_r - self.hp_prev_in_r) + DC_BLOCK_ALPHA * self.hp_prev_out_r;
        self.hp_prev_in_r = raw_r;
        self.hp_prev_out_r = out_r;

        if self.sample_buf.len() + 2 <= SAMPLE_BUF_CAPACITY {
            self.sample_buf.push(out_l.clamp(-1.0, 1.0));
            self.sample_buf.push(out_r.clamp(-1.0, 1.0));
        }
    }

    /// Resamples accumulated native stereo audio into `sink` (canonical 48 kHz) through the
    /// 16-tap+ SIMD windowed-Sinc [`DrcResampler`]. Returns stereo frames written.
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let out_rate = f64::from(sink.sample_rate_hz().max(8_000));
        self.resampler
            .set_rates(self.native_sample_rate_hz(), out_rate);
        self.resampler.update_drc(drc_fill_ratio);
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

    pub fn save_state(&self) -> CpsAudioSaveState {
        CpsAudioSaveState {
            board: self.board,
            opm: self.opm.save_snapshot(),
            oki: self.oki.save_snapshot(),
            qsound: self.qsound.save_snapshot(),
            resampler: self.resampler.snapshot(),
            opm_clock_accum: self.opm_clock_accum,
            oki_clock_accum: self.oki_clock_accum,
            qsound_clock_accum: self.qsound_clock_accum,
            hp_prev_in_l: self.hp_prev_in_l,
            hp_prev_in_r: self.hp_prev_in_r,
            hp_prev_out_l: self.hp_prev_out_l,
            hp_prev_out_r: self.hp_prev_out_r,
            sample_buf: self.sample_buf.clone(),
        }
    }

    pub fn load_state(&mut self, st: &CpsAudioSaveState) {
        self.board = st.board;
        self.opm.load_snapshot(&st.opm);
        self.oki.load_snapshot(&st.oki);
        self.qsound.load_snapshot(&st.qsound);
        self.resampler.restore(&st.resampler);
        self.opm_clock_accum = st.opm_clock_accum;
        self.oki_clock_accum = st.oki_clock_accum;
        self.qsound_clock_accum = st.qsound_clock_accum;
        self.hp_prev_in_l = st.hp_prev_in_l;
        self.hp_prev_in_r = st.hp_prev_in_r;
        self.hp_prev_out_l = st.hp_prev_out_l;
        self.hp_prev_out_r = st.hp_prev_out_r;
        self.sample_buf.clear();
        let n = st.sample_buf.len().min(SAMPLE_BUF_CAPACITY);
        self.sample_buf.extend_from_slice(&st.sample_buf[..n]);
    }
}
