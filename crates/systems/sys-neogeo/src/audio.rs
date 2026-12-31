// SPDX-License-Identifier: MIT
//! SNK Neo Geo audio subsystem:
//! - Yamaha YM2610 (OPNB) via `wasmulator-sound-opn` (`OpnChip::new(OpnVariant::Ym2610, clock_hz)`):
//!   4-ch 4-op FM + 3-ch SSG + 6-ch `18.5 kHz` ADPCM-A + 1-ch Delta-T ADPCM-B
//! - Zero-`dyn` V-ROM sample streaming directly into [`OpnChip::step_cycles_with_rom`] over our
//!   `BlockStorage` LRU reader ([`crate::storage::VromLruReader`])
//! - DC-blocking high-pass filter + `wasmulator-runtime`'s 16-tap+ SIMD windowed-Sinc 48 kHz
//!   [`DrcResampler`] with zero per-sample heap allocations.

use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_opn::{AdpcmRomRead, NoIoPorts, OpnChip, OpnSnapshot, OpnVariant};

use crate::profile::NeoGeoMachineMode;

/// Pre-allocated native stereo sample ring capacity (`4096` stereo frames = `8192` `f32`s).
const SAMPLE_BUF_CAPACITY: usize = 8192;

/// 1st-order DC-blocking high-pass filter coefficient at `55.56 kHz` (`fc ≈ 25 Hz`).
const DC_BLOCK_ALPHA: f32 = 0.9972;

/// Guest-only deterministic SaveState snapshot of [`NeoGeoAudio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NeoGeoAudioSaveState {
    pub ym2610: OpnSnapshot,
    pub resampler: DrcResamplerSnapshot,
    pub hp_prev_in_l: f32,
    pub hp_prev_in_r: f32,
    pub hp_prev_out_l: f32,
    pub hp_prev_out_r: f32,
    pub sample_buf: Vec<f32>,
}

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

/// Complete SNK Neo Geo YM2610 + 48 kHz Sinc DRC audio engine.
pub struct NeoGeoAudio {
    pub ym2610: OpnChip,
    hp_prev_in_l: f32,
    hp_prev_in_r: f32,
    hp_prev_out_l: f32,
    hp_prev_out_r: f32,
    resampler: DrcResampler,
    sample_buf: Vec<f32>,
}

impl NeoGeoAudio {
    pub fn new(mode: NeoGeoMachineMode) -> Self {
        let ym2610 = OpnChip::new(OpnVariant::Ym2610, mode.ym2610_clock_hz());
        let native_rate = ym2610.sample_rate_hz();
        Self {
            ym2610,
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

    pub fn reconfigure_mode(&mut self, mode: NeoGeoMachineMode) {
        self.ym2610 = OpnChip::new(OpnVariant::Ym2610, mode.ym2610_clock_hz());
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.resampler.reset();
        self.resampler.set_rates(
            self.ym2610.sample_rate_hz(),
            f64::from(CANONICAL_SAMPLE_RATE_HZ),
        );
        self.sample_buf.clear();
    }

    pub fn reset(&mut self) {
        self.ym2610.reset();
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.resampler.reset();
        self.sample_buf.clear();
    }

    /// Writes a YM2610 Z80 I/O port (`port = 4..=7`: Addr0, Data0, Addr1, Data1).
    #[inline]
    pub fn write_port(&mut self, port: u8, val: u8) {
        let mut io = NoIoPorts;
        match port & 3 {
            0 => self.ym2610.write_addr_port0(val),
            1 => self.ym2610.write_data_port0(val, &mut io),
            2 => self.ym2610.write_addr_port1(val),
            _ => self.ym2610.write_data_port1(val, &mut io),
        }
    }

    /// Reads YM2610 Z80 I/O port (`4 = Status0`, `5 = Data0 (SSG)`, `6 = Status1 (EOS)`).
    #[inline]
    pub fn read_port(&mut self, port: u8) -> u8 {
        let mut io = NoIoPorts;
        match port & 3 {
            0 => self.ym2610.read_status(),
            1 => self.ym2610.read_data_port0(&mut io),
            2 => self.ym2610.read_status_ext(),
            _ => 0x00,
        }
    }

    /// Returns `true` when YM2610 Timer A or Timer B IRQ is asserted (drives Z80 `/INT`).
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.ym2610.irq_pending()
    }

    /// Advances the YM2610 by `ym_cycles` (`~8.0 MHz` clock), streaming ADPCM-A and ADPCM-B
    /// directly via zero-`dyn` [`AdpcmRomRead`] readers into the DC-blocker & DRC buffer.
    #[inline]
    pub fn step_cycles_with_rom<RA: AdpcmRomRead, RB: AdpcmRomRead>(
        &mut self,
        ym_cycles: u32,
        rom_a: &mut RA,
        rom_b: &mut RB,
    ) {
        if ym_cycles == 0 {
            return;
        }
        let mut io = NoIoPorts;
        let mut hp_in_l = self.hp_prev_in_l;
        let mut hp_in_r = self.hp_prev_in_r;
        let mut hp_out_l = self.hp_prev_out_l;
        let mut hp_out_r = self.hp_prev_out_r;
        let buf = &mut self.sample_buf;

        self.ym2610
            .step_cycles_with_rom(ym_cycles, &mut io, rom_a, rom_b, |raw_l, raw_r| {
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

        self.hp_prev_in_l = hp_in_l;
        self.hp_prev_in_r = hp_in_r;
        self.hp_prev_out_l = hp_out_l;
        self.hp_prev_out_r = hp_out_r;
    }

    /// Resamples buffered native YM2610 stereo audio through the 16-tap+ SIMD windowed-Sinc
    /// [`DrcResampler`] into `sink`, returning stereo frames produced.
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let out_rate = f64::from(sink.sample_rate_hz().max(8_000));
        self.resampler
            .set_rates(self.ym2610.sample_rate_hz(), out_rate);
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

    pub fn save_state(&self) -> NeoGeoAudioSaveState {
        NeoGeoAudioSaveState {
            ym2610: self.ym2610.save_snapshot(),
            resampler: self.resampler.snapshot(),
            hp_prev_in_l: self.hp_prev_in_l,
            hp_prev_in_r: self.hp_prev_in_r,
            hp_prev_out_l: self.hp_prev_out_l,
            hp_prev_out_r: self.hp_prev_out_r,
            sample_buf: self.sample_buf.clone(),
        }
    }

    pub fn load_state(&mut self, st: &NeoGeoAudioSaveState) {
        self.ym2610.load_snapshot(&st.ym2610);
        self.resampler.restore(&st.resampler);
        self.hp_prev_in_l = st.hp_prev_in_l;
        self.hp_prev_in_r = st.hp_prev_in_r;
        self.hp_prev_out_l = st.hp_prev_out_l;
        self.hp_prev_out_r = st.hp_prev_out_r;
        self.sample_buf.clear();
        let n = st.sample_buf.len().min(self.sample_buf.capacity());
        self.sample_buf.extend_from_slice(&st.sample_buf[..n]);
    }
}
