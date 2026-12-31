// SPDX-License-Identifier: MIT
//! SNK Neo Geo Pocket / Color stereo audio subsystem:
//! - Toshiba **T6W28** dual-port stereo PSG (`$4000` Right / `$4001` Left on Z80; mirrored `$A0`/`$A1`)
//! - **Dual 8-bit unsigned stereo PCM DACs** (`$A2` Left, `$A3` Right, CPU or MicroDMA driven)
//! - Native **16-tap+ SIMD windowed-Sinc 48 kHz `DrcResampler`** clocked at `96_000 Hz`
//!   (`6_144_000 / 64` = exact 2× canonical 48 kHz, 2 T6W28 PSG ticks averaged per sample).

use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_sn76489::{T6w28, T6w28Snapshot};

use crate::profile::NGP_MASTER_CLOCK_HZ;

/// Master TLCS-900/H clocks per internal audio mix sample (`64` -> `96_000 Hz` = 32 Z80 cycles = 2 PSG ticks).
pub const NGP_AUDIO_MASTER_CLOCKS_PER_SAMPLE: u32 = 64;
/// Internal pre-resample stereo mix rate (`6_144_000 / 64 = 96_000 Hz`).
pub const NGP_AUDIO_INPUT_RATE_HZ: f64 =
    (NGP_MASTER_CLOCK_HZ as f64) / (NGP_AUDIO_MASTER_CLOCKS_PER_SAMPLE as f64);

/// Guest-only deterministic SaveState snapshot of [`NgpAudio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NgpAudioSaveState {
    pub t6w28: T6w28Snapshot,
    pub dac_left: u8,
    pub dac_right: u8,
    pub sound_chip_enabled: bool,
    pub clock_accum: u32,
    pub resampler: DrcResamplerSnapshot,
}

/// Complete NGP stereo audio mixer + 16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler.
#[derive(Clone, Debug)]
pub struct NgpAudio {
    /// Toshiba T6W28 dual-port stereo PSG (`3.072 MHz`).
    pub t6w28: T6w28,
    /// Left 8-bit unsigned PCM DAC latch (`$0000A2`, centered at `0x80`).
    pub dac_left: u8,
    /// Right 8-bit unsigned PCM DAC latch (`$0000A3`, centered at `0x80`).
    pub dac_right: u8,
    /// Sound chip enable flag controlled via `$0000B8` (`0x55` = on, `0xAA` = muted).
    pub sound_chip_enabled: bool,
    /// Master-clock sub-sample accumulator (`0..64`).
    clock_accum: u32,
    /// Reusable per-frame raw stereo mix queue (`96 kHz`, zero hot-loop heap allocs).
    raw_samples: Vec<(f32, f32)>,
    /// 16-tap+ polyphase windowed-Sinc 48 kHz DRC resampler.
    resampler: DrcResampler,
    /// Host output sample rate (defaults to canonical `48_000 Hz`).
    output_rate_hz: u32,
}

impl Default for NgpAudio {
    fn default() -> Self {
        Self::new()
    }
}

impl NgpAudio {
    /// Constructs a new NGP stereo audio subsystem initialized to silent power-on state
    /// (`$B8 = 0xAA` sound chip powered off until enabled via `$B8 = 0x55`).
    pub fn new() -> Self {
        let cfg = DrcConfig::new(NGP_AUDIO_INPUT_RATE_HZ, f64::from(CANONICAL_SAMPLE_RATE_HZ));
        Self {
            t6w28: T6w28::new(),
            dac_left: 0x80,
            dac_right: 0x80,
            sound_chip_enabled: false,
            clock_accum: 0,
            raw_samples: Vec::with_capacity(2048),
            resampler: DrcResampler::new(cfg),
            output_rate_hz: CANONICAL_SAMPLE_RATE_HZ,
        }
    }

    /// Resets T6W28, dual PCM DACs, clock accumulator, and DRC resampler history.
    pub fn reset(&mut self) {
        self.t6w28.reset();
        self.dac_left = 0x80;
        self.dac_right = 0x80;
        self.sound_chip_enabled = false;
        self.clock_accum = 0;
        self.raw_samples.clear();
        self.resampler.reset();
    }

    /// Writes the T6W28 Right port (`$4000` on Z80 / `$0000A0` on TLCS-900H).
    /// Ignored while the sound chip is powered off (`$B8 = 0xAA`).
    #[inline]
    pub fn write_t6w28_right(&mut self, val: u8) {
        if self.sound_chip_enabled {
            self.t6w28.write_right(val);
        }
    }

    /// Writes the T6W28 Left port (`$4001` on Z80 / `$0000A1` on TLCS-900H).
    /// Ignored while the sound chip is powered off (`$B8 = 0xAA`).
    #[inline]
    pub fn write_t6w28_left(&mut self, val: u8) {
        if self.sound_chip_enabled {
            self.t6w28.write_left(val);
        }
    }

    /// Writes the Left 8-bit unsigned PCM DAC (`$0000A2`).
    #[inline]
    pub fn write_dac_left(&mut self, val: u8) {
        self.dac_left = val;
    }

    /// Writes the Right 8-bit unsigned PCM DAC (`$0000A3`).
    #[inline]
    pub fn write_dac_right(&mut self, val: u8) {
        self.dac_right = val;
    }

    /// Advances T6W28 + Dual 8-bit PCM DAC mixing by `master_clocks` (`6.144 MHz`).
    #[inline]
    pub fn tick(&mut self, master_clocks: u32) {
        self.clock_accum = self.clock_accum.saturating_add(master_clocks);
        let samples = self.clock_accum / NGP_AUDIO_MASTER_CLOCKS_PER_SAMPLE;
        if samples == 0 {
            return;
        }
        self.clock_accum -= samples * NGP_AUDIO_MASTER_CLOCKS_PER_SAMPLE;
        if self.sound_chip_enabled {
            let dac_l_mix = ((f32::from(self.dac_left) - 128.0) * (1.0 / 128.0)) * 0.35;
            let dac_r_mix = ((f32::from(self.dac_right) - 128.0) * (1.0 / 128.0)) * 0.35;
            self.raw_samples.reserve(samples as usize);
            for _ in 0..samples {
                // 64 master clocks = 32 Z80 clocks = 2 internal /16 T6W28 PSG ticks.
                let (psg_l, psg_r) = self.t6w28.tick_stereo_f32(32);
                self.raw_samples.push((
                    (psg_l * 0.65 + dac_l_mix).clamp(-1.0, 1.0),
                    (psg_r * 0.65 + dac_r_mix).clamp(-1.0, 1.0),
                ));
            }
        } else {
            // Sound chip muted via `$B8 = 0xAA`: advance T6W28 state in a single batch call.
            self.t6w28.step_cycles(samples * 32);
            self.raw_samples
                .resize(self.raw_samples.len() + (samples as usize), (0.0, 0.0));
        }
    }

    /// Drains all queued `96 kHz` stereo samples through the 16-tap+ SIMD windowed-Sinc
    /// `DrcResampler` into `sink` and returns the number of output stereo frames produced.
    pub fn flush_to_sink(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let host_rate = sink.sample_rate_hz().max(8_000);
        if host_rate != self.output_rate_hz {
            self.output_rate_hz = host_rate;
            self.resampler
                .set_rates(NGP_AUDIO_INPUT_RATE_HZ, f64::from(host_rate));
        }
        self.resampler.update_drc(drc_fill_ratio);
        let mut count_sink = CountingAudioSink {
            inner: sink,
            frames: 0,
        };
        for &(l, r) in &self.raw_samples {
            self.resampler.push_stereo(l, r, &mut count_sink);
        }
        self.raw_samples.clear();
        self.resampler.flush(&mut count_sink);
        count_sink.frames
    }

    /// Captures deterministic SaveState snapshot of T6W28, Dual DACs, and DRC filter history.
    pub fn save_state(&self) -> NgpAudioSaveState {
        NgpAudioSaveState {
            t6w28: self.t6w28.save_snapshot(),
            dac_left: self.dac_left,
            dac_right: self.dac_right,
            sound_chip_enabled: self.sound_chip_enabled,
            clock_accum: self.clock_accum,
            resampler: self.resampler.snapshot(),
        }
    }

    /// Restores deterministic SaveState snapshot of T6W28, Dual DACs, and DRC filter history.
    pub fn load_state(&mut self, st: &NgpAudioSaveState) {
        self.t6w28.load_snapshot(&st.t6w28);
        self.dac_left = st.dac_left;
        self.dac_right = st.dac_right;
        self.sound_chip_enabled = st.sound_chip_enabled;
        self.clock_accum = st.clock_accum % NGP_AUDIO_MASTER_CLOCKS_PER_SAMPLE;
        self.raw_samples.clear();
        self.resampler.restore(&st.resampler);
    }
}

struct CountingAudioSink<'a> {
    inner: &'a mut dyn AudioSink,
    frames: u32,
}

impl AudioSink for CountingAudioSink<'_> {
    #[inline]
    fn sample_rate_hz(&self) -> u32 {
        self.inner.sample_rate_hz()
    }

    #[inline]
    fn push_stereo_f32(&mut self, interleaved_lr: &[f32]) {
        self.frames = self
            .frames
            .saturating_add((interleaved_lr.len() / 2) as u32);
        self.inner.push_stereo_f32(interleaved_lr);
    }

    #[inline]
    fn buffer_fill_ratio(&self) -> f32 {
        self.inner.buffer_fill_ratio()
    }
}
