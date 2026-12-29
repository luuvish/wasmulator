// SPDX-License-Identifier: MIT
//! PC Engine / CD-ROM² unified audio mixer feeding `wasmulator-runtime-common`'s
//! **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**:
//! - Internal HuC6280 6-channel stereo 5-bit wavetable PSG (`3.579545 MHz`)
//! - CD-ROM² OKI MSM5205 ADPCM (`2..32 kHz`, with fader)
//! - CD-ROM² Red Book CD-DA (`44.1 kHz` stereo, with fader)

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime_common::{DrcConfig, DrcResampler, DrcResamplerSnapshot};

use crate::cdrom::CdRomUnit;
use crate::profile::PCE_MASTER_CLOCK_HZ;
use crate::psg::Psg;

/// Master clocks per internal mixer sample tick (`1365 / 5 = 273` master clocks = 5 ticks/scanline).
pub const PCE_AUDIO_TICK_MASTER_CYCLES: u32 = 273;

/// Exact internal mixer rate in Hz (`21_477_272 / 273 ≈ 78_671.326 Hz`).
pub const PCE_AUDIO_MIXER_RATE_HZ: f64 =
    (PCE_MASTER_CLOCK_HZ as f64) / (PCE_AUDIO_TICK_MASTER_CYCLES as f64);

/// Serializable audio mixer & 16-tap Sinc DRC resampler state for bit-exact SaveState/Rewind.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PceAudioSaveState {
    pub master_accum: u32,
    pub psg_rem_master: u32,
    pub resampler: DrcResamplerSnapshot,
}

/// Zero-cost counting wrapper forwarding stereo frames to an inner [`AudioSink`].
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
    fn push_stereo_f32(&mut self, samples: &[f32]) {
        self.frames = self.frames.saturating_add((samples.len() / 2) as u32);
        self.inner.push_stereo_f32(samples);
    }

    #[inline]
    fn buffer_fill_ratio(&self) -> f32 {
        self.inner.buffer_fill_ratio()
    }
}

/// Unified PCE audio mixer + 16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler.
pub struct PceAudioMixer {
    master_accum: u32,
    psg_rem_master: u32,
    resampler: DrcResampler,
    output_rate_hz: u32,
}

impl Default for PceAudioMixer {
    fn default() -> Self {
        Self::new()
    }
}

impl PceAudioMixer {
    pub fn new() -> Self {
        let cfg = DrcConfig::new(PCE_AUDIO_MIXER_RATE_HZ, f64::from(CANONICAL_SAMPLE_RATE_HZ));
        Self {
            master_accum: 0,
            psg_rem_master: 0,
            resampler: DrcResampler::new(cfg),
            output_rate_hz: CANONICAL_SAMPLE_RATE_HZ,
        }
    }

    pub fn reset(&mut self) {
        self.master_accum = 0;
        self.psg_rem_master = 0;
        self.resampler.reset();
    }

    /// Updates target host sample rate (default `48_000 Hz`) and DRC skew for the current frame.
    #[inline]
    pub fn begin_frame(&mut self, output_rate_hz: u32, drc_fill_ratio: f32) {
        let rate = output_rate_hz.max(8_000);
        if rate != self.output_rate_hz {
            self.output_rate_hz = rate;
            self.resampler
                .set_rates(PCE_AUDIO_MIXER_RATE_HZ, f64::from(rate));
        }
        self.resampler.update_drc(drc_fill_ratio);
    }

    /// Advances PSG, ADPCM, and CD-DA by `master_cycles` and pushes mixed stereo samples into
    /// the 16-tap SIMD windowed-Sinc DRC resampler, returning stereo output frames emitted.
    #[inline]
    pub fn advance(
        &mut self,
        master_cycles: u32,
        psg: &mut Psg,
        cdrom: &mut CdRomUnit,
        cdrom_active: bool,
        sink: &mut dyn AudioSink,
    ) -> u32 {
        let mut counter = CountingAudioSink {
            inner: sink,
            frames: 0,
        };
        self.master_accum += master_cycles;
        while self.master_accum >= PCE_AUDIO_TICK_MASTER_CYCLES {
            self.master_accum -= PCE_AUDIO_TICK_MASTER_CYCLES;
            self.psg_rem_master += PCE_AUDIO_TICK_MASTER_CYCLES;
            let psg_ticks = (self.psg_rem_master / 6) as i32;
            self.psg_rem_master %= 6;

            let (mut l, mut r) = psg.step_and_sample(psg_ticks);

            if cdrom_active {
                let (cd_l, cd_r) = cdrom.step_cdda_and_fader(PCE_AUDIO_MIXER_RATE_HZ);
                let adpcm_mono =
                    cdrom.adpcm.step_sample(PCE_AUDIO_MIXER_RATE_HZ) * cdrom.adpcm_fader_gain;
                l = (l + adpcm_mono * 0.55 + cd_l * 0.75).clamp(-1.0, 1.0);
                r = (r + adpcm_mono * 0.55 + cd_r * 0.75).clamp(-1.0, 1.0);
            }

            self.resampler.push_stereo(l, r, &mut counter);
        }
        counter.frames
    }

    /// Flushes any buffered resampled output frames into `sink` at frame end, returning frames emitted.
    #[inline]
    pub fn flush(&mut self, sink: &mut dyn AudioSink) -> u32 {
        let mut counter = CountingAudioSink {
            inner: sink,
            frames: 0,
        };
        self.resampler.flush(&mut counter);
        counter.frames
    }

    pub fn save_state(&self) -> PceAudioSaveState {
        PceAudioSaveState {
            master_accum: self.master_accum,
            psg_rem_master: self.psg_rem_master,
            resampler: self.resampler.snapshot(),
        }
    }

    pub fn load_state(&mut self, st: &PceAudioSaveState) {
        self.master_accum = st.master_accum % PCE_AUDIO_TICK_MASTER_CYCLES;
        self.psg_rem_master = st.psg_rem_master % 6;
        self.resampler.restore(&st.resampler);
    }
}
