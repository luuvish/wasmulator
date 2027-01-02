// SPDX-License-Identifier: MIT
//! Clean-room Atari Lynx Mikey 4-Channel LFSR / Direct PCM Audio Engine (`$FD20..=$FD44`, `$FD50`)
//! bridged into `wasmulator-runtime`'s 16-tap+ SIMD windowed-Sinc 48 kHz [`DrcResampler`].
//!
//! Hardware fidelity:
//! - 4 independent channels (`AUD0`–`AUD3`), each with signed 8-bit volume (`AUDiVOL`), 12-bit
//!   programmable LFSR shift register + XNOR feedback taps (`AUDiSHFTFB` bits `0..5, 10..11` +
//!   `AUDiCTL` bit 7 = tap 7), 8-bit cascadable countdown timer (`1 MHz`..`15.625 kHz` or linked
//!   `TIM7 -> AUD0 -> AUD1 -> AUD2 -> AUD3 -> TIM1`), direct writable 8-bit signed PCM DAC
//!   (`AUDiOUTVAL`), and hardware `INTEGRATE` mode (`AUDiCTL` bit 5).
//! - **Lynx I (`LynxModel::Lynx1`)**: Strictly mono mix (`L == R`, ignoring `MPAN`/`MSTEREO`/`ATTEN`).
//! - **Lynx II (`LynxModel::Lynx2`)**: Full stereo panning (`MSTEREO` `$FD50`) and per-channel
//!   4-bit L/R attenuation (`MPAN` `$FD44` + `ATTEN_A..D` `$FD40..=$FD43`).
//! - Zero hot-loop heap allocations, deterministic SaveState snapshots.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};

use crate::profile::{LynxModel, LYNX_CPU_CLOCK_HZ};

/// Exact integer intermediate stereo sample rate (`4,000,000 Hz / 64 = 62,500 Hz`),
/// producing 1 stereo sample every `64` CPU cycles (`16 µs`) with zero fractional drift.
pub const LYNX_AUDIO_SAMPLE_DIVIDER: u32 = 64;
pub const LYNX_AUDIO_INTERMEDIATE_RATE_HZ: u32 = LYNX_CPU_CLOCK_HZ / LYNX_AUDIO_SAMPLE_DIVIDER;

/// CPU-cycle prescaler periods for Mikey audio timer clock sources `0..=6` (`1 MHz`..`15.625 kHz`).
const CLOCK_DIV_CPU_CYCLES: [u32; 7] = [4, 8, 16, 32, 64, 128, 256];

/// Single Mikey audio channel (`AUD0`–`AUD3`, registers `$FD20 + ch*8 .. +7`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikeyAudioChannel {
    /// `$FD20 + 8*ch`: Signed 8-bit channel volume (`-128..=+127`).
    pub volume: i8,
    /// `$FD21 + 8*ch`: LFSR feedback tap mask byte (`bits 5..0 -> taps 0..5`, `bits 7..6 -> taps 11..10`).
    pub feedback: u8,
    /// `$FD22 + 8*ch`: Current signed 8-bit PCM DAC / LFSR output (`-128..=+127`).
    pub output: i8,
    /// 12-bit LFSR shift register (`AUDiL8SHFT` = low 8 bits, `AUDiMISC[7:4]` = high 4 bits).
    pub lfsr: u16,
    /// `$FD24 + 8*ch`: 8-bit timer backup/reload register.
    pub backup: u8,
    /// `$FD25 + 8*ch`: Control register (`2:0` clock src, `3` enable, `4` reload, `5` integrate, `7` tap 7).
    pub control: u8,
    /// `$FD26 + 8*ch`: Current 8-bit timer counter.
    pub count: u8,
    /// Timer status flags (`bit 3` done, `bit 2` borrow_out, `bit 1` borrow_in, `bit 0` last_clock).
    pub timer_done: bool,
    pub borrow_out: bool,
    pub borrow_in: bool,
    pub last_clock: bool,
    /// Prescaler cycle accumulator in CPU cycles (`4 MHz`).
    pub prescale_accum: u32,
}

impl MikeyAudioChannel {
    /// Computes the combined 12-bit LFSR feedback tap mask (`feedback[5:0]`, `control[7]`, `feedback[7:6] << 4`).
    #[inline]
    pub const fn tap_mask(&self) -> u16 {
        let low6 = (self.feedback & 0x3F) as u16;
        let bit7 = (self.control & 0x80) as u16;
        let hi2 = ((self.feedback & 0xC0) as u16) << 4;
        low6 | bit7 | hi2
    }

    #[inline]
    pub const fn clock_source(&self) -> u8 {
        self.control & 0x07
    }

    #[inline]
    pub const fn is_linked(&self) -> bool {
        (self.control & 0x07) == 7
    }

    #[inline]
    pub const fn count_enabled(&self) -> bool {
        (self.control & 0x08) != 0
    }

    #[inline]
    pub const fn reload_enabled(&self) -> bool {
        (self.control & 0x10) != 0
    }

    #[inline]
    pub const fn integrate_mode(&self) -> bool {
        (self.control & 0x20) != 0
    }

    /// Reads one of the 8 channel registers (`offset 0..=7`).
    #[inline]
    pub fn read_reg(&self, offset: u8) -> u8 {
        match offset & 7 {
            0 => self.volume as u8,
            1 => self.feedback,
            2 => self.output as u8,
            3 => (self.lfsr & 0xFF) as u8,
            4 => self.backup,
            5 => self.control,
            6 => self.count,
            7 => {
                let hi4 = (((self.lfsr >> 8) & 0x0F) as u8) << 4;
                let status = (u8::from(self.timer_done) << 3)
                    | (u8::from(self.borrow_out) << 2)
                    | (u8::from(self.borrow_in) << 1)
                    | u8::from(self.last_clock);
                hi4 | status
            }
            _ => 0,
        }
    }

    /// Writes one of the 8 channel registers (`offset 0..=7`).
    #[inline]
    pub fn write_reg(&mut self, offset: u8, val: u8) {
        match offset & 7 {
            0 => self.volume = val as i8,
            1 => self.feedback = val,
            2 => self.output = val as i8, // Direct 8-bit signed PCM DAC write
            3 => self.lfsr = (self.lfsr & 0x0F00) | u16::from(val),
            4 => self.backup = val,
            5 => {
                if (val & 0x40) != 0 {
                    self.timer_done = false;
                }
                self.control = val & !0x40;
            }
            6 => self.count = val,
            7 => {
                self.lfsr = (self.lfsr & 0x00FF) | (u16::from(val & 0xF0) << 4);
                self.timer_done = (val & 0x08) != 0;
                self.borrow_out = (val & 0x04) != 0;
                self.borrow_in = (val & 0x02) != 0;
                self.last_clock = (val & 0x01) != 0;
            }
            _ => {}
        }
    }

    /// Clocks the LFSR and updates signed 8-bit `self.output` upon timer borrow.
    #[inline]
    fn step_lfsr_and_output(&mut self) {
        let masked = self.lfsr & self.tap_mask();
        let parity = (masked.count_ones() & 1) as u16;
        let new_bit = parity ^ 1; // XNOR feedback (prevents all-zero lockup)
        self.lfsr = ((self.lfsr << 1) | new_bit) & 0x0FFF;

        if self.integrate_mode() {
            if (self.lfsr & 1) != 0 {
                self.output = self.output.saturating_add(self.volume);
            } else {
                self.output = self.output.saturating_sub(self.volume);
            }
        } else if (self.lfsr & 1) != 0 {
            self.output = self.volume;
        } else {
            self.output = self.volume.saturating_neg();
        }
    }

    /// Applies one countdown clock pulse to this audio channel; returns `true` on borrow.
    #[inline]
    pub fn clock_once(&mut self, from_borrow_in: bool) -> bool {
        self.borrow_in = from_borrow_in;
        self.last_clock = !self.last_clock;
        if !self.count_enabled() {
            self.borrow_out = false;
            return false;
        }
        if self.count > 0 {
            self.count -= 1;
            self.borrow_out = false;
            false
        } else if self.reload_enabled() {
            self.count = self.backup;
            self.borrow_out = true;
            self.timer_done = true;
            self.step_lfsr_and_output();
            true
        } else if !self.timer_done {
            // One-shot audio channel borrows once and stops until reloaded or timer_done cleared.
            self.borrow_out = true;
            self.timer_done = true;
            self.step_lfsr_and_output();
            true
        } else {
            self.borrow_out = false;
            false
        }
    }
}

/// Serializable guest-only SaveState snapshot of [`LynxAudio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LynxAudioState {
    pub channels: [MikeyAudioChannel; 4],
    pub atten: [u8; 4],
    pub mpan: u8,
    pub mstereo: u8,
    pub sample_accum: u32,
    pub resampler: DrcResamplerSnapshot,
    pub pending_stereo: Vec<f32>,
}

/// Complete Atari Lynx Mikey 4-channel LFSR/PCM Stereo Audio + 48 kHz SIMD Sinc DRC subsystem.
#[derive(Clone, Debug)]
pub struct LynxAudio {
    pub channels: [MikeyAudioChannel; 4],
    /// `$FD40..=$FD43`: Lynx II per-channel L/R 4-bit attenuation (`hi nibble = L`, `lo nibble = R`).
    pub atten: [u8; 4],
    /// `$FD44`: Lynx II attenuation enable mask (`bits 7..4 = L ch 3..0`, `bits 3..0 = R ch 3..0`).
    pub mpan: u8,
    /// `$FD50`: Lynx II stereo mute mask (`bits 7..4 = disable L ch 3..0`, `bits 3..0 = disable R ch 3..0`).
    pub mstereo: u8,
    /// Active hardware model (`Lynx1` = Mono, `Lynx2` = Stereo).
    pub model: LynxModel,
    /// CPU-cycle accumulator driving `62,500 Hz` intermediate stereo sampling.
    pub sample_accum: u32,
    resampler: DrcResampler,
    /// Pre-allocated per-frame interleaved stereo sample buffer (`62.5 kHz`, zero hot-loop allocs).
    pending_stereo: Vec<f32>,
}

impl Default for LynxAudio {
    fn default() -> Self {
        Self::new(LynxModel::Lynx2)
    }
}

impl LynxAudio {
    pub fn new(model: LynxModel) -> Self {
        let resampler = DrcResampler::new(DrcConfig::new(
            f64::from(LYNX_AUDIO_INTERMEDIATE_RATE_HZ),
            f64::from(CANONICAL_SAMPLE_RATE_HZ),
        ));
        Self {
            channels: [MikeyAudioChannel::default(); 4],
            atten: [0x00; 4],
            mpan: 0x00,
            mstereo: 0x00,
            model,
            sample_accum: 0,
            resampler,
            pending_stereo: Vec::with_capacity(4096),
        }
    }

    pub fn reset(&mut self) {
        self.channels = [MikeyAudioChannel::default(); 4];
        self.atten = [0x00; 4];
        self.mpan = 0x00;
        self.mstereo = 0x00;
        self.sample_accum = 0;
        self.resampler.reset();
        self.pending_stereo.clear();
    }

    #[inline]
    pub fn set_model(&mut self, model: LynxModel) {
        self.model = model;
    }

    /// Reads Mikey audio registers (`$FD20..=$FD3F`, `$FD40..=$FD44`, `$FD50`).
    ///
    /// On Atari Lynx I (`!model.is_stereo()`), Lynx II stereo registers `$FD40..=$FD44` and
    /// `$FD50` are absent in silicon and return `0xFF` (enabling Lynx I vs Lynx II detection).
    #[inline]
    pub fn read_reg(&self, reg: u8) -> u8 {
        match reg {
            0x20..=0x3F => {
                let ch = usize::from((reg - 0x20) >> 3);
                self.channels[ch].read_reg(reg & 7)
            }
            0x40..=0x43 if self.model.is_stereo() => self.atten[usize::from(reg - 0x40)],
            0x44 if self.model.is_stereo() => self.mpan,
            0x50 if self.model.is_stereo() => self.mstereo,
            _ => 0xFF,
        }
    }

    /// Writes Mikey audio registers (`$FD20..=$FD3F`, `$FD40..=$FD44`, `$FD50`).
    ///
    /// Writes to Lynx II stereo registers `$FD40..=$FD44` and `$FD50` are ignored on Lynx I.
    #[inline]
    pub fn write_reg(&mut self, reg: u8, val: u8) {
        match reg {
            0x20..=0x3F => {
                let ch = usize::from((reg - 0x20) >> 3);
                self.channels[ch].write_reg(reg & 7, val);
            }
            0x40..=0x43 if self.model.is_stereo() => {
                self.atten[usize::from(reg - 0x40)] = val;
            }
            0x44 if self.model.is_stereo() => {
                self.mpan = val;
            }
            0x50 if self.model.is_stereo() => {
                self.mstereo = val;
            }
            _ => {}
        }
    }

    /// Receives a linked borrow-out pulse from Mikey `TIM7` into `AUD0`, cascading through any
    /// linked downstream audio channels (`AUD0 -> AUD1 -> AUD2 -> AUD3`).
    ///
    /// Returns `true` if `AUD3` emitted a borrow-out pulse (wired to `TIM1` borrow-in).
    #[inline]
    pub fn clock_linked_from_tim7(&mut self) -> bool {
        if !self.channels[0].is_linked() {
            return false;
        }
        let mut borrow = self.channels[0].clock_once(true);
        for ch in 1..4 {
            if borrow && self.channels[ch].is_linked() {
                borrow = self.channels[ch].clock_once(true);
            } else {
                borrow = false;
            }
        }
        borrow
    }

    #[inline]
    fn step_channels_chunk(&mut self, cpu_cycles: u32) -> u32 {
        let mut aud3_borrows = 0u32;

        // Tick independent prescaled channels (`clock_source 0..=6`) and cascade linked borrows.
        for ch in 0..4 {
            let src = self.channels[ch].clock_source();
            if src < 7 {
                let div = CLOCK_DIV_CPU_CYCLES[usize::from(src)];
                let acc = self.channels[ch].prescale_accum.wrapping_add(cpu_cycles);
                let ticks = acc / div;
                self.channels[ch].prescale_accum = acc % div;

                if ticks > 0 && self.channels[ch].count_enabled() {
                    for _ in 0..ticks {
                        let mut borrow = self.channels[ch].clock_once(false);
                        if borrow {
                            if ch == 3 {
                                aud3_borrows = aud3_borrows.saturating_add(1);
                            } else {
                                let mut next = ch + 1;
                                while borrow && next < 4 && self.channels[next].is_linked() {
                                    borrow = self.channels[next].clock_once(true);
                                    if borrow && next == 3 {
                                        aud3_borrows = aud3_borrows.saturating_add(1);
                                    }
                                    next += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        aud3_borrows
    }

    /// Steps all 4 audio channel timers by `cpu_cycles` (`4 MHz`), interleaving channel ticks
    /// with every `64`-cycle (`62,500 Hz`) stereo sample boundary so multi-sample chunks never
    /// duplicate the final mixed sample. Returns the number of `AUD3` borrow pulses generated.
    #[inline]
    pub fn step_cpu_cycles(&mut self, cpu_cycles: u32) -> u32 {
        if cpu_cycles == 0 {
            return 0;
        }

        let mut remaining = cpu_cycles;
        let mut aud3_borrows = 0u32;

        while remaining > 0 {
            let to_sample = LYNX_AUDIO_SAMPLE_DIVIDER
                .saturating_sub(self.sample_accum)
                .max(1);
            let chunk = remaining.min(to_sample);
            aud3_borrows = aud3_borrows.saturating_add(self.step_channels_chunk(chunk));
            remaining -= chunk;
            self.sample_accum = self.sample_accum.wrapping_add(chunk);

            if self.sample_accum >= LYNX_AUDIO_SAMPLE_DIVIDER {
                self.sample_accum -= LYNX_AUDIO_SAMPLE_DIVIDER;
                let (l, r) = self.mix_stereo_sample();
                if self.pending_stereo.len() + 2 <= 8192 {
                    self.pending_stereo.push(l);
                    self.pending_stereo.push(r);
                }
            }
        }

        aud3_borrows
    }

    /// Returns a slice of pending interleaved `62.5 kHz` stereo samples (for unit tests).
    #[cfg(test)]
    pub fn pending_stereo_samples(&self) -> &[f32] {
        &self.pending_stereo
    }

    /// Computes instantaneous normalized stereo `(left, right)` in `[-1.0, +1.0]` honoring Lynx I
    /// Mono vs Lynx II `MSTEREO`/`MPAN`/`ATTEN_A..D` panning and attenuation.
    #[inline]
    pub fn mix_stereo_sample(&self) -> (f32, f32) {
        if !self.model.is_stereo() {
            // Atari Lynx I: strictly mono mix across all 4 channels.
            let mut sum = 0i32;
            for ch in &self.channels {
                sum += i32::from(ch.output);
            }
            let sample = (sum as f32) * (1.0 / 512.0);
            return (sample.clamp(-1.0, 1.0), sample.clamp(-1.0, 1.0));
        }

        // Atari Lynx II: full stereo panning (`MSTEREO` active-LOW enables) & 4-bit attenuation.
        let mut sum_l = 0i32;
        let mut sum_r = 0i32;
        for (i, ch) in self.channels.iter().enumerate() {
            let out = i32::from(ch.output);
            let left_disabled = ((self.mstereo >> (4 + i)) & 1) != 0;
            let right_disabled = ((self.mstereo >> i) & 1) != 0;

            if !left_disabled {
                let gain_l = if ((self.mpan >> (4 + i)) & 1) != 0 {
                    i32::from((self.atten[i] >> 4) & 0x0F)
                } else {
                    15
                };
                sum_l += out * gain_l;
            }
            if !right_disabled {
                let gain_r = if ((self.mpan >> i) & 1) != 0 {
                    i32::from(self.atten[i] & 0x0F)
                } else {
                    15
                };
                sum_r += out * gain_r;
            }
        }
        // Max magnitude per side: 4 * 128 * 15 = 7680.
        const NORM: f32 = 1.0 / 7680.0;
        (
            ((sum_l as f32) * NORM).clamp(-1.0, 1.0),
            ((sum_r as f32) * NORM).clamp(-1.0, 1.0),
        )
    }

    /// Flushes buffered `62.5 kHz` stereo samples through `DrcResampler` into `sink` and returns
    /// stereo frames written.
    pub fn flush_to_sink(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        struct CountingSink<'a> {
            inner: &'a mut dyn AudioSink,
            frames: u32,
        }
        impl AudioSink for CountingSink<'_> {
            fn sample_rate_hz(&self) -> u32 {
                self.inner.sample_rate_hz()
            }
            fn push_stereo_f32(&mut self, samples: &[f32]) {
                self.frames = self.frames.saturating_add((samples.len() / 2) as u32);
                self.inner.push_stereo_f32(samples);
            }
            fn buffer_fill_ratio(&self) -> f32 {
                self.inner.buffer_fill_ratio()
            }
        }

        let host_rate = sink.sample_rate_hz().max(8_000);
        self.resampler.set_rates(
            f64::from(LYNX_AUDIO_INTERMEDIATE_RATE_HZ),
            f64::from(host_rate),
        );
        self.resampler.update_drc(drc_fill_ratio);

        let mut counting = CountingSink {
            inner: sink,
            frames: 0,
        };
        let mut idx = 0usize;
        while idx + 1 < self.pending_stereo.len() {
            let l = self.pending_stereo[idx];
            let r = self.pending_stereo[idx + 1];
            self.resampler.push_stereo(l, r, &mut counting);
            idx += 2;
        }
        self.pending_stereo.clear();
        self.resampler.flush(&mut counting);
        counting.frames
    }

    pub fn save_state(&self) -> LynxAudioState {
        LynxAudioState {
            channels: self.channels,
            atten: self.atten,
            mpan: self.mpan,
            mstereo: self.mstereo,
            sample_accum: self.sample_accum,
            resampler: self.resampler.snapshot(),
            pending_stereo: self.pending_stereo.clone(),
        }
    }

    pub fn load_state(&mut self, st: &LynxAudioState) {
        self.channels = st.channels;
        self.atten = st.atten;
        self.mpan = st.mpan;
        self.mstereo = st.mstereo;
        self.sample_accum = st.sample_accum;
        self.resampler.restore(&st.resampler);
        self.pending_stereo.clear();
        self.pending_stereo.extend_from_slice(&st.pending_stereo);
    }
}
