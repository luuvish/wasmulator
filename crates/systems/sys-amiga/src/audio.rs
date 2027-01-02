// SPDX-License-Identifier: MIT
//! Paula 4-channel 8-bit signed PCM DMA stereo audio engine with:
//! - Independent 16-bit period timers, 6-bit PWM volume (`0..=64`), and `AUDx` IRQs (`INTREQ` bits 7..10)
//! - Hardware **volume & period modulation** (`ADKCON` bits `0..=7`: `USE0V1..USE2V3`, `USE0P1..USE2P3`)
//! - Authentic `L-R-R-L` stereo pairing with configurable headphone `stereo_separation` (`0..=100`)
//! - Switchable **A500 RC + Power-LED 2-pole low-pass filter** (`Auto` tracking `CIAA PRA bit 1`, `On`, `Off`)
//! - Zero-allocation 16-tap+ polyphase Blackman-Harris windowed-Sinc 48 kHz [`DrcResampler`]
//!   (`f32x4` SIMD on `wasm32 + simd128`, bit-exact scalar fallback on native) with full SaveState snapshot.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};

use crate::profile::{AmigaAudioFilterMode, AmigaRegion};

/// Number of Paula color clocks integrated per intermediate DSP sample (`~55.4 kHz` PAL / `~55.9 kHz` NTSC).
pub const PAULA_AUDIO_CCK_STEP: u32 = 64;

/// Single Paula audio DMA channel (`0..=3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaulaAudioChannel {
    /// Latched 24-bit Chip RAM DMA pointer (`AUDxLC`).
    pub lc: u32,
    /// Latched 16-bit DMA length in 16-bit words (`AUDxLEN`; 0 = 65536 words).
    pub len: u16,
    /// Latched 16-bit period in color clocks (`AUDxPER`; 0 treated as 65536).
    pub per: u16,
    /// Latched 6-bit volume (`AUDxVOL`, clamped `0..=64`).
    pub vol: u8,
    /// Current 16-bit sample word (`AUDxDAT`: high byte played first, then low byte).
    pub dat: u16,

    /// Active DMA address pointer.
    pub dma_ptr: u32,
    /// Remaining 16-bit words in current DMA transfer.
    pub dma_len_rem: u32,
    /// Countdown timer in color clocks until next sample byte / modulation word.
    pub period_counter: u32,
    /// Current signed 8-bit sample value output to DAC.
    pub current_sample: i8,
    /// `false` = next byte is high byte of `dat`, `true` = next byte is low byte of `dat`.
    pub playing_low_byte: bool,
    /// Alternating toggle when both volume & period modulation are active on this channel.
    pub mod_phase_vol: bool,
    /// Whether this channel's DMA state machine is running.
    pub dma_running: bool,
    /// Pending `AUDxDAT` direct-CPU-write active flag when DMA is disabled.
    pub cpu_dat_pending: bool,
    /// Holding latch for CPU-driven `AUDxDAT` double-buffering (consumed after current word finishes).
    pub cpu_dat_hold: u16,
    /// Whether `cpu_dat_hold` holds a queued next word waiting for the active word to finish.
    pub cpu_dat_latched: bool,
    /// Total DMA reload IRQs raised (telemetry / unit testing).
    pub irq_count: u32,
}

impl PaulaAudioChannel {
    #[inline]
    fn effective_period(&self) -> u32 {
        let p = u32::from(self.per);
        if p == 0 {
            65_536
        } else {
            p
        }
    }

    #[inline]
    fn effective_len(&self) -> u32 {
        let l = u32::from(self.len);
        if l == 0 {
            65_536
        } else {
            l
        }
    }

    #[inline]
    fn read_chip_word(chip_ram: &[u8], addr: u32) -> u16 {
        let mask = chip_ram.len().saturating_sub(1);
        let a = ((addr as usize) & !1) & mask;
        if a + 1 < chip_ram.len() {
            u16::from_be_bytes([chip_ram[a], chip_ram[a + 1]])
        } else {
            0
        }
    }

    /// Starts DMA cleanly on `DMACON` `AUDxEN` `0 -> 1` edge.
    fn start_dma(&mut self, chip_ram: &[u8]) -> bool {
        self.dma_running = true;
        self.cpu_dat_pending = false;
        self.cpu_dat_latched = false;
        self.dma_ptr = self.lc & 0x001F_FFFE;
        self.dma_len_rem = self.effective_len();
        self.dat = Self::read_chip_word(chip_ram, self.dma_ptr);
        self.dma_ptr = self.dma_ptr.wrapping_add(2) & 0x001F_FFFE;
        self.dma_len_rem = self.dma_len_rem.saturating_sub(1);
        self.playing_low_byte = false;
        self.mod_phase_vol = false;
        self.current_sample = (self.dat >> 8) as i8;
        self.period_counter = self.effective_period();
        self.irq_count = self.irq_count.wrapping_add(1);
        true // Request AUDx IRQ on DMA start/reload
    }

    /// Fetches the next 16-bit word from Chip RAM, reloading `lc`/`len` and returning `true`
    /// if the transfer looped (raising Paula `AUDx` IRQ).
    fn fetch_next_word(&mut self, chip_ram: &[u8]) -> bool {
        let mut irq = false;
        if self.dma_len_rem == 0 {
            self.dma_ptr = self.lc & 0x001F_FFFE;
            self.dma_len_rem = self.effective_len();
            self.irq_count = self.irq_count.wrapping_add(1);
            irq = true;
        }
        self.dat = Self::read_chip_word(chip_ram, self.dma_ptr);
        self.dma_ptr = self.dma_ptr.wrapping_add(2) & 0x001F_FFFE;
        self.dma_len_rem = self.dma_len_rem.saturating_sub(1);
        irq
    }
}

/// Deterministic serializable state of the 2-pole Butterworth A500 LED filter + 1-pole RC filter.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AmigaAudioFilterState {
    /// Fixed A500 RC 1-pole low-pass history (L, R).
    pub rc_l: f32,
    pub rc_r: f32,
    /// Switchable A500 Power-LED 2-pole Direct-Form-II Transposed biquad state (L, R).
    pub led_z1_l: f32,
    pub led_z2_l: f32,
    pub led_z1_r: f32,
    pub led_z2_r: f32,
}

/// Deterministic SaveState snapshot for Paula audio + resampler.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PaulaAudioSaveState {
    pub channels: [PaulaAudioChannel; 4],
    pub cck_accum: u32,
    pub sample_acc_l: f32,
    pub sample_acc_r: f32,
    pub filter_state: AmigaAudioFilterState,
    pub filter_mode: AmigaAudioFilterMode,
    pub stereo_separation: u8,
    pub led_filter_hw_on: bool,
    pub drc_snapshot: DrcResamplerSnapshot,
}

/// Complete Paula 4-channel audio synthesizer, A500 filter bank, and 48 kHz SIMD Sinc resampler.
pub struct PaulaAudio {
    pub channels: [PaulaAudioChannel; 4],
    pub filter_mode: AmigaAudioFilterMode,
    pub stereo_separation: u8,
    pub led_filter_hw_on: bool,
    region: AmigaRegion,
    cck_accum: u32,
    sample_acc_l: f32,
    sample_acc_r: f32,
    filter_state: AmigaAudioFilterState,
    /// Precomputed 1-pole RC alpha (`~4.9 kHz`).
    rc_alpha: f32,
    /// Precomputed 2-pole Butterworth LED biquad (`~3.275 kHz`, `Q = 0.7071`).
    led_b0: f32,
    led_b1: f32,
    led_b2: f32,
    led_a1: f32,
    led_a2: f32,
    /// Buffered intermediate stereo pairs flushed to `DrcResampler` at frame end (zero alloc in hot loop).
    pending_stereo: Vec<f32>,
    resampler: DrcResampler,
    output_rate_hz: u32,
}

impl PaulaAudio {
    pub fn new(
        region: AmigaRegion,
        filter_mode: AmigaAudioFilterMode,
        stereo_separation: u8,
    ) -> Self {
        let input_rate = Self::input_rate_hz(region);
        let resampler =
            DrcResampler::new(DrcConfig::new(input_rate, CANONICAL_SAMPLE_RATE_HZ as f64));
        let mut s = Self {
            channels: [PaulaAudioChannel::default(); 4],
            filter_mode,
            stereo_separation: stereo_separation.min(100),
            led_filter_hw_on: true,
            region,
            cck_accum: 0,
            sample_acc_l: 0.0,
            sample_acc_r: 0.0,
            filter_state: AmigaAudioFilterState::default(),
            rc_alpha: 0.35,
            led_b0: 1.0,
            led_b1: 0.0,
            led_b2: 0.0,
            led_a1: 0.0,
            led_a2: 0.0,
            pending_stereo: Vec::with_capacity(2400),
            resampler,
            output_rate_hz: CANONICAL_SAMPLE_RATE_HZ,
        };
        s.recompute_filter_coeffs(input_rate);
        s
    }

    #[inline]
    fn input_rate_hz(region: AmigaRegion) -> f64 {
        (region.cck_hz() as f64) / (PAULA_AUDIO_CCK_STEP as f64)
    }

    fn recompute_filter_coeffs(&mut self, sample_rate: f64) {
        // 1-pole RC low-pass (~4.9 kHz A500 static analog RC filter).
        let rc_fc = 4_900.0f64;
        let dt = 1.0 / sample_rate;
        let rc = 1.0 / (core::f64::consts::TAU * rc_fc);
        self.rc_alpha = (dt / (rc + dt)) as f32;

        // 2-pole Butterworth low-pass (~3.275 kHz A500 Power-LED filter).
        let fc = 3_275.0f64;
        let w0 = core::f64::consts::TAU * fc / sample_rate;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let q = core::f64::consts::FRAC_1_SQRT_2;
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;
        self.led_b0 = (((1.0 - cos_w0) * 0.5) / a0) as f32;
        self.led_b1 = ((1.0 - cos_w0) / a0) as f32;
        self.led_b2 = (((1.0 - cos_w0) * 0.5) / a0) as f32;
        self.led_a1 = ((-2.0 * cos_w0) / a0) as f32;
        self.led_a2 = ((1.0 - alpha) / a0) as f32;
    }

    pub fn set_region(&mut self, region: AmigaRegion) {
        if self.region != region {
            self.region = region;
            let rate = Self::input_rate_hz(region);
            self.recompute_filter_coeffs(rate);
            self.resampler.set_rates(rate, self.output_rate_hz as f64);
        }
    }

    pub fn set_options(&mut self, filter_mode: AmigaAudioFilterMode, stereo_separation: u8) {
        self.filter_mode = filter_mode;
        self.stereo_separation = stereo_separation.min(100);
    }

    pub fn reset(&mut self) {
        self.channels = [PaulaAudioChannel::default(); 4];
        self.cck_accum = 0;
        self.sample_acc_l = 0.0;
        self.sample_acc_r = 0.0;
        self.filter_state = AmigaAudioFilterState::default();
        self.led_filter_hw_on = true;
        self.pending_stereo.clear();
        self.resampler.reset();
    }

    /// Writes Paula audio channel register (`ch` in `0..4`, `sub` in `0, 2, 4, 6, 8, 10`).
    pub fn write_reg(&mut self, ch: usize, sub: u16, val: u16) {
        let c = &mut self.channels[ch & 3];
        match sub {
            0x0 => c.lc = (c.lc & 0x0000_FFFF) | ((u32::from(val) & 0x001F) << 16),
            0x2 => c.lc = (c.lc & 0x001F_0000) | u32::from(val & 0xFFFE),
            0x4 => c.len = val,
            0x6 => c.per = val,
            0x8 => c.vol = (val & 0x7F).min(64) as u8,
            0xA => {
                if c.dma_running {
                    c.dat = val;
                } else if c.cpu_dat_pending {
                    // Double-buffered CPU ISR audio: hold next word until current word finishes
                    // playing its low byte rather than clobbering the active sample!
                    c.cpu_dat_hold = val;
                    c.cpu_dat_latched = true;
                } else {
                    c.dat = val;
                    c.cpu_dat_pending = true;
                    c.cpu_dat_latched = false;
                    c.playing_low_byte = false;
                    c.current_sample = (val >> 8) as i8;
                    c.period_counter = c.effective_period();
                }
            }
            _ => {}
        }
    }

    /// Applies `DMACON` audio enable bits (`DMAEN` bit 9 + `AUD0..3` bits 0..3).
    /// Returns bitmask of newly triggered `INTREQ` bits (`bits 7..10`).
    pub fn sync_dmacon(&mut self, dmacon: u16, chip_ram: &[u8]) -> u16 {
        let master = (dmacon & 0x0200) != 0;
        let mut irq_bits = 0u16;
        for ch in 0..4 {
            let enabled = master && (dmacon & (1u16 << ch)) != 0;
            if enabled && !self.channels[ch].dma_running {
                if self.channels[ch].start_dma(chip_ram) {
                    irq_bits |= 1u16 << (7 + ch);
                }
            } else if !enabled && self.channels[ch].dma_running {
                self.channels[ch].dma_running = false;
                self.channels[ch].current_sample = 0;
            }
        }
        irq_bits
    }

    /// Returns whether the A500 Power-LED low-pass filter is currently active.
    #[inline]
    pub const fn led_filter_effective(&self) -> bool {
        match self.filter_mode {
            AmigaAudioFilterMode::On => true,
            AmigaAudioFilterMode::Off => false,
            AmigaAudioFilterMode::Auto => self.led_filter_hw_on,
        }
    }

    /// Advances all 4 Paula channels by `cck_cycles` color clocks, executing DMA fetches,
    /// `ADKCON` volume/period modulation, stereo mixing, and A500 RC/LED filtering.
    ///
    /// Returns a bitmask of `INTREQ` audio bits (`bits 7..=10`) triggered during this span.
    pub fn step_cck(
        &mut self,
        mut cck_cycles: u32,
        dmacon: u16,
        adkcon: u16,
        chip_ram: &[u8],
    ) -> u16 {
        let mut irq_bits = self.sync_dmacon(dmacon, chip_ram);

        while cck_cycles > 0 {
            let to_sample = PAULA_AUDIO_CCK_STEP - self.cck_accum;
            // Find earliest channel period event so sub-64-CCK high frequencies stay accurate.
            let mut step = cck_cycles.min(to_sample);
            for ch in 0..4 {
                let c = &self.channels[ch];
                if (c.dma_running || c.cpu_dat_pending) && c.period_counter > 0 {
                    step = step.min(c.period_counter);
                }
            }
            if step == 0 {
                step = 1;
            }

            // Integrate current DAC output over `step` color clocks.
            let (raw_l, raw_r) = self.mix_instant_stereo(adkcon);
            let w = step as f32;
            self.sample_acc_l += raw_l * w;
            self.sample_acc_r += raw_r * w;
            self.cck_accum += step;
            cck_cycles -= step;

            // Advance channel period timers & process modulation/fetches.
            for ch in 0..4 {
                let active = self.channels[ch].dma_running || self.channels[ch].cpu_dat_pending;
                if !active {
                    continue;
                }
                if self.channels[ch].period_counter > step {
                    self.channels[ch].period_counter -= step;
                    continue;
                }
                // Timer expired!
                let use_v = (adkcon & (1u16 << ch)) != 0;
                let use_p = (adkcon & (1u16 << (ch + 4))) != 0;
                let is_modulator = use_v || use_p;

                if is_modulator {
                    let word = self.channels[ch].dat;
                    if ch < 3 {
                        let target = ch + 1;
                        if use_v && !use_p {
                            self.channels[target].vol = (word & 0x7F).min(64) as u8;
                        } else if use_p && !use_v {
                            self.channels[target].per = word;
                        } else {
                            // Both USEkV and USEkP: alternate period (even) and volume (odd).
                            if self.channels[ch].mod_phase_vol {
                                self.channels[target].vol = (word & 0x7F).min(64) as u8;
                            } else {
                                self.channels[target].per = word;
                            }
                            self.channels[ch].mod_phase_vol = !self.channels[ch].mod_phase_vol;
                        }
                    }
                    self.channels[ch].current_sample = 0;
                    if self.channels[ch].dma_running {
                        if self.channels[ch].fetch_next_word(chip_ram) {
                            irq_bits |= 1u16 << (7 + ch);
                        }
                    } else if self.channels[ch].cpu_dat_latched {
                        self.channels[ch].dat = self.channels[ch].cpu_dat_hold;
                        self.channels[ch].cpu_dat_latched = false;
                        self.channels[ch].irq_count = self.channels[ch].irq_count.wrapping_add(1);
                        irq_bits |= 1u16 << (7 + ch);
                    } else {
                        self.channels[ch].cpu_dat_pending = false;
                        self.channels[ch].irq_count = self.channels[ch].irq_count.wrapping_add(1);
                        irq_bits |= 1u16 << (7 + ch);
                    }
                } else if !self.channels[ch].playing_low_byte {
                    self.channels[ch].playing_low_byte = true;
                    self.channels[ch].current_sample = (self.channels[ch].dat & 0xFF) as i8;
                } else {
                    self.channels[ch].playing_low_byte = false;
                    if self.channels[ch].dma_running {
                        if self.channels[ch].fetch_next_word(chip_ram) {
                            irq_bits |= 1u16 << (7 + ch);
                        }
                        self.channels[ch].current_sample = (self.channels[ch].dat >> 8) as i8;
                    } else if self.channels[ch].cpu_dat_latched {
                        self.channels[ch].dat = self.channels[ch].cpu_dat_hold;
                        self.channels[ch].cpu_dat_latched = false;
                        self.channels[ch].current_sample = (self.channels[ch].dat >> 8) as i8;
                        self.channels[ch].irq_count = self.channels[ch].irq_count.wrapping_add(1);
                        irq_bits |= 1u16 << (7 + ch);
                    } else {
                        self.channels[ch].cpu_dat_pending = false;
                        self.channels[ch].current_sample = 0;
                        self.channels[ch].irq_count = self.channels[ch].irq_count.wrapping_add(1);
                        irq_bits |= 1u16 << (7 + ch);
                    }
                }
                self.channels[ch].period_counter = self.channels[ch].effective_period();
            }

            // Emit one filtered stereo sample every `PAULA_AUDIO_CCK_STEP` color clocks.
            if self.cck_accum >= PAULA_AUDIO_CCK_STEP {
                let inv = 1.0f32 / (PAULA_AUDIO_CCK_STEP as f32);
                let l = self.sample_acc_l * inv;
                let r = self.sample_acc_r * inv;
                self.sample_acc_l = 0.0;
                self.sample_acc_r = 0.0;
                self.cck_accum = 0;

                let (fl, fr) = self.apply_analog_filters(l, r);
                self.pending_stereo.push(fl);
                self.pending_stereo.push(fr);
            }
        }

        irq_bits
    }

    #[inline]
    fn mix_instant_stereo(&self, adkcon: u16) -> (f32, f32) {
        // Scale factor: 2 channels per side * 128 max abs sample * 64 max vol = 16384 -> [-1, 1]
        const NORM: f32 = 1.0 / 16_384.0;
        let mut ch_out = [0.0f32; 4];
        for (ch, slot) in ch_out.iter_mut().enumerate() {
            let is_mod = (adkcon & ((1u16 << ch) | (1u16 << (ch + 4)))) != 0;
            if !is_mod && (self.channels[ch].dma_running || self.channels[ch].cpu_dat_pending) {
                let s = f32::from(self.channels[ch].current_sample);
                let v = f32::from(self.channels[ch].vol);
                *slot = s * v * NORM;
            }
        }
        // Authentic Amiga L-R-R-L pairing: Ch0 + Ch3 -> Left, Ch1 + Ch2 -> Right.
        let hard_l = ch_out[0] + ch_out[3];
        let hard_r = ch_out[1] + ch_out[2];

        // Headphone stereo-separation blend (`0` = mono, `70` = default, `100` = pure L-R-R-L).
        let sep = f32::from(self.stereo_separation) * 0.01;
        let main_g = 0.5 + 0.5 * sep;
        let cross_g = 0.5 - 0.5 * sep;
        let mix_l = hard_l * main_g + hard_r * cross_g;
        let mix_r = hard_r * main_g + hard_l * cross_g;
        (mix_l, mix_r)
    }

    #[inline]
    fn apply_analog_filters(&mut self, mut l: f32, mut r: f32) -> (f32, f32) {
        // 1) A500 fixed RC low-pass (~4.9 kHz) unless explicitly disabled via `Off`.
        if !matches!(self.filter_mode, AmigaAudioFilterMode::Off) {
            let a = self.rc_alpha;
            self.filter_state.rc_l += a * (l - self.filter_state.rc_l);
            self.filter_state.rc_r += a * (r - self.filter_state.rc_r);
            l = self.filter_state.rc_l;
            r = self.filter_state.rc_r;
        } else {
            self.filter_state.rc_l = l;
            self.filter_state.rc_r = r;
        }

        // 2) Switchable A500 Power-LED 2-pole Butterworth low-pass (~3.275 kHz).
        if self.led_filter_effective() {
            let out_l = self.led_b0 * l + self.filter_state.led_z1_l;
            self.filter_state.led_z1_l =
                self.led_b1 * l - self.led_a1 * out_l + self.filter_state.led_z2_l;
            self.filter_state.led_z2_l = self.led_b2 * l - self.led_a2 * out_l;

            let out_r = self.led_b0 * r + self.filter_state.led_z1_r;
            self.filter_state.led_z1_r =
                self.led_b1 * r - self.led_a1 * out_r + self.filter_state.led_z2_r;
            self.filter_state.led_z2_r = self.led_b2 * r - self.led_a2 * out_r;

            l = out_l;
            r = out_r;
        } else {
            self.filter_state.led_z1_l = 0.0;
            self.filter_state.led_z2_l = 0.0;
            self.filter_state.led_z1_r = 0.0;
            self.filter_state.led_z2_r = 0.0;
        }

        (l.clamp(-1.0, 1.0), r.clamp(-1.0, 1.0))
    }

    /// Resamples and flushes all buffered Paula audio for the frame into `sink` via the
    /// 16-tap+ SIMD polyphase windowed-Sinc [`DrcResampler`].
    pub fn flush_to_sink(&mut self, drc_fill_ratio: f32, sink: &mut dyn AudioSink) -> u32 {
        let host_rate = sink.sample_rate_hz().max(8_000);
        if host_rate != self.output_rate_hz {
            self.output_rate_hz = host_rate;
            self.resampler
                .set_rates(Self::input_rate_hz(self.region), host_rate as f64);
        }
        self.resampler.update_drc(drc_fill_ratio);

        let before = self.pending_stereo.len() / 2;
        if before > 0 {
            self.resampler.push_stereo_slice(&self.pending_stereo, sink);
            self.pending_stereo.clear();
            let est = ((before as f64) / self.resampler.current_step()).round() as u32;
            return est;
        }
        0
    }

    pub fn save_state(&self) -> PaulaAudioSaveState {
        PaulaAudioSaveState {
            channels: self.channels,
            cck_accum: self.cck_accum,
            sample_acc_l: self.sample_acc_l,
            sample_acc_r: self.sample_acc_r,
            filter_state: self.filter_state,
            filter_mode: self.filter_mode,
            stereo_separation: self.stereo_separation,
            led_filter_hw_on: self.led_filter_hw_on,
            drc_snapshot: self.resampler.snapshot(),
        }
    }

    pub fn load_state(&mut self, state: &PaulaAudioSaveState) {
        self.channels = state.channels;
        self.cck_accum = state.cck_accum.min(PAULA_AUDIO_CCK_STEP - 1);
        self.sample_acc_l = state.sample_acc_l;
        self.sample_acc_r = state.sample_acc_r;
        self.filter_state = state.filter_state;
        self.filter_mode = state.filter_mode;
        self.stereo_separation = state.stereo_separation.min(100);
        self.led_filter_hw_on = state.led_filter_hw_on;
        self.pending_stereo.clear();
        self.resampler.restore(&state.drc_snapshot);
    }
}
