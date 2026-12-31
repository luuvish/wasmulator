// SPDX-License-Identifier: MIT
//! Clean-room Nintendo Virtual Boy **VSU (Virtual Sound Unit)** 6-channel stereo synthesizer
//! (`$0100_0000..$01FF_FFFF`, `$0000..$05FF`):
//! - 5 × 32-byte 6-bit programmable Wave RAMs (`$0000..$027F`)
//! - 32-byte signed 8-bit Modulation RAM (`$0280..$02FF`)
//! - Channels 0..=4: 5 Wavetable channels with 11-bit period, independent L/R 4-bit volumes,
//!   programmable interval timer, and hardware envelope generator with auto-reload/repeat.
//!   Channel 4 (hardware Channel 5) adds hardware **Frequency Sweep & 32-byte Modulation Table**.
//! - Channel 5 (hardware Channel 6): Selectable **8-tap 15-bit LFSR Noise** generator with stereo envelope.
//! - `$0580` (`SSTOP`): immediate master stop for all 6 channels.
//! - Resampled cleanly from exact native `41,666.6667 Hz` (`20 MHz / 480`) to host 48 kHz stereo
//!   via `wasmulator-runtime`'s 16-tap+ SIMD windowed-Sinc [`DrcResampler`].

use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};

use crate::profile::VB_CPU_CLOCK_HZ;

/// Exact CPU cycles per native VSU stereo DAC sample (`480` cycles @ 20 MHz = `41,666.6667 Hz`).
pub const VSU_CYCLES_PER_SAMPLE: u32 = 480;

/// Exact native VSU stereo output sample rate (`20_000_000 / 480 ≈ 41,666.6667 Hz`).
pub const VSU_NATIVE_SAMPLE_RATE_HZ: f64 =
    (VB_CPU_CLOCK_HZ as f64) / (VSU_CYCLES_PER_SAMPLE as f64);

/// Number of shared 32-sample 6-bit Wave RAM banks (`5`).
pub const VSU_WAVE_RAM_COUNT: usize = 5;

/// Samples per Wave RAM bank (`32`).
pub const VSU_WAVE_RAM_LEN: usize = 32;

/// Entries in Channel 5 signed Modulation RAM (`32`).
pub const VSU_MOD_RAM_LEN: usize = 32;

/// Total VSU synthesis channels (`5` wavetable + `1` LFSR noise = `6`).
pub const VSU_CHANNEL_COUNT: usize = 6;

/// Interval duration clock step: `3.84 ms = 76_800` CPU cycles @ 20 MHz.
const INTERVAL_STEP_CYCLES: u32 = 76_800;

/// Envelope clock step: `15.36 ms = 307_200` CPU cycles @ 20 MHz.
const ENVELOPE_STEP_CYCLES: u32 = 307_200;

/// Sweep / Modulation base clock (`CLK == 0`): `0.96 ms = 19_200` CPU cycles @ 20 MHz.
const SWEEP_BASE_FAST_CYCLES: u32 = 19_200;

/// Sweep / Modulation base clock (`CLK == 1`): `7.68 ms = 153_600` CPU cycles @ 20 MHz.
const SWEEP_BASE_SLOW_CYCLES: u32 = 153_600;

/// Authentic Virtual Boy VSU Channel 6 15-bit LFSR tap bit positions (`S6EV1` bits `6..4`).
pub const VSU_NOISE_TAP_BITS: [u8; 8] = [14, 10, 13, 4, 8, 6, 9, 11];

/// Pre-allocated native stereo sample buffer capacity (`4096` stereo frames = `8192` `f32`s).
const SAMPLE_BUF_CAPACITY: usize = 8192;

/// 1st-order AC-coupling DC-blocking high-pass filter coefficient (`fc ≈ 20 Hz`).
const DC_BLOCK_ALPHA: f32 = 0.9970;

/// Normalization scale mapping 6-channel peak `6 * 63 * 29 = 10_962` cleanly into `[-1.0, 1.0]`.
const VSU_OUTPUT_GAIN: f32 = 1.0 / 6_144.0;

/// Hardware state of one VSU channel (`0..=4` wavetable, `5` LFSR noise).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VsuChannel {
    /// `SxINT` (`+0x00`): bit 7 enable, bit 5 interval enable, bits 4..0 interval reload.
    pub int_reg: u8,
    /// `SxLRV` (`+0x04`): bits 7..4 Left volume, bits 3..0 Right volume.
    pub lrv: u8,
    /// 11-bit base frequency register (`SxFQH[2:0] << 8 | SxFQL`).
    pub freq: u16,
    /// Current active frequency (tracks hardware sweep/modulation on Channel 4).
    pub current_freq: u16,
    /// `SxEV0` (`+0x10`): bits 7..4 initial level, bit 3 dir (1=grow), bits 2..0 step interval.
    pub ev0: u8,
    /// `SxEV1` (`+0x14`): envelope enable/repeat, sweep/mod control (Ch4), LFSR tap (Ch5).
    pub ev1: u8,
    /// `SxRAM` (`+0x18`): Wave RAM bank select `0..=4` (Channels 0..=4).
    pub wave_ram_select: u8,
    /// `S5SWP` (`+0x1C`, Channel 4 only): sweep clock/interval/dir/shift.
    pub sweep_reg: u8,

    // --- Live Synthesis Counters ---
    /// True while channel output is active.
    pub enabled: bool,
    /// Remaining interval ticks (`0..=31`).
    pub interval_counter: u8,
    /// CPU cycle accumulator for `3.84 ms` interval clock.
    pub interval_cycles: u32,
    /// Current 4-bit envelope level (`0..=15`).
    pub env_level: u8,
    /// Remaining envelope step ticks (`0..=7`).
    pub env_step_counter: u8,
    /// CPU cycle accumulator for `15.36 ms` envelope clock.
    pub env_cycles: u32,
    /// CPU cycle countdown for waveform sample / LFSR shift step.
    pub phase_cycles: u32,
    /// Current 5-bit waveform sample index (`0..=31`, Channels 0..=4).
    pub wave_pos: u8,
    /// Channel 4 modulation table index (`0..=31`).
    pub mod_pos: u8,
    /// True while Channel 4 one-shot modulation is actively stepping (cleared without mutating `ev1`).
    pub mod_active: bool,
    /// CPU cycle accumulator for Channel 4 sweep/modulation step.
    pub sweep_cycles: u32,
    /// Channel 5 15-bit LFSR shift register (`0..=0x7FFF`).
    pub lfsr: u16,
    /// Last latched 6-bit channel output (`0..=63`).
    pub last_sample: u8,
}

impl Default for VsuChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl VsuChannel {
    pub const fn new() -> Self {
        Self {
            int_reg: 0,
            lrv: 0,
            freq: 0,
            current_freq: 0,
            ev0: 0,
            ev1: 0,
            wave_ram_select: 0,
            sweep_reg: 0,
            enabled: false,
            interval_counter: 0,
            interval_cycles: 0,
            env_level: 0,
            env_step_counter: 0,
            env_cycles: 0,
            phase_cycles: 0,
            wave_pos: 0,
            mod_pos: 0,
            mod_active: false,
            sweep_cycles: 0,
            lfsr: 0,
            last_sample: 0,
        }
    }

    /// Frequency period in CPU cycles for one wave sample (Ch 0..4) or one LFSR shift (Ch 5).
    #[inline]
    pub const fn step_period_cycles(&self, is_noise: bool) -> u32 {
        let base = 2048u32.saturating_sub((self.current_freq & 0x07FF) as u32);
        let ticks = if base == 0 { 1 } else { base };
        if is_noise {
            ticks * 40
        } else {
            ticks * 4
        }
    }

    /// Hardware effective 4-bit-scaled stereo volume for one side (`0..=29`).
    #[inline]
    const fn effective_vol(side_vol: u8, env: u8) -> u32 {
        let v = (side_vol & 0x0F) as u32;
        let e = (env & 0x0F) as u32;
        if v == 0 || e == 0 {
            0
        } else {
            ((v * e) >> 3) + 1
        }
    }

    /// Writes a channel register at relative offset `reg_off` (`0x00, 0x04, ..., 0x1C`).
    pub fn write_reg(&mut self, ch_idx: usize, reg_off: usize, val: u8) {
        let is_noise = ch_idx == 5;
        match reg_off {
            0x00 => {
                // SxINT
                self.int_reg = val & 0xBF;
                let enable = (val & 0x80) != 0;
                self.enabled = enable;
                if enable {
                    self.interval_counter = (val & 0x1F) + 1;
                    self.interval_cycles = 0;
                    self.env_level = (self.ev0 >> 4) & 0x0F;
                    self.env_step_counter = (self.ev0 & 0x07) + 1;
                    self.env_cycles = 0;
                    self.wave_pos = 0;
                    self.mod_pos = 0;
                    self.mod_active = true;
                    self.sweep_cycles = 0;
                    self.current_freq = self.freq;
                    self.phase_cycles = self.step_period_cycles(is_noise);
                    if is_noise {
                        self.lfsr = 0;
                    }
                }
            }
            0x04 => {
                // SxLRV
                self.lrv = val;
            }
            0x08 => {
                // SxFQL
                self.freq = (self.freq & 0x0700) | u16::from(val);
                self.current_freq = self.freq;
            }
            0x0C => {
                // SxFQH
                self.freq = (self.freq & 0x00FF) | (u16::from(val & 0x07) << 8);
                self.current_freq = self.freq;
            }
            0x10 => {
                // SxEV0
                self.ev0 = val;
                self.env_level = (val >> 4) & 0x0F;
                self.env_step_counter = (val & 0x07) + 1;
                self.env_cycles = 0;
            }
            0x14 => {
                // SxEV1
                let prev_ev1 = self.ev1;
                self.ev1 = val & 0x73;
                if (val & 0x01) != 0 {
                    self.env_step_counter = (self.ev0 & 0x07) + 1;
                }
                if ch_idx == 4 && (prev_ev1 & 0x40) == 0 && (val & 0x40) != 0 {
                    self.mod_active = true;
                    self.mod_pos = 0;
                }
                if is_noise {
                    self.lfsr = 0;
                }
            }
            0x18 if ch_idx < 5 => {
                // SxRAM
                self.wave_ram_select = val & 0x07;
            }
            0x1C if ch_idx == 4 => {
                // S5SWP
                self.sweep_reg = val;
            }
            _ => {}
        }
    }

    /// Reads back a channel register for debug/software inspection.
    pub const fn read_reg(&self, ch_idx: usize, reg_off: usize) -> u8 {
        match reg_off {
            0x00 => (self.int_reg & 0x7F) | if self.enabled { 0x80 } else { 0 },
            0x04 => self.lrv,
            0x08 => (self.freq & 0xFF) as u8,
            0x0C => ((self.freq >> 8) & 0x07) as u8,
            0x10 => self.ev0,
            0x14 => self.ev1,
            0x18 if ch_idx < 5 => self.wave_ram_select,
            0x1C if ch_idx == 4 => self.sweep_reg,
            _ => 0,
        }
    }

    /// Advances channel timers, envelope, sweep/modulation, and wave/LFSR phase by `cycles`
    /// and returns `(left_sum, right_sum)` contributions.
    #[inline]
    pub fn step_and_sample(
        &mut self,
        ch_idx: usize,
        cycles: u32,
        wave_ram: &[[u8; VSU_WAVE_RAM_LEN]; VSU_WAVE_RAM_COUNT],
        mod_ram: &[i8; VSU_MOD_RAM_LEN],
    ) -> (u32, u32) {
        if !self.enabled {
            self.last_sample = 0;
            return (0, 0);
        }

        // 1. Hardware interval duration timer (`SxINT` bit 5).
        if (self.int_reg & 0x20) != 0 {
            self.interval_cycles = self.interval_cycles.saturating_add(cycles);
            while self.interval_cycles >= INTERVAL_STEP_CYCLES {
                self.interval_cycles -= INTERVAL_STEP_CYCLES;
                if self.interval_counter > 0 {
                    self.interval_counter -= 1;
                }
                if self.interval_counter == 0 {
                    self.enabled = false;
                    self.last_sample = 0;
                    return (0, 0);
                }
            }
        }

        // 2. Hardware envelope generator (`SxEV1` bit 0 = enable, bit 1 = repeat).
        if (self.ev1 & 0x01) != 0 {
            self.env_cycles = self.env_cycles.saturating_add(cycles);
            while self.env_cycles >= ENVELOPE_STEP_CYCLES {
                self.env_cycles -= ENVELOPE_STEP_CYCLES;
                if self.env_step_counter > 0 {
                    self.env_step_counter -= 1;
                }
                if self.env_step_counter == 0 {
                    self.env_step_counter = (self.ev0 & 0x07) + 1;
                    let grow = (self.ev0 & 0x08) != 0;
                    let repeat = (self.ev1 & 0x02) != 0;
                    if grow {
                        if self.env_level < 15 {
                            self.env_level += 1;
                        } else if repeat {
                            self.env_level = (self.ev0 >> 4) & 0x0F;
                        }
                    } else if self.env_level > 0 {
                        self.env_level -= 1;
                    } else if repeat {
                        self.env_level = (self.ev0 >> 4) & 0x0F;
                    }
                }
            }
        }

        // 3. Channel 4 (hardware Channel 5) Frequency Sweep & 32-byte Modulation Table.
        // Hardware S5EV1 bits: bit 6 (`0x40`) = Enable, bit 5 (`0x20`) = Repeat, bit 4 (`0x10`) = Function (`0`=Sweep, `1`=Mod).
        if ch_idx == 4 && (self.ev1 & 0x40) != 0 {
            let is_mod = (self.ev1 & 0x10) != 0;
            let swp_int = (self.sweep_reg >> 4) & 0x07;
            if swp_int > 0 && (!is_mod || self.mod_active) {
                let base_cyc = if (self.sweep_reg & 0x80) != 0 {
                    SWEEP_BASE_SLOW_CYCLES
                } else {
                    SWEEP_BASE_FAST_CYCLES
                };
                let step_cyc = base_cyc * u32::from(swp_int);
                self.sweep_cycles = self.sweep_cycles.saturating_add(cycles);
                while self.sweep_cycles >= step_cyc {
                    self.sweep_cycles -= step_cyc;
                    if is_mod {
                        // 32-byte signed Modulation Table mode.
                        let offset = i32::from(mod_ram[(self.mod_pos & 31) as usize]);
                        let next_f = (i32::from(self.freq) + offset) & 0x07FF;
                        self.current_freq = next_f as u16;
                        if self.mod_pos < 31 {
                            self.mod_pos += 1;
                        } else if (self.ev1 & 0x20) != 0 {
                            self.mod_pos = 0;
                        } else {
                            // One-shot modulation complete: latch `current_freq` without mutating `ev1`.
                            self.mod_active = false;
                            break;
                        }
                    } else {
                        // Hardware Frequency Sweep mode.
                        let shift = self.sweep_reg & 0x07;
                        let delta = self.current_freq >> shift;
                        let up = (self.sweep_reg & 0x08) != 0;
                        if up {
                            let next_f = u32::from(self.current_freq) + u32::from(delta);
                            if next_f > 2047 {
                                self.enabled = false;
                                self.last_sample = 0;
                                return (0, 0);
                            }
                            self.current_freq = next_f as u16;
                        } else {
                            self.current_freq = self.current_freq.saturating_sub(delta);
                        }
                    }
                }
            }
        }

        // 4. Advance frequency phase counter and sample Wave RAM or 15-bit LFSR Noise.
        let is_noise = ch_idx == 5;
        let period = self.step_period_cycles(is_noise);
        if cycles >= self.phase_cycles {
            let rem = cycles - self.phase_cycles;
            let steps = 1 + (rem / period);
            self.phase_cycles = period - (rem % period);
            if is_noise {
                let tap = VSU_NOISE_TAP_BITS[((self.ev1 >> 4) & 0x07) as usize];
                // Cap single-tick iterations cleanly while preserving exact deterministic LFSR advance.
                for _ in 0..steps.min(64) {
                    let fb = (!(((self.lfsr >> 7) ^ (self.lfsr >> tap)) & 1)) & 1;
                    self.lfsr = ((self.lfsr << 1) | fb) & 0x7FFF;
                }
            } else {
                self.wave_pos = ((u32::from(self.wave_pos) + steps) & 31) as u8;
            }
        } else {
            self.phase_cycles -= cycles;
        }

        let raw_sample: u8 = if is_noise {
            if (self.lfsr & 1) != 0 {
                63
            } else {
                0
            }
        } else {
            let bank = usize::from(self.wave_ram_select);
            if bank < VSU_WAVE_RAM_COUNT {
                wave_ram[bank][usize::from(self.wave_pos & 31)] & 0x3F
            } else {
                0
            }
        };
        self.last_sample = raw_sample;

        let l_vol = Self::effective_vol(self.lrv >> 4, self.env_level);
        let r_vol = Self::effective_vol(self.lrv, self.env_level);
        (u32::from(raw_sample) * l_vol, u32::from(raw_sample) * r_vol)
    }
}

/// Deterministic SaveState snapshot of [`VbVsu`] (includes `DrcResamplerSnapshot`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VbVsuSaveState {
    pub wave_ram: [[u8; VSU_WAVE_RAM_LEN]; VSU_WAVE_RAM_COUNT],
    pub mod_ram: [i8; VSU_MOD_RAM_LEN],
    pub channels: [VsuChannel; VSU_CHANNEL_COUNT],
    pub cycle_accum: u32,
    pub hp_prev_in_l: f32,
    pub hp_prev_in_r: f32,
    pub hp_prev_out_l: f32,
    pub hp_prev_out_r: f32,
    pub resampler: DrcResamplerSnapshot,
    pub sample_buf: Vec<f32>,
}

/// Zero-allocation frame-counting & finite-clamping [`AudioSink`] adapter.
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

/// Complete Virtual Boy VSU 6-channel stereo synthesizer + 48 kHz [`DrcResampler`].
#[derive(Clone, Debug)]
pub struct VbVsu {
    /// 5 × 32-byte 6-bit programmable Wave RAM slots (`$0000..$027F`).
    pub wave_ram: [[u8; VSU_WAVE_RAM_LEN]; VSU_WAVE_RAM_COUNT],
    /// 32-byte signed Channel 5 Modulation Table (`$0280..$02FF`).
    pub mod_ram: [i8; VSU_MOD_RAM_LEN],
    /// 6 synthesis channels (`0..=4` wavetable, `5` LFSR noise).
    pub channels: [VsuChannel; VSU_CHANNEL_COUNT],
    /// Sub-sample CPU cycle accumulator (`0..VSU_CYCLES_PER_SAMPLE`).
    pub cycle_accum: u32,
    hp_prev_in_l: f32,
    hp_prev_in_r: f32,
    hp_prev_out_l: f32,
    hp_prev_out_r: f32,
    resampler: DrcResampler,
    sample_buf: Vec<f32>,
}

impl Default for VbVsu {
    fn default() -> Self {
        Self::new()
    }
}

impl VbVsu {
    /// Constructs power-on reset VSU state with pre-allocated 48 kHz [`DrcResampler`].
    pub fn new() -> Self {
        let cfg = DrcConfig::new(VSU_NATIVE_SAMPLE_RATE_HZ, CANONICAL_SAMPLE_RATE_HZ as f64);
        Self {
            wave_ram: [[0u8; VSU_WAVE_RAM_LEN]; VSU_WAVE_RAM_COUNT],
            mod_ram: [0i8; VSU_MOD_RAM_LEN],
            channels: core::array::from_fn(|_| VsuChannel::new()),
            cycle_accum: 0,
            hp_prev_in_l: 0.0,
            hp_prev_in_r: 0.0,
            hp_prev_out_l: 0.0,
            hp_prev_out_r: 0.0,
            resampler: DrcResampler::new(cfg),
            sample_buf: Vec::with_capacity(SAMPLE_BUF_CAPACITY),
        }
    }

    /// Resets all VSU Wave RAM, Modulation RAM, channels, and resampler filter state.
    pub fn reset(&mut self) {
        self.wave_ram = [[0u8; VSU_WAVE_RAM_LEN]; VSU_WAVE_RAM_COUNT];
        self.mod_ram = [0i8; VSU_MOD_RAM_LEN];
        for ch in &mut self.channels {
            *ch = VsuChannel::new();
        }
        self.cycle_accum = 0;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.resampler.reset();
        self.sample_buf.clear();
    }

    /// Writes a byte to VSU Region 1 address offset (`addr & 0x07FF`, word-spaced registers).
    pub fn write8(&mut self, addr: u32, val: u8) {
        let off = (addr & 0x07FF) as usize;
        if (off & 3) != 0 {
            return;
        }
        if off < 0x0280 {
            // 5 × 32-byte Wave RAMs (`$0000..$027C`, 6-bit samples).
            let bank = off >> 7;
            let idx = (off >> 2) & 31;
            self.wave_ram[bank][idx] = val & 0x3F;
        } else if off < 0x0300 {
            // 32-byte signed Modulation RAM (`$0280..$02FC`).
            let idx = ((off - 0x0280) >> 2) & 31;
            self.mod_ram[idx] = val as i8;
        } else if (0x0400..0x0580).contains(&off) {
            // 6 Channel control banks (`$0400..$057C`, 0x40 bytes per channel).
            let rel = off - 0x0400;
            let ch_idx = rel >> 6;
            let reg_off = rel & 0x3F;
            if ch_idx < VSU_CHANNEL_COUNT {
                self.channels[ch_idx].write_reg(ch_idx, reg_off, val);
            }
        } else if off == 0x0580 {
            // SSTOP (`$0580`): writing bit 0 stops all 6 channels immediately.
            if (val & 0x01) != 0 {
                for ch in &mut self.channels {
                    ch.enabled = false;
                    ch.int_reg &= !0x80;
                    ch.last_sample = 0;
                }
            }
        }
    }

    /// Reads back a VSU register / RAM byte (for debug inspection & software reads).
    pub fn read8(&self, addr: u32) -> u8 {
        let off = (addr & 0x07FF) as usize;
        if (off & 3) != 0 {
            return 0;
        }
        if off < 0x0280 {
            let bank = off >> 7;
            let idx = (off >> 2) & 31;
            self.wave_ram[bank][idx]
        } else if off < 0x0300 {
            let idx = ((off - 0x0280) >> 2) & 31;
            self.mod_ram[idx] as u8
        } else if (0x0400..0x0580).contains(&off) {
            let rel = off - 0x0400;
            let ch_idx = rel >> 6;
            let reg_off = rel & 0x3F;
            if ch_idx < VSU_CHANNEL_COUNT {
                self.channels[ch_idx].read_reg(ch_idx, reg_off)
            } else {
                0
            }
        } else {
            0
        }
    }

    /// Advances the VSU by `cpu_cycles` (20 MHz master clock), generating stereo native samples.
    #[inline]
    pub fn advance_cycles(&mut self, cpu_cycles: u32) {
        self.cycle_accum = self.cycle_accum.saturating_add(cpu_cycles);
        while self.cycle_accum >= VSU_CYCLES_PER_SAMPLE {
            self.cycle_accum -= VSU_CYCLES_PER_SAMPLE;
            let (raw_l, raw_r) = self.render_one_sample();
            // 1st-order DC-blocking high-pass filter matching AC-coupled headphone output.
            let out_l = raw_l - self.hp_prev_in_l + DC_BLOCK_ALPHA * self.hp_prev_out_l;
            let out_r = raw_r - self.hp_prev_in_r + DC_BLOCK_ALPHA * self.hp_prev_out_r;
            self.hp_prev_in_l = raw_l;
            self.hp_prev_in_r = raw_r;
            self.hp_prev_out_l = out_l;
            self.hp_prev_out_r = out_r;

            if self.sample_buf.len() + 2 <= SAMPLE_BUF_CAPACITY {
                self.sample_buf.push(out_l.clamp(-1.0, 1.0));
                self.sample_buf.push(out_r.clamp(-1.0, 1.0));
            }
        }
    }

    /// Renders one stereo sample pair across all 6 VSU channels for `VSU_CYCLES_PER_SAMPLE` cycles.
    #[inline]
    fn render_one_sample(&mut self) -> (f32, f32) {
        let mut sum_l = 0u32;
        let mut sum_r = 0u32;
        let wave_ram = &self.wave_ram;
        let mod_ram = &self.mod_ram;
        for (idx, ch) in self.channels.iter_mut().enumerate() {
            let (cl, cr) = ch.step_and_sample(idx, VSU_CYCLES_PER_SAMPLE, wave_ram, mod_ram);
            sum_l = sum_l.saturating_add(cl);
            sum_r = sum_r.saturating_add(cr);
        }
        (
            (sum_l as f32) * VSU_OUTPUT_GAIN,
            (sum_r as f32) * VSU_OUTPUT_GAIN,
        )
    }

    /// Flushes buffered native VSU stereo samples through [`DrcResampler`] to `sink`.
    /// Returns the number of host stereo frames produced.
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let out_rate = sink.sample_rate_hz().max(8_000) as f64;
        self.resampler
            .set_rates(VSU_NATIVE_SAMPLE_RATE_HZ, out_rate);
        self.resampler.update_drc(drc_fill_ratio);

        let mut counting = CountingAudioSink {
            inner: sink,
            frames_written: 0,
        };
        if !self.sample_buf.is_empty() {
            self.resampler
                .push_stereo_slice(&self.sample_buf, &mut counting);
            self.sample_buf.clear();
        }
        counting.frames_written
    }

    /// Captures deterministic SaveState snapshot.
    pub fn save_state(&self) -> VbVsuSaveState {
        VbVsuSaveState {
            wave_ram: self.wave_ram,
            mod_ram: self.mod_ram,
            channels: self.channels.clone(),
            cycle_accum: self.cycle_accum,
            hp_prev_in_l: self.hp_prev_in_l,
            hp_prev_in_r: self.hp_prev_in_r,
            hp_prev_out_l: self.hp_prev_out_l,
            hp_prev_out_r: self.hp_prev_out_r,
            resampler: self.resampler.snapshot(),
            sample_buf: self.sample_buf.clone(),
        }
    }

    /// Restores deterministic SaveState snapshot.
    pub fn load_state(&mut self, st: &VbVsuSaveState) {
        self.wave_ram = st.wave_ram;
        self.mod_ram = st.mod_ram;
        self.channels = st.channels.clone();
        self.cycle_accum = st.cycle_accum;
        self.hp_prev_in_l = st.hp_prev_in_l;
        self.hp_prev_in_r = st.hp_prev_in_r;
        self.hp_prev_out_l = st.hp_prev_out_l;
        self.hp_prev_out_r = st.hp_prev_out_r;
        self.resampler.restore(&st.resampler);
        self.sample_buf.clear();
        let copy_len = st.sample_buf.len().min(SAMPLE_BUF_CAPACITY);
        self.sample_buf
            .extend_from_slice(&st.sample_buf[..copy_len]);
    }
}
