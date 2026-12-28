// SPDX-License-Identifier: MIT
//! Clean-room Ricoh 2A03 (NTSC) / 2A07 (PAL) Audio Processing Unit (APU).
//!
//! Implements Pulse 1/2 (sweep/duty/length/envelope), Triangle (linear counter), Noise (15-bit
//! LFSR), DMC (sample reader + DMA trigger + IRQ), 4-step & 5-step frame counter with exact
//! `$4017` write jitter and IRQ timing, non-linear DAC mixer LUT, expansion audio mixing, and
//! 16-tap+ SIMD windowed-Sinc 48 kHz DRC resampling via `wasmulator_runtime_common::DrcResampler`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime_common::{DrcConfig, DrcResampler, DrcResamplerSnapshot};

use crate::NesRegion;

/// NTSC Ricoh 2A03 CPU clock frequency (`21,477,272.727... / 12 Hz`).
pub const NTSC_CPU_HZ: f64 = 1_789_772.727_272_727_3;
/// PAL Ricoh 2A07 CPU clock frequency (`26,601,712.5 / 16 Hz`).
pub const PAL_CPU_HZ: f64 = 1_662_607.031_25;

/// CPU cycles averaged per intermediate audio sample pushed into the 16-tap Sinc `DrcResampler`.
/// `1.78977 MHz / 16 ≈ 111.86 kHz` -> `base_step ≈ 2.33` to 48 kHz (crisp anti-aliasing + fast).
const DECIMATE_CYCLES: u32 = 16;

const LENGTH_TABLE: [u8; 32] = [
    10, 254, 20, 2, 40, 4, 80, 6, 160, 8, 60, 10, 14, 12, 26, 14, 12, 16, 24, 18, 48, 20, 96, 22,
    192, 24, 72, 26, 16, 28, 32, 30,
];

const DUTY_TABLE: [[u8; 8]; 4] = [
    [0, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 0, 0, 0],
    [1, 0, 0, 1, 1, 1, 1, 1],
];

const TRIANGLE_SEQ: [u8; 32] = [
    15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
    13, 14, 15,
];

const NOISE_PERIOD_NTSC: [u16; 16] = [
    4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068,
];

const NOISE_PERIOD_PAL: [u16; 16] = [
    4, 8, 14, 30, 60, 88, 118, 148, 188, 236, 354, 472, 708, 944, 1890, 3778,
];

const DMC_RATE_NTSC: [u16; 16] = [
    428, 380, 340, 320, 286, 254, 226, 214, 190, 160, 142, 128, 106, 84, 72, 54,
];

const DMC_RATE_PAL: [u16; 16] = [
    398, 354, 316, 298, 276, 236, 210, 198, 176, 148, 132, 118, 98, 78, 66, 50,
];

/// Precomputed non-linear 2A03 pulse mixer LUT (`0..=30`).
fn build_pulse_lut() -> [f32; 31] {
    let mut lut = [0.0f32; 31];
    for (n, slot) in lut.iter_mut().enumerate().skip(1) {
        *slot = 95.52 / (8128.0 / (n as f32) + 100.0);
    }
    lut
}

/// Precomputed non-linear 2A03 TND mixer LUT (`3*tri + 2*noise + dmc` in `0..=202`).
fn build_tnd_lut() -> [f32; 203] {
    let mut lut = [0.0f32; 203];
    for (n, slot) in lut.iter_mut().enumerate().skip(1) {
        *slot = 163.67 / (24329.0 / (n as f32) + 100.0);
    }
    lut
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Envelope {
    start: bool,
    loop_flag: bool,
    constant_vol: bool,
    period: u8,
    divider: u8,
    decay: u8,
}

impl Envelope {
    fn clock(&mut self) {
        if self.start {
            self.start = false;
            self.decay = 15;
            self.divider = self.period;
        } else if self.divider == 0 {
            self.divider = self.period;
            if self.decay > 0 {
                self.decay -= 1;
            } else if self.loop_flag {
                self.decay = 15;
            }
        } else {
            self.divider -= 1;
        }
    }

    #[inline(always)]
    fn volume(&self) -> u8 {
        if self.constant_vol {
            self.period
        } else {
            self.decay
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PulseChannel {
    is_pulse1: bool,
    enabled: bool,
    duty: u8,
    duty_pos: u8,
    length_halt: bool,
    length_counter: u8,
    envelope: Envelope,
    sweep_enabled: bool,
    sweep_period: u8,
    sweep_negate: bool,
    sweep_shift: u8,
    sweep_reload: bool,
    sweep_divider: u8,
    timer_period: u16,
    timer_counter: u16,
}

impl PulseChannel {
    fn new(is_pulse1: bool) -> Self {
        Self {
            is_pulse1,
            ..Self::default()
        }
    }

    fn write_reg(&mut self, reg: u8, val: u8) {
        match reg & 3 {
            0 => {
                self.duty = (val >> 6) & 0x03;
                self.length_halt = (val & 0x20) != 0;
                self.envelope.loop_flag = self.length_halt;
                self.envelope.constant_vol = (val & 0x10) != 0;
                self.envelope.period = val & 0x0F;
            }
            1 => {
                self.sweep_enabled = (val & 0x80) != 0;
                self.sweep_period = (val >> 4) & 0x07;
                self.sweep_negate = (val & 0x08) != 0;
                self.sweep_shift = val & 0x07;
                self.sweep_reload = true;
            }
            2 => {
                self.timer_period = (self.timer_period & 0x0700) | u16::from(val);
            }
            3 => {
                self.timer_period = (self.timer_period & 0x00FF) | (u16::from(val & 0x07) << 8);
                if self.enabled {
                    self.length_counter = LENGTH_TABLE[usize::from(val >> 3)];
                }
                self.duty_pos = 0;
                self.envelope.start = true;
            }
            _ => {}
        }
    }

    fn sweep_target_period(&self) -> u16 {
        let change = self.timer_period >> self.sweep_shift;
        if self.sweep_negate {
            if self.is_pulse1 {
                // Pulse 1 adds one's complement (-change - 1).
                self.timer_period.saturating_sub(change + 1)
            } else {
                // Pulse 2 adds two's complement (-change).
                self.timer_period.saturating_sub(change)
            }
        } else {
            self.timer_period.wrapping_add(change)
        }
    }

    #[inline(always)]
    fn sweep_muting(&self) -> bool {
        self.timer_period < 8 || (!self.sweep_negate && self.sweep_target_period() > 0x07FF)
    }

    fn clock_sweep(&mut self) {
        let target = self.sweep_target_period();
        let muted = self.timer_period < 8 || (!self.sweep_negate && target > 0x07FF);
        if self.sweep_divider == 0 && self.sweep_enabled && self.sweep_shift > 0 && !muted {
            self.timer_period = target;
        }
        if self.sweep_divider == 0 || self.sweep_reload {
            self.sweep_divider = self.sweep_period;
            self.sweep_reload = false;
        } else {
            self.sweep_divider -= 1;
        }
    }

    fn clock_length(&mut self) {
        if !self.length_halt && self.length_counter > 0 {
            self.length_counter -= 1;
        }
    }

    #[inline(always)]
    fn clock_timer(&mut self) {
        if self.timer_counter == 0 {
            self.timer_counter = self.timer_period;
            self.duty_pos = (self.duty_pos.wrapping_sub(1)) & 7;
        } else {
            self.timer_counter -= 1;
        }
    }

    #[inline(always)]
    fn output(&self) -> u8 {
        if !self.enabled || self.length_counter == 0 || self.sweep_muting() {
            return 0;
        }
        if DUTY_TABLE[usize::from(self.duty)][usize::from(self.duty_pos)] == 0 {
            0
        } else {
            self.envelope.volume()
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct TriangleChannel {
    enabled: bool,
    control_flag: bool,
    linear_reload_val: u8,
    linear_reload_flag: bool,
    linear_counter: u8,
    length_counter: u8,
    timer_period: u16,
    timer_counter: u16,
    seq_pos: u8,
}

impl TriangleChannel {
    fn write_reg(&mut self, reg: u8, val: u8) {
        match reg & 3 {
            0 => {
                self.control_flag = (val & 0x80) != 0;
                self.linear_reload_val = val & 0x7F;
            }
            2 => {
                self.timer_period = (self.timer_period & 0x0700) | u16::from(val);
            }
            3 => {
                self.timer_period = (self.timer_period & 0x00FF) | (u16::from(val & 0x07) << 8);
                if self.enabled {
                    self.length_counter = LENGTH_TABLE[usize::from(val >> 3)];
                }
                self.linear_reload_flag = true;
            }
            _ => {}
        }
    }

    fn clock_linear(&mut self) {
        if self.linear_reload_flag {
            self.linear_counter = self.linear_reload_val;
        } else if self.linear_counter > 0 {
            self.linear_counter -= 1;
        }
        if !self.control_flag {
            self.linear_reload_flag = false;
        }
    }

    fn clock_length(&mut self) {
        if !self.control_flag && self.length_counter > 0 {
            self.length_counter -= 1;
        }
    }

    #[inline(always)]
    fn clock_timer(&mut self) {
        if self.timer_counter == 0 {
            self.timer_counter = self.timer_period;
            if self.length_counter > 0 && self.linear_counter > 0 && self.timer_period >= 2 {
                self.seq_pos = (self.seq_pos + 1) & 31;
            }
        } else {
            self.timer_counter -= 1;
        }
    }

    #[inline(always)]
    fn output(&self) -> u8 {
        TRIANGLE_SEQ[usize::from(self.seq_pos)]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct NoiseChannel {
    enabled: bool,
    length_halt: bool,
    length_counter: u8,
    envelope: Envelope,
    mode_flag: bool,
    timer_period: u16,
    timer_counter: u16,
    lfsr: u16,
}

impl Default for NoiseChannel {
    fn default() -> Self {
        Self {
            enabled: false,
            length_halt: false,
            length_counter: 0,
            envelope: Envelope::default(),
            mode_flag: false,
            timer_period: NOISE_PERIOD_NTSC[0],
            timer_counter: 0,
            lfsr: 1,
        }
    }
}

impl NoiseChannel {
    fn write_reg(&mut self, reg: u8, val: u8, region: NesRegion) {
        match reg & 3 {
            0 => {
                self.length_halt = (val & 0x20) != 0;
                self.envelope.loop_flag = self.length_halt;
                self.envelope.constant_vol = (val & 0x10) != 0;
                self.envelope.period = val & 0x0F;
            }
            2 => {
                self.mode_flag = (val & 0x80) != 0;
                let idx = usize::from(val & 0x0F);
                self.timer_period = match region {
                    NesRegion::Ntsc => NOISE_PERIOD_NTSC[idx],
                    NesRegion::Pal => NOISE_PERIOD_PAL[idx],
                };
            }
            3 => {
                if self.enabled {
                    self.length_counter = LENGTH_TABLE[usize::from(val >> 3)];
                }
                self.envelope.start = true;
            }
            _ => {}
        }
    }

    fn clock_length(&mut self) {
        if !self.length_halt && self.length_counter > 0 {
            self.length_counter -= 1;
        }
    }

    #[inline(always)]
    fn clock_timer(&mut self) {
        if self.timer_counter == 0 {
            self.timer_counter = self.timer_period.saturating_sub(1);
            let tap = if self.mode_flag { 6 } else { 1 };
            let feedback = (self.lfsr ^ (self.lfsr >> tap)) & 1;
            self.lfsr = (self.lfsr >> 1) | (feedback << 14);
        } else {
            self.timer_counter -= 1;
        }
    }

    #[inline(always)]
    fn output(&self) -> u8 {
        if !self.enabled || self.length_counter == 0 || (self.lfsr & 1) != 0 {
            0
        } else {
            self.envelope.volume()
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DmcChannel {
    irq_enabled: bool,
    irq_flag: bool,
    loop_flag: bool,
    rate_period: u16,
    timer_counter: u16,
    output_level: u8,
    sample_addr: u16,
    sample_length: u16,
    current_addr: u16,
    bytes_remaining: u16,
    sample_buffer: u8,
    sample_buffer_filled: bool,
    shift_reg: u8,
    bits_remaining: u8,
    silence: bool,
    /// When `Some(addr)`, bus must execute a DMC DMA read and call `complete_dma_read(byte)`.
    pending_dma_addr: Option<u16>,
}

impl Default for DmcChannel {
    fn default() -> Self {
        Self {
            irq_enabled: false,
            irq_flag: false,
            loop_flag: false,
            rate_period: DMC_RATE_NTSC[0],
            timer_counter: DMC_RATE_NTSC[0],
            output_level: 0,
            sample_addr: 0xC000,
            sample_length: 1,
            current_addr: 0xC000,
            bytes_remaining: 0,
            sample_buffer: 0,
            sample_buffer_filled: false,
            shift_reg: 0,
            bits_remaining: 8,
            silence: true,
            pending_dma_addr: None,
        }
    }
}

impl DmcChannel {
    fn write_reg(&mut self, reg: u8, val: u8, region: NesRegion) {
        match reg & 3 {
            0 => {
                self.irq_enabled = (val & 0x80) != 0;
                if !self.irq_enabled {
                    self.irq_flag = false;
                }
                self.loop_flag = (val & 0x40) != 0;
                let idx = usize::from(val & 0x0F);
                self.rate_period = match region {
                    NesRegion::Ntsc => DMC_RATE_NTSC[idx],
                    NesRegion::Pal => DMC_RATE_PAL[idx],
                };
            }
            1 => {
                self.output_level = val & 0x7F;
            }
            2 => {
                self.sample_addr = 0xC000 | (u16::from(val) << 6);
            }
            3 => {
                self.sample_length = (u16::from(val) << 4) | 1;
            }
            _ => {}
        }
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.irq_flag = false;
        if !enabled {
            self.bytes_remaining = 0;
        } else if self.bytes_remaining == 0 {
            self.current_addr = self.sample_addr;
            self.bytes_remaining = self.sample_length;
            self.maybe_request_dma();
        }
    }

    #[inline]
    fn maybe_request_dma(&mut self) {
        if !self.sample_buffer_filled && self.bytes_remaining > 0 && self.pending_dma_addr.is_none()
        {
            self.pending_dma_addr = Some(self.current_addr);
        }
    }

    fn complete_dma_read(&mut self, byte: u8) {
        self.pending_dma_addr = None;
        self.sample_buffer = byte;
        self.sample_buffer_filled = true;
        self.current_addr = if self.current_addr == 0xFFFF {
            0x8000
        } else {
            self.current_addr + 1
        };
        if self.bytes_remaining > 0 {
            self.bytes_remaining -= 1;
            if self.bytes_remaining == 0 {
                if self.loop_flag {
                    self.current_addr = self.sample_addr;
                    self.bytes_remaining = self.sample_length;
                } else if self.irq_enabled {
                    self.irq_flag = true;
                }
            }
        }
    }

    #[inline(always)]
    fn clock_timer(&mut self) {
        if self.timer_counter > 1 {
            self.timer_counter -= 1;
            return;
        }
        self.timer_counter = self.rate_period;

        if !self.silence {
            if (self.shift_reg & 1) != 0 {
                if self.output_level <= 125 {
                    self.output_level += 2;
                }
            } else if self.output_level >= 2 {
                self.output_level -= 2;
            }
        }
        self.shift_reg >>= 1;
        self.bits_remaining = self.bits_remaining.saturating_sub(1);
        if self.bits_remaining == 0 {
            self.bits_remaining = 8;
            if self.sample_buffer_filled {
                self.silence = false;
                self.shift_reg = self.sample_buffer;
                self.sample_buffer_filled = false;
                self.maybe_request_dma();
            } else {
                self.silence = true;
            }
        }
    }
}

/// Complete Ricoh 2A03 / 2A07 APU state + 16-tap SIMD Sinc DRC resampler.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Apu {
    region: NesRegion,
    pulse1: PulseChannel,
    pulse2: PulseChannel,
    triangle: TriangleChannel,
    noise: NoiseChannel,
    dmc: DmcChannel,

    // Frame counter (`$4017`)
    mode_5step: bool,
    irq_inhibit: bool,
    frame_irq_flag: bool,
    /// Hardware `/IRQ` line asserts starting at step 4 (`29829`), 1 CPU cycle after `frame_irq_flag`
    /// first becomes visible in `$4015` (`29828`).
    frame_irq_line: bool,
    frame_cycle: u32,
    /// Pending `$4017` reset countdown (`3` on odd CPU cycle, `4` on even CPU cycle).
    frame_reset_delay: u8,
    pending_5step: bool,
    /// Alternates every CPU cycle (tracks even/odd APU "get"/"put" cycle parity).
    odd_cpu_cycle: bool,

    // Box decimation accumulator & high-pass DC filter state
    decim_accum: f32,
    decim_count: u32,
    hp_prev_in: f32,
    hp_prev_out: f32,

    // Non-serialized host mixer LUTs & resampler (rebuilt deterministically on load/reset)
    #[serde(skip, default = "build_pulse_lut")]
    pulse_lut: [f32; 31],
    #[serde(skip, default = "build_tnd_lut")]
    tnd_lut: [f32; 203],
    #[serde(skip, default = "default_resampler")]
    resampler: DrcResampler,
    #[serde(skip)]
    sample_buf: Vec<f32>,
}

fn default_resampler() -> DrcResampler {
    let in_rate = NTSC_CPU_HZ / f64::from(DECIMATE_CYCLES);
    DrcResampler::new(DrcConfig::new(in_rate, f64::from(CANONICAL_SAMPLE_RATE_HZ)))
}

impl Apu {
    pub fn new(region: NesRegion) -> Self {
        let in_rate = Self::intermediate_rate_hz(region);
        Self {
            region,
            pulse1: PulseChannel::new(true),
            pulse2: PulseChannel::new(false),
            triangle: TriangleChannel::default(),
            noise: NoiseChannel::default(),
            dmc: DmcChannel::default(),
            mode_5step: false,
            irq_inhibit: false,
            frame_irq_flag: false,
            frame_irq_line: false,
            frame_cycle: 0,
            frame_reset_delay: 0,
            pending_5step: false,
            odd_cpu_cycle: false,
            decim_accum: 0.0,
            decim_count: 0,
            hp_prev_in: 0.0,
            hp_prev_out: 0.0,
            pulse_lut: build_pulse_lut(),
            tnd_lut: build_tnd_lut(),
            resampler: DrcResampler::new(DrcConfig::new(
                in_rate,
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
            sample_buf: Vec::with_capacity(2560),
        }
    }

    #[inline]
    fn intermediate_rate_hz(region: NesRegion) -> f64 {
        let cpu_hz = match region {
            NesRegion::Ntsc => NTSC_CPU_HZ,
            NesRegion::Pal => PAL_CPU_HZ,
        };
        cpu_hz / f64::from(DECIMATE_CYCLES)
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            let region = self.region;
            *self = Self::new(region);
        } else {
            // Soft reset silences all channels via $4015 = 0, preserves $4017 mode/inhibit,
            // resets frame counter after 3-4 cycles.
            self.write_reg(0x4015, 0x00);
            self.frame_irq_flag = false;
            self.frame_irq_line = false;
            self.dmc.irq_flag = false;
            self.frame_cycle = 0;
            self.frame_reset_delay = 0;
            self.resampler.reset();
            self.sample_buf.clear();
        }
    }

    /// Serializes APU + exact `DrcResamplerSnapshot` for bit-exact SaveState/Rewind audio.
    pub fn save_snapshot(&self) -> (Self, DrcResamplerSnapshot) {
        (self.clone(), self.resampler.snapshot())
    }

    /// Rebuilds non-serialized LUTs and restores exact `DrcResamplerSnapshot` on SaveState load.
    pub fn post_load_init(&mut self, resampler_snap: &DrcResamplerSnapshot) {
        self.pulse_lut = build_pulse_lut();
        self.tnd_lut = build_tnd_lut();
        self.resampler = DrcResampler::new(DrcConfig::new(
            Self::intermediate_rate_hz(self.region),
            f64::from(CANONICAL_SAMPLE_RATE_HZ),
        ));
        self.resampler.restore(resampler_snap);
        self.sample_buf = Vec::with_capacity(2560);
    }

    #[inline(always)]
    pub fn irq_pending(&self) -> bool {
        self.frame_irq_line || self.dmc.irq_flag
    }

    #[inline(always)]
    pub fn take_pending_dmc_dma(&mut self) -> Option<u16> {
        self.dmc.pending_dma_addr.take()
    }

    #[inline(always)]
    pub fn has_pending_dmc_dma(&self) -> bool {
        self.dmc.pending_dma_addr.is_some()
    }

    #[inline]
    pub fn complete_dmc_dma(&mut self, byte: u8) {
        self.dmc.complete_dma_read(byte);
    }

    /// Reads `$4015` status register with exact frame IRQ clear behavior (open bus preserved in bit 5).
    pub fn read_status(&mut self, open_bus: u8) -> u8 {
        let mut status = open_bus & 0x20;
        if self.pulse1.length_counter > 0 {
            status |= 0x01;
        }
        if self.pulse2.length_counter > 0 {
            status |= 0x02;
        }
        if self.triangle.length_counter > 0 {
            status |= 0x04;
        }
        if self.noise.length_counter > 0 {
            status |= 0x08;
        }
        if self.dmc.bytes_remaining > 0 {
            status |= 0x10;
        }
        if self.frame_irq_flag {
            status |= 0x40;
        }
        if self.dmc.irq_flag {
            status |= 0x80;
        }
        // Clear frame IRQ flag on read unless it is being asserted on this exact cycle.
        let irq_assert_cycle =
            !self.mode_5step && !self.irq_inhibit && matches!(self.frame_cycle, 29828..=29830);
        if !irq_assert_cycle {
            self.frame_irq_flag = false;
            self.frame_irq_line = false;
        }
        status
    }

    /// Side-effect-free peek of `$4015`.
    pub fn peek_status(&self) -> u8 {
        let mut status = 0u8;
        if self.pulse1.length_counter > 0 {
            status |= 0x01;
        }
        if self.pulse2.length_counter > 0 {
            status |= 0x02;
        }
        if self.triangle.length_counter > 0 {
            status |= 0x04;
        }
        if self.noise.length_counter > 0 {
            status |= 0x08;
        }
        if self.dmc.bytes_remaining > 0 {
            status |= 0x10;
        }
        if self.frame_irq_flag {
            status |= 0x40;
        }
        if self.dmc.irq_flag {
            status |= 0x80;
        }
        status
    }

    /// Writes an APU register (`$4000..=$4013`, `$4015`, `$4017`).
    pub fn write_reg(&mut self, addr: u16, val: u8) {
        match addr {
            0x4000..=0x4003 => self.pulse1.write_reg((addr & 3) as u8, val),
            0x4004..=0x4007 => self.pulse2.write_reg((addr & 3) as u8, val),
            0x4008..=0x400B => self.triangle.write_reg((addr & 3) as u8, val),
            0x400C..=0x400F => self.noise.write_reg((addr & 3) as u8, val, self.region),
            0x4010..=0x4013 => self.dmc.write_reg((addr & 3) as u8, val, self.region),
            0x4015 => {
                self.pulse1.enabled = (val & 0x01) != 0;
                if !self.pulse1.enabled {
                    self.pulse1.length_counter = 0;
                }
                self.pulse2.enabled = (val & 0x02) != 0;
                if !self.pulse2.enabled {
                    self.pulse2.length_counter = 0;
                }
                self.triangle.enabled = (val & 0x04) != 0;
                if !self.triangle.enabled {
                    self.triangle.length_counter = 0;
                }
                self.noise.enabled = (val & 0x08) != 0;
                if !self.noise.enabled {
                    self.noise.length_counter = 0;
                }
                self.dmc.set_enabled((val & 0x10) != 0);
            }
            0x4017 => {
                self.pending_5step = (val & 0x80) != 0;
                self.irq_inhibit = (val & 0x40) != 0;
                if self.irq_inhibit {
                    self.frame_irq_flag = false;
                    self.frame_irq_line = false;
                }
                // Hardware `$4017` write jitter: 3 CPU cycles if written on an odd CPU cycle,
                // 4 CPU cycles if written on an even CPU cycle.
                self.frame_reset_delay = if self.odd_cpu_cycle { 3 } else { 4 };
            }
            _ => {}
        }
    }

    fn clock_quarter_frame(&mut self) {
        self.pulse1.envelope.clock();
        self.pulse2.envelope.clock();
        self.noise.envelope.clock();
        self.triangle.clock_linear();
    }

    fn clock_half_frame(&mut self) {
        self.clock_quarter_frame();
        self.pulse1.clock_length();
        self.pulse1.clock_sweep();
        self.pulse2.clock_length();
        self.pulse2.clock_sweep();
        self.triangle.clock_length();
        self.noise.clock_length();
    }

    /// Advances the APU by `1` CPU cycle, mixing `expansion_sample` into the decimation accumulator.
    #[inline]
    pub fn tick_cpu_cycle(&mut self, expansion_sample: f32) {
        self.odd_cpu_cycle = !self.odd_cpu_cycle;

        // Triangle & DMC clock every CPU cycle; Pulse 1/2 & Noise clock every 2 CPU cycles.
        self.triangle.clock_timer();
        self.dmc.clock_timer();
        if !self.odd_cpu_cycle {
            self.pulse1.clock_timer();
            self.pulse2.clock_timer();
            self.noise.clock_timer();
        }

        // Advance frame counter sequencer (exact NTSC/PAL cycle timings).
        self.frame_cycle += 1;
        let (s1, s2, s3, s4_pre, s4, s4_wrap, s5, s5_wrap) = match self.region {
            NesRegion::Ntsc => (7457, 14913, 22371, 29828, 29829, 29830, 37281, 37282),
            NesRegion::Pal => (8313, 16627, 24939, 33252, 33253, 33254, 41565, 41566),
        };

        if !self.mode_5step {
            if self.frame_cycle == s1 || self.frame_cycle == s3 {
                self.clock_quarter_frame();
            } else if self.frame_cycle == s2 {
                self.clock_half_frame();
            } else if self.frame_cycle == s4_pre {
                if !self.irq_inhibit {
                    self.frame_irq_flag = true;
                }
            } else if self.frame_cycle == s4 {
                self.clock_half_frame();
                if !self.irq_inhibit {
                    self.frame_irq_flag = true;
                    self.frame_irq_line = true;
                }
            } else if self.frame_cycle >= s4_wrap {
                if !self.irq_inhibit {
                    self.frame_irq_flag = true;
                    self.frame_irq_line = true;
                }
                self.frame_cycle = 0;
            }
        } else if self.frame_cycle == s1 || self.frame_cycle == s3 {
            self.clock_quarter_frame();
        } else if self.frame_cycle == s2 || self.frame_cycle == s5 {
            self.clock_half_frame();
        } else if self.frame_cycle >= s5_wrap {
            self.frame_cycle = 0;
        }

        // Delayed `$4017` frame counter reset.
        if self.frame_reset_delay > 0 {
            self.frame_reset_delay -= 1;
            if self.frame_reset_delay == 0 {
                self.mode_5step = self.pending_5step;
                self.frame_cycle = 0;
                if self.mode_5step {
                    self.clock_half_frame();
                }
            }
        }

        // Non-linear DAC mix + expansion audio -> 16-cycle box-decimation buffer.
        let p_idx = usize::from(self.pulse1.output() + self.pulse2.output());
        let tnd_idx = usize::from(
            self.triangle.output() * 3 + self.noise.output() * 2 + self.dmc.output_level,
        );
        let raw_mix = self.pulse_lut[p_idx] + self.tnd_lut[tnd_idx] + expansion_sample;

        self.decim_accum += raw_mix;
        self.decim_count += 1;
        if self.decim_count >= DECIMATE_CYCLES {
            let avg = self.decim_accum * (1.0 / DECIMATE_CYCLES as f32);
            self.decim_accum = 0.0;
            self.decim_count = 0;

            // Gentle 1st-order DC-blocking high-pass filter (~37 Hz at 111.86 kHz)
            // removing the unipolar NES DAC DC offset cleanly.
            let hp_out = avg - self.hp_prev_in + 0.9979 * self.hp_prev_out;
            self.hp_prev_in = avg;
            self.hp_prev_out = hp_out;

            if self.sample_buf.len() < self.sample_buf.capacity() {
                self.sample_buf.push(hp_out.clamp(-1.0, 1.0));
            }
        }
    }

    /// Resamples all buffered intermediate audio samples for the frame through the 16-tap+ SIMD
    /// windowed-Sinc `DrcResampler` directly into `sink` (zero heap allocation).
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let out_rate = f64::from(sink.sample_rate_hz().max(8_000));
        self.resampler
            .set_rates(Self::intermediate_rate_hz(self.region), out_rate);
        self.resampler.update_drc(drc_fill_ratio);

        let mut produced_approx = 0u32;
        let step = self.resampler.current_step();
        if !self.sample_buf.is_empty() {
            produced_approx = ((self.sample_buf.len() as f64) / step).round() as u32;
            for &s in &self.sample_buf {
                self.resampler.push_mono(s, sink);
            }
            self.resampler.flush(sink);
            self.sample_buf.clear();
        }
        produced_approx
    }

    /// Discards any buffered samples without pushing to a host sink (used by `step_instruction` if desired).
    #[inline]
    pub fn clear_buffered_samples(&mut self) {
        self.sample_buf.clear();
    }
}
