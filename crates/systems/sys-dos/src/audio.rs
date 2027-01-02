// SPDX-License-Identifier: MIT
//! Complete clean-room IBM PC / MS-DOS audio subsystem (`#![forbid(unsafe_code)]`, zero `dyn`):
//! - **AdLib (YM3812 OPL2) & Sound Blaster Pro / SB16 (YMF262 OPL3)** reusing
//!   `wasmulator-sound-opl4::Opl4` FM engine (`$388..=$38B`, `$220..=$223`, `$228/$229`)
//! - **Sound Blaster 16 DSP (`$226/$22A/$22C/$22E/$22F`, DSP v4.05)**:
//!   8/16-bit mono/stereo single-cycle & auto-init DMA PCM (DMA1 Ch 1 / DMA2 Ch 5),
//!   Creative 2/3/4-bit ADPCM decode, Direct DAC `0x10`, and **CT1745 Stereo Mixer** (`$224/$225`)
//! - **i8253/8254 PIT Channel 2 PC Speaker** + direct port `$61` PWM
//! - **MPU-401 UART MIDI Stub** (`$330/$331`)
//! - **Red Book CD-DA Stereo Mixing** (`44.1 kHz`) -> 16-tap+ SIMD windowed-Sinc 48 kHz
//!   `DrcResampler` with post-clamp (`peak <= 1.0`, zero NaN/Inf).

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};
use wasmulator_runtime::{DrcConfig, DrcResampler, DrcResamplerSnapshot};
use wasmulator_sound_opl4::{
    Opl4, Opl4SaveState, PC_OPL3_SAMPLE_RATE_HZ, SAMPLE_RATE_HZ as OPL_SAMPLE_RATE_HZ,
};

/// Internal native mix sample rate (`44,100 Hz`, exact match for OPL3 FM and Red Book CD-DA).
pub const DOS_AUDIO_NATIVE_RATE_HZ: u32 = OPL_SAMPLE_RATE_HZ;
const SAMPLE_BUF_CAPACITY: usize = 8192;
const DC_BLOCK_ALPHA: f32 = 0.9965;

/// Sound Blaster 16 DMA transfer mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SbDmaMode {
    #[default]
    Idle,
    Pcm8Mono,
    Pcm8Stereo,
    Pcm16Mono,
    Pcm16Stereo,
    Adpcm4,
    Adpcm3,
    Adpcm2,
}

/// Clean-room Sound Blaster 16 DSP (v4.05) + CT1745 Stereo Mixer (`$220..=$22F`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sb16Dsp {
    pub reset_latch: u8,
    pub read_buf: VecDeque<u8>,
    pub cmd_active: u8,
    pub cmd_expected_args: u8,
    pub cmd_args: [u8; 4],
    pub cmd_arg_pos: u8,

    pub speaker_on: bool,
    pub sample_rate_hz: u32,
    pub block_size: u16,
    pub dma_mode: SbDmaMode,
    pub dma_active: bool,
    pub dma_paused: bool,
    pub dma_auto_init: bool,
    pub dma_signed: bool,
    pub dma_remaining: u32,
    pub dma_reload: u32,
    pub is_16bit_dma: bool,

    pub adpcm_ref: u8,
    pub adpcm_step: i8,
    pub adpcm_has_ref: bool,
    pub adpcm_byte: u8,
    pub adpcm_sub_left: u8,

    pub irq8_pending: bool,
    pub irq16_pending: bool,
    pub test_reg: u8,
    pub e2_value: u8,
    pub e2_count: u8,
    /// Pending 1-byte DMA write value for SB16 `0xE2` DMA Identification command.
    #[serde(default)]
    pub e2_dma_pending: Option<u8>,
    /// True when `sample_rate_hz` was set via legacy `0x40` Time Constant (byte rate = 2x stereo frame rate).
    #[serde(default)]
    pub rate_from_time_constant: bool,
    /// Remaining silence samples for SB16 `0x80` Silence DAC command before raising IRQ 8.
    #[serde(default)]
    pub silence_remaining: u32,

    pub mixer_idx: u8,
    pub mixer_regs: Vec<u8>,

    pub phase_accum: u64,
    pub last_l: f32,
    pub last_r: f32,
}

impl Default for Sb16Dsp {
    fn default() -> Self {
        Self::new()
    }
}

impl Sb16Dsp {
    pub fn new() -> Self {
        let mut mixer_regs = vec![0u8; 256];
        // CT1745 default stereo gains (5-bit top-aligned = 0xF8 max, default ~75% = 0xC0)
        mixer_regs[0x04] = 0xCC; // Legacy Voice Vol
        mixer_regs[0x22] = 0xCC; // Legacy Master Vol
        mixer_regs[0x26] = 0xCC; // Legacy FM Vol
        mixer_regs[0x28] = 0xCC; // Legacy CD Vol
        mixer_regs[0x30] = 0xC0; // Master L
        mixer_regs[0x31] = 0xC0; // Master R
        mixer_regs[0x32] = 0xC0; // Voice L
        mixer_regs[0x33] = 0xC0; // Voice R
        mixer_regs[0x34] = 0xC0; // FM L
        mixer_regs[0x35] = 0xC0; // FM R
        mixer_regs[0x36] = 0xC0; // CD L
        mixer_regs[0x37] = 0xC0; // CD R
        mixer_regs[0x3B] = 0xC0; // PC Speaker
        mixer_regs[0x80] = 0x02; // IRQ 5
        mixer_regs[0x81] = 0x22; // 8-bit DMA 1 (bit 1) + 16-bit DMA 5 (bit 5)
        Self {
            reset_latch: 0,
            read_buf: VecDeque::with_capacity(16),
            cmd_active: 0,
            cmd_expected_args: 0,
            cmd_args: [0; 4],
            cmd_arg_pos: 0,
            speaker_on: true,
            sample_rate_hz: 22_050,
            block_size: 0x07FF,
            dma_mode: SbDmaMode::Idle,
            dma_active: false,
            dma_paused: false,
            dma_auto_init: false,
            dma_signed: false,
            dma_remaining: 0,
            dma_reload: 0,
            is_16bit_dma: false,
            adpcm_ref: 0x80,
            adpcm_step: 0,
            adpcm_has_ref: false,
            adpcm_byte: 0,
            adpcm_sub_left: 0,
            irq8_pending: false,
            irq16_pending: false,
            test_reg: 0,
            e2_value: 0xAA,
            e2_count: 0,
            e2_dma_pending: None,
            rate_from_time_constant: false,
            silence_remaining: 0,
            mixer_idx: 0,
            mixer_regs,
            phase_accum: 0,
            last_l: 0.0,
            last_r: 0.0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn dsp_soft_reset(&mut self) {
        self.read_buf.clear();
        self.read_buf.push_back(0xAA);
        self.cmd_active = 0;
        self.cmd_expected_args = 0;
        self.cmd_arg_pos = 0;
        self.speaker_on = true;
        self.dma_active = false;
        self.dma_paused = false;
        self.dma_mode = SbDmaMode::Idle;
        self.dma_remaining = 0;
        self.silence_remaining = 0;
        self.irq8_pending = false;
        self.irq16_pending = false;
        self.adpcm_ref = 0x80;
        self.adpcm_step = 0;
        self.adpcm_has_ref = false;
        self.adpcm_sub_left = 0;
        self.e2_value = 0xAA;
        self.e2_count = 0;
        self.e2_dma_pending = None;
        self.last_l = 0.0;
        self.last_r = 0.0;
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.irq8_pending || self.irq16_pending
    }

    #[inline]
    pub fn configured_irq_line(&self) -> u8 {
        match self.mixer_regs[0x80] & 0x0F {
            0x01 => 2,
            0x04 => 7,
            0x08 => 10,
            _ => 5,
        }
    }

    /// Returns the configured 8-bit DMA1 channel (`0`, `1`, or `3`) decoded from CT1745 Mixer `0x81`.
    #[inline]
    pub fn configured_dma8_channel(&self) -> usize {
        let r = self.mixer_regs[0x81];
        if (r & 0x08) != 0 {
            3
        } else if (r & 0x01) != 0 {
            0
        } else {
            1
        }
    }

    /// Returns the configured 16-bit DMA2 channel index (`1`=Ch5, `2`=Ch6, `3`=Ch7) from Mixer `0x81`.
    #[inline]
    pub fn configured_dma16_channel(&self) -> usize {
        let r = self.mixer_regs[0x81];
        if (r & 0x80) != 0 {
            3
        } else if (r & 0x40) != 0 {
            2
        } else {
            1
        }
    }

    #[inline]
    fn mixer_gain(&self, reg: usize) -> f32 {
        f32::from(self.mixer_regs[reg] >> 3) / 31.0
    }

    #[inline]
    pub fn master_gains(&self) -> (f32, f32) {
        (self.mixer_gain(0x30), self.mixer_gain(0x31))
    }

    #[inline]
    pub fn voice_gains(&self) -> (f32, f32) {
        (self.mixer_gain(0x32), self.mixer_gain(0x33))
    }

    #[inline]
    pub fn fm_gains(&self) -> (f32, f32) {
        (self.mixer_gain(0x34), self.mixer_gain(0x35))
    }

    #[inline]
    pub fn cd_gains(&self) -> (f32, f32) {
        (self.mixer_gain(0x36), self.mixer_gain(0x37))
    }

    pub fn read_mixer(&self) -> u8 {
        match self.mixer_idx {
            0x82 => {
                let mut st = 0x20u8;
                if self.irq8_pending {
                    st |= 0x01;
                }
                if self.irq16_pending {
                    st |= 0x02;
                }
                st
            }
            idx => self.mixer_regs[usize::from(idx)],
        }
    }

    pub fn write_mixer(&mut self, val: u8) {
        let idx = usize::from(self.mixer_idx);
        if idx == 0x00 {
            // Reset all volume, stereo/filter (`0x0E`), and legacy SB Pro registers while keeping IRQ/DMA (`0x80`/`0x81`)
            self.mixer_regs[0x04] = 0xCC;
            self.mixer_regs[0x0E] = 0x00;
            self.mixer_regs[0x22] = 0xCC;
            self.mixer_regs[0x26] = 0xCC;
            self.mixer_regs[0x28] = 0xCC;
            self.mixer_regs[0x30] = 0xC0;
            self.mixer_regs[0x31] = 0xC0;
            self.mixer_regs[0x32] = 0xC0;
            self.mixer_regs[0x33] = 0xC0;
            self.mixer_regs[0x34] = 0xC0;
            self.mixer_regs[0x35] = 0xC0;
            self.mixer_regs[0x36] = 0xC0;
            self.mixer_regs[0x37] = 0xC0;
            self.mixer_regs[0x3B] = 0xC0;
            return;
        }
        self.mixer_regs[idx] = val;
        // Mirror SB Pro legacy 4-bit registers into CT1745 5-bit registers
        match idx {
            0x04 => {
                self.mixer_regs[0x32] = (val & 0xF0) | 0x08;
                self.mixer_regs[0x33] = ((val & 0x0F) << 4) | 0x08;
            }
            0x22 => {
                self.mixer_regs[0x30] = (val & 0xF0) | 0x08;
                self.mixer_regs[0x31] = ((val & 0x0F) << 4) | 0x08;
            }
            0x26 => {
                self.mixer_regs[0x34] = (val & 0xF0) | 0x08;
                self.mixer_regs[0x35] = ((val & 0x0F) << 4) | 0x08;
            }
            0x28 => {
                self.mixer_regs[0x36] = (val & 0xF0) | 0x08;
                self.mixer_regs[0x37] = ((val & 0x0F) << 4) | 0x08;
            }
            _ => {}
        }
    }

    pub fn write_reset(&mut self, val: u8) {
        let bit0 = val & 1;
        if self.reset_latch == 1 && bit0 == 0 {
            self.dsp_soft_reset();
        }
        self.reset_latch = bit0;
    }

    pub fn read_data(&mut self) -> u8 {
        self.read_buf.pop_front().unwrap_or(0xAA)
    }

    pub fn read_write_status(&self) -> u8 {
        0x7F // Bit 7 = 0 -> DSP ready to accept command/data
    }

    /// Reads port `$22E` (Read Buffer Status + acknowledges 8-bit SB IRQ).
    pub fn read_data_avail_ack8(&mut self) -> u8 {
        self.irq8_pending = false;
        if self.read_buf.is_empty() {
            0x7F
        } else {
            0xFF
        }
    }

    /// Reads port `$22F` (acknowledges 16-bit SB16 IRQ).
    pub fn read_ack16(&mut self) -> u8 {
        self.irq16_pending = false;
        0xFF
    }

    pub fn write_cmd_or_data(&mut self, val: u8) {
        if self.cmd_expected_args > 0 {
            let pos = usize::from(self.cmd_arg_pos);
            if pos < self.cmd_args.len() {
                self.cmd_args[pos] = val;
            }
            self.cmd_arg_pos += 1;
            if self.cmd_arg_pos >= self.cmd_expected_args {
                let cmd = self.cmd_active;
                let args = self.cmd_args;
                self.cmd_active = 0;
                self.cmd_expected_args = 0;
                self.cmd_arg_pos = 0;
                self.execute_cmd(cmd, args);
            }
            return;
        }

        let expected = match val {
            0x10 | 0x40 | 0xE0 | 0xE2 | 0xE4 => 1,
            0x14 | 0x16 | 0x17 | 0x41 | 0x42 | 0x48 | 0x74 | 0x75 | 0x76 | 0x77 | 0x80 => 2,
            0xB0..=0xCF => 3, // SB16 generic 16-bit / 8-bit DMA commands: [mode, len_lo, len_hi]
            _ => 0,
        };
        if expected == 0 {
            self.execute_cmd(val, [0; 4]);
        } else {
            self.cmd_active = val;
            self.cmd_expected_args = expected;
            self.cmd_arg_pos = 0;
        }
    }

    fn execute_cmd(&mut self, cmd: u8, args: [u8; 4]) {
        match cmd {
            0x10 => {
                // Direct 8-bit unsigned DAC
                let s = (f32::from(args[0]) - 128.0) / 128.0;
                self.last_l = s;
                self.last_r = s;
            }
            0x14 => {
                // 8-bit Single-Cycle DMA PCM (stereo if SB Pro mixer 0x0E bit 1 set)
                let len = u32::from(u16::from_le_bytes([args[0], args[1]])) + 1;
                let stereo = (self.mixer_regs[0x0E] & 0x02) != 0;
                let mode = if stereo {
                    SbDmaMode::Pcm8Stereo
                } else {
                    SbDmaMode::Pcm8Mono
                };
                self.start_dma(mode, len, false, false, false);
            }
            0x16 | 0x17 => {
                let len = u32::from(u16::from_le_bytes([args[0], args[1]])) + 1;
                self.adpcm_has_ref = cmd == 0x16;
                self.adpcm_step = 0;
                self.adpcm_sub_left = 0;
                self.start_dma(SbDmaMode::Adpcm2, len, false, false, false);
            }
            0x1C | 0x90 | 0x91 => {
                // 8-bit Auto-Init (or High-Speed Single-Cycle 0x91) DMA PCM
                let len = u32::from(self.block_size) + 1;
                let stereo = (self.mixer_regs[0x0E] & 0x02) != 0;
                let mode = if stereo {
                    SbDmaMode::Pcm8Stereo
                } else {
                    SbDmaMode::Pcm8Mono
                };
                self.start_dma(mode, len, cmd != 0x91, false, false);
            }
            0x1F => {
                let len = u32::from(self.block_size) + 1;
                self.adpcm_has_ref = false;
                self.adpcm_step = 0;
                self.start_dma(SbDmaMode::Adpcm2, len, true, false, false);
            }
            0x20 => self.read_buf.push_back(0x80), // Direct ADC silence
            0x40 => {
                // Set Time Constant: byte rate = 1_000_000 / (256 - tc)
                let denom = (256u32).saturating_sub(u32::from(args[0])).max(1);
                self.sample_rate_hz = (1_000_000 / denom).clamp(4_000, 48_000);
                self.rate_from_time_constant = true;
            }
            0x41 | 0x42 => {
                // SB16 Set Output / Input Sample Rate (big-endian u16, direct frame rate!)
                let hz = u32::from(u16::from_be_bytes([args[0], args[1]]));
                self.sample_rate_hz = hz.clamp(4_000, 48_000);
                self.rate_from_time_constant = false;
            }
            0x48 => {
                self.block_size = u16::from_le_bytes([args[0], args[1]]);
            }
            0x74 | 0x75 => {
                let len = u32::from(u16::from_le_bytes([args[0], args[1]])) + 1;
                self.adpcm_has_ref = cmd == 0x74;
                self.adpcm_step = 0;
                self.adpcm_sub_left = 0;
                self.start_dma(SbDmaMode::Adpcm4, len, false, false, false);
            }
            0x76 | 0x77 => {
                let len = u32::from(u16::from_le_bytes([args[0], args[1]])) + 1;
                self.adpcm_has_ref = cmd == 0x76;
                self.adpcm_step = 0;
                self.adpcm_sub_left = 0;
                self.start_dma(SbDmaMode::Adpcm3, len, false, false, false);
            }
            0x7D | 0x7F => {
                let len = u32::from(self.block_size) + 1;
                self.adpcm_has_ref = false;
                self.adpcm_step = 0;
                let mode = if cmd == 0x7D {
                    SbDmaMode::Adpcm4
                } else {
                    SbDmaMode::Adpcm3
                };
                self.start_dma(mode, len, true, false, false);
            }
            0x80 => {
                // Silence DAC for (len + 1) samples, then trigger 8-bit IRQ
                let len = u32::from(u16::from_le_bytes([args[0], args[1]])) + 1;
                self.dma_active = false;
                self.dma_mode = SbDmaMode::Idle;
                self.silence_remaining = len;
                self.last_l = 0.0;
                self.last_r = 0.0;
            }
            0xB0..=0xCF => {
                // SB16 generic DMA command:
                // cmd bit 4..7 = 0xB (16-bit) or 0xC (8-bit); bit 2 = auto-init; bit 3 = input (0=output)
                let is_16 = (cmd & 0xF0) == 0xB0;
                let auto_init = (cmd & 0x04) != 0;
                let is_input = (cmd & 0x08) != 0;
                let signed = (args[0] & 0x10) != 0;
                let stereo = (args[0] & 0x20) != 0;
                let count = u32::from(u16::from_le_bytes([args[1], args[2]])) + 1;
                if !is_input {
                    let mode = match (is_16, stereo) {
                        (false, false) => SbDmaMode::Pcm8Mono,
                        (false, true) => SbDmaMode::Pcm8Stereo,
                        (true, false) => SbDmaMode::Pcm16Mono,
                        (true, true) => SbDmaMode::Pcm16Stereo,
                    };
                    self.start_dma(mode, count, auto_init, signed, is_16);
                }
            }
            0xD0 | 0xD5 => self.dma_paused = true,
            0xD1 => self.speaker_on = true,
            0xD3 => self.speaker_on = false,
            0xD4 | 0xD6 => self.dma_paused = false,
            0xD8 => self
                .read_buf
                .push_back(if self.speaker_on { 0xFF } else { 0x00 }),
            0xD9 | 0xDA => self.dma_auto_init = false,
            0xE0 => self.read_buf.push_back(!args[0]), // DSP Identification
            0xE1 => {
                // Sound Blaster 16 DSP v4.05
                self.read_buf.push_back(0x04);
                self.read_buf.push_back(0x05);
            }
            0xE2 => {
                const E2_TABLE: [[u8; 8]; 4] = [
                    [0x01, 0xFE, 0x02, 0xFC, 0x04, 0xF8, 0x08, 0xF0],
                    [0xFF, 0x01, 0xFE, 0x02, 0xFC, 0x04, 0xF8, 0x08],
                    [0xFF, 0x01, 0xFE, 0x04, 0xFC, 0x02, 0xF8, 0x08],
                    [0x01, 0xFE, 0x04, 0xFC, 0x02, 0xF8, 0x08, 0xF0],
                ];
                let row = usize::from(self.e2_count & 3);
                for (bit, &delta) in E2_TABLE[row].iter().enumerate() {
                    if (args[0] & (1 << bit)) != 0 {
                        self.e2_value = self.e2_value.wrapping_add(delta);
                    }
                }
                self.e2_value = self.e2_value.wrapping_add(0x96);
                self.e2_count = self.e2_count.wrapping_add(1);
                self.e2_dma_pending = Some(self.e2_value);
            }
            0xE4 => self.test_reg = args[0],
            0xE8 => self.read_buf.push_back(self.test_reg),
            0xF2 => self.irq8_pending = true,
            0xF3 => self.irq16_pending = true,
            _ => {}
        }
    }

    fn start_dma(
        &mut self,
        mode: SbDmaMode,
        count: u32,
        auto_init: bool,
        signed: bool,
        is_16bit: bool,
    ) {
        self.dma_mode = mode;
        self.dma_remaining = count;
        self.dma_reload = count;
        self.dma_auto_init = auto_init;
        self.dma_signed = signed;
        self.is_16bit_dma = is_16bit;
        self.dma_active = true;
        self.dma_paused = false;
        self.silence_remaining = 0;
    }

    /// Steps 1 native `44,100 Hz` sample tick, pulling PCM bytes via static closure `pull_dma`
    /// (`pull_dma(is_16bit)` -> `Option<u16>`, zero `dyn`!).
    #[inline]
    pub fn step_sample<F>(&mut self, mut pull_dma: F) -> (f32, f32)
    where
        F: FnMut(bool) -> Option<u16>,
    {
        if self.silence_remaining > 0 {
            self.phase_accum += u64::from(self.sample_rate_hz);
            while self.phase_accum >= u64::from(DOS_AUDIO_NATIVE_RATE_HZ) {
                self.phase_accum -= u64::from(DOS_AUDIO_NATIVE_RATE_HZ);
                self.silence_remaining = self.silence_remaining.saturating_sub(1);
                if self.silence_remaining == 0 {
                    self.irq8_pending = true;
                    break;
                }
            }
        } else if self.dma_active && !self.dma_paused {
            let eff_rate = if self.rate_from_time_constant
                && matches!(
                    self.dma_mode,
                    SbDmaMode::Pcm8Stereo | SbDmaMode::Pcm16Stereo
                ) {
                (self.sample_rate_hz / 2).max(1)
            } else {
                self.sample_rate_hz
            };
            self.phase_accum += u64::from(eff_rate);
            while self.phase_accum >= u64::from(DOS_AUDIO_NATIVE_RATE_HZ) {
                self.phase_accum -= u64::from(DOS_AUDIO_NATIVE_RATE_HZ);
                self.consume_dma_frame(&mut pull_dma);
                if !self.dma_active {
                    break;
                }
            }
        }
        if !self.speaker_on {
            return (0.0, 0.0);
        }
        let (vl, vr) = self.voice_gains();
        (self.last_l * vl * 0.55, self.last_r * vr * 0.55)
    }

    fn consume_dma_frame<F>(&mut self, pull_dma: &mut F)
    where
        F: FnMut(bool) -> Option<u16>,
    {
        let units_consumed = match self.dma_mode {
            SbDmaMode::Idle => return,
            SbDmaMode::Pcm8Mono => {
                let Some(b) = pull_dma(false) else {
                    return;
                };
                let s = decode_pcm8(b as u8, self.dma_signed);
                self.last_l = s;
                self.last_r = s;
                1u32
            }
            SbDmaMode::Pcm8Stereo => {
                let Some(l) = pull_dma(false) else {
                    return;
                };
                let r = pull_dma(false).unwrap_or(l);
                self.last_l = decode_pcm8(l as u8, self.dma_signed);
                self.last_r = decode_pcm8(r as u8, self.dma_signed);
                2u32
            }
            SbDmaMode::Pcm16Mono => {
                let Some(w) = pull_dma(true) else {
                    return;
                };
                let s = decode_pcm16(w, self.dma_signed);
                self.last_l = s;
                self.last_r = s;
                1u32
            }
            SbDmaMode::Pcm16Stereo => {
                let Some(l) = pull_dma(true) else {
                    return;
                };
                let r = pull_dma(true).unwrap_or(l);
                self.last_l = decode_pcm16(l, self.dma_signed);
                self.last_r = decode_pcm16(r, self.dma_signed);
                2u32
            }
            SbDmaMode::Adpcm4 | SbDmaMode::Adpcm3 | SbDmaMode::Adpcm2 => {
                let mut consumed = 0u32;
                if !self.adpcm_has_ref {
                    let Some(ref_b) = pull_dma(false) else {
                        return;
                    };
                    self.adpcm_ref = ref_b as u8;
                    self.adpcm_has_ref = true;
                    let s = decode_pcm8(self.adpcm_ref, false);
                    self.last_l = s;
                    self.last_r = s;
                    consumed = 1;
                } else {
                    if self.adpcm_sub_left == 0 {
                        let Some(b) = pull_dma(false) else {
                            return;
                        };
                        self.adpcm_byte = b as u8;
                        self.adpcm_sub_left = match self.dma_mode {
                            SbDmaMode::Adpcm4 => 2,
                            SbDmaMode::Adpcm3 => 3,
                            _ => 4,
                        };
                        consumed = 1;
                    }
                    let sample = self.step_adpcm_nibble();
                    let s = decode_pcm8(sample, false);
                    self.last_l = s;
                    self.last_r = s;
                }
                consumed
            }
        };

        if units_consumed == 0 {
            return;
        }
        if self.dma_remaining <= units_consumed {
            if self.is_16bit_dma {
                self.irq16_pending = true;
            } else {
                self.irq8_pending = true;
            }
            if self.dma_auto_init {
                self.dma_remaining = self.dma_reload;
            } else {
                self.dma_remaining = 0;
                self.dma_active = false;
                self.dma_mode = SbDmaMode::Idle;
            }
        } else {
            self.dma_remaining -= units_consumed;
        }
    }

    fn step_adpcm_nibble(&mut self) -> u8 {
        self.adpcm_sub_left = self.adpcm_sub_left.saturating_sub(1);
        match self.dma_mode {
            SbDmaMode::Adpcm4 => {
                let nib = (self.adpcm_byte >> (self.adpcm_sub_left * 4)) & 0x0F;
                let mag = i16::from(nib & 0x07);
                let delta = mag << self.adpcm_step;
                let next = if (nib & 0x08) != 0 {
                    i16::from(self.adpcm_ref) - delta
                } else {
                    i16::from(self.adpcm_ref) + delta
                };
                self.adpcm_ref = next.clamp(0, 255) as u8;
                if mag >= 5 && self.adpcm_step < 3 {
                    self.adpcm_step += 1;
                } else if mag == 0 && self.adpcm_step > 0 {
                    self.adpcm_step -= 1;
                }
                self.adpcm_ref
            }
            SbDmaMode::Adpcm3 => {
                let shift = match self.adpcm_sub_left {
                    2 => 5,
                    1 => 2,
                    _ => 0,
                };
                let mask = if self.adpcm_sub_left == 0 { 0x03 } else { 0x07 };
                let bits = (self.adpcm_byte >> shift) & mask;
                let sign = (bits & 0x04) != 0;
                let mag = i16::from(bits & 0x03);
                let delta = mag << self.adpcm_step;
                let next = if sign {
                    i16::from(self.adpcm_ref) - delta
                } else {
                    i16::from(self.adpcm_ref) + delta
                };
                self.adpcm_ref = next.clamp(0, 255) as u8;
                if mag >= 3 && self.adpcm_step < 4 {
                    self.adpcm_step += 1;
                } else if mag == 0 && self.adpcm_step > 0 {
                    self.adpcm_step -= 1;
                }
                self.adpcm_ref
            }
            _ => {
                let bits = (self.adpcm_byte >> (self.adpcm_sub_left * 2)) & 0x03;
                let sign = (bits & 0x02) != 0;
                let mag = i16::from(bits & 0x01);
                let delta = mag << (self.adpcm_step + 1);
                let next = if sign {
                    i16::from(self.adpcm_ref) - delta
                } else {
                    i16::from(self.adpcm_ref) + delta
                };
                self.adpcm_ref = next.clamp(0, 255) as u8;
                if mag != 0 && self.adpcm_step < 5 {
                    self.adpcm_step += 1;
                } else if self.adpcm_step > 0 {
                    self.adpcm_step -= 1;
                }
                self.adpcm_ref
            }
        }
    }
}

#[inline]
fn decode_pcm8(val: u8, signed: bool) -> f32 {
    if signed {
        f32::from(val as i8) / 128.0
    } else {
        (f32::from(val) - 128.0) / 128.0
    }
}

#[inline]
fn decode_pcm16(val: u16, signed: bool) -> f32 {
    if signed {
        f32::from(val as i16) / 32_768.0
    } else {
        (f32::from(val) - 32_768.0) / 32_768.0
    }
}

/// Optional clean-room MPU-401 UART-mode MIDI stub (`$330` data / `$331` status & cmd).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mpu401Stub {
    pub uart_mode: bool,
    pub rx_queue: VecDeque<u8>,
}

impl Default for Mpu401Stub {
    fn default() -> Self {
        Self::new()
    }
}

impl Mpu401Stub {
    pub fn new() -> Self {
        Self {
            uart_mode: false,
            rx_queue: VecDeque::with_capacity(8),
        }
    }

    pub fn reset(&mut self) {
        self.uart_mode = false;
        self.rx_queue.clear();
    }

    pub fn read_data(&mut self) -> u8 {
        self.rx_queue.pop_front().unwrap_or(0xFE)
    }

    pub fn read_status(&self) -> u8 {
        // Bit 6 = 0 (DRR ready for write), Bit 7 = 0 when data available in rx_queue
        if self.rx_queue.is_empty() {
            0x80
        } else {
            0x00
        }
    }

    pub fn write_cmd(&mut self, cmd: u8) {
        match cmd {
            0xFF => {
                self.uart_mode = false;
                self.rx_queue.clear();
                self.rx_queue.push_back(0xFE); // ACK
            }
            0x3F => {
                self.uart_mode = true;
                self.rx_queue.push_back(0xFE); // ACK
            }
            _ => {
                if !self.uart_mode {
                    self.rx_queue.push_back(0xFE);
                }
            }
        }
    }
}

/// Serializable deterministic SaveState snapshot of [`DosAudio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DosAudioState {
    pub opl: Opl4SaveState,
    pub sb16: Sb16Dsp,
    pub mpu401: Mpu401Stub,
    pub resampler: DrcResamplerSnapshot,
    pub speaker_gate: bool,
    pub speaker_data: bool,
    pub speaker_freq_hz: u32,
    pub speaker_phase: u64,
    pub speaker_high: bool,
    pub cycle_rem: u64,
    #[serde(default)]
    pub opl_cycle_rem: u64,
    #[serde(default)]
    pub opl_prev_stereo: (i16, i16),
    #[serde(default)]
    pub opl_cur_stereo: (i16, i16),
    #[serde(default)]
    pub opl_fm1_latch: u8,
    #[serde(default)]
    pub opl_timers_active: u8,
    pub hp_prev_in_l: f32,
    pub hp_prev_in_r: f32,
    pub hp_prev_out_l: f32,
    pub hp_prev_out_r: f32,
    pub sample_buf: Vec<f32>,
}

/// Zero-allocation finite-clamping AudioSink counting output frames.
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

/// Unified IBM PC / MS-DOS audio engine: AdLib/SB16 OPL2/OPL3 (`wasmulator-sound-opl4`) +
/// SB16 DMA DSP + PIT PC Speaker + MPU-401 + CD-DA -> 48 kHz Sinc `DrcResampler`.
pub struct DosAudio {
    pub opl: Opl4,
    pub sb16: Sb16Dsp,
    pub mpu401: Mpu401Stub,
    pub speaker_gate: bool,
    pub speaker_data: bool,
    pub speaker_freq_hz: u32,
    speaker_phase: u64,
    speaker_high: bool,
    cycle_rem: u64,
    opl_cycle_rem: u64,
    opl_prev_stereo: (i16, i16),
    opl_cur_stereo: (i16, i16),
    opl_fm1_latch: u8,
    opl_timers_active: u8,
    hp_prev_in_l: f32,
    hp_prev_in_r: f32,
    hp_prev_out_l: f32,
    hp_prev_out_r: f32,
    resampler: DrcResampler,
    sample_buf: Vec<f32>,
}

impl Default for DosAudio {
    fn default() -> Self {
        Self::new()
    }
}

impl DosAudio {
    pub fn new() -> Self {
        Self {
            // Authentic IBM PC 49,716 Hz (14.31818 MHz / 288) OPL2/OPL3 FM + minimal 4 KiB unused SRAM.
            opl: Opl4::new_pc_opl3(),
            sb16: Sb16Dsp::new(),
            mpu401: Mpu401Stub::new(),
            speaker_gate: false,
            speaker_data: false,
            speaker_freq_hz: 1_000,
            speaker_phase: 0,
            speaker_high: false,
            cycle_rem: 0,
            opl_cycle_rem: 0,
            opl_prev_stereo: (0, 0),
            opl_cur_stereo: (0, 0),
            opl_fm1_latch: 0,
            opl_timers_active: 0,
            hp_prev_in_l: 0.0,
            hp_prev_in_r: 0.0,
            hp_prev_out_l: 0.0,
            hp_prev_out_r: 0.0,
            resampler: DrcResampler::new(DrcConfig::new(
                f64::from(DOS_AUDIO_NATIVE_RATE_HZ),
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
            sample_buf: Vec::with_capacity(SAMPLE_BUF_CAPACITY),
        }
    }

    pub fn reset(&mut self) {
        self.opl.reset();
        self.opl.set_sample_rate_hz(PC_OPL3_SAMPLE_RATE_HZ);
        self.sb16.reset();
        self.mpu401.reset();
        self.speaker_gate = false;
        self.speaker_data = false;
        self.speaker_freq_hz = 1_000;
        self.speaker_phase = 0;
        self.speaker_high = false;
        self.cycle_rem = 0;
        self.opl_cycle_rem = 0;
        self.opl_prev_stereo = (0, 0);
        self.opl_cur_stereo = (0, 0);
        self.opl_fm1_latch = 0;
        self.opl_timers_active = 0;
        self.hp_prev_in_l = 0.0;
        self.hp_prev_in_r = 0.0;
        self.hp_prev_out_l = 0.0;
        self.hp_prev_out_r = 0.0;
        self.resampler.reset();
        self.sample_buf.clear();
    }

    /// Returns `true` when OPL Timer 1 or Timer 2 is currently running and has not yet overflowed.
    #[inline]
    pub fn opl_timer_running(&self) -> bool {
        self.opl_timers_active != 0 && (self.opl.read_status() & 0x60) == 0
    }

    /// Returns `true` if the currently latched FM1 register is Timer Control (`0x04`).
    #[inline]
    pub const fn is_fm1_timer_ctrl_latched(&self) -> bool {
        self.opl_fm1_latch == 0x04
    }

    /// Applies an OPL FM1 reg `0x04` timer control write directly (used for deferred slice-end start).
    pub fn apply_opl_timer_ctrl(&mut self, val: u8) {
        if (val & 0x80) == 0 {
            self.opl_timers_active = val & 0x03;
        }
        self.opl.write_fm_register(0, 0x04, val);
    }

    /// Reads AdLib (`$388..=$38B`), SB16 (`$220..=$22F`), or MPU-401 (`$330/$331`).
    pub fn read_port(&mut self, port: u16) -> u8 {
        match port {
            0x220 | 0x228 | 0x388 => self.opl.read_status(),
            0x221..=0x223 | 0x229 | 0x389..=0x38B => 0x00,
            0x224 => self.sb16.mixer_idx,
            0x225 => self.sb16.read_mixer(),
            0x22A => self.sb16.read_data(),
            0x22C => self.sb16.read_write_status(),
            0x22E => self.sb16.read_data_avail_ack8(),
            0x22F => self.sb16.read_ack16(),
            0x330 => self.mpu401.read_data(),
            0x331 => self.mpu401.read_status(),
            _ => 0xFF,
        }
    }

    /// Writes AdLib (`$388..=$38B`), SB16 (`$220..=$22F`), or MPU-401 (`$330/$331`).
    pub fn write_port(&mut self, port: u16, val: u8) {
        match port {
            0x220 | 0x228 | 0x388 => {
                self.opl_fm1_latch = val;
                self.opl.write_fm1_address(val);
            }
            0x221 | 0x229 | 0x389 => {
                if self.opl_fm1_latch == 0x04 && (val & 0x80) == 0 {
                    self.opl_timers_active = val & 0x03;
                }
                self.opl.write_fm1_data(val);
            }
            0x222 | 0x38A => self.opl.write_fm2_address(val),
            0x223 | 0x38B => self.opl.write_fm2_data(val),
            0x224 => self.sb16.mixer_idx = val,
            0x225 => self.sb16.write_mixer(val),
            0x226 => self.sb16.write_reset(val),
            0x22C => self.sb16.write_cmd_or_data(val),
            0x330 => {} // UART MIDI data out (stub)
            0x331 => self.mpu401.write_cmd(val),
            _ => {}
        }
    }

    #[inline]
    fn step_opl_by_cpu_cycles(&mut self, cycles: u64, cpu_hz_u64: u64) {
        let total = self.opl_cycle_rem + cycles * u64::from(PC_OPL3_SAMPLE_RATE_HZ);
        let opl_samples = total / cpu_hz_u64;
        self.opl_cycle_rem = total % cpu_hz_u64;
        for _ in 0..opl_samples {
            self.opl_prev_stereo = self.opl_cur_stereo;
            self.opl_cur_stereo = self.opl.clock_sample_at_pc_rate();
        }
    }

    /// Steps OPL2/OPL3 FM (at authentic IBM PC `49,716 Hz`, resampled cleanly into the `44,100 Hz` mix),
    /// SB16 DMA DSP, PIT PC Speaker, and CD-DA by `cpu_cycles` at `cpu_clock_hz`.
    pub fn step_cpu_cycles<FDma, FCdda>(
        &mut self,
        cpu_cycles: u32,
        cpu_clock_hz: u32,
        mut pull_sb_dma: FDma,
        mut pull_cdda: FCdda,
    ) where
        FDma: FnMut(bool) -> Option<u16>,
        FCdda: FnMut() -> (f32, f32),
    {
        if cpu_cycles == 0 || cpu_clock_hz == 0 {
            return;
        }
        let cpu_hz_u64 = u64::from(cpu_clock_hz);
        let rate_u64 = u64::from(DOS_AUDIO_NATIVE_RATE_HZ);
        let inv_cpu_hz = 1.0f32 / (cpu_hz_u64 as f32);

        let (master_l, master_r) = self.sb16.master_gains();
        let (fm_l_gain, fm_r_gain) = self.sb16.fm_gains();
        let (cd_l_gain, cd_r_gain) = self.sb16.cd_gains();
        let spk_freq = u64::from(self.speaker_freq_hz.clamp(20, 20_000));

        let mut rem_cpu = u64::from(cpu_cycles);
        while rem_cpu > 0 {
            let need_for_mix = cpu_hz_u64.saturating_sub(self.cycle_rem).div_ceil(rate_u64);
            if rem_cpu < need_for_mix {
                self.step_opl_by_cpu_cycles(rem_cpu, cpu_hz_u64);
                self.cycle_rem += rem_cpu * rate_u64;
                break;
            }
            self.step_opl_by_cpu_cycles(need_for_mix, cpu_hz_u64);
            self.cycle_rem = self.cycle_rem + need_for_mix * rate_u64 - cpu_hz_u64;
            rem_cpu -= need_for_mix;

            // 1. OPL2/OPL3 FM clocked at authentic IBM PC 49,716 Hz, linearly resampled into 44.1 kHz
            let frac = (self.opl_cycle_rem as f32) * inv_cpu_hz;
            let fm_interp_l = f32::from(self.opl_prev_stereo.0)
                + (f32::from(self.opl_cur_stereo.0) - f32::from(self.opl_prev_stereo.0)) * frac;
            let fm_interp_r = f32::from(self.opl_prev_stereo.1)
                + (f32::from(self.opl_cur_stereo.1) - f32::from(self.opl_prev_stereo.1)) * frac;
            let fm_l = (fm_interp_l / 32_768.0) * fm_l_gain * 0.55;
            let fm_r = (fm_interp_r / 32_768.0) * fm_r_gain * 0.55;

            // 2. Sound Blaster 16 DMA DSP
            let (sb_l, sb_r) = self.sb16.step_sample(&mut pull_sb_dma);

            // 3. Red Book CD-DA Stereo
            let (cd_raw_l, cd_raw_r) = pull_cdda();
            let cd_l = cd_raw_l * cd_l_gain * 0.50;
            let cd_r = cd_raw_r * cd_r_gain * 0.50;

            // 4. PIT Channel 2 PC Speaker (or direct bit-1 PWM)
            let spk = if self.speaker_gate && self.speaker_data {
                self.speaker_phase += spk_freq * 2;
                if self.speaker_phase >= rate_u64 {
                    self.speaker_phase %= rate_u64;
                    self.speaker_high = !self.speaker_high;
                }
                if self.speaker_high {
                    0.16
                } else {
                    -0.16
                }
            } else if self.speaker_data {
                0.10
            } else {
                self.speaker_phase = 0;
                self.speaker_high = false;
                0.0
            };

            let raw_l = (fm_l + sb_l + cd_l) * master_l + spk;
            let raw_r = (fm_r + sb_r + cd_r) * master_r + spk;

            // DC-blocking high-pass filter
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
    }

    /// Resamples buffered native audio via 16-tap+ SIMD windowed-Sinc 48 kHz `DrcResampler`.
    pub fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let out_rate = f64::from(sink.sample_rate_hz().max(8_000));
        self.resampler
            .set_rates(f64::from(DOS_AUDIO_NATIVE_RATE_HZ), out_rate);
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

    pub fn save_state(&self) -> DosAudioState {
        DosAudioState {
            opl: self.opl.save_state(),
            sb16: self.sb16.clone(),
            mpu401: self.mpu401.clone(),
            resampler: self.resampler.snapshot(),
            speaker_gate: self.speaker_gate,
            speaker_data: self.speaker_data,
            speaker_freq_hz: self.speaker_freq_hz,
            speaker_phase: self.speaker_phase,
            speaker_high: self.speaker_high,
            cycle_rem: self.cycle_rem,
            opl_cycle_rem: self.opl_cycle_rem,
            opl_prev_stereo: self.opl_prev_stereo,
            opl_cur_stereo: self.opl_cur_stereo,
            opl_fm1_latch: self.opl_fm1_latch,
            opl_timers_active: self.opl_timers_active,
            hp_prev_in_l: self.hp_prev_in_l,
            hp_prev_in_r: self.hp_prev_in_r,
            hp_prev_out_l: self.hp_prev_out_l,
            hp_prev_out_r: self.hp_prev_out_r,
            sample_buf: self.sample_buf.clone(),
        }
    }

    pub fn load_state(&mut self, st: &DosAudioState) {
        self.opl.load_state(&st.opl);
        self.sb16 = st.sb16.clone();
        self.mpu401 = st.mpu401.clone();
        self.resampler.restore(&st.resampler);
        self.speaker_gate = st.speaker_gate;
        self.speaker_data = st.speaker_data;
        self.speaker_freq_hz = st.speaker_freq_hz;
        self.speaker_phase = st.speaker_phase;
        self.speaker_high = st.speaker_high;
        self.cycle_rem = st.cycle_rem;
        self.opl_cycle_rem = st.opl_cycle_rem;
        self.opl_prev_stereo = st.opl_prev_stereo;
        self.opl_cur_stereo = st.opl_cur_stereo;
        self.opl_fm1_latch = st.opl_fm1_latch;
        self.opl_timers_active = st.opl_timers_active;
        self.hp_prev_in_l = st.hp_prev_in_l;
        self.hp_prev_in_r = st.hp_prev_in_r;
        self.hp_prev_out_l = st.hp_prev_out_l;
        self.hp_prev_out_r = st.hp_prev_out_r;
        self.sample_buf.clear();
        let n = st.sample_buf.len().min(self.sample_buf.capacity());
        self.sample_buf.extend_from_slice(&st.sample_buf[..n]);
    }
}
