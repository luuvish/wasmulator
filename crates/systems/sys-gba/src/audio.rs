// SPDX-License-Identifier: MIT
//! Clean-room GBA Audio Engine:
//! - 4 DMG legacy PSG channels: CH1 (pulse + frequency sweep), CH2 (pulse), CH3 (dual-bank
//!   32/64-sample wave), CH4 (15/7-bit LFSR noise), clocked by a 512 Hz frame sequencer
//! - Dual 8-bit Signed Direct Sound FIFOs (`FIFO_A` at `0x0400_00A0`, `FIFO_B` at `0x0400_00A4`),
//!   32-byte circular queues clocked by Timers 0/1 with DMA1/DMA2 refill requests (`len <= 16`)
//! - `SOUNDCNT_L`, `SOUNDCNT_H`, `SOUNDCNT_X`, and `SOUNDBIAS` DAC mixing -> native `32,768 Hz`
//!   stereo `f32` samples fed into `wasmulator-runtime-common::DrcResampler` (16-tap+ SIMD Sinc
//!   48 kHz).
//!
//! Zero `dyn` and zero heap allocations in the hot audio step loop.

use serde::{Deserialize, Serialize};

use crate::profile::GBA_AUDIO_CYCLES_PER_SAMPLE;

/// CPU cycles per 512 Hz DMG frame sequencer tick (`16_777_216 / 512 = 32_768`).
const FRAME_SEQ_CYCLES: u32 = 32_768;

/// Stereo 1-pole high-pass DC-blocker pole coefficient at `32,768 Hz` (`fc ≈ 20.9 Hz`),
/// modeling the GBA's output AC-coupling capacitor to remove Direct Sound mixing DC bias.
const DC_BLOCK_R: f32 = 0.996;
/// Subnormal flush threshold ensuring bit-identical zero decay across x86, ARM, and WASM.
const DC_FLUSH_EPS: f32 = 1.0e-15;

/// Standard DMG 8-step pulse duty waveforms (`12.5%`, `25%`, `50%`, `75%`).
const DUTY_TABLE: [[u8; 8]; 4] = [
    [0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 1, 1, 1],
    [0, 1, 1, 1, 1, 1, 1, 0],
];

/// Fixed-capacity 32-byte Direct Sound FIFO queue (`FIFO_A` or `FIFO_B`, zero heap allocs).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectSoundFifo {
    buf: [i8; 32],
    head: u8,
    len: u8,
    pub latched_sample: i8,
}

impl DirectSoundFifo {
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
        self.latched_sample = 0;
    }

    #[inline]
    pub fn push_byte(&mut self, byte: u8) {
        if self.len >= 32 {
            // Hardware drops oldest or resets on overflow; advance head to keep freshest bytes.
            self.head = (self.head + 1) & 31;
            self.len = 31;
        }
        let tail = (self.head.wrapping_add(self.len)) & 31;
        self.buf[tail as usize] = byte as i8;
        self.len += 1;
    }

    #[inline]
    pub fn push_u16(&mut self, val: u16) {
        self.push_byte((val & 0xFF) as u8);
        self.push_byte((val >> 8) as u8);
    }

    #[inline]
    pub fn push_u32(&mut self, val: u32) {
        let le = val.to_le_bytes();
        for b in le {
            self.push_byte(b);
        }
    }

    /// Pops one signed 8-bit sample on timer overflow and returns `true` when FIFO needs DMA refill (`len <= 16`).
    #[inline]
    pub fn pop_on_timer(&mut self) -> bool {
        if self.len > 0 {
            self.latched_sample = self.buf[self.head as usize];
            self.head = (self.head + 1) & 31;
            self.len -= 1;
        }
        self.len <= 16
    }
}

/// DMG Legacy Pulse channel (CH1 with optional frequency sweep; CH2 without sweep).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PulseChannel {
    pub sweep_reg: u8,
    pub duty_len_reg: u8,
    pub env_reg: u8,
    pub freq: u16,
    pub length_enable: bool,
    pub enabled: bool,
    pub dac_enabled: bool,
    pub length_counter: u8,
    pub volume: u8,
    pub env_timer: u8,
    pub duty_step: u8,
    pub timer: i32,
    // CH1 sweep state
    pub sweep_shadow: u16,
    pub sweep_timer: u8,
    pub sweep_enabled: bool,
    pub sweep_neg_used: bool,
}

impl PulseChannel {
    #[inline]
    fn clock_length(&mut self) {
        if self.length_enable && self.length_counter > 0 {
            self.length_counter -= 1;
            if self.length_counter == 0 {
                self.enabled = false;
            }
        }
    }

    #[inline]
    fn clock_envelope(&mut self) {
        let period = self.env_reg & 7;
        if period == 0 {
            return;
        }
        if self.env_timer > 0 {
            self.env_timer -= 1;
        }
        if self.env_timer == 0 {
            self.env_timer = period;
            let inc = (self.env_reg & 0x08) != 0;
            if inc && self.volume < 15 {
                self.volume += 1;
            } else if !inc && self.volume > 0 {
                self.volume -= 1;
            }
        }
    }

    fn calc_sweep_freq(&mut self) -> u16 {
        let shift = self.sweep_reg & 7;
        let delta = self.sweep_shadow >> shift;
        let negate = (self.sweep_reg & 0x08) != 0;
        if negate {
            self.sweep_neg_used = true;
            self.sweep_shadow.wrapping_sub(delta)
        } else {
            self.sweep_shadow.wrapping_add(delta)
        }
    }

    fn clock_sweep(&mut self) {
        if self.sweep_timer > 0 {
            self.sweep_timer -= 1;
        }
        if self.sweep_timer == 0 {
            let period = (self.sweep_reg >> 4) & 7;
            self.sweep_timer = if period == 0 { 8 } else { period };
            if self.sweep_enabled && period != 0 {
                let next = self.calc_sweep_freq();
                if next > 2047 {
                    self.enabled = false;
                } else if (self.sweep_reg & 7) != 0 {
                    self.sweep_shadow = next;
                    self.freq = next;
                    if self.calc_sweep_freq() > 2047 {
                        self.enabled = false;
                    }
                }
            }
        }
    }

    fn trigger(&mut self, has_sweep: bool) {
        self.enabled = self.dac_enabled;
        if self.length_counter == 0 {
            self.length_counter = 64;
        }
        self.timer = ((2048 - i32::from(self.freq & 0x7FF)) * 16).max(16);
        self.volume = (self.env_reg >> 4) & 0xF;
        self.env_timer = self.env_reg & 7;
        if has_sweep {
            self.sweep_shadow = self.freq & 0x7FF;
            let period = (self.sweep_reg >> 4) & 7;
            let shift = self.sweep_reg & 7;
            self.sweep_timer = if period == 0 { 8 } else { period };
            self.sweep_enabled = period != 0 || shift != 0;
            self.sweep_neg_used = false;
            if shift != 0 && self.calc_sweep_freq() > 2047 {
                self.enabled = false;
            }
        }
    }

    #[inline]
    fn step_cycles(&mut self, cycles: u32) {
        if !self.enabled {
            return;
        }
        self.timer -= cycles as i32;
        if self.timer <= 0 {
            let period = ((2048 - i32::from(self.freq & 0x7FF)) * 16).max(16);
            while self.timer <= 0 {
                self.timer += period;
                self.duty_step = (self.duty_step + 1) & 7;
            }
        }
    }

    #[inline]
    fn sample(&self) -> i32 {
        if !self.enabled || !self.dac_enabled {
            return 0;
        }
        let duty = ((self.duty_len_reg >> 6) & 3) as usize;
        let bit = DUTY_TABLE[duty][self.duty_step as usize];
        let v = i32::from(self.volume);
        if bit != 0 {
            v
        } else {
            -v
        }
    }
}

/// DMG Legacy Dual-Bank 32/64-sample Wave channel (CH3).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaveChannel {
    pub cnt_l: u8,
    pub cnt_h: u16,
    pub freq: u16,
    pub length_enable: bool,
    pub enabled: bool,
    pub length_counter: u16,
    pub sample_pos: u8,
    pub play_bank: u8,
    pub timer: i32,
    /// Two 16-byte wave banks (`bank 0` = `0..16`, `bank 1` = `16..32`).
    pub wave_ram: [u8; 32],
}

impl WaveChannel {
    #[inline]
    const fn dac_enabled(&self) -> bool {
        (self.cnt_l & 0x80) != 0
    }

    #[inline]
    const fn dimension_64(&self) -> bool {
        (self.cnt_l & 0x20) != 0
    }

    /// CPU accesses the *opposite* bank from `cnt_l` bit 6 on real GBA hardware!
    #[inline]
    const fn cpu_bank(&self) -> usize {
        (((self.cnt_l >> 6) & 1) ^ 1) as usize
    }

    #[inline]
    fn clock_length(&mut self) {
        if self.length_enable && self.length_counter > 0 {
            self.length_counter -= 1;
            if self.length_counter == 0 {
                self.enabled = false;
            }
        }
    }

    fn trigger(&mut self) {
        self.enabled = self.dac_enabled();
        if self.length_counter == 0 {
            self.length_counter = 256;
        }
        self.sample_pos = 0;
        self.play_bank = (self.cnt_l >> 6) & 1;
        self.timer = ((2048 - i32::from(self.freq & 0x7FF)) * 8).max(8);
    }

    #[inline]
    fn step_cycles(&mut self, cycles: u32) {
        if !self.enabled {
            return;
        }
        self.timer -= cycles as i32;
        if self.timer <= 0 {
            let period = ((2048 - i32::from(self.freq & 0x7FF)) * 8).max(8);
            while self.timer <= 0 {
                self.timer += period;
                self.sample_pos = (self.sample_pos + 1) & 31;
                if self.sample_pos == 0 && self.dimension_64() {
                    self.play_bank ^= 1;
                }
            }
        }
    }

    #[inline]
    fn sample(&self) -> i32 {
        if !self.enabled || !self.dac_enabled() {
            return 0;
        }
        let bank_off = usize::from(self.play_bank & 1) * 16;
        let byte = self.wave_ram[bank_off + usize::from(self.sample_pos >> 1)];
        let raw4 = if (self.sample_pos & 1) == 0 {
            (byte >> 4) & 0xF
        } else {
            byte & 0xF
        };
        let centered = i32::from(raw4) * 2 - 15; // [-15, +15]
        if (self.cnt_h & 0x8000) != 0 {
            // GBA Force 75% volume
            (centered * 3) >> 2
        } else {
            match (self.cnt_h >> 13) & 3 {
                0 => 0,
                1 => centered,
                2 => centered >> 1,
                _ => centered >> 2,
            }
        }
    }
}

/// DMG Legacy LFSR Noise channel (CH4).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoiseChannel {
    pub len_reg: u8,
    pub env_reg: u8,
    pub freq_reg: u8,
    pub length_enable: bool,
    pub enabled: bool,
    pub dac_enabled: bool,
    pub length_counter: u8,
    pub volume: u8,
    pub env_timer: u8,
    pub lfsr: u16,
    pub timer: i32,
}

impl Default for NoiseChannel {
    fn default() -> Self {
        Self {
            len_reg: 0,
            env_reg: 0,
            freq_reg: 0,
            length_enable: false,
            enabled: false,
            dac_enabled: false,
            length_counter: 0,
            volume: 0,
            env_timer: 0,
            lfsr: 0x7FFF,
            timer: 0,
        }
    }
}

impl NoiseChannel {
    #[inline]
    fn period_cycles(&self) -> i32 {
        let div_code = self.freq_reg & 7;
        let base: i32 = if div_code == 0 {
            8
        } else {
            i32::from(div_code) * 16
        };
        let shift = (self.freq_reg >> 4) & 0xF;
        (base << shift.min(13)) * 4
    }

    #[inline]
    fn clock_length(&mut self) {
        if self.length_enable && self.length_counter > 0 {
            self.length_counter -= 1;
            if self.length_counter == 0 {
                self.enabled = false;
            }
        }
    }

    #[inline]
    fn clock_envelope(&mut self) {
        let period = self.env_reg & 7;
        if period == 0 {
            return;
        }
        if self.env_timer > 0 {
            self.env_timer -= 1;
        }
        if self.env_timer == 0 {
            self.env_timer = period;
            let inc = (self.env_reg & 0x08) != 0;
            if inc && self.volume < 15 {
                self.volume += 1;
            } else if !inc && self.volume > 0 {
                self.volume -= 1;
            }
        }
    }

    fn trigger(&mut self) {
        self.enabled = self.dac_enabled;
        if self.length_counter == 0 {
            self.length_counter = 64;
        }
        self.volume = (self.env_reg >> 4) & 0xF;
        self.env_timer = self.env_reg & 7;
        self.lfsr = if (self.freq_reg & 0x08) != 0 {
            0x007F
        } else {
            0x7FFF
        };
        self.timer = self.period_cycles().max(32);
    }

    #[inline]
    fn step_cycles(&mut self, cycles: u32) {
        if !self.enabled {
            return;
        }
        self.timer -= cycles as i32;
        if self.timer <= 0 {
            let period = self.period_cycles().max(32);
            let width_7 = (self.freq_reg & 0x08) != 0;
            while self.timer <= 0 {
                self.timer += period;
                let xor_bit = (self.lfsr & 1) ^ ((self.lfsr >> 1) & 1);
                self.lfsr = (self.lfsr >> 1) | (xor_bit << 14);
                if width_7 {
                    self.lfsr = (self.lfsr & !(1 << 6)) | (xor_bit << 6);
                }
            }
        }
    }

    #[inline]
    fn sample(&self) -> i32 {
        if !self.enabled || !self.dac_enabled {
            return 0;
        }
        let v = i32::from(self.volume);
        if (self.lfsr & 1) == 0 {
            v
        } else {
            -v
        }
    }
}

/// Complete GBA Audio Engine (4 PSG channels + Direct Sound FIFO A/B + `SOUNDCNT_*`/`SOUNDBIAS`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GbaAudio {
    pub ch1: PulseChannel,
    pub ch2: PulseChannel,
    pub ch3: WaveChannel,
    pub ch4: NoiseChannel,
    pub fifo_a: DirectSoundFifo,
    pub fifo_b: DirectSoundFifo,
    pub soundcnt_l: u16,
    pub soundcnt_h: u16,
    pub master_enable: bool,
    pub soundbias: u16,
    pub frame_seq_accum: u32,
    pub frame_seq_step: u8,
    pub sample_accum: u32,
    /// Stereo 1-pole HPF DC-blocker previous raw input `[L, R]` (serialized for SaveState/Rewind).
    pub prev_in: [f32; 2],
    /// Stereo 1-pole HPF DC-blocker previous filtered output `[L, R]` (serialized for SaveState/Rewind).
    pub prev_out: [f32; 2],
}

impl Default for GbaAudio {
    fn default() -> Self {
        Self::new()
    }
}

impl GbaAudio {
    /// Constructs a new GBA audio unit in power-on state (`SOUNDBIAS = 0x0200`).
    pub fn new() -> Self {
        Self {
            ch1: PulseChannel::default(),
            ch2: PulseChannel::default(),
            ch3: WaveChannel::default(),
            ch4: NoiseChannel::default(),
            fifo_a: DirectSoundFifo::default(),
            fifo_b: DirectSoundFifo::default(),
            soundcnt_l: 0,
            soundcnt_h: 0,
            master_enable: false,
            soundbias: 0x0200,
            frame_seq_accum: 0,
            frame_seq_step: 0,
            sample_accum: 0,
            prev_in: [0.0; 2],
            prev_out: [0.0; 2],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Resets PSG registers when `SOUNDCNT_X` bit 7 is cleared (preserving `WAVE_RAM` and `SOUNDBIAS`).
    fn reset_psg_registers(&mut self) {
        let wave_ram = self.ch3.wave_ram;
        self.ch1 = PulseChannel::default();
        self.ch2 = PulseChannel::default();
        self.ch3 = WaveChannel::default();
        self.ch3.wave_ram = wave_ram;
        self.ch4 = NoiseChannel::default();
        self.soundcnt_l = 0;
        self.frame_seq_step = 0;
    }

    /// Timer 0 or Timer 1 overflow hook clocking Direct Sound FIFOs.
    /// Returns `(dma_refill_a, dma_refill_b)` when FIFO occupancy `<= 16` bytes.
    #[inline]
    pub fn on_timer_overflow(&mut self, timer_id: u8) -> (bool, bool) {
        if !self.master_enable {
            return (false, false);
        }
        let timer_a = ((self.soundcnt_h >> 10) & 1) as u8;
        let timer_b = ((self.soundcnt_h >> 14) & 1) as u8;
        let req_a = if timer_a == timer_id {
            self.fifo_a.pop_on_timer()
        } else {
            false
        };
        let req_b = if timer_b == timer_id {
            self.fifo_b.pop_on_timer()
        } else {
            false
        };
        (req_a, req_b)
    }

    /// Advances PSG channels, 512 Hz frame sequencer, and emits native `32,768 Hz` stereo `f32`
    /// samples into `out_samples`.
    pub fn step(&mut self, cycles: u32, out_samples: &mut Vec<f32>) {
        if cycles == 0 {
            return;
        }
        if self.master_enable {
            self.ch1.step_cycles(cycles);
            self.ch2.step_cycles(cycles);
            self.ch3.step_cycles(cycles);
            self.ch4.step_cycles(cycles);

            self.frame_seq_accum += cycles;
            while self.frame_seq_accum >= FRAME_SEQ_CYCLES {
                self.frame_seq_accum -= FRAME_SEQ_CYCLES;
                self.tick_frame_sequencer();
            }
        }

        self.sample_accum += cycles;
        while self.sample_accum >= GBA_AUDIO_CYCLES_PER_SAMPLE {
            self.sample_accum -= GBA_AUDIO_CYCLES_PER_SAMPLE;
            let (raw_l, raw_r) = self.mix_stereo_sample();
            let (l, r) = self.apply_dc_block(raw_l, raw_r);
            out_samples.push(l);
            out_samples.push(r);
        }
    }

    /// Applies deterministic stereo 1-pole HPF DC blocker (`y[n] = x[n] - x[n-1] + R * y[n-1]`)
    /// modeling the GBA's output AC-coupling capacitor.
    #[inline]
    fn apply_dc_block(&mut self, raw_l: f32, raw_r: f32) -> (f32, f32) {
        let mut out_l = raw_l - self.prev_in[0] + DC_BLOCK_R * self.prev_out[0];
        let mut out_r = raw_r - self.prev_in[1] + DC_BLOCK_R * self.prev_out[1];
        if out_l.abs() < DC_FLUSH_EPS {
            out_l = 0.0;
        }
        if out_r.abs() < DC_FLUSH_EPS {
            out_r = 0.0;
        }
        self.prev_in[0] = raw_l;
        self.prev_in[1] = raw_r;
        self.prev_out[0] = out_l;
        self.prev_out[1] = out_r;
        (out_l.clamp(-1.0, 1.0), out_r.clamp(-1.0, 1.0))
    }

    fn tick_frame_sequencer(&mut self) {
        match self.frame_seq_step {
            0 | 4 => {
                self.ch1.clock_length();
                self.ch2.clock_length();
                self.ch3.clock_length();
                self.ch4.clock_length();
            }
            2 | 6 => {
                self.ch1.clock_length();
                self.ch2.clock_length();
                self.ch3.clock_length();
                self.ch4.clock_length();
                self.ch1.clock_sweep();
            }
            7 => {
                self.ch1.clock_envelope();
                self.ch2.clock_envelope();
                self.ch4.clock_envelope();
            }
            _ => {}
        }
        self.frame_seq_step = (self.frame_seq_step + 1) & 7;
    }

    #[inline]
    fn mix_stereo_sample(&self) -> (f32, f32) {
        if !self.master_enable {
            return (0.0, 0.0);
        }

        // 1. Mix 4 DMG PSG channels (`SOUNDCNT_L` per-channel enables & 0..7 master volumes)
        let s1 = self.ch1.sample();
        let s2 = self.ch2.sample();
        let s3 = self.ch3.sample();
        let s4 = self.ch4.sample();

        let mut psg_r = 0i32;
        let mut psg_l = 0i32;
        if (self.soundcnt_l & (1 << 8)) != 0 {
            psg_r += s1;
        }
        if (self.soundcnt_l & (1 << 9)) != 0 {
            psg_r += s2;
        }
        if (self.soundcnt_l & (1 << 10)) != 0 {
            psg_r += s3;
        }
        if (self.soundcnt_l & (1 << 11)) != 0 {
            psg_r += s4;
        }
        if (self.soundcnt_l & (1 << 12)) != 0 {
            psg_l += s1;
        }
        if (self.soundcnt_l & (1 << 13)) != 0 {
            psg_l += s2;
        }
        if (self.soundcnt_l & (1 << 14)) != 0 {
            psg_l += s3;
        }
        if (self.soundcnt_l & (1 << 15)) != 0 {
            psg_l += s4;
        }

        let vol_r = i32::from((self.soundcnt_l & 7) + 1);
        let vol_l = i32::from(((self.soundcnt_l >> 4) & 7) + 1);
        // Scale PSG to 10-bit DAC range using `SOUNDCNT_H` bits 0..1 (25%, 50%, 100%)
        let psg_shift = match self.soundcnt_h & 3 {
            0 => 2, // 25%
            1 => 1, // 50%
            _ => 0, // 100%
        };
        let mut mix_r = (psg_r * vol_r) >> (3 + psg_shift);
        let mut mix_l = (psg_l * vol_l) >> (3 + psg_shift);

        // 2. Mix Direct Sound A & B (`SOUNDCNT_H` bits 2,3 = 50%/100%; bits 8..9, 12..13 = R/L enable)
        let dma_a = i32::from(self.fifo_a.latched_sample)
            << if (self.soundcnt_h & (1 << 2)) != 0 {
                2 // 100% (`[-512, +508]`)
            } else {
                1 // 50% (`[-256, +254]`)
            };
        if (self.soundcnt_h & (1 << 8)) != 0 {
            mix_r += dma_a;
        }
        if (self.soundcnt_h & (1 << 9)) != 0 {
            mix_l += dma_a;
        }

        let dma_b = i32::from(self.fifo_b.latched_sample)
            << if (self.soundcnt_h & (1 << 3)) != 0 {
                2
            } else {
                1
            };
        if (self.soundcnt_h & (1 << 12)) != 0 {
            mix_r += dma_b;
        }
        if (self.soundcnt_h & (1 << 13)) != 0 {
            mix_l += dma_b;
        }

        // 3. Apply 10-bit `SOUNDBIAS` DAC clamping (`0..=1023`) and normalize around bias to [-1.0, 1.0].
        let bias = i32::from(self.soundbias & 0x03FE);
        let dac_l = (mix_l + bias).clamp(0, 1023) - bias;
        let dac_r = (mix_r + bias).clamp(0, 1023) - bias;
        const INV_512: f32 = 1.0 / 512.0;
        (
            (dac_l as f32 * INV_512).clamp(-1.0, 1.0),
            (dac_r as f32 * INV_512).clamp(-1.0, 1.0),
        )
    }

    // ---- I/O Register Access (`0x0400_0060..=0x0400_00A7`) ----

    pub fn read_io8(&self, offset: u32) -> u8 {
        match offset & 0x3FF {
            0x60 => self.ch1.sweep_reg & 0x7F,
            0x62 => self.ch1.duty_len_reg & 0xC0,
            0x63 => self.ch1.env_reg,
            0x65 => u8::from(self.ch1.length_enable) << 6,
            0x68 => self.ch2.duty_len_reg & 0xC0,
            0x69 => self.ch2.env_reg,
            0x6D => u8::from(self.ch2.length_enable) << 6,
            0x70 => self.ch3.cnt_l & 0xE0,
            0x73 => ((self.ch3.cnt_h >> 8) as u8) & 0xE0,
            0x75 => u8::from(self.ch3.length_enable) << 6,
            0x79 => self.ch4.env_reg,
            0x7C => self.ch4.freq_reg,
            0x7D => u8::from(self.ch4.length_enable) << 6,
            0x80 => (self.soundcnt_l & 0xFF) as u8,
            0x81 => (self.soundcnt_l >> 8) as u8,
            0x82 => (self.soundcnt_h & 0x0F) as u8,
            0x83 => ((self.soundcnt_h >> 8) as u8) & 0x77,
            0x84 => {
                if !self.master_enable {
                    0
                } else {
                    0x80 | u8::from(self.ch1.enabled)
                        | (u8::from(self.ch2.enabled) << 1)
                        | (u8::from(self.ch3.enabled) << 2)
                        | (u8::from(self.ch4.enabled) << 3)
                }
            }
            0x88 => (self.soundbias & 0xFF) as u8,
            0x89 => (self.soundbias >> 8) as u8,
            0x90..=0x9F => {
                let bank = self.ch3.cpu_bank();
                self.ch3.wave_ram[bank * 16 + ((offset & 0x0F) as usize)]
            }
            _ => 0,
        }
    }

    pub fn write_io8(&mut self, offset: u32, val: u8) {
        let off = offset & 0x3FF;
        // WAVE_RAM, SOUNDCNT_H, SOUNDCNT_X, SOUNDBIAS, and FIFOs remain writable even when master off
        match off {
            0x82 => {
                self.soundcnt_h = (self.soundcnt_h & 0xFF00) | u16::from(val & 0x0F);
                return;
            }
            0x83 => {
                if (val & 0x08) != 0 {
                    self.fifo_a.clear();
                }
                if (val & 0x80) != 0 {
                    self.fifo_b.clear();
                }
                self.soundcnt_h = (self.soundcnt_h & 0x00FF) | (u16::from(val & 0x77) << 8);
                return;
            }
            0x84 => {
                let en = (val & 0x80) != 0;
                if self.master_enable && !en {
                    self.reset_psg_registers();
                }
                self.master_enable = en;
                return;
            }
            0x88 => {
                self.soundbias = (self.soundbias & 0xFF00) | u16::from(val & 0xFE);
                return;
            }
            0x89 => {
                self.soundbias = (self.soundbias & 0x00FF) | (u16::from(val & 0xC3) << 8);
                return;
            }
            0x90..=0x9F => {
                let bank = self.ch3.cpu_bank();
                self.ch3.wave_ram[bank * 16 + ((off & 0x0F) as usize)] = val;
                return;
            }
            0xA0..=0xA3 => {
                self.fifo_a.push_byte(val);
                return;
            }
            0xA4..=0xA7 => {
                self.fifo_b.push_byte(val);
                return;
            }
            _ => {}
        }

        if !self.master_enable {
            return;
        }

        match off {
            // CH1
            0x60 => {
                let old_neg = (self.ch1.sweep_reg & 0x08) != 0;
                let new_neg = (val & 0x08) != 0;
                if old_neg && !new_neg && self.ch1.sweep_neg_used {
                    self.ch1.enabled = false;
                }
                self.ch1.sweep_reg = val & 0x7F;
            }
            0x62 => {
                self.ch1.duty_len_reg = val;
                self.ch1.length_counter = 64 - (val & 0x3F);
            }
            0x63 => {
                self.ch1.env_reg = val;
                self.ch1.dac_enabled = (val & 0xF8) != 0;
                if !self.ch1.dac_enabled {
                    self.ch1.enabled = false;
                }
            }
            0x64 => self.ch1.freq = (self.ch1.freq & 0x0700) | u16::from(val),
            0x65 => {
                self.ch1.freq = (self.ch1.freq & 0x00FF) | (u16::from(val & 7) << 8);
                self.ch1.length_enable = (val & 0x40) != 0;
                if (val & 0x80) != 0 {
                    self.ch1.trigger(true);
                }
            }
            // CH2
            0x68 => {
                self.ch2.duty_len_reg = val;
                self.ch2.length_counter = 64 - (val & 0x3F);
            }
            0x69 => {
                self.ch2.env_reg = val;
                self.ch2.dac_enabled = (val & 0xF8) != 0;
                if !self.ch2.dac_enabled {
                    self.ch2.enabled = false;
                }
            }
            0x6C => self.ch2.freq = (self.ch2.freq & 0x0700) | u16::from(val),
            0x6D => {
                self.ch2.freq = (self.ch2.freq & 0x00FF) | (u16::from(val & 7) << 8);
                self.ch2.length_enable = (val & 0x40) != 0;
                if (val & 0x80) != 0 {
                    self.ch2.trigger(false);
                }
            }
            // CH3
            0x70 => {
                self.ch3.cnt_l = val & 0xE0;
                if !self.ch3.dac_enabled() {
                    self.ch3.enabled = false;
                }
            }
            0x72 => {
                self.ch3.cnt_h = (self.ch3.cnt_h & 0xFF00) | u16::from(val);
                self.ch3.length_counter = 256 - u16::from(val);
            }
            0x73 => {
                self.ch3.cnt_h = (self.ch3.cnt_h & 0x00FF) | (u16::from(val & 0xE0) << 8);
            }
            0x74 => self.ch3.freq = (self.ch3.freq & 0x0700) | u16::from(val),
            0x75 => {
                self.ch3.freq = (self.ch3.freq & 0x00FF) | (u16::from(val & 7) << 8);
                self.ch3.length_enable = (val & 0x40) != 0;
                if (val & 0x80) != 0 {
                    self.ch3.trigger();
                }
            }
            // CH4
            0x78 => {
                self.ch4.len_reg = val & 0x3F;
                self.ch4.length_counter = 64 - (val & 0x3F);
            }
            0x79 => {
                self.ch4.env_reg = val;
                self.ch4.dac_enabled = (val & 0xF8) != 0;
                if !self.ch4.dac_enabled {
                    self.ch4.enabled = false;
                }
            }
            0x7C => self.ch4.freq_reg = val,
            0x7D => {
                self.ch4.length_enable = (val & 0x40) != 0;
                if (val & 0x80) != 0 {
                    self.ch4.trigger();
                }
            }
            // SOUNDCNT_L
            0x80 => self.soundcnt_l = (self.soundcnt_l & 0xFF00) | u16::from(val & 0x77),
            0x81 => self.soundcnt_l = (self.soundcnt_l & 0x00FF) | (u16::from(val) << 8),
            _ => {}
        }
    }

    pub fn read_io16(&self, offset: u32) -> u16 {
        let a = offset & 0x3FE;
        u16::from(self.read_io8(a)) | (u16::from(self.read_io8(a + 1)) << 8)
    }

    pub fn write_io16(&mut self, offset: u32, val: u16) {
        let a = offset & 0x3FE;
        match a {
            0xA0 | 0xA2 => self.fifo_a.push_u16(val),
            0xA4 | 0xA6 => self.fifo_b.push_u16(val),
            _ => {
                self.write_io8(a, (val & 0xFF) as u8);
                self.write_io8(a + 1, (val >> 8) as u8);
            }
        }
    }

    pub fn write_io32(&mut self, offset: u32, val: u32) {
        let a = offset & 0x3FC;
        match a {
            0xA0 => self.fifo_a.push_u32(val),
            0xA4 => self.fifo_b.push_u32(val),
            _ => {
                self.write_io16(a, (val & 0xFFFF) as u16);
                self.write_io16(a + 2, (val >> 16) as u16);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psg_channels_and_direct_sound_fifo_mixing() {
        let mut audio = GbaAudio::new();
        audio.write_io8(0x84, 0x80); // Master enable
        audio.write_io16(0x80, 0xFF77); // All PSG L+R max vol
        audio.write_io16(0x82, 0x4306); // PSG 100%, FIFO_A 100% L+R on Timer 0, FIFO_B on Timer 1

        // Trigger CH1 pulse (50% duty, vol 15, freq 1700)
        audio.write_io8(0x62, 0x80);
        audio.write_io8(0x63, 0xF0);
        audio.write_io8(0x64, 0xA4);
        audio.write_io8(0x65, 0x86);
        assert_eq!(audio.read_io8(0x84) & 0x81, 0x81);

        // Push 20 bytes into FIFO_A and trigger Timer 0 overflows
        for _ in 0..5 {
            audio.write_io32(0xA0, 0x4040_4040);
        }
        assert_eq!(audio.fifo_a.len(), 20);
        assert_eq!(audio.on_timer_overflow(0), (false, false)); // 19 left
        assert_eq!(audio.fifo_a.latched_sample, 0x40);
        for _ in 0..3 {
            let _ = audio.on_timer_overflow(0);
        }
        // Now at 16 bytes -> refill requested!
        assert_eq!(audio.on_timer_overflow(0), (true, false));

        let mut samples = Vec::new();
        audio.step(GBA_AUDIO_CYCLES_PER_SAMPLE * 16, &mut samples);
        assert_eq!(samples.len(), 32);
        assert!(samples.iter().any(|&s| s.abs() > 0.2));
        assert!(samples
            .iter()
            .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s)));
    }

    #[test]
    fn dc_blocker_decays_steady_dc_and_passes_ac_cleanly() {
        // 1. Steady stereo DC bias (+0.5 on L via FIFO_A, -0.25 on R via FIFO_B) decays smoothly to 0.
        let mut audio = GbaAudio::new();
        audio.write_io8(0x84, 0x80); // Master enable
                                     // FIFO_A 100% Left-only (`1<<2 | 1<<9 = 0x0204`), FIFO_B 100% Right-only (`1<<3 | 1<<12 = 0x1008`)
        audio.write_io16(0x82, 0x120C);
        audio.fifo_a.latched_sample = 64; // raw L = +0.5
        audio.fifo_b.latched_sample = -32; // raw R = -0.25

        let mut dc_samples = Vec::new();
        audio.step(GBA_AUDIO_CYCLES_PER_SAMPLE * 2048, &mut dc_samples);
        assert_eq!(dc_samples.len(), 2048 * 2);

        // Initial edge step passes through at full amplitude with opposite stereo polarities.
        assert!(
            (dc_samples[0] - 0.5).abs() < 1e-4,
            "initial L={}",
            dc_samples[0]
        );
        assert!(
            (dc_samples[1] - (-0.25)).abs() < 1e-4,
            "initial R={}",
            dc_samples[1]
        );
        // Magnitude decays monotonically sample-by-sample on steady DC.
        for i in 1..2048 {
            assert!(dc_samples[i * 2].abs() <= dc_samples[(i - 1) * 2].abs() + 1e-7);
            assert!(dc_samples[i * 2 + 1].abs() <= dc_samples[(i - 1) * 2 + 1].abs() + 1e-7);
        }
        // Tail approaches 0.0 cleanly (0.5 * 0.996^2047 ≈ 1.38e-4).
        let tail_l = dc_samples[(2048 - 1) * 2];
        let tail_r = dc_samples[(2048 - 1) * 2 + 1];
        assert!(
            tail_l.abs() < 1e-3,
            "expected L DC decay near 0, got {tail_l}"
        );
        assert!(
            tail_r.abs() < 1e-3,
            "expected R DC decay near 0, got {tail_r}"
        );

        // 2. AC signal (512 Hz square wave, ±0.5) riding on a -0.125 DC bias:
        //    DC bias is removed while AC amplitude passes cleanly!
        audio.reset();
        audio.write_io8(0x84, 0x80);
        audio.write_io16(0x82, 0x0304); // FIFO_A 100% L+R
        let mut ac_samples = Vec::new();
        for half_cycle in 0..100 {
            // Alternating +48 (+0.375) and -80 (-0.625) every 32 samples -> 512 Hz AC ±0.5 + DC -0.125
            audio.fifo_a.latched_sample = if half_cycle % 2 == 0 { 48 } else { -80 };
            audio.step(GBA_AUDIO_CYCLES_PER_SAMPLE * 32, &mut ac_samples);
        }
        // Inspect the settled second half (exact integer number of cycles: 25 full periods = 1600 frames).
        let settled = &ac_samples[1600 * 2..];
        let mut sum_l = 0.0f64;
        let mut peak_l = 0.0f32;
        for pair in settled.chunks_exact(2) {
            assert!(pair[0].is_finite() && (-1.0..=1.0).contains(&pair[0]));
            assert_eq!(pair[0].to_bits(), pair[1].to_bits());
            sum_l += f64::from(pair[0]);
            peak_l = peak_l.max(pair[0].abs());
        }
        let mean_l = sum_l / (settled.len() / 2) as f64;
        assert!(
            mean_l.abs() < 0.005,
            "expected AC-coupled DC offset near 0, got {mean_l}"
        );
        assert!(
            peak_l > 0.45,
            "expected 512 Hz AC signal to pass cleanly, got peak={peak_l}"
        );
    }
}
