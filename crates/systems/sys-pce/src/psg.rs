// SPDX-License-Identifier: MIT
//! HuC6280 Internal 6-Channel Stereo 5-Bit 32-Sample Wavetable Programmable Sound Generator (PSG):
//! - Hardware bank `$FF`, `$0800..=$0BFF` (`offset & 0x0F`)
//! - 6 independent stereo channels with 32 × 5-bit wavetable RAM and 1.5 dB logarithmic volume curve
//! - DDA (Direct D/A) PCM streaming mode per channel
//! - Hardware LFO frequency modulation (`CH1 -> CH0`, 1× / 4× / 16× shift)
//! - Hardware LFSR noise generator on Channels 4 and 5

use serde::{Deserialize, Serialize};

/// Number of HuC6280 PSG channels.
pub const PSG_CHANNEL_COUNT: usize = 6;
/// Wavetable samples per channel (`32 × 5-bit`).
pub const PSG_WAVE_LEN: usize = 32;

/// Single HuC6280 PSG channel state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PsgChannel {
    /// 12-bit frequency period (`$0802`/`$0803`; `0` behaves as `4096`).
    pub freq: u16,
    /// Control byte (`$0804`: bit 7 = on, bit 6 = DDA, bits 0..4 = volume).
    pub control: u8,
    /// L/R balance byte (`$0805`: bits 7..4 = Left, bits 3..0 = Right).
    pub balance: u8,
    /// 32 × 5-bit wavetable samples (`0..=31`).
    pub wave: [u8; PSG_WAVE_LEN],
    /// Current wavetable read/write pointer (`0..=31`).
    pub wave_pos: u8,
    /// Latest direct DDA sample (`0..=31`).
    pub dda_sample: u8,
    /// Current active 5-bit output sample (`0..=31`).
    pub output_sample: u8,
    /// Countdown timer in 3.579545 MHz PSG clocks.
    pub timer: i32,
    /// Noise control (`$0807`, active on channels 4 & 5: bit 7 = enable, bits 0..4 = freq).
    pub noise_ctrl: u8,
    /// 18-bit LFSR state for noise generation (channels 4 & 5).
    pub noise_lfsr: u32,
    /// Noise countdown timer in 3.579545 MHz PSG clocks.
    pub noise_timer: i32,
}

impl Default for PsgChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl PsgChannel {
    pub const fn new() -> Self {
        Self {
            freq: 0,
            control: 0,
            balance: 0,
            wave: [0u8; PSG_WAVE_LEN],
            wave_pos: 0,
            dda_sample: 0,
            output_sample: 0,
            timer: 1,
            noise_ctrl: 0,
            noise_lfsr: 1,
            noise_timer: 1,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub const fn is_enabled(&self) -> bool {
        (self.control & 0x80) != 0
    }

    #[inline]
    pub const fn is_dda(&self) -> bool {
        (self.control & 0xC0) == 0xC0
    }

    #[inline]
    pub const fn volume(&self) -> u8 {
        self.control & 0x1F
    }

    #[inline]
    pub const fn left_balance(&self) -> u8 {
        (self.balance >> 4) & 0x0F
    }

    #[inline]
    pub const fn right_balance(&self) -> u8 {
        self.balance & 0x0F
    }

    #[inline]
    pub const fn period(&self) -> i32 {
        let f = self.freq & 0x0FFF;
        if f == 0 {
            4096
        } else {
            f as i32
        }
    }

    #[inline]
    fn step_noise(&mut self, ticks: i32) {
        if (self.noise_ctrl & 0x80) == 0 {
            return;
        }
        let inv = ((self.noise_ctrl & 0x1F) ^ 0x1F) as i32;
        let period = inv.max(1) * 64;
        self.noise_timer -= ticks;
        while self.noise_timer <= 0 {
            self.noise_timer += period;
            let bit = self.noise_lfsr & 1;
            let fb = (bit
                ^ ((self.noise_lfsr >> 1) & 1)
                ^ ((self.noise_lfsr >> 11) & 1)
                ^ ((self.noise_lfsr >> 12) & 1)
                ^ ((self.noise_lfsr >> 17) & 1))
                & 1;
            self.noise_lfsr = (self.noise_lfsr >> 1) | (fb << 17);
            if self.noise_lfsr == 0 {
                self.noise_lfsr = 1;
            }
            self.output_sample = if (self.noise_lfsr & 1) != 0 {
                0x1F
            } else {
                0x00
            };
        }
    }
}

/// Serializable HuC6280 PSG snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PsgSaveState {
    pub selected: u8,
    pub main_balance: u8,
    pub lfo_freq: u8,
    pub lfo_ctrl: u8,
    pub channels: Vec<PsgChannel>,
}

/// Clean-room HuC6280 6-channel stereo wavetable PSG.
#[derive(Clone, Debug)]
pub struct Psg {
    /// Currently selected channel (`$0800`, `0..=5`).
    pub selected: u8,
    /// Master L/R balance (`$0801`: bits 7..4 = Left, bits 3..0 = Right).
    pub main_balance: u8,
    /// LFO frequency multiplier (`$0808`).
    pub lfo_freq: u8,
    /// LFO control (`$0809`: bit 7 = reset/disable, bits 0..1 = modulation depth).
    pub lfo_ctrl: u8,
    /// 6 PSG channels.
    pub channels: [PsgChannel; PSG_CHANNEL_COUNT],
    /// Precomputed 96-entry 1.5 dB/step logarithmic attenuation table (`0` = max, `95` = silence).
    vol_lut: [f32; 96],
}

impl Default for Psg {
    fn default() -> Self {
        Self::new()
    }
}

impl Psg {
    pub fn new() -> Self {
        let mut vol_lut = [0.0f32; 96];
        for (atten, slot) in vol_lut.iter_mut().enumerate() {
            if atten >= 92 {
                *slot = 0.0;
            } else {
                // Authentic HuC6280 1.5 dB attenuation per step.
                *slot = 10.0_f64.powf(-(atten as f64) * 1.5 / 20.0) as f32;
            }
        }
        Self {
            selected: 0,
            main_balance: 0,
            lfo_freq: 0,
            lfo_ctrl: 0,
            channels: core::array::from_fn(|_| PsgChannel::new()),
            vol_lut,
        }
    }

    pub fn reset(&mut self) {
        self.selected = 0;
        self.main_balance = 0;
        self.lfo_freq = 0;
        self.lfo_ctrl = 0;
        for ch in &mut self.channels {
            ch.reset();
        }
    }

    /// CPU write to PSG register (`$0800..=$0BFF`, decoded by `offset & 0x0F`).
    #[inline]
    pub fn write(&mut self, offset: u16, val: u8) {
        match offset & 0x0F {
            0x00 => self.selected = val & 0x07,
            0x01 => self.main_balance = val,
            0x02 => {
                if let Some(ch) = self.channels.get_mut(self.selected as usize) {
                    ch.freq = (ch.freq & 0x0F00) | u16::from(val);
                }
            }
            0x03 => {
                if let Some(ch) = self.channels.get_mut(self.selected as usize) {
                    ch.freq = (ch.freq & 0x00FF) | (u16::from(val & 0x0F) << 8);
                }
            }
            0x04 => {
                if let Some(ch) = self.channels.get_mut(self.selected as usize) {
                    let prev_ctrl = ch.control;
                    ch.control = val;
                    // Writing bit 6=1 with bit 7=0 resets the wavetable pointer to 0.
                    if (val & 0xC0) == 0x40 {
                        ch.wave_pos = 0;
                    }
                    // Transitioning channel on reloads timer smoothly.
                    if (prev_ctrl & 0x80) == 0 && (val & 0x80) != 0 {
                        ch.timer = ch.period();
                        ch.output_sample = if ch.is_dda() {
                            ch.dda_sample
                        } else {
                            ch.wave[ch.wave_pos as usize]
                        };
                    }
                }
            }
            0x05 => {
                if let Some(ch) = self.channels.get_mut(self.selected as usize) {
                    ch.balance = val;
                }
            }
            0x06 => {
                if let Some(ch) = self.channels.get_mut(self.selected as usize) {
                    let sample = val & 0x1F;
                    if ch.is_dda() {
                        ch.dda_sample = sample;
                        ch.output_sample = sample;
                    } else if !ch.is_enabled() {
                        ch.wave[ch.wave_pos as usize] = sample;
                        ch.wave_pos = (ch.wave_pos + 1) & 0x1F;
                    }
                }
            }
            0x07 => {
                // Noise generator exists only on channels 4 and 5.
                if self.selected == 4 || self.selected == 5 {
                    self.channels[self.selected as usize].noise_ctrl = val;
                }
            }
            0x08 => self.lfo_freq = val,
            0x09 => {
                self.lfo_ctrl = val;
                if (val & 0x80) != 0 {
                    self.channels[1].wave_pos = 0;
                }
            }
            _ => {}
        }
    }

    /// Computes instantaneous stereo output `(left, right)` in `[-1.0, 1.0]` across all 6 channels.
    #[inline]
    pub fn mix_stereo(&self) -> (f32, f32) {
        let main_l = (self.main_balance >> 4) & 0x0F;
        let main_r = self.main_balance & 0x0F;
        if main_l == 0 && main_r == 0 {
            return (0.0, 0.0);
        }
        let lfo_active = (self.lfo_ctrl & 0x80) == 0 && (self.lfo_ctrl & 0x03) != 0;

        let mut left = 0.0f32;
        let mut right = 0.0f32;

        for (idx, ch) in self.channels.iter().enumerate() {
            // When LFO is active, Channel 1 modulates Channel 0 instead of outputting audio directly.
            if idx == 1 && lfo_active {
                continue;
            }
            if !ch.is_enabled() {
                continue;
            }
            let vol = ch.volume();
            if vol == 0 {
                continue;
            }
            let sample = (f32::from(ch.output_sample) - 15.5) * (1.0 / 15.5);

            let ch_l = ch.left_balance();
            if main_l > 0 && ch_l > 0 {
                let atten = usize::from(31 - vol)
                    + usize::from(15 - ch_l) * 2
                    + usize::from(15 - main_l) * 2;
                left += sample * self.vol_lut[atten.min(95)];
            }

            let ch_r = ch.right_balance();
            if main_r > 0 && ch_r > 0 {
                let atten = usize::from(31 - vol)
                    + usize::from(15 - ch_r) * 2
                    + usize::from(15 - main_r) * 2;
                right += sample * self.vol_lut[atten.min(95)];
            }
        }

        // Normalize 6 channels with comfortable headroom (`1 / 6.0`).
        const SCALE: f32 = 1.0 / 6.0;
        (left * SCALE, right * SCALE)
    }

    /// Advances all 6 PSG channels by `psg_ticks` clocks (`3.579545 MHz`) and returns the
    /// stereo `(left, right)` sample pair.
    pub fn step_and_sample(&mut self, psg_ticks: i32) -> (f32, f32) {
        if psg_ticks <= 0 {
            return self.mix_stereo();
        }

        let lfo_mode = self.lfo_ctrl & 0x03;
        let lfo_enabled = (self.lfo_ctrl & 0x80) == 0 && lfo_mode != 0;

        // Advance Channel 1 first if it is acting as LFO modulator for Channel 0.
        let mut ch0_freq_mod: i32 = 0;
        if lfo_enabled {
            let lfo_mult = if self.lfo_freq == 0 {
                256i32
            } else {
                i32::from(self.lfo_freq)
            };
            let ch1 = &mut self.channels[1];
            let lfo_period = (ch1.period() * lfo_mult).max(1);
            ch1.timer -= psg_ticks;
            while ch1.timer <= 0 {
                ch1.timer += lfo_period;
                ch1.wave_pos = (ch1.wave_pos + 1) & 0x1F;
            }
            let lfo_val = i32::from(ch1.wave[ch1.wave_pos as usize]) - 16;
            let shift = match lfo_mode {
                1 => 0,
                2 => 2,
                _ => 4,
            };
            ch0_freq_mod = lfo_val << shift;
        }

        for idx in 0..PSG_CHANNEL_COUNT {
            if idx == 1 && lfo_enabled {
                continue;
            }
            let ch = &mut self.channels[idx];
            if !ch.is_enabled() {
                continue;
            }
            if ch.is_dda() {
                ch.output_sample = ch.dda_sample;
                continue;
            }
            if (idx == 4 || idx == 5) && (ch.noise_ctrl & 0x80) != 0 {
                ch.step_noise(psg_ticks);
                continue;
            }
            let mut period = ch.period();
            if idx == 0 && lfo_enabled {
                period = (period + ch0_freq_mod).clamp(1, 4096);
            }
            ch.timer -= psg_ticks;
            while ch.timer <= 0 {
                ch.timer += period;
                ch.wave_pos = (ch.wave_pos + 1) & 0x1F;
            }
            ch.output_sample = ch.wave[ch.wave_pos as usize];
        }

        self.mix_stereo()
    }

    pub fn save_state(&self) -> PsgSaveState {
        PsgSaveState {
            selected: self.selected,
            main_balance: self.main_balance,
            lfo_freq: self.lfo_freq,
            lfo_ctrl: self.lfo_ctrl,
            channels: self.channels.to_vec(),
        }
    }

    pub fn load_state(&mut self, st: &PsgSaveState) {
        self.selected = st.selected & 0x07;
        self.main_balance = st.main_balance;
        self.lfo_freq = st.lfo_freq;
        self.lfo_ctrl = st.lfo_ctrl;
        if st.channels.len() == PSG_CHANNEL_COUNT {
            for (dst, src) in self.channels.iter_mut().zip(st.channels.iter()) {
                *dst = src.clone();
            }
        }
    }
}
