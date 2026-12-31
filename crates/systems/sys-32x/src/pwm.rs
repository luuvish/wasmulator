// SPDX-License-Identifier: MIT
//! Dual-Channel Sega 32X 12-bit PWM Audio Generator (`Sega32xPwm`):
//! - Independent 3-entry 12-bit hardware FIFOs for Left (`PWMLCH`), Right (`PWMRCH`), and
//!   simultaneous Mono (`PWMMONO`) writes (`0xA15130..=0xA15139` / `0x0000_4030..=0x0000_4039`).
//! - Programmable 12-bit SH-2-clocked cycle counter (`PWMCYCLE`), stereo channel routing
//!   (`LMD`/`RMD`: Off / Straight / Swapped), `TM` programmable PWM Timer IRQ interval, and
//!   `RTP` DMAC `DREQ1` signaling.
//! - Mixes directly into `wasmulator_md::MdAudio` via its external stereo hook into the shared
//!   48 kHz SIMD windowed-Sinc `DrcResampler`.

use serde::{Deserialize, Serialize};

/// Hardware capacity of each 32X PWM channel FIFO (`3` 12-bit entries).
pub const PWM_FIFO_CAPACITY: usize = 3;

/// Stereo mix gain for 32X PWM relative to YM2612 + SN76489 (authentic balanced headroom).
const PWM_MIX_GAIN: f32 = 0.55;

/// Compact 3-entry 12-bit circular FIFO with zero heap allocation.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PwmFifo {
    entries: [u16; PWM_FIFO_CAPACITY],
    head: u8,
    len: u8,
}

impl PwmFifo {
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: [0; PWM_FIFO_CAPACITY],
            head: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.entries = [0; PWM_FIFO_CAPACITY];
        self.head = 0;
        self.len = 0;
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn is_full(&self) -> bool {
        (self.len as usize) >= PWM_FIFO_CAPACITY
    }

    #[inline]
    pub fn push(&mut self, pulse_width: u16) -> bool {
        if self.is_full() {
            return false;
        }
        let tail = ((self.head as usize) + (self.len as usize)) % PWM_FIFO_CAPACITY;
        self.entries[tail] = pulse_width & 0x0FFF;
        self.len += 1;
        true
    }

    #[inline]
    pub fn pop(&mut self) -> Option<u16> {
        if self.len == 0 {
            return None;
        }
        let val = self.entries[self.head as usize];
        self.head = ((self.head as usize + 1) % PWM_FIFO_CAPACITY) as u8;
        self.len -= 1;
        Some(val)
    }

    /// Returns hardware FIFO status bits (`bit 15 = FULL`, `bit 14 = EMPTY`).
    #[inline]
    pub const fn status_bits(&self) -> u16 {
        (if self.is_full() { 0x8000 } else { 0 }) | (if self.is_empty() { 0x4000 } else { 0 })
    }
}

/// Guest-only deterministic SaveState snapshot of [`Sega32xPwm`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sega32xPwmSaveState {
    pub ctrl: u16,
    pub cycle: u16,
    pub left_fifo: PwmFifo,
    pub right_fifo: PwmFifo,
    pub latched_l: u16,
    pub latched_r: u16,
    pub has_sample_l: bool,
    pub has_sample_r: bool,
    pub cycle_accum: u32,
    pub tm_counter: u8,
    pub out_l: f32,
    pub out_r: f32,
    pub dreq1_pending: bool,
}

/// Dual-channel 12-bit Sega 32X PWM audio generator.
#[derive(Clone, Debug)]
pub struct Sega32xPwm {
    /// `PWMCTRL` (`+0x30`): bits `11..8` = `TM3..0`, bit `7` = `RTP`, bits `3..2` = `RMD`,
    /// bits `1..0` = `LMD`.
    pub ctrl: u16,
    /// `PWMCYCLE` (`+0x32`): 12-bit cycle period (`0` -> 4096, `1` -> off, `N>=2` -> `N-1`).
    pub cycle: u16,
    pub left_fifo: PwmFifo,
    pub right_fifo: PwmFifo,
    pub latched_l: u16,
    pub latched_r: u16,
    has_sample_l: bool,
    has_sample_r: bool,
    cycle_accum: u32,
    tm_counter: u8,
    out_l: f32,
    out_r: f32,
    dreq1_pending: bool,
}

impl Default for Sega32xPwm {
    fn default() -> Self {
        Self::new()
    }
}

impl Sega32xPwm {
    pub const fn new() -> Self {
        Self {
            ctrl: 0,
            cycle: 0,
            left_fifo: PwmFifo::new(),
            right_fifo: PwmFifo::new(),
            latched_l: 0,
            latched_r: 0,
            has_sample_l: false,
            has_sample_r: false,
            cycle_accum: 0,
            tm_counter: 0,
            out_l: 0.0,
            out_r: 0.0,
            dreq1_pending: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Left channel output mode (`00` = Off, `01` = Left, `10` = Swapped Right, `11` = Off).
    #[inline]
    pub const fn lmd(&self) -> u8 {
        (self.ctrl & 0x03) as u8
    }

    /// Right channel output mode (`00` = Off, `01` = Right, `10` = Swapped Left, `11` = Off).
    #[inline]
    pub const fn rmd(&self) -> u8 {
        ((self.ctrl >> 2) & 0x03) as u8
    }

    /// `RTP` bit (`PWMCTRL` bit 7): enables PWM `DREQ1` signaling to SH-2 DMAC channel 1.
    #[inline]
    pub const fn rtp_enabled(&self) -> bool {
        (self.ctrl & 0x0080) != 0
    }

    /// Effective PWM timer interrupt interval (`TM == 0` means `16` cycles).
    #[inline]
    pub const fn timer_interval(&self) -> u8 {
        let tm = ((self.ctrl >> 8) & 0x0F) as u8;
        if tm == 0 {
            16
        } else {
            tm
        }
    }

    /// Effective SH-2 clock period per PWM cycle (`None` when stopped/disabled).
    #[inline]
    pub const fn effective_period(&self) -> Option<u32> {
        let l_on = matches!(self.lmd(), 1 | 2);
        let r_on = matches!(self.rmd(), 1 | 2);
        if !l_on && !r_on {
            return None;
        }
        let raw = self.cycle & 0x0FFF;
        match raw {
            0 => Some(4096),
            1 => None,
            n => Some((n as u32) - 1),
        }
    }

    /// Current instantaneous stereo output `(left, right)` in normalized `f32`.
    #[inline]
    pub const fn current_stereo_f32(&self) -> (f32, f32) {
        (self.out_l, self.out_r)
    }

    /// True when at least one active (`LMD`/`RMD` enabled) PWM channel FIFO has free space.
    #[inline]
    pub const fn active_fifo_has_space(&self) -> bool {
        let l_on = matches!(self.lmd(), 1 | 2);
        let r_on = matches!(self.rmd(), 1 | 2);
        (l_on && !self.left_fifo.is_full()) || (r_on && !self.right_fifo.is_full())
    }

    /// Returns `true` when PWM `DREQ1` is asserted (`RTP == 1`, `TM` pulse pending, and at least
    /// one active channel FIFO has space).
    #[inline]
    pub const fn dreq1_asserted(&self) -> bool {
        self.rtp_enabled() && self.dreq1_pending && self.active_fifo_has_space()
    }

    /// Acknowledges a single `TM`-paced `DREQ1` DMAC transfer unit so `RTP` transfers one unit
    /// per `TM` pulse instead of bursting or running away on single-channel configurations.
    #[inline]
    pub fn ack_dreq1(&mut self) {
        self.dreq1_pending = false;
    }

    // ---- Register Access (`reg_off`: 0x30..=0x39 masked with & 0x0E) ----

    pub fn read_reg16(&self, reg_off: u32) -> u16 {
        match reg_off & 0x0E {
            0x00 => self.ctrl & 0x0F8F,
            0x02 => self.cycle & 0x0FFF,
            0x04 => self.left_fifo.status_bits(),
            0x06 => self.right_fifo.status_bits(),
            0x08 => {
                let full = self.left_fifo.is_full() || self.right_fifo.is_full();
                let empty = self.left_fifo.is_empty() && self.right_fifo.is_empty();
                (if full { 0x8000 } else { 0 }) | (if empty { 0x4000 } else { 0 })
            }
            _ => 0x0000,
        }
    }

    pub fn write_reg16(&mut self, reg_off: u32, val: u16) {
        match reg_off & 0x0E {
            0x00 => {
                self.ctrl = val & 0x0F8F;
                if self.effective_period().is_none() {
                    self.out_l = 0.0;
                    self.out_r = 0.0;
                    self.dreq1_pending = false;
                }
            }
            0x02 => {
                self.cycle = val & 0x0FFF;
                if self.effective_period().is_none() {
                    self.out_l = 0.0;
                    self.out_r = 0.0;
                }
            }
            0x04 => {
                let _ = self.left_fifo.push(val);
                if !self.active_fifo_has_space() {
                    self.dreq1_pending = false;
                }
            }
            0x06 => {
                let _ = self.right_fifo.push(val);
                if !self.active_fifo_has_space() {
                    self.dreq1_pending = false;
                }
            }
            0x08 => {
                let _ = self.left_fifo.push(val);
                let _ = self.right_fifo.push(val);
                if !self.active_fifo_has_space() {
                    self.dreq1_pending = false;
                }
            }
            _ => {}
        }
    }

    /// Converts a 12-bit unsigned PWM pulse width relative to `period` into a signed `[-1, 1]` sample.
    #[inline]
    fn pulse_to_sample(pulse: u16, period: u32) -> f32 {
        if pulse == 0 || period < 2 {
            return 0.0;
        }
        let clamped = u32::from(pulse).min(period);
        let half = (period as f32) * 0.5;
        (((clamped as f32) - half) / half).clamp(-1.0, 1.0) * PWM_MIX_GAIN
    }

    /// Advances the PWM hardware timer by `sh2_cycles` (~23.01 MHz NTSC / ~22.80 MHz PAL).
    /// Returns `true` if a `PWM` Timer IRQ edge occurred during this slice.
    pub fn tick(&mut self, sh2_cycles: u32) -> bool {
        let Some(period) = self.effective_period() else {
            self.cycle_accum = 0;
            self.out_l = 0.0;
            self.out_r = 0.0;
            return false;
        };

        self.cycle_accum = self.cycle_accum.saturating_add(sh2_cycles);
        let mut irq_fired = false;

        while self.cycle_accum >= period {
            self.cycle_accum -= period;

            if let Some(s) = self.left_fifo.pop() {
                self.latched_l = s;
                self.has_sample_l = true;
            }
            if let Some(s) = self.right_fifo.pop() {
                self.latched_r = s;
                self.has_sample_r = true;
            }

            let raw_l = if self.has_sample_l {
                Self::pulse_to_sample(self.latched_l, period)
            } else {
                0.0
            };
            let raw_r = if self.has_sample_r {
                Self::pulse_to_sample(self.latched_r, period)
            } else {
                0.0
            };

            let mut mixed_l = 0.0f32;
            let mut mixed_r = 0.0f32;
            match self.lmd() {
                1 => mixed_l += raw_l,
                2 => mixed_r += raw_l,
                _ => {}
            }
            match self.rmd() {
                1 => mixed_r += raw_r,
                2 => mixed_l += raw_r,
                _ => {}
            }
            self.out_l = mixed_l.clamp(-1.0, 1.0);
            self.out_r = mixed_r.clamp(-1.0, 1.0);

            self.tm_counter = self.tm_counter.wrapping_add(1);
            if self.tm_counter >= self.timer_interval() {
                self.tm_counter = 0;
                irq_fired = true;
                if self.rtp_enabled() {
                    self.dreq1_pending = true;
                }
            }
        }

        irq_fired
    }

    pub fn save_state(&self) -> Sega32xPwmSaveState {
        Sega32xPwmSaveState {
            ctrl: self.ctrl,
            cycle: self.cycle,
            left_fifo: self.left_fifo.clone(),
            right_fifo: self.right_fifo.clone(),
            latched_l: self.latched_l,
            latched_r: self.latched_r,
            has_sample_l: self.has_sample_l,
            has_sample_r: self.has_sample_r,
            cycle_accum: self.cycle_accum,
            tm_counter: self.tm_counter,
            out_l: self.out_l,
            out_r: self.out_r,
            dreq1_pending: self.dreq1_pending,
        }
    }

    pub fn load_state(&mut self, st: &Sega32xPwmSaveState) {
        self.ctrl = st.ctrl;
        self.cycle = st.cycle;
        self.left_fifo = st.left_fifo.clone();
        self.right_fifo = st.right_fifo.clone();
        self.latched_l = st.latched_l;
        self.latched_r = st.latched_r;
        self.has_sample_l = st.has_sample_l;
        self.has_sample_r = st.has_sample_r;
        self.cycle_accum = st.cycle_accum;
        self.tm_counter = st.tm_counter;
        self.out_l = st.out_l;
        self.out_r = st.out_r;
        self.dreq1_pending = st.dreq1_pending;
    }
}
