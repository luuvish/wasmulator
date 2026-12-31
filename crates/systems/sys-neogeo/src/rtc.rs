// SPDX-License-Identifier: MIT
//! Deterministic NEC `μPD4990A` serial calendar RTC used on SNK Neo Geo MVS (`$380051` / `$320001`).
//!
//! Operates strictly from deterministic emulated frame/cycle counters (zero wall-clock host calls)
//! so CLI and WASM executions remain 100% bit-exact across SaveStates, Rewind, and `.wmov` movies.

use serde::{Deserialize, Serialize};

/// Deterministic initial calendar date: `2026-01-01 00:00:00` (Thursday, weekday = 4).
const INITIAL_YEAR_2D: u8 = 26;
const INITIAL_MONTH: u8 = 1;
const INITIAL_DAY: u8 = 1;
const INITIAL_WEEKDAY: u8 = 4;

/// NEC `μPD4990A` serial RTC state.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Upd4990aRtc {
    /// Serial clock/strobe/data input latch from `$380051`.
    pub last_ctrl: u8,
    /// 4-bit serial command shift register.
    pub cmd_reg: u8,
    /// Active latched 4-bit command (`0=Hold`, `1=Shift`, `2=Set`, `3=TimeRead`, `4..15=TP`).
    pub active_cmd: u8,
    /// 48-bit BCD calendar shift register (`[sec, min, hour, day, (mon<<4)|wday, year]`).
    pub shift_reg: u64,
    /// Current serial output bit (`DATA_OUT` on `$320001` bit 7).
    pub data_out: bool,
    /// Current time-pulse output bit (`TP` on `$320001` bit 6).
    pub tp_out: bool,
    /// Deterministic sub-second cycle accumulator (in 68000 cycles @ `12 MHz`).
    pub cycle_accum: u32,
    /// Sub-TP cycle accumulator (in 68000 cycles @ `12 MHz`).
    pub tp_accum: u32,
    /// Selected `μPD4990A` TP rate command (`4=64Hz`, `5=256Hz`, `6=2048Hz`, `7=4096Hz`,
    /// `8=1s`, `9=10s`, `10=30s`, `11=60s`).
    #[serde(default = "default_tp_mode")]
    pub tp_mode: u8,

    /// BCD-compatible binary calendar fields.
    pub second: u8,
    pub minute: u8,
    pub hour: u8,
    pub day: u8,
    pub month: u8,
    pub weekday: u8,
    pub year: u8,
}

impl Default for Upd4990aRtc {
    fn default() -> Self {
        Self::new()
    }
}

const fn default_tp_mode() -> u8 {
    4
}

impl Upd4990aRtc {
    pub const fn new() -> Self {
        Self {
            last_ctrl: 0,
            cmd_reg: 0,
            active_cmd: 0,
            shift_reg: 0,
            data_out: false,
            tp_out: false,
            cycle_accum: 0,
            tp_accum: 0,
            tp_mode: 4, // 64 Hz default TP rate
            second: 0,
            minute: 0,
            hour: 0,
            day: INITIAL_DAY,
            month: INITIAL_MONTH,
            weekday: INITIAL_WEEKDAY,
            year: INITIAL_YEAR_2D,
        }
    }

    /// Returns the half-period in 68000 cycles (`12 MHz`) for the active `μPD4990A` TP rate.
    #[inline]
    pub const fn tp_half_period_cycles(&self) -> u32 {
        match self.tp_mode {
            4 => 93_750,       // 64 Hz   (12_000_000 / 128)
            5 => 23_438,       // 256 Hz  (12_000_000 / 512)
            6 => 2_930,        // 2048 Hz (12_000_000 / 4096)
            7 => 1_465,        // 4096 Hz (12_000_000 / 8192)
            8 => 6_000_000,    // 1 s     (0.5 s half-period)
            9 => 60_000_000,   // 10 s    (5 s half-period)
            10 => 180_000_000, // 30 s   (15 s half-period)
            11 => 360_000_000, // 60 s   (30 s half-period)
            _ => 93_750,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    const fn to_bcd(v: u8) -> u8 {
        ((v / 10) << 4) | (v % 10)
    }

    #[inline]
    const fn from_bcd(b: u8) -> u8 {
        ((b >> 4) & 0x0F)
            .saturating_mul(10)
            .saturating_add(b & 0x0F)
    }

    #[inline]
    const fn days_in_month(month: u8, year_2d: u8) -> u8 {
        match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 => {
                if year_2d.is_multiple_of(4) {
                    29
                } else {
                    28
                }
            }
            _ => 30,
        }
    }

    /// Packs current calendar fields into the 48-bit `μPD4990A` BCD time register (LSB first).
    fn pack_bcd_time(&self) -> u64 {
        let b0 = u64::from(Self::to_bcd(self.second));
        let b1 = u64::from(Self::to_bcd(self.minute));
        let b2 = u64::from(Self::to_bcd(self.hour));
        let b3 = u64::from(Self::to_bcd(self.day));
        let b4 = u64::from(((self.month & 0x0F) << 4) | (self.weekday & 0x07));
        let b5 = u64::from(Self::to_bcd(self.year));
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (b4 << 32) | (b5 << 40)
    }

    /// Loads calendar fields from the 48-bit `μPD4990A` BCD shift register (`Time Set`).
    fn unpack_bcd_time(&mut self, reg: u64) {
        self.second = Self::from_bcd((reg & 0xFF) as u8).min(59);
        self.minute = Self::from_bcd(((reg >> 8) & 0xFF) as u8).min(59);
        self.hour = Self::from_bcd(((reg >> 16) & 0xFF) as u8).min(23);
        self.day = Self::from_bcd(((reg >> 24) & 0xFF) as u8).clamp(1, 31);
        let mon_wday = ((reg >> 32) & 0xFF) as u8;
        self.month = ((mon_wday >> 4) & 0x0F).clamp(1, 12);
        self.weekday = (mon_wday & 0x07).min(6);
        self.year = Self::from_bcd(((reg >> 40) & 0xFF) as u8).min(99);
    }

    /// Advances the RTC deterministically by `m68k_cycles` (`12.0 MHz` clock).
    #[inline]
    pub fn tick_m68k_cycles(&mut self, m68k_cycles: u32) {
        // Configurable TP pulse half-period (commands 4..=11: 64Hz..60s).
        let half_period = self.tp_half_period_cycles();
        self.tp_accum = self.tp_accum.wrapping_add(m68k_cycles);
        while self.tp_accum >= half_period {
            self.tp_accum -= half_period;
            self.tp_out = !self.tp_out;
        }

        // 1 Hz calendar increment every 12_000_000 68k cycles.
        self.cycle_accum = self.cycle_accum.wrapping_add(m68k_cycles);
        while self.cycle_accum >= 12_000_000 {
            self.cycle_accum -= 12_000_000;
            self.increment_second();
        }

        // In Register Hold mode (cmd 0), `DATA_OUT` outputs a 1 Hz pulse synced to the 1 Hz clock.
        if self.active_cmd == 0 {
            self.data_out = self.cycle_accum >= 6_000_000;
        }
    }

    fn increment_second(&mut self) {
        self.second += 1;
        if self.second < 60 {
            return;
        }
        self.second = 0;
        self.minute += 1;
        if self.minute < 60 {
            return;
        }
        self.minute = 0;
        self.hour += 1;
        if self.hour < 24 {
            return;
        }
        self.hour = 0;
        self.weekday = (self.weekday + 1) % 7;
        self.day += 1;
        let max_day = Self::days_in_month(self.month, self.year);
        if self.day <= max_day {
            return;
        }
        self.day = 1;
        self.month += 1;
        if self.month <= 12 {
            return;
        }
        self.month = 1;
        self.year = (self.year + 1) % 100;
    }

    /// Handles a 68000 write to `REG_RTCCTRL` (`$380051`):
    /// - Bit 0: `DATA_IN`
    /// - Bit 1: `CLK` (rising edge shifts command / data)
    /// - Bit 2: `STB` (rising edge latches and executes command)
    pub fn write_ctrl(&mut self, val: u8) {
        let data_in = (val & 0x01) != 0;
        let clk = (val & 0x02) != 0;
        let stb = (val & 0x04) != 0;

        let prev_clk = (self.last_ctrl & 0x02) != 0;
        let prev_stb = (self.last_ctrl & 0x04) != 0;
        self.last_ctrl = val & 0x07;

        // Rising edge on CLK shifts command register (and data shift register when in shift mode).
        if clk && !prev_clk {
            self.cmd_reg = (self.cmd_reg >> 1) | if data_in { 0x08 } else { 0x00 };
            if self.active_cmd == 1 {
                self.shift_reg = (self.shift_reg >> 1) | if data_in { 1u64 << 47 } else { 0 };
                self.data_out = (self.shift_reg & 1) != 0;
            }
        }

        // Rising edge on STB latches and executes the 4-bit command.
        if stb && !prev_stb {
            let cmd = self.cmd_reg & 0x0F;
            match cmd {
                0 => {
                    // Register Hold: DATA_OUT outputs 1 Hz pulse.
                    self.active_cmd = 0;
                    self.data_out = self.cycle_accum >= 6_000_000;
                }
                1 => {
                    // Register Shift mode: present LSB on DATA_OUT.
                    self.active_cmd = 1;
                    self.data_out = (self.shift_reg & 1) != 0;
                }
                2 => {
                    // Time Set & Counter Hold: commit shift register to calendar.
                    self.active_cmd = 2;
                    self.unpack_bcd_time(self.shift_reg);
                }
                3 => {
                    // Time Read: snapshot current BCD calendar into 48-bit shift register.
                    self.active_cmd = 3;
                    self.shift_reg = self.pack_bcd_time();
                    self.data_out = (self.shift_reg & 1) != 0;
                }
                4..=11 => {
                    // TP rate select: 64Hz / 256Hz / 2048Hz / 4096Hz / 1s / 10s / 30s / 60s.
                    self.tp_mode = cmd;
                    self.tp_accum = 0;
                }
                12 => {
                    // Interrupt reset: clear TP output.
                    self.tp_out = false;
                    self.tp_accum = 0;
                }
                _ => {
                    // Interval start/stop/test commands.
                }
            }
        }
    }

    /// Returns bits `7..6` for `REG_STATUS_A` (`$320001`): `bit 7 = DATA_OUT`, `bit 6 = TP`.
    #[inline]
    pub const fn status_a_bits(&self) -> u8 {
        let mut out = 0u8;
        if self.tp_out {
            out |= 0x40;
        }
        if self.data_out {
            out |= 0x80;
        }
        out
    }
}
