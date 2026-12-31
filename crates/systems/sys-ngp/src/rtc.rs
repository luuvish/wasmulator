// SPDX-License-Identifier: MIT
//! Deterministic SNK Neo Geo Pocket / Color Real-Time Clock (`$000090..=$000097`) and
//! alarm state for `VECT_RTCGET` / `VECT_ALARMSET` / `VECT_ALARMDOWNSET`.
//!
//! Advances strictly from emulated TLCS-900/H master clock cycles (`6_144_000` clocks/sec)
//! with zero host wall-clock queries so CLI, WASM, SaveStates, and Rewind stay bit-exact.

use serde::{Deserialize, Serialize};

use crate::profile::NGP_MASTER_CLOCK_HZ;

/// Deterministic calendar RTC mapped at `$000090..=$000097`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NgpRtc {
    /// Control byte (`$90`, bit 0 = running).
    pub control: u8,
    /// Two-digit year (`0..=99`, representing `2000..=2099` or `1999`).
    pub year: u8,
    /// Month (`1..=12`).
    pub month: u8,
    /// Day of month (`1..=31`).
    pub day: u8,
    /// Hour (`0..=23`).
    pub hour: u8,
    /// Minute (`0..=59`).
    pub minute: u8,
    /// Second (`0..=59`).
    pub second: u8,
    /// Day of week (`0` = Sunday .. `6` = Saturday).
    pub dow: u8,
    /// Sub-second master-clock accumulator (`0..NGP_MASTER_CLOCK_HZ`).
    pub clock_accum: u32,
    /// Alarm target `(enabled, day, hour, minute)` configured via `VECT_ALARMSET`.
    pub alarm_enabled: bool,
    pub alarm_day: u8,
    pub alarm_hour: u8,
    pub alarm_minute: u8,
    /// Power-down alarm target `(enabled, day, hour, minute)` via `VECT_ALARMDOWNSET`.
    pub alarm_down_enabled: bool,
    pub alarm_down_day: u8,
    pub alarm_down_hour: u8,
    pub alarm_down_minute: u8,
}

impl Default for NgpRtc {
    fn default() -> Self {
        Self::new()
    }
}

impl NgpRtc {
    /// Constructs a deterministic power-on RTC initialized to `2000-01-01 00:00:00` (Saturday).
    pub const fn new() -> Self {
        Self {
            control: 0x01,
            year: 0,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            dow: 6,
            clock_accum: 0,
            alarm_enabled: false,
            alarm_day: 0,
            alarm_hour: 0,
            alarm_minute: 0,
            alarm_down_enabled: false,
            alarm_down_day: 0,
            alarm_down_hour: 0,
            alarm_down_minute: 0,
        }
    }

    /// Resets the RTC to its deterministic default date/time.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Sets calendar fields explicitly (clamped to valid Gregorian bounds).
    pub fn set_datetime(&mut self, year: u8, month: u8, day: u8, hour: u8, minute: u8, second: u8) {
        self.year = year % 100;
        self.month = month.clamp(1, 12);
        let max_d = days_in_month(self.year, self.month);
        self.day = day.clamp(1, max_d);
        self.hour = hour % 24;
        self.minute = minute % 60;
        self.second = second % 60;
        self.clock_accum = 0;
    }

    /// Configures the user alarm (`VECT_ALARMSET`) from BCD `[day, hour, min]`.
    pub fn set_alarm_bcd(&mut self, day_bcd: u8, hour_bcd: u8, min_bcd: u8) {
        self.alarm_day = from_bcd(day_bcd).clamp(1, 31);
        self.alarm_hour = from_bcd(hour_bcd) % 24;
        self.alarm_minute = from_bcd(min_bcd) % 60;
        self.alarm_enabled = true;
    }

    /// Configures the power-down alarm (`VECT_ALARMDOWNSET`) from BCD `[day, hour, min]`.
    pub fn set_alarm_down_bcd(&mut self, day_bcd: u8, hour_bcd: u8, min_bcd: u8) {
        self.alarm_down_day = from_bcd(day_bcd).clamp(1, 31);
        self.alarm_down_hour = from_bcd(hour_bcd) % 24;
        self.alarm_down_minute = from_bcd(min_bcd) % 60;
        self.alarm_down_enabled = true;
    }

    /// Returns the 7-byte BCD structure written by `VECT_RTCGET`:
    /// `[year, month, day, hour, minute, second, (leap_mod_4 << 4) | dow]`.
    #[inline]
    pub const fn to_bios_bcd_bytes(&self) -> [u8; 7] {
        [
            to_bcd(self.year),
            to_bcd(self.month),
            to_bcd(self.day),
            to_bcd(self.hour),
            to_bcd(self.minute),
            to_bcd(self.second),
            ((self.year & 0x03) << 4) | (self.dow & 0x07),
        ]
    }

    /// Reads an RTC register at `$000090..=$000097`.
    #[inline]
    pub const fn read_reg(&self, addr: u8) -> u8 {
        match addr {
            0x90 => self.control,
            0x91 => to_bcd(self.year),
            0x92 => to_bcd(self.month),
            0x93 => to_bcd(self.day),
            0x94 => to_bcd(self.hour),
            0x95 => to_bcd(self.minute),
            0x96 => to_bcd(self.second),
            0x97 => ((self.year & 0x03) << 4) | (self.dow & 0x07),
            _ => 0x00,
        }
    }

    /// Writes an RTC register at `$000090..=$000097`.
    pub fn write_reg(&mut self, addr: u8, val: u8) {
        match addr {
            0x90 => self.control = val & 0x01,
            0x91 => self.year = from_bcd(val) % 100,
            0x92 => self.month = from_bcd(val).clamp(1, 12),
            0x93 => {
                let max_d = days_in_month(self.year, self.month);
                self.day = from_bcd(val).clamp(1, max_d);
            }
            0x94 => self.hour = from_bcd(val) % 24,
            0x95 => self.minute = from_bcd(val) % 60,
            0x96 => {
                self.second = from_bcd(val) % 60;
                self.clock_accum = 0;
            }
            0x97 => self.dow = val & 0x07,
            _ => {}
        }
    }

    /// Advances the RTC by `master_clocks` (`6.144 MHz`). Returns `true` if the alarm triggered.
    pub fn tick(&mut self, master_clocks: u32) -> bool {
        if (self.control & 0x01) == 0 || master_clocks == 0 {
            return false;
        }
        self.clock_accum = self.clock_accum.saturating_add(master_clocks);
        let mut alarm_fired = false;
        while self.clock_accum >= NGP_MASTER_CLOCK_HZ {
            self.clock_accum -= NGP_MASTER_CLOCK_HZ;
            if self.increment_one_second() {
                alarm_fired = true;
            }
        }
        alarm_fired
    }

    fn increment_one_second(&mut self) -> bool {
        self.second += 1;
        if self.second < 60 {
            return false;
        }
        self.second = 0;
        self.minute += 1;
        if self.minute >= 60 {
            self.minute = 0;
            self.hour += 1;
            if self.hour >= 24 {
                self.hour = 0;
                self.dow = (self.dow + 1) % 7;
                self.day += 1;
                if self.day > days_in_month(self.year, self.month) {
                    self.day = 1;
                    self.month += 1;
                    if self.month > 12 {
                        self.month = 1;
                        self.year = (self.year + 1) % 100;
                    }
                }
            }
        }
        self.alarm_enabled
            && self.day == self.alarm_day
            && self.hour == self.alarm_hour
            && self.minute == self.alarm_minute
    }
}

#[inline]
const fn to_bcd(v: u8) -> u8 {
    ((v / 10) << 4) | (v % 10)
}

#[inline]
const fn from_bcd(v: u8) -> u8 {
    let raw_hi = v >> 4;
    let raw_lo = v & 0x0F;
    let hi = if raw_hi > 9 { 9 } else { raw_hi };
    let lo = if raw_lo > 9 { 9 } else { raw_lo };
    hi * 10 + lo
}

#[inline]
const fn days_in_month(year: u8, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year & 0x03) == 0 {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}
