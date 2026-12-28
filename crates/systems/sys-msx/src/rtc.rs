// SPDX-License-Identifier: MIT
//! Clean-room Ricoh RP5C01 Real-Time Clock (`$B4` / `$B5`) for MSX2 / MSX2+.
//!
//! - 4 register blocks selected by Mode Register (`0x0D`) bits `0..=1`:
//!   - Block 0: BCD time & calendar counters (`0x00..=0x0C`).
//!   - Block 1: Alarm registers, 12/24-hour mode (`0x0A`), leap-year counter (`0x0B`).
//!   - Block 2 & Block 3: 2 × 13 nibbles of battery-backed CMOS SRAM (MSX2/2+ settings).
//! - **100% Deterministic**: Never reads host wall-clock time; advances strictly by emulated
//!   frame counts (`advance_frame(region)` / `advance_seconds(secs)`) when Timer Enable (`TE`)
//!   is set.

use serde::{Deserialize, Serialize};

use crate::profile::MsxRegion;

/// Decoded calendar timestamp for [`RtcRp5c01`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtcDateTime {
    /// Full year (`1980..=2079`).
    pub year: u16,
    /// Month (`1..=12`).
    pub month: u8,
    /// Day of month (`1..=31`).
    pub day: u8,
    /// Day of week (`0` = Sunday .. `6` = Saturday).
    pub weekday: u8,
    /// Hour in 24-hour format (`0..=23`).
    pub hour: u8,
    /// Minute (`0..=59`).
    pub minute: u8,
    /// Second (`0..=59`).
    pub second: u8,
}

/// Ricoh RP5C01 Real-Time Clock mapped at MSX2/MSX2+ I/O ports `$B4` (address) and `$B5` (data).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtcRp5c01 {
    /// Latched 4-bit register index (`0..=15`) written via port `$B4`.
    address: u8,
    /// Register `0x0D` (Mode): bits 0..1 = block select, bit 2 = Alarm Enable, bit 3 = Timer Enable.
    mode: u8,
    /// Register `0x0E` (Test).
    test: u8,
    /// Register `0x0F` (Reset Controller).
    reset_ctrl: u8,
    /// Four register blocks (`0..=3`), each holding 13 × 4-bit registers (`0x00..=0x0C`).
    blocks: [[u8; 13]; 4],
    /// Deterministic sub-second frame counter (`0..region.nominal_hz()`).
    frame_accum: u32,
}

/// Per-register bit masks for Block 0 (`0x00..=0x0C`).
const BLOCK0_MASKS: [u8; 13] = [
    0x0F, // 0: 1-second
    0x07, // 1: 10-second
    0x0F, // 2: 1-minute
    0x07, // 3: 10-minute
    0x0F, // 4: 1-hour
    0x03, // 5: 10-hour / AM-PM
    0x07, // 6: day of week
    0x0F, // 7: 1-day
    0x03, // 8: 10-day
    0x0F, // 9: 1-month
    0x01, // A: 10-month
    0x0F, // B: 1-year
    0x0F, // C: 10-year
];

/// Per-register bit masks for Block 1 (`0x00..=0x0C`).
const BLOCK1_MASKS: [u8; 13] = [
    0x00, // 0: unused
    0x00, // 1: unused
    0x0F, // 2: alarm 1-minute
    0x07, // 3: alarm 10-minute
    0x0F, // 4: alarm 1-hour
    0x03, // 5: alarm 10-hour
    0x07, // 6: alarm day of week
    0x0F, // 7: alarm 1-day
    0x03, // 8: alarm 10-day
    0x00, // 9: unused
    0x01, // A: 12/24h mode (0=12h, 1=24h)
    0x03, // B: leap year counter (0=leap year)
    0x00, // C: unused
];

impl Default for RtcRp5c01 {
    fn default() -> Self {
        Self::new()
    }
}

impl RtcRp5c01 {
    /// Creates a new deterministic RP5C01 initialized to `1988-01-01 00:00:00` (Friday, 24h mode).
    pub fn new() -> Self {
        let mut rtc = Self {
            address: 0,
            mode: 0x08, // Block 0, Timer Enable = 1
            test: 0,
            reset_ctrl: 0,
            blocks: [[0u8; 13]; 4],
            frame_accum: 0,
        };
        rtc.blocks[1][0x0A] = 1; // 24-hour mode
        rtc.set_datetime(RtcDateTime {
            year: 1988,
            month: 1,
            day: 1,
            weekday: 5, // Friday
            hour: 0,
            minute: 0,
            second: 0,
        });
        rtc
    }

    /// Resets volatile address/mode registers while preserving battery-backed SRAM blocks 2 & 3
    /// (on soft reset) or clearing everything (on hard reset).
    pub fn reset(&mut self, hard: bool) {
        self.address = 0;
        self.mode = 0x08;
        self.test = 0;
        self.reset_ctrl = 0;
        self.frame_accum = 0;
        if hard {
            self.blocks = [[0u8; 13]; 4];
            self.blocks[1][0x0A] = 1;
            self.set_datetime(RtcDateTime {
                year: 1988,
                month: 1,
                day: 1,
                weekday: 5,
                hour: 0,
                minute: 0,
                second: 0,
            });
        }
    }

    /// Writes the register address latch (`$B4`).
    #[inline]
    pub fn write_address(&mut self, value: u8) {
        self.address = value & 0x0F;
    }

    /// Returns the currently latched 4-bit register index.
    #[inline]
    pub const fn address(&self) -> u8 {
        self.address
    }

    /// Active register block (`0..=3`) from Mode Register bits `0..=1`.
    #[inline]
    pub const fn active_block(&self) -> usize {
        (self.mode & 0x03) as usize
    }

    /// Returns `true` when Timer Enable (`Mode` bit 3) is active.
    #[inline]
    pub const fn timer_enabled(&self) -> bool {
        (self.mode & 0x08) != 0
    }

    /// Returns `true` when 24-hour mode is active (Block 1 reg `0x0A` bit 0).
    #[inline]
    pub const fn is_24h_mode(&self) -> bool {
        (self.blocks[1][0x0A] & 0x01) != 0
    }

    /// Reads the currently latched register (`$B5`).
    pub fn read_data(&self) -> u8 {
        match self.address {
            0x00..=0x0C => {
                let block = self.active_block();
                let idx = self.address as usize;
                let mask = match block {
                    0 => BLOCK0_MASKS[idx],
                    1 => BLOCK1_MASKS[idx],
                    _ => 0x0F,
                };
                self.blocks[block][idx] & mask
            }
            0x0D => self.mode & 0x0F,
            0x0E => 0x00, // Test register is write-only
            0x0F => self.reset_ctrl & 0x0F,
            _ => 0x0F,
        }
    }

    /// Writes a 4-bit value to the currently latched register (`$B5`).
    pub fn write_data(&mut self, value: u8) {
        let nibble = value & 0x0F;
        match self.address {
            0x00..=0x0C => {
                let block = self.active_block();
                let idx = self.address as usize;
                let mask = match block {
                    0 => BLOCK0_MASKS[idx],
                    1 => BLOCK1_MASKS[idx],
                    _ => 0x0F,
                };
                self.blocks[block][idx] = nibble & mask;
            }
            0x0D => {
                self.mode = nibble;
            }
            0x0E => {
                self.test = nibble;
            }
            0x0F => {
                self.reset_ctrl = nibble;
                if (nibble & 0x01) != 0 {
                    // Alarm reset clears alarm registers in block 1.
                    for r in &mut self.blocks[1][2..=8] {
                        *r = 0;
                    }
                }
                if (nibble & 0x02) != 0 {
                    // 1 Hz counter reset clears sub-second fractional accumulator.
                    self.frame_accum = 0;
                }
            }
            _ => {}
        }
    }

    /// Sets the RTC calendar/clock registers from a structured [`RtcDateTime`].
    pub fn set_datetime(&mut self, dt: RtcDateTime) {
        let yr_off = dt.year.saturating_sub(1980).min(99) as u8;
        let month = dt.month.clamp(1, 12);
        let day = dt.day.clamp(1, 31);
        let hour = dt.hour.min(23);
        let minute = dt.minute.min(59);
        let second = dt.second.min(59);

        let is_24h = self.is_24h_mode();
        let b0 = &mut self.blocks[0];
        b0[0] = second % 10;
        b0[1] = second / 10;
        b0[2] = minute % 10;
        b0[3] = minute / 10;
        if is_24h {
            b0[4] = hour % 10;
            b0[5] = hour / 10;
        } else {
            let pm = hour >= 12;
            let h12 = hour % 12;
            b0[4] = h12 % 10;
            b0[5] = (h12 / 10) | if pm { 0x02 } else { 0x00 };
        }
        b0[6] = dt.weekday % 7;
        b0[7] = day % 10;
        b0[8] = day / 10;
        b0[9] = month % 10;
        b0[10] = month / 10;
        b0[11] = yr_off % 10;
        b0[12] = yr_off / 10;

        self.blocks[1][0x0B] = yr_off % 4;
    }

    /// Decodes the current Block 0 BCD registers into an [`RtcDateTime`].
    pub fn datetime(&self) -> RtcDateTime {
        let b0 = &self.blocks[0];
        let second = (b0[1] & 0x07) * 10 + (b0[0] & 0x0F);
        let minute = (b0[3] & 0x07) * 10 + (b0[2] & 0x0F);
        let hour = if self.is_24h_mode() {
            (b0[5] & 0x03) * 10 + (b0[4] & 0x0F)
        } else {
            let pm = (b0[5] & 0x02) != 0;
            let h12 = (b0[5] & 0x01) * 10 + (b0[4] & 0x0F);
            (h12 % 12) + if pm { 12 } else { 0 }
        };
        let weekday = b0[6] & 0x07;
        let day = (b0[8] & 0x03) * 10 + (b0[7] & 0x0F);
        let month = (b0[10] & 0x01) * 10 + (b0[9] & 0x0F);
        let yr_off = (b0[12] & 0x0F) * 10 + (b0[11] & 0x0F);
        RtcDateTime {
            year: 1980 + u16::from(yr_off),
            month,
            day,
            weekday,
            hour,
            minute,
            second,
        }
    }

    /// Advances the deterministic clock by `frames` video frames (60 fps NTSC, 50 fps PAL).
    #[inline]
    pub fn advance_frames(&mut self, frames: u32, region: MsxRegion) {
        if !self.timer_enabled() || frames == 0 {
            return;
        }
        let fps = region.nominal_hz();
        self.frame_accum = self.frame_accum.saturating_add(frames);
        let secs = self.frame_accum / fps;
        self.frame_accum %= fps;
        if secs > 0 {
            self.advance_seconds(secs);
        }
    }

    /// Advances the deterministic clock by exactly `1` video frame.
    #[inline]
    pub fn advance_frame(&mut self, region: MsxRegion) {
        self.advance_frames(1, region);
    }

    /// Advances the RTC calendar counters by `seconds` seconds when Timer Enable is set.
    pub fn advance_seconds(&mut self, seconds: u32) {
        if !self.timer_enabled() || seconds == 0 {
            return;
        }
        for _ in 0..seconds {
            self.tick_one_second();
        }
    }

    fn tick_one_second(&mut self) {
        let is_24h = self.is_24h_mode();
        let leap = (self.blocks[1][0x0B] & 0x03) == 0;
        let b0 = &mut self.blocks[0];

        // Seconds (00..59)
        let mut sec = (b0[1] & 0x07) * 10 + (b0[0] & 0x0F) + 1;
        if sec < 60 {
            b0[0] = sec % 10;
            b0[1] = sec / 10;
            return;
        }
        sec = 0;
        b0[0] = sec;
        b0[1] = 0;

        // Minutes (00..59)
        let min = (b0[3] & 0x07) * 10 + (b0[2] & 0x0F) + 1;
        if min < 60 {
            b0[2] = min % 10;
            b0[3] = min / 10;
            return;
        }
        b0[2] = 0;
        b0[3] = 0;

        // Hours (24h: 00..23; 12h: 00..11 AM/PM)
        let mut hour = if is_24h {
            (b0[5] & 0x03) * 10 + (b0[4] & 0x0F)
        } else {
            let pm = (b0[5] & 0x02) != 0;
            let h12 = (b0[5] & 0x01) * 10 + (b0[4] & 0x0F);
            (h12 % 12) + if pm { 12 } else { 0 }
        };
        hour += 1;
        if hour < 24 {
            if is_24h {
                b0[4] = hour % 10;
                b0[5] = hour / 10;
            } else {
                let pm = hour >= 12;
                let h12 = hour % 12;
                b0[4] = h12 % 10;
                b0[5] = (h12 / 10) | if pm { 0x02 } else { 0x00 };
            }
            return;
        }
        b0[4] = 0;
        b0[5] = 0;

        // Day of week (0..6)
        b0[6] = (b0[6].wrapping_add(1)) % 7;

        // Day of month
        let month = ((b0[10] & 0x01) * 10 + (b0[9] & 0x0F)).clamp(1, 12);
        let max_day = days_in_month(month, leap);
        let day = (b0[8] & 0x03) * 10 + (b0[7] & 0x0F) + 1;
        if day <= max_day {
            b0[7] = day % 10;
            b0[8] = day / 10;
            return;
        }
        b0[7] = 1;
        b0[8] = 0;

        // Month (1..12)
        let next_month = month + 1;
        if next_month <= 12 {
            b0[9] = next_month % 10;
            b0[10] = next_month / 10;
            return;
        }
        b0[9] = 1;
        b0[10] = 0;

        // Year (00..99) + leap year counter (0..3)
        let year = ((b0[12] & 0x0F) * 10 + (b0[11] & 0x0F) + 1) % 100;
        b0[11] = year % 10;
        b0[12] = year / 10;
        self.blocks[1][0x0B] = (self.blocks[1][0x0B].wrapping_add(1)) & 0x03;
    }

    /// Direct read-only view of battery-backed SRAM Block 2 (`13` nibbles).
    #[inline]
    pub const fn sram_block2(&self) -> &[u8; 13] {
        &self.blocks[2]
    }

    /// Direct read-only view of battery-backed SRAM Block 3 (`13` nibbles).
    #[inline]
    pub const fn sram_block3(&self) -> &[u8; 13] {
        &self.blocks[3]
    }
}

#[inline]
const fn days_in_month(month: u8, leap_year: bool) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if leap_year {
                29
            } else {
                28
            }
        }
        _ => 31,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtc_deterministic_frame_advancement_and_leap_year() {
        let mut rtc = RtcRp5c01::new();
        // 1988 is a leap year (1988 - 1980 = 8, 8 % 4 == 0).
        rtc.set_datetime(RtcDateTime {
            year: 1988,
            month: 2,
            day: 28,
            weekday: 0,
            hour: 23,
            minute: 59,
            second: 58,
        });

        // 120 NTSC frames = exactly 2 seconds -> Feb 29, 1988 00:00:00 (Monday)
        rtc.advance_frames(120, MsxRegion::Ntsc);
        assert_eq!(
            rtc.datetime(),
            RtcDateTime {
                year: 1988,
                month: 2,
                day: 29,
                weekday: 1,
                hour: 0,
                minute: 0,
                second: 0,
            }
        );

        // Advance 24 hours via PAL frames (50 frames/sec * 86400s) -> Mar 1, 1988
        rtc.advance_frames(50 * 86_400, MsxRegion::Pal);
        assert_eq!(
            rtc.datetime(),
            RtcDateTime {
                year: 1988,
                month: 3,
                day: 1,
                weekday: 2,
                hour: 0,
                minute: 0,
                second: 0,
            }
        );
    }

    #[test]
    fn rtc_register_blocks_sram_and_savestate() {
        let mut rtc = RtcRp5c01::new();

        // Select Block 2 with Timer Enable = 1 (0x0A)
        rtc.write_address(0x0D);
        rtc.write_data(0x0A);
        assert_eq!(rtc.active_block(), 2);

        // Write SRAM nibbles in Block 2
        for i in 0..13u8 {
            rtc.write_address(i);
            rtc.write_data((i + 3) & 0x0F);
        }
        // Switch to Block 3 (0x0B) and write distinct nibbles
        rtc.write_address(0x0D);
        rtc.write_data(0x0B);
        for i in 0..13u8 {
            rtc.write_address(i);
            rtc.write_data((15 - i) & 0x0F);
        }

        // Verify soft reset preserves SRAM blocks 2 & 3
        rtc.reset(false);
        rtc.write_address(0x0D);
        rtc.write_data(0x0A);
        for i in 0..13u8 {
            rtc.write_address(i);
            assert_eq!(rtc.read_data(), (i + 3) & 0x0F);
        }
        rtc.write_address(0x0D);
        rtc.write_data(0x0B);
        for i in 0..13u8 {
            rtc.write_address(i);
            assert_eq!(rtc.read_data(), (15 - i) & 0x0F);
        }

        // Disable timer (TE = 0) and confirm frames do not advance clock
        let before = rtc.datetime();
        rtc.write_address(0x0D);
        rtc.write_data(0x00);
        rtc.advance_frames(600, MsxRegion::Ntsc);
        assert_eq!(rtc.datetime(), before);

        let encoded = postcard::to_allocvec(&rtc).expect("serialize RTC");
        let decoded: RtcRp5c01 = postcard::from_bytes(&encoded).expect("deserialize RTC");
        assert_eq!(decoded, rtc);
    }

    #[test]
    fn rtc_12h_am_pm_rollover() {
        let mut rtc = RtcRp5c01::new();
        // Switch Block 1 reg 0x0A to 0 (12-hour mode)
        rtc.write_address(0x0D);
        rtc.write_data(0x09); // Block 1, TE=1
        rtc.write_address(0x0A);
        rtc.write_data(0x00);
        assert!(!rtc.is_24h_mode());

        rtc.set_datetime(RtcDateTime {
            year: 1989,
            month: 6,
            day: 15,
            weekday: 4,
            hour: 11,
            minute: 59,
            second: 59,
        });
        rtc.advance_seconds(1);
        assert_eq!(rtc.datetime().hour, 12);
        assert_eq!(rtc.datetime().day, 15);

        rtc.advance_seconds(12 * 3600);
        assert_eq!(rtc.datetime().hour, 0);
        assert_eq!(rtc.datetime().day, 16);
    }
}
