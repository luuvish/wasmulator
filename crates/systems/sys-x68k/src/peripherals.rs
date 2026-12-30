// SPDX-License-Identifier: MIT
//! Clean-room Sharp X68000 / X68030 peripheral controllers:
//! - **RP5C15 RTC** (`$E8A000..$E8A01F`): deterministic BCD calendar/clock + alarm bank
//! - **i8255 PPI** (`$E9A000..$E9A007`): 2P Atari/6-button/CyberStick joypads + ADPCM pan/clock
//! - **Z8530 SCC** (`$E98000..$E98007`): 2-button Bus Mouse 3-byte packet protocol + RS-232C
//! - **System Port** (`$E8E000..$E8E00F`): Contrast, SRAM write-unlock (`$31`), Wait/Model ID
//! - **Area Set** (`$E86001`), **Printer** (`$E8C000`), **I/O Interrupt Controller** (`$E9C000`)
//! - **16 KiB Battery SRAM** (`$ED0000..$ED3FFF`) with clean-room X68000 configuration defaults.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, pointer_flags, InputFrame};

use crate::profile::{X68kJoypadMode, X68kProfile, X68K_SRAM_BYTES};

// =============================================================================
// Ricoh RP5C15 Real-Time Clock (`$E8A000..$E8A01F`, odd addresses)
// =============================================================================

/// Clean-room deterministic Ricoh RP5C15 RTC (`$E8A000..$E8A01F`).
///
/// Advances strictly from emulated 4.000 MHz peripheral clock cycles (zero host wall-clock
/// reads) so SaveState, Rewind, and CLI↔WASM runs stay 100% bit-exact deterministic while
/// still exercising real 1 Hz / 16 Hz oscillator ticks (verified by `buffis/x68k-testipl`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rp5c15Rtc {
    /// Bank 0 clock registers (`0..13`: sec1, sec10, min1, min10, hr1, hr10, dow, d1, d10, m1, m10, y1, y10).
    pub bank0: [u8; 13],
    /// Bank 1 alarm/timer registers (`0..13`: clkout, adjust, al_min1, al_min10, al_hr1, al_hr10, al_dow, al_d1, al_d10, ..., 12/24, leap).
    pub bank1: [u8; 13],
    /// Register `$0D` Mode (`bit 3 = timer enable`, `bit 2 = alarm enable`, `bit 0 = bank select`).
    pub mode: u8,
    /// Register `$0E` Test register.
    pub test: u8,
    /// Register `$0F` Reset register (`bit 3 = 1 Hz pulse mask`, `bit 2 = 16 Hz pulse mask`).
    pub reset_reg: u8,
    /// Cycle accumulator in 4.000 MHz ticks (`250_000` ticks = 1/16 second).
    pub sub_accum: u32,
    /// 16 Hz phase counter (`0..15`, rolls over once per second).
    pub tick_16hz: u8,
}

impl Default for Rp5c15Rtc {
    fn default() -> Self {
        Self::new()
    }
}

impl Rp5c15Rtc {
    /// Deterministic clean-room initial date: 1991-05-16 (Thu) 12:00:00 (24-hour mode).
    pub const fn new() -> Self {
        let mut bank0 = [0u8; 13];
        bank0[4] = 2; // hour ones = 2
        bank0[5] = 1; // hour tens = 1 (12:00:00)
        bank0[6] = 4; // Thursday
        bank0[7] = 6; // day ones = 6
        bank0[8] = 1; // day tens = 1 (16th)
        bank0[9] = 5; // month ones = 5 (May)
        bank0[10] = 0;
        bank0[11] = 1; // year ones = 1 (1980 + 11 = 1991)
        bank0[12] = 1; // year tens = 1

        let mut bank1 = [0u8; 13];
        bank1[10] = 1; // 24-hour mode
        bank1[11] = 3; // leap year counter (1991 % 4 == 3)

        Self {
            bank0,
            bank1,
            mode: 0x08, // Timer enabled, Bank 0
            test: 0,
            reset_reg: 0,
            sub_accum: 0,
            tick_16hz: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Advances the deterministic 16 Hz / 1 Hz oscillator by `periph_cycles` (4 MHz ticks).
    pub fn step_cycles(&mut self, periph_cycles: u32) {
        if (self.mode & 0x08) == 0 {
            return;
        }
        // 4,000,000 Hz / 16 Hz = 250,000 ticks per 1/16 second
        self.sub_accum = self.sub_accum.wrapping_add(periph_cycles);
        while self.sub_accum >= 250_000 {
            self.sub_accum -= 250_000;
            self.tick_16hz = (self.tick_16hz + 1) & 0x0F;
            if self.tick_16hz == 0 {
                self.increment_second();
            }
        }
    }

    fn increment_second(&mut self) {
        self.bank0[0] += 1;
        if self.bank0[0] < 10 {
            return;
        }
        self.bank0[0] = 0;
        self.bank0[1] += 1;
        if self.bank0[1] < 6 {
            return;
        }
        self.bank0[1] = 0;
        self.bank0[2] += 1;
        if self.bank0[2] < 10 {
            return;
        }
        self.bank0[2] = 0;
        self.bank0[3] += 1;
        if self.bank0[3] < 6 {
            return;
        }
        self.bank0[3] = 0;
        let hour = self.bank0[5] * 10 + self.bank0[4] + 1;
        if hour < 24 {
            self.bank0[4] = hour % 10;
            self.bank0[5] = hour / 10;
            return;
        }
        self.bank0[4] = 0;
        self.bank0[5] = 0;
        self.bank0[6] = (self.bank0[6] + 1) % 7;
        let day = self.bank0[8] * 10 + self.bank0[7] + 1;
        let month = self.bank0[10] * 10 + self.bank0[9];
        let max_day = match month {
            2 => {
                if (self.bank1[11] & 0x03) == 0 {
                    29
                } else {
                    28
                }
            }
            4 | 6 | 9 | 11 => 30,
            _ => 31,
        };
        if day <= max_day {
            self.bank0[7] = day % 10;
            self.bank0[8] = day / 10;
            return;
        }
        self.bank0[7] = 1;
        self.bank0[8] = 0;
        let next_month = month + 1;
        if next_month <= 12 {
            self.bank0[9] = next_month % 10;
            self.bank0[10] = next_month / 10;
            return;
        }
        self.bank0[9] = 1;
        self.bank0[10] = 0;
        let year = (self.bank0[12] * 10 + self.bank0[11] + 1) % 100;
        self.bank0[11] = year % 10;
        self.bank0[12] = year / 10;
        self.bank1[11] = (self.bank1[11] + 1) & 0x03;
    }

    /// Reads an RP5C15 register (`reg = (addr >> 1) & 0x0F`, low 4 bits valid).
    #[inline]
    pub const fn read_reg(&self, reg: u8) -> u8 {
        match reg & 0x0F {
            r @ 0..=12 => {
                let raw = if (self.mode & 0x01) == 0 {
                    self.bank0[r as usize]
                } else {
                    self.bank1[r as usize]
                };
                raw & 0x0F
            }
            13 => self.mode & 0x0F,
            14 => self.test & 0x0F,
            15 => self.reset_reg & 0x0F,
            _ => 0x0F,
        }
    }

    /// Writes an RP5C15 register (`reg = (addr >> 1) & 0x0F`).
    pub fn write_reg(&mut self, reg: u8, val: u8) {
        let nibble = val & 0x0F;
        match reg & 0x0F {
            r @ 0..=12 => {
                if (self.mode & 0x01) == 0 {
                    let mask = match r {
                        1 | 3 => 0x07,
                        5 | 8 => 0x03,
                        6 => 0x07,
                        10 => 0x01,
                        _ => 0x0F,
                    };
                    self.bank0[r as usize] = nibble & mask;
                } else {
                    // Bank 1 writable registers
                    let mask = match r {
                        0 | 1 | 9 | 12 => 0x00, // unused / read-only in bank 1
                        3 => 0x07,
                        5 | 8 => 0x03,
                        6 => 0x07,
                        10 => 0x01,
                        11 => 0x03,
                        _ => 0x0F,
                    };
                    if mask != 0 {
                        self.bank1[r as usize] = nibble & mask;
                    }
                }
            }
            13 => self.mode = nibble & 0x0D, // bit 1 unused (always 0)
            14 => self.test = nibble,
            15 => {
                self.reset_reg = nibble & 0x0C;
                if (nibble & 0x02) != 0 {
                    // Reset 16 Hz divider
                    self.sub_accum = 0;
                    self.tick_16hz = 0;
                }
            }
            _ => {}
        }
    }

    /// Returns current date packed for IOCS `_BINDATEGET` (`(year<<9) | (month<<5) | day`).
    pub const fn iocs_bindate(&self) -> u32 {
        let year = (self.bank0[12] as u32) * 10 + (self.bank0[11] as u32);
        let month = (self.bank0[10] as u32) * 10 + (self.bank0[9] as u32);
        let day = (self.bank0[8] as u32) * 10 + (self.bank0[7] as u32);
        let dow = (self.bank0[6] as u32) & 0x07;
        (dow << 16) | (year << 9) | (month << 5) | day
    }

    /// Returns current time packed for IOCS `_TIMEGET` (`(hour<<16) | (min<<8) | sec` in BCD).
    pub const fn iocs_time_bcd(&self) -> u32 {
        let hr = ((self.bank0[5] as u32) << 4) | (self.bank0[4] as u32);
        let mn = ((self.bank0[3] as u32) << 4) | (self.bank0[2] as u32);
        let sc = ((self.bank0[1] as u32) << 4) | (self.bank0[0] as u32);
        (hr << 16) | (mn << 8) | sc
    }
}

// =============================================================================
// Intel i8255 PPI (`$E9A000..$E9A007`): 2P Joypads + ADPCM Clock/Pan
// =============================================================================

/// Clean-room Intel i8255 PPI for X68000 joypads (`Port A/B`) and ADPCM control (`Port C`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct I8255Ppi {
    pub port_a_out: u8,
    pub port_b_out: u8,
    pub port_c: u8,
    pub ctrl: u8,
    pub joypad_mode: X68kJoypadMode,
    /// Raw 32-bit host `InputFrame.pad_buttons[0..2]`.
    pub pad_buttons: [u32; 2],
    /// Raw analog axes `[LX, LY, RX, RY]` for CyberStick support.
    pub pad_axes: [[i16; 4]; 2],
    /// 6-button / Mega Drive strobe counter per port.
    pub strobe_phase: [u8; 2],
    pub prev_strobe: [bool; 2],
}

impl Default for I8255Ppi {
    fn default() -> Self {
        Self::new()
    }
}

impl I8255Ppi {
    pub const fn new() -> Self {
        Self {
            port_a_out: 0xFF,
            port_b_out: 0xFF,
            port_c: 0x0B, // ADPCM muted/default until programmed
            ctrl: 0x92,   // Mode 0: Port A input, Port B input, Port C output
            joypad_mode: X68kJoypadMode::SixButton,
            pad_buttons: [0; 2],
            pad_axes: [[0; 4]; 2],
            strobe_phase: [0; 2],
            prev_strobe: [false; 2],
        }
    }

    pub fn reset(&mut self) {
        let mode = self.joypad_mode;
        *self = Self::new();
        self.joypad_mode = mode;
    }

    #[inline]
    pub fn update_from_input_frame(&mut self, frame: &InputFrame) {
        self.pad_buttons[0] = frame.pad_buttons[0];
        self.pad_buttons[1] = frame.pad_buttons[1];
        self.pad_axes[0] = [
            frame.pad_axes[0][0],
            frame.pad_axes[0][1],
            frame.pad_axes[0][2],
            frame.pad_axes[0][3],
        ];
        self.pad_axes[1] = [
            frame.pad_axes[1][0],
            frame.pad_axes[1][1],
            frame.pad_axes[1][2],
            frame.pad_axes[1][3],
        ];
    }

    /// Reads active-low X68000 joypad byte for `port` (`0` = P1 Port A, `1` = P2 Port B).
    ///
    /// Standard X68000 Atari/MSX/6-button pinout (active-low, `0 = pressed`):
    /// - Bit 0: Up
    /// - Bit 1: Down
    /// - Bit 2: Left
    /// - Bit 3: Right
    /// - Bit 4: Fixed `1` (or CyberStick Ack)
    /// - Bit 5: Trigger A (`button_bits::A`)
    /// - Bit 6: Trigger B (`button_bits::B`)
    /// - Bit 7: Fixed `1`
    pub fn read_joypad(&self, port: usize) -> u8 {
        let p = self.pad_buttons[port.min(1)];
        let strobe_high = ((self.port_c >> (4 + port.min(1))) & 1) != 0;
        let mut val = 0xFFu8;

        if matches!(self.joypad_mode, X68kJoypadMode::SixButton)
            && !strobe_high
            && self.strobe_phase[port.min(1)] >= 2
        {
            // Extended 6-button phase (X, Y, Z/L, Mode) when strobe low after handshake
            if (p & button_bits::X) != 0 {
                val &= !(1 << 0);
            }
            if (p & button_bits::Y) != 0 {
                val &= !(1 << 1);
            }
            if (p & button_bits::L) != 0 {
                val &= !(1 << 2);
            }
            if (p & button_bits::MODE) != 0 {
                val &= !(1 << 3);
            }
            if (p & button_bits::START) != 0 {
                val &= !(1 << 5);
            }
            if (p & button_bits::R) != 0 {
                val &= !(1 << 6);
            }
            return val;
        }

        if (p & button_bits::UP) != 0 {
            val &= !(1 << 0);
        }
        if (p & button_bits::DOWN) != 0 {
            val &= !(1 << 1);
        }
        if (p & button_bits::LEFT) != 0 {
            val &= !(1 << 2);
        }
        if (p & button_bits::RIGHT) != 0 {
            val &= !(1 << 3);
        }
        if (p & button_bits::A) != 0 {
            val &= !(1 << 5);
        }
        if (p & button_bits::B) != 0 {
            val &= !(1 << 6);
        }
        val
    }

    #[inline]
    pub fn read_reg(&self, reg: u8) -> u8 {
        match reg & 0x03 {
            0 => {
                if (self.ctrl & 0x10) != 0 {
                    self.read_joypad(0)
                } else {
                    self.port_a_out
                }
            }
            1 => {
                if (self.ctrl & 0x02) != 0 {
                    self.read_joypad(1)
                } else {
                    self.port_b_out
                }
            }
            2 => self.port_c,
            _ => self.ctrl,
        }
    }

    /// Writes an i8255 PPI register (`reg = (addr >> 1) & 0x03`).
    /// Returns `Some(new_port_c)` whenever Port C changed (so bus updates MSM6258 clock/pan).
    pub fn write_reg(&mut self, reg: u8, val: u8) -> Option<u8> {
        match reg & 0x03 {
            0 => {
                self.port_a_out = val;
                None
            }
            1 => {
                self.port_b_out = val;
                None
            }
            2 => {
                self.port_c = val;
                self.update_strobes();
                Some(self.port_c)
            }
            _ => {
                if (val & 0x80) == 0 {
                    // Single-bit Set/Reset (BSR) on Port C!
                    let bit = (val >> 1) & 0x07;
                    if (val & 0x01) != 0 {
                        self.port_c |= 1u8 << bit;
                    } else {
                        self.port_c &= !(1u8 << bit);
                    }
                    self.update_strobes();
                    Some(self.port_c)
                } else {
                    self.ctrl = val;
                    None
                }
            }
        }
    }

    fn update_strobes(&mut self) {
        for port in 0..2 {
            let s = ((self.port_c >> (4 + port)) & 1) != 0;
            if s != self.prev_strobe[port] {
                self.prev_strobe[port] = s;
                if !s {
                    self.strobe_phase[port] = (self.strobe_phase[port] + 1) & 0x03;
                }
            }
        }
    }
}

// =============================================================================
// Zilog Z8530 SCC (`$E98000..$E98007`): Bus Mouse (Ch B) + RS-232C Serial (Ch A)
// =============================================================================

/// Clean-room Zilog Z8530 SCC supporting X68000 3-byte Bus Mouse packets on Channel B.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Z8530Scc {
    /// Channel write registers (`[0] = Ch A`, `[1] = Ch B`).
    pub wr: [[u8; 16]; 2],
    /// Selected register pointer (`0..=15`) per channel.
    pub reg_ptr: [u8; 2],
    /// Mouse 3-byte packet FIFO (`[status, dx, dy]`) on Channel B.
    pub mouse_fifo: [u8; 8],
    pub mouse_head: u8,
    pub mouse_len: u8,
    /// Accumulated relative host pointer deltas & button state.
    pub pointer_active: bool,
    pub accum_dx: i32,
    pub accum_dy: i32,
    pub buttons: u8,
    /// Pending SCC IRQ flag (Level 5).
    pub irq_pending: bool,
}

impl Default for Z8530Scc {
    fn default() -> Self {
        Self::new()
    }
}

impl Z8530Scc {
    pub const fn new() -> Self {
        Self {
            wr: [[0; 16]; 2],
            reg_ptr: [0; 2],
            mouse_fifo: [0; 8],
            mouse_head: 0,
            mouse_len: 0,
            pointer_active: false,
            accum_dx: 0,
            accum_dy: 0,
            buttons: 0,
            irq_pending: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Updates accumulated relative mouse motion & buttons from `InputFrame`.
    #[inline]
    pub fn update_from_input_frame(&mut self, frame: &InputFrame) {
        let active = (frame.pointer_flags & pointer_flags::ACTIVE) != 0;
        self.pointer_active = active;
        if active {
            self.accum_dx = self
                .accum_dx
                .saturating_add(i32::from(frame.pointer_x))
                .clamp(-4096, 4096);
            self.accum_dy = self
                .accum_dy
                .saturating_add(i32::from(frame.pointer_y))
                .clamp(-4096, 4096);
            self.buttons = frame.pointer_buttons & 0x03;
        } else {
            self.buttons = 0;
        }
    }

    /// Consumes accumulated delta and returns `(dx_i8, dy_i8, left, right)` for IOCS `_MS_GETDT`.
    pub fn take_mouse_delta(&mut self) -> (i8, i8, bool, bool) {
        let dx = self.accum_dx.clamp(-127, 127) as i8;
        let dy = self.accum_dy.clamp(-127, 127) as i8;
        self.accum_dx -= i32::from(dx);
        self.accum_dy -= i32::from(dy);
        let left = (self.buttons & 0x01) != 0;
        let right = (self.buttons & 0x02) != 0;
        (dx, dy, left, right)
    }

    /// Latches a 3-byte Sharp X68000 mouse packet into Channel B RX FIFO when RTS is strobed.
    fn trigger_mouse_packet(&mut self) {
        let raw_dx = self.accum_dx;
        let raw_dy = self.accum_dy;
        let dx = raw_dx.clamp(-127, 127) as i8;
        let dy = raw_dy.clamp(-127, 127) as i8;
        self.accum_dx -= i32::from(dx);
        self.accum_dy -= i32::from(dy);

        let mut status = self.buttons & 0x03; // bit 0 = Left, bit 1 = Right
        if dx < 0 {
            status |= 0x10;
        }
        if dy < 0 {
            status |= 0x20;
        }
        if raw_dx.abs() > 127 {
            status |= 0x40;
        }
        if raw_dy.abs() > 127 {
            status |= 0x80;
        }

        self.mouse_head = 0;
        self.mouse_len = 3;
        self.mouse_fifo[0] = status;
        self.mouse_fifo[1] = dx as u8;
        self.mouse_fifo[2] = dy as u8;

        // Assert Ch B RX IRQ if WR9 Master Int Enable (bit 3) and Ch B WR1 RX Int Enable set.
        if (self.wr[0][9] & 0x08) != 0 && (self.wr[1][1] & 0x18) != 0 {
            self.irq_pending = true;
        }
    }

    /// Reads SCC register (`reg = (addr >> 1) & 0x03`: `0=ChB Ctrl, 1=ChB Data, 2=ChA Ctrl, 3=ChA Data`).
    pub fn read_reg(&mut self, reg: u8) -> u8 {
        match reg & 0x03 {
            0 => self.read_ctrl(1),
            1 => self.read_data(1),
            2 => self.read_ctrl(0),
            _ => self.read_data(0),
        }
    }

    /// Writes SCC register (`reg = (addr >> 1) & 0x03`).
    pub fn write_reg(&mut self, reg: u8, val: u8) {
        match reg & 0x03 {
            0 => self.write_ctrl(1, val),
            1 => self.write_data(1, val),
            2 => self.write_ctrl(0, val),
            _ => self.write_data(0, val),
        }
    }

    fn read_ctrl(&mut self, ch: usize) -> u8 {
        let ptr = self.reg_ptr[ch];
        self.reg_ptr[ch] = 0;
        match ptr {
            0 => {
                // RR0: bit 2 = TX Buffer Empty (always 1), bit 0 = RX Char Available
                let rx_avail = if ch == 1 && self.mouse_len > 0 { 1 } else { 0 };
                0x04 | rx_avail
            }
            1 => 0x01, // RR1: All Sent
            2 => {
                // RR2: Interrupt vector (Ch B adds status bits)
                let base = self.wr[0][2];
                if ch == 1 {
                    if self.mouse_len > 0 {
                        (base & 0xF1) | 0x04
                    } else {
                        (base & 0xF1) | 0x06
                    }
                } else {
                    base
                }
            }
            3 if ch == 0 && self.irq_pending => 0x04, // RR3: Ch B RX Interrupt Pending (Ch A only)
            _ => 0x00,
        }
    }

    fn read_data(&mut self, ch: usize) -> u8 {
        if ch == 1 && self.mouse_len > 0 {
            let b = self.mouse_fifo[usize::from(self.mouse_head)];
            self.mouse_head = (self.mouse_head + 1) & 0x07;
            self.mouse_len -= 1;
            if self.mouse_len == 0 {
                self.irq_pending = false;
            }
            b
        } else {
            0x00
        }
    }

    fn write_ctrl(&mut self, ch: usize, val: u8) {
        let ptr = self.reg_ptr[ch];
        if ptr == 0 {
            let cmd = (val >> 3) & 0x07;
            if cmd == 7 {
                // Reset Highest IUS
                self.irq_pending = false;
            }
            self.reg_ptr[ch] = val & 0x07;
            if (val & 0x38) == 0x08 {
                // Point High command adds 8 to next register pointer
                self.reg_ptr[ch] |= 0x08;
            }
            self.wr[ch][0] = val;
        } else {
            let prev = self.wr[ch][usize::from(ptr)];
            self.wr[ch][usize::from(ptr)] = val;
            self.reg_ptr[ch] = 0;

            if ptr == 9 {
                // WR9 is shared between Ch A & Ch B
                self.wr[0][9] = val;
                self.wr[1][9] = val;
                if (val & 0xC0) != 0 {
                    // Hardware/Channel reset
                    self.irq_pending = false;
                    self.mouse_len = 0;
                    self.mouse_head = 0;
                }
            } else if ptr == 2 {
                // WR2 interrupt vector is shared
                self.wr[0][2] = val;
                self.wr[1][2] = val;
            } else if ch == 1 && ptr == 5 {
                // X68000 mouse polls via Ch B WR5 bit 1 (RTS) high->low edge!
                let prev_rts = (prev & 0x02) != 0;
                let curr_rts = (val & 0x02) != 0;
                if prev_rts && !curr_rts {
                    self.trigger_mouse_packet();
                }
            }
        }
    }

    fn write_data(&mut self, _ch: usize, _val: u8) {
        // Serial TX accepted cleanly.
    }

    #[inline]
    pub const fn irq_active(&self) -> bool {
        self.irq_pending
    }

    pub fn acknowledge_irq(&mut self) -> Option<u8> {
        if !self.irq_pending {
            return None;
        }
        self.irq_pending = false;
        Some((self.wr[0][2] & 0xF1) | 0x04)
    }
}

// =============================================================================
// I/O Interrupt Controller (`$E9C000..$E9C003`, IRQ Level 1)
// =============================================================================

/// Sharp X68000 I/O Interrupt Controller (`$E9C001` status/enable, `$E9C003` vector base).
///
/// Hardware bit mapping on `$E9C001`:
/// - Read bits `7..4` (Status): bit 7 = FDC, bit 6 = FDD, bit 5 = Printer, bit 4 = HDD/SASI.
/// - Write bits `3..0` (Enable): bit 3 = HDD/SASI, bit 2 = FDC, bit 1 = FDD, bit 0 = Printer.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IoInterruptController {
    /// Enable mask in bits `3..0`: bit 3 = HDD/SASI, bit 2 = FDC, bit 1 = FDD, bit 0 = Printer.
    pub enable: u8,
    /// Active IRQ source flags in bits `7..4`: bit 7 = FDC, bit 6 = FDD, bit 5 = Printer, bit 4 = HDD/SASI.
    pub status: u8,
    /// Vector base register (`$E9C003`, upper 6 bits `vector & 0xFC`).
    pub vector_base: u8,
}

impl IoInterruptController {
    pub const SRC_FDC: u8 = 0x80;
    pub const SRC_FDD: u8 = 0x40;
    pub const SRC_PRINTER: u8 = 0x20;
    pub const SRC_HDD: u8 = 0x10;

    pub const EN_HDD: u8 = 0x08;
    pub const EN_FDC: u8 = 0x04;
    pub const EN_FDD: u8 = 0x02;
    pub const EN_PRINTER: u8 = 0x01;

    pub const fn new() -> Self {
        Self {
            enable: 0x00,
            status: 0x00,
            vector_base: 0x60,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub fn set_source(&mut self, mask: u8, active: bool) {
        if active {
            self.status |= mask & 0xF0;
        } else {
            self.status &= !(mask & 0xF0);
        }
    }

    #[inline]
    pub const fn read_status(&self) -> u8 {
        (self.status & 0xF0) | (self.enable & 0x0F)
    }

    #[inline]
    pub fn write_enable(&mut self, val: u8) {
        self.enable = val & 0x0F;
    }

    #[inline]
    pub const fn irq_active(&self) -> bool {
        ((self.status & Self::SRC_FDC) != 0 && (self.enable & Self::EN_FDC) != 0)
            || ((self.status & Self::SRC_FDD) != 0 && (self.enable & Self::EN_FDD) != 0)
            || ((self.status & Self::SRC_HDD) != 0 && (self.enable & Self::EN_HDD) != 0)
            || ((self.status & Self::SRC_PRINTER) != 0 && (self.enable & Self::EN_PRINTER) != 0)
    }

    pub fn acknowledge_irq(&mut self) -> Option<u8> {
        let base = self.vector_base & 0xFC;
        if (self.status & Self::SRC_FDC) != 0 && (self.enable & Self::EN_FDC) != 0 {
            self.status &= !Self::SRC_FDC;
            Some(base)
        } else if (self.status & Self::SRC_FDD) != 0 && (self.enable & Self::EN_FDD) != 0 {
            self.status &= !Self::SRC_FDD;
            Some(base | 1)
        } else if (self.status & Self::SRC_HDD) != 0 && (self.enable & Self::EN_HDD) != 0 {
            self.status &= !Self::SRC_HDD;
            Some(base | 2)
        } else if (self.status & Self::SRC_PRINTER) != 0 && (self.enable & Self::EN_PRINTER) != 0 {
            self.status &= !Self::SRC_PRINTER;
            Some(base | 3)
        } else {
            None
        }
    }
}

// =============================================================================
// System Port (`$E8E000..$E8E00F`) & 16 KiB Battery SRAM (`$ED0000..$ED3FFF`)
// =============================================================================

/// Sharp X68000 System Port (`$E8E000..$E8E00F`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemPort {
    pub contrast: u8,
    pub display_ctrl: u8,
    pub color_image_ctrl: u8,
    pub nmi_ctrl: u8,
    /// Write `0x31` to `$E8E00D` to unlock writes to 16 KiB battery SRAM (`$ED0000..$ED3FFF`).
    pub sram_write_key: u8,
    pub power_ctrl: u8,
}

impl Default for SystemPort {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemPort {
    pub const fn new() -> Self {
        Self {
            contrast: 0x0F,
            display_ctrl: 0x00,
            color_image_ctrl: 0x00,
            nmi_ctrl: 0x00,
            sram_write_key: 0x00,
            power_ctrl: 0x00,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub const fn sram_writable(&self) -> bool {
        self.sram_write_key == 0x31
    }

    #[inline]
    pub const fn read8(&self, offset: u8, profile: X68kProfile) -> u8 {
        match offset & 0x0F {
            0x01 => self.contrast & 0x0F,
            0x03 => self.display_ctrl,
            0x05 => self.color_image_ctrl,
            0x07 => self.nmi_ctrl | 0x08, // bit 3 = keyboard physically connected
            // $E8E00B: Hardware clock / model ID register
            // $FF = 10 MHz (Ace/Expert), $FE = 16 MHz (XVI), $DC = X68030
            0x0B => match profile {
                X68kProfile::X68000Ace => 0xFF,
                X68kProfile::X68000Xvi => 0xFE,
                X68kProfile::X68030 => 0xDC,
            },
            0x0D => self.sram_write_key,
            0x0F => self.power_ctrl,
            _ => 0xFF,
        }
    }

    #[inline]
    pub fn write8(&mut self, offset: u8, val: u8) {
        match offset & 0x0F {
            0x01 => self.contrast = val & 0x0F,
            0x03 => self.display_ctrl = val,
            0x05 => self.color_image_ctrl = val,
            0x07 => self.nmi_ctrl = val,
            0x0D => self.sram_write_key = val,
            0x0F => self.power_ctrl = val,
            _ => {}
        }
    }
}

/// Initializes a 16 KiB battery SRAM buffer with valid clean-room Sharp X68000 settings
/// matching `main_ram_bytes` (so `testipl` SRAM signature & Main RAM size checks pass).
pub fn init_default_sram(main_ram_bytes: usize) -> Vec<u8> {
    let mut sram = vec![0u8; X68K_SRAM_BYTES];
    // $ED0000..$ED0007: Standard Sharp X68000 SRAM signature ("Ｘ68000W" in Shift-JIS + ASCII)
    sram[0x00..0x08].copy_from_slice(&[0x82, 0x77, b'6', b'8', b'0', b'0', b'0', b'W']);
    // $ED0008..$ED000B: Main RAM byte size (big-endian u32)
    let ram_be = (main_ram_bytes as u32).to_be_bytes();
    sram[0x08..0x0C].copy_from_slice(&ram_be);
    // $ED000C..$ED000F: ROM boot address ($00000000)
    // $ED0010..$ED0013: SRAM boot address ($00000000)
    // $ED0014..$ED0017: Alarm time ($00000000)
    // $ED0018..$ED0019: Boot device ($0000 = STD)
    // $ED001A..$ED001B: RS-232C config ($4E07)
    sram[0x1A] = 0x4E;
    sram[0x1B] = 0x07;
    // $ED001C: Keyboard LED ($00)
    // $ED001D: Alarm on/off ($00)
    // $ED0028: Display contrast ($0F = max brightness)
    sram[0x28] = 0x0F;
    // $ED0029: FDD eject disable ($00)
    // $ED002A..$ED002B: Keyboard repeat start/interval ($03, $02)
    sram[0x2A] = 0x03;
    sram[0x2B] = 0x02;
    // $ED002C: SRAM usage ($00 = unused)
    // $ED002E..$ED0039: Default Text Palette (0=Black, 1=Cyan, 2=Yellow, 3=White, 4-7, 8-15)
    sram[0x2E..0x30].copy_from_slice(&0x0000u16.to_be_bytes());
    sram[0x30..0x32].copy_from_slice(&0xF83Eu16.to_be_bytes());
    sram[0x32..0x34].copy_from_slice(&0xFFC0u16.to_be_bytes());
    sram[0x34..0x36].copy_from_slice(&0xFFFEu16.to_be_bytes());
    sram[0x36..0x38].copy_from_slice(&0xDE6Cu16.to_be_bytes());
    sram[0x38..0x3A].copy_from_slice(&0x4022u16.to_be_bytes());
    // $ED003A..$ED003B: Keyboard repeat delay/speed ($03, $02)
    sram[0x3A] = 0x03;
    sram[0x3B] = 0x02;
    // $ED005A: SASI HDD unit count (`Hd-max`, updated to 1 when HDD0 is mounted)
    sram[0x5A] = 0x00;
    sram
}

/// Updates the Main RAM byte-size field (`$ED0008..$ED000B`) inside an existing 16 KiB SRAM buffer.
#[inline]
pub fn sync_sram_ram_size(sram: &mut [u8], main_ram_bytes: usize) {
    if sram.len() >= 0x0C {
        sram[0x08..0x0C].copy_from_slice(&(main_ram_bytes as u32).to_be_bytes());
    }
}
