// SPDX-License-Identifier: MIT
//! Complete clean-room IBM PC/AT motherboard chipset (`#![forbid(unsafe_code)]`):
//! - Dual Intel 8259A PIC (Master `$20/$21` IRQ 0..7, Slave `$A0/$A1` IRQ 8..15, cascade IRQ 2)
//! - Intel 8253/8254 PIT (`$40..=$43` @ 1.193182 MHz: Ch0 IRQ 0, Ch1 refresh, Ch2 PC Speaker)
//! - Dual Intel 8237A DMA (DMA1 8-bit Ch 0..3 `$00..=$0F`, DMA2 16-bit Ch 4..7 `$C0..=$DF`,
//!   plus 24-bit ISA page registers `$80..=$8F`)
//! - Motorola MC146818 CMOS/RTC (`$70/$71`, 128 B NVRAM + deterministic calendar/clock)
//! - Intel 8042 PS/2 Keyboard & Mouse Controller + i8255 PPI (`$60..=$64`) + Fast A20 (`$92`)
//!   matching `apps/web/src/input/dos-keyboard.ts` 16×8 Set 1 matrix 1:1
//! - Dual NS16550A UART (COM1 `$3F8..=$3FF` w/ Microsoft 3-byte Serial Mouse, COM2 `$2F8..=$2FF`)
//! - 2-Player Analog/Digital IBM Gameport (`$201`, 4 axes + 4 buttons).

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, InputFrame};

use crate::profile::{DosProfile, DOS_PIT_CLOCK_HZ};

// ============================================================================
// Dual Intel 8259A Programmable Interrupt Controller (PIC)
// ============================================================================

/// Standard IBM PC/AT ISA IRQ lines (`0..7` Master, `8..15` Slave cascaded on Master IRQ 2).
pub mod irq {
    pub const PIT: u8 = 0;
    pub const KEYBOARD: u8 = 1;
    pub const CASCADE: u8 = 2;
    pub const COM2: u8 = 3;
    pub const COM1: u8 = 4;
    pub const SB16: u8 = 5;
    pub const FDC: u8 = 6;
    pub const LPT1: u8 = 7;
    pub const RTC: u8 = 8;
    pub const PS2_MOUSE: u8 = 12;
    pub const IDE_PRIMARY: u8 = 14;
    pub const IDE_SECONDARY: u8 = 15;
}

/// Single Intel 8259A PIC chip state.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pic8259 {
    pub irr: u8,
    pub isr: u8,
    pub imr: u8,
    pub vector_base: u8,
    pub icw_step: u8,
    pub icw1: u8,
    pub icw3: u8,
    pub icw4: u8,
    pub read_isr: bool,
    pub auto_eoi: bool,
}

impl Pic8259 {
    pub const fn new(vector_base: u8, default_imr: u8) -> Self {
        Self {
            irr: 0,
            isr: 0,
            imr: default_imr,
            vector_base,
            icw_step: 0,
            icw1: 0x11,
            icw3: 0,
            icw4: 0x01,
            read_isr: false,
            auto_eoi: false,
        }
    }

    #[inline]
    pub fn raise(&mut self, line: u8) {
        self.irr |= 1u8 << (line & 7);
    }

    #[inline]
    pub fn lower(&mut self, line: u8) {
        self.irr &= !(1u8 << (line & 7));
    }

    #[inline]
    pub fn pending_line(&self) -> Option<u8> {
        let pending = self.irr & !self.imr;
        if pending == 0 {
            return None;
        }
        let highest_pending = pending.trailing_zeros() as u8;
        if self.isr != 0 {
            let highest_in_service = self.isr.trailing_zeros() as u8;
            if highest_pending >= highest_in_service {
                return None;
            }
        }
        Some(highest_pending)
    }

    #[inline]
    pub fn ack_line(&mut self, line: u8) -> u8 {
        let bit = 1u8 << (line & 7);
        self.irr &= !bit;
        if !self.auto_eoi {
            self.isr |= bit;
        }
        (self.vector_base & 0xF8) | (line & 7)
    }

    #[inline]
    pub fn read_cmd(&self) -> u8 {
        if self.read_isr {
            self.isr
        } else {
            self.irr
        }
    }

    #[inline]
    pub fn read_data(&self) -> u8 {
        self.imr
    }

    pub fn write_cmd(&mut self, val: u8) {
        if (val & 0x10) != 0 {
            self.icw1 = val;
            self.icw_step = 1;
            self.imr = 0;
            self.isr = 0;
            self.irr = 0;
            self.read_isr = false;
            self.auto_eoi = false;
        } else if (val & 0x08) == 0 {
            // OCW2
            match (val >> 5) & 7 {
                1 => {
                    if self.isr != 0 {
                        let bit = 1u8 << self.isr.trailing_zeros();
                        self.isr &= !bit;
                    }
                }
                3 => {
                    self.isr &= !(1u8 << (val & 7));
                }
                _ => {}
            }
        } else if (val & 0x02) != 0 {
            // OCW3
            self.read_isr = (val & 0x01) != 0;
        }
    }

    pub fn write_data(&mut self, val: u8) {
        match self.icw_step {
            0 => self.imr = val,
            1 => {
                self.vector_base = val & 0xF8;
                if (self.icw1 & 0x02) != 0 {
                    self.icw_step = if (self.icw1 & 0x01) != 0 { 3 } else { 0 };
                } else {
                    self.icw_step = 2;
                }
            }
            2 => {
                self.icw3 = val;
                self.icw_step = if (self.icw1 & 0x01) != 0 { 3 } else { 0 };
            }
            3 => {
                self.icw4 = val;
                self.auto_eoi = (val & 0x02) != 0;
                self.icw_step = 0;
            }
            _ => self.icw_step = 0,
        }
    }
}

/// IBM PC/AT Dual i8259A PIC (Master `$20/$21` base `0x08` + Slave `$A0/$A1` base `0x70`,
/// cascaded on Master IRQ 2).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualPic {
    pub master: Pic8259,
    pub slave: Pic8259,
}

impl Default for DualPic {
    fn default() -> Self {
        Self::new()
    }
}

impl DualPic {
    pub const fn new() -> Self {
        // Default PC/AT BIOS masks: Master unmasks IRQ 0 (PIT), 1 (KBD), 2 (Cascade), 4 (COM1),
        // 5 (SB16), 6 (FDC); Slave unmasks IRQ 8 (RTC), 12 (PS/2 Mouse), 14/15 (IDE).
        Self {
            master: Pic8259::new(0x08, 0x88),
            slave: Pic8259::new(0x70, 0x2E),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub fn raise_irq(&mut self, irq_num: u8) {
        if irq_num < 8 {
            self.master.raise(irq_num);
        } else if irq_num < 16 {
            self.slave.raise(irq_num - 8);
            self.sync_cascade();
        }
    }

    #[inline]
    pub fn lower_irq(&mut self, irq_num: u8) {
        if irq_num < 8 {
            self.master.lower(irq_num);
        } else if irq_num < 16 {
            self.slave.lower(irq_num - 8);
            self.sync_cascade();
        }
    }

    #[inline]
    fn sync_cascade(&mut self) {
        if self.slave.pending_line().is_some() {
            self.master.raise(irq::CASCADE);
        } else {
            self.master.lower(irq::CASCADE);
        }
    }

    pub fn ack_irq(&mut self) -> Option<u8> {
        self.sync_cascade();
        let line = self.master.pending_line()?;
        if line == irq::CASCADE {
            if let Some(sline) = self.slave.pending_line() {
                let _ = self.master.ack_line(irq::CASCADE);
                let vec = self.slave.ack_line(sline);
                self.sync_cascade();
                return Some(vec);
            }
            self.master.lower(irq::CASCADE);
            return None;
        }
        Some(self.master.ack_line(line))
    }

    pub fn write_master_cmd(&mut self, val: u8) {
        self.master.write_cmd(val);
        self.sync_cascade();
    }

    pub fn write_master_data(&mut self, val: u8) {
        self.master.write_data(val);
        self.sync_cascade();
    }

    pub fn write_slave_cmd(&mut self, val: u8) {
        self.slave.write_cmd(val);
        self.sync_cascade();
    }

    pub fn write_slave_data(&mut self, val: u8) {
        self.slave.write_data(val);
        self.sync_cascade();
    }
}

// ============================================================================
// Intel 8253/8254 Programmable Interval Timer (PIT) — Ports $40..=$43
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PitChannel {
    pub reload: u16,
    pub counter: u16,
    pub latched: u16,
    pub latched_valid: bool,
    pub status_latched: u8,
    pub status_valid: bool,
    pub mode: u8,
    pub access_mode: u8,
    pub bcd: bool,
    pub read_hi: bool,
    pub write_hi: bool,
    pub write_lo_buf: u8,
    pub output: bool,
    pub gate: bool,
    pub armed: bool,
    /// Read-Back status bit 6: `true` after control/count write until count loads into CE.
    #[serde(default)]
    pub null_count: bool,
    /// Pending initial count transfer from CR -> CE on next PIT clock pulse (Intel 8254).
    #[serde(default)]
    pub initial_load: bool,
    /// Mode 2/3 deferred reload pending until next terminal count.
    #[serde(default)]
    pub reload_pending: bool,
    /// Mode 0/1/4/5 one-shot terminal event already fired (counter continues free-running wrap).
    #[serde(default)]
    pub tc_fired: bool,
    /// Mode 3 odd-reload half-period tracking (`true` while in low half after falling edge).
    #[serde(default)]
    pub sq_low_half: bool,
    /// Mode 4/5 strobe low pulse active for 1 tick.
    #[serde(default)]
    pub strobe_low: bool,
}

impl Default for PitChannel {
    fn default() -> Self {
        Self::new(0, 3, true)
    }
}

impl PitChannel {
    pub const fn new(reload: u16, mode: u8, gate: bool) -> Self {
        Self {
            reload,
            counter: reload,
            latched: 0,
            latched_valid: false,
            status_latched: 0,
            status_valid: false,
            mode,
            access_mode: 3,
            bcd: false,
            read_hi: false,
            write_hi: false,
            write_lo_buf: 0,
            output: mode != 0,
            gate,
            armed: true,
            null_count: false,
            initial_load: false,
            reload_pending: false,
            tc_fired: false,
            sq_low_half: false,
            strobe_low: false,
        }
    }

    #[inline]
    pub const fn bcd_to_u32(val: u16) -> u32 {
        let d0 = (val & 0x000F) as u32;
        let d1 = ((val >> 4) & 0x000F) as u32;
        let d2 = ((val >> 8) & 0x000F) as u32;
        let d3 = ((val >> 12) & 0x000F) as u32;
        d3 * 1000 + d2 * 100 + d1 * 10 + d0
    }

    #[inline]
    pub const fn u32_to_bcd(val: u32) -> u16 {
        let v = val % 10_000;
        let d3 = (v / 1000) as u16;
        let d2 = ((v / 100) % 10) as u16;
        let d1 = ((v / 10) % 10) as u16;
        let d0 = (v % 10) as u16;
        (d3 << 12) | (d2 << 8) | (d1 << 4) | d0
    }

    #[inline]
    pub const fn effective_reload(&self) -> u32 {
        if self.bcd {
            if self.reload == 0 {
                10_000
            } else {
                let v = Self::bcd_to_u32(self.reload);
                if v == 0 {
                    10_000
                } else {
                    v
                }
            }
        } else if self.reload == 0 {
            65_536
        } else {
            self.reload as u32
        }
    }

    #[inline]
    const fn count_modulus(&self) -> u32 {
        if self.bcd {
            10_000
        } else {
            65_536
        }
    }

    #[inline]
    const fn decode_count(&self, raw: u16) -> u32 {
        if self.bcd {
            Self::bcd_to_u32(raw)
        } else {
            raw as u32
        }
    }

    #[inline]
    const fn encode_count(&self, val: u32) -> u16 {
        if self.bcd {
            Self::u32_to_bcd(val)
        } else {
            (val & 0xFFFF) as u16
        }
    }

    #[inline]
    pub const fn frequency_hz(&self) -> u32 {
        match DOS_PIT_CLOCK_HZ.checked_div(self.effective_reload()) {
            None => 18,
            Some(0) => 1,
            Some(f) => f,
        }
    }

    /// Updates the channel's GATE input pin (handling rising-edge triggers in Modes 1, 2, 3, 5).
    pub fn set_gate(&mut self, new_gate: bool) {
        let rising = !self.gate && new_gate;
        self.gate = new_gate;
        match self.mode {
            1 => {
                if rising {
                    self.counter = self.reload;
                    self.null_count = false;
                    self.initial_load = false;
                    self.reload_pending = false;
                    self.armed = true;
                    self.output = false;
                    self.tc_fired = false;
                }
            }
            2 | 3 => {
                if !new_gate {
                    self.output = true;
                } else if rising {
                    self.counter = self.reload;
                    self.null_count = false;
                    self.initial_load = false;
                    self.reload_pending = false;
                    self.armed = true;
                    self.sq_low_half = false;
                }
            }
            5 if rising => {
                self.counter = self.reload;
                self.null_count = false;
                self.initial_load = false;
                self.reload_pending = false;
                self.armed = true;
                self.output = true;
                self.tc_fired = false;
                self.strobe_low = false;
            }
            _ => {}
        }
    }

    pub fn read_data(&mut self) -> u8 {
        if self.status_valid {
            self.status_valid = false;
            return self.status_latched;
        }
        let val = if self.latched_valid {
            self.latched
        } else {
            self.counter
        };
        match self.access_mode {
            1 => {
                self.latched_valid = false;
                (val & 0xFF) as u8
            }
            2 => {
                self.latched_valid = false;
                (val >> 8) as u8
            }
            _ => {
                if !self.read_hi {
                    self.read_hi = true;
                    (val & 0xFF) as u8
                } else {
                    self.read_hi = false;
                    self.latched_valid = false;
                    (val >> 8) as u8
                }
            }
        }
    }

    fn finish_count_load(&mut self, new_reload: u16) {
        self.reload = new_reload;
        match self.mode {
            0 => {
                // Mode 0: OUT low immediately; CR -> CE loads on next clock pulse (NULL COUNT=1 until then)
                self.null_count = true;
                self.initial_load = true;
                self.reload_pending = false;
                self.armed = true;
                self.output = false;
                self.tc_fired = false;
            }
            1 => {
                // Mode 1: wait for GATE rising edge before loading CE & starting one-shot
                self.null_count = true;
                self.initial_load = false;
                self.reload_pending = true;
            }
            2 | 3 => {
                if !self.armed {
                    // Initial load after control word: CR -> CE transfers on next clock pulse
                    self.null_count = true;
                    self.initial_load = true;
                    self.reload_pending = false;
                    self.armed = true;
                    self.output = true;
                    self.sq_low_half = false;
                } else {
                    // Already running: defer reload until next terminal count!
                    self.reload_pending = true;
                    self.null_count = true;
                }
            }
            4 => {
                // Mode 4: software triggered strobe, CR -> CE transfers on next clock pulse
                self.null_count = true;
                self.initial_load = true;
                self.reload_pending = false;
                self.armed = true;
                self.output = true;
                self.tc_fired = false;
                self.strobe_low = false;
            }
            5 => {
                // Mode 5: hardware triggered strobe, wait for GATE rising edge
                self.null_count = true;
                self.initial_load = false;
                self.reload_pending = true;
            }
            _ => {
                self.counter = new_reload;
                self.null_count = false;
                self.initial_load = false;
                self.armed = true;
            }
        }
    }

    pub fn write_data(&mut self, val: u8) {
        match self.access_mode {
            1 => self.finish_count_load(u16::from(val)),
            2 => self.finish_count_load(u16::from(val) << 8),
            _ => {
                if !self.write_hi {
                    self.write_lo_buf = val;
                    self.write_hi = true;
                    // Mode 0: writing LSB stops counting immediately until MSB arrives
                    if self.mode == 0 {
                        self.armed = false;
                        self.output = false;
                        self.null_count = true;
                    }
                } else {
                    self.write_hi = false;
                    let reload = u16::from_le_bytes([self.write_lo_buf, val]);
                    self.finish_count_load(reload);
                }
            }
        }
    }

    fn latch_status(&mut self) {
        if !self.status_valid {
            let out_bit = if self.output { 0x80 } else { 0x00 };
            let null_bit = if self.null_count { 0x40 } else { 0x00 };
            self.status_latched = out_bit
                | null_bit
                | ((self.access_mode & 3) << 4)
                | ((self.mode & 7) << 1)
                | u8::from(self.bcd);
            self.status_valid = true;
        }
    }

    fn latch_count(&mut self) {
        if !self.latched_valid {
            self.latched = self.counter;
            self.latched_valid = true;
            self.read_hi = false;
        }
    }

    /// Estimates remaining PIT ticks until next rising edge / IRQ event on this channel.
    pub fn ticks_until_next_event(&self) -> u32 {
        let gate_ok = matches!(self.mode, 1 | 5) || self.gate;
        if !self.armed || !gate_ok {
            return u32::MAX;
        }
        let modulus = self.count_modulus();
        let cur_raw = self.decode_count(self.counter);
        let cur = if cur_raw == 0 { modulus } else { cur_raw };
        match self.mode {
            0 | 1 | 4 | 5 => {
                if self.tc_fired {
                    u32::MAX
                } else {
                    cur.max(1)
                }
            }
            2 => cur.max(1),
            3 => {
                // Mode 3 decrements by 2 per tick; rising edge happens at end of low half
                let cur_even = cur & !1;
                let half_ticks = (cur_even / 2).max(1);
                if self.sq_low_half {
                    half_ticks
                } else {
                    let period = self.effective_reload().max(2);
                    half_ticks.saturating_add((period / 2).max(1))
                }
            }
            _ => cur.max(1),
        }
    }

    /// Advances counter by `ticks` of 1.193182 MHz PIT clock. Returns `true` if a rising
    /// output/terminal event occurred (used to trigger IRQ 0 on Ch0).
    pub fn step_ticks(&mut self, mut ticks: u32) -> bool {
        let gate_ok = matches!(self.mode, 1 | 5) || self.gate;
        if ticks == 0 || !gate_ok || !self.armed {
            return false;
        }
        if self.initial_load {
            // Intel 8254: first clock pulse transfers CR -> CE and clears NULL COUNT (bit 6).
            self.counter = if self.mode == 3 {
                let eff = self.effective_reload();
                self.encode_count(eff & !1)
            } else {
                self.reload
            };
            self.initial_load = false;
            self.null_count = false;
            ticks -= 1;
            if ticks == 0 {
                return false;
            }
        }
        let modulus = self.count_modulus();
        match self.mode {
            0 | 1 => {
                // Mode 0 (Interrupt on TC) / Mode 1 (Hardware One-Shot):
                // Decrements by 1; on crossing 0 sets OUT=true once, then wraps 0 -> 0xFFFF (0x9999 BCD)
                // and continues counting free-running!
                let cur_raw = self.decode_count(self.counter);
                let dist_to_zero = if cur_raw == 0 { modulus } else { cur_raw };
                let mut fired = false;
                if !self.tc_fired && ticks >= dist_to_zero {
                    self.output = true;
                    self.tc_fired = true;
                    fired = true;
                }
                let next = (cur_raw + modulus - (ticks % modulus)) % modulus;
                self.counter = self.encode_count(next);
                fired
            }
            2 => {
                // Mode 2 (Rate Generator): counts down to 1, pulses low 1 tick, reloads at TC -> rising edge!
                let cur_raw = self.decode_count(self.counter);
                let cur = if cur_raw == 0 { modulus } else { cur_raw };
                if ticks < cur {
                    let next = cur - ticks;
                    self.counter = self.encode_count(next % modulus);
                    self.output = next != 1;
                    return false;
                }
                // Crossed TC at least once -> consume any deferred reload!
                self.null_count = false;
                self.reload_pending = false;
                let period = self.effective_reload().max(2);
                let rem = (ticks - cur) % period;
                let next = period - rem;
                self.counter = self.encode_count(next % modulus);
                self.output = next != 1;
                true
            }
            3 => {
                // Mode 3 (Square Wave Generator): decrements by 2 per PIT tick!
                // Full period = N ticks (high for ceil(N/2), low for floor(N/2)), rising edge on low->high.
                let mut rem = ticks;
                let mut rising = false;
                let mut cur_val = self.decode_count(self.counter);
                if cur_val == 0 {
                    cur_val = self.effective_reload();
                }

                // Fast-forward full periods if `rem` is large and no deferred reload pending
                let period = self.effective_reload().max(2);
                if !self.reload_pending && rem > period * 2 {
                    let skip_periods = (rem - period) / period;
                    rem -= skip_periods * period;
                    rising = true;
                }

                while rem > 0 {
                    let eff = self.effective_reload().max(2);
                    let cur_even = (cur_val & !1).max(2);
                    let half_ticks = if !self.sq_low_half && (eff & 1) != 0 {
                        // Odd N: high half is (N+1)/2 ticks (1 extra tick before toggling low)
                        (cur_even / 2) + 1
                    } else {
                        cur_even / 2
                    };
                    if rem < half_ticks {
                        let dec = rem * 2;
                        cur_val = cur_even.saturating_sub(dec);
                        rem = 0;
                    } else {
                        rem -= half_ticks;
                        self.sq_low_half = !self.sq_low_half;
                        self.output = !self.sq_low_half;
                        if !self.sq_low_half {
                            // Low -> High transition = rising edge (IRQ 0)!
                            rising = true;
                        }
                        // Reload on every half-period boundary (honors deferred reload!)
                        self.null_count = false;
                        self.reload_pending = false;
                        let new_eff = self.effective_reload().max(2);
                        cur_val = new_eff & !1;
                    }
                }
                self.counter = self.encode_count(cur_val % modulus);
                rising
            }
            4 | 5 => {
                // Mode 4 (Software Strobe) / Mode 5 (Hardware Strobe):
                // Counts down by 1; strobes OUT low for 1 tick at TC, then high, wrapping to 0xFFFF/0x9999!
                let cur_raw = self.decode_count(self.counter);
                let dist_to_zero = if cur_raw == 0 { modulus } else { cur_raw };
                let mut fired = false;
                if !self.tc_fired && ticks >= dist_to_zero {
                    self.tc_fired = true;
                    fired = true;
                    self.strobe_low = ticks == dist_to_zero;
                    self.output = !self.strobe_low;
                } else if self.strobe_low {
                    self.strobe_low = false;
                    self.output = true;
                }
                let next = (cur_raw + modulus - (ticks % modulus)) % modulus;
                self.counter = self.encode_count(next);
                fired
            }
            _ => false,
        }
    }
}

/// 3-channel Intel 8253/8254 PIT (`$40..=$43`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pit8254 {
    pub ch: [PitChannel; 3],
    pub cycle_accum: u64,
    pub refresh_toggle: bool,
    pub refresh_accum: u32,
}

impl Default for Pit8254 {
    fn default() -> Self {
        Self::new()
    }
}

impl Pit8254 {
    pub const fn new() -> Self {
        Self {
            ch: [
                PitChannel::new(0, 3, true),     // Ch0: 18.2065 Hz IRQ 0
                PitChannel::new(18, 2, true),    // Ch1: 15.08 µs DRAM refresh
                PitChannel::new(1193, 3, false), // Ch2: 1 kHz PC Speaker (gated off)
            ],
            cycle_accum: 0,
            refresh_toggle: false,
            refresh_accum: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn read_port(&mut self, port: u16) -> u8 {
        match port & 3 {
            0 => self.ch[0].read_data(),
            1 => self.ch[1].read_data(),
            2 => self.ch[2].read_data(),
            _ => 0xFF,
        }
    }

    pub fn write_port(&mut self, port: u16, val: u8) {
        match port & 3 {
            0 => self.ch[0].write_data(val),
            1 => self.ch[1].write_data(val),
            2 => self.ch[2].write_data(val),
            _ => {
                let sel = (val >> 6) & 3;
                if sel == 3 {
                    // 8254 Read-Back Command
                    let latch_count = (val & 0x20) == 0;
                    let latch_status = (val & 0x10) == 0;
                    for i in 0..3 {
                        if (val & (1u8 << (i + 1))) != 0 {
                            if latch_status {
                                self.ch[i].latch_status();
                            }
                            if latch_count {
                                self.ch[i].latch_count();
                            }
                        }
                    }
                    return;
                }
                let ch = &mut self.ch[usize::from(sel)];
                let access = (val >> 4) & 3;
                if access == 0 {
                    ch.latch_count();
                } else {
                    ch.access_mode = access;
                    let mut mode = (val >> 1) & 7;
                    if mode >= 6 {
                        mode -= 4;
                    }
                    ch.mode = mode;
                    ch.bcd = (val & 1) != 0;
                    ch.read_hi = false;
                    ch.write_hi = false;
                    ch.output = mode != 0;
                    ch.armed = false;
                    ch.null_count = true;
                    ch.reload_pending = false;
                    ch.tc_fired = false;
                    ch.sq_low_half = false;
                    ch.strobe_low = false;
                }
            }
        }
    }

    /// Returns an upper bound on CPU cycles until PIT Ch0 next triggers IRQ 0.
    pub fn cycles_until_ch0_irq(&self, cpu_clock_hz: u32) -> u32 {
        let ticks = self.ch[0].ticks_until_next_event();
        if ticks == u32::MAX || cpu_clock_hz == 0 {
            return u32::MAX;
        }
        let num = u64::from(ticks).saturating_mul(u64::from(cpu_clock_hz));
        let cyc = num.div_ceil(u64::from(DOS_PIT_CLOCK_HZ));
        cyc.min(u64::from(u32::MAX)) as u32
    }

    /// Steps PIT by `cpu_cycles` at `cpu_clock_hz`. Returns `true` if Ch0 fired IRQ 0.
    pub fn step_cpu_cycles(&mut self, cpu_cycles: u32, cpu_clock_hz: u32) -> bool {
        self.step_cpu_cycles_masked(cpu_cycles, cpu_clock_hz, 0)
    }

    /// Steps PIT by `cpu_cycles`, optionally skipping channel ticks for channels in `skip_mask`
    /// (used when a channel was freshly reloaded at the end of a CPU sub-slice).
    pub fn step_cpu_cycles_masked(
        &mut self,
        cpu_cycles: u32,
        cpu_clock_hz: u32,
        skip_mask: u8,
    ) -> bool {
        if cpu_cycles == 0 || cpu_clock_hz == 0 {
            return false;
        }
        let total = self.cycle_accum + u64::from(cpu_cycles) * u64::from(DOS_PIT_CLOCK_HZ);
        let ticks = (total / u64::from(cpu_clock_hz)) as u32;
        self.cycle_accum = total % u64::from(cpu_clock_hz);
        if ticks == 0 {
            return false;
        }

        let irq0 = if (skip_mask & 0x01) == 0 {
            self.ch[0].step_ticks(ticks)
        } else {
            false
        };
        if (skip_mask & 0x02) == 0 {
            let _ = self.ch[1].step_ticks(ticks);
        }
        if (skip_mask & 0x04) == 0 {
            let _ = self.ch[2].step_ticks(ticks);
        }

        self.refresh_accum = self.refresh_accum.wrapping_add(ticks);
        if self.refresh_accum >= 18 {
            let toggles = self.refresh_accum / 18;
            self.refresh_accum %= 18;
            if (toggles & 1) != 0 {
                self.refresh_toggle = !self.refresh_toggle;
            }
        }
        irq0
    }
}

// ============================================================================
// Dual Intel 8237A DMA Controller + 24-bit ISA Page Registers
// ============================================================================

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaChannel {
    pub base_addr: u16,
    pub cur_addr: u16,
    pub base_count: u16,
    pub cur_count: u16,
    pub page: u8,
    pub mode: u8,
    pub masked: bool,
    pub tc_reached: bool,
}

impl DmaChannel {
    #[inline]
    pub const fn transfer_type(&self) -> u8 {
        (self.mode >> 2) & 0x03
    }

    #[inline]
    pub const fn is_write_to_mem(&self) -> bool {
        self.transfer_type() == 1
    }

    #[inline]
    pub const fn is_read_from_mem(&self) -> bool {
        self.transfer_type() == 2
    }

    #[inline]
    pub const fn auto_init(&self) -> bool {
        (self.mode & 0x10) != 0
    }

    #[inline]
    pub const fn decrement(&self) -> bool {
        (self.mode & 0x20) != 0
    }

    /// Physical byte address for an 8-bit DMA1 channel (`0..3`).
    #[inline]
    pub const fn phys_addr_8bit(&self) -> u32 {
        ((self.page as u32) << 16) | (self.cur_addr as u32)
    }

    /// Physical byte address for a 16-bit DMA2 channel (`4..7`): page bits `7..1` + `cur_addr << 1`.
    #[inline]
    pub const fn phys_addr_16bit(&self) -> u32 {
        (((self.page & 0xFE) as u32) << 16) | ((self.cur_addr as u32) << 1)
    }

    /// Advances 1 transfer unit (1 byte on DMA1, 1 word on DMA2). Returns `true` on TC.
    #[inline]
    pub fn advance_one(&mut self) -> bool {
        if self.decrement() {
            self.cur_addr = self.cur_addr.wrapping_sub(1);
        } else {
            self.cur_addr = self.cur_addr.wrapping_add(1);
        }
        let (next_cnt, underflow) = self.cur_count.overflowing_sub(1);
        if underflow {
            self.tc_reached = true;
            if self.auto_init() {
                self.cur_addr = self.base_addr;
                self.cur_count = self.base_count;
            } else {
                self.cur_count = 0xFFFF;
                self.masked = true;
            }
            true
        } else {
            self.cur_count = next_cnt;
            false
        }
    }
}

/// Single 4-channel i8237A DMA controller (DMA1 for Ch 0..3 or DMA2 for Ch 4..7).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dma8237Controller {
    pub ch: [DmaChannel; 4],
    pub flip_flop: bool,
    pub status: u8,
    pub command: u8,
}

impl Default for Dma8237Controller {
    fn default() -> Self {
        Self::new()
    }
}

impl Dma8237Controller {
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        (self.command & 0x04) == 0
    }
    pub const fn new() -> Self {
        let mut ch = [DmaChannel {
            base_addr: 0,
            cur_addr: 0,
            base_count: 0,
            cur_count: 0,
            page: 0,
            mode: 0,
            masked: true,
            tc_reached: false,
        }; 4];
        ch[0].masked = false; // Ch0 (or Ch4 cascade) unmasked by default
        Self {
            ch,
            flip_flop: false,
            status: 0,
            command: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn read_reg(&mut self, reg: u8) -> u8 {
        match reg & 0x0F {
            0 | 2 | 4 | 6 => {
                let idx = usize::from((reg >> 1) & 3);
                let val = self.ch[idx].cur_addr;
                let hi = self.flip_flop;
                self.flip_flop = !self.flip_flop;
                if hi {
                    (val >> 8) as u8
                } else {
                    (val & 0xFF) as u8
                }
            }
            1 | 3 | 5 | 7 => {
                let idx = usize::from((reg >> 1) & 3);
                let val = self.ch[idx].cur_count;
                let hi = self.flip_flop;
                self.flip_flop = !self.flip_flop;
                if hi {
                    (val >> 8) as u8
                } else {
                    (val & 0xFF) as u8
                }
            }
            8 => {
                let st = self.status;
                self.status &= 0xF0;
                st
            }
            _ => 0xFF,
        }
    }

    pub fn write_reg(&mut self, reg: u8, val: u8) {
        match reg & 0x0F {
            0 | 2 | 4 | 6 => {
                let idx = usize::from((reg >> 1) & 3);
                if !self.flip_flop {
                    self.ch[idx].base_addr = (self.ch[idx].base_addr & 0xFF00) | u16::from(val);
                    self.ch[idx].cur_addr = self.ch[idx].base_addr;
                } else {
                    self.ch[idx].base_addr =
                        (self.ch[idx].base_addr & 0x00FF) | (u16::from(val) << 8);
                    self.ch[idx].cur_addr = self.ch[idx].base_addr;
                }
                self.flip_flop = !self.flip_flop;
            }
            1 | 3 | 5 | 7 => {
                let idx = usize::from((reg >> 1) & 3);
                if !self.flip_flop {
                    self.ch[idx].base_count = (self.ch[idx].base_count & 0xFF00) | u16::from(val);
                    self.ch[idx].cur_count = self.ch[idx].base_count;
                } else {
                    self.ch[idx].base_count =
                        (self.ch[idx].base_count & 0x00FF) | (u16::from(val) << 8);
                    self.ch[idx].cur_count = self.ch[idx].base_count;
                }
                self.flip_flop = !self.flip_flop;
                self.ch[idx].tc_reached = false;
            }
            8 => self.command = val,
            10 => {
                let idx = usize::from(val & 3);
                self.ch[idx].masked = (val & 4) != 0;
            }
            11 => {
                let idx = usize::from(val & 3);
                self.ch[idx].mode = val;
            }
            12 => self.flip_flop = false,
            13 => self.reset(),
            14 => {
                for ch in &mut self.ch {
                    ch.masked = false;
                }
            }
            15 => {
                for (i, ch) in self.ch.iter_mut().enumerate() {
                    ch.masked = (val & (1u8 << i)) != 0;
                }
            }
            _ => {}
        }
    }
}

/// Dual IBM PC/AT i8237A DMA subsystem + ISA 24-bit page registers (`$80..=$8F`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualDma {
    pub dma1: Dma8237Controller,
    pub dma2: Dma8237Controller,
    pub page_scratch: [u8; 16],
}

impl Default for DualDma {
    fn default() -> Self {
        Self::new()
    }
}

impl DualDma {
    pub const fn new() -> Self {
        Self {
            dma1: Dma8237Controller::new(),
            dma2: Dma8237Controller::new(),
            page_scratch: [0; 16],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn read_page(&self, port: u16) -> u8 {
        match port {
            0x87 => self.dma1.ch[0].page,
            0x83 => self.dma1.ch[1].page,
            0x81 => self.dma1.ch[2].page,
            0x82 => self.dma1.ch[3].page,
            0x8B => self.dma2.ch[1].page,
            0x89 => self.dma2.ch[2].page,
            0x8A => self.dma2.ch[3].page,
            0x80..=0x8F => self.page_scratch[usize::from(port - 0x80)],
            _ => 0xFF,
        }
    }

    pub fn write_page(&mut self, port: u16, val: u8) {
        if (0x80..=0x8F).contains(&port) {
            self.page_scratch[usize::from(port - 0x80)] = val;
        }
        match port {
            0x87 => self.dma1.ch[0].page = val,
            0x83 => self.dma1.ch[1].page = val,
            0x81 => self.dma1.ch[2].page = val,
            0x82 => self.dma1.ch[3].page = val,
            0x8B => self.dma2.ch[1].page = val,
            0x89 => self.dma2.ch[2].page = val,
            0x8A => self.dma2.ch[3].page = val,
            _ => {}
        }
    }
}

// ============================================================================
// Motorola MC146818 CMOS RAM & Deterministic Real-Time Clock ($70 / $71)
// ============================================================================

/// Deterministic MC146818 CMOS/RTC (no host wall clock -> 100% deterministic SaveStates/Movies).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CmosRtc {
    pub index: u8,
    pub nmi_disabled: bool,
    pub ram: Vec<u8>,
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub weekday: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub frame_accum: u32,
    #[serde(default)]
    pub periodic_accum: u64,
}

impl Default for CmosRtc {
    fn default() -> Self {
        Self::new(DosProfile::Pc386Dx, 16)
    }
}

impl CmosRtc {
    pub fn new(profile: DosProfile, ram_mb: u8) -> Self {
        let mut rtc = Self {
            index: 0,
            nmi_disabled: false,
            ram: vec![0u8; 128],
            year: 1994,
            month: 6,
            day: 15,
            weekday: 4, // Wednesday (1 = Sun)
            hour: 12,
            minute: 0,
            second: 0,
            frame_accum: 0,
            periodic_accum: 0,
        };
        rtc.init_defaults(profile, ram_mb);
        rtc
    }

    pub fn init_defaults(&mut self, profile: DosProfile, ram_mb: u8) {
        self.ram.fill(0);
        self.ram[0x0A] = 0x26; // Status A: 32.768 kHz, 1024 Hz periodic
        self.ram[0x0B] = 0x02; // Status B: 24-hour BCD mode
        self.ram[0x0C] = 0x00; // Status C
        self.ram[0x0D] = 0x80; // Status D: valid RAM & time (battery good)
        self.ram[0x10] = 0x44; // Floppy A & B: 1.44 MiB 3.5"
        self.ram[0x12] = 0xF0; // HDD C: extended type 47
        self.ram[0x14] = if matches!(profile, DosProfile::Pc386Dx) {
            0x07 // Floppy + FPU + VGA
        } else {
            0x05 // Floppy + video
        };
        // Conventional RAM = 640 KiB
        self.ram[0x15] = (640u16 & 0xFF) as u8;
        self.ram[0x16] = (640u16 >> 8) as u8;
        // Extended RAM above 1 MiB in KiB (clamped to 65535 KiB for standard AT CMOS)
        let ext_kb = (profile.ext_ram_bytes(ram_mb) / 1024).min(65_535) as u16;
        self.ram[0x17] = (ext_kb & 0xFF) as u8;
        self.ram[0x18] = (ext_kb >> 8) as u8;
        self.ram[0x30] = self.ram[0x17];
        self.ram[0x31] = self.ram[0x18];
        self.sync_time_to_ram();
        self.update_checksum();
    }

    pub fn update_memory_sizes(&mut self, profile: DosProfile, ram_mb: u8) {
        self.ram[0x14] = if matches!(profile, DosProfile::Pc386Dx) {
            0x07
        } else {
            0x05
        };
        let ext_kb = (profile.ext_ram_bytes(ram_mb) / 1024).min(65_535) as u16;
        self.ram[0x17] = (ext_kb & 0xFF) as u8;
        self.ram[0x18] = (ext_kb >> 8) as u8;
        self.ram[0x30] = self.ram[0x17];
        self.ram[0x31] = self.ram[0x18];
        self.update_checksum();
    }

    fn update_checksum(&mut self) {
        let mut sum = 0u16;
        for &b in &self.ram[0x10..=0x2D] {
            sum = sum.wrapping_add(u16::from(b));
        }
        self.ram[0x2E] = (sum >> 8) as u8;
        self.ram[0x2F] = (sum & 0xFF) as u8;
    }

    #[inline]
    fn encode_field(&self, v: u8) -> u8 {
        if (self.ram[0x0B] & 0x04) != 0 {
            v
        } else {
            to_bcd(v)
        }
    }

    #[inline]
    fn decode_field(&self, v: u8) -> u8 {
        if (self.ram[0x0B] & 0x04) != 0 {
            v
        } else {
            from_bcd(v)
        }
    }

    fn sync_time_to_ram(&mut self) {
        self.ram[0x00] = self.encode_field(self.second);
        self.ram[0x02] = self.encode_field(self.minute);
        self.ram[0x04] = if (self.ram[0x0B] & 0x02) != 0 {
            self.encode_field(self.hour)
        } else {
            let pm = self.hour >= 12;
            let h12 = match self.hour % 12 {
                0 => 12,
                h => h,
            };
            self.encode_field(h12) | if pm { 0x80 } else { 0x00 }
        };
        self.ram[0x06] = self.encode_field(self.weekday);
        self.ram[0x07] = self.encode_field(self.day);
        self.ram[0x08] = self.encode_field(self.month);
        self.ram[0x09] = self.encode_field((self.year % 100) as u8);
        self.ram[0x32] = to_bcd((self.year / 100) as u8);
    }

    /// Periodic interrupt frequency in Hz configured by Status Register A (`0x0A`) bits `3..0`.
    #[inline]
    pub fn periodic_rate_hz(&self) -> u32 {
        match self.ram[0x0A] & 0x0F {
            0 => 0,
            1 => 256,
            2 => 128,
            rs => 32_768u32 >> (rs - 1),
        }
    }

    /// Returns CPU cycles until next periodic IRQ 8 when `PIE` (`Reg B` bit 6) is enabled.
    pub fn cycles_until_periodic_irq(&self, cpu_clock_hz: u32) -> u32 {
        if (self.ram[0x0B] & 0x40) == 0 || cpu_clock_hz == 0 {
            return u32::MAX;
        }
        let rate = self.periodic_rate_hz();
        if rate == 0 {
            return u32::MAX;
        }
        let rem = u64::from(cpu_clock_hz).saturating_sub(self.periodic_accum);
        rem.div_ceil(u64::from(rate)).clamp(1, u64::from(u32::MAX)) as u32
    }

    /// Steps MC146818 periodic divider from CPU cycles; sets Reg C `PF` (`0x40`) and returns `true`
    /// (with `IRQF | PF = 0xC0`) when `PIE` (`Reg B` bit 6) is enabled to trigger IRQ 8.
    pub fn step_cpu_cycles(&mut self, cpu_cycles: u32, cpu_clock_hz: u32) -> bool {
        let rate = self.periodic_rate_hz();
        if rate == 0 || cpu_cycles == 0 || cpu_clock_hz == 0 {
            return false;
        }
        let total = self.periodic_accum + u64::from(cpu_cycles) * u64::from(rate);
        let ticks = total / u64::from(cpu_clock_hz);
        self.periodic_accum = total % u64::from(cpu_clock_hz);
        if ticks > 0 {
            self.ram[0x0C] |= 0x40; // PF
            if (self.ram[0x0B] & 0x40) != 0 {
                self.ram[0x0C] |= 0x80; // IRQF | PF = 0xC0
                return true;
            }
        }
        false
    }

    /// Advances deterministic clock by 1 video frame (`fps` frames per second).
    pub fn tick_frame(&mut self, fps: u32) {
        if (self.ram[0x0B] & 0x80) != 0 {
            return; // SET bit freezes RTC updates
        }
        self.frame_accum = self.frame_accum.wrapping_add(1);
        if self.frame_accum < fps.max(1) {
            return;
        }
        self.frame_accum = 0;
        self.second += 1;
        if self.second >= 60 {
            self.second = 0;
            self.minute += 1;
            if self.minute >= 60 {
                self.minute = 0;
                self.hour += 1;
                if self.hour >= 24 {
                    self.hour = 0;
                    self.weekday = (self.weekday % 7) + 1;
                    self.day += 1;
                    let dim = days_in_month(self.year, self.month);
                    if self.day > dim {
                        self.day = 1;
                        self.month += 1;
                        if self.month > 12 {
                            self.month = 1;
                            self.year = self.year.wrapping_add(1);
                        }
                    }
                }
            }
        }
        self.ram[0x0C] |= 0x10; // UF
        if (self.ram[0x0B] & 0x10) != 0 {
            self.ram[0x0C] |= 0x80; // IRQF
        }
        self.sync_time_to_ram();
    }

    pub fn write_index(&mut self, val: u8) {
        self.nmi_disabled = (val & 0x80) != 0;
        self.index = val & 0x7F;
    }

    pub fn read_data(&mut self) -> u8 {
        let idx = usize::from(self.index & 0x7F);
        let val = self.ram[idx];
        if idx == 0x0C {
            self.ram[0x0C] = 0;
        }
        val
    }

    pub fn write_data(&mut self, val: u8) {
        let idx = usize::from(self.index & 0x7F);
        if idx == 0x0C || idx == 0x0D {
            return;
        }
        self.ram[idx] = val;
        match idx {
            0x00 => self.second = self.decode_field(val).min(59),
            0x02 => self.minute = self.decode_field(val).min(59),
            0x04 => {
                if (self.ram[0x0B] & 0x02) != 0 {
                    self.hour = self.decode_field(val).min(23);
                } else {
                    let pm = (val & 0x80) != 0;
                    let h12 = self.decode_field(val & 0x7F).clamp(1, 12);
                    self.hour = match (pm, h12) {
                        (false, 12) => 0,
                        (false, h) => h,
                        (true, 12) => 12,
                        (true, h) => h + 12,
                    };
                }
            }
            0x06 => self.weekday = self.decode_field(val).clamp(1, 7),
            0x07 => self.day = self.decode_field(val).clamp(1, 31),
            0x08 => self.month = self.decode_field(val).clamp(1, 12),
            0x09 => {
                let cen = (self.year / 100) * 100;
                self.year = cen + u16::from(self.decode_field(val).min(99));
            }
            0x0B => {
                // Live resync time registers when BCD/Binary or 12/24-hr mode changes
                self.sync_time_to_ram();
            }
            0x32 => {
                let yr = self.year % 100;
                self.year = u16::from(from_bcd(val).clamp(19, 21)) * 100 + yr;
            }
            _ => {}
        }
    }
}

#[inline]
pub const fn to_bcd(v: u8) -> u8 {
    ((v / 10) << 4) | (v % 10)
}

#[inline]
pub const fn from_bcd(v: u8) -> u8 {
    (v >> 4).saturating_mul(10).saturating_add(v & 0x0F)
}

const fn days_in_month(year: u16, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400) {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

// ============================================================================
// Intel 8042 PS/2 Keyboard & Aux Mouse + i8255 PPI ($60..=$64)
// ============================================================================

/// Translates our 16×8 matrix slot (`0x01..=0x7F`, matching `apps/web/src/input/dos-keyboard.ts`)
/// into `(is_extended_e0, set1_make_code)`.
#[inline]
pub const fn matrix_slot_to_set1(slot: u8) -> (bool, u8) {
    match slot {
        0x60 => (true, 0x48), // ArrowUp
        0x61 => (true, 0x50), // ArrowDown
        0x62 => (true, 0x4B), // ArrowLeft
        0x63 => (true, 0x4D), // ArrowRight
        0x64 => (true, 0x52), // Insert
        0x65 => (true, 0x53), // Delete
        0x66 => (true, 0x47), // Home
        0x67 => (true, 0x4F), // End
        0x68 => (true, 0x49), // PageUp
        0x69 => (true, 0x51), // PageDown
        0x6A => (true, 0x1C), // NumpadEnter
        0x6B => (true, 0x35), // NumpadDivide
        0x6C => (true, 0x1D), // ControlRight
        0x6D => (true, 0x38), // AltRight
        0x6E => (true, 0x37), // PrintScreen
        0x6F => (true, 0x46), // Pause/Break
        other => (false, other & 0x7F),
    }
}

/// Converts a Set 1 scan code + shift state to an ASCII character for HLE `INT 09h`/`INT 16h`.
pub const fn set1_to_ascii(sc: u8, shift: bool, ctrl: bool, extended: bool) -> u8 {
    if extended {
        return match sc {
            0x1C => 0x0D, // KP Enter
            0x35 => b'/', // KP Div
            _ => 0x00,
        };
    }
    let ch = match (sc, shift) {
        (0x01, _) => 0x1B, // Esc
        (0x02, false) => b'1',
        (0x02, true) => b'!',
        (0x03, false) => b'2',
        (0x03, true) => b'@',
        (0x04, false) => b'3',
        (0x04, true) => b'#',
        (0x05, false) => b'4',
        (0x05, true) => b'$',
        (0x06, false) => b'5',
        (0x06, true) => b'%',
        (0x07, false) => b'6',
        (0x07, true) => b'^',
        (0x08, false) => b'7',
        (0x08, true) => b'&',
        (0x09, false) => b'8',
        (0x09, true) => b'*',
        (0x0A, false) => b'9',
        (0x0A, true) => b'(',
        (0x0B, false) => b'0',
        (0x0B, true) => b')',
        (0x0C, false) => b'-',
        (0x0C, true) => b'_',
        (0x0D, false) => b'=',
        (0x0D, true) => b'+',
        (0x0E, _) => 0x08, // Backspace
        (0x0F, _) => 0x09, // Tab
        (0x10, s) => {
            if s {
                b'Q'
            } else {
                b'q'
            }
        }
        (0x11, s) => {
            if s {
                b'W'
            } else {
                b'w'
            }
        }
        (0x12, s) => {
            if s {
                b'E'
            } else {
                b'e'
            }
        }
        (0x13, s) => {
            if s {
                b'R'
            } else {
                b'r'
            }
        }
        (0x14, s) => {
            if s {
                b'T'
            } else {
                b't'
            }
        }
        (0x15, s) => {
            if s {
                b'Y'
            } else {
                b'y'
            }
        }
        (0x16, s) => {
            if s {
                b'U'
            } else {
                b'u'
            }
        }
        (0x17, s) => {
            if s {
                b'I'
            } else {
                b'i'
            }
        }
        (0x18, s) => {
            if s {
                b'O'
            } else {
                b'o'
            }
        }
        (0x19, s) => {
            if s {
                b'P'
            } else {
                b'p'
            }
        }
        (0x1A, false) => b'[',
        (0x1A, true) => b'{',
        (0x1B, false) => b']',
        (0x1B, true) => b'}',
        (0x1C, _) => 0x0D, // Enter
        (0x1E, s) => {
            if s {
                b'A'
            } else {
                b'a'
            }
        }
        (0x1F, s) => {
            if s {
                b'S'
            } else {
                b's'
            }
        }
        (0x20, s) => {
            if s {
                b'D'
            } else {
                b'd'
            }
        }
        (0x21, s) => {
            if s {
                b'F'
            } else {
                b'f'
            }
        }
        (0x22, s) => {
            if s {
                b'G'
            } else {
                b'g'
            }
        }
        (0x23, s) => {
            if s {
                b'H'
            } else {
                b'h'
            }
        }
        (0x24, s) => {
            if s {
                b'J'
            } else {
                b'j'
            }
        }
        (0x25, s) => {
            if s {
                b'K'
            } else {
                b'k'
            }
        }
        (0x26, s) => {
            if s {
                b'L'
            } else {
                b'l'
            }
        }
        (0x27, false) => b';',
        (0x27, true) => b':',
        (0x28, false) => b'\'',
        (0x28, true) => b'"',
        (0x29, false) => b'`',
        (0x29, true) => b'~',
        (0x2B, false) => b'\\',
        (0x2B, true) => b'|',
        (0x2C, s) => {
            if s {
                b'Z'
            } else {
                b'z'
            }
        }
        (0x2D, s) => {
            if s {
                b'X'
            } else {
                b'x'
            }
        }
        (0x2E, s) => {
            if s {
                b'C'
            } else {
                b'c'
            }
        }
        (0x2F, s) => {
            if s {
                b'V'
            } else {
                b'v'
            }
        }
        (0x30, s) => {
            if s {
                b'B'
            } else {
                b'b'
            }
        }
        (0x31, s) => {
            if s {
                b'N'
            } else {
                b'n'
            }
        }
        (0x32, s) => {
            if s {
                b'M'
            } else {
                b'm'
            }
        }
        (0x33, false) => b',',
        (0x33, true) => b'<',
        (0x34, false) => b'.',
        (0x34, true) => b'>',
        (0x35, false) => b'/',
        (0x35, true) => b'?',
        (0x37, _) => b'*',
        (0x39, _) => b' ',
        (0x4A, _) => b'-',
        (0x4E, _) => b'+',
        _ => 0x00,
    };
    if ctrl && ch.is_ascii_alphabetic() {
        (ch.to_ascii_uppercase() - b'A') + 1
    } else {
        ch
    }
}

/// Full Set 1 scan code to ASCII translation honoring Shift, Ctrl, Alt, Caps Lock, and Num Lock.
pub const fn set1_to_ascii_full(
    sc: u8,
    shift: bool,
    ctrl: bool,
    alt: bool,
    caps_lock: bool,
    num_lock: bool,
    extended: bool,
) -> u8 {
    if alt {
        return 0x00;
    }
    if !extended {
        if !ctrl && (num_lock ^ shift) {
            let np = match sc {
                0x47 => b'7',
                0x48 => b'8',
                0x49 => b'9',
                0x4B => b'4',
                0x4C => b'5',
                0x4D => b'6',
                0x4F => b'1',
                0x50 => b'2',
                0x51 => b'3',
                0x52 => b'0',
                0x53 => b'.',
                _ => 0,
            };
            if np != 0 {
                return np;
            }
        }
        let is_letter = matches!(sc, 0x10..=0x19 | 0x1E..=0x26 | 0x2C..=0x32);
        let eff_shift = if is_letter { shift ^ caps_lock } else { shift };
        return set1_to_ascii(sc, eff_shift, ctrl, false);
    }
    set1_to_ascii(sc, shift, ctrl, true)
}

/// Output queue entry in i8042 (`data`, `is_aux_mouse`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct I8042Byte {
    pub data: u8,
    pub aux: bool,
}

/// Intel 8042 PS/2 Keyboard + Mouse Controller & i8255 PPI (`$60..=$64`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct I8042Controller {
    pub prev_matrix: [u8; 16],
    pub cur_matrix: [u8; 16],
    pub queue: VecDeque<I8042Byte>,
    pub last_data: u8,
    pub last_is_aux: bool,
    pub cmd_byte: u8,
    pub pending_cmd: u8,
    pub ps2_mouse_enabled: bool,
    pub ps2_mouse_reporting: bool,
    pub ps2_expect_arg: u8,
    pub kbd_expect_arg: u8,
    pub ppi_port_b: u8,
    pub shift_flags: u16,
    /// Pending BIOS key words `(scan << 8) | ascii` for HLE `INT 16h`.
    pub bios_key_fifo: VecDeque<u16>,
    /// Mouse cumulative state shared with HLE `INT 33h`.
    pub mouse_x: i32,
    pub mouse_y: i32,
    pub mouse_min_x: i32,
    pub mouse_max_x: i32,
    pub mouse_min_y: i32,
    pub mouse_max_y: i32,
    pub mouse_mickeys_x: i32,
    pub mouse_mickeys_y: i32,
    pub mouse_buttons: u8,
    pub mouse_prev_buttons: u8,
    pub mouse_press_count: [u16; 3],
    pub mouse_release_count: [u16; 3],
    pub mouse_last_press_pos: [(i32, i32); 3],
    pub mouse_last_release_pos: [(i32, i32); 3],
    pub mouse_visible_count: i16,
}

impl Default for I8042Controller {
    fn default() -> Self {
        Self::new()
    }
}

impl I8042Controller {
    pub fn new() -> Self {
        Self {
            prev_matrix: [0; 16],
            cur_matrix: [0; 16],
            queue: VecDeque::with_capacity(64),
            last_data: 0,
            last_is_aux: false,
            cmd_byte: 0x45, // IRQ1 enabled, SysFlag, XLAT Set 1
            pending_cmd: 0,
            ps2_mouse_enabled: true,
            ps2_mouse_reporting: false,
            ps2_expect_arg: 0,
            kbd_expect_arg: 0,
            ppi_port_b: 0x00,
            shift_flags: 0,
            bios_key_fifo: VecDeque::with_capacity(32),
            mouse_x: 320,
            mouse_y: 100,
            mouse_min_x: 0,
            mouse_max_x: 639,
            mouse_min_y: 0,
            mouse_max_y: 199,
            mouse_mickeys_x: 0,
            mouse_mickeys_y: 0,
            mouse_buttons: 0,
            mouse_prev_buttons: 0,
            mouse_press_count: [0; 3],
            mouse_release_count: [0; 3],
            mouse_last_press_pos: [(0, 0); 3],
            mouse_last_release_pos: [(0, 0); 3],
            mouse_visible_count: -1,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn reset_mouse_driver(&mut self) {
        self.mouse_x = 320;
        self.mouse_y = 100;
        self.mouse_min_x = 0;
        self.mouse_max_x = 639;
        self.mouse_min_y = 0;
        self.mouse_max_y = 199;
        self.mouse_mickeys_x = 0;
        self.mouse_mickeys_y = 0;
        self.mouse_press_count = [0; 3];
        self.mouse_release_count = [0; 3];
        self.mouse_visible_count = -1;
    }

    fn push_byte(&mut self, data: u8, aux: bool) {
        if self.queue.len() < 128 {
            self.queue.push_back(I8042Byte { data, aux });
        }
    }

    /// Applies 16×8 keyboard matrix from `InputFrame`. Returns `true` if IRQ 1 should fire.
    pub fn apply_keyboard_matrix(&mut self, matrix: [u8; 16]) -> bool {
        self.cur_matrix = matrix;
        // Update BIOS shift flags from live matrix
        let lshift = (matrix[0x2A >> 3] & (1 << (0x2A & 7))) != 0;
        let rshift = (matrix[0x36 >> 3] & (1 << (0x36 & 7))) != 0;
        let lctrl = (matrix[0x1D >> 3] & (1 << (0x1D & 7))) != 0;
        let rctrl = (matrix[0x6C >> 3] & (1 << (0x6C & 7))) != 0;
        let lalt = (matrix[0x38 >> 3] & (1 << (0x38 & 7))) != 0;
        let ralt = (matrix[0x6D >> 3] & (1 << (0x6D & 7))) != 0;
        let mut flags = self.shift_flags & 0x00F0; // keep lock toggles
        if rshift {
            flags |= 0x0001;
        }
        if lshift {
            flags |= 0x0002;
        }
        if lctrl || rctrl {
            flags |= 0x0004;
        }
        if lalt || ralt {
            flags |= 0x0008;
        }
        if lctrl {
            flags |= 0x0100;
        }
        if lalt {
            flags |= 0x0200;
        }
        self.shift_flags = flags;

        let mut pushed_any = false;
        for (row, &cur_byte) in matrix.iter().enumerate() {
            let diff = cur_byte ^ self.prev_matrix[row];
            if diff == 0 {
                continue;
            }
            for col in 0..8usize {
                let bit = 1u8 << col;
                if (diff & bit) == 0 {
                    continue;
                }
                let slot = ((row << 3) | col) as u8;
                if slot == 0 {
                    continue;
                }
                let pressed = (cur_byte & bit) != 0;
                let (ext, sc) = matrix_slot_to_set1(slot);
                if ext {
                    self.push_byte(0xE0, false);
                }
                self.push_byte(if pressed { sc } else { sc | 0x80 }, false);
                pushed_any = true;

                if pressed {
                    if sc == 0x3A {
                        self.shift_flags ^= 0x0040; // Caps Lock
                    } else if sc == 0x45 {
                        self.shift_flags ^= 0x0020; // Num Lock
                    } else if sc == 0x46 {
                        self.shift_flags ^= 0x0010; // Scroll Lock
                    }
                    let caps_lock = (self.shift_flags & 0x0040) != 0;
                    let num_lock = (self.shift_flags & 0x0020) != 0;
                    let ascii = set1_to_ascii_full(
                        sc,
                        lshift || rshift,
                        lctrl || rctrl,
                        lalt || ralt,
                        caps_lock,
                        num_lock,
                        ext,
                    );
                    let is_modifier = matches!(sc, 0x2A | 0x36 | 0x1D | 0x38 | 0x3A | 0x45 | 0x46);
                    if !is_modifier && self.bios_key_fifo.len() < 32 {
                        let word = (u16::from(sc) << 8) | u16::from(ascii);
                        self.bios_key_fifo.push_back(word);
                    }
                }
            }
        }
        self.prev_matrix = matrix;
        pushed_any && (self.cmd_byte & 0x01) != 0
    }

    /// Applies mouse motion & button deltas from `InputFrame`. Returns `true` if PS/2 IRQ 12 fires.
    pub fn apply_mouse_input(&mut self, input: &InputFrame) -> bool {
        let dx = i32::from(input.pointer_x);
        let dy = i32::from(input.pointer_y);
        let btns = input.pointer_buttons & 0x07;

        self.mouse_mickeys_x = self.mouse_mickeys_x.saturating_add(dx);
        self.mouse_mickeys_y = self.mouse_mickeys_y.saturating_add(dy);
        self.mouse_x = (self.mouse_x + dx).clamp(self.mouse_min_x, self.mouse_max_x);
        self.mouse_y = (self.mouse_y + dy).clamp(self.mouse_min_y, self.mouse_max_y);

        for b in 0..3usize {
            let mask = 1u8 << b;
            let was = (self.mouse_prev_buttons & mask) != 0;
            let now = (btns & mask) != 0;
            if now && !was {
                self.mouse_press_count[b] = self.mouse_press_count[b].saturating_add(1);
                self.mouse_last_press_pos[b] = (self.mouse_x, self.mouse_y);
            } else if !now && was {
                self.mouse_release_count[b] = self.mouse_release_count[b].saturating_add(1);
                self.mouse_last_release_pos[b] = (self.mouse_x, self.mouse_y);
            }
        }
        let changed = dx != 0 || dy != 0 || btns != self.mouse_prev_buttons;
        self.mouse_prev_buttons = btns;
        self.mouse_buttons = btns;

        if changed && self.ps2_mouse_enabled && self.ps2_mouse_reporting {
            let ps2_dx = dx.clamp(-127, 127);
            let ps2_dy = (-dy).clamp(-127, 127); // PS/2 Y is up-positive
            let mut b0 = 0x08 | (btns & 0x07);
            if ps2_dx < 0 {
                b0 |= 0x10;
            }
            if ps2_dy < 0 {
                b0 |= 0x20;
            }
            self.push_byte(b0, true);
            self.push_byte((ps2_dx as i8) as u8, true);
            self.push_byte((ps2_dy as i8) as u8, true);
            return (self.cmd_byte & 0x02) != 0;
        }
        false
    }

    pub fn read_status(&self) -> u8 {
        let mut st = 0x14u8; // keyboard unlocked + self-test passed
        if let Some(front) = self.queue.front() {
            st |= 0x01; // OBF
            if front.aux {
                st |= 0x20; // MOBF
            }
        }
        st
    }

    pub fn read_data(&mut self) -> u8 {
        if let Some(front) = self.queue.pop_front() {
            self.last_data = front.data;
            self.last_is_aux = front.aux;
        }
        self.last_data
    }

    /// Returns the next IRQ line (`irq::KEYBOARD` or `irq::PS2_MOUSE`) that should be re-asserted
    /// when additional bytes remain queued in the i8042 output buffer after reading `$60`.
    #[inline]
    pub fn next_irq_after_read(&self) -> Option<u8> {
        let front = self.queue.front()?;
        if front.aux {
            if (self.cmd_byte & 0x02) != 0 {
                Some(irq::PS2_MOUSE)
            } else {
                None
            }
        } else if (self.cmd_byte & 0x01) != 0 {
            Some(irq::KEYBOARD)
        } else {
            None
        }
    }

    pub fn write_cmd(&mut self, val: u8, a20_enabled: &mut bool, soft_reset: &mut bool) {
        self.pending_cmd = 0;
        match val {
            0x20 => self.push_byte(self.cmd_byte, false),
            0x60 | 0xD1 | 0xD2 | 0xD3 | 0xD4 => self.pending_cmd = val,
            0xA7 => self.ps2_mouse_enabled = false,
            0xA8 => self.ps2_mouse_enabled = true,
            0xA9 | 0xAB => self.push_byte(0x00, false),
            0xAA => self.push_byte(0x55, false),
            0xD0 => {
                let out = 0x01 | if *a20_enabled { 0x02 } else { 0x00 };
                self.push_byte(out, false);
            }
            0xFE => *soft_reset = true,
            _ => {}
        }
    }

    pub fn write_data(&mut self, val: u8, a20_enabled: &mut bool, soft_reset: &mut bool) {
        match self.pending_cmd {
            0x60 => {
                self.cmd_byte = val;
                self.pending_cmd = 0;
            }
            0xD1 => {
                *a20_enabled = (val & 0x02) != 0;
                if (val & 0x01) == 0 {
                    *soft_reset = true;
                }
                self.pending_cmd = 0;
            }
            0xD2 => {
                self.push_byte(val, false);
                self.pending_cmd = 0;
            }
            0xD3 => {
                self.push_byte(val, true);
                self.pending_cmd = 0;
            }
            0xD4 => {
                self.pending_cmd = 0;
                self.handle_ps2_mouse_cmd(val);
            }
            _ => {
                if self.kbd_expect_arg != 0 {
                    self.kbd_expect_arg = 0;
                    self.push_byte(0xFA, false);
                    return;
                }
                match val {
                    0xED | 0xF0 | 0xF3 => {
                        self.kbd_expect_arg = val;
                        self.push_byte(0xFA, false);
                    }
                    0xEE => self.push_byte(0xEE, false),
                    0xF2 => {
                        self.push_byte(0xFA, false);
                        self.push_byte(0xAB, false);
                        self.push_byte(0x83, false);
                    }
                    0xF4..=0xF6 => self.push_byte(0xFA, false),
                    0xFF => {
                        self.push_byte(0xFA, false);
                        self.push_byte(0xAA, false);
                    }
                    _ => self.push_byte(0xFA, false),
                }
            }
        }
    }

    fn handle_ps2_mouse_cmd(&mut self, val: u8) {
        if self.ps2_expect_arg != 0 {
            self.ps2_expect_arg = 0;
            self.push_byte(0xFA, true);
            return;
        }
        match val {
            0xE8 | 0xF3 => {
                self.ps2_expect_arg = val;
                self.push_byte(0xFA, true);
            }
            0xE9 => {
                self.push_byte(0xFA, true);
                let flags =
                    (self.mouse_buttons & 0x07) | if self.ps2_mouse_reporting { 0x20 } else { 0 };
                self.push_byte(flags, true);
                self.push_byte(0x02, true);
                self.push_byte(100, true);
            }
            0xF2 => {
                self.push_byte(0xFA, true);
                self.push_byte(0x00, true); // Standard PS/2 mouse ID
            }
            0xF4 => {
                self.ps2_mouse_reporting = true;
                self.push_byte(0xFA, true);
            }
            0xF5 => {
                self.ps2_mouse_reporting = false;
                self.push_byte(0xFA, true);
            }
            0xF6 => {
                self.ps2_mouse_reporting = false;
                self.push_byte(0xFA, true);
            }
            0xFF => {
                self.ps2_mouse_reporting = false;
                self.push_byte(0xFA, true);
                self.push_byte(0xAA, true);
                self.push_byte(0x00, true);
            }
            _ => self.push_byte(0xFA, true),
        }
    }

    /// Reads IBM PC PPI Port B (`$61`) reflecting PIT Ch1 refresh toggle (bit 4) & Ch2 out (bit 5).
    #[inline]
    pub fn read_ppi_port_b(&self, pit: &Pit8254) -> u8 {
        let mut v = self.ppi_port_b & 0x0F;
        if pit.refresh_toggle {
            v |= 0x10;
        }
        if pit.ch[2].output {
            v |= 0x20;
        }
        v
    }
}

// ============================================================================
// NS16550A UART (COM1 $3F8..=$3FF Serial Mouse, COM2 $2F8..=$2FF)
// ============================================================================

/// Clean-room NS16550A UART with optional Microsoft 3-button Serial Mouse attached (COM1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Uart16550 {
    pub rx_fifo: VecDeque<u8>,
    pub ier: u8,
    pub fcr: u8,
    pub lcr: u8,
    pub mcr: u8,
    pub lsr: u8,
    pub msr: u8,
    pub scr: u8,
    pub divisor_lo: u8,
    pub divisor_hi: u8,
    pub has_serial_mouse: bool,
    pub prev_mouse_buttons: u8,
    #[serde(default)]
    pub thre_irq_pending: bool,
}

impl Uart16550 {
    pub fn new(has_serial_mouse: bool) -> Self {
        Self {
            rx_fifo: VecDeque::with_capacity(32),
            ier: 0,
            fcr: 0,
            lcr: 0x03, // 8N1
            mcr: 0,
            lsr: 0x60, // THRE | TEMT
            msr: 0x30, // CTS | DSR
            scr: 0,
            divisor_lo: 0x60, // 1200 baud
            divisor_hi: 0x00,
            has_serial_mouse,
            prev_mouse_buttons: 0,
            thre_irq_pending: false,
        }
    }

    pub fn reset(&mut self) {
        let mouse = self.has_serial_mouse;
        *self = Self::new(mouse);
    }

    #[inline]
    pub fn rx_irq_pending(&self) -> bool {
        (self.ier & 0x01) != 0 && !self.rx_fifo.is_empty()
    }

    #[inline]
    pub fn thre_irq_active(&self) -> bool {
        (self.ier & 0x02) != 0 && self.thre_irq_pending
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.rx_irq_pending() || self.thre_irq_active()
    }

    fn push_rx(&mut self, b: u8) {
        if self.rx_fifo.len() < 32 {
            self.rx_fifo.push_back(b);
            self.lsr |= 0x01;
        }
    }

    /// Emits a standard Microsoft Serial Mouse 3-byte packet when COM1 DTR+RTS are active.
    pub fn apply_mouse_input(&mut self, input: &InputFrame) -> bool {
        if !self.has_serial_mouse || (self.mcr & 0x03) != 0x03 {
            return false;
        }
        let dx = i32::from(input.pointer_x).clamp(-127, 127);
        let dy = i32::from(input.pointer_y).clamp(-127, 127);
        let btns = input.pointer_buttons & 0x07;
        let changed = dx != 0 || dy != 0 || btns != self.prev_mouse_buttons;
        self.prev_mouse_buttons = btns;
        if !changed {
            return false;
        }

        let lb = if (btns & 0x01) != 0 { 0x20 } else { 0x00 };
        let rb = if (btns & 0x02) != 0 { 0x10 } else { 0x00 };
        let b0 =
            0x40 | lb | rb | ((((dy as i8) as u8) >> 6) << 2) | ((((dx as i8) as u8) >> 6) & 0x03);
        let b1 = ((dx as i8) as u8) & 0x3F;
        let b2 = ((dy as i8) as u8) & 0x3F;
        self.push_rx(b0);
        self.push_rx(b1);
        self.push_rx(b2);
        self.irq_pending()
    }

    pub fn read_reg(&mut self, reg: u8) -> u8 {
        let dlab = (self.lcr & 0x80) != 0;
        match reg & 7 {
            0 => {
                if dlab {
                    self.divisor_lo
                } else {
                    let b = self.rx_fifo.pop_front().unwrap_or(0);
                    if self.rx_fifo.is_empty() {
                        self.lsr &= !0x01;
                    }
                    b
                }
            }
            1 => {
                if dlab {
                    self.divisor_hi
                } else {
                    self.ier
                }
            }
            2 => {
                let fifo_bits = if (self.fcr & 0x01) != 0 { 0xC0 } else { 0x00 };
                if self.rx_irq_pending() {
                    fifo_bits | 0x04 // Received Data Available
                } else if self.thre_irq_active() {
                    self.thre_irq_pending = false; // Reading IIR clears THRE interrupt
                    fifo_bits | 0x02 // THR Empty
                } else {
                    fifo_bits | 0x01 // No IRQ pending
                }
            }
            3 => self.lcr,
            4 => self.mcr,
            5 => {
                let dr = if self.rx_fifo.is_empty() { 0x00 } else { 0x01 };
                (self.lsr & !0x01) | dr | 0x60
            }
            6 => self.msr,
            7 => self.scr,
            _ => 0xFF,
        }
    }

    pub fn write_reg(&mut self, reg: u8, val: u8) -> bool {
        let dlab = (self.lcr & 0x80) != 0;
        match reg & 7 {
            0 => {
                if dlab {
                    self.divisor_lo = val;
                } else {
                    if (self.mcr & 0x10) != 0 {
                        // Loopback diagnostic mode
                        self.push_rx(val);
                    }
                    // THR empties immediately -> arm THRE IRQ if IER bit 1 enabled
                    self.thre_irq_pending = (self.ier & 0x02) != 0;
                    return self.irq_pending();
                }
            }
            1 => {
                if dlab {
                    self.divisor_hi = val;
                } else {
                    let prev_thre = (self.ier & 0x02) != 0;
                    self.ier = val & 0x0F;
                    if !prev_thre && (self.ier & 0x02) != 0 {
                        self.thre_irq_pending = true;
                    } else if (self.ier & 0x02) == 0 {
                        self.thre_irq_pending = false;
                    }
                    return self.irq_pending();
                }
            }
            2 => {
                self.fcr = val;
                if (val & 0x02) != 0 {
                    self.rx_fifo.clear();
                    self.lsr &= !0x01;
                }
            }
            3 => self.lcr = val,
            4 => {
                let prev_both = (self.mcr & 0x03) == 0x03;
                let next_both = (val & 0x03) == 0x03;
                self.mcr = val & 0x1F;
                // Microsoft Serial Mouse sends 'M' (0x4D) on either RTS or DTR rising edge when both high
                if self.has_serial_mouse && !prev_both && next_both {
                    self.rx_fifo.clear();
                    self.push_rx(b'M');
                    return self.irq_pending();
                }
            }
            7 => self.scr = val,
            _ => {}
        }
        false
    }
}

// ============================================================================
// IBM PC 2-Player Analog/Digital Gameport ($201)
// ============================================================================

/// 2P IBM PC Analog/Digital Gameport (`$201`): 4 RC axis timers + 4 active-low buttons.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gameport {
    /// Axis positions mapped to `0..=255` (`128` = center): `[P1_X, P1_Y, P2_X, P2_Y]`.
    pub axes: [u8; 4],
    /// Remaining one-shot discharge cycles for each of the 4 axes.
    pub timers: [u32; 4],
    /// Active-high button bits (`bit 0 = P1_A`, `bit 1 = P1_B`, `bit 2 = P2_A`, `bit 3 = P2_B`).
    pub buttons: u8,
}

impl Gameport {
    pub const fn new() -> Self {
        Self {
            axes: [128, 128, 128, 128],
            timers: [0; 4],
            buttons: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Updates axis positions and buttons from the 128-byte [`InputFrame`].
    pub fn apply_input(&mut self, input: &InputFrame) {
        self.axes[0] = resolve_axis(
            input.axis(0, 0),
            input.button_pressed(0, button_bits::LEFT),
            input.button_pressed(0, button_bits::RIGHT),
        );
        self.axes[1] = resolve_axis(
            input.axis(0, 1),
            input.button_pressed(0, button_bits::UP),
            input.button_pressed(0, button_bits::DOWN),
        );
        self.axes[2] = resolve_axis(
            input.axis(1, 0),
            input.button_pressed(1, button_bits::LEFT),
            input.button_pressed(1, button_bits::RIGHT),
        );
        self.axes[3] = resolve_axis(
            input.axis(1, 1),
            input.button_pressed(1, button_bits::UP),
            input.button_pressed(1, button_bits::DOWN),
        );

        let mut b = 0u8;
        if input.button_pressed(0, button_bits::A) {
            b |= 0x01;
        }
        if input.button_pressed(0, button_bits::B) {
            b |= 0x02;
        }
        if input.button_pressed(1, button_bits::A) {
            b |= 0x04;
        }
        if input.button_pressed(1, button_bits::B) {
            b |= 0x08;
        }
        self.buttons = b;
    }

    /// Write to `$201`: charges all 4 axis RC one-shot timers (`24 µs..1124 µs` scaled to cycles).
    pub fn trigger(&mut self, cpu_clock_hz: u32) {
        let cycles_per_us = (cpu_clock_hz / 1_000_000).max(4);
        for i in 0..4 {
            let us = 24 + u32::from(self.axes[i]) * 4;
            self.timers[i] = us.saturating_mul(cycles_per_us);
        }
    }

    #[inline]
    pub fn any_active(&self) -> bool {
        self.timers[0] > 0 || self.timers[1] > 0 || self.timers[2] > 0 || self.timers[3] > 0
    }

    #[inline]
    pub fn step_cycles(&mut self, cycles: u32) {
        for t in &mut self.timers {
            *t = t.saturating_sub(cycles);
        }
    }

    /// Read `$201`: bits `0..3` = active axis timers, bits `4..7` = active-low buttons.
    #[inline]
    pub fn read(&self) -> u8 {
        let mut out = (!self.buttons << 4) & 0xF0;
        for (i, &t) in self.timers.iter().enumerate() {
            if t > 0 {
                out |= 1u8 << i;
            }
        }
        out
    }
}

#[inline]
fn resolve_axis(analog: i16, neg: bool, pos: bool) -> u8 {
    if analog.unsigned_abs() > 1024 {
        ((i32::from(analog) + 32_768) >> 8).clamp(0, 255) as u8
    } else if neg && !pos {
        8
    } else if pos && !neg {
        248
    } else {
        128
    }
}

// ============================================================================
// Unified IBM PC/AT Chipset Aggregate
// ============================================================================

/// Unified IBM PC/AT motherboard chipset container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DosChipset {
    pub pic: DualPic,
    pub pit: Pit8254,
    pub dma: DualDma,
    pub cmos: CmosRtc,
    pub kbd: I8042Controller,
    pub com1: Uart16550,
    pub com2: Uart16550,
    pub gameport: Gameport,
    pub a20_enabled: bool,
    pub port_92: u8,
    pub soft_reset_requested: bool,
}

impl DosChipset {
    pub fn new(profile: DosProfile, ram_mb: u8) -> Self {
        Self {
            pic: DualPic::new(),
            pit: Pit8254::new(),
            dma: DualDma::new(),
            cmos: CmosRtc::new(profile, ram_mb),
            kbd: I8042Controller::new(),
            com1: Uart16550::new(true),
            com2: Uart16550::new(false),
            gameport: Gameport::new(),
            a20_enabled: false,
            port_92: 0x00,
            soft_reset_requested: false,
        }
    }

    pub fn reset(&mut self, profile: DosProfile, ram_mb: u8) {
        self.pic.reset();
        self.pit.reset();
        self.dma.reset();
        self.cmos.update_memory_sizes(profile, ram_mb);
        self.kbd.reset();
        self.com1.reset();
        self.com2.reset();
        self.gameport.reset();
        self.a20_enabled = false;
        self.port_92 = 0x00;
        self.soft_reset_requested = false;
    }

    /// Reads Fast A20 / System Control Port A (`$92`).
    #[inline]
    pub fn read_port_92(&self) -> u8 {
        (self.port_92 & !0x02) | if self.a20_enabled { 0x02 } else { 0x00 }
    }

    /// Writes Fast A20 / System Control Port A (`$92`).
    pub fn write_port_92(&mut self, val: u8, has_a20: bool) {
        let prev_reset = (self.port_92 & 0x01) != 0;
        self.port_92 = val;
        if has_a20 {
            self.a20_enabled = (val & 0x02) != 0;
        }
        if !prev_reset && (val & 0x01) != 0 {
            self.soft_reset_requested = true;
        }
    }
}
