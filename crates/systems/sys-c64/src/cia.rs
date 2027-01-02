// SPDX-License-Identifier: MIT
//! Cycle-accurate MOS 6526 Complex Interface Adapter (CIA) for Commodore 64 (`CIA1` `$DC00` -> IRQ,
//! `CIA2` `$DD00` -> NMI):
//! - 16-bit Timers A & B (one-shot, continuous, cascaded TA->TB underflow, PB6/PB7 pulse/toggle,
//!   exact force-load & 1-cycle IRQ pipeline).
//! - 50/60 Hz BCD Time-of-Day (`TOD`) clock with alarm compare, latch-on-hours-read, and
//!   halt-on-hours-write.
//! - Serial Data Shift Register (`SDR`) output/input clocked by Timer A underflows.
//! - `FLAG` negative-edge interrupt latching.
//! - Bidirectional 8×8 keyboard matrix & 2P active-low joystick scanning helper for `CIA1`.

use serde::{Deserialize, Serialize};

/// CIA register offsets (`addr & 0x0F`).
pub mod reg {
    pub const PRA: u8 = 0x00;
    pub const PRB: u8 = 0x01;
    pub const DDRA: u8 = 0x02;
    pub const DDRB: u8 = 0x03;
    pub const TA_LO: u8 = 0x04;
    pub const TA_HI: u8 = 0x05;
    pub const TB_LO: u8 = 0x06;
    pub const TB_HI: u8 = 0x07;
    pub const TOD_10THS: u8 = 0x08;
    pub const TOD_SEC: u8 = 0x09;
    pub const TOD_MIN: u8 = 0x0A;
    pub const TOD_HR: u8 = 0x0B;
    pub const SDR: u8 = 0x0C;
    pub const ICR: u8 = 0x0D;
    pub const CRA: u8 = 0x0E;
    pub const CRB: u8 = 0x0F;
}

/// ICR interrupt source bit masks (`$0D`).
pub mod icr_bits {
    pub const TA: u8 = 1 << 0;
    pub const TB: u8 = 1 << 1;
    pub const ALARM: u8 = 1 << 2;
    pub const SP: u8 = 1 << 3;
    pub const FLAG: u8 = 1 << 4;
    pub const IR: u8 = 1 << 7;
}

/// Single MOS 6526 CIA chip state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cia6526 {
    pub pra: u8,
    pub prb: u8,
    pub ddra: u8,
    pub ddrb: u8,

    // Timer A
    pub ta: u16,
    pub ta_latch: u16,
    pub cra: u8,
    ta_delay_count: u8,
    ta_load_delay: u8,
    ta_reload_pending: bool,
    ta_pb6_toggle: bool,
    ta_pb6_pulse: bool,

    // Timer B
    pub tb: u16,
    pub tb_latch: u16,
    pub crb: u8,
    tb_delay_count: u8,
    tb_load_delay: u8,
    tb_reload_pending: bool,
    tb_pb7_toggle: bool,
    tb_pb7_pulse: bool,

    // Time-of-Day BCD clock (`[10ths, sec, min, hr]`)
    pub tod: [u8; 4],
    pub tod_alarm: [u8; 4],
    tod_latch: [u8; 4],
    tod_latched: bool,
    tod_running: bool,
    tod_tick_accum: u32,
    tod_sub_ticks: u8,
    tod_alarm_matched: bool,

    // Serial Shift Register (SDR)
    pub sdr: u8,
    sdr_shift: u8,
    sdr_bits_left: u8,
    sdr_loaded: bool,
    sdr_sp_toggle: bool,

    // Interrupt Control / Status
    pub icr_data: u8,
    pub icr_mask: u8,
    icr_irq_pending: bool,
    pub irq_out: bool,
    icr_read_this_cycle: bool,

    // External pins
    cnt_pin: bool,
    flag_pin: bool,
}

impl Default for Cia6526 {
    fn default() -> Self {
        Self::new()
    }
}

impl Cia6526 {
    pub fn new() -> Self {
        let mut cia = Self {
            pra: 0x00,
            prb: 0x00,
            ddra: 0x00,
            ddrb: 0x00,
            ta: 0xFFFF,
            ta_latch: 0xFFFF,
            cra: 0x00,
            ta_delay_count: 0,
            ta_load_delay: 0,
            ta_reload_pending: false,
            ta_pb6_toggle: false,
            ta_pb6_pulse: false,
            tb: 0xFFFF,
            tb_latch: 0xFFFF,
            crb: 0x00,
            tb_delay_count: 0,
            tb_load_delay: 0,
            tb_reload_pending: false,
            tb_pb7_toggle: false,
            tb_pb7_pulse: false,
            tod: [0x00, 0x00, 0x00, 0x01],
            tod_alarm: [0x00; 4],
            tod_latch: [0x00, 0x00, 0x00, 0x01],
            tod_latched: false,
            tod_running: true,
            tod_tick_accum: 0,
            tod_sub_ticks: 0,
            tod_alarm_matched: false,
            sdr: 0x00,
            sdr_shift: 0x00,
            sdr_bits_left: 0,
            sdr_loaded: false,
            sdr_sp_toggle: false,
            icr_data: 0x00,
            icr_mask: 0x00,
            icr_irq_pending: false,
            irq_out: false,
            icr_read_this_cycle: false,
            cnt_pin: true,
            flag_pin: true,
        };
        cia.reset();
        cia
    }

    pub fn reset(&mut self) {
        self.pra = 0x00;
        self.prb = 0x00;
        self.ddra = 0x00;
        self.ddrb = 0x00;
        self.ta = 0xFFFF;
        self.ta_latch = 0xFFFF;
        self.cra = 0x00;
        self.ta_delay_count = 0;
        self.ta_load_delay = 0;
        self.ta_reload_pending = false;
        self.ta_pb6_toggle = false;
        self.ta_pb6_pulse = false;
        self.tb = 0xFFFF;
        self.tb_latch = 0xFFFF;
        self.crb = 0x00;
        self.tb_delay_count = 0;
        self.tb_load_delay = 0;
        self.tb_reload_pending = false;
        self.tb_pb7_toggle = false;
        self.tb_pb7_pulse = false;
        self.tod = [0x00, 0x00, 0x00, 0x01]; // 01:00:00.0 AM
        self.tod_alarm = [0x00; 4];
        self.tod_latch = self.tod;
        self.tod_latched = false;
        self.tod_running = true;
        self.tod_tick_accum = 0;
        self.tod_sub_ticks = 0;
        self.tod_alarm_matched = false;
        self.sdr = 0x00;
        self.sdr_shift = 0x00;
        self.sdr_bits_left = 0;
        self.sdr_loaded = false;
        self.sdr_sp_toggle = false;
        self.icr_data = 0x00;
        self.icr_mask = 0x00;
        self.icr_irq_pending = false;
        self.irq_out = false;
        self.icr_read_this_cycle = false;
        self.cnt_pin = true;
        self.flag_pin = true;
    }

    /// Driven Port A output pins (unconfigured inputs float high `1` via pull-ups).
    #[inline]
    pub const fn port_a_output(&self) -> u8 {
        self.pra | !self.ddra
    }

    /// Driven Port B output pins (incorporating PB6/PB7 timer output overrides).
    #[inline]
    pub const fn port_b_output(&self) -> u8 {
        let mut out = self.prb | !self.ddrb;
        if (self.cra & 0x02) != 0 {
            let bit = if (self.cra & 0x04) != 0 {
                self.ta_pb6_toggle
            } else {
                self.ta_pb6_pulse
            };
            out = (out & !0x40) | if bit { 0x40 } else { 0x00 };
        }
        if (self.crb & 0x02) != 0 {
            let bit = if (self.crb & 0x04) != 0 {
                self.tb_pb7_toggle
            } else {
                self.tb_pb7_pulse
            };
            out = (out & !0x80) | if bit { 0x80 } else { 0x00 };
        }
        out
    }

    /// Assert or release the active-low `FLAG` pin (`false` = low/active -> falling edge triggers IRQ).
    #[inline]
    pub fn set_flag_pin(&mut self, high: bool) {
        if self.flag_pin && !high {
            self.trigger_icr(icr_bits::FLAG);
        }
        self.flag_pin = high;
    }

    /// Trigger a falling edge directly on `FLAG` (e.g. datasette read pulse).
    #[inline]
    pub fn pulse_flag(&mut self) {
        self.trigger_icr(icr_bits::FLAG);
    }

    /// Shift one incoming serial bit into `SDR` when in input mode (`CRA bit 6 == 0`).
    pub fn shift_in_bit(&mut self, bit: bool) {
        if (self.cra & 0x40) != 0 {
            return;
        }
        self.sdr_shift = (self.sdr_shift << 1) | u8::from(bit);
        self.sdr_bits_left = self.sdr_bits_left.wrapping_add(1);
        if self.sdr_bits_left >= 8 {
            self.sdr = self.sdr_shift;
            self.sdr_bits_left = 0;
            self.trigger_icr(icr_bits::SP);
        }
    }

    #[inline]
    fn trigger_icr(&mut self, bit: u8) {
        self.icr_data |= bit;
        if (self.icr_data & self.icr_mask & 0x1F) != 0 && !self.icr_read_this_cycle {
            self.icr_irq_pending = true;
        }
    }

    /// Side-effect-free register peek for debugging/disassembly.
    pub fn peek(&self, addr: u8, ext_pa: u8, ext_pb: u8) -> u8 {
        match addr & 0x0F {
            // MOS 6526 Port A reads external pin voltage directly where active-low joystick/
            // keyboard switches pull weak NMOS high outputs low: `(PRA | !DDRA) & ext_pa`.
            reg::PRA => (self.pra | !self.ddra) & ext_pa,
            reg::PRB => {
                let mut val = (self.prb & self.ddrb) | (ext_pb & !self.ddrb);
                if (self.cra & 0x02) != 0 {
                    let b = if (self.cra & 0x04) != 0 {
                        self.ta_pb6_toggle
                    } else {
                        self.ta_pb6_pulse
                    };
                    val = (val & !0x40) | if b { 0x40 } else { 0x00 };
                }
                if (self.crb & 0x02) != 0 {
                    let b = if (self.crb & 0x04) != 0 {
                        self.tb_pb7_toggle
                    } else {
                        self.tb_pb7_pulse
                    };
                    val = (val & !0x80) | if b { 0x80 } else { 0x00 };
                }
                val
            }
            reg::DDRA => self.ddra,
            reg::DDRB => self.ddrb,
            reg::TA_LO => (self.ta & 0xFF) as u8,
            reg::TA_HI => (self.ta >> 8) as u8,
            reg::TB_LO => (self.tb & 0xFF) as u8,
            reg::TB_HI => (self.tb >> 8) as u8,
            reg::TOD_10THS => {
                if self.tod_latched {
                    self.tod_latch[0]
                } else {
                    self.tod[0]
                }
            }
            reg::TOD_SEC => {
                if self.tod_latched {
                    self.tod_latch[1]
                } else {
                    self.tod[1]
                }
            }
            reg::TOD_MIN => {
                if self.tod_latched {
                    self.tod_latch[2]
                } else {
                    self.tod[2]
                }
            }
            reg::TOD_HR => {
                if self.tod_latched {
                    self.tod_latch[3]
                } else {
                    self.tod[3]
                }
            }
            reg::SDR => self.sdr,
            reg::ICR => (self.icr_data & 0x1F) | if self.irq_out { icr_bits::IR } else { 0 },
            reg::CRA => self.cra & !0x10,
            reg::CRB => self.crb & !0x10,
            _ => 0xFF,
        }
    }

    /// CPU read of a CIA register (`addr & 0x0F`) with hardware side effects (ICR clear, TOD latch).
    pub fn read(&mut self, addr: u8, ext_pa: u8, ext_pb: u8) -> u8 {
        match addr & 0x0F {
            reg::TOD_HR => {
                if !self.tod_latched {
                    self.tod_latch = self.tod;
                    self.tod_latched = true;
                }
                self.tod_latch[3]
            }
            reg::TOD_10THS => {
                let val = if self.tod_latched {
                    self.tod_latch[0]
                } else {
                    self.tod[0]
                };
                self.tod_latched = false;
                val
            }
            reg::ICR => {
                let val = (self.icr_data & 0x1F) | if self.irq_out { icr_bits::IR } else { 0 };
                self.icr_data = 0;
                self.icr_irq_pending = false;
                self.irq_out = false;
                self.icr_read_this_cycle = true;
                val
            }
            other => self.peek(other, ext_pa, ext_pb),
        }
    }

    /// CPU write to a CIA register (`addr & 0x0F`).
    pub fn write(&mut self, addr: u8, val: u8) {
        match addr & 0x0F {
            reg::PRA => self.pra = val,
            reg::PRB => self.prb = val,
            reg::DDRA => self.ddra = val,
            reg::DDRB => self.ddrb = val,
            reg::TA_LO => {
                self.ta_latch = (self.ta_latch & 0xFF00) | u16::from(val);
            }
            reg::TA_HI => {
                self.ta_latch = (self.ta_latch & 0x00FF) | (u16::from(val) << 8);
                if (self.cra & 0x01) == 0 {
                    self.ta = self.ta_latch;
                    self.ta_reload_pending = false;
                }
            }
            reg::TB_LO => {
                self.tb_latch = (self.tb_latch & 0xFF00) | u16::from(val);
            }
            reg::TB_HI => {
                self.tb_latch = (self.tb_latch & 0x00FF) | (u16::from(val) << 8);
                if (self.crb & 0x01) == 0 {
                    self.tb = self.tb_latch;
                    self.tb_reload_pending = false;
                }
            }
            reg::TOD_10THS => {
                let v = val & 0x0F;
                if (self.crb & 0x80) != 0 {
                    self.tod_alarm[0] = v;
                } else {
                    self.tod[0] = v;
                    self.tod_running = true;
                }
                self.check_tod_alarm();
            }
            reg::TOD_SEC => {
                let v = val & 0x7F;
                if (self.crb & 0x80) != 0 {
                    self.tod_alarm[1] = v;
                } else {
                    self.tod[1] = v;
                }
                self.check_tod_alarm();
            }
            reg::TOD_MIN => {
                let v = val & 0x7F;
                if (self.crb & 0x80) != 0 {
                    self.tod_alarm[2] = v;
                } else {
                    self.tod[2] = v;
                }
                self.check_tod_alarm();
            }
            reg::TOD_HR => {
                let mut v = val & 0x9F;
                // Hardware quirk: writing 12 flips AM/PM bit when setting TOD hours.
                if (v & 0x1F) == 0x12 && (self.crb & 0x80) == 0 {
                    v ^= 0x80;
                }
                if (self.crb & 0x80) != 0 {
                    self.tod_alarm[3] = v;
                } else {
                    self.tod[3] = v;
                    self.tod_running = false;
                }
                self.check_tod_alarm();
            }
            reg::SDR => {
                self.sdr = val;
                if (self.cra & 0x40) != 0 {
                    self.sdr_loaded = true;
                }
            }
            reg::ICR => {
                if (val & 0x80) != 0 {
                    self.icr_mask |= val & 0x1F;
                } else {
                    self.icr_mask &= !(val & 0x1F);
                }
                if (self.icr_data & self.icr_mask & 0x1F) != 0 {
                    self.icr_irq_pending = true;
                }
            }
            reg::CRA => {
                let was_running = (self.cra & 0x01) != 0;
                let now_running = (val & 0x01) != 0;
                if !was_running && now_running {
                    self.ta_pb6_toggle = true;
                    // Real MOS 6526 has a 2-cycle start pipeline before first decrement.
                    self.ta_delay_count = 2;
                } else if was_running && !now_running {
                    self.ta_delay_count = 0;
                }
                if (val & 0x10) != 0 {
                    // Force load strobe (reloads counter on next Φ2 cycle)
                    self.ta_load_delay = 1;
                }
                if (val & 0x40) != (self.cra & 0x40) {
                    // Switching serial direction resets shifter state
                    self.sdr_bits_left = 0;
                    self.sdr_loaded = false;
                    self.sdr_sp_toggle = false;
                }
                self.cra = val & !0x10;
            }
            reg::CRB => {
                let was_running = (self.crb & 0x01) != 0;
                let now_running = (val & 0x01) != 0;
                if !was_running && now_running {
                    self.tb_pb7_toggle = true;
                    self.tb_delay_count = 2;
                } else if was_running && !now_running {
                    self.tb_delay_count = 0;
                }
                if (val & 0x10) != 0 {
                    self.tb_load_delay = 1;
                }
                self.crb = val & !0x10;
            }
            _ => {}
        }
    }

    /// Returns the number of Φ2 cycles (`>= 1`) until the next internal CIA event
    /// (IRQ pipeline propagation, delay/pulse clear, Timer A/B underflow, or TOD tick).
    ///
    /// For any `k < cycles_until_event(...)`, advancing `k` cycles is purely linear
    /// (no underflows, no IRQ/NMI transitions, no TOD increments, no SDR shifts).
    #[inline]
    pub fn cycles_until_event(&self, clock_hz: u32, tod_input_hz: u32) -> u32 {
        if self.icr_irq_pending
            || self.icr_read_this_cycle
            || self.ta_load_delay > 0
            || self.tb_load_delay > 0
            || self.ta_delay_count > 0
            || self.tb_delay_count > 0
            || self.ta_reload_pending
            || self.tb_reload_pending
            || self.ta_pb6_pulse
            || self.tb_pb7_pulse
        {
            return 1;
        }

        let mut next = u32::MAX;

        // Timer A clocked by Φ2: CRA bit 0 (start) == 1 and bit 5 (INMODE) == 0
        if (self.cra & 0x21) == 0x01 {
            let ta_cyc = if self.ta == 0 { 1 } else { u32::from(self.ta) };
            next = next.min(ta_cyc);
        }

        // Timer B clocked by Φ2: CRB bit 0 (start) == 1 and bits 6..5 (INMODE) == 00
        if (self.crb & 0x61) == 0x01 {
            let tb_cyc = if self.tb == 0 { 1 } else { u32::from(self.tb) };
            next = next.min(tb_cyc);
        }

        // TOD mains tick: first k >= 1 where tod_tick_accum + k * tod_input_hz >= clock_hz
        if tod_input_hz > 0 {
            let rem = clock_hz.saturating_sub(self.tod_tick_accum);
            let tod_cyc = rem.div_ceil(tod_input_hz).max(1);
            next = next.min(tod_cyc);
        }

        next.max(1)
    }

    /// Advance the CIA by `cycles` exact Φ2 clock cycles (bit-identical to calling
    /// [`Self::step_cycle`] `cycles` times, fast-forwarding event-free intervals in O(1)).
    #[inline]
    pub fn step_cycles(&mut self, mut cycles: u32, clock_hz: u32, tod_input_hz: u32) {
        while cycles > 0 {
            let ev = self.cycles_until_event(clock_hz, tod_input_hz);
            let safe = ev - 1;
            if safe > 0 {
                let bulk = cycles.min(safe);
                if (self.cra & 0x21) == 0x01 {
                    self.ta -= bulk as u16;
                }
                if (self.crb & 0x61) == 0x01 {
                    self.tb -= bulk as u16;
                }
                self.tod_tick_accum = self
                    .tod_tick_accum
                    .wrapping_add(bulk.wrapping_mul(tod_input_hz));
                cycles -= bulk;
                if cycles == 0 {
                    break;
                }
            }
            self.step_cycle(clock_hz, tod_input_hz);
            cycles -= 1;
        }
    }

    /// Advance the CIA by exactly 1 Φ2 clock cycle.
    ///
    /// `clock_hz` is the system Φ2 clock (`985,248` PAL or `1,022,727` NTSC) and `tod_input_hz`
    /// is the mains TOD input frequency (`50` Hz PAL or `60` Hz NTSC).
    #[inline]
    pub fn step_cycle(&mut self, clock_hz: u32, tod_input_hz: u32) {
        // Propagate pending IRQ with authentic 1-cycle pipeline delay.
        if self.icr_irq_pending {
            self.irq_out = true;
            self.icr_irq_pending = false;
        }
        self.icr_read_this_cycle = false;
        self.ta_pb6_pulse = false;
        self.tb_pb7_pulse = false;

        // --- Timer A ---
        let ta_force_load = if self.ta_load_delay > 0 {
            self.ta_load_delay -= 1;
            self.ta_load_delay == 0
        } else {
            false
        };
        let ta_was_delayed = self.ta_delay_count > 0;
        if ta_was_delayed {
            self.ta_delay_count -= 1;
        }

        let mut ta_underflow = false;
        if ta_force_load || self.ta_reload_pending {
            self.ta = self.ta_latch;
            self.ta_reload_pending = false;
        } else if (self.cra & 0x01) != 0 && !ta_was_delayed && (self.cra & 0x20) == 0 {
            // Clocked by Φ2
            if self.ta == 0 {
                ta_underflow = true;
            } else {
                self.ta -= 1;
                if self.ta == 0 {
                    ta_underflow = true;
                }
            }
        }

        if ta_underflow {
            // Hold `ta == 0` on the underflow cycle and reload `ta_latch` on the next Φ2 cycle
            // for exact real-hardware `N + 1` continuous period.
            self.ta_reload_pending = true;
            self.ta_pb6_pulse = true;
            self.ta_pb6_toggle = !self.ta_pb6_toggle;
            if (self.cra & 0x08) != 0 {
                // One-shot mode stops timer (pending reload still reloads latch next cycle)
                self.cra &= !0x01;
                self.ta_delay_count = 0;
            }
            self.trigger_icr(icr_bits::TA);

            // Serial Shift Register output clocked by Timer A underflows (CRA bit 6 == 1)
            if (self.cra & 0x40) != 0 {
                if self.sdr_bits_left == 0 && self.sdr_loaded {
                    self.sdr_shift = self.sdr;
                    self.sdr_loaded = false;
                    self.sdr_bits_left = 16; // 8 bits × 2 half-cycles
                    self.sdr_sp_toggle = false;
                }
                if self.sdr_bits_left > 0 {
                    self.sdr_sp_toggle = !self.sdr_sp_toggle;
                    self.sdr_bits_left -= 1;
                    if self.sdr_sp_toggle {
                        self.sdr_shift <<= 1;
                    }
                    if self.sdr_bits_left == 0 {
                        self.trigger_icr(icr_bits::SP);
                    }
                }
            }
        }

        // --- Timer B ---
        let tb_force_load = if self.tb_load_delay > 0 {
            self.tb_load_delay -= 1;
            self.tb_load_delay == 0
        } else {
            false
        };
        let tb_was_delayed = self.tb_delay_count > 0;
        if tb_was_delayed {
            self.tb_delay_count -= 1;
        }

        let mut tb_underflow = false;
        if tb_force_load || self.tb_reload_pending {
            self.tb = self.tb_latch;
            self.tb_reload_pending = false;
        } else if (self.crb & 0x01) != 0 && !tb_was_delayed {
            let mode = (self.crb >> 5) & 0x03;
            let tb_clocked = match mode {
                0 => true,                         // Φ2
                1 => false,                        // CNT rising edge
                2 => ta_underflow,                 // Cascaded TA underflows
                3 => ta_underflow && self.cnt_pin, // TA underflows while CNT high
                _ => false,
            };
            if tb_clocked {
                if self.tb == 0 {
                    tb_underflow = true;
                } else {
                    self.tb -= 1;
                    if self.tb == 0 {
                        tb_underflow = true;
                    }
                }
            }
        }

        if tb_underflow {
            self.tb_reload_pending = true;
            self.tb_pb7_pulse = true;
            self.tb_pb7_toggle = !self.tb_pb7_toggle;
            if (self.crb & 0x08) != 0 {
                self.crb &= !0x01;
                self.tb_delay_count = 0;
            }
            self.trigger_icr(icr_bits::TB);
        }

        // --- 50/60 Hz BCD TOD clock ---
        self.tod_tick_accum = self.tod_tick_accum.wrapping_add(tod_input_hz);
        if self.tod_tick_accum >= clock_hz {
            self.tod_tick_accum -= clock_hz;
            if self.tod_running {
                let divider = if (self.cra & 0x80) != 0 { 5 } else { 6 };
                self.tod_sub_ticks = self.tod_sub_ticks.wrapping_add(1);
                if self.tod_sub_ticks >= divider {
                    self.tod_sub_ticks = 0;
                    self.increment_tod_tenth();
                }
            }
        }
    }

    fn increment_tod_tenth(&mut self) {
        let mut t = (self.tod[0] & 0x0F) + 1;
        if t < 10 {
            self.tod[0] = t;
            self.check_tod_alarm();
            return;
        }
        self.tod[0] = 0;

        // Seconds (BCD 00..59)
        let mut sec_lo = (self.tod[1] & 0x0F) + 1;
        let mut sec_hi = (self.tod[1] >> 4) & 0x07;
        if sec_lo >= 10 {
            sec_lo = 0;
            sec_hi += 1;
        }
        if sec_hi < 6 {
            self.tod[1] = (sec_hi << 4) | sec_lo;
            self.check_tod_alarm();
            return;
        }
        self.tod[1] = 0;

        // Minutes (BCD 00..59)
        let mut min_lo = (self.tod[2] & 0x0F) + 1;
        let mut min_hi = (self.tod[2] >> 4) & 0x07;
        if min_lo >= 10 {
            min_lo = 0;
            min_hi += 1;
        }
        if min_hi < 6 {
            self.tod[2] = (min_hi << 4) | min_lo;
            self.check_tod_alarm();
            return;
        }
        self.tod[2] = 0;

        // Hours (BCD 01..12 + bit 7 PM)
        let pm = self.tod[3] & 0x80;
        let hr = self.tod[3] & 0x1F;
        let next_hr = match hr {
            0x09 => 0x10,
            0x11 => 0x12,
            0x12 => 0x01,
            other => other + 1,
        };
        let next_pm = if next_hr == 0x12 { pm ^ 0x80 } else { pm };
        self.tod[3] = next_pm | next_hr;
        t = 0;
        let _ = t;
        self.check_tod_alarm();
    }

    #[inline]
    fn check_tod_alarm(&mut self) {
        let matched = self.tod == self.tod_alarm;
        if matched && !self.tod_alarm_matched {
            self.trigger_icr(icr_bits::ALARM);
        }
        self.tod_alarm_matched = matched;
    }
}

/// Evaluates bidirectional passive C64 CIA1 8×8 keyboard matrix & 2P active-low joystick lines.
///
/// - `cia1_pa_out`: CIA1 Port A driven output (`pra | !ddra`)
/// - `cia1_pb_out`: CIA1 Port B driven output (`prb | !ddrb`)
/// - `joy2_active_low`: active-low bitmask for Joystick Port 2 (bits `0..4`, `0` = pressed, `1` = released)
/// - `joy1_active_low`: active-low bitmask for Joystick Port 1 (bits `0..4`, `0` = pressed, `1` = released)
/// - `kbd_matrix`: 8-byte active-high keyboard matrix (`kbd_matrix[row] & (1 << col) != 0` = pressed)
///
/// Returns `(ext_pa, ext_pb)` as seen at the CIA1 pins.
#[inline]
pub fn evaluate_cia1_ports(
    cia1_pa_out: u8,
    cia1_pb_out: u8,
    joy2_active_low: u8,
    joy1_active_low: u8,
    kbd_matrix: &[u8; 8],
) -> (u8, u8) {
    // Active low pins pulled low by CIA output OR joystick switches.
    let mut pa = cia1_pa_out & joy2_active_low;
    let mut pb = cia1_pb_out & joy1_active_low;

    // Passive switch matrix coupling (two passes handle ghosting/bidirectional scanning).
    for _ in 0..2 {
        let mut next_pa = pa;
        let mut next_pb = pb;
        for (row, &cols_pressed) in kbd_matrix.iter().enumerate() {
            if cols_pressed == 0 {
                continue;
            }
            let row_bit = 1u8 << row;
            if (pa & row_bit) == 0 {
                next_pb &= !cols_pressed;
            }
            if (!pb & cols_pressed) != 0 {
                next_pa &= !row_bit;
            }
        }
        pa = next_pa;
        pb = next_pb;
    }

    (pa, pb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cia_timer_oneshot_continuous_and_cascaded_ta_tb() {
        let mut cia = Cia6526::new();
        // Enable TB IRQ
        cia.write(reg::ICR, 0x80 | icr_bits::TB);
        // TA latch = 2 (continuous), TB latch = 2 (cascaded on TA underflows, one-shot)
        cia.write(reg::TA_LO, 2);
        cia.write(reg::TA_HI, 0);
        cia.write(reg::TB_LO, 2);
        cia.write(reg::TB_HI, 0);
        cia.write(reg::CRB, 0x40 | 0x10 | 0x08 | 0x01); // mode=10 (TA), force-load, one-shot, start
        cia.write(reg::CRA, 0x10 | 0x01); // force-load, continuous, start

        let mut irq_seen = false;
        for _ in 0..40 {
            cia.step_cycle(985_248, 50);
            if cia.irq_out {
                irq_seen = true;
                break;
            }
        }
        assert!(irq_seen, "cascaded TA->TB IRQ must fire");
        let icr = cia.read(reg::ICR, 0xFF, 0xFF);
        assert_ne!(icr & icr_bits::TA, 0);
        assert_ne!(icr & icr_bits::TB, 0);
        assert_ne!(icr & icr_bits::IR, 0);
        assert!(!cia.irq_out, "reading ICR must clear IRQ");
        assert_eq!(cia.crb & 0x01, 0, "one-shot TB must stop after underflow");
    }

    #[test]
    fn cia_tod_bcd_clock_latch_and_alarm() {
        let mut cia = Cia6526::new();
        // Set 50 Hz TOD input (CRA bit 7 = 1)
        cia.write(reg::CRA, 0x80);
        // Set alarm to 01:00:00.2
        cia.write(reg::CRB, 0x80);
        cia.write(reg::TOD_HR, 0x01);
        cia.write(reg::TOD_MIN, 0x00);
        cia.write(reg::TOD_SEC, 0x00);
        cia.write(reg::TOD_10THS, 0x02);
        // Back to TOD write mode and enable ALARM IRQ
        cia.write(reg::CRB, 0x00);
        cia.write(reg::ICR, 0x80 | icr_bits::ALARM);

        // Set TOD to 01:00:00.0 (write HR halts, write 10THS resumes)
        cia.write(reg::TOD_HR, 0x01);
        cia.write(reg::TOD_MIN, 0x00);
        cia.write(reg::TOD_SEC, 0x00);
        cia.write(reg::TOD_10THS, 0x00);

        // Step 0.25s at 50 Hz (1000 Hz synthetic clock for fast test -> 250 cycles)
        for _ in 0..250 {
            cia.step_cycle(1000, 50);
        }
        assert!(cia.irq_out, "TOD alarm IRQ must trigger at 01:00:00.2");

        // Latch on hours read: advance clock further while latched, verify latched value stays frozen
        let hr = cia.read(reg::TOD_HR, 0xFF, 0xFF);
        assert_eq!(hr, 0x01);
        let frozen_tenths = cia.peek(reg::TOD_10THS, 0xFF, 0xFF);
        for _ in 0..300 {
            cia.step_cycle(1000, 50);
        }
        assert_eq!(cia.read(reg::TOD_10THS, 0xFF, 0xFF), frozen_tenths);
        // Unlatched now -> next read reflects live advanced TOD
        assert_ne!(cia.read(reg::TOD_10THS, 0xFF, 0xFF), frozen_tenths);
    }

    #[test]
    fn cia_sdr_output_shifts_on_timer_a_underflows() {
        let mut cia = Cia6526::new();
        cia.write(reg::ICR, 0x80 | icr_bits::SP);
        cia.write(reg::TA_LO, 1);
        cia.write(reg::TA_HI, 0);
        cia.write(reg::CRA, 0x40 | 0x10 | 0x01); // SP output, force-load, start
        cia.write(reg::SDR, 0xA5);

        for _ in 0..100 {
            cia.step_cycle(985_248, 50);
        }
        assert!(cia.irq_out, "SDR must assert SP IRQ after 8 shifted bits");
        let icr = cia.read(reg::ICR, 0xFF, 0xFF);
        assert_ne!(icr & icr_bits::SP, 0);
    }

    #[test]
    fn cia1_bidirectional_keyboard_matrix_and_joysticks() {
        let mut kbd = [0u8; 8];
        // Press row 1 col 2 ('A')
        kbd[1] = 1 << 2;
        // Standard scan: drive PA1 low (0xFD), PB floating high (0xFF)
        let (_pa, pb) = evaluate_cia1_ports(0xFD, 0xFF, 0xFF, 0xFF, &kbd);
        assert_eq!(pb & (1 << 2), 0);
        assert_eq!(pb | (1 << 2), 0xFF);

        // Reverse scan: drive PB2 low (0xFB), PA floating high (0xFF)
        let (pa, _pb) = evaluate_cia1_ports(0xFF, 0xFB, 0xFF, 0xFF, &kbd);
        assert_eq!(pa & (1 << 1), 0);

        // Joystick Port 2 Fire (bit 4 low) pulls PA4 low even with no keys pressed
        let (pa2, _pb2) = evaluate_cia1_ports(0xFF, 0xFF, 0xEF, 0xFF, &[0; 8]);
        assert_eq!(pa2 & 0x10, 0);
    }

    #[test]
    fn cia_step_cycles_batch_matches_single_cycle_bit_exact() {
        let mut cia_single = Cia6526::new();
        let mut cia_batch = Cia6526::new();

        for c in [&mut cia_single, &mut cia_batch] {
            c.write(
                reg::ICR,
                0x80 | icr_bits::TA | icr_bits::TB | icr_bits::ALARM | icr_bits::SP,
            );
            c.write(reg::TA_LO, 37);
            c.write(reg::TA_HI, 0);
            c.write(reg::TB_LO, 5);
            c.write(reg::TB_HI, 0);
            c.write(reg::CRB, 0x40 | 0x10 | 0x01); // TB cascaded on TA, continuous
            c.write(reg::CRA, 0x80 | 0x40 | 0x10 | 0x01); // 50 Hz TOD, SP out, continuous
            c.write(reg::SDR, 0xD3);
        }

        let chunks = [1u32, 2, 3, 7, 13, 29, 63, 127, 251, 509, 1021, 4093];
        for (idx, &chunk) in chunks.iter().enumerate() {
            for _ in 0..chunk {
                cia_single.step_cycle(985_248, 50);
            }
            cia_batch.step_cycles(chunk, 985_248, 50);
            assert_eq!(
                cia_single, cia_batch,
                "CIA batch step diverged at chunk #{idx} (len={chunk})"
            );
            if idx % 3 == 1 {
                let r1 = cia_single.read(reg::ICR, 0xFF, 0xFF);
                let r2 = cia_batch.read(reg::ICR, 0xFF, 0xFF);
                assert_eq!(r1, r2);
                assert_eq!(cia_single, cia_batch);
            }
        }

        // Also test independent Φ2 Timer B + TOD rollover at high rate
        for c in [&mut cia_single, &mut cia_batch] {
            c.write(reg::TB_LO, 0x11);
            c.write(reg::TB_HI, 0x02);
            c.write(reg::CRB, 0x10 | 0x01); // TB on Φ2
        }
        for &chunk in &[19u32, 73, 500, 19_705, 20_000, 1, 2, 300] {
            for _ in 0..chunk {
                cia_single.step_cycle(985_248, 50);
            }
            cia_batch.step_cycles(chunk, 985_248, 50);
            assert_eq!(cia_single, cia_batch);
        }
    }

    #[test]
    fn cia_c64_03_pra_reads_external_pins_when_ddra_ff() {
        // C64-03: Standard Kernal leaves DDRA=$FF, PRA=$FF; Joystick Port 2 active-low switches
        // must still pull PRA bits low via `(PRA | !DDRA) & ext_pa`.
        let mut cia = Cia6526::new();
        cia.write(reg::DDRA, 0xFF);
        cia.write(reg::PRA, 0xFF);
        // Port 2 Fire (bit 4) + Up (bit 0) pulled low -> ext_pa = 0xEE
        assert_eq!(cia.read(reg::PRA, 0xEE, 0xFF), 0xEE);
        // Driven-low output bit 1 (`PRA = 0xFD`) stays 0 even when ext_pa = 0xFF
        cia.write(reg::PRA, 0xFD);
        assert_eq!(cia.read(reg::PRA, 0xFF, 0xFF), 0xFD);
        // Driven-low bit 1 + external-low bit 4 -> both 0
        assert_eq!(cia.read(reg::PRA, 0xEF, 0xFF), 0xED);
    }

    #[test]
    fn cia_c64_05_timer_n_plus_1_period_and_start_pipeline_bit_exact() {
        // 1. Continuous period = N + 1 cycles: latch = 1 -> underflow every 2 cycles,
        //    and counter reads 0x0000 on the underflow cycle before reloading on the next cycle.
        let mut cia = Cia6526::new();
        cia.write(reg::TA_LO, 1);
        cia.write(reg::TA_HI, 0);
        cia.write(reg::CRA, 0x11); // Force-load + start
                                   // Cycle 1: force load -> ta=1; Cycle 2: start delay -> ta=1
        cia.step_cycle(985_248, 50);
        assert_eq!(cia.ta, 1);
        cia.step_cycle(985_248, 50);
        assert_eq!(cia.ta, 1);
        // Cycle 3: decrement 1 -> 0 (underflow #1, ta observable as 0!)
        cia.step_cycle(985_248, 50);
        assert_eq!(cia.ta, 0);
        assert_ne!(cia.icr_data & icr_bits::TA, 0);
        let _ = cia.read(reg::ICR, 0xFF, 0xFF);
        // Cycle 4: reload phase -> ta=1, no underflow
        cia.step_cycle(985_248, 50);
        assert_eq!(cia.ta, 1);
        assert_eq!(cia.icr_data & icr_bits::TA, 0);
        // Cycle 5: decrement 1 -> 0 (underflow #2: exact 2-cycle period = N + 1!)
        cia.step_cycle(985_248, 50);
        assert_eq!(cia.ta, 0);
        assert_ne!(cia.icr_data & icr_bits::TA, 0);

        // 2. PAL frame lock ($4CC7 = 19,655) fires every exact 19,656 cycles
        let mut pal_cia = Cia6526::new();
        pal_cia.write(reg::TA_LO, 0xC7);
        pal_cia.write(reg::TA_HI, 0x4C);
        pal_cia.write(reg::CRA, 0x11);
        let mut underflows = Vec::new();
        for cyc in 1..=60_000u32 {
            pal_cia.step_cycle(985_248, 50);
            if (pal_cia.icr_data & icr_bits::TA) != 0 {
                underflows.push(cyc);
                let _ = pal_cia.read(reg::ICR, 0xFF, 0xFF);
            }
        }
        assert!(underflows.len() >= 3);
        assert_eq!(underflows[1] - underflows[0], 19_656);
        assert_eq!(underflows[2] - underflows[1], 19_656);

        // 3. CRA=$01 (start without force-load) has 2-cycle start delay before first decrement
        let mut d_cia = Cia6526::new();
        d_cia.write(reg::TA_LO, 10);
        d_cia.write(reg::TA_HI, 0); // Stopped -> loads ta = 10
        assert_eq!(d_cia.ta, 10);
        d_cia.write(reg::CRA, 0x01); // Start without force-load
        d_cia.step_cycle(985_248, 50);
        assert_eq!(d_cia.ta, 10, "cycle 1 after CRA=$01 must not decrement");
        d_cia.step_cycle(985_248, 50);
        assert_eq!(d_cia.ta, 10, "cycle 2 after CRA=$01 must not decrement");
        d_cia.step_cycle(985_248, 50);
        assert_eq!(d_cia.ta, 9, "cycle 3 after CRA=$01 is first decrement");
        d_cia.step_cycle(985_248, 50);
        assert_eq!(d_cia.ta, 8);

        // 4. Bit-exactness between step_cycles and step_cycle across CRA=$01, latch=1, & reload phase
        let mut s = Cia6526::new();
        let mut b = Cia6526::new();
        for c in [&mut s, &mut b] {
            c.write(reg::TA_LO, 1);
            c.write(reg::TA_HI, 0);
            c.write(reg::TB_LO, 3);
            c.write(reg::TB_HI, 0);
            c.write(reg::ICR, 0x80 | icr_bits::TA | icr_bits::TB);
            c.write(reg::CRB, 0x41); // TB cascaded on TA, start without force-load
            c.write(reg::CRA, 0x01); // TA start without force-load
        }
        for &chunk in &[1u32, 1, 1, 2, 3, 5, 7, 11, 25, 100] {
            for _ in 0..chunk {
                s.step_cycle(985_248, 50);
            }
            b.step_cycles(chunk, 985_248, 50);
            assert_eq!(s, b);
        }
    }
}
