// SPDX-License-Identifier: MIT
//! Clean-room MOS 6532 RIOT (RAM-I/O-Timer) used in both Atari 2600 and Atari 7800.
//!
//! Features:
//! - 128 bytes internal static RAM (`$0080..=$00FF`, mirrored `$0180..=$01FF` on 2600 and
//!   `$0480..=$04FF` / `$0580..=$05FF` on 7800)
//! - Bidirectional 8-bit ports `SWCHA` (`$280` / `SWACNT` `$281`) and `SWCHB` (`$282` / `SWBCNT`
//!   `$283`)
//! - Cycle-exact interval timer (`TIM1T` `$294`, `TIM8T` `$295`, `TIM64T` `$296`, `T1024T` `$297`)
//!   with immediate 1-cycle initial decrement, underflow to `$FF` switching to 1-cycle countdown,
//!   and exact `INTIM` (`$284`) vs `TIMINT`/`INSTAT` (`$285`) flag clear semantics
//! - PA7 edge detection (`TIMINT` bit 6).

use serde::{Deserialize, Serialize};

/// MOS 6532 RIOT internal RAM size (`128` bytes).
pub const RIOT_RAM_BYTES: usize = 128;

/// MOS 6532 RIOT register offsets (`addr & 0x1F` relative to `$0280`).
pub mod reg {
    pub const SWCHA: u8 = 0x00;
    pub const SWACNT: u8 = 0x01;
    pub const SWCHB: u8 = 0x02;
    pub const SWBCNT: u8 = 0x03;
    pub const INTIM: u8 = 0x04;
    pub const TIMINT: u8 = 0x05;
    pub const TIM1T: u8 = 0x14;
    pub const TIM8T: u8 = 0x15;
    pub const TIM64T: u8 = 0x16;
    pub const T1024T: u8 = 0x17;
}

/// Serializable state snapshot of [`Riot6532`] (excluding RAM which lives in `"MAIN_RAM"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiotState {
    pub swcha_out: u8,
    pub swacnt: u8,
    pub swchb_out: u8,
    pub swbcnt: u8,
    pub swcha_in: u8,
    pub swchb_in: u8,
    pub timer: u8,
    pub interval: u16,
    pub sub_counter: u16,
    pub underflowed: bool,
    pub timer_irq_flag: bool,
    pub timer_irq_enabled: bool,
    pub pa7_irq_flag: bool,
    pub pa7_irq_enabled: bool,
    pub pa7_positive_edge: bool,
    pub prev_pa7: bool,
    pub underflow_this_cycle: bool,
}

/// Clean-room MOS 6532 RIOT (RAM + I/O + Interval Timer).
#[derive(Clone, Debug)]
pub struct Riot6532 {
    /// 128 bytes of internal static RAM.
    pub ram: [u8; RIOT_RAM_BYTES],
    /// Port A output latch (`SWCHA` write).
    pub swcha_out: u8,
    /// Port A data direction register (`SWACNT`: 0=input, 1=output).
    pub swacnt: u8,
    /// Port B output latch (`SWCHB` write).
    pub swchb_out: u8,
    /// Port B data direction register (`SWBCNT`: 0=input, 1=output).
    pub swbcnt: u8,
    /// External Port A pin state (joysticks / paddle buttons / SaveKey SDA+SCL).
    pub swcha_in: u8,
    /// External Port B pin state (console Reset/Select/Color-BW/Pause/Difficulty switches).
    pub swchb_in: u8,
    /// Current 8-bit interval timer (`INTIM`).
    pub timer: u8,
    /// Selected prescaler divider (`1`, `8`, `64`, or `1024`).
    pub interval: u16,
    /// Remaining cycles until next `timer` decrement.
    pub sub_counter: u16,
    /// True after `timer` has wrapped from `0x00 -> 0xFF` (switches to 1-cycle countdown).
    pub underflowed: bool,
    /// Bit 7 of `TIMINT`/`INSTAT`: set on timer underflow, cleared by `INTIM` read or `TIMxT` write.
    pub timer_irq_flag: bool,
    /// Whether timer underflow asserts RIOT `/IRQ` (connected on 7800/general 6532, NC on 2600).
    pub timer_irq_enabled: bool,
    /// Bit 6 of `TIMINT`/`INSTAT`: set on configured PA7 transition, cleared by `TIMINT` read.
    pub pa7_irq_flag: bool,
    /// Whether PA7 edge asserts RIOT `/IRQ`.
    pub pa7_irq_enabled: bool,
    /// Edge polarity for PA7 detection (`false` = falling edge, `true` = rising edge).
    pub pa7_positive_edge: bool,
    /// Previous sampled PA7 input bit for edge detection.
    pub prev_pa7: bool,
    /// True during the exact cycle an underflow occurs (prevents `INTIM` read from clearing flag).
    pub underflow_this_cycle: bool,
}

impl Default for Riot6532 {
    fn default() -> Self {
        Self::new()
    }
}

impl Riot6532 {
    pub fn new() -> Self {
        let mut r = Self {
            ram: [0u8; RIOT_RAM_BYTES],
            swcha_out: 0xFF,
            swacnt: 0x00,
            swchb_out: 0x00,
            swbcnt: 0x00,
            swcha_in: 0xFF,
            swchb_in: 0x3F,
            timer: 0xFF,
            interval: 1024,
            sub_counter: 1024,
            underflowed: false,
            timer_irq_flag: false,
            timer_irq_enabled: false,
            pa7_irq_flag: false,
            pa7_irq_enabled: false,
            pa7_positive_edge: false,
            prev_pa7: true,
            underflow_this_cycle: false,
        };
        r.reset(true);
        r
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.ram.fill(0);
        }
        self.swcha_out = 0xFF;
        self.swacnt = 0x00;
        self.swchb_out = 0x00;
        self.swbcnt = 0x00;
        self.swcha_in = 0xFF;
        // Default switches: Reset=1 (released), Select=1 (released), Color=1, Diff L/R=0 (Novice)
        self.swchb_in = 0x3F;
        self.timer = 0xFF;
        self.interval = 1024;
        self.sub_counter = 1024;
        self.underflowed = false;
        self.timer_irq_flag = false;
        self.timer_irq_enabled = false;
        self.pa7_irq_flag = false;
        self.pa7_irq_enabled = false;
        self.pa7_positive_edge = false;
        self.prev_pa7 = true;
        self.underflow_this_cycle = false;
    }

    /// Updates external `SWCHA` input pins and checks PA7 edge transition.
    #[inline]
    pub fn set_swcha_input(&mut self, pins: u8) {
        self.swcha_in = pins;
        self.check_pa7_edge();
    }

    /// Checks PA7 effective pin state against previous sampled level and latches `pa7_irq_flag`.
    #[inline]
    fn check_pa7_edge(&mut self) {
        let pa7 = (self.effective_swcha() & 0x80) != 0;
        if pa7 != self.prev_pa7 {
            if (self.pa7_positive_edge && pa7) || (!self.pa7_positive_edge && !pa7) {
                self.pa7_irq_flag = true;
            }
            self.prev_pa7 = pa7;
        }
    }

    /// Updates external `SWCHB` console switch pins.
    #[inline]
    pub fn set_swchb_input(&mut self, pins: u8) {
        self.swchb_in = pins;
    }

    /// Effective Port A pin value using real MOS 6532 wired-AND passive pull-up semantics:
    /// output bits driven low pull the pin low, while output high / input bits float high
    /// and can still be pulled low by external peripherals (joysticks / SaveKey SDA).
    #[inline]
    pub const fn effective_swcha(&self) -> u8 {
        (self.swcha_out | !self.swacnt) & self.swcha_in
    }

    /// Effective Port B pin value combining output latches (DDR=1) and external pins (DDR=0).
    #[inline]
    pub const fn effective_swchb(&self) -> u8 {
        (self.swchb_out & self.swbcnt) | (self.swchb_in & !self.swbcnt)
    }

    /// Effective Port A driven output with pull-ups for input bits (used by SaveKey I²C bus).
    #[inline]
    pub const fn port_a_driven(&self) -> u8 {
        (self.swcha_out & self.swacnt) | !self.swacnt
    }

    /// Returns whether RIOT `/IRQ` output line is asserted.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        (self.timer_irq_flag && self.timer_irq_enabled)
            || (self.pa7_irq_flag && self.pa7_irq_enabled)
    }

    /// Advances the RIOT interval timer by exactly `1` RIOT clock cycle (~1.19 MHz).
    #[inline]
    pub fn tick(&mut self) {
        self.underflow_this_cycle = false;
        self.sub_counter = self.sub_counter.saturating_sub(1);
        if self.sub_counter == 0 {
            if self.timer == 0 {
                self.timer = 0xFF;
                self.underflowed = true;
                self.timer_irq_flag = true;
                self.underflow_this_cycle = true;
                self.sub_counter = 1;
            } else {
                self.timer -= 1;
                self.sub_counter = if self.underflowed { 1 } else { self.interval };
            }
        }
    }

    /// Advances the RIOT interval timer by `cycles` clock ticks.
    #[inline]
    pub fn tick_many(&mut self, mut cycles: u32) {
        while cycles > 0 {
            if !self.underflowed && cycles < u32::from(self.sub_counter) {
                self.sub_counter -= cycles as u16;
                self.underflow_this_cycle = false;
                return;
            }
            self.tick();
            cycles -= 1;
        }
    }

    /// Reads a RIOT I/O or timer register (`addr` in `$0280..=$029F`, decoded via `addr & 0x07`).
    pub fn read_reg(&mut self, addr: u16) -> u8 {
        if (addr & 0x04) == 0 {
            match addr & 0x03 {
                0x00 => self.effective_swcha(),
                0x01 => self.swacnt,
                0x02 => self.effective_swchb(),
                0x03 => self.swbcnt,
                _ => 0xFF,
            }
        } else if (addr & 0x01) == 0 {
            // INTIM ($284 / $28C): reads timer, updates timer IRQ enable from A3, clears flag
            // unless underflow happened on this exact cycle.
            self.timer_irq_enabled = (addr & 0x08) != 0;
            if !self.underflow_this_cycle {
                self.timer_irq_flag = false;
            }
            self.timer
        } else {
            // TIMINT / INSTAT ($285 / $28D): bit 7 = timer flag, bit 6 = PA7 edge flag.
            // Clears PA7 flag only; preserves timer flag!
            let val = (u8::from(self.timer_irq_flag) << 7) | (u8::from(self.pa7_irq_flag) << 6);
            self.pa7_irq_flag = false;
            val
        }
    }

    /// Side-effect-free register peek for debugger inspection.
    pub fn peek_reg(&self, addr: u16) -> u8 {
        if (addr & 0x04) == 0 {
            match addr & 0x03 {
                0x00 => self.effective_swcha(),
                0x01 => self.swacnt,
                0x02 => self.effective_swchb(),
                0x03 => self.swbcnt,
                _ => 0xFF,
            }
        } else if (addr & 0x01) == 0 {
            self.timer
        } else {
            (u8::from(self.timer_irq_flag) << 7) | (u8::from(self.pa7_irq_flag) << 6)
        }
    }

    /// Writes a RIOT I/O, PA7 edge-control, or interval timer register (`$0280..=$029F`).
    pub fn write_reg(&mut self, addr: u16, val: u8) {
        if (addr & 0x04) == 0 {
            match addr & 0x03 {
                0x00 => {
                    self.swcha_out = val;
                    self.check_pa7_edge();
                }
                0x01 => {
                    self.swacnt = val;
                    self.check_pa7_edge();
                }
                0x02 => self.swchb_out = val,
                0x03 => self.swbcnt = val,
                _ => {}
            }
        } else if (addr & 0x10) == 0 {
            // Write edge detect control ($284..$287)
            self.pa7_positive_edge = (addr & 0x01) != 0;
            self.pa7_irq_enabled = (addr & 0x02) != 0;
        } else {
            // Write interval timer ($294..$297, $29C..$29F)
            self.interval = match addr & 0x03 {
                0 => 1,
                1 => 8,
                2 => 64,
                _ => 1024,
            };
            self.timer_irq_enabled = (addr & 0x08) != 0;
            self.timer = val;
            self.underflowed = false;
            self.timer_irq_flag = false;
            // Real 6532 decrements `timer` 1 cycle after write, then every `interval` cycles.
            self.sub_counter = 1;
        }
    }

    pub fn save_state(&self) -> RiotState {
        RiotState {
            swcha_out: self.swcha_out,
            swacnt: self.swacnt,
            swchb_out: self.swchb_out,
            swbcnt: self.swbcnt,
            swcha_in: self.swcha_in,
            swchb_in: self.swchb_in,
            timer: self.timer,
            interval: self.interval,
            sub_counter: self.sub_counter,
            underflowed: self.underflowed,
            timer_irq_flag: self.timer_irq_flag,
            timer_irq_enabled: self.timer_irq_enabled,
            pa7_irq_flag: self.pa7_irq_flag,
            pa7_irq_enabled: self.pa7_irq_enabled,
            pa7_positive_edge: self.pa7_positive_edge,
            prev_pa7: self.prev_pa7,
            underflow_this_cycle: self.underflow_this_cycle,
        }
    }

    pub fn load_state(&mut self, s: &RiotState) {
        self.swcha_out = s.swcha_out;
        self.swacnt = s.swacnt;
        self.swchb_out = s.swchb_out;
        self.swbcnt = s.swbcnt;
        self.swcha_in = s.swcha_in;
        self.swchb_in = s.swchb_in;
        self.timer = s.timer;
        self.interval = s.interval.max(1);
        self.sub_counter = s.sub_counter.max(1);
        self.underflowed = s.underflowed;
        self.timer_irq_flag = s.timer_irq_flag;
        self.timer_irq_enabled = s.timer_irq_enabled;
        self.pa7_irq_flag = s.pa7_irq_flag;
        self.pa7_irq_enabled = s.pa7_irq_enabled;
        self.pa7_positive_edge = s.pa7_positive_edge;
        self.prev_pa7 = s.prev_pa7;
        self.underflow_this_cycle = s.underflow_this_cycle;
    }
}
