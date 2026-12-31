// SPDX-License-Identifier: MIT
//! SCSP 3 hardware timers (`TIMA`/`TIMB`/`TIMC`) and dual interrupt controllers:
//! - Sound CPU (external Motorola 68EC000): `SCIEB` (`0x41E`), `SCIPD` (`0x420`),
//!   `SCIRE` (`0x422`), and 3-bit priority level planes `SCILV0..2` (`0x424..=0x428`)
//!   encoding the external M68k `IPL2..IPL0` (`0..=7`).
//! - Main CPU (SH-2 via SCU Sound Request IRQ): `MCIEB` (`0x42A`), `MCIPD` (`0x42C`),
//!   and `MCIRE` (`0x42E`).

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// SCSP interrupt source bit positions (shared across `SCIEB`/`SCIPD`/`SCIRE` and
/// `MCIEB`/`MCIPD`/`MCIRE`).
pub mod irq_bit {
    /// External interrupt 0 (bit 0).
    pub const EXTERNAL_0: u8 = 0;
    /// External interrupt 1 (bit 1).
    pub const EXTERNAL_1: u8 = 1;
    /// External interrupt 2 (bit 2).
    pub const EXTERNAL_2: u8 = 2;
    /// MIDI input interrupt (bit 3).
    pub const MIDI_IN: u8 = 3;
    /// SCSP internal DMA completion interrupt (bit 4).
    pub const DMA_END: u8 = 4;
    /// CPU software-triggered interrupt (bit 5; writable via `SCIPD`/`MCIPD`).
    pub const CPU_SW: u8 = 5;
    /// Timer A (`TIMA`) overflow interrupt (bit 6).
    pub const TIMER_A: u8 = 6;
    /// Timer B (`TIMB`) overflow interrupt (bit 7).
    pub const TIMER_B: u8 = 7;
    /// Timer C (`TIMC`) overflow interrupt (bit 8).
    pub const TIMER_C: u8 = 8;
    /// MIDI output interrupt (bit 9).
    pub const MIDI_OUT: u8 = 9;
    /// `44.1 kHz` sample-interval interrupt (bit 10).
    pub const SAMPLE: u8 = 10;

    /// Valid 11-bit mask covering sources `0..=10`.
    pub const MASK: u16 = 0x07FF;
}

/// One of the 3 SCSP 8-bit hardware timers (`TIMA`, `TIMB`, `TIMC`).
///
/// Increments every `2^ctl` samples (`ctl` in `0..=7`, i.e., `1..=128` samples)
/// and raises its corresponding IRQ bit on `0xFF -> 0x00` wraparound.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ScspTimer {
    /// 8-bit up-counter (`TIMx`).
    pub counter: u8,
    /// 3-bit prescaler control (`TxCTL`, period = `1 << ctl` samples).
    pub ctl: u8,
    /// Internal sample sub-counter (`0..(1 << ctl)`).
    pub prescaler: u16,
}

impl ScspTimer {
    /// Construct a zeroed timer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            counter: 0,
            ctl: 0,
            prescaler: 0,
        }
    }

    /// Reset timer counter, control, and prescaler.
    #[inline]
    pub fn reset(&mut self) {
        self.counter = 0;
        self.ctl = 0;
        self.prescaler = 0;
    }

    /// Read packed 16-bit register (`(ctl << 8) | counter`).
    #[inline]
    pub const fn read_reg(&self) -> u16 {
        (((self.ctl & 0x07) as u16) << 8) | (self.counter as u16)
    }

    /// Write masked 16-bit register (`0x00FF` counter, `0xFF00` prescaler `TxCTL`, `0xFFFF` both).
    #[inline]
    pub fn write_reg(&mut self, val: u16, mask: u16) {
        if (mask & 0x00FF) != 0 {
            self.counter = val as u8;
            self.prescaler = 0;
        }
        if (mask & 0xFF00) != 0 {
            self.ctl = ((val >> 8) & 0x07) as u8;
            self.prescaler = 0;
        }
    }

    /// Advance the timer by one `44.1 kHz` sample. Returns `true` on `0xFF -> 0x00` overflow.
    #[inline]
    pub fn step_sample(&mut self) -> bool {
        let period = 1u16 << (self.ctl & 0x07);
        self.prescaler = self.prescaler.wrapping_add(1);
        if self.prescaler >= period {
            self.prescaler = 0;
            let (next, overflow) = self.counter.overflowing_add(1);
            self.counter = next;
            overflow
        } else {
            false
        }
    }
}

/// SCSP Timers (`TIMA`, `TIMB`, `TIMC`) and Dual Interrupt Controllers
/// (Motorola 68EC000 Sound CPU & SH-2 SCU Main CPU).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ScspIntc {
    /// Timers A (`0`), B (`1`), and C (`2`).
    pub timers: [ScspTimer; 3],
    /// M68k Sound CPU Interrupt Enable (`0x41E`).
    pub scieb: u16,
    /// M68k Sound CPU Interrupt Pending (`0x420`).
    pub scipd: u16,
    /// M68k Sound CPU Interrupt Level bit-plane 0 (`0x424`).
    pub scilv0: u16,
    /// M68k Sound CPU Interrupt Level bit-plane 1 (`0x426`).
    pub scilv1: u16,
    /// M68k Sound CPU Interrupt Level bit-plane 2 (`0x428`).
    pub scilv2: u16,
    /// SH-2 SCU Main CPU Interrupt Enable (`0x42A`).
    pub mcieb: u16,
    /// SH-2 SCU Main CPU Interrupt Pending (`0x42C`).
    pub mcipd: u16,
}

impl ScspIntc {
    /// Construct a fresh, zeroed timer/INTC block.
    pub const fn new() -> Self {
        Self {
            timers: [ScspTimer::new(), ScspTimer::new(), ScspTimer::new()],
            scieb: 0,
            scipd: 0,
            scilv0: 0,
            scilv1: 0,
            scilv2: 0,
            mcieb: 0,
            mcipd: 0,
        }
    }

    /// Reset all timers and interrupt state.
    pub fn reset(&mut self) {
        for t in &mut self.timers {
            t.reset();
        }
        self.scieb = 0;
        self.scipd = 0;
        self.scilv0 = 0;
        self.scilv1 = 0;
        self.scilv2 = 0;
        self.mcieb = 0;
        self.mcipd = 0;
    }

    /// Compute the 3-bit M68k IPL priority level (`0..=7`) configured in `SCILV0..2` for `src`.
    ///
    /// On Yamaha YMF292-F SCSP hardware, `SCILV0..2` are 8-bit bit-planes where bits `0..=6` map
    /// 1:1 to interrupt sources `0..=6` and bit `7` is shared across sources `7..=10` (`TIMER_B`,
    /// `TIMER_C`, `MIDI_OUT`, `SAMPLE`). If explicit bits `8..=10` are programmed non-zero, those
    /// take precedence, otherwise hardware bit `7` is used.
    #[inline]
    pub const fn m68k_source_level(&self, src: u8) -> u8 {
        if src <= 7 {
            let b0 = ((self.scilv0 >> src) & 1) as u8;
            let b1 = ((self.scilv1 >> src) & 1) as u8;
            let b2 = ((self.scilv2 >> src) & 1) as u8;
            b0 | (b1 << 1) | (b2 << 2)
        } else if src <= 10 {
            let e0 = ((self.scilv0 >> src) & 1) as u8;
            let e1 = ((self.scilv1 >> src) & 1) as u8;
            let e2 = ((self.scilv2 >> src) & 1) as u8;
            let exact = e0 | (e1 << 1) | (e2 << 2);
            if exact != 0 {
                exact
            } else {
                let b0 = ((self.scilv0 >> 7) & 1) as u8;
                let b1 = ((self.scilv1 >> 7) & 1) as u8;
                let b2 = ((self.scilv2 >> 7) & 1) as u8;
                b0 | (b1 << 1) | (b2 << 2)
            }
        } else {
            0
        }
    }

    /// Compute the priority-encoded 3-bit M68k Interrupt Priority Level (`IPL2..IPL0`, `0..=7`)
    /// across all currently pending enabled Sound CPU interrupt sources (`SCIPD & SCIEB`).
    #[inline]
    pub const fn m68k_ipl(&self) -> u8 {
        let active = self.scipd & self.scieb & irq_bit::MASK;
        if active == 0 {
            return 0;
        }
        let mut max_lvl = 0u8;
        let mut bit = 0u8;
        while bit <= 10 {
            if (active & (1u16 << bit)) != 0 {
                let lvl = self.m68k_source_level(bit);
                if lvl > max_lvl {
                    max_lvl = lvl;
                }
            }
            bit += 1;
        }
        max_lvl
    }

    /// Returns `true` when an unmasked interrupt is pending for the SH-2 SCU Sound Request line
    /// (`MCIPD & MCIEB != 0`).
    #[inline]
    pub const fn sh2_irq_pending(&self) -> bool {
        (self.mcipd & self.mcieb & irq_bit::MASK) != 0
    }

    /// Raise interrupt source bit `bit` (`0..=10`) in both M68k (`SCIPD`) and SH-2 (`MCIPD`).
    #[inline]
    pub fn raise_irq(&mut self, bit: u8) {
        if bit <= 10 {
            let mask = 1u16 << bit;
            self.scipd |= mask;
            self.mcipd |= mask;
        }
    }

    /// Advance all 3 hardware timers by one `44.1 kHz` sample and raise Timer/Sample IRQs.
    #[inline]
    pub fn step_sample(&mut self) {
        if self.timers[0].step_sample() {
            self.raise_irq(irq_bit::TIMER_A);
        }
        if self.timers[1].step_sample() {
            self.raise_irq(irq_bit::TIMER_B);
        }
        if self.timers[2].step_sample() {
            self.raise_irq(irq_bit::TIMER_C);
        }
        self.raise_irq(irq_bit::SAMPLE);
    }

    /// Read a 16-bit timer/INTC register at aligned offset (`0x418..=0x42E`).
    #[inline]
    pub const fn read_reg(&self, aligned_offset: u32) -> u16 {
        match aligned_offset {
            0x418 => self.timers[0].read_reg(),
            0x41A => self.timers[1].read_reg(),
            0x41C => self.timers[2].read_reg(),
            0x41E => self.scieb,
            0x420 => self.scipd,
            0x422 => 0, // SCIRE is write-only
            0x424 => self.scilv0,
            0x426 => self.scilv1,
            0x428 => self.scilv2,
            0x42A => self.mcieb,
            0x42C => self.mcipd,
            0x42E => 0, // MCIRE is write-only
            _ => 0,
        }
    }

    /// Write a masked 16-bit timer/INTC register at aligned offset (`0x418..=0x42E`).
    #[inline]
    pub fn write_reg(&mut self, aligned_offset: u32, val: u16, mask: u16) {
        let masked_val = val & mask;
        match aligned_offset {
            0x418 => self.timers[0].write_reg(val, mask),
            0x41A => self.timers[1].write_reg(val, mask),
            0x41C => self.timers[2].write_reg(val, mask),
            0x41E => {
                self.scieb = ((self.scieb & !mask) | masked_val) & irq_bit::MASK;
            }
            0x420 => {
                // Only bit 5 (CPU software interrupt) is writable in SCIPD.
                let sw_bit = 1u16 << irq_bit::CPU_SW;
                if (masked_val & sw_bit) != 0 {
                    self.scipd |= sw_bit;
                }
            }
            0x422 => {
                // SCIRE: write-1-to-clear bits in SCIPD.
                self.scipd &= !masked_val;
            }
            0x424 => {
                self.scilv0 = ((self.scilv0 & !mask) | masked_val) & irq_bit::MASK;
            }
            0x426 => {
                self.scilv1 = ((self.scilv1 & !mask) | masked_val) & irq_bit::MASK;
            }
            0x428 => {
                self.scilv2 = ((self.scilv2 & !mask) | masked_val) & irq_bit::MASK;
            }
            0x42A => {
                self.mcieb = ((self.mcieb & !mask) | masked_val) & irq_bit::MASK;
            }
            0x42C => {
                // Only bit 5 (CPU software interrupt) is writable in MCIPD.
                let sw_bit = 1u16 << irq_bit::CPU_SW;
                if (masked_val & sw_bit) != 0 {
                    self.mcipd |= sw_bit;
                }
            }
            0x42E => {
                // MCIRE: write-1-to-clear bits in MCIPD.
                self.mcipd &= !masked_val;
            }
            _ => {}
        }
    }
}
