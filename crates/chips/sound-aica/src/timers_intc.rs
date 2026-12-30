// SPDX-License-Identifier: MIT
//! AICA 3 hardware timers (`TIMA`/`TIMB`/`TIMC`), dual ARM7/SH-4 interrupt controllers
//! (`SCIEB`/`SCIPD`/`SCIRE`/`SCILV0..2`/`INT_REQ`/`INT_CLR` and `MCIEB`/`MCIPD`/`MCIRE`),
//! and Sega Dreamcast AICA Real-Time Clock (`0x0071_0000..=0x0071_000F`).

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::AICA_SAMPLE_RATE_HZ;

/// AICA interrupt source bit positions (shared across `SCIEB`/`SCIPD`/`SCIRE` and
/// `MCIEB`/`MCIPD`/`MCIRE`).
pub mod irq_bit {
    /// External interrupt (bit 0).
    pub const EXTERNAL: u8 = 0;
    /// MIDI input interrupt (bit 3).
    pub const MIDI_IN: u8 = 3;
    /// DMA completion interrupt (bit 4).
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
    /// 44.1 kHz sample-interval interrupt (bit 10).
    pub const SAMPLE: u8 = 10;

    /// Valid 11-bit mask covering sources `0..=10`.
    pub const MASK: u16 = 0x07FF;
}

/// One of the 3 AICA 8-bit hardware timers (`TIMA`, `TIMB`, `TIMC`).
///
/// Each timer increments every `2^ctl` samples (`ctl` in `0..=7`, i.e., `1..=128` samples)
/// and raises its corresponding IRQ bit on `0xFF -> 0x00` wraparound.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AicaTimer {
    /// 8-bit up-counter (`TIMx`).
    pub counter: u8,
    /// 3-bit prescaler control (`TxCTL`, period = `1 << ctl` samples).
    pub ctl: u8,
    /// Internal sample sub-counter (`0..(1 << ctl)`).
    pub prescaler: u16,
}

impl AicaTimer {
    /// Construct a zeroed timer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            counter: 0,
            ctl: 0,
            prescaler: 0,
        }
    }

    /// Reset timer state.
    #[inline]
    pub fn reset(&mut self) {
        self.counter = 0;
        self.ctl = 0;
        self.prescaler = 0;
    }

    /// Read packed 16-bit register (`(ctl << 8) | counter`).
    #[inline]
    pub const fn read_reg(&self) -> u16 {
        ((self.ctl as u16 & 0x7) << 8) | (self.counter as u16)
    }

    /// Write masked 16-bit register (`mask`: `0x00FF` low byte, `0xFF00` high byte, `0xFFFF` full).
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

/// AICA Timers (`TIMA`, `TIMB`, `TIMC`) and Dual Interrupt Controllers (ARM7 Sound CPU & SH-4 Main CPU).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AicaIntc {
    /// Timers A (`0`), B (`1`), and C (`2`).
    pub timers: [AicaTimer; 3],
    /// ARM7 Sound CPU Interrupt Enable (`0x289C`).
    pub scieb: u16,
    /// ARM7 Sound CPU Interrupt Pending (`0x28A0`).
    pub scipd: u16,
    /// ARM7 Sound CPU Interrupt Level bit-plane 0 (`0x28A8`).
    pub scilv0: u16,
    /// ARM7 Sound CPU Interrupt Level bit-plane 1 (`0x28AC`).
    pub scilv1: u16,
    /// ARM7 Sound CPU Interrupt Level bit-plane 2 (`0x28B0`).
    pub scilv2: u16,
    /// Latched highest pending ARM7 FIQ priority level (`0x2D00`, `0..=7`).
    pub int_req: u8,
    /// SH-4 Main CPU Interrupt Enable (`0x28B4`).
    pub mcieb: u16,
    /// SH-4 Main CPU Interrupt Pending (`0x28B8`).
    pub mcipd: u16,
}

impl AicaIntc {
    /// Construct a fresh, zeroed timer/INTC block.
    pub const fn new() -> Self {
        Self {
            timers: [AicaTimer::new(), AicaTimer::new(), AicaTimer::new()],
            scieb: 0,
            scipd: 0,
            scilv0: 0,
            scilv1: 0,
            scilv2: 0,
            int_req: 0,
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
        self.int_req = 0;
        self.mcieb = 0;
        self.mcipd = 0;
    }

    /// Compute the 3-bit priority level (`0..=7`) configured in `SCILV0..2` for source bit `src`.
    ///
    /// On Yamaha SCSP/AICA hardware, `SCILV0..2` are 8-bit bit-planes where bits `0..=6` map
    /// 1:1 to interrupt sources `0..=6` and bit `7` covers sources `7..=10`. If a caller also
    /// programs bits `8..=10` directly in `SCILV0..2`, that explicit bit takes precedence when
    /// non-zero, falling back to hardware bit `7`.
    #[inline]
    pub const fn arm_source_level(&self, src: u8) -> u8 {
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

    /// Compute the current highest enabled pending ARM7 interrupt priority level (`0..=7`).
    #[inline]
    pub fn compute_pending_arm_level(&self) -> u8 {
        let active = self.scipd & self.scieb & irq_bit::MASK;
        if active == 0 {
            return 0;
        }
        let mut max_lvl = 0u8;
        let mut bit = 0u8;
        while bit <= 10 {
            if (active & (1u16 << bit)) != 0 {
                let lvl = self.arm_source_level(bit);
                if lvl > max_lvl {
                    max_lvl = lvl;
                }
            }
            bit += 1;
        }
        max_lvl
    }

    /// Re-evaluate pending ARM7 interrupts and latch any higher priority into `INT_REQ`.
    #[inline]
    pub fn refresh_arm_latch(&mut self) {
        let live = self.compute_pending_arm_level();
        if live > self.int_req {
            self.int_req = live;
        }
    }

    /// Acknowledge/clear the latched ARM7 interrupt (`INT_CLR` `0x2D04`) and immediately
    /// re-evaluate any remaining pending enabled interrupts.
    #[inline]
    pub fn clear_arm_int_req(&mut self) {
        self.int_req = self.compute_pending_arm_level();
    }

    /// Returns `true` when the ARM7 `FIQ` input line should be asserted (`INT_REQ > 0`).
    #[inline]
    pub const fn fiq_asserted(&self) -> bool {
        self.int_req > 0
    }

    /// Returns `true` when an unmasked interrupt is pending for the SH-4 main CPU (`MCIPD & MCIEB != 0`).
    #[inline]
    pub const fn sh4_irq_pending(&self) -> bool {
        (self.mcipd & self.mcieb & irq_bit::MASK) != 0
    }

    /// Raise interrupt source bit `bit` (`0..=10`) in both ARM7 (`SCIPD`) and SH-4 (`MCIPD`).
    #[inline]
    pub fn raise_irq(&mut self, bit: u8) {
        if bit <= 10 {
            let mask = 1u16 << bit;
            self.scipd |= mask;
            self.mcipd |= mask;
            self.refresh_arm_latch();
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

    /// Read a 16-bit timer/INTC register at aligned offset (`0x2890..=0x28BC`, `0x2D00`, `0x2D04`).
    #[inline]
    pub fn read_reg(&self, aligned_offset: u32) -> u16 {
        match aligned_offset {
            0x2890 => self.timers[0].read_reg(),
            0x2894 => self.timers[1].read_reg(),
            0x2898 => self.timers[2].read_reg(),
            0x289C => self.scieb,
            0x28A0 => self.scipd,
            0x28A4 => 0, // SCIRE is write-only
            0x28A8 => self.scilv0,
            0x28AC => self.scilv1,
            0x28B0 => self.scilv2,
            0x28B4 => self.mcieb,
            0x28B8 => self.mcipd,
            0x28BC => 0, // MCIRE is write-only
            0x2D00 => u16::from(self.int_req & 0x07),
            0x2D04 => 0, // INT_CLR is write-only
            _ => 0,
        }
    }

    /// Write a masked 16-bit timer/INTC register.
    ///
    /// Returns `true` if ARM7 FIQ state may have changed (so the ARM bus can sync `fiq_line`).
    #[inline]
    pub fn write_reg(&mut self, aligned_offset: u32, val: u16, mask: u16) -> bool {
        let masked_val = val & mask;
        match aligned_offset {
            0x2890 => {
                self.timers[0].write_reg(val, mask);
                false
            }
            0x2894 => {
                self.timers[1].write_reg(val, mask);
                false
            }
            0x2898 => {
                self.timers[2].write_reg(val, mask);
                false
            }
            0x289C => {
                self.scieb = ((self.scieb & !mask) | masked_val) & irq_bit::MASK;
                self.refresh_arm_latch();
                true
            }
            0x28A0 => {
                // Only bit 5 (CPU software interrupt) is writable in SCIPD.
                let sw_bit = 1u16 << irq_bit::CPU_SW;
                if (masked_val & sw_bit) != 0 {
                    self.scipd |= sw_bit;
                    self.refresh_arm_latch();
                    return true;
                }
                false
            }
            0x28A4 => {
                // SCIRE: write-1-to-clear bits in SCIPD.
                self.scipd &= !masked_val;
                true
            }
            0x28A8 => {
                self.scilv0 = ((self.scilv0 & !mask) | masked_val) & irq_bit::MASK;
                self.refresh_arm_latch();
                true
            }
            0x28AC => {
                self.scilv1 = ((self.scilv1 & !mask) | masked_val) & irq_bit::MASK;
                self.refresh_arm_latch();
                true
            }
            0x28B0 => {
                self.scilv2 = ((self.scilv2 & !mask) | masked_val) & irq_bit::MASK;
                self.refresh_arm_latch();
                true
            }
            0x28B4 => {
                self.mcieb = ((self.mcieb & !mask) | masked_val) & irq_bit::MASK;
                false
            }
            0x28B8 => {
                // Only bit 5 (CPU software interrupt) is writable in MCIPD.
                let sw_bit = 1u16 << irq_bit::CPU_SW;
                if (masked_val & sw_bit) != 0 {
                    self.mcipd |= sw_bit;
                }
                false
            }
            0x28BC => {
                // MCIRE: write-1-to-clear bits in MCIPD.
                self.mcipd &= !masked_val;
                false
            }
            0x2D04 => {
                // INT_CLR: acknowledge latched FIQ and re-evaluate remaining pending ARM IRQs.
                self.clear_arm_int_req();
                true
            }
            _ => false,
        }
    }
}

/// Seconds between Dreamcast RTC epoch (`1950-01-01 00:00:00 UTC`) and Unix epoch (`1970-01-01`).
pub const DC_RTC_UNIX_EPOCH_OFFSET: u32 = 631_152_000;

/// Default Dreamcast RTC second counter (`2000-01-01 00:00:00 UTC`:
/// `1_577_836_800` seconds since `1950-01-01`, Unix timestamp `946_684_800`).
///
/// Always `>= DC_RTC_UNIX_EPOCH_OFFSET` with `year >= 2000` so KOS `rtc_unix_secs()` never
/// underflows to `2086-02-06` and hardware self-tests checking `year >= 2000` pass.
pub const DC_RTC_DEFAULT_SECONDS: u32 = 1_577_836_800;

/// Sega Dreamcast AICA Real-Time Clock (`0x0071_0000..=0x0071_000F`).
///
/// Tracks a 32-bit second counter split across `RTC_HI` (`0x0071_0000`, upper 16 bits) and
/// `RTC_LO` (`0x0071_0004`, lower 16 bits), gated by `RTC_CTRL` (`0x0071_0008`, bit 0 write-enable).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AicaRtc {
    /// 32-bit RTC second counter (Dreamcast epoch: seconds since 1950-01-01 00:00:00 UTC).
    pub seconds: u32,
    /// Sub-second 44.1 kHz sample accumulator (`0..44_100`).
    pub sample_acc: u32,
    /// Write-enable latch (`RTC_CTRL` bit 0).
    pub write_enable: bool,
}

impl Default for AicaRtc {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl AicaRtc {
    /// Construct an RTC initialized to [`DC_RTC_DEFAULT_SECONDS`] (`2000-01-01 00:00:00 UTC`)
    /// with write protection enabled.
    #[inline]
    pub const fn new() -> Self {
        Self {
            seconds: DC_RTC_DEFAULT_SECONDS,
            sample_acc: 0,
            write_enable: false,
        }
    }

    /// Construct an RTC initialized to a specific 32-bit timestamp (in seconds).
    #[inline]
    pub const fn with_seconds(seconds: u32) -> Self {
        Self {
            seconds,
            sample_acc: 0,
            write_enable: false,
        }
    }

    /// Reset RTC to [`DC_RTC_DEFAULT_SECONDS`], clearing sub-second accumulator and write-enable.
    #[inline]
    pub fn reset(&mut self) {
        self.seconds = DC_RTC_DEFAULT_SECONDS;
        self.sample_acc = 0;
        self.write_enable = false;
    }

    /// Advance the RTC by one `44.1 kHz` sample; increments `seconds` every `44,100` samples.
    #[inline]
    pub fn tick_sample(&mut self) {
        self.sample_acc += 1;
        if self.sample_acc >= AICA_SAMPLE_RATE_HZ {
            self.sample_acc = 0;
            self.seconds = self.seconds.wrapping_add(1);
        }
    }

    /// Advance the RTC by exactly one second.
    #[inline]
    pub fn tick_second(&mut self) {
        self.seconds = self.seconds.wrapping_add(1);
    }

    /// Read a 32-bit RTC register at offset relative to `0x0071_0000` (`0x00`, `0x04`, `0x08`).
    #[inline]
    pub const fn read_u32(&self, offset: u32) -> u32 {
        match offset & 0x0C {
            0x00 => (self.seconds >> 16) & 0xFFFF,
            0x04 => self.seconds & 0xFFFF,
            0x08 => self.write_enable as u32,
            _ => 0,
        }
    }

    /// Write a 32-bit RTC register at offset relative to `0x0071_0000` (`0x00`, `0x04`, `0x08`).
    #[inline]
    pub fn write_u32(&mut self, offset: u32, val: u32) {
        match offset & 0x0C {
            0x00 => {
                if self.write_enable {
                    self.seconds = (self.seconds & 0x0000_FFFF) | ((val & 0xFFFF) << 16);
                    self.sample_acc = 0;
                }
            }
            0x04 => {
                if self.write_enable {
                    self.seconds = (self.seconds & 0xFFFF_0000) | (val & 0xFFFF);
                    self.sample_acc = 0;
                }
            }
            0x08 => {
                self.write_enable = (val & 1) != 0;
            }
            _ => {}
        }
    }
}
