// SPDX-License-Identifier: MIT
//! Nintendo Virtual Boy Region 2 (`$0200_0000..$02FF_FFFF`) Hardware Control Registers:
//! - Programmable 16-bit hardware Timer (`TLR` `$18`, `THR` `$1C`, `TCR` `$20`) with exact
//!   `100 µs` (`2_000` cycles) and `20 µs` (`400` cycles) down-counting clocks and Level 1 IRQ.
//! - Wait Control Register (`WCR` `$24`) governing Cartridge ROM / Expansion wait states.
//! - Link Port communication stub registers (`CCR` `$00`, `CCSR` `$04`, `CDTR` `$08`, `CDRR` `$0C`).

use serde::{Deserialize, Serialize};

/// Hardware Timer `100 µs` clock period in 20 MHz CPU cycles (`T-Clk-Sel == 0`).
pub const VB_TIMER_PERIOD_100US: u32 = 2_000;

/// Hardware Timer `20 µs` clock period in 20 MHz CPU cycles (`T-Clk-Sel == 1`).
pub const VB_TIMER_PERIOD_20US: u32 = 400;

/// Hardware duration of an 8-bit Link Port serial transfer (`~160 µs = 3_200` cycles @ 20 MHz).
pub const VB_LINK_TRANSFER_CYCLES: u32 = 3_200;

/// Link Port Communication Control Register (`CCR`, `$0200_0000`) bit definitions.
pub mod ccr_bits {
    /// Communication in progress status (`bit 1`, read-only: `1` = busy, `0` = idle).
    pub const C_STAT: u8 = 1 << 1;
    /// Start 8-bit serial transfer (`bit 2`, write-only strobe; reads as `1`).
    pub const C_START: u8 = 1 << 2;
    /// Remote / External clock select (`bit 4`: `0` = internal clock, `1` = external clock).
    pub const C_REMOTE: u8 = 1 << 4;
    /// Link Communication Interrupt Inhibit (`bit 7`: `1` masks/clears Level 3 IRQ, `0` enables).
    pub const C_INT_INH: u8 = 1 << 7;
    /// Bits that always read back as `1` on hardware (`bits 6, 5, 3, 2, 0` = `0x6D`).
    pub const READ_ONE_MASK: u8 = 0x6D;
}

/// Timer Control Register (`TCR`, `$0200_0020`) bit definitions.
pub mod tcr_bits {
    /// Timer Enable (`bit 0`: `1` = counting down).
    pub const T_ENB: u8 = 1 << 0;
    /// Zero Status flag (`bit 1`, read-only: set to `1` when counter hits `0`).
    pub const Z_STAT: u8 = 1 << 1;
    /// Zero Status Clear (`bit 2`, write-only: writing `1` clears `Z_STAT` & Timer IRQ).
    pub const Z_STAT_CLR: u8 = 1 << 2;
    /// Timer Interrupt Enable (`bit 3`: asserts V810 Level 1 IRQ while `Z_STAT == 1`).
    pub const T_INT: u8 = 1 << 3;
    /// Timer Clock Select (`bit 4`: `0` = `100 µs` / 2000 cyc, `1` = `20 µs` / 400 cyc).
    pub const T_CLK_SEL: u8 = 1 << 4;
}

/// Hardware 16-bit Programmable Timer (`TLR`/`THR`/`TCR`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VbTimer {
    /// Reload value latched by writes to `TLR` (`$18`) and `THR` (`$1C`).
    pub reload: u16,
    /// Current 16-bit down-counter value.
    pub counter: u16,
    /// Latched control flags (`T_ENB`, `T_INT`, `T_CLK_SEL`).
    pub control: u8,
    /// Zero-status / interrupt latch (`Z_STAT`, cleared via `Z_STAT_CLR`).
    pub z_stat: bool,
    /// Remaining CPU cycles until the next timer tick (`1..=period`).
    pub prescaler: u32,
}

impl Default for VbTimer {
    fn default() -> Self {
        Self::new()
    }
}

impl VbTimer {
    /// Constructs power-on reset timer state (`disabled`, `100 µs` clock).
    pub const fn new() -> Self {
        Self {
            reload: 0xFFFF,
            counter: 0xFFFF,
            control: 0,
            z_stat: false,
            prescaler: VB_TIMER_PERIOD_100US,
        }
    }

    /// Resets timer to power-on defaults.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Active prescaler tick period in CPU cycles (`400` for `20 µs`, `2_000` for `100 µs`).
    #[inline]
    pub const fn tick_period_cycles(&self) -> u32 {
        if (self.control & tcr_bits::T_CLK_SEL) != 0 {
            VB_TIMER_PERIOD_20US
        } else {
            VB_TIMER_PERIOD_100US
        }
    }

    /// True if timer counting is currently enabled (`T_ENB == 1`).
    #[inline]
    pub const fn enabled(&self) -> bool {
        (self.control & tcr_bits::T_ENB) != 0
    }

    /// True if Level 1 Timer IRQ is currently asserted (`Z_STAT && T_INT`).
    #[inline]
    pub const fn irq_active(&self) -> bool {
        self.z_stat && (self.control & tcr_bits::T_INT) != 0
    }

    /// Reads `TLR` (`$0200_0018`): current counter low byte.
    #[inline]
    pub const fn read_tlr(&self) -> u8 {
        (self.counter & 0xFF) as u8
    }

    /// Reads `THR` (`$0200_001C`): current counter high byte.
    #[inline]
    pub const fn read_thr(&self) -> u8 {
        (self.counter >> 8) as u8
    }

    /// Writes `TLR` (`$0200_0018`): updates reload low byte, reloads full 16-bit counter,
    /// and resets the prescaler wait interval per hardware spec.
    #[inline]
    pub fn write_tlr(&mut self, val: u8) {
        self.reload = (self.reload & 0xFF00) | u16::from(val);
        self.counter = self.reload;
        self.prescaler = self.tick_period_cycles();
    }

    /// Writes `THR` (`$0200_001C`): updates reload high byte, reloads full 16-bit counter,
    /// and resets the prescaler wait interval per hardware spec.
    #[inline]
    pub fn write_thr(&mut self, val: u8) {
        self.reload = (self.reload & 0x00FF) | (u16::from(val) << 8);
        self.counter = self.reload;
        self.prescaler = self.tick_period_cycles();
    }

    /// Reads `TCR` (`$0200_0020`): bits `7..=5` read as `1` (`0xE0`).
    #[inline]
    pub const fn read_tcr(&self) -> u8 {
        let z = if self.z_stat { tcr_bits::Z_STAT } else { 0 };
        0xE0 | (self.control & (tcr_bits::T_ENB | tcr_bits::T_INT | tcr_bits::T_CLK_SEL)) | z
    }

    /// Writes `TCR` (`$0200_0020`). Returns `true` if timing or IRQ state changed.
    pub fn write_tcr(&mut self, val: u8) -> bool {
        let prev_enabled = self.enabled();
        let prev_clk = self.control & tcr_bits::T_CLK_SEL;
        let prev_irq = self.irq_active();

        if (val & tcr_bits::Z_STAT_CLR) != 0 {
            self.z_stat = false;
        }

        self.control = val & (tcr_bits::T_ENB | tcr_bits::T_INT | tcr_bits::T_CLK_SEL);
        let new_enabled = self.enabled();
        let new_clk = self.control & tcr_bits::T_CLK_SEL;

        if (!prev_enabled && new_enabled) || (prev_clk != new_clk) {
            self.prescaler = self.tick_period_cycles();
        }

        prev_enabled != new_enabled || prev_clk != new_clk || prev_irq != self.irq_active()
    }

    /// Advances the hardware timer by `cycles` CPU cycles (at 20 MHz).
    #[inline]
    pub fn tick(&mut self, mut cycles: u32) {
        if !self.enabled() || cycles == 0 {
            return;
        }
        let period = self.tick_period_cycles();
        while cycles >= self.prescaler {
            cycles -= self.prescaler;
            self.prescaler = period;

            if self.counter == 0 {
                self.counter = self.reload;
            }
            self.counter = self.counter.wrapping_sub(1);
            if self.counter == 0 {
                self.z_stat = true;
            }
        }
        self.prescaler -= cycles;
    }

    /// CPU cycles until the next zero-crossing event (or `u32::MAX` if disabled).
    #[inline]
    pub const fn cycles_to_next_zero(&self) -> u32 {
        if !self.enabled() {
            return u32::MAX;
        }
        let period = self.tick_period_cycles();
        let ticks_remaining = if self.counter == 0 {
            if self.reload == 0 {
                65_536u64
            } else {
                self.reload as u64
            }
        } else {
            self.counter as u64
        };
        let cyc = (self.prescaler as u64)
            .saturating_add(ticks_remaining.saturating_sub(1) * (period as u64));
        if cyc > u32::MAX as u64 {
            u32::MAX
        } else {
            cyc as u32
        }
    }
}

/// Link port communication registers (`$00..$0C`) and Wait Control Register (`WCR` `$24`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VbMiscHwRegs {
    /// Link Communication Control Register (`CCR` `$0200_0000`).
    pub ccr: u8,
    /// Link Comms Control Status Register (`CCSR` `$0200_0004`).
    pub ccsr: u8,
    /// Link Transmitted Data Register (`CDTR` `$0200_0008`).
    pub cdtr: u8,
    /// Link Received Data Register (`CDRR` `$0200_000C`).
    pub cdrr: u8,
    /// Wait Control Register (`WCR` `$0200_0024`: bit 0 = ROM wait, bit 1 = Expansion wait).
    pub wcr: u8,
    /// Remaining CPU cycles for an active Link Port transfer (`0` = idle).
    pub link_transfer_cycles: u32,
    /// Pending Level 3 Link IRQ (`$FFFF_FE30`) latch (cleared by `C_INT_INH = 1` or new transfer).
    pub link_irq_pending: bool,
}

impl Default for VbMiscHwRegs {
    fn default() -> Self {
        Self::new()
    }
}

impl VbMiscHwRegs {
    pub const fn new() -> Self {
        Self {
            ccr: ccr_bits::READ_ONE_MASK,
            ccsr: 0xFF,
            cdtr: 0x00,
            cdrr: 0xFF,
            wcr: 0x00,
            link_transfer_cycles: 0,
            link_irq_pending: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Reads `CCR` (`$0200_0000`): reports live `C_STAT` busy flag (`bit 1`) and hardware `1` bits.
    #[inline]
    pub const fn read_ccr(&self) -> u8 {
        let busy = if self.link_transfer_cycles > 0 {
            ccr_bits::C_STAT
        } else {
            0
        };
        (self.ccr & (ccr_bits::C_INT_INH | ccr_bits::C_REMOTE)) | ccr_bits::READ_ONE_MASK | busy
    }

    /// Writes `CCR` (`$0200_0000`). Starts a transfer when `C_START` (`bit 2`) is set,
    /// clears Level 3 Link IRQ when `C_INT_INH` (`bit 7`) is set. Returns `true` if
    /// transfer timing or Link IRQ state changed.
    #[inline]
    pub fn write_ccr(&mut self, val: u8) -> bool {
        let prev_irq = self.link_irq_active();
        let prev_busy = self.link_transfer_cycles > 0;

        self.ccr = (val & (ccr_bits::C_INT_INH | ccr_bits::C_REMOTE)) | ccr_bits::READ_ONE_MASK;

        if (val & ccr_bits::C_INT_INH) != 0 {
            self.link_irq_pending = false;
        }

        if (val & ccr_bits::C_START) != 0 && self.link_transfer_cycles == 0 {
            self.link_transfer_cycles = VB_LINK_TRANSFER_CYCLES;
            self.link_irq_pending = false;
        }

        prev_irq != self.link_irq_active() || prev_busy != (self.link_transfer_cycles > 0)
    }

    /// Advances an active Link Port transfer by `cycles` CPU cycles, clearing `C_STAT`
    /// and asserting Level 3 Link IRQ (`$FFFF_FE30`) if unmasked on completion.
    #[inline]
    pub fn tick(&mut self, cycles: u32) {
        if self.link_transfer_cycles == 0 || cycles == 0 {
            return;
        }
        if cycles >= self.link_transfer_cycles {
            self.link_transfer_cycles = 0;
            // Disconnected link line reads back pulled-high idle byte `0xFF`.
            self.cdrr = 0xFF;
            if (self.ccr & ccr_bits::C_INT_INH) == 0 {
                self.link_irq_pending = true;
            }
        } else {
            self.link_transfer_cycles -= cycles;
        }
    }

    /// CPU cycles until active Link Port transfer completes (`u32::MAX` if idle).
    #[inline]
    pub const fn cycles_to_next_link_event(&self) -> u32 {
        if self.link_transfer_cycles > 0 {
            self.link_transfer_cycles
        } else {
            u32::MAX
        }
    }

    /// True if V810 Level 3 Link IRQ (`$FFFF_FE30`) is currently pending and unmasked.
    #[inline]
    pub const fn link_irq_active(&self) -> bool {
        self.link_irq_pending && (self.ccr & ccr_bits::C_INT_INH) == 0
    }

    #[inline]
    pub const fn read_wcr(&self) -> u8 {
        (self.wcr & 0x03) | 0xFC
    }

    #[inline]
    pub fn write_wcr(&mut self, val: u8) {
        self.wcr = val & 0x03;
    }

    /// Extra wait cycles for Cartridge ROM accesses (`0` -> 2 waits, `1` -> 1 wait).
    #[inline]
    pub const fn rom_wait_cycles(&self) -> u32 {
        if (self.wcr & 0x01) != 0 {
            1
        } else {
            2
        }
    }

    /// Extra wait cycles for Cartridge Expansion accesses (`0` -> 2 waits, `1` -> 1 wait).
    #[inline]
    pub const fn exp_wait_cycles(&self) -> u32 {
        if (self.wcr & 0x02) != 0 {
            1
        } else {
            2
        }
    }
}
