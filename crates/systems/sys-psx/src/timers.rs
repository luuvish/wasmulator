// SPDX-License-Identifier: MIT
//! Clean-room PS1 Root Counters / Timers (`Timer 0`, `Timer 1`, `Timer 2` at
//! `0x1F80_1100..=0x1F80_112F`) generating hardware `IRQ4`, `IRQ5`, and `IRQ6`.

use serde::{Deserialize, Serialize};

/// PS1 Interrupt bit numbers for Root Timers 0, 1, and 2.
pub const IRQ_TIMER0: u32 = 1 << 4;
pub const IRQ_TIMER1: u32 = 1 << 5;
pub const IRQ_TIMER2: u32 = 1 << 6;

/// Single PS1 16-bit hardware root counter (`Timer 0`, `Timer 1`, or `Timer 2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RootTimer {
    /// Current 16-bit counter value (`+0x0`).
    pub counter: u16,
    /// Counter Mode register (`+0x4`).
    pub mode: u16,
    /// Counter Target value (`+0x8`).
    pub target: u16,
    /// Fractional clock divider accumulator (for SysClk/8 on Timer 2 or Dotclock on Timer 0).
    pub sub_cycles: u32,
    /// One-shot IRQ latch (used when repeat bit 6 = 0).
    pub irq_fired_once: bool,
    /// Sync gate state for sync mode 3 (free-run after first blank edge).
    pub sync_started: bool,
    /// Sync pause latch for Timer 2 sync modes 0/3.
    pub paused: bool,
}

impl Default for RootTimer {
    fn default() -> Self {
        Self::new()
    }
}

impl RootTimer {
    pub const fn new() -> Self {
        Self {
            counter: 0,
            mode: 0x0400, // bit 10 = IRQ request inactive (1 = no IRQ)
            target: 0,
            sub_cycles: 0,
            irq_fired_once: false,
            sync_started: false,
            paused: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub const fn sync_enable(&self) -> bool {
        (self.mode & 0x0001) != 0
    }

    #[inline]
    pub const fn sync_mode(&self) -> u16 {
        (self.mode >> 1) & 0x0003
    }

    #[inline]
    pub const fn reset_on_target(&self) -> bool {
        (self.mode & 0x0008) != 0
    }

    #[inline]
    pub const fn irq_on_target(&self) -> bool {
        (self.mode & 0x0010) != 0
    }

    #[inline]
    pub const fn irq_on_ffff(&self) -> bool {
        (self.mode & 0x0020) != 0
    }

    #[inline]
    pub const fn irq_repeat(&self) -> bool {
        (self.mode & 0x0040) != 0
    }

    #[inline]
    pub const fn irq_toggle(&self) -> bool {
        (self.mode & 0x0080) != 0
    }

    #[inline]
    pub const fn clock_source(&self) -> u16 {
        (self.mode >> 8) & 0x0003
    }

    /// Reads the Counter Mode register (hardware clears bits 11 and 12 on read).
    pub fn read_mode(&mut self) -> u16 {
        let val = self.mode;
        self.mode &= !0x1800;
        val
    }

    /// Writes the Counter Mode register (resets counter to `0`, clears flags, sets bit 10 = 1).
    pub fn write_mode(&mut self, idx: usize, val: u16) {
        // Bits 0..=9 are writable; bit 10 resets to 1 (no IRQ); bits 11..=12 reset to 0.
        self.mode = (val & 0x03FF) | 0x0400;
        self.counter = 0;
        self.sub_cycles = 0;
        self.irq_fired_once = false;
        self.sync_started = false;
        self.paused = idx == 2 && self.sync_enable() && matches!(self.sync_mode(), 0 | 3);
    }

    /// Advances counter by `ticks` increments, returning `true` if an IRQ edge fired.
    fn advance_ticks(&mut self, ticks: u32) -> bool {
        if ticks == 0 {
            return false;
        }
        let mut irq_trigger = false;
        let reset_at_target = self.reset_on_target() && self.target > 0;
        let prev = u32::from(self.counter);
        let target = u32::from(self.target);

        if reset_at_target {
            let mut rem = ticks;
            let mut cur = prev;
            while rem > 0 {
                let dist = if cur < target {
                    target - cur
                } else {
                    (0x1_0000 - cur) + target
                };
                if rem >= dist {
                    rem -= dist;
                    cur = 0;
                    self.mode |= 0x0800; // Reached target flag (bit 11)
                    if self.irq_on_target() && self.fire_irq() {
                        irq_trigger = true;
                    }
                    // Guard against tight loops when target == 1 and ticks is large.
                    if rem >= target && target > 0 {
                        rem %= target;
                    }
                } else {
                    cur = (cur + rem) & 0xFFFF;
                    rem = 0;
                }
            }
            self.counter = cur as u16;
        } else {
            let next_full = prev + ticks;
            // Check target crossing (including target == 0 on wrap).
            let crossed_target = if target > prev {
                next_full >= target
            } else {
                next_full >= 0x1_0000 + target
            };
            if crossed_target {
                self.mode |= 0x0800;
                if self.irq_on_target() && self.fire_irq() {
                    irq_trigger = true;
                }
            }
            if next_full >= 0x1_0000 {
                self.mode |= 0x1000; // Reached 0xFFFF flag (bit 12)
                if self.irq_on_ffff() && self.fire_irq() {
                    irq_trigger = true;
                }
            }
            self.counter = (next_full & 0xFFFF) as u16;
        }

        irq_trigger
    }

    fn fire_irq(&mut self) -> bool {
        if !self.irq_repeat() && self.irq_fired_once {
            return false;
        }
        self.irq_fired_once = true;
        if self.irq_toggle() {
            self.mode ^= 0x0400;
            // Rising edge into active-low bit 10 = 0 triggers IRQ.
            (self.mode & 0x0400) == 0
        } else {
            // Pulse mode: bit 10 briefly pulses 0 then returns 1 immediately.
            self.mode |= 0x0400;
            true
        }
    }
}

/// Complete PS1 3-channel Root Timer bank (`0x1F80_1100..=0x1F80_112F`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PsxTimers {
    pub timers: [RootTimer; 3],
    pub in_hblank: bool,
    pub in_vblank: bool,
    /// Remaining CPU cycles of fine-grained timer synchronization window after a timer MMIO access.
    pub fine_sync_cycles: u32,
}

impl PsxTimers {
    pub const fn new() -> Self {
        Self {
            timers: [RootTimer::new(), RootTimer::new(), RootTimer::new()],
            in_hblank: false,
            in_vblank: false,
            fine_sync_cycles: 0,
        }
    }

    pub fn reset(&mut self) {
        for t in &mut self.timers {
            t.reset();
        }
        self.in_hblank = false;
        self.in_vblank = false;
        self.fine_sync_cycles = 0;
    }

    /// Reads a 16-bit or 32-bit timer register at `0x1F80_1100..=0x1F80_112F`.
    pub fn read_reg(&mut self, addr: u32) -> u32 {
        let idx = ((addr >> 4) & 3) as usize;
        if idx >= 3 {
            return 0;
        }
        match addr & 0x0C {
            0x00 => u32::from(self.timers[idx].counter),
            0x04 => u32::from(self.timers[idx].read_mode()),
            0x08 => u32::from(self.timers[idx].target),
            _ => 0,
        }
    }

    /// Side-effect-free peek for debugger/disassembler.
    pub fn peek_reg(&self, addr: u32) -> u32 {
        let idx = ((addr >> 4) & 3) as usize;
        if idx >= 3 {
            return 0;
        }
        match addr & 0x0C {
            0x00 => u32::from(self.timers[idx].counter),
            0x04 => u32::from(self.timers[idx].mode),
            0x08 => u32::from(self.timers[idx].target),
            _ => 0,
        }
    }

    /// Writes a 16-bit or 32-bit timer register at `0x1F80_1100..=0x1F80_112F`.
    pub fn write_reg(&mut self, addr: u32, val: u32) {
        let idx = ((addr >> 4) & 3) as usize;
        if idx >= 3 {
            return;
        }
        let v16 = (val & 0xFFFF) as u16;
        match addr & 0x0C {
            0x00 => {
                self.timers[idx].counter = v16;
                self.timers[idx].sub_cycles = 0;
            }
            0x04 => self.timers[idx].write_mode(idx, v16),
            0x08 => self.timers[idx].target = v16,
            _ => {}
        }
    }

    /// Advances all 3 timers by `cpu_cycles` assuming default 320px dotclock divider (`8`).
    #[inline]
    pub fn tick(&mut self, cpu_cycles: u32) -> u32 {
        self.tick_with_dotclock(cpu_cycles, 8)
    }

    /// Advances all 3 timers by `cpu_cycles` (using `dotclock_div` = `10/8/7/5/4` for
    /// `256/320/368/512/640` GPU horizontal resolutions) and returns raised IRQ mask (`IRQ4..6`).
    pub fn tick_with_dotclock(&mut self, cpu_cycles: u32, dotclock_div: u32) -> u32 {
        let mut irq_mask = 0u32;
        self.fine_sync_cycles = self.fine_sync_cycles.saturating_sub(cpu_cycles);

        // Timer 0: System Clock (0/2) or Dotclock (1/3: 53.2224 MHz / dotclock_div = cpu_cycles * 11 / (7 * div)).
        {
            let t0 = &mut self.timers[0];
            let running = if t0.sync_enable() {
                match t0.sync_mode() {
                    0 => !self.in_hblank,
                    1 => true,
                    2 => self.in_hblank,
                    _ => t0.sync_started,
                }
            } else {
                true
            };
            if running {
                let ticks = if (t0.clock_source() & 1) == 0 {
                    cpu_cycles
                } else {
                    let denom = 7u32.saturating_mul(dotclock_div.max(4));
                    let acc = t0.sub_cycles.wrapping_add(cpu_cycles.wrapping_mul(11));
                    t0.sub_cycles = acc % denom;
                    acc / denom
                };
                if t0.advance_ticks(ticks) {
                    irq_mask |= IRQ_TIMER0;
                }
            }
        }

        // Timer 1: System Clock (0/2) or HBlank pulse (1/3, clocked in `on_hblank`).
        {
            let t1 = &mut self.timers[1];
            let running = if t1.sync_enable() {
                match t1.sync_mode() {
                    0 => !self.in_vblank,
                    1 => true,
                    2 => self.in_vblank,
                    _ => t1.sync_started,
                }
            } else {
                true
            };
            if running && (t1.clock_source() & 1) == 0 && t1.advance_ticks(cpu_cycles) {
                irq_mask |= IRQ_TIMER1;
            }
        }

        // Timer 2: System Clock (0/1) or System Clock / 8 (2/3).
        {
            let t2 = &mut self.timers[2];
            if !t2.paused {
                let ticks = if (t2.clock_source() & 2) != 0 {
                    let acc = t2.sub_cycles.wrapping_add(cpu_cycles);
                    t2.sub_cycles = acc & 7;
                    acc >> 3
                } else {
                    cpu_cycles
                };
                if t2.advance_ticks(ticks) {
                    irq_mask |= IRQ_TIMER2;
                }
            }
        }

        irq_mask
    }

    /// Signals HBlank enter/leave transitions for Timer 0 sync modes and Timer 1 HBlank clocking.
    pub fn set_hblank(&mut self, hblank: bool) -> u32 {
        let entering = hblank && !self.in_hblank;
        self.in_hblank = hblank;
        if entering {
            self.on_hblank()
        } else {
            0
        }
    }

    /// Signals a scanline HBlank transition (clocks Timer 1 in HBlank mode and applies Timer 0 sync).
    pub fn on_hblank(&mut self) -> u32 {
        let mut irq_mask = 0u32;

        // Timer 0 HBlank sync modes.
        let t0 = &mut self.timers[0];
        if t0.sync_enable() {
            match t0.sync_mode() {
                1 | 2 => t0.counter = 0,
                3 => t0.sync_started = true,
                _ => {}
            }
        }

        // Timer 1 clocked by HBlank (clock source 1 or 3).
        let t1 = &mut self.timers[1];
        let running = if t1.sync_enable() {
            match t1.sync_mode() {
                0 => !self.in_vblank,
                1 => true,
                2 => self.in_vblank,
                _ => t1.sync_started,
            }
        } else {
            true
        };
        if running && (t1.clock_source() & 1) != 0 && t1.advance_ticks(1) {
            irq_mask |= IRQ_TIMER1;
        }

        irq_mask
    }

    /// Signals VBlank enter/leave transitions for Timer 1 sync modes.
    pub fn set_vblank(&mut self, vblank: bool) {
        if vblank && !self.in_vblank {
            let t1 = &mut self.timers[1];
            if t1.sync_enable() {
                match t1.sync_mode() {
                    1 | 2 => t1.counter = 0,
                    3 => t1.sync_started = true,
                    _ => {}
                }
            }
        }
        self.in_vblank = vblank;
    }
}
