// SPDX-License-Identifier: MIT
//! Cycle-accurate Game Boy / Game Boy Color DIV/TIMA/TMA/TAC timer unit.
//!
//! Implements the exact 16-bit internal system counter (`DIV = sys_counter >> 8`),
//! falling-edge multiplexer detector (handling DIV-write and TAC-write glitch ticks),
//! 1-M-cycle TIMA overflow reload delay (`Cycle A` cancel vs `Cycle B` reload dominance
//! and live TMA propagation), and DIV bit 12/13 falling-edge output for the 512 Hz APU
//! frame sequencer.

use serde::{Deserialize, Serialize};

/// TIMA overflow reload pipeline stage.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TimaState {
    #[default]
    Normal = 0,
    /// Cycle A: TIMA just overflowed `0xFF -> 0x00`; reads as `0x00`, IRQ not raised yet,
    /// and a CPU write to TIMA during this M-cycle cancels the pending reload & IRQ.
    Overflow = 1,
    /// Cycle B: TMA loaded into TIMA and Timer IRQ raised; CPU writes to TIMA are ignored
    /// during this M-cycle, while CPU writes to TMA also overwrite TIMA immediately.
    Reloading = 2,
}

/// Output events produced by ticking or writing the timer for 1 M-cycle.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TimerTickEvents {
    /// Set `true` when `IF` bit 2 (`TIMER`) must be asserted.
    pub timer_irq: bool,
    /// Set `true` on falling edge of DIV bit 12 (normal speed) or bit 13 (double speed),
    /// clocking the 512 Hz APU Frame Sequencer.
    pub apu_div_tick: bool,
}

/// Exact DMG/CGB hardware timer & system divider.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Timer {
    /// Internal 16-bit system counter incremented by 4 every CPU M-cycle (`DIV = sys_counter >> 8`).
    pub sys_counter: u16,
    /// Timer counter (`$FF05`).
    pub tima: u8,
    /// Timer modulo (`$FF06`).
    pub tma: u8,
    /// Timer control (`$FF07`, low 3 bits writable; upper 5 bits read as 1).
    pub tac: u8,
    /// Previous timer falling-edge detector input (`tac_enable && selected_div_bit`).
    pub prev_timer_in: bool,
    /// Previous APU 512 Hz falling-edge detector input (DIV bit 12 normal / bit 13 double-speed).
    pub prev_apu_bit: bool,
    /// TIMA 1-M-cycle overflow reload state machine.
    pub tima_state: TimaState,
}

impl Timer {
    pub const fn new() -> Self {
        Self {
            sys_counter: 0,
            tima: 0,
            tma: 0,
            tac: 0,
            prev_timer_in: false,
            prev_apu_bit: false,
            tima_state: TimaState::Normal,
        }
    }

    /// Cold power-on state (`sys_counter = 0`, used when executing a BYO boot ROM).
    pub fn power_on(&mut self) {
        *self = Self::new();
    }

    /// Clean-room post-boot state aligned with DMG-ABC (`$ABCC`) or CGB.
    pub fn reset_post_boot(&mut self, is_cgb: bool) {
        // Post-boot internal system counter values matching Mooneye `boot_div-*` hardware captures.
        self.sys_counter = if is_cgb { 0x1EA0 } else { 0xABCC };
        self.tima = 0x00;
        self.tma = 0x00;
        self.tac = 0x00;
        self.prev_timer_in = self.timer_mux_input();
        self.prev_apu_bit = self.apu_div_bit(false);
        self.tima_state = TimaState::Normal;
    }

    #[inline]
    const fn tac_bit_pos(tac: u8) -> u8 {
        match tac & 0x03 {
            0 => 9, // 4096 Hz (every 1024 T-cycles)
            1 => 3, // 262144 Hz (every 16 T-cycles)
            2 => 5, // 65536 Hz (every 64 T-cycles)
            _ => 7, // 16384 Hz (every 256 T-cycles)
        }
    }

    #[inline]
    const fn timer_mux_input(&self) -> bool {
        let enabled = (self.tac & 0x04) != 0;
        let bit = (self.sys_counter >> Self::tac_bit_pos(self.tac)) & 1;
        enabled && bit != 0
    }

    #[inline]
    pub const fn apu_div_bit(&self, double_speed: bool) -> bool {
        let shift = if double_speed { 13 } else { 12 };
        ((self.sys_counter >> shift) & 1) != 0
    }

    #[inline]
    fn increment_tima(&mut self) {
        let (next, overflow) = self.tima.overflowing_add(1);
        self.tima = next;
        if overflow {
            self.tima_state = TimaState::Overflow;
        }
    }

    #[inline]
    fn update_edges(&mut self, double_speed: bool) -> bool {
        let new_timer_in = self.timer_mux_input();
        if self.prev_timer_in && !new_timer_in {
            self.increment_tima();
        }
        self.prev_timer_in = new_timer_in;

        let new_apu_bit = self.apu_div_bit(double_speed);
        let apu_falling = self.prev_apu_bit && !new_apu_bit;
        self.prev_apu_bit = new_apu_bit;
        apu_falling
    }

    /// Advances the timer by the first half of an M-cycle (T0..T1, `+2` T-cycles) before a CPU
    /// bus read/write at T2.
    #[inline]
    pub fn tick_half_pre(&mut self, double_speed: bool) -> TimerTickEvents {
        self.sys_counter = self.sys_counter.wrapping_add(2);
        let apu_div_tick = self.update_edges(double_speed);
        TimerTickEvents {
            timer_irq: false,
            apu_div_tick,
        }
    }

    /// Advances the timer by the second half of an M-cycle (T2..T3, `+2` T-cycles) after a CPU
    /// bus read/write at T2, advancing the TIMA overflow/reload pipeline.
    #[inline]
    pub fn tick_half_post(&mut self, double_speed: bool) -> TimerTickEvents {
        let mut events = TimerTickEvents::default();
        match self.tima_state {
            TimaState::Normal => {}
            TimaState::Overflow => {
                self.tima = self.tma;
                self.tima_state = TimaState::Reloading;
                events.timer_irq = true;
            }
            TimaState::Reloading => {
                self.tima_state = TimaState::Normal;
            }
        }
        self.sys_counter = self.sys_counter.wrapping_add(2);
        events.apu_div_tick = self.update_edges(double_speed);
        events
    }

    /// Advances the timer by 1 full CPU M-cycle (`4` CPU T-cycles) for internal/idle cycles.
    #[inline]
    pub fn tick_m_cycle(&mut self, double_speed: bool) -> TimerTickEvents {
        let pre = self.tick_half_pre(double_speed);
        let post = self.tick_half_post(double_speed);
        TimerTickEvents {
            timer_irq: pre.timer_irq || post.timer_irq,
            apu_div_tick: pre.apu_div_tick || post.apu_div_tick,
        }
    }

    /// Reads `DIV` (`$FF04`).
    #[inline]
    pub const fn read_div(&self) -> u8 {
        (self.sys_counter >> 8) as u8
    }

    /// Writes `DIV` (`$FF04`): resets the full 16-bit `sys_counter` to `0`, which may trigger
    /// falling-edge glitches on both `TIMA` and the 512 Hz APU Frame Sequencer.
    #[inline]
    pub fn write_div(&mut self, double_speed: bool) -> TimerTickEvents {
        self.sys_counter = 0;
        let apu_div_tick = self.update_edges(double_speed);
        TimerTickEvents {
            timer_irq: false,
            apu_div_tick,
        }
    }

    /// Resets `sys_counter = 0` during `STOP` / CGB speed switch.
    #[inline]
    pub fn reset_div_on_stop(&mut self, double_speed: bool) -> TimerTickEvents {
        self.write_div(double_speed)
    }

    /// Reads `TIMA` (`$FF05`).
    #[inline]
    pub const fn read_tima(&self) -> u8 {
        self.tima
    }

    /// Writes `TIMA` (`$FF05`) with exact Cycle A cancel / Cycle B ignore hardware behavior.
    #[inline]
    pub fn write_tima(&mut self, val: u8) {
        match self.tima_state {
            TimaState::Normal => {
                self.tima = val;
            }
            TimaState::Overflow => {
                // Cycle A: writing TIMA cancels the pending TMA reload and Timer IRQ!
                self.tima = val;
                self.tima_state = TimaState::Normal;
            }
            TimaState::Reloading => {
                // Cycle B: TMA reload wins; CPU write to TIMA is ignored!
            }
        }
    }

    /// Reads `TMA` (`$FF06`).
    #[inline]
    pub const fn read_tma(&self) -> u8 {
        self.tma
    }

    /// Writes `TMA` (`$FF06`): during Cycle B (`Reloading`), the new TMA value also loads
    /// directly into `TIMA`.
    #[inline]
    pub fn write_tma(&mut self, val: u8) {
        self.tma = val;
        if self.tima_state == TimaState::Reloading {
            self.tima = val;
        }
    }

    /// Reads `TAC` (`$FF07`, upper 5 bits read as 1).
    #[inline]
    pub const fn read_tac(&self) -> u8 {
        (self.tac & 0x07) | 0xF8
    }

    /// Writes `TAC` (`$FF07`) with falling-edge glitch detection.
    #[inline]
    pub fn write_tac(&mut self, val: u8, double_speed: bool) -> TimerTickEvents {
        self.tac = val & 0x07;
        let apu_div_tick = self.update_edges(double_speed);
        TimerTickEvents {
            timer_irq: false,
            apu_div_tick,
        }
    }

    /// Syncs `prev_apu_bit` after a CGB speed switch toggles double-speed mode.
    #[inline]
    pub fn on_speed_changed(&mut self, new_double_speed: bool) {
        self.prev_apu_bit = self.apu_div_bit(new_double_speed);
    }
}
