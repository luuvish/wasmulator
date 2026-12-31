// SPDX-License-Identifier: MIT
//! Nintendo Virtual Boy Dual-D-Pad controller serial register (`SDLR`/`SDHR`/`SCR`)
//! mapping locked Phase 18 `InputFrame` button bits `0..=13` (and optional L/R analog sticks)
//! onto the exact 16-bit Virtual Boy hardware gamepad serial protocol.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::InputFrame;

use crate::profile::vb_button_bits;

/// Hardware 16-bit Virtual Boy Gamepad Serial Register (`(SDHR << 8) | SDLR`, active-HIGH) bitmasks.
pub mod vb_hw_pad_bits {
    /// Bit 0 (`SDLR` bit 0): Low Battery indicator (`0` = OK).
    pub const BATTERY_LOW: u16 = 1 << 0;
    /// Bit 1 (`SDLR` bit 1): Standard Controller signature bit (always `1`).
    pub const SIGNATURE: u16 = 1 << 1;
    /// Bit 2 (`SDLR` bit 2): A button.
    pub const A: u16 = 1 << 2;
    /// Bit 3 (`SDLR` bit 3): B button.
    pub const B: u16 = 1 << 3;
    /// Bit 4 (`SDLR` bit 4): Right Shoulder (`R`).
    pub const R: u16 = 1 << 4;
    /// Bit 5 (`SDLR` bit 5): Left Shoulder (`L`).
    pub const L: u16 = 1 << 5;
    /// Bit 6 (`SDLR` bit 6): Right D-Pad Up.
    pub const R_UP: u16 = 1 << 6;
    /// Bit 7 (`SDLR` bit 7): Right D-Pad Right.
    pub const R_RIGHT: u16 = 1 << 7;
    /// Bit 8 (`SDHR` bit 0): Left D-Pad Right.
    pub const L_RIGHT: u16 = 1 << 8;
    /// Bit 9 (`SDHR` bit 1): Left D-Pad Left.
    pub const L_LEFT: u16 = 1 << 9;
    /// Bit 10 (`SDHR` bit 2): Left D-Pad Down.
    pub const L_DOWN: u16 = 1 << 10;
    /// Bit 11 (`SDHR` bit 3): Left D-Pad Up.
    pub const L_UP: u16 = 1 << 11;
    /// Bit 12 (`SDHR` bit 4): Start button.
    pub const START: u16 = 1 << 12;
    /// Bit 13 (`SDHR` bit 5): Select button.
    pub const SELECT: u16 = 1 << 13;
    /// Bit 14 (`SDHR` bit 6): Right D-Pad Left.
    pub const R_LEFT: u16 = 1 << 14;
    /// Bit 15 (`SDHR` bit 7): Right D-Pad Down.
    pub const R_DOWN: u16 = 1 << 15;
}

/// Hardware Serial Control Register (`SCR`, `$0200_0028`) bit definitions.
pub mod scr_bits {
    /// Abort / disable ongoing hardware serial transfer (`bit 0`).
    pub const S_ABT_DIS: u8 = 1 << 0;
    /// Hardware serial transfer in progress status (`bit 1`, read-only).
    pub const SI_STAT: u8 = 1 << 1;
    /// Start hardware serial read (`bit 2`, write-only strobe).
    pub const HW_SI: u8 = 1 << 2;
    /// Software serial clock (`bit 4`).
    pub const SOFT_CK: u8 = 1 << 4;
    /// Parallel/Serial select (`bit 5`: `1` = parallel latch/reset, `0` = serial shift / HW read).
    pub const PARA_SI: u8 = 1 << 5;
    /// Gamepad interrupt inhibit (`bit 7`: `1` masks/clears Level 0 Key IRQ, `0` enables it).
    pub const K_INT_INH: u8 = 1 << 7;
}

/// Hardware duration of a 16-bit gamepad serial read (`~32 µs = 640` cycles @ 20 MHz).
pub const VB_GAMEPAD_READ_CYCLES: u32 = 640;

/// Analog stick digital threshold (`~45%` of full deflection, matching Web `input-manager.ts`).
const ANALOG_THRESHOLD: i16 = 14_745;

/// Converts a locked Phase 18 `InputFrame` (Port 0 Dual-D-Pad digital bits `0..=13` plus optional
/// Left/Right analog sticks) into the exact 16-bit active-HIGH Virtual Boy serial register value
/// (`(SDHR << 8) | SDLR`), including bit 1 controller signature (`0x0002`).
#[inline]
pub fn encode_vb_gamepad_serial(input: &InputFrame) -> u16 {
    let mut mask = input.pad_buttons[0] & vb_button_bits::ALL_MASK;

    // Optional modern controller Left/Right analog stick fallback -> L-Pad / R-Pad.
    let lx = input.axis(0, 0);
    let ly = input.axis(0, 1);
    let rx = input.axis(0, 2);
    let ry = input.axis(0, 3);
    if lx < -ANALOG_THRESHOLD {
        mask |= vb_button_bits::L_LEFT;
    } else if lx > ANALOG_THRESHOLD {
        mask |= vb_button_bits::L_RIGHT;
    }
    if ly < -ANALOG_THRESHOLD {
        mask |= vb_button_bits::L_UP;
    } else if ly > ANALOG_THRESHOLD {
        mask |= vb_button_bits::L_DOWN;
    }
    if rx < -ANALOG_THRESHOLD {
        mask |= vb_button_bits::R_LEFT;
    } else if rx > ANALOG_THRESHOLD {
        mask |= vb_button_bits::R_RIGHT;
    }
    if ry < -ANALOG_THRESHOLD {
        mask |= vb_button_bits::R_UP;
    } else if ry > ANALOG_THRESHOLD {
        mask |= vb_button_bits::R_DOWN;
    }

    encode_vb_button_mask_to_hw(mask)
}

/// Maps locked Phase 18 `vb_button_bits` (`0..=13`) directly to the 16-bit VB serial register.
#[inline]
pub const fn encode_vb_button_mask_to_hw(mask: u32) -> u16 {
    let mut hw = vb_hw_pad_bits::SIGNATURE;
    if (mask & vb_button_bits::L_UP) != 0 {
        hw |= vb_hw_pad_bits::L_UP;
    }
    if (mask & vb_button_bits::L_DOWN) != 0 {
        hw |= vb_hw_pad_bits::L_DOWN;
    }
    if (mask & vb_button_bits::L_LEFT) != 0 {
        hw |= vb_hw_pad_bits::L_LEFT;
    }
    if (mask & vb_button_bits::L_RIGHT) != 0 {
        hw |= vb_hw_pad_bits::L_RIGHT;
    }
    if (mask & vb_button_bits::R_UP) != 0 {
        hw |= vb_hw_pad_bits::R_UP;
    }
    if (mask & vb_button_bits::R_DOWN) != 0 {
        hw |= vb_hw_pad_bits::R_DOWN;
    }
    if (mask & vb_button_bits::R_LEFT) != 0 {
        hw |= vb_hw_pad_bits::R_LEFT;
    }
    if (mask & vb_button_bits::R_RIGHT) != 0 {
        hw |= vb_hw_pad_bits::R_RIGHT;
    }
    if (mask & vb_button_bits::A) != 0 {
        hw |= vb_hw_pad_bits::A;
    }
    if (mask & vb_button_bits::B) != 0 {
        hw |= vb_hw_pad_bits::B;
    }
    if (mask & vb_button_bits::L) != 0 {
        hw |= vb_hw_pad_bits::L;
    }
    if (mask & vb_button_bits::R) != 0 {
        hw |= vb_hw_pad_bits::R;
    }
    if (mask & vb_button_bits::START) != 0 {
        hw |= vb_hw_pad_bits::START;
    }
    if (mask & vb_button_bits::SELECT) != 0 {
        hw |= vb_hw_pad_bits::SELECT;
    }
    hw
}

/// Virtual Boy Gamepad Serial Interface (`SDLR` `$10`, `SDHR` `$14`, `SCR` `$28`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VbGamepad {
    /// Live encoded 16-bit hardware controller state from the current host [`InputFrame`].
    pub live_state: u16,
    /// Latched 16-bit serial data (`SDLR` = low byte, `SDHR` = high byte).
    pub latched_data: u16,
    /// Latched `SCR` control bits (`K_INT_INH`, `PARA_SI`, `SOFT_CK`, `S_ABT_DIS`).
    pub scr: u8,
    /// Remaining CPU cycles in an active hardware serial read (`0` = idle).
    pub hw_read_cycles: u32,
    /// Software serial shift register bit index (`0..=16`).
    pub soft_shift_bit: u8,
    /// Latched 16-bit controller snapshot captured while `PARA_SI == 1`.
    pub soft_latch: u16,
    /// Pending Level 0 Key Input IRQ (`$FFFF_FE00`) latch (cleared only by `K_INT_INH = 1`).
    pub irq_pending: bool,
}

impl Default for VbGamepad {
    fn default() -> Self {
        Self::new()
    }
}

impl VbGamepad {
    /// Constructs power-on reset gamepad serial controller state.
    pub const fn new() -> Self {
        Self {
            live_state: vb_hw_pad_bits::SIGNATURE,
            latched_data: vb_hw_pad_bits::SIGNATURE,
            scr: scr_bits::K_INT_INH,
            hw_read_cycles: 0,
            soft_shift_bit: 0,
            soft_latch: vb_hw_pad_bits::SIGNATURE,
            irq_pending: false,
        }
    }

    /// Resets serial controller state cleanly.
    pub fn reset(&mut self) {
        let live = self.live_state;
        *self = Self::new();
        self.live_state = live;
        self.latched_data = live;
        self.soft_latch = live;
    }

    /// Updates live host button state for the current frame.
    /// Asserts Level 0 Key Input IRQ (`$FFFF_FE00`) when any button (`bits 15..2`, excluding
    /// Battery Low bit 0 and Signature bit 1) is pressed while `K_INT_INH == 0`.
    #[inline]
    pub fn latch_input(&mut self, input: &InputFrame) {
        self.live_state = encode_vb_gamepad_serial(input);
        if (self.scr & scr_bits::PARA_SI) != 0 {
            self.soft_latch = self.live_state;
        }
        if (self.scr & scr_bits::K_INT_INH) == 0 && (self.live_state & 0xFFFC) != 0 {
            self.irq_pending = true;
        }
    }

    /// Reads `SDLR` (`$0200_0010`): low 8 bits of latched 16-bit gamepad serial register.
    #[inline]
    pub const fn read_sdlr(&self) -> u8 {
        (self.latched_data & 0xFF) as u8
    }

    /// Reads `SDHR` (`$0200_0014`): high 8 bits of latched 16-bit gamepad serial register.
    #[inline]
    pub const fn read_sdhr(&self) -> u8 {
        (self.latched_data >> 8) as u8
    }

    /// Reads `SCR` (`$0200_0028`): status + control bits (`bits 6, 3, 2` read as `1` = `0x4C`).
    #[inline]
    pub const fn read_scr(&self) -> u8 {
        let busy = if self.hw_read_cycles > 0 {
            scr_bits::SI_STAT
        } else {
            0
        };
        (self.scr
            & (scr_bits::K_INT_INH | scr_bits::PARA_SI | scr_bits::SOFT_CK | scr_bits::S_ABT_DIS))
            | busy
            | 0x4C
    }

    /// Writes `SCR` (`$0200_0028`). Returns `true` if timing or IRQ state changed.
    pub fn write_scr(&mut self, val: u8) -> bool {
        let prev_soft_ck = (self.scr & scr_bits::SOFT_CK) != 0;
        let prev_irq = self.irq_active();
        self.scr = val
            & (scr_bits::K_INT_INH | scr_bits::PARA_SI | scr_bits::SOFT_CK | scr_bits::S_ABT_DIS);

        // Inhibiting gamepad interrupts clears any latched Level 0 Key IRQ; enabling while
        // any button (`bits 15..2`) is held asserts Level 0 Key IRQ immediately.
        if (val & scr_bits::K_INT_INH) != 0 {
            self.irq_pending = false;
        } else if (self.live_state & 0xFFFC) != 0 {
            self.irq_pending = true;
        }

        // Abort bit cancels an ongoing hardware serial read immediately.
        if (val & scr_bits::S_ABT_DIS) != 0 {
            self.hw_read_cycles = 0;
            return true;
        }

        // Parallel load mode (`PARA_SI == 1`): latch controller state & reset bit counter.
        if (val & scr_bits::PARA_SI) != 0 {
            self.soft_latch = self.live_state;
            self.soft_shift_bit = 0;
            return prev_irq != self.irq_active();
        }

        // Serial mode (`PARA_SI == 0`): `HW_SI` bit 2 starts 16-bit hardware read.
        if (val & scr_bits::HW_SI) != 0 {
            self.soft_shift_bit = 0;
            self.latched_data = self.live_state;
            self.hw_read_cycles = VB_GAMEPAD_READ_CYCLES;
            return true;
        }

        // Software serial shifting (`PARA_SI == 0 && HW_SI == 0`): shift on `SOFT_CK` falling edge.
        if self.hw_read_cycles == 0 {
            let new_soft_ck = (val & scr_bits::SOFT_CK) != 0;
            if prev_soft_ck && !new_soft_ck && self.soft_shift_bit < 16 {
                let bit = (self.soft_latch >> self.soft_shift_bit) & 1;
                let mask = 1u16 << self.soft_shift_bit;
                self.latched_data = (self.latched_data & !mask) | (bit << self.soft_shift_bit);
                self.soft_shift_bit += 1;
            }
        }

        prev_irq != self.irq_active()
    }

    /// Advances active hardware serial transfer by `cycles`.
    #[inline]
    pub fn tick(&mut self, cycles: u32) {
        if self.hw_read_cycles == 0 {
            return;
        }
        if cycles >= self.hw_read_cycles {
            self.hw_read_cycles = 0;
            self.latched_data = self.live_state;
        } else {
            self.hw_read_cycles -= cycles;
        }
    }

    /// Cycles until active hardware serial transfer completes (`u32::MAX` if idle).
    #[inline]
    pub const fn cycles_to_next_event(&self) -> u32 {
        if self.hw_read_cycles > 0 {
            self.hw_read_cycles
        } else {
            u32::MAX
        }
    }

    /// True if Level 0 Key Input IRQ (`$FFFF_FE00`) is currently pending and unmasked.
    #[inline]
    pub const fn irq_active(&self) -> bool {
        self.irq_pending && (self.scr & scr_bits::K_INT_INH) == 0
    }
}
