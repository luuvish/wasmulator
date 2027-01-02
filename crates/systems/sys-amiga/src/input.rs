// SPDX-License-Identifier: MIT
//! Commodore Amiga input peripherals:
//! - Port 0 (`JOY0DAT` `$00A` + `CIAA PRA bit 6` + `POTGOR bit 10`): 2-button quadrature Bus Mouse
//!   and Player 2 / Port 0 digital joystick
//! - Port 1 (`JOY1DAT` `$00C` + `CIAA PRA bit 7` + `POTGOR bit 14`): Player 1 Atari/Amiga digital
//!   joystick and **CD32 7-button serial shift pad** (clocked via `CIAA PRA bit 7` when `POTGO`
//!   enables shift mode).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, pointer_flags, InputFrame};

/// Serializable state of Amiga gameports (mouse counters, joystick latches, `POTGO`, CD32 shift).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmigaInputState {
    /// Port 0 mouse 8-bit wrapping quadrature X & Y counters (`JOY0DAT`: Y in hi byte, X in lo byte).
    pub mouse_x: u8,
    pub mouse_y: u8,
    /// Mouse button state (`bit 0 = LMB`, `bit 1 = RMB`, `bit 2 = MMB`, active-high internally).
    pub mouse_buttons: u8,
    /// Whether the Bus Mouse has moved or been clicked (selects mouse vs P2 joystick on Port 0).
    pub mouse_active: bool,

    /// Latched 32-bit `InputFrame.pad_buttons[0]` (Port 1 Joystick / CD32 Pad).
    pub port1_buttons: u32,
    /// Latched 32-bit `InputFrame.pad_buttons[1]` (Port 0 / Player 2 Joystick).
    pub port0_buttons: u32,

    /// `POTGO` (`$034`) output/direction control register.
    pub potgo: u16,

    /// Whether CD32 7-button serial shift pad protocol is enabled on Port 1.
    pub cd32_pad_enabled: bool,
    /// Latched CD32 shift register state (MSB-first shifted out on `POTGOR bit 14`).
    pub cd32_shift_reg: u16,
    /// Number of bits shifted since entering CD32 shift mode.
    pub cd32_bit_index: u8,
    /// Previous `CIAA PRA bit 7` level for rising-edge clock detection in CD32 shift mode.
    pub cd32_prev_clk: bool,
}

impl Default for AmigaInputState {
    fn default() -> Self {
        Self::new()
    }
}

impl AmigaInputState {
    pub fn new() -> Self {
        Self {
            mouse_x: 0,
            mouse_y: 0,
            mouse_buttons: 0,
            mouse_active: false,
            port1_buttons: 0,
            port0_buttons: 0,
            potgo: 0x5500,
            cd32_pad_enabled: false,
            cd32_shift_reg: 0xFFFF,
            cd32_bit_index: 0,
            cd32_prev_clk: true,
        }
    }

    pub fn reset(&mut self) {
        let cd32 = self.cd32_pad_enabled;
        *self = Self::new();
        self.cd32_pad_enabled = cd32;
    }

    /// Updates Port 0 (Bus Mouse / P2 Joy) and Port 1 (P1 Joy / CD32 Pad) from a 128B `InputFrame`.
    pub fn update_from_input_frame(&mut self, input: &InputFrame) {
        self.port1_buttons = input.pad_buttons[0];
        self.port0_buttons = input.pad_buttons[1];

        let ptr_active = (input.pointer_flags & pointer_flags::ACTIVE) != 0;
        let ptr_rel = (input.pointer_flags & pointer_flags::RELATIVE) != 0;
        if ptr_active || input.pointer_x != 0 || input.pointer_y != 0 || input.pointer_buttons != 0
        {
            self.mouse_active = true;
            if ptr_rel || ptr_active {
                let dx = input.pointer_x.clamp(-127, 127) as i8 as u8;
                let dy = input.pointer_y.clamp(-127, 127) as i8 as u8;
                self.mouse_x = self.mouse_x.wrapping_add(dx);
                self.mouse_y = self.mouse_y.wrapping_add(dy);
            }
            self.mouse_buttons = input.pointer_buttons & 0x07;
        } else if self.port0_buttons != 0 {
            self.mouse_active = false;
            self.mouse_buttons = 0;
        } else {
            self.mouse_buttons = 0;
        }

        self.reload_cd32_shift_register();
    }

    /// Builds the 9-bit active-low CD32 serial button stream:
    /// bit 0..6 = `[Blue(B), Red(A), Yellow(Y), Green(X), Forward(R), Reverse(L), Play(START)]`
    /// (`0` = pressed, `1` = released), followed by hardware ID bits `1`, `0`.
    fn build_cd32_word(&self) -> u16 {
        let p = self.port1_buttons;
        let mut word = 0u16;
        // Each bit is active-low (`0` when pressed, `1` when released).
        let bits = [
            (p & button_bits::B) == 0,     // 0: Blue
            (p & button_bits::A) == 0,     // 1: Red
            (p & button_bits::Y) == 0,     // 2: Yellow
            (p & button_bits::X) == 0,     // 3: Green
            (p & button_bits::R) == 0,     // 4: Right Shoulder / Forward
            (p & button_bits::L) == 0,     // 5: Left Shoulder / Reverse
            (p & button_bits::START) == 0, // 6: Play / Pause
            true,                          // 7: CD32 pad signature bit 1 (high)
            false,                         // 8: CD32 pad signature bit 0 (low)
        ];
        for (i, &high) in bits.iter().enumerate() {
            if high {
                word |= 1u16 << i;
            }
        }
        word
    }

    fn reload_cd32_shift_register(&mut self) {
        self.cd32_shift_reg = self.build_cd32_word();
        self.cd32_bit_index = 0;
    }

    /// Writes `POTGO` (`$034`). When bit 15 (`OUTRY`) = 1 and bit 14 (`DATRY`) = 0 on a CD32 pad,
    /// loads the 7-button shift register cleanly for serial readout.
    pub fn write_potgo(&mut self, val: u16) {
        self.potgo = val;
        if self.cd32_pad_enabled && (val & 0xC000) == 0x8000 {
            self.reload_cd32_shift_register();
        }
    }

    /// Observes `CIAA PRA`/`DDRA` writes to clock the CD32 7-button serial shift register
    /// when `DDRA bit 7 == 1` (output) and `POTGO` holds Port 1 pin 9 low.
    pub fn on_ciaa_port_a_write(&mut self, pra: u8, ddra: u8) {
        if !self.cd32_pad_enabled {
            return;
        }
        let clk_is_out = (ddra & 0x80) != 0;
        if !clk_is_out {
            self.reload_cd32_shift_register();
            self.cd32_prev_clk = true;
            return;
        }
        let clk_high = (pra & 0x80) != 0;
        let shift_mode = (self.potgo & 0xC000) == 0x8000;
        if shift_mode && clk_high && !self.cd32_prev_clk {
            // Rising clock edge advances serial shift register to next button bit.
            if self.cd32_bit_index < 15 {
                self.cd32_bit_index += 1;
            }
        }
        self.cd32_prev_clk = clk_high;
    }

    /// Encodes Amiga `JOYxDAT` directional bits for a digital joystick.
    #[inline]
    pub const fn encode_digital_joydat(buttons: u32) -> u16 {
        let up = (buttons & button_bits::UP) != 0;
        let down = (buttons & button_bits::DOWN) != 0;
        let left = (buttons & button_bits::LEFT) != 0;
        let right = (buttons & button_bits::RIGHT) != 0;
        let x0 = right as u16;
        let y0 = (down ^ right) as u16;
        let x1 = left as u16;
        let y1 = (up ^ left) as u16;
        (x1 << 9) | (y1 << 8) | (x0 << 1) | y0
    }

    /// Reads `JOY0DAT` (`$00A` — Port 0 Mouse quadrature counters or P2 digital joystick).
    #[inline]
    pub const fn read_joy0dat(&self) -> u16 {
        if self.mouse_active {
            ((self.mouse_y as u16) << 8) | (self.mouse_x as u16)
        } else {
            Self::encode_digital_joydat(self.port0_buttons)
        }
    }

    /// Reads `JOY1DAT` (`$00C` — Port 1 Joystick / CD32 D-Pad).
    #[inline]
    pub const fn read_joy1dat(&self) -> u16 {
        Self::encode_digital_joydat(self.port1_buttons)
    }

    /// Writes `JOYTEST` (`$036` — presets upper 6 bits of both mouse counters).
    #[inline]
    pub fn write_joytest(&mut self, val: u16) {
        self.mouse_y = ((val >> 8) as u8 & 0xFC) | (self.mouse_y & 0x03);
        self.mouse_x = ((val as u8) & 0xFC) | (self.mouse_x & 0x03);
    }

    /// Active-low Port 0 primary fire / Mouse Left Button (`CIAA PRA bit 6`).
    #[inline]
    pub const fn port0_fire0_pressed(&self) -> bool {
        (self.mouse_buttons & 0x01) != 0 || (self.port0_buttons & button_bits::A) != 0
    }

    /// Active-low Port 1 primary fire / CD32 Red (`CIAA PRA bit 7`).
    #[inline]
    pub const fn port1_fire0_pressed(&self) -> bool {
        (self.port1_buttons & button_bits::A) != 0
    }

    /// Reads `POTGOR` / `POTINP` (`$016`) exposing Mouse MMB (bit 8, `DATLX`), Mouse RMB (bit 10,
    /// `DATLY`), Port 1 `DATRX` (bit 12), and Port 1 Fire 2 / CD32 serial data output (bit 14,
    /// `DATRY`), active-low, honoring all four `POTGO` `OUTxx` output-drive enables.
    pub fn read_potgor(&self, ciaa_ddra: u8) -> u16 {
        let mut val = 0x5500u16; // All 4 button/pot lines default pulled high (unpressed)

        // Port 0 Middle Mouse Button (MMB) -> bit 8 (`DATLX`, 0 = pressed)
        if (self.mouse_buttons & 0x04) != 0 {
            val &= !(1u16 << 8);
        }

        // Port 0 Right Mouse Button / Fire 2 -> bit 10 (`DATLY`, 0 = pressed)
        let rmb_pressed =
            (self.mouse_buttons & 0x02) != 0 || (self.port0_buttons & button_bits::B) != 0;
        if rmb_pressed {
            val &= !(1u16 << 10);
        }

        // Port 1 Fire 2 (Blue) or CD32 7-button serial shift output -> bit 14 (`DATRY`, 0 = pressed)
        let shift_active =
            self.cd32_pad_enabled && (ciaa_ddra & 0x80) != 0 && (self.potgo & 0xC000) == 0x8000;
        if shift_active {
            let bit_high = ((self.cd32_shift_reg >> self.cd32_bit_index) & 1) != 0;
            if !bit_high {
                val &= !(1u16 << 14);
            }
        } else if (self.port1_buttons & button_bits::B) != 0 {
            val &= !(1u16 << 14);
        }

        // Respect all four POTGO open-drain output-driven pins when OUTxx=1 and DATxx=0:
        // OUTLX (bit 9) -> DATLX (bit 8)
        if (self.potgo & 0x0200) != 0 && (self.potgo & 0x0100) == 0 {
            val &= !(1u16 << 8);
        }
        // OUTLY (bit 11) -> DATLY (bit 10)
        if (self.potgo & 0x0800) != 0 && (self.potgo & 0x0400) == 0 {
            val &= !(1u16 << 10);
        }
        // OUTRX (bit 13) -> DATRX (bit 12)
        if (self.potgo & 0x2000) != 0 && (self.potgo & 0x1000) == 0 {
            val &= !(1u16 << 12);
        }
        // OUTRY (bit 15) -> DATRY (bit 14)
        if (self.potgo & 0x8000) != 0 && (self.potgo & 0x4000) == 0 && !shift_active {
            val &= !(1u16 << 14);
        }

        val
    }
}
