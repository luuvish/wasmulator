// SPDX-License-Identifier: MIT
//! SNES 2-Player 12-button Standard Gamepad + SNES Mouse serial controller (`$4016`/`$4017`)
//! and VBlank Auto-Joypad Read (`$4218..=$421F`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, pointer_flags, InputFrame};

/// Packs a [`wasmulator_core_api::InputFrame`] button bitmask into the 16-bit SNES controller
/// word (`JOYnH << 8 | JOYnL`), MSB-first in serial shift order:
/// `B, Y, Select, Start, Up, Down, Left, Right, A, X, L, R, 0, 0, 0, 0`.
#[inline]
pub const fn pack_snes_pad(buttons: u32) -> u16 {
    let mut out = 0u16;
    if (buttons & button_bits::B) != 0 {
        out |= 1 << 15;
    }
    if (buttons & button_bits::Y) != 0 {
        out |= 1 << 14;
    }
    if (buttons & button_bits::SELECT) != 0 {
        out |= 1 << 13;
    }
    if (buttons & button_bits::START) != 0 {
        out |= 1 << 12;
    }
    if (buttons & button_bits::UP) != 0 {
        out |= 1 << 11;
    }
    if (buttons & button_bits::DOWN) != 0 {
        out |= 1 << 10;
    }
    if (buttons & button_bits::LEFT) != 0 {
        out |= 1 << 9;
    }
    if (buttons & button_bits::RIGHT) != 0 {
        out |= 1 << 8;
    }
    if (buttons & button_bits::A) != 0 {
        out |= 1 << 7;
    }
    if (buttons & button_bits::X) != 0 {
        out |= 1 << 6;
    }
    if (buttons & button_bits::L) != 0 {
        out |= 1 << 5;
    }
    if (buttons & button_bits::R) != 0 {
        out |= 1 << 4;
    }
    out
}

/// Applies SNES Mouse sensitivity scaling (`0` = 1×, `1` = 1.5×, `2` = 2×) and encodes as
/// SNES sign-magnitude byte (`bit 7 = negative`, `bits 6..=0 = magnitude 0..=127`).
#[inline]
fn encode_mouse_delta(raw: i32, sensitivity: u8) -> u8 {
    let scaled = match sensitivity {
        0 => raw,
        1 => {
            if raw.abs() <= 1 {
                raw
            } else {
                (raw * 3) / 2
            }
        }
        _ => raw.saturating_mul(2),
    };
    let clamped = scaled.clamp(-127, 127);
    if clamped < 0 {
        0x80 | ((-clamped) as u8 & 0x7F)
    } else {
        (clamped as u8) & 0x7F
    }
}

/// Complete SNES 2P Gamepad + SNES Mouse serial & auto-joypad controller state.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnesInputController {
    /// Current live 12-button gamepad states packed in SNES serial order (`Port 0`, `Port 1`).
    pad_state: [u16; 2],
    /// 32-bit serial shift registers (`Port 0` = `$4016`, `Port 1` = `$4017`).
    shift_reg: [u32; 2],
    /// Current controller latch/strobe pin (`$4016` bit 0).
    strobe: bool,
    /// Auto-joypad read result registers (`$4218/$4219`..=`$421E/$421F`).
    auto_joy: [u16; 4],

    /// Explicit SNES Mouse port assignment (`Some(0)`, `Some(1)`, or `None` = auto on Port 0).
    mouse_port_override: Option<u8>,
    /// Auto-attach flag set when `InputFrame::pointer_active()` with `pointer_flags::RELATIVE`.
    mouse_auto_attached: bool,
    /// SNES Mouse sensitivity setting (`0` = Slow, `1` = Medium, `2` = Fast).
    mouse_sensitivity: u8,
    /// Live host mouse buttons (`bit 0` = Left, `bit 1` = Right).
    mouse_buttons: u8,
    /// Accumulated relative X movement (`+` right, `-` left) awaiting strobe latch.
    mouse_accum_x: i32,
    /// Accumulated relative Y movement (`+` down, `-` up) awaiting strobe latch.
    mouse_accum_y: i32,
}

impl Default for SnesInputController {
    fn default() -> Self {
        Self::new()
    }
}

impl SnesInputController {
    pub const fn new() -> Self {
        Self {
            pad_state: [0; 2],
            shift_reg: [0xFFFF_FFFF; 2],
            strobe: false,
            auto_joy: [0; 4],
            mouse_port_override: None,
            mouse_auto_attached: false,
            mouse_sensitivity: 0,
            mouse_buttons: 0,
            mouse_accum_x: 0,
            mouse_accum_y: 0,
        }
    }

    /// Resets serial shift registers, strobe, auto-joypad results, and mouse sensitivity while
    /// preserving the host's configured `mouse_port_override`.
    pub fn reset(&mut self) {
        let override_port = self.mouse_port_override;
        *self = Self::new();
        self.mouse_port_override = override_port;
    }

    /// Explicitly configures which controller port (`Some(0)` = Port 1, `Some(1)` = Port 2,
    /// `None` = auto-attach on Port 1 when relative pointer is active) uses the SNES Mouse.
    #[inline]
    pub fn set_mouse_port(&mut self, port: Option<u8>) {
        self.mouse_port_override = port.filter(|&p| p < 2);
    }

    /// Returns the configured mouse port override.
    #[inline]
    pub const fn mouse_port_override(&self) -> Option<u8> {
        self.mouse_port_override
    }

    /// Returns which port (`Some(0)` or `Some(1)`) currently behaves as an attached SNES Mouse.
    #[inline]
    pub const fn active_mouse_port(&self) -> Option<u8> {
        match self.mouse_port_override {
            Some(p) if p < 2 => Some(p),
            _ if self.mouse_auto_attached => Some(0),
            _ => None,
        }
    }

    /// Returns the current SNES Mouse sensitivity level (`0`, `1`, or `2`).
    #[inline]
    pub const fn mouse_sensitivity(&self) -> u8 {
        self.mouse_sensitivity
    }

    /// Updates live 2P gamepad buttons and relative SNES Mouse state from a host [`InputFrame`].
    pub fn update_from_input_frame(&mut self, frame: &InputFrame) {
        self.pad_state[0] = pack_snes_pad(frame.pad_buttons[0]);
        self.pad_state[1] = pack_snes_pad(frame.pad_buttons[1]);

        let rel_active =
            frame.pointer_active() && (frame.pointer_flags & pointer_flags::RELATIVE) != 0;
        self.mouse_auto_attached = rel_active;

        if rel_active || self.mouse_port_override.is_some() {
            if frame.pointer_x != 0 {
                self.mouse_accum_x = self
                    .mouse_accum_x
                    .saturating_add(i32::from(frame.pointer_x))
                    .clamp(-4096, 4096);
            }
            if frame.pointer_y != 0 {
                self.mouse_accum_y = self
                    .mouse_accum_y
                    .saturating_add(i32::from(frame.pointer_y))
                    .clamp(-4096, 4096);
            }
            self.mouse_buttons = frame.pointer_buttons & 0x03;
        } else {
            self.mouse_buttons = 0;
        }
    }

    /// Latches the current gamepad/mouse states into both shift registers.
    fn latch_ports(&mut self) {
        let mouse_port = self.active_mouse_port();
        for port in 0..2u8 {
            if mouse_port == Some(port) {
                let raw_x = self.mouse_accum_x.clamp(-127, 127);
                let raw_y = self.mouse_accum_y.clamp(-127, 127);
                self.mouse_accum_x -= raw_x;
                self.mouse_accum_y -= raw_y;

                let left = (self.mouse_buttons & 0x01) != 0;
                let right = (self.mouse_buttons & 0x02) != 0;

                // SNES Mouse 32-bit serial packet:
                // - Byte 0 (bits 31..24): 0x00
                // - Byte 1 (bits 23..16): [Right, Left, Sens1, Sens0, 0, 0, 0, 1] (signature 0x1)
                // - Byte 2 (bits 15..8):  [Y_sign (1=Up), Y_mag6..0]
                // - Byte 3 (bits 7..0):   [X_sign (1=Left), X_mag6..0]
                let byte0 = 0x00u8;
                let byte1 = (u8::from(right) << 7)
                    | (u8::from(left) << 6)
                    | ((self.mouse_sensitivity & 0x03) << 4)
                    | 0x01;
                let byte2 = encode_mouse_delta(raw_y, self.mouse_sensitivity);
                let byte3 = encode_mouse_delta(raw_x, self.mouse_sensitivity);

                self.shift_reg[usize::from(port)] =
                    u32::from_be_bytes([byte0, byte1, byte2, byte3]);
            } else {
                // Standard 16-bit gamepad word in bits 31..16, followed by 1s in bits 15..0.
                self.shift_reg[usize::from(port)] =
                    (u32::from(self.pad_state[usize::from(port)]) << 16) | 0x0000_FFFF;
            }
        }
    }

    /// Handles a CPU write to `$4016` (`JOYSER0` strobe latch).
    pub fn write_strobe(&mut self, val: u8) {
        let new_strobe = (val & 0x01) != 0;
        if self.strobe && !new_strobe {
            // Falling edge (1 -> 0) latches both controller ports.
            self.latch_ports();
        }
        self.strobe = new_strobe;
    }

    /// Clocks a single serial bit from `port` (`0` = `$4016`, `1` = `$4017`).
    fn clock_port_bit(&mut self, port: u8) -> u8 {
        let is_mouse = self.active_mouse_port() == Some(port);
        if self.strobe {
            if is_mouse {
                // Clocking the SNES Mouse while strobe=1 cycles sensitivity 0 -> 1 -> 2 -> 0.
                self.mouse_sensitivity = (self.mouse_sensitivity + 1) % 3;
                0
            } else {
                // Standard gamepad continuously outputs live B button bit while strobe=1.
                ((self.pad_state[usize::from(port)] >> 15) & 1) as u8
            }
        } else {
            let idx = usize::from(port);
            let bit = ((self.shift_reg[idx] >> 31) & 1) as u8;
            self.shift_reg[idx] = (self.shift_reg[idx] << 1) | 1;
            bit
        }
    }

    /// Handles a CPU read from `$4016` (`JOYSER0`).
    #[inline]
    pub fn read_joyser0(&mut self, open_bus: u8) -> u8 {
        let bit0 = self.clock_port_bit(0);
        (open_bus & 0xFC) | bit0
    }

    /// Handles a CPU read from `$4017` (`JOYSER1`). Bits `4..=2` read high (`0x1C`) on hardware.
    #[inline]
    pub fn read_joyser1(&mut self, open_bus: u8) -> u8 {
        let bit0 = self.clock_port_bit(1);
        (open_bus & 0xE0) | 0x1C | bit0
    }

    /// Executes SNES VBlank Auto-Joypad Read (`$4200` bit 0 enabled): strobes `1 -> 0` and
    /// clocks 16 serial bits from each port into `$4218..=$421F`.
    ///
    /// For an attached SNES Mouse, this populates `JOYnH/L` with Bytes 0–1 (signature `0x1`,
    /// buttons, sensitivity) and leaves the shift register aligned at Byte 2 (Y/X deltas) for
    /// manual `$4016`/`$4017` reads, matching real hardware.
    pub fn perform_auto_joypad_read(&mut self) {
        self.write_strobe(1);
        self.write_strobe(0);

        let mut j1 = 0u16;
        let mut j2 = 0u16;
        for _ in 0..16 {
            j1 = (j1 << 1) | u16::from(self.clock_port_bit(0));
            j2 = (j2 << 1) | u16::from(self.clock_port_bit(1));
        }
        self.auto_joy[0] = j1;
        self.auto_joy[1] = j2;
        self.auto_joy[2] = 0;
        self.auto_joy[3] = 0;
    }

    /// Reads an Auto-Joypad result register (`$4218..=$421F`).
    #[inline]
    pub const fn read_auto_joy_reg(&self, addr: u16) -> u8 {
        match addr {
            0x4218 => self.auto_joy[0] as u8,
            0x4219 => (self.auto_joy[0] >> 8) as u8,
            0x421A => self.auto_joy[1] as u8,
            0x421B => (self.auto_joy[1] >> 8) as u8,
            0x421C => self.auto_joy[2] as u8,
            0x421D => (self.auto_joy[2] >> 8) as u8,
            0x421E => self.auto_joy[3] as u8,
            0x421F => (self.auto_joy[3] >> 8) as u8,
            _ => 0,
        }
    }

    /// Returns the latched 16-bit auto-joypad word for Port `0` (`JOY1`) or `1` (`JOY2`).
    #[inline]
    pub const fn auto_joy_word(&self, index: usize) -> u16 {
        if index < 4 {
            self.auto_joy[index]
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gamepad_serial_protocol_and_auto_joypad() {
        let mut ctrl = SnesInputController::new();
        let mut frame = InputFrame::neutral();
        frame.pad_buttons[0] =
            button_bits::B | button_bits::START | button_bits::A | button_bits::R;
        frame.pad_buttons[1] = button_bits::Y | button_bits::UP | button_bits::L;
        ctrl.update_from_input_frame(&frame);

        // Strobe high returns live B bit on Port 0 without shifting.
        ctrl.write_strobe(1);
        assert_eq!(ctrl.read_joyser0(0x00) & 1, 1); // B pressed
        assert_eq!(ctrl.read_joyser0(0x00) & 1, 1); // Still B
        assert_eq!(ctrl.read_joyser1(0x00) & 0x1D, 0x1C); // B not pressed, bits 4..2 high
        ctrl.write_strobe(0);

        // Shift 16 bits from Port 0 and verify exact SNES bit order.
        let mut p0_word = 0u16;
        for _ in 0..16 {
            p0_word = (p0_word << 1) | u16::from(ctrl.read_joyser0(0x00) & 1);
        }
        assert_eq!(p0_word, (1 << 15) | (1 << 12) | (1 << 7) | (1 << 4));
        // Reads 17+ continuously output 1.
        assert_eq!(ctrl.read_joyser0(0x00) & 1, 1);
        assert_eq!(ctrl.read_joyser0(0x00) & 1, 1);

        // Auto-joypad populates $4218..=$421B matching Port 0 and Port 1.
        ctrl.perform_auto_joypad_read();
        let joy1 = u16::from_le_bytes([
            ctrl.read_auto_joy_reg(0x4218),
            ctrl.read_auto_joy_reg(0x4219),
        ]);
        let joy2 = u16::from_le_bytes([
            ctrl.read_auto_joy_reg(0x421A),
            ctrl.read_auto_joy_reg(0x421B),
        ]);
        assert_eq!(joy1, p0_word);
        assert_eq!(joy2, (1 << 14) | (1 << 11) | (1 << 5));
    }

    #[test]
    fn snes_mouse_32bit_protocol_sensitivity_and_auto_attach() {
        let mut ctrl = SnesInputController::new();
        assert_eq!(ctrl.active_mouse_port(), None);

        // Auto-attach on Port 0 when pointer_active() && RELATIVE.
        let mut frame = InputFrame::neutral();
        frame.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
        frame.pointer_x = -25; // Left 25
        frame.pointer_y = 42; // Down 42
        frame.pointer_buttons = 0b11; // Left + Right pressed
        ctrl.update_from_input_frame(&frame);
        assert_eq!(ctrl.active_mouse_port(), Some(0));

        // Cycle sensitivity while strobe=1: 0 -> 1 -> 2 -> 0 -> 1
        ctrl.write_strobe(1);
        assert_eq!(ctrl.mouse_sensitivity(), 0);
        let _ = ctrl.read_joyser0(0x00);
        assert_eq!(ctrl.mouse_sensitivity(), 1);
        let _ = ctrl.read_joyser0(0x00);
        assert_eq!(ctrl.mouse_sensitivity(), 2);
        let _ = ctrl.read_joyser0(0x00);
        assert_eq!(ctrl.mouse_sensitivity(), 0);
        ctrl.write_strobe(0); // Latch packet at sensitivity 0

        let mut word = 0u32;
        for _ in 0..32 {
            word = (word << 1) | u32::from(ctrl.read_joyser0(0x00) & 1);
        }
        let [b0, b1, b2, b3] = word.to_be_bytes();
        assert_eq!(b0, 0x00);
        assert_eq!(b1 & 0x0F, 0x01); // Mouse signature
        assert_eq!((b1 >> 4) & 0x03, 0); // Sensitivity 0
        assert_eq!((b1 >> 6) & 0x03, 0b11); // L + R buttons
        assert_eq!(b2, 42); // Down +42 (sign bit 0)
        assert_eq!(b3, 0x80 | 25); // Left -25 (sign bit 1, mag 25)
                                   // Reads 33+ output 1.
        assert_eq!(ctrl.read_joyser0(0x00) & 1, 1);

        // Mario Paint flow: auto-joypad reads first 16 bits, manual reads next 16 bits (Y/X) on Port 1.
        ctrl.set_mouse_port(Some(1));
        assert_eq!(ctrl.active_mouse_port(), Some(1));
        frame.pointer_x = 12;
        frame.pointer_y = -7;
        frame.pointer_buttons = 0x01; // Left only
        ctrl.update_from_input_frame(&frame);
        ctrl.perform_auto_joypad_read();

        let joy2h = ctrl.read_auto_joy_reg(0x421B);
        let joy2l = ctrl.read_auto_joy_reg(0x421A);
        assert_eq!(joy2h, 0x00);
        assert_eq!(joy2l, 0x41); // Left button (0x40) | signature (0x01)

        let mut xy = 0u16;
        for _ in 0..16 {
            xy = (xy << 1) | u16::from(ctrl.read_joyser1(0x00) & 1);
        }
        let [y_byte, x_byte] = xy.to_be_bytes();
        assert_eq!(y_byte, 0x80 | 7); // Up 7
        assert_eq!(x_byte, 12); // Right 12

        // Serde round-trip
        let enc = postcard::to_allocvec(&ctrl).unwrap();
        let dec: SnesInputController = postcard::from_bytes(&enc).unwrap();
        assert_eq!(dec, ctrl);
    }
}
