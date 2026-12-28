// SPDX-License-Identifier: MIT
//! Fixed 64-byte binary layout `InputFrame` shared across Web linear memory, CLI, and `.wmov`.

use serde::{Deserialize, Serialize};

use crate::system::KeyboardLayout;

/// Exact little-endian wire size of [`InputFrame`] in bytes (cache-line aligned).
pub const INPUT_FRAME_BYTES: usize = 64;

/// Canonical button bit definitions shared across descriptors, hosts, and `.wmov` scripts.
pub mod button_bits {
    pub const UP: u32 = 1 << 0;
    pub const DOWN: u32 = 1 << 1;
    pub const LEFT: u32 = 1 << 2;
    pub const RIGHT: u32 = 1 << 3;
    pub const A: u32 = 1 << 4;
    pub const B: u32 = 1 << 5;
    pub const X: u32 = 1 << 6;
    pub const Y: u32 = 1 << 7;
    pub const L: u32 = 1 << 8;
    pub const R: u32 = 1 << 9;
    pub const SELECT: u32 = 1 << 10;
    pub const START: u32 = 1 << 11;
    pub const HOME: u32 = 1 << 12;
    pub const HOLD: u32 = 1 << 13;
    pub const LID: u32 = 1 << 14;
}

/// Pointer flag bits inside [`InputFrame::pointer_flags`].
pub mod pointer_flags {
    /// Touch pressed or pointer active.
    pub const ACTIVE: u8 = 1 << 0;
    /// `pointer_x`/`pointer_y` represent relative mouse deltas rather than absolute display coords.
    pub const RELATIVE: u8 = 1 << 1;
    /// Display ID mask stored in bits `2..=3`.
    pub const DISPLAY_ID_SHIFT: u8 = 2;
    pub const DISPLAY_ID_MASK: u8 = 0b11 << DISPLAY_ID_SHIFT;
}

/// Microphone flag bits inside [`InputFrame::mic_flags`].
pub mod mic_flags {
    /// Synthetic blow-noise generator active.
    pub const SYNTHETIC_BLOW: u8 = 1 << 0;
    /// Live host microphone sample active.
    pub const LIVE_MIC: u8 = 1 << 1;
}

/// Per-frame host input snapshot with a strict 64-byte little-endian binary wire layout.
///
/// Binary layout (`INPUT_FRAME_BYTES = 64`):
/// - `0..4`: `pad0_buttons` (`u32 LE`)
/// - `4..8`: `pad1_buttons` (`u32 LE`)
/// - `8..16`: `pad0_axes` (`[i16; 4] LE`: LX, LY, RX, RY)
/// - `16..24`: `pad1_axes` (`[i16; 4] LE`: LX, LY, RX, RY)
/// - `24..26`: `pointer_x` (`i16 LE`)
/// - `26..28`: `pointer_y` (`i16 LE`)
/// - `28`: `pointer_buttons` (`u8`)
/// - `29`: `pointer_flags` (`u8`)
/// - `30`: `mic_level` (`u8`)
/// - `31`: `mic_flags` (`u8`)
/// - `32..48`: `keyboard_matrix` (`[u8; 16]`, 16 rows × 8 columns)
/// - `48`: `keyboard_layout` (`u8`, [`KeyboardLayout`])
/// - `49`: `reserved0` (`u8`)
/// - `50..52`: `system_flags` (`u16 LE`)
/// - `52..64`: `reserved` (`[u8; 12]`, zeroed)
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InputFrame {
    pub pad0_buttons: u32,
    pub pad1_buttons: u32,
    pub pad0_axes: [i16; 4],
    pub pad1_axes: [i16; 4],
    pub pointer_x: i16,
    pub pointer_y: i16,
    pub pointer_buttons: u8,
    pub pointer_flags: u8,
    pub mic_level: u8,
    pub mic_flags: u8,
    pub keyboard_matrix: [u8; 16],
    pub keyboard_layout: u8,
    pub reserved0: u8,
    pub system_flags: u16,
    pub reserved: [u8; 12],
}

const _: () = {
    assert!(core::mem::size_of::<InputFrame>() == INPUT_FRAME_BYTES);
};

impl InputFrame {
    /// Returns an all-zero neutral input frame.
    #[inline]
    pub const fn neutral() -> Self {
        Self {
            pad0_buttons: 0,
            pad1_buttons: 0,
            pad0_axes: [0; 4],
            pad1_axes: [0; 4],
            pointer_x: 0,
            pointer_y: 0,
            pointer_buttons: 0,
            pointer_flags: 0,
            mic_level: 0,
            mic_flags: 0,
            keyboard_matrix: [0; 16],
            keyboard_layout: 0,
            reserved0: 0,
            system_flags: 0,
            reserved: [0; 12],
        }
    }

    /// Returns whether a button mask is active on Port `0` or `1`.
    #[inline]
    pub const fn button_pressed(&self, port: u8, mask: u32) -> bool {
        match port {
            0 => (self.pad0_buttons & mask) != 0,
            1 => (self.pad1_buttons & mask) != 0,
            _ => false,
        }
    }

    /// Returns whether matrix key `(row, col)` is pressed (`row < 16`, `col < 8`).
    #[inline]
    pub const fn matrix_key_pressed(&self, row: u8, col: u8) -> bool {
        if row >= 16 || col >= 8 {
            return false;
        }
        (self.keyboard_matrix[row as usize] & (1u8 << col)) != 0
    }

    /// Sets or clears matrix key `(row, col)`.
    #[inline]
    pub fn set_matrix_key(&mut self, row: u8, col: u8, pressed: bool) {
        if row >= 16 || col >= 8 {
            return;
        }
        let bit = 1u8 << col;
        if pressed {
            self.keyboard_matrix[row as usize] |= bit;
        } else {
            self.keyboard_matrix[row as usize] &= !bit;
        }
    }

    /// Returns the decoded [`KeyboardLayout`] (defaulting to [`KeyboardLayout::Intl`]).
    #[inline]
    pub const fn layout(&self) -> KeyboardLayout {
        match KeyboardLayout::from_u8(self.keyboard_layout) {
            Some(l) => l,
            None => KeyboardLayout::Intl,
        }
    }

    /// Returns whether the pointer/touch input is active.
    #[inline]
    pub const fn pointer_active(&self) -> bool {
        (self.pointer_flags & pointer_flags::ACTIVE) != 0
    }

    /// Returns the display ID associated with pointer/touch coordinates.
    #[inline]
    pub const fn pointer_display_id(&self) -> u8 {
        (self.pointer_flags & pointer_flags::DISPLAY_ID_MASK) >> pointer_flags::DISPLAY_ID_SHIFT
    }

    /// Packs this frame into its canonical 64-byte little-endian binary wire representation.
    pub fn to_bytes(&self) -> [u8; INPUT_FRAME_BYTES] {
        let mut out = [0u8; INPUT_FRAME_BYTES];
        out[0..4].copy_from_slice(&self.pad0_buttons.to_le_bytes());
        out[4..8].copy_from_slice(&self.pad1_buttons.to_le_bytes());
        for (i, axis) in self.pad0_axes.iter().enumerate() {
            let off = 8 + i * 2;
            out[off..off + 2].copy_from_slice(&axis.to_le_bytes());
        }
        for (i, axis) in self.pad1_axes.iter().enumerate() {
            let off = 16 + i * 2;
            out[off..off + 2].copy_from_slice(&axis.to_le_bytes());
        }
        out[24..26].copy_from_slice(&self.pointer_x.to_le_bytes());
        out[26..28].copy_from_slice(&self.pointer_y.to_le_bytes());
        out[28] = self.pointer_buttons;
        out[29] = self.pointer_flags;
        out[30] = self.mic_level;
        out[31] = self.mic_flags;
        out[32..48].copy_from_slice(&self.keyboard_matrix);
        out[48] = self.keyboard_layout;
        out[49] = self.reserved0;
        out[50..52].copy_from_slice(&self.system_flags.to_le_bytes());
        out[52..64].copy_from_slice(&self.reserved);
        out
    }

    /// Unpacks a canonical 64-byte little-endian binary representation into an [`InputFrame`].
    pub fn from_bytes(raw: &[u8; INPUT_FRAME_BYTES]) -> Self {
        let mut pad0_axes = [0i16; 4];
        let mut pad1_axes = [0i16; 4];
        for i in 0..4 {
            let o0 = 8 + i * 2;
            pad0_axes[i] = i16::from_le_bytes([raw[o0], raw[o0 + 1]]);
            let o1 = 16 + i * 2;
            pad1_axes[i] = i16::from_le_bytes([raw[o1], raw[o1 + 1]]);
        }
        let mut keyboard_matrix = [0u8; 16];
        keyboard_matrix.copy_from_slice(&raw[32..48]);
        let mut reserved = [0u8; 12];
        reserved.copy_from_slice(&raw[52..64]);

        Self {
            pad0_buttons: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            pad1_buttons: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            pad0_axes,
            pad1_axes,
            pointer_x: i16::from_le_bytes([raw[24], raw[25]]),
            pointer_y: i16::from_le_bytes([raw[26], raw[27]]),
            pointer_buttons: raw[28],
            pointer_flags: raw[29],
            mic_level: raw[30],
            mic_flags: raw[31],
            keyboard_matrix,
            keyboard_layout: raw[48],
            reserved0: raw[49],
            system_flags: u16::from_le_bytes([raw[50], raw[51]]),
            reserved,
        }
    }

    /// Unpacks an [`InputFrame`] from a byte slice if its length is at least 64 bytes.
    pub fn from_slice(slice: &[u8]) -> Option<Self> {
        let arr: &[u8; INPUT_FRAME_BYTES] = slice.get(..INPUT_FRAME_BYTES)?.try_into().ok()?;
        Some(Self::from_bytes(arr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_frame_binary_round_trip() {
        let mut frame = InputFrame::neutral();
        frame.pad0_buttons = button_bits::A | button_bits::START;
        frame.pad1_buttons = button_bits::LEFT | button_bits::B;
        frame.pad0_axes = [-1234, 5678, 0, -32768];
        frame.pointer_x = 128;
        frame.pointer_y = 96;
        frame.pointer_buttons = 1;
        frame.pointer_flags = pointer_flags::ACTIVE | (1 << pointer_flags::DISPLAY_ID_SHIFT);
        frame.mic_level = 200;
        frame.mic_flags = mic_flags::SYNTHETIC_BLOW;
        frame.set_matrix_key(3, 5, true);
        frame.keyboard_layout = KeyboardLayout::Korean2Bulsik as u8;

        let bytes = frame.to_bytes();
        assert_eq!(bytes.len(), INPUT_FRAME_BYTES);
        let decoded = InputFrame::from_bytes(&bytes);
        assert_eq!(decoded, frame);
        assert!(decoded.matrix_key_pressed(3, 5));
        assert_eq!(decoded.pointer_display_id(), 1);
        assert_eq!(decoded.layout(), KeyboardLayout::Korean2Bulsik);
    }
}
