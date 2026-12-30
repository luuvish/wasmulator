// SPDX-License-Identifier: MIT
//! Fixed 128-byte binary layout `InputFrame` shared across Web linear memory, CLI, and `.wmov`.

use core::fmt;

use serde::de::{self, SeqAccess, Visitor};
use serde::ser::SerializeTuple;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::system::KeyboardLayout;

/// Exact little-endian wire size of canonical Phase 4.5+ [`InputFrame`] in bytes
/// (2× cache-line aligned, zero `#[repr(C)]` padding).
pub const INPUT_FRAME_BYTES: usize = 128;

/// Legacy Phase 1–4 `InputFrame` wire size in bytes (used for `WMOV` v1 backward read compat).
pub const INPUT_FRAME_V1_BYTES: usize = 64;

/// Maximum local gamepad ports encoded inside [`InputFrame`].
pub const INPUT_PORT_COUNT: usize = 4;

/// Number of signed 16-bit analog axes per gamepad port (`[LX, LY, RX, RY, LT, RT]`).
pub const INPUT_AXES_PER_PORT: usize = 6;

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
    pub const L2: u32 = 1 << 15;
    pub const R2: u32 = 1 << 16;
    pub const L3: u32 = 1 << 17;
    pub const R3: u32 = 1 << 18;
    pub const C_UP: u32 = 1 << 19;
    pub const C_DOWN: u32 = 1 << 20;
    pub const C_LEFT: u32 = 1 << 21;
    pub const C_RIGHT: u32 = 1 << 22;
    pub const Z: u32 = 1 << 23;
    pub const MODE: u32 = 1 << 24;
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

const fn default_reserved_36() -> [u8; 36] {
    [0u8; 36]
}

mod serde_reserved_36 {
    use super::*;

    pub fn serialize<S>(arr: &[u8; 36], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut tup = serializer.serialize_tuple(36)?;
        for &b in arr {
            tup.serialize_element(&b)?;
        }
        tup.end()
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[u8; 36], D::Error>
    where
        D: Deserializer<'de>,
    {
        struct Reserved36Visitor;

        impl<'de> Visitor<'de> for Reserved36Visitor {
            type Value = [u8; 36];

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a 36-byte array")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut out = [0u8; 36];
                for (idx, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(idx, &self))?;
                }
                Ok(out)
            }
        }

        deserializer.deserialize_tuple(36, Reserved36Visitor)
    }
}

/// Per-frame host input snapshot with a strict 128-byte little-endian binary wire layout.
///
/// Binary layout (`INPUT_FRAME_BYTES = 128`):
/// - `0..16`: `pad_buttons` (`[u32; 4] LE`, 4P × 32 digital buttons)
/// - `16..64`: `pad_axes` (`[[i16; 6]; 4] LE`, 4P × `[LX, LY, RX, RY, LT, RT]`)
/// - `64..66`: `pointer_x` (`i16 LE`)
/// - `66..68`: `pointer_y` (`i16 LE`)
/// - `68`: `pointer_buttons` (`u8`)
/// - `69`: `pointer_flags` (`u8`)
/// - `70`: `mic_level` (`u8`)
/// - `71`: `mic_flags` (`u8`)
/// - `72..88`: `keyboard_matrix` (`[u8; 16]`, 16 rows × 8 columns = 128 keys)
/// - `88`: `keyboard_layout` (`u8`, [`KeyboardLayout`])
/// - `89`: `reserved0` (`u8`)
/// - `90..92`: `system_flags` (`u16 LE`)
/// - `92..128`: `reserved` (`[u8; 36]`, zeroed)
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InputFrame {
    pub pad_buttons: [u32; 4],
    pub pad_axes: [[i16; 6]; 4],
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
    #[serde(default = "default_reserved_36", with = "serde_reserved_36")]
    pub reserved: [u8; 36],
}

impl Default for InputFrame {
    #[inline]
    fn default() -> Self {
        Self::neutral()
    }
}

const _: () = {
    assert!(core::mem::size_of::<InputFrame>() == INPUT_FRAME_BYTES);
    assert!(core::mem::offset_of!(InputFrame, pad_buttons) == 0);
    assert!(core::mem::offset_of!(InputFrame, pad_axes) == 16);
    assert!(core::mem::offset_of!(InputFrame, pointer_x) == 64);
    assert!(core::mem::offset_of!(InputFrame, pointer_y) == 66);
    assert!(core::mem::offset_of!(InputFrame, pointer_buttons) == 68);
    assert!(core::mem::offset_of!(InputFrame, pointer_flags) == 69);
    assert!(core::mem::offset_of!(InputFrame, mic_level) == 70);
    assert!(core::mem::offset_of!(InputFrame, mic_flags) == 71);
    assert!(core::mem::offset_of!(InputFrame, keyboard_matrix) == 72);
    assert!(core::mem::offset_of!(InputFrame, keyboard_layout) == 88);
    assert!(core::mem::offset_of!(InputFrame, reserved0) == 89);
    assert!(core::mem::offset_of!(InputFrame, system_flags) == 90);
    assert!(core::mem::offset_of!(InputFrame, reserved) == 92);
};

impl InputFrame {
    /// Returns an all-zero neutral input frame.
    #[inline]
    pub const fn neutral() -> Self {
        Self {
            pad_buttons: [0; 4],
            pad_axes: [[0; 6]; 4],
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
            reserved: [0; 36],
        }
    }

    /// Returns whether a button mask is active on Port `0..4`.
    #[inline]
    pub const fn button_pressed(&self, port: u8, mask: u32) -> bool {
        if (port as usize) < INPUT_PORT_COUNT {
            (self.pad_buttons[port as usize] & mask) != 0
        } else {
            false
        }
    }

    /// Sets or clears a button bitmask on Port `0..4` (no-op for out-of-range ports).
    #[inline]
    pub fn set_button(&mut self, port: u8, mask: u32, pressed: bool) {
        if let Some(slot) = self.pad_buttons.get_mut(port as usize) {
            if pressed {
                *slot |= mask;
            } else {
                *slot &= !mask;
            }
        }
    }

    /// Returns signed analog axis `index` (`0..6`: `LX, LY, RX, RY, LT, RT`) on Port `0..4`,
    /// or `0` if `port >= 4` or `index >= 6`.
    #[inline]
    pub const fn axis(&self, port: u8, index: u8) -> i16 {
        if (port as usize) < INPUT_PORT_COUNT && (index as usize) < INPUT_AXES_PER_PORT {
            self.pad_axes[port as usize][index as usize]
        } else {
            0
        }
    }

    /// Sets signed analog axis `index` (`0..6`) on Port `0..4` (no-op for out-of-range indices).
    #[inline]
    pub fn set_axis(&mut self, port: u8, index: u8, value: i16) {
        if let Some(axes) = self.pad_axes.get_mut(port as usize) {
            if let Some(slot) = axes.get_mut(index as usize) {
                *slot = value;
            }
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

    /// Packs this frame into its canonical 128-byte little-endian binary wire representation.
    pub fn to_bytes(&self) -> [u8; INPUT_FRAME_BYTES] {
        let mut out = [0u8; INPUT_FRAME_BYTES];
        for (port, buttons) in self.pad_buttons.iter().enumerate() {
            let off = port * 4;
            out[off..off + 4].copy_from_slice(&buttons.to_le_bytes());
        }
        for (port, axes) in self.pad_axes.iter().enumerate() {
            let base = 16 + port * 12;
            for (i, axis) in axes.iter().enumerate() {
                let off = base + i * 2;
                out[off..off + 2].copy_from_slice(&axis.to_le_bytes());
            }
        }
        out[64..66].copy_from_slice(&self.pointer_x.to_le_bytes());
        out[66..68].copy_from_slice(&self.pointer_y.to_le_bytes());
        out[68] = self.pointer_buttons;
        out[69] = self.pointer_flags;
        out[70] = self.mic_level;
        out[71] = self.mic_flags;
        out[72..88].copy_from_slice(&self.keyboard_matrix);
        out[88] = self.keyboard_layout;
        out[89] = self.reserved0;
        out[90..92].copy_from_slice(&self.system_flags.to_le_bytes());
        out[92..128].copy_from_slice(&self.reserved);
        out
    }

    /// Unpacks a canonical 128-byte little-endian binary representation into an [`InputFrame`].
    pub fn from_bytes(raw: &[u8; INPUT_FRAME_BYTES]) -> Self {
        let mut pad_buttons = [0u32; INPUT_PORT_COUNT];
        for (port, slot) in pad_buttons.iter_mut().enumerate() {
            let off = port * 4;
            *slot = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        }
        let mut pad_axes = [[0i16; INPUT_AXES_PER_PORT]; INPUT_PORT_COUNT];
        for (port, axes) in pad_axes.iter_mut().enumerate() {
            let base = 16 + port * 12;
            for (i, slot) in axes.iter_mut().enumerate() {
                let off = base + i * 2;
                *slot = i16::from_le_bytes([raw[off], raw[off + 1]]);
            }
        }
        let mut keyboard_matrix = [0u8; 16];
        keyboard_matrix.copy_from_slice(&raw[72..88]);
        let mut reserved = [0u8; 36];
        reserved.copy_from_slice(&raw[92..128]);

        Self {
            pad_buttons,
            pad_axes,
            pointer_x: i16::from_le_bytes([raw[64], raw[65]]),
            pointer_y: i16::from_le_bytes([raw[66], raw[67]]),
            pointer_buttons: raw[68],
            pointer_flags: raw[69],
            mic_level: raw[70],
            mic_flags: raw[71],
            keyboard_matrix,
            keyboard_layout: raw[88],
            reserved0: raw[89],
            system_flags: u16::from_le_bytes([raw[90], raw[91]]),
            reserved,
        }
    }

    /// Upgrades a legacy 64-byte Phase 1–4 (`WMOV` v1) binary input frame into a canonical
    /// 128-byte [`InputFrame`], zero-extending ports `2..4`, analog trigger axes `4..6` (`LT`/`RT`),
    /// and the 36-byte reserved tail.
    pub fn from_v1_bytes(raw: &[u8; INPUT_FRAME_V1_BYTES]) -> Self {
        let mut frame = Self::neutral();
        frame.pad_buttons[0] = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        frame.pad_buttons[1] = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        for i in 0..4 {
            let o0 = 8 + i * 2;
            frame.pad_axes[0][i] = i16::from_le_bytes([raw[o0], raw[o0 + 1]]);
            let o1 = 16 + i * 2;
            frame.pad_axes[1][i] = i16::from_le_bytes([raw[o1], raw[o1 + 1]]);
        }
        frame.pointer_x = i16::from_le_bytes([raw[24], raw[25]]);
        frame.pointer_y = i16::from_le_bytes([raw[26], raw[27]]);
        frame.pointer_buttons = raw[28];
        frame.pointer_flags = raw[29];
        frame.mic_level = raw[30];
        frame.mic_flags = raw[31];
        frame.keyboard_matrix.copy_from_slice(&raw[32..48]);
        frame.keyboard_layout = raw[48];
        frame.reserved0 = raw[49];
        frame.system_flags = u16::from_le_bytes([raw[50], raw[51]]);
        frame
    }

    /// Unpacks an [`InputFrame`] from a byte slice if its length is at least 128 bytes.
    pub fn from_slice(slice: &[u8]) -> Option<Self> {
        let arr: &[u8; INPUT_FRAME_BYTES] = slice.get(..INPUT_FRAME_BYTES)?.try_into().ok()?;
        Some(Self::from_bytes(arr))
    }

    /// Unpacks a legacy 64-byte v1 [`InputFrame`] from a byte slice if its length is at least 64 bytes.
    pub fn from_v1_slice(slice: &[u8]) -> Option<Self> {
        let arr: &[u8; INPUT_FRAME_V1_BYTES] =
            slice.get(..INPUT_FRAME_V1_BYTES)?.try_into().ok()?;
        Some(Self::from_v1_bytes(arr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_frame_128b_binary_wire_layout_and_round_trip() {
        let mut frame = InputFrame::neutral();
        frame.set_button(
            0,
            button_bits::A | button_bits::START | button_bits::L2,
            true,
        );
        frame.set_button(
            1,
            button_bits::LEFT | button_bits::B | button_bits::R3,
            true,
        );
        frame.set_button(
            2,
            button_bits::C_UP | button_bits::C_RIGHT | button_bits::Z,
            true,
        );
        frame.set_button(
            3,
            button_bits::C_DOWN | button_bits::C_LEFT | button_bits::MODE,
            true,
        );
        frame.set_button(0, button_bits::START, false);
        frame.set_button(4, button_bits::A, true); // out-of-range port ignored safely

        frame.set_axis(0, 0, -1234);
        frame.set_axis(0, 1, 5678);
        frame.set_axis(0, 4, 24000);
        frame.set_axis(0, 5, 32767);
        frame.set_axis(3, 2, -32768);
        frame.set_axis(3, 5, 16384);
        frame.set_axis(4, 0, 999); // out-of-range port ignored
        frame.set_axis(0, 6, 999); // out-of-range axis ignored

        frame.pointer_x = 128;
        frame.pointer_y = -96;
        frame.pointer_buttons = 0x03;
        frame.pointer_flags = pointer_flags::ACTIVE | (1 << pointer_flags::DISPLAY_ID_SHIFT);
        frame.mic_level = 200;
        frame.mic_flags = mic_flags::SYNTHETIC_BLOW;
        frame.set_matrix_key(3, 5, true);
        frame.set_matrix_key(15, 7, true);
        frame.keyboard_layout = KeyboardLayout::Korean2Bulsik as u8;
        frame.reserved0 = 0x5A;
        frame.system_flags = 0xBEEF;

        let bytes = frame.to_bytes();
        assert_eq!(bytes.len(), INPUT_FRAME_BYTES);
        assert_eq!(bytes.len(), 128);

        // Verify exact little-endian wire offsets against docs/architecture/01-core-api.md Section 6.
        assert_eq!(
            u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            button_bits::A | button_bits::L2
        );
        assert_eq!(
            u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            button_bits::C_DOWN | button_bits::C_LEFT | button_bits::MODE
        );
        assert_eq!(i16::from_le_bytes(bytes[16..18].try_into().unwrap()), -1234);
        assert_eq!(i16::from_le_bytes(bytes[24..26].try_into().unwrap()), 24000);
        assert_eq!(i16::from_le_bytes(bytes[26..28].try_into().unwrap()), 32767);
        assert_eq!(
            i16::from_le_bytes(bytes[56..58].try_into().unwrap()),
            -32768
        );
        assert_eq!(i16::from_le_bytes(bytes[62..64].try_into().unwrap()), 16384);
        assert_eq!(i16::from_le_bytes(bytes[64..66].try_into().unwrap()), 128);
        assert_eq!(i16::from_le_bytes(bytes[66..68].try_into().unwrap()), -96);
        assert_eq!(bytes[68], 0x03);
        assert_eq!(
            bytes[69],
            pointer_flags::ACTIVE | (1 << pointer_flags::DISPLAY_ID_SHIFT)
        );
        assert_eq!(bytes[70], 200);
        assert_eq!(bytes[71], mic_flags::SYNTHETIC_BLOW);
        assert_eq!(bytes[72 + 3], 1 << 5);
        assert_eq!(bytes[72 + 15], 1 << 7);
        assert_eq!(bytes[88], KeyboardLayout::Korean2Bulsik as u8);
        assert_eq!(bytes[89], 0x5A);
        assert_eq!(
            u16::from_le_bytes(bytes[90..92].try_into().unwrap()),
            0xBEEF
        );
        assert_eq!(&bytes[92..128], &[0u8; 36]);

        let decoded = InputFrame::from_bytes(&bytes);
        assert_eq!(decoded, frame);
        assert_eq!(InputFrame::from_slice(&bytes), Some(frame));
        assert_eq!(InputFrame::from_slice(&bytes[..127]), None);

        assert!(decoded.button_pressed(0, button_bits::L2));
        assert!(!decoded.button_pressed(0, button_bits::START));
        assert!(decoded.button_pressed(2, button_bits::Z));
        assert!(decoded.button_pressed(3, button_bits::MODE));
        assert!(!decoded.button_pressed(4, u32::MAX));
        assert_eq!(decoded.axis(0, 4), 24000);
        assert_eq!(decoded.axis(3, 5), 16384);
        assert_eq!(decoded.axis(4, 0), 0);
        assert_eq!(decoded.axis(0, 6), 0);
        assert!(decoded.matrix_key_pressed(3, 5));
        assert!(decoded.matrix_key_pressed(15, 7));
        assert_eq!(decoded.pointer_display_id(), 1);
        assert_eq!(decoded.layout(), KeyboardLayout::Korean2Bulsik);
    }

    #[test]
    fn input_frame_from_v1_bytes_upgrades_64b_to_128b() {
        let mut v1 = [0u8; INPUT_FRAME_V1_BYTES];
        v1[0..4].copy_from_slice(&(button_bits::A | button_bits::LID).to_le_bytes());
        v1[4..8].copy_from_slice(&(button_bits::B | button_bits::START).to_le_bytes());
        v1[8..10].copy_from_slice(&(-1000i16).to_le_bytes());
        v1[10..12].copy_from_slice(&2000i16.to_le_bytes());
        v1[12..14].copy_from_slice(&(-3000i16).to_le_bytes());
        v1[14..16].copy_from_slice(&4000i16.to_le_bytes());
        v1[16..18].copy_from_slice(&111i16.to_le_bytes());
        v1[18..20].copy_from_slice(&(-222i16).to_le_bytes());
        v1[20..22].copy_from_slice(&333i16.to_le_bytes());
        v1[22..24].copy_from_slice(&(-444i16).to_le_bytes());
        v1[24..26].copy_from_slice(&160i16.to_le_bytes());
        v1[26..28].copy_from_slice(&112i16.to_le_bytes());
        v1[28] = 0x01;
        v1[29] = pointer_flags::ACTIVE | (1 << pointer_flags::DISPLAY_ID_SHIFT);
        v1[30] = 180;
        v1[31] = mic_flags::LIVE_MIC;
        v1[32 + 6] = 0x14;
        v1[48] = KeyboardLayout::Jis as u8;
        v1[49] = 0x07;
        v1[50..52].copy_from_slice(&0x1234u16.to_le_bytes());
        v1[52..64].fill(0xAA); // legacy reserved bytes must NOT leak into v2 reserved tail

        let upgraded = InputFrame::from_v1_bytes(&v1);
        assert_eq!(InputFrame::from_v1_slice(&v1), Some(upgraded));
        assert_eq!(InputFrame::from_v1_slice(&v1[..63]), None);
        assert_eq!(
            upgraded.pad_buttons,
            [
                button_bits::A | button_bits::LID,
                button_bits::B | button_bits::START,
                0,
                0
            ]
        );
        assert_eq!(upgraded.pad_axes[0], [-1000, 2000, -3000, 4000, 0, 0]);
        assert_eq!(upgraded.pad_axes[1], [111, -222, 333, -444, 0, 0]);
        assert_eq!(upgraded.pad_axes[2], [0; 6]);
        assert_eq!(upgraded.pad_axes[3], [0; 6]);
        assert_eq!(upgraded.pointer_x, 160);
        assert_eq!(upgraded.pointer_y, 112);
        assert_eq!(upgraded.pointer_buttons, 0x01);
        assert_eq!(
            upgraded.pointer_flags,
            pointer_flags::ACTIVE | (1 << pointer_flags::DISPLAY_ID_SHIFT)
        );
        assert_eq!(upgraded.mic_level, 180);
        assert_eq!(upgraded.mic_flags, mic_flags::LIVE_MIC);
        assert_eq!(upgraded.keyboard_matrix[6], 0x14);
        assert_eq!(upgraded.layout(), KeyboardLayout::Jis);
        assert_eq!(upgraded.reserved0, 0x07);
        assert_eq!(upgraded.system_flags, 0x1234);
        assert_eq!(upgraded.reserved, [0u8; 36]);
    }

    #[test]
    fn input_frame_extended_button_bits_are_distinct_and_ordered() {
        let bits = [
            button_bits::UP,
            button_bits::DOWN,
            button_bits::LEFT,
            button_bits::RIGHT,
            button_bits::A,
            button_bits::B,
            button_bits::X,
            button_bits::Y,
            button_bits::L,
            button_bits::R,
            button_bits::SELECT,
            button_bits::START,
            button_bits::HOME,
            button_bits::HOLD,
            button_bits::LID,
            button_bits::L2,
            button_bits::R2,
            button_bits::L3,
            button_bits::R3,
            button_bits::C_UP,
            button_bits::C_DOWN,
            button_bits::C_LEFT,
            button_bits::C_RIGHT,
            button_bits::Z,
            button_bits::MODE,
        ];
        for (i, &bit) in bits.iter().enumerate() {
            assert_eq!(bit, 1u32 << i, "button bit index {i} mismatch");
        }
    }
}
