// SPDX-License-Identifier: MIT
//! NDS timing constants, configuration, and authoritative [`SystemDescriptor`] (`NDS_DESCRIPTOR`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// ARM7TDMI master clock frequency (`33.513982 MHz`, `2^25` nominal bus clock).
pub const NDS_ARM7_CLOCK_HZ: u32 = 33_513_982;
/// ARM946E-S master clock frequency (`67.027964 MHz`, `2 × ARM7`).
pub const NDS_ARM9_CLOCK_HZ: u32 = 67_027_964;

/// Exact rational frame rate numerator (`33_513_982 / 560_190 ≈ 59.8261 Hz`).
pub const NDS_FPS_NUM: u32 = 33_513_982;
/// Exact rational frame rate denominator (`263 scanlines × 2130 ARM7 cycles/scanline`).
pub const NDS_FPS_DEN: u32 = 560_190;

/// Horizontal pixel width of each NDS LCD screen.
pub const NDS_SCREEN_WIDTH: u16 = 256;
/// Vertical pixel height of each NDS LCD screen.
pub const NDS_SCREEN_HEIGHT: u16 = 192;

/// Total scanlines per frame (`0..192` visible + `192..263` VBlank).
pub const NDS_SCANLINES_PER_FRAME: u16 = 263;
/// Visible scanlines per frame.
pub const NDS_VISIBLE_SCANLINES: u16 = 192;
/// Total PPU dot clocks per scanline (`256` active + `99` HBlank).
pub const NDS_DOTS_PER_SCANLINE: u16 = 355;
/// ARM7 cycles per scanline (`355 × 6`).
pub const NDS_ARM7_CYCLES_PER_SCANLINE: u32 = 2_130;
/// ARM9 cycles per scanline (`355 × 12`).
pub const NDS_ARM9_CYCLES_PER_SCANLINE: u32 = 4_260;

/// Native ARM7 hardware mixer output sample rate (`32,768 Hz` nominal; `33_513_982 / 1024`).
pub const NDS_AUDIO_SAMPLE_RATE_HZ: u32 = 32_768;
/// Exact ARM7 clock cycles per native mixer sample (`1024` ARM7 cycles).
pub const NDS_ARM7_CYCLES_PER_SAMPLE: u32 = 1_024;
/// Exact ARM7 hardware mixer output sample rate (`33_513_982.0 / 1024.0 = 32_728.498046875 Hz`).
pub const NDS_AUDIO_SAMPLE_RATE_HZ_EXACT: f64 =
    NDS_ARM7_CLOCK_HZ as f64 / NDS_ARM7_CYCLES_PER_SAMPLE as f64;

/// Minimum allowed hardware 3D internal resolution scale factor.
pub const NDS_MIN_3D_SCALE: u8 = 1;
/// Maximum allowed hardware 3D internal resolution scale factor.
pub const NDS_MAX_3D_SCALE: u8 = 4;

/// Media slot IDs matching [`NDS_DESCRIPTOR`].
pub mod media_slots {
    pub const GAME_CARD: u8 = 0;
    pub const SAVE_BACKUP: u8 = 1;
}

/// Optional BYO firmware/BIOS slot IDs matching [`NDS_DESCRIPTOR`].
pub mod firmware_ids {
    pub const BIOS7: &str = "nds-bios7";
    pub const BIOS9: &str = "nds-bios9";
    pub const FIRMWARE: &str = "nds-firmware";
}

/// Complete NDS machine configuration.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NdsConfig {
    /// Internal hardware 3D resolution scale factor (`1..=4`).
    pub internal_3d_scale: u8,
    /// Applies NDS LCD color/gamma transfer LUT when presenting 2D displays.
    pub lcd_color_correction: bool,
    /// User override swapping Top (Display 0) and Bottom (Display 1) presentation.
    pub swap_screens: bool,
}

impl Default for NdsConfig {
    fn default() -> Self {
        Self {
            internal_3d_scale: 1,
            lcd_color_correction: false,
            swap_screens: false,
        }
    }
}

impl NdsConfig {
    /// Sets `internal_3d_scale`, clamping to `1..=4`.
    #[inline]
    pub const fn with_internal_3d_scale(mut self, scale: u8) -> Self {
        self.internal_3d_scale = clamp_3d_scale(scale);
        self
    }

    /// Enables or disables NDS LCD gamma/color correction.
    #[inline]
    pub const fn with_lcd_color_correction(mut self, enabled: bool) -> Self {
        self.lcd_color_correction = enabled;
        self
    }

    /// Enables or disables user display swap.
    #[inline]
    pub const fn with_swap_screens(mut self, swapped: bool) -> Self {
        self.swap_screens = swapped;
        self
    }

    /// Returns the sanitized `1..=4` internal 3D resolution scale factor.
    #[inline]
    pub const fn clamped_3d_scale(&self) -> u8 {
        clamp_3d_scale(self.internal_3d_scale)
    }
}

/// Clamps an internal 3D scale factor to the supported `1..=4` range.
#[inline]
pub const fn clamp_3d_scale(scale: u8) -> u8 {
    if scale < NDS_MIN_3D_SCALE {
        NDS_MIN_3D_SCALE
    } else if scale > NDS_MAX_3D_SCALE {
        NDS_MAX_3D_SCALE
    } else {
        scale
    }
}

static NDS_GAMEPAD_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: button_bits::UP.trailing_zeros() as u8,
        id: "up",
        label: "D-Pad Up",
    },
    ButtonDescriptor {
        bit: button_bits::DOWN.trailing_zeros() as u8,
        id: "down",
        label: "D-Pad Down",
    },
    ButtonDescriptor {
        bit: button_bits::LEFT.trailing_zeros() as u8,
        id: "left",
        label: "D-Pad Left",
    },
    ButtonDescriptor {
        bit: button_bits::RIGHT.trailing_zeros() as u8,
        id: "right",
        label: "D-Pad Right",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "b",
        label: "B",
    },
    ButtonDescriptor {
        bit: button_bits::A.trailing_zeros() as u8,
        id: "a",
        label: "A",
    },
    ButtonDescriptor {
        bit: button_bits::Y.trailing_zeros() as u8,
        id: "y",
        label: "Y",
    },
    ButtonDescriptor {
        bit: button_bits::X.trailing_zeros() as u8,
        id: "x",
        label: "X",
    },
    ButtonDescriptor {
        bit: button_bits::L.trailing_zeros() as u8,
        id: "l",
        label: "L",
    },
    ButtonDescriptor {
        bit: button_bits::R.trailing_zeros() as u8,
        id: "r",
        label: "R",
    },
    ButtonDescriptor {
        bit: button_bits::SELECT.trailing_zeros() as u8,
        id: "select",
        label: "Select",
    },
    ButtonDescriptor {
        bit: button_bits::START.trailing_zeros() as u8,
        id: "start",
        label: "Start",
    },
    ButtonDescriptor {
        bit: button_bits::LID.trailing_zeros() as u8,
        id: "lid",
        label: "Lid Close",
    },
];

static NDS_DISPLAYS: &[DisplayDescriptor] = &[
    DisplayDescriptor {
        id: 0,
        label: "Top Screen",
        max_width: NDS_SCREEN_WIDTH,
        max_height: NDS_SCREEN_HEIGHT,
        par_num: 1,
        par_den: 1,
        aspect_num: 4,
        aspect_den: 3,
        touch_capable: false,
    },
    DisplayDescriptor {
        id: 1,
        label: "Bottom Screen",
        max_width: NDS_SCREEN_WIDTH,
        max_height: NDS_SCREEN_HEIGHT,
        par_num: 1,
        par_den: 1,
        aspect_num: 4,
        aspect_den: 3,
        touch_capable: true,
    },
];

static NDS_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Handheld Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: NDS_GAMEPAD_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Touch Screen",
        kind: InputDeviceKind::Pointer {
            display_id: 1,
            relative: false,
            buttons: 1,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Microphone",
        kind: InputDeviceKind::Microphone,
        required: false,
    },
];

static NDS_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::GAME_CARD,
        name: "Game Card",
        extensions: &[".nds", ".srl", ".ids"],
        writable: false,
        required: true,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::SAVE_BACKUP,
        name: "Save Backup",
        extensions: &[".sav", ".dsv"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static NDS_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::BIOS7,
        display_name: "ARM7 BIOS (Optional BYO)",
        required: false,
        hle_available: true,
        expected_size: Some(16_384),
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::BIOS9,
        display_name: "ARM9 BIOS (Optional BYO)",
        required: false,
        hle_available: true,
        expected_size: Some(4_096),
    },
    FirmwareSlotDescriptor {
        slot_id: 2,
        id: firmware_ids::FIRMWARE,
        display_name: "NDS Firmware (Optional BYO)",
        required: false,
        hle_available: true,
        expected_size: Some(262_144),
    },
];

/// Authoritative static capability descriptor for `sys-nds` (`SystemId::Nds`).
pub static NDS_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Nds,
    display_name: "NDS",
    native_fps_num: NDS_FPS_NUM,
    native_fps_den: NDS_FPS_DEN,
    displays: NDS_DISPLAYS,
    input_ports: NDS_INPUT_PORTS,
    media_slots: NDS_MEDIA_SLOTS,
    firmware_slots: NDS_FIRMWARE_SLOTS,
    supports_gpu_3d: true,
    supports_save_state: true,
    default_rewind_stride: 6,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nds_descriptor_matches_specification() {
        assert_eq!(NDS_DESCRIPTOR.id, SystemId::Nds);
        assert_eq!(NDS_DESCRIPTOR.display_name, "NDS");
        assert_eq!(NDS_DESCRIPTOR.native_fps_num, 33_513_982);
        assert_eq!(NDS_DESCRIPTOR.native_fps_den, 560_190);
        assert!((NDS_DESCRIPTOR.native_fps() - 59.8261).abs() < 0.001);
        assert!(NDS_DESCRIPTOR.supports_gpu_3d);
        assert!(NDS_DESCRIPTOR.supports_save_state);
        assert_eq!(NDS_DESCRIPTOR.default_rewind_stride, 6);

        assert_eq!(NDS_DESCRIPTOR.displays.len(), 2);
        let top = NDS_DESCRIPTOR.displays[0];
        assert_eq!(top.id, 0);
        assert_eq!(top.label, "Top Screen");
        assert_eq!((top.max_width, top.max_height), (256, 192));
        assert_eq!((top.par_num, top.par_den), (1, 1));
        assert_eq!((top.aspect_num, top.aspect_den), (4, 3));
        assert!(!top.touch_capable);

        let bottom = NDS_DESCRIPTOR.displays[1];
        assert_eq!(bottom.id, 1);
        assert_eq!(bottom.label, "Bottom Screen");
        assert_eq!((bottom.max_width, bottom.max_height), (256, 192));
        assert_eq!((bottom.par_num, bottom.par_den), (1, 1));
        assert_eq!((bottom.aspect_num, bottom.aspect_den), (4, 3));
        assert!(bottom.touch_capable);

        assert_eq!(NDS_DESCRIPTOR.input_ports.len(), 3);
        match NDS_DESCRIPTOR.input_ports[0].kind {
            InputDeviceKind::Gamepad { buttons, axes } => {
                assert_eq!(buttons.len(), 13);
                assert!(axes.is_empty());
                let ids: Vec<&str> = buttons.iter().map(|b| b.id).collect();
                assert_eq!(
                    ids,
                    vec![
                        "up", "down", "left", "right", "b", "a", "y", "x", "l", "r", "select",
                        "start", "lid"
                    ]
                );
                assert_eq!(buttons[12].bit, button_bits::LID.trailing_zeros() as u8);
            }
            other => panic!("expected Gamepad on port 0, got {other:?}"),
        }
        assert_eq!(NDS_DESCRIPTOR.input_ports[0].label, "Handheld Pad");
        assert_eq!(NDS_DESCRIPTOR.input_ports[1].label, "Touch Screen");
        assert!(matches!(
            NDS_DESCRIPTOR.input_ports[1].kind,
            InputDeviceKind::Pointer {
                display_id: 1,
                relative: false,
                buttons: 1
            }
        ));
        assert_eq!(NDS_DESCRIPTOR.input_ports[2].label, "Microphone");
        assert!(matches!(
            NDS_DESCRIPTOR.input_ports[2].kind,
            InputDeviceKind::Microphone
        ));

        assert_eq!(NDS_DESCRIPTOR.media_slots.len(), 2);
        assert_eq!(NDS_DESCRIPTOR.media_slots[0].name, "Game Card");
        assert_eq!(
            NDS_DESCRIPTOR.media_slots[0].extensions,
            &[".nds", ".srl", ".ids"]
        );
        assert!(!NDS_DESCRIPTOR.media_slots[0].writable);
        assert!(NDS_DESCRIPTOR.media_slots[0].required);

        assert_eq!(NDS_DESCRIPTOR.media_slots[1].name, "Save Backup");
        assert_eq!(NDS_DESCRIPTOR.media_slots[1].extensions, &[".sav", ".dsv"]);
        assert!(NDS_DESCRIPTOR.media_slots[1].writable);
        assert!(!NDS_DESCRIPTOR.media_slots[1].required);

        assert_eq!(NDS_DESCRIPTOR.firmware_slots.len(), 3);
        let expected_fw = [
            (
                0u8,
                "nds-bios7",
                "ARM7 BIOS (Optional BYO)",
                Some(16_384u32),
            ),
            (1u8, "nds-bios9", "ARM9 BIOS (Optional BYO)", Some(4_096u32)),
            (
                2u8,
                "nds-firmware",
                "NDS Firmware (Optional BYO)",
                Some(262_144u32),
            ),
        ];
        for (idx, (slot_id, id, name, expected_size)) in expected_fw.iter().enumerate() {
            let slot = NDS_DESCRIPTOR.firmware_slots[idx];
            assert_eq!(slot.slot_id, *slot_id);
            assert_eq!(slot.id, *id);
            assert_eq!(slot.display_name, *name);
            assert!(!slot.required);
            assert!(slot.hle_available);
            assert_eq!(slot.expected_size, *expected_size);
        }
    }

    #[test]
    fn nds_config_clamp_and_serde_round_trip() {
        assert_eq!(clamp_3d_scale(0), 1);
        assert_eq!(clamp_3d_scale(1), 1);
        assert_eq!(clamp_3d_scale(4), 4);
        assert_eq!(clamp_3d_scale(9), 4);

        let cfg = NdsConfig::default()
            .with_internal_3d_scale(3)
            .with_lcd_color_correction(true)
            .with_swap_screens(true);
        assert_eq!(cfg.clamped_3d_scale(), 3);
        assert!(cfg.lcd_color_correction);
        assert!(cfg.swap_screens);

        let encoded = postcard::to_allocvec(&cfg).unwrap();
        let decoded: NdsConfig = postcard::from_bytes(&encoded).unwrap();
        assert_eq!(decoded, cfg);
    }
}
