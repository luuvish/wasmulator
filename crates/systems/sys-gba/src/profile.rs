// SPDX-License-Identifier: MIT
//! GBA timing constants, video options, configuration, and authoritative
//! [`SystemDescriptor`] (`GBA_DESCRIPTOR`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// ARM7TDMI master clock frequency (`16.777216 MHz`, exact `2^24 Hz`).
pub const GBA_CPU_CLOCK_HZ: u32 = 16_777_216;

/// Exact rational frame rate numerator (`16_777_216 / 280_896 ≈ 59.7275 Hz`).
pub const GBA_FPS_NUM: u32 = 16_777_216;
/// Exact rational frame rate denominator (`228 scanlines × 1232 cycles/scanline`).
pub const GBA_FPS_DEN: u32 = 280_896;

/// Horizontal pixel width of the GBA LCD screen.
pub const GBA_SCREEN_WIDTH: u16 = 240;
/// Vertical pixel height of the GBA LCD screen.
pub const GBA_SCREEN_HEIGHT: u16 = 160;

/// Visible scanlines per frame (`0..160`).
pub const GBA_VISIBLE_SCANLINES: u16 = 160;
/// Total scanlines per frame (`0..160` visible + `160..228` VBlank).
pub const GBA_SCANLINES_PER_FRAME: u16 = 228;
/// Total PPU dot clocks per scanline (`240` active + `68` HBlank).
pub const GBA_DOTS_PER_SCANLINE: u16 = 308;
/// CPU cycles per PPU dot (`4`).
pub const GBA_CYCLES_PER_DOT: u32 = 4;
/// CPU cycles during horizontal active draw (`240 × 4 = 960`).
pub const GBA_HDRAW_CYCLES: u32 = 960;
/// CPU cycle within a scanline when `DISPSTAT.HBlank` flag & HBlank IRQ/DMA trigger (`1006`).
pub const GBA_HBLANK_START_CYCLE: u32 = 1_006;
/// Total CPU cycles per scanline (`308 × 4 = 1232`).
pub const GBA_CYCLES_PER_SCANLINE: u32 = 1_232;
/// Total CPU cycles per frame (`228 × 1232 = 280_896`).
pub const GBA_CYCLES_PER_FRAME: u32 = 280_896;

/// Native GBA audio mixer sample rate (`32,768 Hz` exact: `16_777_216 / 512`).
pub const GBA_AUDIO_SAMPLE_RATE_HZ: u32 = 32_768;
/// CPU cycles per native mixer sample (`512`).
pub const GBA_AUDIO_CYCLES_PER_SAMPLE: u32 = 512;

/// Media slot IDs matching [`GBA_DESCRIPTOR`].
pub mod media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const SAVE: u8 = 1;
}

/// Optional BYO firmware/BIOS slot IDs matching [`GBA_DESCRIPTOR`].
pub mod firmware_ids {
    pub const BIOS: &str = "gba-bios";
}

/// Runtime GBA video presentation options.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GbaVideoOptions {
    /// Applies clean-room reflective GBA LCD gamma/color-correction LUT when `true`.
    pub lcd_color_correction: bool,
}

impl GbaVideoOptions {
    /// Serializes options to deterministic compact JSON matching the Web ABI.
    pub fn to_json(self) -> String {
        format!("{{\"lcd_color_correction\":{}}}", self.lcd_color_correction)
    }
}

/// Complete GBA machine configuration.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GbaConfig {
    pub video: GbaVideoOptions,
}

impl GbaConfig {
    /// Enables or disables reflective GBA LCD color/gamma correction.
    #[inline]
    pub const fn with_lcd_color_correction(mut self, enabled: bool) -> Self {
        self.video.lcd_color_correction = enabled;
        self
    }

    /// Sets [`GbaVideoOptions`].
    #[inline]
    pub const fn with_video(mut self, video: GbaVideoOptions) -> Self {
        self.video = video;
        self
    }
}

static GBA_GAMEPAD_BUTTONS: &[ButtonDescriptor] = &[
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
        bit: button_bits::A.trailing_zeros() as u8,
        id: "a",
        label: "A",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "b",
        label: "B",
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
];

static GBA_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "LCD",
    max_width: GBA_SCREEN_WIDTH,
    max_height: GBA_SCREEN_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 3,
    aspect_den: 2,
    touch_capable: false,
}];

static GBA_INPUT_PORTS: &[InputPortDescriptor] = &[InputPortDescriptor {
    port_id: 0,
    label: "Handheld Pad",
    kind: InputDeviceKind::Gamepad {
        buttons: GBA_GAMEPAD_BUTTONS,
        axes: &[],
    },
    required: true,
}];

static GBA_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CARTRIDGE,
        name: "cartridge",
        extensions: &[".gba"],
        writable: false,
        required: true,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::SAVE,
        name: "save",
        extensions: &[".sav"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static GBA_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[FirmwareSlotDescriptor {
    slot_id: 0,
    id: firmware_ids::BIOS,
    display_name: "GBA BIOS (Optional BYO)",
    required: false,
    hle_available: true,
    expected_size: Some(16_384),
}];

/// Authoritative static capability descriptor for `sys-gba` (`SystemId::Gba`).
pub static GBA_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Gba,
    display_name: "GBA",
    native_fps_num: GBA_FPS_NUM,
    native_fps_den: GBA_FPS_DEN,
    displays: GBA_DISPLAYS,
    input_ports: GBA_INPUT_PORTS,
    media_slots: GBA_MEDIA_SLOTS,
    firmware_slots: GBA_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gba_descriptor_matches_specification() {
        assert_eq!(GBA_DESCRIPTOR.id, SystemId::Gba);
        assert_eq!(GBA_DESCRIPTOR.display_name, "GBA");
        assert_eq!(GBA_DESCRIPTOR.native_fps_num, 16_777_216);
        assert_eq!(GBA_DESCRIPTOR.native_fps_den, 280_896);
        assert!((GBA_DESCRIPTOR.native_fps() - 59.7275).abs() < 0.001);
        assert!(!GBA_DESCRIPTOR.supports_gpu_3d);
        assert!(GBA_DESCRIPTOR.supports_save_state);
        assert_eq!(GBA_DESCRIPTOR.default_rewind_stride, 1);

        assert_eq!(GBA_DESCRIPTOR.displays.len(), 1);
        let d = GBA_DESCRIPTOR.displays[0];
        assert_eq!(d.id, 0);
        assert_eq!((d.max_width, d.max_height), (240, 160));
        assert_eq!((d.par_num, d.par_den), (1, 1));
        assert_eq!((d.aspect_num, d.aspect_den), (3, 2));
        assert!(!d.touch_capable);

        assert_eq!(GBA_DESCRIPTOR.input_ports.len(), 1);
        match GBA_DESCRIPTOR.input_ports[0].kind {
            InputDeviceKind::Gamepad { buttons, axes } => {
                assert_eq!(buttons.len(), 10);
                assert!(axes.is_empty());
                let ids: Vec<&str> = buttons.iter().map(|b| b.id).collect();
                assert_eq!(
                    ids,
                    vec!["up", "down", "left", "right", "a", "b", "l", "r", "select", "start"]
                );
            }
            other => panic!("expected Gamepad, got {other:?}"),
        }

        assert_eq!(GBA_DESCRIPTOR.media_slots[0].slot_id, 0);
        assert_eq!(GBA_DESCRIPTOR.media_slots[0].name, "cartridge");
        assert_eq!(GBA_DESCRIPTOR.media_slots[0].extensions, &[".gba"]);
        assert!(!GBA_DESCRIPTOR.media_slots[0].writable);
        assert!(GBA_DESCRIPTOR.media_slots[0].required);

        assert_eq!(GBA_DESCRIPTOR.firmware_slots.len(), 1);
        let fw = GBA_DESCRIPTOR.firmware_slots[0];
        assert_eq!(fw.slot_id, 0);
        assert_eq!(fw.id, "gba-bios");
        assert!(!fw.required);
        assert!(fw.hle_available);
        assert_eq!(fw.expected_size, Some(16_384));
    }

    #[test]
    fn gba_config_and_video_options_round_trip() {
        let cfg = GbaConfig::default().with_lcd_color_correction(true);
        assert!(cfg.video.lcd_color_correction);
        assert_eq!(cfg.video.to_json(), "{\"lcd_color_correction\":true}");

        let raw = postcard::to_allocvec(&cfg).unwrap();
        let dec: GbaConfig = postcard::from_bytes(&raw).unwrap();
        assert_eq!(dec, cfg);
    }
}
