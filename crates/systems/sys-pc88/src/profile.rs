// SPDX-License-Identifier: MIT
//! NEC PC-8801mkII SR / PC-8801MA hardware profiles, boot modes, CRT timing constants,
//! media/firmware slot definitions, and static [`SystemDescriptor`] metadata.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, KeyboardLayout, MediaSlotDescriptor, SystemDescriptor, SystemId,
};
use wasmulator_sound_opn::OpnVariant;

/// Standard NEC PC-8801mkII SR 4 MHz Main CPU & Sub CPU Z80 clock (`3.9936 MHz`).
pub const PC88_CLOCK_4MHZ_HZ: u32 = 3_993_600;
/// High-speed NEC PC-8801MA 8 MHz Main CPU & YM2608 OPNA clock (`7.9872 MHz`).
pub const PC88_CLOCK_8MHZ_HZ: u32 = 7_987_200;
/// Sub-CPU (FDD Unit) Z80 clock (`3.9936 MHz`).
pub const PC88_SUB_CLOCK_HZ: u32 = 3_993_600;

/// Canonical PC-8801 display dimensions (`640 x 400`, 4:3 DAR, 5:6 PAR).
pub const PC88_DISPLAY_WIDTH: u16 = 640;
pub const PC88_DISPLAY_HEIGHT: u16 = 400;

/// Native 24 kHz 400-line CRT frame rate (`55.42 Hz`).
pub const PC88_FPS_24KHZ_NUM: u32 = 5542;
pub const PC88_FPS_24KHZ_DEN: u32 = 100;

/// Native 15 kHz 200-line CRT frame rate (`60.05 Hz`).
pub const PC88_FPS_15KHZ_NUM: u32 = 6005;
pub const PC88_FPS_15KHZ_DEN: u32 = 100;

/// Total scanlines in 24 kHz 400-line mode (`400` active + `48` VBlank).
pub const PC88_24KHZ_TOTAL_LINES: u16 = 448;
/// Visible scanlines in 24 kHz 400-line mode.
pub const PC88_24KHZ_VISIBLE_LINES: u16 = 400;
/// Main CPU cycles per scanline at 4 MHz in 24 kHz mode (`448 * 161 = 72,128` -> `~55.37 Hz`).
pub const PC88_24KHZ_CYCLES_PER_LINE_4MHZ: u32 = 161;

/// Total scanlines in 15 kHz 200-line mode (`200` active + `66` VBlank).
pub const PC88_15KHZ_TOTAL_LINES: u16 = 266;
/// Visible scanlines in 15 kHz 200-line mode.
pub const PC88_15KHZ_VISIBLE_LINES: u16 = 200;
/// Main CPU cycles per scanline at 4 MHz in 15 kHz mode (`266 * 250 = 66,500` -> `60.054 Hz`).
pub const PC88_15KHZ_CYCLES_PER_LINE_4MHZ: u32 = 250;

/// Default Expanded RAM capacity in KiB (`512 KiB` = 16 banks x 32 KiB, PC-8801-02N / IE).
pub const PC88_DEFAULT_EXRAM_KIB: usize = 512;

/// Supported NEC PC-8801 hardware machine profiles.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Pc88Profile {
    /// PC-8801mkII SR: 4 MHz Z80A Main CPU, Yamaha YM2203 OPN (3 FM + 3 SSG).
    #[default]
    Mk2Sr,
    /// PC-8801MA: 8 MHz Z80H Main CPU, Yamaha YM2608 OPNA Sound Board II (6 FM + 3 SSG + Rhythm + 256 KiB ADPCM).
    Ma,
}

impl Pc88Profile {
    /// Canonical lowercase slug matching Web UI & CLI (`"mk2sr"`, `"ma"`).
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Mk2Sr => "mk2sr",
            Self::Ma => "ma",
        }
    }

    /// Human-readable neutral display name matching `apps/web/src/abi/mock-core.ts`.
    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Mk2Sr => "PC-8801mkII SR",
            Self::Ma => "PC-8801MA",
        }
    }

    /// Parses a case-insensitive profile slug.
    pub fn from_slug(slug: &str) -> Option<Self> {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("mk2sr")
            || s.eq_ignore_ascii_case("pc8801mk2sr")
            || s.eq_ignore_ascii_case("sr")
        {
            Some(Self::Mk2Sr)
        } else if s.eq_ignore_ascii_case("ma")
            || s.eq_ignore_ascii_case("pc8801ma")
            || s.eq_ignore_ascii_case("ma2")
        {
            Some(Self::Ma)
        } else {
            None
        }
    }

    /// Main Z80 CPU clock rate in Hz (`3.9936 MHz` for `Mk2Sr`, `7.9872 MHz` for `Ma`).
    #[inline]
    pub const fn main_clock_hz(self) -> u32 {
        match self {
            Self::Mk2Sr => PC88_CLOCK_4MHZ_HZ,
            Self::Ma => PC88_CLOCK_8MHZ_HZ,
        }
    }

    /// Sound chip variant (`Ym2203` OPN on `Mk2Sr`, `Ym2608` OPNA on `Ma`).
    #[inline]
    pub const fn opn_variant(self) -> OpnVariant {
        match self {
            Self::Mk2Sr => OpnVariant::Ym2203,
            Self::Ma => OpnVariant::Ym2608,
        }
    }

    /// Sound chip master clock in Hz (`3.9936 MHz` for YM2203, `7.9872 MHz` for YM2608).
    #[inline]
    pub const fn opn_clock_hz(self) -> u32 {
        match self {
            Self::Mk2Sr => PC88_CLOCK_4MHZ_HZ,
            Self::Ma => PC88_CLOCK_8MHZ_HZ,
        }
    }

    /// Returns `true` when this profile runs at 8 MHz high-speed CPU clock (`Ma`).
    #[inline]
    pub const fn is_8mhz(self) -> bool {
        matches!(self, Self::Ma)
    }

    /// Main CPU cycles per CRT scanline for the active boot/CRT mode.
    #[inline]
    pub const fn cycles_per_line(self, mode: Pc88BootMode) -> u32 {
        let base = if mode.is_15khz() {
            PC88_15KHZ_CYCLES_PER_LINE_4MHZ
        } else {
            PC88_24KHZ_CYCLES_PER_LINE_4MHZ
        };
        if self.is_8mhz() {
            base * 2
        } else {
            base
        }
    }

    /// Main CPU cycles per complete CRT frame for the active boot/CRT mode.
    #[inline]
    pub const fn cycles_per_frame(self, mode: Pc88BootMode) -> u32 {
        self.cycles_per_line(mode) * (mode.total_lines() as u32)
    }
}

/// Supported NEC PC-8801 hardware boot modes (`V2`, `V1H`, `V1S`, `N`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Pc88BootMode {
    /// N88-BASIC V2 mode (SR/MA native: analog 512-color palette, Hardware ALU, 24 kHz).
    #[default]
    V2,
    /// N88-BASIC V1 High-Speed mode (24 kHz, digital 8-color compatibility).
    V1H,
    /// N88-BASIC V1 Standard-Speed mode (24 kHz, wait-state compatibility).
    V1S,
    /// Legacy PC-8801 N-BASIC mode (15 kHz 200-line CRT timing, `60.05 Hz`).
    N,
}

impl Pc88BootMode {
    /// Canonical lowercase slug matching Web UI & CLI (`"v2"`, `"v1h"`, `"v1s"`, `"n"`).
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::V2 => "v2",
            Self::V1H => "v1h",
            Self::V1S => "v1s",
            Self::N => "n",
        }
    }

    /// Parses a case-insensitive boot mode slug.
    pub fn from_slug(slug: &str) -> Option<Self> {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("v2") {
            Some(Self::V2)
        } else if s.eq_ignore_ascii_case("v1h") {
            Some(Self::V1H)
        } else if s.eq_ignore_ascii_case("v1s") {
            Some(Self::V1S)
        } else if s.eq_ignore_ascii_case("n") || s.eq_ignore_ascii_case("nbasic") {
            Some(Self::N)
        } else {
            None
        }
    }

    /// Returns `true` when operating in 15 kHz (`60.05 Hz`) 200-line mode (`N`).
    #[inline]
    pub const fn is_15khz(self) -> bool {
        matches!(self, Self::N)
    }

    /// Total raster scanlines per CRT frame (`448` in 24 kHz, `266` in 15 kHz).
    #[inline]
    pub const fn total_lines(self) -> u16 {
        if self.is_15khz() {
            PC88_15KHZ_TOTAL_LINES
        } else {
            PC88_24KHZ_TOTAL_LINES
        }
    }

    /// Visible raster scanlines per CRT frame (`400` in 24 kHz, `200` in 15 kHz).
    #[inline]
    pub const fn visible_lines(self) -> u16 {
        if self.is_15khz() {
            PC88_15KHZ_VISIBLE_LINES
        } else {
            PC88_24KHZ_VISIBLE_LINES
        }
    }

    /// Rational native frame rate `(numerator, denominator)`.
    #[inline]
    pub const fn fps_rational(self) -> (u32, u32) {
        if self.is_15khz() {
            (PC88_FPS_15KHZ_NUM, PC88_FPS_15KHZ_DEN)
        } else {
            (PC88_FPS_24KHZ_NUM, PC88_FPS_24KHZ_DEN)
        }
    }
}

/// Complete runtime configuration for `Pc88Machine`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc88Config {
    pub profile: Pc88Profile,
    pub mode: Pc88BootMode,
    /// When `true`, 200-line graphics modes render darkened odd CRT scanlines inside 640x400.
    pub scanlines_200: bool,
    /// Expanded RAM size in KiB (`0..=512`, rounded down to 32 KiB banks; default `512`).
    pub exram_kib: usize,
}

impl Pc88Config {
    /// Constructs a canonical configuration for `profile` (V2 mode, 512 KiB ExRAM, scanlines off).
    pub const fn for_profile(profile: Pc88Profile) -> Self {
        Self {
            profile,
            mode: Pc88BootMode::V2,
            scanlines_200: false,
            exram_kib: PC88_DEFAULT_EXRAM_KIB,
        }
    }

    /// Builder helper selecting boot mode (`V2`, `V1H`, `V1S`, `N`).
    #[inline]
    pub const fn with_mode(mut self, mode: Pc88BootMode) -> Self {
        self.mode = mode;
        self
    }

    /// Builder helper toggling 200-line CRT scanlines.
    #[inline]
    pub const fn with_scanlines_200(mut self, scanlines_200: bool) -> Self {
        self.scanlines_200 = scanlines_200;
        self
    }

    /// Number of 32 KiB Expanded RAM banks (`0..=16`).
    #[inline]
    pub const fn exram_banks(self) -> usize {
        let banks = self.exram_kib / 32;
        if banks > 16 {
            16
        } else {
            banks
        }
    }

    /// Returns the matching static [`SystemDescriptor`] reflecting profile display name and CRT FPS.
    #[inline]
    pub const fn descriptor(self) -> &'static SystemDescriptor {
        match (self.profile, self.mode.is_15khz()) {
            (Pc88Profile::Mk2Sr, false) => &PC88_DESCRIPTOR_MK2SR_24KHZ,
            (Pc88Profile::Mk2Sr, true) => &PC88_DESCRIPTOR_MK2SR_15KHZ,
            (Pc88Profile::Ma, false) => &PC88_DESCRIPTOR_MA_24KHZ,
            (Pc88Profile::Ma, true) => &PC88_DESCRIPTOR_MA_15KHZ,
        }
    }
}

impl Default for Pc88Config {
    fn default() -> Self {
        Self::for_profile(Pc88Profile::Mk2Sr)
    }
}

/// Media slot IDs matching [`PC88_DESCRIPTOR`] and `apps/web/src/abi/types.ts`.
pub mod media_slots {
    pub const DRIVE_1: u8 = 0;
    pub const DRIVE_2: u8 = 1;
    pub const CASSETTE: u8 = 2;
}

/// Canonical firmware slot string IDs matching `docs/systems/pc88.md` and `apps/web`.
pub mod firmware_ids {
    pub const N88: &str = "pc88-n88";
    pub const N88_0: &str = "pc88-n88-0";
    pub const N88_1: &str = "pc88-n88-1";
    pub const N88_2: &str = "pc88-n88-2";
    pub const N88_3: &str = "pc88-n88-3";
    pub const N80: &str = "pc88-n80";
    pub const DISK: &str = "pc88-disk";
    pub const KANJI: &str = "pc88-kanji";
    pub const KANJI2: &str = "pc88-kanji2";
}

static PC88_JOYPAD_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: button_bits::UP.trailing_zeros() as u8,
        id: "up",
        label: "Up",
    },
    ButtonDescriptor {
        bit: button_bits::DOWN.trailing_zeros() as u8,
        id: "down",
        label: "Down",
    },
    ButtonDescriptor {
        bit: button_bits::LEFT.trailing_zeros() as u8,
        id: "left",
        label: "Left",
    },
    ButtonDescriptor {
        bit: button_bits::RIGHT.trailing_zeros() as u8,
        id: "right",
        label: "Right",
    },
    ButtonDescriptor {
        bit: button_bits::A.trailing_zeros() as u8,
        id: "a",
        label: "Trigger A",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "b",
        label: "Trigger B",
    },
];

static PC88_KEYBOARD_LAYOUTS: &[KeyboardLayout] = &[KeyboardLayout::Intl, KeyboardLayout::Jis];

static PC88_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "CRT Display",
    max_width: PC88_DISPLAY_WIDTH,
    max_height: PC88_DISPLAY_HEIGHT,
    par_num: 5,
    par_den: 6,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static PC88_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "OPN Joypad",
        kind: InputDeviceKind::Gamepad {
            buttons: PC88_JOYPAD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "PC-8801 Keyboard",
        kind: InputDeviceKind::KeyboardMatrix {
            rows: 12,
            cols: 8,
            layouts: PC88_KEYBOARD_LAYOUTS,
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "PC-8801 Bus Mouse",
        kind: InputDeviceKind::Pointer {
            display_id: 0,
            relative: true,
            buttons: 2,
        },
        required: false,
    },
];

static PC88_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::DRIVE_1,
        name: "Floppy Drive 1",
        extensions: &["d88", "d77", "dsk"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::DRIVE_2,
        name: "Floppy Drive 2",
        extensions: &["d88", "d77", "dsk"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::CASSETTE,
        name: "Cassette Tape",
        extensions: &["t88", "cmt"],
        writable: false,
        required: false,
        hot_swappable: true,
    },
];

static PC88_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::N88,
        display_name: "N88-BASIC Main ROM (32 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(32_768),
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::N88_0,
        display_name: "N88-BASIC Ext ROM 0 (8 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(8_192),
    },
    FirmwareSlotDescriptor {
        slot_id: 2,
        id: firmware_ids::N88_1,
        display_name: "N88-BASIC Ext ROM 1 (8 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(8_192),
    },
    FirmwareSlotDescriptor {
        slot_id: 3,
        id: firmware_ids::N88_2,
        display_name: "N88-BASIC Ext ROM 2 (8 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(8_192),
    },
    FirmwareSlotDescriptor {
        slot_id: 4,
        id: firmware_ids::N88_3,
        display_name: "N88-BASIC Ext ROM 3 (8 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(8_192),
    },
    FirmwareSlotDescriptor {
        slot_id: 5,
        id: firmware_ids::N80,
        display_name: "N-BASIC ROM (32 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(32_768),
    },
    FirmwareSlotDescriptor {
        slot_id: 6,
        id: firmware_ids::DISK,
        display_name: "Sub-CPU Disk BIOS ROM (2/8 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(2_048),
    },
    FirmwareSlotDescriptor {
        slot_id: 7,
        id: firmware_ids::KANJI,
        display_name: "Kanji ROM Lv1 (128 KiB) or Lv1+Lv2 (256 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(131_072),
    },
    FirmwareSlotDescriptor {
        slot_id: 8,
        id: firmware_ids::KANJI2,
        display_name: "Kanji ROM Lv2 (128 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(131_072),
    },
];

const fn make_pc88_descriptor(
    display_name: &'static str,
    fps_num: u32,
    fps_den: u32,
) -> SystemDescriptor {
    SystemDescriptor {
        id: SystemId::Pc88,
        display_name,
        native_fps_num: fps_num,
        native_fps_den: fps_den,
        displays: PC88_DISPLAYS,
        input_ports: PC88_INPUT_PORTS,
        media_slots: PC88_MEDIA_SLOTS,
        firmware_slots: PC88_FIRMWARE_SLOTS,
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride: 1,
    }
}

static PC88_DESCRIPTOR_MK2SR_24KHZ: SystemDescriptor =
    make_pc88_descriptor("PC-8801mkII SR", PC88_FPS_24KHZ_NUM, PC88_FPS_24KHZ_DEN);
static PC88_DESCRIPTOR_MK2SR_15KHZ: SystemDescriptor =
    make_pc88_descriptor("PC-8801mkII SR", PC88_FPS_15KHZ_NUM, PC88_FPS_15KHZ_DEN);
static PC88_DESCRIPTOR_MA_24KHZ: SystemDescriptor =
    make_pc88_descriptor("PC-8801MA", PC88_FPS_24KHZ_NUM, PC88_FPS_24KHZ_DEN);
static PC88_DESCRIPTOR_MA_15KHZ: SystemDescriptor =
    make_pc88_descriptor("PC-8801MA", PC88_FPS_15KHZ_NUM, PC88_FPS_15KHZ_DEN);

/// Default static capability descriptor for `sys-pc88` (`SystemId::Pc88`, `PC-8801mkII SR`, 24 kHz).
pub static PC88_DESCRIPTOR: SystemDescriptor =
    make_pc88_descriptor("PC-8801mkII SR", PC88_FPS_24KHZ_NUM, PC88_FPS_24KHZ_DEN);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pc88_descriptor_matches_web_contract() {
        assert_eq!(PC88_DESCRIPTOR.id, SystemId::Pc88);
        assert_eq!(PC88_DESCRIPTOR.id as u16, 10);
        assert_eq!(PC88_DESCRIPTOR.display_name, "PC-8801mkII SR");
        assert_eq!(PC88_DESCRIPTOR.native_fps_num, 5542);
        assert_eq!(PC88_DESCRIPTOR.native_fps_den, 100);
        assert!(!PC88_DESCRIPTOR.supports_gpu_3d);
        assert!(PC88_DESCRIPTOR.supports_save_state);
        assert_eq!(PC88_DESCRIPTOR.default_rewind_stride, 1);

        assert_eq!(PC88_DESCRIPTOR.displays.len(), 1);
        assert_eq!(PC88_DESCRIPTOR.displays[0].max_width, 640);
        assert_eq!(PC88_DESCRIPTOR.displays[0].max_height, 400);
        assert_eq!(PC88_DESCRIPTOR.displays[0].aspect_num, 4);
        assert_eq!(PC88_DESCRIPTOR.displays[0].aspect_den, 3);
        assert_eq!(PC88_DESCRIPTOR.displays[0].par_num, 5);
        assert_eq!(PC88_DESCRIPTOR.displays[0].par_den, 6);

        assert_eq!(PC88_DESCRIPTOR.input_ports.len(), 3);
        assert!(matches!(
            PC88_DESCRIPTOR.input_ports[1].kind,
            InputDeviceKind::KeyboardMatrix {
                rows: 12,
                cols: 8,
                layouts: &[KeyboardLayout::Intl, KeyboardLayout::Jis]
            }
        ));
        assert!(matches!(
            PC88_DESCRIPTOR.input_ports[2].kind,
            InputDeviceKind::Pointer {
                display_id: 0,
                relative: true,
                buttons: 2
            }
        ));

        assert_eq!(PC88_DESCRIPTOR.media_slots.len(), 3);
        assert_eq!(PC88_DESCRIPTOR.media_slots[0].slot_id, 0);
        assert_eq!(PC88_DESCRIPTOR.media_slots[1].slot_id, 1);
        assert_eq!(PC88_DESCRIPTOR.media_slots[2].slot_id, 2);

        assert_eq!(PC88_DESCRIPTOR.firmware_slots.len(), 9);
        for (i, slot) in PC88_DESCRIPTOR.firmware_slots.iter().enumerate() {
            assert_eq!(slot.slot_id as usize, i);
            assert!(!slot.required);
            assert!(slot.hle_available);
        }

        let ma_n = Pc88Config::for_profile(Pc88Profile::Ma).with_mode(Pc88BootMode::N);
        let desc = ma_n.descriptor();
        assert_eq!(desc.display_name, "PC-8801MA");
        assert_eq!(desc.native_fps_num, 6005);
        assert_eq!(desc.native_fps_den, 100);
    }

    #[test]
    fn profile_and_mode_slugs_round_trip() {
        for p in [Pc88Profile::Mk2Sr, Pc88Profile::Ma] {
            assert_eq!(Pc88Profile::from_slug(p.slug()), Some(p));
        }
        for m in [
            Pc88BootMode::V2,
            Pc88BootMode::V1H,
            Pc88BootMode::V1S,
            Pc88BootMode::N,
        ] {
            assert_eq!(Pc88BootMode::from_slug(m.slug()), Some(m));
        }
        assert_eq!(Pc88Profile::Mk2Sr.opn_variant(), OpnVariant::Ym2203);
        assert_eq!(Pc88Profile::Ma.opn_variant(), OpnVariant::Ym2608);
    }
}
