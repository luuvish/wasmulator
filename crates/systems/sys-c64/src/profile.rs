// SPDX-License-Identifier: MIT
//! Commodore 64 hardware regions (`Pal`, `Ntsc`), runtime configuration, media/firmware slot
//! contracts, input constants, and authoritative [`SystemDescriptor`] metadata aligned 1:1 with
//! `apps/web/src/abi/types.ts`, `apps/web/src/abi/mock-core.ts`, and `tests/suites/c64.toml`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, KeyboardLayout, MediaSlotDescriptor, SystemDescriptor, SystemId,
};
use wasmulator_sound_sid::{SidModel, SID_NTSC_CLOCK_HZ, SID_PAL_CLOCK_HZ};

/// Active C64 VIC-II viewport width (320 px).
pub const C64_ACTIVE_WIDTH: u16 = 320;
/// Active C64 VIC-II viewport height (200 px).
pub const C64_ACTIVE_HEIGHT: u16 = 200;

/// Full PAL 6569 display width including openable left/right borders (384 px).
pub const C64_PAL_BORDERS_WIDTH: u16 = 384;
/// Full PAL 6569 display height including openable top/bottom borders (272 px).
pub const C64_PAL_BORDERS_HEIGHT: u16 = 272;

/// Full NTSC 6567R8 display width including openable left/right borders (384 px).
pub const C64_NTSC_BORDERS_WIDTH: u16 = 384;
/// Full NTSC 6567R8 display height including openable top/bottom borders (242 px).
pub const C64_NTSC_BORDERS_HEIGHT: u16 = 242;

/// Maximum framebuffer dimensions allocated for C64 (`384 × 272`).
pub const C64_MAX_WIDTH: u16 = C64_PAL_BORDERS_WIDTH;
pub const C64_MAX_HEIGHT: u16 = C64_PAL_BORDERS_HEIGHT;

/// PAL 6569 timing constants (`985,248 Hz`, `63 * 312 = 19,656` cycles/frame ≈ `50.1245 Hz`).
pub const C64_PAL_CLOCK_HZ: u32 = SID_PAL_CLOCK_HZ;
pub const C64_PAL_CYCLES_PER_LINE: u16 = 63;
pub const C64_PAL_LINES_PER_FRAME: u16 = 312;
pub const C64_PAL_CYCLES_PER_FRAME: u32 =
    (C64_PAL_CYCLES_PER_LINE as u32) * (C64_PAL_LINES_PER_FRAME as u32);
pub const C64_PAL_FPS_NUM: u32 = C64_PAL_CLOCK_HZ;
pub const C64_PAL_FPS_DEN: u32 = C64_PAL_CYCLES_PER_FRAME;

/// NTSC 6567R8 timing constants (`1,022,727 Hz`, `65 * 263 = 17,095` cycles/frame ≈ `59.8261 Hz`).
pub const C64_NTSC_CLOCK_HZ: u32 = SID_NTSC_CLOCK_HZ;
pub const C64_NTSC_CYCLES_PER_LINE: u16 = 65;
pub const C64_NTSC_LINES_PER_FRAME: u16 = 263;
pub const C64_NTSC_CYCLES_PER_FRAME: u32 =
    (C64_NTSC_CYCLES_PER_LINE as u32) * (C64_NTSC_LINES_PER_FRAME as u32);
pub const C64_NTSC_FPS_NUM: u32 = C64_NTSC_CLOCK_HZ;
pub const C64_NTSC_FPS_DEN: u32 = C64_NTSC_CYCLES_PER_FRAME;

/// Dedicated matrix row/col for the C64 `RESTORE` NMI key (outside the 8×8 CIA1 matrix).
pub const C64_RESTORE_MATRIX_ROW: u8 = 8;
pub const C64_RESTORE_MATRIX_COL: u8 = 0;

/// Bit in `InputFrame.system_flags` mirrored while the `RESTORE` NMI key is held.
pub const C64_SYSTEM_FLAG_RESTORE_NMI: u16 = 1 << 0;

/// Locked Phase 20 Commodore 64 media slot identifiers matching `apps/web/src/abi/types.ts`.
pub mod media_slots {
    /// Slot `0`: Cartridge (`.crt`: Standard 8K/16K/Ultimax, Action Replay, Ocean, Magic Desk, EasyFlash).
    pub const CARTRIDGE: u8 = 0;
    /// Slot `1`: 1541 Disk Drive #8 (`.d64` / `.g64`, writable & persisted).
    pub const DISK8: u8 = 1;
    /// Slot `2`: Datasette Tape (`.t64` / `.tap`).
    pub const TAPE: u8 = 2;
    /// Slot `3`: Instant Program (`.prg`, direct RAM inject & auto-execution).
    pub const PRG: u8 = 3;
    /// Slot `4`: Writable EasyFlash cartridge / flash save overlay (`.crt` hwType 32 / `.ef` / `.sav`).
    pub const EASYFLASH: u8 = 4;
}

/// Locked Phase 20 optional BYO firmware slot identifiers (`apps/web/src/abi/types.ts`).
pub mod firmware_ids {
    pub const KERNAL: &str = "c64-kernal";
    pub const BASIC: &str = "c64-basic";
    pub const CHARGEN: &str = "c64-chargen";
    pub const DRIVE_1541: &str = "c64-1541";
}

/// Exact byte lengths of optional BYO C64 ROM images.
pub mod firmware_sizes {
    pub const KERNAL: usize = 8 * 1024;
    pub const BASIC: usize = 8 * 1024;
    pub const CHARGEN: usize = 4 * 1024;
    pub const DRIVE_1541: usize = 16 * 1024;
}

/// Commodore 64 video standard / clock region.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum C64Region {
    /// PAL-B/G (`6569` VIC-II, `985,248 Hz`, `63 × 312`, `50.1245 Hz`, `384 × 272` w/ borders).
    #[default]
    Pal,
    /// NTSC-M (`6567R8` VIC-II, `1,022,727 Hz`, `65 × 263`, `59.8261 Hz`, `384 × 242` w/ borders).
    Ntsc,
}

impl C64Region {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Pal => "pal",
            Self::Ntsc => "ntsc",
        }
    }

    pub fn from_slug(slug: &str) -> Self {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("ntsc") || s.eq_ignore_ascii_case("6567") {
            Self::Ntsc
        } else {
            Self::Pal
        }
    }

    #[inline]
    pub const fn clock_hz(self) -> u32 {
        match self {
            Self::Pal => C64_PAL_CLOCK_HZ,
            Self::Ntsc => C64_NTSC_CLOCK_HZ,
        }
    }

    #[inline]
    pub const fn cycles_per_line(self) -> u16 {
        match self {
            Self::Pal => C64_PAL_CYCLES_PER_LINE,
            Self::Ntsc => C64_NTSC_CYCLES_PER_LINE,
        }
    }

    #[inline]
    pub const fn lines_per_frame(self) -> u16 {
        match self {
            Self::Pal => C64_PAL_LINES_PER_FRAME,
            Self::Ntsc => C64_NTSC_LINES_PER_FRAME,
        }
    }

    #[inline]
    pub const fn cycles_per_frame(self) -> u32 {
        match self {
            Self::Pal => C64_PAL_CYCLES_PER_FRAME,
            Self::Ntsc => C64_NTSC_CYCLES_PER_FRAME,
        }
    }

    #[inline]
    pub const fn tod_hz(self) -> u32 {
        match self {
            Self::Pal => 50,
            Self::Ntsc => 60,
        }
    }

    #[inline]
    pub const fn display_dimensions(self, show_borders: bool) -> (u16, u16) {
        if !show_borders {
            return (C64_ACTIVE_WIDTH, C64_ACTIVE_HEIGHT);
        }
        match self {
            Self::Pal => (C64_PAL_BORDERS_WIDTH, C64_PAL_BORDERS_HEIGHT),
            Self::Ntsc => (C64_NTSC_BORDERS_WIDTH, C64_NTSC_BORDERS_HEIGHT),
        }
    }
}

/// Parses `"6581"` / `"8580"` into [`SidModel`].
pub fn sid_model_from_slug(slug: &str) -> SidModel {
    let s = slug.trim();
    if s.eq_ignore_ascii_case("8580")
        || s.eq_ignore_ascii_case("mos8580")
        || s.eq_ignore_ascii_case("8580r5")
    {
        SidModel::Mos8580
    } else {
        SidModel::Mos6581
    }
}

/// Canonical lowercase slug (`"6581"` or `"8580"`) for [`SidModel`].
#[inline]
pub const fn sid_model_slug(model: SidModel) -> &'static str {
    match model {
        SidModel::Mos6581 => "6581",
        SidModel::Mos8580 => "8580",
    }
}

/// Complete runtime configuration for [`crate::C64Machine`], matching all 7 locked Wave 1 keys.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct C64Config {
    pub region: C64Region,
    pub sid_model: SidModel,
    pub digi_boost: bool,
    pub show_borders: bool,
    pub joy_swap: bool,
    pub mouse_1351: bool,
    pub true_drive_1541: bool,
}

impl Default for C64Config {
    fn default() -> Self {
        Self {
            region: C64Region::Pal,
            sid_model: SidModel::Mos6581,
            digi_boost: false,
            show_borders: true,
            joy_swap: false,
            mouse_1351: false,
            true_drive_1541: false,
        }
    }
}

impl C64Config {
    /// Returns the static [`SystemDescriptor`] matching this config's region and SID model.
    #[inline]
    pub const fn descriptor(self) -> &'static SystemDescriptor {
        match (self.region, self.sid_model) {
            (C64Region::Pal, SidModel::Mos6581) => &C64_DESCRIPTOR_PAL_6581,
            (C64Region::Pal, SidModel::Mos8580) => &C64_DESCRIPTOR_PAL_8580,
            (C64Region::Ntsc, SidModel::Mos6581) => &C64_DESCRIPTOR_NTSC_6581,
            (C64Region::Ntsc, SidModel::Mos8580) => &C64_DESCRIPTOR_NTSC_8580,
        }
    }
}

const C64_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "VIC-II (6569 / 6567R8)",
    max_width: C64_MAX_WIDTH,
    max_height: C64_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

const C64_JOY_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: 0,
        id: "up",
        label: "Up",
    },
    ButtonDescriptor {
        bit: 1,
        id: "down",
        label: "Down",
    },
    ButtonDescriptor {
        bit: 2,
        id: "left",
        label: "Left",
    },
    ButtonDescriptor {
        bit: 3,
        id: "right",
        label: "Right",
    },
    ButtonDescriptor {
        bit: 4,
        id: "a",
        label: "Fire",
    },
    ButtonDescriptor {
        bit: 5,
        id: "b",
        label: "Fire 2 / Up",
    },
];

/// Valid C64 digital joystick bitmask (`UP|DOWN|LEFT|RIGHT|A|B = 0x3F`).
pub const C64_JOY_BITMASK: u32 = button_bits::UP
    | button_bits::DOWN
    | button_bits::LEFT
    | button_bits::RIGHT
    | button_bits::A
    | button_bits::B;

const C64_KBD_LAYOUTS: &[KeyboardLayout] = &[KeyboardLayout::Intl, KeyboardLayout::Jis];

const C64_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Joystick Port 2 (Primary)",
        kind: InputDeviceKind::Gamepad {
            buttons: C64_JOY_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Joystick Port 1 (Secondary)",
        kind: InputDeviceKind::Gamepad {
            buttons: C64_JOY_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "C64 Keyboard (8×8 + RESTORE)",
        kind: InputDeviceKind::KeyboardMatrix {
            rows: 8,
            cols: 8,
            layouts: C64_KBD_LAYOUTS,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "Commodore 1351 Proportional Mouse",
        kind: InputDeviceKind::Pointer {
            display_id: 0,
            relative: true,
            buttons: 2,
        },
        required: false,
    },
];

const C64_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CARTRIDGE,
        name: "Cartridge (.crt)",
        extensions: &[".crt"],
        writable: false,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::DISK8,
        name: "1541 Disk Drive #8 (.d64/.g64)",
        extensions: &[".d64", ".g64"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::TAPE,
        name: "Datasette Tape (.t64/.tap)",
        extensions: &[".t64", ".tap"],
        writable: false,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::PRG,
        name: "Instant Program (.prg)",
        extensions: &[".prg"],
        writable: false,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::EASYFLASH,
        name: "EasyFlash Cartridge (Writable OPFS)",
        extensions: &[".crt", ".ef", ".sav"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

const C64_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::KERNAL,
        display_name: "C64 Kernal ROM (Optional BYO · 8 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::KERNAL as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::BASIC,
        display_name: "C64 BASIC v2 ROM (Optional BYO · 8 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::BASIC as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 2,
        id: firmware_ids::CHARGEN,
        display_name: "C64 Character Generator ROM (Optional BYO · 4 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::CHARGEN as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 3,
        id: firmware_ids::DRIVE_1541,
        display_name: "Commodore 1541 Drive ROM (Optional BYO · 16 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::DRIVE_1541 as u32),
    },
];

/// Default PAL 6569 + MOS 6581 [`SystemDescriptor`].
pub static C64_DESCRIPTOR_PAL_6581: SystemDescriptor = SystemDescriptor {
    id: SystemId::C64,
    display_name: "Commodore 64 (PAL 6569 · SID 6581)",
    native_fps_num: C64_PAL_FPS_NUM,
    native_fps_den: C64_PAL_FPS_DEN,
    displays: C64_DISPLAYS,
    input_ports: C64_INPUT_PORTS,
    media_slots: C64_MEDIA_SLOTS,
    firmware_slots: C64_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// PAL 6569 + MOS 8580 [`SystemDescriptor`].
pub static C64_DESCRIPTOR_PAL_8580: SystemDescriptor = SystemDescriptor {
    id: SystemId::C64,
    display_name: "Commodore 64 (PAL 6569 · SID 8580)",
    native_fps_num: C64_PAL_FPS_NUM,
    native_fps_den: C64_PAL_FPS_DEN,
    displays: C64_DISPLAYS,
    input_ports: C64_INPUT_PORTS,
    media_slots: C64_MEDIA_SLOTS,
    firmware_slots: C64_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// NTSC 6567R8 + MOS 6581 [`SystemDescriptor`].
pub static C64_DESCRIPTOR_NTSC_6581: SystemDescriptor = SystemDescriptor {
    id: SystemId::C64,
    display_name: "Commodore 64 (NTSC 6567R8 · SID 6581)",
    native_fps_num: C64_NTSC_FPS_NUM,
    native_fps_den: C64_NTSC_FPS_DEN,
    displays: C64_DISPLAYS,
    input_ports: C64_INPUT_PORTS,
    media_slots: C64_MEDIA_SLOTS,
    firmware_slots: C64_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// NTSC 6567R8 + MOS 8580 [`SystemDescriptor`].
pub static C64_DESCRIPTOR_NTSC_8580: SystemDescriptor = SystemDescriptor {
    id: SystemId::C64,
    display_name: "Commodore 64 (NTSC 6567R8 · SID 8580)",
    native_fps_num: C64_NTSC_FPS_NUM,
    native_fps_den: C64_NTSC_FPS_DEN,
    displays: C64_DISPLAYS,
    input_ports: C64_INPUT_PORTS,
    media_slots: C64_MEDIA_SLOTS,
    firmware_slots: C64_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// Canonical default [`SystemDescriptor`] alias for Commodore 64 (`SystemId::C64 = 25`).
pub static C64_DESCRIPTOR: &SystemDescriptor = &C64_DESCRIPTOR_PAL_6581;
