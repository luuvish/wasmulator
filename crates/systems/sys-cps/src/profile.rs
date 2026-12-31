// SPDX-License-Identifier: MIT
//! Capcom CPS-1 / CPS-2 hardware profiles, timing constants, rotation modes, button bit
//! definitions, media slot layout, and authoritative [`CPS_DESCRIPTOR`] matching
//! `docs/systems/cps.md`, `apps/web/src/abi/types.ts`, and `apps/web/src/abi/input-frame.ts`.

use alloc::format;
use alloc::string::String;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    ButtonDescriptor, DisplayDescriptor, InputDeviceKind, InputPortDescriptor, MediaSlotDescriptor,
    SystemDescriptor, SystemId,
};

/// Native landscape active display width (`384` px).
pub const CPS_DISPLAY_WIDTH: u16 = 384;
/// Native landscape active display height (`224` px).
pub const CPS_DISPLAY_HEIGHT: u16 = 224;
/// TATE rotated display width (`224` px).
pub const CPS_TATE_DISPLAY_WIDTH: u16 = 224;
/// TATE rotated display height (`384` px).
pub const CPS_TATE_DISPLAY_HEIGHT: u16 = 384;
/// Maximum display width supporting both `384×224` landscape and `224×384` TATE (`384` px).
pub const CPS_DISPLAY_MAX_WIDTH: u16 = 384;
/// Maximum display height supporting both `384×224` landscape and `224×384` TATE (`384` px).
pub const CPS_DISPLAY_MAX_HEIGHT: u16 = 384;

/// Exact rational arcade raster frame rate numerator (`59.6374 Hz`).
pub const CPS_FPS_NUM: u32 = 596_374;
/// Exact rational arcade raster frame rate denominator (`10_000`).
pub const CPS_FPS_DEN: u32 = 10_000;

/// Total scanlines per arcade frame (`224` active + `38` VBlank = `262`).
pub const CPS_LINES_PER_FRAME: u16 = 262;
/// Active visible scanlines per frame (`224`).
pub const CPS_ACTIVE_LINES: u16 = 224;
/// First hardware visible scanline (`16`, mapping `16..=239` to visible rows `0..=223`).
pub const CPS_FIRST_ACTIVE_LINE: u16 = 16;
/// Hardware VBlank start scanline (`240`, raising 68000 IPL2 VBlank IRQ).
pub const CPS_VBLANK_LINE: u16 = CPS_FIRST_ACTIVE_LINE + CPS_ACTIVE_LINES;

/// CPS-1 Motorola 68000 clock frequency (`10.000 MHz`).
pub const CPS1_M68K_CLOCK_HZ: u32 = 10_000_000;
/// CPS-1 Dash / QSound Motorola 68000 clock frequency (`12.000 MHz`).
pub const CPS1_QSOUND_M68K_CLOCK_HZ: u32 = 12_000_000;
/// CPS-2 Motorola 68000 clock frequency (`16.000 MHz`).
pub const CPS2_M68K_CLOCK_HZ: u32 = 16_000_000;

/// CPS-1 Z80A & YM2151 OPM clock frequency (`3.579545 MHz`).
pub const CPS1_Z80_CLOCK_HZ: u32 = 3_579_545;
/// CPS-1 QSound & CPS-2 Z80A clock frequency (`8.000 MHz`).
pub const CPS_QSOUND_Z80_CLOCK_HZ: u32 = 8_000_000;

/// CPS-1 OKI MSM6295 master clock frequency (`1.000 MHz`, Pin 7 High = `/132` -> `7575.76 Hz`).
pub const CPS1_OKI_CLOCK_HZ: u32 = 1_000_000;

/// 68000 cycles per scanline for CPS-1 (`10.0 MHz / (262 * 59.6374 Hz) = 640`).
pub const CPS1_M68K_CYCLES_PER_LINE: u32 = 640;
/// 68000 cycles per scanline for CPS-1 QSound (`12.0 MHz / (262 * 59.6374 Hz) = 768`).
pub const CPS1_QSOUND_M68K_CYCLES_PER_LINE: u32 = 768;
/// 68000 cycles per scanline for CPS-2 (`16.0 MHz / (262 * 59.6374 Hz) = 1024`).
pub const CPS2_M68K_CYCLES_PER_LINE: u32 = 1_024;

/// CPS-1 QSound / CPS-2 Z80 cycles per scanline (`8.0 MHz / (262 * 59.6374 Hz) = 512`).
pub const CPS_QSOUND_Z80_CYCLES_PER_LINE: u32 = 512;

/// Media slot IDs aligned 1:1 with `apps/web/src/abi/types.ts::CPS_MEDIA_SLOT`.
pub mod media_slots {
    /// Unencrypted CPS-1 / CPS-2 ROM set (`.cps`, `.cps1`, `.cps2`, `.zip`, `.bin`, `.rom`).
    pub const ROMSET: u8 = 0;
    /// Persistent 93C46 Serial EEPROM (`128` bytes) / Board NVRAM (`.eep`, `.nv`, `.nvram`, `.sav`, `.srm`).
    pub const EEPROM: u8 = 1;
}

/// Locked Phase 17 Capcom CPS-1 / CPS-2 button bit positions (`InputFrame.pad_buttons[0..4]`)
/// matching `apps/web/src/abi/input-frame.ts::CPS_BUTTON_BITS` bit-for-bit.
pub mod cps_button_bits {
    pub const UP: u32 = 1 << 0;
    pub const DOWN: u32 = 1 << 1;
    pub const LEFT: u32 = 1 << 2;
    pub const RIGHT: u32 = 1 << 3;
    pub const LP: u32 = 1 << 4;
    pub const MP: u32 = 1 << 5;
    pub const HP: u32 = 1 << 6;
    pub const LK: u32 = 1 << 7;
    pub const MK: u32 = 1 << 8;
    pub const HK: u32 = 1 << 9;
    pub const START: u32 = 1 << 10;
    pub const COIN: u32 = 1 << 11;
    pub const SERVICE: u32 = 1 << 12;
    pub const TEST: u32 = 1 << 13;
    /// Mask of the 4 directional bits (`UP | DOWN | LEFT | RIGHT`).
    pub const DPAD_MASK: u32 = UP | DOWN | LEFT | RIGHT;
}

/// User-selected CPS hardware board profile setting (`"auto"`, `"cps1"`, `"cps1-qsound"`, `"cps2"`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CpsBoardProfile {
    #[default]
    Auto = 0,
    Cps1 = 1,
    Cps1Qsound = 2,
    Cps2 = 3,
}

impl CpsBoardProfile {
    /// Parses a case-insensitive board profile slug.
    pub fn from_slug(slug: &str) -> Self {
        if slug.eq_ignore_ascii_case("cps1") || slug.eq_ignore_ascii_case("cps-1") {
            Self::Cps1
        } else if slug.eq_ignore_ascii_case("cps1-qsound")
            || slug.eq_ignore_ascii_case("cps1_qsound")
            || slug.eq_ignore_ascii_case("cps1qsound")
            || slug.eq_ignore_ascii_case("qsound")
        {
            Self::Cps1Qsound
        } else if slug.eq_ignore_ascii_case("cps2") || slug.eq_ignore_ascii_case("cps-2") {
            Self::Cps2
        } else {
            Self::Auto
        }
    }

    /// Returns the canonical lowercase slug matching `apps/web/src/abi/types.ts::CpsBoardProfile`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cps1 => "cps1",
            Self::Cps1Qsound => "cps1-qsound",
            Self::Cps2 => "cps2",
        }
    }
}

/// Resolved active CPS hardware board governing CPU clocks, audio chips, and PPU features.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CpsEffectiveBoard {
    /// Standard CPS-1: 68k @ 10 MHz, Z80 @ 3.579545 MHz, YM2151 + OKI MSM6295, 256 objects.
    #[default]
    Cps1 = 1,
    /// CPS-1 Dash / QSound: 68k @ 12 MHz, Z80 @ 8 MHz, Clean-Room HLE QSound, 256 objects.
    Cps1Qsound = 2,
    /// CPS-2: 68k @ 16 MHz, Z80 @ 8 MHz, Clean-Room HLE QSound, 1024 banked objects, dual raster IRQs.
    Cps2 = 3,
}

impl CpsEffectiveBoard {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cps1 => "cps1",
            Self::Cps1Qsound => "cps1-qsound",
            Self::Cps2 => "cps2",
        }
    }

    #[inline]
    pub const fn uses_qsound(self) -> bool {
        matches!(self, Self::Cps1Qsound | Self::Cps2)
    }

    #[inline]
    pub const fn is_cps2(self) -> bool {
        matches!(self, Self::Cps2)
    }

    #[inline]
    pub const fn m68k_clock_hz(self) -> u32 {
        match self {
            Self::Cps1 => CPS1_M68K_CLOCK_HZ,
            Self::Cps1Qsound => CPS1_QSOUND_M68K_CLOCK_HZ,
            Self::Cps2 => CPS2_M68K_CLOCK_HZ,
        }
    }

    #[inline]
    pub const fn z80_clock_hz(self) -> u32 {
        match self {
            Self::Cps1 => CPS1_Z80_CLOCK_HZ,
            Self::Cps1Qsound | Self::Cps2 => CPS_QSOUND_Z80_CLOCK_HZ,
        }
    }

    #[inline]
    pub const fn m68k_cycles_per_line(self) -> u32 {
        match self {
            Self::Cps1 => CPS1_M68K_CYCLES_PER_LINE,
            Self::Cps1Qsound => CPS1_QSOUND_M68K_CYCLES_PER_LINE,
            Self::Cps2 => CPS2_M68K_CYCLES_PER_LINE,
        }
    }

    #[inline]
    pub const fn max_sprites(self) -> usize {
        match self {
            Self::Cps1 | Self::Cps1Qsound => 256,
            Self::Cps2 => 1024,
        }
    }
}

/// Optional vertical TATE display rotation (`0°`, `90° CW`, `270° CCW`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CpsRotation {
    #[default]
    Normal = 0,
    TateCw = 1,
    TateCcw = 2,
}

impl CpsRotation {
    /// Parses a case-insensitive rotation slug (`"normal"`, `"tate-cw"`, `"tate-ccw"`).
    pub fn from_slug(slug: &str) -> Self {
        if slug.eq_ignore_ascii_case("tate-cw")
            || slug.eq_ignore_ascii_case("cw")
            || slug.eq_ignore_ascii_case("90")
        {
            Self::TateCw
        } else if slug.eq_ignore_ascii_case("tate-ccw")
            || slug.eq_ignore_ascii_case("ccw")
            || slug.eq_ignore_ascii_case("270")
        {
            Self::TateCcw
        } else {
            Self::Normal
        }
    }

    /// Returns the canonical slug matching `apps/web/src/abi/types.ts::CpsRotation`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::TateCw => "tate-cw",
            Self::TateCcw => "tate-ccw",
        }
    }

    #[inline]
    pub const fn is_vertical(self) -> bool {
        !matches!(self, Self::Normal)
    }

    #[inline]
    pub const fn output_dimensions(self) -> (u16, u16) {
        if self.is_vertical() {
            (CPS_TATE_DISPLAY_WIDTH, CPS_TATE_DISPLAY_HEIGHT)
        } else {
            (CPS_DISPLAY_WIDTH, CPS_DISPLAY_HEIGHT)
        }
    }
}

/// Arcade hardware region selection (`"us"`, `"jp"`, `"eu"`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CpsRegion {
    #[default]
    Us = 0,
    Jp = 1,
    Eu = 2,
}

impl CpsRegion {
    pub fn from_slug(slug: &str) -> Self {
        if slug.eq_ignore_ascii_case("jp") || slug.eq_ignore_ascii_case("japan") {
            Self::Jp
        } else if slug.eq_ignore_ascii_case("eu") || slug.eq_ignore_ascii_case("europe") {
            Self::Eu
        } else {
            Self::Us
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Us => "us",
            Self::Jp => "jp",
            Self::Eu => "eu",
        }
    }

    /// Compact hardware region code readable by guest software (`0 = JP`, `1 = US`, `2 = EU`).
    #[inline]
    pub const fn hardware_code(self) -> u8 {
        match self {
            Self::Jp => 0x00,
            Self::Us => 0x01,
            Self::Eu => 0x02,
        }
    }
}

/// Complete Capcom CPS-1 / CPS-2 runtime configuration aligned 1:1 with
/// `apps/web/src/abi/types.ts::CpsRuntimeConfig`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CpsConfig {
    pub board: CpsBoardProfile,
    pub rotation: CpsRotation,
    pub tate_rotate_controls: bool,
    /// Active cabinet player count (`2` or `4`).
    pub players: u8,
    pub region: CpsRegion,
    pub qsound_echo: bool,
    pub dip_a: u8,
    pub dip_b: u8,
    pub dip_c: u8,
}

impl Default for CpsConfig {
    #[inline]
    fn default() -> Self {
        Self {
            board: CpsBoardProfile::Auto,
            rotation: CpsRotation::Normal,
            tate_rotate_controls: true,
            players: 2,
            region: CpsRegion::Us,
            qsound_echo: true,
            dip_a: 0xFF,
            dip_b: 0xFF,
            dip_c: 0xFF,
        }
    }
}

impl CpsConfig {
    /// Normalizes player count strictly to `2` or `4`.
    #[inline]
    pub const fn normalize_players(players: u8) -> u8 {
        if players == 4 {
            4
        } else {
            2
        }
    }

    /// Serializes video/audio options JSON consumed by `apps/web/src/abi/wasm-loader.ts`.
    pub fn video_options_json(&self) -> String {
        format!(
            "{{\"rotation\":\"{}\",\"tate_rotate_controls\":{},\"qsound_echo\":{}}}",
            self.rotation.as_str(),
            self.tate_rotate_controls,
            self.qsound_echo
        )
    }
}

static CPS_P1_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: 0,
        id: "up",
        label: "Stick Up",
    },
    ButtonDescriptor {
        bit: 1,
        id: "down",
        label: "Stick Down",
    },
    ButtonDescriptor {
        bit: 2,
        id: "left",
        label: "Stick Left",
    },
    ButtonDescriptor {
        bit: 3,
        id: "right",
        label: "Stick Right",
    },
    ButtonDescriptor {
        bit: 4,
        id: "lp",
        label: "LP (Jab)",
    },
    ButtonDescriptor {
        bit: 5,
        id: "mp",
        label: "MP (Strong)",
    },
    ButtonDescriptor {
        bit: 6,
        id: "hp",
        label: "HP (Fierce)",
    },
    ButtonDescriptor {
        bit: 7,
        id: "lk",
        label: "LK (Short)",
    },
    ButtonDescriptor {
        bit: 8,
        id: "mk",
        label: "MK (Forward)",
    },
    ButtonDescriptor {
        bit: 9,
        id: "hk",
        label: "HK (Roundhouse)",
    },
    ButtonDescriptor {
        bit: 10,
        id: "start",
        label: "Start",
    },
    ButtonDescriptor {
        bit: 11,
        id: "coin",
        label: "Coin",
    },
    ButtonDescriptor {
        bit: 12,
        id: "service",
        label: "Service",
    },
    ButtonDescriptor {
        bit: 13,
        id: "test",
        label: "Test",
    },
];

static CPS_OTHER_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: 0,
        id: "up",
        label: "Stick Up",
    },
    ButtonDescriptor {
        bit: 1,
        id: "down",
        label: "Stick Down",
    },
    ButtonDescriptor {
        bit: 2,
        id: "left",
        label: "Stick Left",
    },
    ButtonDescriptor {
        bit: 3,
        id: "right",
        label: "Stick Right",
    },
    ButtonDescriptor {
        bit: 4,
        id: "lp",
        label: "LP (Jab)",
    },
    ButtonDescriptor {
        bit: 5,
        id: "mp",
        label: "MP (Strong)",
    },
    ButtonDescriptor {
        bit: 6,
        id: "hp",
        label: "HP (Fierce)",
    },
    ButtonDescriptor {
        bit: 7,
        id: "lk",
        label: "LK (Short)",
    },
    ButtonDescriptor {
        bit: 8,
        id: "mk",
        label: "MK (Forward)",
    },
    ButtonDescriptor {
        bit: 9,
        id: "hk",
        label: "HK (Roundhouse)",
    },
    ButtonDescriptor {
        bit: 10,
        id: "start",
        label: "Start",
    },
    ButtonDescriptor {
        bit: 11,
        id: "coin",
        label: "Coin",
    },
];

static CPS_DISPLAYS_LANDSCAPE: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "CPS PPU Display",
    max_width: CPS_DISPLAY_MAX_WIDTH,
    max_height: CPS_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static CPS_DISPLAYS_TATE: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "CPS PPU Display (TATE)",
    max_width: CPS_DISPLAY_MAX_WIDTH,
    max_height: CPS_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 3,
    aspect_den: 4,
    touch_capable: false,
}];

static CPS_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 Arcade Stick (6-Btn)",
        kind: InputDeviceKind::Gamepad {
            buttons: CPS_P1_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 Arcade Stick (6-Btn)",
        kind: InputDeviceKind::Gamepad {
            buttons: CPS_OTHER_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Player 3 Arcade Stick (4P)",
        kind: InputDeviceKind::Gamepad {
            buttons: CPS_OTHER_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "Player 4 Arcade Stick (4P)",
        kind: InputDeviceKind::Gamepad {
            buttons: CPS_OTHER_BUTTONS,
            axes: &[],
        },
        required: false,
    },
];

static CPS_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::ROMSET,
        name: "CPS-1 / CPS-2 ROM Set (.cps / .zip)",
        extensions: &["cps", "cps1", "cps2", "zip", "bin", "rom"],
        writable: false,
        required: true,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::EEPROM,
        name: "93C46 EEPROM / Board NVRAM",
        extensions: &["eep", "nv", "nvram", "sav", "srm"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

/// Authoritative landscape Capcom CPS-1 / CPS-2 [`SystemDescriptor`] (`SystemId::Cps = 19`, `59.6374 Hz`).
pub static CPS_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Cps,
    display_name: "Capcom CPS-1 / CPS-2",
    native_fps_num: CPS_FPS_NUM,
    native_fps_den: CPS_FPS_DEN,
    displays: CPS_DISPLAYS_LANDSCAPE,
    input_ports: CPS_INPUT_PORTS,
    media_slots: CPS_MEDIA_SLOTS,
    firmware_slots: &[],
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// Authoritative TATE (`90°`/`270°`) Capcom CPS-1 / CPS-2 [`SystemDescriptor`] (`3:4` DAR).
pub static CPS_TATE_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Cps,
    display_name: "Capcom CPS-1 / CPS-2",
    native_fps_num: CPS_FPS_NUM,
    native_fps_den: CPS_FPS_DEN,
    displays: CPS_DISPLAYS_TATE,
    input_ports: CPS_INPUT_PORTS,
    media_slots: CPS_MEDIA_SLOTS,
    firmware_slots: &[],
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};
