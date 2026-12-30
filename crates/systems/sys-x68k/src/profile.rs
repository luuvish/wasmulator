// SPDX-License-Identifier: MIT
//! Sharp X68000 / X68030 hardware profiles, timing constants, media/firmware slot definitions,
//! video layer toggles, and authoritative [`SystemDescriptor`] metadata aligned 1:1 with `apps/web`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, AxisDescriptor, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor,
    InputDeviceKind, InputPortDescriptor, KeyboardLayout, MediaSlotDescriptor, SystemDescriptor,
    SystemId,
};
use wasmulator_cpu_m68k::M68kModel;

/// X68000 Ace / Expert MC68000 CPU clock (`10.0 MHz`).
pub const X68K_ACE_CLOCK_HZ: u32 = 10_000_000;
/// X68000 XVI MC68000 CPU clock (`16.0 MHz`).
pub const X68K_XVI_CLOCK_HZ: u32 = 16_000_000;
/// X68030 MC68030 + MC68881/68882 CPU clock (`25.0 MHz`).
pub const X68K_030_CLOCK_HZ: u32 = 25_000_000;

/// Peripheral clock shared by YM2151 OPM and MC68901 MFP timers (`4.000 MHz`).
pub const X68K_PERIPH_CLOCK_HZ: u32 = 4_000_000;

/// Maximum dynamic CRTC framebuffer width (`1024` px).
pub const X68K_DISPLAY_MAX_WIDTH: u16 = 1024;
/// Maximum dynamic CRTC framebuffer height (`512` lines).
pub const X68K_DISPLAY_MAX_HEIGHT: u16 = 512;

/// Native 31.5 kHz 512-line CRTC refresh rate (`55.45 Hz`).
pub const X68K_FPS_31KHZ_NUM: u32 = 5545;
pub const X68K_FPS_31KHZ_DEN: u32 = 100;

/// Native 15.98 kHz 256-line CRTC refresh rate (`61.46 Hz`).
pub const X68K_FPS_15KHZ_NUM: u32 = 6146;
pub const X68K_FPS_15KHZ_DEN: u32 = 100;

/// Minimum configurable Main RAM size in MiB (`2 MiB`).
pub const X68K_RAM_MIN_MB: u8 = 2;
/// Maximum configurable Main RAM size in MiB (`12 MiB`).
pub const X68K_RAM_MAX_MB: u8 = 12;

/// MC68030 32-bit High Memory base address (`$0200_0000`, 32-bit space above 24-bit bus).
pub const X68030_HIGH_RAM_BASE: u32 = 0x0200_0000;
/// Default MC68030 32-bit High Memory window size (`4 MiB`).
pub const X68030_HIGH_RAM_BYTES: usize = 4 * 1024 * 1024;

/// Expected BYO IPL BIOS ROM size (`128 KiB`, `$FE0000..$FFFFFF`).
pub const X68K_IPL_ROM_BYTES: usize = 128 * 1024;
/// Expected BYO CGROM JIS Kanji Font size (`768 KiB`, `$F00000..$FBFFFF`).
pub const X68K_CGROM_BYTES: usize = 768 * 1024;
/// Expected BYO SCSI Boot ROM size (`8 KiB`, `$EA0020..$EA1FFF`).
pub const X68K_SCSI_ROM_BYTES: usize = 8 * 1024;
/// Battery-backed SRAM size (`16 KiB`, `$ED0000..$ED3FFF`).
pub const X68K_SRAM_BYTES: usize = 16 * 1024;

/// Media slot identifiers matching `apps/web/src/abi/types.ts` (`X68K_MEDIA_SLOT`).
pub mod media_slots {
    /// Floppy Disk Drive 0 (`5.25"` 2HD `.xdf` / `.dim`).
    pub const FDD0: u8 = 0;
    /// Floppy Disk Drive 1 (`5.25"` 2HD `.xdf` / `.dim`).
    pub const FDD1: u8 = 1;
    /// SASI / SCSI Hard Disk Drive 0 (`.hdf` / `.hds` behind `CowBlockStorage`).
    pub const HDD0: u8 = 2;
}

/// Optional BYO firmware slot keys matching `apps/web/src/abi/types.ts` (`X68K_FIRMWARE_KEYS`).
pub mod firmware_ids {
    /// Optional 128 KiB IPL ROM (`$FE0000..$FFFFFF`).
    pub const IPL: &str = "x68k-ipl";
    /// Optional 768 KiB JIS Kanji CGROM (`$F00000..$FBFFFF`).
    pub const CGROM: &str = "x68k-cgrom";
    /// Optional 8 KiB SCSI Boot ROM (`$EA0020..$EA1FFF`).
    pub const SCSI: &str = "x68k-scsi";
}

/// Supported Sharp X68000 / X68030 hardware machine profiles.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum X68kProfile {
    /// X68000 Ace / Expert (`10 MHz` MC68000, 2 MiB default RAM).
    X68000Ace,
    /// X68000 XVI (`16 MHz` MC68000, 4–12 MiB RAM).
    #[default]
    X68000Xvi,
    /// X68030 (`25 MHz` MC68030 + on-chip PMMU + MC68881/68882 FPU, 4–12 MiB + 32-bit High RAM).
    X68030,
}

impl X68kProfile {
    /// Canonical lowercase slug matching Web UI & CLI (`"x68000-ace"`, `"x68000-xvi"`, `"x68030"`).
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::X68000Ace => "x68000-ace",
            Self::X68000Xvi => "x68000-xvi",
            Self::X68030 => "x68030",
        }
    }

    /// Human-readable display name matching `apps/web/src/abi/mock-core.ts`.
    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::X68000Ace => "X68000 ACE",
            Self::X68000Xvi => "X68000 XVI",
            Self::X68030 => "X68030",
        }
    }

    /// Parses a case-insensitive hardware profile slug.
    pub fn from_slug(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("x68000-ace")
            || s.eq_ignore_ascii_case("ace")
            || s.eq_ignore_ascii_case("x68000")
        {
            Some(Self::X68000Ace)
        } else if s.eq_ignore_ascii_case("x68000-xvi") || s.eq_ignore_ascii_case("xvi") {
            Some(Self::X68000Xvi)
        } else if s.eq_ignore_ascii_case("x68030") || s.eq_ignore_ascii_case("030") {
            Some(Self::X68030)
        } else {
            None
        }
    }

    /// CPU architecture model (`Mc68000` vs `Mc68030`).
    #[inline]
    pub const fn cpu_model(self) -> M68kModel {
        match self {
            Self::X68000Ace | Self::X68000Xvi => M68kModel::Mc68000,
            Self::X68030 => M68kModel::Mc68030,
        }
    }

    /// CPU clock rate in Hz (`10 MHz`, `16 MHz`, or `25 MHz`).
    #[inline]
    pub const fn cpu_clock_hz(self) -> u32 {
        match self {
            Self::X68000Ace => X68K_ACE_CLOCK_HZ,
            Self::X68000Xvi => X68K_XVI_CLOCK_HZ,
            Self::X68030 => X68K_030_CLOCK_HZ,
        }
    }

    /// Default Main RAM size in MiB (`2 MiB` for Ace, `4 MiB` for XVI & X68030).
    #[inline]
    pub const fn default_ram_mb(self) -> u8 {
        match self {
            Self::X68000Ace => 2,
            Self::X68000Xvi | Self::X68030 => 4,
        }
    }

    /// Recommended adaptive Dirty-Page Rewind stride (`4..=6`) within the 64 MiB wasm32 budget.
    #[inline]
    pub const fn recommended_rewind_stride(self, ram_mb: u8) -> u8 {
        let clamped = clamp_ram_mb(ram_mb);
        if clamped >= 9 {
            6
        } else if matches!(self, Self::X68030) || clamped >= 5 {
            5
        } else {
            4
        }
    }

    /// Returns the static [`SystemDescriptor`] for this profile.
    #[inline]
    pub const fn descriptor(self) -> &'static SystemDescriptor {
        match self {
            Self::X68000Ace => &X68K_ACE_DESCRIPTOR,
            Self::X68000Xvi => &X68K_DESCRIPTOR,
            Self::X68030 => &X68K_030_DESCRIPTOR,
        }
    }
}

/// Clamps Main RAM size cleanly to `[2, 12]` MiB.
#[inline]
pub const fn clamp_ram_mb(ram_mb: u8) -> u8 {
    if ram_mb < X68K_RAM_MIN_MB {
        X68K_RAM_MIN_MB
    } else if ram_mb > X68K_RAM_MAX_MB {
        X68K_RAM_MAX_MB
    } else {
        ram_mb
    }
}

/// Live video layer visibility and sprite limit toggles matching `apps/web::X68kVideoOptions`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct X68kVideoOptions {
    pub text_enabled: bool,
    pub gvram_enabled: bool,
    pub sprites_enabled: bool,
    pub bg_enabled: bool,
    /// When `true`, raises Cynthia's per-scanline sprite limit from 32 to 128.
    pub extended_sprite_limit: bool,
}

impl Default for X68kVideoOptions {
    fn default() -> Self {
        Self {
            text_enabled: true,
            gvram_enabled: true,
            sprites_enabled: true,
            bg_enabled: true,
            extended_sprite_limit: false,
        }
    }
}

/// Supported joypad protocol mode on X68000 i8255 PPI ports.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum X68kJoypadMode {
    Atari2Btn,
    #[default]
    SixButton,
    CyberStick,
}

/// Complete runtime configuration for [`crate::X68kMachine`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct X68kConfig {
    pub profile: X68kProfile,
    pub ram_mb: u8,
    pub video_options: X68kVideoOptions,
    pub joypad_mode: X68kJoypadMode,
}

impl Default for X68kConfig {
    fn default() -> Self {
        Self::for_profile(X68kProfile::X68000Xvi)
    }
}

impl X68kConfig {
    /// Constructs a canonical configuration for `profile` with its default RAM size.
    pub const fn for_profile(profile: X68kProfile) -> Self {
        Self {
            profile,
            ram_mb: profile.default_ram_mb(),
            video_options: X68kVideoOptions {
                text_enabled: true,
                gvram_enabled: true,
                sprites_enabled: true,
                bg_enabled: true,
                extended_sprite_limit: false,
            },
            joypad_mode: X68kJoypadMode::SixButton,
        }
    }

    /// Configured Main RAM byte length (`2 MiB..=12 MiB`).
    #[inline]
    pub const fn main_ram_bytes(&self) -> usize {
        (clamp_ram_mb(self.ram_mb) as usize) * 1024 * 1024
    }
}

// =============================================================================
// Static SystemDescriptor Tables
// =============================================================================

static X68K_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "CRTC Display",
    max_width: X68K_DISPLAY_MAX_WIDTH,
    max_height: X68K_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static X68K_JOYPAD_BUTTONS: &[ButtonDescriptor] = &[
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
    ButtonDescriptor {
        bit: button_bits::X.trailing_zeros() as u8,
        id: "x",
        label: "Button X",
    },
    ButtonDescriptor {
        bit: button_bits::Y.trailing_zeros() as u8,
        id: "y",
        label: "Button Y",
    },
    ButtonDescriptor {
        bit: button_bits::L.trailing_zeros() as u8,
        id: "l",
        label: "Button Z / L",
    },
    ButtonDescriptor {
        bit: button_bits::R.trailing_zeros() as u8,
        id: "r",
        label: "Button C / R",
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
        bit: button_bits::MODE.trailing_zeros() as u8,
        id: "mode",
        label: "Mode",
    },
];

static X68K_P1_AXES: &[AxisDescriptor] = &[
    AxisDescriptor {
        index: 0,
        id: "stick_x",
        label: "CyberStick X",
        default_deadzone_pct: 12,
    },
    AxisDescriptor {
        index: 1,
        id: "stick_y",
        label: "CyberStick Y",
        default_deadzone_pct: 12,
    },
    AxisDescriptor {
        index: 2,
        id: "throttle_x",
        label: "Throttle X",
        default_deadzone_pct: 12,
    },
    AxisDescriptor {
        index: 3,
        id: "throttle_y",
        label: "Throttle Y",
        default_deadzone_pct: 12,
    },
];

static X68K_P2_AXES: &[AxisDescriptor] = &[
    AxisDescriptor {
        index: 0,
        id: "stick_x",
        label: "Stick X",
        default_deadzone_pct: 12,
    },
    AxisDescriptor {
        index: 1,
        id: "stick_y",
        label: "Stick Y",
        default_deadzone_pct: 12,
    },
];

static X68K_KEYBOARD_LAYOUTS: &[KeyboardLayout] = &[KeyboardLayout::Intl, KeyboardLayout::Jis];

static X68K_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 Joypad",
        kind: InputDeviceKind::Gamepad {
            buttons: X68K_JOYPAD_BUTTONS,
            axes: X68K_P1_AXES,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 Joypad",
        kind: InputDeviceKind::Gamepad {
            buttons: X68K_JOYPAD_BUTTONS,
            axes: X68K_P2_AXES,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "X68000 Keyboard",
        kind: InputDeviceKind::KeyboardMatrix {
            rows: 15,
            cols: 8,
            layouts: X68K_KEYBOARD_LAYOUTS,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "X68000 Bus Mouse",
        kind: InputDeviceKind::Pointer {
            display_id: 0,
            relative: true,
            buttons: 2,
        },
        required: false,
    },
];

static X68K_FDD_EXTENSIONS: &[&str] = &["xdf", "dim"];
static X68K_HDD_EXTENSIONS: &[&str] = &["hdf", "hds"];

static X68K_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::FDD0,
        name: "Floppy Drive 0 (FDD0)",
        extensions: X68K_FDD_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::FDD1,
        name: "Floppy Drive 1 (FDD1)",
        extensions: X68K_FDD_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::HDD0,
        name: "SASI/SCSI HDD (CoW Overlay)",
        extensions: X68K_HDD_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static X68K_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::IPL,
        display_name: "IPL BIOS ROM (Optional BYO · 128 KiB)",
        expected_size: Some(X68K_IPL_ROM_BYTES as u32),
        required: false,
        hle_available: true,
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::CGROM,
        display_name: "CGROM JIS Kanji Font (Optional BYO · 768 KiB)",
        expected_size: Some(X68K_CGROM_BYTES as u32),
        required: false,
        hle_available: true,
    },
    FirmwareSlotDescriptor {
        slot_id: 2,
        id: firmware_ids::SCSI,
        display_name: "SCSI Boot ROM (Optional BYO · 8 KiB)",
        expected_size: Some(X68K_SCSI_ROM_BYTES as u32),
        required: false,
        hle_available: true,
    },
];

/// Canonical Sharp X68000 XVI [`SystemDescriptor`] (`SystemId::X68k = 13`).
pub static X68K_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::X68k,
    display_name: "X68000 XVI",
    native_fps_num: X68K_FPS_31KHZ_NUM,
    native_fps_den: X68K_FPS_31KHZ_DEN,
    displays: X68K_DISPLAYS,
    input_ports: X68K_INPUT_PORTS,
    media_slots: X68K_MEDIA_SLOTS,
    firmware_slots: X68K_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 4,
};

/// Sharp X68000 ACE [`SystemDescriptor`].
pub static X68K_ACE_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    display_name: "X68000 ACE",
    default_rewind_stride: 4,
    ..X68K_DESCRIPTOR
};

/// Sharp X68030 [`SystemDescriptor`].
pub static X68K_030_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    display_name: "X68030",
    default_rewind_stride: 5,
    ..X68K_DESCRIPTOR
};
