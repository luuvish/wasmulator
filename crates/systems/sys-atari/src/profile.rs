// SPDX-License-Identifier: MIT
//! Atari 2600 (VCS) & Atari 7800 (ProSystem) hardware profiles, regions, controller modes,
//! POKEY modes, media/firmware slots, `InputFrame` contracts, and static [`SystemDescriptor`]s.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, AxisDescriptor, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor,
    InputDeviceKind, InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// Maximum framebuffer width allocated for Atari (`320` px for 7800 `320A..320D` modes).
pub const ATARI_MAX_WIDTH: u16 = 320;
/// Maximum framebuffer height allocated for Atari (`256` px for 2600 PAL dynamic overscan).
pub const ATARI_MAX_HEIGHT: u16 = 256;

/// Atari 2600 visible horizontal pixel count (`160` color clocks out of `228`).
pub const A2600_WIDTH: u16 = 160;
/// Atari 2600 NTSC active height (`192` standard visible lines).
pub const A2600_NTSC_ACTIVE_HEIGHT: u16 = 192;
/// Atari 2600 NTSC dynamic overscan viewport height (`228` lines).
pub const A2600_NTSC_HEIGHT: u16 = 228;
/// Atari 2600 PAL dynamic overscan viewport height (`256` lines).
pub const A2600_PAL_HEIGHT: u16 = 256;

/// Atari 7800 `160A`/`160B` mode display width (`160` px).
pub const A7800_WIDTH_160: u16 = 160;
/// Atari 7800 `320A`/`320B`/`320C`/`320D` mode display width (`320` px).
pub const A7800_WIDTH_320: u16 = 320;
/// Atari 7800 display height (`240` lines).
pub const A7800_HEIGHT: u16 = 240;

/// NTSC TIA color clock (`3.579545 MHz`).
pub const ATARI_NTSC_TIA_CLOCK_HZ: u32 = 3_579_545;
/// PAL TIA color clock (`3.546894 MHz`).
pub const ATARI_PAL_TIA_CLOCK_HZ: u32 = 3_546_894;

/// Atari 2600 NTSC MOS 6507 CPU clock (`1.193182 MHz`).
pub const A2600_NTSC_CPU_CLOCK_HZ: u32 = 1_193_182;
/// Atari 2600 PAL MOS 6507 CPU clock (`1.182298 MHz`).
pub const A2600_PAL_CPU_CLOCK_HZ: u32 = 1_182_298;

/// Atari 7800 NTSC 6502C SALLY CPU clock (`1.789773 MHz`, `7.15909 MHz / 4`).
pub const A7800_NTSC_CPU_CLOCK_HZ: u32 = 1_789_773;
/// Atari 7800 PAL 6502C SALLY CPU clock (`1.773447 MHz`, `7.093788 MHz / 4`).
pub const A7800_PAL_CPU_CLOCK_HZ: u32 = 1_773_447;

/// Atari 7800 NTSC MARIA master clock (`7.159090 MHz`).
pub const A7800_NTSC_MARIA_CLOCK_HZ: u32 = 7_159_090;
/// Atari 7800 PAL MARIA master clock (`7.093788 MHz`).
pub const A7800_PAL_MARIA_CLOCK_HZ: u32 = 7_093_788;

/// TIA horizontal color clocks per scanline (`68` HBlank + `160` visible = `228`).
pub const TIA_CLOCKS_PER_LINE: u16 = 228;
/// TIA HBlank width in color clocks (`68`).
pub const TIA_HBLANK_CLOCKS: u16 = 68;
/// 6507 CPU cycles per scanline (`228 / 3 = 76`).
pub const A2600_CYCLES_PER_LINE: u16 = 76;

/// MARIA master clocks per scanline (`454`, i.e., `113.5` SALLY CPU cycles).
pub const MARIA_CLOCKS_PER_LINE: u16 = 454;

/// Nominal NTSC scanlines per frame (`262`).
pub const ATARI_NTSC_LINES: u16 = 262;
/// Nominal PAL scanlines per frame (`312`).
pub const ATARI_PAL_LINES: u16 = 312;

/// NTSC native refresh rate (`60000 / 1001 ≈ 59.94 Hz`).
pub const ATARI_NTSC_FPS_NUM: u32 = 60_000;
pub const ATARI_NTSC_FPS_DEN: u32 = 1_001;

/// PAL native refresh rate (`50 / 1 = 50.00 Hz`).
pub const ATARI_PAL_FPS_NUM: u32 = 50;
pub const ATARI_PAL_FPS_DEN: u32 = 1;

/// Atari 7800 High Score Cart battery NVRAM size (`4 KiB`).
pub const ATARI_HSC_NVRAM_BYTES: usize = 4 * 1024;
/// SaveKey / AtariVox 24LC256 I²C EEPROM size (`32 KiB`).
pub const ATARI_SAVEKEY_EEPROM_BYTES: usize = 32 * 1024;

/// `InputFrame.system_flags` console hardware switch bit definitions (`0x003F`).
pub mod system_flags {
    /// Console Game Reset switch (active while set; `SWCHB` bit 0 low).
    pub const RESET: u16 = 1 << 0;
    /// Console Game Select switch (active while set; `SWCHB` bit 1 low).
    pub const SELECT: u16 = 1 << 1;
    /// 2600 TV Type Color/B&W switch (`0` = Color, `1` = Black & White; `SWCHB` bit 3 low).
    pub const BW_MODE: u16 = 1 << 2;
    /// Left Difficulty switch (`0` = B/Novice, `1` = A/Expert; `SWCHB` bit 6 high).
    pub const LEFT_DIFF_A: u16 = 1 << 3;
    /// Right Difficulty switch (`0` = B/Novice, `1` = A/Expert; `SWCHB` bit 7 high).
    pub const RIGHT_DIFF_A: u16 = 1 << 4;
    /// Atari 7800 Console Pause button (active while set; `SWCHB` bit 3 low on 7800).
    pub const PAUSE_7800: u16 = 1 << 5;
    /// Mask of all 6 defined console switch flags (`0x003F`).
    pub const ALL: u16 = RESET | SELECT | BW_MODE | LEFT_DIFF_A | RIGHT_DIFF_A | PAUSE_7800;
}

/// Valid Player 1 digital button mask (`0x0C3F`: UP..RIGHT, A, B, SELECT, START).
pub const ATARI_JOY_BITMASK_P1: u32 = button_bits::UP
    | button_bits::DOWN
    | button_bits::LEFT
    | button_bits::RIGHT
    | button_bits::A
    | button_bits::B
    | button_bits::SELECT
    | button_bits::START;

/// Valid Player 2 digital button mask (`0x003F`: UP..RIGHT, A, B).
pub const ATARI_JOY_BITMASK_P2: u32 = button_bits::UP
    | button_bits::DOWN
    | button_bits::LEFT
    | button_bits::RIGHT
    | button_bits::A
    | button_bits::B;

/// Locked Phase 21 Atari media slot identifiers.
pub mod media_slots {
    /// Slot `0`: Cartridge ROM (`.a26`, `.a78`, `.bin`).
    pub const CARTRIDGE: u8 = 0;
    /// Slot `1`: Atari 7800 High Score Cart 4 KiB NVRAM (`.hsc`, `.nv`, `.nvram`, `.sav`).
    pub const HSC_NVRAM: u8 = 1;
    /// Slot `2`: SaveKey / AtariVox 32 KiB I²C EEPROM (`.eep`, `.sav`).
    pub const SAVEKEY_EEPROM: u8 = 2;
}

/// Optional local BYO firmware slot identifiers.
pub mod firmware_ids {
    /// Optional Atari 7800 System BIOS (`4 KiB` NTSC or `16 KiB` PAL; zero BIOS required).
    pub const A7800_BIOS: &str = "a7800-bios";
}

/// Valid byte sizes for optional BYO Atari 7800 BIOS ROM images.
pub mod firmware_sizes {
    pub const A7800_NTSC_BIOS: usize = 4 * 1024;
    pub const A7800_PAL_BIOS: usize = 16 * 1024;
}

/// Atari console hardware model profile.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AtariModel {
    /// Auto-detect from cartridge (`.a78` header -> `Atari7800`, otherwise `Atari2600`).
    #[default]
    Auto = 0,
    /// Atari 2600 (VCS): MOS 6507 + TIA + MOS 6532 RIOT.
    Atari2600 = 1,
    /// Atari 7800 (ProSystem): 6502C SALLY + MARIA + TIA + RIOT + optional POKEY/HSC.
    Atari7800 = 2,
}

impl AtariModel {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Atari2600 => "atari2600",
            Self::Atari7800 => "atari7800",
        }
    }

    pub fn from_slug(slug: &str) -> Self {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("atari7800")
            || s.eq_ignore_ascii_case("atari-7800")
            || s.eq_ignore_ascii_case("7800")
            || s.eq_ignore_ascii_case("prosystem")
        {
            Self::Atari7800
        } else if s.eq_ignore_ascii_case("atari2600")
            || s.eq_ignore_ascii_case("atari-2600")
            || s.eq_ignore_ascii_case("2600")
            || s.eq_ignore_ascii_case("vcs")
        {
            Self::Atari2600
        } else {
            Self::Auto
        }
    }

    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Atari2600,
            2 => Self::Atari7800,
            _ => Self::Auto,
        }
    }
}

/// Active resolved console hardware (never `Auto`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActiveAtariHardware {
    #[default]
    Atari2600 = 1,
    Atari7800 = 2,
}

impl ActiveAtariHardware {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Atari2600 => "atari2600",
            Self::Atari7800 => "atari7800",
        }
    }

    #[inline]
    pub const fn is_7800(self) -> bool {
        matches!(self, Self::Atari7800)
    }
}

/// TV region standard (`Ntsc` 59.94 Hz / 262 lines or `Pal` 50.00 Hz / 312 lines).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AtariRegion {
    #[default]
    Ntsc = 0,
    Pal = 1,
}

impl AtariRegion {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Ntsc => "ntsc",
            Self::Pal => "pal",
        }
    }

    pub fn from_slug(slug: &str) -> Self {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("pal") || s.eq_ignore_ascii_case("50hz") {
            Self::Pal
        } else {
            Self::Ntsc
        }
    }

    #[inline]
    pub const fn lines_per_frame(self) -> u16 {
        match self {
            Self::Ntsc => ATARI_NTSC_LINES,
            Self::Pal => ATARI_PAL_LINES,
        }
    }

    #[inline]
    pub const fn cpu_clock_2600_hz(self) -> u32 {
        match self {
            Self::Ntsc => A2600_NTSC_CPU_CLOCK_HZ,
            Self::Pal => A2600_PAL_CPU_CLOCK_HZ,
        }
    }

    #[inline]
    pub const fn cpu_clock_7800_hz(self) -> u32 {
        match self {
            Self::Ntsc => A7800_NTSC_CPU_CLOCK_HZ,
            Self::Pal => A7800_PAL_CPU_CLOCK_HZ,
        }
    }

    #[inline]
    pub const fn maria_clock_hz(self) -> u32 {
        match self {
            Self::Ntsc => A7800_NTSC_MARIA_CLOCK_HZ,
            Self::Pal => A7800_PAL_MARIA_CLOCK_HZ,
        }
    }

    #[inline]
    pub const fn tia_clock_hz(self) -> u32 {
        match self {
            Self::Ntsc => ATARI_NTSC_TIA_CLOCK_HZ,
            Self::Pal => ATARI_PAL_TIA_CLOCK_HZ,
        }
    }

    #[inline]
    pub const fn a2600_default_height(self) -> u16 {
        match self {
            Self::Ntsc => A2600_NTSC_HEIGHT,
            Self::Pal => A2600_PAL_HEIGHT,
        }
    }
}

/// Controller peripheral attached to Joystick Ports 1 & 2.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AtariController {
    /// Standard 1-button Atari 2600 CX40 Joystick (2P).
    #[default]
    Joystick = 0,
    /// Analog RC-capacitor Paddle pair (2P / 4 paddles on `INPT0..3`).
    Paddle = 1,
    /// Atari 7800 2-button ProLine Joystick (independent Left/Right fire buttons, 2P).
    ProLine = 2,
}

impl AtariController {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Joystick => "joystick",
            Self::Paddle => "paddle",
            Self::ProLine => "proline",
        }
    }

    pub fn from_slug(slug: &str) -> Self {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("paddle") || s.eq_ignore_ascii_case("paddles") {
            Self::Paddle
        } else if s.eq_ignore_ascii_case("proline")
            || s.eq_ignore_ascii_case("pro-line")
            || s.eq_ignore_ascii_case("7800")
            || s.eq_ignore_ascii_case("2button")
        {
            Self::ProLine
        } else {
            Self::Joystick
        }
    }
}

/// Atari 7800 Cartridge POKEY audio expansion mode.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AtariPokeyMode {
    /// Enable POKEY automatically when requested by `.a78` header.
    #[default]
    Auto = 0,
    /// Force cartridge POKEY disabled.
    Off = 1,
    /// Force cartridge POKEY mapped at `$4000..=$400F`.
    Addr4000 = 2,
    /// Force cartridge POKEY mapped at `$0450..=$045F`.
    Addr0450 = 3,
}

impl AtariPokeyMode {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Addr4000 => "4000",
            Self::Addr0450 => "0450",
        }
    }

    pub fn from_slug(slug: &str) -> Self {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
            Self::Off
        } else if s.eq_ignore_ascii_case("4000") || s.eq_ignore_ascii_case("$4000") {
            Self::Addr4000
        } else if s.eq_ignore_ascii_case("0450")
            || s.eq_ignore_ascii_case("450")
            || s.eq_ignore_ascii_case("$0450")
        {
            Self::Addr0450
        } else {
            Self::Auto
        }
    }
}

/// Complete 7-field runtime configuration for [`crate::AtariMachine`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtariConfig {
    pub model: AtariModel,
    pub region: AtariRegion,
    pub phosphor_blend: bool,
    pub artifact_colors: bool,
    pub controller: AtariController,
    pub pokey: AtariPokeyMode,
    pub hsc_enabled: bool,
}

impl Default for AtariConfig {
    fn default() -> Self {
        Self {
            model: AtariModel::Auto,
            region: AtariRegion::Ntsc,
            phosphor_blend: false,
            artifact_colors: false,
            controller: AtariController::Joystick,
            pokey: AtariPokeyMode::Auto,
            hsc_enabled: true,
        }
    }
}

impl AtariConfig {
    /// Returns the static [`SystemDescriptor`] for the active hardware and TV region.
    #[inline]
    pub const fn descriptor_for(
        hw: ActiveAtariHardware,
        region: AtariRegion,
    ) -> &'static SystemDescriptor {
        match (hw, region) {
            (ActiveAtariHardware::Atari2600, AtariRegion::Ntsc) => &ATARI_DESCRIPTOR_2600_NTSC,
            (ActiveAtariHardware::Atari2600, AtariRegion::Pal) => &ATARI_DESCRIPTOR_2600_PAL,
            (ActiveAtariHardware::Atari7800, AtariRegion::Ntsc) => &ATARI_DESCRIPTOR_7800_NTSC,
            (ActiveAtariHardware::Atari7800, AtariRegion::Pal) => &ATARI_DESCRIPTOR_7800_PAL,
        }
    }
}

const ATARI_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "TIA (2600) / MARIA (7800)",
    max_width: ATARI_MAX_WIDTH,
    max_height: ATARI_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

const ATARI_P1_BUTTONS: &[ButtonDescriptor] = &[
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
        label: "Fire / Left Fire",
    },
    ButtonDescriptor {
        bit: 5,
        id: "b",
        label: "Right Fire (7800)",
    },
    ButtonDescriptor {
        bit: 10,
        id: "select",
        label: "Game Select",
    },
    ButtonDescriptor {
        bit: 11,
        id: "start",
        label: "Reset / 7800 Pause",
    },
];

const ATARI_P2_BUTTONS: &[ButtonDescriptor] = &[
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
        label: "Fire / Left Fire",
    },
    ButtonDescriptor {
        bit: 5,
        id: "b",
        label: "Right Fire (7800)",
    },
];

const ATARI_PADDLE_AXES: &[AxisDescriptor] = &[
    AxisDescriptor {
        index: 0,
        id: "paddle_a",
        label: "Paddle A",
        default_deadzone_pct: 0,
    },
    AxisDescriptor {
        index: 1,
        id: "paddle_b",
        label: "Paddle B",
        default_deadzone_pct: 0,
    },
];

const ATARI_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Controller Port 1 (Joystick / ProLine / Paddles A-B)",
        kind: InputDeviceKind::Gamepad {
            buttons: ATARI_P1_BUTTONS,
            axes: ATARI_PADDLE_AXES,
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Controller Port 2 (Joystick / ProLine / Paddles C-D)",
        kind: InputDeviceKind::Gamepad {
            buttons: ATARI_P2_BUTTONS,
            axes: ATARI_PADDLE_AXES,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Analog Paddle Pointer",
        kind: InputDeviceKind::Pointer {
            display_id: 0,
            relative: true,
            buttons: 2,
        },
        required: false,
    },
];

const ATARI_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CARTRIDGE,
        name: "Cartridge (.a26 / .a78 / .bin)",
        extensions: &[".a26", ".a78", ".bin"],
        writable: false,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::HSC_NVRAM,
        name: "7800 High Score Cart NVRAM (4 KiB)",
        extensions: &[".hsc", ".nv", ".nvram", ".sav"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::SAVEKEY_EEPROM,
        name: "SaveKey / AtariVox I2C EEPROM (32 KiB)",
        extensions: &[".eep", ".sav"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

const ATARI_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[FirmwareSlotDescriptor {
    slot_id: 0,
    id: firmware_ids::A7800_BIOS,
    display_name: "Atari 7800 BIOS ROM (Optional BYO · 4 KiB NTSC / 16 KiB PAL)",
    required: false,
    hle_available: true,
    expected_size: None,
}];

/// Atari 2600 NTSC [`SystemDescriptor`].
pub static ATARI_DESCRIPTOR_2600_NTSC: SystemDescriptor = SystemDescriptor {
    id: SystemId::Atari,
    display_name: "Atari 2600 VCS (NTSC 59.94 Hz)",
    native_fps_num: ATARI_NTSC_FPS_NUM,
    native_fps_den: ATARI_NTSC_FPS_DEN,
    displays: ATARI_DISPLAYS,
    input_ports: ATARI_INPUT_PORTS,
    media_slots: ATARI_MEDIA_SLOTS,
    firmware_slots: ATARI_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// Atari 2600 PAL [`SystemDescriptor`].
pub static ATARI_DESCRIPTOR_2600_PAL: SystemDescriptor = SystemDescriptor {
    id: SystemId::Atari,
    display_name: "Atari 2600 VCS (PAL 50.00 Hz)",
    native_fps_num: ATARI_PAL_FPS_NUM,
    native_fps_den: ATARI_PAL_FPS_DEN,
    displays: ATARI_DISPLAYS,
    input_ports: ATARI_INPUT_PORTS,
    media_slots: ATARI_MEDIA_SLOTS,
    firmware_slots: ATARI_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// Atari 7800 NTSC [`SystemDescriptor`].
pub static ATARI_DESCRIPTOR_7800_NTSC: SystemDescriptor = SystemDescriptor {
    id: SystemId::Atari,
    display_name: "Atari 7800 ProSystem (NTSC 59.94 Hz)",
    native_fps_num: ATARI_NTSC_FPS_NUM,
    native_fps_den: ATARI_NTSC_FPS_DEN,
    displays: ATARI_DISPLAYS,
    input_ports: ATARI_INPUT_PORTS,
    media_slots: ATARI_MEDIA_SLOTS,
    firmware_slots: ATARI_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// Atari 7800 PAL [`SystemDescriptor`].
pub static ATARI_DESCRIPTOR_7800_PAL: SystemDescriptor = SystemDescriptor {
    id: SystemId::Atari,
    display_name: "Atari 7800 ProSystem (PAL 50.00 Hz)",
    native_fps_num: ATARI_PAL_FPS_NUM,
    native_fps_den: ATARI_PAL_FPS_DEN,
    displays: ATARI_DISPLAYS,
    input_ports: ATARI_INPUT_PORTS,
    media_slots: ATARI_MEDIA_SLOTS,
    firmware_slots: ATARI_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// Default canonical [`SystemDescriptor`] for `SystemId::Atari = 28`.
pub static ATARI_DESCRIPTOR: &SystemDescriptor = &ATARI_DESCRIPTOR_2600_NTSC;
