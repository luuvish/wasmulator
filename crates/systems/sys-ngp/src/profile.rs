// SPDX-License-Identifier: MIT
//! SNK Neo Geo Pocket / Color hardware timing constants, runtime configuration enums
//! ([`NgpModel`], [`NgpLanguage`], [`NgpMonoPalette`], [`NgpBiosMode`], [`NgpConfig`]),
//! locked 1P button bit positions, media/firmware slots, and authoritative [`NGP_DESCRIPTOR`]
//! aligned 1:1 with `docs/systems/ngp.md` and `apps/web`.

use alloc::format;
use alloc::string::String;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// Main Toshiba TLCS-900/H (TMP95C061) master clock frequency (`6.144 MHz`).
pub const NGP_MASTER_CLOCK_HZ: u32 = 6_144_000;
/// Zilog Z80A sound CPU & Toshiba T6W28 PSG clock frequency (`3.072 MHz`, `master / 2`).
pub const NGP_Z80_CLOCK_HZ: u32 = 3_072_000;

/// Master clock cycles per scanline (`515` clocks @ `6.144 MHz`).
pub const NGP_CLOCKS_PER_LINE: u32 = 515;
/// Active visible display clocks per scanline before HBlank (`396` clocks).
pub const NGP_ACTIVE_CLOCKS_PER_LINE: u32 = 396;
/// HBlank clocks per scanline (`119` clocks = `515 - 396`).
pub const NGP_HBLANK_CLOCKS_PER_LINE: u32 = NGP_CLOCKS_PER_LINE - NGP_ACTIVE_CLOCKS_PER_LINE;
/// Total scanlines per frame (`199` lines: `0..152` active display, `152..199` VBlank).
pub const NGP_LINES_PER_FRAME: u16 = 199;
/// Visible active scanlines per frame (`152` lines; VBlank begins at line `152`).
pub const NGP_ACTIVE_LINES: u16 = 152;
/// Total master clock cycles per frame (`515 * 199 = 102_485`).
pub const NGP_CLOCKS_PER_FRAME: u32 = NGP_CLOCKS_PER_LINE * (NGP_LINES_PER_FRAME as u32);

/// Exact native LCD refresh rate numerator (`6_144_000`).
pub const NGP_FPS_NUM: u32 = NGP_MASTER_CLOCK_HZ;
/// Exact native LCD refresh rate denominator (`102_485`, yielding `≈ 59.9502 Hz`).
pub const NGP_FPS_DEN: u32 = NGP_CLOCKS_PER_FRAME;

/// Native K1GE / K2GE horizontal display width (`160` pixels).
pub const NGP_DISPLAY_WIDTH: u16 = 160;
/// Native K1GE / K2GE vertical display height (`152` scanlines).
pub const NGP_DISPLAY_HEIGHT: u16 = 152;

/// Main TLCS-900/H Work RAM size (`12 KiB`, `$004000..=$006FFF`).
pub const NGP_MAIN_RAM_BYTES: usize = 12 * 1024;
/// Shared Z80 Sound RAM size (`4 KiB`, `$007000..=$007FFF` on TLCS-900/H, `$0000..=$0FFF` on Z80).
pub const NGP_Z80_RAM_BYTES: usize = 4 * 1024;
/// System BIOS ROM size (`64 KiB`, `$FF0000..=$FFFFFF`).
pub const NGP_BIOS_BYTES: usize = 64 * 1024;
/// Maximum size per Flash ROM chip (`2 MiB` on `CS0` and `2 MiB` on `CS1`, `4 MiB` total).
pub const NGP_MAX_CHIP_BYTES: usize = 2 * 1024 * 1024;

/// Media slot identifiers aligned 1:1 with `apps/web/src/abi/types.ts::NGP_MEDIA_SLOT`.
pub mod media_slots {
    /// Cartridge Flash ROM slot (`.ngp`, `.ngc`, `.npc`).
    pub const CART: u8 = 0;
    /// Sparse modified Flash save persistence slot (`.ngf`, `.sav`, `.fla`).
    pub const FLASH: u8 = 1;
}

/// Optional local BYO firmware slot identifiers aligned 1:1 with `apps/web`.
pub mod firmware_ids {
    /// Optional local user-supplied Neo Geo Pocket / Color System BIOS ROM (`64 KiB`).
    pub const NGP_BIOS: &str = "ngp-bios";
}

/// Locked Phase 18 SNK Neo Geo Pocket / Color 1P button bit positions (`InputFrame.pad_buttons[0]`),
/// matching `apps/web/src/abi/input-frame.ts::NGP_BUTTON_BITS` and hardware port `$B0` active-HIGH bits.
pub mod ngp_button_bits {
    pub const UP: u32 = 1 << 0;
    pub const DOWN: u32 = 1 << 1;
    pub const LEFT: u32 = 1 << 2;
    pub const RIGHT: u32 = 1 << 3;
    pub const A: u32 = 1 << 4;
    pub const B: u32 = 1 << 5;
    pub const OPTION: u32 = 1 << 6;
    pub const MASK: u32 = 0x007F;
}

/// Hardware model preference (`Auto` detects Color vs Mono from cart header byte `$23`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NgpModel {
    /// Auto-detect Color (`$23 == 0x10`) vs Monochrome (`$23 != 0x10`) from cartridge header.
    #[default]
    Auto = 0,
    /// Force Monochrome Neo Geo Pocket (K1GE).
    Mono = 1,
    /// Force Neo Geo Pocket Color (K2GE).
    Color = 2,
}

impl NgpModel {
    /// Parses `"auto"`, `"mono"`, or `"color"` (case-insensitive; defaults to [`Self::Auto`]).
    pub fn parse_str(s: &str) -> Self {
        if s.eq_ignore_ascii_case("mono") || s.eq_ignore_ascii_case("k1ge") || s == "1" {
            Self::Mono
        } else if s.eq_ignore_ascii_case("color")
            || s.eq_ignore_ascii_case("ngpc")
            || s.eq_ignore_ascii_case("k2ge")
            || s == "2"
        {
            Self::Color
        } else {
            Self::Auto
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Mono => "mono",
            Self::Color => "color",
        }
    }
}

/// Resolved effective hardware silicon model after applying [`NgpModel`] to the mounted cartridge.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NgpEffectiveModel {
    /// Monochrome K1GE hardware (`$6F91 = 0x00`, `$6F95 = 0x00`, `$87E2 = 0x80`).
    Mono = 0,
    /// Color K2GE hardware (`$6F91 = 0x10`, `$6F95 = 0x10`, `$87E2 = 0x00`).
    #[default]
    Color = 1,
}

impl NgpEffectiveModel {
    #[inline]
    pub const fn is_color(self) -> bool {
        matches!(self, Self::Color)
    }

    /// BIOS OS version / Color capability byte stored at `$6F91` and `$6F95`.
    #[inline]
    pub const fn os_version_byte(self) -> u8 {
        match self {
            Self::Mono => 0x00,
            Self::Color => 0x10,
        }
    }
}

/// BIOS system language preference stored at `$6F87` (`0` = Japanese, `1` = English).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NgpLanguage {
    /// Japanese (`$6F87 = 0`).
    Jp = 0,
    /// English (`$6F87 = 1`).
    #[default]
    En = 1,
}

impl NgpLanguage {
    /// Parses `"en"` or `"jp"` (case-insensitive; defaults to [`Self::En`]).
    pub fn parse_str(s: &str) -> Self {
        if s.eq_ignore_ascii_case("jp") || s.eq_ignore_ascii_case("jpn") || s == "0" {
            Self::Jp
        } else {
            Self::En
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Jp => "jp",
            Self::En => "en",
        }
    }

    /// Hardware language byte stored at `$006F87`.
    #[inline]
    pub const fn bios_byte(self) -> u8 {
        self as u8
    }
}

/// Monochrome K1GE 8-shade LCD palette presets aligned with `apps/web/src/abi/types.ts`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NgpMonoPalette {
    /// Crisp 8-shade neutral grayscale.
    #[default]
    Grayscale = 0,
    /// Classic reflective green-tinted K1GE STN LCD ramp.
    K1geGreen = 1,
    /// Warm amber monochrome LCD ramp.
    K1geAmber = 2,
    /// Deep crimson monochrome LCD ramp.
    K1geRed = 3,
}

impl NgpMonoPalette {
    /// Parses `"grayscale"`, `"k1ge-green"`, `"k1ge-amber"`, or `"k1ge-red"` (defaults to `Grayscale`).
    pub fn parse_str(s: &str) -> Self {
        if s.eq_ignore_ascii_case("k1ge-green") || s.eq_ignore_ascii_case("green") || s == "1" {
            Self::K1geGreen
        } else if s.eq_ignore_ascii_case("k1ge-amber")
            || s.eq_ignore_ascii_case("amber")
            || s == "2"
        {
            Self::K1geAmber
        } else if s.eq_ignore_ascii_case("k1ge-red") || s.eq_ignore_ascii_case("red") || s == "3" {
            Self::K1geRed
        } else {
            Self::Grayscale
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Grayscale => "grayscale",
            Self::K1geGreen => "k1ge-green",
            Self::K1geAmber => "k1ge-amber",
            Self::K1geRed => "k1ge-red",
        }
    }

    /// Returns the 8-shade RGB palette (`index 0` = brightest/white, `index 7` = darkest/black).
    #[inline]
    pub const fn shades_rgb(self) -> [[u8; 3]; 8] {
        match self {
            Self::Grayscale => [
                [0xFF, 0xFF, 0xFF],
                [0xDB, 0xDB, 0xDB],
                [0xB6, 0xB6, 0xB6],
                [0x92, 0x92, 0x92],
                [0x6D, 0x6D, 0x6D],
                [0x49, 0x49, 0x49],
                [0x24, 0x24, 0x24],
                [0x00, 0x00, 0x00],
            ],
            Self::K1geGreen => [
                [0xD2, 0xE2, 0xA8],
                [0xB6, 0xCA, 0x8E],
                [0x9A, 0xB2, 0x74],
                [0x7E, 0x98, 0x5C],
                [0x62, 0x7E, 0x46],
                [0x48, 0x64, 0x32],
                [0x30, 0x4A, 0x22],
                [0x18, 0x30, 0x14],
            ],
            Self::K1geAmber => [
                [0xFC, 0xD8, 0x88],
                [0xE2, 0xBA, 0x70],
                [0xC6, 0x9C, 0x58],
                [0xAA, 0x7E, 0x42],
                [0x8C, 0x62, 0x30],
                [0x6E, 0x48, 0x20],
                [0x50, 0x30, 0x14],
                [0x30, 0x1A, 0x08],
            ],
            Self::K1geRed => [
                [0xF8, 0xB0, 0xA4],
                [0xDE, 0x92, 0x86],
                [0xC2, 0x76, 0x6A],
                [0xA4, 0x5A, 0x50],
                [0x86, 0x40, 0x38],
                [0x68, 0x2A, 0x24],
                [0x4A, 0x18, 0x14],
                [0x2C, 0x0A, 0x08],
            ],
        }
    }
}

/// BIOS execution mode (`Auto` uses local BYO `ngp-bios` when mounted, falling back to HLE).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NgpBiosMode {
    /// Use mounted local BYO `ngp-bios` if present, otherwise Clean-Room HLE BIOS.
    #[default]
    Auto = 0,
    /// Force Clean-Room HLE BIOS even if a local BYO `ngp-bios` is mounted.
    Hle = 1,
    /// Prefer local BYO `ngp-bios` (falls back cleanly to HLE when no BYO BIOS is mounted).
    Bios = 2,
}

impl NgpBiosMode {
    /// Parses `"auto"`, `"hle"`, or `"bios"` (case-insensitive; defaults to [`Self::Auto`]).
    pub fn parse_str(s: &str) -> Self {
        if s.eq_ignore_ascii_case("hle") || s == "1" {
            Self::Hle
        } else if s.eq_ignore_ascii_case("bios") || s == "2" {
            Self::Bios
        } else {
            Self::Auto
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Hle => "hle",
            Self::Bios => "bios",
        }
    }
}

/// Complete runtime configuration bundle for [`crate::NgpMachine`], matching
/// `apps/web/src/abi/types.ts::NgpRuntimeConfig`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NgpConfig {
    pub model: NgpModel,
    pub language: NgpLanguage,
    /// Enables reflective TFT LCD color-correction curve in K2GE 4096-color mode.
    pub lcd_color_correction: bool,
    /// Active 8-shade K1GE monochrome palette preset.
    pub mono_palette: NgpMonoPalette,
    pub bios_mode: NgpBiosMode,
}

impl Default for NgpConfig {
    fn default() -> Self {
        Self {
            model: NgpModel::Auto,
            language: NgpLanguage::En,
            lcd_color_correction: true,
            mono_palette: NgpMonoPalette::Grayscale,
            bios_mode: NgpBiosMode::Auto,
        }
    }
}

impl NgpConfig {
    /// Returns JSON video/runtime options consumed by Web/CLI tooling.
    pub fn video_options_json(&self) -> String {
        format!(
            "{{\"model\":\"{}\",\"language\":\"{}\",\"lcd_color_correction\":{},\"mono_palette\":\"{}\",\"bios_mode\":\"{}\"}}",
            self.model.as_str(),
            self.language.as_str(),
            self.lcd_color_correction,
            self.mono_palette.as_str(),
            self.bios_mode.as_str(),
        )
    }
}

const NGP_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "K1GE / K2GE LCD",
    max_width: NGP_DISPLAY_WIDTH,
    max_height: NGP_DISPLAY_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 20,
    aspect_den: 19,
    touch_capable: false,
}];

const NGP_BUTTONS: &[ButtonDescriptor] = &[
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
        label: "A",
    },
    ButtonDescriptor {
        bit: 5,
        id: "b",
        label: "B",
    },
    ButtonDescriptor {
        bit: 6,
        id: "option",
        label: "Option",
    },
];

const NGP_INPUT_PORTS: &[InputPortDescriptor] = &[InputPortDescriptor {
    port_id: 0,
    label: "NGP Thumbstick Controls",
    kind: InputDeviceKind::Gamepad {
        buttons: NGP_BUTTONS,
        axes: &[],
    },
    required: true,
}];

const NGP_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CART,
        name: "Cartridge",
        extensions: &[".ngp", ".ngc", ".npc"],
        writable: false,
        required: true,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::FLASH,
        name: "Flash Save",
        extensions: &[".ngf", ".sav", ".fla"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

const NGP_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[FirmwareSlotDescriptor {
    slot_id: 0,
    id: firmware_ids::NGP_BIOS,
    display_name: "Neo Geo Pocket BIOS ROM (64 KiB, optional BYO)",
    required: false,
    hle_available: true,
    expected_size: Some(NGP_BIOS_BYTES as u32),
}];

/// Authoritative static [`SystemDescriptor`] for `SystemId::Ngp` (`21`).
pub static NGP_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Ngp,
    display_name: "SNK Neo Geo Pocket / Color",
    native_fps_num: NGP_FPS_NUM,
    native_fps_den: NGP_FPS_DEN,
    displays: NGP_DISPLAYS,
    input_ports: NGP_INPUT_PORTS,
    media_slots: NGP_MEDIA_SLOTS,
    firmware_slots: NGP_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};
