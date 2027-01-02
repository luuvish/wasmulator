// SPDX-License-Identifier: MIT
//! ColecoVision hardware profiles, NTSC/PAL timing constants, Super Game Module (SGM)
//! configuration, media & optional BYO firmware slots, locked 20-bit controller bitmasks,
//! authoritative [`SystemDescriptor`] variants, and authentic TMS9918A 15-color composite palette.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// Standard TMS9918A active display width in pixels (`256`).
pub const COLECO_ACTIVE_WIDTH: u16 = 256;
/// Standard TMS9918A active display height in pixels (`192`).
pub const COLECO_ACTIVE_HEIGHT: u16 = 192;

/// Horizontal overscan border padding per side (`16 px` left + `16 px` right -> `288 px`).
pub const COLECO_OVERSCAN_LEFT: u16 = 16;
pub const COLECO_OVERSCAN_RIGHT: u16 = 16;
/// Vertical overscan border padding per side (`12 px` top + `12 px` bottom -> `216 px`).
pub const COLECO_OVERSCAN_TOP: u16 = 12;
pub const COLECO_OVERSCAN_BOTTOM: u16 = 12;

/// Full overscan framebuffer width (`288 px`, exact `4:3` ratio with `216 px` height).
pub const COLECO_OVERSCAN_WIDTH: u16 =
    COLECO_ACTIVE_WIDTH + COLECO_OVERSCAN_LEFT + COLECO_OVERSCAN_RIGHT;
/// Full overscan framebuffer height (`216 px`, exact `4:3` ratio with `288 px` width).
pub const COLECO_OVERSCAN_HEIGHT: u16 =
    COLECO_ACTIVE_HEIGHT + COLECO_OVERSCAN_TOP + COLECO_OVERSCAN_BOTTOM;

/// Maximum framebuffer dimensions allocated for ColecoVision (`288 × 216`).
pub const COLECO_MAX_WIDTH: u16 = COLECO_OVERSCAN_WIDTH;
pub const COLECO_MAX_HEIGHT: u16 = COLECO_OVERSCAN_HEIGHT;

/// Exact Z80 T-states per TMS9918A scanline (`342` dot clocks × `2/3` = `228` Z80 cycles).
pub const COLECO_Z80_CYCLES_PER_LINE: u32 = 228;

/// NTSC Z80A CPU clock (`3.579545 MHz`).
pub const COLECO_NTSC_Z80_CLOCK_HZ: u32 = 3_579_545;
/// Total scanlines per NTSC frame (`262`).
pub const COLECO_NTSC_SCANLINES: u16 = 262;
/// Exact Z80 cycles per NTSC frame (`262 × 228 = 59,736`).
pub const COLECO_NTSC_CYCLES_PER_FRAME: u32 =
    (COLECO_NTSC_SCANLINES as u32) * COLECO_Z80_CYCLES_PER_LINE;
/// Exact rational NTSC frame rate numerator (`53,693,175 / 896,040 ≈ 59.9227 Hz`).
pub const COLECO_NTSC_FPS_NUM: u32 = 53_693_175;
/// Exact rational NTSC frame rate denominator (`3420 × 262 = 896,040`).
pub const COLECO_NTSC_FPS_DEN: u32 = 896_040;

/// PAL Z80A CPU clock (`3.546893 MHz`).
pub const COLECO_PAL_Z80_CLOCK_HZ: u32 = 3_546_893;
/// Total scanlines per PAL frame (`313`).
pub const COLECO_PAL_SCANLINES: u16 = 313;
/// Exact Z80 cycles per PAL frame (`313 × 228 = 71,364`).
pub const COLECO_PAL_CYCLES_PER_FRAME: u32 =
    (COLECO_PAL_SCANLINES as u32) * COLECO_Z80_CYCLES_PER_LINE;
/// Exact rational PAL frame rate numerator (`53,203,424 / 1,070,460 ≈ 49.7015 Hz`).
pub const COLECO_PAL_FPS_NUM: u32 = 53_203_424;
/// Exact rational PAL frame rate denominator (`3420 × 313 = 1,070,460`).
pub const COLECO_PAL_FPS_DEN: u32 = 1_070_460;

/// ColecoVision Base Work RAM size (`1 KiB`, mirrored across `$6000..=$7FFF`).
pub const COLECO_BASE_RAM_BYTES: usize = 1024;
/// Super Game Module (SGM) unified RAM capacity (`32 KiB`, `$0000..=$7FFF`).
pub const COLECO_SGM_RAM_BYTES: usize = 32 * 1024;
/// ColecoVision OS7 BIOS ROM size (`8 KiB`, `$0000..=$1FFF`).
pub const COLECO_BIOS_BYTES: usize = 8 * 1024;
/// TMS9918A Video RAM size (`16 KiB`).
pub const COLECO_VRAM_BYTES: usize = 16 * 1024;

/// Locked ColecoVision media slot identifiers aligned 1:1 with `apps/web/src/abi/types.ts`.
pub mod media_slots {
    /// Slot `0`: Primary cartridge ROM (`.col`, `.rom`, `.bin`; 8 KiB–1 MiB MegaCart).
    pub const CARTRIDGE: u8 = 0;
    /// Slot `1`: Persistent battery save (`.sav`, `.eep`, `.srm`; 24C08/24C256 EEPROM or SRAM).
    pub const SAVE: u8 = 1;
}

/// Locked optional local BYO firmware slot identifiers aligned 1:1 with `apps/web/src/abi/types.ts`.
pub mod firmware_ids {
    /// Optional user-supplied ColecoVision OS7 BIOS ROM (`8 KiB`).
    pub const COLECO_BIOS: &str = "coleco-bios";
}

/// Locked 20-bit ColecoVision controller button bitmasks inside `InputFrame.pad_buttons[0..2]`
/// matching `tests/suites/coleco.toml` and `tests/movies/coleco-smoke.wmov.jsonl` (`0x000FFFFF`).
pub mod coleco_buttons {
    pub const UP: u32 = 1 << 0;
    pub const DOWN: u32 = 1 << 1;
    pub const LEFT: u32 = 1 << 2;
    pub const RIGHT: u32 = 1 << 3;
    pub const FIRE_L: u32 = 1 << 4;
    pub const FIRE_R: u32 = 1 << 5;
    pub const FIRE_PURPLE: u32 = 1 << 6;
    pub const FIRE_BLUE: u32 = 1 << 7;
    pub const KEY_0: u32 = 1 << 8;
    pub const KEY_1: u32 = 1 << 9;
    pub const KEY_2: u32 = 1 << 10;
    pub const KEY_3: u32 = 1 << 11;
    pub const KEY_4: u32 = 1 << 12;
    pub const KEY_5: u32 = 1 << 13;
    pub const KEY_6: u32 = 1 << 14;
    pub const KEY_7: u32 = 1 << 15;
    pub const KEY_8: u32 = 1 << 16;
    pub const KEY_9: u32 = 1 << 17;
    pub const KEY_STAR: u32 = 1 << 18;
    pub const KEY_HASH: u32 = 1 << 19;

    /// Full valid 20-bit ColecoVision controller mask (`0x000FFFFF`).
    pub const ALL_MASK: u32 = 0x000F_FFFF;
}

/// ColecoVision video standard / clock region.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColecoRegion {
    /// NTSC (`59.9227 Hz`, Z80A `3.579545 MHz`, `262` scanlines).
    #[default]
    Ntsc = 0,
    /// PAL (`49.7015 Hz`, Z80A `3.546893 MHz`, `313` scanlines).
    Pal = 1,
}

impl ColecoRegion {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Ntsc => "ntsc",
            Self::Pal => "pal",
        }
    }

    pub fn from_slug(slug: &str) -> Self {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("pal") || s.eq_ignore_ascii_case("50hz") || s == "1" {
            Self::Pal
        } else {
            Self::Ntsc
        }
    }

    #[inline]
    pub const fn z80_clock_hz(self) -> u32 {
        match self {
            Self::Ntsc => COLECO_NTSC_Z80_CLOCK_HZ,
            Self::Pal => COLECO_PAL_Z80_CLOCK_HZ,
        }
    }

    #[inline]
    pub const fn total_scanlines(self) -> u16 {
        match self {
            Self::Ntsc => COLECO_NTSC_SCANLINES,
            Self::Pal => COLECO_PAL_SCANLINES,
        }
    }

    #[inline]
    pub const fn cycles_per_frame(self) -> u32 {
        match self {
            Self::Ntsc => COLECO_NTSC_CYCLES_PER_FRAME,
            Self::Pal => COLECO_PAL_CYCLES_PER_FRAME,
        }
    }

    /// OS7 BIOS `$0069` nominal frame-rate byte (`60` for NTSC, `50` for PAL).
    #[inline]
    pub const fn os7_fps_byte(self) -> u8 {
        match self {
            Self::Ntsc => 60,
            Self::Pal => 50,
        }
    }

    #[inline]
    pub const fn is_pal(self) -> bool {
        matches!(self, Self::Pal)
    }
}

/// ColecoVision OS7 BIOS execution mode (`"auto" | "hle" | "bios"`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColecoBiosMode {
    /// Use mounted local BYO `"coleco-bios"` if present, otherwise Clean-Room HLE OS7 BIOS.
    #[default]
    Auto = 0,
    /// Always use Clean-Room HLE OS7 BIOS even if a local BYO BIOS is mounted.
    Hle = 1,
    /// Prefer local BYO `"coleco-bios"` (falls back cleanly to HLE when no BYO BIOS is mounted).
    Bios = 2,
}

impl ColecoBiosMode {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Hle => "hle",
            Self::Bios => "bios",
        }
    }

    pub fn from_slug(slug: &str) -> Self {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("hle") || s == "1" {
            Self::Hle
        } else if s.eq_ignore_ascii_case("bios")
            || s.eq_ignore_ascii_case("byo")
            || s.eq_ignore_ascii_case("os7")
            || s == "2"
        {
            Self::Bios
        } else {
            Self::Auto
        }
    }
}

/// ColecoVision attached controller hardware mode (`"standard" | "super-action" | "roller"`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColecoControllerMode {
    /// Standard 2P ColecoVision hand controllers (8-way joystick + L/R fire + 12-key keypad).
    #[default]
    Standard = 0,
    /// Super Action Controllers (4 fire buttons + 12-key keypad + Speed Roller spinner).
    SuperAction = 1,
    /// ColecoVision Roller Controller (dual-axis trackball spinner + L/R fire + keypad pass-through).
    Roller = 2,
}

impl ColecoControllerMode {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::SuperAction => "super-action",
            Self::Roller => "roller",
        }
    }

    pub fn from_slug(slug: &str) -> Self {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("super-action")
            || s.eq_ignore_ascii_case("superaction")
            || s.eq_ignore_ascii_case("sa")
            || s == "1"
        {
            Self::SuperAction
        } else if s.eq_ignore_ascii_case("roller")
            || s.eq_ignore_ascii_case("spinner")
            || s.eq_ignore_ascii_case("trackball")
            || s == "2"
        {
            Self::Roller
        } else {
            Self::Standard
        }
    }
}

/// Complete runtime configuration for [`crate::ColecoMachine`] matching all 6 locked fields in
/// `tests/suites/coleco.toml` and `apps/web/src/worker/coleco-control.ts`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ColecoConfig {
    pub region: ColecoRegion,
    pub sgm: bool,
    pub sprite_limit: bool,
    pub overscan_border: bool,
    pub bios_mode: ColecoBiosMode,
    pub controller: ColecoControllerMode,
}

impl Default for ColecoConfig {
    fn default() -> Self {
        Self {
            region: ColecoRegion::Ntsc,
            sgm: false,
            sprite_limit: true,
            overscan_border: false,
            bios_mode: ColecoBiosMode::Auto,
            controller: ColecoControllerMode::Standard,
        }
    }
}

impl ColecoConfig {
    /// Returns the output display dimensions `(width, height)` for this config.
    #[inline]
    pub const fn display_dimensions(self) -> (u16, u16) {
        if self.overscan_border {
            (COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT)
        } else {
            (COLECO_ACTIVE_WIDTH, COLECO_ACTIVE_HEIGHT)
        }
    }

    /// Returns the static [`SystemDescriptor`] matching this config's region and SGM state.
    #[inline]
    pub const fn descriptor(self) -> &'static SystemDescriptor {
        match (self.region, self.sgm) {
            (ColecoRegion::Ntsc, false) => &COLECO_DESCRIPTOR_NTSC,
            (ColecoRegion::Pal, false) => &COLECO_DESCRIPTOR_PAL,
            (ColecoRegion::Ntsc, true) => &COLECO_DESCRIPTOR_NTSC_SGM,
            (ColecoRegion::Pal, true) => &COLECO_DESCRIPTOR_PAL_SGM,
        }
    }

    /// Serializes config & BYO BIOS status into the locked JSON payload for `coleco_config_json()`.
    pub fn to_json(self, byo_bios_loaded: bool, byo_bios_active: bool) -> String {
        format!(
            "{{\"region\":\"{}\",\"sgm\":{},\"sprite_limit\":{},\"overscan_border\":{},\"bios_mode\":\"{}\",\"controller\":\"{}\",\"byo_bios_loaded\":{},\"byo_bios_active\":{}}}",
            self.region.slug(),
            self.sgm,
            self.sprite_limit,
            self.overscan_border,
            self.bios_mode.slug(),
            self.controller.slug(),
            byo_bios_loaded,
            byo_bios_active,
        )
    }
}

const COLECO_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "TMS9918A VDP",
    max_width: COLECO_MAX_WIDTH,
    max_height: COLECO_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

const COLECO_PAD_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: 0,
        id: "up",
        label: "Joystick Up",
    },
    ButtonDescriptor {
        bit: 1,
        id: "down",
        label: "Joystick Down",
    },
    ButtonDescriptor {
        bit: 2,
        id: "left",
        label: "Joystick Left",
    },
    ButtonDescriptor {
        bit: 3,
        id: "right",
        label: "Joystick Right",
    },
    ButtonDescriptor {
        bit: 4,
        id: "fire_l",
        label: "Left Fire",
    },
    ButtonDescriptor {
        bit: 5,
        id: "fire_r",
        label: "Right Fire",
    },
    ButtonDescriptor {
        bit: 6,
        id: "fire_purple",
        label: "Super Action Purple",
    },
    ButtonDescriptor {
        bit: 7,
        id: "fire_blue",
        label: "Super Action Blue",
    },
    ButtonDescriptor {
        bit: 8,
        id: "key_0",
        label: "Keypad 0",
    },
    ButtonDescriptor {
        bit: 9,
        id: "key_1",
        label: "Keypad 1",
    },
    ButtonDescriptor {
        bit: 10,
        id: "key_2",
        label: "Keypad 2",
    },
    ButtonDescriptor {
        bit: 11,
        id: "key_3",
        label: "Keypad 3",
    },
    ButtonDescriptor {
        bit: 12,
        id: "key_4",
        label: "Keypad 4",
    },
    ButtonDescriptor {
        bit: 13,
        id: "key_5",
        label: "Keypad 5",
    },
    ButtonDescriptor {
        bit: 14,
        id: "key_6",
        label: "Keypad 6",
    },
    ButtonDescriptor {
        bit: 15,
        id: "key_7",
        label: "Keypad 7",
    },
    ButtonDescriptor {
        bit: 16,
        id: "key_8",
        label: "Keypad 8",
    },
    ButtonDescriptor {
        bit: 17,
        id: "key_9",
        label: "Keypad 9",
    },
    ButtonDescriptor {
        bit: 18,
        id: "key_star",
        label: "Keypad *",
    },
    ButtonDescriptor {
        bit: 19,
        id: "key_hash",
        label: "Keypad #",
    },
];

const COLECO_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Controller Port 1 (Joystick + 12-Key Keypad)",
        kind: InputDeviceKind::Gamepad {
            buttons: COLECO_PAD_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Controller Port 2 (Joystick + 12-Key Keypad)",
        kind: InputDeviceKind::Gamepad {
            buttons: COLECO_PAD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Roller / Spinner Trackball",
        kind: InputDeviceKind::Pointer {
            display_id: 0,
            relative: true,
            buttons: 2,
        },
        required: false,
    },
];

const COLECO_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CARTRIDGE,
        name: "Cartridge (.col/.rom)",
        extensions: &[".col", ".rom", ".bin"],
        writable: false,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::SAVE,
        name: "Persistent Save (24C08/24C256 EEPROM · SRAM)",
        extensions: &[".sav", ".eep", ".srm"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

const COLECO_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[FirmwareSlotDescriptor {
    slot_id: 0,
    id: firmware_ids::COLECO_BIOS,
    display_name: "ColecoVision OS7 BIOS (Optional BYO · 8 KiB)",
    required: false,
    hle_available: true,
    expected_size: Some(COLECO_BIOS_BYTES as u32),
}];

/// NTSC Base ColecoVision [`SystemDescriptor`].
pub static COLECO_DESCRIPTOR_NTSC: SystemDescriptor = SystemDescriptor {
    id: SystemId::Coleco,
    display_name: "ColecoVision (NTSC)",
    native_fps_num: COLECO_NTSC_FPS_NUM,
    native_fps_den: COLECO_NTSC_FPS_DEN,
    displays: COLECO_DISPLAYS,
    input_ports: COLECO_INPUT_PORTS,
    media_slots: COLECO_MEDIA_SLOTS,
    firmware_slots: COLECO_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// PAL Base ColecoVision [`SystemDescriptor`].
pub static COLECO_DESCRIPTOR_PAL: SystemDescriptor = SystemDescriptor {
    id: SystemId::Coleco,
    display_name: "ColecoVision (PAL)",
    native_fps_num: COLECO_PAL_FPS_NUM,
    native_fps_den: COLECO_PAL_FPS_DEN,
    displays: COLECO_DISPLAYS,
    input_ports: COLECO_INPUT_PORTS,
    media_slots: COLECO_MEDIA_SLOTS,
    firmware_slots: COLECO_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// NTSC ColecoVision + Super Game Module (32 KiB RAM + AY-3-8910) [`SystemDescriptor`].
pub static COLECO_DESCRIPTOR_NTSC_SGM: SystemDescriptor = SystemDescriptor {
    id: SystemId::Coleco,
    display_name: "ColecoVision (NTSC · SGM)",
    native_fps_num: COLECO_NTSC_FPS_NUM,
    native_fps_den: COLECO_NTSC_FPS_DEN,
    displays: COLECO_DISPLAYS,
    input_ports: COLECO_INPUT_PORTS,
    media_slots: COLECO_MEDIA_SLOTS,
    firmware_slots: COLECO_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// PAL ColecoVision + Super Game Module (32 KiB RAM + AY-3-8910) [`SystemDescriptor`].
pub static COLECO_DESCRIPTOR_PAL_SGM: SystemDescriptor = SystemDescriptor {
    id: SystemId::Coleco,
    display_name: "ColecoVision (PAL · SGM)",
    native_fps_num: COLECO_PAL_FPS_NUM,
    native_fps_den: COLECO_PAL_FPS_DEN,
    displays: COLECO_DISPLAYS,
    input_ports: COLECO_INPUT_PORTS,
    media_slots: COLECO_MEDIA_SLOTS,
    firmware_slots: COLECO_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// Canonical default [`SystemDescriptor`] alias for ColecoVision (`SystemId::Coleco = 27`).
pub static COLECO_DESCRIPTOR: &SystemDescriptor = &COLECO_DESCRIPTOR_NTSC;

/// Authentic TMS9918A 15-color + transparent composite RGBA8888 palette
/// (derived from TI TMS9918A datasheet Y/R-Y/B-Y levels, shared lineage with `sys-sms`/`sys-msx`).
pub const TMS9918A_PALETTE: [[u8; 4]; 16] = [
    [0x00, 0x00, 0x00, 0xFF], // 0: Transparent (renders as backdrop)
    [0x00, 0x00, 0x00, 0xFF], // 1: Black
    [0x21, 0xC8, 0x42, 0xFF], // 2: Medium Green
    [0x5E, 0xDC, 0x78, 0xFF], // 3: Light Green
    [0x54, 0x55, 0xED, 0xFF], // 4: Dark Blue
    [0x7D, 0x76, 0xFC, 0xFF], // 5: Light Blue
    [0xD4, 0x52, 0x4D, 0xFF], // 6: Dark Red
    [0x42, 0xEB, 0xF5, 0xFF], // 7: Cyan
    [0xFC, 0x55, 0x54, 0xFF], // 8: Medium Red
    [0xFF, 0x79, 0x78, 0xFF], // 9: Light Red
    [0xD4, 0xC1, 0x54, 0xFF], // 10: Dark Yellow
    [0xE6, 0xCE, 0x80, 0xFF], // 11: Light Yellow
    [0x21, 0xB0, 0x3B, 0xFF], // 12: Dark Green
    [0xC9, 0x5B, 0xBA, 0xFF], // 13: Magenta
    [0xCC, 0xCC, 0xCC, 0xFF], // 14: Gray
    [0xFF, 0xFF, 0xFF, 0xFF], // 15: White
];

/// Packs [`TMS9918A_PALETTE`] as little-endian `0xAABBGGRR` / `u32::from_le_bytes` for `DebugInspector`.
pub fn packed_tms9918a_palette_u32() -> Vec<u32> {
    TMS9918A_PALETTE
        .iter()
        .map(|&rgba| u32::from_le_bytes(rgba))
        .collect()
}
