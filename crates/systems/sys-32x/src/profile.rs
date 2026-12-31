// SPDX-License-Identifier: MIT
//! Sega 32X (MARS) hardware timing constants, region/pad/video configuration, media/firmware
//! slots, and authoritative [`SEGA32X_DESCRIPTOR`] / [`SEGA32X_PAL_DESCRIPTOR`] aligned 1:1 with
//! `docs/systems/32x.md`, `apps/web/src/abi/types.ts`, and `apps/web/src/worker/sega32x-control.ts`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};
use wasmulator_md::{
    MdEffectiveRegion, MdPadMode, MdRegionSetting, MD_ACTIVE_MASTER_CYCLES_PER_LINE,
    MD_HBLANK_MASTER_CYCLES_PER_LINE, MD_M68K_CLOCK_DIV, MD_MASTER_CYCLES_PER_LINE,
    MD_NTSC_FPS_DEN, MD_NTSC_FPS_NUM, MD_NTSC_LINES_PER_FRAME, MD_NTSC_M68K_HZ,
    MD_NTSC_MASTER_CLOCK_HZ, MD_PAL_FPS_DEN, MD_PAL_FPS_NUM, MD_PAL_LINES_PER_FRAME,
    MD_PAL_M68K_HZ, MD_PAL_MASTER_CLOCK_HZ, MD_Z80_CLOCK_DIV,
};

/// NTSC Master crystal frequency (`53.693175 MHz`).
pub const SEGA32X_NTSC_MASTER_CLOCK_HZ: u32 = MD_NTSC_MASTER_CLOCK_HZ;
/// PAL Master crystal frequency (`53.203424 MHz`).
pub const SEGA32X_PAL_MASTER_CLOCK_HZ: u32 = MD_PAL_MASTER_CLOCK_HZ;

/// Motorola 68000 clock divider (`master / 7`).
pub const SEGA32X_M68K_CLOCK_DIV: u32 = MD_M68K_CLOCK_DIV;
/// Zilog Z80 / SN76489 clock divider (`master / 15`).
pub const SEGA32X_Z80_CLOCK_DIV: u32 = MD_Z80_CLOCK_DIV;

/// Dual Hitachi SH-2 clock multiplier relative to 68000 (`3×` 68k = `master * 3 / 7`).
pub const SEGA32X_SH2_MASTER_NUM: u32 = 3;
/// Dual Hitachi SH-2 clock denominator relative to master crystal (`7`).
pub const SEGA32X_SH2_MASTER_DEN: u32 = MD_M68K_CLOCK_DIV;

/// NTSC Dual Hitachi SH-2 clock frequency (`53_693_175 * 3 / 7 = 23_011_360 Hz`).
pub const SEGA32X_NTSC_SH2_HZ: u32 = 23_011_360;
/// PAL Dual Hitachi SH-2 clock frequency (`53_203_424 * 3 / 7 = 22_801_467 Hz`).
pub const SEGA32X_PAL_SH2_HZ: u32 = 22_801_467;

/// NTSC Motorola 68000 clock frequency (`7_670_454 Hz`).
pub const SEGA32X_NTSC_M68K_HZ: u32 = MD_NTSC_M68K_HZ;
/// PAL Motorola 68000 clock frequency (`7_600_489 Hz`).
pub const SEGA32X_PAL_M68K_HZ: u32 = MD_PAL_M68K_HZ;

/// Master cycles per scanline (`3420`).
pub const SEGA32X_MASTER_CYCLES_PER_LINE: u32 = MD_MASTER_CYCLES_PER_LINE;
/// Active scanline master cycles (`2560`).
pub const SEGA32X_ACTIVE_MASTER_CYCLES_PER_LINE: u32 = MD_ACTIVE_MASTER_CYCLES_PER_LINE;
/// HBlank scanline master cycles (`860`).
pub const SEGA32X_HBLANK_MASTER_CYCLES_PER_LINE: u32 = MD_HBLANK_MASTER_CYCLES_PER_LINE;

/// Total scanlines per NTSC frame (`262`).
pub const SEGA32X_NTSC_LINES_PER_FRAME: u16 = MD_NTSC_LINES_PER_FRAME;
/// Total scanlines per PAL frame (`313`).
pub const SEGA32X_PAL_LINES_PER_FRAME: u16 = MD_PAL_LINES_PER_FRAME;

/// Exact rational NTSC frame rate numerator (`53_693_175`).
pub const SEGA32X_NTSC_FPS_NUM: u32 = MD_NTSC_FPS_NUM;
/// Exact rational NTSC frame rate denominator (`896_040`, ≈ `59.9227 Hz`).
pub const SEGA32X_NTSC_FPS_DEN: u32 = MD_NTSC_FPS_DEN;

/// Exact rational PAL frame rate numerator (`53_203_424`).
pub const SEGA32X_PAL_FPS_NUM: u32 = MD_PAL_FPS_NUM;
/// Exact rational PAL frame rate denominator (`1_070_460`, ≈ `49.7015 Hz`).
pub const SEGA32X_PAL_FPS_DEN: u32 = MD_PAL_FPS_DEN;

/// Nominal display width (`H40` = 320px; `H32` = 256px).
pub const SEGA32X_DISPLAY_WIDTH: u16 = 320;
/// Nominal display height (`V28` = 224px).
pub const SEGA32X_DISPLAY_HEIGHT: u16 = 224;
/// Maximum display width (`320px`).
pub const SEGA32X_DISPLAY_MAX_WIDTH: u16 = 320;
/// Maximum progressive display height (`240px` for PAL V30 mode, `224px` standard).
pub const SEGA32X_DISPLAY_MAX_HEIGHT: u16 = 240;

/// Shared 32X SH-2 SDRAM size (`256 KiB` at `0x0600_0000..=0x0603_FFFF`).
pub const SEGA32X_SDRAM_BYTES: usize = 256 * 1024;
/// Single 32X SuperVDP framebuffer DRAM bank size (`128 KiB`).
pub const SEGA32X_DRAM_BANK_BYTES: usize = 128 * 1024;
/// Default Rewind stride aligned with `SEGA32X_REWIND_STRIDE_DEFAULT = 2`.
pub const SEGA32X_DEFAULT_REWIND_STRIDE: u8 = 2;

/// Expected byte size of optional BYO 32X 68k Genesis Boot ROM (`32x-g`).
pub const SEGA32X_BOOT_G_BYTES: usize = 256;
/// Expected byte size of optional BYO 32X Master SH-2 Boot ROM (`32x-m`).
pub const SEGA32X_BOOT_M_BYTES: usize = 2_048;
/// Expected byte size of optional BYO 32X Slave SH-2 Boot ROM (`32x-s`).
pub const SEGA32X_BOOT_S_BYTES: usize = 1_024;

/// Media slot IDs aligned 1:1 with `apps/web/src/abi/types.ts::SEGA32X_MEDIA_SLOT`.
pub mod media_slots {
    /// Sega 32X Cartridge ROM (`.32x`, `.md`, `.gen`, `.bin`).
    pub const CARTRIDGE: u8 = 0;
    /// Battery-backed Cartridge Save (SRAM / FRAM / Serial EEPROM: `.srm`, `.sav`, `.eep`, `.ram`).
    pub const SAVE: u8 = 1;
}

/// Optional local BYO Sega 32X Boot ROM firmware slot identifiers aligned with `apps/web`.
pub mod firmware_ids {
    /// 256-byte 68000 Genesis adapter boot ROM (`32x-g`).
    pub const BOOT_G: &str = "32x-g";
    /// 2 KiB Master SH-2 boot ROM (`32x-m`).
    pub const BOOT_M: &str = "32x-m";
    /// 1 KiB Slave SH-2 boot ROM (`32x-s`).
    pub const BOOT_S: &str = "32x-s";
}

/// User-selected Sega 32X region preference (`"auto"`, `"ntsc-u"`, `"ntsc-j"`, `"pal"`).
pub type Sega32xRegion = MdRegionSetting;

/// Resolved active Sega 32X hardware region (`NtscU`, `NtscJ`, `Pal`).
pub type Sega32xEffectiveRegion = MdEffectiveRegion;

/// Active controller pad protocol (`ThreeButton` or `SixButton`).
pub type Sega32xPadMode = MdPadMode;

/// Parse a region string (`"auto"`, `"ntsc-u"`, `"ntsc-j"`, `"pal"`, or numeric `"0".."3"`).
pub fn parse_32x_region(raw: &str) -> Sega32xRegion {
    let trimmed = raw.trim();
    match trimmed {
        "1" => Sega32xRegion::NtscU,
        "2" => Sega32xRegion::NtscJ,
        "3" => Sega32xRegion::Pal,
        "0" => Sega32xRegion::Auto,
        _ => Sega32xRegion::from_slug(trimmed),
    }
}

/// Returns the canonical lowercase slug for a [`Sega32xRegion`].
pub const fn region_slug(region: Sega32xRegion) -> &'static str {
    match region {
        Sega32xRegion::Auto => "auto",
        Sega32xRegion::NtscU => "ntsc-u",
        Sega32xRegion::NtscJ => "ntsc-j",
        Sega32xRegion::Pal => "pal",
    }
}

/// Returns the static [`SystemDescriptor`] for the resolved region (NTSC 59.92 Hz / PAL 49.70 Hz).
#[inline]
pub const fn descriptor_for_region(region: Sega32xEffectiveRegion) -> &'static SystemDescriptor {
    if region.is_pal() {
        &SEGA32X_PAL_DESCRIPTOR
    } else {
        &SEGA32X_DESCRIPTOR
    }
}

/// Sega 32X video options aligned 1:1 with `apps/web/src/abi/types.ts::Sega32xVideoOptions`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Sega32xVideoOptions {
    /// Horizontal composite/dither pseudo-transparency blend pass over composited MD+32X output.
    pub composite_blend: bool,
}

impl Sega32xVideoOptions {
    /// Serializes options to JSON (`{"composite_blend":bool}`).
    pub fn to_json(self) -> String {
        format!("{{\"composite_blend\":{}}}", self.composite_blend)
    }
}

/// Runtime configuration bundle for [`crate::Sega32xMachine`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Sega32xConfig {
    pub region: Sega32xRegion,
    pub pad_mode: Sega32xPadMode,
    pub video_options: Sega32xVideoOptions,
    /// Enables Stage 2A `Sh2WasmJitBackend` when compiled with `wasm-jit` (`false` = fast Stage 1
    /// `DecodedBlockCache` by default; toggled via `set_use_wasm_jit(bool)`).
    pub use_wasm_jit: bool,
}

impl Default for Sega32xConfig {
    fn default() -> Self {
        Self {
            region: Sega32xRegion::Auto,
            pad_mode: Sega32xPadMode::SixButton,
            video_options: Sega32xVideoOptions::default(),
            use_wasm_jit: false,
        }
    }
}

impl Sega32xConfig {
    /// Browser Web Worker default configuration (Stage 1 IR default for ≤ 6.0 ms frame time,
    /// with opt-in Stage 2A `wasm-jit` toggle preserved).
    pub fn for_wasm() -> Self {
        Self {
            use_wasm_jit: false,
            ..Self::default()
        }
    }
}

/// Canonical 12-button Mega Drive / Sega 32X 6-Button Pad layout (`0x0180_0AFF`, `C -> R`).
static SEGA32X_BUTTONS: &[ButtonDescriptor] = &[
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
        bit: button_bits::R.trailing_zeros() as u8,
        id: "c",
        label: "C",
    },
    ButtonDescriptor {
        bit: button_bits::X.trailing_zeros() as u8,
        id: "x",
        label: "X",
    },
    ButtonDescriptor {
        bit: button_bits::Y.trailing_zeros() as u8,
        id: "y",
        label: "Y",
    },
    ButtonDescriptor {
        bit: button_bits::Z.trailing_zeros() as u8,
        id: "z",
        label: "Z",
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

static SEGA32X_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "32X SuperVDP + MD VDP",
    max_width: SEGA32X_DISPLAY_MAX_WIDTH,
    max_height: SEGA32X_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static SEGA32X_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 6-Button Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: SEGA32X_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 6-Button Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: SEGA32X_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Player 3 6-Button Pad (Multitap)",
        kind: InputDeviceKind::Gamepad {
            buttons: SEGA32X_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "Player 4 6-Button Pad (Multitap)",
        kind: InputDeviceKind::Gamepad {
            buttons: SEGA32X_BUTTONS,
            axes: &[],
        },
        required: false,
    },
];

static SEGA32X_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CARTRIDGE,
        name: "32X Cartridge (.32x)",
        extensions: &["32x", "md", "gen", "bin"],
        writable: false,
        required: true,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::SAVE,
        name: "Battery Save (SRAM / EEPROM)",
        extensions: &["srm", "sav", "eep", "ram"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static SEGA32X_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::BOOT_G,
        display_name: "32X 68k Boot ROM (Optional BYO · 256 B)",
        required: false,
        hle_available: true,
        expected_size: Some(SEGA32X_BOOT_G_BYTES as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::BOOT_M,
        display_name: "32X Master SH-2 Boot ROM (Optional BYO · 2 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(SEGA32X_BOOT_M_BYTES as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 2,
        id: firmware_ids::BOOT_S,
        display_name: "32X Slave SH-2 Boot ROM (Optional BYO · 1 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(SEGA32X_BOOT_S_BYTES as u32),
    },
];

/// Authoritative NTSC Sega 32X [`SystemDescriptor`] (`SystemId::Sega32x = 30`, `59.9227 Hz`).
pub static SEGA32X_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Sega32x,
    display_name: "Sega 32X",
    native_fps_num: SEGA32X_NTSC_FPS_NUM,
    native_fps_den: SEGA32X_NTSC_FPS_DEN,
    displays: SEGA32X_DISPLAYS,
    input_ports: SEGA32X_INPUT_PORTS,
    media_slots: SEGA32X_MEDIA_SLOTS,
    firmware_slots: SEGA32X_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: SEGA32X_DEFAULT_REWIND_STRIDE,
};

/// Authoritative PAL Sega 32X [`SystemDescriptor`] (`SystemId::Sega32x = 30`, `49.7015 Hz`).
pub static SEGA32X_PAL_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Sega32x,
    display_name: "Sega 32X",
    native_fps_num: SEGA32X_PAL_FPS_NUM,
    native_fps_den: SEGA32X_PAL_FPS_DEN,
    displays: SEGA32X_DISPLAYS,
    input_ports: SEGA32X_INPUT_PORTS,
    media_slots: SEGA32X_MEDIA_SLOTS,
    firmware_slots: SEGA32X_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: SEGA32X_DEFAULT_REWIND_STRIDE,
};
