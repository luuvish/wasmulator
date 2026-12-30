// SPDX-License-Identifier: MIT
//! Sega Dreamcast hardware timing constants, runtime configuration types, and authoritative
//! [`SystemDescriptor`] variants aligned 100% with `apps/web/src/abi/types.ts` and `mock-core.ts`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, AxisDescriptor, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor,
    InputDeviceKind, InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};
use wasmulator_dc_pvr2::{clamp_internal_scale, DcVideoConfig};

/// Hitachi SH-4 main CPU clock frequency in Hz (`200 MHz`).
pub const DC_CPU_CLOCK_HZ: u32 = 200_000_000;
/// Yamaha AICA native output sample rate (`44,100 Hz`).
pub const DC_AICA_SAMPLE_RATE_HZ: u32 = 44_100;

/// Primary PowerVR2 VGA progressive display dimensions (`640 × 480`).
pub const DC_DISPLAY_WIDTH: u16 = 640;
pub const DC_DISPLAY_HEIGHT: u16 = 480;
/// Secondary VMU monochrome LCD dimensions (`48 × 32` on `display_id = 1`).
pub const DC_VMU_LCD_WIDTH: u16 = 48;
pub const DC_VMU_LCD_HEIGHT: u16 = 32;

/// VGA 480p progressive native frame rate (`60.00 Hz`).
pub const DC_VGA_FPS_NUM: u32 = 60;
pub const DC_VGA_FPS_DEN: u32 = 1;
/// NTSC RGB/Composite native frame rate (`60000 / 1001 ≈ 59.94 Hz`).
pub const DC_NTSC_FPS_NUM: u32 = 60_000;
pub const DC_NTSC_FPS_DEN: u32 = 1_001;
/// PAL RGB/Composite native frame rate (`50.00 Hz`).
pub const DC_PAL_FPS_NUM: u32 = 50;
pub const DC_PAL_FPS_DEN: u32 = 1;

/// Scanlines per frame (VGA / NTSC = `525`, PAL = `625`).
pub const DC_VGA_SCANLINES: u16 = 525;
pub const DC_NTSC_SCANLINES: u16 = 525;
pub const DC_PAL_SCANLINES: u16 = 625;

/// SH-4 CPU cycles per frame at 200 MHz.
pub const DC_VGA_CYCLES_PER_FRAME: u32 = 3_333_333;
pub const DC_NTSC_CYCLES_PER_FRAME: u32 = 3_336_667;
pub const DC_PAL_CYCLES_PER_FRAME: u32 = 4_000_000;

/// Canonical Dreamcast RAM, ROM, Flash, and VMU sizes.
pub const DC_MAIN_RAM_BYTES: usize = 16 * 1024 * 1024; // 16 MiB
pub const DC_VRAM_BYTES: usize = 8 * 1024 * 1024; // 8 MiB
pub const DC_AICA_RAM_BYTES: usize = 2 * 1024 * 1024; // 2 MiB
pub const DC_TOTAL_DIRTY_RAM_BYTES: usize =
    DC_MAIN_RAM_BYTES + DC_VRAM_BYTES + DC_AICA_RAM_BYTES; // 26 MiB
pub const DC_BIOS_BYTES: usize = 2 * 1024 * 1024; // 2 MiB
pub const DC_FLASH_BYTES: usize = 128 * 1024; // 128 KiB
pub const DC_VMU_BYTES: usize = 128 * 1024; // 128 KiB

/// Recommended Rewind snapshot stride for Dreamcast (26 MiB RAM+VRAM+AICA within 64 MiB cap).
pub const DC_DEFAULT_REWIND_STRIDE: u8 = 8;

/// Media slot indices aligned 100% with `apps/web/src/abi/types.ts::DC_MEDIA_SLOT`.
pub mod media_slots {
    pub const DISC: u8 = 0;
    pub const VMU_A1: u8 = 1;
    pub const VMU_B1: u8 = 2;
    pub const VMU_C1: u8 = 3;
    pub const VMU_D1: u8 = 4;
}

/// Optional BYO firmware slot identifiers aligned with `apps/web/src/abi/types.ts::DC_FIRMWARE_KEYS`.
pub mod firmware_ids {
    pub const BIOS: &str = "dc-bios";
    pub const FLASH: &str = "dc-flash";
}

/// Sega Dreamcast region preference (`"auto"`, `"ntsc-u"`, `"ntsc-j"`, `"pal"`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DcRegion {
    #[default]
    Auto,
    NtscU,
    NtscJ,
    Pal,
}

impl DcRegion {
    pub fn parse_str(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("pal") || s.eq_ignore_ascii_case("eu") {
            Self::Pal
        } else if s.eq_ignore_ascii_case("ntsc-j") || s.eq_ignore_ascii_case("jp") {
            Self::NtscJ
        } else if s.eq_ignore_ascii_case("ntsc-u")
            || s.eq_ignore_ascii_case("ntsc")
            || s.eq_ignore_ascii_case("us")
        {
            Self::NtscU
        } else {
            Self::Auto
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::NtscU => "ntsc-u",
            Self::NtscJ => "ntsc-j",
            Self::Pal => "pal",
        }
    }

    /// Encodes Dreamcast Flash/BIOS region code byte (`0 = Japan`, `1 = USA`, `2 = Europe`).
    #[inline]
    pub const fn flash_region_code(self, detected_pal: bool) -> u8 {
        match self {
            Self::NtscJ => 0,
            Self::NtscU => 1,
            Self::Pal => 2,
            Self::Auto => {
                if detected_pal {
                    2
                } else {
                    1
                }
            }
        }
    }
}

/// Dreamcast AV output cable mode (`"vga"`, `"rgb"`, `"composite"`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DcCableKind {
    #[default]
    Vga,
    Rgb,
    Composite,
}

impl DcCableKind {
    pub fn parse_str(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("rgb") {
            Self::Rgb
        } else if s.eq_ignore_ascii_case("composite") {
            Self::Composite
        } else {
            Self::Vga
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vga => "vga",
            Self::Rgb => "rgb",
            Self::Composite => "composite",
        }
    }

    /// SH-4 BSC `PDTRA` bits `9..=8` cable-sense encoding (`0=VGA`, `2=RGB`, `3=Composite`).
    #[inline]
    pub const fn pdtra_bits(self) -> u16 {
        match self {
            Self::Vga => 0x0000,
            Self::Rgb => 0x0200,
            Self::Composite => 0x0300,
        }
    }
}

/// Maple controller sub-slot accessory configuration for ports `A..=D`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DcMapleSlotKind {
    #[default]
    VmuRumble,
    VmuOnly,
    RumbleOnly,
    None,
}

impl DcMapleSlotKind {
    pub fn parse_str(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("vmu-only") {
            Self::VmuOnly
        } else if s.eq_ignore_ascii_case("rumble-only") {
            Self::RumbleOnly
        } else if s.eq_ignore_ascii_case("none") {
            Self::None
        } else {
            Self::VmuRumble
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VmuRumble => "vmu-rumble",
            Self::VmuOnly => "vmu-only",
            Self::RumbleOnly => "rumble-only",
            Self::None => "none",
        }
    }

    #[inline]
    pub const fn has_vmu(self) -> bool {
        matches!(self, Self::VmuRumble | Self::VmuOnly)
    }

    #[inline]
    pub const fn has_rumble(self) -> bool {
        matches!(self, Self::VmuRumble | Self::RumbleOnly)
    }
}

/// Dreamcast PowerVR2 & VMU video options aligned with `apps/web/src/abi/types.ts::DcVideoOptions`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DcVideoOptions {
    /// Internal PowerVR2 3D resolution scaling (`1..=4`).
    pub internal_scale: u8,
    /// Enable WebGPU per-pixel Order-Independent Transparency (`OIT_PREFERRED` flag).
    pub oit_enabled: bool,
    /// Enable 2-volume Modifier Volumes / Shadow volumes.
    pub modifier_volumes: bool,
    /// Optional 16:9 widescreen aspect hack (off by default).
    pub widescreen_16x9: bool,
    /// Present live `48 × 32` VMU LCD on secondary display (`display_id = 1`).
    pub show_vmu_lcd: bool,
}

impl Default for DcVideoOptions {
    fn default() -> Self {
        Self {
            internal_scale: 1,
            oit_enabled: true,
            modifier_volumes: true,
            widescreen_16x9: false,
            show_vmu_lcd: true,
        }
    }
}

impl DcVideoOptions {
    /// Converts into [`DcVideoConfig`] consumed by `wasmulator-dc-pvr2`.
    #[inline]
    pub const fn to_pvr2_video_config(self, cable: DcCableKind) -> DcVideoConfig {
        DcVideoConfig {
            oit_enabled: self.oit_enabled,
            modifier_volumes_enabled: self.modifier_volumes,
            widescreen_16_9: self.widescreen_16x9,
            vga_mode: matches!(cable, DcCableKind::Vga),
            internal_scale: clamp_internal_scale(self.internal_scale),
        }
    }

    /// Serializes options as JSON for `WasmulatorDc::video_options_json()`.
    pub fn to_json_string(self) -> String {
        format!(
            r#"{{"internal_scale":{},"oit_enabled":{},"modifier_volumes":{},"widescreen_16x9":{},"show_vmu_lcd":{}}}"#,
            clamp_internal_scale(self.internal_scale),
            self.oit_enabled,
            self.modifier_volumes,
            self.widescreen_16x9,
            self.show_vmu_lcd
        )
    }
}

/// Complete Sega Dreamcast runtime configuration.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DcConfig {
    pub region: DcRegion,
    pub cable: DcCableKind,
    pub maple_ports: [DcMapleSlotKind; 4],
    pub video: DcVideoOptions,
    /// Enables deterministic software PowerVR2 reference rasterization into VRAM (default `true`).
    pub software_3d_enabled: bool,
    /// Enables Stage 2A `Sh4WasmJitBackend` when compiled with `wasm-jit` (default `false` —
    /// Stage 1 `DecodedBlockCache` runs natively inside WASM without software bytecode overhead;
    /// `set_use_wasm_jit(true)` remains opt-in).
    pub use_wasm_jit: bool,
}

impl Default for DcConfig {
    fn default() -> Self {
        Self {
            region: DcRegion::Auto,
            cable: DcCableKind::Vga,
            maple_ports: [DcMapleSlotKind::VmuRumble; 4],
            video: DcVideoOptions::default(),
            software_3d_enabled: true,
            use_wasm_jit: false,
        }
    }
}

impl DcConfig {
    /// Browser Web Worker default configuration (`use_wasm_jit: false` for fast ≤ 14.0 ms WASM
    /// execution with opt-in toggle preserved).
    pub fn for_wasm() -> Self {
        Self {
            use_wasm_jit: false,
            ..Self::default()
        }
    }
}

const DC_DISPLAYS: &[DisplayDescriptor] = &[
    DisplayDescriptor {
        id: 0,
        label: "PVR2 Video Output",
        max_width: DC_DISPLAY_WIDTH,
        max_height: DC_DISPLAY_HEIGHT,
        par_num: 1,
        par_den: 1,
        aspect_num: 4,
        aspect_den: 3,
        touch_capable: false,
    },
    DisplayDescriptor {
        id: 1,
        label: "VMU LCD (48x32)",
        max_width: DC_VMU_LCD_WIDTH,
        max_height: DC_VMU_LCD_HEIGHT,
        par_num: 1,
        par_den: 1,
        aspect_num: 3,
        aspect_den: 2,
        touch_capable: false,
    },
];

const DC_BUTTONS: &[ButtonDescriptor] = &[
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
        bit: button_bits::L.trailing_zeros() as u8,
        id: "l",
        label: "L Trigger",
    },
    ButtonDescriptor {
        bit: button_bits::R.trailing_zeros() as u8,
        id: "r",
        label: "R Trigger",
    },
    ButtonDescriptor {
        bit: button_bits::START.trailing_zeros() as u8,
        id: "start",
        label: "Start",
    },
];

const DC_AXES: &[AxisDescriptor] = &[
    AxisDescriptor {
        index: 0,
        id: "lx",
        label: "Analog Stick X",
        default_deadzone_pct: 10,
    },
    AxisDescriptor {
        index: 1,
        id: "ly",
        label: "Analog Stick Y",
        default_deadzone_pct: 10,
    },
    AxisDescriptor {
        index: 4,
        id: "lt",
        label: "Analog L Trigger",
        default_deadzone_pct: 5,
    },
    AxisDescriptor {
        index: 5,
        id: "rt",
        label: "Analog R Trigger",
        default_deadzone_pct: 5,
    },
];

const DC_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 Maple Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: DC_BUTTONS,
            axes: DC_AXES,
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 Maple Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: DC_BUTTONS,
            axes: DC_AXES,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Player 3 Maple Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: DC_BUTTONS,
            axes: DC_AXES,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "Player 4 Maple Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: DC_BUTTONS,
            axes: DC_AXES,
        },
        required: false,
    },
];

const DC_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::DISC,
        name: "GD-ROM Disc / SH-4 ELF",
        extensions: &[".gdi", ".chd", ".cdi", ".elf", ".bin"],
        writable: false,
        required: true,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::VMU_A1,
        name: "VMU Port A1 (128 KiB)",
        extensions: &[".vmu", ".vms", ".dci", ".bin"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::VMU_B1,
        name: "VMU Port B1 (128 KiB)",
        extensions: &[".vmu", ".vms", ".dci", ".bin"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::VMU_C1,
        name: "VMU Port C1 (128 KiB)",
        extensions: &[".vmu", ".vms", ".dci", ".bin"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::VMU_D1,
        name: "VMU Port D1 (128 KiB)",
        extensions: &[".vmu", ".vms", ".dci", ".bin"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
];

const DC_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::BIOS,
        display_name: "Dreamcast BIOS ROM (Optional BYO 2 MiB)",
        required: false,
        hle_available: true,
        expected_size: Some(DC_BIOS_BYTES as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::FLASH,
        display_name: "Dreamcast Flash ROM (Optional BYO 128 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(DC_FLASH_BYTES as u32),
    },
];

/// Authoritative Sega Dreamcast [`SystemDescriptor`] (VGA 60.00 Hz default).
pub static DC_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Dc,
    display_name: "Sega Dreamcast (DC)",
    native_fps_num: DC_VGA_FPS_NUM,
    native_fps_den: DC_VGA_FPS_DEN,
    displays: DC_DISPLAYS,
    input_ports: DC_INPUT_PORTS,
    media_slots: DC_MEDIA_SLOTS,
    firmware_slots: DC_FIRMWARE_SLOTS,
    supports_gpu_3d: true,
    supports_save_state: true,
    default_rewind_stride: DC_DEFAULT_REWIND_STRIDE,
};

/// Authoritative Sega Dreamcast [`SystemDescriptor`] for NTSC RGB/Composite (`59.94 Hz`).
pub static DC_NTSC_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Dc,
    display_name: "Sega Dreamcast (DC)",
    native_fps_num: DC_NTSC_FPS_NUM,
    native_fps_den: DC_NTSC_FPS_DEN,
    displays: DC_DISPLAYS,
    input_ports: DC_INPUT_PORTS,
    media_slots: DC_MEDIA_SLOTS,
    firmware_slots: DC_FIRMWARE_SLOTS,
    supports_gpu_3d: true,
    supports_save_state: true,
    default_rewind_stride: DC_DEFAULT_REWIND_STRIDE,
};

/// Authoritative Sega Dreamcast [`SystemDescriptor`] for PAL RGB/Composite (`50.00 Hz`).
pub static DC_PAL_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Dc,
    display_name: "Sega Dreamcast (DC)",
    native_fps_num: DC_PAL_FPS_NUM,
    native_fps_den: DC_PAL_FPS_DEN,
    displays: DC_DISPLAYS,
    input_ports: DC_INPUT_PORTS,
    media_slots: DC_MEDIA_SLOTS,
    firmware_slots: DC_FIRMWARE_SLOTS,
    supports_gpu_3d: true,
    supports_save_state: true,
    default_rewind_stride: DC_DEFAULT_REWIND_STRIDE,
};
