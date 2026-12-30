// SPDX-License-Identifier: MIT
//! Nintendo 64 hardware timing constants, runtime configuration types, and authoritative
//! [`SystemDescriptor`] variants aligned 100% with `apps/web/src/abi/types.ts` and `mock-core.ts`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, AxisDescriptor, ButtonDescriptor, DisplayDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};
use wasmulator_n64_rcp::{clamp_internal_scale, N64VideoConfig, RspMode};

/// NEC VR4300i PClock frequency in Hz (`93.75 MHz`).
pub const N64_CPU_CLOCK_HZ: u32 = 93_750_000;
/// Reality Coprocessor (RCP: RSP + RDP) clock frequency in Hz (`62.5 MHz`).
pub const N64_RCP_CLOCK_HZ: u32 = 62_500_000;
/// NTSC Video Interface (VI) master clock used for AI DAC rate division (`48.681812 MHz`).
pub const N64_VI_CLOCK_NTSC: u32 = 48_681_812;
/// PAL Video Interface (VI) master clock used for AI DAC rate division (`49.656530 MHz`).
pub const N64_VI_CLOCK_PAL: u32 = 49_656_530;

/// NTSC native frame rate (`60000 / 1001 ≈ 59.94006 Hz`).
pub const N64_NTSC_FPS_NUM: u32 = 60_000;
pub const N64_NTSC_FPS_DEN: u32 = 1_001;
/// PAL native frame rate (`50.00 Hz`).
pub const N64_PAL_FPS_NUM: u32 = 50;
pub const N64_PAL_FPS_DEN: u32 = 1;

/// NTSC total scanlines per field (`262`; `VI_V_CURRENT` counts 525 half-lines `0..524`).
pub const N64_NTSC_SCANLINES: u16 = 262;
/// PAL total scanlines per field (`312`; `VI_V_CURRENT` counts 625 half-lines `0..624`).
pub const N64_PAL_SCANLINES: u16 = 312;

/// VR4300i CPU cycles per NTSC frame (`93_750_000 * 1001 / 60_000 = 1_564_062`).
pub const N64_NTSC_CYCLES_PER_FRAME: u32 = 1_564_062;
/// VR4300i CPU cycles per PAL frame (`93_750_000 / 50 = 1_875_000`).
pub const N64_PAL_CYCLES_PER_FRAME: u32 = 1_875_000;

/// Default base and maximum VI display dimensions.
pub const N64_DISPLAY_BASE_WIDTH: u16 = 320;
pub const N64_DISPLAY_BASE_HEIGHT: u16 = 240;
pub const N64_DISPLAY_MAX_WIDTH: u16 = 640;
pub const N64_DISPLAY_MAX_HEIGHT: u16 = 480;

/// Standard (`4 MiB`) and Expansion Pak (`8 MiB`) RDRAM sizes.
pub const N64_RDRAM_4MB: usize = 4 * 1024 * 1024;
pub const N64_RDRAM_8MB: usize = 8 * 1024 * 1024;

/// Canonical save media sizes in bytes.
pub const N64_EEPROM_4K_BYTES: usize = 512;
pub const N64_EEPROM_16K_BYTES: usize = 2048;
pub const N64_SRAM_SIZE_BYTES: usize = 32 * 1024;
pub const N64_FLASHRAM_SIZE_BYTES: usize = 128 * 1024;
pub const N64_MEMPAK_SIZE_BYTES: usize = 32 * 1024;

/// Recommended Rewind snapshot stride for 4 MiB vs 8 MiB RDRAM.
pub const N64_REWIND_STRIDE_4MB: u8 = 6;
pub const N64_REWIND_STRIDE_8MB: u8 = 8;

/// Media slot indices aligned 100% with `apps/web/src/abi/types.ts::N64_MEDIA_SLOT`.
pub mod media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const SAVE: u8 = 1;
    pub const MEMPAK1: u8 = 2;
    pub const MEMPAK2: u8 = 3;
    pub const MEMPAK3: u8 = 4;
    pub const MEMPAK4: u8 = 5;
}

/// Nintendo 64 region timing preference.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum N64Region {
    #[default]
    Auto,
    Ntsc,
    Pal,
}

impl N64Region {
    pub fn parse_str(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("pal") {
            Self::Pal
        } else if s.eq_ignore_ascii_case("ntsc") {
            Self::Ntsc
        } else {
            Self::Auto
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ntsc => "ntsc",
            Self::Pal => "pal",
        }
    }
}

/// RDP presentation mode forwarded via `WGP1` `BindPipeline(ShaderPipelineId::N64Rdp, flags)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum N64RdpMode {
    /// WebGPU Compute Parallel LLE RDP preferred (`BindPipeline` bit 0 = 1).
    #[default]
    WebGpuLle,
    /// High-resolution HLE `SHADER_N64_RDP` / WebGL2 vertex-fragment path (`BindPipeline` bit 0 = 0).
    Hle,
}

impl N64RdpMode {
    pub fn parse_str(raw: &str) -> Self {
        if raw.trim().eq_ignore_ascii_case("hle") {
            Self::Hle
        } else {
            Self::WebGpuLle
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WebGpuLle => "webgpu-lle",
            Self::Hle => "hle",
        }
    }
}

/// Parse RSP execution mode (`"hle"` vs `"lle"` default).
pub fn parse_rsp_mode(raw: &str) -> RspMode {
    if raw.trim().eq_ignore_ascii_case("hle") {
        RspMode::Hle
    } else {
        RspMode::Lle
    }
}

/// Per-controller accessory Pak inserted in Joybus ports `0..4`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum N64PakKind {
    None,
    #[default]
    Mempak,
    Rumble,
}

impl N64PakKind {
    pub fn parse_str(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("none") {
            Self::None
        } else if s.eq_ignore_ascii_case("rumble") {
            Self::Rumble
        } else {
            Self::Mempak
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Mempak => "mempak",
            Self::Rumble => "rumble",
        }
    }
}

/// Detected or configured cartridge persistent save storage hardware.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum N64SaveType {
    None,
    Eeprom4k,
    #[default]
    Eeprom16k,
    Sram32k,
    FlashRam128k,
}

/// Video & VI post-processing options aligned with `apps/web/src/abi/types.ts::N64VideoOptions`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct N64VideoOptions {
    /// Internal resolution scale (`1..=4`).
    pub internal_scale: u8,
    /// RDP execution mode (`WebGpuLle` default vs `Hle`).
    pub rdp_mode: N64RdpMode,
    /// VI anti-aliasing & divot filter.
    pub vi_aa_divot: bool,
    /// VI hardware gamma correction curve.
    pub vi_gamma: bool,
    /// Optional 16:9 widescreen aspect hack (off by default).
    pub widescreen_16x9: bool,
}

impl Default for N64VideoOptions {
    fn default() -> Self {
        Self {
            internal_scale: 1,
            rdp_mode: N64RdpMode::WebGpuLle,
            vi_aa_divot: true,
            vi_gamma: true,
            widescreen_16x9: false,
        }
    }
}

impl N64VideoOptions {
    /// Converts to [`N64VideoConfig`] consumed by `wasmulator-n64-rcp`'s `WGP1` emitter.
    #[inline]
    pub const fn to_rcp_video_config(self, vi_height: u16) -> N64VideoConfig {
        N64VideoConfig {
            prefer_compute_lle: matches!(self.rdp_mode, N64RdpMode::WebGpuLle),
            vi_aa_divot: self.vi_aa_divot,
            vi_gamma: self.vi_gamma,
            widescreen_16_9: self.widescreen_16x9,
            internal_scale: clamp_internal_scale(self.internal_scale),
            vi_height: if vi_height == 0 {
                N64_DISPLAY_BASE_HEIGHT
            } else {
                vi_height
            },
        }
    }

    /// Serializes options as JSON for `WasmulatorN64::video_options_json()`.
    pub fn to_json_string(self) -> String {
        format!(
            r#"{{"internal_scale":{},"rdp_mode":"{}","vi_aa_divot":{},"vi_gamma":{},"widescreen_16x9":{}}}"#,
            clamp_internal_scale(self.internal_scale),
            self.rdp_mode.as_str(),
            self.vi_aa_divot,
            self.vi_gamma,
            self.widescreen_16x9
        )
    }
}

/// Complete Nintendo 64 machine runtime configuration.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct N64Config {
    pub region: N64Region,
    pub rsp_mode: RspMode,
    /// `true` = 8 MiB Expansion Pak RDRAM (default); `false` = 4 MiB standard RDRAM.
    pub expansion_pak: bool,
    pub controller_paks: [N64PakKind; 4],
    pub video: N64VideoOptions,
    /// Enables deterministic software LLE RDP rasterization into RDRAM (default `true`).
    pub software_rdp_enabled: bool,
    /// Enables Stage 2A `Vr4300WasmJitBackend` when compiled with `wasm-jit` (default `false` —
    /// Stage 1 `DecodedBlockCache` runs natively inside WASM without `EmbeddedWasmRunner`
    /// software bytecode interpretation; `set_use_wasm_jit(true)` remains opt-in for testing).
    pub use_wasm_jit: bool,
}

impl Default for N64Config {
    fn default() -> Self {
        Self {
            region: N64Region::Auto,
            rsp_mode: RspMode::Lle,
            expansion_pak: true,
            controller_paks: [N64PakKind::Mempak; 4],
            video: N64VideoOptions::default(),
            software_rdp_enabled: true,
            use_wasm_jit: false,
        }
    }
}

impl N64Config {
    /// Browser Web Worker default configuration (uses fast Stage 1 IR cache by default rather
    /// than software `EmbeddedWasmRunner`; `set_use_wasm_jit(true)` remains opt-in).
    pub fn for_wasm() -> Self {
        Self {
            use_wasm_jit: false,
            ..Self::default()
        }
    }

    #[inline]
    pub const fn rdram_bytes(self) -> usize {
        if self.expansion_pak {
            N64_RDRAM_8MB
        } else {
            N64_RDRAM_4MB
        }
    }

    #[inline]
    pub const fn recommended_rewind_stride(self) -> u8 {
        if self.expansion_pak {
            N64_REWIND_STRIDE_8MB
        } else {
            N64_REWIND_STRIDE_4MB
        }
    }
}

const N64_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "VI Display",
    max_width: N64_DISPLAY_MAX_WIDTH,
    max_height: N64_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

const N64_BUTTONS: &[ButtonDescriptor] = &[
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
        bit: button_bits::Z.trailing_zeros() as u8,
        id: "z",
        label: "Z",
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
        bit: button_bits::START.trailing_zeros() as u8,
        id: "start",
        label: "Start",
    },
    ButtonDescriptor {
        bit: button_bits::C_UP.trailing_zeros() as u8,
        id: "c_up",
        label: "C-Up",
    },
    ButtonDescriptor {
        bit: button_bits::C_DOWN.trailing_zeros() as u8,
        id: "c_down",
        label: "C-Down",
    },
    ButtonDescriptor {
        bit: button_bits::C_LEFT.trailing_zeros() as u8,
        id: "c_left",
        label: "C-Left",
    },
    ButtonDescriptor {
        bit: button_bits::C_RIGHT.trailing_zeros() as u8,
        id: "c_right",
        label: "C-Right",
    },
];

const N64_AXES: &[AxisDescriptor] = &[
    AxisDescriptor {
        index: 0,
        id: "lx",
        label: "Control Stick X",
        default_deadzone_pct: 15,
    },
    AxisDescriptor {
        index: 1,
        id: "ly",
        label: "Control Stick Y",
        default_deadzone_pct: 15,
    },
];

const N64_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 N64 Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: N64_BUTTONS,
            axes: N64_AXES,
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 N64 Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: N64_BUTTONS,
            axes: N64_AXES,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Player 3 N64 Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: N64_BUTTONS,
            axes: N64_AXES,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "Player 4 N64 Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: N64_BUTTONS,
            axes: N64_AXES,
        },
        required: false,
    },
];

const N64_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CARTRIDGE,
        name: "Cartridge (.z64/.n64/.v64)",
        extensions: &[".z64", ".n64", ".v64"],
        writable: false,
        required: true,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::SAVE,
        name: "Cartridge Save (EEPROM / SRAM / FlashRAM)",
        extensions: &[".eep", ".sra", ".fla", ".sav"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::MEMPAK1,
        name: "Controller Pak P1 (32 KiB)",
        extensions: &[".mpk"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::MEMPAK2,
        name: "Controller Pak P2 (32 KiB)",
        extensions: &[".mpk"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::MEMPAK3,
        name: "Controller Pak P3 (32 KiB)",
        extensions: &[".mpk"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::MEMPAK4,
        name: "Controller Pak P4 (32 KiB)",
        extensions: &[".mpk"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
];

/// Authoritative N64 NTSC 8 MiB Expansion Pak descriptor (default).
pub static N64_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::N64,
    display_name: "Nintendo 64",
    native_fps_num: N64_NTSC_FPS_NUM,
    native_fps_den: N64_NTSC_FPS_DEN,
    displays: N64_DISPLAYS,
    input_ports: N64_INPUT_PORTS,
    media_slots: N64_MEDIA_SLOTS,
    firmware_slots: &[],
    supports_gpu_3d: true,
    supports_save_state: true,
    default_rewind_stride: N64_REWIND_STRIDE_8MB,
};

/// Authoritative N64 NTSC 4 MiB standard descriptor.
pub static N64_NTSC_4MB_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    default_rewind_stride: N64_REWIND_STRIDE_4MB,
    ..N64_DESCRIPTOR
};

/// Authoritative N64 PAL 8 MiB Expansion Pak descriptor (`50.00 Hz`).
pub static N64_PAL_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    native_fps_num: N64_PAL_FPS_NUM,
    native_fps_den: N64_PAL_FPS_DEN,
    default_rewind_stride: N64_REWIND_STRIDE_8MB,
    ..N64_DESCRIPTOR
};

/// Authoritative N64 PAL 4 MiB standard descriptor (`50.00 Hz`).
pub static N64_PAL_4MB_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    native_fps_num: N64_PAL_FPS_NUM,
    native_fps_den: N64_PAL_FPS_DEN,
    default_rewind_stride: N64_REWIND_STRIDE_4MB,
    ..N64_DESCRIPTOR
};
