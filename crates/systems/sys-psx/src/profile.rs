// SPDX-License-Identifier: MIT
//! PS1 / PSX timing constants, runtime configuration ([`PsxConfig`], [`PsxRegion`],
//! [`PsxVideoOptions`], [`PsxControllerMode`]), and authoritative [`SystemDescriptor`]s
//! ([`PSX_DESCRIPTOR`] / [`PSX_PAL_DESCRIPTOR`]).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, AxisDescriptor, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor,
    InputDeviceKind, InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// PS1 MIPS I R3000A master CPU clock (`33.8688 MHz`).
pub const PSX_CPU_CLOCK_HZ: u32 = 33_868_800;

/// NTSC exact rational frame rate numerator (`60_000 / 1_001 ≈ 59.94006 Hz`).
pub const PSX_NTSC_FPS_NUM: u32 = 60_000;
/// NTSC exact rational frame rate denominator (`1_001`).
pub const PSX_NTSC_FPS_DEN: u32 = 1_001;

/// PAL exact rational frame rate numerator (`50 / 1 = 50.00 Hz`).
pub const PSX_PAL_FPS_NUM: u32 = 50;
/// PAL exact rational frame rate denominator (`1`).
pub const PSX_PAL_FPS_DEN: u32 = 1;

/// NTSC total scanlines per frame (`263`, active `0..240`, VBlank `240..263`).
pub const PSX_NTSC_SCANLINES: u16 = 263;
/// PAL total scanlines per frame (`314`, active `0..288`, VBlank `288..314`).
pub const PSX_PAL_SCANLINES: u16 = 314;

/// CPU cycles per NTSC scanline (`33_868_800 / (59.94006 * 263) ≈ 2148`).
pub const PSX_NTSC_CYCLES_PER_SCANLINE: u32 = 2_148;
/// CPU cycles per PAL scanline (`33_868_800 / (50.0 * 314) ≈ 2157`).
pub const PSX_PAL_CYCLES_PER_SCANLINE: u32 = 2_157;

/// Total CPU cycles per NTSC frame (`263 × 2148 = 564_924`).
pub const PSX_NTSC_CYCLES_PER_FRAME: u32 =
    (PSX_NTSC_SCANLINES as u32) * PSX_NTSC_CYCLES_PER_SCANLINE;
/// Total CPU cycles per PAL frame (`314 × 2157 = 677_298`).
pub const PSX_PAL_CYCLES_PER_FRAME: u32 = (PSX_PAL_SCANLINES as u32) * PSX_PAL_CYCLES_PER_SCANLINE;

/// Native PS1 SPU audio sample rate (`44,100 Hz`).
pub const PSX_AUDIO_SAMPLE_RATE_HZ: u32 = 44_100;
/// Exact native PS1 SPU audio sample rate as `f64` for `DrcResampler`.
pub const PSX_AUDIO_SAMPLE_RATE_HZ_EXACT: f64 = 44_100.0;

/// CPU cycles per SPU 44.1 kHz sample (`33_868_800 / 44_100 = 768` exact!).
pub const PSX_CYCLES_PER_AUDIO_SAMPLE: u32 = 768;

/// Default progressive 1× display width (`320`).
pub const PSX_DEFAULT_WIDTH: u16 = 320;
/// Default progressive 1× display height (`240`).
pub const PSX_DEFAULT_HEIGHT: u16 = 240;
/// Maximum interlaced display width (`640`).
pub const PSX_MAX_WIDTH: u16 = 640;
/// Maximum interlaced display height (`480`).
pub const PSX_MAX_HEIGHT: u16 = 480;

/// Main RAM size (`2 MiB`).
pub const PSX_MAIN_RAM_BYTES: usize = 2 * 1024 * 1024;
/// Scratchpad fast SRAM size (`1 KiB`).
pub const PSX_SCRATCHPAD_BYTES: usize = 1024;
/// Optional BYO PSX BIOS ROM exact size (`512 KiB`).
pub const PSX_BIOS_BYTES: usize = 512 * 1024;
/// Standard PSX Memory Card exact size (`128 KiB` = `1024` frames × `128` bytes).
pub const PSX_MEMORY_CARD_BYTES: usize = 128 * 1024;

/// Minimum allowed hardware 3D internal resolution scale factor (`1×`).
pub const PSX_MIN_3D_SCALE: u8 = 1;
/// Maximum allowed hardware 3D internal resolution scale factor (`4×`).
pub const PSX_MAX_3D_SCALE: u8 = 4;

/// Media slot IDs matching [`PSX_DESCRIPTOR`] and `apps/web::PSX_MEDIA_SLOT`.
pub mod media_slots {
    /// Slot 0: Optical CD-ROM disc (`.cue`, `.bin`, `.iso`, `.chd`, `.m3u`) or `PS-X EXE`.
    pub const DISC: u8 = 0;
    /// Slot 1: Writable `128 KiB` Memory Card 1 (`mc0`).
    pub const MC0: u8 = 1;
    /// Slot 2: Writable `128 KiB` Memory Card 2 (`mc1`).
    pub const MC1: u8 = 2;
}

/// Optional BYO firmware slot IDs matching [`PSX_DESCRIPTOR`] and `apps/web::PSX_FIRMWARE_KEYS`.
pub mod firmware_ids {
    pub const BIOS: &str = "psx-bios";
}

/// Video timing region selection (auto-detected from disc header or forced NTSC/PAL).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PsxRegion {
    #[default]
    Auto,
    Ntsc,
    Pal,
}

impl PsxRegion {
    /// Parses a region selector string (`"auto"`, `"ntsc"`, `"pal"`, case-insensitive).
    pub fn parse_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "ntsc" | "ntsc-u" | "ntsc-j" | "us" | "jp" | "60hz" => Self::Ntsc,
            "pal" | "eu" | "europe" | "50hz" => Self::Pal,
            _ => Self::Auto,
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

    /// Resolves whether PAL timing (`50 Hz`) is active given disc auto-detection `detected_pal`.
    #[inline]
    pub const fn is_pal(self, detected_pal: bool) -> bool {
        match self {
            Self::Auto => detected_pal,
            Self::Ntsc => false,
            Self::Pal => true,
        }
    }
}

/// PS1 controller mode reported over SIO0.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PsxControllerMode {
    /// Standard PS1 Digital Pad (`0x41`).
    Digital,
    /// PS1 DualShock Analog + Rumble Controller (`0x73` + config `0x43`/`0x44`/`0x4D`).
    #[default]
    DualShock,
}

impl PsxControllerMode {
    pub fn parse_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "digital" | "standard" | "pad" => Self::Digital,
            _ => Self::DualShock,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Digital => "digital",
            Self::DualShock => "dualshock",
        }
    }
}

/// Hardware 3D / presentation video options aligned with `apps/web::PsxVideoOptions`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PsxVideoOptions {
    /// Internal `SHADER_PSX_3D` resolution scale factor (`1..=4`).
    pub resolution_scale: u8,
    /// Enable PGXP sub-pixel perspective-correct vertices from COP2 GTE.
    pub pgxp_enabled: bool,
    /// Enable PS1 4×4 Bayer dithering when outputting 15-bit color.
    pub dithering: bool,
    /// Bypass 15-bit RGB555 quantization for 24-bit True Color hardware output.
    pub true_color_24: bool,
    /// Enable Bob deinterlacing (`true`) vs Weave (`false`) for 480i/576i interlaced modes.
    pub deinterlace_bob: bool,
}

impl Default for PsxVideoOptions {
    fn default() -> Self {
        Self {
            resolution_scale: 1,
            pgxp_enabled: true,
            dithering: true,
            true_color_24: false,
            deinterlace_bob: false,
        }
    }
}

impl PsxVideoOptions {
    #[inline]
    pub const fn clamped(mut self) -> Self {
        self.resolution_scale = clamp_3d_scale(self.resolution_scale);
        self
    }

    /// Serializes options to JSON matching `apps/web/src/abi/wasm-loader.ts::video_options_json`.
    pub fn to_json_string(self) -> String {
        let deinterlace = if self.deinterlace_bob { "bob" } else { "weave" };
        format!(
            "{{\"resolution_scale\":{},\"pgxp_enabled\":{},\"dithering\":{},\"true_color_24\":{},\"deinterlace_bob\":{},\"deinterlace\":\"{}\"}}",
            clamp_3d_scale(self.resolution_scale),
            self.pgxp_enabled,
            self.dithering,
            self.true_color_24,
            self.deinterlace_bob,
            deinterlace
        )
    }
}

/// Clamps an internal 3D scale factor cleanly to `1..=4`.
#[inline]
pub const fn clamp_3d_scale(scale: u8) -> u8 {
    if scale < PSX_MIN_3D_SCALE {
        PSX_MIN_3D_SCALE
    } else if scale > PSX_MAX_3D_SCALE {
        PSX_MAX_3D_SCALE
    } else {
        scale
    }
}

/// Complete PS1 / PSX machine configuration (guest-serializable).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PsxConfig {
    pub region: PsxRegion,
    pub video: PsxVideoOptions,
    pub controller_mode: PsxControllerMode,
    /// Enables software 2D/3D rasterization into the 2D `VideoSink` (default `true` for CLI/TUI/PNG;
    /// `false` in Web where WebGPU/WebGL2 executes `WGP1` `SHADER_PSX_3D` at `1×–4×`).
    pub software_3d_enabled: bool,
}

impl Default for PsxConfig {
    fn default() -> Self {
        Self {
            region: PsxRegion::Auto,
            video: PsxVideoOptions::default(),
            controller_mode: PsxControllerMode::DualShock,
            software_3d_enabled: true,
        }
    }
}

impl PsxConfig {
    /// Browser Web Worker preset (`WasmulatorPsx`): hardware `WGP1` `SHADER_PSX_3D` enabled,
    /// software 3D rasterization skipped during `run_frame` to stay well inside the ≤ 10 ms budget.
    pub const fn for_wasm() -> Self {
        Self {
            region: PsxRegion::Auto,
            video: PsxVideoOptions {
                resolution_scale: 1,
                pgxp_enabled: true,
                dithering: true,
                true_color_24: false,
                deinterlace_bob: false,
            },
            controller_mode: PsxControllerMode::DualShock,
            software_3d_enabled: false,
        }
    }

    #[inline]
    pub const fn with_region(mut self, region: PsxRegion) -> Self {
        self.region = region;
        self
    }

    #[inline]
    pub const fn with_video(mut self, video: PsxVideoOptions) -> Self {
        self.video = video.clamped();
        self
    }

    #[inline]
    pub const fn with_controller_mode(mut self, mode: PsxControllerMode) -> Self {
        self.controller_mode = mode;
        self
    }

    #[inline]
    pub const fn with_software_3d_enabled(mut self, enabled: bool) -> Self {
        self.software_3d_enabled = enabled;
        self
    }
}

static PSX_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "CRT Display",
    max_width: PSX_MAX_WIDTH,
    max_height: PSX_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static PSX_PAD_BUTTONS: &[ButtonDescriptor] = &[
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
        bit: button_bits::Y.trailing_zeros() as u8,
        id: "n",
        label: "N",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "s",
        label: "S",
    },
    ButtonDescriptor {
        bit: button_bits::A.trailing_zeros() as u8,
        id: "e",
        label: "E",
    },
    ButtonDescriptor {
        bit: button_bits::X.trailing_zeros() as u8,
        id: "w",
        label: "W",
    },
    ButtonDescriptor {
        bit: button_bits::L.trailing_zeros() as u8,
        id: "l1",
        label: "L1",
    },
    ButtonDescriptor {
        bit: button_bits::R.trailing_zeros() as u8,
        id: "r1",
        label: "R1",
    },
    ButtonDescriptor {
        bit: button_bits::L2.trailing_zeros() as u8,
        id: "l2",
        label: "L2",
    },
    ButtonDescriptor {
        bit: button_bits::R2.trailing_zeros() as u8,
        id: "r2",
        label: "R2",
    },
    ButtonDescriptor {
        bit: button_bits::L3.trailing_zeros() as u8,
        id: "l3",
        label: "L3",
    },
    ButtonDescriptor {
        bit: button_bits::R3.trailing_zeros() as u8,
        id: "r3",
        label: "R3",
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
];

static PSX_PAD_AXES: &[AxisDescriptor] = &[
    AxisDescriptor {
        index: 0,
        id: "lx",
        label: "Left Stick X",
        default_deadzone_pct: 15,
    },
    AxisDescriptor {
        index: 1,
        id: "ly",
        label: "Left Stick Y",
        default_deadzone_pct: 15,
    },
    AxisDescriptor {
        index: 2,
        id: "rx",
        label: "Right Stick X",
        default_deadzone_pct: 15,
    },
    AxisDescriptor {
        index: 3,
        id: "ry",
        label: "Right Stick Y",
        default_deadzone_pct: 15,
    },
];

static PSX_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 DualShock",
        kind: InputDeviceKind::Gamepad {
            buttons: PSX_PAD_BUTTONS,
            axes: PSX_PAD_AXES,
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 DualShock",
        kind: InputDeviceKind::Gamepad {
            buttons: PSX_PAD_BUTTONS,
            axes: PSX_PAD_AXES,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Player 3 DualShock",
        kind: InputDeviceKind::Gamepad {
            buttons: PSX_PAD_BUTTONS,
            axes: PSX_PAD_AXES,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "Player 4 DualShock",
        kind: InputDeviceKind::Gamepad {
            buttons: PSX_PAD_BUTTONS,
            axes: PSX_PAD_AXES,
        },
        required: false,
    },
];

static PSX_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::DISC,
        name: "CD-ROM Disc / PS-X EXE",
        extensions: &[
            ".cue", ".bin", ".iso", ".chd", ".exe", ".psexe", ".psx", ".m3u",
        ],
        writable: false,
        required: true,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::MC0,
        name: "Memory Card 1 (mc0)",
        extensions: &[".mcr", ".mcd", ".mc0"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::MC1,
        name: "Memory Card 2 (mc1)",
        extensions: &[".mcr", ".mcd", ".mc1"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
];

static PSX_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[FirmwareSlotDescriptor {
    slot_id: 0,
    id: firmware_ids::BIOS,
    display_name: "PSX BIOS (Optional BYO · 512 KiB)",
    required: false,
    hle_available: true,
    expected_size: Some(PSX_BIOS_BYTES as u32),
}];

/// Authoritative NTSC [`SystemDescriptor`] for PlayStation 1 / PSX (`SystemId::Psx = 8`).
pub static PSX_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Psx,
    display_name: "PSX",
    native_fps_num: PSX_NTSC_FPS_NUM,
    native_fps_den: PSX_NTSC_FPS_DEN,
    displays: PSX_DISPLAYS,
    input_ports: PSX_INPUT_PORTS,
    media_slots: PSX_MEDIA_SLOTS,
    firmware_slots: PSX_FIRMWARE_SLOTS,
    supports_gpu_3d: true,
    supports_save_state: true,
    default_rewind_stride: 6,
};

/// Authoritative PAL [`SystemDescriptor`] (`50.00 Hz`) for PAL PSX discs / forced PAL mode.
pub static PSX_PAL_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Psx,
    display_name: "PSX",
    native_fps_num: PSX_PAL_FPS_NUM,
    native_fps_den: PSX_PAL_FPS_DEN,
    displays: PSX_DISPLAYS,
    input_ports: PSX_INPUT_PORTS,
    media_slots: PSX_MEDIA_SLOTS,
    firmware_slots: PSX_FIRMWARE_SLOTS,
    supports_gpu_3d: true,
    supports_save_state: true,
    default_rewind_stride: 6,
};
