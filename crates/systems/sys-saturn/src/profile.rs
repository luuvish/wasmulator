// SPDX-License-Identifier: MIT
//! Sega Saturn hardware timing constants, runtime configuration types, and authoritative
//! [`SystemDescriptor`] variants aligned 100% with `apps/web/src/abi/types.ts`,
//! `apps/web/src/abi/mock-core.ts`, and `apps/web/src/worker/saturn-control.ts`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, AxisDescriptor, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor,
    InputDeviceKind, InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};
use wasmulator_saturn_vdp::{clamp_internal_scale, DeinterlaceMode, SaturnVideoConfig};

/// Dual Hitachi SH-2 clock frequency in 352px dot-clock mode (`28.63636 MHz`, `CKCHG352`).
pub const SATURN_CPU_CLOCK_352_HZ: u32 = 28_636_360;
/// Dual Hitachi SH-2 clock frequency in 320px dot-clock mode (`26.8741 MHz`, `CKCHG320`).
pub const SATURN_CPU_CLOCK_320_HZ: u32 = 26_874_100;
/// SCU DSP clock frequency (`14.31818 MHz`, half of 352px SH-2 clock).
pub const SATURN_SCU_DSP_CLOCK_HZ: u32 = 14_318_180;
/// Motorola 68EC000 sound CPU clock frequency (`11.2896 MHz = 44,100 * 256`).
pub const SATURN_M68K_CLOCK_HZ: u32 = 11_289_600;
/// Yamaha YMF292-F SCSP native output sample rate (`44,100 Hz`).
pub const SATURN_SCSP_SAMPLE_RATE_HZ: u32 = 44_100;

/// Default progressive display dimensions (`320 × 224`).
pub const SATURN_DISPLAY_WIDTH: u16 = 320;
pub const SATURN_DISPLAY_HEIGHT: u16 = 224;
/// Maximum VDP2 hi-res double-density interlaced display dimensions (`704 × 512`).
pub const SATURN_DISPLAY_MAX_WIDTH: u16 = 704;
pub const SATURN_DISPLAY_MAX_HEIGHT: u16 = 512;

/// NTSC native refresh rate (`60000 / 1001 ≈ 59.94 Hz`).
pub const SATURN_NTSC_FPS_NUM: u32 = 60_000;
pub const SATURN_NTSC_FPS_DEN: u32 = 1_001;
/// PAL native refresh rate (`50.00 Hz`).
pub const SATURN_PAL_FPS_NUM: u32 = 50;
pub const SATURN_PAL_FPS_DEN: u32 = 1;

/// Scanlines per frame (NTSC = `263`, PAL = `313`).
pub const SATURN_NTSC_SCANLINES: u16 = 263;
pub const SATURN_PAL_SCANLINES: u16 = 313;

/// SH-2 CPU cycles per frame by clock mode and TV standard.
pub const SATURN_NTSC_CYCLES_352: u32 = 477_750;
pub const SATURN_NTSC_CYCLES_320: u32 = 448_350;
pub const SATURN_PAL_CYCLES_352: u32 = 572_727;
pub const SATURN_PAL_CYCLES_320: u32 = 537_482;

/// Canonical Sega Saturn RAM, ROM, and Backup memory sizes.
pub const SATURN_WRAM_H_BYTES: usize = 1024 * 1024; // 1 MiB Work RAM High (0x0600_0000)
pub const SATURN_WRAM_L_BYTES: usize = 1024 * 1024; // 1 MiB Work RAM Low  (0x0020_0000)
pub const SATURN_BIOS_BYTES: usize = 512 * 1024; // 512 KiB System BIOS ROM
pub const SATURN_BUP_INT_BYTES: usize = 32 * 1024; // 32 KiB Internal Backup RAM
pub const SATURN_CART_RAM_1M_BYTES: usize = 1024 * 1024; // 1 MiB Extended RAM Cart
pub const SATURN_CART_RAM_4M_BYTES: usize = 4 * 1024 * 1024; // 4 MiB Extended RAM Cart
pub const SATURN_BUP_CART_512K_BYTES: usize = 512 * 1024; // 512 KiB Cartridge Backup RAM
pub const SATURN_BUP_CART_4M_BYTES: usize = 4 * 1024 * 1024; // 4 MiB Cartridge Backup RAM

/// Recommended Rewind snapshot stride for Sega Saturn (`6..=10`).
pub const SATURN_DEFAULT_REWIND_STRIDE: u8 = 8;

/// Locked 13-button Saturn digital bitmask (`0x00C0_0BFF`, aligned with `#476`):
/// `UP..RIGHT` (0..3), `A/B/X/Y` (4..7), `L` (8), `R` (9), `START` (11), `C -> C_RIGHT` (22), `Z` (23).
pub const SATURN_BUTTON_BITMASK: u32 = button_bits::UP
    | button_bits::DOWN
    | button_bits::LEFT
    | button_bits::RIGHT
    | button_bits::A
    | button_bits::B
    | button_bits::X
    | button_bits::Y
    | button_bits::L
    | button_bits::R
    | button_bits::START
    | button_bits::C_RIGHT
    | button_bits::Z;

const _: () = assert!(SATURN_BUTTON_BITMASK == 0x00C0_0BFF);

/// Media slot indices aligned 100% with `apps/web/src/abi/types.ts::SATURN_MEDIA_SLOT`.
pub mod media_slots {
    pub const DISC: u8 = 0;
    pub const BUP_INTERNAL: u8 = 1;
    pub const BUP_CART: u8 = 2;
}

/// Optional BYO firmware slot identifiers aligned with `apps/web/src/abi/types.ts::SATURN_FIRMWARE_KEYS`.
pub mod firmware_ids {
    pub const BIOS: &str = "saturn-bios";
}

/// Active SH-2 dot-clock speed (`CKCHG352` vs `CKCHG320`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SaturnClockSpeed {
    /// 352px dot clock (`28.63636 MHz`).
    #[default]
    Clk352,
    /// 320px dot clock (`26.8741 MHz`).
    Clk320,
}

impl SaturnClockSpeed {
    #[inline]
    pub const fn cpu_clock_hz(self) -> u32 {
        match self {
            Self::Clk352 => SATURN_CPU_CLOCK_352_HZ,
            Self::Clk320 => SATURN_CPU_CLOCK_320_HZ,
        }
    }

    #[inline]
    pub const fn cycles_per_frame(self, is_pal: bool) -> u32 {
        match (self, is_pal) {
            (Self::Clk352, false) => SATURN_NTSC_CYCLES_352,
            (Self::Clk320, false) => SATURN_NTSC_CYCLES_320,
            (Self::Clk352, true) => SATURN_PAL_CYCLES_352,
            (Self::Clk320, true) => SATURN_PAL_CYCLES_320,
        }
    }
}

/// Sega Saturn region preference (`"auto"`, `"ntsc-j"`, `"ntsc-u"`, `"pal"`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SaturnRegion {
    #[default]
    Auto,
    NtscJ,
    NtscU,
    Pal,
}

impl SaturnRegion {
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
            Self::NtscJ => "ntsc-j",
            Self::NtscU => "ntsc-u",
            Self::Pal => "pal",
        }
    }

    /// Resolves SMPC `OREG[9]` area code nibble (`0x1 = Japan`, `0x4 = North America`, `0xC = Europe PAL`).
    #[inline]
    pub const fn smpc_area_code(self, detected_region: Option<SaturnRegion>) -> u8 {
        match self {
            Self::NtscJ => 0x1,
            Self::NtscU => 0x4,
            Self::Pal => 0xC,
            Self::Auto => match detected_region {
                Some(Self::NtscJ) => 0x1,
                Some(Self::Pal) => 0xC,
                _ => 0x4,
            },
        }
    }

    #[inline]
    pub const fn is_pal(self, detected_region: Option<SaturnRegion>) -> bool {
        match self {
            Self::Pal => true,
            Self::NtscJ | Self::NtscU => false,
            Self::Auto => matches!(detected_region, Some(Self::Pal)),
        }
    }
}

/// Sega Saturn Expansion Cartridge Slot selection aligned with `apps/web/src/abi/types.ts::SaturnCartSlot`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SaturnCartSlot {
    #[default]
    Auto,
    None,
    Ram1M,
    Ram4M,
    Bup512K,
    Bup4M,
    Rom,
}

impl SaturnCartSlot {
    pub fn parse_str(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("none") {
            Self::None
        } else if s.eq_ignore_ascii_case("ram-1m") || s.eq_ignore_ascii_case("ram1m") {
            Self::Ram1M
        } else if s.eq_ignore_ascii_case("ram-4m") || s.eq_ignore_ascii_case("ram4m") {
            Self::Ram4M
        } else if s.eq_ignore_ascii_case("bup-512k") || s.eq_ignore_ascii_case("bup512k") {
            Self::Bup512K
        } else if s.eq_ignore_ascii_case("bup-4m") || s.eq_ignore_ascii_case("bup4m") {
            Self::Bup4M
        } else if s.eq_ignore_ascii_case("rom") {
            Self::Rom
        } else {
            Self::Auto
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
            Self::Ram1M => "ram-1m",
            Self::Ram4M => "ram-4m",
            Self::Bup512K => "bup-512k",
            Self::Bup4M => "bup-4m",
            Self::Rom => "rom",
        }
    }

    /// Recommended Rewind snapshot stride aligned with `apps/web/src/worker/saturn-control.ts`.
    #[inline]
    pub const fn recommended_rewind_stride(self) -> u8 {
        match self {
            Self::Ram4M => 10,
            Self::None | Self::Bup512K | Self::Bup4M | Self::Rom => 6,
            Self::Auto | Self::Ram1M => SATURN_DEFAULT_REWIND_STRIDE,
        }
    }

    /// Sega Saturn cartridge identification byte returned at `0x04FF_FFFF`.
    #[inline]
    pub const fn hardware_id(self) -> u8 {
        match self {
            Self::Ram1M => 0x5A,
            Self::Ram4M => 0x5C,
            Self::Bup512K => 0x21,
            Self::Bup4M => 0x24,
            Self::Auto | Self::None | Self::Rom => 0xFF,
        }
    }
}

/// Sega Saturn controller mode (`"standard-6btn"` vs `"3d-pad"`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SaturnPadMode {
    #[default]
    Standard6Btn,
    Pad3D,
}

impl SaturnPadMode {
    pub fn parse_str(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("3d-pad")
            || s.eq_ignore_ascii_case("3d")
            || s.eq_ignore_ascii_case("analog")
        {
            Self::Pad3D
        } else {
            Self::Standard6Btn
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard6Btn => "standard-6btn",
            Self::Pad3D => "3d-pad",
        }
    }
}

/// Sega Saturn video presentation options aligned with `apps/web/src/abi/types.ts::SaturnVideoOptions`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaturnVideoOptions {
    /// Internal VDP1 quad/3D resolution scaling (`1..=4`).
    pub internal_scale: u8,
    /// When `false`, VDP1 mesh sprites render with authentic checkerboard dither; when `true`, smooth 50% alpha.
    pub mesh_smooth_alpha: bool,
    /// Deinterlacing mode (`false` = `"weave"` default, `true` = `"bob"`).
    pub deinterlace_bob: bool,
}

impl Default for SaturnVideoOptions {
    fn default() -> Self {
        Self {
            internal_scale: 1,
            mesh_smooth_alpha: false,
            deinterlace_bob: false,
        }
    }
}

impl SaturnVideoOptions {
    /// Converts into [`SaturnVideoConfig`] consumed by `wasmulator-saturn-vdp`.
    #[inline]
    pub const fn to_vdp_video_config(self) -> SaturnVideoConfig {
        SaturnVideoConfig {
            internal_scale: clamp_internal_scale(self.internal_scale),
            mesh_smooth_alpha: self.mesh_smooth_alpha,
            deinterlace: if self.deinterlace_bob {
                DeinterlaceMode::Bob
            } else {
                DeinterlaceMode::Weave
            },
        }
    }

    /// Serializes options as JSON for `WasmulatorSaturn::video_options_json()`.
    pub fn to_json_string(self) -> String {
        let deint = if self.deinterlace_bob { "bob" } else { "weave" };
        format!(
            r#"{{"internal_scale":{},"mesh_smooth_alpha":{},"deinterlace":"{}","deinterlace_bob":{}}}"#,
            clamp_internal_scale(self.internal_scale),
            self.mesh_smooth_alpha,
            deint,
            self.deinterlace_bob
        )
    }
}

/// Complete Sega Saturn runtime configuration aligned with `apps/web/src/abi/types.ts::SaturnRuntimeConfig`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaturnConfig {
    pub region: SaturnRegion,
    pub cart_slot: SaturnCartSlot,
    pub pad_mode: SaturnPadMode,
    pub video: SaturnVideoOptions,
    /// Enables Stage 2A `Sh2WasmJitBackend` when compiled with `wasm-jit` (`false` default so
    /// Stage 1 `DecodedBlockCache` runs natively inside WASM; opt-in via `set_use_wasm_jit(true)`).
    pub use_wasm_jit: bool,
}

impl Default for SaturnConfig {
    fn default() -> Self {
        Self {
            region: SaturnRegion::Auto,
            cart_slot: SaturnCartSlot::Auto,
            pad_mode: SaturnPadMode::Standard6Btn,
            video: SaturnVideoOptions::default(),
            use_wasm_jit: false,
        }
    }
}

impl SaturnConfig {
    /// Browser Web Worker default configuration (`WasmulatorSaturn`).
    pub fn for_wasm() -> Self {
        Self {
            use_wasm_jit: false,
            ..Self::default()
        }
    }
}

const SATURN_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "VDP1 / VDP2 Output",
    max_width: SATURN_DISPLAY_MAX_WIDTH,
    max_height: SATURN_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

/// Locked 13-button Saturn pad descriptors (`0x00C0_0BFF` per `#476`).
const SATURN_BUTTONS: &[ButtonDescriptor] = &[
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
        bit: button_bits::C_RIGHT.trailing_zeros() as u8,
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
        bit: button_bits::L.trailing_zeros() as u8,
        id: "l",
        label: "L Shoulder",
    },
    ButtonDescriptor {
        bit: button_bits::R.trailing_zeros() as u8,
        id: "r",
        label: "R Shoulder",
    },
    ButtonDescriptor {
        bit: button_bits::START.trailing_zeros() as u8,
        id: "start",
        label: "Start",
    },
];

/// Saturn 3D Control Pad analog axes (`LX`, `LY`, `LT`, `RT` inside 128B `InputFrame::pad_axes`).
const SATURN_AXES: &[AxisDescriptor] = &[
    AxisDescriptor {
        index: 0,
        id: "lx",
        label: "3D Stick X",
        default_deadzone_pct: 10,
    },
    AxisDescriptor {
        index: 1,
        id: "ly",
        label: "3D Stick Y",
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

const SATURN_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 Saturn Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: SATURN_BUTTONS,
            axes: SATURN_AXES,
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 Saturn Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: SATURN_BUTTONS,
            axes: SATURN_AXES,
        },
        required: false,
    },
];

const SATURN_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::DISC,
        name: "CD-ROM Disc (.cue/.chd/.iso)",
        extensions: &[".cue", ".chd", ".iso", ".bin", ".elf", ".m3u"],
        writable: false,
        required: true,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::BUP_INTERNAL,
        name: "Internal Backup RAM (32 KiB)",
        extensions: &[".bup", ".sav"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::BUP_CART,
        name: "Cartridge Backup RAM (512 KiB / 4 MiB)",
        extensions: &[".bup", ".sav"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
];

const SATURN_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[FirmwareSlotDescriptor {
    slot_id: 0,
    id: firmware_ids::BIOS,
    display_name: "Sega Saturn BIOS (Optional BYO · 512 KiB)",
    required: false,
    hle_available: true,
    expected_size: Some(SATURN_BIOS_BYTES as u32),
}];

/// Authoritative Sega Saturn [`SystemDescriptor`] (NTSC `59.94 Hz` default).
pub static SATURN_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Saturn,
    display_name: "Sega Saturn",
    native_fps_num: SATURN_NTSC_FPS_NUM,
    native_fps_den: SATURN_NTSC_FPS_DEN,
    displays: SATURN_DISPLAYS,
    input_ports: SATURN_INPUT_PORTS,
    media_slots: SATURN_MEDIA_SLOTS,
    firmware_slots: SATURN_FIRMWARE_SLOTS,
    supports_gpu_3d: true,
    supports_save_state: true,
    default_rewind_stride: SATURN_DEFAULT_REWIND_STRIDE,
};

/// Authoritative Sega Saturn [`SystemDescriptor`] for PAL (`50.00 Hz`).
pub static SATURN_PAL_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Saturn,
    display_name: "Sega Saturn",
    native_fps_num: SATURN_PAL_FPS_NUM,
    native_fps_den: SATURN_PAL_FPS_DEN,
    displays: SATURN_DISPLAYS,
    input_ports: SATURN_INPUT_PORTS,
    media_slots: SATURN_MEDIA_SLOTS,
    firmware_slots: SATURN_FIRMWARE_SLOTS,
    supports_gpu_3d: true,
    supports_save_state: true,
    default_rewind_stride: SATURN_DEFAULT_REWIND_STRIDE,
};
