// SPDX-License-Identifier: MIT
//! Commodore Amiga 500 (OCS/ECS MC68000) & Amiga 1200 (AGA MC68020) hardware profiles,
//! PAL/NTSC timing constants, RAM/video/audio/input configuration, media & optional BYO
//! Kickstart firmware slots, and authoritative [`SystemDescriptor`] metadata locked 1:1
//! with `apps/web` and `tests/suites/amiga.toml`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, KeyboardLayout, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// Standard LoRes PAL display dimensions (`320 × 256`).
pub const AMIGA_DISPLAY_WIDTH: u16 = 320;
pub const AMIGA_DISPLAY_HEIGHT: u16 = 256;
/// Standard LoRes NTSC display height (`200`).
pub const AMIGA_DISPLAY_NTSC_HEIGHT: u16 = 200;
/// Maximum HiRes Interlaced framebuffer dimensions (`640 × 512`).
pub const AMIGA_DISPLAY_MAX_WIDTH: u16 = 640;
pub const AMIGA_DISPLAY_MAX_HEIGHT: u16 = 512;

/// Amiga PAL refresh rate (`50.00 Hz`, `312`/`313` lines).
pub const AMIGA_PAL_FPS_NUM: u32 = 50;
pub const AMIGA_PAL_FPS_DEN: u32 = 1;

/// Amiga NTSC refresh rate (`59.94 Hz` = `60000 / 1001`, `262`/`263` lines).
pub const AMIGA_NTSC_FPS_NUM: u32 = 60_000;
pub const AMIGA_NTSC_FPS_DEN: u32 = 1_001;

/// PAL color clock (CCK = `28.37516 MHz / 8` = `3.546895 MHz`).
pub const AMIGA_PAL_CCK_HZ: u32 = 3_546_895;
/// NTSC color clock (CCK = `28.63636 MHz / 8` = `3.579545 MHz`).
pub const AMIGA_NTSC_CCK_HZ: u32 = 3_579_545;

/// Amiga 500 MC68000 CPU clock (`2 × CCK`).
pub const AMIGA_A500_PAL_CPU_HZ: u32 = 7_093_790;
pub const AMIGA_A500_NTSC_CPU_HZ: u32 = 7_159_090;

/// Amiga 1200 MC68020 CPU clock (`4 × CCK`).
pub const AMIGA_A1200_PAL_CPU_HZ: u32 = 14_187_580;
pub const AMIGA_A1200_NTSC_CPU_HZ: u32 = 14_318_180;

/// Color clocks per raster scanline (`227` CCK nominal).
pub const AMIGA_CCK_PER_LINE: u32 = 227;

/// Total scanlines per frame (PAL `312` short / `313` long; NTSC `262` short / `263` long).
pub const AMIGA_PAL_LINES_SHORT: u16 = 312;
pub const AMIGA_PAL_LINES_LONG: u16 = 313;
pub const AMIGA_NTSC_LINES_SHORT: u16 = 262;
pub const AMIGA_NTSC_LINES_LONG: u16 = 263;

/// Standard Amiga `.adf` floppy disk image sizes.
pub const AMIGA_ADF_DD_BYTES: usize = 80 * 2 * 11 * 512; // 901_120 (880 KiB)
pub const AMIGA_ADF_HD_BYTES: usize = 80 * 2 * 22 * 512; // 1_802_240 (1.76 MiB)

/// Supported BYO Kickstart ROM sizes (`256 KiB` KS 1.x, `512 KiB` KS 2.x/3.x).
pub const AMIGA_KICKSTART_256K: usize = 256 * 1024;
pub const AMIGA_KICKSTART_512K: usize = 512 * 1024;

/// Maximum memory region byte capacities (aligned with `AmigaCheatDecoder` in `cheat_p20.rs`).
pub const AMIGA_MAX_CHIP_RAM_BYTES: usize = 2 * 1024 * 1024;
pub const AMIGA_MAX_SLOW_RAM_BYTES: usize = 512 * 1024;
pub const AMIGA_MAX_FAST_RAM_BYTES: usize = 8 * 1024 * 1024;

/// Physical bus base addresses.
pub const AMIGA_CHIP_RAM_BASE: u32 = 0x0000_0000;
pub const AMIGA_FAST_RAM_BASE: u32 = 0x0020_0000;
pub const AMIGA_SLOW_RAM_BASE: u32 = 0x00C0_0000;
pub const AMIGA_KICKSTART_BASE: u32 = 0x00F8_0000;

/// Media slot IDs locked 1:1 with `apps/web/src/abi/types.ts` (`AMIGA_MEDIA_SLOT`).
pub mod media_slots {
    /// Floppy Drive `DF0:` (writable 880 KiB DD / 1.76 MiB HD `.adf`).
    pub const DF0: u8 = 0;
    /// Floppy Drive `DF1:` (writable `.adf`).
    pub const DF1: u8 = 1;
    /// Floppy Drive `DF2:` (writable `.adf`).
    pub const DF2: u8 = 2;
    /// Floppy Drive `DF3:` (writable `.adf`).
    pub const DF3: u8 = 3;
    /// Hard Disk Drive `HDF0:` (A1200 Gayle IDE / Autoconfig `.hdf` behind `CowBlockStorage`).
    pub const HDF0: u8 = 4;
}

/// Optional BYO firmware slot keys locked 1:1 with `apps/web/src/abi/types.ts`.
pub mod firmware_ids {
    /// Optional local BYO Kickstart ROM (`256 KiB` or `512 KiB`).
    pub const KICKSTART: &str = "amiga-kickstart";
}

/// Amiga hardware model profile (`a500` vs `a1200`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AmigaModel {
    /// Commodore Amiga 500 (OCS/ECS, MC68000 @ 7.09/7.16 MHz, 512K-2M Chip + 0/512K Slow + 0-8M Fast).
    #[default]
    Amiga500,
    /// Commodore Amiga 1200 (AGA, MC68020 @ 14.19/14.32 MHz, 2M 32-bit Chip + 0-8M Fast, Gayle IDE).
    Amiga1200,
}

impl AmigaModel {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Amiga500 => "a500",
            Self::Amiga1200 => "a1200",
        }
    }

    pub fn from_slug(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("a1200")
            || s.eq_ignore_ascii_case("amiga1200")
            || s.eq_ignore_ascii_case("1200")
            || s.eq_ignore_ascii_case("aga")
        {
            Some(Self::Amiga1200)
        } else if s.eq_ignore_ascii_case("a500")
            || s.eq_ignore_ascii_case("amiga500")
            || s.eq_ignore_ascii_case("500")
            || s.eq_ignore_ascii_case("ocs")
            || s.eq_ignore_ascii_case("ecs")
        {
            Some(Self::Amiga500)
        } else {
            None
        }
    }

    #[inline]
    pub const fn is_aga(self) -> bool {
        matches!(self, Self::Amiga1200)
    }

    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Amiga500 => "Commodore Amiga 500 (OCS/ECS · 68000)",
            Self::Amiga1200 => "Commodore Amiga 1200 (AGA · 68020)",
        }
    }

    #[inline]
    pub const fn default_chip_ram_kb(self) -> u16 {
        match self {
            Self::Amiga500 => 512,
            Self::Amiga1200 => 2048,
        }
    }

    #[inline]
    pub const fn default_slow_ram_kb(self) -> u16 {
        match self {
            Self::Amiga500 => 512,
            Self::Amiga1200 => 0,
        }
    }

    #[inline]
    pub const fn default_fast_ram_mb(self) -> u8 {
        match self {
            Self::Amiga500 => 0,
            Self::Amiga1200 => 4,
        }
    }

    #[inline]
    pub const fn cpu_cycles_per_cck(self) -> u32 {
        match self {
            Self::Amiga500 => 2,
            Self::Amiga1200 => 4,
        }
    }

    #[inline]
    pub const fn cpu_clock_hz(self, region: AmigaRegion) -> u32 {
        match (self, region) {
            (Self::Amiga500, AmigaRegion::Pal) => AMIGA_A500_PAL_CPU_HZ,
            (Self::Amiga500, AmigaRegion::Ntsc) => AMIGA_A500_NTSC_CPU_HZ,
            (Self::Amiga1200, AmigaRegion::Pal) => AMIGA_A1200_PAL_CPU_HZ,
            (Self::Amiga1200, AmigaRegion::Ntsc) => AMIGA_A1200_NTSC_CPU_HZ,
        }
    }
}

/// Video timing standard (`pal` 50.00 Hz vs `ntsc` 59.94 Hz).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AmigaRegion {
    #[default]
    Pal,
    Ntsc,
}

impl AmigaRegion {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Pal => "pal",
            Self::Ntsc => "ntsc",
        }
    }

    pub fn from_slug(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("ntsc") || s.eq_ignore_ascii_case("us") {
            Self::Ntsc
        } else {
            Self::Pal
        }
    }

    #[inline]
    pub const fn cck_hz(self) -> u32 {
        match self {
            Self::Pal => AMIGA_PAL_CCK_HZ,
            Self::Ntsc => AMIGA_NTSC_CCK_HZ,
        }
    }

    #[inline]
    pub const fn lines_per_frame(self, long_frame: bool) -> u16 {
        match (self, long_frame) {
            (Self::Pal, false) => AMIGA_PAL_LINES_SHORT,
            (Self::Pal, true) => AMIGA_PAL_LINES_LONG,
            (Self::Ntsc, false) => AMIGA_NTSC_LINES_SHORT,
            (Self::Ntsc, true) => AMIGA_NTSC_LINES_LONG,
        }
    }

    #[inline]
    pub const fn visible_lores_height(self) -> u16 {
        match self {
            Self::Pal => AMIGA_DISPLAY_HEIGHT,
            Self::Ntsc => AMIGA_DISPLAY_NTSC_HEIGHT,
        }
    }

    #[inline]
    pub const fn vblank_frequency_hz(self) -> u8 {
        match self {
            Self::Pal => 50,
            Self::Ntsc => 60,
        }
    }
}

/// Deinterlacing strategy for interlaced (`LACE`) display modes.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AmigaDeinterlaceMode {
    #[default]
    Weave,
    Bob,
}

impl AmigaDeinterlaceMode {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Weave => "weave",
            Self::Bob => "bob",
        }
    }

    pub fn from_slug(raw: &str) -> Self {
        if raw.trim().eq_ignore_ascii_case("bob") {
            Self::Bob
        } else {
            Self::Weave
        }
    }

    #[inline]
    pub const fn from_bob(bob: bool) -> Self {
        if bob {
            Self::Bob
        } else {
            Self::Weave
        }
    }

    #[inline]
    pub const fn is_bob(self) -> bool {
        matches!(self, Self::Bob)
    }
}

/// Switchable A500 RC / Power-LED audio low-pass filter mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AmigaAudioFilterMode {
    /// Tracks guest `CIAA PRA bit 1` (power LED bright -> 3.3 kHz LED filter ON; dim -> OFF).
    #[default]
    Auto,
    /// Forces the A500 LED low-pass filter ON regardless of `CIAA PRA bit 1`.
    On,
    /// Forces the A500 LED low-pass filter OFF (crisp unattenuated output).
    Off,
}

impl AmigaAudioFilterMode {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    pub fn from_slug(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("on") {
            Self::On
        } else if s.eq_ignore_ascii_case("off") {
            Self::Off
        } else {
            Self::Auto
        }
    }
}

/// Normalizes Chip RAM KiB (`512 | 1024 | 2048`; always `2048` on `Amiga1200`).
#[inline]
pub const fn normalize_chip_ram_kb(model: AmigaModel, kb: u16) -> u16 {
    if matches!(model, AmigaModel::Amiga1200) {
        return 2048;
    }
    match kb {
        512 | 1024 | 2048 => kb,
        _ => 512,
    }
}

/// Normalizes Slow RAM KiB (`0 | 512`; always `0` on `Amiga1200`).
#[inline]
pub const fn normalize_slow_ram_kb(model: AmigaModel, kb: u16) -> u16 {
    if matches!(model, AmigaModel::Amiga1200) {
        return 0;
    }
    match kb {
        0 | 512 => kb,
        _ => 512,
    }
}

/// Normalizes Zorro II Fast RAM MiB (`0 | 2 | 4 | 8`).
#[inline]
pub const fn normalize_fast_ram_mb(model: AmigaModel, mb: u8) -> u8 {
    match mb {
        0 | 2 | 4 | 8 => mb,
        _ => model.default_fast_ram_mb(),
    }
}

/// Complete runtime configuration for [`crate::AmigaMachine`], aligned 1:1 with `apps/web` & `amiga.toml`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmigaConfig {
    pub model: AmigaModel,
    pub region: AmigaRegion,
    pub chip_ram_kb: u16,
    pub slow_ram_kb: u16,
    pub fast_ram_mb: u8,
    pub deinterlace: AmigaDeinterlaceMode,
    pub audio_filter: AmigaAudioFilterMode,
    pub stereo_separation: u8,
    pub floppy_turbo: bool,
    pub cd32_pad: bool,
}

impl Default for AmigaConfig {
    fn default() -> Self {
        Self::for_model(AmigaModel::Amiga500)
    }
}

impl AmigaConfig {
    /// Canonical default configuration for `Amiga500` or `Amiga1200`.
    pub const fn for_model(model: AmigaModel) -> Self {
        Self {
            model,
            region: AmigaRegion::Pal,
            chip_ram_kb: model.default_chip_ram_kb(),
            slow_ram_kb: model.default_slow_ram_kb(),
            fast_ram_mb: model.default_fast_ram_mb(),
            deinterlace: AmigaDeinterlaceMode::Weave,
            audio_filter: AmigaAudioFilterMode::Auto,
            stereo_separation: 70,
            floppy_turbo: false,
            cd32_pad: false,
        }
    }

    /// Clamps and normalizes every field to legal Amiga hardware bounds.
    pub const fn normalized(self) -> Self {
        Self {
            model: self.model,
            region: self.region,
            chip_ram_kb: normalize_chip_ram_kb(self.model, self.chip_ram_kb),
            slow_ram_kb: normalize_slow_ram_kb(self.model, self.slow_ram_kb),
            fast_ram_mb: normalize_fast_ram_mb(self.model, self.fast_ram_mb),
            deinterlace: self.deinterlace,
            audio_filter: self.audio_filter,
            stereo_separation: if self.stereo_separation > 100 {
                100
            } else {
                self.stereo_separation
            },
            floppy_turbo: self.floppy_turbo,
            cd32_pad: self.cd32_pad,
        }
    }

    #[inline]
    pub const fn chip_ram_bytes(self) -> usize {
        (normalize_chip_ram_kb(self.model, self.chip_ram_kb) as usize) * 1024
    }

    #[inline]
    pub const fn slow_ram_bytes(self) -> usize {
        (normalize_slow_ram_kb(self.model, self.slow_ram_kb) as usize) * 1024
    }

    #[inline]
    pub const fn fast_ram_bytes(self) -> usize {
        (normalize_fast_ram_mb(self.model, self.fast_ram_mb) as usize) * 1024 * 1024
    }

    /// Returns whether switching from `self` to `other` requires a hardware reconfiguration & reset.
    #[inline]
    pub const fn hardware_differs(self, other: Self) -> bool {
        let a = self.normalized();
        let b = other.normalized();
        (a.model as u8) != (b.model as u8)
            || (a.region as u8) != (b.region as u8)
            || a.chip_ram_kb != b.chip_ram_kb
            || a.slow_ram_kb != b.slow_ram_kb
            || a.fast_ram_mb != b.fast_ram_mb
    }

    /// Recommended Adaptive Dirty-Page Rewind stride (`1..=4` on A500, `4..=6` on A1200) matching
    /// `apps/web/src/worker/amiga-control.ts::recommendedAmigaRewindStride`.
    pub const fn recommended_rewind_stride(self) -> u8 {
        let norm = self.normalized();
        let total_kb = (norm.chip_ram_kb as u32)
            + (norm.slow_ram_kb as u32)
            + (norm.fast_ram_mb as u32) * 1024;
        match norm.model {
            AmigaModel::Amiga1200 => {
                if total_kb >= 8 * 1024 {
                    6
                } else if total_kb >= 4 * 1024 {
                    5
                } else {
                    4
                }
            }
            AmigaModel::Amiga500 => {
                if total_kb >= 6 * 1024 {
                    4
                } else if total_kb >= 3 * 1024 {
                    3
                } else if total_kb > 1024 {
                    2
                } else {
                    1
                }
            }
        }
    }

    /// Returns the authoritative static [`SystemDescriptor`] for this model + region.
    #[inline]
    pub const fn descriptor(self) -> &'static SystemDescriptor {
        match (self.model, self.region) {
            (AmigaModel::Amiga500, AmigaRegion::Pal) => &AMIGA_A500_PAL_DESCRIPTOR,
            (AmigaModel::Amiga500, AmigaRegion::Ntsc) => &AMIGA_A500_NTSC_DESCRIPTOR,
            (AmigaModel::Amiga1200, AmigaRegion::Pal) => &AMIGA_A1200_PAL_DESCRIPTOR,
            (AmigaModel::Amiga1200, AmigaRegion::Ntsc) => &AMIGA_A1200_NTSC_DESCRIPTOR,
        }
    }
}

// =============================================================================
// Static SystemDescriptor Tables (1:1 parity with `apps/web/src/abi/mock-core.ts`)
// =============================================================================

static AMIGA_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "Denise / Lisa (OCS / ECS / AGA)",
    max_width: AMIGA_DISPLAY_MAX_WIDTH,
    max_height: AMIGA_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static AMIGA_PAD_BUTTONS: &[ButtonDescriptor] = &[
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
        label: "Fire / Red",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "b",
        label: "Fire 2 / Blue",
    },
    ButtonDescriptor {
        bit: button_bits::X.trailing_zeros() as u8,
        id: "x",
        label: "CD32 Green",
    },
    ButtonDescriptor {
        bit: button_bits::Y.trailing_zeros() as u8,
        id: "y",
        label: "CD32 Yellow",
    },
    ButtonDescriptor {
        bit: button_bits::L.trailing_zeros() as u8,
        id: "l",
        label: "CD32 Reverse (L)",
    },
    ButtonDescriptor {
        bit: button_bits::R.trailing_zeros() as u8,
        id: "r",
        label: "CD32 Forward (R)",
    },
    ButtonDescriptor {
        bit: button_bits::START.trailing_zeros() as u8,
        id: "start",
        label: "CD32 Play / Pause",
    },
];

static AMIGA_KEYBOARD_LAYOUTS: &[KeyboardLayout] = &[KeyboardLayout::Intl, KeyboardLayout::Jis];

static AMIGA_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Port 1 Joystick / CD32 7-Button Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: AMIGA_PAD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Port 0 / Player 2 Joystick",
        kind: InputDeviceKind::Gamepad {
            buttons: AMIGA_PAD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Amiga CIAA Keyboard",
        kind: InputDeviceKind::KeyboardMatrix {
            rows: 13,
            cols: 8,
            layouts: AMIGA_KEYBOARD_LAYOUTS,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "Amiga 3-Button Quadrature Bus Mouse (Port 0)",
        kind: InputDeviceKind::Pointer {
            display_id: 0,
            relative: true,
            buttons: 3,
        },
        required: false,
    },
];

static AMIGA_ADF_EXTS: &[&str] = &[".adf"];
static AMIGA_HDF_EXTS: &[&str] = &[".hdf"];

static AMIGA_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::DF0,
        name: "Floppy Drive DF0: (.adf)",
        extensions: AMIGA_ADF_EXTS,
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::DF1,
        name: "Floppy Drive DF1: (.adf)",
        extensions: AMIGA_ADF_EXTS,
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::DF2,
        name: "Floppy Drive DF2: (.adf)",
        extensions: AMIGA_ADF_EXTS,
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::DF3,
        name: "Floppy Drive DF3: (.adf)",
        extensions: AMIGA_ADF_EXTS,
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::HDF0,
        name: "Hard Disk HDF0: (.hdf CoW WCOV)",
        extensions: AMIGA_HDF_EXTS,
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static AMIGA_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[FirmwareSlotDescriptor {
    slot_id: 0,
    id: firmware_ids::KICKSTART,
    display_name: "Amiga Kickstart ROM (Optional BYO · 256/512 KiB)",
    required: false,
    hle_available: true,
    expected_size: Some(AMIGA_KICKSTART_512K as u32),
}];

pub static AMIGA_A500_PAL_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Amiga,
    display_name: "Commodore Amiga 500 (OCS/ECS · 68000)",
    native_fps_num: AMIGA_PAL_FPS_NUM,
    native_fps_den: AMIGA_PAL_FPS_DEN,
    displays: AMIGA_DISPLAYS,
    input_ports: AMIGA_INPUT_PORTS,
    media_slots: AMIGA_MEDIA_SLOTS,
    firmware_slots: AMIGA_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

pub static AMIGA_A500_NTSC_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Amiga,
    display_name: "Commodore Amiga 500 (OCS/ECS · 68000)",
    native_fps_num: AMIGA_NTSC_FPS_NUM,
    native_fps_den: AMIGA_NTSC_FPS_DEN,
    displays: AMIGA_DISPLAYS,
    input_ports: AMIGA_INPUT_PORTS,
    media_slots: AMIGA_MEDIA_SLOTS,
    firmware_slots: AMIGA_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

pub static AMIGA_A1200_PAL_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Amiga,
    display_name: "Commodore Amiga 1200 (AGA · 68020)",
    native_fps_num: AMIGA_PAL_FPS_NUM,
    native_fps_den: AMIGA_PAL_FPS_DEN,
    displays: AMIGA_DISPLAYS,
    input_ports: AMIGA_INPUT_PORTS,
    media_slots: AMIGA_MEDIA_SLOTS,
    firmware_slots: AMIGA_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 5,
};

pub static AMIGA_A1200_NTSC_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Amiga,
    display_name: "Commodore Amiga 1200 (AGA · 68020)",
    native_fps_num: AMIGA_NTSC_FPS_NUM,
    native_fps_den: AMIGA_NTSC_FPS_DEN,
    displays: AMIGA_DISPLAYS,
    input_ports: AMIGA_INPUT_PORTS,
    media_slots: AMIGA_MEDIA_SLOTS,
    firmware_slots: AMIGA_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 5,
};
