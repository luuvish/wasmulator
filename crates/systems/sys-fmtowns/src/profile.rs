// SPDX-License-Identifier: MIT
//! Fujitsu FM Towns hardware profiles (`FmTowns16`, `FmTowns20`, `FmTowns33`),
//! RAM/scanline/JIT configuration, media & optional BYO firmware slot contracts,
//! 6-button Towns Pad bitmasks, and authoritative [`SystemDescriptor`] metadata
//! locked 1:1 with `apps/web` and `tests/suites/fmtowns.toml`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, KeyboardLayout, MediaSlotDescriptor, SystemDescriptor, SystemId,
};
use wasmulator_cpu_x86::CpuModel;

/// Maximum FM Towns CRTC display dimensions (`640 × 480`).
pub const FMTOWNS_MAX_WIDTH: u16 = 640;
pub const FMTOWNS_MAX_HEIGHT: u16 = 480;

/// Standard FM Towns NTSC-class CRT frame rate (`59.94 Hz` = `60000 / 1001`).
pub const FMTOWNS_FPS_NUM: u32 = 60_000;
pub const FMTOWNS_FPS_DEN: u32 = 1_001;

/// Total raster lines per frame in standard 31 kHz (`525` lines) / 15 kHz (`262` lines).
pub const FMTOWNS_TOTAL_LINES_31K: u16 = 525;
pub const FMTOWNS_TOTAL_LINES_15K: u16 = 262;

/// Minimum and maximum FM Towns Main+Extended RAM capacity in MiB (`2..=32 MiB`).
pub const FMTOWNS_RAM_MIN_MB: u8 = 2;
pub const FMTOWNS_RAM_MAX_MB: u8 = 32;
pub const FMTOWNS_DEFAULT_RAM_MB: u8 = 16;

/// Battery-backed FM Towns CMOS RAM capacity (`8 KiB`).
pub const FMTOWNS_CMOS_BYTES: usize = 8 * 1024;

/// Locked 6-button FM Towns Pad digital bitmask (`0x0080_0FFF`):
/// `UP | DOWN | LEFT | RIGHT | A | B | X | Y | L | R(C) | SELECT | START(RUN) | Z`.
pub const FMTOWNS_PAD_BITMASK: u32 = button_bits::UP
    | button_bits::DOWN
    | button_bits::LEFT
    | button_bits::RIGHT
    | button_bits::A
    | button_bits::B
    | button_bits::X
    | button_bits::Y
    | button_bits::L
    | button_bits::R
    | button_bits::SELECT
    | button_bits::START
    | button_bits::Z;

/// Supported Fujitsu FM Towns hardware profiles.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FmTownsProfile {
    /// FM Towns Model 2 / 20F class: 80386DX @ `16 MHz`, `2–6 MiB` RAM.
    FmTowns16,
    /// FM Towns II CX / HG class: 80386DX @ `20 MHz`, `2–10 MiB` RAM.
    FmTowns20,
    /// FM Towns II HR / MX / UX class (default): 80386DX @ `33 MHz` + 80387 x87 FPU, `2–32 MiB` RAM.
    #[default]
    FmTowns33,
}

impl FmTownsProfile {
    /// Canonical lowercase slug matching `apps/web` & `tests/suites/fmtowns.toml`.
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::FmTowns16 => "fmtowns16",
            Self::FmTowns20 => "fmtowns20",
            Self::FmTowns33 => "fmtowns33",
        }
    }

    /// Parses a case-insensitive profile slug.
    pub fn from_slug(slug: &str) -> Option<Self> {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("fmtowns16")
            || s.eq_ignore_ascii_case("16")
            || s.eq_ignore_ascii_case("model2")
            || s.eq_ignore_ascii_case("20f")
        {
            Some(Self::FmTowns16)
        } else if s.eq_ignore_ascii_case("fmtowns20")
            || s.eq_ignore_ascii_case("20")
            || s.eq_ignore_ascii_case("cx")
            || s.eq_ignore_ascii_case("hg")
        {
            Some(Self::FmTowns20)
        } else if s.eq_ignore_ascii_case("fmtowns33")
            || s.eq_ignore_ascii_case("33")
            || s.eq_ignore_ascii_case("hr")
            || s.eq_ignore_ascii_case("mx")
            || s.eq_ignore_ascii_case("ux")
        {
            Some(Self::FmTowns33)
        } else {
            None
        }
    }

    /// Active x86 CPU model (`CpuModel::I80386` across all FM Towns generations).
    #[inline]
    pub const fn cpu_model(self) -> CpuModel {
        CpuModel::I80386
    }

    /// Nominal CPU clock rate in Hz (`16 MHz`, `20 MHz`, or `33 MHz`).
    #[inline]
    pub const fn cpu_clock_hz(self) -> u32 {
        match self {
            Self::FmTowns16 => 16_000_000,
            Self::FmTowns20 => 20_000_000,
            Self::FmTowns33 => 33_000_000,
        }
    }

    /// Whether an 80387 x87 FPU coprocessor is fitted by default (`FmTowns33`).
    #[inline]
    pub const fn has_fpu(self) -> bool {
        matches!(self, Self::FmTowns33)
    }

    /// Default RAM capacity in MiB for this hardware profile.
    #[inline]
    pub const fn default_ram_mb(self) -> u8 {
        match self {
            Self::FmTowns16 => 4,
            Self::FmTowns20 => 8,
            Self::FmTowns33 => FMTOWNS_DEFAULT_RAM_MB,
        }
    }

    /// Maximum supported RAM capacity in MiB for this hardware profile.
    #[inline]
    pub const fn max_ram_mb(self) -> u8 {
        match self {
            Self::FmTowns16 => 6,
            Self::FmTowns20 => 10,
            Self::FmTowns33 => FMTOWNS_RAM_MAX_MB,
        }
    }

    /// Clamps a requested RAM size in MiB to this profile's valid hardware bounds.
    #[inline]
    pub const fn clamp_ram_mb(self, ram_mb: u8) -> u8 {
        let min = FMTOWNS_RAM_MIN_MB;
        let max = self.max_ram_mb();
        if ram_mb < min {
            min
        } else if ram_mb > max {
            max
        } else {
            ram_mb
        }
    }

    /// Authentic FM Towns I/O `$0030/$0031` 16-bit machine identification word.
    ///
    /// Low byte encodes CPU class (`0x01` = 386DX); high byte encodes Towns model ID
    /// (`0x01` Model 2 / 16 MHz, `0x05` II CX / 20 MHz, `0x08` II MX/HR / 33 MHz).
    #[inline]
    pub const fn machine_id_word(self) -> u16 {
        match self {
            Self::FmTowns16 => 0x0101,
            Self::FmTowns20 => 0x0501,
            Self::FmTowns33 => 0x0801,
        }
    }

    /// CPU cycles executed per 59.94 Hz video frame.
    #[inline]
    pub const fn cycles_per_frame(self) -> u32 {
        match self {
            Self::FmTowns16 => 266_933,
            Self::FmTowns20 => 333_667,
            Self::FmTowns33 => 550_550,
        }
    }

    /// Human-readable display name matching `apps/web/src/abi/mock-core.ts`.
    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::FmTowns16 => "FM Towns (16 MHz 386DX)",
            Self::FmTowns20 => "FM Towns II (20 MHz 386DX)",
            Self::FmTowns33 => "FM Towns II (33 MHz 486DX)",
        }
    }
}

/// Optional CRT scanline post-processing mode (`"off"`, `"15khz"`, `"31khz"`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FmTownsScanlineMode {
    #[default]
    Off,
    Khz15,
    Khz31,
}

impl FmTownsScanlineMode {
    /// Canonical lowercase slug matching `apps/web` & `tests/suites/fmtowns.toml`.
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Khz15 => "15khz",
            Self::Khz31 => "31khz",
        }
    }

    /// Parses a case-insensitive scanline mode string.
    pub fn from_slug(slug: &str) -> Self {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("15khz") || s.eq_ignore_ascii_case("15k") {
            Self::Khz15
        } else if s.eq_ignore_ascii_case("31khz") || s.eq_ignore_ascii_case("31k") {
            Self::Khz31
        } else {
            Self::Off
        }
    }
}

/// Complete runtime configuration for [`crate::FmTownsMachine`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FmTownsConfig {
    pub profile: FmTownsProfile,
    pub ram_mb: u8,
    pub scanline_mode: FmTownsScanlineMode,
    /// Opt-in Stage 2A `jit-wasm` toggle (strictly defaults to `false`).
    pub use_wasm_jit: bool,
}

impl Default for FmTownsConfig {
    fn default() -> Self {
        Self::for_profile(FmTownsProfile::FmTowns33)
    }
}

impl FmTownsConfig {
    /// Builds a normalized configuration for `profile` with `use_wasm_jit = false`.
    #[inline]
    pub const fn for_profile(profile: FmTownsProfile) -> Self {
        Self {
            profile,
            ram_mb: profile.default_ram_mb(),
            scanline_mode: FmTownsScanlineMode::Off,
            use_wasm_jit: false,
        }
    }

    /// Returns a normalized copy with `ram_mb` clamped to `profile`'s valid bounds.
    #[inline]
    pub const fn normalized(self) -> Self {
        Self {
            profile: self.profile,
            ram_mb: self.profile.clamp_ram_mb(self.ram_mb),
            scanline_mode: self.scanline_mode,
            use_wasm_jit: self.use_wasm_jit,
        }
    }

    /// Total Main+Extended RAM size in bytes (`2..=32 MiB`).
    #[inline]
    pub const fn ram_bytes(self) -> usize {
        (self.profile.clamp_ram_mb(self.ram_mb) as usize) * 1024 * 1024
    }

    /// Recommends adaptive Dirty-Page XOR+lz4 Rewind stride within `4..=8`, matching
    /// `apps/web/src/worker/fmtowns-control.ts::recommendedFmTownsRewindStride`.
    #[inline]
    pub const fn recommended_rewind_stride(self) -> u8 {
        let clamped = self.profile.clamp_ram_mb(self.ram_mb);
        if clamped >= 16 {
            8
        } else if clamped >= 8 {
            6
        } else if clamped >= 4 {
            5
        } else {
            4
        }
    }
}

/// Canonical FM Towns media slot IDs locked 1:1 with `apps/web` (`#12`).
pub mod media_slots {
    pub const CDROM: u8 = 0;
    pub const FDD0: u8 = 1;
    pub const FDD1: u8 = 2;
    pub const HDD0: u8 = 3;
    pub const CMOS: u8 = 4;
}

/// Canonical optional BYO firmware slot IDs locked 1:1 with `apps/web` (`#12`).
pub mod firmware_ids {
    pub const SYS: &str = "fmtowns-sys";
    pub const DOS: &str = "fmtowns-dos";
    pub const F20: &str = "fmtowns-f20";
    pub const FNT: &str = "fmtowns-fnt";
}

/// Expected byte sizes for optional local BYO firmware slots (`#12`).
pub mod firmware_sizes {
    /// `FMT_SYS.ROM` (256 KiB, `$FFFC_0000..=$FFFF_FFFF`).
    pub const SYS_BYTES: usize = 256 * 1024;
    /// `FMT_DOS.ROM` (512 KiB, `$C200_0000..=$C207_FFFF`).
    pub const DOS_BYTES: usize = 512 * 1024;
    /// `FMT_F20.ROM` (512 KiB, `$C208_0000..=$C20F_FFFF`, 20-dot Kanji).
    pub const F20_BYTES: usize = 512 * 1024;
    /// `FMT_FNT.ROM` (256 KiB, `$C210_0000..=$C213_FFFF`, 16-dot Kanji).
    pub const FNT_BYTES: usize = 256 * 1024;
}

static FMTOWNS_PAD_BUTTONS: &[ButtonDescriptor] = &[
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
        label: "Button A",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "b",
        label: "Button B",
    },
    ButtonDescriptor {
        bit: button_bits::R.trailing_zeros() as u8,
        id: "c",
        label: "Button C",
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
        bit: button_bits::Z.trailing_zeros() as u8,
        id: "z",
        label: "Button Z",
    },
    ButtonDescriptor {
        bit: button_bits::SELECT.trailing_zeros() as u8,
        id: "select",
        label: "SELECT",
    },
    ButtonDescriptor {
        bit: button_bits::START.trailing_zeros() as u8,
        id: "run",
        label: "RUN",
    },
];

static FMTOWNS_KEYBOARD_LAYOUTS: &[KeyboardLayout] = &[KeyboardLayout::Intl, KeyboardLayout::Jis];

static FMTOWNS_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "FM Towns CRTC",
    max_width: FMTOWNS_MAX_WIDTH,
    max_height: FMTOWNS_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static FMTOWNS_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "FM Towns Keyboard",
        kind: InputDeviceKind::KeyboardMatrix {
            rows: 16,
            cols: 8,
            layouts: FMTOWNS_KEYBOARD_LAYOUTS,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "FM Towns Bus Mouse",
        kind: InputDeviceKind::Pointer {
            display_id: 0,
            relative: true,
            buttons: 2,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Player 1 Towns Pad (6-Btn)",
        kind: InputDeviceKind::Gamepad {
            buttons: FMTOWNS_PAD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "Player 2 Towns Pad (6-Btn)",
        kind: InputDeviceKind::Gamepad {
            buttons: FMTOWNS_PAD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
];

static FMTOWNS_CDROM_EXTENSIONS: &[&str] = &[".cue", ".bin", ".chd", ".iso"];
static FMTOWNS_FDD_EXTENSIONS: &[&str] = &[".bin", ".d88", ".fdi"];
static FMTOWNS_HDD_EXTENSIONS: &[&str] = &[".hdi", ".hd0"];
static FMTOWNS_CMOS_EXTENSIONS: &[&str] = &[".cmos", ".sav"];

static FMTOWNS_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CDROM,
        name: "CD-ROM Drive (Boot)",
        extensions: FMTOWNS_CDROM_EXTENSIONS,
        writable: false,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::FDD0,
        name: "Floppy Drive 0 (FDD0)",
        extensions: FMTOWNS_FDD_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::FDD1,
        name: "Floppy Drive 1 (FDD1)",
        extensions: FMTOWNS_FDD_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::HDD0,
        name: "SCSI Hard Disk (CoW WCOV)",
        extensions: FMTOWNS_HDD_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::CMOS,
        name: "CMOS RAM Save (8 KiB)",
        extensions: FMTOWNS_CMOS_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static FMTOWNS_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::SYS,
        display_name: "FMT_SYS.ROM System BIOS (Optional BYO · 256 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::SYS_BYTES as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::DOS,
        display_name: "FMT_DOS.ROM Towns OS ROM (Optional BYO · 512 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::DOS_BYTES as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 2,
        id: firmware_ids::F20,
        display_name: "FMT_F20.ROM 20-dot Font (Optional BYO · 512 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::F20_BYTES as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 3,
        id: firmware_ids::FNT,
        display_name: "FMT_FNT.ROM 16-dot Font (Optional BYO · 256 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::FNT_BYTES as u32),
    },
];

const fn make_fmtowns_descriptor(
    display_name: &'static str,
    default_rewind_stride: u8,
) -> SystemDescriptor {
    SystemDescriptor {
        id: SystemId::FmTowns,
        display_name,
        native_fps_num: FMTOWNS_FPS_NUM,
        native_fps_den: FMTOWNS_FPS_DEN,
        displays: FMTOWNS_DISPLAYS,
        input_ports: FMTOWNS_INPUT_PORTS,
        media_slots: FMTOWNS_MEDIA_SLOTS,
        firmware_slots: FMTOWNS_FIRMWARE_SLOTS,
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride,
    }
}

/// Static descriptor for `FmTowns16` (`16 MHz 386DX`).
pub static FMTOWNS_DESCRIPTOR_16: SystemDescriptor =
    make_fmtowns_descriptor("FM Towns (16 MHz 386DX)", 5);

/// Static descriptor for `FmTowns20` (`20 MHz 386DX`).
pub static FMTOWNS_DESCRIPTOR_20: SystemDescriptor =
    make_fmtowns_descriptor("FM Towns II (20 MHz 386DX)", 6);

/// Canonical default static descriptor for `SystemId::FmTowns` (`FmTowns33`).
pub static FMTOWNS_DESCRIPTOR: SystemDescriptor =
    make_fmtowns_descriptor("FM Towns II (33 MHz 486DX)", 8);
