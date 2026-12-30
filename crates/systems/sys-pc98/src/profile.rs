// SPDX-License-Identifier: MIT
//! NEC PC-9801 / PC-9821 hardware profiles, sound board overrides, CRT timing
//! constants, media/firmware slot definitions, and static [`SystemDescriptor`]
//! metadata aligned 100% with the Phase 13 ABI contract.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, KeyboardLayout, MediaSlotDescriptor, SystemDescriptor, SystemId,
};
use wasmulator_cpu_x86::CpuModel;

/// Maximum PC-98 display dimensions (`640 × 480` in 31.4 kHz PEGC mode; `640 × 400` in 24.8 kHz mode).
pub const PC98_MAX_WIDTH: u16 = 640;
pub const PC98_MAX_HEIGHT: u16 = 480;
pub const PC98_24K_HEIGHT: u16 = 400;
pub const PC98_31K_HEIGHT: u16 = 480;

/// Native 24.8 kHz CRT frame rate (`56.42 Hz`).
pub const PC98_FPS_24K_NUM: u32 = 56_420;
pub const PC98_FPS_24K_DEN: u32 = 1_000;

/// Native 31.4 kHz PC-9821 PEGC CRT frame rate (`60.0 Hz`).
pub const PC98_FPS_31K_NUM: u32 = 60_000;
pub const PC98_FPS_31K_DEN: u32 = 1_000;

/// Total scanlines in 24.8 kHz `640×400` mode (`400` visible + `40` VBlank).
pub const PC98_24K_TOTAL_LINES: u16 = 440;
/// Total scanlines in 31.4 kHz `640×480` mode (`480` visible + `45` VBlank).
pub const PC98_31K_TOTAL_LINES: u16 = 525;

/// Conventional RAM size (`640 KiB`, `$00000..=$9FFFF`).
pub const PC98_CONV_RAM_BYTES: usize = 640 * 1024;
/// Extended RAM size on PC-9801VX (`2 MiB`, `$100000..=$2FFFFF`).
pub const PC98_VX_EXT_RAM_BYTES: usize = 2 * 1024 * 1024;
/// Extended RAM size on PC-9821 (`15 MiB` above 1 MiB -> `16 MiB` total address space `$000000..=$FFFFFF`).
pub const PC98_9821_EXT_RAM_BYTES: usize = 15 * 1024 * 1024;

/// Supported NEC PC-9801 / PC-9821 hardware profiles.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Pc98Profile {
    /// PC-9801VM: NEC V30 @ 10 MHz, 640 KiB RAM, PC-9801-26K YM2203 OPN, 16-color GDC/GRCG.
    Pc9801Vm,
    /// PC-9801VX: Intel 80286 @ 10 MHz, 640 KiB + 2 MiB Ext RAM, PC-9801-86 YM2608 OPNA + PCM FIFO, GDC/GRCG/EGC.
    Pc9801Vx,
    /// PC-9821 (default): Intel 80386DX @ 33 MHz + 80387 x87 FPU, 16 MiB RAM, OPNA-86 + CS4231 WSS, 256-color PEGC + Stage 2 runtime-jit.
    #[default]
    Pc9821,
}

impl Pc98Profile {
    /// Canonical lowercase slug matching Web UI & CLI (`"pc9801vm"`, `"pc9801vx"`, `"pc9821"`).
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Pc9801Vm => "pc9801vm",
            Self::Pc9801Vx => "pc9801vx",
            Self::Pc9821 => "pc9821",
        }
    }

    /// Parses a case-insensitive hardware profile slug.
    pub fn from_slug(slug: &str) -> Option<Self> {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("pc9801vm") || s.eq_ignore_ascii_case("vm") {
            Some(Self::Pc9801Vm)
        } else if s.eq_ignore_ascii_case("pc9801vx") || s.eq_ignore_ascii_case("vx") {
            Some(Self::Pc9801Vx)
        } else if s.eq_ignore_ascii_case("pc9821")
            || s.eq_ignore_ascii_case("9821")
            || s.eq_ignore_ascii_case("mate")
        {
            Some(Self::Pc9821)
        } else {
            None
        }
    }

    /// Active x86 [`CpuModel`] for this profile.
    #[inline]
    pub const fn cpu_model(self) -> CpuModel {
        match self {
            Self::Pc9801Vm => CpuModel::NecV30,
            Self::Pc9801Vx => CpuModel::I80286,
            Self::Pc9821 => CpuModel::I80386,
        }
    }

    /// Nominal CPU clock rate in Hz (`10 MHz` VM/VX, `33 MHz` PC-9821).
    #[inline]
    pub const fn cpu_clock_hz(self) -> u32 {
        match self {
            Self::Pc9801Vm | Self::Pc9801Vx => 10_000_000,
            Self::Pc9821 => 33_000_000,
        }
    }

    /// PIT master input clock in Hz (`2.4576 MHz` for 5/10/33 MHz PC-98 clocks).
    #[inline]
    pub const fn pit_clock_hz(self) -> u32 {
        2_457_600
    }

    /// Extended RAM size above `0x10_0000` in bytes.
    #[inline]
    pub const fn ext_ram_bytes(self) -> usize {
        match self {
            Self::Pc9801Vm => 0,
            Self::Pc9801Vx => PC98_VX_EXT_RAM_BYTES,
            Self::Pc9821 => PC98_9821_EXT_RAM_BYTES,
        }
    }

    /// True if EGC (`$4A0..=$4AE`) hardware is fitted on this profile.
    #[inline]
    pub const fn has_egc(self) -> bool {
        matches!(self, Self::Pc9801Vx | Self::Pc9821)
    }

    /// True if PC-9821 256-color PEGC hardware is fitted on this profile.
    #[inline]
    pub const fn has_pegc(self) -> bool {
        matches!(self, Self::Pc9821)
    }

    /// True if Stage 2 `runtime-jit` dynamic WASM-JIT should be active by default.
    #[inline]
    pub const fn default_jit_enabled(self) -> bool {
        matches!(self, Self::Pc9821)
    }

    /// Default resolved sound board when `Pc98SoundBoard::Auto` is selected.
    #[inline]
    pub const fn default_sound_board(self) -> ResolvedSoundBoard {
        match self {
            Self::Pc9801Vm => ResolvedSoundBoard::Board26k,
            Self::Pc9801Vx => ResolvedSoundBoard::Board86,
            Self::Pc9821 => ResolvedSoundBoard::Board86Cs4231,
        }
    }

    /// Approximate CPU cycles executed per video frame in 24.8 kHz (`56.42 Hz`) or 31.4 kHz (`60.0 Hz`) mode.
    #[inline]
    pub const fn cycles_per_frame(self, mode_31k: bool) -> u32 {
        // Keep per-frame CPU budget well within real-time / Web Worker 14 ms limits while
        // maintaining accurate PIT/VSync/OPN ratios across VM, VX, and PC-9821.
        match (self, mode_31k) {
            (Self::Pc9801Vm, false) => 177_240, // 10 MHz / 56.42 Hz
            (Self::Pc9801Vm, true) => 166_666,
            (Self::Pc9801Vx, false) => 177_240, // 10 MHz / 56.42 Hz
            (Self::Pc9801Vx, true) => 166_666,
            (Self::Pc9821, false) => 584_900, // 33 MHz / 56.42 Hz
            (Self::Pc9821, true) => 550_000,  // 33 MHz / 60.0 Hz
        }
    }
}

/// User-selectable PC-98 sound board override (`"auto"`, `"26k"`, `"86"`, `"86-cs4231"`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Pc98SoundBoard {
    #[default]
    Auto,
    Board26k,
    Board86,
    Board86Cs4231,
}

/// Concrete hardware sound board configuration resolved from profile + override.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResolvedSoundBoard {
    /// PC-9801-26K: Yamaha YM2203 OPN (`$188/$18A`).
    Board26k,
    /// PC-9801-86: Yamaha YM2608 OPNA (`$188..$18E`) + 32 KiB 16-bit Stereo PCM FIFO (`$A460..$A46C`).
    Board86,
    /// PC-9821: PC-9801-86 OPNA + CS4231 WSS 16-bit Stereo PCM Codec (`$F40..$F47`).
    Board86Cs4231,
}

impl Pc98SoundBoard {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Board26k => "26k",
            Self::Board86 => "86",
            Self::Board86Cs4231 => "86-cs4231",
        }
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("auto") {
            Some(Self::Auto)
        } else if s.eq_ignore_ascii_case("26k") || s.eq_ignore_ascii_case("pc9801-26k") {
            Some(Self::Board26k)
        } else if s.eq_ignore_ascii_case("86") || s.eq_ignore_ascii_case("pc9801-86") {
            Some(Self::Board86)
        } else if s.eq_ignore_ascii_case("86-cs4231")
            || s.eq_ignore_ascii_case("cs4231")
            || s.eq_ignore_ascii_case("wss")
        {
            Some(Self::Board86Cs4231)
        } else {
            None
        }
    }

    #[inline]
    pub const fn resolve(self, profile: Pc98Profile) -> ResolvedSoundBoard {
        match self {
            Self::Auto => profile.default_sound_board(),
            Self::Board26k => ResolvedSoundBoard::Board26k,
            Self::Board86 => ResolvedSoundBoard::Board86,
            Self::Board86Cs4231 => ResolvedSoundBoard::Board86Cs4231,
        }
    }
}

/// Complete runtime configuration for `Pc98Machine`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc98Config {
    pub profile: Pc98Profile,
    pub sound_board: Pc98SoundBoard,
    pub scanlines_24k: bool,
}

impl Default for Pc98Config {
    fn default() -> Self {
        Self::for_profile(Pc98Profile::Pc9821)
    }
}

impl Pc98Config {
    pub const fn for_profile(profile: Pc98Profile) -> Self {
        Self {
            profile,
            sound_board: Pc98SoundBoard::Auto,
            scanlines_24k: false,
        }
    }

    #[inline]
    pub const fn resolved_sound_board(self) -> ResolvedSoundBoard {
        self.sound_board.resolve(self.profile)
    }
}

/// Canonical media slot IDs matching [`PC98_DESCRIPTOR`] and `apps/web`.
pub mod media_slots {
    pub const FDD0: u8 = 0;
    pub const FDD1: u8 = 1;
    pub const HDD0: u8 = 2;
    pub const CDROM: u8 = 3;
}

/// Canonical optional BYO firmware slot IDs matching [`PC98_DESCRIPTOR`] and `apps/web`.
pub mod firmware_ids {
    pub const BIOS: &str = "pc98-bios";
    pub const FONT: &str = "pc98-font";
    pub const SOUND: &str = "pc98-sound";
    pub const ITF: &str = "pc98-itf";
}

/// Expected byte sizes for optional BYO firmware images.
pub mod firmware_sizes {
    pub const BIOS_BYTES: usize = 98_304;
    pub const FONT_BYTES_STD: usize = 294_912;
    pub const FONT_BYTES_ALT: usize = 262_144;
    pub const SOUND_BYTES: usize = 16_384;
    pub const ITF_BYTES: usize = 32_768;
}

static PC98_JOYPAD_BUTTONS: &[ButtonDescriptor] = &[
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
        label: "Trigger A",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "b",
        label: "Trigger B",
    },
];

static PC98_KEYBOARD_LAYOUTS: &[KeyboardLayout] = &[KeyboardLayout::Intl, KeyboardLayout::Jis];

static PC98_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "CRT",
    max_width: PC98_MAX_WIDTH,
    max_height: PC98_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static PC98_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "PC-98 Keyboard",
        kind: InputDeviceKind::KeyboardMatrix {
            rows: 16,
            cols: 8,
            layouts: PC98_KEYBOARD_LAYOUTS,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "PC-98 Bus Mouse",
        kind: InputDeviceKind::Pointer {
            display_id: 0,
            relative: true,
            buttons: 2,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "OPN Joypad P1",
        kind: InputDeviceKind::Gamepad {
            buttons: PC98_JOYPAD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "OPN Joypad P2",
        kind: InputDeviceKind::Gamepad {
            buttons: PC98_JOYPAD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
];

static PC98_FDD_EXTENSIONS: &[&str] = &[".fdi", ".d88", ".d98", ".hdm", ".nfd", ".xdf", ".flp"];
static PC98_HDD_EXTENSIONS: &[&str] = &[".hdi", ".nhd", ".thd"];
static PC98_CDROM_EXTENSIONS: &[&str] = &[".cue", ".iso", ".chd"];

static PC98_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::FDD0,
        name: "Floppy Drive 1 (FDD0)",
        extensions: PC98_FDD_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::FDD1,
        name: "Floppy Drive 2 (FDD1)",
        extensions: PC98_FDD_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::HDD0,
        name: "Hard Disk 1 (HDD0 SASI/IDE)",
        extensions: PC98_HDD_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::CDROM,
        name: "CD-ROM Drive (PC-9821 IDE)",
        extensions: PC98_CDROM_EXTENSIONS,
        writable: false,
        required: false,
        hot_swappable: true,
    },
];

static PC98_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::BIOS,
        display_name: "PC-98 BIOS ROM (96 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::BIOS_BYTES as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::FONT,
        display_name: "PC-98 Kanji Font ROM (256/288 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::FONT_BYTES_STD as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 2,
        id: firmware_ids::SOUND,
        display_name: "PC-98 Sound BIOS ROM (16 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::SOUND_BYTES as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 3,
        id: firmware_ids::ITF,
        display_name: "PC-98 ITF ROM (32 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::ITF_BYTES as u32),
    },
];

const fn make_pc98_descriptor(fps_num: u32, fps_den: u32) -> SystemDescriptor {
    SystemDescriptor {
        id: SystemId::Pc98,
        display_name: "NEC PC-9801 / PC-9821",
        native_fps_num: fps_num,
        native_fps_den: fps_den,
        displays: PC98_DISPLAYS,
        input_ports: PC98_INPUT_PORTS,
        media_slots: PC98_MEDIA_SLOTS,
        firmware_slots: PC98_FIRMWARE_SLOTS,
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride: 4,
    }
}

/// Canonical 24.8 kHz (`56.42 Hz`) static descriptor for `SystemId::Pc98`.
pub static PC98_DESCRIPTOR: SystemDescriptor =
    make_pc98_descriptor(PC98_FPS_24K_NUM, PC98_FPS_24K_DEN);

/// 31.4 kHz PC-9821 PEGC (`60.0 Hz`) static descriptor for `SystemId::Pc98`.
pub static PC98_DESCRIPTOR_31K: SystemDescriptor =
    make_pc98_descriptor(PC98_FPS_31K_NUM, PC98_FPS_31K_DEN);
