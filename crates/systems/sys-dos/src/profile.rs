// SPDX-License-Identifier: MIT
//! IBM PC / MS-DOS (`SystemId::Dos = 23`) hardware profiles, RAM sizing, CRTC
//! timing constants, media/firmware slot definitions, and static
//! [`SystemDescriptor`] metadata aligned 1:1 with the locked Phase 19 ABI.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, AxisDescriptor, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor,
    InputDeviceKind, InputPortDescriptor, KeyboardLayout, MediaSlotDescriptor, SystemDescriptor,
    SystemId,
};
use wasmulator_cpu_x86::CpuModel;

/// Default VGA text / Mode 13h nominal display width (`640 px`).
pub const DOS_DISPLAY_WIDTH: u16 = 640;
/// Default VGA text / Mode 13h nominal display height (`400 px`).
pub const DOS_DISPLAY_HEIGHT: u16 = 400;
/// Maximum SVGA VESA VBE 2.0 display width (`800 px`).
pub const DOS_DISPLAY_MAX_WIDTH: u16 = 800;
/// Maximum SVGA VESA VBE 2.0 display height (`600 px`).
pub const DOS_DISPLAY_MAX_HEIGHT: u16 = 600;

/// Native VGA 400-line text & Mode 13h refresh rate (`70.086 Hz`).
pub const DOS_FPS_VGA_70_NUM: u32 = 70_086;
pub const DOS_FPS_VGA_70_DEN: u32 = 1_000;

/// Native CGA / EGA / VGA 480-line refresh rate (`59.94 Hz`).
pub const DOS_FPS_60_NUM: u32 = 60_000;
pub const DOS_FPS_60_DEN: u32 = 1_001;

/// IBM PC PIT base crystal oscillator (`1.193182 MHz`).
pub const DOS_PIT_CLOCK_HZ: u32 = 1_193_182;

/// Conventional RAM size (`640 KiB`, `0x0000_0000..=0x0009_FFFF`).
pub const DOS_CONV_RAM_BYTES: usize = 640 * 1024;
/// Minimum configurable total RAM in MiB (`1 MiB` = 640 KiB Conv + 0 KiB Ext).
pub const DOS_RAM_MIN_MB: u8 = 1;
/// Maximum configurable total RAM in MiB (`64 MiB` = 640 KiB Conv + 63 MiB Ext).
pub const DOS_RAM_MAX_MB: u8 = 64;
/// Default RAM size for `Pc386Dx` (`16 MiB`).
pub const DOS_DEFAULT_RAM_MB: u8 = 16;

/// Supported IBM PC / MS-DOS hardware profiles.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DosProfile {
    /// IBM PC/XT: Intel 8086 @ 4.77 MHz, 640 KiB Conventional RAM (CGA / real mode).
    PcXt8086,
    /// IBM PC/AT: Intel 80286 @ 12 MHz, 1–4 MiB RAM, A20 gate, XMS/EMS, EGA/VGA Mode X.
    PcAt286,
    /// IBM PC 386DX (default): Intel 80386DX @ 33 MHz + 80387 x87 FPU, 1–64 MiB RAM,
    /// 32-bit protected mode/paging/V86/DPMI, VGA & SVGA VESA VBE 2.0 LFB.
    #[default]
    Pc386Dx,
}

impl DosProfile {
    /// Canonical lowercase slug matching Web UI, LocalServer, and `tests/suites/dos.toml`.
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::PcXt8086 => "pcxt8086",
            Self::PcAt286 => "pcat286",
            Self::Pc386Dx => "pc386dx",
        }
    }

    /// Human-readable display name matching `apps/web/src/abi/mock-core.ts::dosProfileDisplayName`.
    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::PcXt8086 => "IBM PC/XT (8086)",
            Self::PcAt286 => "IBM PC/AT (286)",
            Self::Pc386Dx => "IBM PC 386DX (MS-DOS)",
        }
    }

    /// Parses a case-insensitive profile slug.
    pub fn from_slug(slug: &str) -> Option<Self> {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("pcxt8086")
            || s.eq_ignore_ascii_case("xt")
            || s.eq_ignore_ascii_case("8086")
            || s.eq_ignore_ascii_case("pcxt")
        {
            Some(Self::PcXt8086)
        } else if s.eq_ignore_ascii_case("pcat286")
            || s.eq_ignore_ascii_case("at")
            || s.eq_ignore_ascii_case("286")
            || s.eq_ignore_ascii_case("pcat")
        {
            Some(Self::PcAt286)
        } else if s.eq_ignore_ascii_case("pc386dx")
            || s.eq_ignore_ascii_case("386dx")
            || s.eq_ignore_ascii_case("386")
            || s.eq_ignore_ascii_case("dos")
        {
            Some(Self::Pc386Dx)
        } else {
            None
        }
    }

    /// Active `wasmulator-cpu-x86` [`CpuModel`] for this hardware profile.
    #[inline]
    pub const fn cpu_model(self) -> CpuModel {
        match self {
            Self::PcXt8086 => CpuModel::I8086,
            Self::PcAt286 => CpuModel::I80286,
            Self::Pc386Dx => CpuModel::I80386,
        }
    }

    /// Nominal CPU clock rate in Hz.
    #[inline]
    pub const fn cpu_clock_hz(self) -> u32 {
        match self {
            Self::PcXt8086 => 4_772_727,
            Self::PcAt286 => 12_000_000,
            Self::Pc386Dx => 33_000_000,
        }
    }

    /// Clamps requested RAM in MiB to valid profile limits (`pcxt8086 = 1`, `pcat286 <= 4`,
    /// `pc386dx <= 64`) matching `apps/web/src/worker/dos-control.ts::clampDosRamMb`.
    #[inline]
    pub const fn clamp_ram_mb(self, ram_mb: u8) -> u8 {
        let clamped = if ram_mb < DOS_RAM_MIN_MB {
            DOS_RAM_MIN_MB
        } else if ram_mb > DOS_RAM_MAX_MB {
            DOS_RAM_MAX_MB
        } else {
            ram_mb
        };
        match self {
            Self::PcXt8086 => 1,
            Self::PcAt286 => {
                if clamped > 4 {
                    4
                } else {
                    clamped
                }
            }
            Self::Pc386Dx => clamped,
        }
    }

    /// Default RAM size in MiB for this profile.
    #[inline]
    pub const fn default_ram_mb(self) -> u8 {
        match self {
            Self::PcXt8086 => 1,
            Self::PcAt286 => 4,
            Self::Pc386Dx => DOS_DEFAULT_RAM_MB,
        }
    }

    /// Extended RAM size above `0x0010_0000` in bytes for a clamped `ram_mb` setting.
    #[inline]
    pub const fn ext_ram_bytes(self, ram_mb: u8) -> usize {
        let effective = self.clamp_ram_mb(ram_mb);
        if effective <= 1 {
            0
        } else {
            ((effective - 1) as usize) * 1024 * 1024
        }
    }

    /// Returns `true` if the profile has an A20 address line gate (286/386DX).
    #[inline]
    pub const fn has_a20_gate(self) -> bool {
        !matches!(self, Self::PcXt8086)
    }

    /// Returns `true` if the profile exposes SVGA VESA VBE 2.0 LFB & 80387 x87 FPU.
    #[inline]
    pub const fn has_vbe_lfb(self) -> bool {
        matches!(self, Self::Pc386Dx)
    }

    /// Nominal CPU cycles executed per video frame (70.086 Hz VGA 400-line vs 59.94 Hz CGA/480-line).
    #[inline]
    pub const fn cycles_per_frame(self, fps_70: bool) -> u32 {
        match (self, fps_70) {
            (Self::PcXt8086, false) => 79_625,
            (Self::PcXt8086, true) => 68_100,
            (Self::PcAt286, false) => 200_200,
            (Self::PcAt286, true) => 171_218,
            (Self::Pc386Dx, false) => 550_550,
            (Self::Pc386Dx, true) => 470_850,
        }
    }
}

/// Complete runtime configuration for [`crate::DosMachine`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DosConfig {
    pub profile: DosProfile,
    pub ram_mb: u8,
    pub cga_composite: bool,
    pub use_wasm_jit: bool,
}

impl Default for DosConfig {
    fn default() -> Self {
        Self {
            profile: DosProfile::Pc386Dx,
            ram_mb: DOS_DEFAULT_RAM_MB,
            cga_composite: false,
            use_wasm_jit: false,
        }
    }
}

impl DosConfig {
    /// Creates a normalized configuration for `profile` with profile-default RAM and
    /// `cga_composite = false`, `use_wasm_jit = false`.
    pub const fn for_profile(profile: DosProfile) -> Self {
        Self {
            profile,
            ram_mb: profile.default_ram_mb(),
            cga_composite: false,
            use_wasm_jit: false,
        }
    }

    /// Convenience constructor for IBM PC/XT 8086 (`1 MiB`, `640 KiB` Conv RAM).
    pub const fn pcxt8086() -> Self {
        Self::for_profile(DosProfile::PcXt8086)
    }

    /// Convenience constructor for IBM PC/AT 80286 (`4 MiB` RAM).
    pub const fn pcat286() -> Self {
        Self::for_profile(DosProfile::PcAt286)
    }

    /// Convenience constructor for IBM PC 386DX (`16 MiB` RAM).
    pub const fn pc386dx() -> Self {
        Self::for_profile(DosProfile::Pc386Dx)
    }

    /// Returns a normalized copy with `ram_mb` clamped to the active profile's range.
    #[inline]
    pub const fn normalized(self) -> Self {
        Self {
            profile: self.profile,
            ram_mb: self.profile.clamp_ram_mb(self.ram_mb),
            cga_composite: self.cga_composite,
            use_wasm_jit: self.use_wasm_jit,
        }
    }

    /// Sets RAM size in MiB (clamped to profile bounds).
    #[inline]
    pub const fn with_ram_mb(mut self, ram_mb: u8) -> Self {
        self.ram_mb = self.profile.clamp_ram_mb(ram_mb);
        self
    }

    /// Enables or disables mathematical NTSC CGA composite artifact-color decoding.
    #[inline]
    pub const fn with_cga_composite(mut self, cga_composite: bool) -> Self {
        self.cga_composite = cga_composite;
        self
    }

    /// Enables or disables opt-in Stage 2A `jit-wasm` execution (default `false`).
    #[inline]
    pub const fn with_wasm_jit(mut self, use_wasm_jit: bool) -> Self {
        self.use_wasm_jit = use_wasm_jit;
        self
    }

    /// Extended RAM size in bytes above `1 MiB`.
    #[inline]
    pub const fn ext_ram_bytes(self) -> usize {
        self.profile.ext_ram_bytes(self.ram_mb)
    }

    /// Recommended adaptive Dirty-Page XOR+LZ4 rewind stride (`4..=8`) matching
    /// `apps/web/src/worker/dos-control.ts::recommendedDosRewindStride`.
    #[inline]
    pub const fn recommended_rewind_stride(self) -> u8 {
        let clamped = self.profile.clamp_ram_mb(self.ram_mb);
        if clamped >= 32 {
            8
        } else if clamped >= 16 {
            6
        } else if clamped >= 4 {
            5
        } else {
            4
        }
    }
}

/// Canonical locked media slot IDs matching `#12` and `apps/web/src/abi/types.ts::DOS_MEDIA_SLOT`.
pub mod media_slots {
    pub const FDD_A: u8 = 0;
    pub const FDD_B: u8 = 1;
    pub const HDD_C: u8 = 2;
    pub const CDROM: u8 = 3;
    pub const EXEC: u8 = 4;
}

/// Canonical optional BYO firmware slot IDs matching `#12` and `apps/web`.
pub mod firmware_ids {
    pub const BIOS: &str = "dos-bios";
    pub const VGABIOS: &str = "dos-vgabios";
}

/// Valid byte sizes for optional local BYO MS-DOS BIOS & VGA BIOS ROMs.
pub mod firmware_sizes {
    pub const BIOS_64K: usize = 65_536;
    pub const BIOS_128K: usize = 131_072;
    pub const VGABIOS_32K: usize = 32_768;
    pub const VGABIOS_64K: usize = 65_536;
}

static DOS_P1_JOYSTICK_BUTTONS: &[ButtonDescriptor] = &[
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
        label: "Button 1 (A)",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "b",
        label: "Button 2 (B)",
    },
    ButtonDescriptor {
        bit: button_bits::X.trailing_zeros() as u8,
        id: "x",
        label: "Button 3 (X)",
    },
    ButtonDescriptor {
        bit: button_bits::Y.trailing_zeros() as u8,
        id: "y",
        label: "Button 4 (Y)",
    },
    ButtonDescriptor {
        bit: button_bits::START.trailing_zeros() as u8,
        id: "start",
        label: "Start",
    },
];

static DOS_P2_JOYSTICK_BUTTONS: &[ButtonDescriptor] = &[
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
        label: "Button 1 (A)",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "b",
        label: "Button 2 (B)",
    },
];

static DOS_JOYSTICK_AXES: &[AxisDescriptor] = &[
    AxisDescriptor {
        index: 0,
        id: "lx",
        label: "Joystick X",
        default_deadzone_pct: 10,
    },
    AxisDescriptor {
        index: 1,
        id: "ly",
        label: "Joystick Y",
        default_deadzone_pct: 10,
    },
];

static DOS_KEYBOARD_LAYOUTS: &[KeyboardLayout] = &[KeyboardLayout::Intl, KeyboardLayout::Jis];

static DOS_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "VGA / EGA / CGA",
    max_width: DOS_DISPLAY_MAX_WIDTH,
    max_height: DOS_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static DOS_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "PC Keyboard (128-Key)",
        kind: InputDeviceKind::KeyboardMatrix {
            rows: 16,
            cols: 8,
            layouts: DOS_KEYBOARD_LAYOUTS,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "PS/2 / Serial Mouse",
        kind: InputDeviceKind::Pointer {
            display_id: 0,
            relative: true,
            buttons: 3,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Player 1 Gameport Joystick",
        kind: InputDeviceKind::Gamepad {
            buttons: DOS_P1_JOYSTICK_BUTTONS,
            axes: DOS_JOYSTICK_AXES,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "Player 2 Gameport Joystick",
        kind: InputDeviceKind::Gamepad {
            buttons: DOS_P2_JOYSTICK_BUTTONS,
            axes: DOS_JOYSTICK_AXES,
        },
        required: false,
    },
];

static DOS_FDD_EXTENSIONS: &[&str] = &[".img", ".ima"];
static DOS_HDD_EXTENSIONS: &[&str] = &[".img", ".vhd"];
static DOS_CDROM_EXTENSIONS: &[&str] = &[".cue", ".bin", ".chd", ".iso"];
static DOS_EXEC_EXTENSIONS: &[&str] = &[".exe", ".com"];

static DOS_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::FDD_A,
        name: "Floppy Drive A: (FDD0)",
        extensions: DOS_FDD_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::FDD_B,
        name: "Floppy Drive B: (FDD1)",
        extensions: DOS_FDD_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::HDD_C,
        name: "IDE Hard Disk C: (CoW WCOV)",
        extensions: DOS_HDD_EXTENSIONS,
        writable: true,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::CDROM,
        name: "IDE CD-ROM Drive D:",
        extensions: DOS_CDROM_EXTENSIONS,
        writable: false,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::EXEC,
        name: "Direct Executable (.exe / .com)",
        extensions: DOS_EXEC_EXTENSIONS,
        writable: false,
        required: false,
        hot_swappable: false,
    },
];

static DOS_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::BIOS,
        display_name: "PC System BIOS ROM (64/128 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::BIOS_64K as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::VGABIOS,
        display_name: "VGA Option ROM (32/64 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(firmware_sizes::VGABIOS_32K as u32),
    },
];

const fn make_dos_descriptor(
    display_name: &'static str,
    fps_num: u32,
    fps_den: u32,
    default_rewind_stride: u8,
) -> SystemDescriptor {
    SystemDescriptor {
        id: SystemId::Dos,
        display_name,
        native_fps_num: fps_num,
        native_fps_den: fps_den,
        displays: DOS_DISPLAYS,
        input_ports: DOS_INPUT_PORTS,
        media_slots: DOS_MEDIA_SLOTS,
        firmware_slots: DOS_FIRMWARE_SLOTS,
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride,
    }
}

/// Authoritative default descriptor for `SystemId::Dos` (`Pc386Dx`, 70.086 Hz, stride 6).
pub static DOS_DESCRIPTOR: SystemDescriptor = make_dos_descriptor(
    "IBM PC 386DX (MS-DOS)",
    DOS_FPS_VGA_70_NUM,
    DOS_FPS_VGA_70_DEN,
    6,
);

/// 59.94 Hz descriptor for `Pc386Dx` (VGA 480-line / SVGA modes).
pub static DOS_DESCRIPTOR_60: SystemDescriptor =
    make_dos_descriptor("IBM PC 386DX (MS-DOS)", DOS_FPS_60_NUM, DOS_FPS_60_DEN, 6);

/// 59.94 Hz descriptor for `PcXt8086` (`640 KiB` RAM, stride 4).
pub static DOS_DESCRIPTOR_XT: SystemDescriptor =
    make_dos_descriptor("IBM PC/XT (8086)", DOS_FPS_60_NUM, DOS_FPS_60_DEN, 4);

/// 70.086 Hz descriptor for `PcAt286` (`4 MiB` RAM, stride 5).
pub static DOS_DESCRIPTOR_AT: SystemDescriptor =
    make_dos_descriptor("IBM PC/AT (286)", DOS_FPS_VGA_70_NUM, DOS_FPS_VGA_70_DEN, 5);

/// 59.94 Hz descriptor for `PcAt286` (EGA / 480-line modes).
pub static DOS_DESCRIPTOR_AT_60: SystemDescriptor =
    make_dos_descriptor("IBM PC/AT (286)", DOS_FPS_60_NUM, DOS_FPS_60_DEN, 5);
