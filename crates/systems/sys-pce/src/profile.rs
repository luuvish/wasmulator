// SPDX-License-Identifier: MIT
//! PC Engine / TurboGrafx-16, SuperGrafx & CD-ROM² / Super CD-ROM² / Arcade Card
//! hardware profiles, timing constants, media/firmware slots, and authoritative
//! [`PCE_DESCRIPTOR`] matching `docs/systems/pce.md` and `apps/web/src/abi/types.ts`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// Master NTSC crystal frequency (`21.477272 MHz`).
pub const PCE_MASTER_CLOCK_HZ: u32 = 21_477_272;
/// Exact rational native frame rate numerator (`21_477_272 / 358_770 ≈ 59.8636 Hz`).
pub const PCE_FPS_NUM: u32 = 21_477_272;
/// Exact rational native frame rate denominator (`358_770`).
pub const PCE_FPS_DEN: u32 = 358_770;
/// Master clock cycles per scanline (`1365` = `455` high-speed CPU cycles).
pub const PCE_MASTER_CYCLES_PER_LINE: u32 = 1365;
/// Standard 262-line frame count (VCE CR bit 2 = 0).
pub const PCE_LINES_PER_FRAME_262: u16 = 262;
/// Extended 263-line frame count (VCE CR bit 2 = 1).
pub const PCE_LINES_PER_FRAME_263: u16 = 263;

/// Maximum dynamic display width (`10.74 MHz` hi-res mode).
pub const PCE_DISPLAY_MAX_WIDTH: usize = 512;
/// Maximum dynamic display height (`242` active scanlines).
pub const PCE_DISPLAY_MAX_HEIGHT: usize = 242;

/// PC Engine Backup RAM (BRAM) byte length (`2 KiB`).
pub const PCE_BRAM_SIZE_BYTES: usize = 2048;
/// Standard 8-byte `HUBM` formatted BRAM header (`"HUBM"` + end `$8800` + free `$8010`).
pub const PCE_BRAM_HUBM_HEADER: [u8; 8] = [0x48, 0x55, 0x42, 0x4D, 0x00, 0x88, 0x10, 0x80];
/// Expected Super System Card v3.0 / Arcade Card ROM byte size (`256 KiB`).
pub const PCE_SYSCARD_EXPECTED_SIZE_BYTES: usize = 262_144;

/// Media slot IDs aligned 1:1 with `apps/web/src/abi/types.ts::PCE_MEDIA_SLOT`.
pub mod media_slots {
    /// HuCard ROM image (`.pce`, `.sgx`).
    pub const HUCARD: u8 = 0;
    /// CD-ROM² / Super CD-ROM² / Arcade Card optical disc image (`.cue`, `.bin`, `.iso`, `.chd`).
    pub const CDROM_DISC: u8 = 1;
    /// Battery-backed 2 KiB Backup RAM (`.brm`, `.sav`).
    pub const BRAM: u8 = 2;
}

/// Optional BYO firmware slot keys aligned 1:1 with `apps/web/src/abi/types.ts::PCE_FIRMWARE_KEYS`.
pub mod firmware_ids {
    /// Optional local BYO PC Engine System Card ROM (`pce-syscard`).
    pub const PCE_SYSCARD: &str = "pce-syscard";
}

/// Canonical 12-button PCE / Avenue Pad 6 descriptors matching `apps/web/src/abi/input-frame.ts`.
static PCE_BUTTONS: &[ButtonDescriptor] = &[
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
        bit: button_bits::B.trailing_zeros() as u8,
        id: "ii",
        label: "II",
    },
    ButtonDescriptor {
        bit: button_bits::A.trailing_zeros() as u8,
        id: "i",
        label: "I",
    },
    ButtonDescriptor {
        bit: button_bits::X.trailing_zeros() as u8,
        id: "iii",
        label: "III",
    },
    ButtonDescriptor {
        bit: button_bits::Y.trailing_zeros() as u8,
        id: "iv",
        label: "IV",
    },
    ButtonDescriptor {
        bit: button_bits::L.trailing_zeros() as u8,
        id: "v",
        label: "V",
    },
    ButtonDescriptor {
        bit: button_bits::R.trailing_zeros() as u8,
        id: "vi",
        label: "VI",
    },
    ButtonDescriptor {
        bit: button_bits::SELECT.trailing_zeros() as u8,
        id: "select",
        label: "Select",
    },
    ButtonDescriptor {
        bit: button_bits::START.trailing_zeros() as u8,
        id: "run",
        label: "Run",
    },
];

static PCE_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "VCE Output",
    max_width: PCE_DISPLAY_MAX_WIDTH as u16,
    max_height: PCE_DISPLAY_MAX_HEIGHT as u16,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static PCE_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: PCE_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: PCE_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Player 3 Pad (Multitap)",
        kind: InputDeviceKind::Gamepad {
            buttons: PCE_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "Player 4 Pad (Multitap)",
        kind: InputDeviceKind::Gamepad {
            buttons: PCE_BUTTONS,
            axes: &[],
        },
        required: false,
    },
];

static PCE_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::HUCARD,
        name: "HuCard",
        extensions: &["pce", "sgx"],
        writable: false,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::CDROM_DISC,
        name: "CD-ROM² Disc",
        extensions: &["cue", "bin", "chd"],
        writable: false,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::BRAM,
        name: "Backup RAM (BRAM · 2 KiB)",
        extensions: &["brm", "sav"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static PCE_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[FirmwareSlotDescriptor {
    slot_id: 0,
    id: firmware_ids::PCE_SYSCARD,
    display_name: "System Card ROM (Optional BYO · CD-ROM²)",
    required: false,
    hle_available: true,
    expected_size: Some(PCE_SYSCARD_EXPECTED_SIZE_BYTES as u32),
}];

/// Static system capability descriptor for `SystemId::Pce` (`9`).
pub static PCE_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Pce,
    display_name: "PCE / TG-16",
    native_fps_num: PCE_FPS_NUM,
    native_fps_den: PCE_FPS_DEN,
    displays: PCE_DISPLAYS,
    input_ports: PCE_INPUT_PORTS,
    media_slots: PCE_MEDIA_SLOTS,
    firmware_slots: PCE_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// User-selectable PCE hardware profile (`Auto` selects mode from mounted media).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum PceHardwareProfile {
    /// Detect automatically: Super CD-ROM² if CD mounted without HuCard, SuperGrafx if `.sgx`, else PCE.
    #[default]
    Auto = 0,
    /// Standard PC Engine / TurboGrafx-16 (8 KiB RAM, single HuC6270 VDC).
    Pce = 1,
    /// PC Engine SuperGrafx (32 KiB RAM, dual HuC6270 VDC1/VDC2 + HuC6202 VPC).
    SuperGrafx = 2,
    /// PC Engine CD-ROM² (64 KiB CD RAM + ADPCM + SCSI + 2 KiB BRAM).
    CdRom2 = 3,
    /// PC Engine Super CD-ROM² / Duo (+ 192 KiB Super CD RAM at banks `$68..=$7F`).
    SuperCdRom2 = 4,
    /// PC Engine Arcade Card (+ 2 MiB DRAM + 4 auto-increment ports `$1A00..=$1AFF`).
    ArcadeCard = 5,
}

impl PceHardwareProfile {
    /// Parses a profile slug matching `apps/web` and `tests/suites/pce.toml`.
    pub fn from_slug(slug: &str) -> Option<Self> {
        let lower = slug.trim().to_ascii_lowercase();
        match lower.as_str() {
            "auto" => Some(Self::Auto),
            "pce" | "tg16" | "tg-16" | "pcengine" => Some(Self::Pce),
            "supergrafx" | "sgx" => Some(Self::SuperGrafx),
            "cdrom2" | "cd-rom2" | "cd" => Some(Self::CdRom2),
            "super-cdrom2" | "supercdrom2" | "scd" | "duo" => Some(Self::SuperCdRom2),
            "arcade-card" | "arcadecard" | "arcade" | "ac" => Some(Self::ArcadeCard),
            _ => None,
        }
    }

    /// Canonical slug matching `apps/web/src/abi/types.ts::PceHardwareProfile`.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Pce => "pce",
            Self::SuperGrafx => "supergrafx",
            Self::CdRom2 => "cdrom2",
            Self::SuperCdRom2 => "super-cdrom2",
            Self::ArcadeCard => "arcade-card",
        }
    }

    /// Resolves the concrete hardware mode given mounted media hints.
    pub const fn resolve(
        self,
        has_hucard: bool,
        is_sgx_rom: bool,
        has_cd_disc: bool,
    ) -> PceEffectiveMode {
        match self {
            Self::Auto => {
                if has_cd_disc && !has_hucard {
                    PceEffectiveMode::SuperCdRom2
                } else if is_sgx_rom {
                    PceEffectiveMode::SuperGrafx
                } else {
                    PceEffectiveMode::Pce
                }
            }
            Self::Pce => PceEffectiveMode::Pce,
            Self::SuperGrafx => PceEffectiveMode::SuperGrafx,
            Self::CdRom2 => PceEffectiveMode::CdRom2,
            Self::SuperCdRom2 => PceEffectiveMode::SuperCdRom2,
            Self::ArcadeCard => PceEffectiveMode::ArcadeCard,
        }
    }
}

/// Resolved concrete PCE hardware configuration active inside the machine.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum PceEffectiveMode {
    #[default]
    Pce = 0,
    SuperGrafx = 1,
    CdRom2 = 2,
    SuperCdRom2 = 3,
    ArcadeCard = 4,
}

impl PceEffectiveMode {
    #[inline]
    pub const fn is_supergrafx(self) -> bool {
        matches!(self, Self::SuperGrafx)
    }

    #[inline]
    pub const fn has_cdrom(self) -> bool {
        matches!(self, Self::CdRom2 | Self::SuperCdRom2 | Self::ArcadeCard)
    }

    #[inline]
    pub const fn has_super_cd_ram(self) -> bool {
        matches!(self, Self::SuperCdRom2 | Self::ArcadeCard)
    }

    #[inline]
    pub const fn has_arcade_card(self) -> bool {
        matches!(self, Self::ArcadeCard)
    }

    /// Active CPU Work RAM byte size (`32 KiB` on SuperGrafx, `8 KiB` on standard PCE).
    #[inline]
    pub const fn wram_bytes(self) -> usize {
        if self.is_supergrafx() {
            32 * 1024
        } else {
            8 * 1024
        }
    }

    /// Recommended Rewind snapshot stride (`4` for 2 MiB Arcade Card, `1` for HuCard/SGX/CD).
    #[inline]
    pub const fn recommended_rewind_stride(self) -> u8 {
        if self.has_arcade_card() {
            4
        } else {
            1
        }
    }
}

/// VCE color output decoding mode (`RGB` direct 9-bit vs `Composite` NTSC chroma phase curve).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum PceColorSpace {
    #[default]
    Rgb = 0,
    Composite = 1,
}

impl PceColorSpace {
    pub fn from_slug(s: &str) -> Self {
        if s.trim().eq_ignore_ascii_case("composite") {
            Self::Composite
        } else {
            Self::Rgb
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Rgb => "rgb",
            Self::Composite => "composite",
        }
    }
}

/// Video presentation options configurable via `set_pce_video_options`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PceVideoOptions {
    pub color_space: PceColorSpace,
    /// When `true`, enforces the authentic 16-sprite-cell/scanline HuC6270 limit.
    pub sprite_limit: bool,
}

impl Default for PceVideoOptions {
    fn default() -> Self {
        Self {
            color_space: PceColorSpace::Rgb,
            sprite_limit: true,
        }
    }
}

/// Controller pad mode (`2-Button` standard pad vs `6-Button` Avenue Pad 6).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum PcePadMode {
    #[default]
    TwoButton = 0,
    SixButton = 1,
}

impl PcePadMode {
    pub fn from_slug(s: &str) -> Self {
        let lower = s.trim().to_ascii_lowercase();
        if lower == "6-button" || lower == "6btn" || lower == "avenue6" || lower == "6" {
            Self::SixButton
        } else {
            Self::TwoButton
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::TwoButton => "2-button",
            Self::SixButton => "6-button",
        }
    }
}

/// Controller mode & Turbo rapid-fire configuration via `set_pce_pad_mode`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PcePadConfig {
    pub mode: PcePadMode,
    pub turbo_i: bool,
    pub turbo_ii: bool,
}

/// Complete PCE machine configuration.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PceConfig {
    pub profile: PceHardwareProfile,
    pub video: PceVideoOptions,
    pub pad: PcePadConfig,
}

/// Creates a clean-room formatted 2 KiB PC Engine Backup RAM (BRAM) image with the `HUBM` header.
pub fn create_formatted_bram() -> [u8; PCE_BRAM_SIZE_BYTES] {
    let mut bram = [0u8; PCE_BRAM_SIZE_BYTES];
    bram[..PCE_BRAM_HUBM_HEADER.len()].copy_from_slice(&PCE_BRAM_HUBM_HEADER);
    bram
}

/// Checks whether a BRAM buffer begins with the standard `"HUBM"` signature.
#[inline]
pub fn has_bram_hubm_header(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[..4] == b"HUBM"
}
