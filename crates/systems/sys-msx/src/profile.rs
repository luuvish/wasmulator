// SPDX-License-Identifier: MIT
//! MSX1 / MSX2 / MSX2+ / Korean machine profiles, region timing, configuration, and static
//! [`SystemDescriptor`] (`MSX_DESCRIPTOR`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, KeyboardLayout, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

use crate::vdp::VdpChip;

/// Master Z80 CPU clock frequency on MSX (3.579545 MHz NTSC colorburst crystal).
pub const MSX_Z80_CLOCK_HZ: u32 = 3_579_545;
/// Z80 CPU cycles per scanline (`1368 VDP master clocks / 6 = 228`).
pub const MSX_Z80_CYCLES_PER_LINE: u32 = 228;
/// Total scanlines per frame on NTSC MSX (`262` lines -> `59,736` Z80 cycles/frame).
pub const MSX_NTSC_LINES_PER_FRAME: u16 = 262;
/// Total scanlines per frame on PAL MSX (`313` lines -> `71,364` Z80 cycles/frame).
pub const MSX_PAL_LINES_PER_FRAME: u16 = 313;

/// Supported MSX hardware machine presets (v1 full lineup).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MsxProfile {
    /// MSX1: Z80A @ 3.58 MHz, 64 KiB RAM, TMS9918A (16 KiB VRAM), PSG, 2 cart slots.
    Msx1,
    /// MSX2: Z80A @ 3.58 MHz, 256 KiB..4 MiB Memory Mapper, V9938 (128 KiB VRAM), RTC, FDC.
    Msx2,
    /// MSX2+: MSX2 + V9958 (H-scroll + YJK/YAE Screen 10/11/12), built-in MSX-MUSIC (OPLL), Kanji.
    #[default]
    Msx2Plus,
    /// Korean MSX2 (Daewoo/Zemmix style): MSX2 + Korean Hangul ROM slot + 2-bulsik keyboard.
    KoreanMsx2,
    /// Korean MSX2+ (Daewoo/Zemmix style): MSX2+ + Korean Hangul ROM slot + 2-bulsik keyboard.
    KoreanMsx2Plus,
}

impl MsxProfile {
    /// Returns the VDP silicon installed in this machine profile.
    #[inline]
    pub const fn vdp_chip(self) -> VdpChip {
        match self {
            Self::Msx1 => VdpChip::Tms9918a,
            Self::Msx2 | Self::KoreanMsx2 => VdpChip::V9938,
            Self::Msx2Plus | Self::KoreanMsx2Plus => VdpChip::V9958,
        }
    }

    /// Default system RAM size in KiB for this profile.
    #[inline]
    pub const fn default_ram_kib(self) -> usize {
        match self {
            Self::Msx1 => 64,
            Self::Msx2 | Self::KoreanMsx2 => 256,
            Self::Msx2Plus | Self::KoreanMsx2Plus => 512,
        }
    }

    /// Whether this profile includes an MSX2/2+ Memory Mapper (`$FC..=$FF`).
    #[inline]
    pub const fn has_memory_mapper(self) -> bool {
        !matches!(self, Self::Msx1)
    }

    /// Whether this profile includes the Ricoh RP5C01 Real-Time Clock (`$B4/$B5`).
    #[inline]
    pub const fn has_rtc(self) -> bool {
        !matches!(self, Self::Msx1)
    }

    /// Whether this profile includes built-in MSX-MUSIC (YM2413 OPLL).
    #[inline]
    pub const fn has_internal_opll(self) -> bool {
        matches!(self, Self::Msx2Plus | Self::KoreanMsx2Plus)
    }

    /// Whether this profile supports JIS Kanji ROM I/O (`$D8..=$DB`).
    #[inline]
    pub const fn has_kanji_rom(self) -> bool {
        !matches!(self, Self::Msx1)
    }

    /// Whether this profile mounts a dedicated Korean Hangul ROM subslot.
    #[inline]
    pub const fn has_hangul_rom(self) -> bool {
        matches!(self, Self::KoreanMsx2 | Self::KoreanMsx2Plus)
    }

    /// Default keyboard matrix layout for this profile.
    #[inline]
    pub const fn default_keyboard_layout(self) -> KeyboardLayout {
        match self {
            Self::KoreanMsx2 | Self::KoreanMsx2Plus => KeyboardLayout::Korean2Bulsik,
            Self::Msx1 | Self::Msx2 | Self::Msx2Plus => KeyboardLayout::Intl,
        }
    }

    /// Canonical lowercase CLI/UI slug for this profile.
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Msx1 => "msx1",
            Self::Msx2 => "msx2",
            Self::Msx2Plus => "msx2plus",
            Self::KoreanMsx2 => "korean-msx2",
            Self::KoreanMsx2Plus => "korean-msx2plus",
        }
    }

    /// Human-readable neutral display name.
    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Msx1 => "MSX1",
            Self::Msx2 => "MSX2",
            Self::Msx2Plus => "MSX2+",
            Self::KoreanMsx2 => "Korean MSX2",
            Self::KoreanMsx2Plus => "Korean MSX2+",
        }
    }

    /// Parses a case-insensitive profile slug.
    pub fn from_slug(slug: &str) -> Option<Self> {
        if slug.eq_ignore_ascii_case("msx1") {
            Some(Self::Msx1)
        } else if slug.eq_ignore_ascii_case("msx2") {
            Some(Self::Msx2)
        } else if slug.eq_ignore_ascii_case("msx2plus") || slug.eq_ignore_ascii_case("msx2+") {
            Some(Self::Msx2Plus)
        } else if slug.eq_ignore_ascii_case("korean-msx2")
            || slug.eq_ignore_ascii_case("kr-msx2")
            || slug.eq_ignore_ascii_case("msx2-kr")
        {
            Some(Self::KoreanMsx2)
        } else if slug.eq_ignore_ascii_case("korean-msx2plus")
            || slug.eq_ignore_ascii_case("korean-msx2+")
            || slug.eq_ignore_ascii_case("kr-msx2plus")
        {
            Some(Self::KoreanMsx2Plus)
        } else {
            None
        }
    }
}

/// Video timing standard (`Ntsc` 60 Hz or `Pal` 50 Hz).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MsxRegion {
    #[default]
    Ntsc,
    Pal,
}

impl MsxRegion {
    /// Total video scanlines per frame.
    #[inline]
    pub const fn lines_per_frame(self) -> u16 {
        match self {
            Self::Ntsc => MSX_NTSC_LINES_PER_FRAME,
            Self::Pal => MSX_PAL_LINES_PER_FRAME,
        }
    }

    /// Nominal integer refresh rate in Hz (used by deterministic RTC frame counting).
    #[inline]
    pub const fn nominal_hz(self) -> u32 {
        match self {
            Self::Ntsc => 60,
            Self::Pal => 50,
        }
    }

    /// Exact Z80 cycles per video frame.
    #[inline]
    pub const fn cycles_per_frame(self) -> u32 {
        self.lines_per_frame() as u32 * MSX_Z80_CYCLES_PER_LINE
    }

    /// Exact rational frame rate `(numerator, denominator)`.
    #[inline]
    pub const fn fps_rational(self) -> (u32, u32) {
        (MSX_Z80_CLOCK_HZ, self.cycles_per_frame())
    }

    /// Parses a case-insensitive region slug (`"ntsc"`, `"pal"`).
    pub fn from_slug(slug: &str) -> Option<Self> {
        if slug.eq_ignore_ascii_case("ntsc") {
            Some(Self::Ntsc)
        } else if slug.eq_ignore_ascii_case("pal") {
            Some(Self::Pal)
        } else {
            None
        }
    }
}

/// Selectable MSX Floppy Disk Controller silicon variant.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MsxFdcKind {
    /// Western Digital WD2793 (`$7FF8..=$7FFF`, Philips/Sony/Sanyo/National Disk ROMs).
    #[default]
    Wd2793,
    /// Toshiba TC8566AF (`$7FF2..=$7FF5`, NEC uPD765A-compatible Panasonic MSX2+/turboR).
    Tc8566,
}

impl MsxFdcKind {
    /// Parses a case-insensitive FDC controller slug (`"wd2793"` or `"tc8566"`).
    pub fn from_slug(slug: &str) -> Option<Self> {
        if slug.eq_ignore_ascii_case("wd2793") || slug.eq_ignore_ascii_case("wd") {
            Some(Self::Wd2793)
        } else if slug.eq_ignore_ascii_case("tc8566")
            || slug.eq_ignore_ascii_case("tc8566af")
            || slug.eq_ignore_ascii_case("upd765")
        {
            Some(Self::Tc8566)
        } else {
            None
        }
    }
}

/// Complete MSX machine configuration.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MsxConfig {
    pub profile: MsxProfile,
    pub region: MsxRegion,
    /// Main RAM capacity in KiB (64 KiB on MSX1; 64..=4096 KiB power-of-two on MSX2/2+).
    pub ram_kib: usize,
    pub keyboard_layout: KeyboardLayout,
    pub enable_fmpac: bool,
    pub enable_msx_audio: bool,
    pub enable_moonsound: bool,
    pub enable_fdc: bool,
    pub fdc_kind: MsxFdcKind,
}

impl MsxConfig {
    /// Constructs a canonical configuration for `profile` (NTSC by default).
    pub const fn for_profile(profile: MsxProfile) -> Self {
        Self {
            profile,
            region: MsxRegion::Ntsc,
            ram_kib: profile.default_ram_kib(),
            keyboard_layout: profile.default_keyboard_layout(),
            enable_fmpac: profile.has_internal_opll(),
            enable_msx_audio: false,
            enable_moonsound: false,
            enable_fdc: profile.has_memory_mapper(),
            fdc_kind: MsxFdcKind::Wd2793,
        }
    }

    /// Builder helper selecting video timing region.
    #[inline]
    pub const fn with_region(mut self, region: MsxRegion) -> Self {
        self.region = region;
        self
    }

    /// Builder helper selecting floppy disk controller silicon (`WD2793` or `TC8566`).
    #[inline]
    pub const fn with_fdc_kind(mut self, fdc_kind: MsxFdcKind) -> Self {
        self.fdc_kind = fdc_kind;
        self
    }

    /// Returns RAM size normalized to a valid MSX power-of-two multiple of 16 KiB (`64..=4096` KiB).
    pub const fn normalized_ram_kib(&self) -> usize {
        if !self.profile.has_memory_mapper() {
            return 64;
        }
        let clamped = if self.ram_kib < 64 {
            64
        } else if self.ram_kib > 4096 {
            4096
        } else {
            self.ram_kib
        };
        let mut p = 64usize;
        while p < clamped && p < 4096 {
            p <<= 1;
        }
        p
    }
}

impl Default for MsxConfig {
    fn default() -> Self {
        Self::for_profile(MsxProfile::Msx2Plus)
    }
}

static MSX_JOYSTICK_BUTTONS: &[ButtonDescriptor] = &[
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

static MSX_KEYBOARD_LAYOUTS: &[KeyboardLayout] = &[
    KeyboardLayout::Intl,
    KeyboardLayout::Jis,
    KeyboardLayout::Korean2Bulsik,
];

static MSX_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "Main",
    max_width: 512,
    max_height: 424,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static MSX_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Joystick Port A",
        kind: InputDeviceKind::Gamepad {
            buttons: MSX_JOYSTICK_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Joystick Port B",
        kind: InputDeviceKind::Gamepad {
            buttons: MSX_JOYSTICK_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Keyboard",
        kind: InputDeviceKind::KeyboardMatrix {
            rows: 11,
            cols: 8,
            layouts: MSX_KEYBOARD_LAYOUTS,
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "MSX Mouse",
        kind: InputDeviceKind::Pointer {
            display_id: 0,
            relative: true,
            buttons: 2,
        },
        required: false,
    },
];

/// Media slot IDs matching [`MSX_DESCRIPTOR`].
pub mod media_slots {
    pub const CART_A: u8 = 0;
    pub const CART_B: u8 = 1;
    pub const FLOPPY_A: u8 = 2;
    pub const FLOPPY_B: u8 = 3;
    pub const CASSETTE: u8 = 4;
}

static MSX_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CART_A,
        name: "Cartridge A",
        extensions: &["rom", "mx1", "mx2"],
        writable: false,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::CART_B,
        name: "Cartridge B",
        extensions: &["rom", "mx1", "mx2"],
        writable: false,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::FLOPPY_A,
        name: "Floppy Drive A",
        extensions: &["dsk"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::FLOPPY_B,
        name: "Floppy Drive B",
        extensions: &["dsk"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::CASSETTE,
        name: "Cassette Deck",
        extensions: &["cas"],
        writable: false,
        required: false,
        hot_swappable: true,
    },
];

/// Canonical firmware slot string IDs matching `docs/systems/msx.md` and [`MSX_DESCRIPTOR`].
pub mod firmware_ids {
    pub const MAIN: &str = "main";
    pub const SUB: &str = "sub";
    pub const DISK: &str = "disk";
    pub const FMPAC: &str = "fmpac";
    pub const KANJI: &str = "kanji";
    pub const HANGUL: &str = "hangul";
    pub const OPL4_WAVEBANK: &str = "opl4_wavebank";
    pub const CBIOS_MAIN: &str = "cbios_main";
    pub const CBIOS_LOGO: &str = "cbios_logo";
    pub const CBIOS_SUB: &str = "cbios_sub";
}

static MSX_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::MAIN,
        display_name: "Main BIOS ROM",
        required: false,
        hle_available: false,
        expected_size: Some(32_768),
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::SUB,
        display_name: "Sub BIOS ROM (MSX2/2+)",
        required: false,
        hle_available: false,
        expected_size: Some(16_384),
    },
    FirmwareSlotDescriptor {
        slot_id: 2,
        id: firmware_ids::DISK,
        display_name: "Disk BIOS ROM",
        required: false,
        hle_available: false,
        expected_size: Some(16_384),
    },
    FirmwareSlotDescriptor {
        slot_id: 3,
        id: firmware_ids::FMPAC,
        display_name: "MSX-MUSIC / FM-PAC BIOS",
        required: false,
        hle_available: false,
        expected_size: Some(16_384),
    },
    FirmwareSlotDescriptor {
        slot_id: 4,
        id: firmware_ids::KANJI,
        display_name: "Kanji Font ROM",
        required: false,
        hle_available: false,
        expected_size: Some(131_072),
    },
    FirmwareSlotDescriptor {
        slot_id: 5,
        id: firmware_ids::HANGUL,
        display_name: "Korean Hangul ROM",
        required: false,
        hle_available: false,
        expected_size: Some(131_072),
    },
    FirmwareSlotDescriptor {
        slot_id: 6,
        id: firmware_ids::OPL4_WAVEBANK,
        display_name: "OPL4 PCM Wavebank (BYO / Open)",
        required: false,
        hle_available: false,
        expected_size: None,
    },
    FirmwareSlotDescriptor {
        slot_id: 7,
        id: firmware_ids::CBIOS_MAIN,
        display_name: "C-BIOS Main ROM (Open)",
        required: false,
        hle_available: false,
        expected_size: Some(32_768),
    },
    FirmwareSlotDescriptor {
        slot_id: 8,
        id: firmware_ids::CBIOS_LOGO,
        display_name: "C-BIOS Logo ROM (Open)",
        required: false,
        hle_available: false,
        expected_size: Some(16_384),
    },
    FirmwareSlotDescriptor {
        slot_id: 9,
        id: firmware_ids::CBIOS_SUB,
        display_name: "C-BIOS Sub ROM (Open)",
        required: false,
        hle_available: false,
        expected_size: Some(16_384),
    },
];

/// Authoritative static capability descriptor for `sys-msx` (`SystemId::Msx`).
pub static MSX_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Msx,
    display_name: "MSX",
    native_fps_num: MSX_Z80_CLOCK_HZ,
    native_fps_den: MSX_NTSC_LINES_PER_FRAME as u32 * MSX_Z80_CYCLES_PER_LINE,
    displays: MSX_DISPLAYS,
    input_ports: MSX_INPUT_PORTS,
    media_slots: MSX_MEDIA_SLOTS,
    firmware_slots: MSX_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msx_descriptor_matches_specification() {
        assert_eq!(MSX_DESCRIPTOR.id, SystemId::Msx);
        assert_eq!(MSX_DESCRIPTOR.displays.len(), 1);
        assert_eq!(MSX_DESCRIPTOR.displays[0].max_width, 512);
        assert_eq!(MSX_DESCRIPTOR.displays[0].max_height, 424);
        assert_eq!(MSX_DESCRIPTOR.displays[0].aspect_num, 4);
        assert_eq!(MSX_DESCRIPTOR.displays[0].aspect_den, 3);
        assert!((MSX_DESCRIPTOR.native_fps() - 59.9227).abs() < 0.01);

        // 2P Gamepad + 11x8 KeyboardMatrix (3 layouts) + relative Mouse
        assert_eq!(MSX_DESCRIPTOR.input_ports.len(), 4);
        match MSX_DESCRIPTOR.input_ports[2].kind {
            InputDeviceKind::KeyboardMatrix {
                rows,
                cols,
                layouts,
            } => {
                assert_eq!(rows, 11);
                assert_eq!(cols, 8);
                assert_eq!(
                    layouts,
                    &[
                        KeyboardLayout::Intl,
                        KeyboardLayout::Jis,
                        KeyboardLayout::Korean2Bulsik
                    ]
                );
            }
            other => panic!("expected KeyboardMatrix, got {other:?}"),
        }
        assert!(matches!(
            MSX_DESCRIPTOR.input_ports[3].kind,
            InputDeviceKind::Pointer {
                display_id: 0,
                relative: true,
                buttons: 2
            }
        ));

        // Media slots 0..=4
        assert_eq!(MSX_DESCRIPTOR.media_slots.len(), 5);
        for (idx, slot) in MSX_DESCRIPTOR.media_slots.iter().enumerate() {
            assert_eq!(slot.slot_id as usize, idx);
        }
        assert!(MSX_DESCRIPTOR.media_slots[2].writable);
        assert!(MSX_DESCRIPTOR.media_slots[3].writable);
        assert_eq!(MSX_DESCRIPTOR.media_slots[4].extensions, &["cas"]);

        // All 10 firmware slots present
        let ids: Vec<&str> = MSX_DESCRIPTOR.firmware_slots.iter().map(|f| f.id).collect();
        assert_eq!(
            ids,
            vec![
                "main",
                "sub",
                "disk",
                "fmpac",
                "kanji",
                "hangul",
                "opl4_wavebank",
                "cbios_main",
                "cbios_logo",
                "cbios_sub",
            ]
        );
    }

    #[test]
    fn profile_capabilities_and_slugs() {
        assert_eq!(MsxProfile::Msx1.vdp_chip(), VdpChip::Tms9918a);
        assert!(!MsxProfile::Msx1.has_memory_mapper());
        assert_eq!(MsxProfile::Msx2.vdp_chip(), VdpChip::V9938);
        assert!(MsxProfile::Msx2.has_rtc());
        assert_eq!(MsxProfile::Msx2Plus.vdp_chip(), VdpChip::V9958);
        assert!(MsxProfile::Msx2Plus.has_internal_opll());
        assert!(MsxProfile::KoreanMsx2.has_hangul_rom());
        assert_eq!(
            MsxProfile::KoreanMsx2Plus.default_keyboard_layout(),
            KeyboardLayout::Korean2Bulsik
        );

        for profile in [
            MsxProfile::Msx1,
            MsxProfile::Msx2,
            MsxProfile::Msx2Plus,
            MsxProfile::KoreanMsx2,
            MsxProfile::KoreanMsx2Plus,
        ] {
            assert_eq!(MsxProfile::from_slug(profile.slug()), Some(profile));
        }

        let mut cfg = MsxConfig::for_profile(MsxProfile::Msx2Plus);
        cfg.ram_kib = 300;
        assert_eq!(cfg.normalized_ram_kib(), 512);
        cfg.ram_kib = 8192;
        assert_eq!(cfg.normalized_ram_kib(), 4096);
    }
}
