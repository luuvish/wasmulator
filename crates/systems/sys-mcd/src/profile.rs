// SPDX-License-Identifier: MIT
//! Sega Mega-CD / Sega CD hardware timing constants, region/pad/video/BRAM configuration,
//! media & BYO firmware slot descriptors, and authoritative [`MCD_DESCRIPTOR`] /
//! [`MCD_PAL_DESCRIPTOR`] aligned 1:1 with `docs/systems/mcd.md`, `tests/suites/mcd.toml`,
//! and `apps/web/src/abi/types.ts`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};
use wasmulator_md::{
    MdEffectiveRegion, MdPadMode, MdVideoOptions, MD_ACTIVE_MASTER_CYCLES_PER_LINE,
    MD_HBLANK_MASTER_CYCLES_PER_LINE, MD_M68K_CLOCK_DIV, MD_MASTER_CYCLES_PER_LINE,
    MD_NTSC_FPS_DEN, MD_NTSC_FPS_NUM, MD_NTSC_LINES_PER_FRAME, MD_NTSC_M68K_HZ,
    MD_NTSC_MASTER_CLOCK_HZ, MD_PAL_FPS_DEN, MD_PAL_FPS_NUM, MD_PAL_LINES_PER_FRAME,
    MD_PAL_M68K_HZ, MD_PAL_MASTER_CLOCK_HZ, MD_Z80_CLOCK_DIV,
};
use wasmulator_sound_rf5c68::{RF5C164_MCD_CLOCK_HZ, RF5C68_WAVE_RAM_SIZE};

/// NTSC Master crystal frequency (`53.693175 MHz`).
pub const MCD_NTSC_MASTER_CLOCK_HZ: u32 = MD_NTSC_MASTER_CLOCK_HZ;
/// PAL Master crystal frequency (`53.203424 MHz`).
pub const MCD_PAL_MASTER_CLOCK_HZ: u32 = MD_PAL_MASTER_CLOCK_HZ;

/// Main Motorola 68000 clock divider (`master / 7`).
pub const MCD_MAIN_M68K_CLOCK_DIV: u32 = MD_M68K_CLOCK_DIV;
/// Zilog Z80 / SN76489 clock divider (`master / 15`).
pub const MCD_Z80_CLOCK_DIV: u32 = MD_Z80_CLOCK_DIV;

/// NTSC Main Motorola 68000 clock frequency (`7_670_454 Hz`).
pub const MCD_NTSC_MAIN_M68K_HZ: u32 = MD_NTSC_M68K_HZ;
/// PAL Main Motorola 68000 clock frequency (`7_600_489 Hz`).
pub const MCD_PAL_MAIN_M68K_HZ: u32 = MD_PAL_M68K_HZ;

/// Sub Motorola 68000 & Mega-CD Gate Array / RF5C164 crystal frequency (`12.500 MHz`).
pub const MCD_SUB_M68K_CLOCK_HZ: u32 = 12_500_000;
/// Ricoh RF5C164 PCM crystal frequency (`12.500 MHz`).
pub const MCD_RF5C164_CLOCK_HZ: u32 = RF5C164_MCD_CLOCK_HZ;
/// CDD 1× optical sector cadence (`75 Hz`).
pub const MCD_CDD_SECTOR_HZ: u32 = 75;
/// Red Book CD-DA stereo sample rate (`44,100 Hz`).
pub const MCD_CDDA_SAMPLE_RATE_HZ: u32 = 44_100;
/// Sub-CPU cycles per Gate Array Stopwatch / Timer tick (`384` cycles = `30.72 µs`).
pub const MCD_TIMER_PRESCALER_CYCLES: u32 = 384;

/// Master cycles per scanline (`3420`).
pub const MCD_MASTER_CYCLES_PER_LINE: u32 = MD_MASTER_CYCLES_PER_LINE;
/// Active display portion of a scanline (`2560` master cycles).
pub const MCD_ACTIVE_MASTER_CYCLES_PER_LINE: u32 = MD_ACTIVE_MASTER_CYCLES_PER_LINE;
/// HBlank portion of a scanline (`860` master cycles).
pub const MCD_HBLANK_MASTER_CYCLES_PER_LINE: u32 = MD_HBLANK_MASTER_CYCLES_PER_LINE;

/// Total scanlines per NTSC frame (`262`).
pub const MCD_NTSC_LINES_PER_FRAME: u16 = MD_NTSC_LINES_PER_FRAME;
/// Total scanlines per PAL frame (`313`).
pub const MCD_PAL_LINES_PER_FRAME: u16 = MD_PAL_LINES_PER_FRAME;

/// Exact rational NTSC frame rate numerator (`53_693_175`).
pub const MCD_NTSC_FPS_NUM: u32 = MD_NTSC_FPS_NUM;
/// Exact rational NTSC frame rate denominator (`896_040`, ≈ `59.9227 Hz`).
pub const MCD_NTSC_FPS_DEN: u32 = MD_NTSC_FPS_DEN;

/// Exact rational PAL frame rate numerator (`53_203_424`).
pub const MCD_PAL_FPS_NUM: u32 = MD_PAL_FPS_NUM;
/// Exact rational PAL frame rate denominator (`1_070_460`, ≈ `49.7015 Hz`).
pub const MCD_PAL_FPS_DEN: u32 = MD_PAL_FPS_DEN;

/// Nominal display width (`320px` H40 / `256px` H32).
pub const MCD_DISPLAY_WIDTH: u16 = 320;
/// Nominal progressive display height (`224px` V28).
pub const MCD_DISPLAY_HEIGHT: u16 = 224;
/// Maximum display width (`320px`).
pub const MCD_DISPLAY_MAX_WIDTH: u16 = 320;
/// Maximum interlaced display height (`480px` PAL V30 Mode 2 / `448px` NTSC Mode 2).
pub const MCD_DISPLAY_MAX_HEIGHT: u16 = 480;

/// Size of a regional Mega-CD BIOS ROM (`128 KiB`).
pub const MCD_BIOS_BYTES: usize = 128 * 1024;
/// Size of Sub-CPU Program RAM (`512 KiB`, four `128 KiB` banks).
pub const MCD_PRG_RAM_BYTES: usize = 512 * 1024;
/// Size of one Main-CPU PRG-RAM window bank (`128 KiB`).
pub const MCD_PRG_RAM_BANK_BYTES: usize = 128 * 1024;
/// Size of Shared Word RAM (`256 KiB` in `2M` mode; two `128 KiB` banks in `1M` mode).
pub const MCD_WORD_RAM_BYTES: usize = 256 * 1024;
/// Size of one `1M` Word RAM bank (`128 KiB`).
pub const MCD_WORD_RAM_BANK_BYTES: usize = 128 * 1024;
/// Size of Ricoh RF5C164 PCM Wave RAM (`64 KiB`).
pub const MCD_PCM_RAM_BYTES: usize = RF5C68_WAVE_RAM_SIZE;
/// Size of Sanyo LC89510 CDC sector ring buffer (`16 KiB`).
pub const MCD_CDC_RAM_BYTES: usize = 16 * 1024;
/// Size of Internal Backup RAM (`8 KiB`).
pub const MCD_BRAM_INTERNAL_BYTES: usize = 8 * 1024;
/// Size of optional Backup RAM Cartridge (`128 KiB`).
pub const MCD_BRAM_CART_BYTES: usize = 128 * 1024;

/// Default adaptive Dirty-Page Rewind stride (matches `apps/web` `MCD_REWIND_STRIDE_DEFAULT = 2`).
pub const MCD_DEFAULT_REWIND_STRIDE: u8 = 2;

/// Media slot IDs aligned 1:1 with `apps/web/src/abi/types.ts::MCD_MEDIA_SLOT` (#12).
pub mod media_slots {
    /// Optical CD-ROM disc (`.cue`, `.bin`, `.chd`, `.iso`, `.m3u`).
    pub const DISC: u8 = 0;
    /// Internal `8 KiB` Backup RAM (`.brm`, `.sav`, `.srm`).
    pub const BRAM_INTERNAL: u8 = 1;
    /// Optional `128 KiB` Backup RAM Cartridge (`.brm`, `.sav`, `.srm`).
    pub const BRAM_CART: u8 = 2;
}

/// Optional local BYO Mega-CD BIOS firmware slot keys aligned 1:1 with `apps/web` (#12).
pub mod firmware_ids {
    /// Japan NTSC-J Mega-CD BIOS (`128 KiB`).
    pub const BIOS_JP: &str = "mcd-bios-jp";
    /// North America NTSC-U Sega CD BIOS (`128 KiB`).
    pub const BIOS_US: &str = "mcd-bios-us";
    /// Europe PAL Mega-CD BIOS (`128 KiB`).
    pub const BIOS_EU: &str = "mcd-bios-eu";
}

/// User-selected Sega Mega-CD region preference (`"auto"`, `"jp"`, `"us"`, `"eu"`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum McdRegion {
    #[default]
    Auto = 0,
    Us = 1,
    Jp = 2,
    Eu = 3,
}

impl McdRegion {
    /// Parses a region string (`"auto"`, `"us"`, `"jp"`, `"eu"`, `"ntsc-u"`, `"ntsc-j"`,
    /// `"pal"`, or numeric `"0".."3"`).
    pub fn parse_str(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("us")
            || s.eq_ignore_ascii_case("usa")
            || s.eq_ignore_ascii_case("ntsc-u")
            || s == "1"
        {
            Self::Us
        } else if s.eq_ignore_ascii_case("jp")
            || s.eq_ignore_ascii_case("jpn")
            || s.eq_ignore_ascii_case("ntsc-j")
            || s == "2"
        {
            Self::Jp
        } else if s.eq_ignore_ascii_case("eu")
            || s.eq_ignore_ascii_case("eur")
            || s.eq_ignore_ascii_case("pal")
            || s == "3"
        {
            Self::Eu
        } else {
            Self::Auto
        }
    }

    /// Canonical lowercase slug matching `apps/web` & `tests/suites/mcd.toml`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Us => "us",
            Self::Jp => "jp",
            Self::Eu => "eu",
        }
    }

    /// Resolves this region preference against an optional disc-detected region.
    #[inline]
    pub const fn resolve(self, disc_region: Option<MdEffectiveRegion>) -> MdEffectiveRegion {
        match self {
            Self::Auto => match disc_region {
                Some(r) => r,
                None => MdEffectiveRegion::NtscU,
            },
            Self::Us => MdEffectiveRegion::NtscU,
            Self::Jp => MdEffectiveRegion::NtscJ,
            Self::Eu => MdEffectiveRegion::Pal,
        }
    }
}

/// Active Mega-CD hardware region (`NtscU`, `NtscJ`, or `Pal`).
pub type McdEffectiveRegion = MdEffectiveRegion;

/// Active Mega-CD controller pad protocol (`ThreeButton` or `SixButton`).
pub type McdPadMode = MdPadMode;

/// Parses a pad mode slug from `tests/suites/mcd.toml` (`"3-button"` / `"6-button"`) or
/// `apps/web` (`"3button"` / `"6button"`).
pub fn parse_mcd_pad_mode(raw: &str) -> McdPadMode {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("3-button")
        || s.eq_ignore_ascii_case("3button")
        || s.eq_ignore_ascii_case("3")
    {
        McdPadMode::ThreeButton
    } else {
        McdPadMode::SixButton
    }
}

/// Interlace Mode 2 deinterlacing mode (`"weave"` or `"bob"`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum McdDeinterlaceMode {
    #[default]
    Weave = 0,
    Bob = 1,
}

impl McdDeinterlaceMode {
    pub fn parse_str(raw: &str) -> Self {
        if raw.trim().eq_ignore_ascii_case("bob") {
            Self::Bob
        } else {
            Self::Weave
        }
    }

    #[inline]
    pub const fn is_bob(self) -> bool {
        matches!(self, Self::Bob)
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Weave => "weave",
            Self::Bob => "bob",
        }
    }
}

/// Sega Mega-CD video options aligned 1:1 with `apps/web/src/abi/types.ts::McdVideoOptions`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct McdVideoOptions {
    /// `true` = Bob deinterlacing in Interlace Mode 2, `false` = Weave (default `false`).
    pub deinterlace_bob: bool,
    /// `true` = horizontal composite/dither pseudo-transparency blend pass (default `false`).
    pub composite_blend: bool,
}

impl McdVideoOptions {
    #[inline]
    pub const fn new(deinterlace_bob: bool, composite_blend: bool) -> Self {
        Self {
            deinterlace_bob,
            composite_blend,
        }
    }

    /// Converts Mega-CD video options into underlying `MdVdp` / `MdAudio` options.
    #[inline]
    pub const fn to_md_video_options(self) -> MdVideoOptions {
        MdVideoOptions {
            deinterlace_bob: self.deinterlace_bob,
            composite_blend: self.composite_blend,
            sprite_limit: true,
            ym2612_ladder: true,
        }
    }

    /// Serializes options to JSON (`{"deinterlace_bob":bool,"composite_blend":bool}`).
    pub fn to_json(self) -> String {
        format!(
            "{{\"deinterlace_bob\":{},\"composite_blend\":{}}}",
            self.deinterlace_bob, self.composite_blend
        )
    }
}

/// Runtime configuration bundle for [`crate::McdMachine`] (also consumed directly by Wave 2B
/// CLI/Native Engine/Local Server).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct McdConfig {
    pub region: McdRegion,
    pub pad_mode: McdPadMode,
    pub video_options: McdVideoOptions,
    /// Enables the `128 KiB` Backup RAM Cartridge at `$400000..=$7FFFFF` (default `true`).
    pub bram_cart_enabled: bool,
}

impl Default for McdConfig {
    fn default() -> Self {
        Self {
            region: McdRegion::Auto,
            pad_mode: McdPadMode::SixButton,
            video_options: McdVideoOptions::default(),
            bram_cart_enabled: true,
        }
    }
}

impl McdConfig {
    /// Builds an [`McdConfig`] directly from `tests/suites/mcd.toml` / LocalServer string knobs.
    pub fn from_knobs(
        region: &str,
        pad_mode: &str,
        deinterlace: &str,
        composite_blend: bool,
        bram_cart_enabled: bool,
    ) -> Self {
        Self {
            region: McdRegion::parse_str(region),
            pad_mode: parse_mcd_pad_mode(pad_mode),
            video_options: McdVideoOptions {
                deinterlace_bob: McdDeinterlaceMode::parse_str(deinterlace).is_bob(),
                composite_blend,
            },
            bram_cart_enabled,
        }
    }

    #[inline]
    pub const fn with_region(mut self, region: McdRegion) -> Self {
        self.region = region;
        self
    }

    #[inline]
    pub const fn with_pad_mode(mut self, pad_mode: McdPadMode) -> Self {
        self.pad_mode = pad_mode;
        self
    }

    #[inline]
    pub const fn with_deinterlace(mut self, mode: McdDeinterlaceMode) -> Self {
        self.video_options.deinterlace_bob = mode.is_bob();
        self
    }

    #[inline]
    pub const fn with_composite_blend(mut self, enabled: bool) -> Self {
        self.video_options.composite_blend = enabled;
        self
    }

    #[inline]
    pub const fn with_bram_cart_enabled(mut self, enabled: bool) -> Self {
        self.bram_cart_enabled = enabled;
        self
    }
}

/// Returns the static [`SystemDescriptor`] for the resolved region (NTSC 59.92 Hz / PAL 49.70 Hz).
#[inline]
pub const fn descriptor_for_region(region: McdEffectiveRegion) -> &'static SystemDescriptor {
    if region.is_pal() {
        &MCD_PAL_DESCRIPTOR
    } else {
        &MCD_DESCRIPTOR
    }
}

/// Canonical 12-button Mega Drive / Mega-CD 6-Button Pad layout (`0x0180_0AFF`, `C -> R`).
static MCD_BUTTONS: &[ButtonDescriptor] = &[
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
        bit: button_bits::R.trailing_zeros() as u8,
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
        bit: button_bits::START.trailing_zeros() as u8,
        id: "start",
        label: "Start",
    },
    ButtonDescriptor {
        bit: button_bits::MODE.trailing_zeros() as u8,
        id: "mode",
        label: "Mode",
    },
];

static MCD_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "MD VDP + ASIC Output",
    max_width: MCD_DISPLAY_MAX_WIDTH,
    max_height: MCD_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static MCD_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 6-Button Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: MCD_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 6-Button Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: MCD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Player 3 6-Button Pad (Multitap)",
        kind: InputDeviceKind::Gamepad {
            buttons: MCD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "Player 4 6-Button Pad (Multitap)",
        kind: InputDeviceKind::Gamepad {
            buttons: MCD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
];

static MCD_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::DISC,
        name: "Mega-CD Disc (.cue/.chd/.iso)",
        extensions: &["cue", "bin", "chd", "iso", "m3u"],
        writable: false,
        required: true,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::BRAM_INTERNAL,
        name: "Internal Backup RAM (8 KiB)",
        extensions: &["brm", "sav", "srm"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::BRAM_CART,
        name: "Backup RAM Cartridge (128 KiB)",
        extensions: &["brm", "sav", "srm"],
        writable: true,
        required: false,
        hot_swappable: true,
    },
];

static MCD_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::BIOS_JP,
        display_name: "Mega-CD BIOS (Japan · Optional BYO · 128 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(MCD_BIOS_BYTES as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::BIOS_US,
        display_name: "Sega CD BIOS (USA · Optional BYO · 128 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(MCD_BIOS_BYTES as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 2,
        id: firmware_ids::BIOS_EU,
        display_name: "Mega-CD BIOS (Europe · Optional BYO · 128 KiB)",
        required: false,
        hle_available: true,
        expected_size: Some(MCD_BIOS_BYTES as u32),
    },
];

/// Authoritative NTSC Sega Mega-CD / Sega CD [`SystemDescriptor`] (`SystemId::Mcd = 31`, `59.9227 Hz`).
pub static MCD_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Mcd,
    display_name: "Sega Mega-CD / Sega CD",
    native_fps_num: MCD_NTSC_FPS_NUM,
    native_fps_den: MCD_NTSC_FPS_DEN,
    displays: MCD_DISPLAYS,
    input_ports: MCD_INPUT_PORTS,
    media_slots: MCD_MEDIA_SLOTS,
    firmware_slots: MCD_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: MCD_DEFAULT_REWIND_STRIDE,
};

/// Authoritative PAL Sega Mega-CD / Sega CD [`SystemDescriptor`] (`SystemId::Mcd = 31`, `49.7015 Hz`).
pub static MCD_PAL_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Mcd,
    display_name: "Sega Mega-CD / Sega CD",
    native_fps_num: MCD_PAL_FPS_NUM,
    native_fps_den: MCD_PAL_FPS_DEN,
    displays: MCD_DISPLAYS,
    input_ports: MCD_INPUT_PORTS,
    media_slots: MCD_MEDIA_SLOTS,
    firmware_slots: MCD_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: MCD_DEFAULT_REWIND_STRIDE,
};
