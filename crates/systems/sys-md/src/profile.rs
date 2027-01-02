// SPDX-License-Identifier: MIT
//! Sega Mega Drive / Genesis hardware timing, region detection, video options, media slots,
//! and authoritative [`MD_DESCRIPTOR`] matching `docs/systems/md.md` and `apps/web/src/abi/types.ts`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, InputDeviceKind, InputPortDescriptor,
    MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// NTSC Master crystal frequency (`53.693175 MHz`).
pub const MD_NTSC_MASTER_CLOCK_HZ: u32 = 53_693_175;
/// PAL Master crystal frequency (`53.203424 MHz`).
pub const MD_PAL_MASTER_CLOCK_HZ: u32 = 53_203_424;

/// Motorola 68000 clock divider (`master / 7` = `7.670454 MHz` NTSC / `7.600489 MHz` PAL).
pub const MD_M68K_CLOCK_DIV: u32 = 7;
/// Zilog Z80 / SN76489 clock divider (`master / 15` = `3.579545 MHz` NTSC / `3.546895 MHz` PAL).
pub const MD_Z80_CLOCK_DIV: u32 = 15;

/// NTSC Motorola 68000 & YM2612 clock frequency (`53_693_175 / 7`).
pub const MD_NTSC_M68K_HZ: u32 = 7_670_454;
/// PAL Motorola 68000 & YM2612 clock frequency (`53_203_424 / 7`).
pub const MD_PAL_M68K_HZ: u32 = 7_600_489;

/// Master clock cycles per scanline (`3420` = `488.57` 68k cycles = `228` Z80 cycles).
pub const MD_MASTER_CYCLES_PER_LINE: u32 = 3_420;
/// Active display portion of a scanline in master cycles (`~75%` active, `~25%` HBlank).
pub const MD_ACTIVE_MASTER_CYCLES_PER_LINE: u32 = 2_560;
/// HBlank portion of a scanline in master cycles (`3420 - 2560 = 860`).
pub const MD_HBLANK_MASTER_CYCLES_PER_LINE: u32 =
    MD_MASTER_CYCLES_PER_LINE - MD_ACTIVE_MASTER_CYCLES_PER_LINE;

/// Total scanlines per NTSC frame (`262` lines -> `53693175 / (3420 * 262) ≈ 59.9227 Hz`).
pub const MD_NTSC_LINES_PER_FRAME: u16 = 262;
/// Total scanlines per PAL frame (`313` lines -> `53203424 / (3420 * 313) ≈ 49.7015 Hz`).
pub const MD_PAL_LINES_PER_FRAME: u16 = 313;

/// Exact rational NTSC frame rate numerator (`53_693_175`).
pub const MD_NTSC_FPS_NUM: u32 = MD_NTSC_MASTER_CLOCK_HZ;
/// Exact rational NTSC frame rate denominator (`3420 * 262 = 896_040`).
pub const MD_NTSC_FPS_DEN: u32 = MD_MASTER_CYCLES_PER_LINE * (MD_NTSC_LINES_PER_FRAME as u32);

/// Exact rational PAL frame rate numerator (`53_203_424`).
pub const MD_PAL_FPS_NUM: u32 = MD_PAL_MASTER_CLOCK_HZ;
/// Exact rational PAL frame rate denominator (`3420 * 313 = 1_070_460`).
pub const MD_PAL_FPS_DEN: u32 = MD_MASTER_CYCLES_PER_LINE * (MD_PAL_LINES_PER_FRAME as u32);

/// Nominal progressive display width (`H40` = 320px).
pub const MD_DISPLAY_WIDTH: u16 = 320;
/// Nominal progressive display height (`V28` = 224px).
pub const MD_DISPLAY_HEIGHT: u16 = 224;
/// Maximum display width (`H40` = 320px).
pub const MD_DISPLAY_MAX_WIDTH: u16 = 320;
/// Maximum display height (`V30` PAL Interlace Mode 2 = 480px; NTSC Interlace Mode 2 = 448px).
pub const MD_DISPLAY_MAX_HEIGHT: u16 = 480;

/// Media slot IDs aligned 1:1 with `apps/web/src/abi/types.ts::MD_MEDIA_SLOT`.
pub mod media_slots {
    /// Sega Mega Drive / Genesis Cartridge ROM (`.md`, `.gen`, `.bin`, `.smd`).
    pub const CARTRIDGE: u8 = 0;
    /// Battery-backed Cartridge Save (SRAM / FRAM / Serial EEPROM: `.srm`, `.sav`, `.eep`).
    pub const SAVE: u8 = 1;
}

/// User-selected region preference (`0 = auto`, `1 = ntsc-u`, `2 = ntsc-j`, `3 = pal`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MdRegionSetting {
    #[default]
    Auto = 0,
    NtscU = 1,
    NtscJ = 2,
    Pal = 3,
}

impl MdRegionSetting {
    /// Converts the locked JS/WASM numeric region code (`0..=3`) into [`MdRegionSetting`].
    #[inline]
    pub const fn from_code(code: u8) -> Self {
        match code {
            1 => Self::NtscU,
            2 => Self::NtscJ,
            3 => Self::Pal,
            _ => Self::Auto,
        }
    }

    /// Converts this setting back to its canonical JS/WASM numeric code (`0..=3`).
    #[inline]
    pub const fn to_code(self) -> u8 {
        self as u8
    }

    /// Parses a region slug (`"auto"`, `"ntsc-u"`, `"ntsc-j"`, `"pal"`).
    pub fn from_slug(slug: &str) -> Self {
        if slug.eq_ignore_ascii_case("ntsc-u") || slug.eq_ignore_ascii_case("usa") {
            Self::NtscU
        } else if slug.eq_ignore_ascii_case("ntsc-j") || slug.eq_ignore_ascii_case("jpn") {
            Self::NtscJ
        } else if slug.eq_ignore_ascii_case("pal") || slug.eq_ignore_ascii_case("eur") {
            Self::Pal
        } else {
            Self::Auto
        }
    }
}

/// Resolved active Mega Drive hardware region governing TV timing and `$A10001` Version register.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MdEffectiveRegion {
    /// North America / Americas Genesis (`OVERSEAS = 1`, `PAL = 0`, 59.9227 Hz).
    #[default]
    NtscU = 1,
    /// Japan Mega Drive (`OVERSEAS = 0`, `PAL = 0`, 59.9227 Hz).
    NtscJ = 2,
    /// Europe / Australia PAL Mega Drive (`OVERSEAS = 1`, `PAL = 1`, 49.7015 Hz).
    Pal = 3,
}

impl MdEffectiveRegion {
    /// Returns `true` when operating in 50 Hz PAL video timing (`313` lines, `53.203424 MHz`).
    #[inline]
    pub const fn is_pal(self) -> bool {
        matches!(self, Self::Pal)
    }

    /// Returns `true` when the overseas bit (bit 7 of `$A10001`) is set (`NtscU` or `Pal`).
    #[inline]
    pub const fn is_overseas(self) -> bool {
        !matches!(self, Self::NtscJ)
    }

    /// Returns the `$A10001` hardware version register byte:
    /// - Bit 7: `OVERSEAS` (`0` = Japan, `1` = Export/Overseas)
    /// - Bit 6: `VMOD` (`0` = NTSC, `1` = PAL)
    /// - Bit 5: `FCD` (`1` = no Mega-CD expansion unit attached, `0` = Mega-CD attached)
    /// - Bits 3..0: hardware revision (`0` = Model 1 non-TMSS)
    #[inline]
    pub const fn version_register(self) -> u8 {
        self.version_register_with_expansion(false)
    }

    /// Returns the `$A10001` hardware version register byte with configurable Bit 5 (`FCD` /
    /// `!DISK`: `0` when a Mega-CD expansion unit is attached, `1` when standalone Mega Drive).
    #[inline]
    pub const fn version_register_with_expansion(self, expansion_attached: bool) -> u8 {
        let mut v = if expansion_attached { 0x00u8 } else { 0x20u8 };
        if self.is_overseas() {
            v |= 0x80;
        }
        if self.is_pal() {
            v |= 0x40;
        }
        v
    }

    /// Returns the master clock frequency in Hz (`53_693_175` NTSC / `53_203_424` PAL).
    #[inline]
    pub const fn master_clock_hz(self) -> u32 {
        if self.is_pal() {
            MD_PAL_MASTER_CLOCK_HZ
        } else {
            MD_NTSC_MASTER_CLOCK_HZ
        }
    }

    /// Returns the 68000 / YM2612 clock frequency in Hz.
    #[inline]
    pub const fn m68k_clock_hz(self) -> u32 {
        if self.is_pal() {
            MD_PAL_M68K_HZ
        } else {
            MD_NTSC_M68K_HZ
        }
    }

    /// Returns total scanlines per frame (`262` NTSC / `313` PAL).
    #[inline]
    pub const fn lines_per_frame(self) -> u16 {
        if self.is_pal() {
            MD_PAL_LINES_PER_FRAME
        } else {
            MD_NTSC_LINES_PER_FRAME
        }
    }

    /// Returns the static [`SystemDescriptor`] matching this TV standard's native frame rate.
    #[inline]
    pub const fn descriptor(self) -> &'static SystemDescriptor {
        if self.is_pal() {
            &MD_PAL_DESCRIPTOR
        } else {
            &MD_DESCRIPTOR
        }
    }
}

/// Controller pad protocol mode (`3-button` or `6-button` pad).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MdPadMode {
    ThreeButton = 0,
    #[default]
    SixButton = 1,
}

impl MdPadMode {
    #[inline]
    pub const fn from_six_button(six_button: bool) -> Self {
        if six_button {
            Self::SixButton
        } else {
            Self::ThreeButton
        }
    }

    #[inline]
    pub const fn is_six_button(self) -> bool {
        matches!(self, Self::SixButton)
    }
}

/// Mega Drive video & YM2612 DAC options aligned 1:1 with `apps/web/src/abi/wasm-loader.ts`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MdVideoOptions {
    /// `true` = Bob deinterlacing in Interlace Mode 2, `false` = Weave (default `false`).
    pub deinterlace_bob: bool,
    /// `true` = horizontal composite/dither pseudo-transparency blend pass (default `false`).
    pub composite_blend: bool,
    /// `true` = authentic YM7101 16/20 sprites & 256/320px per-scanline limit (default `true`).
    pub sprite_limit: bool,
    /// `true` = discrete YM2612 9-bit DAC crossover ladder quantization effect (default `true`).
    pub ym2612_ladder: bool,
}

impl Default for MdVideoOptions {
    #[inline]
    fn default() -> Self {
        Self {
            deinterlace_bob: false,
            composite_blend: false,
            sprite_limit: true,
            ym2612_ladder: true,
        }
    }
}

impl MdVideoOptions {
    /// Serializes options to the exact locked `#105` JSON schema:
    /// `{"deinterlace_bob":bool,"composite_blend":bool,"sprite_limit":bool,"ym2612_ladder":bool}`.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"deinterlace_bob\":{},\"composite_blend\":{},\"sprite_limit\":{},\"ym2612_ladder\":{}}}",
            self.deinterlace_bob,
            self.composite_blend,
            self.sprite_limit,
            self.ym2612_ladder
        )
    }
}

/// Runtime configuration bundle for [`crate::MdMachine`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MdConfig {
    pub region: MdRegionSetting,
    pub pad_mode: MdPadMode,
    pub video_options: MdVideoOptions,
}

/// Canonical 12-button Mega Drive 6-Button Pad descriptors matching `#105` and
/// `apps/web/src/abi/input-frame.ts` (`C` mapped to `button_bits::R` = `1 << 9`).
static MD_BUTTONS: &[ButtonDescriptor] = &[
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

static MD_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "VDP Output",
    max_width: MD_DISPLAY_MAX_WIDTH,
    max_height: MD_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static MD_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 6-Button Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: MD_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 6-Button Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: MD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "Player 3 6-Button Pad (Multitap)",
        kind: InputDeviceKind::Gamepad {
            buttons: MD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 3,
        label: "Player 4 6-Button Pad (Multitap)",
        kind: InputDeviceKind::Gamepad {
            buttons: MD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
];

static MD_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CARTRIDGE,
        name: "Cartridge",
        extensions: &["md", "gen", "bin", "smd"],
        writable: false,
        required: true,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::SAVE,
        name: "Battery Save (SRAM / EEPROM)",
        extensions: &["srm", "sav", "eep"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

/// Authoritative NTSC Mega Drive [`SystemDescriptor`] (`SystemId::Md = 11`, `59.9227 Hz`).
pub static MD_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Md,
    display_name: "Mega Drive",
    native_fps_num: MD_NTSC_FPS_NUM,
    native_fps_den: MD_NTSC_FPS_DEN,
    displays: MD_DISPLAYS,
    input_ports: MD_INPUT_PORTS,
    media_slots: MD_MEDIA_SLOTS,
    firmware_slots: &[],
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// Authoritative PAL Mega Drive [`SystemDescriptor`] (`SystemId::Md = 11`, `49.7015 Hz`).
pub static MD_PAL_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Md,
    display_name: "Mega Drive",
    native_fps_num: MD_PAL_FPS_NUM,
    native_fps_den: MD_PAL_FPS_DEN,
    displays: MD_DISPLAYS,
    input_ports: MD_INPUT_PORTS,
    media_slots: MD_MEDIA_SLOTS,
    firmware_slots: &[],
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};
