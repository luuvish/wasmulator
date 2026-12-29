// SPDX-License-Identifier: MIT
//! Sega Master System / Game Gear / SG-1000 hardware profiles, timing constants,
//! [`SMS_DESCRIPTOR`], and clean-room 6-bit SMS / 12-bit Game Gear / TMS9918A color palettes.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// Standard Sega Master System / SG-1000 active display width in pixels.
pub const SMS_DISPLAY_WIDTH: usize = 256;
/// Standard Sega Master System / SG-1000 active display height in pixels (192-line Mode 4 / TMS).
pub const SMS_DISPLAY_HEIGHT: usize = 192;
/// Maximum SMS/GG VDP horizontal resolution (`256` px).
pub const SMS_DISPLAY_MAX_WIDTH: usize = 256;
/// Maximum SMS2 PAL extended Mode 4 vertical resolution (`240` px).
pub const SMS_DISPLAY_MAX_HEIGHT: usize = 240;

/// Native Game Gear LCD viewport width (`160` px centered inside 256×192 VDP canvas).
pub const GG_DISPLAY_WIDTH: usize = 160;
/// Native Game Gear LCD viewport height (`144` px centered inside 256×192 VDP canvas).
pub const GG_DISPLAY_HEIGHT: usize = 144;
/// Game Gear LCD horizontal crop origin within the 256×192 VDP canvas (`(256 - 160) / 2 = 48`).
pub const GG_VIEWPORT_X: usize = 48;
/// Game Gear LCD vertical crop origin within the 256×192 VDP canvas (`(192 - 144) / 2 = 24`).
pub const GG_VIEWPORT_Y: usize = 24;

/// NTSC master clock frequency (`53.693175 MHz`).
pub const SMS_NTSC_MASTER_CLOCK_HZ: u32 = 53_693_175;
/// PAL master clock frequency (`53.203424 MHz`).
pub const SMS_PAL_MASTER_CLOCK_HZ: u32 = 53_203_424;

/// NTSC Z80 CPU clock (`53,693,175 / 15 = 3,579,545 Hz`).
pub const SMS_NTSC_Z80_CLOCK_HZ: u32 = 3_579_545;
/// PAL Z80 CPU clock (`53,203,424 / 15 ≈ 3,546,895 Hz`).
pub const SMS_PAL_Z80_CLOCK_HZ: u32 = 3_546_895;

/// Exact Z80 T-states per VDP scanline (`3420` master clocks / `15` = `228` Z80 cycles).
pub const SMS_Z80_CYCLES_PER_LINE: u32 = 228;
/// Total scanlines per NTSC frame (`262`).
pub const SMS_NTSC_SCANLINES: u16 = 262;
/// Total scanlines per PAL frame (`313`).
pub const SMS_PAL_SCANLINES: u16 = 313;
/// Exact Z80 cycles per NTSC frame (`262 × 228 = 59,736`).
pub const SMS_NTSC_CYCLES_PER_FRAME: u32 = (SMS_NTSC_SCANLINES as u32) * SMS_Z80_CYCLES_PER_LINE;
/// Exact Z80 cycles per PAL frame (`313 × 228 = 71,364`).
pub const SMS_PAL_CYCLES_PER_FRAME: u32 = (SMS_PAL_SCANLINES as u32) * SMS_Z80_CYCLES_PER_LINE;

/// Exact rational NTSC frame rate numerator (`53,693,175 / (3420 * 262) ≈ 59.9227 Hz`).
pub const SMS_NTSC_FPS_NUM: u32 = 53_693_175;
/// Exact rational NTSC frame rate denominator (`3420 * 262 = 896,040`).
pub const SMS_NTSC_FPS_DEN: u32 = 896_040;
/// Exact rational PAL frame rate numerator (`53,203,424 / (3420 * 313) ≈ 49.7015 Hz`).
pub const SMS_PAL_FPS_NUM: u32 = 53_203_424;
/// Exact rational PAL frame rate denominator (`3420 * 313 = 1,070,460`).
pub const SMS_PAL_FPS_DEN: u32 = 1_070_460;

/// Work RAM size on Sega Master System / Game Gear (`8 KiB`).
pub const SMS_WRAM_BYTES: usize = 8 * 1024;
/// Work RAM size on SG-1000 (`1 KiB`, mirrored across `0xC000..=0xFFFF`).
pub const SG1000_WRAM_BYTES: usize = 1024;

/// Media slot IDs aligned with `apps/web/src/abi/types.ts` (`SMS_MEDIA_SLOT`).
pub mod media_slots {
    /// Primary cartridge ROM slot (`.sms`, `.gg`, `.sg`).
    pub const CARTRIDGE: u8 = 0;
    /// Persistent battery SRAM / 93C46 EEPROM slot (`.sav`, `.srm`, `.eep`).
    pub const SAVE: u8 = 1;
}

/// Optional BYO firmware slot keys aligned with `apps/web/src/abi/types.ts` (`SMS_FIRMWARE_KEYS`).
pub mod firmware_ids {
    /// Optional user-supplied Sega Master System BIOS ROM.
    pub const SMS_BIOS: &str = "sms-bios";
    /// Optional user-supplied Sega Game Gear BIOS ROM.
    pub const GG_BIOS: &str = "gg-bios";
}

static SMS_P1_BUTTONS: &[ButtonDescriptor] = &[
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
        id: "1",
        label: "Button 1",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "2",
        label: "Button 2",
    },
    ButtonDescriptor {
        bit: button_bits::START.trailing_zeros() as u8,
        id: "pause",
        label: "Pause / Start",
    },
];

static SMS_P2_BUTTONS: &[ButtonDescriptor] = &[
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
        id: "1",
        label: "Button 1",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "2",
        label: "Button 2",
    },
];

static SMS_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "VDP Output",
    max_width: SMS_DISPLAY_MAX_WIDTH as u16,
    max_height: SMS_DISPLAY_MAX_HEIGHT as u16,
    par_num: 1,
    par_den: 1,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static SMS_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: SMS_P1_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: SMS_P2_BUTTONS,
            axes: &[],
        },
        required: false,
    },
];

static SMS_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CARTRIDGE,
        name: "Cartridge",
        extensions: &["sms", "gg", "sg"],
        writable: false,
        required: true,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::SAVE,
        name: "Battery Save (SRAM / EEPROM)",
        extensions: &["sav", "srm", "eep"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static SMS_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::SMS_BIOS,
        display_name: "SMS BIOS (Optional BYO)",
        required: false,
        hle_available: true,
        expected_size: None,
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::GG_BIOS,
        display_name: "Game Gear BIOS (Optional BYO)",
        required: false,
        hle_available: true,
        expected_size: None,
    },
];

/// Static system capability descriptor for `SystemId::Sms` (`12`).
pub static SMS_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Sms,
    display_name: "SMS / Game Gear",
    native_fps_num: SMS_NTSC_FPS_NUM,
    native_fps_den: SMS_NTSC_FPS_DEN,
    displays: SMS_DISPLAYS,
    input_ports: SMS_INPUT_PORTS,
    media_slots: SMS_MEDIA_SLOTS,
    firmware_slots: SMS_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// User-selected hardware profile (`set_profile(profile: u8)` ABI).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SmsProfile {
    /// Auto-detect SMS NTSC / SMS PAL / SMS Japan FM / Game Gear / SG-1000 from cartridge header.
    #[default]
    Auto = 0,
    /// Sega Master System Export NTSC (`256×192/224`, `59.9227 Hz`).
    SmsNtsc = 1,
    /// Sega Master System Export PAL (`256×192/224/240`, `49.7015 Hz`).
    SmsPal = 2,
    /// Japanese Sega Master System / Mark III + YM2413 FM Sound Unit (`59.9227 Hz`).
    SmsJapanFm = 3,
    /// Sega Game Gear (`160×144` centered viewport, 12-bit CRAM, `$06` stereo, `$00` Start).
    GameGear = 4,
    /// Sega SG-1000 (`256×192` TMS9918A, 1 KiB Work RAM, TI SN76489, NTSC).
    Sg1000 = 5,
}

impl SmsProfile {
    /// Converts a wire profile code (`0..=5`) into [`SmsProfile`], defaulting unknown values to `Auto`.
    #[inline]
    pub const fn from_code(code: u8) -> Self {
        match code {
            1 => Self::SmsNtsc,
            2 => Self::SmsPal,
            3 => Self::SmsJapanFm,
            4 => Self::GameGear,
            5 => Self::Sg1000,
            _ => Self::Auto,
        }
    }

    /// Returns the wire profile code (`0..=5`).
    #[inline]
    pub const fn as_code(self) -> u8 {
        self as u8
    }

    /// Parses a case-insensitive profile slug matching `apps/web`.
    pub fn from_slug(slug: &str) -> Option<Self> {
        if slug.eq_ignore_ascii_case("auto") {
            Some(Self::Auto)
        } else if slug.eq_ignore_ascii_case("sms-ntsc") || slug.eq_ignore_ascii_case("sms") {
            Some(Self::SmsNtsc)
        } else if slug.eq_ignore_ascii_case("sms-pal") || slug.eq_ignore_ascii_case("pal") {
            Some(Self::SmsPal)
        } else if slug.eq_ignore_ascii_case("sms-japan-fm") || slug.eq_ignore_ascii_case("sms-jp") {
            Some(Self::SmsJapanFm)
        } else if slug.eq_ignore_ascii_case("game-gear") || slug.eq_ignore_ascii_case("gg") {
            Some(Self::GameGear)
        } else if slug.eq_ignore_ascii_case("sg1000") || slug.eq_ignore_ascii_case("sg-1000") {
            Some(Self::Sg1000)
        } else {
            None
        }
    }

    /// Resolves to a concrete [`SmsEffectiveProfile`] using `detected` when `Auto`.
    #[inline]
    pub const fn resolve(self, detected: SmsEffectiveProfile) -> SmsEffectiveProfile {
        match self {
            Self::Auto => detected,
            Self::SmsNtsc => SmsEffectiveProfile::SmsNtsc,
            Self::SmsPal => SmsEffectiveProfile::SmsPal,
            Self::SmsJapanFm => SmsEffectiveProfile::SmsJapanFm,
            Self::GameGear => SmsEffectiveProfile::GameGear,
            Self::Sg1000 => SmsEffectiveProfile::Sg1000,
        }
    }
}

/// Resolved concrete runtime hardware model.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SmsEffectiveProfile {
    #[default]
    SmsNtsc = 1,
    SmsPal = 2,
    SmsJapanFm = 3,
    GameGear = 4,
    Sg1000 = 5,
}

impl SmsEffectiveProfile {
    #[inline]
    pub const fn is_pal(self) -> bool {
        matches!(self, Self::SmsPal)
    }

    #[inline]
    pub const fn is_japan(self) -> bool {
        matches!(self, Self::SmsJapanFm)
    }

    #[inline]
    pub const fn is_game_gear(self) -> bool {
        matches!(self, Self::GameGear)
    }

    #[inline]
    pub const fn is_sg1000(self) -> bool {
        matches!(self, Self::Sg1000)
    }

    #[inline]
    pub const fn supports_fm_unit(self) -> bool {
        matches!(self, Self::SmsNtsc | Self::SmsPal | Self::SmsJapanFm)
    }

    #[inline]
    pub const fn z80_clock_hz(self) -> u32 {
        if self.is_pal() {
            SMS_PAL_Z80_CLOCK_HZ
        } else {
            SMS_NTSC_Z80_CLOCK_HZ
        }
    }

    #[inline]
    pub const fn total_scanlines(self) -> u16 {
        if self.is_pal() {
            SMS_PAL_SCANLINES
        } else {
            SMS_NTSC_SCANLINES
        }
    }

    #[inline]
    pub const fn cycles_per_frame(self) -> u32 {
        if self.is_pal() {
            SMS_PAL_CYCLES_PER_FRAME
        } else {
            SMS_NTSC_CYCLES_PER_FRAME
        }
    }

    #[inline]
    pub const fn wram_mask(self) -> u16 {
        if self.is_sg1000() {
            (SG1000_WRAM_BYTES - 1) as u16
        } else {
            (SMS_WRAM_BYTES - 1) as u16
        }
    }
}

/// YM2413 FM Sound Unit mode (`0 = Auto`, `1 = On`, `2 = Off`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SmsFmMode {
    /// Enabled automatically on `SmsJapanFm` or when guest probes/enables `$F2` on SMS.
    #[default]
    Auto = 0,
    /// Always enabled on SMS profiles (`SmsNtsc`, `SmsPal`, `SmsJapanFm`).
    On = 1,
    /// Always disabled (`$F2` returns `0xFF`, `$F0`/`$F1` ignored).
    Off = 2,
}

impl SmsFmMode {
    #[inline]
    pub const fn from_code(code: u8) -> Self {
        match code {
            1 => Self::On,
            2 => Self::Off,
            _ => Self::Auto,
        }
    }

    #[inline]
    pub const fn as_code(self) -> u8 {
        self as u8
    }
}

/// Host-configurable SMS / Game Gear audio & video options matching locked `#105` ABI.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmsVideoOptions {
    /// YM2413 FM Sound Unit enable mode (`0 = Auto`, `1 = On`, `2 = Off`).
    pub fm_mode: SmsFmMode,
    /// Enforce hardware sprite-per-scanline limit (`8` in Mode 4, `4` in TMS9918A).
    pub sprite_limit: bool,
    /// Apply Game Gear backlit TFT LCD gamma/crosstalk color correction in Game Gear profile.
    pub gg_lcd_cc: bool,
}

impl Default for SmsVideoOptions {
    fn default() -> Self {
        Self {
            fm_mode: SmsFmMode::Auto,
            sprite_limit: true,
            gg_lcd_cc: true,
        }
    }
}

impl SmsVideoOptions {
    /// Serializes to the locked `#105` JSON object:
    /// `{"fm_mode":0|1|2,"sprite_limit":bool,"gg_lcd_cc":bool}`.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"fm_mode\":{},\"sprite_limit\":{},\"gg_lcd_cc\":{}}}",
            self.fm_mode.as_code(),
            self.sprite_limit,
            self.gg_lcd_cc,
        )
    }
}

/// Combined SMS / Game Gear / SG-1000 machine configuration.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmsConfig {
    pub profile: SmsProfile,
    pub video_options: SmsVideoOptions,
}

// ============================================================================
// Clean-Room Color Palettes (SMS 6-bit CRAM, TMS9918A, Game Gear 12-bit CRAM)
// ============================================================================

/// Converts a 6-bit SMS CRAM entry (`--BBGGRR`) to RGBA8888.
#[inline(always)]
pub const fn sms_cram6_to_rgba(val: u8) -> [u8; 4] {
    let r = (val & 0x03) * 85;
    let g = ((val >> 2) & 0x03) * 85;
    let b = ((val >> 4) & 0x03) * 85;
    [r, g, b, 0xFF]
}

/// Precomputed 64-entry SMS 6-bit CRAM (`--BBGGRR`) -> RGBA8888 lookup table.
pub const SMS_CRAM_LUT: [[u8; 4]; 64] = {
    let mut lut = [[0u8; 4]; 64];
    let mut i = 0usize;
    while i < 64 {
        lut[i] = sms_cram6_to_rgba(i as u8);
        i += 1;
    }
    lut
};

/// Canonical TMS9918A 16-color RGBA8888 palette (derived from TMS9918A datasheet levels).
pub const TMS9918A_PALETTE: [[u8; 4]; 16] = [
    [0x00, 0x00, 0x00, 0xFF], // 0: Transparent (renders as backdrop)
    [0x00, 0x00, 0x00, 0xFF], // 1: Black
    [0x21, 0xC8, 0x42, 0xFF], // 2: Medium Green
    [0x5E, 0xDC, 0x78, 0xFF], // 3: Light Green
    [0x54, 0x55, 0xED, 0xFF], // 4: Dark Blue
    [0x7D, 0x76, 0xFC, 0xFF], // 5: Light Blue
    [0xD4, 0x52, 0x4D, 0xFF], // 6: Dark Red
    [0x42, 0xEB, 0xF5, 0xFF], // 7: Cyan
    [0xFC, 0x55, 0x54, 0xFF], // 8: Medium Red
    [0xFF, 0x79, 0x78, 0xFF], // 9: Light Red
    [0xD4, 0xC1, 0x54, 0xFF], // 10: Dark Yellow
    [0xE6, 0xCE, 0x80, 0xFF], // 11: Light Yellow
    [0x21, 0xB0, 0x3B, 0xFF], // 12: Dark Green
    [0xC9, 0x5B, 0xBA, 0xFF], // 13: Magenta
    [0xCC, 0xCC, 0xCC, 0xFF], // 14: Gray
    [0xFF, 0xFF, 0xFF, 0xFF], // 15: White
];

/// Converts a 12-bit Game Gear CRAM word (`0000_BBBB_GGGG_RRRR`) to raw linear RGBA8888.
#[inline(always)]
pub const fn gg_cram12_to_raw_rgba(cram12: u16) -> [u8; 4] {
    let r = ((cram12 & 0x000F) as u8) * 17;
    let g = (((cram12 >> 4) & 0x000F) as u8) * 17;
    let b = (((cram12 >> 8) & 0x000F) as u8) * 17;
    [r, g, b, 0xFF]
}

/// Converts a 12-bit Game Gear CRAM word (`0000_BBBB_GGGG_RRRR`) to LCD-color-corrected RGBA8888
/// using the exact Game Gear backlit TFT transfer curve shared with `apps/web/src/renderer/calibration.ts`.
pub fn gg_cram12_to_corrected_rgba(cram12: u16) -> [u8; 4] {
    let [r, g, b, _] = gg_cram12_to_raw_rgba(cram12);
    let rn = f64::from(r) / 255.0;
    let gn = f64::from(g) / 255.0;
    let bn = f64::from(b) / 255.0;

    let lr = rn.powf(2.35);
    let lg = gn.powf(2.35);
    let lb = bn.powf(2.35);

    let cr = (lr * 0.90 + lg * 0.07 + lb * 0.03).clamp(0.0, 1.0);
    let cg = (lr * 0.04 + lg * 0.87 + lb * 0.09).clamp(0.0, 1.0);
    let cb = (lr * 0.02 + lg * 0.10 + lb * 0.88).clamp(0.0, 1.0);

    let inv_gamma = 1.0 / 2.2;
    let ro = (cr.powf(inv_gamma) * 255.0).round().clamp(0.0, 255.0) as u8;
    let go = (cg.powf(inv_gamma) * 255.0).round().clamp(0.0, 255.0) as u8;
    let bo = (cb.powf(inv_gamma) * 255.0).round().clamp(0.0, 255.0) as u8;
    [ro, go, bo, 0xFF]
}

/// Lazily initialized 4096-entry Game Gear raw + LCD color-corrected RGBA lookup tables
/// (keeps static WASM binary size minimal while giving O(1) color updates at runtime).
pub struct GgColorLut {
    raw: Box<[[u8; 4]; 4096]>,
    corrected: Box<[[u8; 4]; 4096]>,
}

impl GgColorLut {
    /// Returns the process-wide lazily computed Game Gear 12-bit color LUT.
    pub fn global() -> &'static Self {
        static LUT: OnceLock<GgColorLut> = OnceLock::new();
        LUT.get_or_init(|| {
            let mut raw = vec![[0u8; 4]; 4096].into_boxed_slice();
            let mut corrected = vec![[0u8; 4]; 4096].into_boxed_slice();
            for i in 0..4096usize {
                raw[i] = gg_cram12_to_raw_rgba(i as u16);
                corrected[i] = gg_cram12_to_corrected_rgba(i as u16);
            }
            Self {
                raw: raw.try_into().unwrap(),
                corrected: corrected.try_into().unwrap(),
            }
        })
    }

    #[inline(always)]
    pub fn lookup(&self, cram12: u16, color_correction: bool) -> [u8; 4] {
        let idx = usize::from(cram12 & 0x0FFF);
        if color_correction {
            self.corrected[idx]
        } else {
            self.raw[idx]
        }
    }
}
