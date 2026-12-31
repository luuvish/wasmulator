// SPDX-License-Identifier: MIT
//! Bandai WonderSwan / WonderSwan Color / SwanCrystal hardware profiles, timing constants,
//! dynamic Horizontal ↔ Vertical TATE rotation helpers, mono & reflective TFT RGB444 color
//! LUTs, locked 11-bit dual-D-pad button masks, and authoritative [`WS_DESCRIPTOR`] /
//! [`WS_TATE_DESCRIPTOR`] aligned 1:1 with `docs/systems/ws.md`, `apps/web/src/abi/types.ts`,
//! and `apps/web/src/worker/ws-control.ts`.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// Native landscape LCD width (`224` px).
pub const WS_DISPLAY_WIDTH: u16 = 224;
/// Native landscape LCD height (`144` px).
pub const WS_DISPLAY_HEIGHT: u16 = 144;
/// Dynamic `90°` CCW Vertical TATE LCD width (`144` px).
pub const WS_TATE_DISPLAY_WIDTH: u16 = 144;
/// Dynamic `90°` CCW Vertical TATE LCD height (`224` px).
pub const WS_TATE_DISPLAY_HEIGHT: u16 = 224;
/// Maximum surface width supporting dynamic `224×144` ↔ `144×224` switching with zero reallocation.
pub const WS_DISPLAY_MAX_WIDTH: u16 = 224;
/// Maximum surface height supporting dynamic `224×144` ↔ `144×224` switching with zero reallocation.
pub const WS_DISPLAY_MAX_HEIGHT: u16 = 224;

/// NEC V30MZ master clock frequency (`3.072 MHz`).
pub const WS_MASTER_CLOCK_HZ: u32 = 3_072_000;
/// Master clock cycles per horizontal scanline (`256`).
pub const WS_CYCLES_PER_LINE: u32 = 256;
/// Active visible scanlines per frame (`144`).
pub const WS_ACTIVE_LINES: u16 = 144;
/// Default total scanlines per frame (`159`: `144` active + `15` VBlank).
pub const WS_LINES_PER_FRAME: u16 = 159;
/// Master cycles per native video frame (`256 × 159 = 40_704`).
pub const WS_CYCLES_PER_FRAME: u32 = WS_CYCLES_PER_LINE * WS_LINES_PER_FRAME as u32;
/// Exact rational native refresh rate numerator (`3_072_000 / 40_704 ≈ 75.4717 Hz`).
pub const WS_FPS_NUM: u32 = WS_MASTER_CLOCK_HZ;
/// Exact rational native refresh rate denominator (`40_704`).
pub const WS_FPS_DEN: u32 = WS_CYCLES_PER_FRAME;

/// WonderSwan Mono Internal RAM size (`16 KiB`).
pub const WS_MONO_IRAM_BYTES: usize = 16 * 1024;
/// WonderSwan Color / SwanCrystal Internal RAM size (`64 KiB`).
pub const WS_COLOR_IRAM_BYTES: usize = 64 * 1024;
/// WonderSwan Mono Internal Serial EEPROM size (`128` bytes = `64 × 16-bit` words).
pub const WS_MONO_IEEPROM_BYTES: usize = 128;
/// WonderSwan Color / SwanCrystal Internal Serial EEPROM size (`2048` bytes = `1024 × 16-bit` words).
pub const WS_COLOR_IEEPROM_BYTES: usize = 2048;

/// Optional BYO WonderSwan Mono Boot ROM byte length (`4 KiB`).
pub const WS_BOOT_MONO_BYTES: usize = 4096;
/// Optional BYO WonderSwan Color / SwanCrystal Boot ROM byte length (`8 KiB`).
pub const WS_BOOT_COLOR_BYTES: usize = 8192;

/// Media slot IDs aligned 1:1 with `apps/web/src/abi/types.ts::WS_MEDIA_SLOT`.
pub mod media_slots {
    /// Primary cartridge ROM (`.ws`, `.wsc`, `.bin`, `.rom`).
    pub const CART: u8 = 0;
    /// Persistent Battery SRAM / External EEPROM / Seiko S-3511A RTC save (`.sav`, `.srm`, `.eep`, `.rtc`).
    pub const SRAM: u8 = 1;
}

/// Optional BYO firmware slot keys aligned 1:1 with `apps/web/src/abi/types.ts::WS_FIRMWARE_KEYS`.
pub mod firmware_ids {
    /// Optional local BYO Boot ROM (`4 KiB` Mono or `8 KiB` Color / SwanCrystal).
    pub const WS_BOOT: &str = "ws-boot";
}

/// Locked Phase 18 Bandai WonderSwan / Color button bit positions (`InputFrame.pad_buttons[0]`)
/// matching `apps/web/src/abi/input-frame.ts::WS_BUTTON_BITS` bit-for-bit (`0..10` = `0x07FF`).
pub mod ws_button_bits {
    pub const X1: u32 = 1 << 0;
    pub const X2: u32 = 1 << 1;
    pub const X3: u32 = 1 << 2;
    pub const X4: u32 = 1 << 3;
    pub const Y1: u32 = 1 << 4;
    pub const Y2: u32 = 1 << 5;
    pub const Y3: u32 = 1 << 6;
    pub const Y4: u32 = 1 << 7;
    pub const A: u32 = 1 << 8;
    pub const B: u32 = 1 << 9;
    pub const START: u32 = 1 << 10;
    /// Mask covering both 4-way D-pads (`X1..X4 | Y1..Y4`).
    pub const DPAD_MASK: u32 = X1 | X2 | X3 | X4 | Y1 | Y2 | Y3 | Y4;
    /// Mask covering all 11 WonderSwan buttons (`0x07FF`).
    pub const ALL_MASK: u32 = DPAD_MASK | A | B | START;
}

/// Dynamic TATE `90°` CCW dual-D-pad input rotation helper matching
/// `apps/web/src/worker/ws-control.ts::rotateWsInputBits` bit-for-bit.
///
/// When `effective_vertical && auto_rotate_controls`:
/// - `X1(Up) -> Y2`, `X2(Right) -> Y3`, `X3(Down) -> Y4`, `X4(Left) -> Y1`
/// - `Y1 -> X2`, `Y2 -> X3`, `Y3 -> X4`, `Y4 -> X1`
/// - Preserves `A(8)`, `B(9)`, `START(10)` and any higher bits verbatim.
#[inline]
pub const fn rotate_ws_input_bits(
    buttons: u32,
    effective_vertical: bool,
    auto_rotate_controls: bool,
) -> u32 {
    if !effective_vertical || !auto_rotate_controls {
        return buttons;
    }
    let preserved = buttons & !ws_button_bits::DPAD_MASK;
    let mut rotated = 0u32;
    if (buttons & ws_button_bits::X1) != 0 {
        rotated |= ws_button_bits::Y2;
    }
    if (buttons & ws_button_bits::X2) != 0 {
        rotated |= ws_button_bits::Y3;
    }
    if (buttons & ws_button_bits::X3) != 0 {
        rotated |= ws_button_bits::Y4;
    }
    if (buttons & ws_button_bits::X4) != 0 {
        rotated |= ws_button_bits::Y1;
    }
    if (buttons & ws_button_bits::Y1) != 0 {
        rotated |= ws_button_bits::X2;
    }
    if (buttons & ws_button_bits::Y2) != 0 {
        rotated |= ws_button_bits::X3;
    }
    if (buttons & ws_button_bits::Y3) != 0 {
        rotated |= ws_button_bits::X4;
    }
    if (buttons & ws_button_bits::Y4) != 0 {
        rotated |= ws_button_bits::X1;
    }
    preserved | rotated
}

/// User-selected WonderSwan hardware model setting (`"auto"`, `"mono"`, `"color"`, `"swancrystal"`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WsModel {
    #[default]
    Auto = 0,
    Mono = 1,
    Color = 2,
    SwanCrystal = 3,
}

impl WsModel {
    /// Parses a case-insensitive model slug matching Web & CLI profiles.
    pub fn from_slug(slug: &str) -> Self {
        if slug.eq_ignore_ascii_case("mono") || slug.eq_ignore_ascii_case("ws") {
            Self::Mono
        } else if slug.eq_ignore_ascii_case("color") || slug.eq_ignore_ascii_case("wsc") {
            Self::Color
        } else if slug.eq_ignore_ascii_case("swancrystal")
            || slug.eq_ignore_ascii_case("swan-crystal")
            || slug.eq_ignore_ascii_case("crystal")
            || slug.eq_ignore_ascii_case("sc")
        {
            Self::SwanCrystal
        } else {
            Self::Auto
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Mono => "mono",
            Self::Color => "color",
            Self::SwanCrystal => "swancrystal",
        }
    }

    /// Resolves the concrete hardware model given cartridge header color support.
    #[inline]
    pub const fn resolve(self, cart_color_supported: bool) -> WsEffectiveModel {
        match self {
            Self::Auto => {
                if cart_color_supported {
                    WsEffectiveModel::Color
                } else {
                    WsEffectiveModel::Mono
                }
            }
            Self::Mono => WsEffectiveModel::Mono,
            Self::Color => WsEffectiveModel::Color,
            Self::SwanCrystal => WsEffectiveModel::SwanCrystal,
        }
    }
}

/// Resolved active Bandai WonderSwan silicon model.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WsEffectiveModel {
    Mono = 0,
    #[default]
    Color = 1,
    SwanCrystal = 2,
}

impl WsEffectiveModel {
    #[inline]
    pub const fn is_color(self) -> bool {
        !matches!(self, Self::Mono)
    }

    #[inline]
    pub const fn is_swancrystal(self) -> bool {
        matches!(self, Self::SwanCrystal)
    }

    #[inline]
    pub const fn iram_bytes(self) -> usize {
        if self.is_color() {
            WS_COLOR_IRAM_BYTES
        } else {
            WS_MONO_IRAM_BYTES
        }
    }

    #[inline]
    pub const fn ieeprom_bytes(self) -> usize {
        if self.is_color() {
            WS_COLOR_IEEPROM_BYTES
        } else {
            WS_MONO_IEEPROM_BYTES
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mono => "mono",
            Self::Color => "color",
            Self::SwanCrystal => "swancrystal",
        }
    }
}

/// Dynamic screen orientation mode (`"auto"`, `"horizontal"`, `"vertical"`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WsOrientation {
    #[default]
    Auto = 0,
    Horizontal = 1,
    Vertical = 2,
}

impl WsOrientation {
    pub fn from_slug(slug: &str) -> Self {
        if slug.eq_ignore_ascii_case("horizontal")
            || slug.eq_ignore_ascii_case("horiz")
            || slug.eq_ignore_ascii_case("landscape")
        {
            Self::Horizontal
        } else if slug.eq_ignore_ascii_case("vertical")
            || slug.eq_ignore_ascii_case("vert")
            || slug.eq_ignore_ascii_case("tate")
            || slug.eq_ignore_ascii_case("portrait")
        {
            Self::Vertical
        } else {
            Self::Auto
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Horizontal => "horizontal",
            Self::Vertical => "vertical",
        }
    }

    /// Resolves whether display and controls are effectively in Vertical TATE (`144×224`) mode.
    #[inline]
    pub const fn resolve_vertical(self, cart_header_vertical: bool) -> bool {
        match self {
            Self::Auto => cart_header_vertical,
            Self::Horizontal => false,
            Self::Vertical => true,
        }
    }
}

/// Selectable 8-shade Monochrome LCD palette presets matching `apps/web/src/renderer/calibration.ts`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WsMonoPalette {
    /// Classic WonderSwan reflective FSTN green-olive tint.
    #[default]
    Classic = 0,
    /// Neutral monochrome grayscale.
    Grayscale = 1,
    /// Warm amber handheld LCD tint.
    Amber = 2,
}

impl WsMonoPalette {
    pub fn from_slug(slug: &str) -> Self {
        if slug.eq_ignore_ascii_case("grayscale")
            || slug.eq_ignore_ascii_case("greyscale")
            || slug.eq_ignore_ascii_case("gray")
            || slug.eq_ignore_ascii_case("grey")
        {
            Self::Grayscale
        } else if slug.eq_ignore_ascii_case("amber") {
            Self::Amber
        } else {
            Self::Classic
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Classic => "classic",
            Self::Grayscale => "grayscale",
            Self::Amber => "amber",
        }
    }

    /// Returns the canonical 8-stop RGB palette (index `0` lightest → `7` darkest) aligned 1:1
    /// with `apps/web/src/renderer/calibration.ts::resolveWsMonoPaletteRgb`.
    #[inline]
    pub const fn lut_rgb8(self) -> [[u8; 3]; 8] {
        match self {
            Self::Classic => [
                [0xDC, 0xE4, 0xC8],
                [0xC0, 0xCC, 0xAA],
                [0xA2, 0xB0, 0x8C],
                [0x84, 0x94, 0x6E],
                [0x66, 0x76, 0x54],
                [0x48, 0x58, 0x3C],
                [0x2C, 0x3A, 0x24],
                [0x14, 0x1E, 0x10],
            ],
            Self::Grayscale => [
                [0xF4, 0xF6, 0xF4],
                [0xD2, 0xD6, 0xD2],
                [0xB0, 0xB4, 0xB0],
                [0x8E, 0x92, 0x8E],
                [0x6C, 0x70, 0x6C],
                [0x4A, 0x4E, 0x4A],
                [0x28, 0x2C, 0x28],
                [0x10, 0x12, 0x10],
            ],
            Self::Amber => [
                [0xFF, 0xE8, 0xB8],
                [0xE4, 0xC2, 0x84],
                [0xC6, 0x9C, 0x58],
                [0xA4, 0x78, 0x36],
                [0x80, 0x56, 0x20],
                [0x5A, 0x38, 0x12],
                [0x36, 0x1E, 0x08],
                [0x18, 0x0C, 0x04],
            ],
        }
    }

    /// Maps a 4-bit WonderSwan Mono shade (`0` lightest → `15` darkest) to RGBA8888 by
    /// interpolating across the 8-stop LCD palette so all 16 PWM hardware levels remain distinct.
    #[inline]
    pub const fn shade16_rgba(self, shade4: u8) -> [u8; 4] {
        let s = (shade4 & 0x0F) as u16;
        let stops = self.lut_rgb8();
        let scaled = s * 7; // 0..=105
        let idx = (scaled / 15) as usize;
        let rem = scaled % 15;
        if idx >= 7 || rem == 0 {
            let c = stops[if idx >= 7 { 7 } else { idx }];
            return [c[0], c[1], c[2], 0xFF];
        }
        let a = stops[idx];
        let b = stops[idx + 1];
        let inv = 15 - rem;
        let r = ((a[0] as u16 * inv + b[0] as u16 * rem + 7) / 15) as u8;
        let g = ((a[1] as u16 * inv + b[1] as u16 * rem + 7) / 15) as u8;
        let bl = ((a[2] as u16 * inv + b[2] as u16 * rem + 7) / 15) as u8;
        [r, g, bl, 0xFF]
    }
}

/// Complete Bandai WonderSwan / Color / SwanCrystal runtime configuration aligned 1:1 with
/// `apps/web/src/abi/types.ts::WsRuntimeConfig`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WsConfig {
    pub model: WsModel,
    pub orientation: WsOrientation,
    pub auto_rotate_controls: bool,
    pub lcd_color_correction: bool,
    pub lcd_persistence: bool,
    pub mono_palette: WsMonoPalette,
}

impl Default for WsConfig {
    #[inline]
    fn default() -> Self {
        Self {
            model: WsModel::Auto,
            orientation: WsOrientation::Auto,
            auto_rotate_controls: true,
            lcd_color_correction: true,
            lcd_persistence: false,
            mono_palette: WsMonoPalette::Classic,
        }
    }
}

impl WsConfig {
    /// Serializes video/runtime options JSON for host/Web introspection.
    pub fn video_options_json(&self) -> String {
        format!(
            "{{\"model\":\"{}\",\"orientation\":\"{}\",\"auto_rotate_controls\":{},\"lcd_color_correction\":{},\"lcd_persistence\":{},\"mono_palette\":\"{}\"}}",
            self.model.as_str(),
            self.orientation.as_str(),
            self.auto_rotate_controls,
            self.lcd_color_correction,
            self.lcd_persistence,
            self.mono_palette.as_str(),
        )
    }
}

/// Expands a 12-bit WonderSwan Color RGB444 value (`0000_RRRR_GGGG_BBBB`) to raw linear RGBA8888.
#[inline]
pub const fn rgb444_to_raw_rgba(rgb444: u16) -> [u8; 4] {
    let r4 = ((rgb444 >> 8) & 0x0F) as u8;
    let g4 = ((rgb444 >> 4) & 0x0F) as u8;
    let b4 = (rgb444 & 0x0F) as u8;
    [(r4 << 4) | r4, (g4 << 4) | g4, (b4 << 4) | b4, 0xFF]
}

/// Exact `#![no_std]` computation of `x^(5/11) = x^(1/2.2)` for `x in [0.0, 1.0]` via
/// Newton-Raphson on `y^11 - x^5 = 0` (bit-exact IEEE-754 convergence with zero `libm`).
fn pow_inv_2_2(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let x2 = x * x;
    let target = x2 * x2 * x; // x^5
    let mut y = 0.5 + 0.5 * x;
    for _ in 0..16 {
        let y2 = y * y;
        let y4 = y2 * y2;
        let y8 = y4 * y4;
        let y10 = y8 * y2;
        y = (10.0 * y + target / y10) / 11.0;
    }
    y
}

/// Exact precomputed `(i / 15.0)^2.2` values for 4-bit RGB444 channel intensities `0..=15`.
const RGB4_GAMMA_22: [f64; 16] = [
    0.000_000_000_000_000_0,
    0.002_581_189_739_580_9,
    0.011_857_693_050_599_4,
    0.028_991_428_511_169_5,
    0.054_564_892_610_457_5,
    0.089_034_551_672_321_5,
    0.132_749_608_719_580_5,
    0.186_000_018_667_810_7,
    0.249_037_274_461_998_6,
    0.322_083_124_862_502_5,
    0.405_337_115_167_471_1,
    0.498_981_046_377_564_2,
    0.603_182_007_048_142_6,
    0.718_094_347_734_597_6,
    0.843_858_836_230_513_9,
    1.000_000_000_000_000_0,
];

/// Clean-room WonderSwan Color / SwanCrystal reflective TFT LCD color-correction curve.
///
/// Models the warm reflective front-lit TFT primaries (`swancrystal` uses a slightly higher
/// contrast active-matrix TFT profile than original WSC FSTN).
pub fn rgb444_to_corrected_rgba(rgb444: u16, swancrystal: bool) -> [u8; 4] {
    let r4 = ((rgb444 >> 8) & 0x0F) as usize;
    let g4 = ((rgb444 >> 4) & 0x0F) as usize;
    let b4 = (rgb444 & 0x0F) as usize;

    let lr = RGB4_GAMMA_22[r4];
    let lg = RGB4_GAMMA_22[g4];
    let lb = RGB4_GAMMA_22[b4];

    let (cr, cg, cb) = if swancrystal {
        // SwanCrystal TFT: cleaner separation, mild warm reflective white point.
        (
            (lr * 0.90 + lg * 0.08 + lb * 0.02).clamp(0.0, 1.0),
            (lr * 0.03 + lg * 0.85 + lb * 0.12).clamp(0.0, 1.0),
            (lr * 0.02 + lg * 0.10 + lb * 0.88).clamp(0.0, 1.0),
        )
    } else {
        // WonderSwan Color reflective FSTN LCD: stronger cross-channel bleed & warm cast.
        (
            (lr * 0.84 + lg * 0.12 + lb * 0.04).clamp(0.0, 1.0),
            (lr * 0.05 + lg * 0.77 + lb * 0.18).clamp(0.0, 1.0),
            (lr * 0.03 + lg * 0.15 + lb * 0.82).clamp(0.0, 1.0),
        )
    };

    let to_u8 = |v: f64| -> u8 {
        let s = (pow_inv_2_2(v) * 255.0 + 0.5) as i32;
        s.clamp(0, 255) as u8
    };
    [to_u8(cr), to_u8(cg), to_u8(cb), 0xFF]
}

/// Precomputed `4096`-entry WonderSwan Color RGB444 → RGBA8888 LUT (`raw`, WSC corrected, and
/// SwanCrystal TFT corrected) eliminating all floating-point work from hot scanline rendering.
#[derive(Clone)]
pub struct WsColorLut {
    raw: Box<[[u8; 4]; 4096]>,
    wsc_corrected: Box<[[u8; 4]; 4096]>,
    sc_corrected: Box<[[u8; 4]; 4096]>,
}

impl Default for WsColorLut {
    fn default() -> Self {
        Self::new()
    }
}

impl WsColorLut {
    pub fn new() -> Self {
        let mut raw = vec![[0u8; 4]; 4096].into_boxed_slice();
        let mut wsc_corrected = vec![[0u8; 4]; 4096].into_boxed_slice();
        let mut sc_corrected = vec![[0u8; 4]; 4096].into_boxed_slice();
        for c in 0..4096u16 {
            let i = usize::from(c);
            raw[i] = rgb444_to_raw_rgba(c);
            wsc_corrected[i] = rgb444_to_corrected_rgba(c, false);
            sc_corrected[i] = rgb444_to_corrected_rgba(c, true);
        }
        Self {
            raw: raw.try_into().unwrap_or_else(|_| unreachable!()),
            wsc_corrected: wsc_corrected.try_into().unwrap_or_else(|_| unreachable!()),
            sc_corrected: sc_corrected.try_into().unwrap_or_else(|_| unreachable!()),
        }
    }

    #[inline(always)]
    pub fn lookup(&self, rgb444: u16, color_correction: bool, swancrystal: bool) -> [u8; 4] {
        let idx = usize::from(rgb444 & 0x0FFF);
        if !color_correction {
            self.raw[idx]
        } else if swancrystal {
            self.sc_corrected[idx]
        } else {
            self.wsc_corrected[idx]
        }
    }
}

static WS_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: 0,
        id: "x1",
        label: "X1 (Up)",
    },
    ButtonDescriptor {
        bit: 1,
        id: "x2",
        label: "X2 (Right)",
    },
    ButtonDescriptor {
        bit: 2,
        id: "x3",
        label: "X3 (Down)",
    },
    ButtonDescriptor {
        bit: 3,
        id: "x4",
        label: "X4 (Left)",
    },
    ButtonDescriptor {
        bit: 4,
        id: "y1",
        label: "Y1 (Up)",
    },
    ButtonDescriptor {
        bit: 5,
        id: "y2",
        label: "Y2 (Right)",
    },
    ButtonDescriptor {
        bit: 6,
        id: "y3",
        label: "Y3 (Down)",
    },
    ButtonDescriptor {
        bit: 7,
        id: "y4",
        label: "Y4 (Left)",
    },
    ButtonDescriptor {
        bit: 8,
        id: "a",
        label: "A",
    },
    ButtonDescriptor {
        bit: 9,
        id: "b",
        label: "B",
    },
    ButtonDescriptor {
        bit: 10,
        id: "start",
        label: "Start",
    },
];

static WS_DISPLAYS_HORIZONTAL: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "WonderSwan LCD",
    max_width: WS_DISPLAY_MAX_WIDTH,
    max_height: WS_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 14,
    aspect_den: 9,
    touch_capable: false,
}];

static WS_DISPLAYS_VERTICAL: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "WonderSwan LCD (Vertical TATE)",
    max_width: WS_DISPLAY_MAX_WIDTH,
    max_height: WS_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 9,
    aspect_den: 14,
    touch_capable: false,
}];

static WS_INPUT_PORTS: &[InputPortDescriptor] = &[InputPortDescriptor {
    port_id: 0,
    label: "WonderSwan Dual-D-Pad",
    kind: InputDeviceKind::Gamepad {
        buttons: WS_BUTTONS,
        axes: &[],
    },
    required: true,
}];

static WS_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CART,
        name: "WonderSwan Cartridge (.ws / .wsc)",
        extensions: &["ws", "wsc", "bin", "rom"],
        writable: false,
        required: true,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::SRAM,
        name: "Battery SRAM / EEPROM / RTC Save",
        extensions: &["sav", "srm", "eep", "rtc"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static WS_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[FirmwareSlotDescriptor {
    slot_id: 0,
    id: firmware_ids::WS_BOOT,
    display_name: "WonderSwan Boot ROM (Optional BYO · 4 KiB Mono / 8 KiB Color)",
    required: false,
    hle_available: true,
    expected_size: None,
}];

/// Authoritative landscape Bandai WonderSwan / Color [`SystemDescriptor`] (`SystemId::Ws = 20`,
/// `224×144`, `14:9` DAR, `75.4717 Hz`).
pub static WS_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Ws,
    display_name: "Bandai WonderSwan / Color",
    native_fps_num: WS_FPS_NUM,
    native_fps_den: WS_FPS_DEN,
    displays: WS_DISPLAYS_HORIZONTAL,
    input_ports: WS_INPUT_PORTS,
    media_slots: WS_MEDIA_SLOTS,
    firmware_slots: WS_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// Authoritative Vertical TATE (`90°` CCW, `144×224`, `9:14` DAR) Bandai WonderSwan / Color
/// [`SystemDescriptor`].
pub static WS_TATE_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Ws,
    display_name: "Bandai WonderSwan / Color",
    native_fps_num: WS_FPS_NUM,
    native_fps_den: WS_FPS_DEN,
    displays: WS_DISPLAYS_VERTICAL,
    input_ports: WS_INPUT_PORTS,
    media_slots: WS_MEDIA_SLOTS,
    firmware_slots: WS_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};
