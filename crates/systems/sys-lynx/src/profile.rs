// SPDX-License-Identifier: MIT
//! Atari Lynx (I / II) hardware profiles, timing constants, dynamic Normal / Left-90 / Right-90
//! TATE rotation & D-Pad remapping helpers, 12-bit RGB444 LCD calibration LUTs, locked 9-bit
//! button masks, media/firmware slot contracts, and authoritative [`LYNX_DESCRIPTOR`] /
//! [`LYNX_TATE_DESCRIPTOR`] aligned 1:1 with `docs/systems/lynx.md`, `tests/suites/lynx.toml`,
//! and `apps/web`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// Native landscape LCD width (`160` px).
pub const LYNX_DISPLAY_WIDTH: u16 = 160;
/// Native landscape LCD height (`102` px).
pub const LYNX_DISPLAY_HEIGHT: u16 = 102;
/// Dynamic `90°` Left/Right TATE LCD width (`102` px).
pub const LYNX_TATE_DISPLAY_WIDTH: u16 = 102;
/// Dynamic `90°` Left/Right TATE LCD height (`160` px).
pub const LYNX_TATE_DISPLAY_HEIGHT: u16 = 160;
/// Maximum display surface width supporting dynamic `160×102` ↔ `102×160` with zero realloc.
pub const LYNX_DISPLAY_MAX_WIDTH: u16 = 160;
/// Maximum display surface height supporting dynamic `160×102` ↔ `102×160` with zero realloc.
pub const LYNX_DISPLAY_MAX_HEIGHT: u16 = 160;

/// Mikey master oscillator frequency (`16.00 MHz`).
pub const LYNX_MASTER_CLOCK_HZ: u32 = 16_000_000;
/// WDC 65SC02 CPU clock frequency (`4.00 MHz` = `16 MHz / 4`).
pub const LYNX_CPU_CLOCK_HZ: u32 = 4_000_000;
/// Nominal default refresh rate numerator (`60 Hz`; Timer 2 supports programmable 50/60/75 Hz).
pub const LYNX_FPS_NUM: u32 = 60;
/// Nominal default refresh rate denominator (`1`).
pub const LYNX_FPS_DEN: u32 = 1;

/// Unified Main RAM size (`64 KiB`).
pub const LYNX_RAM_BYTES: usize = 64 * 1024;
/// Optional BYO Atari Lynx Boot ROM exact byte length (`512 B`).
pub const LYNX_BOOT_ROM_BYTES: usize = 512;

/// Default Timer 0 HBlank backup value for ~60 Hz refresh (`158` -> `159 µs` = `636` CPU cycles/line).
pub const LYNX_DEFAULT_TIM0_BKUP: u8 = 158;
/// Default Timer 2 VBlank backup value (`104` -> `105` lines/frame = `102` active + `3` VBlank).
pub const LYNX_DEFAULT_TIM2_BKUP: u8 = 104;
/// Visible scanlines per frame (`102`).
pub const LYNX_ACTIVE_LINES: u16 = 102;
/// Nominal CPU cycles per 60 Hz frame (`636 * 105 = 66_780` cycles ≈ `59.898 Hz`).
pub const LYNX_DEFAULT_CYCLES_PER_FRAME: u32 = 636 * 105;

/// Media slot IDs aligned 1:1 with `apps/web/src/abi/types.ts`.
pub mod media_slots {
    /// Slot `0`: Cartridge / Homebrew executable (`.lnx`, `.lyx`, `.o`, `.bin`, `.rom`).
    pub const CART: u8 = 0;
    /// Slot `1`: Persistent Cartridge Serial EEPROM (`93C46`–`93C86`, `.eep`, `.sav`).
    pub const EEPROM: u8 = 1;
}

/// Optional BYO firmware slot keys aligned 1:1 with `apps/web/src/ui/firmware-registry.ts`.
pub mod firmware_ids {
    /// Optional local BYO Atari Lynx Boot ROM (`512 B`).
    pub const LYNX_BOOT: &str = "lynx-boot";
}

/// Locked Phase 21 Atari Lynx 1P button bit positions on `InputFrame.pad_buttons[0]` (`0x01FF`),
/// matching `tests/suites/lynx.toml` and `tests/movies/lynx-smoke.wmov.jsonl` bit-for-bit.
pub mod lynx_button_bits {
    pub const UP: u32 = 1 << 0;
    pub const DOWN: u32 = 1 << 1;
    pub const LEFT: u32 = 1 << 2;
    pub const RIGHT: u32 = 1 << 3;
    pub const A: u32 = 1 << 4;
    pub const B: u32 = 1 << 5;
    pub const OPT1: u32 = 1 << 6;
    pub const OPT2: u32 = 1 << 7;
    pub const PAUSE: u32 = 1 << 8;

    /// 4-way D-Pad mask (`UP | DOWN | LEFT | RIGHT = 0x000F`).
    pub const DPAD_MASK: u32 = UP | DOWN | LEFT | RIGHT;
    /// Hardware screen-flip chord (`OPT2 | PAUSE = 0x0180`).
    pub const SCREEN_FLIP_COMBO: u32 = OPT2 | PAUSE;
    /// Mask covering all 9 locked Atari Lynx buttons (`0x01FF`).
    pub const ALL_MASK: u32 = DPAD_MASK | A | B | OPT1 | OPT2 | PAUSE;
}

/// Atari Lynx hardware model revision (`"lynx1"` Mono vs `"lynx2"` Stereo).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LynxModel {
    /// Atari Lynx I (mono audio output; ignores Lynx II stereo `MPAN`/`MSTEREO`/`ATTEN`).
    Lynx1 = 0,
    /// Atari Lynx II (full stereo panning & attenuation via `MPAN`/`MSTEREO`/`ATTEN_A..D`).
    #[default]
    Lynx2 = 1,
}

impl LynxModel {
    /// Parses a case-insensitive model slug (`"lynx1"` | `"lynx2"`).
    pub fn from_slug(slug: &str) -> Self {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("lynx1")
            || s.eq_ignore_ascii_case("lynx-1")
            || s.eq_ignore_ascii_case("lynx-i")
            || s.eq_ignore_ascii_case("mono")
            || s == "1"
        {
            Self::Lynx1
        } else {
            Self::Lynx2
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lynx1 => "lynx1",
            Self::Lynx2 => "lynx2",
        }
    }

    #[inline]
    pub const fn is_stereo(self) -> bool {
        matches!(self, Self::Lynx2)
    }
}

/// User-selected dynamic TATE display orientation preference (`"auto"`, `"normal"`, `"left-90"`, `"right-90"`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LynxOrientation {
    /// Follow `.lnx` header rotation metadata (defaults to `Normal` for `.o`/`.lyx`).
    #[default]
    Auto = 0,
    /// Landscape `160 × 102` (`0°`).
    Normal = 1,
    /// Vertical TATE Left `102 × 160` (`90°` CCW / `270°` CW).
    Left90 = 2,
    /// Vertical TATE Right `102 × 160` (`90°` CW).
    Right90 = 3,
}

impl LynxOrientation {
    /// Parses a case-insensitive orientation slug.
    pub fn from_slug(slug: &str) -> Self {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("normal")
            || s.eq_ignore_ascii_case("landscape")
            || s.eq_ignore_ascii_case("horizontal")
            || s.eq_ignore_ascii_case("none")
            || s == "0"
        {
            Self::Normal
        } else if s.eq_ignore_ascii_case("left-90")
            || s.eq_ignore_ascii_case("left90")
            || s.eq_ignore_ascii_case("left")
            || s.eq_ignore_ascii_case("ccw")
            || s.eq_ignore_ascii_case("270")
        {
            Self::Left90
        } else if s.eq_ignore_ascii_case("right-90")
            || s.eq_ignore_ascii_case("right90")
            || s.eq_ignore_ascii_case("right")
            || s.eq_ignore_ascii_case("cw")
            || s.eq_ignore_ascii_case("90")
        {
            Self::Right90
        } else {
            Self::Auto
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Normal => "normal",
            Self::Left90 => "left-90",
            Self::Right90 => "right-90",
        }
    }

    /// Resolves the active physical display orientation given cartridge `.lnx` rotation metadata.
    #[inline]
    pub const fn resolve(
        self,
        cart_rotation: LynxEffectiveOrientation,
    ) -> LynxEffectiveOrientation {
        match self {
            Self::Auto => cart_rotation,
            Self::Normal => LynxEffectiveOrientation::Normal,
            Self::Left90 => LynxEffectiveOrientation::Left90,
            Self::Right90 => LynxEffectiveOrientation::Right90,
        }
    }
}

/// Concrete resolved Atari Lynx display orientation.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LynxEffectiveOrientation {
    /// Standard landscape `160 × 102`.
    #[default]
    Normal = 0,
    /// Vertical Left-90 (`90°` CCW, `102 × 160`).
    Left90 = 1,
    /// Vertical Right-90 (`90°` CW, `102 × 160`).
    Right90 = 2,
}

impl LynxEffectiveOrientation {
    /// Decodes `.lnx` header rotation byte (`0` = Normal, `1` = Left-90, `2` = Right-90).
    #[inline]
    pub const fn from_lnx_byte(raw: u8) -> Self {
        match raw {
            1 => Self::Left90,
            2 => Self::Right90,
            _ => Self::Normal,
        }
    }

    #[inline]
    pub const fn is_vertical(self) -> bool {
        !matches!(self, Self::Normal)
    }

    #[inline]
    pub const fn dimensions(self) -> (u16, u16) {
        if self.is_vertical() {
            (LYNX_TATE_DISPLAY_WIDTH, LYNX_TATE_DISPLAY_HEIGHT)
        } else {
            (LYNX_DISPLAY_WIDTH, LYNX_DISPLAY_HEIGHT)
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Left90 => "left-90",
            Self::Right90 => "right-90",
        }
    }
}

/// Boot firmware mode (`"auto"`, `"hle"`, `"bios"`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LynxBiosMode {
    /// Use optional local BYO `"lynx-boot"` (512 B) if mounted, else Clean-Room HLE Boot.
    #[default]
    Auto = 0,
    /// Force Clean-Room HLE Boot even if a BYO Boot ROM is mounted.
    Hle = 1,
    /// Prefer mounted BYO `"lynx-boot"` (gracefully falls back to HLE if unmounted).
    Bios = 2,
}

impl LynxBiosMode {
    pub fn from_slug(slug: &str) -> Self {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("hle") || s.eq_ignore_ascii_case("clean-room") {
            Self::Hle
        } else if s.eq_ignore_ascii_case("bios")
            || s.eq_ignore_ascii_case("rom")
            || s.eq_ignore_ascii_case("byo")
        {
            Self::Bios
        } else {
            Self::Auto
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Hle => "hle",
            Self::Bios => "bios",
        }
    }

    /// Returns `true` when BYO Boot ROM execution should be used given whether `lynx-boot` is loaded.
    #[inline]
    pub const fn should_use_byo_bios(self, byo_mounted: bool) -> bool {
        match self {
            Self::Auto | Self::Bios => byo_mounted,
            Self::Hle => false,
        }
    }
}

/// Dynamic TATE D-Pad axis remapping helper aligned 1:1 with `apps/web/src/worker/lynx-control.ts`.
///
/// - `Normal` or `!auto_rotate_controls`: identity pass-through.
/// - `Left90` (`90°` CCW, `(x, y) -> (y, 159 - x)`):
///   `UP -> RIGHT`, `DOWN -> LEFT`, `LEFT -> UP`, `RIGHT -> DOWN`.
/// - `Right90` (`90°` CW, `(x, y) -> (101 - y, x)`):
///   `UP -> LEFT`, `DOWN -> RIGHT`, `LEFT -> DOWN`, `RIGHT -> UP`.
/// - Always preserves `A`, `B`, `OPT1`, `OPT2`, `PAUSE` and any upper bits verbatim.
#[inline]
pub const fn rotate_lynx_input_bits(
    buttons: u32,
    effective_orientation: LynxEffectiveOrientation,
    auto_rotate_controls: bool,
) -> u32 {
    if !auto_rotate_controls || matches!(effective_orientation, LynxEffectiveOrientation::Normal) {
        return buttons;
    }
    let preserved = buttons & !lynx_button_bits::DPAD_MASK;
    let mut rotated = 0u32;
    match effective_orientation {
        LynxEffectiveOrientation::Normal => return buttons,
        LynxEffectiveOrientation::Left90 => {
            if (buttons & lynx_button_bits::UP) != 0 {
                rotated |= lynx_button_bits::RIGHT;
            }
            if (buttons & lynx_button_bits::DOWN) != 0 {
                rotated |= lynx_button_bits::LEFT;
            }
            if (buttons & lynx_button_bits::LEFT) != 0 {
                rotated |= lynx_button_bits::UP;
            }
            if (buttons & lynx_button_bits::RIGHT) != 0 {
                rotated |= lynx_button_bits::DOWN;
            }
        }
        LynxEffectiveOrientation::Right90 => {
            if (buttons & lynx_button_bits::UP) != 0 {
                rotated |= lynx_button_bits::LEFT;
            }
            if (buttons & lynx_button_bits::DOWN) != 0 {
                rotated |= lynx_button_bits::RIGHT;
            }
            if (buttons & lynx_button_bits::LEFT) != 0 {
                rotated |= lynx_button_bits::DOWN;
            }
            if (buttons & lynx_button_bits::RIGHT) != 0 {
                rotated |= lynx_button_bits::UP;
            }
        }
    }
    preserved | rotated
}

/// Complete 6-field Atari Lynx runtime configuration matching `tests/suites/lynx.toml` and `apps/web`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LynxConfig {
    pub model: LynxModel,
    pub orientation: LynxOrientation,
    pub auto_rotate_controls: bool,
    pub lcd_color_correction: bool,
    pub lcd_grid: bool,
    pub bios_mode: LynxBiosMode,
}

impl Default for LynxConfig {
    #[inline]
    fn default() -> Self {
        Self {
            model: LynxModel::Lynx2,
            orientation: LynxOrientation::Auto,
            auto_rotate_controls: true,
            lcd_color_correction: true,
            lcd_grid: false,
            bios_mode: LynxBiosMode::Auto,
        }
    }
}

impl LynxConfig {
    /// Serializes runtime video/hardware options JSON including the resolved
    /// `"effective_orientation"` (`"normal"` | `"left-90"` | `"right-90"`).
    pub fn video_options_json_with_effective(
        &self,
        effective_orientation: LynxEffectiveOrientation,
    ) -> String {
        format!(
            "{{\"model\":\"{}\",\"orientation\":\"{}\",\"effective_orientation\":\"{}\",\"auto_rotate_controls\":{},\"lcd_color_correction\":{},\"lcd_grid\":{},\"bios_mode\":\"{}\"}}",
            self.model.as_str(),
            self.orientation.as_str(),
            effective_orientation.as_str(),
            self.auto_rotate_controls,
            self.lcd_color_correction,
            self.lcd_grid,
            self.bios_mode.as_str(),
        )
    }

    /// Serializes runtime video/hardware options JSON for Web/CLI inspection.
    pub fn video_options_json(&self) -> String {
        self.video_options_json_with_effective(
            self.orientation.resolve(LynxEffectiveOrientation::Normal),
        )
    }
}

/// Expands a 12-bit Atari Lynx RGB444 value (`0000_RRRR_GGGG_BBBB`) to raw linear RGBA8888.
#[inline]
pub const fn rgb444_to_raw_rgba(rgb444: u16) -> [u8; 4] {
    let r4 = ((rgb444 >> 8) & 0x0F) as u8;
    let g4 = ((rgb444 >> 4) & 0x0F) as u8;
    let b4 = (rgb444 & 0x0F) as u8;
    [(r4 << 4) | r4, (g4 << 4) | g4, (b4 << 4) | b4, 0xFF]
}

/// Exact deterministic `x^(5/11) = x^(1/2.2)` via Newton-Raphson (zero `libm` dependency).
fn pow_inv_2_2(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let x2 = x * x;
    let target = x2 * x2 * x;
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

/// Precomputed `(i / 15.0)^2.2` table for 4-bit RGB channel intensities `0..=15`.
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

/// Clean-room Atari Lynx backlit STN LCD color-calibration curve.
///
/// Models the slightly cool fluorescent backlight and mild STN subpixel crosstalk of the
/// original Lynx I/II passive-matrix color LCD while preserving crisp contrast and black floor.
pub fn rgb444_to_calibrated_rgba(rgb444: u16) -> [u8; 4] {
    let r4 = ((rgb444 >> 8) & 0x0F) as usize;
    let g4 = ((rgb444 >> 4) & 0x0F) as usize;
    let b4 = (rgb444 & 0x0F) as usize;

    let lr = RGB4_GAMMA_22[r4];
    let lg = RGB4_GAMMA_22[g4];
    let lb = RGB4_GAMMA_22[b4];

    // Subtle Lynx backlit STN primary matrix with gentle backlight floor (~0.004).
    let floor = if (r4 | g4 | b4) == 0 { 0.003 } else { 0.0 };
    let cr = (floor + lr * 0.88 + lg * 0.09 + lb * 0.03).clamp(0.0, 1.0);
    let cg = (floor + lr * 0.04 + lg * 0.84 + lb * 0.12).clamp(0.0, 1.0);
    let cb = (floor + lr * 0.02 + lg * 0.09 + lb * 0.89).clamp(0.0, 1.0);

    let to_u8 = |v: f64| -> u8 {
        let s = (pow_inv_2_2(v) * 255.0 + 0.5) as i32;
        s.clamp(0, 255) as u8
    };
    [to_u8(cr), to_u8(cg), to_u8(cb), 0xFF]
}

/// Precomputed `4096`-entry Atari Lynx 12-bit RGB444 → RGBA8888 LUT (`raw` and backlit STN
/// `calibrated`) eliminating all floating-point work from hot scanline rendering.
#[derive(Clone)]
pub struct LynxColorLut {
    raw: Box<[[u8; 4]; 4096]>,
    calibrated: Box<[[u8; 4]; 4096]>,
}

impl Default for LynxColorLut {
    fn default() -> Self {
        Self::new()
    }
}

impl LynxColorLut {
    pub fn new() -> Self {
        let mut raw = vec![[0u8; 4]; 4096].into_boxed_slice();
        let mut calibrated = vec![[0u8; 4]; 4096].into_boxed_slice();
        for c in 0..4096u16 {
            let idx = usize::from(c);
            raw[idx] = rgb444_to_raw_rgba(c);
            calibrated[idx] = rgb444_to_calibrated_rgba(c);
        }
        Self {
            raw: raw.try_into().unwrap_or_else(|_| unreachable!()),
            calibrated: calibrated.try_into().unwrap_or_else(|_| unreachable!()),
        }
    }

    #[inline(always)]
    pub fn lookup(&self, rgb444: u16, color_correction: bool) -> [u8; 4] {
        let idx = usize::from(rgb444 & 0x0FFF);
        if color_correction {
            self.calibrated[idx]
        } else {
            self.raw[idx]
        }
    }
}

static LYNX_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: 0,
        id: "up",
        label: "Up",
    },
    ButtonDescriptor {
        bit: 1,
        id: "down",
        label: "Down",
    },
    ButtonDescriptor {
        bit: 2,
        id: "left",
        label: "Left",
    },
    ButtonDescriptor {
        bit: 3,
        id: "right",
        label: "Right",
    },
    ButtonDescriptor {
        bit: 4,
        id: "a",
        label: "A (Outer)",
    },
    ButtonDescriptor {
        bit: 5,
        id: "b",
        label: "B (Inner)",
    },
    ButtonDescriptor {
        bit: 6,
        id: "opt1",
        label: "Option 1",
    },
    ButtonDescriptor {
        bit: 7,
        id: "opt2",
        label: "Option 2",
    },
    ButtonDescriptor {
        bit: 8,
        id: "pause",
        label: "Pause",
    },
];

static LYNX_DISPLAYS_NORMAL: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "Atari Lynx 12-Bit LCD",
    max_width: LYNX_DISPLAY_MAX_WIDTH,
    max_height: LYNX_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 80,
    aspect_den: 51,
    touch_capable: false,
}];

static LYNX_DISPLAYS_TATE: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "Atari Lynx 12-Bit LCD (Vertical TATE)",
    max_width: LYNX_DISPLAY_MAX_WIDTH,
    max_height: LYNX_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 51,
    aspect_den: 80,
    touch_capable: false,
}];

static LYNX_INPUT_PORTS: &[InputPortDescriptor] = &[InputPortDescriptor {
    port_id: 0,
    label: "Atari Lynx Built-In Controls",
    kind: InputDeviceKind::Gamepad {
        buttons: LYNX_BUTTONS,
        axes: &[],
    },
    required: true,
}];

static LYNX_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CART,
        name: "Atari Lynx Cartridge / Homebrew (.lnx / .lyx / .o)",
        extensions: &["lnx", "lyx", "o", "bin", "rom"],
        writable: false,
        required: true,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::EEPROM,
        name: "Cartridge Serial EEPROM (93C46–93C86)",
        extensions: &["eep", "sav"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static LYNX_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[FirmwareSlotDescriptor {
    slot_id: 0,
    id: firmware_ids::LYNX_BOOT,
    display_name: "Atari Lynx Boot ROM (Optional BYO · 512 B)",
    required: false,
    hle_available: true,
    expected_size: Some(LYNX_BOOT_ROM_BYTES as u32),
}];

/// Authoritative Normal landscape Atari Lynx [`SystemDescriptor`] (`SystemId::Lynx = 29`,
/// `160×102`, `80:51` DAR, nominal `60 Hz`).
pub static LYNX_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Lynx,
    display_name: "Atari Lynx (I / II)",
    native_fps_num: LYNX_FPS_NUM,
    native_fps_den: LYNX_FPS_DEN,
    displays: LYNX_DISPLAYS_NORMAL,
    input_ports: LYNX_INPUT_PORTS,
    media_slots: LYNX_MEDIA_SLOTS,
    firmware_slots: LYNX_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// Authoritative Vertical TATE (`Left-90` / `Right-90`, `102×160`, `51:80` DAR) Atari Lynx
/// [`SystemDescriptor`].
pub static LYNX_TATE_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Lynx,
    display_name: "Atari Lynx (I / II)",
    native_fps_num: LYNX_FPS_NUM,
    native_fps_den: LYNX_FPS_DEN,
    displays: LYNX_DISPLAYS_TATE,
    input_ports: LYNX_INPUT_PORTS,
    media_slots: LYNX_MEDIA_SLOTS,
    firmware_slots: LYNX_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};
