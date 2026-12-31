// SPDX-License-Identifier: MIT
//! Nintendo Virtual Boy hardware timing constants, locked Dual-D-Pad button bitmasks,
//! stereoscopic presentation configuration ([`VbConfig`], [`VbStereoMode`], [`VbEyeSelect`]),
//! and canonical [`VB_DESCRIPTOR`] (`SystemId::Vb = 22`).

use alloc::format;
use alloc::string::String;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    ButtonDescriptor, DisplayDescriptor, InputDeviceKind, InputPortDescriptor, MediaSlotDescriptor,
    SystemDescriptor, SystemId,
};

/// NEC V810 (NVC) master CPU clock frequency (`20.0 MHz`).
pub const VB_CPU_CLOCK_HZ: u32 = 20_000_000;

/// Exact CPU cycles per oscillating LED mirror frame (`20_000_000 / 397_840 ≈ 50.2715 Hz`).
pub const VB_CYCLES_PER_FRAME: u32 = 397_840;

/// Exact rational native frame rate numerator (`20_000_000`).
pub const VB_FPS_NUM: u32 = VB_CPU_CLOCK_HZ;

/// Exact rational native frame rate denominator (`397_840`).
pub const VB_FPS_DEN: u32 = VB_CYCLES_PER_FRAME;

/// Single-eye Virtual Boy VIP framebuffer width (`384` columns).
pub const VB_DISPLAY_WIDTH: u16 = 384;

/// Single-eye Virtual Boy VIP framebuffer height (`224` visible rows).
pub const VB_DISPLAY_HEIGHT: u16 = 224;

/// Side-by-Side 3D full dual-eye frame width (`768 = 384 * 2`).
pub const VB_SBS_DISPLAY_WIDTH: u16 = 768;

/// Side-by-Side 3D full dual-eye frame height (`224`).
pub const VB_SBS_DISPLAY_HEIGHT: u16 = 224;

/// Maximum display width fitting both `384×224` and `768×224` SBS 3D modes.
pub const VB_DISPLAY_MAX_WIDTH: u16 = 768;

/// Maximum display height (`224`).
pub const VB_DISPLAY_MAX_HEIGHT: u16 = 224;

/// Canonical Virtual Boy media slot IDs matching `apps/web/src/abi/types.ts::VB_MEDIA_SLOT`.
pub mod media_slots {
    /// Slot 0: Virtual Boy cartridge ROM (`.vb`, `.vboy`, `.bin`).
    pub const CART: u8 = 0;
    /// Slot 1: Cartridge Battery SRAM (`.sav`, `.srm`, 8 KiB – 64 KiB).
    pub const SRAM: u8 = 1;
}

/// Locked Phase 18 Nintendo Virtual Boy Dual-D-Pad digital button bits (`InputFrame.pad_buttons[0]`,
/// bits `0..=13` / mask `0x3FFF`) matching `apps/web/src/abi/input-frame.ts::VB_BUTTON_BITS` 1:1.
pub mod vb_button_bits {
    pub const L_UP: u32 = 1 << 0;
    pub const L_DOWN: u32 = 1 << 1;
    pub const L_LEFT: u32 = 1 << 2;
    pub const L_RIGHT: u32 = 1 << 3;
    pub const R_UP: u32 = 1 << 4;
    pub const R_DOWN: u32 = 1 << 5;
    pub const R_LEFT: u32 = 1 << 6;
    pub const R_RIGHT: u32 = 1 << 7;
    pub const A: u32 = 1 << 8;
    pub const B: u32 = 1 << 9;
    pub const L: u32 = 1 << 10;
    pub const R: u32 = 1 << 11;
    pub const START: u32 = 1 << 12;
    pub const SELECT: u32 = 1 << 13;
    pub const ALL_MASK: u32 = 0x3FFF;
}

/// Stereoscopic presentation mode for Nintendo Virtual Boy dual-eye output.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VbStereoMode {
    /// Passive Red (Left) / Cyan (Right) anaglyph (`384×224`).
    #[default]
    AnaglyphRedCyan = 0,
    /// Authentic single-eye 625 nm LED red monochrome (`384×224`).
    MonochromeRed = 1,
    /// Single-eye high-contrast grayscale (`384×224`).
    Grayscale = 2,
    /// Full Left + Right dual-eye side-by-side stereo frame (`768×224`).
    SideBySide3d = 3,
    /// Passive Red (Left) / Blue (Right) anaglyph (`384×224`).
    AnaglyphRedBlue = 4,
}

impl VbStereoMode {
    /// Canonical lowercase slug matching `apps/web/src/abi/types.ts::VbStereoMode` & CLI TOML.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AnaglyphRedCyan => "anaglyph-red-cyan",
            Self::MonochromeRed => "2d-red",
            Self::Grayscale => "2d-grayscale",
            Self::SideBySide3d => "sbs-3d",
            Self::AnaglyphRedBlue => "anaglyph-red-blue",
        }
    }

    /// Strict case-insensitive slug parser returning `None` for unrecognized slugs.
    pub fn try_from_slug(slug: &str) -> Option<Self> {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("anaglyph-red-cyan")
            || s.eq_ignore_ascii_case("red-cyan")
            || s.eq_ignore_ascii_case("anaglyph")
        {
            Some(Self::AnaglyphRedCyan)
        } else if s.eq_ignore_ascii_case("2d-red") || s.eq_ignore_ascii_case("red") {
            Some(Self::MonochromeRed)
        } else if s.eq_ignore_ascii_case("2d-grayscale")
            || s.eq_ignore_ascii_case("grayscale")
            || s.eq_ignore_ascii_case("greyscale")
        {
            Some(Self::Grayscale)
        } else if s.eq_ignore_ascii_case("sbs-3d")
            || s.eq_ignore_ascii_case("sbs")
            || s.eq_ignore_ascii_case("side-by-side")
        {
            Some(Self::SideBySide3d)
        } else if s.eq_ignore_ascii_case("anaglyph-red-blue") || s.eq_ignore_ascii_case("red-blue")
        {
            Some(Self::AnaglyphRedBlue)
        } else {
            None
        }
    }

    /// Lossy slug parser matching `apps/web/src/worker/vb-control.ts::normalizeVbStereoMode`.
    #[inline]
    pub fn from_slug(slug: &str) -> Self {
        Self::try_from_slug(slug).unwrap_or(Self::AnaglyphRedCyan)
    }

    /// Output presentation dimensions `(width, height)` for this stereo mode.
    #[inline]
    pub const fn output_dimensions(self) -> (u16, u16) {
        match self {
            Self::SideBySide3d => (VB_SBS_DISPLAY_WIDTH, VB_SBS_DISPLAY_HEIGHT),
            _ => (VB_DISPLAY_WIDTH, VB_DISPLAY_HEIGHT),
        }
    }
}

/// Selected single eye for 2D presentation modes (`"2d-red"`, `"2d-grayscale"`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VbEyeSelect {
    #[default]
    Left = 0,
    Right = 1,
}

impl VbEyeSelect {
    /// Canonical lowercase slug matching `apps/web/src/abi/types.ts::VbEyeSelect`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }

    /// Strict case-insensitive slug parser returning `None` for unrecognized slugs.
    pub fn try_from_slug(slug: &str) -> Option<Self> {
        let s = slug.trim();
        if s.eq_ignore_ascii_case("left") || s.eq_ignore_ascii_case("l") {
            Some(Self::Left)
        } else if s.eq_ignore_ascii_case("right") || s.eq_ignore_ascii_case("r") {
            Some(Self::Right)
        } else {
            None
        }
    }

    /// Lossy slug parser matching `apps/web/src/worker/vb-control.ts::normalizeVbEyeSelect`.
    #[inline]
    pub fn from_slug(slug: &str) -> Self {
        Self::try_from_slug(slug).unwrap_or(Self::Left)
    }
}

/// Complete runtime presentation & stereoscopic depth configuration for [`crate::VbMachine`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VbConfig {
    /// Active stereoscopic presentation mode (`anaglyph-red-cyan` by default).
    pub stereo_mode: VbStereoMode,
    /// Selected eye for 2D presentation modes (`left` or `right`).
    pub eye_select: VbEyeSelect,
    /// Anaglyph cross-eye anti-ghosting balance (`0..=100`, default `0`).
    pub anaglyph_ghosting: u8,
    /// Stereoscopic hardware parallax scale percentage (`0..=200`, default `100` = authentic 1:1).
    pub parallax_scale: u16,
}

impl Default for VbConfig {
    #[inline]
    fn default() -> Self {
        Self {
            stereo_mode: VbStereoMode::AnaglyphRedCyan,
            eye_select: VbEyeSelect::Left,
            anaglyph_ghosting: 0,
            parallax_scale: 100,
        }
    }
}

impl VbConfig {
    /// Clamps `anaglyph_ghosting` to the locked `0..=100` range.
    #[inline]
    pub const fn normalize_anaglyph_ghosting(value: u8) -> u8 {
        if value > 100 {
            100
        } else {
            value
        }
    }

    /// Clamps `parallax_scale` to the locked `0..=200` percentage range.
    #[inline]
    pub const fn normalize_parallax_scale(value: u16) -> u16 {
        if value > 200 {
            200
        } else {
            value
        }
    }

    /// Returns a normalized copy with clamped numeric fields.
    #[inline]
    pub const fn normalized(self) -> Self {
        Self {
            stereo_mode: self.stereo_mode,
            eye_select: self.eye_select,
            anaglyph_ghosting: Self::normalize_anaglyph_ghosting(self.anaglyph_ghosting),
            parallax_scale: Self::normalize_parallax_scale(self.parallax_scale),
        }
    }

    /// Serializes current Virtual Boy video/stereo options as JSON.
    pub fn video_options_json(self) -> String {
        let n = self.normalized();
        format!(
            "{{\"stereo_mode\":\"{}\",\"eye_select\":\"{}\",\"anaglyph_ghosting\":{},\"parallax_scale\":{}}}",
            n.stereo_mode.as_str(),
            n.eye_select.as_str(),
            n.anaglyph_ghosting,
            n.parallax_scale,
        )
    }
}

static VB_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "VIP Stereoscopic Display",
    max_width: VB_DISPLAY_MAX_WIDTH,
    max_height: VB_DISPLAY_MAX_HEIGHT,
    par_num: 1,
    par_den: 1,
    aspect_num: 12,
    aspect_den: 7,
    touch_capable: false,
}];

static VB_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: 0,
        id: "l_up",
        label: "L-Pad Up",
    },
    ButtonDescriptor {
        bit: 1,
        id: "l_down",
        label: "L-Pad Down",
    },
    ButtonDescriptor {
        bit: 2,
        id: "l_left",
        label: "L-Pad Left",
    },
    ButtonDescriptor {
        bit: 3,
        id: "l_right",
        label: "L-Pad Right",
    },
    ButtonDescriptor {
        bit: 4,
        id: "r_up",
        label: "R-Pad Up",
    },
    ButtonDescriptor {
        bit: 5,
        id: "r_down",
        label: "R-Pad Down",
    },
    ButtonDescriptor {
        bit: 6,
        id: "r_left",
        label: "R-Pad Left",
    },
    ButtonDescriptor {
        bit: 7,
        id: "r_right",
        label: "R-Pad Right",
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
        id: "l",
        label: "L",
    },
    ButtonDescriptor {
        bit: 11,
        id: "r",
        label: "R",
    },
    ButtonDescriptor {
        bit: 12,
        id: "start",
        label: "Start",
    },
    ButtonDescriptor {
        bit: 13,
        id: "select",
        label: "Select",
    },
];

static VB_INPUT_PORTS: &[InputPortDescriptor] = &[InputPortDescriptor {
    port_id: 0,
    label: "Virtual Boy Dual-D-Pad",
    kind: InputDeviceKind::Gamepad {
        buttons: VB_BUTTONS,
        axes: &[],
    },
    required: true,
}];

static VB_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CART,
        name: "Cartridge",
        extensions: &["vb", "vboy", "bin"],
        writable: false,
        required: true,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::SRAM,
        name: "Battery SRAM",
        extensions: &["sav", "srm"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

/// Canonical static [`SystemDescriptor`] for Nintendo Virtual Boy (`SystemId::Vb = 22`).
pub static VB_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Vb,
    display_name: "Nintendo Virtual Boy",
    native_fps_num: VB_FPS_NUM,
    native_fps_den: VB_FPS_DEN,
    displays: VB_DISPLAYS,
    input_ports: VB_INPUT_PORTS,
    media_slots: VB_MEDIA_SLOTS,
    firmware_slots: &[],
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};
