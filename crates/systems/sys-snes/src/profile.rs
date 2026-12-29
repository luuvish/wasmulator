// SPDX-License-Identifier: MIT
//! SNES machine timing profiles, video options, configuration, and static
//! [`SystemDescriptor`] (`SNES_DESCRIPTOR`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};

/// NTSC SNES master clock frequency (~21.477272 MHz, `6 × NTSC colorburst`).
pub const SNES_NTSC_MASTER_CLOCK_HZ: u32 = 21_477_272;
/// PAL SNES master clock frequency (~21.281370 MHz).
pub const SNES_PAL_MASTER_CLOCK_HZ: u32 = 21_281_370;

/// Exact NTSC rational frame rate numerator (`39_375_000 / 655_171 ≈ 60.0988 Hz`).
pub const SNES_NTSC_FPS_NUM: u32 = 39_375_000;
/// Exact NTSC rational frame rate denominator.
pub const SNES_NTSC_FPS_DEN: u32 = 655_171;

/// Exact PAL rational frame rate numerator (`21_281_370 / 425_568 ≈ 50.0070 Hz`).
pub const SNES_PAL_FPS_NUM: u32 = 21_281_370;
/// Exact PAL rational frame rate denominator (`312 × 1364 = 425_568`).
pub const SNES_PAL_FPS_DEN: u32 = 425_568;

/// Standard master cycles per SNES scanline (`341` dots × `4` master cycles/dot).
pub const SNES_MASTER_CYCLES_PER_SCANLINE: u32 = 1364;
/// Short scanline master cycles (NTSC non-interlaced odd frame, line 240: `340` dots × `4`).
pub const SNES_SHORT_SCANLINE_MASTER_CYCLES: u32 = 1360;
/// Standard PPU dots per scanline (`0..341`).
pub const SNES_DOTS_PER_SCANLINE: u16 = 341;
/// Base non-interlaced scanlines per frame on NTSC (`262`; odd interlace field has `263`).
pub const SNES_NTSC_SCANLINES: u16 = 262;
/// Base non-interlaced scanlines per frame on PAL (`312`; odd interlace field has `313`).
pub const SNES_PAL_SCANLINES: u16 = 312;

/// Maximum SNES display width in pixels (Modes 5/6 Hi-Res & Pseudo-HiRes).
pub const SNES_MAX_WIDTH: u16 = 512;
/// Maximum presented SNES display height in pixels (`224 × 2` interlaced; matches descriptor).
pub const SNES_MAX_HEIGHT: u16 = 448;
/// Maximum internal visible field height (overscan `SETINI` bit 2 = `239` lines).
pub const SNES_MAX_FIELD_HEIGHT: u16 = 239;

/// Video timing standard (`Ntsc` 60.0988 Hz or `Pal` 50.0070 Hz).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SnesRegion {
    #[default]
    Ntsc,
    Pal,
}

impl SnesRegion {
    /// Master clock frequency in Hz.
    #[inline]
    pub const fn master_clock_hz(self) -> u32 {
        match self {
            Self::Ntsc => SNES_NTSC_MASTER_CLOCK_HZ,
            Self::Pal => SNES_PAL_MASTER_CLOCK_HZ,
        }
    }

    /// Exact rational frame rate `(numerator, denominator)`.
    #[inline]
    pub const fn fps_rational(self) -> (u32, u32) {
        match self {
            Self::Ntsc => (SNES_NTSC_FPS_NUM, SNES_NTSC_FPS_DEN),
            Self::Pal => (SNES_PAL_FPS_NUM, SNES_PAL_FPS_DEN),
        }
    }

    /// Floating-point nominal refresh rate in Hz.
    #[inline]
    pub fn nominal_fps(self) -> f64 {
        let (num, den) = self.fps_rational();
        num as f64 / den as f64
    }

    /// Base (non-interlaced) scanlines per frame.
    #[inline]
    pub const fn base_scanlines(self) -> u16 {
        match self {
            Self::Ntsc => SNES_NTSC_SCANLINES,
            Self::Pal => SNES_PAL_SCANLINES,
        }
    }

    /// Total scanlines for the current frame (`+1` on odd interlace fields).
    #[inline]
    pub const fn scanlines_per_frame(self, interlace_odd_field: bool) -> u16 {
        let base = self.base_scanlines();
        if interlace_odd_field {
            base + 1
        } else {
            base
        }
    }

    /// Hardware PAL flag bit (`$213F` `STAT78` bit 4: `0` = NTSC, `0x10` = PAL).
    #[inline]
    pub const fn stat78_pal_bit(self) -> u8 {
        match self {
            Self::Ntsc => 0x00,
            Self::Pal => 0x10,
        }
    }

    /// Canonical lowercase CLI/UI slug (`"ntsc"` or `"pal"`).
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Ntsc => "ntsc",
            Self::Pal => "pal",
        }
    }

    /// Parses a case-insensitive region slug.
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

/// Deinterlacing algorithm applied when SNES `SETINI` interlace mode (`448`/`478` lines) is active.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SnesDeinterlaceMode {
    /// Combines persistent even and odd fields into a full-resolution frame (crisp static detail).
    #[default]
    Weave,
    /// Presents the active field vertically interpolated across alternating scanlines (zero motion combing).
    Bob,
}

impl SnesDeinterlaceMode {
    /// Canonical lowercase slug (`"weave"` or `"bob"`).
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Weave => "weave",
            Self::Bob => "bob",
        }
    }

    /// Parses a case-insensitive deinterlace mode slug.
    pub fn from_slug(slug: &str) -> Option<Self> {
        if slug.eq_ignore_ascii_case("weave") {
            Some(Self::Weave)
        } else if slug.eq_ignore_ascii_case("bob") {
            Some(Self::Bob)
        } else {
            None
        }
    }
}

/// SNES-specific display post-processing and interlace presentation options.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SnesVideoOptions {
    /// Horizontally blends adjacent Sub/Main pixels when `SETINI` Pseudo-HiRes mode is active,
    /// matching analog CRT color-bleed transparency effects.
    pub pseudo_hires_blend: bool,
    /// Deinterlacing strategy used when `SETINI` bit 0 (interlace) is active.
    pub deinterlace: SnesDeinterlaceMode,
}

impl SnesVideoOptions {
    #[inline]
    pub const fn with_pseudo_hires_blend(mut self, enabled: bool) -> Self {
        self.pseudo_hires_blend = enabled;
        self
    }

    #[inline]
    pub const fn with_deinterlace(mut self, mode: SnesDeinterlaceMode) -> Self {
        self.deinterlace = mode;
        self
    }
}

/// Complete SNES machine configuration.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SnesConfig {
    /// Active video/clock region (`Ntsc` or `Pal`).
    pub region: SnesRegion,
    /// Automatically select `Ntsc` / `Pal` from cartridge header country code when mounting a ROM.
    pub auto_region: bool,
    /// Video presentation options (Pseudo-HiRes horizontal blend, Bob/Weave deinterlacing).
    pub video: SnesVideoOptions,
    /// Explicit SNES Mouse port (`Some(0)` = Port 1, `Some(1)` = Port 2, `None` = auto on Port 1
    /// when `InputFrame::pointer_active()` with `pointer_flags::RELATIVE`).
    pub mouse_port: Option<u8>,
}

impl Default for SnesConfig {
    fn default() -> Self {
        Self {
            region: SnesRegion::Ntsc,
            auto_region: true,
            video: SnesVideoOptions::default(),
            mouse_port: None,
        }
    }
}

impl SnesConfig {
    #[inline]
    pub const fn with_region(mut self, region: SnesRegion) -> Self {
        self.region = region;
        self.auto_region = false;
        self
    }

    #[inline]
    pub const fn with_video(mut self, video: SnesVideoOptions) -> Self {
        self.video = video;
        self
    }

    #[inline]
    pub const fn with_mouse_port(mut self, port: Option<u8>) -> Self {
        self.mouse_port = port;
        self
    }
}

/// Media slot IDs matching [`SNES_DESCRIPTOR`].
pub mod media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const BATTERY_SRAM: u8 = 1;
}

/// Canonical optional BYO DSP uPD77C25 firmware slot IDs matching [`SNES_DESCRIPTOR`].
pub mod firmware_ids {
    pub const DSP1: &str = "snes-dsp1";
    pub const DSP1B: &str = "snes-dsp1b";
    pub const DSP2: &str = "snes-dsp2";
    pub const DSP3: &str = "snes-dsp3";
    pub const DSP4: &str = "snes-dsp4";
}

static SNES_GAMEPAD_BUTTONS: &[ButtonDescriptor] = &[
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
        id: "b",
        label: "B",
    },
    ButtonDescriptor {
        bit: button_bits::A.trailing_zeros() as u8,
        id: "a",
        label: "A",
    },
    ButtonDescriptor {
        bit: button_bits::Y.trailing_zeros() as u8,
        id: "y",
        label: "Y",
    },
    ButtonDescriptor {
        bit: button_bits::X.trailing_zeros() as u8,
        id: "x",
        label: "X",
    },
    ButtonDescriptor {
        bit: button_bits::L.trailing_zeros() as u8,
        id: "l",
        label: "L",
    },
    ButtonDescriptor {
        bit: button_bits::R.trailing_zeros() as u8,
        id: "r",
        label: "R",
    },
    ButtonDescriptor {
        bit: button_bits::SELECT.trailing_zeros() as u8,
        id: "select",
        label: "Select",
    },
    ButtonDescriptor {
        bit: button_bits::START.trailing_zeros() as u8,
        id: "start",
        label: "Start",
    },
];

static SNES_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "Main",
    max_width: SNES_MAX_WIDTH,
    max_height: SNES_MAX_HEIGHT,
    par_num: 8,
    par_den: 7,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static SNES_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Player 1 Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: SNES_GAMEPAD_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Player 2 Pad",
        kind: InputDeviceKind::Gamepad {
            buttons: SNES_GAMEPAD_BUTTONS,
            axes: &[],
        },
        required: false,
    },
    InputPortDescriptor {
        port_id: 2,
        label: "SNES Mouse",
        kind: InputDeviceKind::Pointer {
            display_id: 0,
            relative: true,
            buttons: 2,
        },
        required: false,
    },
];

static SNES_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CARTRIDGE,
        name: "Cartridge",
        extensions: &[".sfc", ".smc", ".fig", ".swc"],
        writable: false,
        required: true,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::BATTERY_SRAM,
        name: "Battery Save (SRAM)",
        extensions: &[".srm", ".sav"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static SNES_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::DSP1,
        display_name: "DSP-1 uPD77C25 (Optional BYO LLE)",
        required: false,
        hle_available: true,
        expected_size: Some(8192),
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::DSP1B,
        display_name: "DSP-1B uPD77C25 (Optional BYO LLE)",
        required: false,
        hle_available: true,
        expected_size: Some(8192),
    },
    FirmwareSlotDescriptor {
        slot_id: 2,
        id: firmware_ids::DSP2,
        display_name: "DSP-2 uPD77C25 (Optional BYO LLE)",
        required: false,
        hle_available: true,
        expected_size: Some(8192),
    },
    FirmwareSlotDescriptor {
        slot_id: 3,
        id: firmware_ids::DSP3,
        display_name: "DSP-3 uPD77C25 (Optional BYO LLE)",
        required: false,
        hle_available: true,
        expected_size: Some(8192),
    },
    FirmwareSlotDescriptor {
        slot_id: 4,
        id: firmware_ids::DSP4,
        display_name: "DSP-4 uPD77C25 (Optional BYO LLE)",
        required: false,
        hle_available: true,
        expected_size: Some(8192),
    },
];

/// Authoritative static capability descriptor for `sys-snes` (`SystemId::Snes`).
pub static SNES_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Snes,
    display_name: "SNES",
    native_fps_num: SNES_NTSC_FPS_NUM,
    native_fps_den: SNES_NTSC_FPS_DEN,
    displays: SNES_DISPLAYS,
    input_ports: SNES_INPUT_PORTS,
    media_slots: SNES_MEDIA_SLOTS,
    firmware_slots: SNES_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snes_descriptor_matches_specification() {
        assert_eq!(SNES_DESCRIPTOR.id, SystemId::Snes);
        assert_eq!(SNES_DESCRIPTOR.display_name, "SNES");
        assert_eq!(SNES_DESCRIPTOR.native_fps_num, 39_375_000);
        assert_eq!(SNES_DESCRIPTOR.native_fps_den, 655_171);
        assert!((SNES_DESCRIPTOR.native_fps() - 60.0988).abs() < 0.001);

        assert_eq!(SNES_DESCRIPTOR.displays.len(), 1);
        let disp = SNES_DESCRIPTOR.displays[0];
        assert_eq!(disp.id, 0);
        assert_eq!(disp.max_width, 512);
        assert_eq!(disp.max_height, 448);
        assert_eq!((disp.par_num, disp.par_den), (8, 7));
        assert_eq!((disp.aspect_num, disp.aspect_den), (4, 3));
        assert!(!disp.touch_capable);

        assert_eq!(SNES_DESCRIPTOR.input_ports.len(), 3);
        for port_idx in 0..2 {
            let port = SNES_DESCRIPTOR.input_ports[port_idx];
            assert_eq!(port.port_id as usize, port_idx);
            match port.kind {
                InputDeviceKind::Gamepad { buttons, axes } => {
                    assert_eq!(buttons.len(), 12);
                    assert!(axes.is_empty());
                    let ids: Vec<&str> = buttons.iter().map(|b| b.id).collect();
                    assert_eq!(
                        ids,
                        vec![
                            "up", "down", "left", "right", "b", "a", "y", "x", "l", "r", "select",
                            "start"
                        ]
                    );
                }
                other => panic!("expected Gamepad on port {port_idx}, got {other:?}"),
            }
        }
        assert!(matches!(
            SNES_DESCRIPTOR.input_ports[2].kind,
            InputDeviceKind::Pointer {
                display_id: 0,
                relative: true,
                buttons: 2
            }
        ));

        assert_eq!(SNES_DESCRIPTOR.media_slots.len(), 2);
        assert_eq!(SNES_DESCRIPTOR.media_slots[0].name, "Cartridge");
        assert_eq!(
            SNES_DESCRIPTOR.media_slots[0].extensions,
            &[".sfc", ".smc", ".fig", ".swc"]
        );
        assert!(!SNES_DESCRIPTOR.media_slots[0].writable);
        assert!(SNES_DESCRIPTOR.media_slots[0].required);
        assert_eq!(SNES_DESCRIPTOR.media_slots[1].name, "Battery Save (SRAM)");
        assert_eq!(SNES_DESCRIPTOR.media_slots[1].extensions, &[".srm", ".sav"]);
        assert!(SNES_DESCRIPTOR.media_slots[1].writable);
        assert!(!SNES_DESCRIPTOR.media_slots[1].required);

        assert_eq!(SNES_DESCRIPTOR.firmware_slots.len(), 5);
        let expected_fw = [
            ("snes-dsp1", "DSP-1 uPD77C25 (Optional BYO LLE)"),
            ("snes-dsp1b", "DSP-1B uPD77C25 (Optional BYO LLE)"),
            ("snes-dsp2", "DSP-2 uPD77C25 (Optional BYO LLE)"),
            ("snes-dsp3", "DSP-3 uPD77C25 (Optional BYO LLE)"),
            ("snes-dsp4", "DSP-4 uPD77C25 (Optional BYO LLE)"),
        ];
        for (i, (id, name)) in expected_fw.iter().enumerate() {
            let slot = SNES_DESCRIPTOR.firmware_slots[i];
            assert_eq!(slot.slot_id as usize, i);
            assert_eq!(slot.id, *id);
            assert_eq!(slot.display_name, *name);
            assert!(!slot.required);
            assert!(slot.hle_available);
            assert_eq!(slot.expected_size, Some(8192));
        }
    }

    #[test]
    fn region_timing_and_config_serde_round_trip() {
        assert!((SnesRegion::Ntsc.nominal_fps() - 60.0988).abs() < 0.001);
        assert!((SnesRegion::Pal.nominal_fps() - 50.0070).abs() < 0.001);
        assert_eq!(SnesRegion::Ntsc.scanlines_per_frame(false), 262);
        assert_eq!(SnesRegion::Ntsc.scanlines_per_frame(true), 263);
        assert_eq!(SnesRegion::Pal.scanlines_per_frame(false), 312);
        assert_eq!(SnesRegion::Pal.scanlines_per_frame(true), 313);
        assert_eq!(SnesRegion::Ntsc.stat78_pal_bit(), 0x00);
        assert_eq!(SnesRegion::Pal.stat78_pal_bit(), 0x10);
        assert_eq!(SnesRegion::from_slug("NTSC"), Some(SnesRegion::Ntsc));
        assert_eq!(SnesRegion::from_slug("pal"), Some(SnesRegion::Pal));
        assert_eq!(SnesRegion::from_slug("secam"), None);

        assert_eq!(
            SnesDeinterlaceMode::from_slug("weave"),
            Some(SnesDeinterlaceMode::Weave)
        );
        assert_eq!(
            SnesDeinterlaceMode::from_slug("BOB"),
            Some(SnesDeinterlaceMode::Bob)
        );
        assert_eq!(SnesDeinterlaceMode::from_slug("other"), None);

        let cfg = SnesConfig::default()
            .with_region(SnesRegion::Pal)
            .with_video(
                SnesVideoOptions::default()
                    .with_pseudo_hires_blend(true)
                    .with_deinterlace(SnesDeinterlaceMode::Bob),
            )
            .with_mouse_port(Some(1));
        let encoded = postcard::to_allocvec(&cfg).unwrap();
        let decoded: SnesConfig = postcard::from_bytes(&encoded).unwrap();
        assert_eq!(decoded, cfg);
    }
}
