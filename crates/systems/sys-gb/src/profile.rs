// SPDX-License-Identifier: MIT
//! GB / GBC hardware profile selection, system metadata descriptor, DMG/CGB palettes,
//! CGB reflective TFT LCD color-correction LUT, and Platform v2 SGB bridge hook seam.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    button_bits, ButtonDescriptor, DisplayDescriptor, FirmwareSlotDescriptor, InputDeviceKind,
    InputPortDescriptor, MediaSlotDescriptor, SystemDescriptor, SystemId,
};
use wasmulator_cpu_sm83::HardwareModel;

/// Native GB / GBC LCD width in pixels.
pub const GB_DISPLAY_WIDTH: usize = 160;
/// Native GB / GBC LCD height in pixels.
pub const GB_DISPLAY_HEIGHT: usize = 144;
/// Exact master dot clock frequency (`4.194304 MHz`).
pub const GB_MASTER_CLOCK_HZ: u32 = 4_194_304;
/// Exact dot cycles per scanline (`456` dots).
pub const GB_DOTS_PER_SCANLINE: u32 = 456;
/// Total scanlines per frame (`144` visible + `10` VBlank = `154`).
pub const GB_SCANLINES_PER_FRAME: u16 = 154;
/// Exact dot cycles per video frame (`154 * 456 = 70,224` dots).
pub const GB_DOTS_PER_FRAME: u32 = 70_224;
/// Exact rational native frame rate numerator (`4_194_304 / 70_224 ≈ 59.7275 Hz`).
pub const GB_FPS_NUM: u32 = GB_MASTER_CLOCK_HZ;
/// Exact rational native frame rate denominator (`70_224`).
pub const GB_FPS_DEN: u32 = GB_DOTS_PER_FRAME;

/// Optional BYO DMG boot ROM byte length (`256` B).
pub const GB_BOOT_ROM_BYTES: usize = 256;
/// Optional BYO CGB boot ROM byte length (`2304` B).
pub const GBC_BOOT_ROM_BYTES: usize = 2304;

/// Media slot constants aligned with `apps/web/src/abi/types.ts` (`GB_MEDIA_SLOT`).
pub mod media_slots {
    /// Primary Game Boy / Game Boy Color cartridge ROM (`.gb`, `.gbc`).
    pub const CARTRIDGE: u8 = 0;
    /// Battery-backed SRAM (`.sav`) + optional 48-byte MBC3 RTC tail (`.rtc`).
    pub const SAVE_RAM: u8 = 1;
}

/// Optional BYO firmware slot keys aligned with `apps/web/src/abi/types.ts` (`GB_FIRMWARE_KEYS`).
pub mod firmware_ids {
    /// Optional 256-byte DMG boot ROM (`$0000..=$00FF`).
    pub const GB_BOOT: &str = "gb-boot";
    /// Optional 2304-byte CGB boot ROM (`$0000..=$00FF` + `$0200..=$08FF`).
    pub const GBC_BOOT: &str = "gbc-boot";
}

/// Canonical 4-shade DMG Classic Olive palette (`[r, g, b]` lightest -> darkest).
pub const DMG_PALETTE_CLASSIC_OLIVE: [[u8; 3]; 4] = [
    [0xE0, 0xF8, 0xD0],
    [0x88, 0xC0, 0x70],
    [0x34, 0x68, 0x56],
    [0x08, 0x18, 0x20],
];

/// Canonical 4-shade DMG Pocket Gray palette (`[r, g, b]` lightest -> darkest).
pub const DMG_PALETTE_POCKET_GRAY: [[u8; 3]; 4] = [
    [0xF0, 0xF4, 0xEC],
    [0xA8, 0xB0, 0xA4],
    [0x58, 0x60, 0x58],
    [0x14, 0x18, 0x14],
];

/// Neutral 2-bit grayscale palette (`#FFFFFF`, `#AAAAAA`, `#555555`, `#000000`) used by `dmg-acid2`.
pub const DMG_PALETTE_GRAYSCALE: [[u8; 3]; 4] = [
    [0xFF, 0xFF, 0xFF],
    [0xAA, 0xAA, 0xAA],
    [0x55, 0x55, 0x55],
    [0x00, 0x00, 0x00],
];

static GB_BUTTONS: &[ButtonDescriptor] = &[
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

static GB_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "LCD",
    max_width: GB_DISPLAY_WIDTH as u16,
    max_height: GB_DISPLAY_HEIGHT as u16,
    par_num: 1,
    par_den: 1,
    aspect_num: 10,
    aspect_den: 9,
    touch_capable: false,
}];

static GB_INPUT_PORTS: &[InputPortDescriptor] = &[InputPortDescriptor {
    port_id: 0,
    label: "Handheld Pad",
    kind: InputDeviceKind::Gamepad {
        buttons: GB_BUTTONS,
        axes: &[],
    },
    required: true,
}];

static GB_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: media_slots::CARTRIDGE,
        name: "Cartridge",
        extensions: &["gb", "gbc"],
        writable: false,
        required: true,
        hot_swappable: false,
    },
    MediaSlotDescriptor {
        slot_id: media_slots::SAVE_RAM,
        name: "Battery RAM / RTC Save",
        extensions: &["sav", "rtc"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

static GB_FIRMWARE_SLOTS: &[FirmwareSlotDescriptor] = &[
    FirmwareSlotDescriptor {
        slot_id: 0,
        id: firmware_ids::GB_BOOT,
        display_name: "DMG Boot ROM (Optional BYO · 256 B)",
        required: false,
        hle_available: true,
        expected_size: Some(GB_BOOT_ROM_BYTES as u32),
    },
    FirmwareSlotDescriptor {
        slot_id: 1,
        id: firmware_ids::GBC_BOOT,
        display_name: "CGB Boot ROM (Optional BYO · 2304 B)",
        required: false,
        hle_available: true,
        expected_size: Some(GBC_BOOT_ROM_BYTES as u32),
    },
];

/// Static system capability descriptor for `SystemId::Gb` (`7`).
pub static GB_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Gb,
    display_name: "GB / GBC",
    native_fps_num: GB_FPS_NUM,
    native_fps_den: GB_FPS_DEN,
    displays: GB_DISPLAYS,
    input_ports: GB_INPUT_PORTS,
    media_slots: GB_MEDIA_SLOTS,
    firmware_slots: GB_FIRMWARE_SLOTS,
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// User-selected hardware profile (`Auto` inspects cartridge header byte `$0143`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum GbHardwareProfile {
    /// Detect DMG vs CGB automatically from cartridge header `$0143` bit 7.
    #[default]
    Auto = 0,
    /// Original monochrome Game Boy (`DMG-ABC`).
    Dmg = 1,
    /// Game Boy Color (`CGB`; enters DMG-compatibility mode for monochrome cartridges).
    Cgb = 2,
}

impl GbHardwareProfile {
    /// Parses a case-insensitive profile slug (`"auto"`, `"dmg"`, `"cgb"` / `"gbc"`).
    pub fn from_slug(slug: &str) -> Option<Self> {
        if slug.eq_ignore_ascii_case("auto") {
            Some(Self::Auto)
        } else if slug.eq_ignore_ascii_case("dmg") || slug.eq_ignore_ascii_case("gb") {
            Some(Self::Dmg)
        } else if slug.eq_ignore_ascii_case("cgb") || slug.eq_ignore_ascii_case("gbc") {
            Some(Self::Cgb)
        } else {
            None
        }
    }

    /// Resolves the effective runtime hardware mode given the cartridge's `$0143` CGB flag byte.
    #[inline]
    pub const fn resolve(self, cgb_flag: u8) -> GbEffectiveMode {
        let cart_cgb = (cgb_flag & 0x80) != 0;
        match self {
            Self::Auto => {
                if cart_cgb {
                    GbEffectiveMode::Cgb
                } else {
                    GbEffectiveMode::Dmg
                }
            }
            Self::Dmg => GbEffectiveMode::Dmg,
            Self::Cgb => {
                if cart_cgb {
                    GbEffectiveMode::Cgb
                } else {
                    GbEffectiveMode::CgbDmgCompat
                }
            }
        }
    }
}

/// Active resolved hardware execution mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum GbEffectiveMode {
    /// Monochrome Game Boy (`DMG-ABC`).
    #[default]
    Dmg = 0,
    /// Game Boy Color running in native CGB mode.
    Cgb = 1,
    /// Game Boy Color running a monochrome DMG cartridge in DMG-compatibility mode.
    CgbDmgCompat = 2,
}

impl GbEffectiveMode {
    /// Returns `true` when running on CGB silicon (either native CGB or DMG-compat mode).
    #[inline]
    pub const fn is_cgb_hardware(self) -> bool {
        !matches!(self, Self::Dmg)
    }

    /// Returns `true` only when full native CGB features (VRAM bank 1, BG attrs, double speed,
    /// HDMA, CGB WRAM banks, OAM-index priority) are unlocked.
    #[inline]
    pub const fn is_cgb_native(self) -> bool {
        matches!(self, Self::Cgb)
    }

    /// Maps to [`wasmulator_cpu_sm83::HardwareModel`] for post-boot CPU initialization.
    #[inline]
    pub const fn cpu_model(self) -> HardwareModel {
        match self {
            Self::Dmg => HardwareModel::Dmg,
            Self::Cgb => HardwareModel::Cgb,
            Self::CgbDmgCompat => HardwareModel::CgbDmgCompat,
        }
    }
}

/// Selectable 4-shade DMG palette presets.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum GbDmgPalettePreset {
    #[default]
    ClassicOlive,
    PocketGray,
    Grayscale,
    Custom,
}

/// Runtime display and hardware configuration for [`crate::GbMachine`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GbConfig {
    pub profile: GbHardwareProfile,
    /// 4-shade DMG palette ordered lightest (`0`) to darkest (`3`), `[r, g, b]`.
    pub dmg_palette: [[u8; 3]; 4],
    /// Enables authentic reflective CGB TFT LCD color-correction curve & cross-channel matrix.
    pub color_correction: bool,
}

impl Default for GbConfig {
    fn default() -> Self {
        Self {
            profile: GbHardwareProfile::Auto,
            dmg_palette: DMG_PALETTE_CLASSIC_OLIVE,
            color_correction: true,
        }
    }
}

impl GbConfig {
    /// Applies a 12-byte packed RGB triple array (`[r0,g0,b0, ..., r3,g3,b3]`).
    pub fn set_dmg_palette_rgb12(&mut self, rgb12: &[u8]) {
        if rgb12.len() < 12 {
            return;
        }
        for i in 0..4 {
            self.dmg_palette[i] = [rgb12[i * 3], rgb12[i * 3 + 1], rgb12[i * 3 + 2]];
        }
    }

    /// Applies a built-in DMG palette preset.
    pub fn set_dmg_palette_preset(&mut self, preset: GbDmgPalettePreset) {
        match preset {
            GbDmgPalettePreset::ClassicOlive => self.dmg_palette = DMG_PALETTE_CLASSIC_OLIVE,
            GbDmgPalettePreset::PocketGray => self.dmg_palette = DMG_PALETTE_POCKET_GRAY,
            GbDmgPalettePreset::Grayscale => self.dmg_palette = DMG_PALETTE_GRAYSCALE,
            GbDmgPalettePreset::Custom => {}
        }
    }
}

/// Expands a 15-bit CGB RGB555 color (`0bbbbbgggggrrrrr`) to raw linear RGBA8888
/// using exact bit replication `(c << 3) | (c >> 2)` (matching `cgb-acid2-reference.png`).
#[inline]
pub const fn rgb555_to_raw_rgba(rgb555: u16) -> [u8; 4] {
    let r5 = (rgb555 & 0x1F) as u8;
    let g5 = ((rgb555 >> 5) & 0x1F) as u8;
    let b5 = ((rgb555 >> 10) & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g5 << 3) | (g5 >> 2),
        (b5 << 3) | (b5 >> 2),
        0xFF,
    ]
}

/// Clean-room CGB reflective TFT LCD color-correction curve & cross-channel matrix
/// matching `apps/web/src/renderer/calibration.ts::applyCgbLcdColorCorrectionRgb`.
pub fn rgb555_to_corrected_rgba(rgb555: u16) -> [u8; 4] {
    let raw = rgb555_to_raw_rgba(rgb555);
    let rn = (f64::from(raw[0]) / 255.0).clamp(0.0, 1.0);
    let gn = (f64::from(raw[1]) / 255.0).clamp(0.0, 1.0);
    let bn = (f64::from(raw[2]) / 255.0).clamp(0.0, 1.0);

    let lr = rn.powf(2.2);
    let lg = gn.powf(2.2);
    let lb = bn.powf(2.2);

    let cr = (lr * 0.855 + lg * 0.115 + lb * 0.03).clamp(0.0, 1.0);
    let cg = (lr * 0.04 + lg * 0.78 + lb * 0.18).clamp(0.0, 1.0);
    let cb = (lr * 0.025 + lg * 0.155 + lb * 0.82).clamp(0.0, 1.0);

    let inv_gamma = 1.0 / 2.2;
    [
        (cr.powf(inv_gamma) * 255.0).round().clamp(0.0, 255.0) as u8,
        (cg.powf(inv_gamma) * 255.0).round().clamp(0.0, 255.0) as u8,
        (cb.powf(inv_gamma) * 255.0).round().clamp(0.0, 255.0) as u8,
        0xFF,
    ]
}

/// Precomputed 32,768-entry CGB RGB555 -> RGBA8888 LUT (`u32` packed LE RGBA)
/// so hot scanline rendering performs a single L2/L3 table lookup with zero float math.
#[derive(Clone)]
pub struct CgbColorLut {
    raw: Box<[[u8; 4]; 32_768]>,
    corrected: Box<[[u8; 4]; 32_768]>,
}

impl Default for CgbColorLut {
    fn default() -> Self {
        Self::new()
    }
}

impl CgbColorLut {
    pub fn new() -> Self {
        let mut raw = vec![[0u8; 4]; 32_768].into_boxed_slice();
        let mut corrected = vec![[0u8; 4]; 32_768].into_boxed_slice();
        for c in 0..32_768u16 {
            raw[usize::from(c)] = rgb555_to_raw_rgba(c);
            corrected[usize::from(c)] = rgb555_to_corrected_rgba(c);
        }
        Self {
            raw: raw.try_into().unwrap_or_else(|_| unreachable!()),
            corrected: corrected.try_into().unwrap_or_else(|_| unreachable!()),
        }
    }

    #[inline(always)]
    pub fn lookup(&self, rgb555: u16, color_correction: bool) -> [u8; 4] {
        let idx = usize::from(rgb555 & 0x7FFF);
        if color_correction {
            self.corrected[idx]
        } else {
            self.raw[idx]
        }
    }
}

/// CGB DMG-compatibility auto-palette triple `(BG, OBJ0, OBJ1)` in RGB555.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CgbDmgCompatPalettes {
    pub bg: [u16; 4],
    pub obj0: [u16; 4],
    pub obj1: [u16; 4],
}

/// Default CGB DMG-compatibility palette (Dark Green/Blue BG + Red OBJ0/OBJ1).
///
/// Exact match for unlicensed / homebrew DMG cartridges on CGB hardware
/// (including `dmg-acid2-reference-cgb.png`).
pub const CGB_DMG_DEFAULT_PALETTES: CgbDmgCompatPalettes = CgbDmgCompatPalettes {
    bg: [0x7FFF, 0x1BEF, 0x6180, 0x0000],
    obj0: [0x7FFF, 0x421F, 0x1CF2, 0x0000],
    obj1: [0x7FFF, 0x421F, 0x1CF2, 0x0000],
};

/// Selects a clean-room CGB DMG-compatibility palette triple from cartridge header metadata
/// (`$0134..=$0143` title checksum & licensee bytes `$0144..=$0145`, `$014B`).
///
/// - Unlicensed / non-Nintendo licensee cartridges (including `dmg-acid2.gb` where `old_lic == 0`)
///   receive [`CGB_DMG_DEFAULT_PALETTES`], matching real CGB boot ROM fallback behavior.
/// - Licensed monochrome cartridges (`old_lic == 0x01` or `old_lic == 0x33 && new_lic == b"01"`)
///   select a deterministic clean-room palette preset indexed by the 8-bit title checksum.
pub fn select_cgb_dmg_compat_palettes(
    title_checksum: u8,
    old_licensee: u8,
    new_licensee: [u8; 2],
) -> CgbDmgCompatPalettes {
    let is_nintendo_licensed =
        old_licensee == 0x01 || (old_licensee == 0x33 && new_licensee == *b"01");
    if !is_nintendo_licensed {
        return CGB_DMG_DEFAULT_PALETTES;
    }

    // Deterministic clean-room palette bank keyed by header title checksum (`sum($0134..=$0143)`).
    const PRESETS: &[CgbDmgCompatPalettes] = &[
        // 0: Classic Dark Green/Blue BG + Red OBJ
        CGB_DMG_DEFAULT_PALETTES,
        // 1: Pastel Blue BG + Warm Red/Green OBJ
        CgbDmgCompatPalettes {
            bg: [0x7FFF, 0x7E90, 0x7D40, 0x0000],
            obj0: [0x7FFF, 0x329F, 0x001F, 0x0000],
            obj1: [0x7FFF, 0x1BF0, 0x0260, 0x0000],
        },
        // 2: Warm Sepia BG + Crimson/Cobalt OBJ
        CgbDmgCompatPalettes {
            bg: [0x7FFF, 0x52B5, 0x294A, 0x0000],
            obj0: [0x7FFF, 0x421F, 0x1CF2, 0x0000],
            obj1: [0x7FFF, 0x7E10, 0x4900, 0x0000],
        },
        // 3: Forest Green BG + Amber/Crimson OBJ
        CgbDmgCompatPalettes {
            bg: [0x7FFF, 0x3FE0, 0x0280, 0x0000],
            obj0: [0x7FFF, 0x03FF, 0x01BF, 0x0000],
            obj1: [0x7FFF, 0x421F, 0x001F, 0x0000],
        },
        // 4: Golden Yellow BG + Blue/Red OBJ
        CgbDmgCompatPalettes {
            bg: [0x7FFF, 0x2FFF, 0x025F, 0x0000],
            obj0: [0x7FFF, 0x7E10, 0x6000, 0x0000],
            obj1: [0x7FFF, 0x421F, 0x001F, 0x0000],
        },
        // 5: Crisp Grayscale BG + Red/Blue OBJ
        CgbDmgCompatPalettes {
            bg: [0x7FFF, 0x5294, 0x294A, 0x0000],
            obj0: [0x7FFF, 0x421F, 0x1CF2, 0x0000],
            obj1: [0x7FFF, 0x7E10, 0x5000, 0x0000],
        },
        // 6: Ocean Teal BG + Coral/Gold OBJ
        CgbDmgCompatPalettes {
            bg: [0x7FFF, 0x67E8, 0x4A00, 0x0000],
            obj0: [0x7FFF, 0x329F, 0x001F, 0x0000],
            obj1: [0x7FFF, 0x1BFF, 0x021F, 0x0000],
        },
        // 7: Sunset Orange BG + Indigo/Emerald OBJ
        CgbDmgCompatPalettes {
            bg: [0x7FFF, 0x2B5F, 0x1115, 0x0000],
            obj0: [0x7FFF, 0x7DC8, 0x5400, 0x0000],
            obj1: [0x7FFF, 0x1BEF, 0x0260, 0x0000],
        },
    ];
    PRESETS[usize::from(title_checksum) % PRESETS.len()]
}

/// Clean-room architectural hook seam for future Platform v2 SNES Super Game Boy (SGB)
/// command packet, border, and 4-palette attribute integration.
///
/// Zero cost in hot loops: concrete value-typed state (`no dyn`) that passively observes
/// `$FF00` P14/P15 joypad command pulses only when SGB bridging is explicitly enabled.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SgbBridgeHook {
    /// Set to `true` by a future Platform v2 SNES+GB SGB host bridge.
    pub enabled: bool,
    /// Multi-player controller slot index (`0..=3`, `MLT_REQ`).
    pub player_index: u8,
    /// Active SGB player count (`1`, `2`, or `4`).
    pub player_count: u8,
    /// Current 128-bit SGB command packet shift accumulator.
    pub packet_buf: [u8; 16],
    /// Bit index (`0..=128`) within the active command packet (`0xFF` = idle).
    pub bit_index: u8,
    /// Completed 16-byte SGB command packets queued for a host SNES SGB bridge.
    pub pending_packets: Vec<[u8; 16]>,
}

impl SgbBridgeHook {
    /// Resets SGB packet transfer state while preserving `enabled`.
    pub fn reset(&mut self) {
        self.player_index = 0;
        self.player_count = 1;
        self.packet_buf = [0; 16];
        self.bit_index = 0xFF;
        self.pending_packets.clear();
    }

    /// Observes a write to `P1`/`JOYP` (`$FF00`) bits 4..5 when SGB bridging is enabled.
    #[inline]
    pub fn on_joyp_write(&mut self, prev_select: u8, new_select: u8) {
        if !self.enabled {
            return;
        }
        let sel = new_select & 0x30;
        // Reset pulse: both P14 (bit 4) and P15 (bit 5) pulled low (`0x00`).
        if sel == 0x00 {
            self.packet_buf = [0; 16];
            self.bit_index = 0;
            return;
        }
        // Only capture transitions from idle high (`0x30`) to a single low line (`0x10` or `0x20`).
        if (prev_select & 0x30) == 0x30 && self.bit_index != 0xFF {
            if self.bit_index < 128 {
                let bit_val = u8::from(sel == 0x10); // P15 low = 1, P14 low = 0
                let byte_idx = usize::from(self.bit_index >> 3);
                let bit_pos = self.bit_index & 7;
                self.packet_buf[byte_idx] |= bit_val << bit_pos;
                self.bit_index += 1;
            } else if sel == 0x20 {
                // Stop bit (0) completes the 16-byte command packet.
                self.pending_packets.push(self.packet_buf);
                self.bit_index = 0xFF;
            }
        }
    }

    /// Drains queued 16-byte SGB command packets for a future SNES SGB host bridge.
    pub fn take_pending_packets(&mut self) -> Vec<[u8; 16]> {
        core::mem::take(&mut self.pending_packets)
    }
}
