// SPDX-License-Identifier: MIT
//! Clean-room SNK Neo Geo Pocket K1GE (Monochrome) & K2GE (4096-Color RGB444) scanline PPU
//! (`160 × 152`, 199 scanlines/frame):
//! - 2 scrollable `32×32` tile planes (`Plane 1` `$9000..$97FF`, `Plane 2` `$9800..$9FFF`) with
//!   independent X/Y scroll (`$8032..$8035`), per-tile H/V flip, and dynamic priority (`$8030`).
//! - 64 hardware `8×8` sprites (`$8800..$88FF`, color palette RAM `$8C00..$8C3F`) with hardware
//!   relative coordinate chaining (`H.CHAIN`/`V.CHAIN`), 2-bit priority, H/V flip, and global
//!   sprite X/Y offset (`$8020/$8021`).
//! - Rectangular clipping window (`$8002..$8005`) with outside-of-window border color (`$8012`),
//!   LCD inversion (`NEG`, `$8012` bit 7), live raster counters (`$8008`/`$8009`), status (`$8010`),
//!   and HBlank/VBlank IRQ enables (`$8000`).
//! - Precomputed 4096-entry RGB444 LUTs for raw & reflective LCD color-correction modes plus
//!   authentic 8-shade K1GE monochrome palettes (`grayscale`, `k1ge-green`, `k1ge-amber`, `k1ge-red`).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use crate::profile::{NgpEffectiveModel, NgpMonoPalette, NGP_DISPLAY_HEIGHT, NGP_DISPLAY_WIDTH};

/// Total character tiles in Tile Pattern RAM (`$A000..=$BFFF`, `512` tiles × `16` bytes = `8 KiB`).
pub const K2GE_TILE_COUNT: usize = 512;
/// Tile Pattern RAM size in bytes (`8 KiB`).
pub const K2GE_CHAR_RAM_BYTES: usize = K2GE_TILE_COUNT * 16;
/// Scroll Plane tilemap size in bytes (`32 × 32 × 2 = 2 KiB`).
pub const K2GE_PLANE_BYTES: usize = 32 * 32 * 2;
/// Hardware Sprite Attribute RAM size in bytes (`64 × 4 = 256` bytes).
pub const K2GE_SPRITE_RAM_BYTES: usize = 64 * 4;
/// K2GE Color Sprite Palette RAM size in bytes (`64` bytes at `$8C00..=$8C3F`).
pub const K2GE_SPRITE_COLOR_BYTES: usize = 64;
/// K2GE Color Palette RAM size in bytes (`256 × 2 = 512` bytes at `$8200..=$83FF`).
pub const K2GE_PALETTE_RAM_BYTES: usize = 512;
/// K1GE Monochrome Palette register block size (`$8100..=$8118`, `25` bytes).
pub const K1GE_MONO_PAL_BYTES: usize = 25;
/// RGBA8888 framebuffer byte size (`160 × 152 × 4 = 97_280` bytes).
pub const NGP_FRAMEBUFFER_BYTES: usize =
    (NGP_DISPLAY_WIDTH as usize) * (NGP_DISPLAY_HEIGHT as usize) * 4;
/// Hardware per-scanline sprite evaluation budget before `STATUS` (`$8010`) bit 7 (`C.OVR`) latches.
pub const K2GE_MAX_SPRITES_PER_SCANLINE: usize = 32;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RenderColorMode {
    /// Native K1GE Monochrome hardware (`!effective_model.is_color()`): 8-shade host mono palette.
    NativeMono,
    /// K2GE Color hardware in K1GE-compatibility mode (`effective_model.is_color() && (k2ge_mode & 0x80) != 0`):
    /// K1GE 3-bit shades resolved through K2GE `$8380..=$83DF` colorization palette RAM + `$83E0..=$83FF` BG/OOW.
    ColorK1geCompat,
    /// Native K2GE 4096-Color mode (`effective_model.is_color() && (k2ge_mode & 0x80) == 0`).
    ColorK2ge,
}

/// Pure-integer reflective TFT LCD intensity ramp (`0..=15` -> `0..=255`).
const REFLECTIVE_GAMMA_4BIT: [u32; 16] = [
    0, 14, 28, 43, 60, 77, 96, 115, 135, 155, 175, 195, 214, 231, 245, 255,
];

/// Converts a 12-bit K2GE RGB444 word (`0000_BBBB_GGGG_RRRR`) into raw `[R, G, B, 0xFF]`.
#[inline]
pub const fn rgb444_to_raw_rgba(rgb444: u16) -> [u8; 4] {
    let r4 = (rgb444 & 0x000F) as u8;
    let g4 = ((rgb444 >> 4) & 0x000F) as u8;
    let b4 = ((rgb444 >> 8) & 0x000F) as u8;
    [(r4 << 4) | r4, (g4 << 4) | g4, (b4 << 4) | b4, 0xFF]
}

/// Converts a 12-bit K2GE RGB444 word (`0000_BBBB_GGGG_RRRR`) into reflective TFT LCD
/// color-corrected `[R, G, B, 0xFF]` using deterministic pure-integer arithmetic.
#[inline]
pub const fn rgb444_to_corrected_rgba(rgb444: u16) -> [u8; 4] {
    let r = REFLECTIVE_GAMMA_4BIT[(rgb444 & 0x000F) as usize];
    let g = REFLECTIVE_GAMMA_4BIT[((rgb444 >> 4) & 0x000F) as usize];
    let b = REFLECTIVE_GAMMA_4BIT[((rgb444 >> 8) & 0x000F) as usize];
    let ro = (220 * r + 24 * g + 12 * b) >> 8;
    let go = (14 * r + 216 * g + 26 * b) >> 8;
    let bo = (10 * r + 24 * g + 222 * b) >> 8;
    [
        if ro > 255 { 255 } else { ro as u8 },
        if go > 255 { 255 } else { go as u8 },
        if bo > 255 { 255 } else { bo as u8 },
        0xFF,
    ]
}

/// Builds a 4096-entry RGBA8888 LUT for all 12-bit K2GE RGB444 colors.
fn build_rgb444_lut(corrected: bool) -> Box<[[u8; 4]; 4096]> {
    let mut table = vec![[0u8; 4]; 4096];
    for (idx, slot) in table.iter_mut().enumerate() {
        *slot = if corrected {
            rgb444_to_corrected_rgba(idx as u16)
        } else {
            rgb444_to_raw_rgba(idx as u16)
        };
    }
    table.into_boxed_slice().try_into().unwrap()
}

/// Guest-only deterministic SaveState snapshot of [`NgpPpu`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NgpPpuSaveState {
    pub irq_ctrl: u8,
    pub wba_h: u8,
    pub wba_v: u8,
    pub wsi_h: u8,
    pub wsi_v: u8,
    pub frame_ref: u8,
    pub ras_h: u8,
    pub ras_v: u8,
    pub status: u8,
    pub ctrl_2d: u8,
    pub po_h: u8,
    pub po_v: u8,
    pub plane_prio: u8,
    pub s1_x: u8,
    pub s1_y: u8,
    pub s2_x: u8,
    pub s2_y: u8,
    pub led_ctrl: u8,
    pub k2ge_mode: u8,
    pub k2ge_unlock: u8,
    pub effective_model: NgpEffectiveModel,
    pub mono_regs: Vec<u8>,
    pub palette_ram: Vec<u8>,
    pub sprite_ram: Vec<u8>,
    pub sprite_color_ram: Vec<u8>,
    pub plane1: Vec<u8>,
    pub plane2: Vec<u8>,
    pub char_ram: Vec<u8>,
    pub misc_regs: Vec<u8>,
}

/// Clean-room SNK Neo Geo Pocket K1GE / K2GE scanline PPU (`$008000..=$00BFFF`).
#[derive(Clone, Debug)]
pub struct NgpPpu {
    /// `$8000`: VBlank IRQ enable (bit 7) & HBlank TI0 enable (bit 6).
    pub irq_ctrl: u8,
    /// `$8002`: Window Horizontal Origin (`WBA.H`).
    pub wba_h: u8,
    /// `$8003`: Window Vertical Origin (`WBA.V`).
    pub wba_v: u8,
    /// `$8004`: Window Horizontal Size (`WSI.H`).
    pub wsi_h: u8,
    /// `$8005`: Window Vertical Size (`WSI.V`).
    pub wsi_v: u8,
    /// `$8006`: Frame refresh register (`REF`, typically `0xC6`).
    pub frame_ref: u8,
    /// `$8008`: Horizontal raster counter (`RAS.H`, read-only).
    pub ras_h: u8,
    /// `$8009`: Vertical scanline counter (`RAS.V`, `0..=198`, read-only).
    pub ras_v: u8,
    /// `$8010`: Status register (`bit 7 = C.OVR`, `bit 6 = BLNK`, read-only).
    pub status: u8,
    /// `$8012`: Outside-of-Window Color (`bits 2..0`) + LCD Negative invert (`bit 7`).
    pub ctrl_2d: u8,
    /// `$8020`: Global Sprite Horizontal Offset (`PO.H`).
    pub po_h: u8,
    /// `$8021`: Global Sprite Vertical Offset (`PO.V`).
    pub po_v: u8,
    /// `$8030`: Plane Priority (`bit 7: 0 = Plane 1 front, 1 = Plane 2 front`).
    pub plane_prio: u8,
    /// `$8032`: Scroll Plane 1 X scroll (`S1SO.H`).
    pub s1_x: u8,
    /// `$8033`: Scroll Plane 1 Y scroll (`S1SO.V`).
    pub s1_y: u8,
    /// `$8034`: Scroll Plane 2 X scroll (`S2SO.H`).
    pub s2_x: u8,
    /// `$8035`: Scroll Plane 2 Y scroll (`S2SO.V`).
    pub s2_y: u8,
    /// `$8400`: LED control register.
    pub led_ctrl: u8,
    /// `$87E2`: K2GE Color/Mono compatibility mode (`bit 7 = 0` Color, `bit 7 = 1` K1GE Mono).
    pub k2ge_mode: u8,
    /// `$87F0`: K2GE mode unlock latch.
    pub k2ge_unlock: u8,

    /// Resolved silicon model (`Mono` = K1GE, `Color` = K2GE).
    pub effective_model: NgpEffectiveModel,
    /// Host presentation setting: reflective TFT LCD color correction toggle.
    pub lcd_color_correction: bool,
    /// Host presentation setting: 8-shade K1GE monochrome palette preset.
    pub mono_palette: NgpMonoPalette,

    /// `$8100..=$8118`: K1GE Monochrome palettes (`$8100..$8117`) & BG color (`$8118`).
    pub mono_regs: [u8; K1GE_MONO_PAL_BYTES],
    /// `$8200..=$83FF`: K2GE Color Palette RAM (256 × 16-bit LE RGB444 = 512 bytes).
    pub palette_ram: [u8; K2GE_PALETTE_RAM_BYTES],
    /// `$8800..=$88FF`: 64 Hardware Sprites × 4 bytes (`tile_lo, flags, x, y`).
    pub sprite_ram: [u8; K2GE_SPRITE_RAM_BYTES],
    /// `$8C00..=$8C3F`: 64 Sprite K2GE 4-bit color palette indices.
    pub sprite_color_ram: [u8; K2GE_SPRITE_COLOR_BYTES],
    /// `$9000..=$97FF`: Scroll Plane 1 `32×32` 16-bit LE tilemap (`2 KiB`).
    pub plane1: [u8; K2GE_PLANE_BYTES],
    /// `$9800..=$9FFF`: Scroll Plane 2 `32×32` 16-bit LE tilemap (`2 KiB`).
    pub plane2: [u8; K2GE_PLANE_BYTES],
    /// `$A000..=$BFFF`: 512 `8×8` 2bpp tiles (`8 KiB`).
    pub char_ram: [u8; K2GE_CHAR_RAM_BYTES],
    /// Miscellaneous low register mirror (`$8000..=$803F`) for unallocated offsets.
    misc_regs: [u8; 64],

    /// Rendered `160 × 152` RGBA8888 framebuffer (`97_280` bytes).
    pub framebuffer: Vec<u8>,
    /// Precomputed raw RGB444 -> RGBA8888 LUT (`4096` entries).
    lut_raw: Box<[[u8; 4]; 4096]>,
    /// Precomputed reflective LCD color-corrected RGB444 -> RGBA8888 LUT (`4096` entries).
    lut_corrected: Box<[[u8; 4]; 4096]>,
}

impl Default for NgpPpu {
    fn default() -> Self {
        Self::new(NgpEffectiveModel::Color, true, NgpMonoPalette::Grayscale)
    }
}

impl NgpPpu {
    /// Creates a new K1GE/K2GE PPU with precomputed RGB444 LUTs and RGBA8888 framebuffer.
    pub fn new(
        effective_model: NgpEffectiveModel,
        lcd_color_correction: bool,
        mono_palette: NgpMonoPalette,
    ) -> Self {
        let mut ppu = Self {
            irq_ctrl: 0xC0,
            wba_h: 0,
            wba_v: 0,
            wsi_h: NGP_DISPLAY_WIDTH as u8,
            wsi_v: NGP_DISPLAY_HEIGHT as u8,
            frame_ref: 0xC6,
            ras_h: 0,
            ras_v: 0,
            status: 0,
            ctrl_2d: 0,
            po_h: 0,
            po_v: 0,
            plane_prio: 0,
            s1_x: 0,
            s1_y: 0,
            s2_x: 0,
            s2_y: 0,
            led_ctrl: 0,
            k2ge_mode: if effective_model.is_color() {
                0x00
            } else {
                0x80
            },
            k2ge_unlock: 0,
            effective_model,
            lcd_color_correction,
            mono_palette,
            mono_regs: [0; K1GE_MONO_PAL_BYTES],
            palette_ram: [0; K2GE_PALETTE_RAM_BYTES],
            sprite_ram: [0; K2GE_SPRITE_RAM_BYTES],
            sprite_color_ram: [0; K2GE_SPRITE_COLOR_BYTES],
            plane1: [0; K2GE_PLANE_BYTES],
            plane2: [0; K2GE_PLANE_BYTES],
            char_ram: [0; K2GE_CHAR_RAM_BYTES],
            misc_regs: [0; 64],
            framebuffer: vec![0xFF; NGP_FRAMEBUFFER_BYTES],
            lut_raw: build_rgb444_lut(false),
            lut_corrected: build_rgb444_lut(true),
        };
        ppu.init_defaults(effective_model);
        ppu
    }

    /// Resets all PPU VRAM, palettes, and registers to clean power-on / BIOS-ready defaults.
    pub fn reset(&mut self, effective_model: NgpEffectiveModel) {
        self.effective_model = effective_model;
        self.irq_ctrl = 0xC0;
        self.wba_h = 0;
        self.wba_v = 0;
        self.wsi_h = NGP_DISPLAY_WIDTH as u8;
        self.wsi_v = NGP_DISPLAY_HEIGHT as u8;
        self.frame_ref = 0xC6;
        self.ras_h = 0;
        self.ras_v = 0;
        self.status = 0;
        self.ctrl_2d = 0;
        self.po_h = 0;
        self.po_v = 0;
        self.plane_prio = 0;
        self.s1_x = 0;
        self.s1_y = 0;
        self.s2_x = 0;
        self.s2_y = 0;
        self.led_ctrl = 0;
        self.k2ge_mode = if effective_model.is_color() {
            0x00
        } else {
            0x80
        };
        self.k2ge_unlock = 0;
        self.mono_regs.fill(0);
        self.palette_ram.fill(0);
        self.sprite_ram.fill(0);
        self.sprite_color_ram.fill(0);
        self.plane1.fill(0);
        self.plane2.fill(0);
        self.char_ram.fill(0);
        self.misc_regs.fill(0);
        self.framebuffer.fill(0xFF);
        self.init_defaults(effective_model);
    }

    /// Seeds sensible BIOS-compatible monochrome and default palette entries so early frames are legible.
    fn init_defaults(&mut self, _effective_model: NgpEffectiveModel) {
        // Default 8-shade K1GE mono palettes (colors 1, 2, 3 -> shades 2, 5, 7)
        for base in [0usize, 4, 8, 12, 16, 20] {
            self.mono_regs[base] = 0;
            self.mono_regs[base + 1] = 2;
            self.mono_regs[base + 2] = 5;
            self.mono_regs[base + 3] = 7;
        }
        self.mono_regs[0x18] = 0x00;

        // Default K2GE palette 0 entries for Sprite, Plane 1, Plane 2: [black, gray, light, white]
        for pal_base in [0x000usize, 0x080, 0x100] {
            let defaults: [u16; 4] = [0x0000, 0x0555, 0x0AAA, 0x0FFF];
            for (i, &c) in defaults.iter().enumerate() {
                let off = pal_base + i * 2;
                let [lo, hi] = c.to_le_bytes();
                self.palette_ram[off] = lo;
                self.palette_ram[off + 1] = hi;
            }
        }
        // Default K2GE K1GE-compat mono shade ramps (`$8380..$83DF`) + BG/OOW ramps (`$83E0..$83FF`)
        let mono_ramp: [u16; 8] = [
            0x0FFF, 0x0DDD, 0x0BBB, 0x0999, 0x0777, 0x0555, 0x0333, 0x0000,
        ];
        for group in 0..8 {
            let base = 0x180 + group * 16;
            for (s, &c) in mono_ramp.iter().enumerate() {
                let [lo, hi] = c.to_le_bytes();
                self.palette_ram[base + s * 2] = lo;
                self.palette_ram[base + s * 2 + 1] = hi;
            }
        }
    }

    /// Performs a K1GE/K2GE 2D Graphics Engine software reset (`$87E0 = 0x52`), resetting 2D
    /// control, scroll, window, and offset latches while preserving VRAM, palettes, and mode lock.
    pub fn soft_reset_2d(&mut self) {
        self.irq_ctrl = 0xC0;
        self.wba_h = 0;
        self.wba_v = 0;
        self.wsi_h = NGP_DISPLAY_WIDTH as u8;
        self.wsi_v = NGP_DISPLAY_HEIGHT as u8;
        self.frame_ref = 0xC6;
        self.status &= !0x80; // clear C.OVR, preserve live BLNK state
        self.ctrl_2d = 0;
        self.po_h = 0;
        self.po_v = 0;
        self.plane_prio = 0;
        self.s1_x = 0;
        self.s1_y = 0;
        self.s2_x = 0;
        self.s2_y = 0;
        self.mono_regs[0x18] = 0;
        self.misc_regs.fill(0);
    }

    #[inline]
    pub const fn vblank_irq_enabled(&self) -> bool {
        (self.irq_ctrl & 0x80) != 0
    }

    #[inline]
    pub const fn hblank_irq_enabled(&self) -> bool {
        (self.irq_ctrl & 0x40) != 0
    }

    /// Returns `true` when rendering in K1GE monochrome mode (either Mono hardware or K2GE bit 7 = 1).
    #[inline]
    pub const fn is_mono_mode(&self) -> bool {
        !self.effective_model.is_color() || (self.k2ge_mode & 0x80) != 0
    }

    /// Returns `true` when running on Color K2GE silicon with K1GE-compatibility mode (`$87E2` bit 7 = 1).
    #[inline]
    pub const fn is_color_k1ge_compat(&self) -> bool {
        self.effective_model.is_color() && (self.k2ge_mode & 0x80) != 0
    }

    #[inline]
    const fn render_color_mode(&self) -> RenderColorMode {
        if !self.effective_model.is_color() {
            RenderColorMode::NativeMono
        } else if (self.k2ge_mode & 0x80) != 0 {
            RenderColorMode::ColorK1geCompat
        } else {
            RenderColorMode::ColorK2ge
        }
    }

    /// Marks start of frame (`scanline = 0`, clears `BLNK` and `C.OVR`).
    #[inline]
    pub fn begin_frame(&mut self) {
        self.ras_v = 0;
        self.ras_h = 0;
        self.status = 0;
    }

    /// Updates the current scanline (`RAS.V`) and `BLNK` status bit.
    #[inline]
    pub fn set_scanline(&mut self, line: u16) {
        self.ras_v = line as u8;
        if line >= NGP_DISPLAY_HEIGHT {
            self.status |= 0x40;
        } else {
            self.status &= !0x40;
        }
    }

    /// Updates the horizontal raster counter (`RAS.H`) from clocks elapsed on the current scanline.
    #[inline]
    pub fn set_line_clocks(&mut self, clocks: u32) {
        self.ras_h = ((clocks >> 2) & 0xFF) as u8;
    }

    /// Enters VBlank at scanline `152` (`STATUS` bit 6 = `1`).
    #[inline]
    pub fn enter_vblank(&mut self) {
        self.ras_v = NGP_DISPLAY_HEIGHT as u8;
        self.status |= 0x40;
    }

    /// Reads one byte from PPU space (`$008000..=$00BFFF`, passed as offset `0x0000..=0x3FFF`).
    pub fn read8(&self, offset: u16) -> u8 {
        match offset {
            0x0000 => self.irq_ctrl,
            0x0002 => self.wba_h,
            0x0003 => self.wba_v,
            0x0004 => self.wsi_h,
            0x0005 => self.wsi_v,
            0x0006 => self.frame_ref,
            0x0008 => self.ras_h,
            0x0009 => self.ras_v,
            0x0010 => self.status,
            0x0012 => self.ctrl_2d,
            0x0020 => self.po_h,
            0x0021 => self.po_v,
            0x0030 => self.plane_prio,
            0x0032 => self.s1_x,
            0x0033 => self.s1_y,
            0x0034 => self.s2_x,
            0x0035 => self.s2_y,
            0x0001..=0x003F => self.misc_regs[offset as usize],
            0x0100..=0x0118 => self.mono_regs[(offset - 0x0100) as usize],
            0x0200..=0x03FF => {
                if self.effective_model.is_color() {
                    self.palette_ram[(offset - 0x0200) as usize]
                } else {
                    0x00
                }
            }
            0x0400 => self.led_ctrl,
            0x07E2 => self.k2ge_mode,
            0x07F0 => self.k2ge_unlock,
            0x0800..=0x08FF => self.sprite_ram[(offset - 0x0800) as usize],
            0x0C00..=0x0C3F => {
                if self.effective_model.is_color() {
                    self.sprite_color_ram[(offset - 0x0C00) as usize] & 0x0F
                } else {
                    0x00
                }
            }
            0x1000..=0x17FF => self.plane1[(offset - 0x1000) as usize],
            0x1800..=0x1FFF => self.plane2[(offset - 0x1800) as usize],
            0x2000..=0x3FFF => self.char_ram[(offset - 0x2000) as usize],
            _ => 0x00,
        }
    }

    /// Writes one byte into PPU space (`$008000..=$00BFFF`, passed as offset `0x0000..=0x3FFF`).
    pub fn write8(&mut self, offset: u16, val: u8) {
        match offset {
            0x0000 => self.irq_ctrl = val & 0xC0,
            0x0002 => self.wba_h = val,
            0x0003 => self.wba_v = val,
            0x0004 => self.wsi_h = val,
            0x0005 => self.wsi_v = val,
            0x0006 => self.frame_ref = val,
            0x0008 | 0x0009 | 0x0010 => {} // Read-only raster & status registers
            0x0012 => self.ctrl_2d = val & 0x87,
            0x0020 => self.po_h = val,
            0x0021 => self.po_v = val,
            0x0030 => self.plane_prio = val & 0x80,
            0x0032 => self.s1_x = val,
            0x0033 => self.s1_y = val,
            0x0034 => self.s2_x = val,
            0x0035 => self.s2_y = val,
            0x0001..=0x003F => self.misc_regs[offset as usize] = val,
            0x0100..=0x0118 => {
                let idx = (offset - 0x0100) as usize;
                self.mono_regs[idx] = if idx == 0x18 { val & 0xC7 } else { val & 0x07 };
            }
            0x0200..=0x03FF => {
                if self.effective_model.is_color() {
                    let idx = (offset - 0x0200) as usize;
                    // High byte of RGB444 entry only stores bits 3..0 (blue channel)
                    self.palette_ram[idx] = if (idx & 1) == 1 { val & 0x0F } else { val };
                }
            }
            0x0400 => self.led_ctrl = val,
            0x07E0 => {
                if val == 0x52 {
                    self.soft_reset_2d();
                }
            }
            0x07E2 => {
                if self.effective_model.is_color() && self.k2ge_unlock == 0xAA {
                    self.k2ge_mode = val & 0x80;
                }
            }
            0x07F0 => self.k2ge_unlock = val,
            0x0800..=0x08FF => self.sprite_ram[(offset - 0x0800) as usize] = val,
            0x0C00..=0x0C3F => {
                if self.effective_model.is_color() {
                    self.sprite_color_ram[(offset - 0x0C00) as usize] = val & 0x0F;
                }
            }
            0x1000..=0x17FF => self.plane1[(offset - 0x1000) as usize] = val,
            0x1800..=0x1FFF => self.plane2[(offset - 0x1800) as usize] = val,
            0x2000..=0x3FFF => self.char_ram[(offset - 0x2000) as usize] = val,
            _ => {}
        }
    }

    #[inline]
    fn active_lut(&self) -> &[[u8; 4]; 4096] {
        if self.lcd_color_correction {
            &self.lut_corrected
        } else {
            &self.lut_raw
        }
    }

    /// Reads a 12-bit RGB444 entry from `palette_ram` at word index `0..256`.
    #[inline]
    pub fn read_palette_rgb444(&self, entry_idx: usize) -> u16 {
        let off = (entry_idx & 0xFF) * 2;
        u16::from_le_bytes([self.palette_ram[off], self.palette_ram[off + 1]]) & 0x0FFF
    }

    #[inline]
    fn resolve_color_rgba(&self, entry_idx: usize) -> [u8; 4] {
        let rgb444 = self.read_palette_rgb444(entry_idx);
        self.active_lut()[usize::from(rgb444)]
    }

    #[inline]
    fn resolve_mono_shade_rgba(&self, shade: u8) -> [u8; 4] {
        let rgb = self.mono_palette.shades_rgb()[usize::from(shade & 0x07)];
        [rgb[0], rgb[1], rgb[2], 0xFF]
    }

    /// Samples a single 2bpp pixel (`0..=3`) from `char_ram` for `(tile, px, py)`.
    #[inline]
    fn sample_tile_pixel(&self, tile: usize, px: usize, py: usize) -> u8 {
        let row_off = ((tile & 0x1FF) << 4) | ((py & 7) << 1);
        let row_word = u16::from_le_bytes([self.char_ram[row_off], self.char_ram[row_off + 1]]);
        let shift = 14 - ((px & 7) << 1);
        ((row_word >> shift) & 0x03) as u8
    }

    /// Renders a single scroll plane (`plane1` or `plane2`) into a 160-pixel RGBA + opaque-mask
    /// scanline buffer.
    fn render_plane_line(
        &self,
        is_plane2: bool,
        line: u16,
        color_mode: RenderColorMode,
        out_rgba: &mut [[u8; 4]; 160],
        out_opaque: &mut [bool; 160],
    ) {
        let (plane, scroll_x, scroll_y) = if is_plane2 {
            (&self.plane2, self.s2_x, self.s2_y)
        } else {
            (&self.plane1, self.s1_x, self.s1_y)
        };
        let world_y = (line as u8).wrapping_add(scroll_y);
        let ty = usize::from(world_y >> 3);
        let tile_row = usize::from(world_y & 7);
        let row_base = ty * 64; // 32 tiles * 2 bytes

        let color_pal_base = if is_plane2 { 128usize } else { 64usize };
        let mono_reg_base = if is_plane2 { 16usize } else { 8usize };
        let compat_group_base = if is_plane2 { 4usize } else { 2usize };

        for x in 0..160usize {
            let world_x = (x as u8).wrapping_add(scroll_x);
            let tx = usize::from(world_x >> 3);
            let off = row_base + (tx << 1);
            let entry = u16::from_le_bytes([plane[off], plane[off + 1]]);

            let tile_idx = usize::from(entry & 0x01FF);
            let h_flip = (entry & 0x8000) != 0;
            let v_flip = (entry & 0x4000) != 0;

            let raw_px = usize::from(world_x & 7);
            let px = if h_flip { 7 - raw_px } else { raw_px };
            let py = if v_flip { 7 - tile_row } else { tile_row };

            let cidx = self.sample_tile_pixel(tile_idx, px, py);
            if cidx == 0 {
                out_opaque[x] = false;
                continue;
            }
            out_opaque[x] = true;
            out_rgba[x] = match color_mode {
                RenderColorMode::NativeMono => {
                    let mpal = usize::from((entry >> 13) & 0x01);
                    let shade = self.mono_regs[mono_reg_base + mpal * 4 + usize::from(cidx)] & 0x07;
                    self.resolve_mono_shade_rgba(shade)
                }
                RenderColorMode::ColorK1geCompat => {
                    let mpal = usize::from((entry >> 13) & 0x01);
                    let shade = usize::from(
                        self.mono_regs[mono_reg_base + mpal * 4 + usize::from(cidx)] & 0x07,
                    );
                    self.resolve_color_rgba(0xC0 + (compat_group_base + mpal) * 8 + shade)
                }
                RenderColorMode::ColorK2ge => {
                    let pal = usize::from((entry >> 9) & 0x0F);
                    self.resolve_color_rgba(color_pal_base + pal * 4 + usize::from(cidx))
                }
            };
        }
    }

    /// Evaluates all 64 hardware sprites with `H.CHAIN` / `V.CHAIN` relative coordinate chaining
    /// for scanline `line`, resolving the highest-priority (lowest index) non-transparent sprite
    /// pixel `(rgba, priority)` per X coordinate. Returns `true` if per-scanline sprite budget
    /// (`K2GE_MAX_SPRITES_PER_SCANLINE`) overflowed (`C.OVR`).
    fn render_sprites_line(
        &self,
        line: u16,
        color_mode: RenderColorMode,
        out_rgba: &mut [[u8; 4]; 160],
        out_prio: &mut [u8; 160],
    ) -> bool {
        out_prio.fill(0);
        let y_u8 = line as u8;
        let mut chain_x = 0u8;
        let mut chain_y = 0u8;
        let mut line_sprites = 0usize;
        let mut char_over = false;

        for i in 0..64usize {
            let base = i * 4;
            let tile_lo = self.sprite_ram[base];
            let flags = self.sprite_ram[base + 1];
            let raw_x = self.sprite_ram[base + 2];
            let raw_y = self.sprite_ram[base + 3];

            let h_chain = (flags & 0x04) != 0;
            let v_chain = (flags & 0x02) != 0;
            chain_x = if h_chain {
                chain_x.wrapping_add(raw_x)
            } else {
                raw_x
            };
            chain_y = if v_chain {
                chain_y.wrapping_add(raw_y)
            } else {
                raw_y
            };

            let prio = (flags >> 3) & 0x03;
            if prio == 0 {
                continue;
            }

            let sx = chain_x.wrapping_add(self.po_h);
            let sy = chain_y.wrapping_add(self.po_v);
            let rel_y = y_u8.wrapping_sub(sy);
            if rel_y >= 8 {
                continue;
            }

            line_sprites += 1;
            if line_sprites > K2GE_MAX_SPRITES_PER_SCANLINE {
                char_over = true;
                continue;
            }

            let tile_idx = usize::from(tile_lo) | (usize::from(flags & 0x01) << 8);
            let h_flip = (flags & 0x80) != 0;
            let v_flip = (flags & 0x40) != 0;
            let py = usize::from(if v_flip { 7 - rel_y } else { rel_y });
            let mpal = usize::from((flags >> 5) & 0x01);
            let cpal = usize::from(self.sprite_color_ram[i] & 0x0F);

            for dx in 0..8u8 {
                let screen_x = sx.wrapping_add(dx);
                if screen_x >= NGP_DISPLAY_WIDTH as u8 {
                    continue;
                }
                let x_idx = usize::from(screen_x);
                if out_prio[x_idx] != 0 {
                    continue; // Lower sprite index wins on overlap
                }
                let px = usize::from(if h_flip { 7 - dx } else { dx });
                let cidx = self.sample_tile_pixel(tile_idx, px, py);
                if cidx == 0 {
                    continue;
                }
                out_prio[x_idx] = prio;
                out_rgba[x_idx] = match color_mode {
                    RenderColorMode::NativeMono => {
                        let shade = self.mono_regs[mpal * 4 + usize::from(cidx)] & 0x07;
                        self.resolve_mono_shade_rgba(shade)
                    }
                    RenderColorMode::ColorK1geCompat => {
                        let shade =
                            usize::from(self.mono_regs[mpal * 4 + usize::from(cidx)] & 0x07);
                        self.resolve_color_rgba(0xC0 + mpal * 8 + shade)
                    }
                    RenderColorMode::ColorK2ge => {
                        self.resolve_color_rgba(cpal * 4 + usize::from(cidx))
                    }
                };
            }
        }
        char_over
    }

    /// Renders active visible scanline `line` (`0..152`) directly into [`Self::framebuffer`] using
    /// live scroll, sprite, palette, priority, and window register state.
    pub fn render_scanline(&mut self, line: u16) {
        if line >= NGP_DISPLAY_HEIGHT {
            return;
        }
        let color_mode = self.render_color_mode();
        let native_mono = color_mode == RenderColorMode::NativeMono;
        let invert = (self.ctrl_2d & 0x80) != 0;
        let oow_idx = usize::from(self.ctrl_2d & 0x07);
        let oow_rgba = if native_mono {
            self.resolve_mono_shade_rgba(oow_idx as u8)
        } else {
            self.resolve_color_rgba(0xF8 + oow_idx)
        };

        let bg_reg = self.mono_regs[0x18];
        let bg_rgba = if (bg_reg & 0xC0) == 0x80 {
            let bg_idx = usize::from(bg_reg & 0x07);
            if native_mono {
                self.resolve_mono_shade_rgba(bg_idx as u8)
            } else {
                self.resolve_color_rgba(0xF0 + bg_idx)
            }
        } else if native_mono {
            self.resolve_mono_shade_rgba(0)
        } else {
            self.active_lut()[0x0FFF]
        };

        // K1GE/K2GE window bounds are non-wrapping 9-bit sums (`wba + wsi` in `0..=510`), so
        // sliding a 160px window off the right/bottom edge clips smoothly at screen bounds.
        let wy0 = u16::from(self.wba_v);
        let wy1 = wy0 + u16::from(self.wsi_v);
        let wx0 = u16::from(self.wba_h);
        let wx1 = wx0 + u16::from(self.wsi_h);
        let line_in_window = line >= wy0 && line < wy1 && wx0 < wx1 && wx0 < NGP_DISPLAY_WIDTH;

        let row_offset = (line as usize) * (NGP_DISPLAY_WIDTH as usize) * 4;
        if !line_in_window {
            let px = apply_invert(oow_rgba, invert);
            let row = &mut self.framebuffer[row_offset..row_offset + 160 * 4];
            for dst in row.chunks_exact_mut(4) {
                dst.copy_from_slice(&px);
            }
            return;
        }

        let mut p1_rgba = [[0u8; 4]; 160];
        let mut p1_opaque = [false; 160];
        let mut p2_rgba = [[0u8; 4]; 160];
        let mut p2_opaque = [false; 160];
        let mut sp_rgba = [[0u8; 4]; 160];
        let mut sp_prio = [0u8; 160];

        self.render_plane_line(false, line, color_mode, &mut p1_rgba, &mut p1_opaque);
        self.render_plane_line(true, line, color_mode, &mut p2_rgba, &mut p2_opaque);
        if self.render_sprites_line(line, color_mode, &mut sp_rgba, &mut sp_prio) {
            self.status |= 0x80; // Latch STATUS bit 7 (C.OVR) until next frame begin
        }

        let plane2_front = (self.plane_prio & 0x80) != 0;
        let (front_rgba, front_op, back_rgba, back_op) = if plane2_front {
            (&p2_rgba, &p2_opaque, &p1_rgba, &p1_opaque)
        } else {
            (&p1_rgba, &p1_opaque, &p2_rgba, &p2_opaque)
        };

        let row = &mut self.framebuffer[row_offset..row_offset + 160 * 4];
        for x in 0..160usize {
            let x16 = x as u16;
            let raw_px = if x16 < wx0 || x16 >= wx1 {
                oow_rgba
            } else {
                let spr = sp_prio[x];
                if spr == 3 {
                    sp_rgba[x]
                } else if front_op[x] {
                    front_rgba[x]
                } else if spr == 2 {
                    sp_rgba[x]
                } else if back_op[x] {
                    back_rgba[x]
                } else if spr == 1 {
                    sp_rgba[x]
                } else {
                    bg_rgba
                }
            };
            let final_px = apply_invert(raw_px, invert);
            let dst = &mut row[x * 4..x * 4 + 4];
            dst.copy_from_slice(&final_px);
        }
    }

    /// Renders all 512 8×8 character tiles into a `128 × 256` RGBA8888 atlas for `DebugInspector`.
    pub fn render_tile_atlas_rgba(&self) -> Vec<u8> {
        const COLS: usize = 16;
        const ROWS: usize = 32;
        let width = COLS * 8;
        let height = ROWS * 8;
        let mut out = vec![0u8; width * height * 4];
        let shades: [[u8; 4]; 4] = [
            [0x18, 0x1C, 0x24, 0xFF],
            [0x60, 0x80, 0xA0, 0xFF],
            [0xA8, 0xC8, 0xE0, 0xFF],
            [0xF8, 0xFA, 0xFC, 0xFF],
        ];
        for tile in 0..K2GE_TILE_COUNT {
            let tx = (tile % COLS) * 8;
            let ty = (tile / COLS) * 8;
            for py in 0..8 {
                for px in 0..8 {
                    let c = usize::from(self.sample_tile_pixel(tile, px, py));
                    let off = ((ty + py) * width + (tx + px)) * 4;
                    out[off..off + 4].copy_from_slice(&shades[c]);
                }
            }
        }
        out
    }

    pub fn save_state(&self) -> NgpPpuSaveState {
        NgpPpuSaveState {
            irq_ctrl: self.irq_ctrl,
            wba_h: self.wba_h,
            wba_v: self.wba_v,
            wsi_h: self.wsi_h,
            wsi_v: self.wsi_v,
            frame_ref: self.frame_ref,
            ras_h: self.ras_h,
            ras_v: self.ras_v,
            status: self.status,
            ctrl_2d: self.ctrl_2d,
            po_h: self.po_h,
            po_v: self.po_v,
            plane_prio: self.plane_prio,
            s1_x: self.s1_x,
            s1_y: self.s1_y,
            s2_x: self.s2_x,
            s2_y: self.s2_y,
            led_ctrl: self.led_ctrl,
            k2ge_mode: self.k2ge_mode,
            k2ge_unlock: self.k2ge_unlock,
            effective_model: self.effective_model,
            mono_regs: self.mono_regs.to_vec(),
            palette_ram: self.palette_ram.to_vec(),
            sprite_ram: self.sprite_ram.to_vec(),
            sprite_color_ram: self.sprite_color_ram.to_vec(),
            plane1: self.plane1.to_vec(),
            plane2: self.plane2.to_vec(),
            char_ram: self.char_ram.to_vec(),
            misc_regs: self.misc_regs.to_vec(),
        }
    }

    pub fn load_state(&mut self, st: &NgpPpuSaveState) {
        self.irq_ctrl = st.irq_ctrl;
        self.wba_h = st.wba_h;
        self.wba_v = st.wba_v;
        self.wsi_h = st.wsi_h;
        self.wsi_v = st.wsi_v;
        self.frame_ref = st.frame_ref;
        self.ras_h = st.ras_h;
        self.ras_v = st.ras_v;
        self.status = st.status;
        self.ctrl_2d = st.ctrl_2d;
        self.po_h = st.po_h;
        self.po_v = st.po_v;
        self.plane_prio = st.plane_prio;
        self.s1_x = st.s1_x;
        self.s1_y = st.s1_y;
        self.s2_x = st.s2_x;
        self.s2_y = st.s2_y;
        self.led_ctrl = st.led_ctrl;
        self.k2ge_mode = st.k2ge_mode;
        self.k2ge_unlock = st.k2ge_unlock;
        self.effective_model = st.effective_model;

        copy_clamped(&mut self.mono_regs, &st.mono_regs);
        copy_clamped(&mut self.palette_ram, &st.palette_ram);
        copy_clamped(&mut self.sprite_ram, &st.sprite_ram);
        copy_clamped(&mut self.sprite_color_ram, &st.sprite_color_ram);
        copy_clamped(&mut self.plane1, &st.plane1);
        copy_clamped(&mut self.plane2, &st.plane2);
        copy_clamped(&mut self.char_ram, &st.char_ram);
        copy_clamped(&mut self.misc_regs, &st.misc_regs);
    }
}

#[inline]
const fn apply_invert(rgba: [u8; 4], invert: bool) -> [u8; 4] {
    if invert {
        [255 - rgba[0], 255 - rgba[1], 255 - rgba[2], 0xFF]
    } else {
        rgba
    }
}

fn copy_clamped(dst: &mut [u8], src: &[u8]) {
    dst.fill(0);
    let n = dst.len().min(src.len());
    dst[..n].copy_from_slice(&src[..n]);
}
