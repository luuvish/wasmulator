// SPDX-License-Identifier: MIT
//! Dual NDS 2D Picture Processing Units (Engine A & Engine B):
//! - Scanline renderer for BG Modes 0–6 (Text 4bpp/8bpp, Affine, Extended Affine / 256-color
//!   Bitmap / Direct-Color RGB555 Bitmap, Large Bitmap)
//! - 128 OAM sprites per engine (1D/2D tile & bitmap mapping, affine + double-size,
//!   semi-transparent, OBJ window)
//! - Window 0/1/OBJ/OUT, Color Effects (`BLDCNT`/`BLDALPHA`/`BLDY`), `MASTER_BRIGHT`
//! - `POWCNT1` display swap, LCD color/gamma correction LUT
//! - `DISPCAPCNT` Virtual RTT tracking + software capture fallback & async readback support
//!
//! Zero `dyn` and zero heap allocations in the hot scanline loop.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InterlaceField, PixelFormat, VideoSink};

use crate::profile::{NdsConfig, NDS_SCREEN_HEIGHT, NDS_SCREEN_WIDTH};
use crate::vram::{NdsVram, BANK_SIZES};

const SCREEN_W: usize = NDS_SCREEN_WIDTH as usize;
const SCREEN_H: usize = NDS_SCREEN_HEIGHT as usize;

/// Debug layer visibility bit masks matching `BG0..BG3` and `OBJ`.
pub mod layer_mask {
    pub const BG0: u8 = 1 << 0;
    pub const BG1: u8 = 1 << 1;
    pub const BG2: u8 = 1 << 2;
    pub const BG3: u8 = 1 << 3;
    pub const OBJ: u8 = 1 << 4;
    pub const ALL: u8 = BG0 | BG1 | BG2 | BG3 | OBJ;
}

/// Layer identifiers matching `BLDCNT` bits 0..5.
mod layer_id {
    pub const BG0: u8 = 0;
    pub const BG1: u8 = 1;
    pub const BG2: u8 = 2;
    pub const BG3: u8 = 3;
    pub const OBJ: u8 = 4;
    pub const BACKDROP: u8 = 5;
}

/// Active `DISPCAPCNT` capture descriptor emitted for GPU→GPU Virtual RTT tracking (`rtt_id 0..=3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispCapRequest {
    pub active: bool,
    /// Target VRAM bank (`0..=3` = Banks A..D), mapped 1:1 to `SHADER_NDS_3D` `rtt_id 0..=3`.
    pub bank: u8,
    pub write_offset_bytes: u32,
    pub read_offset_bytes: u32,
    pub width: u16,
    pub height: u16,
    pub eva: u8,
    pub evb: u8,
    /// `false` = Graphics screen (2D+3D), `true` = 3D screen only.
    pub source_a_3d_only: bool,
    /// `false` = VRAM bank read, `true` = Main Memory Display FIFO.
    pub source_b_fifo: bool,
    /// `0` = Source A, `1` = Source B, `2`/`3` = Blend A & B.
    pub capture_mode: u8,
}

/// Precomputed 5-bit to 8-bit NDS LCD gamma curve (slightly lifted shadow gamma matching
/// handheld transmissive LCD response).
const LCD_GAMMA_5TO8: [u8; 32] = [
    0, 4, 9, 15, 21, 28, 35, 43, 51, 60, 69, 78, 88, 98, 108, 118, 129, 140, 151, 162, 173, 185,
    196, 208, 219, 231, 240, 246, 250, 252, 254, 255,
];

/// Converts an NDS 6-bit RGB666 triplet (`0..=63` each) to RGBA8888, optionally applying the
/// clean-room NDS LCD gamma/color correction LUT.
#[inline]
pub const fn rgb666_to_rgba8888(r6: u8, g6: u8, b6: u8, lcd_correction: bool) -> [u8; 4] {
    if !lcd_correction {
        let r = (r6 << 2) | (r6 >> 4);
        let g = (g6 << 2) | (g6 >> 4);
        let b = (b6 << 2) | (b6 >> 4);
        [r, g, b, 0xFF]
    } else {
        let r5 = if (r6 >> 1) > 31 { 31 } else { r6 >> 1 } as usize;
        let g5 = if (g6 >> 1) > 31 { 31 } else { g6 >> 1 } as usize;
        let b5 = if (b6 >> 1) > 31 { 31 } else { b6 >> 1 } as usize;
        let lr = LCD_GAMMA_5TO8[r5] as u32;
        let lg = LCD_GAMMA_5TO8[g5] as u32;
        let lb = LCD_GAMMA_5TO8[b5] as u32;
        // Clean-room handheld LCD gamut matrix (integer fixed-point /32).
        let rr = (lr * 26 + lg * 4 + lb * 2) >> 5;
        let gg = (lr * 2 + lg * 24 + lb * 6) >> 5;
        let bb = (lr * 4 + lg * 4 + lb * 24) >> 5;
        let r = if rr > 255 { 255 } else { rr } as u8;
        let g = if gg > 255 { 255 } else { gg } as u8;
        let b = if bb > 255 { 255 } else { bb } as u8;
        [r, g, b, 0xFF]
    }
}

/// Converts a 15-bit NDS `RGB555` color (`0bbbbbgggggrrrrr`) to 6-bit `(r6, g6, b6)`.
#[inline]
pub const fn rgb555_to_rgb666(c: u16) -> (u8, u8, u8) {
    let r = ((c & 0x1F) as u8) << 1;
    let g = (((c >> 5) & 0x1F) as u8) << 1;
    let b = (((c >> 10) & 0x1F) as u8) << 1;
    (r, g, b)
}

/// Packs 6-bit `(r6, g6, b6)` into 15-bit `RGB555` with alpha bit 15 set (for `DISPCAPCNT`).
#[inline]
pub const fn rgb666_to_rgb555_opaque(r6: u8, g6: u8, b6: u8) -> u16 {
    let r = ((r6 >> 1) as u16) & 0x1F;
    let g = ((g6 >> 1) as u16) & 0x1F;
    let b = ((b6 >> 1) as u16) & 0x1F;
    0x8000 | r | (g << 5) | (b << 10)
}

/// Affine background registers (`BG2` or `BG3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BgAffineRegs {
    pub pa: i16,
    pub pb: i16,
    pub pc: i16,
    pub pd: i16,
    pub x: i32,
    pub y: i32,
    pub ref_x: i32,
    pub ref_y: i32,
}

impl Default for BgAffineRegs {
    fn default() -> Self {
        Self {
            pa: 0x0100,
            pb: 0,
            pc: 0,
            pd: 0x0100,
            x: 0,
            y: 0,
            ref_x: 0,
            ref_y: 0,
        }
    }
}

/// Single NDS 2D PPU Engine (Engine A = Main, Engine B = Sub).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ppu2dEngine {
    pub is_sub: bool,
    pub dispcnt: u32,
    pub bgcnt: [u16; 4],
    pub bghofs: [u16; 4],
    pub bgvofs: [u16; 4],
    pub affine: [BgAffineRegs; 2], // [0] = BG2, [1] = BG3
    pub win0h: u16,
    pub win1h: u16,
    pub win0v: u16,
    pub win1v: u16,
    pub winin: u16,
    pub winout: u16,
    pub mosaic: u16,
    pub bldcnt: u16,
    pub bldalpha: u16,
    pub bldy: u16,
    pub master_bright: u16,
    /// Host-only debug hidden-layer mask (`0` = all layers visible; bit `i` hides layer `i`).
    #[serde(skip)]
    debug_hidden_mask: u8,
}

impl Ppu2dEngine {
    pub fn new(is_sub: bool) -> Self {
        Self {
            is_sub,
            dispcnt: 0,
            bgcnt: [0; 4],
            bghofs: [0; 4],
            bgvofs: [0; 4],
            affine: [BgAffineRegs::default(), BgAffineRegs::default()],
            win0h: 0,
            win1h: 0,
            win0v: 0,
            win1v: 0,
            winin: 0,
            winout: 0,
            mosaic: 0,
            bldcnt: 0,
            bldalpha: 0,
            bldy: 0,
            master_bright: 0,
            debug_hidden_mask: 0,
        }
    }

    /// Returns the active debug visible-layer bitmask (`layer_mask::BG0..OBJ`).
    #[inline]
    pub const fn debug_layer_mask(&self) -> u8 {
        (!self.debug_hidden_mask) & layer_mask::ALL
    }

    /// Sets the active debug visible-layer bitmask (`layer_mask::BG0..OBJ`).
    #[inline]
    pub fn set_debug_layer_mask(&mut self, mask: u8) {
        self.debug_hidden_mask = (!mask) & layer_mask::ALL;
    }

    pub fn reset(&mut self) {
        let is_sub = self.is_sub;
        *self = Self::new(is_sub);
    }

    /// Reloads internal BG2/BG3 affine reference latches at VBlank / frame start.
    #[inline]
    pub fn reload_affine_refs(&mut self) {
        for aff in &mut self.affine {
            aff.ref_x = aff.x;
            aff.ref_y = aff.y;
        }
    }

    /// Advances BG2/BG3 affine reference latches by one scanline (`PB`, `PD`).
    #[inline]
    pub fn step_affine_refs(&mut self) {
        for aff in &mut self.affine {
            aff.ref_x = aff.ref_x.wrapping_add(aff.pb as i32);
            aff.ref_y = aff.ref_y.wrapping_add(aff.pd as i32);
        }
    }

    /// Reads a 16-bit 2D engine I/O register at offset `0x00..=0x6E`.
    pub fn read_reg16(&self, offset: u32) -> u16 {
        match offset & 0x7E {
            0x00 => (self.dispcnt & 0xFFFF) as u16,
            0x02 => (self.dispcnt >> 16) as u16,
            0x08 => self.bgcnt[0],
            0x0A => self.bgcnt[1],
            0x0C => self.bgcnt[2],
            0x0E => self.bgcnt[3],
            0x48 => self.winin,
            0x4A => self.winout,
            0x50 => self.bldcnt,
            0x52 => self.bldalpha,
            0x6C => self.master_bright,
            _ => 0,
        }
    }

    /// Writes a 16-bit 2D engine I/O register at offset `0x00..=0x6E`.
    pub fn write_reg16(&mut self, offset: u32, val: u16) {
        match offset & 0x7E {
            0x00 => self.dispcnt = (self.dispcnt & 0xFFFF_0000) | (val as u32),
            0x02 => self.dispcnt = (self.dispcnt & 0x0000_FFFF) | ((val as u32) << 16),
            0x08 => self.bgcnt[0] = val,
            0x0A => self.bgcnt[1] = val,
            0x0C => self.bgcnt[2] = val,
            0x0E => self.bgcnt[3] = val,
            0x10 => self.bghofs[0] = val & 0x01FF,
            0x12 => self.bgvofs[0] = val & 0x01FF,
            0x14 => self.bghofs[1] = val & 0x01FF,
            0x16 => self.bgvofs[1] = val & 0x01FF,
            0x18 => self.bghofs[2] = val & 0x01FF,
            0x1A => self.bgvofs[2] = val & 0x01FF,
            0x1C => self.bghofs[3] = val & 0x01FF,
            0x1E => self.bgvofs[3] = val & 0x01FF,
            0x20 => self.affine[0].pa = val as i16,
            0x22 => self.affine[0].pb = val as i16,
            0x24 => self.affine[0].pc = val as i16,
            0x26 => self.affine[0].pd = val as i16,
            0x28 => {
                self.affine[0].x = sign_extend_28((self.affine[0].x & !0xFFFF) | (val as i32));
                self.affine[0].ref_x = self.affine[0].x;
            }
            0x2A => {
                self.affine[0].x =
                    sign_extend_28((self.affine[0].x & 0xFFFF) | ((val as i32) << 16));
                self.affine[0].ref_x = self.affine[0].x;
            }
            0x2C => {
                self.affine[0].y = sign_extend_28((self.affine[0].y & !0xFFFF) | (val as i32));
                self.affine[0].ref_y = self.affine[0].y;
            }
            0x2E => {
                self.affine[0].y =
                    sign_extend_28((self.affine[0].y & 0xFFFF) | ((val as i32) << 16));
                self.affine[0].ref_y = self.affine[0].y;
            }
            0x30 => self.affine[1].pa = val as i16,
            0x32 => self.affine[1].pb = val as i16,
            0x34 => self.affine[1].pc = val as i16,
            0x36 => self.affine[1].pd = val as i16,
            0x38 => {
                self.affine[1].x = sign_extend_28((self.affine[1].x & !0xFFFF) | (val as i32));
                self.affine[1].ref_x = self.affine[1].x;
            }
            0x3A => {
                self.affine[1].x =
                    sign_extend_28((self.affine[1].x & 0xFFFF) | ((val as i32) << 16));
                self.affine[1].ref_x = self.affine[1].x;
            }
            0x3C => {
                self.affine[1].y = sign_extend_28((self.affine[1].y & !0xFFFF) | (val as i32));
                self.affine[1].ref_y = self.affine[1].y;
            }
            0x3E => {
                self.affine[1].y =
                    sign_extend_28((self.affine[1].y & 0xFFFF) | ((val as i32) << 16));
                self.affine[1].ref_y = self.affine[1].y;
            }
            0x40 => self.win0h = val,
            0x42 => self.win1h = val,
            0x44 => self.win0v = val,
            0x46 => self.win1v = val,
            0x48 => self.winin = val & 0x3F3F,
            0x4A => self.winout = val & 0x3F3F,
            0x4C => self.mosaic = val,
            0x50 => self.bldcnt = val & 0x3FFF,
            0x52 => self.bldalpha = val & 0x1F1F,
            0x54 => self.bldy = val & 0x001F,
            0x6C => self.master_bright = val & 0xC01F,
            _ => {}
        }
    }

    /// Writes a 32-bit 2D engine I/O register at offset `0x00..=0x6C`.
    pub fn write_reg32(&mut self, offset: u32, val: u32) {
        let off = offset & 0x7C;
        match off {
            0x00 => self.dispcnt = val,
            0x28 => {
                self.affine[0].x = sign_extend_28(val as i32);
                self.affine[0].ref_x = self.affine[0].x;
            }
            0x2C => {
                self.affine[0].y = sign_extend_28(val as i32);
                self.affine[0].ref_y = self.affine[0].y;
            }
            0x38 => {
                self.affine[1].x = sign_extend_28(val as i32);
                self.affine[1].ref_x = self.affine[1].x;
            }
            0x3C => {
                self.affine[1].y = sign_extend_28(val as i32);
                self.affine[1].ref_y = self.affine[1].y;
            }
            _ => {
                self.write_reg16(off, (val & 0xFFFF) as u16);
                self.write_reg16(off + 2, ((val >> 16) & 0xFFFF) as u16);
            }
        }
    }

    /// Renders a single visible scanline `y` (`0..192`) into `out_rgb666` (`[r6, g6, b6]` per pixel,
    /// `0..=63`) without heap allocations, advancing BG2/BG3 affine reference latches once.
    ///
    /// When `line_3d` is `Some` (Engine A with `DISPCNT` bit 3 = BG0 3D), each entry is
    /// `[r6, g6, b6, alpha5]` (`alpha5 == 0` = transparent, `1..=31` = opaque/translucent).
    pub fn render_scanline(
        &mut self,
        y: u16,
        vram: &NdsVram,
        line_3d: Option<&[[u8; 4]; SCREEN_W]>,
        out_rgb666: &mut [[u8; 3]; SCREEN_W],
    ) {
        if y >= NDS_SCREEN_HEIGHT {
            return;
        }
        self.render_lcd_scanline_no_step(y, vram, line_3d, out_rgb666, None);
        self.step_affine_refs();
    }

    /// Renders LCD output (Display Mode 0 Off / Mode 1 Graphics / Mode 2 Direct VRAM / Mode 3
    /// fallback + `MASTER_BRIGHT`) for scanline `y` (`0..192`) without stepping affine latches.
    ///
    /// When `out_mask_2d_over_3d` is `Some` (Web GPU 3D path on Engine A with `BG0=3D` active),
    /// writes a continuous 8-bit per-pixel 2D-over-3D occlusion weight preserved across color
    /// effects and `MASTER_BRIGHT`:
    /// - `0x00`: BG0 3D beats 2D, or semi-transparent 2D blends in front of BG0 with `EVB = 16`
    ///   (100% 3D visible).
    /// - `0x01..=0xFE`: semi-transparent 2D (alpha-blended BG or semi-transparent OBJ) in front of
    ///   BG0 with BG0 as a 2nd blend target, encoded as `(((16 - evb) * 255 + 8) / 16)`.
    /// - `0xFF`: opaque 2D beats BG0, BG0 is windowed out / debug-hidden, display is off / forced
    ///   blank / Mode 2 direct VRAM, or blended `EVB = 0` (discard 3D).
    fn render_lcd_scanline_no_step(
        &self,
        y: u16,
        vram: &NdsVram,
        line_3d: Option<&[[u8; 4]; SCREEN_W]>,
        out_rgb666: &mut [[u8; 3]; SCREEN_W],
        out_mask_2d_over_3d: Option<&mut [u8; SCREEN_W]>,
    ) {
        // Forced blank (bit 7) or Display Mode 0 (Off) -> pure white
        let disp_mode = (self.dispcnt >> 16) & 3;
        if (self.dispcnt & (1 << 7)) != 0 || disp_mode == 0 {
            out_rgb666.fill([63, 63, 63]);
            if let Some(mask) = out_mask_2d_over_3d {
                mask.fill(0xFF);
            }
            return;
        }

        // Engine A Mode 2: Direct VRAM Bank A..D Display (`256×192` RGB555)
        if !self.is_sub && disp_mode == 2 {
            let bank = ((self.dispcnt >> 18) & 3) as usize;
            let row_off = (y as usize) * SCREEN_W * 2;
            if vram.is_bank_lcdc(bank) {
                let slice = vram.bank_slice(bank);
                for (x, dst) in out_rgb666.iter_mut().enumerate() {
                    let idx = row_off + x * 2;
                    let c = u16::from_le_bytes([slice[idx], slice[idx + 1]]);
                    let (r, g, b) = rgb555_to_rgb666(c);
                    *dst = self.apply_master_bright([r, g, b]);
                }
            } else {
                out_rgb666.fill(self.apply_master_bright([0, 0, 0]));
            }
            if let Some(mask) = out_mask_2d_over_3d {
                mask.fill(0xFF);
            }
            return;
        }

        // Normal Graphics Display (Mode 1; Mode 3 FIFO falls back gracefully to Mode 1/backdrop)
        self.render_graphics_scanline_pre_bright_inner(
            y,
            vram,
            line_3d,
            out_rgb666,
            out_mask_2d_over_3d,
        );
        self.apply_master_bright_in_place(out_rgb666);
    }

    /// Renders the 2D+3D Graphics Screen for scanline `y` (`0..192`) into `out_rgb666`
    /// **before** `MASTER_BRIGHT`, without stepping BG2/BG3 affine reference latches.
    ///
    /// Ignores `DISPCNT` Display Mode (`0`/`1`/`2`/`3`) and forced blank so `DISPCAPCNT`
    /// Source A (2D+3D Graphics Screen) captures Engine A's live 2D+3D output even while
    /// `DISPCNT_A` is in Display Mode 2 (Direct VRAM) or Mode 0 (Display Off).
    pub fn render_graphics_scanline_pre_bright(
        &self,
        y: u16,
        vram: &NdsVram,
        line_3d: Option<&[[u8; 4]; SCREEN_W]>,
        out_rgb666: &mut [[u8; 3]; SCREEN_W],
    ) {
        self.render_graphics_scanline_pre_bright_inner(y, vram, line_3d, out_rgb666, None);
    }

    /// Inner graphics scanline renderer (`pre-MASTER_BRIGHT`).
    ///
    /// When `out_mask_2d_over_3d` is `Some`, populates a continuous `0..=255` 2D-over-3D occlusion
    /// weight per pixel (`0x00` = 3D fully visible, `0x01..=0xFE` = translucent 2D blended over
    /// BG0 3D weighted by `16 - evb`, `0xFF` = opaque 2D occludes BG0 3D or BG0 windowed/hidden).
    fn render_graphics_scanline_pre_bright_inner(
        &self,
        y: u16,
        vram: &NdsVram,
        line_3d: Option<&[[u8; 4]; SCREEN_W]>,
        out_rgb666: &mut [[u8; 3]; SCREEN_W],
        out_mask_2d_over_3d: Option<&mut [u8; SCREEN_W]>,
    ) {
        if y >= NDS_SCREEN_HEIGHT {
            return;
        }

        let pal_base = if self.is_sub { 0x400usize } else { 0x000usize };
        let backdrop_raw = vram.read_palette_u16(pal_base);
        let (bd_r, bd_g, bd_b) = rgb555_to_rgb666(backdrop_raw);
        let backdrop = [bd_r, bd_g, bd_b];

        // Per-pixel top/second compositing layers on stack (zero heap allocs!).
        let mut top_col = [backdrop; SCREEN_W];
        let mut top_id = [layer_id::BACKDROP; SCREEN_W];
        let mut top_prio = [4u8; SCREEN_W];
        let mut top_semi = [false; SCREEN_W];
        let mut top_alpha3d = [31u8; SCREEN_W];

        let mut bot_col = [backdrop; SCREEN_W];
        let mut bot_id = [layer_id::BACKDROP; SCREEN_W];
        let mut bot_prio = [4u8; SCREEN_W];

        // Evaluate OBJ layer first (populates OBJ pixels & OBJ window mask).
        let mut obj_col = [[0u8; 3]; SCREEN_W];
        let mut obj_prio = [4u8; SCREEN_W];
        let mut obj_semi = [false; SCREEN_W];
        let mut obj_alpha = [0u8; SCREEN_W]; // >0 means present; 1..15 for bitmap OBJ, 16 for standard
        let mut obj_win = [false; SCREEN_W];

        if (self.dispcnt & (1 << 12)) != 0 || (self.dispcnt & (1 << 15)) != 0 {
            self.render_sprites_scanline(
                y,
                vram,
                &mut obj_col,
                &mut obj_prio,
                &mut obj_semi,
                &mut obj_alpha,
                &mut obj_win,
            );
        }

        // Compute per-pixel window mask (bits 0..3 = BG0..3, bit 4 = OBJ, bit 5 = ColorFX).
        let mut win_mask = [0x3Fu8; SCREEN_W];
        let any_window = (self.dispcnt & 0xE000) != 0;
        if any_window {
            self.compute_window_mask(y, &obj_win, &mut win_mask);
        }

        // Push OBJ pixels into top/bottom layer stack.
        if (self.dispcnt & (1 << 12)) != 0 && (self.debug_hidden_mask & layer_mask::OBJ) == 0 {
            for x in 0..SCREEN_W {
                if obj_alpha[x] != 0 && (win_mask[x] & (1 << 4)) != 0 {
                    insert_pixel(
                        x,
                        obj_col[x],
                        layer_id::OBJ,
                        obj_prio[x],
                        obj_semi[x],
                        31,
                        &mut top_col,
                        &mut top_id,
                        &mut top_prio,
                        &mut top_semi,
                        &mut top_alpha3d,
                        &mut bot_col,
                        &mut bot_id,
                        &mut bot_prio,
                    );
                }
            }
        }

        // Render active BG layers according to BG Mode 0..6.
        let bg_mode = self.dispcnt & 7;
        let mut bg_line = [[0u8; 3]; SCREEN_W];
        let mut bg_opaque = [false; SCREEN_W];
        let mut bg_alpha = [31u8; SCREEN_W];

        for bg in 0..4usize {
            if (self.dispcnt & (1 << (8 + bg))) == 0 || (self.debug_hidden_mask & (1u8 << bg)) != 0
            {
                continue;
            }
            let bg_kind = match (bg_mode, bg) {
                (0, _) => BgKind::Text,
                (1, 0..=2) => BgKind::Text,
                (1, 3) => BgKind::Affine,
                (2, 0..=1) => BgKind::Text,
                (2, 2..=3) => BgKind::Affine,
                (3, 0..=2) => BgKind::Text,
                (3, 3) => BgKind::Extended,
                (4, 0..=1) => BgKind::Text,
                (4, 2) => BgKind::Affine,
                (4, 3) => BgKind::Extended,
                (5, 0..=1) => BgKind::Text,
                (5, 2..=3) => BgKind::Extended,
                (6, 0) if !self.is_sub => BgKind::Only3d,
                (6, 2) if !self.is_sub => BgKind::LargeBitmap,
                _ => BgKind::Disabled,
            };

            // Engine A BG0 switches to 3D layer when DISPCNT bit 3 is set!
            let is_bg0_3d = !self.is_sub && bg == 0 && (self.dispcnt & (1 << 3)) != 0;
            if is_bg0_3d {
                if let Some(l3d) = line_3d {
                    let prio = (self.bgcnt[0] & 3) as u8;
                    for x in 0..SCREEN_W {
                        let px = l3d[x];
                        if px[3] > 0 && (win_mask[x] & (1 << 0)) != 0 {
                            insert_pixel(
                                x,
                                [px[0], px[1], px[2]],
                                layer_id::BG0,
                                prio,
                                false,
                                px[3],
                                &mut top_col,
                                &mut top_id,
                                &mut top_prio,
                                &mut top_semi,
                                &mut top_alpha3d,
                                &mut bot_col,
                                &mut bot_id,
                                &mut bot_prio,
                            );
                        }
                    }
                }
                continue;
            }

            if matches!(bg_kind, BgKind::Disabled | BgKind::Only3d) {
                continue;
            }

            bg_opaque.fill(false);
            bg_alpha.fill(31);
            match bg_kind {
                BgKind::Text => self.render_bg_text(bg, y, vram, &mut bg_line, &mut bg_opaque),
                BgKind::Affine => self.render_bg_affine(bg, vram, &mut bg_line, &mut bg_opaque),
                BgKind::Extended => self.render_bg_extended(bg, vram, &mut bg_line, &mut bg_opaque),
                BgKind::LargeBitmap => {
                    self.render_bg_large_bitmap(vram, &mut bg_line, &mut bg_opaque)
                }
                BgKind::Disabled | BgKind::Only3d => {}
            }

            let prio = (self.bgcnt[bg] & 3) as u8;
            let lid = bg as u8;
            let bit = 1u8 << bg;
            for x in 0..SCREEN_W {
                if bg_opaque[x] && (win_mask[x] & bit) != 0 {
                    insert_pixel(
                        x,
                        bg_line[x],
                        lid,
                        prio,
                        false,
                        bg_alpha[x],
                        &mut top_col,
                        &mut top_id,
                        &mut top_prio,
                        &mut top_semi,
                        &mut top_alpha3d,
                        &mut bot_col,
                        &mut bot_id,
                        &mut bot_prio,
                    );
                }
            }
        }

        // Apply Color Special Effects (`BLDCNT`/`BLDALPHA`/`BLDY`) & `MASTER_BRIGHT`.
        let bld_mode = (self.bldcnt >> 6) & 3;
        let eva = (self.bldalpha & 0x1F).min(16);
        let evb = ((self.bldalpha >> 8) & 0x1F).min(16);
        let evy = (self.bldy & 0x1F).min(16);
        let bg0_is_3d = !self.is_sub && (self.dispcnt & (1 << 3)) != 0;

        for x in 0..SCREEN_W {
            let mut rgb = top_col[x];
            let fx_enabled = (win_mask[x] & (1 << 5)) != 0;
            let top_target = (self.bldcnt & (1u16 << top_id[x])) != 0;
            let bot_target = (self.bldcnt & (1u16 << (8 + bot_id[x]))) != 0;

            if top_id[x] == layer_id::BG0 && bg0_is_3d && top_alpha3d[x] < 31 && bot_target {
                // NDS hardware 3D translucent alpha blend with 2nd target.
                let a = (top_alpha3d[x] as u16) + 1;
                let inv = 32 - a;
                let b = bot_col[x];
                rgb = [
                    (((rgb[0] as u16 * a) + (b[0] as u16 * inv)) >> 5).min(63) as u8,
                    (((rgb[1] as u16 * a) + (b[1] as u16 * inv)) >> 5).min(63) as u8,
                    (((rgb[2] as u16 * a) + (b[2] as u16 * inv)) >> 5).min(63) as u8,
                ];
            } else if top_semi[x] && bot_target {
                // Semi-transparent OBJ always alpha-blends with 2nd target (ignores window FX bit).
                let b = bot_col[x];
                rgb = [
                    (((rgb[0] as u16 * eva) + (b[0] as u16 * evb)) >> 4).min(63) as u8,
                    (((rgb[1] as u16 * eva) + (b[1] as u16 * evb)) >> 4).min(63) as u8,
                    (((rgb[2] as u16 * eva) + (b[2] as u16 * evb)) >> 4).min(63) as u8,
                ];
            } else if fx_enabled && top_target {
                match bld_mode {
                    1 if bot_target => {
                        let b = bot_col[x];
                        rgb = [
                            (((rgb[0] as u16 * eva) + (b[0] as u16 * evb)) >> 4).min(63) as u8,
                            (((rgb[1] as u16 * eva) + (b[1] as u16 * evb)) >> 4).min(63) as u8,
                            (((rgb[2] as u16 * eva) + (b[2] as u16 * evb)) >> 4).min(63) as u8,
                        ];
                    }
                    2 => {
                        rgb = [
                            (rgb[0] as u16 + (((63 - rgb[0] as u16) * evy) >> 4)).min(63) as u8,
                            (rgb[1] as u16 + (((63 - rgb[1] as u16) * evy) >> 4)).min(63) as u8,
                            (rgb[2] as u16 + (((63 - rgb[2] as u16) * evy) >> 4)).min(63) as u8,
                        ];
                    }
                    3 => {
                        rgb = [
                            (rgb[0] as u16).saturating_sub((rgb[0] as u16 * evy) >> 4) as u8,
                            (rgb[1] as u16).saturating_sub((rgb[1] as u16 * evy) >> 4) as u8,
                            (rgb[2] as u16).saturating_sub((rgb[2] as u16 * evy) >> 4) as u8,
                        ];
                    }
                    _ => {}
                }
            }

            out_rgb666[x] = rgb;
        }

        if let Some(mask_out) = out_mask_2d_over_3d {
            let bg0_prio = (self.bgcnt[0] & 3) as u8;
            let bg0_debug_hidden = (self.debug_hidden_mask & layer_mask::BG0) != 0;
            let bg0_is_2nd_target = (self.bldcnt & (1u16 << (8 + layer_id::BG0))) != 0;
            let blend_occlusion = (((16u16.saturating_sub(evb)) * 255 + 8) / 16) as u8;
            for x in 0..SCREEN_W {
                let win_bg0_enabled = !bg0_debug_hidden && (win_mask[x] & (1 << 0)) != 0;
                if !win_bg0_enabled {
                    mask_out[x] = 0xFF;
                    continue;
                }
                let twod_beats_bg0 = top_prio[x] < bg0_prio
                    || (top_prio[x] == bg0_prio && top_id[x] == layer_id::OBJ);
                if !twod_beats_bg0 {
                    mask_out[x] = 0x00;
                    continue;
                }
                let fx_enabled = (win_mask[x] & (1 << 5)) != 0;
                let top_target = (self.bldcnt & (1u16 << top_id[x])) != 0;
                let blends_with_bg0 = bg0_is_2nd_target
                    && (top_semi[x] || (fx_enabled && bld_mode == 1 && top_target));
                mask_out[x] = if blends_with_bg0 {
                    blend_occlusion
                } else {
                    0xFF
                };
            }
        }
    }

    #[inline]
    fn apply_master_bright_line(&self, src: &[[u8; 3]; SCREEN_W], dst: &mut [[u8; 3]; SCREEN_W]) {
        let mode = (self.master_bright >> 14) & 3;
        let factor = (self.master_bright & 0x1F).min(16);
        if factor == 0 || mode == 0 || mode == 3 {
            *dst = *src;
            return;
        }
        for x in 0..SCREEN_W {
            dst[x] = self.apply_master_bright(src[x]);
        }
    }

    #[inline]
    fn apply_master_bright_in_place(&self, line: &mut [[u8; 3]; SCREEN_W]) {
        let mode = (self.master_bright >> 14) & 3;
        let factor = (self.master_bright & 0x1F).min(16);
        if factor == 0 || mode == 0 || mode == 3 {
            return;
        }
        for px in line.iter_mut() {
            *px = self.apply_master_bright(*px);
        }
    }

    #[inline]
    fn apply_master_bright(&self, rgb: [u8; 3]) -> [u8; 3] {
        let mode = (self.master_bright >> 14) & 3;
        let factor = (self.master_bright & 0x1F).min(16);
        if factor == 0 || mode == 0 || mode == 3 {
            return rgb;
        }
        if mode == 1 {
            [
                (rgb[0] as u16 + (((63 - rgb[0] as u16) * factor) >> 4)).min(63) as u8,
                (rgb[1] as u16 + (((63 - rgb[1] as u16) * factor) >> 4)).min(63) as u8,
                (rgb[2] as u16 + (((63 - rgb[2] as u16) * factor) >> 4)).min(63) as u8,
            ]
        } else {
            [
                (rgb[0] as u16).saturating_sub((rgb[0] as u16 * factor) >> 4) as u8,
                (rgb[1] as u16).saturating_sub((rgb[1] as u16 * factor) >> 4) as u8,
                (rgb[2] as u16).saturating_sub((rgb[2] as u16 * factor) >> 4) as u8,
            ]
        }
    }

    fn compute_window_mask(
        &self,
        y: u16,
        obj_win: &[bool; SCREEN_W],
        mask_out: &mut [u8; SCREEN_W],
    ) {
        let win0_en = (self.dispcnt & (1 << 13)) != 0;
        let win1_en = (self.dispcnt & (1 << 14)) != 0;
        let objw_en = (self.dispcnt & (1 << 15)) != 0;

        let w0_y = win0_en && in_window_range(y, self.win0v);
        let w1_y = win1_en && in_window_range(y, self.win1v);

        let w0_bits = (self.winin & 0x3F) as u8;
        let w1_bits = ((self.winin >> 8) & 0x3F) as u8;
        let out_bits = (self.winout & 0x3F) as u8;
        let obj_bits = ((self.winout >> 8) & 0x3F) as u8;

        for x in 0..SCREEN_W {
            let x16 = x as u16;
            mask_out[x] = if w0_y && in_window_range(x16, self.win0h) {
                w0_bits
            } else if w1_y && in_window_range(x16, self.win1h) {
                w1_bits
            } else if objw_en && obj_win[x] {
                obj_bits
            } else {
                out_bits
            };
        }
    }

    fn render_bg_text(
        &self,
        bg: usize,
        y: u16,
        vram: &NdsVram,
        out_col: &mut [[u8; 3]; SCREEN_W],
        out_opaque: &mut [bool; SCREEN_W],
    ) {
        let cnt = self.bgcnt[bg];
        let is_8bpp = (cnt & (1 << 7)) != 0;
        let ext_pal_en = (self.dispcnt & (1 << 30)) != 0;
        let char_base = (((cnt >> 2) & 0x0F) as usize) * 0x4000
            + if self.is_sub {
                0
            } else {
                (((self.dispcnt >> 24) & 7) as usize) * 0x10000
            };
        let screen_base = (((cnt >> 8) & 0x1F) as usize) * 0x800
            + if self.is_sub {
                0
            } else {
                (((self.dispcnt >> 27) & 7) as usize) * 0x10000
            };
        let pal_base = if self.is_sub { 0x400usize } else { 0x000usize };
        let ext_slot = if bg < 2 && (cnt & (1 << 13)) != 0 {
            bg + 2
        } else {
            bg
        };

        let size = (cnt >> 14) & 3;
        let map_w_mask: usize = if (size & 1) != 0 { 511 } else { 255 };
        let map_h_mask: usize = if (size & 2) != 0 { 511 } else { 255 };

        let sy = (y as usize + self.bgvofs[bg] as usize) & map_h_mask;
        let tile_y = (sy >> 3) & 31;
        let fine_y = sy & 7;
        let y_block_off = if sy >= 256 {
            if (size & 1) != 0 {
                0x1000usize
            } else {
                0x800usize
            }
        } else {
            0
        };

        let hofs = self.bghofs[bg] as usize;
        for x in 0..SCREEN_W {
            let sx = (x + hofs) & map_w_mask;
            let tile_x = (sx >> 3) & 31;
            let fine_x = sx & 7;
            let x_block_off = if sx >= 256 { 0x800usize } else { 0 };

            let entry_off = screen_base + y_block_off + x_block_off + (tile_y * 32 + tile_x) * 2;
            let entry = vram.read_bg_u16(self.is_sub, entry_off);
            let tile_num = (entry & 0x03FF) as usize;
            let hflip = (entry & (1 << 10)) != 0;
            let vflip = (entry & (1 << 11)) != 0;
            let pal_num = ((entry >> 12) & 0x0F) as usize;

            let px_x = if hflip { 7 - fine_x } else { fine_x };
            let px_y = if vflip { 7 - fine_y } else { fine_y };

            let color_rgb555 = if !is_8bpp {
                let byte = vram.read_bg_u8(
                    self.is_sub,
                    char_base + tile_num * 32 + px_y * 4 + (px_x >> 1),
                );
                let idx = if (px_x & 1) != 0 {
                    (byte >> 4) as usize
                } else {
                    (byte & 0x0F) as usize
                };
                if idx == 0 {
                    continue;
                }
                vram.read_palette_u16(pal_base + (pal_num * 16 + idx) * 2)
            } else {
                let idx = vram.read_bg_u8(self.is_sub, char_base + tile_num * 64 + px_y * 8 + px_x)
                    as usize;
                if idx == 0 {
                    continue;
                }
                if ext_pal_en {
                    vram.read_bg_ext_pal(self.is_sub, ext_slot, pal_num, idx)
                } else {
                    vram.read_palette_u16(pal_base + idx * 2)
                }
            };

            let (r, g, b) = rgb555_to_rgb666(color_rgb555);
            out_col[x] = [r, g, b];
            out_opaque[x] = true;
        }
    }

    fn render_bg_affine(
        &self,
        bg: usize,
        vram: &NdsVram,
        out_col: &mut [[u8; 3]; SCREEN_W],
        out_opaque: &mut [bool; SCREEN_W],
    ) {
        let aff = &self.affine[bg - 2];
        let cnt = self.bgcnt[bg];
        let wrap = (cnt & (1 << 13)) != 0;
        let dim: i32 = 128 << ((cnt >> 14) & 3);
        let tiles_per_row = (dim >> 3) as usize;

        let char_base = (((cnt >> 2) & 0x0F) as usize) * 0x4000
            + if self.is_sub {
                0
            } else {
                (((self.dispcnt >> 24) & 7) as usize) * 0x10000
            };
        let screen_base = (((cnt >> 8) & 0x1F) as usize) * 0x800
            + if self.is_sub {
                0
            } else {
                (((self.dispcnt >> 27) & 7) as usize) * 0x10000
            };
        let pal_base = if self.is_sub { 0x400usize } else { 0x000usize };

        let mut cx = aff.ref_x;
        let mut cy = aff.ref_y;
        let pa = aff.pa as i32;
        let pc = aff.pc as i32;

        for x in 0..SCREEN_W {
            let mut tx = cx >> 8;
            let mut ty = cy >> 8;
            cx = cx.wrapping_add(pa);
            cy = cy.wrapping_add(pc);

            if wrap {
                tx &= dim - 1;
                ty &= dim - 1;
            } else if tx < 0 || ty < 0 || tx >= dim || ty >= dim {
                continue;
            }

            let tile_idx = vram.read_bg_u8(
                self.is_sub,
                screen_base + ((ty as usize) >> 3) * tiles_per_row + ((tx as usize) >> 3),
            ) as usize;
            let color_idx = vram.read_bg_u8(
                self.is_sub,
                char_base + tile_idx * 64 + ((ty as usize) & 7) * 8 + ((tx as usize) & 7),
            ) as usize;
            if color_idx == 0 {
                continue;
            }
            let c = vram.read_palette_u16(pal_base + color_idx * 2);
            let (r, g, b) = rgb555_to_rgb666(c);
            out_col[x] = [r, g, b];
            out_opaque[x] = true;
        }
    }

    fn render_bg_extended(
        &self,
        bg: usize,
        vram: &NdsVram,
        out_col: &mut [[u8; 3]; SCREEN_W],
        out_opaque: &mut [bool; SCREEN_W],
    ) {
        let aff = &self.affine[bg - 2];
        let cnt = self.bgcnt[bg];
        let wrap = (cnt & (1 << 13)) != 0;
        let size_bits = (cnt >> 14) & 3;
        let pal_base = if self.is_sub { 0x400usize } else { 0x000usize };

        let mut cx = aff.ref_x;
        let mut cy = aff.ref_y;
        let pa = aff.pa as i32;
        let pc = aff.pc as i32;

        if (cnt & (1 << 7)) == 0 {
            // Submode A: 16-bit Text-style Affine (256-color tiles, H/V flip, 4-bit ExtPal)
            let dim: i32 = 128 << size_bits;
            let tiles_per_row = (dim >> 3) as usize;
            let ext_pal_en = (self.dispcnt & (1 << 30)) != 0;
            let char_base = (((cnt >> 2) & 0x0F) as usize) * 0x4000
                + if self.is_sub {
                    0
                } else {
                    (((self.dispcnt >> 24) & 7) as usize) * 0x10000
                };
            let screen_base = (((cnt >> 8) & 0x1F) as usize) * 0x800
                + if self.is_sub {
                    0
                } else {
                    (((self.dispcnt >> 27) & 7) as usize) * 0x10000
                };

            for x in 0..SCREEN_W {
                let mut tx = cx >> 8;
                let mut ty = cy >> 8;
                cx = cx.wrapping_add(pa);
                cy = cy.wrapping_add(pc);

                if wrap {
                    tx &= dim - 1;
                    ty &= dim - 1;
                } else if tx < 0 || ty < 0 || tx >= dim || ty >= dim {
                    continue;
                }

                let map_off =
                    screen_base + (((ty as usize) >> 3) * tiles_per_row + ((tx as usize) >> 3)) * 2;
                let entry = vram.read_bg_u16(self.is_sub, map_off);
                let tile_num = (entry & 0x03FF) as usize;
                let hflip = (entry & (1 << 10)) != 0;
                let vflip = (entry & (1 << 11)) != 0;
                let pal_num = ((entry >> 12) & 0x0F) as usize;
                let fx = if hflip {
                    7 - ((tx as usize) & 7)
                } else {
                    (tx as usize) & 7
                };
                let fy = if vflip {
                    7 - ((ty as usize) & 7)
                } else {
                    (ty as usize) & 7
                };

                let idx =
                    vram.read_bg_u8(self.is_sub, char_base + tile_num * 64 + fy * 8 + fx) as usize;
                if idx == 0 {
                    continue;
                }
                let c = if ext_pal_en {
                    vram.read_bg_ext_pal(self.is_sub, bg, pal_num, idx)
                } else {
                    vram.read_palette_u16(pal_base + idx * 2)
                };
                let (r, g, b) = rgb555_to_rgb666(c);
                out_col[x] = [r, g, b];
                out_opaque[x] = true;
            }
        } else {
            // Submode B (bit 2 = 0): 256-color Bitmap; Submode C (bit 2 = 1): Direct RGB555 Bitmap
            let direct_color = (cnt & (1 << 2)) != 0;
            let (w, h): (i32, i32) = match size_bits {
                0 => (128, 128),
                1 => (256, 256),
                2 => (512, 256),
                _ => (512, 512),
            };
            let bmp_base = (((cnt >> 8) & 0x1F) as usize) * 0x4000;

            for x in 0..SCREEN_W {
                let mut tx = cx >> 8;
                let mut ty = cy >> 8;
                cx = cx.wrapping_add(pa);
                cy = cy.wrapping_add(pc);

                if wrap {
                    tx &= w - 1;
                    ty &= h - 1;
                } else if tx < 0 || ty < 0 || tx >= w || ty >= h {
                    continue;
                }

                let pixel_idx = (ty as usize) * (w as usize) + (tx as usize);
                if direct_color {
                    let c = vram.read_bg_u16(self.is_sub, bmp_base + pixel_idx * 2);
                    if (c & 0x8000) == 0 {
                        continue;
                    }
                    let (r, g, b) = rgb555_to_rgb666(c);
                    out_col[x] = [r, g, b];
                    out_opaque[x] = true;
                } else {
                    let idx = vram.read_bg_u8(self.is_sub, bmp_base + pixel_idx) as usize;
                    if idx == 0 {
                        continue;
                    }
                    let c = vram.read_palette_u16(pal_base + idx * 2);
                    let (r, g, b) = rgb555_to_rgb666(c);
                    out_col[x] = [r, g, b];
                    out_opaque[x] = true;
                }
            }
        }
    }

    fn render_bg_large_bitmap(
        &self,
        vram: &NdsVram,
        out_col: &mut [[u8; 3]; SCREEN_W],
        out_opaque: &mut [bool; SCREEN_W],
    ) {
        let aff = &self.affine[0];
        let cnt = self.bgcnt[2];
        let wrap = (cnt & (1 << 13)) != 0;
        let (w, h): (i32, i32) = if ((cnt >> 14) & 1) == 0 {
            (512, 1024)
        } else {
            (1024, 512)
        };
        let pal_base = if self.is_sub { 0x400usize } else { 0x000usize };

        let mut cx = aff.ref_x;
        let mut cy = aff.ref_y;
        let pa = aff.pa as i32;
        let pc = aff.pc as i32;

        for x in 0..SCREEN_W {
            let mut tx = cx >> 8;
            let mut ty = cy >> 8;
            cx = cx.wrapping_add(pa);
            cy = cy.wrapping_add(pc);

            if wrap {
                tx &= w - 1;
                ty &= h - 1;
            } else if tx < 0 || ty < 0 || tx >= w || ty >= h {
                continue;
            }

            let idx =
                vram.read_bg_u8(self.is_sub, (ty as usize) * (w as usize) + (tx as usize)) as usize;
            if idx == 0 {
                continue;
            }
            let c = vram.read_palette_u16(pal_base + idx * 2);
            let (r, g, b) = rgb555_to_rgb666(c);
            out_col[x] = [r, g, b];
            out_opaque[x] = true;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_sprites_scanline(
        &self,
        y: u16,
        vram: &NdsVram,
        out_col: &mut [[u8; 3]; SCREEN_W],
        out_prio: &mut [u8; SCREEN_W],
        out_semi: &mut [bool; SCREEN_W],
        out_alpha: &mut [u8; SCREEN_W],
        out_win: &mut [bool; SCREEN_W],
    ) {
        let oam_base = if self.is_sub { 0x400usize } else { 0x000usize };
        let pal_base = if self.is_sub { 0x600usize } else { 0x200usize };
        let tile_1d = (self.dispcnt & (1 << 4)) != 0;
        let bmp_2d_256 = (self.dispcnt & (1 << 5)) != 0;
        let bmp_1d = (self.dispcnt & (1 << 6)) != 0;
        let tile_1d_shift = 5 + (((self.dispcnt >> 20) & 3) as usize); // 32, 64, 128, 256
        let bmp_1d_shift = 7 + (((self.dispcnt >> 22) & 1) as usize); // 128, 256
        let ext_pal_en = (self.dispcnt & (1 << 31)) != 0;

        let y_i32 = y as i32;

        // Iterate 128 OAM entries; lower OAM index has higher priority on equal priority level.
        for idx in 0..128usize {
            let base = oam_base + idx * 8;
            let attr0 = vram.read_oam_u16(base);
            let rot_scale = (attr0 & (1 << 8)) != 0;
            let double_or_disable = (attr0 & (1 << 9)) != 0;
            if !rot_scale && double_or_disable {
                continue; // Disabled non-affine sprite
            }

            let obj_mode = (attr0 >> 10) & 3;
            let is_8bpp = (attr0 & (1 << 13)) != 0;
            let shape = (attr0 >> 14) & 3;
            let attr1 = vram.read_oam_u16(base + 2);
            let size = (attr1 >> 14) & 3;

            let (spr_w, spr_h) = sprite_dimensions(shape, size);
            if spr_w == 0 {
                continue;
            }
            let (bound_w, bound_h) = if rot_scale && double_or_disable {
                (spr_w * 2, spr_h * 2)
            } else {
                (spr_w, spr_h)
            };

            let mut spr_y = (attr0 & 0xFF) as i32;
            if spr_y >= 192 {
                spr_y -= 256;
            }
            let local_y = y_i32 - spr_y;
            if local_y < 0 || local_y >= bound_h {
                continue;
            }

            let mut spr_x = (attr1 & 0x1FF) as i32;
            if spr_x >= 256 {
                spr_x -= 512;
            }

            let attr2 = vram.read_oam_u16(base + 4);
            let tile_num = (attr2 & 0x03FF) as usize;
            let prio = ((attr2 >> 10) & 3) as u8;
            let pal_num = ((attr2 >> 12) & 0x0F) as usize;

            // Direct-color bitmap OBJ with alpha=0 is completely transparent.
            if obj_mode == 3 && pal_num == 0 {
                continue;
            }

            let (pa, pb, pc, pd) = if rot_scale {
                let param_idx = ((attr1 >> 9) & 0x1F) as usize;
                let pbase = oam_base + param_idx * 32;
                (
                    vram.read_oam_u16(pbase + 6) as i16 as i32,
                    vram.read_oam_u16(pbase + 14) as i16 as i32,
                    vram.read_oam_u16(pbase + 22) as i16 as i32,
                    vram.read_oam_u16(pbase + 30) as i16 as i32,
                )
            } else {
                (0x100, 0, 0, 0x100)
            };

            let hflip = !rot_scale && (attr1 & (1 << 12)) != 0;
            let vflip = !rot_scale && (attr1 & (1 << 13)) != 0;

            let half_bw = bound_w / 2;
            let half_bh = bound_h / 2;
            let half_sw = spr_w / 2;
            let half_sh = spr_h / 2;

            for lx in 0..bound_w {
                let sx = spr_x + lx;
                if sx < 0 || sx >= SCREEN_W as i32 {
                    continue;
                }
                let ux = sx as usize;

                // Early priority reject for regular/semi-trans/bitmap sprites (not OBJ window).
                if obj_mode != 2 && out_alpha[ux] != 0 && prio >= out_prio[ux] {
                    continue;
                }

                let (tex_x, tex_y) = if rot_scale {
                    let dx = lx - half_bw;
                    let dy = local_y - half_bh;
                    let rx = ((pa * dx + pb * dy) >> 8) + half_sw;
                    let ry = ((pc * dx + pd * dy) >> 8) + half_sh;
                    if rx < 0 || ry < 0 || rx >= spr_w || ry >= spr_h {
                        continue;
                    }
                    (rx as usize, ry as usize)
                } else {
                    let rx = if hflip {
                        (spr_w - 1 - lx) as usize
                    } else {
                        lx as usize
                    };
                    let ry = if vflip {
                        (spr_h - 1 - local_y) as usize
                    } else {
                        local_y as usize
                    };
                    (rx, ry)
                };

                let color_rgb555 = if obj_mode == 3 {
                    // Direct-color RGB555 Bitmap OBJ
                    let off = if bmp_1d {
                        (tile_num << bmp_1d_shift) + (tex_y * (spr_w as usize) + tex_x) * 2
                    } else if bmp_2d_256 {
                        let tx_base = (tile_num & 0x1F) * 8;
                        let ty_base = (tile_num >> 5) * 8;
                        ((ty_base + tex_y) * 256 + (tx_base + tex_x)) * 2
                    } else {
                        let tx_base = (tile_num & 0x0F) * 8;
                        let ty_base = (tile_num >> 4) * 8;
                        ((ty_base + tex_y) * 128 + (tx_base + tex_x)) * 2
                    };
                    let c = vram.read_obj_u16(self.is_sub, off);
                    if (c & 0x8000) == 0 {
                        continue;
                    }
                    c
                } else if !is_8bpp {
                    // 4bpp Tile OBJ
                    let tx = tex_x >> 3;
                    let ty = tex_y >> 3;
                    let fx = tex_x & 7;
                    let fy = tex_y & 7;
                    let tile_addr = if tile_1d {
                        (tile_num << tile_1d_shift) + (ty * ((spr_w as usize) >> 3) + tx) * 32
                    } else {
                        let base_x = tile_num & 0x1F;
                        let base_y = tile_num >> 5;
                        ((base_y + ty) * 32 + base_x + tx) * 32
                    };
                    let byte = vram.read_obj_u8(self.is_sub, tile_addr + fy * 4 + (fx >> 1));
                    let cidx = if (fx & 1) != 0 {
                        (byte >> 4) as usize
                    } else {
                        (byte & 0x0F) as usize
                    };
                    if cidx == 0 {
                        continue;
                    }
                    vram.read_palette_u16(pal_base + (pal_num * 16 + cidx) * 2)
                } else {
                    // 8bpp Tile OBJ
                    let tx = tex_x >> 3;
                    let ty = tex_y >> 3;
                    let fx = tex_x & 7;
                    let fy = tex_y & 7;
                    let tile_addr = if tile_1d {
                        (tile_num << tile_1d_shift) + (ty * ((spr_w as usize) >> 3) + tx) * 64
                    } else {
                        let base_x = (tile_num & 0x1E) >> 1;
                        let base_y = tile_num >> 5;
                        ((base_y + ty) * 16 + base_x + tx) * 64
                    };
                    let cidx = vram.read_obj_u8(self.is_sub, tile_addr + fy * 8 + fx) as usize;
                    if cidx == 0 {
                        continue;
                    }
                    if ext_pal_en {
                        vram.read_obj_ext_pal(self.is_sub, pal_num, cidx)
                    } else {
                        vram.read_palette_u16(pal_base + cidx * 2)
                    }
                };

                if obj_mode == 2 {
                    out_win[ux] = true;
                } else {
                    let (r, g, b) = rgb555_to_rgb666(color_rgb555);
                    out_col[ux] = [r, g, b];
                    out_prio[ux] = prio;
                    out_semi[ux] = obj_mode == 1;
                    out_alpha[ux] = if obj_mode == 3 { pal_num as u8 } else { 16 };
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BgKind {
    Disabled,
    Text,
    Affine,
    Extended,
    LargeBitmap,
    Only3d,
}

#[inline]
const fn sign_extend_28(v: i32) -> i32 {
    (v << 4) >> 4
}

#[inline]
const fn in_window_range(coord: u16, bounds: u16) -> bool {
    let start = (bounds >> 8) & 0xFF;
    let end = bounds & 0xFF;
    if start <= end {
        coord >= start && coord < end
    } else {
        coord >= start || coord < end
    }
}

#[inline]
const fn sprite_dimensions(shape: u16, size: u16) -> (i32, i32) {
    match (shape, size) {
        (0, 0) => (8, 8),
        (0, 1) => (16, 16),
        (0, 2) => (32, 32),
        (0, 3) => (64, 64),
        (1, 0) => (16, 8),
        (1, 1) => (32, 8),
        (1, 2) => (32, 16),
        (1, 3) => (64, 32),
        (2, 0) => (8, 16),
        (2, 1) => (8, 32),
        (2, 2) => (16, 32),
        (2, 3) => (32, 64),
        _ => (0, 0),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn insert_pixel(
    x: usize,
    rgb: [u8; 3],
    id: u8,
    prio: u8,
    semi: bool,
    alpha3d: u8,
    top_col: &mut [[u8; 3]; SCREEN_W],
    top_id: &mut [u8; SCREEN_W],
    top_prio: &mut [u8; SCREEN_W],
    top_semi: &mut [bool; SCREEN_W],
    top_alpha3d: &mut [u8; SCREEN_W],
    bot_col: &mut [[u8; 3]; SCREEN_W],
    bot_id: &mut [u8; SCREEN_W],
    bot_prio: &mut [u8; SCREEN_W],
) {
    // Lower priority number wins; on ties, OBJ beats BG0..3, and lower BG index beats higher BG index.
    let beats_top = prio < top_prio[x]
        || (prio == top_prio[x] && layer_tiebreak(id) < layer_tiebreak(top_id[x]));
    if beats_top {
        bot_col[x] = top_col[x];
        bot_id[x] = top_id[x];
        bot_prio[x] = top_prio[x];
        top_col[x] = rgb;
        top_id[x] = id;
        top_prio[x] = prio;
        top_semi[x] = semi;
        top_alpha3d[x] = alpha3d;
    } else {
        let beats_bot = prio < bot_prio[x]
            || (prio == bot_prio[x] && layer_tiebreak(id) < layer_tiebreak(bot_id[x]));
        if beats_bot {
            bot_col[x] = rgb;
            bot_id[x] = id;
            bot_prio[x] = prio;
        }
    }
}

#[inline]
const fn layer_tiebreak(id: u8) -> u8 {
    match id {
        layer_id::OBJ => 0,
        layer_id::BG0 => 1,
        layer_id::BG1 => 2,
        layer_id::BG2 => 3,
        layer_id::BG3 => 4,
        _ => 5,
    }
}

/// Complete Dual-Screen NDS 2D Video Subsystem (Engine A + Engine B + `POWCNT1` + `DISPCAPCNT`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NdsPpu2d {
    pub engine_a: Ppu2dEngine,
    pub engine_b: Ppu2dEngine,
    /// `POWCNT1` (`$0400_0304`, bit 15: `1` = Engine A on Top Screen, `0` = Engine A on Bottom).
    pub powcnt1: u16,
    /// `DISPCAPCNT` (`$0400_0064`, Engine A display capture register).
    pub dispcapcnt: u32,
    /// Latched capture request for the current frame.
    pub active_capture: DispCapRequest,
    /// Last completed frame's capture request (read by `Gx3d` when emitting `CaptureVirtualRtt`).
    pub last_capture: DispCapRequest,
    /// Pre-allocated framebuffers (`256 × 192 × RGBA8888`) for Engine A & Engine B.
    #[serde(skip)]
    fb_a: Vec<u8>,
    #[serde(skip)]
    fb_b: Vec<u8>,
}

impl Default for NdsPpu2d {
    fn default() -> Self {
        Self::new()
    }
}

impl NdsPpu2d {
    pub fn new() -> Self {
        Self {
            engine_a: Ppu2dEngine::new(false),
            engine_b: Ppu2dEngine::new(true),
            powcnt1: 0x820F, // Engines A/B + 3D + LCDs on, Engine A on Top screen
            dispcapcnt: 0,
            active_capture: DispCapRequest::default(),
            last_capture: DispCapRequest::default(),
            fb_a: vec![0u8; SCREEN_W * SCREEN_H * 4],
            fb_b: vec![0u8; SCREEN_W * SCREEN_H * 4],
        }
    }

    /// Ensures internal framebuffer storage is properly sized after `serde` deserialization.
    pub fn ensure_buffers(&mut self) {
        let fb_len = SCREEN_W * SCREEN_H * 4;
        if self.fb_a.len() != fb_len {
            self.fb_a.resize(fb_len, 0);
        }
        if self.fb_b.len() != fb_len {
            self.fb_b.resize(fb_len, 0);
        }
    }

    pub fn reset(&mut self) {
        self.engine_a.reset();
        self.engine_b.reset();
        self.powcnt1 = 0x820F;
        self.dispcapcnt = 0;
        self.active_capture = DispCapRequest::default();
        self.last_capture = DispCapRequest::default();
        self.ensure_buffers();
        self.fb_a.fill(0);
        self.fb_b.fill(0);
    }

    /// Returns `true` when Engine A is routed to Top Screen (Display 0).
    #[inline]
    pub const fn engine_a_is_top(&self, cfg: &NdsConfig) -> bool {
        let hw_a_top = (self.powcnt1 & 0x8000) != 0;
        hw_a_top ^ cfg.swap_screens
    }

    /// Returns `true` when Engine A is actively displaying 3D output on BG0
    /// (normal display mode 1, not forced blank, BG0 enabled, and BG0-3D bit 3 enabled).
    #[inline]
    pub const fn engine_a_bg0_3d_active(&self) -> bool {
        let dispcnt = self.engine_a.dispcnt;
        let disp_mode = (dispcnt >> 16) & 3;
        let forced_blank = (dispcnt & (1 << 7)) != 0;
        let bg0_enabled = (dispcnt & (1 << 8)) != 0;
        let bg0_is_3d = (dispcnt & (1 << 3)) != 0;
        disp_mode == 1 && !forced_blank && bg0_enabled && bg0_is_3d
    }

    /// Decodes `DISPCAPCNT` (`$0400_0064`) into a [`DispCapRequest`].
    pub const fn decode_dispcapcnt(raw: u32) -> DispCapRequest {
        let (width, height) = match (raw >> 20) & 3 {
            0 => (128, 128),
            1 => (256, 64),
            2 => (256, 128),
            _ => (256, 192),
        };
        let eva = (raw & 0x1F) as u8;
        let evb = ((raw >> 8) & 0x1F) as u8;
        DispCapRequest {
            active: (raw & (1 << 31)) != 0,
            bank: ((raw >> 16) & 3) as u8,
            write_offset_bytes: ((raw >> 18) & 3) * 0x8000,
            read_offset_bytes: ((raw >> 26) & 3) * 0x8000,
            width,
            height,
            eva: if eva > 16 { 16 } else { eva },
            evb: if evb > 16 { 16 } else { evb },
            source_a_3d_only: (raw & (1 << 24)) != 0,
            source_b_fifo: (raw & (1 << 25)) != 0,
            capture_mode: ((raw >> 29) & 3) as u8,
        }
    }

    /// Latches affine reference points and `DISPCAPCNT` at scanline 0 (start of visible frame).
    pub fn begin_frame(&mut self) {
        self.ensure_buffers();
        self.engine_a.reload_affine_refs();
        self.engine_b.reload_affine_refs();
        self.active_capture = Self::decode_dispcapcnt(self.dispcapcnt);
    }

    /// Renders scanline `y` (`0..192`) for both Engine A and Engine B and executes software
    /// `DISPCAPCNT` capture into LCDC VRAM Bank `0..=3` when active (zero heap allocs).
    ///
    /// - `line_3d_display` feeds Engine A's LCD output (Mode 1 BG0 3D); pass `None` when the
    ///   host composites live hardware 3D via `WGP1` commands.
    /// - `line_3d_capture` feeds `DISPCAPCNT` Source A (both 2D+3D Graphics Screen and 3D-only),
    ///   evaluated **before** `MASTER_BRIGHT` even when `DISPCNT_A` is in Display Mode 0 or 2.
    pub fn render_scanline(
        &mut self,
        y: u16,
        vram: &mut NdsVram,
        cfg: &NdsConfig,
        line_3d_display: Option<&[[u8; 4]; SCREEN_W]>,
        line_3d_capture: Option<&[[u8; 4]; SCREEN_W]>,
    ) {
        if y >= NDS_SCREEN_HEIGHT {
            return;
        }
        self.ensure_buffers();

        let mut line_a = [[0u8; 3]; SCREEN_W];
        let mut line_b = [[0u8; 3]; SCREEN_W];
        let encode_3d_mask = line_3d_display.is_none() && self.engine_a_bg0_3d_active();
        let mut mask_a = [0xFFu8; SCREEN_W];
        let do_capture = self.active_capture.active
            && y < self.active_capture.height
            && vram.is_bank_lcdc(self.active_capture.bank as usize);

        if !do_capture {
            self.engine_a.render_lcd_scanline_no_step(
                y,
                vram,
                line_3d_display,
                &mut line_a,
                if encode_3d_mask {
                    Some(&mut mask_a)
                } else {
                    None
                },
            );
            self.engine_a.step_affine_refs();
            self.engine_b.render_scanline(y, vram, None, &mut line_b);
        } else {
            let disp_mode = (self.engine_a.dispcnt >> 16) & 3;
            let forced_blank = (self.engine_a.dispcnt & (1 << 7)) != 0;
            let a_lcd_is_graphics = !forced_blank && disp_mode != 0 && disp_mode != 2;
            let capture_needs_gfx_a =
                self.active_capture.capture_mode != 1 && !self.active_capture.source_a_3d_only;
            let bg0_is_3d = (self.engine_a.dispcnt & (1 << 3)) != 0;
            let same_3d = !bg0_is_3d
                || match (line_3d_display, line_3d_capture) {
                    (None, None) => true,
                    (Some(d), Some(c)) => core::ptr::eq(d, c),
                    _ => false,
                };

            // 1. Render LCD output (`line_a` & `line_b`) first so Mode 2 reads existing
            //    VRAM Bank C/D cleanly without clobbering, and capture Source A uses the
            //    same pre-step affine coordinates (stepping affine latches exactly once!).
            let mut cap_line_a = [[0u8; 3]; SCREEN_W];
            if a_lcd_is_graphics && capture_needs_gfx_a && same_3d {
                self.engine_a.render_graphics_scanline_pre_bright_inner(
                    y,
                    vram,
                    line_3d_display,
                    &mut cap_line_a,
                    if encode_3d_mask {
                        Some(&mut mask_a)
                    } else {
                        None
                    },
                );
                self.engine_a
                    .apply_master_bright_line(&cap_line_a, &mut line_a);
            } else {
                self.engine_a.render_lcd_scanline_no_step(
                    y,
                    vram,
                    line_3d_display,
                    &mut line_a,
                    if encode_3d_mask {
                        Some(&mut mask_a)
                    } else {
                        None
                    },
                );
                if capture_needs_gfx_a {
                    self.engine_a.render_graphics_scanline_pre_bright_inner(
                        y,
                        vram,
                        line_3d_capture,
                        &mut cap_line_a,
                        None,
                    );
                }
            }
            self.engine_a.step_affine_refs();
            self.engine_b.render_scanline(y, vram, None, &mut line_b);

            // 2. Execute 2D/3D software DISPCAPCNT capture into target LCDC VRAM bank (0..=3)
            //    from Engine A's pre-MASTER_BRIGHT Graphics Screen & `line_3d_capture`.
            self.capture_scanline_software(y, vram, &cap_line_a, line_3d_capture);
        }

        let row_off = (y as usize) * SCREEN_W * 4;
        let corr = cfg.lcd_color_correction;
        for x in 0..SCREEN_W {
            let mut pa = rgb666_to_rgba8888(line_a[x][0], line_a[x][1], line_a[x][2], corr);
            pa[3] = mask_a[x];
            let pb = rgb666_to_rgba8888(line_b[x][0], line_b[x][1], line_b[x][2], corr);
            let off = row_off + x * 4;
            self.fb_a[off..off + 4].copy_from_slice(&pa);
            self.fb_b[off..off + 4].copy_from_slice(&pb);
        }
    }

    fn capture_scanline_software(
        &self,
        y: u16,
        vram: &mut NdsVram,
        line_a: &[[u8; 3]; SCREEN_W],
        line_3d: Option<&[[u8; 4]; SCREEN_W]>,
    ) {
        let cap = self.active_capture;
        let dst_bank = cap.bank as usize;
        if !vram.is_bank_lcdc(dst_bank) {
            return;
        }

        // Source B reads from the VRAM bank selected by Engine A DISPCNT bits 18..19 when LCDC.
        let src_bank = ((self.engine_a.dispcnt >> 18) & 3) as usize;
        let src_valid = !cap.source_b_fifo && vram.is_bank_lcdc(src_bank);
        let width = (cap.width as usize).min(SCREEN_W);
        let bank_mask = BANK_SIZES[dst_bank] - 1;
        let mut src_row = [0u16; SCREEN_W];
        if src_valid {
            let src_slice = vram.bank_slice(src_bank);
            let base = (cap.read_offset_bytes as usize) + (y as usize) * width * 2;
            for (x, slot) in src_row.iter_mut().enumerate().take(width) {
                let off = (base + x * 2) & bank_mask;
                *slot = u16::from_le_bytes([src_slice[off], src_slice[off + 1]]);
            }
        }

        let dst_slice = vram.bank_slice_mut(dst_bank);
        let dst_base = (cap.write_offset_bytes as usize) + (y as usize) * width * 2;

        for x in 0..width {
            let px_a: u16 = if cap.source_a_3d_only {
                if let Some(l3d) = line_3d {
                    let p = l3d[x];
                    if p[3] > 0 {
                        rgb666_to_rgb555_opaque(p[0], p[1], p[2])
                    } else {
                        0
                    }
                } else {
                    0
                }
            } else {
                rgb666_to_rgb555_opaque(line_a[x][0], line_a[x][1], line_a[x][2])
            };

            let px_b = src_row[x];
            let out_px = match cap.capture_mode {
                0 => px_a,
                1 => px_b,
                _ => {
                    let aa = (px_a >> 15) & 1;
                    let ab = (px_b >> 15) & 1;
                    let eva = cap.eva as u16 * aa;
                    let evb = cap.evb as u16 * ab;
                    if eva == 0 && evb == 0 {
                        0
                    } else {
                        let ra = px_a & 0x1F;
                        let ga = (px_a >> 5) & 0x1F;
                        let ba = (px_a >> 10) & 0x1F;
                        let rb = px_b & 0x1F;
                        let gb = (px_b >> 5) & 0x1F;
                        let bb = (px_b >> 10) & 0x1F;
                        let r = (((ra * eva) + (rb * evb)) >> 4).min(31);
                        let g = (((ga * eva) + (gb * evb)) >> 4).min(31);
                        let b = (((ba * eva) + (bb * evb)) >> 4).min(31);
                        0x8000 | r | (g << 5) | (b << 10)
                    }
                }
            };

            let off = (dst_base + x * 2) & bank_mask;
            let le = out_px.to_le_bytes();
            dst_slice[off] = le[0];
            dst_slice[off + 1] = le[1];
        }
    }

    /// Finalizes the visible frame (auto-clears `DISPCAPCNT` bit 31 and latches `last_capture`).
    pub fn end_frame(&mut self) {
        self.last_capture = self.active_capture;
        if self.active_capture.active {
            self.dispcapcnt &= !(1 << 31);
            self.active_capture.active = false;
        }
    }

    /// Advances BG2/BG3 affine reference latches without rasterizing pixels (headless frameskip).
    #[inline]
    pub fn step_affine_only(&mut self) {
        self.engine_a.step_affine_refs();
        self.engine_b.step_affine_refs();
    }

    /// Renders a 128×128 RGBA8888 4bpp tile preview atlas from Engine A BG VRAM (for `DebugInspector`).
    pub fn render_tile_atlas_rgba(&self, vram: &NdsVram) -> Vec<u8> {
        let mut out = vec![0u8; 128 * 128 * 4];
        let char_base = (((self.engine_a.bgcnt[0] >> 2) & 0x0F) as usize) * 0x4000
            + (((self.engine_a.dispcnt >> 24) & 7) as usize) * 0x10000;
        for tile_idx in 0..256usize {
            let tx = (tile_idx & 15) * 8;
            let ty = (tile_idx >> 4) * 8;
            for py in 0..8usize {
                for px in 0..8usize {
                    let byte =
                        vram.read_bg_u8(false, char_base + tile_idx * 32 + py * 4 + (px >> 1));
                    let cidx = if (px & 1) != 0 {
                        (byte >> 4) as usize
                    } else {
                        (byte & 0x0F) as usize
                    };
                    let rgba = if cidx == 0 {
                        [0, 0, 0, 255]
                    } else {
                        let (r6, g6, b6) = rgb555_to_rgb666(vram.read_palette_u16(cidx * 2));
                        rgb666_to_rgba8888(r6, g6, b6, false)
                    };
                    let off = ((ty + py) * 128 + (tx + px)) * 4;
                    out[off..off + 4].copy_from_slice(&rgba);
                }
            }
        }
        out
    }

    /// Presents both displays (`0 = Top Screen`, `1 = Bottom Screen`) into a [`VideoSink`],
    /// honoring `POWCNT1` bit 15 and `NdsConfig::swap_screens`.
    pub fn present<V: VideoSink + ?Sized>(&mut self, video: &mut V, cfg: &NdsConfig) {
        self.ensure_buffers();
        let (top_src, bot_src) = if self.engine_a_is_top(cfg) {
            (self.fb_a.as_slice(), self.fb_b.as_slice())
        } else {
            (self.fb_b.as_slice(), self.fb_a.as_slice())
        };

        for (disp_id, src) in [(0u8, top_src), (1u8, bot_src)] {
            if let Some(surf) = video.surface_mut(
                disp_id,
                NDS_SCREEN_WIDTH,
                NDS_SCREEN_HEIGHT,
                PixelFormat::Rgba8888,
            ) {
                let copy_len = surf.pixels.len().min(src.len());
                surf.pixels[..copy_len].copy_from_slice(&src[..copy_len]);
            }
            video.present(
                disp_id,
                NDS_SCREEN_WIDTH,
                NDS_SCREEN_HEIGHT,
                PixelFormat::Rgba8888,
                InterlaceField::Progressive,
            );
        }
    }

    #[inline]
    pub fn engine_a_framebuffer(&self) -> &[u8] {
        &self.fb_a
    }

    #[inline]
    pub fn engine_b_framebuffer(&self) -> &[u8] {
        &self.fb_b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram::bank;
    use wasmulator_core_api::OwnedFramebuffer;

    #[test]
    fn ppu2d_modes_0_to_6_sprites_windows_blend_swap_and_dispcapcnt() {
        let mut vram = NdsVram::new();
        let mut ppu = NdsPpu2d::new();
        let cfg = NdsConfig::default();

        // Map Bank A -> Engine A BG (`0x0600_0000`), Bank B -> Engine A OBJ (`0x0640_0000`),
        // Bank C -> Engine B BG (`0x0620_0000`), Bank D -> LCDC (capture destination!)
        vram.write_vramcnt(bank::A, 0x80 | 0x01); // Engine A BG
        vram.write_vramcnt(bank::B, 0x80 | 0x02); // Engine A OBJ
        vram.write_vramcnt(bank::C, 0x80 | 0x04); // Engine B BG
        vram.write_vramcnt(bank::D, 0x80); // LCDC

        // Palette RAM:
        // Engine A BG: index 0 = black, index 1 = red (0x001F), index 2 = green (0x03E0)
        vram.write_palette_u16(0x000, 0x0000);
        vram.write_palette_u16(0x002, 0x001F);
        vram.write_palette_u16(0x004, 0x03E0);
        // Engine A OBJ: index 1 = blue (0x7C00)
        vram.write_palette_u16(0x202, 0x7C00);
        // Engine B BG: index 0 = blue-green (0x7FE0)
        vram.write_palette_u16(0x400, 0x7FE0);

        // Engine A Mode 0: BG0 4bpp tile 1 filled with color 1 (red) at screen map (0,0)
        // Char base = 0 (0x0600_0000), Screen base = block 1 (0x0600_0800)
        for row in 0..8u32 {
            vram.arm9_write32(0x0600_0000 + 32 + row * 4, 0x1111_1111);
        }
        vram.arm9_write16(0x0600_0800, 0x0001); // tile 1 at (0,0)

        // Engine A OBJ sprite 0 at (4, 0), 8x8 4bpp tile 1 filled with color 1 (blue), semi-transparent!
        for row in 0..8u32 {
            vram.arm9_write32(0x0640_0000 + 32 + row * 4, 0x1111_1111);
        }
        vram.write_oam_u16(0, 1 << 10); // y=0, semi-transparent, 4bpp, square
        vram.write_oam_u16(2, 4); // x=4, 8x8
        vram.write_oam_u16(4, 1); // tile=1, prio=0

        // Configure Engine A: Mode 0 + Display Mode 1 + BG0 + OBJ + BLDCNT (2nd target BG0, 50/50 blend)
        ppu.engine_a
            .write_reg32(0x00, (1 << 16) | (1 << 8) | (1 << 12));
        ppu.engine_a.write_reg16(0x08, 1 << 8); // BG0 screen base = 1
        ppu.engine_a.write_reg16(0x50, 1 << 8); // 2nd target = BG0
        ppu.engine_a.write_reg16(0x52, (8 << 8) | 8); // EVA=8, EVB=8

        // Configure Engine B: Display Mode 1 (backdrop color 0x7FE0)
        ppu.engine_b.write_reg32(0x00, 1 << 16);

        // Enable DISPCAPCNT: capture Engine A graphics -> Bank D (`bank = 3`), size `256×192`
        ppu.dispcapcnt = (1 << 31) | (3 << 20) | (3 << 16);

        ppu.begin_frame();
        assert!(ppu.active_capture.active);
        assert_eq!(ppu.active_capture.bank, 3);
        for y in 0..NDS_SCREEN_HEIGHT {
            ppu.render_scanline(y, &mut vram, &cfg, None, None);
        }
        ppu.end_frame();
        // Hardware auto-clears DISPCAPCNT bit 31
        assert_eq!(ppu.dispcapcnt & (1 << 31), 0);
        assert!(ppu.last_capture.active);

        // Check pixel (0, 0) on Engine A: pure red (BG0 only)
        let fb_a = ppu.engine_a_framebuffer();
        assert!(fb_a[0] > 240 && fb_a[1] == 0 && fb_a[2] == 0);
        // Check pixel (5, 0) on Engine A: blended 50% red + 50% blue (semi-transparent OBJ over BG0)
        let p5 = &fb_a[5 * 4..5 * 4 + 4];
        assert!(p5[0] > 100 && p5[0] < 150 && p5[2] > 100 && p5[2] < 150);

        // Verify DISPCAPCNT wrote captured red pixel into Bank D LCDC RAM!
        let bank_d = vram.bank_slice(bank::D);
        let cap0 = u16::from_le_bytes([bank_d[0], bank_d[1]]);
        assert_eq!(cap0, 0x801F);

        // Verify Engine A Mode 5 Direct-Color RGB555 Bitmap on BG2
        // Write green (0x83E0) at pixel (2, 1) of 256x256 bitmap at base 0x0600_4000 (screen base 1)
        vram.arm9_write16(0x0600_4000 + (256 + 2) * 2, 0x83E0);
        ppu.engine_a.write_reg32(0x00, (1 << 16) | (1 << 10) | 5); // Mode 5 + BG2
        ppu.engine_a
            .write_reg16(0x0C, (1 << 14) | (1 << 8) | (1 << 7) | (1 << 2)); // 256x256 direct RGB555
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        ppu.render_scanline(1, &mut vram, &cfg, None, None);
        let p21 = &ppu.engine_a_framebuffer()[(256 + 2) * 4..(256 + 2) * 4 + 4];
        assert!(p21[0] == 0 && p21[1] > 240 && p21[2] == 0);

        // Verify POWCNT1 & NdsConfig::swap_screens presentation into OwnedFramebuffer
        let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
        fb.begin_frame();
        ppu.present(&mut fb, &cfg);
        assert!(fb.presented_pixels(0).is_some());
        assert!(fb.presented_pixels(1).is_some());

        let swapped_cfg = cfg.with_swap_screens(true).with_lcd_color_correction(true);
        assert!(!ppu.engine_a_is_top(&swapped_cfg));
        let corr = rgb666_to_rgba8888(62, 0, 0, true);
        let raw = rgb666_to_rgba8888(62, 0, 0, false);
        assert_ne!(corr, raw);

        // Serde SaveState round-trip
        let encoded = postcard::to_allocvec(&ppu).unwrap();
        let mut decoded: NdsPpu2d = postcard::from_bytes(&encoded).unwrap();
        decoded.ensure_buffers();
        assert_eq!(decoded.powcnt1, ppu.powcnt1);
        assert_eq!(decoded.engine_a.dispcnt, ppu.engine_a.dispcnt);
    }

    #[test]
    fn dispcapcnt_mode2_mode0_mode1_pre_master_bright_and_single_affine_step() {
        let mut vram = NdsVram::new();
        let mut ppu = NdsPpu2d::new();
        let cfg = NdsConfig::default();

        // Bank D -> LCDC, pre-populated on scanline 0 with bright green (0x83E0).
        vram.write_vramcnt(bank::D, 0x80);
        for x in 0..SCREEN_W {
            let off = x * 2;
            vram.bank_slice_mut(bank::D)[off..off + 2].copy_from_slice(&0x83E0u16.to_le_bytes());
        }

        // Engine A backdrop = bright blue (0x7C00); 3D scanline has opaque red at x=10.
        vram.write_palette_u16(0x000, 0x7C00);
        let mut line3d = [[0u8; 4]; SCREEN_W];
        line3d[10] = [62, 0, 0, 31];

        // Configure BG2 affine deltas (pb=0x40, pd=0x120) and 50% darken MASTER_BRIGHT.
        ppu.engine_a.write_reg16(0x22, 0x0040); // BG2PB
        ppu.engine_a.write_reg16(0x26, 0x0120); // BG2PD
        ppu.engine_a.write_reg32(0x28, 0x0000_0000); // BG2X
        ppu.engine_a.write_reg32(0x2C, 0x0000_0000); // BG2Y
        ppu.engine_a.write_reg16(0x6C, (2 << 14) | 8); // MASTER_BRIGHT darken 50%

        // 1. Display Mode 2 (Direct VRAM Bank D) + BG0_3D + DISPCAPCNT Source A (2D+3D) -> Bank D
        //    with line_3d_display=None (Web path) and line_3d_capture=Some(&line3d).
        ppu.engine_a
            .write_reg32(0x00, (3 << 18) | (2 << 16) | (1 << 8) | (1 << 3));
        assert!(!ppu.engine_a_bg0_3d_active());
        ppu.dispcapcnt = (1 << 31) | (2 << 29) | (3 << 20) | (3 << 16) | 16; // Mode 2 blend EVA=16, EVB=0
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, Some(&line3d));

        // LCD output must have read pre-existing green Bank D (darkened 50% by MASTER_BRIGHT)
        // BEFORE capture overwrote Bank D!
        let fb_a = ppu.engine_a_framebuffer();
        assert!(fb_a[0] == 0 && fb_a[1] > 100 && fb_a[1] < 145 && fb_a[2] == 0);
        assert!(fb_a[10 * 4] == 0 && fb_a[10 * 4 + 1] > 100 && fb_a[10 * 4 + 1] < 145);

        // Bank D must now contain full-brightness PRE-MASTER_BRIGHT 2D+3D Graphics Screen:
        // x=0 -> blue backdrop (0xFC00), x=10 -> red 3D pixel (0x801F)!
        let bank_d = vram.bank_slice(bank::D);
        assert_eq!(u16::from_le_bytes([bank_d[0], bank_d[1]]), 0xFC00);
        assert_eq!(u16::from_le_bytes([bank_d[20], bank_d[21]]), 0x801F);

        // Affine reference latches must have stepped EXACTLY ONCE (not twice)!
        assert_eq!(ppu.engine_a.affine[0].ref_x, 0x0040);
        assert_eq!(ppu.engine_a.affine[0].ref_y, 0x0120);

        // 2. Display Mode 0 (Display Off) + DISPCAPCNT Source A (2D+3D) -> Bank D:
        //    LCD outputs white, Bank D captures pre-MASTER_BRIGHT 2D+3D, affine steps once.
        vram.bank_slice_mut(bank::D)[0..40].fill(0);
        ppu.engine_a.write_reg32(0x00, (1 << 8) | (1 << 3)); // disp_mode = 0
        assert!(!ppu.engine_a_bg0_3d_active());
        ppu.dispcapcnt = (1 << 31) | (3 << 20) | (3 << 16);
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, Some(&line3d));

        let fb_a = ppu.engine_a_framebuffer();
        assert_eq!(&fb_a[0..4], &[255, 255, 255, 255]);
        let bank_d = vram.bank_slice(bank::D);
        assert_eq!(u16::from_le_bytes([bank_d[0], bank_d[1]]), 0xFC00);
        assert_eq!(u16::from_le_bytes([bank_d[20], bank_d[21]]), 0x801F);
        assert_eq!(ppu.engine_a.affine[0].ref_x, 0x0040);
        assert_eq!(ppu.engine_a.affine[0].ref_y, 0x0120);

        // 3. Display Mode 1 + MASTER_BRIGHT darken 50%:
        //    (a) CLI single-pass (`Some(&line3d), Some(&line3d)`): LCD gets darkened red at x=10,
        //        Bank D captures full-brightness pre-MASTER_BRIGHT red (0x801F), affine steps once.
        ppu.engine_a
            .write_reg32(0x00, (1 << 16) | (1 << 8) | (1 << 3));
        assert!(ppu.engine_a_bg0_3d_active());
        ppu.dispcapcnt = (1 << 31) | (3 << 20) | (3 << 16);
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, Some(&line3d), Some(&line3d));
        let p10_cli = &ppu.engine_a_framebuffer()[10 * 4..10 * 4 + 4];
        assert!(p10_cli[0] > 100 && p10_cli[0] < 145 && p10_cli[2] == 0);
        let bank_d = vram.bank_slice(bank::D);
        assert_eq!(u16::from_le_bytes([bank_d[20], bank_d[21]]), 0x801F);
        assert_eq!(ppu.engine_a.affine[0].ref_x, 0x0040);
        assert_eq!(ppu.engine_a.affine[0].ref_y, 0x0120);

        //    (b) Web dual-pass (`None, Some(&line3d)`): LCD gets darkened 2D backdrop (blue) at x=10
        //        so HW 3D overlay stays clean, while Bank D captures full pre-MASTER_BRIGHT red (0x801F).
        vram.bank_slice_mut(bank::D)[0..40].fill(0);
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, Some(&line3d));
        let p10_web = &ppu.engine_a_framebuffer()[10 * 4..10 * 4 + 4];
        assert!(p10_web[0] == 0 && p10_web[2] > 100 && p10_web[2] < 145);
        let bank_d = vram.bank_slice(bank::D);
        assert_eq!(u16::from_le_bytes([bank_d[20], bank_d[21]]), 0x801F);
        assert_eq!(ppu.engine_a.affine[0].ref_x, 0x0040);
        assert_eq!(ppu.engine_a.affine[0].ref_y, 0x0120);
    }

    #[test]
    fn engine_a_web_3d_alpha_mask_priority_windows_master_bright_and_fallbacks() {
        let mut vram = NdsVram::new();
        let mut ppu = NdsPpu2d::new();
        let cfg = NdsConfig::default();

        vram.write_vramcnt(bank::A, 0x80 | 0x01); // Engine A BG
        vram.write_vramcnt(bank::B, 0x80 | 0x02); // Engine A OBJ
        vram.write_vramcnt(bank::D, 0x80); // LCDC for Mode 2 check

        // Palette: backdrop=blue, BG color 1=red, BG color 2=green, OBJ color 1=white
        vram.write_palette_u16(0x000, 0x7C00);
        vram.write_palette_u16(0x002, 0x001F);
        vram.write_palette_u16(0x004, 0x03E0);
        vram.write_palette_u16(0x202, 0x7FFF);

        // Tile 1 = solid color 1, Tile 2 = solid color 2 (4bpp)
        for row in 0..8u32 {
            vram.arm9_write32(0x0600_0000 + 32 + row * 4, 0x1111_1111);
            vram.arm9_write32(0x0600_0000 + 64 + row * 4, 0x2222_2222);
            vram.arm9_write32(0x0640_0000 + 32 + row * 4, 0x1111_1111);
        }

        // BG1 screen block 1 (`0x0800`): tile 1 at x=0..8 (col 0) -> prio 1 (beats BG0 prio 2)
        vram.arm9_write16(0x0600_0800, 1);
        // BG2 screen block 2 (`0x1000`): tile 2 at x=8..16 (col 1) -> prio 2 (ties BG0 prio 2 -> BG0 wins!)
        vram.arm9_write16(0x0600_1002, 2);
        // BG3 screen block 3 (`0x1800`): tile 2 at x=16..24 (col 2) -> prio 3 (loses to BG0 prio 2)
        vram.arm9_write16(0x0600_1804, 2);

        // OBJ 0 at x=24..32 with prio 2 (ties BG0 prio 2 -> OBJ beats BG0!)
        vram.write_oam_u16(0, 0); // y=0, 4bpp square
        vram.write_oam_u16(2, 24); // x=24, 8x8
        vram.write_oam_u16(4, (2 << 10) | 1); // prio=2, tile=1
                                              // OBJ 1 at x=32..40 with prio 3 (behind BG0 prio 2 -> BG0 wins!)
        vram.write_oam_u16(8, 0);
        vram.write_oam_u16(10, 32);
        vram.write_oam_u16(12, (3 << 10) | 1);

        // Engine A Mode 0, Display Mode 1, BG0(3D)+BG1+BG2+BG3+OBJ + WIN0, MASTER_BRIGHT darken 50%
        ppu.engine_a.write_reg32(
            0x00,
            (1 << 16)
                | (1 << 13)
                | (1 << 12)
                | (1 << 11)
                | (1 << 10)
                | (1 << 9)
                | (1 << 8)
                | (1 << 3),
        );
        ppu.engine_a.write_reg16(0x08, 2); // BG0 (3D) prio = 2
        ppu.engine_a.write_reg16(0x0A, (1 << 8) | 1); // BG1 prio = 1 (< BG0)
        ppu.engine_a.write_reg16(0x0C, (2 << 8) | 2); // BG2 prio = 2 (== BG0)
        ppu.engine_a.write_reg16(0x0E, (3 << 8) | 3); // BG3 prio = 3 (> BG0)
                                                      // WIN0 covers x=[48..56), y=[0..8): disables BG0 (bit 0 = 0), keeps backdrop/colorFX
        ppu.engine_a.write_reg16(0x40, (48 << 8) | 56);
        ppu.engine_a.write_reg16(0x44, 8);
        ppu.engine_a.write_reg16(0x48, 0x3E); // WIN0: BG0 OFF, BG1..3/OBJ/FX ON
        ppu.engine_a.write_reg16(0x4A, 0x3F); // WINOUT: ALL ON
                                              // MASTER_BRIGHT darken 50% — MUST preserve 0/255 alpha mask!
        ppu.engine_a.write_reg16(0x6C, (2 << 14) | 8);
        ppu.engine_b.write_reg32(0x00, 1 << 16);

        assert!(ppu.engine_a_bg0_3d_active());

        // 1. Web GPU 3D path (`line_3d_display = None`)
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        let fb_a = ppu.engine_a_framebuffer();
        let fb_b = ppu.engine_b_framebuffer();

        // x=2: BG1 (prio 1 < BG0 prio 2) -> alpha=255 (2D on top), RGB darkened red
        assert_eq!(fb_a[2 * 4 + 3], 255);
        assert!(fb_a[2 * 4] > 100 && fb_a[2 * 4] < 145);
        // x=10: BG2 (prio 2 == BG0 prio 2) -> BG0 beats BG2 -> alpha=0
        assert_eq!(fb_a[10 * 4 + 3], 0);
        // x=18: BG3 (prio 3 > BG0 prio 2) -> BG0 beats BG3 -> alpha=0
        assert_eq!(fb_a[18 * 4 + 3], 0);
        // x=26: OBJ0 (prio 2 == BG0 prio 2) -> OBJ beats BG0 -> alpha=255
        assert_eq!(fb_a[26 * 4 + 3], 255);
        // x=34: OBJ1 (prio 3 > BG0 prio 2) -> BG0 beats OBJ -> alpha=0
        assert_eq!(fb_a[34 * 4 + 3], 0);
        // x=42: Backdrop (outside WIN0) -> BG0 beats backdrop -> alpha=0
        assert_eq!(fb_a[42 * 4 + 3], 0);
        // x=50: Backdrop inside WIN0 where BG0 is windowed out -> alpha=255!
        assert_eq!(fb_a[50 * 4 + 3], 255);
        // Engine B always keeps alpha=255 on every pixel
        assert!(fb_b[..SCREEN_W * 4].chunks_exact(4).all(|p| p[3] == 255));

        // 2. CLI / software 3D path (`line_3d_display = Some`): alpha=255 everywhere!
        let line3d = [[0u8; 4]; SCREEN_W];
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, Some(&line3d), Some(&line3d));
        let fb_cli = ppu.engine_a_framebuffer();
        assert!(fb_cli[..SCREEN_W * 4].chunks_exact(4).all(|p| p[3] == 255));

        // 3. Display Mode 2 (Direct VRAM, `!engine_a_bg0_3d_active()`): alpha=255 everywhere!
        ppu.engine_a
            .write_reg32(0x00, (3 << 18) | (2 << 16) | (1 << 8) | (1 << 3));
        assert!(!ppu.engine_a_bg0_3d_active());
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        let fb_m2 = ppu.engine_a_framebuffer();
        assert!(fb_m2[..SCREEN_W * 4].chunks_exact(4).all(|p| p[3] == 255));
    }

    #[test]
    fn engine_a_web_3d_continuous_blend_occlusion_mask() {
        let mut vram = NdsVram::new();
        let mut ppu = NdsPpu2d::new();
        let cfg = NdsConfig::default();

        vram.write_vramcnt(bank::A, 0x80 | 0x01); // Engine A BG
        vram.write_vramcnt(bank::B, 0x80 | 0x02); // Engine A OBJ

        // Palette: backdrop=black, BG color 1=white (overlay), BG color 2=blue, OBJ color 1=red
        vram.write_palette_u16(0x000, 0x0000);
        vram.write_palette_u16(0x002, 0x7FFF);
        vram.write_palette_u16(0x004, 0x7C00);
        vram.write_palette_u16(0x202, 0x001F);

        // Tile 1 = solid color 1, Tile 2 = solid color 2 (4bpp)
        for row in 0..8u32 {
            vram.arm9_write32(0x0600_0000 + 32 + row * 4, 0x1111_1111);
            vram.arm9_write32(0x0600_0000 + 64 + row * 4, 0x2222_2222);
            vram.arm9_write32(0x0640_0000 + 32 + row * 4, 0x1111_1111);
        }

        // BG2 (screen block 2 = `0x1000`, prio 1 < BG0 prio 2): tiles at cols 0..4 (x=0..32)
        for col in 0..4u32 {
            vram.arm9_write16(0x0600_1000 + col * 2, 1);
        }
        // BG3 (screen block 3 = `0x1800`, prio 3 > BG0 prio 2): tile at col 0..8 (x=0..64)
        for col in 0..8u32 {
            vram.arm9_write16(0x0600_1800 + col * 2, 2);
        }

        // Semi-transparent OBJ 0 at x=32..40 (prio 2 == BG0 prio 2 -> OBJ beats BG0 on tie)
        vram.write_oam_u16(0, 1 << 10); // y=0, obj_mode=1 (semi-transparent), 4bpp square
        vram.write_oam_u16(2, 32); // x=32, 8x8
        vram.write_oam_u16(4, (2 << 10) | 1); // prio=2, tile=1

        // Semi-transparent OBJ 1 at x=40..48 (prio 1 < BG0 prio 2), inside WIN0 (BG0 off)
        vram.write_oam_u16(8, 1 << 10);
        vram.write_oam_u16(10, 40);
        vram.write_oam_u16(12, (1 << 10) | 1);

        // Engine A Mode 0, Display Mode 1, BG0(3D)+BG2+BG3+OBJ + WIN0 + WIN1
        let dispcnt_base = (1 << 16)
            | (1 << 14) // WIN1
            | (1 << 13) // WIN0
            | (1 << 12) // OBJ
            | (1 << 11) // BG3
            | (1 << 10) // BG2
            | (1 << 8) // BG0
            | (1 << 3); // BG0 = 3D
        ppu.engine_a.write_reg32(0x00, dispcnt_base);
        ppu.engine_a.write_reg16(0x08, 2); // BG0 (3D) prio = 2
        ppu.engine_a.write_reg16(0x0C, (2 << 8) | 1); // BG2 prio = 1 (< BG0)
        ppu.engine_a.write_reg16(0x0E, (3 << 8) | 3); // BG3 prio = 3 (> BG0)
        ppu.engine_b.write_reg32(0x00, 1 << 16);

        // WIN0: x=[16..24) and x=[40..48) tested via bounds; set WIN0 = [16..24) (BG0 OFF, FX ON),
        // WIN1 = [24..40) (BG0 ON, BG2/BG3/OBJ ON, ColorFX OFF -> fx_enabled == false!).
        ppu.engine_a.write_reg16(0x40, (16 << 8) | 24);
        ppu.engine_a.write_reg16(0x44, 8);
        ppu.engine_a.write_reg16(0x42, (24 << 8) | 40);
        ppu.engine_a.write_reg16(0x46, 8);
        // WININ: WIN0 = 0x3E (BG0 OFF, BG1..3/OBJ/FX ON), WIN1 = 0x1F (BG0..3/OBJ ON, FX OFF)
        ppu.engine_a.write_reg16(0x48, (0x1F << 8) | 0x3E);
        // WINOUT: ALL ON (0x3F)
        ppu.engine_a.write_reg16(0x4A, 0x3F);

        // 1. Opaque 2D over BG0 (DQ4 Save Menu cases):
        //    (a) BLD_MODE = 0 (even with 1st=BG2, 2nd=BG0, EVA=4, EVB=16) -> 0xFF
        ppu.engine_a.write_reg16(0x50, (1 << 8) | (1 << 2)); // mode=0, 1st=BG2, 2nd=BG0
        ppu.engine_a.write_reg16(0x52, 0x1F04); // EVA=4, EVB=min(16, 31)=16
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        assert_eq!(ppu.engine_a_framebuffer()[2 * 4 + 3], 0xFF);
        //    (b) BLD_MODE = 1, 1st=BG2, 2nd=BG3 (BG0 NOT 2nd target) -> 0xFF
        ppu.engine_a
            .write_reg16(0x50, (1 << 11) | (1 << 6) | (1 << 2));
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        assert_eq!(ppu.engine_a_framebuffer()[2 * 4 + 3], 0xFF);
        //    Also semi-transparent OBJ at x=34 without BG0 in 2nd target -> 0xFF
        assert_eq!(ppu.engine_a_framebuffer()[34 * 4 + 3], 0xFF);
        //    (c) BLD_MODE = 2 (brightness increase), 1st=BG2, 2nd=BG0 -> 0xFF
        ppu.engine_a
            .write_reg16(0x50, (1 << 8) | (2 << 6) | (1 << 2));
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        assert_eq!(ppu.engine_a_framebuffer()[2 * 4 + 3], 0xFF);

        // 2. GS1/GS3 case: BLDCNT = 0x0946 (BLD_MODE=1, 1st=BG1|BG2, 2nd=BG0|BG3),
        //    BLDALPHA = 0x1F04 (EVA=4, EVB=min(16, 31)=16) -> 0x00 on BG2-over-BG0!
        ppu.engine_a.write_reg16(0x50, 0x0946);
        ppu.engine_a.write_reg16(0x52, 0x1F04);
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        let fb = ppu.engine_a_framebuffer();
        // x=2 (outside WIN0/WIN1): BG2 blends with BG0 at EVB=16 -> 0x00 (100% 3D visible!)
        assert_eq!(fb[2 * 4 + 3], 0x00);
        // x=50 (BG3 prio 3 behind BG0 prio 2): BG0 wins -> 0x00
        assert_eq!(fb[50 * 4 + 3], 0x00);
        // x=26 (inside WIN1 where ColorFX bit 5 is OFF): normal BG2 does NOT blend -> 0xFF!
        assert_eq!(fb[26 * 4 + 3], 0xFF);

        // 3. Intermediate & full-opaque EVB values on semi-transparent BG2 over BG0:
        //    EVA=8, EVB=8 -> 128; EVA=16, EVB=0 -> 255
        ppu.engine_a.write_reg16(0x52, (8 << 8) | 8);
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        assert_eq!(ppu.engine_a_framebuffer()[2 * 4 + 3], 128);

        ppu.engine_a.write_reg16(0x52, 16); // EVA=16, EVB=0
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        assert_eq!(ppu.engine_a_framebuffer()[2 * 4 + 3], 255);

        // 4. Semi-transparent OBJ (`top_semi == true`) over BG0 with 2nd=BG0 respects EVB
        //    EVEN when BLD_MODE=0, OBJ is not in 1st target, and `fx_enabled == false` (WIN1)!
        ppu.engine_a.write_reg16(0x50, 1 << 8); // mode=0, 1st=none, 2nd=BG0 only
        ppu.engine_a.write_reg16(0x52, (16 << 8) | 4); // EVA=4, EVB=16
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        assert_eq!(ppu.engine_a_framebuffer()[34 * 4 + 3], 0x00);

        ppu.engine_a.write_reg16(0x52, (8 << 8) | 8); // EVA=8, EVB=8
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        assert_eq!(ppu.engine_a_framebuffer()[34 * 4 + 3], 128);

        ppu.engine_a.write_reg16(0x52, 16); // EVA=16, EVB=0
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        assert_eq!(ppu.engine_a_framebuffer()[34 * 4 + 3], 255);

        // 5. Window masking out BG0 (`!win_bg0_enabled`) STILL outputs 0xFF even when
        //    `blends_with_bg0` would otherwise hold (both BG2 and semi-transparent OBJ)!
        ppu.engine_a.write_reg16(0x50, 0x0946);
        ppu.engine_a.write_reg16(0x52, 0x1F04); // EVA=4, EVB=16
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        // x=18: BG2 inside WIN0 (BG0 disabled, FX enabled) -> MUST be 0xFF!
        assert_eq!(ppu.engine_a_framebuffer()[18 * 4 + 3], 0xFF);
        // Move WIN0 to [40..48) covering semi-transparent OBJ 1 -> MUST also be 0xFF!
        ppu.engine_a.write_reg16(0x40, (40 << 8) | 48);
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        assert_eq!(ppu.engine_a_framebuffer()[42 * 4 + 3], 0xFF);
        // Debug-hiding BG0 also forces 0xFF even where BG2 blends at EVB=16!
        ppu.engine_a
            .set_debug_layer_mask(layer_mask::ALL & !layer_mask::BG0);
        ppu.begin_frame();
        ppu.render_scanline(0, &mut vram, &cfg, None, None);
        assert_eq!(ppu.engine_a_framebuffer()[2 * 4 + 3], 0xFF);
    }
}
