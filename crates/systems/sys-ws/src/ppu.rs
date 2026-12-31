// SPDX-License-Identifier: MIT
//! Clean-room Bandai WonderSwan / WonderSwan Color / SwanCrystal Scanline PPU (`224×144` @
//! `75.4717 Hz` = `159` scanlines × `256` cycles) with dynamic Horizontal ↔ Vertical `90°` CCW
//! TATE rotation (`144×224`).
//!
//! Features:
//! - **Screen 1 & Screen 2**: `32×32` tilemaps (`256×256` virtual space), independent X/Y scroll
//!   (`$10..$13`), per-tile H/V flip, palette index, and Color 1024-tile bank select.
//! - **128 Hardware Sprites**: `8×8` tiles, up to `32` sprites/scanline, priority behind/above
//!   Screen 2, H/V flip, and inside/outside Sprite Window clipping.
//! - **Windowing**: Independent rectangular inside/outside clipping windows for Screen 2
//!   (`$08..$0B`) and Sprites (`$0C..$0F`).
//! - **Mono 2bpp Planar**: `16×4`-color palettes (`$20..$3F`) → 8-entry 4-bit shade LUT
//!   (`$1C..$1F`) → selectable `classic`/`grayscale`/`amber` LCD palettes + optional 1-frame
//!   LCD persistence ghosting filter.
//! - **Color / SwanCrystal**: 2bpp planar, 4bpp planar, and 4bpp packed-pixel (`$60`) modes,
//!   `16×16` RGB444 palettes at IRAM `$FE00..$FFFF`, and precomputed reflective TFT LCD
//!   color-correction LUT (`WsColorLut`).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InterlaceField, PixelFormat, VideoSink};

use crate::profile::{
    WsColorLut, WsConfig, WsEffectiveModel, WsMonoPalette, WS_ACTIVE_LINES, WS_DISPLAY_HEIGHT,
    WS_DISPLAY_WIDTH, WS_TATE_DISPLAY_HEIGHT, WS_TATE_DISPLAY_WIDTH,
};

/// Native RGBA8888 framebuffer size in bytes (`224 × 144 × 4 = 129,024` bytes).
pub const WS_FB_BYTES: usize = (WS_DISPLAY_WIDTH as usize) * (WS_DISPLAY_HEIGHT as usize) * 4;

/// Maximum hardware sprites evaluated per scanline.
pub const WS_MAX_SPRITES_PER_LINE: usize = 32;
/// Total hardware sprite entries in the sprite attribute table.
pub const WS_TOTAL_SPRITES: usize = 128;

/// Serializable guest-only snapshot of [`WsPpu`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsPpuSaveState {
    pub disp_ctrl: u8,
    pub back_color: u8,
    pub line_cur: u8,
    pub line_cmp: u8,
    pub spr_base: u8,
    pub spr_first: u8,
    pub spr_count: u8,
    pub map_base: u8,
    pub scr2_win_x1: u8,
    pub scr2_win_y1: u8,
    pub scr2_win_x2: u8,
    pub scr2_win_y2: u8,
    pub spr_win_x1: u8,
    pub spr_win_y1: u8,
    pub spr_win_x2: u8,
    pub spr_win_y2: u8,
    pub scr1_x: u8,
    pub scr1_y: u8,
    pub scr2_x: u8,
    pub scr2_y: u8,
    pub lcd_ctrl: u8,
    pub lcd_icons: u8,
    pub lcd_vtotal: u8,
    pub lcd_vsync: u8,
    pub shade_lut: [u8; 4],
    pub mono_palettes: [u8; 32],
    pub oam_latch_count: u8,
    pub oam_latch: Vec<u8>,
    pub prev_frame_valid: bool,
    pub prev_frame: Vec<u8>,
}

/// Active hardware tile storage encoding selected by `$60` (`SYS_CTRL2`).
#[derive(Copy, Clone, PartialEq, Eq)]
enum TileFormat {
    Planar2bpp,
    Planar4bpp,
    Packed4bpp,
}

/// Decoded sprite entry matched for the current scanline.
#[derive(Copy, Clone, Default)]
struct ActiveSprite {
    tile: u16,
    palette: u8,
    /// Sprite attribute bit 12 (`0x1000`): `true` = display INSIDE Sprite Window, `false` = OUTSIDE.
    draw_inside: bool,
    above_scr2: bool,
    h_flip: bool,
    row: u8,
    x: u8,
}

/// Clean-room Bandai WonderSwan / Color / SwanCrystal Scanline PPU.
pub struct WsPpu {
    // Display control & timing registers (`$00..$17`)
    pub disp_ctrl: u8,
    pub back_color: u8,
    pub line_cur: u8,
    pub line_cmp: u8,
    pub spr_base: u8,
    pub spr_first: u8,
    pub spr_count: u8,
    pub map_base: u8,
    pub scr2_win_x1: u8,
    pub scr2_win_y1: u8,
    pub scr2_win_x2: u8,
    pub scr2_win_y2: u8,
    pub spr_win_x1: u8,
    pub spr_win_y1: u8,
    pub spr_win_x2: u8,
    pub spr_win_y2: u8,
    pub scr1_x: u8,
    pub scr1_y: u8,
    pub scr2_x: u8,
    pub scr2_y: u8,
    pub lcd_ctrl: u8,
    pub lcd_icons: u8,
    pub lcd_vtotal: u8,
    pub lcd_vsync: u8,

    // Monochrome shade LUT (`$1C..$1F`) & 16×4-color palettes (`$20..$3F`)
    pub shade_lut: [u8; 4],
    pub mono_palettes: [u8; 32],

    // Internal hardware Sprite Attribute Table (OAM) latched at scanline 142
    pub oam_latch: [[u8; 4]; WS_TOTAL_SPRITES],
    pub oam_latch_count: u8,

    // Host rendering buffers (224×144 RGBA8888 native orientation + 1-frame persistence buffer)
    pub framebuffer: Box<[u8; WS_FB_BYTES]>,
    prev_frame: Box<[u8; WS_FB_BYTES]>,
    prev_frame_valid: bool,
    color_lut: WsColorLut,

    // Cached 16-shade Mono RGBA LUT for zero-overhead scanline rendering
    cached_mono_palette: WsMonoPalette,
    mono_shade16_rgba: [[u8; 4]; 16],
}

impl Default for WsPpu {
    fn default() -> Self {
        Self::new()
    }
}

impl WsPpu {
    pub fn new() -> Self {
        let mut ppu = Self {
            disp_ctrl: 0,
            back_color: 0,
            line_cur: 0,
            line_cmp: 0,
            spr_base: 0,
            spr_first: 0,
            spr_count: 0,
            map_base: 0,
            scr2_win_x1: 0,
            scr2_win_y1: 0,
            scr2_win_x2: 0,
            scr2_win_y2: 0,
            spr_win_x1: 0,
            spr_win_y1: 0,
            spr_win_x2: 0,
            spr_win_y2: 0,
            scr1_x: 0,
            scr1_y: 0,
            scr2_x: 0,
            scr2_y: 0,
            lcd_ctrl: 0x01,
            lcd_icons: 0,
            lcd_vtotal: 158,
            lcd_vsync: 155,
            shade_lut: [0x20, 0x64, 0xA8, 0xFE],
            mono_palettes: [0u8; 32],
            oam_latch: [[0u8; 4]; WS_TOTAL_SPRITES],
            oam_latch_count: 0,
            framebuffer: vec![0u8; WS_FB_BYTES]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            prev_frame: vec![0u8; WS_FB_BYTES]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            prev_frame_valid: false,
            color_lut: WsColorLut::new(),
            cached_mono_palette: WsMonoPalette::Classic,
            mono_shade16_rgba: [[0; 4]; 16],
        };
        ppu.rebuild_mono_lut(WsMonoPalette::Classic);
        ppu.reset(true);
        ppu
    }

    fn rebuild_mono_lut(&mut self, palette: WsMonoPalette) {
        self.cached_mono_palette = palette;
        for shade in 0..16u8 {
            self.mono_shade16_rgba[usize::from(shade)] = palette.shade16_rgba(shade);
        }
    }

    /// Resets PPU registers to clean-room direct-boot or cold-reset defaults.
    pub fn reset(&mut self, direct_boot: bool) {
        self.disp_ctrl = 0x00;
        self.back_color = 0x00;
        self.line_cur = 0;
        self.line_cmp = 0;
        self.spr_base = 0;
        self.spr_first = 0;
        self.spr_count = 0;
        self.map_base = 0;
        self.scr2_win_x1 = 0;
        self.scr2_win_y1 = 0;
        self.scr2_win_x2 = 0;
        self.scr2_win_y2 = 0;
        self.spr_win_x1 = 0;
        self.spr_win_y1 = 0;
        self.spr_win_x2 = 0;
        self.spr_win_y2 = 0;
        self.scr1_x = 0;
        self.scr1_y = 0;
        self.scr2_x = 0;
        self.scr2_y = 0;
        self.lcd_ctrl = if direct_boot { 0x01 } else { 0x00 };
        self.lcd_icons = 0;
        self.lcd_vtotal = 158;
        self.lcd_vsync = 155;
        // Standard post-boot 8-shade LUT (shades 0, 2, 4, 6, 8, 10, 14, 15).
        self.shade_lut = [0x20, 0x64, 0xA8, 0xFE];
        // Clean-room default 4-color mono palettes (0 -> shade 0, 1 -> 2, 2 -> 5, 3 -> 7).
        for p in 0..16 {
            self.mono_palettes[p * 2] = 0x20;
            self.mono_palettes[p * 2 + 1] = 0x75;
        }
        self.oam_latch.fill([0u8; 4]);
        self.oam_latch_count = 0;
        self.framebuffer.fill(0);
        self.prev_frame.fill(0);
        self.prev_frame_valid = false;
    }

    /// Latches up to `128` active sprite attribute entries (`4` bytes each) from IRAM into
    /// internal PPU OAM storage (triggered on real hardware at scanline `142`).
    pub fn latch_oam(&mut self, iram: &[u8; 65536], sys_ctrl2: u8, model: WsEffectiveModel) {
        let color_mode = model.is_color() && (sys_ctrl2 & 0x80) != 0;
        let iram_mask = if color_mode { 0xFFFF } else { 0x3FFF };
        let spr_table_mask = if color_mode { 0x3F } else { 0x1F };
        let spr_table_base = usize::from(self.spr_base & spr_table_mask) << 9;
        let count = usize::from(self.spr_count).min(WS_TOTAL_SPRITES);
        let first = usize::from(self.spr_first & 0x7F);
        self.oam_latch_count = count as u8;
        for i in 0..count {
            let idx = (first + i) & 0x7F;
            let addr = (spr_table_base + idx * 4) & iram_mask;
            self.oam_latch[i] = [
                iram[addr],
                iram[(addr + 1) & iram_mask],
                iram[(addr + 2) & iram_mask],
                iram[(addr + 3) & iram_mask],
            ];
        }
    }

    // ---- I/O Register Reads / Writes (`$00..$3F`) ----

    pub fn io_read8(&self, port: u8, is_color: bool) -> u8 {
        match port {
            0x00 => self.disp_ctrl,
            0x01 => self.back_color,
            0x02 => self.line_cur,
            0x03 => self.line_cmp,
            0x04 => self.spr_base & if is_color { 0x3F } else { 0x1F },
            0x05 => self.spr_first,
            0x06 => self.spr_count,
            0x07 => self.map_base,
            0x08 => self.scr2_win_x1,
            0x09 => self.scr2_win_y1,
            0x0A => self.scr2_win_x2,
            0x0B => self.scr2_win_y2,
            0x0C => self.spr_win_x1,
            0x0D => self.spr_win_y1,
            0x0E => self.spr_win_x2,
            0x0F => self.spr_win_y2,
            0x10 => self.scr1_x,
            0x11 => self.scr1_y,
            0x12 => self.scr2_x,
            0x13 => self.scr2_y,
            0x14 => self.lcd_ctrl,
            0x15 => self.lcd_icons,
            0x16 => self.lcd_vtotal,
            0x17 => self.lcd_vsync,
            0x1C..=0x1F => self.shade_lut[usize::from(port - 0x1C)],
            0x20..=0x3F => self.mono_palettes[usize::from(port - 0x20)],
            _ => 0x00,
        }
    }

    pub fn io_write8(&mut self, port: u8, val: u8, is_color: bool) {
        match port {
            0x00 => self.disp_ctrl = val & 0x3F,
            0x01 => self.back_color = val,
            0x02 => {} // LINE_CUR is read-only
            0x03 => self.line_cmp = val,
            0x04 => self.spr_base = val & if is_color { 0x3F } else { 0x1F },
            0x05 => self.spr_first = val & 0x7F,
            0x06 => self.spr_count = val,
            0x07 => self.map_base = val,
            0x08 => self.scr2_win_x1 = val,
            0x09 => self.scr2_win_y1 = val,
            0x0A => self.scr2_win_x2 = val,
            0x0B => self.scr2_win_y2 = val,
            0x0C => self.spr_win_x1 = val,
            0x0D => self.spr_win_y1 = val,
            0x0E => self.spr_win_x2 = val,
            0x0F => self.spr_win_y2 = val,
            0x10 => self.scr1_x = val,
            0x11 => self.scr1_y = val,
            0x12 => self.scr2_x = val,
            0x13 => self.scr2_y = val,
            0x14 => self.lcd_ctrl = val,
            0x15 => self.lcd_icons = val & 0x3F,
            0x16 => self.lcd_vtotal = val,
            0x17 => self.lcd_vsync = val,
            0x1C..=0x1F => self.shade_lut[usize::from(port - 0x1C)] = val,
            0x20..=0x3F => self.mono_palettes[usize::from(port - 0x20)] = val & 0x77,
            _ => {}
        }
    }

    // ---- Color & Tile Helpers ----

    /// Resolves an 8-shade Mono LUT index (`0..7`) through `$1C..$1F` to a 4-bit shade (`0..15`).
    #[inline(always)]
    fn mono_shade4(&self, shade_idx: u8) -> u8 {
        let i = usize::from(shade_idx & 0x07);
        let byte = self.shade_lut[i >> 1];
        if (i & 1) == 0 {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        }
    }

    /// Resolves a Mono palette entry `(pal 0..15, color 0..3)` to RGBA8888.
    #[inline(always)]
    fn resolve_mono_pixel(&self, pal: u8, color: u8) -> [u8; 4] {
        let idx = usize::from(pal & 0x0F) * 2 + usize::from((color >> 1) & 1);
        let byte = self.mono_palettes[idx];
        let shade_idx = if (color & 1) == 0 {
            byte & 0x07
        } else {
            (byte >> 4) & 0x07
        };
        let shade4 = self.mono_shade4(shade_idx);
        self.mono_shade16_rgba[usize::from(shade4)]
    }

    /// Resolves a Color RGB444 palette entry at IRAM `$FE00 + (pal * 16 + color) * 2` to RGBA8888.
    #[inline(always)]
    fn resolve_color_pixel(
        &self,
        iram: &[u8; 65536],
        pal: u8,
        color: u8,
        color_correction: bool,
        swancrystal: bool,
    ) -> [u8; 4] {
        let addr = 0xFE00 + ((usize::from(pal & 0x0F) << 4) | usize::from(color & 0x0F)) * 2;
        let rgb444 = u16::from_le_bytes([iram[addr], iram[addr + 1]]);
        self.color_lut.lookup(rgb444, color_correction, swancrystal)
    }

    /// Decodes a single tile pixel color index (`0..3` in 2bpp, `0..15` in 4bpp planar/packed).
    #[inline(always)]
    fn sample_tile_pixel(
        iram: &[u8; 65536],
        iram_mask: usize,
        tile_idx: u16,
        bank: u8,
        row: u8,
        col: u8,
        fmt: TileFormat,
    ) -> u8 {
        let t = usize::from(tile_idx & 0x01FF);
        let r = usize::from(row & 7);
        let c = col & 7;
        match fmt {
            TileFormat::Planar2bpp => {
                // 2bpp planar: Bank 0 = $2000..$3FFF, Bank 1 (Color) = $4000..$5FFF (16 bytes/tile)
                let base = if bank != 0 { 0x4000 } else { 0x2000 };
                let addr = (base + t * 16 + r * 2) & iram_mask;
                let p0 = iram[addr];
                let p1 = iram[(addr + 1) & iram_mask];
                let shift = 7 - c;
                ((p0 >> shift) & 1) | (((p1 >> shift) & 1) << 1)
            }
            TileFormat::Planar4bpp => {
                // 4bpp planar: Bank 0 = $4000..$7FFF, Bank 1 = $8000..$BFFF (32 bytes/tile)
                let base = if bank != 0 { 0x8000 } else { 0x4000 };
                let addr = (base + t * 32 + r * 4) & iram_mask;
                let p0 = iram[addr];
                let p1 = iram[(addr + 1) & iram_mask];
                let p2 = iram[(addr + 2) & iram_mask];
                let p3 = iram[(addr + 3) & iram_mask];
                let shift = 7 - c;
                ((p0 >> shift) & 1)
                    | (((p1 >> shift) & 1) << 1)
                    | (((p2 >> shift) & 1) << 2)
                    | (((p3 >> shift) & 1) << 3)
            }
            TileFormat::Packed4bpp => {
                // 4bpp packed chunky: 2 pixels/byte (high nibble = even col, low nibble = odd col)
                let base = if bank != 0 { 0x8000 } else { 0x4000 };
                let addr = (base + t * 32 + r * 4 + usize::from(c >> 1)) & iram_mask;
                let byte = iram[addr];
                if (c & 1) == 0 {
                    (byte >> 4) & 0x0F
                } else {
                    byte & 0x0F
                }
            }
        }
    }

    /// Renders a single visible scanline (`y in 0..144`) into `self.framebuffer`.
    ///
    /// Performs zero heap allocations and honors live mid-frame register changes (scroll,
    /// windows, palettes, and color mode).
    pub fn render_scanline(
        &mut self,
        y: u16,
        iram: &[u8; 65536],
        sys_ctrl2: u8,
        model: WsEffectiveModel,
        config: WsConfig,
    ) {
        if y >= WS_ACTIVE_LINES {
            return;
        }
        if self.cached_mono_palette != config.mono_palette {
            self.rebuild_mono_lut(config.mono_palette);
        }

        let row_off = usize::from(y) * (WS_DISPLAY_WIDTH as usize) * 4;
        let is_color_hw = model.is_color();
        let color_mode = is_color_hw && (sys_ctrl2 & 0x80) != 0;
        let is_4bpp = color_mode && (sys_ctrl2 & 0x40) != 0;
        let tile_fmt = if !is_4bpp {
            TileFormat::Planar2bpp
        } else if (sys_ctrl2 & 0x20) != 0 {
            TileFormat::Packed4bpp
        } else {
            TileFormat::Planar4bpp
        };
        let iram_mask = if color_mode { 0xFFFF } else { 0x3FFF };
        let cc = config.lcd_color_correction;
        let sc = model.is_swancrystal();

        // LCD disabled -> blank lightest screen (or black on color LCD off) and invalidate
        // persistence history so stale ghosts do not appear when LCD turns back on.
        if (self.lcd_ctrl & 0x01) == 0 {
            let blank = if color_mode {
                [0x00, 0x00, 0x00, 0xFF]
            } else {
                self.mono_shade16_rgba[0]
            };
            for x in 0..WS_DISPLAY_WIDTH as usize {
                let dst = row_off + x * 4;
                self.framebuffer[dst..dst + 4].copy_from_slice(&blank);
                if config.lcd_persistence {
                    self.prev_frame[dst..dst + 4].copy_from_slice(&blank);
                }
            }
            self.prev_frame_valid = false;
            return;
        }

        // 1. Backdrop pixel (`$01 BACK_COLOR`)
        let backdrop = if color_mode {
            let pal = (self.back_color >> 4) & 0x0F;
            let col = self.back_color & 0x0F;
            self.resolve_color_pixel(iram, pal, col, cc, sc)
        } else {
            let shade4 = self.mono_shade4(self.back_color & 0x07);
            self.mono_shade16_rgba[usize::from(shade4)]
        };

        let mut line_rgba = [backdrop; WS_DISPLAY_WIDTH as usize];

        let y_u8 = y as u8;
        let map_nibble_mask = if color_mode { 0x0F } else { 0x07 };
        let scr1_map_base = usize::from(self.map_base & map_nibble_mask) << 11;
        let scr2_map_base = usize::from((self.map_base >> 4) & map_nibble_mask) << 11;

        // 2. Screen 1 (`DISP_CTRL bit 0`)
        if (self.disp_ctrl & 0x01) != 0 {
            let sy = y_u8.wrapping_add(self.scr1_y);
            let tile_y = usize::from(sy >> 3);
            let fine_y = sy & 7;
            let map_row_base = scr1_map_base + tile_y * 64;

            for (x, pixel) in line_rgba.iter_mut().enumerate() {
                let sx = (x as u8).wrapping_add(self.scr1_x);
                let tile_x = usize::from(sx >> 3);
                let fine_x = sx & 7;
                let entry_addr = (map_row_base + tile_x * 2) & iram_mask;
                let entry =
                    u16::from_le_bytes([iram[entry_addr], iram[(entry_addr + 1) & iram_mask]]);
                let tile_idx = entry & 0x01FF;
                let pal = ((entry >> 9) & 0x0F) as u8;
                let bank = if color_mode {
                    ((entry >> 13) & 1) as u8
                } else {
                    0
                };
                let row = if (entry & 0x8000) != 0 {
                    7 - fine_y
                } else {
                    fine_y
                };
                let col = if (entry & 0x4000) != 0 {
                    7 - fine_x
                } else {
                    fine_x
                };

                let color =
                    Self::sample_tile_pixel(iram, iram_mask, tile_idx, bank, row, col, tile_fmt);
                let transparent = color == 0 && (is_4bpp || (pal & 4) != 0);
                if !transparent {
                    *pixel = if color_mode {
                        self.resolve_color_pixel(iram, pal, color, cc, sc)
                    } else {
                        self.resolve_mono_pixel(pal, color)
                    };
                }
            }
        }

        // 3. Collect up to 32 active sprites intersecting scanline `y` from the OAM table latched at line 142
        let mut active_sprites = [ActiveSprite::default(); WS_MAX_SPRITES_PER_LINE];
        let mut sprite_hits = 0usize;
        if (self.disp_ctrl & 0x04) != 0 && self.oam_latch_count > 0 {
            let count = usize::from(self.oam_latch_count).min(WS_TOTAL_SPRITES);
            for entry in &self.oam_latch[..count] {
                let spr_y = entry[2];
                let dy = y_u8.wrapping_sub(spr_y);
                if dy < 8 {
                    let attr = u16::from_le_bytes([entry[0], entry[1]]);
                    let spr_x = entry[3];
                    let v_flip = (attr & 0x8000) != 0;
                    active_sprites[sprite_hits] = ActiveSprite {
                        tile: attr & 0x01FF,
                        palette: 8 + (((attr >> 9) & 0x07) as u8),
                        draw_inside: (attr & 0x1000) != 0,
                        above_scr2: (attr & 0x2000) != 0,
                        h_flip: (attr & 0x4000) != 0,
                        row: if v_flip { 7 - dy } else { dy },
                        x: spr_x,
                    };
                    sprite_hits += 1;
                    if sprite_hits == WS_MAX_SPRITES_PER_LINE {
                        break;
                    }
                }
            }
        }

        // Helper closure-style scanline sprite pass (priority: `above_scr2 == target_above`).
        // Earlier sprites in the table win over later sprites -> draw in reverse order (`sprite_hits - 1` down to `0`).
        let spr_win_en = (self.disp_ctrl & 0x08) != 0;
        let spr_win_y_in = y_u8 >= self.spr_win_y1 && y_u8 <= self.spr_win_y2;

        // 3a. Sprites BEHIND Screen 2 (`above_scr2 == false`)
        if sprite_hits > 0 {
            for s in active_sprites[..sprite_hits].iter().rev() {
                if s.above_scr2 {
                    continue;
                }
                for dx in 0..8u8 {
                    let sx = s.x.wrapping_add(dx);
                    if usize::from(sx) >= WS_DISPLAY_WIDTH as usize {
                        continue;
                    }
                    if spr_win_en {
                        let inside = spr_win_y_in && sx >= self.spr_win_x1 && sx <= self.spr_win_x2;
                        if inside != s.draw_inside {
                            continue;
                        }
                    }
                    let col = if s.h_flip { 7 - dx } else { dx };
                    let color =
                        Self::sample_tile_pixel(iram, iram_mask, s.tile, 0, s.row, col, tile_fmt);
                    let transparent = color == 0 && (is_4bpp || (s.palette & 4) != 0);
                    if !transparent {
                        line_rgba[usize::from(sx)] = if color_mode {
                            self.resolve_color_pixel(iram, s.palette, color, cc, sc)
                        } else {
                            self.resolve_mono_pixel(s.palette, color)
                        };
                    }
                }
            }
        }

        // 4. Screen 2 (`DISP_CTRL bit 1`) with optional inside/outside Screen 2 Window (`$08..$0B`)
        // `$00 DISP_CTRL`: bit 5 (`0x20`) = Screen 2 Window Enable, bit 4 (`0x10`) = Mode (`0`=inside, `1`=outside).
        if (self.disp_ctrl & 0x02) != 0 {
            let sy = y_u8.wrapping_add(self.scr2_y);
            let tile_y = usize::from(sy >> 3);
            let fine_y = sy & 7;
            let map_row_base = scr2_map_base + tile_y * 64;
            let win_en = (self.disp_ctrl & 0x20) != 0;
            let win_outside = (self.disp_ctrl & 0x10) != 0;
            let win_y_in = y_u8 >= self.scr2_win_y1 && y_u8 <= self.scr2_win_y2;

            for (x, pixel) in line_rgba.iter_mut().enumerate() {
                let x_u8 = x as u8;
                if win_en {
                    let inside = win_y_in && x_u8 >= self.scr2_win_x1 && x_u8 <= self.scr2_win_x2;
                    if inside == win_outside {
                        continue;
                    }
                }
                let sx = x_u8.wrapping_add(self.scr2_x);
                let tile_x = usize::from(sx >> 3);
                let fine_x = sx & 7;
                let entry_addr = (map_row_base + tile_x * 2) & iram_mask;
                let entry =
                    u16::from_le_bytes([iram[entry_addr], iram[(entry_addr + 1) & iram_mask]]);
                let tile_idx = entry & 0x01FF;
                let pal = ((entry >> 9) & 0x0F) as u8;
                let bank = if color_mode {
                    ((entry >> 13) & 1) as u8
                } else {
                    0
                };
                let row = if (entry & 0x8000) != 0 {
                    7 - fine_y
                } else {
                    fine_y
                };
                let col = if (entry & 0x4000) != 0 {
                    7 - fine_x
                } else {
                    fine_x
                };

                let color =
                    Self::sample_tile_pixel(iram, iram_mask, tile_idx, bank, row, col, tile_fmt);
                let transparent = color == 0 && (is_4bpp || (pal & 4) != 0);
                if !transparent {
                    *pixel = if color_mode {
                        self.resolve_color_pixel(iram, pal, color, cc, sc)
                    } else {
                        self.resolve_mono_pixel(pal, color)
                    };
                }
            }
        }

        // 5. Sprites IN FRONT OF Screen 2 (`above_scr2 == true`)
        if sprite_hits > 0 {
            for s in active_sprites[..sprite_hits].iter().rev() {
                if !s.above_scr2 {
                    continue;
                }
                for dx in 0..8u8 {
                    let sx = s.x.wrapping_add(dx);
                    if usize::from(sx) >= WS_DISPLAY_WIDTH as usize {
                        continue;
                    }
                    if spr_win_en {
                        let inside = spr_win_y_in && sx >= self.spr_win_x1 && sx <= self.spr_win_x2;
                        if inside != s.draw_inside {
                            continue;
                        }
                    }
                    let col = if s.h_flip { 7 - dx } else { dx };
                    let color =
                        Self::sample_tile_pixel(iram, iram_mask, s.tile, 0, s.row, col, tile_fmt);
                    let transparent = color == 0 && (is_4bpp || (s.palette & 4) != 0);
                    if !transparent {
                        line_rgba[usize::from(sx)] = if color_mode {
                            self.resolve_color_pixel(iram, s.palette, color, cc, sc)
                        } else {
                            self.resolve_mono_pixel(s.palette, color)
                        };
                    }
                }
            }
        }

        // 6. Commit scanline (with optional deterministic 1-frame LCD persistence ghosting)
        if config.lcd_persistence {
            let blend_prev = self.prev_frame_valid;
            for (x, &cur) in line_rgba.iter().enumerate() {
                let dst = row_off + x * 4;
                if blend_prev {
                    let prev = &self.prev_frame[dst..dst + 4];
                    self.framebuffer[dst] = ((u16::from(cur[0]) + u16::from(prev[0])) >> 1) as u8;
                    self.framebuffer[dst + 1] =
                        ((u16::from(cur[1]) + u16::from(prev[1])) >> 1) as u8;
                    self.framebuffer[dst + 2] =
                        ((u16::from(cur[2]) + u16::from(prev[2])) >> 1) as u8;
                    self.framebuffer[dst + 3] = 0xFF;
                } else {
                    self.framebuffer[dst..dst + 4].copy_from_slice(&cur);
                }
                self.prev_frame[dst..dst + 4].copy_from_slice(&cur);
            }
        } else {
            for (x, &cur) in line_rgba.iter().enumerate() {
                let dst = row_off + x * 4;
                self.framebuffer[dst..dst + 4].copy_from_slice(&cur);
            }
        }

        if y == WS_ACTIVE_LINES - 1 {
            self.prev_frame_valid = config.lcd_persistence;
        }
    }

    /// Presents the rendered `224×144` framebuffer to `sink`, applying dynamic `90°` CCW Vertical
    /// TATE rotation (`(x, y) -> (y, 223 - x)` -> `144×224`) when `vertical == true`.
    pub fn present_to_sink(&self, sink: &mut dyn VideoSink, vertical: bool) {
        if !vertical {
            if let Some(mut surf) = sink.surface_mut(
                0,
                WS_DISPLAY_WIDTH,
                WS_DISPLAY_HEIGHT,
                PixelFormat::Rgba8888,
            ) {
                let row_bytes = (WS_DISPLAY_WIDTH as usize) * 4;
                for y in 0..WS_DISPLAY_HEIGHT {
                    if let Some(dst_row) = surf.row_mut(y) {
                        let src_off = usize::from(y) * row_bytes;
                        dst_row.copy_from_slice(&self.framebuffer[src_off..src_off + row_bytes]);
                    }
                }
            }
            sink.present(
                0,
                WS_DISPLAY_WIDTH,
                WS_DISPLAY_HEIGHT,
                PixelFormat::Rgba8888,
                InterlaceField::Progressive,
            );
        } else {
            if let Some(surf) = sink.surface_mut(
                0,
                WS_TATE_DISPLAY_WIDTH,
                WS_TATE_DISPLAY_HEIGHT,
                PixelFormat::Rgba8888,
            ) {
                let stride = surf.stride_bytes as usize;
                let src_w = WS_DISPLAY_WIDTH as usize;
                let src_h = WS_DISPLAY_HEIGHT as usize;
                for y in 0..src_h {
                    let src_row = y * src_w * 4;
                    let dst_x_off = y * 4;
                    for x in 0..src_w {
                        let src_idx = src_row + x * 4;
                        let dst_y = (src_w - 1) - x; // 223 - x
                        let dst_idx = dst_y * stride + dst_x_off;
                        if let Some(dst) = surf.pixels.get_mut(dst_idx..dst_idx + 4) {
                            dst.copy_from_slice(&self.framebuffer[src_idx..src_idx + 4]);
                        }
                    }
                }
            }
            sink.present(
                0,
                WS_TATE_DISPLAY_WIDTH,
                WS_TATE_DISPLAY_HEIGHT,
                PixelFormat::Rgba8888,
                InterlaceField::Progressive,
            );
        }
    }

    pub fn save_state(&self, include_prev_frame: bool) -> WsPpuSaveState {
        WsPpuSaveState {
            disp_ctrl: self.disp_ctrl,
            back_color: self.back_color,
            line_cur: self.line_cur,
            line_cmp: self.line_cmp,
            spr_base: self.spr_base,
            spr_first: self.spr_first,
            spr_count: self.spr_count,
            map_base: self.map_base,
            scr2_win_x1: self.scr2_win_x1,
            scr2_win_y1: self.scr2_win_y1,
            scr2_win_x2: self.scr2_win_x2,
            scr2_win_y2: self.scr2_win_y2,
            spr_win_x1: self.spr_win_x1,
            spr_win_y1: self.spr_win_y1,
            spr_win_x2: self.spr_win_x2,
            spr_win_y2: self.spr_win_y2,
            scr1_x: self.scr1_x,
            scr1_y: self.scr1_y,
            scr2_x: self.scr2_x,
            scr2_y: self.scr2_y,
            lcd_ctrl: self.lcd_ctrl,
            lcd_icons: self.lcd_icons,
            lcd_vtotal: self.lcd_vtotal,
            lcd_vsync: self.lcd_vsync,
            shade_lut: self.shade_lut,
            mono_palettes: self.mono_palettes,
            oam_latch_count: self.oam_latch_count,
            oam_latch: {
                let cnt = usize::from(self.oam_latch_count).min(WS_TOTAL_SPRITES);
                let mut raw = Vec::with_capacity(cnt * 4);
                for entry in &self.oam_latch[..cnt] {
                    raw.extend_from_slice(entry);
                }
                raw
            },
            prev_frame_valid: self.prev_frame_valid,
            prev_frame: if include_prev_frame && self.prev_frame_valid {
                self.prev_frame.to_vec()
            } else {
                Vec::new()
            },
        }
    }

    pub fn load_state(&mut self, st: &WsPpuSaveState) {
        self.disp_ctrl = st.disp_ctrl;
        self.back_color = st.back_color;
        self.line_cur = st.line_cur;
        self.line_cmp = st.line_cmp;
        self.spr_base = st.spr_base;
        self.spr_first = st.spr_first;
        self.spr_count = st.spr_count;
        self.map_base = st.map_base;
        self.scr2_win_x1 = st.scr2_win_x1;
        self.scr2_win_y1 = st.scr2_win_y1;
        self.scr2_win_x2 = st.scr2_win_x2;
        self.scr2_win_y2 = st.scr2_win_y2;
        self.spr_win_x1 = st.spr_win_x1;
        self.spr_win_y1 = st.spr_win_y1;
        self.spr_win_x2 = st.spr_win_x2;
        self.spr_win_y2 = st.spr_win_y2;
        self.scr1_x = st.scr1_x;
        self.scr1_y = st.scr1_y;
        self.scr2_x = st.scr2_x;
        self.scr2_y = st.scr2_y;
        self.lcd_ctrl = st.lcd_ctrl;
        self.lcd_icons = st.lcd_icons;
        self.lcd_vtotal = st.lcd_vtotal;
        self.lcd_vsync = st.lcd_vsync;
        self.shade_lut = st.shade_lut;
        self.mono_palettes = st.mono_palettes;
        self.oam_latch.fill([0u8; 4]);
        let latch_cnt = usize::from(st.oam_latch_count)
            .min(WS_TOTAL_SPRITES)
            .min(st.oam_latch.len() / 4);
        self.oam_latch_count = latch_cnt as u8;
        for (dst, chunk) in self.oam_latch[..latch_cnt]
            .iter_mut()
            .zip(st.oam_latch.chunks_exact(4))
        {
            dst.copy_from_slice(chunk);
        }
        self.prev_frame_valid = st.prev_frame_valid;
        if st.prev_frame.len() == WS_FB_BYTES {
            self.prev_frame.copy_from_slice(&st.prev_frame);
        } else {
            self.prev_frame.fill(0);
            self.prev_frame_valid = false;
        }
    }
}
