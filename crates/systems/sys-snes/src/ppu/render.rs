// SPDX-License-Identifier: MIT
//! High-performance SNES scanline renderer covering BG Modes 0–7, Mode 7 affine + EXTBG,
//! Offset-Per-Tile (Modes 2/4/6), BG3 priority (Mode 1), Direct Color, Mosaic, 128 OAM sprites
//! (32 sprites/line & 34 tile slivers/line limits), Dual Clip Windows, Main/Sub Color Math,
//! Hi-Res (512px Modes 5/6), and Pseudo-HiRes horizontal blending.

use crate::ppu::regs::PpuRegs;
use crate::ppu::tile_cache::{bgr555_to_rgba, rgb5_to_rgba, TileCache};
use crate::profile::SnesVideoOptions;

/// Layer identifier used for Color Math eligibility (`$2131` `CGADSUB` bits `0..=5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum LayerId {
    Bg1 = 0,
    Bg2 = 1,
    Bg3 = 2,
    Bg4 = 3,
    Obj = 4,
    Backdrop = 5,
}

/// Candidate pixel in the Main or Sub screen scanline composition buffer.
#[derive(Copy, Clone, Debug)]
struct ScreenPixel {
    bgr555: u16,
    layer: LayerId,
    priority: u8,
    math_eligible: bool,
}

impl ScreenPixel {
    #[inline(always)]
    const fn backdrop(bgr555: u16) -> Self {
        Self {
            bgr555,
            layer: LayerId::Backdrop,
            priority: 0,
            math_eligible: true,
        }
    }
}

/// Evaluated sprite pixel for one horizontal dot (`0..256`).
#[derive(Copy, Clone, Default)]
struct ObjPixel {
    /// Palette entry index (`128..=255`); `0` means transparent.
    color_idx: u8,
    priority: u8,
    math_eligible: bool,
}

/// In-range sprite metadata collected during OAM scan (up to 32 sprites/line).
#[derive(Copy, Clone, Default)]
struct LineSprite {
    x: i16,
    dy: u16,
    width: u8,
    height: u8,
    tile_low: u8,
    name_table: u8,
    palette: u8,
    priority: u8,
    hflip: bool,
    vflip: bool,
}

/// Color depth for standard tiled BG layers.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Bpp {
    Two,
    Four,
    Eight,
}

/// Mode 7 signed 13-bit scroll difference clip (`-1024..=1023`).
#[inline(always)]
const fn m7_clip(v: i32) -> i32 {
    if (v & 0x2000) != 0 {
        v | !0x03FF
    } else {
        v & 0x03FF
    }
}

/// Converts an 8-bit Direct Color pixel (`BBGGGRRR`) + 3-bit tilemap palette (`bgr`) into BGR555.
#[inline(always)]
const fn direct_color_bgr555(pixel: u8, palette: u8) -> u16 {
    let r = (((pixel & 0x07) << 2) | ((palette & 0x01) << 1)) as u16;
    let g = ((((pixel >> 3) & 0x07) << 2) | (palette & 0x02)) as u16;
    let b = ((((pixel >> 6) & 0x03) << 3) | (palette & 0x04)) as u16;
    r | (g << 5) | (b << 10)
}

/// Evaluates Window 1/2 mask bits (`bit 0..3`=BG1..4, `bit 4`=OBJ, `bit 5`=ColorMath) for all 256 dots.
fn compute_window_masks(regs: &PpuRegs, out: &mut [u8; 256]) {
    out.fill(0);
    if regs.w12sel == 0 && regs.w34sel == 0 && regs.wobjsel == 0 {
        return;
    }

    let wh0 = regs.wh0;
    let wh1 = regs.wh1;
    let wh2 = regs.wh2;
    let wh3 = regs.wh3;

    for layer in 0..6usize {
        let sel = match layer {
            0 => regs.w12sel & 0x0F,
            1 => (regs.w12sel >> 4) & 0x0F,
            2 => regs.w34sel & 0x0F,
            3 => (regs.w34sel >> 4) & 0x0F,
            4 => regs.wobjsel & 0x0F,
            _ => (regs.wobjsel >> 4) & 0x0F,
        };
        let w1_en = (sel & 0x02) != 0;
        let w2_en = (sel & 0x08) != 0;
        if !w1_en && !w2_en {
            continue;
        }
        let w1_inv = (sel & 0x01) != 0;
        let w2_inv = (sel & 0x04) != 0;
        let op = if layer < 4 {
            (regs.wbglog >> (layer * 2)) & 0x03
        } else {
            (regs.wobjlog >> ((layer - 4) * 2)) & 0x03
        };
        let mask_bit = 1u8 << layer;

        for (x_idx, slot) in out.iter_mut().enumerate() {
            let x = x_idx as u8;
            let in_w1 = (x >= wh0 && x <= wh1) ^ w1_inv;
            let in_w2 = (x >= wh2 && x <= wh3) ^ w2_inv;
            let active = match (w1_en, w2_en) {
                (true, false) => in_w1,
                (false, true) => in_w2,
                (true, true) => match op {
                    0 => in_w1 | in_w2,
                    1 => in_w1 & in_w2,
                    2 => in_w1 ^ in_w2,
                    _ => !(in_w1 ^ in_w2),
                },
                (false, false) => false,
            };
            if active {
                *slot |= mask_bit;
            }
        }
    }
}

/// Evaluates all 128 OAM sprites for visible scanline `line` (`1..=239`), enforcing the
/// hardware 32-sprites/line (`STAT77` Range Over) and 34-tile-slivers/line (`STAT77` Time Over)
/// limits.
fn evaluate_sprites(
    regs: &mut PpuRegs,
    vram: &[u8],
    oam: &[u8; 544],
    tile_cache: &mut TileCache,
    line: u16,
    obj_line: &mut [ObjPixel; 256],
) {
    let first_sprite = if regs.oam_priority_rotation {
        ((regs.oam_reload_addr >> 1) & 0x7F) as usize
    } else {
        0
    };
    let obj_interlace = regs.obj_interlace();
    let field_offset = u16::from(regs.interlace_odd_field);

    let mut sprites = [LineSprite::default(); 32];
    let mut count = 0usize;

    // Pass 1: Collect up to 32 in-range sprites in priority order (0..127 rotated).
    for step in 0..128usize {
        let idx = (first_sprite + step) & 0x7F;
        let lo = idx * 4;
        let x_low = u16::from(oam[lo]);
        let spr_y = u16::from(oam[lo + 1]);
        let tile_low = oam[lo + 2];
        let attr = oam[lo + 3];

        let hi_byte = oam[512 + (idx >> 2)];
        let hi_shift = (idx & 3) * 2;
        let x_msb = u16::from((hi_byte >> hi_shift) & 1);
        let size_large = ((hi_byte >> (hi_shift + 1)) & 1) != 0;

        let mut x = (x_low | (x_msb << 8)) as i16;
        if x >= 256 {
            x -= 512; // Signed 9-bit X in -256..=255
        }

        let (w, h) = regs.obj_dimensions(size_large);
        let eff_h = if obj_interlace {
            u16::from(h >> 1)
        } else {
            u16::from(h)
        };

        // Sprite with OAM Y=0 starts on scanline 1 (wrapping mod 256).
        let dy = line.wrapping_sub(spr_y.wrapping_add(1)) & 0xFF;
        if dy >= eff_h {
            continue;
        }

        // Hardware quirk: X == -256 is treated as horizontally in-range.
        if !(x == -256 || (x < 256 && i32::from(x) + i32::from(w) > 0)) {
            continue;
        }

        if count == 32 {
            regs.obj_range_over = true;
            break;
        }

        sprites[count] = LineSprite {
            x,
            dy,
            width: w,
            height: h,
            tile_low,
            name_table: attr & 0x01,
            palette: (attr >> 1) & 0x07,
            priority: (attr >> 4) & 0x03,
            hflip: (attr & 0x40) != 0,
            vflip: (attr & 0x80) != 0,
        };
        count += 1;
    }

    if count == 0 {
        return;
    }

    let name_base = regs.obj_name_base_word();
    let name_gap = regs.obj_name_gap_word();
    let mut slivers_fetched = 0usize;

    // Pass 2: Fetch up to 34 8×1 tile slivers in reverse order (sprite[count-1] down to sprite[0])
    // so earlier OAM indices overwrite later ones (exact SNES OAM index priority!).
    'outer: for i in (0..count).rev() {
        let spr = sprites[i];
        let eff_dy = if obj_interlace {
            spr.dy * 2 + field_offset
        } else {
            spr.dy
        };
        let row_px = if spr.vflip {
            u16::from(spr.height).saturating_sub(1 + eff_dy)
        } else {
            eff_dy
        };
        let ty = (row_px >> 3) as u8;
        let py = (row_px & 7) as usize;
        let tiles_wide = (spr.width >> 3) as usize;
        let table_base = if spr.name_table != 0 {
            name_base.wrapping_add(name_gap) & 0x7FFF
        } else {
            name_base & 0x7FFF
        };

        let tile_row_hi = ((spr.tile_low >> 4).wrapping_add(ty)) & 0x0F;
        let tile_col_base = spr.tile_low & 0x0F;
        let pal_base = 128u8 + spr.palette * 16;
        let math_eligible = spr.palette >= 4;

        for sx in 0..tiles_wide {
            let sliver_x = i32::from(spr.x) + (sx as i32) * 8;
            if sliver_x <= -8 || sliver_x >= 256 {
                // Hardware quirk: X == -256 still consumes 1 sliver fetch on tile 0.
                if spr.x == -256 && sx == 0 {
                    if slivers_fetched >= 34 {
                        regs.obj_time_over = true;
                        break 'outer;
                    }
                    slivers_fetched += 1;
                }
                continue;
            }

            if slivers_fetched >= 34 {
                regs.obj_time_over = true;
                break 'outer;
            }
            slivers_fetched += 1;

            let tx = if spr.hflip {
                (tiles_wide - 1 - sx) as u8
            } else {
                sx as u8
            };
            let tile_num =
                u16::from((tile_row_hi << 4) | ((tile_col_base.wrapping_add(tx)) & 0x0F));
            let tile_word = (table_base.wrapping_add(tile_num << 4)) & 0x7FFF;
            let tile_pixels = tile_cache.get_4bpp(vram, usize::from(tile_word >> 4));
            let row_slice = &tile_pixels[py * 8..py * 8 + 8];

            for px in 0..8usize {
                let screen_x = sliver_x + px as i32;
                if !(0..256).contains(&screen_x) {
                    continue;
                }
                let src_x = if spr.hflip { 7 - px } else { px };
                let color = row_slice[src_x];
                if color != 0 {
                    obj_line[screen_x as usize] = ObjPixel {
                        color_idx: pal_base + color,
                        priority: spr.priority,
                        math_eligible,
                    };
                }
            }
        }
    }
}

/// Reads a 16-bit tilemap entry from VRAM for background `bg` at tile coordinates `(tile_x, tile_y)`.
#[inline(always)]
fn read_tilemap_entry(regs: &PpuRegs, vram: &[u8], bg: usize, tile_x: u16, tile_y: u16) -> u16 {
    let base = regs.bg_map_base_word(bg);
    let size = regs.bg_map_size(bg);
    let tx = tile_x & 0x1F;
    let ty = tile_y & 0x1F;
    let page_x = (tile_x >> 5) & 1;
    let page_y = (tile_y >> 5) & 1;
    let page_offset = match size {
        0 => 0,
        1 => page_x << 10,
        2 => page_y << 10,
        _ => (page_x << 10) | (page_y << 11),
    };
    let word_addr =
        usize::from(base.wrapping_add(page_offset).wrapping_add((ty << 5) | tx) & 0x7FFF);
    u16::from_le_bytes([vram[word_addr * 2], vram[word_addr * 2 + 1]])
}

/// Composites a single standard (non-HiRes) tiled BG layer onto `main_buf` and/or `sub_buf`.
#[allow(clippy::too_many_arguments)]
fn render_bg_standard(
    regs: &PpuRegs,
    vram: &[u8],
    cgram: &[u16; 256],
    tile_cache: &mut TileCache,
    bg: usize,
    bpp: Bpp,
    line: u16,
    prio_lo: u8,
    prio_hi: u8,
    use_opt: bool,
    opt_mode4: bool,
    allow_direct_color: bool,
    window_mask: &[u8; 256],
    draw_main: bool,
    draw_sub: bool,
    main_buf: &mut [ScreenPixel; 256],
    sub_buf: &mut [ScreenPixel; 256],
) {
    let layer_id = match bg {
        0 => LayerId::Bg1,
        1 => LayerId::Bg2,
        2 => LayerId::Bg3,
        _ => LayerId::Bg4,
    };
    let layer_bit = 1u8 << bg;
    let main_win_en = (regs.tmw & layer_bit) != 0;
    let sub_win_en = (regs.tsw & layer_bit) != 0;

    let large_tile = regs.bg_tile_large(bg);
    let tile_shift: u16 = if large_tile { 4 } else { 3 };
    let tile_px_mask: u16 = if large_tile { 15 } else { 7 };

    let mosaic_on = regs.mosaic_enabled(bg) && regs.mosaic_size() > 1;
    let mosaic_size = regs.mosaic_size();
    let eff_line = if mosaic_on && line >= regs.mosaic_start_y {
        regs.mosaic_start_y + ((line - regs.mosaic_start_y) / mosaic_size) * mosaic_size
    } else {
        line
    };

    let base_hofs = regs.bg_hofs[bg];
    let base_vofs = regs.bg_vofs[bg];
    let chr_base = regs.bg_chr_base_word(bg);
    let is_mode0 = regs.bg_mode() == 0;
    let mode0_pal_base = (bg as u16) * 32;
    let direct_color = allow_direct_color && regs.direct_color();
    let opt_bit = 1u16 << (13 + bg);

    let bg3_hofs = regs.bg_hofs[2];
    let bg3_vofs = regs.bg_vofs[2];

    for x in 0..256usize {
        let masked_main = main_win_en && (window_mask[x] & layer_bit) != 0;
        let masked_sub = sub_win_en && (window_mask[x] & layer_bit) != 0;
        let want_main = draw_main && !masked_main;
        let want_sub = draw_sub && !masked_sub;
        if !want_main && !want_sub {
            continue;
        }

        let sx = if mosaic_on {
            ((x as u16) / mosaic_size) * mosaic_size
        } else {
            x as u16
        };

        let mut hofs = base_hofs;
        let mut vofs = base_vofs;

        // Offset-Per-Tile (Modes 2 & 4): tile column 0 is unaffected; columns 1..=31 pull from BG3.
        if use_opt {
            let opt_col = (sx + (base_hofs & 7)) >> 3;
            if opt_col > 0 {
                let opt_tx = (opt_col - 1) + (bg3_hofs >> 3);
                let opt_ty = bg3_vofs >> 3;
                let h_entry = read_tilemap_entry(regs, vram, 2, opt_tx, opt_ty);
                if opt_mode4 {
                    if (h_entry & opt_bit) != 0 {
                        if (h_entry & 0x8000) == 0 {
                            hofs = (h_entry & 0x03F8) | (base_hofs & 7);
                        } else {
                            vofs = h_entry & 0x03FF;
                        }
                    }
                } else {
                    if (h_entry & opt_bit) != 0 {
                        hofs = (h_entry & 0x03F8) | (base_hofs & 7);
                    }
                    let v_entry = read_tilemap_entry(regs, vram, 2, opt_tx, opt_ty + 1);
                    if (v_entry & opt_bit) != 0 {
                        vofs = v_entry & 0x03FF;
                    }
                }
            }
        }

        let px_x = sx.wrapping_add(hofs) & 0x03FF;
        let px_y = eff_line.wrapping_add(vofs) & 0x03FF;
        let tile_x = px_x >> tile_shift;
        let tile_y = px_y >> tile_shift;

        let entry = read_tilemap_entry(regs, vram, bg, tile_x, tile_y);
        let mut tile_num = entry & 0x03FF;
        let palette = ((entry >> 10) & 0x07) as u8;
        let tile_prio = if (entry & 0x2000) != 0 {
            prio_hi
        } else {
            prio_lo
        };
        let hflip = (entry & 0x4000) != 0;
        let vflip = (entry & 0x8000) != 0;

        let mut in_x = px_x & tile_px_mask;
        let mut in_y = px_y & tile_px_mask;
        if hflip {
            in_x = tile_px_mask - in_x;
        }
        if vflip {
            in_y = tile_px_mask - in_y;
        }
        if large_tile {
            tile_num = tile_num.wrapping_add((in_x >> 3) + ((in_y >> 3) << 4)) & 0x03FF;
        }
        let fine_x = (in_x & 7) as usize;
        let fine_y = (in_y & 7) as usize;

        let color = match bpp {
            Bpp::Two => {
                let word = chr_base.wrapping_add(tile_num << 3) & 0x7FFF;
                let tile = tile_cache.get_2bpp(vram, usize::from(word >> 3));
                tile[fine_y * 8 + fine_x]
            }
            Bpp::Four => {
                let word = chr_base.wrapping_add(tile_num << 4) & 0x7FFF;
                let tile = tile_cache.get_4bpp(vram, usize::from(word >> 4));
                tile[fine_y * 8 + fine_x]
            }
            Bpp::Eight => {
                let word = chr_base.wrapping_add(tile_num << 5) & 0x7FFF;
                let tile = tile_cache.get_8bpp(vram, usize::from(word >> 5));
                tile[fine_y * 8 + fine_x]
            }
        };

        if color == 0 {
            continue;
        }

        let bgr555 = match bpp {
            Bpp::Two => {
                let base = if is_mode0 { mode0_pal_base } else { 0 };
                let idx = (base + u16::from(palette) * 4 + u16::from(color)) as usize & 0xFF;
                cgram[idx]
            }
            Bpp::Four => {
                let idx = (usize::from(palette) * 16 + usize::from(color)) & 0xFF;
                cgram[idx]
            }
            Bpp::Eight => {
                if direct_color {
                    direct_color_bgr555(color, palette)
                } else {
                    cgram[usize::from(color)]
                }
            }
        };

        let cand = ScreenPixel {
            bgr555,
            layer: layer_id,
            priority: tile_prio,
            math_eligible: true,
        };
        if want_main && tile_prio > main_buf[x].priority {
            main_buf[x] = cand;
        }
        if want_sub && tile_prio > sub_buf[x].priority {
            sub_buf[x] = cand;
        }
    }
}

/// Composites a Hi-Res (Modes 5 & 6) BG layer: even 512px pixels (`2*x`) go to `sub_buf[x]`
/// and odd 512px pixels (`2*x + 1`) go to `main_buf[x]`.
#[allow(clippy::too_many_arguments)]
fn render_bg_hires(
    regs: &PpuRegs,
    vram: &[u8],
    cgram: &[u16; 256],
    tile_cache: &mut TileCache,
    bg: usize,
    bpp: Bpp,
    line: u16,
    prio_lo: u8,
    prio_hi: u8,
    use_opt: bool,
    window_mask: &[u8; 256],
    draw_main: bool,
    draw_sub: bool,
    main_buf: &mut [ScreenPixel; 256],
    sub_buf: &mut [ScreenPixel; 256],
) {
    let layer_id = if bg == 0 { LayerId::Bg1 } else { LayerId::Bg2 };
    let layer_bit = 1u8 << bg;
    let main_win_en = (regs.tmw & layer_bit) != 0;
    let sub_win_en = (regs.tsw & layer_bit) != 0;

    let tall_tile = regs.bg_tile_large(bg);
    let tile_h_shift: u16 = if tall_tile { 4 } else { 3 };
    let tile_h_mask: u16 = if tall_tile { 15 } else { 7 };

    let mosaic_on = regs.mosaic_enabled(bg) && regs.mosaic_size() > 1;
    let mosaic_size = regs.mosaic_size();
    let base_line = if mosaic_on && line >= regs.mosaic_start_y {
        regs.mosaic_start_y + ((line - regs.mosaic_start_y) / mosaic_size) * mosaic_size
    } else {
        line
    };

    // In Mode 5/6 interlace, vertical tile resolution doubles (2 tile rows per scanline + field parity).
    let eff_line = if regs.interlace() {
        (base_line << 1) + u16::from(regs.interlace_odd_field)
    } else {
        base_line
    };

    let base_hofs = regs.bg_hofs[bg];
    let base_vofs = regs.bg_vofs[bg];
    let chr_base = regs.bg_chr_base_word(bg);
    let opt_bit = 1u16 << (13 + bg);
    let bg3_hofs = regs.bg_hofs[2];
    let bg3_vofs = regs.bg_vofs[2];

    for x in 0..256usize {
        let masked_main = main_win_en && (window_mask[x] & layer_bit) != 0;
        let masked_sub = sub_win_en && (window_mask[x] & layer_bit) != 0;
        let want_main = draw_main && !masked_main;
        let want_sub = draw_sub && !masked_sub;
        if !want_main && !want_sub {
            continue;
        }

        let sx = if mosaic_on {
            ((x as u16) / mosaic_size) * mosaic_size
        } else {
            x as u16
        };

        let mut hofs = base_hofs;
        let mut vofs = base_vofs;
        if use_opt {
            let opt_col = (sx + (base_hofs & 7)) >> 3;
            if opt_col > 0 {
                let opt_tx = (opt_col - 1) + (bg3_hofs >> 3);
                let opt_ty = bg3_vofs >> 3;
                let h_entry = read_tilemap_entry(regs, vram, 2, opt_tx, opt_ty);
                if (h_entry & opt_bit) != 0 {
                    hofs = (h_entry & 0x03F8) | (base_hofs & 7);
                }
                let v_entry = read_tilemap_entry(regs, vram, 2, opt_tx, opt_ty + 1);
                if (v_entry & opt_bit) != 0 {
                    vofs = v_entry & 0x03FF;
                }
            }
        }

        let px_y = eff_line.wrapping_add(vofs) & 0x03FF;
        let tile_y = px_y >> tile_h_shift;

        // Sample sub-pixel (even 512px col: sx*2) and main-pixel (odd 512px col: sx*2 + 1).
        for half in 0..2u16 {
            let is_main_half = half == 1;
            if is_main_half && !want_main {
                continue;
            }
            if !is_main_half && !want_sub {
                continue;
            }

            let hires_x = ((sx << 1) + half).wrapping_add(hofs << 1) & 0x07FF;
            let tile_x = hires_x >> 4; // Always 16 hires pixels wide per tilemap column
            let entry = read_tilemap_entry(regs, vram, bg, tile_x, tile_y);
            let mut tile_num = entry & 0x03FF;
            let palette = ((entry >> 10) & 0x07) as u8;
            let tile_prio = if (entry & 0x2000) != 0 {
                prio_hi
            } else {
                prio_lo
            };
            let hflip = (entry & 0x4000) != 0;
            let vflip = (entry & 0x8000) != 0;

            let mut in_x = hires_x & 15;
            let mut in_y = px_y & tile_h_mask;
            if hflip {
                in_x = 15 - in_x;
            }
            if vflip {
                in_y = tile_h_mask - in_y;
            }
            tile_num = tile_num
                .wrapping_add((in_x >> 3) + if tall_tile { (in_y >> 3) << 4 } else { 0 })
                & 0x03FF;
            let fine_x = (in_x & 7) as usize;
            let fine_y = (in_y & 7) as usize;

            let color = match bpp {
                Bpp::Two => {
                    let word = chr_base.wrapping_add(tile_num << 3) & 0x7FFF;
                    let tile = tile_cache.get_2bpp(vram, usize::from(word >> 3));
                    tile[fine_y * 8 + fine_x]
                }
                _ => {
                    let word = chr_base.wrapping_add(tile_num << 4) & 0x7FFF;
                    let tile = tile_cache.get_4bpp(vram, usize::from(word >> 4));
                    tile[fine_y * 8 + fine_x]
                }
            };
            if color == 0 {
                continue;
            }

            let idx = match bpp {
                Bpp::Two => (usize::from(palette) * 4 + usize::from(color)) & 0xFF,
                _ => (usize::from(palette) * 16 + usize::from(color)) & 0xFF,
            };
            let cand = ScreenPixel {
                bgr555: cgram[idx],
                layer: layer_id,
                priority: tile_prio,
                math_eligible: true,
            };
            if is_main_half {
                if tile_prio > main_buf[x].priority {
                    main_buf[x] = cand;
                }
            } else if tile_prio > sub_buf[x].priority {
                sub_buf[x] = cand;
            }
        }
    }
}

/// Renders Mode 7 affine BG1 (and optional EXTBG BG2 with bit-7 priority) onto `main_buf`/`sub_buf`.
#[allow(clippy::too_many_arguments)]
fn render_mode7(
    regs: &PpuRegs,
    vram: &[u8],
    cgram: &[u16; 256],
    line: u16,
    layer_debug_mask: u8,
    window_mask: &[u8; 256],
    main_buf: &mut [ScreenPixel; 256],
    sub_buf: &mut [ScreenPixel; 256],
) {
    let bg1_enabled = (layer_debug_mask & 0x01) != 0;
    let bg2_enabled = regs.extbg() && (layer_debug_mask & 0x02) != 0;

    let bg1_main = bg1_enabled && (regs.tm & 0x01) != 0;
    let bg1_sub = bg1_enabled && (regs.ts & 0x01) != 0;
    let bg2_main = bg2_enabled && (regs.tm & 0x02) != 0;
    let bg2_sub = bg2_enabled && (regs.ts & 0x02) != 0;

    if !bg1_main && !bg1_sub && !bg2_main && !bg2_sub {
        return;
    }

    let mosaic_size = regs.mosaic_size();
    let bg1_mos = regs.mosaic_enabled(0) && mosaic_size > 1;
    let bg2_mos = regs.mosaic_enabled(1) && mosaic_size > 1;

    let eff_line = if bg1_mos && line >= regs.mosaic_start_y {
        regs.mosaic_start_y + ((line - regs.mosaic_start_y) / mosaic_size) * mosaic_size
    } else {
        line
    };

    let hflip = (regs.m7sel & 0x01) != 0;
    let vflip = (regs.m7sel & 0x02) != 0;
    let screen_over = (regs.m7sel >> 6) & 0x03;

    let sy = if vflip {
        255i32 - i32::from(eff_line)
    } else {
        i32::from(eff_line)
    };

    let m7a = i32::from(regs.m7a);
    let m7b = i32::from(regs.m7b);
    let m7c = i32::from(regs.m7c);
    let m7d = i32::from(regs.m7d);
    let m7x = i32::from(regs.m7x);
    let m7y = i32::from(regs.m7y);
    let dx_ofs = m7_clip(i32::from(regs.m7_hofs) - m7x);
    let dy_ofs = m7_clip(i32::from(regs.m7_vofs) - m7y);

    // Exact S-PPU1 Mode 7 fixed-point origin (low 6 fractional bits masked per term).
    let org_x =
        ((m7a * dx_ofs) & !0x3F) + ((m7b * dy_ofs) & !0x3F) + ((m7b * sy) & !0x3F) + (m7x << 8);
    let org_y =
        ((m7c * dx_ofs) & !0x3F) + ((m7d * dy_ofs) & !0x3F) + ((m7d * sy) & !0x3F) + (m7y << 8);

    let direct_color = regs.direct_color();
    let bg1_mw = (regs.tmw & 0x01) != 0;
    let bg1_sw = (regs.tsw & 0x01) != 0;
    let bg2_mw = (regs.tmw & 0x02) != 0;
    let bg2_sw = (regs.tsw & 0x02) != 0;

    let mut held_bg1_pixel = 0u8;
    let mut held_bg2_pixel = 0u8;

    for x in 0..256usize {
        let sx = if hflip { 255 - x as i32 } else { x as i32 };
        let tx = (org_x + m7a * sx) >> 8;
        let ty = (org_y + m7c * sx) >> 8;

        let out_of_bounds = ((tx | ty) & !0x03FF) != 0;
        let pixel = if out_of_bounds {
            match screen_over {
                2 => 0, // Transparent outside 1024×1024
                3 => {
                    // Fill with Mode 7 tile 0
                    let px = (tx & 7) as usize;
                    let py = (ty & 7) as usize;
                    vram[(py * 8 + px) * 2 + 1]
                }
                _ => {
                    // Wrap 1024×1024
                    let wx = (tx & 0x03FF) as usize;
                    let wy = (ty & 0x03FF) as usize;
                    let tile_num = usize::from(vram[((wy >> 3) * 128 + (wx >> 3)) * 2]);
                    vram[(tile_num * 64 + (wy & 7) * 8 + (wx & 7)) * 2 + 1]
                }
            }
        } else {
            let ux = tx as usize;
            let uy = ty as usize;
            let tile_num = usize::from(vram[((uy >> 3) * 128 + (ux >> 3)) * 2]);
            vram[(tile_num * 64 + (uy & 7) * 8 + (ux & 7)) * 2 + 1]
        };

        let p1 = if bg1_mos {
            if (x as u16).is_multiple_of(mosaic_size) {
                held_bg1_pixel = pixel;
            }
            held_bg1_pixel
        } else {
            pixel
        };

        if p1 != 0 && (bg1_main || bg1_sub) {
            let bgr555 = if direct_color {
                direct_color_bgr555(p1, 0)
            } else {
                cgram[usize::from(p1)]
            };
            // Mode 7 BG1 sits at priority 6 (between OBJ1=7 and OBJ0=5).
            let cand = ScreenPixel {
                bgr555,
                layer: LayerId::Bg1,
                priority: 6,
                math_eligible: true,
            };
            if bg1_main
                && !(bg1_mw && (window_mask[x] & 0x01) != 0)
                && cand.priority > main_buf[x].priority
            {
                main_buf[x] = cand;
            }
            if bg1_sub
                && !(bg1_sw && (window_mask[x] & 0x01) != 0)
                && cand.priority > sub_buf[x].priority
            {
                sub_buf[x] = cand;
            }
        }

        if bg2_main || bg2_sub {
            let p2 = if bg2_mos {
                if (x as u16).is_multiple_of(mosaic_size) {
                    held_bg2_pixel = pixel;
                }
                held_bg2_pixel
            } else {
                pixel
            };
            let color7 = p2 & 0x7F;
            if color7 != 0 {
                // Mode 7 EXTBG: bit 7 selects priority (high=8 between OBJ2/OBJ1, low=4 below OBJ0).
                let prio = if (p2 & 0x80) != 0 { 8 } else { 4 };
                let cand = ScreenPixel {
                    bgr555: cgram[usize::from(color7)],
                    layer: LayerId::Bg2,
                    priority: prio,
                    math_eligible: true,
                };
                if bg2_main
                    && !(bg2_mw && (window_mask[x] & 0x02) != 0)
                    && cand.priority > main_buf[x].priority
                {
                    main_buf[x] = cand;
                }
                if bg2_sub
                    && !(bg2_sw && (window_mask[x] & 0x02) != 0)
                    && cand.priority > sub_buf[x].priority
                {
                    sub_buf[x] = cand;
                }
            }
        }
    }
}

/// Applies SNES Color Math (`$2130` `CGWSEL`, `$2131` `CGADSUB`, `$2132` `COLDATA`) + master brightness.
#[inline(always)]
fn apply_color_math(
    regs: &PpuRegs,
    main_px: ScreenPixel,
    sub_px: ScreenPixel,
    in_color_win: bool,
) -> [u8; 4] {
    let clip_mode = (regs.cgwsel >> 6) & 0x03;
    let clip_to_black = match clip_mode {
        0 => false,
        1 => !in_color_win,
        2 => in_color_win,
        _ => true,
    };

    let prevent_mode = (regs.cgwsel >> 4) & 0x03;
    let prevent_math = match prevent_mode {
        0 => false,
        1 => !in_color_win,
        2 => in_color_win,
        _ => true,
    };

    let (mr, mg, mb) = if clip_to_black {
        (0u8, 0u8, 0u8)
    } else {
        (
            (main_px.bgr555 & 0x1F) as u8,
            ((main_px.bgr555 >> 5) & 0x1F) as u8,
            ((main_px.bgr555 >> 10) & 0x1F) as u8,
        )
    };

    let layer_math_enabled = (regs.cgadsub & (1u8 << (main_px.layer as u8))) != 0;
    let do_math = !prevent_math && main_px.math_eligible && layer_math_enabled;

    if !do_math {
        return rgb5_to_rgba(mr, mg, mb, regs.brightness());
    }

    let add_sub = regs.add_subscreen();
    let sub_is_backdrop = sub_px.layer == LayerId::Backdrop;
    let (sr, sg, sb, use_half) = if add_sub && !sub_is_backdrop {
        (
            (sub_px.bgr555 & 0x1F) as u8,
            ((sub_px.bgr555 >> 5) & 0x1F) as u8,
            ((sub_px.bgr555 >> 10) & 0x1F) as u8,
            regs.color_math_half() && !clip_to_black,
        )
    } else {
        // When `add_subscreen` is enabled and sub-screen falls through to backdrop, fixed color
        // is used WITHOUT halving (exact S-PPU2 hardware rule).
        (
            regs.fixed_r,
            regs.fixed_g,
            regs.fixed_b,
            regs.color_math_half() && !clip_to_black && !add_sub,
        )
    };

    let combine = |m: u8, s: u8| -> u8 {
        if regs.color_math_sub() {
            let diff = m.saturating_sub(s);
            if use_half {
                diff >> 1
            } else {
                diff
            }
        } else {
            let sum = m + s;
            if use_half {
                (sum >> 1).min(31)
            } else {
                sum.min(31)
            }
        }
    };

    rgb5_to_rgba(
        combine(mr, sr),
        combine(mg, sg),
        combine(mb, sb),
        regs.brightness(),
    )
}

/// Renders one visible SNES scanline (`line` in `1..=239`) into `dst_rgba` (at least `512 * 4` bytes).
///
/// Returns `true` if this scanline emitted Hi-Res (`512px`) pixels (Modes 5/6 or Pseudo-HiRes),
/// or `false` if it emitted standard `256px` pixels (written into `dst_rgba[0..256 * 4]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_scanline(
    regs: &mut PpuRegs,
    vram: &[u8],
    cgram: &[u16; 256],
    oam: &[u8; 544],
    tile_cache: &mut TileCache,
    line: u16,
    layer_debug_mask: u8,
    video_opts: SnesVideoOptions,
    dst_rgba: &mut [u8],
) -> bool {
    let mode = regs.bg_mode();
    let is_hires_mode = mode == 5 || mode == 6;
    let is_pseudo_hires = !is_hires_mode && regs.pseudo_hires();
    let emit_512 = is_hires_mode || is_pseudo_hires;

    // Forced blank outputs pure black.
    if regs.forced_blank() {
        let px_count = if emit_512 { 512 } else { 256 };
        for px in dst_rgba[..px_count * 4].chunks_exact_mut(4) {
            px.copy_from_slice(&[0, 0, 0, 0xFF]);
        }
        return emit_512;
    }

    let backdrop_bgr = cgram[0];
    let mut main_buf = [ScreenPixel::backdrop(backdrop_bgr); 256];
    let mut sub_buf = [ScreenPixel::backdrop(backdrop_bgr); 256];

    let mut window_mask = [0u8; 256];
    compute_window_masks(regs, &mut window_mask);

    // Evaluate sprites (always up to 128 OAM entries; sets STAT77 Range/Time Over regardless of TM/TS).
    let mut obj_line = [ObjPixel::default(); 256];
    evaluate_sprites(regs, vram, oam, tile_cache, line, &mut obj_line);

    // Priority values per mode (larger number = closer to viewer):
    // Mode 0: OBJ3(13) > BG1.1(12) > BG2.1(11) > OBJ2(10) > BG1.0(9) > BG2.0(8) > OBJ1(7) > BG3.1(6) > BG4.1(5) > OBJ0(4) > BG3.0(3) > BG4.0(2) > Backdrop(0)
    // Mode 1 (bg3_prio=0): OBJ3(13) > BG1.1(12) > BG2.1(11) > OBJ2(10) > BG1.0(9) > BG2.0(8) > OBJ1(7) > BG3.1(6) > OBJ0(4) > BG3.0(3) > Backdrop(0)
    // Mode 1 (bg3_prio=1): BG3.1(14) > OBJ3(13) > BG1.1(12) > BG2.1(11) > OBJ2(10) > BG1.0(9) > BG2.0(8) > OBJ1(7) > OBJ0(4) > BG3.0(3) > Backdrop(0)
    // Modes 2..=7: OBJ3(11) > BG1.1(10) > OBJ2(9) > BG2.1(8) > OBJ1(7) > BG1.0(6) > OBJ0(5) > BG2.0(4) > Backdrop(0)
    let obj_prios: [u8; 4] = match mode {
        0 | 1 => [4, 7, 10, 13],
        _ => [5, 7, 9, 11],
    };

    // Composite OBJ layer onto main & sub screens if enabled in TM/TS and debug mask.
    let obj_debug = (layer_debug_mask & 0x10) != 0;
    let obj_main = obj_debug && (regs.tm & 0x10) != 0;
    let obj_sub = obj_debug && (regs.ts & 0x10) != 0;
    if obj_main || obj_sub {
        let obj_mw = (regs.tmw & 0x10) != 0;
        let obj_sw = (regs.tsw & 0x10) != 0;
        for x in 0..256usize {
            let op = obj_line[x];
            if op.color_idx == 0 {
                continue;
            }
            let cand = ScreenPixel {
                bgr555: cgram[usize::from(op.color_idx)],
                layer: LayerId::Obj,
                priority: obj_prios[usize::from(op.priority & 3)],
                math_eligible: op.math_eligible,
            };
            if obj_main
                && !(obj_mw && (window_mask[x] & 0x10) != 0)
                && cand.priority > main_buf[x].priority
            {
                main_buf[x] = cand;
            }
            if obj_sub
                && !(obj_sw && (window_mask[x] & 0x10) != 0)
                && cand.priority > sub_buf[x].priority
            {
                sub_buf[x] = cand;
            }
        }
    }

    // Helper closure-style macro/invocation via local helper to check TM/TS + debug mask.
    let bg_active = |bg: usize| -> (bool, bool) {
        let bit = 1u8 << bg;
        if (layer_debug_mask & bit) == 0 {
            return (false, false);
        }
        ((regs.tm & bit) != 0, (regs.ts & bit) != 0)
    };

    // Composite Background layers for the active BG mode (0..=7).
    match mode {
        0 => {
            let specs = [(0, 9u8, 12u8), (1, 8u8, 11u8), (2, 3u8, 6u8), (3, 2u8, 5u8)];
            for (bg, plo, phi) in specs {
                let (m, s) = bg_active(bg);
                if m || s {
                    render_bg_standard(
                        regs,
                        vram,
                        cgram,
                        tile_cache,
                        bg,
                        Bpp::Two,
                        line,
                        plo,
                        phi,
                        false,
                        false,
                        false,
                        &window_mask,
                        m,
                        s,
                        &mut main_buf,
                        &mut sub_buf,
                    );
                }
            }
        }
        1 => {
            let (m0, s0) = bg_active(0);
            if m0 || s0 {
                render_bg_standard(
                    regs,
                    vram,
                    cgram,
                    tile_cache,
                    0,
                    Bpp::Four,
                    line,
                    9,
                    12,
                    false,
                    false,
                    false,
                    &window_mask,
                    m0,
                    s0,
                    &mut main_buf,
                    &mut sub_buf,
                );
            }
            let (m1, s1) = bg_active(1);
            if m1 || s1 {
                render_bg_standard(
                    regs,
                    vram,
                    cgram,
                    tile_cache,
                    1,
                    Bpp::Four,
                    line,
                    8,
                    11,
                    false,
                    false,
                    false,
                    &window_mask,
                    m1,
                    s1,
                    &mut main_buf,
                    &mut sub_buf,
                );
            }
            let (m2, s2) = bg_active(2);
            if m2 || s2 {
                let bg3_hi = if regs.bg3_priority() { 14 } else { 6 };
                render_bg_standard(
                    regs,
                    vram,
                    cgram,
                    tile_cache,
                    2,
                    Bpp::Two,
                    line,
                    3,
                    bg3_hi,
                    false,
                    false,
                    false,
                    &window_mask,
                    m2,
                    s2,
                    &mut main_buf,
                    &mut sub_buf,
                );
            }
        }
        2 => {
            let (m0, s0) = bg_active(0);
            if m0 || s0 {
                render_bg_standard(
                    regs,
                    vram,
                    cgram,
                    tile_cache,
                    0,
                    Bpp::Four,
                    line,
                    6,
                    10,
                    true,
                    false,
                    false,
                    &window_mask,
                    m0,
                    s0,
                    &mut main_buf,
                    &mut sub_buf,
                );
            }
            let (m1, s1) = bg_active(1);
            if m1 || s1 {
                render_bg_standard(
                    regs,
                    vram,
                    cgram,
                    tile_cache,
                    1,
                    Bpp::Four,
                    line,
                    4,
                    8,
                    true,
                    false,
                    false,
                    &window_mask,
                    m1,
                    s1,
                    &mut main_buf,
                    &mut sub_buf,
                );
            }
        }
        3 => {
            let (m0, s0) = bg_active(0);
            if m0 || s0 {
                render_bg_standard(
                    regs,
                    vram,
                    cgram,
                    tile_cache,
                    0,
                    Bpp::Eight,
                    line,
                    6,
                    10,
                    false,
                    false,
                    true,
                    &window_mask,
                    m0,
                    s0,
                    &mut main_buf,
                    &mut sub_buf,
                );
            }
            let (m1, s1) = bg_active(1);
            if m1 || s1 {
                render_bg_standard(
                    regs,
                    vram,
                    cgram,
                    tile_cache,
                    1,
                    Bpp::Four,
                    line,
                    4,
                    8,
                    false,
                    false,
                    false,
                    &window_mask,
                    m1,
                    s1,
                    &mut main_buf,
                    &mut sub_buf,
                );
            }
        }
        4 => {
            let (m0, s0) = bg_active(0);
            if m0 || s0 {
                render_bg_standard(
                    regs,
                    vram,
                    cgram,
                    tile_cache,
                    0,
                    Bpp::Eight,
                    line,
                    6,
                    10,
                    true,
                    true,
                    true,
                    &window_mask,
                    m0,
                    s0,
                    &mut main_buf,
                    &mut sub_buf,
                );
            }
            let (m1, s1) = bg_active(1);
            if m1 || s1 {
                render_bg_standard(
                    regs,
                    vram,
                    cgram,
                    tile_cache,
                    1,
                    Bpp::Two,
                    line,
                    4,
                    8,
                    true,
                    true,
                    false,
                    &window_mask,
                    m1,
                    s1,
                    &mut main_buf,
                    &mut sub_buf,
                );
            }
        }
        5 => {
            let (m0, s0) = bg_active(0);
            if m0 || s0 {
                render_bg_hires(
                    regs,
                    vram,
                    cgram,
                    tile_cache,
                    0,
                    Bpp::Four,
                    line,
                    6,
                    10,
                    false,
                    &window_mask,
                    m0,
                    s0,
                    &mut main_buf,
                    &mut sub_buf,
                );
            }
            let (m1, s1) = bg_active(1);
            if m1 || s1 {
                render_bg_hires(
                    regs,
                    vram,
                    cgram,
                    tile_cache,
                    1,
                    Bpp::Two,
                    line,
                    4,
                    8,
                    false,
                    &window_mask,
                    m1,
                    s1,
                    &mut main_buf,
                    &mut sub_buf,
                );
            }
        }
        6 => {
            let (m0, s0) = bg_active(0);
            if m0 || s0 {
                render_bg_hires(
                    regs,
                    vram,
                    cgram,
                    tile_cache,
                    0,
                    Bpp::Four,
                    line,
                    6,
                    10,
                    true,
                    &window_mask,
                    m0,
                    s0,
                    &mut main_buf,
                    &mut sub_buf,
                );
            }
        }
        _ => {
            // Mode 7 (affine BG1 + optional EXTBG BG2)
            render_mode7(
                regs,
                vram,
                cgram,
                line,
                layer_debug_mask,
                &window_mask,
                &mut main_buf,
                &mut sub_buf,
            );
        }
    }

    // Final color composition & output emission.
    let brightness = regs.brightness();
    if emit_512 {
        let blend_pseudo = is_pseudo_hires && video_opts.pseudo_hires_blend;
        for x in 0..256usize {
            let in_color_win = (window_mask[x] & 0x20) != 0;
            let main_rgba = apply_color_math(regs, main_buf[x], sub_buf[x], in_color_win);
            let sub_rgba = if sub_buf[x].layer == LayerId::Backdrop {
                // On S-PPU2 hardware, Sub Screen backdrop is always COLDATA ($2132 fixed color).
                rgb5_to_rgba(regs.fixed_r, regs.fixed_g, regs.fixed_b, brightness)
            } else {
                bgr555_to_rgba(sub_buf[x].bgr555, brightness)
            };

            let off = x * 8;
            if blend_pseudo {
                // Horizontal 50/50 CRT blend of interleaved Sub (even) and Main (odd) pixels.
                let blended = [
                    ((u16::from(sub_rgba[0]) + u16::from(main_rgba[0])) >> 1) as u8,
                    ((u16::from(sub_rgba[1]) + u16::from(main_rgba[1])) >> 1) as u8,
                    ((u16::from(sub_rgba[2]) + u16::from(main_rgba[2])) >> 1) as u8,
                    0xFF,
                ];
                dst_rgba[off..off + 4].copy_from_slice(&blended);
                dst_rgba[off + 4..off + 8].copy_from_slice(&blended);
            } else {
                // Authentic SNES Hi-Res / Pseudo-HiRes pixel order: Sub at even (2*x), Main at odd (2*x+1).
                dst_rgba[off..off + 4].copy_from_slice(&sub_rgba);
                dst_rgba[off + 4..off + 8].copy_from_slice(&main_rgba);
            }
        }
    } else {
        for x in 0..256usize {
            let in_color_win = (window_mask[x] & 0x20) != 0;
            let rgba = apply_color_math(regs, main_buf[x], sub_buf[x], in_color_win);
            let off = x * 4;
            dst_rgba[off..off + 4].copy_from_slice(&rgba);
        }
    }

    emit_512
}
