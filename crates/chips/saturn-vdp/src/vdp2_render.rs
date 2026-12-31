// SPDX-License-Identifier: MIT
//! Sega Saturn VDP2 Layer Sampler (`NBG0`–`NBG3` Cell/Bitmap/Line-Scroll/VCSC/Zoom/Mosaic,
//! `RBG0` & `RBG1` Dual-Table 3D Rotation + Coefficient Horizon Tables), VDP1 Sprite Pixel
//! Decoder (`SPCTL` Types 0..15), and 8-Level Per-Pixel Priority / Shadow / Color Calculation /
//! Color Offset Compositor producing BOTH final SW RGBA8888 AND VDP2 Back/Front GPU Planes.

use alloc::vec;
use alloc::vec::Vec;

use crate::util::{clamp_i32, decode_saturn_rgb555, decode_saturn_rgb888, sign_extend_u32};
use crate::vdp1::Vdp1;
use crate::vdp2::{vdp2_reg, DeinterlaceMode, RotationParams, Vdp2};

/// Layer identifier for priority, color calculation, shadow, and color offset routing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LayerId {
    Nbg0 = 0,
    Nbg1 = 1,
    Nbg2 = 2,
    Nbg3 = 3,
    Rbg0 = 4,
    Back = 5,
    Sprite = 6,
    LineColor = 7,
}

/// Decoded single-pixel sample from a VDP2 background or VDP1 sprite layer.
#[derive(Copy, Clone, Debug)]
struct LayerSample {
    layer: LayerId,
    rgb: [u8; 3],
    priority: u8,
    cc_ratio: u8,
    cc_enabled: bool,
}

/// Decoded VDP1 sprite pixel interpreted via VDP2 `SPCTL` (`SPTYPE 0..=15`, `SPCLMD`, `CRAOFB`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DecodedSpritePixel {
    pub visible: bool,
    pub is_rgb: bool,
    pub is_normal_shadow: bool,
    pub sprite_window: bool,
    pub msb_shadow: bool,
    pub rgb: [u8; 3],
    pub priority: u8,
    pub cc_ratio: u8,
    pub cc_cond_ok: bool,
}

/// Composite output produced by [`render_vdp2_composite`]:
/// - `rgba`: Complete deterministic SW RGBA8888 framebuffer (`width × height × 4`).
/// - `vdp2_back_rgba`: VDP2 layers behind/under VDP1 (`tex_mode = 2.0` base plane for GPU Pass 1).
/// - `vdp2_front_rgba`: VDP2 overlay plane (`tex_mode = 2.0`) with alpha > 0 ONLY at pixels where
///   VDP2 priority exceeds VDP1 priority (allowing crisp `1×–4×` VDP1 Virtual RTT compositing
///   sandwiched accurately between VDP2 back and front layers!).
#[derive(Clone, Debug, Default)]
pub struct SaturnCompositeOutput {
    pub width: u16,
    pub height: u16,
    pub rgba: Vec<u8>,
    pub vdp2_back_rgba: Vec<u8>,
    pub vdp2_front_rgba: Vec<u8>,
    pub has_front_overlay: bool,
}

/// Decodes a raw 16-bit VDP1 pixel using VDP2 `SPCTL`, `CRAOFB`, `PRISA..D`, `CCRSA..D`, and CRAM.
pub fn decode_sprite_pixel(vdp2: &Vdp2, raw: u16, is_8bpp: bool) -> DecodedSpritePixel {
    if raw == 0 {
        return DecodedSpritePixel::default();
    }

    let spctl = vdp2.reg(vdp2_reg::SPCTL);
    let sp_type = (spctl & 0xF) as u8;
    let sp_win_en = (spctl & 0x10) != 0;
    let sp_clmd = (spctl & 0x20) != 0; // 1 = RGB + Palette mixed
    let sp_cc_num = ((spctl >> 8) & 7) as u8;
    let sp_cc_cond = ((spctl >> 12) & 3) as u8;
    let cram_bank = (((vdp2.reg(vdp2_reg::CRAOFB) >> 4) & 7) as usize) << 8;

    // Direct RGB555 sprite pixel (16bpp mode, bit 15 = 1, SPCLMD = 1)
    if !is_8bpp && sp_clmd && (raw & 0x8000) != 0 {
        let rgba = decode_saturn_rgb555(raw, 255);
        let pri = vdp2.sprite_priority(0);
        let cc_ratio = vdp2.sprite_cc_ratio(0);
        let cc_ok = sprite_cc_condition_met(sp_cc_cond, sp_cc_num, pri, true);
        return DecodedSpritePixel {
            visible: true,
            is_rgb: true,
            is_normal_shadow: false,
            sprite_window: false,
            msb_shadow: false,
            rgb: [rgba[0], rgba[1], rgba[2]],
            priority: pri,
            cc_ratio,
            cc_cond_ok: cc_ok,
        };
    }

    // Normal Shadow code check (`0x7FFE` in 16bpp, `0xFE` in 8bpp).
    if (!is_8bpp && raw == 0x7FFE) || (is_8bpp && (raw & 0xFF) == 0xFE) {
        return DecodedSpritePixel {
            visible: false,
            is_normal_shadow: true,
            ..DecodedSpritePixel::default()
        };
    }

    let (sd_bit, pri_idx, cc_idx, col_idx): (bool, usize, usize, usize) = if is_8bpp {
        let p = (raw & 0xFF) as usize;
        match sp_type {
            8 => (false, (p >> 7) & 1, 0, p & 0x7F),
            9 => (false, (p >> 7) & 1, (p >> 6) & 1, p & 0x3F),
            10 => (false, (p >> 6) & 3, 0, p & 0x3F),
            11 => (false, 0, (p >> 6) & 3, p & 0x3F),
            12 => (false, (p >> 7) & 1, 0, p),
            13 => (false, (p >> 7) & 1, (p >> 6) & 1, p),
            14 => (false, (p >> 6) & 3, 0, p),
            15 => (false, 0, (p >> 6) & 3, p),
            _ => (false, 0, 0, p),
        }
    } else {
        let p = raw as usize;
        let bit15 = (p & 0x8000) != 0;
        match sp_type & 7 {
            0 => (false, (p >> 14) & 3, (p >> 11) & 7, p & 0x7FF),
            1 => (false, (p >> 13) & 7, (p >> 11) & 3, p & 0x7FF),
            2 => (bit15, (p >> 14) & 1, (p >> 11) & 7, p & 0x7FF),
            3 => (bit15, (p >> 13) & 3, (p >> 11) & 3, p & 0x7FF),
            4 => (bit15, (p >> 13) & 3, (p >> 10) & 7, p & 0x3FF),
            5 => (bit15, (p >> 12) & 7, (p >> 11) & 1, p & 0x7FF),
            6 => (bit15, (p >> 12) & 7, (p >> 10) & 3, p & 0x3FF),
            _ => (bit15, (p >> 12) & 7, (p >> 9) & 7, p & 0x1FF),
        }
    };

    let sprite_window = sp_win_en && sd_bit;
    let msb_shadow = !sp_win_en && sd_bit;

    // Color index 0 in palette sprite modes is transparent (unless shadow/sprite-window).
    if col_idx == 0 && !msb_shadow {
        return DecodedSpritePixel {
            visible: false,
            sprite_window,
            msb_shadow: false,
            ..DecodedSpritePixel::default()
        };
    }

    let rgba = vdp2.cram_color_rgba(cram_bank + col_idx);
    let pri = vdp2.sprite_priority(pri_idx & 7);
    let cc_ratio = vdp2.sprite_cc_ratio(cc_idx & 7);
    let cc_ok = sprite_cc_condition_met(sp_cc_cond, sp_cc_num, pri, sd_bit);

    DecodedSpritePixel {
        visible: true,
        is_rgb: false,
        is_normal_shadow: false,
        sprite_window,
        msb_shadow,
        rgb: [rgba[0], rgba[1], rgba[2]],
        priority: pri,
        cc_ratio,
        cc_cond_ok: cc_ok,
    }
}

#[inline]
fn sprite_cc_condition_met(cond: u8, num: u8, pri: u8, msb: bool) -> bool {
    match cond & 3 {
        0 => pri <= num,
        1 => pri == num,
        2 => pri >= num,
        _ => msb,
    }
}

/// Decodes a single VDP1 raw pixel (from a captured sprite texture) into RGBA8888 for GPU
/// `UploadTexture` using VDP2 `SPCTL`/`CRAOFB`/CRAM.
pub fn decode_vdp1_texel_rgba8888(vdp2: &Vdp2, raw: u16, spd: bool) -> [u8; 4] {
    if raw == 0 && !spd {
        return [0, 0, 0, 0];
    }
    if (raw & 0x8000) != 0 {
        return decode_saturn_rgb555(raw, 255);
    }
    // Palette / color-bank pixel: look up through VDP2 CRAM using sprite CRAM bank offset.
    let spctl = vdp2.reg(vdp2_reg::SPCTL);
    let sp_type = (spctl & 0x7) as u8;
    let col_mask: usize = match sp_type {
        4 | 6 => 0x3FF,
        7 => 0x1FF,
        _ => 0x7FF,
    };
    let cram_bank = (((vdp2.reg(vdp2_reg::CRAOFB) >> 4) & 7) as usize) << 8;
    let col_idx = (raw as usize) & col_mask;
    vdp2.cram_color_rgba(cram_bank + col_idx)
}

/// Precomputed per-frame state for one Normal Scroll Background (`NBG0`..`NBG3`).
struct NbgState {
    enabled: bool,
    tpon: bool,
    mosaic_en: bool,
    char_2x2: bool,
    bitmap_en: bool,
    bm_w: usize,
    bm_h: usize,
    color_mode: u8, // 0=16, 1=256, 2=2048, 3=RGB555, 4=RGB888
    bmp_pal: usize,
    pnb_1word: bool,
    cnsm: bool,
    pncn: u16,
    plsz: u8,
    mpof: u8,
    planes: [u8; 4],
    scroll_x_fp: i32,
    scroll_y_fp: i32,
    zoom_x_fp: i32,
    zoom_y_fp: i32,
    vcsc_en: bool,
    lscx_en: bool,
    lscy_en: bool,
    lzmx_en: bool,
    lss_shift: u32,
    lsta_addr: u32,
    vcsta_addr: u32,
    vcsc_stride: u32,
    vcsc_offset: u32,
    cram_offset: usize,
    priority: u8,
    cc_en: bool,
    cc_ratio: u8,
    wctl: u8,
}

impl NbgState {
    fn from_vdp2(vdp2: &Vdp2, idx: usize) -> Self {
        let bgon = vdp2.reg(vdp2_reg::BGON);
        let enabled = (bgon & (1 << idx)) != 0;
        let tpon = (bgon & (1 << (8 + idx))) != 0;
        let mosaic_en = (vdp2.reg(vdp2_reg::MZCTL) & (1 << idx)) != 0;

        let chctla = vdp2.reg(vdp2_reg::CHCTLA);
        let chctlb = vdp2.reg(vdp2_reg::CHCTLB);
        let bmpna = vdp2.reg(vdp2_reg::BMPNA);

        let (char_2x2, bitmap_en, bmsz, color_mode, bmp_pal) = match idx {
            0 => (
                (chctla & 0x0001) != 0,
                (chctla & 0x0002) != 0,
                ((chctla >> 2) & 3) as u8,
                ((chctla >> 4) & 7) as u8,
                (bmpna & 7) as usize,
            ),
            1 => (
                (chctla & 0x0100) != 0,
                (chctla & 0x0200) != 0,
                ((chctla >> 10) & 3) as u8,
                ((chctla >> 12) & 3) as u8,
                ((bmpna >> 8) & 7) as usize,
            ),
            2 => (
                (chctlb & 0x0001) != 0,
                false,
                0,
                ((chctlb >> 1) & 1) as u8,
                0,
            ),
            _ => (
                (chctlb & 0x0010) != 0,
                false,
                0,
                ((chctlb >> 5) & 1) as u8,
                0,
            ),
        };

        let (bm_w, bm_h) = match bmsz {
            0 => (512, 256),
            1 => (512, 512),
            2 => (1024, 256),
            _ => (1024, 512),
        };

        let pncn = vdp2.reg(vdp2_reg::PNCN0 + (idx as u32) * 2);
        let pnb_1word = (pncn & 0x8000) != 0;
        let cnsm = (pncn & 0x4000) != 0;

        let plsz = ((vdp2.reg(vdp2_reg::PLSZ) >> (idx * 2)) & 3) as u8;
        let mpof = ((vdp2.reg(vdp2_reg::MPOFN) >> (idx * 4)) & 7) as u8;
        let mpab = vdp2.reg(vdp2_reg::MPABN0 + (idx as u32) * 4);
        let mpcd = vdp2.reg(vdp2_reg::MPCDN0 + (idx as u32) * 4);
        let planes = [
            (mpab & 0x3F) as u8,
            ((mpab >> 8) & 0x3F) as u8,
            (mpcd & 0x3F) as u8,
            ((mpcd >> 8) & 0x3F) as u8,
        ];

        let (scroll_x_fp, scroll_y_fp, zoom_x_fp, zoom_y_fp) = match idx {
            0 => {
                let sx = (((vdp2.reg(vdp2_reg::SCXIN0) & 0x7FF) as i32) << 16)
                    | ((vdp2.reg(vdp2_reg::SCXDN0) & 0xFF00) as i32);
                let sy = (((vdp2.reg(vdp2_reg::SCYIN0) & 0x7FF) as i32) << 16)
                    | ((vdp2.reg(vdp2_reg::SCYDN0) & 0xFF00) as i32);
                let zx_raw = (((vdp2.reg(vdp2_reg::ZMXIN0) & 0x7) as i32) << 16)
                    | ((vdp2.reg(vdp2_reg::ZMXDN0) & 0xFF00) as i32);
                let zy_raw = (((vdp2.reg(vdp2_reg::ZMYIN0) & 0x7) as i32) << 16)
                    | ((vdp2.reg(vdp2_reg::ZMYDN0) & 0xFF00) as i32);
                (
                    sx,
                    sy,
                    if zx_raw == 0 { 0x1_0000 } else { zx_raw },
                    if zy_raw == 0 { 0x1_0000 } else { zy_raw },
                )
            }
            1 => {
                let sx = (((vdp2.reg(vdp2_reg::SCXIN1) & 0x7FF) as i32) << 16)
                    | ((vdp2.reg(vdp2_reg::SCXDN1) & 0xFF00) as i32);
                let sy = (((vdp2.reg(vdp2_reg::SCYIN1) & 0x7FF) as i32) << 16)
                    | ((vdp2.reg(vdp2_reg::SCYDN1) & 0xFF00) as i32);
                let zx_raw = (((vdp2.reg(vdp2_reg::ZMXIN1) & 0x7) as i32) << 16)
                    | ((vdp2.reg(vdp2_reg::ZMXDN1) & 0xFF00) as i32);
                let zy_raw = (((vdp2.reg(vdp2_reg::ZMYIN1) & 0x7) as i32) << 16)
                    | ((vdp2.reg(vdp2_reg::ZMYDN1) & 0xFF00) as i32);
                (
                    sx,
                    sy,
                    if zx_raw == 0 { 0x1_0000 } else { zx_raw },
                    if zy_raw == 0 { 0x1_0000 } else { zy_raw },
                )
            }
            2 => (
                ((vdp2.reg(vdp2_reg::SCXN2) & 0x7FF) as i32) << 16,
                ((vdp2.reg(vdp2_reg::SCYN2) & 0x7FF) as i32) << 16,
                0x1_0000,
                0x1_0000,
            ),
            _ => (
                ((vdp2.reg(vdp2_reg::SCXN3) & 0x7FF) as i32) << 16,
                ((vdp2.reg(vdp2_reg::SCYN3) & 0x7FF) as i32) << 16,
                0x1_0000,
                0x1_0000,
            ),
        };

        let scrctl = vdp2.reg(vdp2_reg::SCRCTL);
        let both_vcsc = (scrctl & 0x0001) != 0 && (scrctl & 0x0100) != 0;
        let vcsta_addr = ((((vdp2.reg(vdp2_reg::VCSTAU) & 7) as u32) << 16)
            | (vdp2.reg(vdp2_reg::VCSTAL) as u32))
            << 1;
        let (vcsc_en, lscx_en, lscy_en, lzmx_en, lss_shift, lsta_addr, vcsc_stride, vcsc_offset) =
            match idx {
                0 => {
                    let s = scrctl & 0xFF;
                    let addr = ((((vdp2.reg(vdp2_reg::LSTA0U) & 7) as u32) << 16)
                        | (vdp2.reg(vdp2_reg::LSTA0L) as u32))
                        << 1;
                    (
                        (s & 1) != 0,
                        (s & 2) != 0,
                        (s & 4) != 0,
                        (s & 8) != 0,
                        ((s >> 4) & 3) as u32,
                        addr,
                        if both_vcsc { 8 } else { 4 },
                        0,
                    )
                }
                1 => {
                    let s = (scrctl >> 8) & 0xFF;
                    let addr = ((((vdp2.reg(vdp2_reg::LSTA1U) & 7) as u32) << 16)
                        | (vdp2.reg(vdp2_reg::LSTA1L) as u32))
                        << 1;
                    (
                        (s & 1) != 0,
                        (s & 2) != 0,
                        (s & 4) != 0,
                        (s & 8) != 0,
                        ((s >> 4) & 3) as u32,
                        addr,
                        if both_vcsc { 8 } else { 4 },
                        if both_vcsc { 4 } else { 0 },
                    )
                }
                _ => (false, false, false, false, 0, 0, 4, 0),
            };

        let cram_offset = (((vdp2.reg(vdp2_reg::CRAOFA) >> (idx * 4)) & 7) as usize) << 8;
        let priority = vdp2.bg_priority(idx);
        let cc_en = (vdp2.reg(vdp2_reg::CCCTL) & (1 << idx)) != 0;
        let cc_ratio = vdp2.bg_cc_ratio(idx);
        let wctl = match idx {
            0 => (vdp2.reg(vdp2_reg::WCTLA) & 0xFF) as u8,
            1 => ((vdp2.reg(vdp2_reg::WCTLA) >> 8) & 0xFF) as u8,
            2 => (vdp2.reg(vdp2_reg::WCTLB) & 0xFF) as u8,
            _ => ((vdp2.reg(vdp2_reg::WCTLB) >> 8) & 0xFF) as u8,
        };

        Self {
            enabled,
            tpon,
            mosaic_en,
            char_2x2,
            bitmap_en,
            bm_w,
            bm_h,
            color_mode,
            bmp_pal,
            pnb_1word,
            cnsm,
            pncn,
            plsz,
            mpof,
            planes,
            scroll_x_fp,
            scroll_y_fp,
            zoom_x_fp,
            zoom_y_fp,
            vcsc_en,
            lscx_en,
            lscy_en,
            lzmx_en,
            lss_shift,
            lsta_addr,
            vcsta_addr,
            vcsc_stride,
            vcsc_offset,
            cram_offset,
            priority,
            cc_en,
            cc_ratio,
            wctl,
        }
    }

    /// Reads per-scanline `(scroll_x_fp, scroll_y_fp, zoom_x_fp)` from `LSTA` if enabled.
    fn line_params(&self, vdp2: &Vdp2, y: usize) -> (i32, i32, i32) {
        let mut sx = self.scroll_x_fp;
        let mut sy = self.scroll_y_fp.wrapping_add((y as i32).wrapping_mul(self.zoom_y_fp));
        let mut zx = self.zoom_x_fp;

        let stride_words =
            u32::from(self.lscx_en) + u32::from(self.lscy_en) + u32::from(self.lzmx_en);
        if stride_words == 0 {
            return (sx, sy, zx);
        }
        let line_idx = (y as u32) >> self.lss_shift;
        let mut off = self.lsta_addr.wrapping_add(line_idx * stride_words * 4);
        if self.lscx_en {
            let raw = vdp2.vram_read_u32(off);
            sx = (raw & 0x07FF_FF00) as i32;
            off = off.wrapping_add(4);
        }
        if self.lscy_en {
            let raw = vdp2.vram_read_u32(off);
            sy = (raw & 0x07FF_FF00) as i32;
            off = off.wrapping_add(4);
        }
        if self.lzmx_en {
            let raw = vdp2.vram_read_u32(off);
            let z = (raw & 0x0007_FF00) as i32;
            zx = if z == 0 { 0x1_0000 } else { z };
        }
        (sx, sy, zx)
    }

    /// Samples one pixel of this NBG layer at map coordinates `(mx, my)` (non-negative wrapped).
    fn sample_map(&self, vdp2: &Vdp2, mx_i: i32, my_i: i32) -> Option<[u8; 3]> {
        if self.bitmap_en {
            let bx = mx_i.rem_euclid(self.bm_w as i32) as usize;
            let by = my_i.rem_euclid(self.bm_h as i32) as usize;
            let base = ((self.mpof & 3) as u32) << 17; // 128 KiB bitmap banks
            return sample_bitmap_pixel(
                vdp2,
                base,
                self.bm_w,
                bx,
                by,
                self.color_mode,
                self.bmp_pal,
                self.cram_offset,
                self.tpon,
            );
        }

        // Cell mode: 2×2 planes (A, B, C, D)
        let plane_pages_x: usize = if self.plsz == 1 || self.plsz == 3 { 2 } else { 1 };
        let plane_pages_y: usize = if self.plsz == 3 { 2 } else { 1 };
        let plane_w = plane_pages_x * 512;
        let plane_h = plane_pages_y * 512;
        let map_w = plane_w * 2;
        let map_h = plane_h * 2;

        let mx = mx_i.rem_euclid(map_w as i32) as usize;
        let my = my_i.rem_euclid(map_h as i32) as usize;
        let plane_idx = (my / plane_h) * 2 + (mx / plane_w);
        let in_plane_x = mx % plane_w;
        let in_plane_y = my % plane_h;
        let page_x = in_plane_x / 512;
        let page_y = in_plane_y / 512;
        let px = in_plane_x & 511;
        let py = in_plane_y & 511;

        let mp = self.planes[plane_idx & 3];
        sample_cell_page_pixel(
            vdp2,
            self.mpof,
            mp,
            self.plsz,
            page_x,
            page_y,
            px,
            py,
            self.char_2x2,
            self.pnb_1word,
            self.cnsm,
            self.pncn,
            self.color_mode,
            self.cram_offset,
            self.tpon,
        )
    }
}

/// Precomputed per-frame state for Rotation Background `RBG0` (dual `RA`/`RB`) or `RBG1` (`RB`).
struct RbgState {
    enabled: bool,
    is_rbg1: bool,
    tpon: bool,
    mosaic_en: bool,
    char_2x2: bool,
    bitmap_en: bool,
    bm_w: usize,
    bm_h: usize,
    color_mode: u8,
    bmp_pal: usize,
    pnb_1word: bool,
    cnsm: bool,
    pncn: u16,
    cram_offset: usize,
    priority: u8,
    cc_en: bool,
    cc_ratio: u8,
    wctl: u8,
    rpw_wctl: u8,
    rpmd: u8,
    ra_params: RotationParams,
    rb_params: RotationParams,
    ra_plsz: u8,
    ra_over: u8,
    ra_mpof: u8,
    ra_planes: [u8; 16],
    ra_kt_en: bool,
    ra_kt_16bit: bool,
    ra_kt_mode: u8,
    ra_kt_aof: u32,
    ra_ovpnr: u16,
    rb_plsz: u8,
    rb_over: u8,
    rb_mpof: u8,
    rb_planes: [u8; 16],
    rb_kt_en: bool,
    rb_kt_16bit: bool,
    rb_kt_mode: u8,
    rb_kt_aof: u32,
    rb_ovpnr: u16,
}

impl RbgState {
    fn from_vdp2(vdp2: &Vdp2, is_rbg1: bool) -> Self {
        let bgon = vdp2.reg(vdp2_reg::BGON);
        let enabled = if is_rbg1 {
            (bgon & (1 << 5)) != 0
        } else {
            (bgon & (1 << 4)) != 0
        };
        let tpon = if is_rbg1 {
            (bgon & (1 << 8)) != 0
        } else {
            (bgon & (1 << 12)) != 0
        };
        let mosaic_en = (vdp2.reg(vdp2_reg::MZCTL) & (if is_rbg1 { 1 << 0 } else { 1 << 4 })) != 0;

        // Hardware spec: RBG1 shares NBG0's character/pattern/priority/color settings and uses RB.
        let (char_2x2, bitmap_en, bmsz, color_mode, bmp_pal, pncn, cram_offset, priority, cc_en, cc_ratio, wctl) =
            if is_rbg1 {
                let chctla = vdp2.reg(vdp2_reg::CHCTLA);
                (
                    (chctla & 1) != 0,
                    false,
                    0u8,
                    ((chctla >> 4) & 7) as u8,
                    (vdp2.reg(vdp2_reg::BMPNA) & 7) as usize,
                    vdp2.reg(vdp2_reg::PNCN0),
                    ((vdp2.reg(vdp2_reg::CRAOFA) & 7) as usize) << 8,
                    vdp2.bg_priority(0),
                    (vdp2.reg(vdp2_reg::CCCTL) & 1) != 0,
                    vdp2.bg_cc_ratio(0),
                    (vdp2.reg(vdp2_reg::WCTLA) & 0xFF) as u8,
                )
            } else {
                let chctlb = vdp2.reg(vdp2_reg::CHCTLB);
                (
                    (chctlb & 0x0100) != 0,
                    (chctlb & 0x0200) != 0,
                    ((chctlb >> 10) & 1) as u8,
                    ((chctlb >> 12) & 7) as u8,
                    (vdp2.reg(vdp2_reg::BMPNB) & 7) as usize,
                    vdp2.reg(vdp2_reg::PNCR),
                    ((vdp2.reg(vdp2_reg::CRAOFB) & 7) as usize) << 8,
                    vdp2.bg_priority(4),
                    (vdp2.reg(vdp2_reg::CCCTL) & (1 << 4)) != 0,
                    vdp2.bg_cc_ratio(4),
                    (vdp2.reg(vdp2_reg::WCTLC) & 0xFF) as u8,
                )
            };

        let (bm_w, bm_h) = if bmsz == 0 { (512, 256) } else { (512, 512) };
        let plsz_reg = vdp2.reg(vdp2_reg::PLSZ);
        let mpofr = vdp2.reg(vdp2_reg::MPOFR);
        let ktctl = vdp2.reg(vdp2_reg::KTCTL);
        let ktaof = vdp2.reg(vdp2_reg::KTAOF);

        let mut ra_planes = [0u8; 16];
        let mut rb_planes = [0u8; 16];
        for i in 0..8 {
            let wa = vdp2.reg(vdp2_reg::MPABRA + (i as u32) * 2);
            ra_planes[i * 2] = (wa & 0x3F) as u8;
            ra_planes[i * 2 + 1] = ((wa >> 8) & 0x3F) as u8;
            let wb = vdp2.reg(vdp2_reg::MPABRB + (i as u32) * 2);
            rb_planes[i * 2] = (wb & 0x3F) as u8;
            rb_planes[i * 2 + 1] = ((wb >> 8) & 0x3F) as u8;
        }

        Self {
            enabled,
            is_rbg1,
            tpon,
            mosaic_en,
            char_2x2,
            bitmap_en,
            bm_w,
            bm_h,
            color_mode,
            bmp_pal,
            pnb_1word: (pncn & 0x8000) != 0,
            cnsm: (pncn & 0x4000) != 0,
            pncn,
            cram_offset,
            priority,
            cc_en,
            cc_ratio,
            wctl,
            rpw_wctl: (vdp2.reg(vdp2_reg::WCTLD) & 0xFF) as u8,
            rpmd: (vdp2.reg(vdp2_reg::RPMD) & 3) as u8,
            ra_params: vdp2.read_rotation_params(false),
            rb_params: vdp2.read_rotation_params(true),
            ra_plsz: ((plsz_reg >> 8) & 3) as u8,
            ra_over: ((plsz_reg >> 10) & 3) as u8,
            ra_mpof: (mpofr & 7) as u8,
            ra_planes,
            ra_kt_en: (ktctl & 1) != 0,
            ra_kt_16bit: (ktctl & 2) != 0,
            ra_kt_mode: ((ktctl >> 2) & 3) as u8,
            ra_kt_aof: ((ktaof & 7) as u32) << 16,
            ra_ovpnr: vdp2.reg(vdp2_reg::OVPNRA),
            rb_plsz: ((plsz_reg >> 12) & 3) as u8,
            rb_over: ((plsz_reg >> 14) & 3) as u8,
            rb_mpof: ((mpofr >> 4) & 7) as u8,
            rb_planes,
            rb_kt_en: (ktctl & (1 << 8)) != 0,
            rb_kt_16bit: (ktctl & (1 << 9)) != 0,
            rb_kt_mode: ((ktctl >> 10) & 3) as u8,
            rb_kt_aof: (((ktaof >> 8) & 7) as u32) << 16,
            rb_ovpnr: vdp2.reg(vdp2_reg::OVPNRB),
        }
    }

    /// Samples one pixel of `RBG0`/`RBG1` at screen pixel `(sx, sy)` honoring dual parameter tables
    /// `RA`/`RB`, coefficient tables (horizon cutoff / perspective scaling), and `RPMD`.
    fn sample_pixel(
        &self,
        vdp2: &Vdp2,
        sx: usize,
        sy: usize,
        w0_span: Option<(i32, i32)>,
        w1_span: Option<(i32, i32)>,
        in_sw: bool,
    ) -> Option<[u8; 3]> {
        let use_b = if self.is_rbg1 {
            true
        } else {
            match self.rpmd {
                0 => false,
                1 => true,
                2 => {
                    // Switch by RA coefficient transparent bit: if RA coeff is transparent, fall back to RB.
                    let (_, trans) = self.eval_coeff(vdp2, false, sx, sy);
                    trans
                }
                _ => {
                    // Switch by Rotation Parameter Window (`WCTLD` low byte)
                    !Vdp2::eval_window_ctrl(self.rpw_wctl, sx as i32, w0_span, w1_span, in_sw)
                }
            }
        };

        self.sample_with_param(vdp2, use_b, sx, sy)
    }

    /// Reads the coefficient value `(k, is_transparent)` for `RA` (`use_b=false`) or `RB` (`use_b=true`).
    fn eval_coeff(&self, vdp2: &Vdp2, use_b: bool, sx: usize, sy: usize) -> (Option<f32>, bool) {
        let (kt_en, kt_16, kt_aof, p) = if use_b {
            (self.rb_kt_en, self.rb_kt_16bit, self.rb_kt_aof, &self.rb_params)
        } else {
            (self.ra_kt_en, self.ra_kt_16bit, self.ra_kt_aof, &self.ra_params)
        };
        if !kt_en {
            return (None, false);
        }
        let ka = p.kast + p.dkast * (sy as f32) + p.dkax * (sx as f32);
        let idx = ka as i32;
        if idx < 0 {
            return (None, true);
        }
        if kt_16 {
            let addr = kt_aof.wrapping_add((idx as u32) * 2);
            let raw = vdp2.vram_read_u16(addr);
            if (raw & 0x8000) != 0 {
                return (None, true);
            }
            // Signed 5.10 fixed point (15 bits: bits 14..0)
            let k = sign_extend_u32((raw & 0x7FFF) as u32, 15) as f32 / 1024.0;
            (Some(k), false)
        } else {
            let addr = kt_aof.wrapping_add((idx as u32) * 4);
            let raw = vdp2.vram_read_u32(addr);
            if (raw & 0x8000_0000) != 0 {
                return (None, true);
            }
            // Signed 8.16 fixed point (24 bits: bits 23..0)
            let k = sign_extend_u32(raw & 0x00FF_FFFF, 24) as f32 / 65536.0;
            (Some(k), false)
        }
    }

    fn sample_with_param(&self, vdp2: &Vdp2, use_b: bool, sx: usize, sy: usize) -> Option<[u8; 3]> {
        let (p, plsz, over_mode, mpof, planes, kt_mode, ovpnr) = if use_b {
            (
                &self.rb_params,
                self.rb_plsz,
                self.rb_over,
                self.rb_mpof,
                &self.rb_planes,
                self.rb_kt_mode,
                self.rb_ovpnr,
            )
        } else {
            (
                &self.ra_params,
                self.ra_plsz,
                self.ra_over,
                self.ra_mpof,
                &self.ra_planes,
                self.ra_kt_mode,
                self.ra_ovpnr,
            )
        };

        let (coeff_val, coeff_trans) = self.eval_coeff(vdp2, use_b, sx, sy);
        if coeff_trans {
            return None;
        }

        let fx = sx as f32;
        let fy = sy as f32;
        let xs = p.xst + p.dxst * fy + p.dx * fx;
        let ys = p.yst + p.dyst * fy + p.dy * fx;
        let zs = p.zst;

        let mut xp = p.mat_a * (p.px - p.cx)
            + p.mat_b * (p.py - p.cy)
            + p.mat_c * (p.pz - p.cz)
            + p.cx
            + p.mx;
        let yp = p.mat_d * (p.px - p.cx)
            + p.mat_e * (p.py - p.cy)
            + p.mat_f * (p.pz - p.cz)
            + p.cy
            + p.my;

        let xsp = p.mat_a * (xs - p.px) + p.mat_b * (ys - p.py) + p.mat_c * (zs - p.pz);
        let ysp = p.mat_d * (xs - p.px) + p.mat_e * (ys - p.py) + p.mat_f * (zs - p.pz);

        let mut kx = p.kx;
        let mut ky = p.ky;
        if let Some(k) = coeff_val {
            match kt_mode {
                0 => {
                    kx = k;
                    ky = k;
                }
                1 => kx = k,
                2 => ky = k,
                _ => xp = k,
            }
        }

        let map_x_f = kx * xsp + xp;
        let map_y_f = ky * ysp + yp;
        if !map_x_f.is_finite() || !map_y_f.is_finite() {
            return None;
        }
        let mx_i = floor_to_i32(map_x_f);
        let my_i = floor_to_i32(map_y_f);

        if self.bitmap_en {
            let out_of_bounds =
                mx_i < 0 || my_i < 0 || mx_i >= self.bm_w as i32 || my_i >= self.bm_h as i32;
            if out_of_bounds && over_mode >= 2 {
                return None;
            }
            let bx = mx_i.rem_euclid(self.bm_w as i32) as usize;
            let by = my_i.rem_euclid(self.bm_h as i32) as usize;
            let base = ((mpof & 3) as u32) << 17;
            return sample_bitmap_pixel(
                vdp2,
                base,
                self.bm_w,
                bx,
                by,
                self.color_mode,
                self.bmp_pal,
                self.cram_offset,
                self.tpon,
            );
        }

        // Cell mode: 4×4 planes (A..P)
        let plane_pages_x: usize = if plsz == 1 || plsz == 3 { 2 } else { 1 };
        let plane_pages_y: usize = if plsz == 3 { 2 } else { 1 };
        let plane_w = plane_pages_x * 512;
        let plane_h = plane_pages_y * 512;
        let total_w = plane_w * 4;
        let total_h = plane_h * 4;

        let out_of_area = match over_mode {
            0 => false,
            3 => mx_i < 0 || my_i < 0 || mx_i >= 512 || my_i >= 512,
            _ => mx_i < 0 || my_i < 0 || mx_i >= total_w as i32 || my_i >= total_h as i32,
        };

        if out_of_area {
            match over_mode {
                1 => {
                    // Repeat single specified character from OVPNRA/B
                    let cell_size = if self.char_2x2 { 16 } else { 8 };
                    let cx = mx_i.rem_euclid(cell_size) as usize;
                    let cy = my_i.rem_euclid(cell_size) as usize;
                    return sample_character_from_pattern1(
                        vdp2,
                        ovpnr,
                        self.cnsm,
                        self.pncn,
                        self.char_2x2,
                        cx,
                        cy,
                        self.color_mode,
                        self.cram_offset,
                        self.tpon,
                    );
                }
                2 | 3 => return None,
                _ => {}
            }
        }

        let mx = mx_i.rem_euclid(total_w as i32) as usize;
        let my = my_i.rem_euclid(total_h as i32) as usize;
        let plane_idx = (my / plane_h) * 4 + (mx / plane_w);
        let in_plane_x = mx % plane_w;
        let in_plane_y = my % plane_h;
        let page_x = in_plane_x / 512;
        let page_y = in_plane_y / 512;
        let px = in_plane_x & 511;
        let py = in_plane_y & 511;

        sample_cell_page_pixel(
            vdp2,
            mpof,
            planes[plane_idx & 15],
            plsz,
            page_x,
            page_y,
            px,
            py,
            self.char_2x2,
            self.pnb_1word,
            self.cnsm,
            self.pncn,
            self.color_mode,
            self.cram_offset,
            self.tpon,
        )
    }
}

#[inline]
fn floor_to_i32(x: f32) -> i32 {
    let i = x as i32;
    if (i as f32) > x {
        i - 1
    } else {
        i
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_bitmap_pixel(
    vdp2: &Vdp2,
    base: u32,
    bm_w: usize,
    bx: usize,
    by: usize,
    color_mode: u8,
    bmp_pal: usize,
    cram_offset: usize,
    tpon: bool,
) -> Option<[u8; 3]> {
    let pixel_idx = by * bm_w + bx;
    match color_mode {
        0 => {
            // 16 colors (4bpp)
            let b = vdp2.vram_read_u8(base.wrapping_add((pixel_idx >> 1) as u32));
            let nib = if (pixel_idx & 1) == 0 { b >> 4 } else { b & 0xF } as usize;
            if nib == 0 && !tpon {
                return None;
            }
            let c = vdp2.cram_color_rgba(cram_offset + (bmp_pal << 4) + nib);
            Some([c[0], c[1], c[2]])
        }
        1 => {
            // 256 colors (8bpp)
            let idx = vdp2.vram_read_u8(base.wrapping_add(pixel_idx as u32)) as usize;
            if idx == 0 && !tpon {
                return None;
            }
            let c = vdp2.cram_color_rgba(cram_offset + (bmp_pal << 8) + idx);
            Some([c[0], c[1], c[2]])
        }
        2 => {
            // 2048 colors (16bpp palette)
            let word = vdp2.vram_read_u16(base.wrapping_add((pixel_idx * 2) as u32));
            let idx = (word & 0x7FF) as usize;
            if idx == 0 && !tpon {
                return None;
            }
            let c = vdp2.cram_color_rgba(cram_offset + idx);
            Some([c[0], c[1], c[2]])
        }
        3 => {
            // 32768 colors (RGB555)
            let word = vdp2.vram_read_u16(base.wrapping_add((pixel_idx * 2) as u32));
            if (word & 0x8000) == 0 && !tpon {
                return None;
            }
            let c = decode_saturn_rgb555(word, 255);
            Some([c[0], c[1], c[2]])
        }
        _ => {
            // 16.77M colors (RGB888)
            let word = vdp2.vram_read_u32(base.wrapping_add((pixel_idx * 4) as u32));
            if (word & 0x8000_0000) == 0 && !tpon {
                return None;
            }
            let c = decode_saturn_rgb888(word, 255);
            Some([c[0], c[1], c[2]])
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_cell_page_pixel(
    vdp2: &Vdp2,
    mpof: u8,
    mp: u8,
    plsz: u8,
    page_x: usize,
    page_y: usize,
    px: usize,
    py: usize,
    char_2x2: bool,
    pnb_1word: bool,
    cnsm: bool,
    pncn: u16,
    color_mode: u8,
    cram_offset: usize,
    tpon: bool,
) -> Option<[u8; 3]> {
    let page_shift: u32 = match (char_2x2, pnb_1word) {
        (true, true) => 11,   // 2 KiB
        (true, false) => 12,  // 4 KiB
        (false, true) => 13,  // 8 KiB
        (false, false) => 14, // 16 KiB
    };
    let plane_num: u32 = match plsz {
        1 => (((mpof as u32) << 6) | ((mp as u32) & !1)) | (page_x as u32),
        3 => (((mpof as u32) << 6) | ((mp as u32) & !3)) | (((page_y as u32) << 1) | (page_x as u32)),
        _ => ((mpof as u32) << 6) | (mp as u32),
    };
    let page_base = (plane_num << page_shift) & 0x7_FFFF;

    let (cols, cell_shift) = if char_2x2 { (32usize, 4usize) } else { (64usize, 3usize) };
    let tile_x = px >> cell_shift;
    let tile_y = py >> cell_shift;
    let cell_idx = tile_y * cols + tile_x;
    let local_x = px & ((1 << cell_shift) - 1);
    let local_y = py & ((1 << cell_shift) - 1);

    if pnb_1word {
        let w0 = vdp2.vram_read_u16(page_base.wrapping_add((cell_idx * 2) as u32));
        sample_character_from_pattern1(
            vdp2,
            w0,
            cnsm,
            pncn,
            char_2x2,
            local_x,
            local_y,
            color_mode,
            cram_offset,
            tpon,
        )
    } else {
        let off = page_base.wrapping_add((cell_idx * 4) as u32);
        let w0 = vdp2.vram_read_u16(off);
        let w1 = vdp2.vram_read_u16(off.wrapping_add(2));
        let v_flip = (w0 & 0x8000) != 0;
        let h_flip = (w0 & 0x4000) != 0;
        let palette = (w0 & 0x7F) as usize;
        let char_num = (w1 & 0x7FFF) as u32;
        sample_character_pixels(
            vdp2,
            char_num << 5,
            palette,
            h_flip,
            v_flip,
            char_2x2,
            local_x,
            local_y,
            color_mode,
            cram_offset,
            tpon,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_character_from_pattern1(
    vdp2: &Vdp2,
    w0: u16,
    cnsm: bool,
    pncn: u16,
    char_2x2: bool,
    local_x: usize,
    local_y: usize,
    color_mode: u8,
    cram_offset: usize,
    tpon: bool,
) -> Option<[u8; 3]> {
    let scn = (pncn & 0x1F) as u32;
    let splt = ((pncn >> 5) & 7) as usize;
    let (h_flip, v_flip, char_num) = if !cnsm {
        let hf = (w0 & 0x0400) != 0;
        let vf = (w0 & 0x0800) != 0;
        let raw_c = (w0 & 0x03FF) as u32;
        let cn = if char_2x2 {
            ((scn & 0x1C) << 10) | (raw_c << 2) | (scn & 3)
        } else {
            (scn << 10) | raw_c
        };
        (hf, vf, cn)
    } else {
        let raw_c = (w0 & 0x0FFF) as u32;
        let cn = if char_2x2 {
            ((scn & 0x10) << 10) | (raw_c << 2) | (scn & 3)
        } else {
            ((scn & 0x1C) << 10) | raw_c
        };
        (false, false, cn)
    };
    let pal_lo = ((w0 >> 12) & 0xF) as usize;
    let palette = if color_mode == 0 {
        (splt << 4) | pal_lo
    } else {
        (pal_lo & 7) << 4
    };
    sample_character_pixels(
        vdp2,
        char_num << 5,
        palette,
        h_flip,
        v_flip,
        char_2x2,
        local_x,
        local_y,
        color_mode,
        cram_offset,
        tpon,
    )
}

#[allow(clippy::too_many_arguments)]
fn sample_character_pixels(
    vdp2: &Vdp2,
    char_base: u32,
    palette: usize,
    h_flip: bool,
    v_flip: bool,
    char_2x2: bool,
    local_x: usize,
    local_y: usize,
    color_mode: u8,
    cram_offset: usize,
    tpon: bool,
) -> Option<[u8; 3]> {
    let dim = if char_2x2 { 16 } else { 8 };
    let fx = if h_flip { dim - 1 - local_x } else { local_x };
    let fy = if v_flip { dim - 1 - local_y } else { local_y };
    let cell_bytes: u32 = match color_mode {
        0 => 32,
        1 => 64,
        2 | 3 => 128,
        _ => 256,
    };
    let sub_cell = if char_2x2 {
        ((fy >> 3) * 2 + (fx >> 3)) as u32
    } else {
        0
    };
    let cx = fx & 7;
    let cy = fy & 7;
    let sub_base = char_base.wrapping_add(sub_cell * cell_bytes);

    match color_mode {
        0 => {
            let b = vdp2.vram_read_u8(sub_base.wrapping_add((cy * 4 + (cx >> 1)) as u32));
            let nib = if (cx & 1) == 0 { b >> 4 } else { b & 0xF } as usize;
            if nib == 0 && !tpon {
                return None;
            }
            let c = vdp2.cram_color_rgba(cram_offset + (palette << 4) + nib);
            Some([c[0], c[1], c[2]])
        }
        1 => {
            let idx = vdp2.vram_read_u8(sub_base.wrapping_add((cy * 8 + cx) as u32)) as usize;
            if idx == 0 && !tpon {
                return None;
            }
            let pal_bank = (palette & 0x70) << 4;
            let c = vdp2.cram_color_rgba(cram_offset + pal_bank + idx);
            Some([c[0], c[1], c[2]])
        }
        2 => {
            let word = vdp2.vram_read_u16(sub_base.wrapping_add(((cy * 8 + cx) * 2) as u32));
            let idx = (word & 0x7FF) as usize;
            if idx == 0 && !tpon {
                return None;
            }
            let c = vdp2.cram_color_rgba(cram_offset + idx);
            Some([c[0], c[1], c[2]])
        }
        3 => {
            let word = vdp2.vram_read_u16(sub_base.wrapping_add(((cy * 8 + cx) * 2) as u32));
            if (word & 0x8000) == 0 && !tpon {
                return None;
            }
            let c = decode_saturn_rgb555(word, 255);
            Some([c[0], c[1], c[2]])
        }
        _ => {
            let word = vdp2.vram_read_u32(sub_base.wrapping_add(((cy * 8 + cx) * 4) as u32));
            if (word & 0x8000_0000) == 0 && !tpon {
                return None;
            }
            let c = decode_saturn_rgb888(word, 255);
            Some([c[0], c[1], c[2]])
        }
    }
}

/// Renders the complete VDP2 + VDP1 composite frame (8-level priority mixer, windows, shadows,
/// Color Calculation ratio/additive, Color Offset, and Bob/Weave deinterlace) into both the
/// final SW RGBA8888 framebuffer and the split VDP2 back/front GPU planes.
pub fn render_vdp2_composite(
    vdp2: &mut Vdp2,
    vdp1: &Vdp1,
    deinterlace: DeinterlaceMode,
    use_draw_fb_fallback: bool,
) -> SaturnCompositeOutput {
    let (width, height) = vdp2.display_dimensions();
    let w = width as usize;
    let h = height as usize;
    let pixel_count = w * h;

    let mut out = SaturnCompositeOutput {
        width,
        height,
        rgba: vec![0u8; pixel_count * 4],
        vdp2_back_rgba: vec![0u8; pixel_count * 4],
        vdp2_front_rgba: vec![0u8; pixel_count * 4],
        has_front_overlay: false,
    };

    if !vdp2.display_enabled() {
        let bdclmd = (vdp2.reg(vdp2_reg::TVMD) & 0x0100) != 0;
        for y in 0..h {
            let col = if bdclmd {
                vdp2.back_screen_color(y)
            } else {
                [0, 0, 0, 255]
            };
            for x in 0..w {
                let off = (y * w + x) * 4;
                out.rgba[off..off + 4].copy_from_slice(&col);
                out.vdp2_back_rgba[off..off + 4].copy_from_slice(&col);
            }
        }
        return out;
    }

    let nbg = [
        NbgState::from_vdp2(vdp2, 0),
        NbgState::from_vdp2(vdp2, 1),
        NbgState::from_vdp2(vdp2, 2),
        NbgState::from_vdp2(vdp2, 3),
    ];
    let rbg0 = RbgState::from_vdp2(vdp2, false);
    let rbg1 = RbgState::from_vdp2(vdp2, true);

    let mzctl = vdp2.reg(vdp2_reg::MZCTL);
    let mz_h = (((mzctl >> 8) & 0xF) as usize) + 1;
    let mz_v = (((mzctl >> 12) & 0xF) as usize) + 1;

    let sp_wctl = ((vdp2.reg(vdp2_reg::WCTLC) >> 8) & 0xFF) as u8;
    let cc_wctl = ((vdp2.reg(vdp2_reg::WCTLD) >> 8) & 0xFF) as u8;
    let ccctl = vdp2.reg(vdp2_reg::CCCTL);
    let cc_additive = (ccctl & 0x0100) != 0;
    let cc_second_ratio = (ccctl & 0x1000) != 0;
    let sp_cc_global = (ccctl & (1 << 6)) != 0;
    let lnclen = vdp2.reg(vdp2_reg::LNCLEN);
    let sdctl = vdp2.reg(vdp2_reg::SDCTL);
    let tpsdyl = (sdctl & 0x0100) != 0;
    let is_8bpp = vdp1.regs.is_8bpp();
    let dbl_interlace = vdp2.is_double_interlace();
    let odd_field = vdp2.odd_field;

    // Prepare Weave buffer if double-density interlaced in Weave mode.
    if dbl_interlace && deinterlace == DeinterlaceMode::Weave && vdp2.weave_dims != (width, height) {
        vdp2.weave_buf = vec![0u8; pixel_count * 4];
        vdp2.weave_dims = (width, height);
    }

    for y in 0..h {
        // In Bob deinterlace mode during double-density interlace, map alternate scanlines to active field.
        let field_y = if dbl_interlace && deinterlace == DeinterlaceMode::Bob {
            let base_y = y & !1;
            if odd_field {
                (base_y + 1).min(h - 1)
            } else {
                base_y
            }
        } else {
            y
        };

        // In Weave mode during double-density interlace, reuse previous field's opposite parity lines
        // once populated, updating the active field's parity lines cleanly.
        if dbl_interlace && deinterlace == DeinterlaceMode::Weave {
            let line_is_odd = (y & 1) != 0;
            if line_is_odd != odd_field && vdp2.weave_buf.len() == pixel_count * 4 {
                let row_start = y * w * 4;
                let row_end = row_start + w * 4;
                // Only reuse if previously written (alpha != 0); otherwise render line directly.
                if vdp2.weave_buf[row_start + 3] != 0 {
                    out.rgba[row_start..row_end]
                        .copy_from_slice(&vdp2.weave_buf[row_start..row_end]);
                    out.vdp2_back_rgba[row_start..row_end]
                        .copy_from_slice(&vdp2.weave_buf[row_start..row_end]);
                    continue;
                }
            }
        }

        let sample_y = field_y;
        let back_rgba = vdp2.back_screen_color(sample_y);
        let back_rgb = [back_rgba[0], back_rgba[1], back_rgba[2]];
        let line_color_rgba = vdp2.line_color_screen_color(sample_y);
        let line_color_rgb = [line_color_rgba[0], line_color_rgba[1], line_color_rgba[2]];
        let w0_span = vdp2.window_span_for_line(0, sample_y);
        let w1_span = vdp2.window_span_for_line(1, sample_y);

        // Precompute per-scanline scroll/zoom parameters for NBG0..3.
        let mut nbg_line = [(0i32, 0i32, 0x1_0000i32); 4];
        for i in 0..4 {
            if nbg[i].enabled {
                let my = if nbg[i].mosaic_en {
                    sample_y - (sample_y % mz_v)
                } else {
                    sample_y
                };
                nbg_line[i] = nbg[i].line_params(vdp2, my);
            }
        }

        // VDP1 framebuffer Y coordinate (in single-fb 256-line modes, map double-interlace Y >> 1).
        let vdp1_y = if dbl_interlace && vdp1.regs.fb_max_height() <= 256 {
            sample_y >> 1
        } else {
            sample_y
        };

        for x in 0..w {
            let vdp1_raw = if use_draw_fb_fallback && !vdp1.has_swapped_capture {
                vdp1.read_draw_pixel(x, vdp1_y)
            } else {
                vdp1.read_display_pixel(x, vdp1_y)
            };
            let sp = decode_sprite_pixel(vdp2, vdp1_raw, is_8bpp);
            let in_sw = sp.sprite_window;

            // Collect all visible layers at (x, y) in hardware tie-break priority order:
            // Sprite > RBG0 > NBG0/RBG1 > NBG1 > NBG2 > NBG3 > Back.
            let mut candidates = [LayerSample {
                layer: LayerId::Back,
                rgb: back_rgb,
                priority: 0,
                cc_ratio: vdp2.bg_cc_ratio(6),
                cc_enabled: false,
            }; 7];
            let mut count = 0usize;

            // 1. Sprite layer
            let mut sp_priority = 0u8;
            if sp.visible
                && sp.priority > 0
                && Vdp2::eval_window_ctrl(sp_wctl, x as i32, w0_span, w1_span, in_sw)
            {
                sp_priority = sp.priority;
                candidates[count] = LayerSample {
                    layer: LayerId::Sprite,
                    rgb: sp.rgb,
                    priority: sp.priority,
                    cc_ratio: sp.cc_ratio,
                    cc_enabled: sp_cc_global && sp.cc_cond_ok,
                };
                count += 1;
            }

            // 2. RBG0
            if rbg0.enabled
                && rbg0.priority > 0
                && Vdp2::eval_window_ctrl(rbg0.wctl, x as i32, w0_span, w1_span, in_sw)
            {
                let rx = if rbg0.mosaic_en { x - (x % mz_h) } else { x };
                let ry = if rbg0.mosaic_en {
                    sample_y - (sample_y % mz_v)
                } else {
                    sample_y
                };
                if let Some(rgb) = rbg0.sample_pixel(vdp2, rx, ry, w0_span, w1_span, in_sw) {
                    candidates[count] = LayerSample {
                        layer: LayerId::Rbg0,
                        rgb,
                        priority: rbg0.priority,
                        cc_ratio: rbg0.cc_ratio,
                        cc_enabled: rbg0.cc_en,
                    };
                    count += 1;
                }
            }

            // 3. RBG1 (takes NBG0 slot when R1ON is enabled) or NBG0
            if rbg1.enabled
                && rbg1.priority > 0
                && Vdp2::eval_window_ctrl(rbg1.wctl, x as i32, w0_span, w1_span, in_sw)
            {
                let rx = if rbg1.mosaic_en { x - (x % mz_h) } else { x };
                let ry = if rbg1.mosaic_en {
                    sample_y - (sample_y % mz_v)
                } else {
                    sample_y
                };
                if let Some(rgb) = rbg1.sample_pixel(vdp2, rx, ry, w0_span, w1_span, in_sw) {
                    candidates[count] = LayerSample {
                        layer: LayerId::Nbg0,
                        rgb,
                        priority: rbg1.priority,
                        cc_ratio: rbg1.cc_ratio,
                        cc_enabled: rbg1.cc_en,
                    };
                    count += 1;
                }
            } else if nbg[0].enabled
                && nbg[0].priority > 0
                && Vdp2::eval_window_ctrl(nbg[0].wctl, x as i32, w0_span, w1_span, in_sw)
            {
                if let Some(rgb) = sample_nbg_at(vdp2, &nbg[0], nbg_line[0], x, mz_h) {
                    candidates[count] = LayerSample {
                        layer: LayerId::Nbg0,
                        rgb,
                        priority: nbg[0].priority,
                        cc_ratio: nbg[0].cc_ratio,
                        cc_enabled: nbg[0].cc_en,
                    };
                    count += 1;
                }
            }

            // 4. NBG1..NBG3
            for i in 1..4 {
                if nbg[i].enabled
                    && nbg[i].priority > 0
                    && Vdp2::eval_window_ctrl(nbg[i].wctl, x as i32, w0_span, w1_span, in_sw)
                {
                    if let Some(rgb) = sample_nbg_at(vdp2, &nbg[i], nbg_line[i], x, mz_h) {
                        let lid = match i {
                            1 => LayerId::Nbg1,
                            2 => LayerId::Nbg2,
                            _ => LayerId::Nbg3,
                        };
                        candidates[count] = LayerSample {
                            layer: lid,
                            rgb,
                            priority: nbg[i].priority,
                            cc_ratio: nbg[i].cc_ratio,
                            cc_enabled: nbg[i].cc_en,
                        };
                        count += 1;
                    }
                }
            }

            // Back Screen fallback (priority = 0)
            let back_sample = LayerSample {
                layer: LayerId::Back,
                rgb: back_rgb,
                priority: 0,
                cc_ratio: vdp2.bg_cc_ratio(6),
                cc_enabled: false,
            };

            // Pick Top and Second layers using strict 8-level priority (`7 > 6 > ... > 1 > 0`).
            // Ties are preserved in candidate insertion order (`Sprite > RBG0 > NBG0 > NBG1 > NBG2 > NBG3`).
            let (top, second) = pick_top_two(&candidates[..count], back_sample);

            // Also compute pure VDP2 (non-Sprite) Top & Second for GPU back/front split planes!
            let (vdp2_top, vdp2_second) = pick_top_two_vdp2_only(&candidates[..count], back_sample);

            let cc_win_ok = Vdp2::eval_window_ctrl(cc_wctl, x as i32, w0_span, w1_span, in_sw);

            // Final SW pixel (full VDP1 + VDP2 composite)
            let final_rgb = shade_composite_pixel(
                vdp2,
                top,
                second,
                line_color_rgb,
                lnclen,
                sdctl,
                tpsdyl,
                sp.is_normal_shadow,
                sp.msb_shadow,
                cc_win_ok,
                cc_additive,
                cc_second_ratio,
            );

            // GPU VDP2 Back plane pixel (pure VDP2 layers behind VDP1)
            let vdp2_only_rgb = shade_composite_pixel(
                vdp2,
                vdp2_top,
                vdp2_second,
                line_color_rgb,
                lnclen,
                sdctl,
                tpsdyl,
                false,
                false,
                cc_win_ok,
                cc_additive,
                cc_second_ratio,
            );

            let off = (y * w + x) * 4;
            out.rgba[off] = final_rgb[0];
            out.rgba[off + 1] = final_rgb[1];
            out.rgba[off + 2] = final_rgb[2];
            out.rgba[off + 3] = 255;

            out.vdp2_back_rgba[off] = vdp2_only_rgb[0];
            out.vdp2_back_rgba[off + 1] = vdp2_only_rgb[1];
            out.vdp2_back_rgba[off + 2] = vdp2_only_rgb[2];
            out.vdp2_back_rgba[off + 3] = 255;

            // GPU VDP2 Front overlay mask: populated wherever VDP2 priority exceeds VDP1 priority
            // (so the GPU Pass 1 draws VDP2 front layers cleanly OVER the 1x-4x VDP1 Virtual RTT!).
            if vdp2_top.priority > 0 && sp_priority > 0 && vdp2_top.priority > sp_priority {
                let front_alpha = if vdp2_top.cc_enabled && cc_win_ok && !cc_additive {
                    let top_weight = 32u32.saturating_sub(vdp2_top.cc_ratio.min(31) as u32);
                    ((top_weight * 255 + 16) / 32).min(255) as u8
                } else {
                    255
                };
                out.vdp2_front_rgba[off] = vdp2_only_rgb[0];
                out.vdp2_front_rgba[off + 1] = vdp2_only_rgb[1];
                out.vdp2_front_rgba[off + 2] = vdp2_only_rgb[2];
                out.vdp2_front_rgba[off + 3] = front_alpha;
                out.has_front_overlay = true;
            }
        }

        if dbl_interlace && deinterlace == DeinterlaceMode::Weave && vdp2.weave_buf.len() == pixel_count * 4 {
            let row_start = y * w * 4;
            let row_end = row_start + w * 4;
            vdp2.weave_buf[row_start..row_end].copy_from_slice(&out.rgba[row_start..row_end]);
        }
    }

    out
}

#[inline]
fn sample_nbg_at(
    vdp2: &Vdp2,
    st: &NbgState,
    line_params: (i32, i32, i32),
    x: usize,
    mz_h: usize,
) -> Option<[u8; 3]> {
    let sx_screen = if st.mosaic_en { x - (x % mz_h) } else { x };
    let (line_sx, mut line_sy, line_zx) = line_params;
    if st.vcsc_en {
        let cell_col = (sx_screen >> 3) as u32;
        let off = st
            .vcsta_addr
            .wrapping_add(cell_col * st.vcsc_stride + st.vcsc_offset);
        let vcs_y = (vdp2.vram_read_u32(off) & 0x07FF_FF00) as i32;
        line_sy = line_sy.wrapping_add(vcs_y);
    }
    let map_x = line_sx.wrapping_add((sx_screen as i32).wrapping_mul(line_zx)) >> 16;
    let map_y = line_sy >> 16;
    st.sample_map(vdp2, map_x, map_y)
}

#[inline]
fn pick_top_two(candidates: &[LayerSample], back: LayerSample) -> (LayerSample, LayerSample) {
    let mut top = back;
    let mut second = back;
    for &c in candidates {
        if c.priority > top.priority {
            second = top;
            top = c;
        } else if c.priority > second.priority {
            second = c;
        }
    }
    (top, second)
}

#[inline]
fn pick_top_two_vdp2_only(
    candidates: &[LayerSample],
    back: LayerSample,
) -> (LayerSample, LayerSample) {
    let mut top = back;
    let mut second = back;
    for &c in candidates {
        if c.layer == LayerId::Sprite {
            continue;
        }
        if c.priority > top.priority {
            second = top;
            top = c;
        } else if c.priority > second.priority {
            second = c;
        }
    }
    (top, second)
}

#[allow(clippy::too_many_arguments)]
fn shade_composite_pixel(
    vdp2: &Vdp2,
    top: LayerSample,
    mut second: LayerSample,
    line_color_rgb: [u8; 3],
    lnclen: u16,
    sdctl: u16,
    tpsdyl: bool,
    normal_shadow: bool,
    msb_shadow: bool,
    cc_win_ok: bool,
    cc_additive: bool,
    cc_second_ratio: bool,
) -> [u8; 3] {
    // Line Color Screen insertion as 2nd image when LNCLEN bit is active for top layer.
    let lncl_bit = match top.layer {
        LayerId::Nbg0 => 1 << 0,
        LayerId::Nbg1 => 1 << 1,
        LayerId::Nbg2 => 1 << 2,
        LayerId::Nbg3 => 1 << 3,
        LayerId::Rbg0 => 1 << 4,
        LayerId::Sprite => 1 << 5,
        _ => 0,
    };
    if lncl_bit != 0 && (lnclen & lncl_bit) != 0 {
        second = LayerSample {
            layer: LayerId::LineColor,
            rgb: line_color_rgb,
            priority: 0,
            cc_ratio: vdp2.bg_cc_ratio(5),
            cc_enabled: false,
        };
    }

    let mut rgb = top.rgb;

    // Color Calculation (Ratio or Additive)
    if top.cc_enabled && cc_win_ok {
        if cc_additive {
            rgb = [
                rgb[0].saturating_add(second.rgb[0]),
                rgb[1].saturating_add(second.rgb[1]),
                rgb[2].saturating_add(second.rgb[2]),
            ];
        } else {
            let ratio = if cc_second_ratio {
                second.cc_ratio.min(31) as u32
            } else {
                top.cc_ratio.min(31) as u32
            };
            let w_top = 32 - ratio;
            rgb = [
                ((rgb[0] as u32 * w_top + second.rgb[0] as u32 * ratio) >> 5) as u8,
                ((rgb[1] as u32 * w_top + second.rgb[1] as u32 * ratio) >> 5) as u8,
                ((rgb[2] as u32 * w_top + second.rgb[2] as u32 * ratio) >> 5) as u8,
            ];
        }
    }

    // Shadow Sprite darkening (Normal Shadow `0x7FFE`/`0xFE` or MSB Shadow on enabled BG layers)
    let shadow_bit = match top.layer {
        LayerId::Nbg0 => 1 << 0,
        LayerId::Nbg1 => 1 << 1,
        LayerId::Nbg2 => 1 << 2,
        LayerId::Nbg3 => 1 << 3,
        LayerId::Rbg0 => 1 << 4,
        LayerId::Back => 1 << 5,
        _ => 0,
    };
    let shadow_enabled_on_top = shadow_bit != 0 && (sdctl & shadow_bit) != 0;
    let apply_shadow =
        (normal_shadow && shadow_enabled_on_top) || (msb_shadow && (shadow_enabled_on_top || tpsdyl));
    if apply_shadow {
        rgb = [rgb[0] >> 1, rgb[1] >> 1, rgb[2] >> 1];
    }

    // Color Offset (`CLOFEN` / `CLOFSL` / `COAR..COBB`)
    let clof_bit = match top.layer {
        LayerId::Nbg0 => 0,
        LayerId::Nbg1 => 1,
        LayerId::Nbg2 => 2,
        LayerId::Nbg3 => 3,
        LayerId::Rbg0 => 4,
        LayerId::Back => 5,
        LayerId::Sprite => 6,
        LayerId::LineColor => 5,
    };
    let offset = vdp2.color_offset_for_layer(clof_bit);
    if offset != [0, 0, 0] {
        rgb = [
            clamp_i32(rgb[0] as i32 + offset[0], 0, 255) as u8,
            clamp_i32(rgb[1] as i32 + offset[1], 0, 255) as u8,
            clamp_i32(rgb[2] as i32 + offset[2], 0, 255) as u8,
        ];
    }

    rgb
}
