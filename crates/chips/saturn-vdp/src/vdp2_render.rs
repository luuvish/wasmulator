// SPDX-License-Identifier: MIT
//! Sega Saturn VDP2 Layer Sampler (`NBG0`–`NBG3` Cell/Bitmap/Line-Scroll/VCSC/Zoom/Mosaic,
//! `RBG0` & `RBG1` Dual-Table 3D Rotation + Coefficient Horizon Tables), VDP1 Sprite Pixel
//! Decoder (`SPCTL` Types 0..15), and 8-Level Per-Pixel Priority / Shadow / Color Calculation /
//! Color Offset Compositor producing BOTH final SW RGBA8888 AND VDP2 Back/Front GPU Planes.

use alloc::vec;
use alloc::vec::Vec;

use crate::util::{clamp_i32, decode_saturn_rgb555, decode_saturn_rgb888, sign_extend_u32};
use crate::vdp1::Vdp1;
use crate::vdp2::{
    vdp2_reg, DeinterlaceMode, RotationParams, Vdp2, VDP2_VRAM_BYTES, VDP2_VRAM_MASK,
};

/// Maximum Saturn VDP2 horizontal display width (`320 / 352 / 640 / 704`).
const MAX_LINE_WIDTH: usize = 704;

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

/// Compact 8-byte per-pixel scanline sample (L1-cache resident across `704` pixels).
#[derive(Copy, Clone, Debug)]
#[repr(C)]
struct LineSample {
    rgb: [u8; 3],
    priority: u8,
    layer: u8,
    cc_ratio: u8,
    cc_enabled: u8,
    _pad: u8,
}

impl LineSample {
    #[inline(always)]
    const fn new(rgb: [u8; 3], priority: u8, layer: LayerId, cc_ratio: u8, cc_enabled: bool) -> Self {
        Self {
            rgb,
            priority,
            layer: layer as u8,
            cc_ratio,
            cc_enabled: if cc_enabled { 1 } else { 0 },
            _pad: 0,
        }
    }
}

/// Per-pixel VDP1 scanline flag bitmask.
const SP_FLAG_ACTIVE: u8 = 1 << 0;
const SP_FLAG_IN_SW: u8 = 1 << 1;
const SP_FLAG_NORMAL_SHADOW: u8 = 1 << 2;
const SP_FLAG_MSB_SHADOW: u8 = 1 << 3;
const SP_FLAG_SHADE_MASK: u8 = SP_FLAG_ACTIVE | SP_FLAG_NORMAL_SHADOW | SP_FLAG_MSB_SHADOW;

/// Line Color Screen enable bit indexed by `LayerId as usize`.
const LNCL_BITS: [u16; 8] = [
    1 << 0, // Nbg0
    1 << 1, // Nbg1
    1 << 2, // Nbg2
    1 << 3, // Nbg3
    1 << 4, // Rbg0
    0,      // Back
    1 << 5, // Sprite
    0,      // LineColor
];

/// Shadow Sprite enable bit indexed by `LayerId as usize`.
const SHADOW_BITS: [u16; 8] = [
    1 << 0, // Nbg0
    1 << 1, // Nbg1
    1 << 2, // Nbg2
    1 << 3, // Nbg3
    1 << 4, // Rbg0
    1 << 5, // Back
    0,      // Sprite
    0,      // LineColor
];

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

#[inline(always)]
fn vram_u8(vram: &[u8; VDP2_VRAM_BYTES], addr: u32) -> u8 {
    vram[(addr & VDP2_VRAM_MASK) as usize]
}

#[inline(always)]
fn vram_u16(vram: &[u8; VDP2_VRAM_BYTES], addr: u32) -> u16 {
    let a = (addr & VDP2_VRAM_MASK & !1) as usize;
    u16::from_be_bytes([vram[a], vram[a + 1]])
}

#[inline(always)]
fn vram_u32(vram: &[u8; VDP2_VRAM_BYTES], addr: u32) -> u32 {
    let a = (addr & VDP2_VRAM_MASK & !3) as usize;
    u32::from_be_bytes([vram[a], vram[a + 1], vram[a + 2], vram[a + 3]])
}

#[inline(always)]
fn cram_rgb(cram_lut: &[u32; 2048], idx: usize) -> [u8; 3] {
    let b = cram_lut[idx & 0x7FF].to_ne_bytes();
    [b[0], b[1], b[2]]
}

#[inline(always)]
fn floor_to_i32(x: f32) -> i32 {
    let i = x as i32;
    i - i32::from((i as f32) > x)
}

#[inline(always)]
fn sprite_cc_condition_met(cond: u8, num: u8, pri: u8, msb: bool) -> bool {
    match cond & 3 {
        0 => pri <= num,
        1 => pri == num,
        2 => pri >= num,
        _ => msb,
    }
}

/// Precomputed per-frame VDP1 sprite pixel decoder hoisted out of the pixel inner loop.
pub(crate) struct SpriteDecoder {
    sp_type: u8,
    sp_win_en: bool,
    sp_clmd: bool,
    is_8bpp: bool,
    cram_bank: usize,
    pri: [u8; 8],
    cc_ratio: [u8; 8],
    cc_cond_ok_rgb: bool,
    cc_cond_ok_pal: [[bool; 2]; 8],
    sp_cc_global: bool,
    sp_wctl: u8,
    sp_wctl_active: bool,
}

impl SpriteDecoder {
    pub(crate) fn from_vdp2(vdp2: &Vdp2, is_8bpp: bool) -> Self {
        let spctl = vdp2.reg(vdp2_reg::SPCTL);
        let sp_type = (spctl & 0xF) as u8;
        let sp_win_en = (spctl & 0x10) != 0;
        let sp_clmd = (spctl & 0x20) != 0;
        let sp_cc_num = ((spctl >> 8) & 7) as u8;
        let sp_cc_cond = ((spctl >> 12) & 3) as u8;
        let cram_bank = (((vdp2.reg(vdp2_reg::CRAOFB) >> 4) & 7) as usize) << 8;

        let mut pri = [0u8; 8];
        let mut cc_ratio = [0u8; 8];
        let mut cc_cond_ok_pal = [[false; 2]; 8];
        for i in 0..8 {
            pri[i] = vdp2.sprite_priority(i);
            cc_ratio[i] = vdp2.sprite_cc_ratio(i);
            cc_cond_ok_pal[i][0] = sprite_cc_condition_met(sp_cc_cond, sp_cc_num, pri[i], false);
            cc_cond_ok_pal[i][1] = sprite_cc_condition_met(sp_cc_cond, sp_cc_num, pri[i], true);
        }
        let cc_cond_ok_rgb = sprite_cc_condition_met(sp_cc_cond, sp_cc_num, pri[0], true);
        let sp_cc_global = (vdp2.reg(vdp2_reg::CCCTL) & (1 << 6)) != 0;
        let sp_wctl = ((vdp2.reg(vdp2_reg::WCTLC) >> 8) & 0xFF) as u8;

        Self {
            sp_type,
            sp_win_en,
            sp_clmd,
            is_8bpp,
            cram_bank,
            pri,
            cc_ratio,
            cc_cond_ok_rgb,
            cc_cond_ok_pal,
            sp_cc_global,
            sp_wctl,
            sp_wctl_active: (sp_wctl & 0x2A) != 0,
        }
    }

    /// Packs all VDP2 sprite-decoding state that affects pixel visibility/color into a
    /// compact `u32` key for `SaturnWgp1Emitter`'s decoded-texture hash cache.
    #[inline]
    pub(crate) fn decode_cache_key(&self) -> u32 {
        let mut pri_mask = 0u32;
        for (i, &p) in self.pri.iter().enumerate() {
            if p > 0 {
                pri_mask |= 1u32 << i;
            }
        }
        u32::from(self.sp_type & 0xF)
            | (u32::from(self.sp_win_en) << 4)
            | (u32::from(self.sp_clmd) << 5)
            | (u32::from(self.is_8bpp) << 6)
            | ((((self.cram_bank >> 8) as u32) & 0x7) << 7)
            | (pri_mask << 10)
    }

    /// Returns `true` if at least one of the 8 sprite priority registers (`PRISA..PRISD`) is non-zero.
    #[inline]
    pub(crate) fn any_priority_nonzero(&self) -> bool {
        self.pri.iter().any(|&p| p > 0)
    }

    /// Decodes a raw VDP1 pixel using the cached CRAM LUT when fresh, or direct CRAM fallback otherwise.
    #[inline]
    pub(crate) fn decode_opt_lut(
        &self,
        raw: u16,
        vdp2: &Vdp2,
        cram_lut: Option<&[u32; 2048]>,
    ) -> DecodedSpritePixel {
        if let Some(lut) = cram_lut {
            self.decode_fast(raw, lut)
        } else {
            decode_sprite_pixel(vdp2, raw, self.is_8bpp)
        }
    }

    /// Fast per-pixel decode using hoisted registers and the cached 2048-entry CRAM LUT.
    #[inline(always)]
    pub(crate) fn decode_fast(&self, raw: u16, cram_lut: &[u32; 2048]) -> DecodedSpritePixel {
        if raw == 0 {
            return DecodedSpritePixel::default();
        }

        if !self.is_8bpp && self.sp_clmd && (raw & 0x8000) != 0 {
            let rgba = decode_saturn_rgb555(raw, 255);
            return DecodedSpritePixel {
                visible: true,
                is_rgb: true,
                is_normal_shadow: false,
                sprite_window: false,
                msb_shadow: false,
                rgb: [rgba[0], rgba[1], rgba[2]],
                priority: self.pri[0],
                cc_ratio: self.cc_ratio[0],
                cc_cond_ok: self.cc_cond_ok_rgb,
            };
        }

        if (!self.is_8bpp && raw == 0x7FFE) || (self.is_8bpp && (raw & 0xFF) == 0xFE) {
            return DecodedSpritePixel {
                visible: false,
                is_normal_shadow: true,
                ..DecodedSpritePixel::default()
            };
        }

        let (sd_bit, pri_idx, cc_idx, col_idx): (bool, usize, usize, usize) = if self.is_8bpp {
            let p = (raw & 0xFF) as usize;
            match self.sp_type {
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
            match self.sp_type & 7 {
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

        let sprite_window = self.sp_win_en && sd_bit;
        let msb_shadow = !self.sp_win_en && sd_bit;

        if col_idx == 0 && !msb_shadow {
            return DecodedSpritePixel {
                visible: false,
                sprite_window,
                msb_shadow: false,
                ..DecodedSpritePixel::default()
            };
        }

        let p_idx = pri_idx & 7;
        DecodedSpritePixel {
            visible: true,
            is_rgb: false,
            is_normal_shadow: false,
            sprite_window,
            msb_shadow,
            rgb: cram_rgb(cram_lut, self.cram_bank + col_idx),
            priority: self.pri[p_idx],
            cc_ratio: self.cc_ratio[cc_idx & 7],
            cc_cond_ok: self.cc_cond_ok_pal[p_idx][usize::from(sd_bit)],
        }
    }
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

/// Decodes a single VDP1 raw pixel (from a captured sprite texture) into RGBA8888 for GPU
/// `UploadTexture` using VDP2 `SPCTL` (`SPTYPE`, `SPCLMD`), `PRISA..PRISD`, `CRAOFB`, and CRAM.
pub fn decode_vdp1_texel_rgba8888(vdp2: &Vdp2, raw: u16, spd: bool) -> [u8; 4] {
    if raw == 0 && !spd {
        return [0, 0, 0, 0];
    }
    let sp = decode_sprite_pixel(vdp2, raw, false);
    if !sp.visible || sp.priority == 0 {
        return [0, 0, 0, 0];
    }
    [sp.rgb[0], sp.rgb[1], sp.rgb[2], 255]
}

/// Precomputed per-frame state for one Normal Scroll Background (`NBG0`..`NBG3`).
struct NbgState {
    active: bool,
    layer_id: LayerId,
    tpon: bool,
    mosaic_h_active: bool,
    mosaic_v_active: bool,
    char_2x2: bool,
    bitmap_en: bool,
    bm_w: usize,
    bm_w_mask: usize,
    bm_h_mask: usize,
    bm_base: u32,
    color_mode: u8, // 0=16, 1=256, 2=2048, 3=RGB555, 4=RGB888
    bmp_pal: usize,
    pnb_1word: bool,
    cnsm: bool,
    pncn: u16,
    scn: u32,
    splt: usize,
    map_w_mask: usize,
    map_h_mask: usize,
    page_row_shift: u32,
    page_bases: [u32; 16],
    scroll_x_fp: i32,
    scroll_y_fp: i32,
    zoom_x_fp: i32,
    zoom_y_fp: i32,
    vcsc_en: bool,
    lscx_en: bool,
    lscy_en: bool,
    lzmx_en: bool,
    has_line_table: bool,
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
    wctl_active: bool,
}

impl NbgState {
    fn from_vdp2(vdp2: &Vdp2, idx: usize, mz_h: usize, mz_v: usize) -> Self {
        let layer_id = match idx {
            0 => LayerId::Nbg0,
            1 => LayerId::Nbg1,
            2 => LayerId::Nbg2,
            _ => LayerId::Nbg3,
        };
        let bgon = vdp2.reg(vdp2_reg::BGON);
        let enabled = (bgon & (1 << idx)) != 0;
        let priority = vdp2.bg_priority(idx);
        let active = enabled && priority > 0;

        if !active {
            return Self {
                active: false,
                layer_id,
                tpon: false,
                mosaic_h_active: false,
                mosaic_v_active: false,
                char_2x2: false,
                bitmap_en: false,
                bm_w: 512,
                bm_w_mask: 511,
                bm_h_mask: 255,
                bm_base: 0,
                color_mode: 0,
                bmp_pal: 0,
                pnb_1word: false,
                cnsm: false,
                pncn: 0,
                scn: 0,
                splt: 0,
                map_w_mask: 1023,
                map_h_mask: 1023,
                page_row_shift: 1,
                page_bases: [0; 16],
                scroll_x_fp: 0,
                scroll_y_fp: 0,
                zoom_x_fp: 0x1_0000,
                zoom_y_fp: 0x1_0000,
                vcsc_en: false,
                lscx_en: false,
                lscy_en: false,
                lzmx_en: false,
                has_line_table: false,
                lss_shift: 0,
                lsta_addr: 0,
                vcsta_addr: 0,
                vcsc_stride: 4,
                vcsc_offset: 0,
                cram_offset: 0,
                priority: 0,
                cc_en: false,
                cc_ratio: 0,
                wctl: 0,
                wctl_active: false,
            };
        }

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
            0 => (512usize, 256usize),
            1 => (512, 512),
            2 => (1024, 256),
            _ => (1024, 512),
        };

        let pncn = vdp2.reg(vdp2_reg::PNCN0 + (idx as u32) * 2);
        let pnb_1word = (pncn & 0x8000) != 0;
        let cnsm = (pncn & 0x4000) != 0;
        let scn = (pncn & 0x1F) as u32;
        let splt = ((pncn >> 5) & 7) as usize;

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

        let plane_pages_x: usize = if plsz == 1 || plsz == 3 { 2 } else { 1 };
        let plane_pages_y: usize = if plsz == 3 { 2 } else { 1 };
        let total_pages_x = plane_pages_x * 2;
        let total_pages_y = plane_pages_y * 2;
        let page_row_shift: u32 = if total_pages_x == 4 { 2 } else { 1 };
        let map_w_mask = total_pages_x * 512 - 1;
        let map_h_mask = total_pages_y * 512 - 1;

        let page_shift: u32 = match (char_2x2, pnb_1word) {
            (true, true) => 11,
            (true, false) => 12,
            (false, true) => 13,
            (false, false) => 14,
        };
        let mut page_bases = [0u32; 16];
        for gy in 0..total_pages_y {
            let plane_y = gy / plane_pages_y;
            let page_y = (gy % plane_pages_y) as u32;
            for gx in 0..total_pages_x {
                let plane_x = gx / plane_pages_x;
                let page_x = (gx % plane_pages_x) as u32;
                let mp = planes[(plane_y * 2 + plane_x) & 3] as u32;
                let plane_num: u32 = match plsz {
                    1 => (((mpof as u32) << 6) | (mp & !1)) | page_x,
                    3 => (((mpof as u32) << 6) | (mp & !3)) | ((page_y << 1) | page_x),
                    _ => ((mpof as u32) << 6) | mp,
                };
                page_bases[(gy << page_row_shift) | gx] = (plane_num << page_shift) & VDP2_VRAM_MASK;
            }
        }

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
        let cc_en = (vdp2.reg(vdp2_reg::CCCTL) & (1 << idx)) != 0;
        let cc_ratio = vdp2.bg_cc_ratio(idx);
        let wctl = match idx {
            0 => (vdp2.reg(vdp2_reg::WCTLA) & 0xFF) as u8,
            1 => ((vdp2.reg(vdp2_reg::WCTLA) >> 8) & 0xFF) as u8,
            2 => (vdp2.reg(vdp2_reg::WCTLB) & 0xFF) as u8,
            _ => ((vdp2.reg(vdp2_reg::WCTLB) >> 8) & 0xFF) as u8,
        };

        Self {
            active: true,
            layer_id,
            tpon,
            mosaic_h_active: mosaic_en && mz_h > 1,
            mosaic_v_active: mosaic_en && mz_v > 1,
            char_2x2,
            bitmap_en,
            bm_w,
            bm_w_mask: bm_w - 1,
            bm_h_mask: bm_h - 1,
            bm_base: ((mpof & 3) as u32) << 17,
            color_mode,
            bmp_pal,
            pnb_1word,
            cnsm,
            pncn,
            scn,
            splt,
            map_w_mask,
            map_h_mask,
            page_row_shift,
            page_bases,
            scroll_x_fp,
            scroll_y_fp,
            zoom_x_fp,
            zoom_y_fp,
            vcsc_en,
            lscx_en,
            lscy_en,
            lzmx_en,
            has_line_table: lscx_en || lscy_en || lzmx_en,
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
            wctl_active: (wctl & 0x2A) != 0,
        }
    }

    /// Reads per-scanline `(scroll_x_fp, scroll_y_fp, zoom_x_fp)` from `LSTA` if enabled.
    #[inline]
    fn line_params(&self, vram: &[u8; VDP2_VRAM_BYTES], y: usize) -> (i32, i32, i32) {
        let mut sx = self.scroll_x_fp;
        let mut sy = self
            .scroll_y_fp
            .wrapping_add((y as i32).wrapping_mul(self.zoom_y_fp));
        let mut zx = self.zoom_x_fp;

        if !self.has_line_table {
            return (sx, sy, zx);
        }
        let stride_words =
            u32::from(self.lscx_en) + u32::from(self.lscy_en) + u32::from(self.lzmx_en);
        let line_idx = (y as u32) >> self.lss_shift;
        let mut off = self.lsta_addr.wrapping_add(line_idx * stride_words * 4);
        if self.lscx_en {
            let raw = vram_u32(vram, off);
            sx = (raw & 0x07FF_FF00) as i32;
            off = off.wrapping_add(4);
        }
        if self.lscy_en {
            let raw = vram_u32(vram, off);
            sy = (raw & 0x07FF_FF00) as i32;
            off = off.wrapping_add(4);
        }
        if self.lzmx_en {
            let raw = vram_u32(vram, off);
            let z = (raw & 0x0007_FF00) as i32;
            zx = if z == 0 { 0x1_0000 } else { z };
        }
        (sx, sy, zx)
    }

    /// Renders this NBG layer across scanline `sample_y` directly into `(vdp2_top, vdp2_second)`.
    #[allow(clippy::too_many_arguments)]
    fn render_scanline(
        &self,
        vram: &[u8; VDP2_VRAM_BYTES],
        cram_lut: &[u32; 2048],
        w: usize,
        sample_y: usize,
        mz_h: usize,
        mz_v: usize,
        w0_span: Option<(i32, i32)>,
        w1_span: Option<(i32, i32)>,
        sp_flags: &[u8; MAX_LINE_WIDTH],
        line_has_sw: bool,
        vdp2_top: &mut [LineSample; MAX_LINE_WIDTH],
        vdp2_second: &mut [LineSample; MAX_LINE_WIDTH],
        is_first_layer: bool,
    ) {
        let my_line = if self.mosaic_v_active {
            sample_y - (sample_y % mz_v)
        } else {
            sample_y
        };
        let (line_sx, line_sy, line_zx) = self.line_params(vram, my_line);

        let pri = self.priority;
        let lid = self.layer_id;
        let cc_ratio = self.cc_ratio;
        let cc_en = self.cc_en;

        // Fast path: 1.0x unwindowed non-mosaic non-VCSC 8x8 1-word cell mode (4bpp or 8bpp).
        if !self.bitmap_en
            && !self.vcsc_en
            && !self.mosaic_h_active
            && !self.wctl_active
            && line_zx == 0x1_0000
            && !self.char_2x2
            && self.pnb_1word
            && (self.color_mode == 0 || self.color_mode == 1)
        {
            let my = ((line_sy >> 16) as usize) & self.map_h_mask;
            let page_row_base = (my >> 9) << self.page_row_shift;
            let py = my & 511;
            let tile_y_row_off = (py >> 3) << 6;
            let local_y = py & 7;
            let start_mx = line_sx >> 16;
            let scn_base = self.scn << 10;
            let scn_cnsm_base = (self.scn & 0x1C) << 10;
            let cram_splt_base = self.cram_offset + (self.splt << 8);
            let tpon = self.tpon;
            let cnsm = self.cnsm;
            let is_4bpp = self.color_mode == 0;

            let mut x = 0usize;
            while x < w {
                let mx = ((start_mx.wrapping_add(x as i32)) as usize) & self.map_w_mask;
                let tile_local_x0 = mx & 7;
                let run_len = (8 - tile_local_x0).min(w - x);

                let page_base = self.page_bases[(page_row_base | (mx >> 9)) & 15];
                let cell_idx = tile_y_row_off | ((mx & 511) >> 3);
                let cell_addr =
                    (page_base.wrapping_add((cell_idx as u32) << 1) & (VDP2_VRAM_MASK & !1))
                        as usize;
                let w0 = u16::from_be_bytes([vram[cell_addr], vram[cell_addr + 1]]);

                let (h_flip, v_flip, char_num) = if !cnsm {
                    (
                        (w0 & 0x0400) != 0,
                        (w0 & 0x0800) != 0,
                        scn_base | (w0 & 0x03FF) as u32,
                    )
                } else {
                    (false, false, scn_cnsm_base | (w0 & 0x0FFF) as u32)
                };
                let pal_lo = ((w0 >> 12) & 0xF) as usize;
                let char_base = char_num << 5;
                let cy = if v_flip { 7 - local_y } else { local_y };

                if is_4bpp {
                    let row_addr = (char_base.wrapping_add((cy as u32) << 2)
                        & (VDP2_VRAM_MASK & !3)) as usize;
                    let rb = [
                        vram[row_addr],
                        vram[row_addr + 1],
                        vram[row_addr + 2],
                        vram[row_addr + 3],
                    ];
                    if !tpon && (rb[0] | rb[1] | rb[2] | rb[3]) == 0 {
                        x += run_len;
                        continue;
                    }
                    let pal_cram_base = cram_splt_base + (pal_lo << 4);
                    for k in 0..run_len {
                        let px_x = x + k;
                        if !is_first_layer && vdp2_second[px_x].priority >= pri {
                            continue;
                        }
                        let lx = tile_local_x0 + k;
                        let cx = if h_flip { 7 - lx } else { lx };
                        let b = rb[cx >> 1];
                        let nib = if (cx & 1) == 0 { b >> 4 } else { b & 0xF } as usize;
                        if nib == 0 && !tpon {
                            continue;
                        }
                        let rgb = cram_rgb(cram_lut, pal_cram_base + nib);
                        let sample = LineSample::new(rgb, pri, lid, cc_ratio, cc_en);
                        if is_first_layer {
                            vdp2_top[px_x] = sample;
                        } else {
                            merge_vdp2_sample(&mut vdp2_top[px_x], &mut vdp2_second[px_x], sample);
                        }
                    }
                } else {
                    let row_addr = (char_base.wrapping_add((cy as u32) << 3)
                        & (VDP2_VRAM_MASK & !7)) as usize;
                    let rb = [
                        vram[row_addr],
                        vram[row_addr + 1],
                        vram[row_addr + 2],
                        vram[row_addr + 3],
                        vram[row_addr + 4],
                        vram[row_addr + 5],
                        vram[row_addr + 6],
                        vram[row_addr + 7],
                    ];
                    if !tpon && u64::from_ne_bytes(rb) == 0 {
                        x += run_len;
                        continue;
                    }
                    let pal_cram_base = self.cram_offset + ((pal_lo & 7) << 8);
                    for k in 0..run_len {
                        let px_x = x + k;
                        if !is_first_layer && vdp2_second[px_x].priority >= pri {
                            continue;
                        }
                        let lx = tile_local_x0 + k;
                        let cx = if h_flip { 7 - lx } else { lx };
                        let idx = rb[cx] as usize;
                        if idx == 0 && !tpon {
                            continue;
                        }
                        let rgb = cram_rgb(cram_lut, pal_cram_base + idx);
                        let sample = LineSample::new(rgb, pri, lid, cc_ratio, cc_en);
                        if is_first_layer {
                            vdp2_top[px_x] = sample;
                        } else {
                            merge_vdp2_sample(&mut vdp2_top[px_x], &mut vdp2_second[px_x], sample);
                        }
                    }
                }
                x += run_len;
            }
            return;
        }

        // General path: supports bitmap, 2x2 cells, 2-word PNB, 2048/RGB555/RGB888, VCSC, zoom,
        // mosaic, and windows.
        for x in 0..w {
            if !is_first_layer && vdp2_second[x].priority >= pri {
                continue;
            }
            if self.wctl_active {
                let in_sw = line_has_sw && (sp_flags[x] & SP_FLAG_IN_SW) != 0;
                if !Vdp2::eval_window_ctrl(self.wctl, x as i32, w0_span, w1_span, in_sw) {
                    continue;
                }
            }
            let sx_screen = if self.mosaic_h_active {
                x - (x % mz_h)
            } else {
                x
            };
            let mut cur_sy = line_sy;
            if self.vcsc_en {
                let cell_col = (sx_screen >> 3) as u32;
                let off = self
                    .vcsta_addr
                    .wrapping_add(cell_col * self.vcsc_stride + self.vcsc_offset);
                let vcs_y = (vram_u32(vram, off) & 0x07FF_FF00) as i32;
                cur_sy = cur_sy.wrapping_add(vcs_y);
            }
            let map_x = line_sx.wrapping_add((sx_screen as i32).wrapping_mul(line_zx)) >> 16;
            let map_y = cur_sy >> 16;
            if let Some(rgb) = self.sample_map(vram, cram_lut, map_x, map_y) {
                let sample = LineSample::new(rgb, pri, lid, cc_ratio, cc_en);
                if is_first_layer {
                    vdp2_top[x] = sample;
                } else {
                    merge_vdp2_sample(&mut vdp2_top[x], &mut vdp2_second[x], sample);
                }
            }
        }
    }

    /// Samples one pixel of this NBG layer at map coordinates `(mx_i, my_i)`.
    #[inline]
    fn sample_map(
        &self,
        vram: &[u8; VDP2_VRAM_BYTES],
        cram_lut: &[u32; 2048],
        mx_i: i32,
        my_i: i32,
    ) -> Option<[u8; 3]> {
        if self.bitmap_en {
            let bx = (mx_i as usize) & self.bm_w_mask;
            let by = (my_i as usize) & self.bm_h_mask;
            return sample_bitmap_pixel(
                vram,
                cram_lut,
                self.bm_base,
                self.bm_w,
                bx,
                by,
                self.color_mode,
                self.bmp_pal,
                self.cram_offset,
                self.tpon,
            );
        }

        let mx = (mx_i as usize) & self.map_w_mask;
        let my = (my_i as usize) & self.map_h_mask;
        let page_base = self.page_bases[(((my >> 9) << self.page_row_shift) | (mx >> 9)) & 15];
        sample_cell_page_pixel_fast(
            vram,
            cram_lut,
            page_base,
            mx & 511,
            my & 511,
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

/// Precomputed per-frame state for one Rotation Parameter Table (`RA` or `RB`).
struct RbgParamTable {
    p: RotationParams,
    xp_base: f32,
    yp_base: f32,
    mat_c_z: f32,
    mat_f_z: f32,
    over_mode: u8,
    bm_base: u32,
    total_w: i32,
    total_h: i32,
    total_w_mask: usize,
    total_h_mask: usize,
    page_row_shift: u32,
    page_bases: [u32; 64],
    kt_en: bool,
    kt_16bit: bool,
    kt_mode: u8,
    kt_aof: u32,
    ovpnr: u16,
}

impl Default for RbgParamTable {
    fn default() -> Self {
        Self {
            p: RotationParams::default(),
            xp_base: 0.0,
            yp_base: 0.0,
            mat_c_z: 0.0,
            mat_f_z: 0.0,
            over_mode: 0,
            bm_base: 0,
            total_w: 2048,
            total_h: 2048,
            total_w_mask: 2047,
            total_h_mask: 2047,
            page_row_shift: 2,
            page_bases: [0; 64],
            kt_en: false,
            kt_16bit: false,
            kt_mode: 0,
            kt_aof: 0,
            ovpnr: 0,
        }
    }
}

impl RbgParamTable {
    fn from_vdp2(vdp2: &Vdp2, is_b: bool, char_2x2: bool, pnb_1word: bool) -> Self {
        let p = vdp2.read_rotation_params(is_b);
        let plsz_reg = vdp2.reg(vdp2_reg::PLSZ);
        let mpofr = vdp2.reg(vdp2_reg::MPOFR);
        let ktctl = vdp2.reg(vdp2_reg::KTCTL);
        let ktaof = vdp2.reg(vdp2_reg::KTAOF);

        let (plsz, over_mode, mpof, mp_reg_base, kt_shift, ovpnr) = if is_b {
            (
                ((plsz_reg >> 12) & 3) as u8,
                ((plsz_reg >> 14) & 3) as u8,
                ((mpofr >> 4) & 7) as u8,
                vdp2_reg::MPABRB,
                8u32,
                vdp2.reg(vdp2_reg::OVPNRB),
            )
        } else {
            (
                ((plsz_reg >> 8) & 3) as u8,
                ((plsz_reg >> 10) & 3) as u8,
                (mpofr & 7) as u8,
                vdp2_reg::MPABRA,
                0u32,
                vdp2.reg(vdp2_reg::OVPNRA),
            )
        };

        let mut planes = [0u8; 16];
        for i in 0..8 {
            let w = vdp2.reg(mp_reg_base + (i as u32) * 2);
            planes[i * 2] = (w & 0x3F) as u8;
            planes[i * 2 + 1] = ((w >> 8) & 0x3F) as u8;
        }

        let plane_pages_x: usize = if plsz == 1 || plsz == 3 { 2 } else { 1 };
        let plane_pages_y: usize = if plsz == 3 { 2 } else { 1 };
        let total_pages_x = plane_pages_x * 4;
        let total_pages_y = plane_pages_y * 4;
        let page_row_shift: u32 = if total_pages_x == 8 { 3 } else { 2 };
        let total_w = (total_pages_x * 512) as i32;
        let total_h = (total_pages_y * 512) as i32;

        let page_shift: u32 = match (char_2x2, pnb_1word) {
            (true, true) => 11,
            (true, false) => 12,
            (false, true) => 13,
            (false, false) => 14,
        };
        let mut page_bases = [0u32; 64];
        for gy in 0..total_pages_y {
            let plane_y = gy / plane_pages_y;
            let page_y = (gy % plane_pages_y) as u32;
            for gx in 0..total_pages_x {
                let plane_x = gx / plane_pages_x;
                let page_x = (gx % plane_pages_x) as u32;
                let mp = planes[(plane_y * 4 + plane_x) & 15] as u32;
                let plane_num: u32 = match plsz {
                    1 => (((mpof as u32) << 6) | (mp & !1)) | page_x,
                    3 => (((mpof as u32) << 6) | (mp & !3)) | ((page_y << 1) | page_x),
                    _ => ((mpof as u32) << 6) | mp,
                };
                page_bases[(gy << page_row_shift) | gx] = (plane_num << page_shift) & VDP2_VRAM_MASK;
            }
        }

        // Exact same IEEE-754 left-to-right evaluation order as the original per-pixel formula.
        let xp_base = p.mat_a * (p.px - p.cx)
            + p.mat_b * (p.py - p.cy)
            + p.mat_c * (p.pz - p.cz)
            + p.cx
            + p.mx;
        let yp_base = p.mat_d * (p.px - p.cx)
            + p.mat_e * (p.py - p.cy)
            + p.mat_f * (p.pz - p.cz)
            + p.cy
            + p.my;
        let mat_c_z = p.mat_c * (p.zst - p.pz);
        let mat_f_z = p.mat_f * (p.zst - p.pz);

        Self {
            p,
            xp_base,
            yp_base,
            mat_c_z,
            mat_f_z,
            over_mode,
            bm_base: ((mpof & 3) as u32) << 17,
            total_w,
            total_h,
            total_w_mask: (total_w as usize) - 1,
            total_h_mask: (total_h as usize) - 1,
            page_row_shift,
            page_bases,
            kt_en: (ktctl & (1 << kt_shift)) != 0,
            kt_16bit: (ktctl & (2 << kt_shift)) != 0,
            kt_mode: ((ktctl >> (kt_shift + 2)) & 3) as u8,
            kt_aof: (((ktaof >> kt_shift) & 7) as u32) << 16,
            ovpnr,
        }
    }

    #[inline(always)]
    fn eval_coeff(&self, vram: &[u8; VDP2_VRAM_BYTES], sx: usize, sy: usize) -> (Option<f32>, bool) {
        if !self.kt_en {
            return (None, false);
        }
        let ka = self.p.kast + self.p.dkast * (sy as f32) + self.p.dkax * (sx as f32);
        let idx = ka as i32;
        if idx < 0 {
            return (None, true);
        }
        if self.kt_16bit {
            let addr = self.kt_aof.wrapping_add((idx as u32) * 2);
            let raw = vram_u16(vram, addr);
            if (raw & 0x8000) != 0 {
                return (None, true);
            }
            let k = sign_extend_u32((raw & 0x7FFF) as u32, 15) as f32 / 1024.0;
            (Some(k), false)
        } else {
            let addr = self.kt_aof.wrapping_add((idx as u32) * 4);
            let raw = vram_u32(vram, addr);
            if (raw & 0x8000_0000) != 0 {
                return (None, true);
            }
            let k = sign_extend_u32(raw & 0x00FF_FFFF, 24) as f32 / 65536.0;
            (Some(k), false)
        }
    }
}

/// Precomputed per-frame state for Rotation Background `RBG0` (dual `RA`/`RB`) or `RBG1` (`RB`).
struct RbgState {
    active: bool,
    is_rbg1: bool,
    layer_id: LayerId,
    tpon: bool,
    mosaic_h_active: bool,
    mosaic_v_active: bool,
    char_2x2: bool,
    bitmap_en: bool,
    bm_w: usize,
    bm_h: usize,
    bm_w_mask: usize,
    bm_h_mask: usize,
    color_mode: u8,
    bmp_pal: usize,
    pnb_1word: bool,
    cnsm: bool,
    pncn: u16,
    scn: u32,
    splt: usize,
    cram_offset: usize,
    priority: u8,
    cc_en: bool,
    cc_ratio: u8,
    wctl: u8,
    wctl_active: bool,
    rpw_wctl: u8,
    rpmd: u8,
    ra: RbgParamTable,
    rb: RbgParamTable,
}

impl RbgState {
    fn from_vdp2(vdp2: &Vdp2, is_rbg1: bool, mz_h: usize, mz_v: usize) -> Self {
        let layer_id = if is_rbg1 { LayerId::Nbg0 } else { LayerId::Rbg0 };
        let bgon = vdp2.reg(vdp2_reg::BGON);
        let enabled = if is_rbg1 {
            (bgon & (1 << 5)) != 0
        } else {
            (bgon & (1 << 4)) != 0
        };
        let priority = if is_rbg1 {
            vdp2.bg_priority(0)
        } else {
            vdp2.bg_priority(4)
        };
        let active = enabled && priority > 0;

        if !active {
            return Self {
                active: false,
                is_rbg1,
                layer_id,
                tpon: false,
                mosaic_h_active: false,
                mosaic_v_active: false,
                char_2x2: false,
                bitmap_en: false,
                bm_w: 512,
                bm_h: 256,
                bm_w_mask: 511,
                bm_h_mask: 255,
                color_mode: 0,
                bmp_pal: 0,
                pnb_1word: false,
                cnsm: false,
                pncn: 0,
                scn: 0,
                splt: 0,
                cram_offset: 0,
                priority: 0,
                cc_en: false,
                cc_ratio: 0,
                wctl: 0,
                wctl_active: false,
                rpw_wctl: 0,
                rpmd: 0,
                ra: RbgParamTable::default(),
                rb: RbgParamTable::default(),
            };
        }

        let tpon = if is_rbg1 {
            (bgon & (1 << 8)) != 0
        } else {
            (bgon & (1 << 12)) != 0
        };
        let mosaic_en = (vdp2.reg(vdp2_reg::MZCTL) & (if is_rbg1 { 1 << 0 } else { 1 << 4 })) != 0;

        let (char_2x2, bitmap_en, bmsz, color_mode, bmp_pal, pncn, cram_offset, cc_en, cc_ratio, wctl) =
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
                    (vdp2.reg(vdp2_reg::CCCTL) & (1 << 4)) != 0,
                    vdp2.bg_cc_ratio(4),
                    (vdp2.reg(vdp2_reg::WCTLC) & 0xFF) as u8,
                )
            };

        let (bm_w, bm_h) = if bmsz == 0 { (512, 256) } else { (512, 512) };
        let pnb_1word = (pncn & 0x8000) != 0;
        let cnsm = (pncn & 0x4000) != 0;
        let rpmd = (vdp2.reg(vdp2_reg::RPMD) & 3) as u8;

        // Only decode the rotation parameter table(s) actually referenced by `is_rbg1`/`rpmd`.
        let need_ra = !is_rbg1 && rpmd != 1;
        let need_rb = is_rbg1 || rpmd != 0;
        let ra = if need_ra {
            RbgParamTable::from_vdp2(vdp2, false, char_2x2, pnb_1word)
        } else {
            RbgParamTable::default()
        };
        let rb = if need_rb {
            RbgParamTable::from_vdp2(vdp2, true, char_2x2, pnb_1word)
        } else {
            RbgParamTable::default()
        };

        Self {
            active: true,
            is_rbg1,
            layer_id,
            tpon,
            mosaic_h_active: mosaic_en && mz_h > 1,
            mosaic_v_active: mosaic_en && mz_v > 1,
            char_2x2,
            bitmap_en,
            bm_w,
            bm_h,
            bm_w_mask: bm_w - 1,
            bm_h_mask: bm_h - 1,
            color_mode,
            bmp_pal,
            pnb_1word,
            cnsm,
            pncn,
            scn: (pncn & 0x1F) as u32,
            splt: ((pncn >> 5) & 7) as usize,
            cram_offset,
            priority,
            cc_en,
            cc_ratio,
            wctl,
            wctl_active: (wctl & 0x2A) != 0,
            rpw_wctl: (vdp2.reg(vdp2_reg::WCTLD) & 0xFF) as u8,
            rpmd,
            ra,
            rb,
        }
    }

    /// Renders this rotation layer across scanline `sample_y` into `(vdp2_top, vdp2_second)`.
    #[allow(clippy::too_many_arguments)]
    fn render_scanline(
        &self,
        vram: &[u8; VDP2_VRAM_BYTES],
        cram_lut: &[u32; 2048],
        w: usize,
        sample_y: usize,
        mz_h: usize,
        mz_v: usize,
        w0_span: Option<(i32, i32)>,
        w1_span: Option<(i32, i32)>,
        sp_flags: &[u8; MAX_LINE_WIDTH],
        line_has_sw: bool,
        vdp2_top: &mut [LineSample; MAX_LINE_WIDTH],
        vdp2_second: &mut [LineSample; MAX_LINE_WIDTH],
        is_first_layer: bool,
    ) {
        let ry = if self.mosaic_v_active {
            sample_y - (sample_y % mz_v)
        } else {
            sample_y
        };
        let pri = self.priority;
        let lid = self.layer_id;
        let cc_ratio = self.cc_ratio;
        let cc_en = self.cc_en;

        // Fast path: single parameter table (RA or RB), no coeff table, wrap over_mode=0,
        // unwindowed, non-mosaic-H, 8x8 1-word cell mode (4bpp or 8bpp).
        let single_param = self.is_rbg1 || self.rpmd <= 1;
        if single_param
            && !self.bitmap_en
            && !self.char_2x2
            && self.pnb_1word
            && !self.mosaic_h_active
            && !self.wctl_active
            && (self.color_mode == 0 || self.color_mode == 1)
        {
            let tbl = if self.is_rbg1 || self.rpmd == 1 {
                &self.rb
            } else {
                &self.ra
            };
            if !tbl.kt_en && tbl.over_mode == 0 {
                let p = &tbl.p;
                let fy = ry as f32;
                let xs_y = p.xst + p.dxst * fy;
                let ys_y = p.yst + p.dyst * fy;
                let px = p.px;
                let py = p.py;
                let dx = p.dx;
                let dy = p.dy;
                let mat_a = p.mat_a;
                let mat_b = p.mat_b;
                let mat_d = p.mat_d;
                let mat_e = p.mat_e;
                let mat_c_z = tbl.mat_c_z;
                let mat_f_z = tbl.mat_f_z;
                let kx = p.kx;
                let ky = p.ky;
                let xp = tbl.xp_base;
                let yp = tbl.yp_base;

                // Validate endpoint finiteness once per scanline.
                let check_finite = |fx: f32| -> bool {
                    let xs = xs_y + dx * fx;
                    let ys = ys_y + dy * fx;
                    let mx_f = kx * (mat_a * (xs - px) + mat_b * (ys - py) + mat_c_z) + xp;
                    let my_f = ky * (mat_d * (xs - px) + mat_e * (ys - py) + mat_f_z) + yp;
                    mx_f.is_finite() && my_f.is_finite()
                };

                if w > 0 && check_finite(0.0) && check_finite((w - 1) as f32) {
                    let total_w_mask = tbl.total_w_mask;
                    let total_h_mask = tbl.total_h_mask;
                    let page_row_shift = tbl.page_row_shift;
                    let page_bases = &tbl.page_bases;
                    let scn_base = self.scn << 10;
                    let scn_cnsm_base = (self.scn & 0x1C) << 10;
                    let cram_splt_base = self.cram_offset + (self.splt << 8);
                    let tpon = self.tpon;
                    let cnsm = self.cnsm;
                    let is_4bpp = self.color_mode == 0;

                    let mut last_cell_addr = usize::MAX;
                    let mut last_char_base = 0u32;
                    let mut last_pal_cram_base = 0usize;
                    let mut last_h_flip = false;
                    let mut last_v_flip = false;

                    for x in 0..w {
                        if !is_first_layer && vdp2_second[x].priority >= pri {
                            continue;
                        }
                        let fx = x as f32;
                        let xs = xs_y + dx * fx;
                        let ys = ys_y + dy * fx;
                        let xsp = mat_a * (xs - px) + mat_b * (ys - py) + mat_c_z;
                        let ysp = mat_d * (xs - px) + mat_e * (ys - py) + mat_f_z;
                        let mx = (floor_to_i32(kx * xsp + xp) as usize) & total_w_mask;
                        let my = (floor_to_i32(ky * ysp + yp) as usize) & total_h_mask;

                        let page_base =
                            page_bases[(((my >> 9) << page_row_shift) | (mx >> 9)) & 63] as usize;
                        let cell_addr =
                            (page_base + ((((my & 504) << 3) | ((mx & 504) >> 3)) << 1))
                                & ((VDP2_VRAM_MASK & !1) as usize);

                        if cell_addr != last_cell_addr {
                            last_cell_addr = cell_addr;
                            let w0 = u16::from_be_bytes([vram[cell_addr], vram[cell_addr + 1]]);
                            let (hf, vf, char_num) = if !cnsm {
                                (
                                    (w0 & 0x0400) != 0,
                                    (w0 & 0x0800) != 0,
                                    scn_base | (w0 & 0x03FF) as u32,
                                )
                            } else {
                                (false, false, scn_cnsm_base | (w0 & 0x0FFF) as u32)
                            };
                            let pal_lo = ((w0 >> 12) & 0xF) as usize;
                            last_h_flip = hf;
                            last_v_flip = vf;
                            last_char_base = char_num << 5;
                            last_pal_cram_base = if is_4bpp {
                                cram_splt_base + (pal_lo << 4)
                            } else {
                                self.cram_offset + ((pal_lo & 7) << 8)
                            };
                        }

                        let lx = mx & 7;
                        let ly = my & 7;
                        let cx = if last_h_flip { 7 - lx } else { lx };
                        let cy = if last_v_flip { 7 - ly } else { ly };

                        let rgb = if is_4bpp {
                            let b = vram[(last_char_base
                                .wrapping_add(((cy << 2) + (cx >> 1)) as u32)
                                & VDP2_VRAM_MASK)
                                as usize];
                            let nib = if (cx & 1) == 0 { b >> 4 } else { b & 0xF } as usize;
                            if nib == 0 && !tpon {
                                continue;
                            }
                            cram_rgb(cram_lut, last_pal_cram_base + nib)
                        } else {
                            let idx = vram[(last_char_base.wrapping_add(((cy << 3) + cx) as u32)
                                & VDP2_VRAM_MASK)
                                as usize] as usize;
                            if idx == 0 && !tpon {
                                continue;
                            }
                            cram_rgb(cram_lut, last_pal_cram_base + idx)
                        };

                        let sample = LineSample::new(rgb, pri, lid, cc_ratio, cc_en);
                        if is_first_layer {
                            vdp2_top[x] = sample;
                        } else {
                            merge_vdp2_sample(&mut vdp2_top[x], &mut vdp2_second[x], sample);
                        }
                    }
                    return;
                }
            }
        }

        // General path: handles RPMD=2/3, coefficient tables (horizon/perspective), bitmap,
        // over_mode 1/2/3, 2x2 cells, 2-word PNB, RGB555/RGB888, mosaic, and windows.
        for x in 0..w {
            if !is_first_layer && vdp2_second[x].priority >= pri {
                continue;
            }
            let in_sw = line_has_sw && (sp_flags[x] & SP_FLAG_IN_SW) != 0;
            if self.wctl_active
                && !Vdp2::eval_window_ctrl(self.wctl, x as i32, w0_span, w1_span, in_sw)
            {
                continue;
            }
            let rx = if self.mosaic_h_active {
                x - (x % mz_h)
            } else {
                x
            };
            if let Some(rgb) =
                self.sample_pixel_general(vram, cram_lut, rx, ry, w0_span, w1_span, in_sw)
            {
                let sample = LineSample::new(rgb, pri, lid, cc_ratio, cc_en);
                if is_first_layer {
                    vdp2_top[x] = sample;
                } else {
                    merge_vdp2_sample(&mut vdp2_top[x], &mut vdp2_second[x], sample);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_pixel_general(
        &self,
        vram: &[u8; VDP2_VRAM_BYTES],
        cram_lut: &[u32; 2048],
        sx: usize,
        sy: usize,
        w0_span: Option<(i32, i32)>,
        w1_span: Option<(i32, i32)>,
        in_sw: bool,
    ) -> Option<[u8; 3]> {
        let (tbl, pre_coeff) = if self.is_rbg1 {
            (&self.rb, None)
        } else {
            match self.rpmd {
                0 => (&self.ra, None),
                1 => (&self.rb, None),
                2 => {
                    let (c_val, trans) = self.ra.eval_coeff(vram, sx, sy);
                    if trans {
                        (&self.rb, None)
                    } else {
                        (&self.ra, Some((c_val, false)))
                    }
                }
                _ => {
                    if Vdp2::eval_window_ctrl(self.rpw_wctl, sx as i32, w0_span, w1_span, in_sw) {
                        (&self.ra, None)
                    } else {
                        (&self.rb, None)
                    }
                }
            }
        };

        let (coeff_val, coeff_trans) = match pre_coeff {
            Some(pair) => pair,
            None => tbl.eval_coeff(vram, sx, sy),
        };
        if coeff_trans {
            return None;
        }

        let p = &tbl.p;
        let fx = sx as f32;
        let fy = sy as f32;
        let xs = p.xst + p.dxst * fy + p.dx * fx;
        let ys = p.yst + p.dyst * fy + p.dy * fx;

        let mut xp = tbl.xp_base;
        let yp = tbl.yp_base;

        let xsp = p.mat_a * (xs - p.px) + p.mat_b * (ys - p.py) + tbl.mat_c_z;
        let ysp = p.mat_d * (xs - p.px) + p.mat_e * (ys - p.py) + tbl.mat_f_z;

        let mut kx = p.kx;
        let mut ky = p.ky;
        if let Some(k) = coeff_val {
            match tbl.kt_mode {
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
            if out_of_bounds && tbl.over_mode >= 2 {
                return None;
            }
            let bx = (mx_i as usize) & self.bm_w_mask;
            let by = (my_i as usize) & self.bm_h_mask;
            return sample_bitmap_pixel(
                vram,
                cram_lut,
                tbl.bm_base,
                self.bm_w,
                bx,
                by,
                self.color_mode,
                self.bmp_pal,
                self.cram_offset,
                self.tpon,
            );
        }

        let out_of_area = match tbl.over_mode {
            0 => false,
            3 => mx_i < 0 || my_i < 0 || mx_i >= 512 || my_i >= 512,
            _ => mx_i < 0 || my_i < 0 || mx_i >= tbl.total_w || my_i >= tbl.total_h,
        };

        if out_of_area {
            match tbl.over_mode {
                1 => {
                    let cell_mask = if self.char_2x2 { 15 } else { 7 };
                    let cx = (mx_i as usize) & cell_mask;
                    let cy = (my_i as usize) & cell_mask;
                    return sample_character_from_pattern1(
                        vram,
                        cram_lut,
                        tbl.ovpnr,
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

        let mx = (mx_i as usize) & tbl.total_w_mask;
        let my = (my_i as usize) & tbl.total_h_mask;
        let page_base = tbl.page_bases[(((my >> 9) << tbl.page_row_shift) | (mx >> 9)) & 63];
        sample_cell_page_pixel_fast(
            vram,
            cram_lut,
            page_base,
            mx & 511,
            my & 511,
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

#[inline(always)]
fn merge_vdp2_sample(top: &mut LineSample, second: &mut LineSample, sample: LineSample) {
    if sample.priority > top.priority {
        *second = *top;
        *top = sample;
    } else if sample.priority > second.priority {
        *second = sample;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_bitmap_pixel(
    vram: &[u8; VDP2_VRAM_BYTES],
    cram_lut: &[u32; 2048],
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
            let b = vram_u8(vram, base.wrapping_add((pixel_idx >> 1) as u32));
            let nib = if (pixel_idx & 1) == 0 { b >> 4 } else { b & 0xF } as usize;
            if nib == 0 && !tpon {
                return None;
            }
            Some(cram_rgb(cram_lut, cram_offset + (bmp_pal << 4) + nib))
        }
        1 => {
            let idx = vram_u8(vram, base.wrapping_add(pixel_idx as u32)) as usize;
            if idx == 0 && !tpon {
                return None;
            }
            Some(cram_rgb(cram_lut, cram_offset + (bmp_pal << 8) + idx))
        }
        2 => {
            let word = vram_u16(vram, base.wrapping_add((pixel_idx * 2) as u32));
            let idx = (word & 0x7FF) as usize;
            if idx == 0 && !tpon {
                return None;
            }
            Some(cram_rgb(cram_lut, cram_offset + idx))
        }
        3 => {
            let word = vram_u16(vram, base.wrapping_add((pixel_idx * 2) as u32));
            if (word & 0x8000) == 0 && !tpon {
                return None;
            }
            let c = decode_saturn_rgb555(word, 255);
            Some([c[0], c[1], c[2]])
        }
        _ => {
            let word = vram_u32(vram, base.wrapping_add((pixel_idx * 4) as u32));
            if (word & 0x8000_0000) == 0 && !tpon {
                return None;
            }
            let c = decode_saturn_rgb888(word, 255);
            Some([c[0], c[1], c[2]])
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_cell_page_pixel_fast(
    vram: &[u8; VDP2_VRAM_BYTES],
    cram_lut: &[u32; 2048],
    page_base: u32,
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
    let (cell_idx, local_x, local_y) = if char_2x2 {
        (((py >> 4) << 5) | (px >> 4), px & 15, py & 15)
    } else {
        (((py >> 3) << 6) | (px >> 3), px & 7, py & 7)
    };

    if pnb_1word {
        let w0 = vram_u16(vram, page_base.wrapping_add((cell_idx * 2) as u32));
        sample_character_from_pattern1(
            vram,
            cram_lut,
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
        let w0 = vram_u16(vram, off);
        let w1 = vram_u16(vram, off.wrapping_add(2));
        let v_flip = (w0 & 0x8000) != 0;
        let h_flip = (w0 & 0x4000) != 0;
        let palette = (w0 & 0x7F) as usize;
        let char_num = (w1 & 0x7FFF) as u32;
        sample_character_pixels(
            vram,
            cram_lut,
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
#[inline]
fn sample_character_from_pattern1(
    vram: &[u8; VDP2_VRAM_BYTES],
    cram_lut: &[u32; 2048],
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
        vram,
        cram_lut,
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
#[inline]
fn sample_character_pixels(
    vram: &[u8; VDP2_VRAM_BYTES],
    cram_lut: &[u32; 2048],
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
            let b = vram_u8(vram, sub_base.wrapping_add((cy * 4 + (cx >> 1)) as u32));
            let nib = if (cx & 1) == 0 { b >> 4 } else { b & 0xF } as usize;
            if nib == 0 && !tpon {
                return None;
            }
            Some(cram_rgb(cram_lut, cram_offset + (palette << 4) + nib))
        }
        1 => {
            let idx = vram_u8(vram, sub_base.wrapping_add((cy * 8 + cx) as u32)) as usize;
            if idx == 0 && !tpon {
                return None;
            }
            let pal_bank = (palette & 0x70) << 4;
            Some(cram_rgb(cram_lut, cram_offset + pal_bank + idx))
        }
        2 => {
            let word = vram_u16(vram, sub_base.wrapping_add(((cy * 8 + cx) * 2) as u32));
            let idx = (word & 0x7FF) as usize;
            if idx == 0 && !tpon {
                return None;
            }
            Some(cram_rgb(cram_lut, cram_offset + idx))
        }
        3 => {
            let word = vram_u16(vram, sub_base.wrapping_add(((cy * 8 + cx) * 2) as u32));
            if (word & 0x8000) == 0 && !tpon {
                return None;
            }
            let c = decode_saturn_rgb555(word, 255);
            Some([c[0], c[1], c[2]])
        }
        _ => {
            let word = vram_u32(vram, sub_base.wrapping_add(((cy * 8 + cx) * 4) as u32));
            if (word & 0x8000_0000) == 0 && !tpon {
                return None;
            }
            let c = decode_saturn_rgb888(word, 255);
            Some([c[0], c[1], c[2]])
        }
    }
}

/// Precomputed per-frame shading / color-calc / shadow / color-offset constants.
struct ShadeParams {
    lnclen: u16,
    has_lncl: bool,
    lncl_cc_ratio: u8,
    sdctl: u16,
    tpsdyl: bool,
    cc_additive: bool,
    cc_second_ratio: bool,
    cc_wctl: u8,
    cc_wctl_active: bool,
    any_cc_enabled: bool,
    color_offsets: [[i32; 3]; 8],
    layer_has_offset: [bool; 8],
    any_color_offset: bool,
}

impl ShadeParams {
    #[inline(always)]
    fn shade(
        &self,
        top: LineSample,
        mut second: LineSample,
        line_color_rgb: [u8; 3],
        normal_shadow: bool,
        msb_shadow: bool,
        cc_win_ok: bool,
    ) -> [u8; 3] {
        let top_layer_idx = (top.layer & 7) as usize;
        if self.has_lncl {
            let lncl_bit = LNCL_BITS[top_layer_idx];
            if lncl_bit != 0 && (self.lnclen & lncl_bit) != 0 {
                second = LineSample::new(
                    line_color_rgb,
                    0,
                    LayerId::LineColor,
                    self.lncl_cc_ratio,
                    false,
                );
            }
        }

        let mut rgb = top.rgb;

        if self.any_cc_enabled && top.cc_enabled != 0 && cc_win_ok {
            if self.cc_additive {
                rgb = [
                    rgb[0].saturating_add(second.rgb[0]),
                    rgb[1].saturating_add(second.rgb[1]),
                    rgb[2].saturating_add(second.rgb[2]),
                ];
            } else {
                let ratio = if self.cc_second_ratio {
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

        if normal_shadow || msb_shadow {
            let shadow_bit = SHADOW_BITS[top_layer_idx];
            let shadow_enabled_on_top = shadow_bit != 0 && (self.sdctl & shadow_bit) != 0;
            if (normal_shadow && shadow_enabled_on_top)
                || (msb_shadow && (shadow_enabled_on_top || self.tpsdyl))
            {
                rgb = [rgb[0] >> 1, rgb[1] >> 1, rgb[2] >> 1];
            }
        }

        if self.any_color_offset && self.layer_has_offset[top_layer_idx] {
            let offset = self.color_offsets[top_layer_idx];
            rgb = [
                clamp_i32(rgb[0] as i32 + offset[0], 0, 255) as u8,
                clamp_i32(rgb[1] as i32 + offset[1], 0, 255) as u8,
                clamp_i32(rgb[2] as i32 + offset[2], 0, 255) as u8,
            ];
        }

        rgb
    }
}

/// Fast-scans a VDP1 scanline byte slice to detect whether every pixel is zero (`0x00`).
#[inline]
fn slice_is_all_zero(bytes: &[u8]) -> bool {
    let chunks = bytes.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        if u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) != 0 {
            return false;
        }
    }
    rem.iter().all(|&b| b == 0)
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
    let mut out = SaturnCompositeOutput::default();
    render_vdp2_composite_into(vdp2, vdp1, deinterlace, use_draw_fb_fallback, &mut out);
    out
}

/// Renders the complete VDP2 + VDP1 composite frame directly into a reusable
/// [`SaturnCompositeOutput`] scratch buffer (eliminating per-frame heap allocations).
pub fn render_vdp2_composite_into(
    vdp2: &mut Vdp2,
    vdp1: &Vdp1,
    deinterlace: DeinterlaceMode,
    use_draw_fb_fallback: bool,
    out: &mut SaturnCompositeOutput,
) {
    let (width, height) = vdp2.display_dimensions();
    let w = (width as usize).min(MAX_LINE_WIDTH);
    let h = height as usize;
    let pixel_count = w * h;
    let byte_len = pixel_count * 4;

    if out.rgba.len() != byte_len {
        out.rgba.resize(byte_len, 0);
    }
    if out.vdp2_back_rgba.len() != byte_len {
        out.vdp2_back_rgba.resize(byte_len, 0);
    }
    if out.vdp2_front_rgba.len() != byte_len {
        out.vdp2_front_rgba.clear();
        out.vdp2_front_rgba.resize(byte_len, 0);
    } else if out.has_front_overlay {
        out.vdp2_front_rgba.fill(0);
    }
    out.width = width;
    out.height = height;
    out.has_front_overlay = false;

    if !vdp2.display_enabled() {
        let bdclmd = (vdp2.reg(vdp2_reg::TVMD) & 0x0100) != 0;
        let row_bytes = w * 4;
        for y in 0..h {
            let col = if bdclmd {
                vdp2.back_screen_color(y)
            } else {
                [0, 0, 0, 255]
            };
            let row_start = y * row_bytes;
            let row_end = row_start + row_bytes;
            for dst in out.rgba[row_start..row_end].chunks_exact_mut(4) {
                dst.copy_from_slice(&col);
            }
            out.vdp2_back_rgba[row_start..row_end]
                .copy_from_slice(&out.rgba[row_start..row_end]);
        }
        return;
    }

    if vdp2.vram.len() != VDP2_VRAM_BYTES {
        vdp2.vram.resize(VDP2_VRAM_BYTES, 0);
    }
    // Synchronize the 2048-entry CRAM RGBA8888 LUT lazily (only rebuilt when `cram_epoch` changes).
    let _ = vdp2.ensure_cram_rgba_lut();

    let dbl_interlace = vdp2.is_double_interlace();
    let odd_field = vdp2.odd_field;
    if dbl_interlace && deinterlace == DeinterlaceMode::Weave && vdp2.weave_dims != (width, height) {
        vdp2.weave_buf = vec![0u8; byte_len];
        vdp2.weave_dims = (width, height);
    }

    let mzctl = vdp2.reg(vdp2_reg::MZCTL);
    let mz_h = (((mzctl >> 8) & 0xF) as usize) + 1;
    let mz_v = (((mzctl >> 12) & 0xF) as usize) + 1;

    let nbg = [
        NbgState::from_vdp2(vdp2, 0, mz_h, mz_v),
        NbgState::from_vdp2(vdp2, 1, mz_h, mz_v),
        NbgState::from_vdp2(vdp2, 2, mz_h, mz_v),
        NbgState::from_vdp2(vdp2, 3, mz_h, mz_v),
    ];
    let rbg0 = RbgState::from_vdp2(vdp2, false, mz_h, mz_v);
    let rbg1 = RbgState::from_vdp2(vdp2, true, mz_h, mz_v);

    let is_8bpp = vdp1.regs.is_8bpp();
    let sp_dec = SpriteDecoder::from_vdp2(vdp2, is_8bpp);

    let ccctl = vdp2.reg(vdp2_reg::CCCTL);
    let cc_wctl = ((vdp2.reg(vdp2_reg::WCTLD) >> 8) & 0xFF) as u8;
    let lnclen = vdp2.reg(vdp2_reg::LNCLEN);
    let sdctl = vdp2.reg(vdp2_reg::SDCTL);

    let mut color_offsets = [[0i32; 3]; 8];
    let mut layer_has_offset = [false; 8];
    let mut any_color_offset = false;
    for i in 0..7usize {
        let off = vdp2.color_offset_for_layer(i as u8);
        color_offsets[i] = off;
        if off != [0, 0, 0] {
            layer_has_offset[i] = true;
            any_color_offset = true;
        }
    }
    // LineColor uses the Back Screen color offset bit (5).
    color_offsets[7] = color_offsets[5];
    layer_has_offset[7] = layer_has_offset[5];

    let any_cc_enabled = sp_dec.sp_cc_global
        || (rbg0.active && rbg0.cc_en)
        || (rbg1.active && rbg1.cc_en)
        || (!rbg1.active && nbg[0].active && nbg[0].cc_en)
        || (nbg[1].active && nbg[1].cc_en)
        || (nbg[2].active && nbg[2].cc_en)
        || (nbg[3].active && nbg[3].cc_en);

    let shade_params = ShadeParams {
        lnclen,
        has_lncl: lnclen != 0,
        lncl_cc_ratio: vdp2.bg_cc_ratio(5),
        sdctl,
        tpsdyl: (sdctl & 0x0100) != 0,
        cc_additive: (ccctl & 0x0100) != 0,
        cc_second_ratio: (ccctl & 0x1000) != 0,
        cc_wctl,
        cc_wctl_active: (cc_wctl & 0x2A) != 0,
        any_cc_enabled,
        color_offsets,
        layer_has_offset,
        any_color_offset,
    };

    let back_cc_ratio = vdp2.bg_cc_ratio(6);

    // Precompute Back Screen & Line Color Screen parameters.
    let bktau = vdp2.reg(vdp2_reg::BKTAU);
    let bktal = vdp2.reg(vdp2_reg::BKTAL);
    let back_per_line = (bktau & 0x8000) != 0;
    let back_base = ((((bktau & 0x7) as u32) << 16) | (bktal as u32)) << 1;

    let lctau = vdp2.reg(vdp2_reg::LCTAU);
    let lctal = vdp2.reg(vdp2_reg::LCTAL);
    let lncl_per_line = (lctau & 0x8000) != 0;
    let lncl_base = ((((lctau & 0x7) as u32) << 16) | (lctal as u32)) << 1;

    // Determine whether W0 / W1 window spans need per-scanline evaluation at all.
    let any_w0_w1 = (sp_dec.sp_wctl & 0x0A) != 0
        || (shade_params.cc_wctl & 0x0A) != 0
        || (rbg0.active && ((rbg0.wctl & 0x0A) != 0 || (rbg0.rpmd == 3 && (rbg0.rpw_wctl & 0x0A) != 0)))
        || (rbg1.active && (rbg1.wctl & 0x0A) != 0)
        || (!rbg1.active && nbg[0].active && (nbg[0].wctl & 0x0A) != 0)
        || (nbg[1].active && (nbg[1].wctl & 0x0A) != 0)
        || (nbg[2].active && (nbg[2].wctl & 0x0A) != 0)
        || (nbg[3].active && (nbg[3].wctl & 0x0A) != 0);

    // Precompute rectangular / line window register parameters once per frame.
    let is_hires = vdp2.is_hires();
    let w0_y0 = (vdp2.reg(vdp2_reg::WPSY0) & 0x1FF) as usize;
    let w0_y1 = (vdp2.reg(vdp2_reg::WPEY0) & 0x1FF) as usize;
    let w0_lwu = vdp2.reg(vdp2_reg::LWTA0U);
    let w0_line_en = (w0_lwu & 0x8000) != 0;
    let w0_lw_base = ((((w0_lwu & 0x7) as u32) << 16) | (vdp2.reg(vdp2_reg::LWTA0L) as u32)) << 1;
    let w0_rect_sx = vdp2.reg(vdp2_reg::WPSX0) & 0x3FF;
    let w0_rect_ex = vdp2.reg(vdp2_reg::WPEX0) & 0x3FF;
    let w0_rect_span = {
        let (sx, ex) = if is_hires {
            (w0_rect_sx as i32, w0_rect_ex as i32)
        } else {
            ((w0_rect_sx >> 1) as i32, (w0_rect_ex >> 1) as i32)
        };
        if sx > ex { None } else { Some((sx, ex)) }
    };

    let w1_y0 = (vdp2.reg(vdp2_reg::WPSY1) & 0x1FF) as usize;
    let w1_y1 = (vdp2.reg(vdp2_reg::WPEY1) & 0x1FF) as usize;
    let w1_lwu = vdp2.reg(vdp2_reg::LWTA1U);
    let w1_line_en = (w1_lwu & 0x8000) != 0;
    let w1_lw_base = ((((w1_lwu & 0x7) as u32) << 16) | (vdp2.reg(vdp2_reg::LWTA1L) as u32)) << 1;
    let w1_rect_sx = vdp2.reg(vdp2_reg::WPSX1) & 0x3FF;
    let w1_rect_ex = vdp2.reg(vdp2_reg::WPEX1) & 0x3FF;
    let w1_rect_span = {
        let (sx, ex) = if is_hires {
            (w1_rect_sx as i32, w1_rect_ex as i32)
        } else {
            ((w1_rect_sx >> 1) as i32, (w1_rect_ex >> 1) as i32)
        };
        if sx > ex { None } else { Some((sx, ex)) }
    };

    // Disjoint field borrows from `vdp2` so `vram`, `cram_lut`, and `weave_buf` coexist cleanly.
    let vram: &[u8; VDP2_VRAM_BYTES] = vdp2
        .vram
        .as_slice()
        .try_into()
        .expect("VDP2 VRAM is always 512 KiB");
    let cram_lut: &[u32; 2048] = vdp2
        .cram_rgba_lut
        .as_slice()
        .try_into()
        .expect("VDP2 CRAM LUT is always 2048 entries");
    let weave_buf = &mut vdp2.weave_buf;

    let back_rgb_const = if !back_per_line {
        let c = decode_saturn_rgb555(vram_u16(vram, back_base), 255);
        [c[0], c[1], c[2]]
    } else {
        [0, 0, 0]
    };
    let lncl_rgb_const = if shade_params.has_lncl && !lncl_per_line {
        cram_rgb(cram_lut, (vram_u16(vram, lncl_base) & 0x7FF) as usize)
    } else {
        [0, 0, 0]
    };

    // Pre-select VDP1 framebuffer slice and stride once per frame.
    let vdp1_fb = if use_draw_fb_fallback && !vdp1.has_swapped_capture {
        vdp1.draw_fb()
    } else {
        vdp1.display_fb()
    };
    let vdp1_stride = vdp1.regs.fb_stride_pixels();
    let vdp1_max_h = vdp1.regs.fb_max_height();
    let vdp1_copy_w = w.min(vdp1_stride);

    // L1-cache-resident stack scanline buffers (zero heap allocations).
    let init_sample = LineSample::new([0, 0, 0], 0, LayerId::Back, back_cc_ratio, false);
    let mut vdp2_top = [init_sample; MAX_LINE_WIDTH];
    let mut vdp2_second = [init_sample; MAX_LINE_WIDTH];
    let mut sp_samples = [init_sample; MAX_LINE_WIDTH];
    let mut sp_flags = [0u8; MAX_LINE_WIDTH];

    let row_bytes = w * 4;
    let simple_vdp2_passthrough =
        !shade_params.has_lncl && !shade_params.any_cc_enabled && !shade_params.any_color_offset;

    for y in 0..h {
        let row_start = y * row_bytes;
        let row_end = row_start + row_bytes;

        // In Bob deinterlace mode during double-density interlace, map alternate scanlines to active field.
        let sample_y = if dbl_interlace && deinterlace == DeinterlaceMode::Bob {
            let base_y = y & !1;
            if odd_field {
                (base_y + 1).min(h - 1)
            } else {
                base_y
            }
        } else {
            y
        };

        // In Weave mode during double-density interlace, reuse previous field's opposite parity lines.
        if dbl_interlace && deinterlace == DeinterlaceMode::Weave {
            let line_is_odd = (y & 1) != 0;
            if line_is_odd != odd_field && weave_buf.len() == byte_len && weave_buf[row_start + 3] != 0
            {
                out.rgba[row_start..row_end].copy_from_slice(&weave_buf[row_start..row_end]);
                out.vdp2_back_rgba[row_start..row_end]
                    .copy_from_slice(&weave_buf[row_start..row_end]);
                continue;
            }
        }

        let back_rgb = if back_per_line {
            let c = decode_saturn_rgb555(
                vram_u16(vram, back_base.wrapping_add((sample_y as u32) * 2)),
                255,
            );
            [c[0], c[1], c[2]]
        } else {
            back_rgb_const
        };

        let line_color_rgb = if shade_params.has_lncl {
            if lncl_per_line {
                let idx = (vram_u16(vram, lncl_base.wrapping_add((sample_y as u32) * 2)) & 0x7FF)
                    as usize;
                cram_rgb(cram_lut, idx)
            } else {
                lncl_rgb_const
            }
        } else {
            [0, 0, 0]
        };

        let (w0_span, w1_span) = if any_w0_w1 {
            let s0 = if w0_line_en {
                let off = w0_lw_base.wrapping_add((sample_y as u32) * 4);
                let rsx = vram_u16(vram, off) & 0x3FF;
                let rex = vram_u16(vram, off.wrapping_add(2)) & 0x3FF;
                let (sx, ex) = if is_hires {
                    (rsx as i32, rex as i32)
                } else {
                    ((rsx >> 1) as i32, (rex >> 1) as i32)
                };
                if sx > ex { None } else { Some((sx, ex)) }
            } else if sample_y < w0_y0 || sample_y > w0_y1 {
                None
            } else {
                w0_rect_span
            };
            let s1 = if w1_line_en {
                let off = w1_lw_base.wrapping_add((sample_y as u32) * 4);
                let rsx = vram_u16(vram, off) & 0x3FF;
                let rex = vram_u16(vram, off.wrapping_add(2)) & 0x3FF;
                let (sx, ex) = if is_hires {
                    (rsx as i32, rex as i32)
                } else {
                    ((rsx >> 1) as i32, (rex >> 1) as i32)
                };
                if sx > ex { None } else { Some((sx, ex)) }
            } else if sample_y < w1_y0 || sample_y > w1_y1 {
                None
            } else {
                w1_rect_span
            };
            (s0, s1)
        } else {
            (None, None)
        };

        // ---- Step 1: Scan & decode VDP1 sprite scanline (fast-skip empty rows!) ----
        let vdp1_y = if dbl_interlace && vdp1_max_h <= 256 {
            sample_y >> 1
        } else {
            sample_y
        };
        let mut line_has_sw = false;
        let mut line_has_sprite_or_shadow = false;

        if vdp1_y < vdp1_max_h && vdp1_copy_w > 0 {
            if is_8bpp {
                let r_start = vdp1_y * vdp1_stride;
                let r_end = (r_start + vdp1_copy_w).min(vdp1_fb.len());
                if r_start < r_end && !slice_is_all_zero(&vdp1_fb[r_start..r_end]) {
                    let row = &vdp1_fb[r_start..r_end];
                    let valid_w = row.len();
                    for x in 0..valid_w {
                        let raw = row[x] as u16;
                        if raw == 0 {
                            sp_flags[x] = 0;
                            continue;
                        }
                        let sp = sp_dec.decode_fast(raw, cram_lut);
                        let mut fl = 0u8;
                        if sp.sprite_window {
                            fl |= SP_FLAG_IN_SW;
                            line_has_sw = true;
                        }
                        if sp.is_normal_shadow {
                            fl |= SP_FLAG_NORMAL_SHADOW;
                            line_has_sprite_or_shadow = true;
                        }
                        if sp.msb_shadow {
                            fl |= SP_FLAG_MSB_SHADOW;
                            line_has_sprite_or_shadow = true;
                        }
                        if sp.visible
                            && sp.priority > 0
                            && (!sp_dec.sp_wctl_active
                                || Vdp2::eval_window_ctrl(
                                    sp_dec.sp_wctl,
                                    x as i32,
                                    w0_span,
                                    w1_span,
                                    sp.sprite_window,
                                ))
                        {
                            fl |= SP_FLAG_ACTIVE;
                            line_has_sprite_or_shadow = true;
                            sp_samples[x] = LineSample::new(
                                sp.rgb,
                                sp.priority,
                                LayerId::Sprite,
                                sp.cc_ratio,
                                sp_dec.sp_cc_global && sp.cc_cond_ok,
                            );
                        }
                        sp_flags[x] = fl;
                    }
                    for fl in &mut sp_flags[valid_w..w] {
                        *fl = 0;
                    }
                }
            } else {
                let r_start = vdp1_y * vdp1_stride * 2;
                let r_end = (r_start + vdp1_copy_w * 2).min(vdp1_fb.len());
                if r_start + 1 < r_end && !slice_is_all_zero(&vdp1_fb[r_start..r_end]) {
                    let row = &vdp1_fb[r_start..r_end];
                    let valid_w = row.len() / 2;
                    for x in 0..valid_w {
                        let o = x * 2;
                        let raw = u16::from_be_bytes([row[o], row[o + 1]]);
                        if raw == 0 {
                            sp_flags[x] = 0;
                            continue;
                        }
                        let sp = sp_dec.decode_fast(raw, cram_lut);
                        let mut fl = 0u8;
                        if sp.sprite_window {
                            fl |= SP_FLAG_IN_SW;
                            line_has_sw = true;
                        }
                        if sp.is_normal_shadow {
                            fl |= SP_FLAG_NORMAL_SHADOW;
                            line_has_sprite_or_shadow = true;
                        }
                        if sp.msb_shadow {
                            fl |= SP_FLAG_MSB_SHADOW;
                            line_has_sprite_or_shadow = true;
                        }
                        if sp.visible
                            && sp.priority > 0
                            && (!sp_dec.sp_wctl_active
                                || Vdp2::eval_window_ctrl(
                                    sp_dec.sp_wctl,
                                    x as i32,
                                    w0_span,
                                    w1_span,
                                    sp.sprite_window,
                                ))
                        {
                            fl |= SP_FLAG_ACTIVE;
                            line_has_sprite_or_shadow = true;
                            sp_samples[x] = LineSample::new(
                                sp.rgb,
                                sp.priority,
                                LayerId::Sprite,
                                sp.cc_ratio,
                                sp_dec.sp_cc_global && sp.cc_cond_ok,
                            );
                        }
                        sp_flags[x] = fl;
                    }
                    for fl in &mut sp_flags[valid_w..w] {
                        *fl = 0;
                    }
                }
            }
        }

        // ---- Step 2: Fold active VDP2 layers in exact hardware tie-break order ----
        // Order: RBG0 > RBG1/NBG0 > NBG1 > NBG2 > NBG3 > Back.
        let back_sample = LineSample::new(back_rgb, 0, LayerId::Back, back_cc_ratio, false);
        vdp2_top[..w].fill(back_sample);
        vdp2_second[..w].fill(back_sample);

        let mut is_first_layer = true;

        if rbg0.active {
            rbg0.render_scanline(
                vram,
                cram_lut,
                w,
                sample_y,
                mz_h,
                mz_v,
                w0_span,
                w1_span,
                &sp_flags,
                line_has_sw,
                &mut vdp2_top,
                &mut vdp2_second,
                is_first_layer,
            );
            is_first_layer = false;
        }

        if rbg1.active {
            rbg1.render_scanline(
                vram,
                cram_lut,
                w,
                sample_y,
                mz_h,
                mz_v,
                w0_span,
                w1_span,
                &sp_flags,
                line_has_sw,
                &mut vdp2_top,
                &mut vdp2_second,
                is_first_layer,
            );
            is_first_layer = false;
        } else if nbg[0].active {
            nbg[0].render_scanline(
                vram,
                cram_lut,
                w,
                sample_y,
                mz_h,
                mz_v,
                w0_span,
                w1_span,
                &sp_flags,
                line_has_sw,
                &mut vdp2_top,
                &mut vdp2_second,
                is_first_layer,
            );
            is_first_layer = false;
        }

        for layer in &nbg[1..4] {
            if layer.active {
                layer.render_scanline(
                    vram,
                    cram_lut,
                    w,
                    sample_y,
                    mz_h,
                    mz_v,
                    w0_span,
                    w1_span,
                    &sp_flags,
                    line_has_sw,
                    &mut vdp2_top,
                    &mut vdp2_second,
                    is_first_layer,
                );
                is_first_layer = false;
            }
        }

        // ---- Step 3: Shade & emit scanline into SW RGBA, VDP2 Back, and VDP2 Front ----
        let rgba_row = &mut out.rgba[row_start..row_end];
        let back_row = &mut out.vdp2_back_rgba[row_start..row_end];

        if !line_has_sprite_or_shadow {
            // Fast path: zero sprite/shadow pixels on this scanline => shade ONCE and mirror to back!
            if simple_vdp2_passthrough {
                for (x, dst) in rgba_row.chunks_exact_mut(4).enumerate() {
                    let rgb = vdp2_top[x].rgb;
                    dst[0] = rgb[0];
                    dst[1] = rgb[1];
                    dst[2] = rgb[2];
                    dst[3] = 255;
                }
            } else if !shade_params.cc_wctl_active {
                for (x, dst) in rgba_row.chunks_exact_mut(4).enumerate() {
                    let rgb = shade_params.shade(
                        vdp2_top[x],
                        vdp2_second[x],
                        line_color_rgb,
                        false,
                        false,
                        true,
                    );
                    dst[0] = rgb[0];
                    dst[1] = rgb[1];
                    dst[2] = rgb[2];
                    dst[3] = 255;
                }
            } else {
                for (x, dst) in rgba_row.chunks_exact_mut(4).enumerate() {
                    let in_sw = line_has_sw && (sp_flags[x] & SP_FLAG_IN_SW) != 0;
                    let cc_win_ok = Vdp2::eval_window_ctrl(
                        shade_params.cc_wctl,
                        x as i32,
                        w0_span,
                        w1_span,
                        in_sw,
                    );
                    let rgb = shade_params.shade(
                        vdp2_top[x],
                        vdp2_second[x],
                        line_color_rgb,
                        false,
                        false,
                        cc_win_ok,
                    );
                    dst[0] = rgb[0];
                    dst[1] = rgb[1];
                    dst[2] = rgb[2];
                    dst[3] = 255;
                }
            }
            back_row.copy_from_slice(rgba_row);
        } else {
            let front_row = &mut out.vdp2_front_rgba[row_start..row_end];
            for (x, ((rgba_px, back_px), front_px)) in rgba_row
                .chunks_exact_mut(4)
                .zip(back_row.chunks_exact_mut(4))
                .zip(front_row.chunks_exact_mut(4))
                .enumerate()
            {
                let fl = sp_flags[x];
                let v_top = vdp2_top[x];
                let v_second = vdp2_second[x];
                let cc_win_ok = if shade_params.cc_wctl_active {
                    let in_sw = line_has_sw && (fl & SP_FLAG_IN_SW) != 0;
                    Vdp2::eval_window_ctrl(
                        shade_params.cc_wctl,
                        x as i32,
                        w0_span,
                        w1_span,
                        in_sw,
                    )
                } else {
                    true
                };

                let vdp2_only_rgb = if simple_vdp2_passthrough {
                    v_top.rgb
                } else {
                    shade_params.shade(v_top, v_second, line_color_rgb, false, false, cc_win_ok)
                };

                back_px[0] = vdp2_only_rgb[0];
                back_px[1] = vdp2_only_rgb[1];
                back_px[2] = vdp2_only_rgb[2];
                back_px[3] = 255;

                if (fl & SP_FLAG_SHADE_MASK) == 0 {
                    // No sprite or shadow at this pixel: reuse `vdp2_only_rgb` directly!
                    rgba_px[0] = vdp2_only_rgb[0];
                    rgba_px[1] = vdp2_only_rgb[1];
                    rgba_px[2] = vdp2_only_rgb[2];
                    rgba_px[3] = 255;
                } else {
                    let sp_active = (fl & SP_FLAG_ACTIVE) != 0;
                    let normal_shadow = (fl & SP_FLAG_NORMAL_SHADOW) != 0;
                    let msb_shadow = (fl & SP_FLAG_MSB_SHADOW) != 0;

                    let (top, second, sp_priority) = if sp_active {
                        let sp_s = sp_samples[x];
                        // Sprite wins priority ties against all VDP2 layers.
                        if sp_s.priority >= v_top.priority {
                            (sp_s, v_top, sp_s.priority)
                        } else if sp_s.priority >= v_second.priority {
                            (v_top, sp_s, sp_s.priority)
                        } else {
                            (v_top, v_second, sp_s.priority)
                        }
                    } else {
                        (v_top, v_second, 0)
                    };

                    let final_rgb = shade_params.shade(
                        top,
                        second,
                        line_color_rgb,
                        normal_shadow,
                        msb_shadow,
                        cc_win_ok,
                    );
                    rgba_px[0] = final_rgb[0];
                    rgba_px[1] = final_rgb[1];
                    rgba_px[2] = final_rgb[2];
                    rgba_px[3] = 255;

                    if sp_priority > 0 && v_top.priority > sp_priority {
                        let front_alpha =
                            if v_top.cc_enabled != 0 && cc_win_ok && !shade_params.cc_additive {
                                let top_weight =
                                    32u32.saturating_sub(v_top.cc_ratio.min(31) as u32);
                                ((top_weight * 255 + 16) / 32).min(255) as u8
                            } else {
                                255
                            };
                        front_px[0] = vdp2_only_rgb[0];
                        front_px[1] = vdp2_only_rgb[1];
                        front_px[2] = vdp2_only_rgb[2];
                        front_px[3] = front_alpha;
                        out.has_front_overlay = true;
                    }
                }
            }
        }

        if dbl_interlace && deinterlace == DeinterlaceMode::Weave && weave_buf.len() == byte_len {
            weave_buf[row_start..row_end].copy_from_slice(&out.rgba[row_start..row_end]);
        }
    }
}
