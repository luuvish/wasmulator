// SPDX-License-Identifier: MIT
//! PowerVR2 CLX2 Texture Decoder & 64-bit Content-Hash Cache:
//! - De-twiddling (Morton Z-order, Y in even bits / X in odd bits, including non-square tiles)
//! - VQ 256-entry 2×2 codebook decompression (with mipmap index offset support)
//! - Stride & rectangular non-twiddled layouts
//! - Pixel formats: ARGB1555 (0), RGB565 (1), ARGB4444 (2), YUV422 (3), BumpMap (4),
//!   4bpp Paletted (5), 8bpp Paletted (6)
//! - Hardware mipmap level offset calculation
//! - Deterministic `BTreeMap` 64-bit `xxhash64` content-hash cache

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::regs::{decode_argb1555, decode_argb4444, decode_rgb565, Pvr2Regs};
use crate::vram::{xxhash64, Pvr2Vram, PVR2_VRAM_BYTES, PVR2_VRAM_MASK};

/// Locked `UploadTexture.flags` (`DC_TEX_FLAG`) bit definitions shared with `apps/web`.
pub mod dc_tex_flag {
    pub const CLAMP_U: u16 = 1 << 0;
    pub const CLAMP_V: u16 = 1 << 1;
    pub const FLIP_U: u16 = 1 << 2;
    pub const FLIP_V: u16 = 1 << 3;
    pub const BILINEAR: u16 = 1 << 4;
    pub const IGNORE_TEX_ALPHA: u16 = 1 << 5;
    pub const MIPMAPPED: u16 = 1 << 6;
    pub const PVR_FMT_SHIFT: u16 = 8;
    pub const PVR_FMT_MASK: u16 = 0x0F00;
}

/// PowerVR2 hardware texture pixel format (`TCW` bits `29..=27`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PvrPixelFormat {
    #[default]
    Argb1555 = 0,
    Rgb565 = 1,
    Argb4444 = 2,
    Yuv422 = 3,
    BumpMap = 4,
    Palette4Bpp = 5,
    Palette8Bpp = 6,
}

impl PvrPixelFormat {
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 7 {
            0 => Self::Argb1555,
            1 => Self::Rgb565,
            2 => Self::Argb4444,
            3 => Self::Yuv422,
            4 => Self::BumpMap,
            5 => Self::Palette4Bpp,
            6 => Self::Palette8Bpp,
            _ => Self::Argb1555,
        }
    }

    #[inline]
    pub const fn is_paletted(self) -> bool {
        matches!(self, Self::Palette4Bpp | Self::Palette8Bpp)
    }
}

/// Decoded PowerVR2 Texture Control Word (`TCW`) + TSP texture size & sampling parameters.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextureDescriptor {
    /// Base VRAM byte address (`(tcw & 0x1F_FFFF) << 3`).
    pub vram_addr: u32,
    /// Texture width in texels (`8..=1024`, power of two).
    pub width: u16,
    /// Texture height in texels (`8..=1024`, power of two).
    pub height: u16,
    /// PowerVR2 hardware pixel format (`0..=6`).
    pub format: PvrPixelFormat,
    /// True if mipmapped (`TCW` bit 31).
    pub mipmapped: bool,
    /// True if VQ-compressed with 2048-byte 256-entry 2×2 codebook (`TCW` bit 30).
    pub vq_compressed: bool,
    /// True if stored in linear non-twiddled scan order (`TCW` bit 26, non-paletted only).
    pub non_twiddled: bool,
    /// True if row stride comes from `TEXT_CONTROL` (`TCW` bit 25, non-twiddled non-VQ only).
    pub stride_select: bool,
    /// Palette base offset in `PALETTE_RAM` (`0..1024`, for 4bpp/8bpp paletted textures).
    pub palette_base: u16,
    /// Locked `DC_TEX_FLAG` bitmask for `WGP1` `UploadTexture.flags` & sampling.
    pub upload_flags: u16,
}

impl TextureDescriptor {
    /// Decodes a [`TextureDescriptor`] directly from PowerVR2 TSP & TCW instruction words.
    pub fn from_tsp_tcw(tsp: u32, tcw: u32) -> Self {
        let u_shift = (tsp >> 3) & 7;
        let v_shift = tsp & 7;
        let width = (8u16 << u_shift).min(1024);
        let height = (8u16 << v_shift).min(1024);

        let mipmapped = (tcw & (1 << 31)) != 0;
        let vq_compressed = (tcw & (1 << 30)) != 0;
        let format = PvrPixelFormat::from_bits(tcw >> 27);
        let vram_addr = (tcw & 0x001F_FFFF) << 3;

        let (non_twiddled, stride_select, palette_base) = match format {
            PvrPixelFormat::Palette4Bpp => {
                let bank = ((tcw >> 21) & 0x3F) as u16;
                (false, false, bank * 16)
            }
            PvrPixelFormat::Palette8Bpp => {
                let bank = ((tcw >> 25) & 0x03) as u16;
                (false, false, bank * 256)
            }
            _ => {
                let scan = (tcw & (1 << 26)) != 0;
                let stride = scan && !vq_compressed && ((tcw & (1 << 25)) != 0);
                (scan, stride, 0)
            }
        };

        let clamp_u = (tsp & (1 << 16)) != 0;
        let clamp_v = (tsp & (1 << 15)) != 0;
        let flip_u = (tsp & (1 << 18)) != 0;
        let flip_v = (tsp & (1 << 17)) != 0;
        let filter_mode = (tsp >> 13) & 3;
        let bilinear = filter_mode != 0;
        let ignore_tex_alpha = (tsp & (1 << 19)) != 0;

        let upload_flags = (if clamp_u { dc_tex_flag::CLAMP_U } else { 0 })
            | (if clamp_v { dc_tex_flag::CLAMP_V } else { 0 })
            | (if flip_u { dc_tex_flag::FLIP_U } else { 0 })
            | (if flip_v { dc_tex_flag::FLIP_V } else { 0 })
            | (if bilinear { dc_tex_flag::BILINEAR } else { 0 })
            | (if ignore_tex_alpha {
                dc_tex_flag::IGNORE_TEX_ALPHA
            } else {
                0
            })
            | (if mipmapped { dc_tex_flag::MIPMAPPED } else { 0 })
            | (((format as u16) & 0xF) << dc_tex_flag::PVR_FMT_SHIFT);

        Self {
            vram_addr,
            width,
            height,
            format,
            mipmapped,
            vq_compressed,
            non_twiddled,
            stride_select,
            palette_base,
            upload_flags,
        }
    }
}

/// Hardware PowerVR2 mipmap byte offsets from texture base to the largest `N × N` level
/// (`index = log2(N)` for `N = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024`).
pub const MIP_OFFSET_16BPP: [u32; 11] = [
    0x0000_0006,
    0x0000_0008,
    0x0000_0010,
    0x0000_0030,
    0x0000_00B0,
    0x0000_02B0,
    0x0000_0AB0,
    0x0000_2AB0,
    0x0000_AAB0,
    0x0002_AAB0,
    0x000A_AAB0,
];

/// Hardware mipmap byte offsets for 8bpp paletted textures (`N = 1..=1024`).
pub const MIP_OFFSET_8BPP: [u32; 11] = [
    0x0000_0003,
    0x0000_0004,
    0x0000_0008,
    0x0000_0018,
    0x0000_0058,
    0x0000_0158,
    0x0000_0558,
    0x0000_1558,
    0x0000_5558,
    0x0001_5558,
    0x0005_5558,
];

/// Hardware mipmap byte offsets for 4bpp paletted textures (`N = 1..=1024`).
pub const MIP_OFFSET_4BPP: [u32; 11] = [
    0x0000_0001,
    0x0000_0002,
    0x0000_0004,
    0x0000_000C,
    0x0000_002C,
    0x0000_00AC,
    0x0000_02AC,
    0x0000_0AAC,
    0x0000_2AAC,
    0x0000_AAAC,
    0x0002_AAAC,
];

/// Hardware mipmap index-stream byte offsets (past the 2048-byte codebook) for VQ textures.
pub const MIP_OFFSET_VQ: [u32; 11] = [
    0x0000_0000,
    0x0000_0001,
    0x0000_0002,
    0x0000_0006,
    0x0000_0016,
    0x0000_0056,
    0x0000_0156,
    0x0000_0556,
    0x0000_1556,
    0x0000_5556,
    0x0001_5556,
];

/// Returns `log2(dim)` clamped to `0..=10` for power-of-two texture dimensions `1..=1024`.
#[inline]
pub const fn dim_log2(dim: u16) -> usize {
    let shift = dim.trailing_zeros() as usize;
    if shift > 10 {
        10
    } else {
        shift
    }
}

/// Computes the byte offset to the largest mipmap level for a mipmapped PowerVR2 texture.
#[inline]
pub const fn mipmap_base_offset(desc: &TextureDescriptor) -> u32 {
    if !desc.mipmapped {
        return 0;
    }
    let level = dim_log2(desc.width);
    if desc.vq_compressed {
        MIP_OFFSET_VQ[level]
    } else {
        match desc.format {
            PvrPixelFormat::Palette4Bpp => MIP_OFFSET_4BPP[level],
            PvrPixelFormat::Palette8Bpp => MIP_OFFSET_8BPP[level],
            _ => MIP_OFFSET_16BPP[level],
        }
    }
}

/// Computes the PowerVR2 Morton Z-order twiddle index for `(x, y)` inside a `width × height` texture.
///
/// PowerVR2 interleaves `y` in even bits (`0, 2, 4, ...`) and `x` in odd bits (`1, 3, 5, ...`)
/// across square `min(w, h) × min(w, h)` tiles, placing remaining bits of the larger axis above.
#[inline]
pub const fn twiddle_index(x: u32, y: u32, width: u32, height: u32) -> u32 {
    let min_dim = if width < height { width } else { height };
    let mask = min_dim - 1;
    let mut lx = x & mask;
    let mut ly = y & mask;
    // Spread 10-bit coordinates into interleaved even (y) / odd (x) positions.
    lx = (lx | (lx << 8)) & 0x00FF_00FF;
    lx = (lx | (lx << 4)) & 0x0F0F_0F0F;
    lx = (lx | (lx << 2)) & 0x3333_3333;
    lx = (lx | (lx << 1)) & 0x5555_5555;

    ly = (ly | (ly << 8)) & 0x00FF_00FF;
    ly = (ly | (ly << 4)) & 0x0F0F_0F0F;
    ly = (ly | (ly << 2)) & 0x3333_3333;
    ly = (ly | (ly << 1)) & 0x5555_5555;

    let morton = ly | (lx << 1);
    let tile_idx = (x / min_dim) + (y / min_dim);
    morton + tile_idx * (min_dim * min_dim)
}

#[inline]
const fn clamp_i32_to_u8(val: i32) -> u8 {
    if val < 0 {
        0
    } else if val > 255 {
        255
    } else {
        val as u8
    }
}

/// Decodes a pair of PowerVR2 YUV422 16-bit texels `(word0 = Y0<<8 | U, word1 = Y1<<8 | V)`
/// into two RGBA8888 pixels using BT.601 integer conversion.
#[inline]
pub const fn decode_yuv422_pair(word0: u16, word1: u16) -> ([u8; 4], [u8; 4]) {
    let u = (word0 & 0xFF) as i32 - 128;
    let y0 = ((word0 >> 8) & 0xFF) as i32;
    let v = (word1 & 0xFF) as i32 - 128;
    let y1 = ((word1 >> 8) & 0xFF) as i32;

    let r_off = (359 * v) >> 8;
    let g_off = (88 * u + 183 * v) >> 8;
    let b_off = (454 * u) >> 8;

    let p0 = [
        clamp_i32_to_u8(y0 + r_off),
        clamp_i32_to_u8(y0 - g_off),
        clamp_i32_to_u8(y0 + b_off),
        0xFF,
    ];
    let p1 = [
        clamp_i32_to_u8(y1 + r_off),
        clamp_i32_to_u8(y1 - g_off),
        clamp_i32_to_u8(y1 + b_off),
        0xFF,
    ];
    (p0, p1)
}

/// Decodes a PowerVR2 16-bit BumpMap texel (`S` elevation in high byte, `R` azimuth in low byte).
#[inline]
pub const fn decode_bumpmap(v: u16) -> [u8; 4] {
    let r = (v & 0xFF) as u8;
    let s = ((v >> 8) & 0xFF) as u8;
    [r, s, 0xFF, 0xFF]
}

#[inline]
const fn decode_16bpp_scalar(format: PvrPixelFormat, raw: u16) -> [u8; 4] {
    match format {
        PvrPixelFormat::Argb1555 => decode_argb1555(raw),
        PvrPixelFormat::Rgb565 => decode_rgb565(raw),
        PvrPixelFormat::Argb4444 => decode_argb4444(raw),
        PvrPixelFormat::BumpMap => decode_bumpmap(raw),
        _ => decode_argb1555(raw),
    }
}

/// Decodes a complete PowerVR2 texture from 64-bit VRAM into linear `width × height × 4` RGBA8888 bytes.
pub fn decode_texture_rgba8888(
    desc: &TextureDescriptor,
    vram: &Pvr2Vram,
    regs: &Pvr2Regs,
) -> Vec<u8> {
    let w = desc.width as usize;
    let h = desc.height as usize;
    let mut out = vec![0u8; w * h * 4];
    let ignore_alpha = (desc.upload_flags & dc_tex_flag::IGNORE_TEX_ALPHA) != 0;

    if desc.vq_compressed {
        decode_vq(desc, vram, regs, &mut out);
    } else {
        let base = desc.vram_addr.wrapping_add(mipmap_base_offset(desc)) & PVR2_VRAM_MASK;
        match desc.format {
            PvrPixelFormat::Palette4Bpp => decode_pal4_twiddled(desc, base, vram, regs, &mut out),
            PvrPixelFormat::Palette8Bpp => decode_pal8_twiddled(desc, base, vram, regs, &mut out),
            PvrPixelFormat::Yuv422 => {
                if desc.non_twiddled {
                    decode_yuv422_linear(desc, base, vram, regs, &mut out);
                } else {
                    decode_yuv422_twiddled(desc, base, vram, &mut out);
                }
            }
            _ => {
                if desc.non_twiddled {
                    decode_16bpp_linear(desc, base, vram, regs, &mut out);
                } else {
                    decode_16bpp_twiddled(desc, base, vram, &mut out);
                }
            }
        }
    }

    if ignore_alpha {
        for px in out.chunks_exact_mut(4) {
            px[3] = 0xFF;
        }
    }

    out
}

fn decode_vq(desc: &TextureDescriptor, vram: &Pvr2Vram, regs: &Pvr2Regs, out: &mut [u8]) {
    const VQ_CODEBOOK_BYTES: u32 = 256 * 8; // 2048 bytes (256 × 2×2 × 16-bit)
    let cb_base = desc.vram_addr & PVR2_VRAM_MASK;
    let idx_base = cb_base
        .wrapping_add(VQ_CODEBOOK_BYTES)
        .wrapping_add(mipmap_base_offset(desc))
        & PVR2_VRAM_MASK;

    let w = desc.width as u32;
    let h = desc.height as u32;
    let bw = (w >> 1).max(1);
    let bh = (h >> 1).max(1);

    for by in 0..bh {
        for bx in 0..bw {
            let tw = twiddle_index(bx, by, bw, bh);
            let code = vram.read64_u8(idx_base.wrapping_add(tw)) as u32;
            let entry_addr = cb_base.wrapping_add(code * 8);
            // PowerVR2 VQ codebook stores 2×2 block in twiddled order: (0,0), (0,1), (1,0), (1,1).
            let t0 = vram.read64_u16(entry_addr);
            let t1 = vram.read64_u16(entry_addr.wrapping_add(2));
            let t2 = vram.read64_u16(entry_addr.wrapping_add(4));
            let t3 = vram.read64_u16(entry_addr.wrapping_add(6));

            let (p00, p10, p01, p11) = match desc.format {
                PvrPixelFormat::Yuv422 => {
                    let (top0, top1) = decode_yuv422_pair(t0, t2);
                    let (bot0, bot1) = decode_yuv422_pair(t1, t3);
                    (top0, top1, bot0, bot1)
                }
                PvrPixelFormat::Palette8Bpp => {
                    // 8bpp VQ codebook packs two 8-bit indices per 16-bit word if ever used.
                    let base_p = desc.palette_base as usize;
                    (
                        regs.decode_palette_entry(base_p | (t0 as usize & 0xFF)),
                        regs.decode_palette_entry(base_p | (t2 as usize & 0xFF)),
                        regs.decode_palette_entry(base_p | (t1 as usize & 0xFF)),
                        regs.decode_palette_entry(base_p | (t3 as usize & 0xFF)),
                    )
                }
                _ => (
                    decode_16bpp_scalar(desc.format, t0),
                    decode_16bpp_scalar(desc.format, t2),
                    decode_16bpp_scalar(desc.format, t1),
                    decode_16bpp_scalar(desc.format, t3),
                ),
            };

            let x0 = (bx * 2) as usize;
            let y0 = (by * 2) as usize;
            let stride = w as usize;
            put_px(out, stride, x0, y0, p00);
            if x0 + 1 < stride {
                put_px(out, stride, x0 + 1, y0, p10);
            }
            if y0 + 1 < h as usize {
                put_px(out, stride, x0, y0 + 1, p01);
                if x0 + 1 < stride {
                    put_px(out, stride, x0 + 1, y0 + 1, p11);
                }
            }
        }
    }
}

fn decode_16bpp_twiddled(desc: &TextureDescriptor, base: u32, vram: &Pvr2Vram, out: &mut [u8]) {
    let w = desc.width as u32;
    let h = desc.height as u32;
    for y in 0..h {
        for x in 0..w {
            let tw = twiddle_index(x, y, w, h);
            let raw = vram.read64_u16(base.wrapping_add(tw * 2));
            let px = decode_16bpp_scalar(desc.format, raw);
            put_px(out, w as usize, x as usize, y as usize, px);
        }
    }
}

fn decode_16bpp_linear(
    desc: &TextureDescriptor,
    base: u32,
    vram: &Pvr2Vram,
    regs: &Pvr2Regs,
    out: &mut [u8],
) {
    let w = desc.width as u32;
    let h = desc.height as u32;
    let row_stride = if desc.stride_select {
        let s = regs.texture_stride_pixels() as u32;
        if s == 0 {
            w
        } else {
            s
        }
    } else {
        w
    };
    for y in 0..h {
        let row_addr = base.wrapping_add(y * row_stride * 2);
        for x in 0..w {
            let raw = vram.read64_u16(row_addr.wrapping_add(x * 2));
            let px = decode_16bpp_scalar(desc.format, raw);
            put_px(out, w as usize, x as usize, y as usize, px);
        }
    }
}

fn decode_yuv422_twiddled(desc: &TextureDescriptor, base: u32, vram: &Pvr2Vram, out: &mut [u8]) {
    let w = desc.width as u32;
    let h = desc.height as u32;
    if w == 1 {
        for y in 0..h {
            let tw0 = twiddle_index(0, y, w, h);
            let w0 = vram.read64_u16(base.wrapping_add(tw0 * 2));
            let (p0, _) = decode_yuv422_pair(w0, w0);
            put_px(out, w as usize, 0, y as usize, p0);
        }
        return;
    }
    for y in 0..h {
        let mut x = 0u32;
        while x + 1 < w {
            let tw0 = twiddle_index(x, y, w, h);
            let tw1 = twiddle_index(x + 1, y, w, h);
            let w0 = vram.read64_u16(base.wrapping_add(tw0 * 2));
            let w1 = vram.read64_u16(base.wrapping_add(tw1 * 2));
            let (p0, p1) = decode_yuv422_pair(w0, w1);
            put_px(out, w as usize, x as usize, y as usize, p0);
            put_px(out, w as usize, (x + 1) as usize, y as usize, p1);
            x += 2;
        }
    }
}

fn decode_yuv422_linear(
    desc: &TextureDescriptor,
    base: u32,
    vram: &Pvr2Vram,
    regs: &Pvr2Regs,
    out: &mut [u8],
) {
    let w = desc.width as u32;
    let h = desc.height as u32;
    let row_stride = if desc.stride_select {
        let s = regs.texture_stride_pixels() as u32;
        if s == 0 {
            w
        } else {
            s
        }
    } else {
        w
    };
    for y in 0..h {
        let row_addr = base.wrapping_add(y * row_stride * 2);
        let mut x = 0u32;
        while x + 1 < w {
            let w0 = vram.read64_u16(row_addr.wrapping_add(x * 2));
            let w1 = vram.read64_u16(row_addr.wrapping_add((x + 1) * 2));
            let (p0, p1) = decode_yuv422_pair(w0, w1);
            put_px(out, w as usize, x as usize, y as usize, p0);
            put_px(out, w as usize, (x + 1) as usize, y as usize, p1);
            x += 2;
        }
    }
}

fn decode_pal4_twiddled(
    desc: &TextureDescriptor,
    base: u32,
    vram: &Pvr2Vram,
    regs: &Pvr2Regs,
    out: &mut [u8],
) {
    let w = desc.width as u32;
    let h = desc.height as u32;
    let pal_base = desc.palette_base as usize;
    for y in 0..h {
        for x in 0..w {
            let tw = twiddle_index(x, y, w, h);
            let byte = vram.read64_u8(base.wrapping_add(tw >> 1));
            let nibble = if (tw & 1) == 0 { byte & 0x0F } else { byte >> 4 };
            let px = regs.decode_palette_entry(pal_base | (nibble as usize));
            put_px(out, w as usize, x as usize, y as usize, px);
        }
    }
}

fn decode_pal8_twiddled(
    desc: &TextureDescriptor,
    base: u32,
    vram: &Pvr2Vram,
    regs: &Pvr2Regs,
    out: &mut [u8],
) {
    let w = desc.width as u32;
    let h = desc.height as u32;
    let pal_base = desc.palette_base as usize;
    for y in 0..h {
        for x in 0..w {
            let tw = twiddle_index(x, y, w, h);
            let idx = vram.read64_u8(base.wrapping_add(tw)) as usize;
            let px = regs.decode_palette_entry(pal_base | idx);
            put_px(out, w as usize, x as usize, y as usize, px);
        }
    }
}

#[inline]
fn put_px(out: &mut [u8], stride: usize, x: usize, y: usize, rgba: [u8; 4]) {
    let off = (y * stride + x) * 4;
    if off + 4 <= out.len() {
        out[off..off + 4].copy_from_slice(&rgba);
    }
}

/// Decodes lower mipmap levels (`LOD 1..=log2(width)`) for a square mipmapped PowerVR2 texture.
/// Returns an empty `Vec` if `!desc.mipmapped` or the texture is non-square.
pub fn decode_mipmap_chain_rgba8888(
    desc: &TextureDescriptor,
    vram: &Pvr2Vram,
    regs: &Pvr2Regs,
) -> Vec<(u16, u16, Vec<u8>)> {
    if !desc.mipmapped || desc.width != desc.height || desc.width < 2 || desc.non_twiddled {
        return Vec::new();
    }
    let max_log2 = dim_log2(desc.width);
    let mut levels = Vec::with_capacity(max_log2);
    for lod in 1..=max_log2 {
        let mip_dim = 1u16 << (max_log2 - lod);
        let mut mip_desc = *desc;
        mip_desc.width = mip_dim;
        mip_desc.height = mip_dim;
        let rgba = decode_texture_rgba8888(&mip_desc, vram, regs);
        levels.push((mip_dim, mip_dim, rgba));
    }
    levels
}

/// Computes the deterministic 64-bit content hash for decoded RGBA8888 texels + metadata.
#[inline]
pub fn compute_texture_content_hash(width: u16, height: u16, flags: u16, rgba: &[u8]) -> u64 {
    let seed = ((width as u64) << 48)
        | ((height as u64) << 32)
        | ((flags as u64) << 16)
        | 0xDC02_u64;
    xxhash64(rgba, seed)
}

/// One decoded RGBA8888 PowerVR2 texture stored inside [`DcTextureCache`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedDcTexture {
    pub content_hash: u64,
    pub width: u16,
    pub height: u16,
    pub upload_flags: u16,
    pub rgba: Vec<u8>,
    /// Optional decoded hardware mipmap chain (`LOD 1..=log2(width)`) when `MIPMAPPED` is set.
    pub mip_levels: Vec<(u16, u16, Vec<u8>)>,
    pub uploaded: bool,
}

/// Deterministic 64-bit content-hash texture cache (host-only transient state; `no_std` `BTreeMap`).
#[derive(Clone, Debug, Default)]
pub struct DcTextureCache {
    /// Content-deduplicated decoded RGBA8888 textures keyed by 64-bit `xxhash64`.
    entries: BTreeMap<u64, CachedDcTexture>,
    /// Fast lookup from `(descriptor, vram_epoch, palette_epoch)` to `content_hash`.
    desc_index: BTreeMap<TextureDescriptor, (u64, u64, u64)>,
    pub hits: u64,
    pub misses: u64,
}

impl DcTextureCache {
    pub const MAX_ENTRIES: usize = 512;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.desc_index.clear();
        self.hits = 0;
        self.misses = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Marks every cached texture as needing upload again (e.g., after a host GPU reset).
    pub fn mark_all_unloaded(&mut self) {
        for entry in self.entries.values_mut() {
            entry.uploaded = false;
        }
    }

    /// Marks a single cached texture as needing upload again (e.g., if a captured `WGP1`
    /// stream containing its upload was overwritten before delivery to the host GPU).
    pub fn mark_unloaded(&mut self, content_hash: u64) {
        if let Some(entry) = self.entries.get_mut(&content_hash) {
            entry.uploaded = false;
        }
    }

    /// Decodes or retrieves a texture by descriptor, deduplicating identical decoded contents
    /// via 64-bit `xxhash64` content hash.
    pub fn get_or_decode(
        &mut self,
        desc: TextureDescriptor,
        vram: &Pvr2Vram,
        regs: &Pvr2Regs,
    ) -> u64 {
        let pal_epoch = if desc.format.is_paletted() {
            regs.palette_epoch
        } else {
            0
        };
        if let Some(&(v_ep, p_ep, hash)) = self.desc_index.get(&desc) {
            if v_ep == vram.write_epoch && p_ep == pal_epoch && self.entries.contains_key(&hash) {
                self.hits += 1;
                return hash;
            }
        }

        let rgba = decode_texture_rgba8888(&desc, vram, regs);
        let mip_levels = decode_mipmap_chain_rgba8888(&desc, vram, regs);
        let mut hash =
            compute_texture_content_hash(desc.width, desc.height, desc.upload_flags, &rgba);
        for (mw, mh, mip_rgba) in &mip_levels {
            let mip_seed = hash ^ ((*mw as u64) << 16) ^ (*mh as u64);
            hash = xxhash64(mip_rgba, mip_seed);
        }

        if self.entries.contains_key(&hash) {
            self.hits += 1;
        } else {
            self.misses += 1;
            if self.entries.len() >= Self::MAX_ENTRIES {
                // Deterministic eviction of lowest key to stay bounded in WASM.
                if let Some(&first_key) = self.entries.keys().next() {
                    self.entries.remove(&first_key);
                }
            }
            self.entries.insert(
                hash,
                CachedDcTexture {
                    content_hash: hash,
                    width: desc.width,
                    height: desc.height,
                    upload_flags: desc.upload_flags,
                    rgba,
                    mip_levels,
                    uploaded: false,
                },
            );
        }

        self.desc_index
            .insert(desc, (vram.write_epoch, pal_epoch, hash));
        hash
    }

    /// Returns a reference to a cached texture by its 64-bit content hash.
    #[inline]
    pub fn get(&self, content_hash: u64) -> Option<&CachedDcTexture> {
        self.entries.get(&content_hash)
    }

    /// Marks `content_hash` uploaded and returns it if it has not yet been uploaded to `WGP1`.
    pub fn take_pending_upload(&mut self, content_hash: u64) -> Option<&CachedDcTexture> {
        let entry = self.entries.get_mut(&content_hash)?;
        if entry.uploaded {
            None
        } else {
            entry.uploaded = true;
            Some(entry)
        }
    }

    /// Estimates the byte footprint of a descriptor inside VRAM (for dirty-range diagnostics).
    pub const fn descriptor_vram_span(desc: &TextureDescriptor) -> usize {
        let texels = (desc.width as usize) * (desc.height as usize);
        let base_bytes = if desc.vq_compressed {
            2048 + (texels / 4)
        } else {
            match desc.format {
                PvrPixelFormat::Palette4Bpp => texels / 2,
                PvrPixelFormat::Palette8Bpp => texels,
                _ => texels * 2,
            }
        };
        let total = base_bytes + mipmap_base_offset(desc) as usize;
        if total > PVR2_VRAM_BYTES {
            PVR2_VRAM_BYTES
        } else {
            total
        }
    }
}
