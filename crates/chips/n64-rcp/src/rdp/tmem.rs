// SPDX-License-Identifier: MIT
//! Clean-room Nintendo 64 RDP `4 KiB` TMEM:
//! - `LoadTile`, `LoadBlock` (with `dxt` odd-row 32-bit word swap), `LoadTlut` (4× replication)
//! - All N64 texel formats: RGBA16, RGBA32 (split low/high TMEM halves), CI4, CI8 (+TLUT RGBA16/IA16),
//!   IA4, IA8, IA16, I4, I8, YUV16 (`SetConvert` K0..K5)
//! - Wrap, clamp, mirror, mask, shift, point & N64 3-tap bilinear sampling, and tile RGBA8888 decode.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::memory::{xxhash64, RcpMemory};
#[cfg(feature = "serde")]
use crate::serde_helpers::byte_array_4096;

/// RDP on-chip Texture Memory capacity in bytes (`4 KiB`).
pub const TMEM_BYTES: usize = 4096;

/// N64 RDP image/texel format (`format` 3-bit field in `SetTile` / `SetTextureImage` / `SetColorImage`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ImageFormat {
    #[default]
    Rgba = 0,
    Yuv = 1,
    Ci = 2,
    Ia = 3,
    I = 4,
}

impl ImageFormat {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 7 {
            0 => Self::Rgba,
            1 => Self::Yuv,
            2 => Self::Ci,
            3 => Self::Ia,
            _ => Self::I,
        }
    }
}

/// N64 RDP pixel/texel bit size (`size` 2-bit field in `SetTile` / `SetTextureImage` / `SetColorImage`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ImageSize {
    Bpp4 = 0,
    Bpp8 = 1,
    #[default]
    Bpp16 = 2,
    Bpp32 = 3,
}

impl ImageSize {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            0 => Self::Bpp4,
            1 => Self::Bpp8,
            2 => Self::Bpp16,
            _ => Self::Bpp32,
        }
    }
}

/// YUV-to-RGB color space conversion coefficients (`SetConvert` `0x2C`, signed 9-bit `s1.7`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RdpConvert {
    pub k0: i16,
    pub k1: i16,
    pub k2: i16,
    pub k3: i16,
    pub k4: i16,
    pub k5: i16,
}

impl Default for RdpConvert {
    fn default() -> Self {
        // Standard ITU-R BT.601 N64 defaults (`s1.7`).
        Self {
            k0: 175,
            k1: -43,
            k2: -89,
            k3: 222,
            k4: 114,
            k5: 42,
        }
    }
}

/// One of the 8 RDP tile descriptors (`SetTile` `0x35` & `SetTileSize` `0x32`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RdpTile {
    pub format: ImageFormat,
    pub size: ImageSize,
    /// Stride in 64-bit TMEM words per scanline (9-bit, byte stride = `line * 8`).
    pub line: u16,
    /// TMEM start address in 64-bit words (9-bit, byte offset = `tmem * 8`).
    pub tmem: u16,
    /// 4-bit palette bank for `CI4` textures (`palette << 4`).
    pub palette: u8,
    pub clamp_t: bool,
    pub mirror_t: bool,
    pub mask_t: u8,
    pub shift_t: u8,
    pub clamp_s: bool,
    pub mirror_s: bool,
    pub mask_s: u8,
    pub shift_s: u8,
    /// Tile upper-left / lower-right bounds in unsigned 10.2 fixed point.
    pub sl: u16,
    pub tl: u16,
    pub sh: u16,
    pub th: u16,
}

impl RdpTile {
    /// Returns tile width in texels (`((sh - sl) >> 2) + 1`, clamped to `1..=1024`).
    #[inline]
    pub const fn width_texels(&self) -> u16 {
        if self.sh >= self.sl {
            let w = ((self.sh - self.sl) >> 2) + 1;
            if w > 1024 {
                1024
            } else {
                w
            }
        } else {
            1
        }
    }

    /// Returns tile height in texels (`((th - tl) >> 2) + 1`, clamped to `1..=1024`).
    #[inline]
    pub const fn height_texels(&self) -> u16 {
        if self.th >= self.tl {
            let h = ((self.th - self.tl) >> 2) + 1;
            if h > 1024 {
                1024
            } else {
                h
            }
        } else {
            1
        }
    }
}

/// Active RDRAM texture source descriptor (`SetTextureImage` `0x3D`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RdpTextureImage {
    pub format: ImageFormat,
    pub size: ImageSize,
    /// Image width in texels (`raw_width + 1`, `1..=4096`).
    pub width: u16,
    /// 24-bit physical RDRAM base address.
    pub dram_addr: u32,
}

/// Complete `4 KiB` TMEM storage and texel load/sample engine.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Tmem {
    #[cfg_attr(feature = "serde", serde(with = "byte_array_4096"))]
    pub data: [u8; TMEM_BYTES],
}

impl Default for Tmem {
    fn default() -> Self {
        Self::new()
    }
}

impl Tmem {
    pub const fn new() -> Self {
        Self {
            data: [0u8; TMEM_BYTES],
        }
    }

    pub fn reset(&mut self) {
        self.data.fill(0);
    }

    /// Applies N64 TMEM odd-row 32-bit word-pair swap (`XOR 4` on odd scanlines).
    #[inline(always)]
    const fn odd_row_xor(row: usize) -> usize {
        if (row & 1) != 0 { 4 } else { 0 }
    }

    /// Unpacks a big-endian N64 RGBA5551 texel into `[R, G, B, A]`.
    #[inline(always)]
    pub const fn unpack_rgba16(raw: u16) -> [u8; 4] {
        let r5 = ((raw >> 11) & 0x1F) as u8;
        let g5 = ((raw >> 6) & 0x1F) as u8;
        let b5 = ((raw >> 1) & 0x1F) as u8;
        let a = if (raw & 1) != 0 { 0xFF } else { 0x00 };
        [
            (r5 << 3) | (r5 >> 2),
            (g5 << 3) | (g5 >> 2),
            (b5 << 3) | (b5 >> 2),
            a,
        ]
    }

    /// Packs `[R, G, B, A]` into N64 RGBA5551.
    #[inline(always)]
    pub const fn pack_rgba16(rgba: [u8; 4]) -> u16 {
        let r5 = (rgba[0] >> 3) as u16;
        let g5 = (rgba[1] >> 3) as u16;
        let b5 = (rgba[2] >> 3) as u16;
        let a1 = if rgba[3] >= 0x80 { 1u16 } else { 0u16 };
        (r5 << 11) | (g5 << 6) | (b5 << 1) | a1
    }

    /// Unpacks an IA16 texel (`[I, A]`) into `[I, I, I, A]`.
    #[inline(always)]
    pub const fn unpack_ia16(raw: u16) -> [u8; 4] {
        let i = (raw >> 8) as u8;
        let a = (raw & 0xFF) as u8;
        [i, i, i, a]
    }

    /// Unpacks an IA8 texel (`4-bit I | 4-bit A`).
    #[inline(always)]
    pub const fn unpack_ia8(raw: u8) -> [u8; 4] {
        let i4 = raw >> 4;
        let a4 = raw & 0x0F;
        let i = (i4 << 4) | i4;
        let a = (a4 << 4) | a4;
        [i, i, i, a]
    }

    /// Unpacks an IA4 texel (`3-bit I | 1-bit A`).
    #[inline(always)]
    pub const fn unpack_ia4(raw: u8) -> [u8; 4] {
        let i3 = (raw >> 1) & 0x07;
        let i = (i3 << 5) | (i3 << 2) | (i3 >> 1);
        let a = if (raw & 1) != 0 { 0xFF } else { 0x00 };
        [i, i, i, a]
    }

    /// Unpacks an I4 texel (`4-bit intensity` replicated to R, G, B, A).
    #[inline(always)]
    pub const fn unpack_i4(raw: u8) -> [u8; 4] {
        let i4 = raw & 0x0F;
        let i = (i4 << 4) | i4;
        [i, i, i, i]
    }

    /// Unpacks an I8 texel (`8-bit intensity` replicated to R, G, B, A).
    #[inline(always)]
    pub const fn unpack_i8(raw: u8) -> [u8; 4] {
        [raw, raw, raw, raw]
    }

    /// Converts one YUV texel (`Y`, signed `U`, signed `V`) using `RdpConvert` (`s1.7`).
    #[inline(always)]
    pub fn unpack_yuv(y: u8, u_raw: u8, v_raw: u8, conv: &RdpConvert) -> [u8; 4] {
        let y_i = y as i32;
        let u_s = u_raw as i8 as i32;
        let v_s = v_raw as i8 as i32;
        let r = (y_i + (((conv.k0 as i32) * v_s) >> 7)).clamp(0, 255) as u8;
        let g = (y_i + (((conv.k1 as i32) * u_s + (conv.k2 as i32) * v_s) >> 7)).clamp(0, 255)
            as u8;
        let b = (y_i + (((conv.k3 as i32) * u_s) >> 7)).clamp(0, 255) as u8;
        [r, g, b, 0xFF]
    }

    /// Executes RDP `LoadTlut` (`0x30`): copies 16-bit palette entries into TMEM replicating
    /// each 16-bit color 4× across each 64-bit TMEM word (hardware TLUT bank layout).
    #[allow(clippy::too_many_arguments)]
    pub fn load_tlut<M: RcpMemory>(
        &mut self,
        mem: &M,
        timg: &RdpTextureImage,
        tile: &mut RdpTile,
        sl: u16,
        tl: u16,
        sh: u16,
        th: u16,
    ) {
        tile.sl = sl;
        tile.tl = tl;
        tile.sh = sh;
        tile.th = th;

        let s0 = (sl >> 2) as usize;
        let s1 = (sh >> 2) as usize;
        let t0 = (tl >> 2) as usize;
        let count = s1.saturating_sub(s0) + 1;
        let row_stride = timg.width as usize * 2;
        let base_dram = timg.dram_addr.wrapping_add((t0 * row_stride) as u32);
        let tmem_base = (tile.tmem as usize) * 8;

        for i in 0..count.min(256) {
            let dram_addr = base_dram.wrapping_add(((s0 + i) * 2) as u32);
            let hi = mem.read_u8(dram_addr);
            let lo = mem.read_u8(dram_addr.wrapping_add(1));
            let dst = (tmem_base + i * 8) & 0x0FF8;
            // Replicate across all 4 halfwords of the 64-bit TMEM slot (matching real hardware).
            for rep in 0..4 {
                self.data[dst + rep * 2] = hi;
                self.data[dst + rep * 2 + 1] = lo;
            }
        }
    }

    /// Executes RDP `LoadBlock` (`0x33`): copies contiguous texels from RDRAM into TMEM with
    /// hardware `dxt` row-interleave 32-bit word swapping.
    #[allow(clippy::too_many_arguments)]
    pub fn load_block<M: RcpMemory>(
        &mut self,
        mem: &M,
        timg: &RdpTextureImage,
        tile: &mut RdpTile,
        sl: u16,
        tl: u16,
        sh: u16,
        dxt: u16,
    ) {
        tile.sl = sl;
        tile.tl = tl;
        tile.sh = sh;
        tile.th = dxt;

        let count_texels = (sh.saturating_sub(sl) as usize) + 1;
        let byte_count = match timg.size {
            ImageSize::Bpp4 => count_texels.div_ceil(2),
            ImageSize::Bpp8 => count_texels,
            ImageSize::Bpp16 => count_texels * 2,
            ImageSize::Bpp32 => count_texels * 4,
        };
        let qwords = byte_count.div_ceil(8).min(512);

        let src_offset = match timg.size {
            ImageSize::Bpp4 => ((tl as usize) * (timg.width as usize) + (sl as usize)) / 2,
            ImageSize::Bpp8 => (tl as usize) * (timg.width as usize) + (sl as usize),
            ImageSize::Bpp16 => ((tl as usize) * (timg.width as usize) + (sl as usize)) * 2,
            ImageSize::Bpp32 => ((tl as usize) * (timg.width as usize) + (sl as usize)) * 4,
        };
        let base_dram = timg.dram_addr.wrapping_add(src_offset as u32);
        let tmem_base = (tile.tmem as usize) * 8;

        let mut t_acc: u32 = 0;
        for qw in 0..qwords {
            let row = (t_acc >> 11) as usize;
            let xor = Self::odd_row_xor(row);
            let src = base_dram.wrapping_add((qw * 8) as u32);

            if timg.size == ImageSize::Bpp32 {
                // RGBA32 splits each 64-bit word (2 pixels: RG0 BA0 RG1 BA1) across low & high TMEM halves.
                let dst_lo = (tmem_base + qw * 4) & 0x07FC;
                let dst_hi = dst_lo | 0x0800;
                let swap_lo = dst_lo ^ xor;
                let swap_hi = dst_hi ^ xor;
                // Pixel 0 RG -> low[0..2], BA -> high[0..2]; Pixel 1 RG -> low[2..4], BA -> high[2..4]
                self.data[swap_lo & 0xFFF] = mem.read_u8(src);
                self.data[(swap_lo + 1) & 0xFFF] = mem.read_u8(src.wrapping_add(1));
                self.data[swap_hi & 0xFFF] = mem.read_u8(src.wrapping_add(2));
                self.data[(swap_hi + 1) & 0xFFF] = mem.read_u8(src.wrapping_add(3));
                self.data[(swap_lo + 2) & 0xFFF] = mem.read_u8(src.wrapping_add(4));
                self.data[(swap_lo + 3) & 0xFFF] = mem.read_u8(src.wrapping_add(5));
                self.data[(swap_hi + 2) & 0xFFF] = mem.read_u8(src.wrapping_add(6));
                self.data[(swap_hi + 3) & 0xFFF] = mem.read_u8(src.wrapping_add(7));
            } else {
                let dst_qw = (tmem_base + qw * 8) & 0x0FF8;
                for b in 0..8 {
                    self.data[(dst_qw + (b ^ xor)) & 0xFFF] =
                        mem.read_u8(src.wrapping_add(b as u32));
                }
            }
            t_acc = t_acc.wrapping_add(dxt as u32);
        }
    }

    /// Executes RDP `LoadTile` (`0x34`): copies a 2D rectangle `[sl..=sh, tl..=th]` from RDRAM
    /// into TMEM using `tile.line` stride and odd-row 32-bit word swapping.
    #[allow(clippy::too_many_arguments)]
    pub fn load_tile<M: RcpMemory>(
        &mut self,
        mem: &M,
        timg: &RdpTextureImage,
        tile: &mut RdpTile,
        sl: u16,
        tl: u16,
        sh: u16,
        th: u16,
    ) {
        tile.sl = sl;
        tile.tl = tl;
        tile.sh = sh;
        tile.th = th;

        let s0 = (sl >> 2) as usize;
        let t0 = (tl >> 2) as usize;
        let s1 = (sh >> 2) as usize;
        let t1 = (th >> 2) as usize;
        if s1 < s0 || t1 < t0 {
            return;
        }

        let width = (s1 - s0 + 1).min(1024);
        let height = (t1 - t0 + 1).min(1024);
        let tmem_base = (tile.tmem as usize) * 8;
        let line_bytes = (tile.line as usize) * 8;
        let img_w = timg.width as usize;

        for row in 0..height {
            let src_y = t0 + row;
            let xor = Self::odd_row_xor(row);
            let dst_row = tmem_base + row * line_bytes;

            match timg.size {
                ImageSize::Bpp4 => {
                    let row_bytes = width.div_ceil(2);
                    for bx in 0..row_bytes {
                        let s_x = s0 + bx * 2;
                        let dram_off = (src_y * img_w + s_x) / 2;
                        let val = mem.read_u8(timg.dram_addr.wrapping_add(dram_off as u32));
                        let dst = (dst_row + bx) ^ xor;
                        self.data[dst & 0xFFF] = val;
                    }
                }
                ImageSize::Bpp8 => {
                    for x in 0..width {
                        let dram_off = src_y * img_w + s0 + x;
                        let val = mem.read_u8(timg.dram_addr.wrapping_add(dram_off as u32));
                        let dst = (dst_row + x) ^ xor;
                        self.data[dst & 0xFFF] = val;
                    }
                }
                ImageSize::Bpp16 => {
                    for x in 0..width {
                        let dram_off = (src_y * img_w + s0 + x) * 2;
                        let a = timg.dram_addr.wrapping_add(dram_off as u32);
                        let dst = (dst_row + x * 2) ^ xor;
                        self.data[dst & 0xFFF] = mem.read_u8(a);
                        self.data[(dst + 1) & 0xFFF] = mem.read_u8(a.wrapping_add(1));
                    }
                }
                ImageSize::Bpp32 => {
                    for x in 0..width {
                        let dram_off = (src_y * img_w + s0 + x) * 4;
                        let a = timg.dram_addr.wrapping_add(dram_off as u32);
                        let dst_lo = ((dst_row + x * 2) & 0x07FE) ^ xor;
                        let dst_hi = dst_lo | 0x0800;
                        self.data[dst_lo & 0xFFF] = mem.read_u8(a);
                        self.data[(dst_lo + 1) & 0xFFF] = mem.read_u8(a.wrapping_add(1));
                        self.data[dst_hi & 0xFFF] = mem.read_u8(a.wrapping_add(2));
                        self.data[(dst_hi + 1) & 0xFFF] = mem.read_u8(a.wrapping_add(3));
                    }
                }
            }
        }
    }

    /// Applies tile shift (`0..15`), origin offset (`sl`/`tl`), clamp, mirror, and mask to an
    /// integer texel coordinate `coord` (in whole texels before shift/offset).
    #[inline]
    pub fn wrap_coord(
        coord: i32,
        low_10_2: u16,
        high_10_2: u16,
        clamp: bool,
        mirror: bool,
        mask: u8,
        shift: u8,
    ) -> usize {
        // Apply N64 coordinate shift.
        let shifted = if shift <= 10 {
            coord >> shift
        } else {
            coord << (16 - shift)
        };
        let lo = (low_10_2 >> 2) as i32;
        let hi = (high_10_2 >> 2) as i32;
        let mut c = shifted - lo;

        let m = mask.min(10);
        if clamp || m == 0 {
            let max_c = (hi - lo).max(0);
            c = c.clamp(0, max_c);
        }
        if m > 0 {
            let period = 1i32 << m;
            if mirror && (c & period) != 0 {
                c = !c;
            }
            c &= period - 1;
        }
        c.max(0) as usize
    }

    /// Reads one raw texel at wrapped integer coordinates `(s, t)` from TMEM using `tile`.
    pub fn fetch_texel(
        &self,
        tile: &RdpTile,
        s: usize,
        t: usize,
        tlut_enable: bool,
        tlut_ia16: bool,
        conv: &RdpConvert,
    ) -> [u8; 4] {
        let tmem_base = (tile.tmem as usize) * 8;
        let line_bytes = (tile.line as usize) * 8;
        let row_base = tmem_base + t * line_bytes;
        let xor = Self::odd_row_xor(t);

        // Helper for TLUT lookup in TMEM upper half (`0x800..0xFFF`, 8-byte replicated slots).
        let tlut_lookup = |idx: u8| -> [u8; 4] {
            let addr = (0x0800 + ((idx as usize) << 3)) & 0x0FFE;
            let raw = u16::from_be_bytes([self.data[addr], self.data[addr + 1]]);
            if tlut_ia16 {
                Self::unpack_ia16(raw)
            } else {
                Self::unpack_rgba16(raw)
            }
        };

        match (tile.format, tile.size) {
            (ImageFormat::Rgba, ImageSize::Bpp16) => {
                let off = (row_base + s * 2) ^ xor;
                let raw = u16::from_be_bytes([self.data[off & 0xFFF], self.data[(off + 1) & 0xFFF]]);
                if tlut_enable {
                    tlut_lookup((raw >> 8) as u8)
                } else {
                    Self::unpack_rgba16(raw)
                }
            }
            (ImageFormat::Rgba, ImageSize::Bpp32) => {
                let off_lo = ((row_base + s * 2) & 0x07FE) ^ xor;
                let off_hi = off_lo | 0x0800;
                [
                    self.data[off_lo & 0xFFF],
                    self.data[(off_lo + 1) & 0xFFF],
                    self.data[off_hi & 0xFFF],
                    self.data[(off_hi + 1) & 0xFFF],
                ]
            }
            (ImageFormat::Ci, ImageSize::Bpp4) => {
                let off = (row_base + (s >> 1)) ^ xor;
                let byte = self.data[off & 0xFFF];
                let nib = if (s & 1) == 0 { byte >> 4 } else { byte & 0x0F };
                let idx = ((tile.palette & 0x0F) << 4) | nib;
                tlut_lookup(idx)
            }
            (ImageFormat::Ci, ImageSize::Bpp8) => {
                let off = (row_base + s) ^ xor;
                let idx = self.data[off & 0xFFF];
                tlut_lookup(idx)
            }
            (ImageFormat::Ia, ImageSize::Bpp4) => {
                let off = (row_base + (s >> 1)) ^ xor;
                let byte = self.data[off & 0xFFF];
                let nib = if (s & 1) == 0 { byte >> 4 } else { byte & 0x0F };
                if tlut_enable {
                    tlut_lookup(((tile.palette & 0x0F) << 4) | nib)
                } else {
                    Self::unpack_ia4(nib)
                }
            }
            (ImageFormat::Ia, ImageSize::Bpp8) => {
                let off = (row_base + s) ^ xor;
                let byte = self.data[off & 0xFFF];
                if tlut_enable {
                    tlut_lookup(byte)
                } else {
                    Self::unpack_ia8(byte)
                }
            }
            (ImageFormat::Ia, ImageSize::Bpp16) => {
                let off = (row_base + s * 2) ^ xor;
                let raw = u16::from_be_bytes([self.data[off & 0xFFF], self.data[(off + 1) & 0xFFF]]);
                Self::unpack_ia16(raw)
            }
            (ImageFormat::I, ImageSize::Bpp4) => {
                let off = (row_base + (s >> 1)) ^ xor;
                let byte = self.data[off & 0xFFF];
                let nib = if (s & 1) == 0 { byte >> 4 } else { byte & 0x0F };
                if tlut_enable {
                    tlut_lookup(((tile.palette & 0x0F) << 4) | nib)
                } else {
                    Self::unpack_i4(nib)
                }
            }
            (ImageFormat::I, ImageSize::Bpp8) => {
                let off = (row_base + s) ^ xor;
                let byte = self.data[off & 0xFFF];
                if tlut_enable {
                    tlut_lookup(byte)
                } else {
                    Self::unpack_i8(byte)
                }
            }
            (ImageFormat::Yuv, ImageSize::Bpp16) => {
                // YUV16 stores UYVY pairs across two adjacent texels (pair base `s & !1`).
                let pair_off = (row_base + (s & !1) * 2) ^ xor;
                let u = self.data[pair_off & 0xFFF];
                let y0 = self.data[(pair_off + 1) & 0xFFF];
                let v = self.data[(pair_off + 2) & 0xFFF];
                let y1 = self.data[(pair_off + 3) & 0xFFF];
                let y = if (s & 1) == 0 { y0 } else { y1 };
                Self::unpack_yuv(y, u, v, conv)
            }
            _ => {
                // Fallback for unusual format/size combinations (treat as 16-bit RGBA or 8-bit I).
                let off = (row_base + s * 2) ^ xor;
                let raw = u16::from_be_bytes([self.data[off & 0xFFF], self.data[(off + 1) & 0xFFF]]);
                Self::unpack_rgba16(raw)
            }
        }
    }

    /// Samples a tile at signed `s10.5` fixed-point coordinates `(s_fixed, t_fixed)` with
    /// point or authentic N64 3-tap bilinear filtering.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_tile(
        &self,
        tile: &RdpTile,
        s_fixed: i32,
        t_fixed: i32,
        bilinear: bool,
        tlut_enable: bool,
        tlut_ia16: bool,
        conv: &RdpConvert,
    ) -> [u8; 4] {
        // Shift whole-texel coordinates before applying fractional offset.
        let s_int = s_fixed >> 5;
        let t_int = t_fixed >> 5;
        let s0 = Self::wrap_coord(
            s_int,
            tile.sl,
            tile.sh,
            tile.clamp_s,
            tile.mirror_s,
            tile.mask_s,
            tile.shift_s,
        );
        let t0 = Self::wrap_coord(
            t_int,
            tile.tl,
            tile.th,
            tile.clamp_t,
            tile.mirror_t,
            tile.mask_t,
            tile.shift_t,
        );
        let c00 = self.fetch_texel(tile, s0, t0, tlut_enable, tlut_ia16, conv);
        if !bilinear {
            return c00;
        }

        // Authentic N64 3-tap bilinear filter inside the 2×2 texel quad.
        let fs = s_fixed & 0x1F; // 0..31 (0..1 in 0.5 fixed point)
        let ft = t_fixed & 0x1F;
        if fs == 0 && ft == 0 {
            return c00;
        }
        let s1 = Self::wrap_coord(
            s_int + 1,
            tile.sl,
            tile.sh,
            tile.clamp_s,
            tile.mirror_s,
            tile.mask_s,
            tile.shift_s,
        );
        let t1 = Self::wrap_coord(
            t_int + 1,
            tile.tl,
            tile.th,
            tile.clamp_t,
            tile.mirror_t,
            tile.mask_t,
            tile.shift_t,
        );
        let c10 = self.fetch_texel(tile, s1, t0, tlut_enable, tlut_ia16, conv);
        let c01 = self.fetch_texel(tile, s0, t1, tlut_enable, tlut_ia16, conv);

        let mut out = [0u8; 4];
        if fs + ft <= 32 {
            for ch in 0..4 {
                let v = (c00[ch] as i32) * 32
                    + fs * (c10[ch] as i32 - c00[ch] as i32)
                    + ft * (c01[ch] as i32 - c00[ch] as i32);
                out[ch] = ((v + 16) >> 5).clamp(0, 255) as u8;
            }
        } else {
            let c11 = self.fetch_texel(tile, s1, t1, tlut_enable, tlut_ia16, conv);
            let ifs = 32 - fs;
            let ift = 32 - ft;
            for ch in 0..4 {
                let v = (c11[ch] as i32) * 32
                    + ifs * (c01[ch] as i32 - c11[ch] as i32)
                    + ift * (c10[ch] as i32 - c11[ch] as i32);
                out[ch] = ((v + 16) >> 5).clamp(0, 255) as u8;
            }
        }
        out
    }

    /// Decodes `tile` from TMEM into a flat RGBA8888 image `(width, height, content_hash, rgba)`
    /// suitable for `WGP1` `UploadTexture` in HLE / WebGL2 fallback paths.
    pub fn decode_tile_rgba8888(
        &self,
        tile: &RdpTile,
        tlut_enable: bool,
        tlut_ia16: bool,
        conv: &RdpConvert,
        sampling_flags: u16,
    ) -> (u16, u16, u64, Vec<u8>) {
        let w = tile.width_texels().clamp(1, 256);
        let h = tile.height_texels().clamp(1, 256);
        let mut rgba = vec![0u8; w as usize * h as usize * 4];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let px = self.fetch_texel(tile, x, y, tlut_enable, tlut_ia16, conv);
                let off = (y * w as usize + x) * 4;
                rgba[off..off + 4].copy_from_slice(&px);
            }
        }
        let seed = ((w as u64) << 32) | ((h as u64) << 16) | (sampling_flags as u64);
        let hash = xxhash64(&rgba, seed);
        (w, h, hash, rgba)
    }
}
