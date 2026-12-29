// SPDX-License-Identifier: MIT
//! Clean-room PSP GE texture decoder:
//! - PSP 16×8 byte-tile unswizzler
//! - Direct color formats (`PSM_5650`, `PSM_5551`, `PSM_4444`, `PSM_8888`)
//! - CLUT indexed formats (`PSM_T4`, `PSM_T8`, `PSM_T16`, `PSM_T32`) with `CMODE` shift/mask/start
//! - PSP-layout S3TC block compression (`PSM_DXT1`, `PSM_DXT3`, `PSM_DXT5`)
//! - 64-bit `xxhash64` content-hash deduplication cache (transient host-only, resettable).

use std::collections::HashMap;

use wasmulator_runtime_common::xxhash64;

use crate::dl::GeMemory;
use crate::regs::{
    normalize_edram_or_ram_addr, ClutPixelFormat, GeState, TexturePixelFormat, GE_CLUT_RAM_BYTES,
};

/// `UploadTexture` wire format code for decoded RGBA8888 texels.
pub const TEX_FORMAT_RGBA8888: u16 = 0;

/// `UploadTexture` sampling flag bits (locked with `SHADER_PSP_GU` / `web-psp`).
pub mod tex_upload_flags {
    pub const CLAMP_U: u16 = 1 << 0;
    pub const CLAMP_V: u16 = 1 << 1;
    pub const NEAREST: u16 = 1 << 2;
}

/// Decoded RGBA8888 texture image with locked `xxhash64` content hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedTexture {
    pub width: u16,
    pub height: u16,
    pub flags: u16,
    pub content_hash: u64,
    pub rgba: Vec<u8>,
}

/// Unpacks a PSP `PSM_5650` (BGR565 LE) 16-bit pixel into `[R, G, B, 255]`.
#[inline]
pub const fn unpack_5650(v: u16) -> [u8; 4] {
    let r5 = (v & 0x1F) as u8;
    let g6 = ((v >> 5) & 0x3F) as u8;
    let b5 = ((v >> 11) & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
        0xFF,
    ]
}

/// Unpacks a PSP `PSM_5551` (ABGR1555 LE) 16-bit pixel into `[R, G, B, A]`.
#[inline]
pub const fn unpack_5551(v: u16) -> [u8; 4] {
    let r5 = (v & 0x1F) as u8;
    let g5 = ((v >> 5) & 0x1F) as u8;
    let b5 = ((v >> 10) & 0x1F) as u8;
    let a = if (v & 0x8000) != 0 { 0xFF } else { 0x00 };
    [
        (r5 << 3) | (r5 >> 2),
        (g5 << 3) | (g5 >> 2),
        (b5 << 3) | (b5 >> 2),
        a,
    ]
}

/// Unpacks a PSP `PSM_4444` (ABGR4444 LE) 16-bit pixel into `[R, G, B, A]`.
#[inline]
pub const fn unpack_4444(v: u16) -> [u8; 4] {
    let r4 = (v & 0x0F) as u8;
    let g4 = ((v >> 4) & 0x0F) as u8;
    let b4 = ((v >> 8) & 0x0F) as u8;
    let a4 = ((v >> 12) & 0x0F) as u8;
    [
        (r4 << 4) | r4,
        (g4 << 4) | g4,
        (b4 << 4) | b4,
        (a4 << 4) | a4,
    ]
}

/// Unpacks a PSP `PSM_8888` (ABGR8888 LE) 32-bit pixel into `[R, G, B, A]`.
#[inline]
pub const fn unpack_8888(v: u32) -> [u8; 4] {
    [
        (v & 0xFF) as u8,
        ((v >> 8) & 0xFF) as u8,
        ((v >> 16) & 0xFF) as u8,
        ((v >> 24) & 0xFF) as u8,
    ]
}

/// Unpacks a standard S3TC RGB565 (R in bits `11..15`, G in `5..10`, B in `0..4`) endpoint.
#[inline]
const fn unpack_s3tc_rgb565(v: u16) -> [u8; 4] {
    let r5 = ((v >> 11) & 0x1F) as u8;
    let g6 = ((v >> 5) & 0x3F) as u8;
    let b5 = (v & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
        0xFF,
    ]
}

/// Unswizzles a PSP 16×8 byte-tile swizzled buffer into linear row-major layout.
///
/// Each PSP swizzle tile covers `16` bytes horizontally × `8` rows vertically (`128` bytes).
/// `row_bytes` is the linear stride of one scanline in bytes; `height` is the number of rows.
pub fn unswizzle_16x8(src: &[u8], row_bytes: usize, height: usize, dst: &mut Vec<u8>) {
    let out_len = row_bytes.saturating_mul(height);
    dst.resize(out_len, 0);
    if row_bytes == 0 || height == 0 {
        return;
    }

    let row_blocks = row_bytes.div_ceil(16);
    for y in 0..height {
        let block_y = y >> 3;
        let in_block_y = y & 7;
        let dst_row = y * row_bytes;
        for bx_block in 0..row_blocks {
            let src_off = ((block_y * row_blocks + bx_block) << 7) + (in_block_y << 4);
            let dst_x = bx_block << 4;
            let copy_len = (row_bytes - dst_x).min(16);
            if src_off + copy_len <= src.len() {
                dst[dst_row + dst_x..dst_row + dst_x + copy_len]
                    .copy_from_slice(&src[src_off..src_off + copy_len]);
            } else {
                for i in 0..copy_len {
                    dst[dst_row + dst_x + i] = src.get(src_off + i).copied().unwrap_or(0);
                }
            }
        }
    }
}

/// Swizzles a linear row-major texture into PSP 16×8 byte-tile layout (useful for tests & tools).
pub fn swizzle_16x8(src: &[u8], row_bytes: usize, height: usize) -> Vec<u8> {
    if row_bytes == 0 || height == 0 {
        return Vec::new();
    }
    let row_blocks = row_bytes.div_ceil(16);
    let block_rows = height.div_ceil(8);
    let mut out = vec![0u8; row_blocks * block_rows * 128];
    for y in 0..height {
        let block_y = y >> 3;
        let in_block_y = y & 7;
        let src_row = y * row_bytes;
        for bx_block in 0..row_blocks {
            let dst_off = ((block_y * row_blocks + bx_block) << 7) + (in_block_y << 4);
            let src_x = bx_block << 4;
            let copy_len = (row_bytes - src_x).min(16);
            if src_row + src_x + copy_len <= src.len() {
                out[dst_off..dst_off + copy_len]
                    .copy_from_slice(&src[src_row + src_x..src_row + src_x + copy_len]);
            }
        }
    }
    out
}

/// Looks up one entry in the GE on-chip CLUT RAM (`1024` bytes) applying `CMODE`.
#[inline]
pub fn lookup_clut(state: &GeState, raw_index: u32) -> [u8; 4] {
    let idx = ((raw_index >> state.clut_shift) & (state.clut_mask as u32))
        .wrapping_add(state.clut_start as u32) as usize;
    match state.clut_format {
        ClutPixelFormat::Psm8888 => {
            let off = (idx & 0xFF) * 4;
            let raw = u32::from_le_bytes([
                state.clut_ram[off],
                state.clut_ram[off + 1],
                state.clut_ram[off + 2],
                state.clut_ram[off + 3],
            ]);
            unpack_8888(raw)
        }
        ClutPixelFormat::Psm5650 => {
            let off = (idx & 0x1FF) * 2;
            let raw = u16::from_le_bytes([state.clut_ram[off], state.clut_ram[off + 1]]);
            unpack_5650(raw)
        }
        ClutPixelFormat::Psm5551 => {
            let off = (idx & 0x1FF) * 2;
            let raw = u16::from_le_bytes([state.clut_ram[off], state.clut_ram[off + 1]]);
            unpack_5551(raw)
        }
        ClutPixelFormat::Psm4444 => {
            let off = (idx & 0x1FF) * 2;
            let raw = u16::from_le_bytes([state.clut_ram[off], state.clut_ram[off + 1]]);
            unpack_4444(raw)
        }
    }
}

/// Computes the 4-entry color palette for a PSP DXT1/DXT3/DXT5 block (`c0`, `c1` are RGB565).
#[inline]
fn build_dxt_color_palette(c0: u16, c1: u16, allow_transparent: bool) -> [[u8; 4]; 4] {
    let p0 = unpack_s3tc_rgb565(c0);
    let p1 = unpack_s3tc_rgb565(c1);
    if !allow_transparent || c0 > c1 {
        let p2 = [
            ((2 * p0[0] as u16 + p1[0] as u16 + 1) / 3) as u8,
            ((2 * p0[1] as u16 + p1[1] as u16 + 1) / 3) as u8,
            ((2 * p0[2] as u16 + p1[2] as u16 + 1) / 3) as u8,
            0xFF,
        ];
        let p3 = [
            ((p0[0] as u16 + 2 * p1[0] as u16 + 1) / 3) as u8,
            ((p0[1] as u16 + 2 * p1[1] as u16 + 1) / 3) as u8,
            ((p0[2] as u16 + 2 * p1[2] as u16 + 1) / 3) as u8,
            0xFF,
        ];
        [p0, p1, p2, p3]
    } else {
        let p2 = [
            ((p0[0] as u16 + p1[0] as u16) >> 1) as u8,
            ((p0[1] as u16 + p1[1] as u16) >> 1) as u8,
            ((p0[2] as u16 + p1[2] as u16) >> 1) as u8,
            0xFF,
        ];
        [p0, p1, p2, [0, 0, 0, 0]]
    }
}

/// Builds the 8-entry alpha lookup table for a PSP DXT5 block.
#[inline]
fn build_dxt5_alpha_table(a0: u8, a1: u8) -> [u8; 8] {
    let mut table = [0u8; 8];
    table[0] = a0;
    table[1] = a1;
    let a0_u = a0 as u16;
    let a1_u = a1 as u16;
    if a0 > a1 {
        for k in 0..6usize {
            table[2 + k] = (((6 - k) as u16 * a0_u + (k + 1) as u16 * a1_u + 3) / 7) as u8;
        }
    } else {
        for k in 0..4usize {
            table[2 + k] = (((4 - k) as u16 * a0_u + (k + 1) as u16 * a1_u + 2) / 5) as u8;
        }
        table[6] = 0;
        table[7] = 255;
    }
    table
}

/// Computes `UploadTexture` flags from the active GE texture wrap/filter state.
#[inline]
pub const fn texture_upload_flags(state: &GeState) -> u16 {
    (if state.tex_clamp_u {
        tex_upload_flags::CLAMP_U
    } else {
        0
    }) | (if state.tex_clamp_v {
        tex_upload_flags::CLAMP_V
    } else {
        0
    }) | (if state.is_nearest_filter() {
        tex_upload_flags::NEAREST
    } else {
        0
    })
}

/// Computes the canonical 64-bit `xxhash64` texture key incorporating dimensions and sampling flags.
#[inline]
pub fn compute_texture_hash(rgba: &[u8], width: u16, height: u16, flags: u16) -> u64 {
    let seed = ((width as u64) << 32) | ((height as u64) << 16) | (flags as u64);
    xxhash64(rgba, seed)
}

/// Decodes level-0 active texture from `mem` and `state` into RGBA8888, returning its `xxhash64`
/// content hash and metadata.
pub fn decode_ge_texture<M: GeMemory>(
    mem: &M,
    state: &GeState,
    raw_scratch: &mut Vec<u8>,
    linear_scratch: &mut Vec<u8>,
    out_rgba: &mut Vec<u8>,
) -> (u16, u16, u16, u64) {
    let (width, height) = state.tex_size(0);
    let w = width as usize;
    let h = height as usize;
    let stride_texels = (state.tbw[0] as usize).max(w);
    let base_addr = normalize_edram_or_ram_addr(state.tbp[0], false);
    let flags = texture_upload_flags(state);

    out_rgba.resize(w * h * 4, 0);

    match state.tex_psm {
        TexturePixelFormat::Dxt1 | TexturePixelFormat::Dxt3 | TexturePixelFormat::Dxt5 => {
            let block_bytes = if state.tex_psm == TexturePixelFormat::Dxt1 {
                8usize
            } else {
                16usize
            };
            let blocks_x = w.div_ceil(4);
            let blocks_y = h.div_ceil(4);
            let stride_blocks = stride_texels.div_ceil(4).max(blocks_x);
            let total_bytes = stride_blocks * blocks_y * block_bytes;
            raw_scratch.resize(total_bytes, 0);
            mem.read_slice(base_addr, raw_scratch);

            for by in 0..blocks_y {
                for bx in 0..blocks_x {
                    let off = (by * stride_blocks + bx) * block_bytes;
                    let color_idx_word = u32::from_le_bytes([
                        raw_scratch[off],
                        raw_scratch[off + 1],
                        raw_scratch[off + 2],
                        raw_scratch[off + 3],
                    ]);
                    let c0 = u16::from_le_bytes([raw_scratch[off + 4], raw_scratch[off + 5]]);
                    let c1 = u16::from_le_bytes([raw_scratch[off + 6], raw_scratch[off + 7]]);
                    let pal =
                        build_dxt_color_palette(c0, c1, state.tex_psm == TexturePixelFormat::Dxt1);

                    let dxt5_table = if state.tex_psm == TexturePixelFormat::Dxt5 {
                        build_dxt5_alpha_table(raw_scratch[off + 14], raw_scratch[off + 15])
                    } else {
                        [0xFF; 8]
                    };
                    let dxt5_bits: u64 = if state.tex_psm == TexturePixelFormat::Dxt5 {
                        (raw_scratch[off + 8] as u64)
                            | ((raw_scratch[off + 9] as u64) << 8)
                            | ((raw_scratch[off + 10] as u64) << 16)
                            | ((raw_scratch[off + 11] as u64) << 24)
                            | ((raw_scratch[off + 12] as u64) << 32)
                            | ((raw_scratch[off + 13] as u64) << 40)
                    } else {
                        0
                    };

                    for py in 0..4usize {
                        let dst_y = by * 4 + py;
                        if dst_y >= h {
                            continue;
                        }
                        let dxt3_row = if state.tex_psm == TexturePixelFormat::Dxt3 {
                            u16::from_le_bytes([
                                raw_scratch[off + 8 + py * 2],
                                raw_scratch[off + 9 + py * 2],
                            ])
                        } else {
                            0
                        };

                        for px in 0..4usize {
                            let dst_x = bx * 4 + px;
                            if dst_x >= w {
                                continue;
                            }
                            let pix_i = py * 4 + px;
                            let code = ((color_idx_word >> (pix_i * 2)) & 3) as usize;
                            let mut rgba = pal[code];
                            match state.tex_psm {
                                TexturePixelFormat::Dxt1 => {}
                                TexturePixelFormat::Dxt3 => {
                                    let a4 = ((dxt3_row >> (px * 4)) & 0x0F) as u8;
                                    rgba[3] = (a4 << 4) | a4;
                                }
                                TexturePixelFormat::Dxt5 => {
                                    let a_code = ((dxt5_bits >> (pix_i * 3)) & 7) as usize;
                                    rgba[3] = dxt5_table[a_code];
                                }
                                _ => {}
                            }
                            let dst_off = (dst_y * w + dst_x) * 4;
                            out_rgba[dst_off..dst_off + 4].copy_from_slice(&rgba);
                        }
                    }
                }
            }
        }
        _ => {
            let row_bytes = match state.tex_psm {
                TexturePixelFormat::T4 => stride_texels.div_ceil(2),
                TexturePixelFormat::T8 => stride_texels,
                TexturePixelFormat::Psm5650
                | TexturePixelFormat::Psm5551
                | TexturePixelFormat::Psm4444
                | TexturePixelFormat::T16 => stride_texels * 2,
                TexturePixelFormat::Psm8888 | TexturePixelFormat::T32 => stride_texels * 4,
                _ => stride_texels * 4,
            };

            let src_slice: &[u8] = if state.tex_swizzle {
                let row_blocks = row_bytes.div_ceil(16);
                let block_rows = h.div_ceil(8);
                let swizzled_len = row_blocks * block_rows * 128;
                raw_scratch.resize(swizzled_len, 0);
                mem.read_slice(base_addr, raw_scratch);
                unswizzle_16x8(raw_scratch, row_bytes, h, linear_scratch);
                linear_scratch.as_slice()
            } else {
                let linear_len = row_bytes * h;
                raw_scratch.resize(linear_len, 0);
                mem.read_slice(base_addr, raw_scratch);
                raw_scratch.as_slice()
            };

            for y in 0..h {
                let row_off = y * row_bytes;
                let dst_row = y * w * 4;
                for x in 0..w {
                    let rgba = match state.tex_psm {
                        TexturePixelFormat::Psm5650 => {
                            let off = row_off + x * 2;
                            unpack_5650(u16::from_le_bytes([src_slice[off], src_slice[off + 1]]))
                        }
                        TexturePixelFormat::Psm5551 => {
                            let off = row_off + x * 2;
                            unpack_5551(u16::from_le_bytes([src_slice[off], src_slice[off + 1]]))
                        }
                        TexturePixelFormat::Psm4444 => {
                            let off = row_off + x * 2;
                            unpack_4444(u16::from_le_bytes([src_slice[off], src_slice[off + 1]]))
                        }
                        TexturePixelFormat::Psm8888 => {
                            let off = row_off + x * 4;
                            unpack_8888(u32::from_le_bytes([
                                src_slice[off],
                                src_slice[off + 1],
                                src_slice[off + 2],
                                src_slice[off + 3],
                            ]))
                        }
                        TexturePixelFormat::T4 => {
                            let byte = src_slice[row_off + (x >> 1)];
                            let raw_idx = if (x & 1) == 0 { byte & 0x0F } else { byte >> 4 } as u32;
                            lookup_clut(state, raw_idx)
                        }
                        TexturePixelFormat::T8 => {
                            let raw_idx = src_slice[row_off + x] as u32;
                            lookup_clut(state, raw_idx)
                        }
                        TexturePixelFormat::T16 => {
                            let off = row_off + x * 2;
                            let raw_idx =
                                u16::from_le_bytes([src_slice[off], src_slice[off + 1]]) as u32;
                            lookup_clut(state, raw_idx)
                        }
                        TexturePixelFormat::T32 => {
                            let off = row_off + x * 4;
                            let raw_idx = u32::from_le_bytes([
                                src_slice[off],
                                src_slice[off + 1],
                                src_slice[off + 2],
                                src_slice[off + 3],
                            ]);
                            lookup_clut(state, raw_idx)
                        }
                        _ => [255, 255, 255, 255],
                    };
                    let d = dst_row + x * 4;
                    out_rgba[d..d + 4].copy_from_slice(&rgba);
                }
            }
        }
    }

    let hash = compute_texture_hash(&out_rgba[..w * h * 4], width, height, flags);
    (width, height, flags, hash)
}

/// Host-only transient texture decoding & session `xxhash64` upload deduplication cache.
///
/// Never serialized into guest save-states (`#[serde(skip)]` on parent struct).
#[derive(Clone, Debug)]
pub struct TextureCache {
    decoded: HashMap<u64, DecodedTexture>,
    decode_order: Vec<u64>,
    uploaded_hashes: Vec<u64>,
    max_decoded_entries: usize,
    max_uploaded_hashes: usize,
    raw_scratch: Vec<u8>,
    linear_scratch: Vec<u8>,
    rgba_scratch: Vec<u8>,
}

impl Default for TextureCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TextureCache {
    /// Creates a new texture cache with sensible bounded capacities (`256` decoded textures,
    /// `512` session-uploaded `xxhash64` keys).
    pub fn new() -> Self {
        Self::with_capacity(256, 512)
    }

    pub fn with_capacity(max_decoded_entries: usize, max_uploaded_hashes: usize) -> Self {
        Self {
            decoded: HashMap::with_capacity(max_decoded_entries.min(256)),
            decode_order: Vec::with_capacity(max_decoded_entries.min(256)),
            uploaded_hashes: Vec::with_capacity(max_uploaded_hashes.min(512)),
            max_decoded_entries: max_decoded_entries.max(1),
            max_uploaded_hashes: max_uploaded_hashes.max(1),
            raw_scratch: Vec::with_capacity(64 * 1024),
            linear_scratch: Vec::with_capacity(64 * 1024),
            rgba_scratch: Vec::with_capacity(256 * 256 * 4),
        }
    }

    /// Clears both the decoded texture store and the session-uploaded `xxhash64` dedup set.
    pub fn clear(&mut self) {
        self.decoded.clear();
        self.decode_order.clear();
        self.uploaded_hashes.clear();
    }

    /// Clears only the session-uploaded `xxhash64` dedup set (forces re-emission of
    /// `UploadTexture` commands on the next frame, e.g. after WebGPU device loss or save load).
    pub fn reset_uploaded_session(&mut self) {
        self.uploaded_hashes.clear();
    }

    /// Returns `true` if `content_hash` has already been uploaded in the current host session.
    #[inline]
    pub fn is_uploaded(&self, content_hash: u64) -> bool {
        self.uploaded_hashes.contains(&content_hash)
    }

    /// Marks `content_hash` as uploaded in the current host session.
    pub fn mark_uploaded(&mut self, content_hash: u64) {
        if self.uploaded_hashes.contains(&content_hash) {
            return;
        }
        if self.max_uploaded_hashes == 0 {
            self.max_uploaded_hashes = 512;
        }
        if self.uploaded_hashes.len() >= self.max_uploaded_hashes
            && !self.uploaded_hashes.is_empty()
        {
            self.uploaded_hashes.remove(0);
        }
        self.uploaded_hashes.push(content_hash);
    }

    /// Number of currently cached decoded textures.
    #[inline]
    pub fn decoded_len(&self) -> usize {
        self.decoded.len()
    }

    /// Number of session-uploaded deduplicated texture hashes.
    #[inline]
    pub fn uploaded_len(&self) -> usize {
        self.uploaded_hashes.len()
    }

    /// Retrieves a decoded texture by its `xxhash64` content hash.
    #[inline]
    pub fn get(&self, content_hash: u64) -> Option<&DecodedTexture> {
        self.decoded.get(&content_hash)
    }

    /// Decodes the active GE texture from `mem`, caches it by `xxhash64`, and returns its hash.
    pub fn decode_and_cache<M: GeMemory>(&mut self, mem: &M, state: &GeState) -> u64 {
        let (width, height, flags, hash) = decode_ge_texture(
            mem,
            state,
            &mut self.raw_scratch,
            &mut self.linear_scratch,
            &mut self.rgba_scratch,
        );
        if !self.decoded.contains_key(&hash) {
            if self.max_decoded_entries == 0 {
                self.max_decoded_entries = 256;
            }
            if self.decoded.len() >= self.max_decoded_entries {
                if let Some(evict) = self.decode_order.first().copied() {
                    self.decode_order.remove(0);
                    self.decoded.remove(&evict);
                }
            }
            let byte_len = (width as usize) * (height as usize) * 4;
            let entry = DecodedTexture {
                width,
                height,
                flags,
                content_hash: hash,
                rgba: self.rgba_scratch[..byte_len].to_vec(),
            };
            self.decoded.insert(hash, entry);
            self.decode_order.push(hash);
        }
        hash
    }

    /// Inserts an already-decoded RGBA8888 texture into the cache (for `WGP1` direct replay).
    pub fn insert_decoded(&mut self, tex: DecodedTexture) {
        let hash = tex.content_hash;
        if !self.decoded.contains_key(&hash) {
            if self.max_decoded_entries == 0 {
                self.max_decoded_entries = 256;
            }
            if self.decoded.len() >= self.max_decoded_entries {
                if let Some(evict) = self.decode_order.first().copied() {
                    self.decode_order.remove(0);
                    self.decoded.remove(&evict);
                }
            }
            self.decode_order.push(hash);
        }
        self.decoded.insert(hash, tex);
    }
}

/// Copies `clut_blocks * 32` bytes (capped at `GE_CLUT_RAM_BYTES = 1024`) from `mem` into
/// `state.clut_ram` and advances `state.clut_version`.
pub fn execute_cload<M: GeMemory>(mem: &M, state: &mut GeState, blocks: u32) {
    let byte_len = ((blocks & 0x3F) as usize * 32).min(GE_CLUT_RAM_BYTES);
    if byte_len == 0 {
        return;
    }
    let addr = normalize_edram_or_ram_addr(state.cbp, false);
    mem.read_slice(addr, &mut state.clut_ram[..byte_len]);
    state.clut_version = state.clut_version.wrapping_add(1);
}
