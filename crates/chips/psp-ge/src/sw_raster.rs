// SPDX-License-Identifier: MIT
//! Clean-room `480 × 272` RGBA8888 + Z-buffer + Stencil software reference rasterizer
//! consuming the exact same locked `SHADER_PSP_GU` primitives/state and `WGP1` command streams
//! (for headless CLI PNG dumps, `test-suite`, `tui`, and WebGPU/WebGL2 PSNR parity verification).

use wasmulator_core_api::{GpuCommandBuffer, GpuCommandOpcode};

use crate::dl::GeMemory;
use crate::emitter::{
    attr_bits, gu_flags, unpack_psp_gu_attr0, BatchTexture, DecodedUniformSlot0, DrawBatch,
    GeFrame, PspGuVertex, VirtualRttTracker, INDEX_FORMAT_U32, SHADER_PSP_GU_UNIFORM_SLOT0_BYTES,
    SHADER_PSP_GU_VERTEX_STRIDE, TOPOLOGY_TRIANGLE_LIST,
};
use crate::regs::{
    is_edram_addr, normalize_edram_or_ram_addr, BlendOp, ColorTestFunc, CompareFunc,
    FrameBufferPixelFormat, GeState, StencilOp, TexFunc, MAX_VIRTUAL_RTTS, PSP_SCREEN_HEIGHT,
    PSP_SCREEN_WIDTH,
};
use crate::texture::{
    unpack_4444, unpack_5551, unpack_5650, unpack_8888, DecodedTexture, TextureCache,
};

const FB_W: usize = PSP_SCREEN_WIDTH as usize;
const FB_H: usize = PSP_SCREEN_HEIGHT as usize;
const FB_PIXELS: usize = FB_W * FB_H;

/// Mutable view of one active rasterization target (primary `480×272` or Virtual RTT `1..=8`).
struct TargetBuffers<'a> {
    width: usize,
    height: usize,
    color: &'a mut [u8],
    depth: &'a mut [f32],
    stencil: &'a mut [u8],
}

/// Texture sampling source (either decoded RGBA8888 texture or captured Virtual EDRAM RTT).
struct SampleSource<'a> {
    width: usize,
    height: usize,
    rgba: &'a [u8],
}

/// Clean-room software 3D reference rasterizer (`480 × 272` RGBA8888 + Z + Stencil + 8 RTTs).
#[derive(Clone, Debug)]
pub struct SwRasterizer {
    color: Vec<u8>,
    depth: Vec<f32>,
    stencil: Vec<u8>,
    rtt_color: [Vec<u8>; MAX_VIRTUAL_RTTS],
    rtt_depth: [Vec<f32>; MAX_VIRTUAL_RTTS],
    rtt_stencil: [Vec<u8>; MAX_VIRTUAL_RTTS],
    rtt_dims: [(u16, u16); MAX_VIRTUAL_RTTS],
}

impl Default for SwRasterizer {
    fn default() -> Self {
        Self::new()
    }
}

impl SwRasterizer {
    /// Allocates primary `480 × 272` RGBA8888 color, depth (`f32`), and stencil (`u8`) buffers.
    pub fn new() -> Self {
        Self {
            color: vec![0u8; FB_PIXELS * 4],
            depth: vec![1.0f32; FB_PIXELS],
            stencil: vec![0u8; FB_PIXELS],
            rtt_color: core::array::from_fn(|_| Vec::new()),
            rtt_depth: core::array::from_fn(|_| Vec::new()),
            rtt_stencil: core::array::from_fn(|_| Vec::new()),
            rtt_dims: [(0, 0); MAX_VIRTUAL_RTTS],
        }
    }

    /// Primary `480 × 272` RGBA8888 pixel buffer (`480 * 272 * 4` bytes).
    #[inline]
    pub fn color_rgba8888(&self) -> &[u8] {
        &self.color
    }

    /// Primary `480 × 272` normalized depth buffer (`[0.0, 1.0]`).
    #[inline]
    pub fn depth_buffer(&self) -> &[f32] {
        &self.depth
    }

    /// Primary `480 × 272` stencil buffer.
    #[inline]
    pub fn stencil_buffer(&self) -> &[u8] {
        &self.stencil
    }

    /// Returns pixel `[R, G, B, A]` at `(x, y)` on the primary `480 × 272` display.
    #[inline]
    pub fn pixel(&self, x: u16, y: u16) -> [u8; 4] {
        if x >= PSP_SCREEN_WIDTH || y >= PSP_SCREEN_HEIGHT {
            return [0, 0, 0, 0];
        }
        let off = (y as usize * FB_W + x as usize) * 4;
        [
            self.color[off],
            self.color[off + 1],
            self.color[off + 2],
            self.color[off + 3],
        ]
    }

    /// Returns the RGBA8888 pixels and `(width, height)` of Virtual RTT slot `rtt_id` (`1..=8`).
    pub fn rtt_pixels(&self, rtt_id: u32) -> Option<(&[u8], u16, u16)> {
        if !(1..=MAX_VIRTUAL_RTTS as u32).contains(&rtt_id) {
            return None;
        }
        let idx = (rtt_id - 1) as usize;
        let (w, h) = self.rtt_dims[idx];
        if w == 0 || h == 0 {
            return None;
        }
        Some((&self.rtt_color[idx], w, h))
    }

    /// Clears the primary color, depth, and stencil buffers.
    pub fn clear_primary(&mut self, rgba: [u8; 4], depth: f32, stencil: u8) {
        for px in self.color.chunks_exact_mut(4) {
            px.copy_from_slice(&rgba);
        }
        self.depth.fill(depth);
        self.stencil.fill(stencil);
    }

    /// Seeds a rasterization target's color buffer from guest EDRAM (`fbp`, `fbw`, `psm`),
    /// preserving CPU-written EDRAM contents before rasterizing non-cleared GE draws on top.
    pub fn seed_color_from_mem<M: GeMemory>(
        &mut self,
        mem: &M,
        fbp: u32,
        fbw: u16,
        psm: FrameBufferPixelFormat,
        rt_id: u32,
        dims_hint: (u16, u16),
    ) {
        let fbp_norm = normalize_edram_or_ram_addr(fbp, true);
        if !is_edram_addr(fbp_norm) {
            return;
        }
        if rt_id >= 1 {
            self.ensure_rtt(rt_id, dims_hint.0, dims_hint.1);
        }
        let target = self.target_buffers_mut(rt_id);
        let w = target.width;
        let h = target.height;
        let stride = (fbw as usize).max(w);
        let bpp = psm.bytes_per_pixel();
        let mut row_raw = [0u8; FB_W * 4];
        let row_bytes = w * bpp;

        for y in 0..h {
            let src_addr = fbp_norm.wrapping_add((y * stride * bpp) as u32);
            mem.read_slice(src_addr, &mut row_raw[..row_bytes]);
            let dst_row = y * w * 4;
            match psm {
                FrameBufferPixelFormat::Psm8888 => {
                    for x in 0..w {
                        let s = x * 4;
                        let px = unpack_8888(u32::from_le_bytes([
                            row_raw[s],
                            row_raw[s + 1],
                            row_raw[s + 2],
                            row_raw[s + 3],
                        ]));
                        target.color[dst_row + s..dst_row + s + 4].copy_from_slice(&px);
                    }
                }
                FrameBufferPixelFormat::Psm5650 => {
                    for x in 0..w {
                        let s = x * 2;
                        let px = unpack_5650(u16::from_le_bytes([row_raw[s], row_raw[s + 1]]));
                        target.color[dst_row + x * 4..dst_row + x * 4 + 4].copy_from_slice(&px);
                    }
                }
                FrameBufferPixelFormat::Psm5551 => {
                    for x in 0..w {
                        let s = x * 2;
                        let px = unpack_5551(u16::from_le_bytes([row_raw[s], row_raw[s + 1]]));
                        target.color[dst_row + x * 4..dst_row + x * 4 + 4].copy_from_slice(&px);
                    }
                }
                FrameBufferPixelFormat::Psm4444 => {
                    for x in 0..w {
                        let s = x * 2;
                        let px = unpack_4444(u16::from_le_bytes([row_raw[s], row_raw[s + 1]]));
                        target.color[dst_row + x * 4..dst_row + x * 4 + 4].copy_from_slice(&px);
                    }
                }
            }
        }
    }

    /// Writes the 16-bit depth buffer of `rt_id` (`0` = primary, `1..=8` = Virtual RTT) back
    /// into guest EDRAM at `state.resolved_zbp()` using stride `state.zbw`.
    pub fn writeback_depth_to_mem<M: GeMemory>(&self, mem: &mut M, state: &GeState, rt_id: u32) {
        let zbp = state.resolved_zbp();
        if !is_edram_addr(zbp) {
            return;
        }
        let (depth_slice, w, h) = if rt_id >= 1 && (rt_id as usize) <= MAX_VIRTUAL_RTTS {
            let idx = (rt_id - 1) as usize;
            let (rw, rh) = self.rtt_dims[idx];
            if rw == 0 || rh == 0 {
                return;
            }
            (self.rtt_depth[idx].as_slice(), rw as usize, rh as usize)
        } else {
            (self.depth.as_slice(), FB_W, FB_H)
        };
        if depth_slice.len() < w * h {
            return;
        }
        let stride = (state.zbw as usize).max(w);
        let (lo, hi) = state.depth_bounds_norm();
        let reversed = state.is_reversed_depth();
        let mut row_buf = [0u8; FB_W * 2];

        for y in 0..h {
            let src_row = y * w;
            for x in 0..w {
                let z = depth_slice[src_row + x].clamp(0.0, 1.0);
                let z_hw_norm = if reversed {
                    (lo + hi - z).clamp(0.0, 1.0)
                } else {
                    z
                };
                let z16 = (z_hw_norm * 65535.0).round() as u16;
                let le = z16.to_le_bytes();
                row_buf[x * 2] = le[0];
                row_buf[x * 2 + 1] = le[1];
            }
            let dst_addr = zbp.wrapping_add((y * stride * 2) as u32);
            mem.write_slice(dst_addr, &row_buf[..w * 2]);
        }
    }

    /// Writes the rendered color buffer of `rt_id` (`0` = primary, `1..=8` = Virtual RTT) back
    /// into guest EDRAM at `fbp` using stride `fbw` and pixel storage mode `psm`.
    pub fn writeback_color_to_mem<M: GeMemory>(
        &self,
        mem: &mut M,
        fbp: u32,
        fbw: u16,
        psm: FrameBufferPixelFormat,
        rt_id: u32,
    ) {
        let fbp_norm = normalize_edram_or_ram_addr(fbp, true);
        if !is_edram_addr(fbp_norm) {
            return;
        }
        let (color_slice, w, h) = if rt_id >= 1 && (rt_id as usize) <= MAX_VIRTUAL_RTTS {
            let idx = (rt_id - 1) as usize;
            let (rw, rh) = self.rtt_dims[idx];
            if rw == 0 || rh == 0 {
                return;
            }
            (self.rtt_color[idx].as_slice(), rw as usize, rh as usize)
        } else {
            (self.color.as_slice(), FB_W, FB_H)
        };
        if color_slice.len() < w * h * 4 {
            return;
        }
        let stride = (fbw as usize).max(w);
        let bpp = psm.bytes_per_pixel();
        let mut row_buf = [0u8; FB_W * 4];

        for y in 0..h {
            let src_row = y * w * 4;
            let dst_addr = fbp_norm.wrapping_add((y * stride * bpp) as u32);
            match psm {
                FrameBufferPixelFormat::Psm8888 => {
                    mem.write_slice(dst_addr, &color_slice[src_row..src_row + w * 4]);
                }
                FrameBufferPixelFormat::Psm5650 => {
                    for x in 0..w {
                        let s = src_row + x * 4;
                        let r5 = (color_slice[s] >> 3) as u16;
                        let g6 = (color_slice[s + 1] >> 2) as u16;
                        let b5 = (color_slice[s + 2] >> 3) as u16;
                        let v = r5 | (g6 << 5) | (b5 << 11);
                        let le = v.to_le_bytes();
                        row_buf[x * 2] = le[0];
                        row_buf[x * 2 + 1] = le[1];
                    }
                    mem.write_slice(dst_addr, &row_buf[..w * 2]);
                }
                FrameBufferPixelFormat::Psm5551 => {
                    for x in 0..w {
                        let s = src_row + x * 4;
                        let r5 = (color_slice[s] >> 3) as u16;
                        let g5 = (color_slice[s + 1] >> 3) as u16;
                        let b5 = (color_slice[s + 2] >> 3) as u16;
                        let a1 = if color_slice[s + 3] >= 128 {
                            0x8000u16
                        } else {
                            0
                        };
                        let v = r5 | (g5 << 5) | (b5 << 10) | a1;
                        let le = v.to_le_bytes();
                        row_buf[x * 2] = le[0];
                        row_buf[x * 2 + 1] = le[1];
                    }
                    mem.write_slice(dst_addr, &row_buf[..w * 2]);
                }
                FrameBufferPixelFormat::Psm4444 => {
                    for x in 0..w {
                        let s = src_row + x * 4;
                        let r4 = (color_slice[s] >> 4) as u16;
                        let g4 = (color_slice[s + 1] >> 4) as u16;
                        let b4 = (color_slice[s + 2] >> 4) as u16;
                        let a4 = (color_slice[s + 3] >> 4) as u16;
                        let v = r4 | (g4 << 4) | (b4 << 8) | (a4 << 12);
                        let le = v.to_le_bytes();
                        row_buf[x * 2] = le[0];
                        row_buf[x * 2 + 1] = le[1];
                    }
                    mem.write_slice(dst_addr, &row_buf[..w * 2]);
                }
            }
        }
    }

    fn ensure_rtt(&mut self, rtt_id: u32, w: u16, h: u16) {
        if !(1..=MAX_VIRTUAL_RTTS as u32).contains(&rtt_id) {
            return;
        }
        let idx = (rtt_id - 1) as usize;
        let ww = w.clamp(1, PSP_SCREEN_WIDTH);
        let hh = h.clamp(1, PSP_SCREEN_HEIGHT);
        if self.rtt_dims[idx] != (ww, hh) {
            let count = ww as usize * hh as usize;
            self.rtt_color[idx].resize(count * 4, 0);
            self.rtt_depth[idx].resize(count, 1.0);
            self.rtt_stencil[idx].resize(count, 0);
            self.rtt_dims[idx] = (ww, hh);
        }
    }

    fn clear_target(&mut self, rt_id: u32, clear_flags: u32, clear_rgba: u32, clear_depth: f32) {
        let rgba = [
            (clear_rgba & 0xFF) as u8,
            ((clear_rgba >> 8) & 0xFF) as u8,
            ((clear_rgba >> 16) & 0xFF) as u8,
            ((clear_rgba >> 24) & 0xFF) as u8,
        ];
        if rt_id == 0 {
            if (clear_flags & 1) != 0 {
                for px in self.color.chunks_exact_mut(4) {
                    px.copy_from_slice(&rgba);
                }
            }
            if (clear_flags & 2) != 0 {
                self.depth.fill(clear_depth.clamp(0.0, 1.0));
            }
            if (clear_flags & 4) != 0 {
                self.stencil.fill(rgba[3]);
            }
        } else if (1..=MAX_VIRTUAL_RTTS as u32).contains(&rt_id) {
            let idx = (rt_id - 1) as usize;
            if self.rtt_dims[idx] == (0, 0) {
                self.ensure_rtt(rt_id, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
            }
            if (clear_flags & 1) != 0 {
                for px in self.rtt_color[idx].chunks_exact_mut(4) {
                    px.copy_from_slice(&rgba);
                }
            }
            if (clear_flags & 2) != 0 {
                self.rtt_depth[idx].fill(clear_depth.clamp(0.0, 1.0));
            }
            if (clear_flags & 4) != 0 {
                self.rtt_stencil[idx].fill(rgba[3]);
            }
        }
    }

    /// Rasterizes a recorded [`GeFrame`] using the exact same primitives, uniform slots,
    /// decoded textures, and Virtual EDRAM RTT bindings emitted to `WGP1`.
    pub fn render_frame(
        &mut self,
        frame: &GeFrame,
        tex_cache: &TextureCache,
        rtt_tracker: &VirtualRttTracker,
    ) {
        // Ensure RTT backing dimensions match tracker metadata.
        for rtt_id in 1..=(MAX_VIRTUAL_RTTS as u32) {
            if let Some(slot) = rtt_tracker.slot(rtt_id) {
                if slot.active {
                    self.ensure_rtt(rtt_id, slot.width, slot.height);
                }
            }
        }

        // Apply pass-level clears and draw batches in exact submission order.
        let mut clear_idx = 0usize;
        for (b_idx, batch) in frame.batches.iter().enumerate() {
            while clear_idx < frame.pass_clears.len()
                && frame.pass_clears[clear_idx].before_batch <= b_idx
            {
                let c = frame.pass_clears[clear_idx];
                self.clear_target(
                    c.render_target_id,
                    c.clear_flags,
                    c.clear_rgba,
                    c.clear_depth,
                );
                clear_idx += 1;
            }

            let Some(slot0) = DecodedUniformSlot0::from_le_bytes(&batch.uniform_slot0) else {
                continue;
            };
            if batch.render_target_id >= 1 {
                let (w, h) = rtt_tracker
                    .slot(batch.render_target_id)
                    .map(|s| (s.width, s.height))
                    .unwrap_or((PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT));
                self.ensure_rtt(batch.render_target_id, w, h);
            }

            // Copy RTT source texture if binding a Virtual RTT (avoids aliasing self-reads).
            let rtt_snapshot: Option<(usize, usize, Vec<u8>)> = match batch.texture {
                BatchTexture::VirtualRtt(rtt_id) => self
                    .rtt_pixels(rtt_id)
                    .map(|(px, w, h)| (w as usize, h as usize, px.to_vec())),
                _ => None,
            };

            let sample_src: Option<SampleSource<'_>> = match (&batch.texture, &rtt_snapshot) {
                (BatchTexture::TextureHash(hash), _) => {
                    tex_cache.get(*hash).map(|t| SampleSource {
                        width: t.width as usize,
                        height: t.height as usize,
                        rgba: &t.rgba,
                    })
                }
                (BatchTexture::VirtualRtt(_), Some((w, h, buf))) => Some(SampleSource {
                    width: *w,
                    height: *h,
                    rgba: buf.as_slice(),
                }),
                _ => None,
            };

            let mut target = self.target_buffers_mut(batch.render_target_id);
            let start = batch.first_index as usize;
            let end = (start + batch.index_count as usize).min(frame.indices.len());
            let tris = &frame.indices[start..end];

            for tri in tris.chunks_exact(3) {
                let (Some(&v0), Some(&v1), Some(&v2)) = (
                    frame.vertices.get(tri[0] as usize),
                    frame.vertices.get(tri[1] as usize),
                    frame.vertices.get(tri[2] as usize),
                ) else {
                    continue;
                };
                rasterize_triangle(&mut target, v0, v1, v2, batch, &slot0, sample_src.as_ref());
            }
        }

        while clear_idx < frame.pass_clears.len() {
            let c = frame.pass_clears[clear_idx];
            self.clear_target(
                c.render_target_id,
                c.clear_flags,
                c.clear_rgba,
                c.clear_depth,
            );
            clear_idx += 1;
        }
    }

    /// Decodes and rasterizes a raw `WGP1` v1 `GpuCommandBuffer` stream directly, verifying
    /// exact wire-level parity with `Wgp1Emitter` and `SHADER_PSP_GU`.
    pub fn render_wgp1(&mut self, cmd_buf: &GpuCommandBuffer) {
        let mut tex_cache = TextureCache::new();
        let mut vertices: Vec<PspGuVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut cur_rt = 0u32;
        let mut cur_vp = [
            0.0f32,
            0.0,
            PSP_SCREEN_WIDTH as f32,
            PSP_SCREEN_HEIGHT as f32,
        ];
        let mut cur_depth_bounds = (0.0f32, 1.0f32);
        let mut cur_scissor = [0u16, 0, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT];
        let mut cur_slot0_bytes = [0u8; SHADER_PSP_GU_UNIFORM_SLOT0_BYTES];
        let mut cur_slot0 =
            DecodedUniformSlot0::from_le_bytes(&cur_slot0_bytes).expect("128-byte uniform slot 0");
        let mut cur_tex = BatchTexture::None;

        for cmd in cmd_buf.iter() {
            let p = cmd.payload;
            match cmd.opcode {
                GpuCommandOpcode::BeginPass if p.len() >= 16 => {
                    cur_rt = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let cflags = u32::from_le_bytes([p[4], p[5], p[6], p[7]]);
                    let crgba = u32::from_le_bytes([p[8], p[9], p[10], p[11]]);
                    let cdepth = f32::from_bits(u32::from_le_bytes([p[12], p[13], p[14], p[15]]));
                    if cur_rt >= 1 {
                        self.ensure_rtt(cur_rt, PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
                    }
                    self.clear_target(cur_rt, cflags, crgba, cdepth);
                }
                GpuCommandOpcode::SetViewport if p.len() >= 24 => {
                    let rf = |o: usize| {
                        f32::from_bits(u32::from_le_bytes([p[o], p[o + 1], p[o + 2], p[o + 3]]))
                    };
                    cur_vp = [rf(0), rf(4), rf(8), rf(12)];
                    cur_depth_bounds = (rf(16), rf(20));
                }
                GpuCommandOpcode::SetScissor if p.len() >= 8 => {
                    cur_scissor = [
                        u16::from_le_bytes([p[0], p[1]]),
                        u16::from_le_bytes([p[2], p[3]]),
                        u16::from_le_bytes([p[4], p[5]]),
                        u16::from_le_bytes([p[6], p[7]]),
                    ];
                }
                GpuCommandOpcode::UploadTexture if p.len() >= 20 => {
                    let hash = u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]]);
                    let w = u16::from_le_bytes([p[8], p[9]]);
                    let h = u16::from_le_bytes([p[10], p[11]]);
                    let flags = u16::from_le_bytes([p[14], p[15]]);
                    let len = u32::from_le_bytes([p[16], p[17], p[18], p[19]]) as usize;
                    if 20 + len <= p.len() {
                        tex_cache.insert_decoded(DecodedTexture {
                            width: w,
                            height: h,
                            flags,
                            content_hash: hash,
                            rgba: p[20..20 + len].to_vec(),
                        });
                    }
                }
                GpuCommandOpcode::BindTexture if p.len() >= 12 => {
                    let hash =
                        u64::from_le_bytes([p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11]]);
                    cur_tex = if hash == 0 {
                        BatchTexture::None
                    } else {
                        BatchTexture::TextureHash(hash)
                    };
                }
                GpuCommandOpcode::BindVirtualRtt if p.len() >= 8 => {
                    let rtt_id = u32::from_le_bytes([p[4], p[5], p[6], p[7]]);
                    cur_tex = BatchTexture::VirtualRtt(rtt_id);
                }
                GpuCommandOpcode::SetUniforms if p.len() >= 8 => {
                    let slot = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let len = u32::from_le_bytes([p[4], p[5], p[6], p[7]]) as usize;
                    if slot == 0 && len >= SHADER_PSP_GU_UNIFORM_SLOT0_BYTES && 8 + len <= p.len() {
                        cur_slot0_bytes
                            .copy_from_slice(&p[8..8 + SHADER_PSP_GU_UNIFORM_SLOT0_BYTES]);
                        if let Some(d) = DecodedUniformSlot0::from_le_bytes(&cur_slot0_bytes) {
                            cur_slot0 = d;
                        }
                    }
                }
                GpuCommandOpcode::UploadVertices if p.len() >= 8 => {
                    let stride = u16::from_le_bytes([p[0], p[1]]) as usize;
                    let count = u32::from_le_bytes([p[4], p[5], p[6], p[7]]) as usize;
                    vertices.clear();
                    if stride == SHADER_PSP_GU_VERTEX_STRIDE as usize {
                        vertices.reserve(count);
                        for i in 0..count {
                            let off = 8 + i * stride;
                            if off + stride <= p.len() {
                                if let Some(v) = PspGuVertex::from_le_bytes(&p[off..off + stride]) {
                                    vertices.push(v);
                                }
                            }
                        }
                    }
                }
                GpuCommandOpcode::UploadIndices if p.len() >= 8 => {
                    let fmt = u16::from_le_bytes([p[0], p[1]]);
                    let count = u32::from_le_bytes([p[4], p[5], p[6], p[7]]) as usize;
                    indices.clear();
                    indices.reserve(count);
                    if fmt == INDEX_FORMAT_U32 {
                        for i in 0..count {
                            let off = 8 + i * 4;
                            if off + 4 <= p.len() {
                                indices.push(u32::from_le_bytes([
                                    p[off],
                                    p[off + 1],
                                    p[off + 2],
                                    p[off + 3],
                                ]));
                            }
                        }
                    } else {
                        for i in 0..count {
                            let off = 8 + i * 2;
                            if off + 2 <= p.len() {
                                indices.push(u16::from_le_bytes([p[off], p[off + 1]]) as u32);
                            }
                        }
                    }
                }
                GpuCommandOpcode::DrawIndexed if p.len() >= 16 => {
                    let topo = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let idx_count = u32::from_le_bytes([p[4], p[5], p[6], p[7]]) as usize;
                    let first_idx = u32::from_le_bytes([p[8], p[9], p[10], p[11]]) as usize;
                    let base_vtx = i32::from_le_bytes([p[12], p[13], p[14], p[15]]);
                    if topo != TOPOLOGY_TRIANGLE_LIST {
                        continue;
                    }
                    let batch = draw_batch_from_slot0(
                        cur_rt,
                        cur_vp,
                        cur_depth_bounds,
                        cur_scissor,
                        cur_tex,
                        cur_slot0_bytes,
                        &cur_slot0,
                    );
                    let rtt_snap: Option<(usize, usize, Vec<u8>)> = match cur_tex {
                        BatchTexture::VirtualRtt(id) => self
                            .rtt_pixels(id)
                            .map(|(px, w, h)| (w as usize, h as usize, px.to_vec())),
                        _ => None,
                    };
                    let sample_src: Option<SampleSource<'_>> = match (cur_tex, &rtt_snap) {
                        (BatchTexture::TextureHash(h), _) => {
                            tex_cache.get(h).map(|t| SampleSource {
                                width: t.width as usize,
                                height: t.height as usize,
                                rgba: &t.rgba,
                            })
                        }
                        (BatchTexture::VirtualRtt(_), Some((w, h, buf))) => Some(SampleSource {
                            width: *w,
                            height: *h,
                            rgba: buf.as_slice(),
                        }),
                        _ => None,
                    };
                    let mut target = self.target_buffers_mut(cur_rt);
                    let end = (first_idx + idx_count).min(indices.len());
                    for tri in indices[first_idx..end].chunks_exact(3) {
                        let vi = |raw: u32| -> Option<PspGuVertex> {
                            let idx = (raw as i64) + (base_vtx as i64);
                            if idx < 0 {
                                return None;
                            }
                            vertices.get(idx as usize).copied()
                        };
                        let (Some(v0), Some(v1), Some(v2)) = (vi(tri[0]), vi(tri[1]), vi(tri[2]))
                        else {
                            continue;
                        };
                        rasterize_triangle(
                            &mut target,
                            v0,
                            v1,
                            v2,
                            &batch,
                            &cur_slot0,
                            sample_src.as_ref(),
                        );
                    }
                }
                GpuCommandOpcode::DrawArrays if p.len() >= 12 => {
                    let topo = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let first_v = u32::from_le_bytes([p[4], p[5], p[6], p[7]]) as usize;
                    let v_count = u32::from_le_bytes([p[8], p[9], p[10], p[11]]) as usize;
                    if topo != TOPOLOGY_TRIANGLE_LIST {
                        continue;
                    }
                    let batch = draw_batch_from_slot0(
                        cur_rt,
                        cur_vp,
                        cur_depth_bounds,
                        cur_scissor,
                        cur_tex,
                        cur_slot0_bytes,
                        &cur_slot0,
                    );
                    let rtt_snap: Option<(usize, usize, Vec<u8>)> = match cur_tex {
                        BatchTexture::VirtualRtt(id) => self
                            .rtt_pixels(id)
                            .map(|(px, w, h)| (w as usize, h as usize, px.to_vec())),
                        _ => None,
                    };
                    let sample_src: Option<SampleSource<'_>> = match (cur_tex, &rtt_snap) {
                        (BatchTexture::TextureHash(h), _) => {
                            tex_cache.get(h).map(|t| SampleSource {
                                width: t.width as usize,
                                height: t.height as usize,
                                rgba: &t.rgba,
                            })
                        }
                        (BatchTexture::VirtualRtt(_), Some((w, h, buf))) => Some(SampleSource {
                            width: *w,
                            height: *h,
                            rgba: buf.as_slice(),
                        }),
                        _ => None,
                    };
                    let mut target = self.target_buffers_mut(cur_rt);
                    let end = (first_v + v_count).min(vertices.len());
                    for tri in vertices[first_v..end].chunks_exact(3) {
                        rasterize_triangle(
                            &mut target,
                            tri[0],
                            tri[1],
                            tri[2],
                            &batch,
                            &cur_slot0,
                            sample_src.as_ref(),
                        );
                    }
                }
                GpuCommandOpcode::CaptureVirtualRtt if p.len() >= 12 => {
                    let rtt_id = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let cap_w = u16::from_le_bytes([p[8], p[9]]);
                    let cap_h = u16::from_le_bytes([p[10], p[11]]);
                    self.crop_rtt_to_dims(rtt_id, cap_w, cap_h);
                }
                _ => {}
            }
        }
    }

    fn crop_rtt_to_dims(&mut self, rtt_id: u32, width: u16, height: u16) {
        if !(1..=MAX_VIRTUAL_RTTS as u32).contains(&rtt_id) {
            return;
        }
        let idx = (rtt_id - 1) as usize;
        let (old_w, old_h) = self.rtt_dims[idx];
        let new_w = width.clamp(1, PSP_SCREEN_WIDTH);
        let new_h = height.clamp(1, PSP_SCREEN_HEIGHT);
        if old_w == new_w && old_h == new_h {
            return;
        }
        if old_w == 0 || old_h == 0 {
            self.ensure_rtt(rtt_id, new_w, new_h);
            return;
        }
        let ow = old_w as usize;
        let nw = new_w as usize;
        let nh = new_h as usize;
        let copy_w = ow.min(nw);
        let copy_h = (old_h as usize).min(nh);
        let mut cropped_color = vec![0u8; nw * nh * 4];
        let mut cropped_depth = vec![1.0f32; nw * nh];
        let mut cropped_stencil = vec![0u8; nw * nh];
        for y in 0..copy_h {
            let src_c = y * ow * 4;
            let dst_c = y * nw * 4;
            cropped_color[dst_c..dst_c + copy_w * 4]
                .copy_from_slice(&self.rtt_color[idx][src_c..src_c + copy_w * 4]);
            let src_d = y * ow;
            let dst_d = y * nw;
            cropped_depth[dst_d..dst_d + copy_w]
                .copy_from_slice(&self.rtt_depth[idx][src_d..src_d + copy_w]);
            cropped_stencil[dst_d..dst_d + copy_w]
                .copy_from_slice(&self.rtt_stencil[idx][src_d..src_d + copy_w]);
        }
        self.rtt_color[idx] = cropped_color;
        self.rtt_depth[idx] = cropped_depth;
        self.rtt_stencil[idx] = cropped_stencil;
        self.rtt_dims[idx] = (new_w, new_h);
    }

    fn target_buffers_mut(&mut self, rt_id: u32) -> TargetBuffers<'_> {
        if rt_id >= 1 && (rt_id as usize) <= MAX_VIRTUAL_RTTS {
            let idx = (rt_id - 1) as usize;
            let (w, h) = self.rtt_dims[idx];
            if w > 0 && h > 0 {
                return TargetBuffers {
                    width: w as usize,
                    height: h as usize,
                    color: &mut self.rtt_color[idx],
                    depth: &mut self.rtt_depth[idx],
                    stencil: &mut self.rtt_stencil[idx],
                };
            }
        }
        TargetBuffers {
            width: FB_W,
            height: FB_H,
            color: &mut self.color,
            depth: &mut self.depth,
            stencil: &mut self.stencil,
        }
    }
}

fn draw_batch_from_slot0(
    rt_id: u32,
    viewport: [f32; 4],
    depth_bounds: (f32, f32),
    scissor: [u16; 4],
    texture: BatchTexture,
    uniform_slot0: [u8; SHADER_PSP_GU_UNIFORM_SLOT0_BYTES],
    slot0: &DecodedUniformSlot0,
) -> DrawBatch {
    let blend_packed = (slot0.blend_fix_a[3].max(0.0) + 0.5).floor() as u32;
    let stencil_packed = (slot0.blend_fix_b[3].max(0.0) + 0.5).floor() as u32;
    let clear_mode = (slot0.gu_flags & gu_flags::CLEAR_MODE) != 0;
    DrawBatch {
        render_target_id: rt_id,
        first_index: 0,
        index_count: 0,
        viewport,
        depth_bounds,
        scissor,
        texture,
        uniform_slot0,
        clear_mode,
        clear_color_enable: clear_mode,
        clear_alpha_enable: clear_mode,
        clear_depth_enable: clear_mode,
        depth_test_enable: (slot0.gu_flags & gu_flags::DEPTH_TEST) != 0,
        depth_test_func: CompareFunc::LessEqual,
        depth_write_mask: false,
        stencil_test_enable: (slot0.gu_flags & gu_flags::STENCIL_TEST) != 0,
        stencil_test_func: CompareFunc::from_u8(((stencil_packed >> 16) & 7) as u8),
        stencil_test_ref: (stencil_packed & 0xFF) as u8,
        stencil_test_mask: ((stencil_packed >> 8) & 0xFF) as u8,
        stencil_sfail: StencilOp::Keep,
        stencil_zfail: StencilOp::Keep,
        stencil_zpass: StencilOp::Replace,
        alpha_blend_enable: (slot0.gu_flags & gu_flags::ALPHA_BLEND) != 0,
        blend_op: BlendOp::from_u8(((blend_packed >> 8) & 7) as u8),
        blend_src_factor: (blend_packed & 0xF) as u8,
        blend_dst_factor: ((blend_packed >> 4) & 0xF) as u8,
        blend_fix_a: [
            slot0.blend_fix_a[0],
            slot0.blend_fix_a[1],
            slot0.blend_fix_a[2],
        ],
        blend_fix_b: [
            slot0.blend_fix_b[0],
            slot0.blend_fix_b[1],
            slot0.blend_fix_b[2],
        ],
        color_test_enable: (slot0.gu_flags & gu_flags::COLOR_TEST) != 0,
        color_test_func: ColorTestFunc::Always,
        color_test_ref: slot0.color_test_ref,
        color_test_mask: slot0.color_test_mask,
        logic_op_enable: false,
        logic_op: 3,
        pixel_mask_rgb: 0,
        pixel_mask_alpha: 0,
    }
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

#[inline]
fn wrap_coord_idx(idx: i32, dim: usize, clamp: bool) -> usize {
    let d = dim as i32;
    if clamp {
        idx.clamp(0, d - 1) as usize
    } else {
        idx.rem_euclid(d) as usize
    }
}

fn sample_texture(
    src: &SampleSource<'_>,
    u_in: f32,
    v_in: f32,
    clamp_u: bool,
    clamp_v: bool,
    nearest: bool,
) -> [f32; 4] {
    if src.width == 0 || src.height == 0 || src.rgba.is_empty() {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let u = if clamp_u {
        u_in.clamp(0.0, 1.0 - 1e-6)
    } else {
        u_in.rem_euclid(1.0)
    };
    let v = if clamp_v {
        v_in.clamp(0.0, 1.0 - 1e-6)
    } else {
        v_in.rem_euclid(1.0)
    };

    let read_px = |x: usize, y: usize| -> [f32; 4] {
        let off = (y * src.width + x) * 4;
        if off + 3 < src.rgba.len() {
            [
                src.rgba[off] as f32 / 255.0,
                src.rgba[off + 1] as f32 / 255.0,
                src.rgba[off + 2] as f32 / 255.0,
                src.rgba[off + 3] as f32 / 255.0,
            ]
        } else {
            [1.0, 1.0, 1.0, 1.0]
        }
    };

    if nearest {
        let tx = ((u * src.width as f32).floor() as usize).min(src.width - 1);
        let ty = ((v * src.height as f32).floor() as usize).min(src.height - 1);
        read_px(tx, ty)
    } else {
        let fx = u * src.width as f32 - 0.5;
        let fy = v * src.height as f32 - 0.5;
        let x0i = fx.floor() as i32;
        let y0i = fy.floor() as i32;
        let tx = fx - x0i as f32;
        let ty = fy - y0i as f32;
        let x0 = wrap_coord_idx(x0i, src.width, clamp_u);
        let x1 = wrap_coord_idx(x0i + 1, src.width, clamp_u);
        let y0 = wrap_coord_idx(y0i, src.height, clamp_v);
        let y1 = wrap_coord_idx(y0i + 1, src.height, clamp_v);
        let c00 = read_px(x0, y0);
        let c10 = read_px(x1, y0);
        let c01 = read_px(x0, y1);
        let c11 = read_px(x1, y1);
        let mut out = [0.0f32; 4];
        for c in 0..4 {
            let top = c00[c] * (1.0 - tx) + c10[c] * tx;
            let bot = c01[c] * (1.0 - tx) + c11[c] * tx;
            out[c] = top * (1.0 - ty) + bot * ty;
        }
        out
    }
}

#[inline]
fn eval_blend_factor(
    factor: u8,
    src_rgb: [f32; 3],
    src_a: f32,
    dst_rgb: [f32; 3],
    dst_a: f32,
    fix: [f32; 3],
    is_src: bool,
) -> [f32; 3] {
    match factor & 0xF {
        0 => {
            if is_src {
                dst_rgb
            } else {
                src_rgb
            }
        }
        1 => {
            let base = if is_src { dst_rgb } else { src_rgb };
            [1.0 - base[0], 1.0 - base[1], 1.0 - base[2]]
        }
        2 => [src_a, src_a, src_a],
        3 => [1.0 - src_a, 1.0 - src_a, 1.0 - src_a],
        4 => [dst_a, dst_a, dst_a],
        5 => [1.0 - dst_a, 1.0 - dst_a, 1.0 - dst_a],
        6 => {
            let a2 = (src_a * 2.0).min(1.0);
            [a2, a2, a2]
        }
        7 => {
            let a2 = (src_a * 2.0).min(1.0);
            [1.0 - a2, 1.0 - a2, 1.0 - a2]
        }
        8 => {
            let a2 = (dst_a * 2.0).min(1.0);
            [a2, a2, a2]
        }
        9 => {
            let a2 = (dst_a * 2.0).min(1.0);
            [1.0 - a2, 1.0 - a2, 1.0 - a2]
        }
        10 => fix,
        _ => [1.0, 1.0, 1.0],
    }
}

#[inline]
fn apply_logic_op(op: u8, s: u8, d: u8) -> u8 {
    match op & 0xF {
        0 => 0x00,
        1 => s & d,
        2 => s & !d,
        3 => s,
        4 => !s & d,
        5 => d,
        6 => s ^ d,
        7 => s | d,
        8 => !(s | d),
        9 => !(s ^ d),
        10 => !d,
        11 => s | !d,
        12 => !s,
        13 => !s | d,
        14 => !(s & d),
        _ => 0xFF,
    }
}

fn rasterize_triangle(
    target: &mut TargetBuffers<'_>,
    v0: PspGuVertex,
    v1: PspGuVertex,
    v2: PspGuVertex,
    batch: &DrawBatch,
    slot0: &DecodedUniformSlot0,
    sample_src: Option<&SampleSource<'_>>,
) {
    if v0.clip_pos[3] <= 1e-6 || v1.clip_pos[3] <= 1e-6 || v2.clip_pos[3] <= 1e-6 {
        return;
    }

    let vp = batch.viewport;
    let project = |v: PspGuVertex| -> [f32; 4] {
        let inv_w = 1.0 / v.clip_pos[3];
        let ndc_x = v.clip_pos[0] * inv_w;
        let ndc_y = v.clip_pos[1] * inv_w;
        let ndc_z = v.clip_pos[2] * inv_w;
        let sx = vp[0] + (ndc_x * 0.5 + 0.5) * vp[2];
        let sy = vp[1] + (0.5 - ndc_y * 0.5) * vp[3];
        let z01 = (ndc_z * 0.5 + 0.5).clamp(0.0, 1.0);
        let z = batch.depth_bounds.0 + z01 * (batch.depth_bounds.1 - batch.depth_bounds.0);
        [sx, sy, z.clamp(0.0, 1.0), inv_w]
    };

    let p0 = project(v0);
    let mut p1 = project(v1);
    let mut p2 = project(v2);
    let mut v1 = v1;
    let mut v2 = v2;

    let mut area = edge_fn(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]);
    if area.abs() < 1e-5 {
        return;
    }
    // Canonicalize to positive screen-space area so top-left fill rule breaks shared edges cleanly.
    if area < 0.0 {
        core::mem::swap(&mut p1, &mut p2);
        core::mem::swap(&mut v1, &mut v2);
        area = -area;
    }
    let inv_area = 1.0 / area;

    // Top-left fill rule for CW screen-space (+Y down) triangles:
    // edge a->b is top-left if it goes upward (b.y < a.y) or horizontal rightward (b.y == a.y && b.x > a.x).
    let is_top_left = |ax: f32, ay: f32, bx: f32, by: f32| -> bool {
        (by < ay) || ((by - ay).abs() <= 1e-6 && bx > ax)
    };
    let tl0 = is_top_left(p1[0], p1[1], p2[0], p2[1]);
    let tl1 = is_top_left(p2[0], p2[1], p0[0], p0[1]);
    let tl2 = is_top_left(p0[0], p0[1], p1[0], p1[1]);

    let sc_x0 = (batch.scissor[0] as usize).min(target.width);
    let sc_y0 = (batch.scissor[1] as usize).min(target.height);
    let sc_x1 = (batch.scissor[0] as usize + batch.scissor[2] as usize).min(target.width);
    let sc_y1 = (batch.scissor[1] as usize + batch.scissor[3] as usize).min(target.height);
    if sc_x0 >= sc_x1 || sc_y0 >= sc_y1 {
        return;
    }

    let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(sc_x0 as f32) as isize;
    let max_x = p0[0].max(p1[0]).max(p2[0]).ceil().min((sc_x1 - 1) as f32) as isize;
    let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(sc_y0 as f32) as isize;
    let max_y = p0[1].max(p1[1]).max(p2[1]).ceil().min((sc_y1 - 1) as f32) as isize;
    if min_x > max_x || min_y > max_y {
        return;
    }

    let flags = unpack_psp_gu_attr0(v0.attr[0]);
    let textured = (flags & attr_bits::TEXTURED) != 0 && (slot0.gu_flags & gu_flags::TEX) != 0;
    let tex_func =
        TexFunc::from_u8(((flags & attr_bits::TEX_FUNC_MASK) >> attr_bits::TEX_FUNC_SHIFT) as u8);
    let tex_alpha = (flags & attr_bits::TEX_ALPHA) != 0;
    let tex_double = (flags & attr_bits::TEX_COLOR_DOUBLE) != 0;
    let fog_en = (flags & attr_bits::FOG_ENABLE) != 0
        && (flags & attr_bits::THROUGH_MODE) == 0
        && (slot0.gu_flags & gu_flags::FOG) != 0
        && slot0.fog_params[2] > 0.5;
    let alpha_test_en =
        (flags & attr_bits::ALPHA_TEST_ENABLE) != 0 && (slot0.gu_flags & gu_flags::ALPHA_TEST) != 0;
    let alpha_func = CompareFunc::from_u8(
        ((flags & attr_bits::ALPHA_FUNC_MASK) >> attr_bits::ALPHA_FUNC_SHIFT) as u8,
    );
    let color_test_en =
        (flags & attr_bits::COLOR_TEST_ENABLE) != 0 && (slot0.gu_flags & gu_flags::COLOR_TEST) != 0;
    let color_func = ColorTestFunc::from_u8(
        ((flags & attr_bits::COLOR_FUNC_MASK) >> attr_bits::COLOR_FUNC_SHIFT) as u8,
    );
    let sep_spec = (flags & attr_bits::SEPARATE_SPECULAR) != 0;
    let clamp_u = (flags & attr_bits::CLAMP_U) != 0;
    let clamp_v = (flags & attr_bits::CLAMP_V) != 0;
    let nearest = (flags & attr_bits::NEAREST_FILTER) != 0;

    let clear_mode = batch.clear_mode || (slot0.gu_flags & gu_flags::CLEAR_MODE) != 0;

    for py in min_y..=max_y {
        let cy = py as f32 + 0.5;
        let row_off = (py as usize) * target.width;
        for px in min_x..=max_x {
            let cx = px as f32 + 0.5;
            let e0 = edge_fn(p1[0], p1[1], p2[0], p2[1], cx, cy);
            let e1 = edge_fn(p2[0], p2[1], p0[0], p0[1], cx, cy);
            let e2 = edge_fn(p0[0], p0[1], p1[0], p1[1], cx, cy);
            let in0 = if tl0 { e0 >= 0.0 } else { e0 > 0.0 };
            let in1 = if tl1 { e1 >= 0.0 } else { e1 > 0.0 };
            let in2 = if tl2 { e2 >= 0.0 } else { e2 > 0.0 };
            if !(in0 && in1 && in2) {
                continue;
            }
            let w0 = e0 * inv_area;
            let w1 = e1 * inv_area;
            let w2 = e2 * inv_area;

            let pidx = row_off + px as usize;
            let z = (w0 * p0[2] + w1 * p1[2] + w2 * p2[2]).clamp(0.0, 1.0);

            // Perspective-correct weights
            let pw0 = w0 * p0[3];
            let pw1 = w1 * p1[3];
            let pw2 = w2 * p2[3];
            let psum = pw0 + pw1 + pw2;
            let (bw0, bw1, bw2) = if psum > 1e-8 {
                let inv_p = 1.0 / psum;
                (pw0 * inv_p, pw1 * inv_p, pw2 * inv_p)
            } else {
                (w0, w1, w2)
            };

            let cr = (bw0 * v0.color[0] + bw1 * v1.color[0] + bw2 * v2.color[0]).clamp(0.0, 1.0);
            let cg = (bw0 * v0.color[1] + bw1 * v1.color[1] + bw2 * v2.color[1]).clamp(0.0, 1.0);
            let cb = (bw0 * v0.color[2] + bw1 * v1.color[2] + bw2 * v2.color[2]).clamp(0.0, 1.0);
            let ca = (bw0 * v0.color[3] + bw1 * v1.color[3] + bw2 * v2.color[3]).clamp(0.0, 1.0);

            if clear_mode {
                let off = pidx * 4;
                if batch.clear_color_enable {
                    target.color[off] = (cr * 255.0).round() as u8;
                    target.color[off + 1] = (cg * 255.0).round() as u8;
                    target.color[off + 2] = (cb * 255.0).round() as u8;
                }
                if batch.clear_alpha_enable {
                    let a8 = (ca * 255.0).round() as u8;
                    target.color[off + 3] = a8;
                    target.stencil[pidx] = a8;
                }
                if batch.clear_depth_enable {
                    target.depth[pidx] = z;
                }
                continue;
            }

            // Texture fetch & TFX
            let (mut r, mut g, mut b, mut a) = if textured {
                if let Some(src) = sample_src {
                    let u = bw0 * v0.uv[0] + bw1 * v1.uv[0] + bw2 * v2.uv[0];
                    let v = bw0 * v0.uv[1] + bw1 * v1.uv[1] + bw2 * v2.uv[1];
                    let tex = sample_texture(src, u, v, clamp_u, clamp_v, nearest);
                    let (mut tr, mut tg, mut tb, ta) = match tex_func {
                        TexFunc::Modulate => (
                            tex[0] * cr,
                            tex[1] * cg,
                            tex[2] * cb,
                            if tex_alpha { tex[3] * ca } else { ca },
                        ),
                        TexFunc::Decal => {
                            if tex_alpha {
                                (
                                    cr * (1.0 - tex[3]) + tex[0] * tex[3],
                                    cg * (1.0 - tex[3]) + tex[1] * tex[3],
                                    cb * (1.0 - tex[3]) + tex[2] * tex[3],
                                    ca,
                                )
                            } else {
                                (tex[0], tex[1], tex[2], ca)
                            }
                        }
                        TexFunc::Blend => (
                            cr * (1.0 - tex[0]) + slot0.tex_env_color[0] * tex[0],
                            cg * (1.0 - tex[1]) + slot0.tex_env_color[1] * tex[1],
                            cb * (1.0 - tex[2]) + slot0.tex_env_color[2] * tex[2],
                            if tex_alpha { tex[3] * ca } else { ca },
                        ),
                        TexFunc::Replace => {
                            (tex[0], tex[1], tex[2], if tex_alpha { tex[3] } else { ca })
                        }
                        TexFunc::Add => (
                            (cr + tex[0]).min(1.0),
                            (cg + tex[1]).min(1.0),
                            (cb + tex[2]).min(1.0),
                            if tex_alpha { tex[3] * ca } else { ca },
                        ),
                    };
                    if tex_double {
                        tr = (tr * 2.0).min(1.0);
                        tg = (tg * 2.0).min(1.0);
                        tb = (tb * 2.0).min(1.0);
                    }
                    (tr, tg, tb, ta)
                } else {
                    (cr, cg, cb, ca)
                }
            } else {
                (cr, cg, cb, ca)
            };

            // Separate specular add after texture function
            if sep_spec {
                let sr = bw0 * v0.specular[0] + bw1 * v1.specular[0] + bw2 * v2.specular[0];
                let sg = bw0 * v0.specular[1] + bw1 * v1.specular[1] + bw2 * v2.specular[1];
                let sb = bw0 * v0.specular[2] + bw1 * v1.specular[2] + bw2 * v2.specular[2];
                r = (r + sr).min(1.0);
                g = (g + sg).min(1.0);
                b = (b + sb).min(1.0);
            }

            // Eye-space linear fog
            if fog_en {
                let fog_z = bw0 * v0.specular[3] + bw1 * v1.specular[3] + bw2 * v2.specular[3];
                let clarity = ((slot0.fog_params[0] - fog_z) * slot0.fog_params[1]).clamp(0.0, 1.0);
                r = slot0.fog_color[0] * (1.0 - clarity) + r * clarity;
                g = slot0.fog_color[1] * (1.0 - clarity) + g * clarity;
                b = slot0.fog_color[2] * (1.0 - clarity) + b * clarity;
            }

            r = r.clamp(0.0, 1.0);
            g = g.clamp(0.0, 1.0);
            b = b.clamp(0.0, 1.0);
            a = a.clamp(0.0, 1.0);

            let r8 = (r * 255.0).round() as u8;
            let g8 = (g * 255.0).round() as u8;
            let b8 = (b * 255.0).round() as u8;
            let a8 = (a * 255.0).round() as u8;

            // Alpha Test
            if alpha_test_en {
                let lhs = a8 & slot0.alpha_mask;
                let rhs = slot0.alpha_ref & slot0.alpha_mask;
                if !alpha_func.eval_u8(lhs, rhs) {
                    continue;
                }
            }

            // Color Test (`0x00BBGGRR`)
            if color_test_en {
                let bgr24 = (r8 as u32) | ((g8 as u32) << 8) | ((b8 as u32) << 16);
                if !color_func.eval(bgr24, slot0.color_test_ref, slot0.color_test_mask) {
                    continue;
                }
            }

            // Stencil Test
            if batch.stencil_test_enable {
                let cur_s = target.stencil[pidx];
                let pass_s = batch.stencil_test_func.eval_u8(
                    batch.stencil_test_ref & batch.stencil_test_mask,
                    cur_s & batch.stencil_test_mask,
                );
                if !pass_s {
                    target.stencil[pidx] = batch.stencil_sfail.apply(cur_s, batch.stencil_test_ref);
                    continue;
                }
            }

            // Depth Test
            if batch.depth_test_enable {
                if !batch.depth_test_func.eval_f32(z, target.depth[pidx]) {
                    if batch.stencil_test_enable {
                        let cur_s = target.stencil[pidx];
                        target.stencil[pidx] =
                            batch.stencil_zfail.apply(cur_s, batch.stencil_test_ref);
                    }
                    continue;
                }
                if !batch.depth_write_mask {
                    target.depth[pidx] = z;
                }
            }

            if batch.stencil_test_enable {
                let cur_s = target.stencil[pidx];
                target.stencil[pidx] = batch.stencil_zpass.apply(cur_s, batch.stencil_test_ref);
            }

            // Alpha Blending
            let off = pidx * 4;
            let dst_r8 = target.color[off];
            let dst_g8 = target.color[off + 1];
            let dst_b8 = target.color[off + 2];
            let dst_a8 = target.color[off + 3];

            let (mut out_r8, mut out_g8, mut out_b8, out_a8) = if batch.alpha_blend_enable {
                let src_rgb = [r, g, b];
                let dst_rgb = [
                    dst_r8 as f32 / 255.0,
                    dst_g8 as f32 / 255.0,
                    dst_b8 as f32 / 255.0,
                ];
                let dst_a = dst_a8 as f32 / 255.0;
                let sf = eval_blend_factor(
                    batch.blend_src_factor,
                    src_rgb,
                    a,
                    dst_rgb,
                    dst_a,
                    batch.blend_fix_a,
                    true,
                );
                let df = eval_blend_factor(
                    batch.blend_dst_factor,
                    src_rgb,
                    a,
                    dst_rgb,
                    dst_a,
                    batch.blend_fix_b,
                    false,
                );
                let mut res = [0.0f32; 3];
                for c in 0..3 {
                    res[c] = match batch.blend_op {
                        BlendOp::Add => (src_rgb[c] * sf[c] + dst_rgb[c] * df[c]).clamp(0.0, 1.0),
                        BlendOp::Subtract => {
                            (src_rgb[c] * sf[c] - dst_rgb[c] * df[c]).clamp(0.0, 1.0)
                        }
                        BlendOp::ReverseSubtract => {
                            (dst_rgb[c] * df[c] - src_rgb[c] * sf[c]).clamp(0.0, 1.0)
                        }
                        BlendOp::Min => src_rgb[c].min(dst_rgb[c]),
                        BlendOp::Max => src_rgb[c].max(dst_rgb[c]),
                        BlendOp::Abs => (src_rgb[c] - dst_rgb[c]).abs().clamp(0.0, 1.0),
                    };
                }
                (
                    (res[0] * 255.0).round() as u8,
                    (res[1] * 255.0).round() as u8,
                    (res[2] * 255.0).round() as u8,
                    dst_a8,
                )
            } else {
                (r8, g8, b8, a8)
            };

            // Bitwise Logic Op
            if batch.logic_op_enable {
                out_r8 = apply_logic_op(batch.logic_op, out_r8, dst_r8);
                out_g8 = apply_logic_op(batch.logic_op, out_g8, dst_g8);
                out_b8 = apply_logic_op(batch.logic_op, out_b8, dst_b8);
            }

            // Pixel Write Mask (`PMSKC` / `PMSKA`: bits set to 1 preserve destination bits)
            let mr = (batch.pixel_mask_rgb & 0xFF) as u8;
            let mg = ((batch.pixel_mask_rgb >> 8) & 0xFF) as u8;
            let mb = ((batch.pixel_mask_rgb >> 16) & 0xFF) as u8;
            let ma = batch.pixel_mask_alpha;

            target.color[off] = (out_r8 & !mr) | (dst_r8 & mr);
            target.color[off + 1] = (out_g8 & !mg) | (dst_g8 & mg);
            target.color[off + 2] = (out_b8 & !mb) | (dst_b8 & mb);
            target.color[off + 3] = (out_a8 & !ma) | (dst_a8 & ma);
        }
    }
}
