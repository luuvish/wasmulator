// SPDX-License-Identifier: MIT
//! Clean-room NDS GX 3D Geometry Engine:
//! - Full GX FIFO & direct command execution (`MTX_*`, `VTX_*`, `COLOR`, `NORMAL`, `TEXCOORD`,
//!   `POLYGON_ATTR`, `TEXIMAGE_PARAM`, `PLTT_BASE`, `DIF_AMB`, `SPE_EMI`, `LIGHT_*`, `SHININESS`,
//!   `BEGIN_VTXS`, `END_VTXS`, `SWAP_BUFFERS`, `VIEWPORT`, `BOX_TEST`, `POS_TEST`, `VEC_TEST`)
//! - Fixed-point 1.19.12 matrix stacks, 4 directional lights + specular/shininess, texgen 0..3
//! - Deterministic triangulation & NDS texture decoder (formats 1..7 incl. 4×4 compressed) with
//!   64-bit `xxhash64` content-hash deduplication
//! - Exact locked `WGP1` v1 `SHADER_NDS_3D` command emission (48B vertices, 64B Slot 0 + 640B Slot 1
//!   uniforms, `CaptureVirtualRtt` / `BindVirtualRtt`)
//! - Fast deterministic software 3D rasterizer (`render_software_3d`) for headless CLI/TUI & PSNR parity.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{GpuCommandBuffer, ShaderPipelineId};
use wasmulator_runtime_common::xxhash64;

use crate::ppu2d::DispCapRequest;
use crate::profile::{clamp_3d_scale, NDS_SCREEN_HEIGHT, NDS_SCREEN_WIDTH};
use crate::vram::NdsVram;

/// Locked `SHADER_NDS_3D` vertex stride in bytes (`12 × f32 LE = 48 bytes`).
pub const SHADER_NDS_3D_VERTEX_STRIDE: u16 = 48;
/// Locked `SHADER_NDS_3D` Uniform Slot 0 byte length (`4 × vec4 = 64 bytes`).
pub const SHADER_NDS_3D_UNIFORM_SLOT0_BYTES: usize = 64;
/// Locked `SHADER_NDS_3D` Uniform Slot 1 byte length (`32 toon + 8 edge = 40 × vec4 = 640 bytes`).
pub const SHADER_NDS_3D_UNIFORM_SLOT1_BYTES: usize = 640;
/// `DrawIndexed` / `DrawArrays` topology code for Triangle List (locked across core-api & web).
pub const TOPOLOGY_TRIANGLE_LIST: u32 = 3;
/// `UploadIndices` index format for 16-bit unsigned indices (`u16`).
pub const INDEX_FORMAT_U16: u16 = 0;
/// `UploadIndices` index format for 32-bit unsigned indices (`u32`).
pub const INDEX_FORMAT_U32: u16 = 1;
/// `UploadTexture` pixel format for decoded RGBA8888 texels.
pub const TEX_FORMAT_RGBA8888: u16 = 0;

/// NDS hardware vertex RAM capacity (6,144 vertices).
pub const MAX_NDS_VERTICES: usize = 6_144;
/// NDS hardware polygon RAM capacity (2,048 polygons).
pub const MAX_NDS_POLYGONS: usize = 2_048;

const SCREEN_W: usize = NDS_SCREEN_WIDTH as usize;
const SCREEN_H: usize = NDS_SCREEN_HEIGHT as usize;

/// `SHADER_NDS_3D` texture sampling flag bits inside `UploadTexture.flags`.
pub mod tex_flags {
    pub const REPEAT_S: u16 = 1 << 0;
    pub const REPEAT_T: u16 = 1 << 1;
    pub const FLIP_S: u16 = 1 << 2;
    pub const FLIP_T: u16 = 1 << 3;
}

/// Static-dispatch `WGP1` v1 binary command stream sink backed directly by
/// [`wasmulator_core_api::GpuCommandBuffer`].
pub trait Wgp1Sink {
    fn clear(&mut self);
    fn push_begin_pass(
        &mut self,
        render_target_id: u32,
        clear_flags: u32,
        clear_rgba: u32,
        clear_depth: f32,
    );
    fn push_end_pass(&mut self);
    fn push_bind_pipeline(&mut self, pipeline: ShaderPipelineId, flags: u16);
    fn push_set_viewport(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    );
    fn push_set_scissor(&mut self, x: u16, y: u16, width: u16, height: u16);
    fn push_upload_texture(
        &mut self,
        content_hash: u64,
        width: u16,
        height: u16,
        format: u16,
        flags: u16,
        rgba_or_texels: &[u8],
    );
    fn push_bind_texture(&mut self, slot: u32, content_hash: u64);
    fn push_set_uniforms(&mut self, slot: u32, data: &[u8]);
    fn push_upload_vertices(&mut self, stride_bytes: u16, vertex_count: u32, data: &[u8]);
    fn push_upload_indices(&mut self, index_format: u16, index_count: u32, data: &[u8]);
    fn push_draw_arrays(&mut self, topology: u32, first_vertex: u32, vertex_count: u32);
    fn push_draw_indexed(
        &mut self,
        topology: u32,
        index_count: u32,
        first_index: u32,
        base_vertex: i32,
    );
    fn push_bind_virtual_rtt(&mut self, slot: u32, rtt_id: u32);
    fn push_capture_virtual_rtt(
        &mut self,
        rtt_id: u32,
        source_display_id: u16,
        flags: u16,
        width: u16,
        height: u16,
    );
}

/// Canonical `WGP1` v1 command buffer type alias pointing directly to [`GpuCommandBuffer`].
pub type Wgp1Encoder = GpuCommandBuffer;

impl Wgp1Sink for GpuCommandBuffer {
    #[inline]
    fn clear(&mut self) {
        GpuCommandBuffer::clear(self);
    }

    #[inline]
    fn push_begin_pass(
        &mut self,
        render_target_id: u32,
        clear_flags: u32,
        clear_rgba: u32,
        clear_depth: f32,
    ) {
        GpuCommandBuffer::push_begin_pass(
            self,
            render_target_id,
            clear_flags,
            clear_rgba,
            clear_depth,
        );
    }

    #[inline]
    fn push_end_pass(&mut self) {
        GpuCommandBuffer::push_end_pass(self);
    }

    #[inline]
    fn push_bind_pipeline(&mut self, pipeline: ShaderPipelineId, flags: u16) {
        GpuCommandBuffer::push_bind_pipeline(self, pipeline, flags);
    }

    #[inline]
    fn push_set_viewport(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    ) {
        GpuCommandBuffer::push_set_viewport(self, x, y, width, height, min_depth, max_depth);
    }

    #[inline]
    fn push_set_scissor(&mut self, x: u16, y: u16, width: u16, height: u16) {
        GpuCommandBuffer::push_set_scissor(self, x, y, width, height);
    }

    #[inline]
    fn push_upload_texture(
        &mut self,
        content_hash: u64,
        width: u16,
        height: u16,
        format: u16,
        flags: u16,
        rgba_or_texels: &[u8],
    ) {
        GpuCommandBuffer::push_upload_texture(
            self,
            content_hash,
            width,
            height,
            format,
            flags,
            rgba_or_texels,
        );
    }

    #[inline]
    fn push_bind_texture(&mut self, slot: u32, content_hash: u64) {
        GpuCommandBuffer::push_bind_texture(self, slot, content_hash);
    }

    #[inline]
    fn push_set_uniforms(&mut self, slot: u32, data: &[u8]) {
        GpuCommandBuffer::push_set_uniforms(self, slot, data);
    }

    #[inline]
    fn push_upload_vertices(&mut self, stride_bytes: u16, vertex_count: u32, data: &[u8]) {
        GpuCommandBuffer::push_upload_vertices(self, stride_bytes, vertex_count, data);
    }

    #[inline]
    fn push_upload_indices(&mut self, index_format: u16, index_count: u32, data: &[u8]) {
        GpuCommandBuffer::push_upload_indices(self, index_format, index_count, data);
    }

    #[inline]
    fn push_draw_arrays(&mut self, topology: u32, first_vertex: u32, vertex_count: u32) {
        GpuCommandBuffer::push_draw_arrays(self, topology, first_vertex, vertex_count);
    }

    #[inline]
    fn push_draw_indexed(
        &mut self,
        topology: u32,
        index_count: u32,
        first_index: u32,
        base_vertex: i32,
    ) {
        GpuCommandBuffer::push_draw_indexed(self, topology, index_count, first_index, base_vertex);
    }

    #[inline]
    fn push_bind_virtual_rtt(&mut self, slot: u32, rtt_id: u32) {
        GpuCommandBuffer::push_bind_virtual_rtt(self, slot, rtt_id);
    }

    #[inline]
    fn push_capture_virtual_rtt(
        &mut self,
        rtt_id: u32,
        source_display_id: u16,
        flags: u16,
        width: u16,
        height: u16,
    ) {
        GpuCommandBuffer::push_capture_virtual_rtt(
            self,
            rtt_id,
            source_display_id,
            flags,
            width,
            height,
        );
    }
}

/// 4×4 fixed-point `1.19.12` matrix (`4096 == 1.0`, row-major).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mat4Fixed(pub [i32; 16]);

impl Default for Mat4Fixed {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4Fixed {
    pub const IDENTITY: Self = Self([
        0x1000, 0, 0, 0, 0, 0x1000, 0, 0, 0, 0, 0x1000, 0, 0, 0, 0, 0x1000,
    ]);

    /// Computes `lhs × rhs` (row-vector convention: `v' = v × lhs × rhs`, matching NDS GX hardware).
    pub fn mul(lhs: &Self, rhs: &Self) -> Self {
        let mut out = [0i32; 16];
        for r in 0..4 {
            for c in 0..4 {
                let mut sum = 0i64;
                for k in 0..4 {
                    sum += (lhs.0[r * 4 + k] as i64) * (rhs.0[k * 4 + c] as i64);
                }
                out[r * 4 + c] = (sum >> 12) as i32;
            }
        }
        Self(out)
    }

    /// Transforms a `1.3.12` vertex `(x, y, z, 1.0)` into `1.19.12` homogeneous clip coords.
    #[inline]
    pub fn transform_vtx(&self, x: i32, y: i32, z: i32) -> [i32; 4] {
        let mut out = [0i32; 4];
        for (c, dst) in out.iter_mut().enumerate() {
            let sum = (x as i64) * (self.0[c] as i64)
                + (y as i64) * (self.0[4 + c] as i64)
                + (z as i64) * (self.0[8 + c] as i64)
                + (0x1000i64) * (self.0[12 + c] as i64);
            *dst = (sum >> 12) as i32;
        }
        out
    }

    /// Transforms a `1.0.9` signed normal/direction vector `(nx, ny, nz)` by upper 3×3 matrix.
    #[inline]
    pub fn transform_vec(&self, nx: i32, ny: i32, nz: i32) -> [i32; 3] {
        let mut out = [0i32; 3];
        for (c, dst) in out.iter_mut().enumerate() {
            let sum = (nx as i64) * (self.0[c] as i64)
                + (ny as i64) * (self.0[4 + c] as i64)
                + (nz as i64) * (self.0[8 + c] as i64);
            *dst = (sum >> 12) as i32;
        }
        out
    }
}

/// Transformed GX vertex stored in the staging/active display list.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GxVertex {
    /// Clip-space homogeneous coordinates in `1.19.12` fixed point.
    pub clip: [i32; 4],
    /// Lit vertex color (`r, g, b` in `0..=31`).
    pub color: [u8; 3],
    /// Texture coordinates (`12.4` fixed point, `16 == 1 texel`).
    pub uv: [i16; 2],
}

/// Rasterizable triangulated GX polygon stored in the staging/active display list.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GxTriangle {
    /// Indices into the vertex list (`[v0, v1, v2]`).
    pub v: [u16; 3],
    /// Latched `POLYGON_ATTR` word.
    pub poly_attr: u32,
    /// Active `TEXIMAGE_PARAM` word.
    pub tex_param: u32,
    /// Active `PLTT_BASE` word.
    pub pltt_base: u16,
    /// Viewport `[x1, y1, x2, y2]` active when emitted.
    pub viewport: [u8; 4],
}

/// Packs `SHADER_NDS_3D` `attr[0]` bitfield into an exact integer-valued `f32` (`<= 2^17`),
/// matching `apps/web/src/renderer/shaders/nds_3d.{wgsl,glsl}` bit-for-bit:
/// - `bit 0`: textured (`0/1`)
/// - `bits 1..=2`: `poly_mode` (`0=Modulate, 1=Decal, 2=Toon/Highlight, 3=Shadow`)
/// - `bit 3`: `fog_enable`
/// - `bit 4`: `alpha_test`
/// - `bit 5`: `translucent`
/// - `bits 6..=11`: `poly_id` (`0..=63`)
#[inline]
pub const fn pack_nds3d_attr0(
    textured: bool,
    poly_mode: u8,
    fog_enable: bool,
    alpha_test: bool,
    translucent: bool,
    poly_id: u8,
) -> f32 {
    let bits: u32 = (textured as u32)
        | (((poly_mode as u32) & 3) << 1)
        | ((fog_enable as u32) << 3)
        | ((alpha_test as u32) << 4)
        | ((translucent as u32) << 5)
        | (((poly_id as u32) & 0x3F) << 6);
    bits as f32
}

/// Decoded NDS texture image metadata + RGBA8888 texels.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedTextureMeta {
    pub width: u16,
    pub height: u16,
    pub flags: u16,
    pub content_hash: u64,
}

/// Decodes an NDS VRAM texture (formats `1..=7`, including `4×4` compressed Format 5) into
/// `out_rgba` (RGBA8888, zero reallocations once sized) and returns its 64-bit `xxhash64` digest.
pub fn decode_nds_texture(
    vram: &NdsVram,
    tex_param: u32,
    pltt_base: u16,
    out_rgba: &mut Vec<u8>,
) -> Option<DecodedTextureMeta> {
    let format = ((tex_param >> 26) & 7) as u8;
    if format == 0 {
        return None;
    }

    let s_shift = ((tex_param >> 20) & 7).min(7);
    let t_shift = ((tex_param >> 23) & 7).min(7);
    let width = 8usize << s_shift;
    let height = 8usize << t_shift;
    let pixel_count = width * height;
    out_rgba.resize(pixel_count * 4, 0);

    let vram_addr = ((tex_param & 0xFFFF) as usize) << 3;
    let color0_trans = (tex_param & (1 << 29)) != 0;
    let pal_base_bytes = if format == 2 {
        (pltt_base as usize & 0x1FFF) << 3
    } else {
        (pltt_base as usize & 0x1FFF) << 4
    };

    match format {
        // Format 1: A3I5 (8-bit texel: bits 0..4 index, bits 5..7 alpha 0..7)
        1 => {
            for i in 0..pixel_count {
                let raw = vram.read_tex_u8(vram_addr + i);
                let idx = (raw & 0x1F) as usize;
                let a3 = (raw >> 5) & 7;
                let a8 = ((a3 as u16 * 255) / 7) as u8;
                let c = vram.read_tex_pal_u16(pal_base_bytes + idx * 2);
                write_rgb555_alpha(&mut out_rgba[i * 4..i * 4 + 4], c, a8);
            }
        }
        // Format 2: 2bpp (4-color palette)
        2 => {
            for i in 0..pixel_count {
                let byte = vram.read_tex_u8(vram_addr + (i >> 2));
                let idx = ((byte >> ((i & 3) * 2)) & 3) as usize;
                if color0_trans && idx == 0 {
                    out_rgba[i * 4..i * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    let c = vram.read_tex_pal_u16(pal_base_bytes + idx * 2);
                    write_rgb555_alpha(&mut out_rgba[i * 4..i * 4 + 4], c, 0xFF);
                }
            }
        }
        // Format 3: 4bpp (16-color palette)
        3 => {
            for i in 0..pixel_count {
                let byte = vram.read_tex_u8(vram_addr + (i >> 1));
                let idx = if (i & 1) == 0 {
                    (byte & 0x0F) as usize
                } else {
                    (byte >> 4) as usize
                };
                if color0_trans && idx == 0 {
                    out_rgba[i * 4..i * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    let c = vram.read_tex_pal_u16(pal_base_bytes + idx * 2);
                    write_rgb555_alpha(&mut out_rgba[i * 4..i * 4 + 4], c, 0xFF);
                }
            }
        }
        // Format 4: 8bpp (256-color palette)
        4 => {
            for i in 0..pixel_count {
                let idx = vram.read_tex_u8(vram_addr + i) as usize;
                if color0_trans && idx == 0 {
                    out_rgba[i * 4..i * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    let c = vram.read_tex_pal_u16(pal_base_bytes + idx * 2);
                    write_rgb555_alpha(&mut out_rgba[i * 4..i * 4 + 4], c, 0xFF);
                }
            }
        }
        // Format 5: 4×4 Texel Compressed (slot 0/2 texel data + slot 1 palette index table)
        5 => {
            let blocks_x = width >> 2;
            let blocks_y = height >> 2;
            for by in 0..blocks_y {
                for bx in 0..blocks_x {
                    let block_idx = by * blocks_x + bx;
                    let tex_off = vram_addr + block_idx * 4;
                    let texel_word = vram.read_tex_u32(tex_off);
                    // NDS hardware Slot 1 auxiliary palette-index lookup address:
                    let slot1_off = 0x20000
                        + ((tex_off & 0x1FFFF) >> 1)
                        + if (tex_off & 0x40000) != 0 { 0x10000 } else { 0 };
                    let aux = vram.read_tex_u16(slot1_off);
                    let mode = (aux >> 14) & 3;
                    let p_off = pal_base_bytes + ((aux & 0x3FFF) as usize) * 4;

                    let c0 = vram.read_tex_pal_u16(p_off);
                    let c1 = vram.read_tex_pal_u16(p_off + 2);
                    let c2 = vram.read_tex_pal_u16(p_off + 4);
                    let c3 = vram.read_tex_pal_u16(p_off + 6);

                    let palette: [[u8; 4]; 4] = match mode {
                        0 => [
                            rgb555_to_rgba8888(c0, 0xFF),
                            rgb555_to_rgba8888(c1, 0xFF),
                            rgb555_to_rgba8888(c2, 0xFF),
                            [0, 0, 0, 0],
                        ],
                        1 => [
                            rgb555_to_rgba8888(c0, 0xFF),
                            rgb555_to_rgba8888(c1, 0xFF),
                            lerp_rgb555_rgba8888(c0, c1, 1, 1),
                            [0, 0, 0, 0],
                        ],
                        2 => [
                            rgb555_to_rgba8888(c0, 0xFF),
                            rgb555_to_rgba8888(c1, 0xFF),
                            rgb555_to_rgba8888(c2, 0xFF),
                            rgb555_to_rgba8888(c3, 0xFF),
                        ],
                        _ => [
                            rgb555_to_rgba8888(c0, 0xFF),
                            rgb555_to_rgba8888(c1, 0xFF),
                            lerp_rgb555_rgba8888(c0, c1, 5, 3),
                            lerp_rgb555_rgba8888(c0, c1, 3, 5),
                        ],
                    };

                    for py in 0..4 {
                        let row_bits = (texel_word >> (py * 8)) & 0xFF;
                        let dst_y = by * 4 + py;
                        for px in 0..4 {
                            let code = ((row_bits >> (px * 2)) & 3) as usize;
                            let dst_idx = (dst_y * width + bx * 4 + px) * 4;
                            out_rgba[dst_idx..dst_idx + 4].copy_from_slice(&palette[code]);
                        }
                    }
                }
            }
        }
        // Format 6: A5I3 (8-bit texel: bits 0..2 index, bits 3..7 alpha 0..31)
        6 => {
            for i in 0..pixel_count {
                let raw = vram.read_tex_u8(vram_addr + i);
                let idx = (raw & 0x07) as usize;
                let a5 = (raw >> 3) & 0x1F;
                let a8 = (a5 << 3) | (a5 >> 2);
                let c = vram.read_tex_pal_u16(pal_base_bytes + idx * 2);
                write_rgb555_alpha(&mut out_rgba[i * 4..i * 4 + 4], c, a8);
            }
        }
        // Format 7: Direct Color 16bpp (RGB555 + bit 15 alpha)
        _ => {
            for i in 0..pixel_count {
                let c = vram.read_tex_u16(vram_addr + i * 2);
                if (c & 0x8000) == 0 {
                    out_rgba[i * 4..i * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    write_rgb555_alpha(&mut out_rgba[i * 4..i * 4 + 4], c, 0xFF);
                }
            }
        }
    }

    let flags = ((tex_param >> 16) & 0x0F) as u16;
    let seed = ((width as u64) << 32) | ((height as u64) << 16) | (flags as u64);
    let content_hash = xxhash64(&out_rgba[..pixel_count * 4], seed);
    Some(DecodedTextureMeta {
        width: width as u16,
        height: height as u16,
        flags,
        content_hash,
    })
}

#[inline]
fn rgb555_to_rgba8888(c: u16, a: u8) -> [u8; 4] {
    let r5 = (c & 0x1F) as u8;
    let g5 = ((c >> 5) & 0x1F) as u8;
    let b5 = ((c >> 10) & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g5 << 3) | (g5 >> 2),
        (b5 << 3) | (b5 >> 2),
        a,
    ]
}

#[inline]
fn write_rgb555_alpha(dst: &mut [u8], c: u16, a: u8) {
    dst.copy_from_slice(&rgb555_to_rgba8888(c, a));
}

#[inline]
fn lerp_rgb555_rgba8888(c0: u16, c1: u16, w0: u32, w1: u32) -> [u8; 4] {
    let denom = w0 + w1;
    let r5 = (((c0 & 0x1F) as u32 * w0 + (c1 & 0x1F) as u32 * w1) / denom) as u8;
    let g5 = ((((c0 >> 5) & 0x1F) as u32 * w0 + ((c1 >> 5) & 0x1F) as u32 * w1) / denom) as u8;
    let b5 = ((((c0 >> 10) & 0x1F) as u32 * w0 + ((c1 >> 10) & 0x1F) as u32 * w1) / denom) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g5 << 3) | (g5 >> 2),
        (b5 << 3) | (b5 >> 2),
        0xFF,
    ]
}

/// Complete Clean-Room NDS GX 3D Geometry Engine & Software 3D Fallback Rasterizer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NdsGx3d {
    // Control & rendering state registers
    pub disp3dcnt: u16,
    pub alpha_test_ref: u8,
    pub clear_color: u32,
    pub clear_depth: u16,
    pub clrimage_offset: u16,
    pub fog_color: u32,
    pub fog_offset: u16,
    pub fog_table: [u8; 32],
    pub toon_table: [u16; 32],
    pub edge_colors: [u16; 8],
    pub gxstat_irq_mode: u8,

    // GX FIFO packed command parser state
    packed_cmds: u32,
    pending_cmd: u8,
    pending_params: [u32; 32],
    pending_param_count: u8,
    pending_param_target: u8,

    // Matrix engine (1.19.12 fixed point)
    pub mtx_mode: u8,
    pub proj_mtx: Mat4Fixed,
    pub pos_mtx: Mat4Fixed,
    pub vec_mtx: Mat4Fixed,
    pub tex_mtx: Mat4Fixed,
    pub clip_mtx: Mat4Fixed,
    clip_dirty: bool,
    proj_stack: Mat4Fixed,
    proj_stack_ptr: u8,
    pos_stack: Vec<Mat4Fixed>,
    vec_stack: Vec<Mat4Fixed>,
    pos_stack_ptr: u8,
    tex_stack: Mat4Fixed,
    tex_stack_ptr: u8,
    pub mtx_stack_error: bool,

    // Vertex / material / lighting state
    pub cur_vtx: [i16; 3],
    pub cur_color: [u8; 3],
    pub cur_uv: [i16; 2],
    pub raw_uv: [i16; 2],
    pub diffuse_color: [u8; 3],
    pub ambient_color: [u8; 3],
    pub specular_color: [u8; 3],
    pub emission_color: [u8; 3],
    pub use_shininess_table: bool,
    pub shininess_table: Vec<u8>, // 128 bytes
    pub light_dir: [[i32; 3]; 4],
    pub light_half: [[i32; 3]; 4],
    pub light_color: [[u8; 3]; 4],

    // Polygon / primitive assembly state
    pub next_poly_attr: u32,
    pub cur_poly_attr: u32,
    pub teximage_param: u32,
    pub pltt_base: u16,
    pub viewport: [u8; 4], // [x1, y1, x2, y2]
    pub in_prim: bool,
    pub prim_type: u8,
    prim_vtx_indices: [u16; 4],
    prim_vtx_count: u8,
    prim_strip_parity: bool,

    // Test results (`GXSTAT` bit 1, `POS_RESULT`, `VEC_RESULT`)
    pub box_test_inside: bool,
    pub pos_result: [i32; 4],
    pub vec_result: [i16; 3],

    // Swap buffers state
    pub swap_pending: bool,
    pub next_w_buffer: bool,
    pub active_w_buffer: bool,
    pub next_manual_sort: bool,

    // Double-buffered vertex/triangle lists (staging -> active on SWAP_BUFFERS)
    staging_verts: Vec<GxVertex>,
    staging_tris: Vec<GxTriangle>,
    active_verts: Vec<GxVertex>,
    active_tris: Vec<GxTriangle>,

    /// Tracks which Virtual RTT banks (`0..=3` = Banks A..D) currently hold a GPU-side capture.
    pub virtual_rtt_valid: [bool; 4],

    // Host-only scratch buffers (never serialized into SaveState; pre-allocated for zero hot allocs)
    #[serde(skip)]
    scratch_vtx_bytes: Vec<u8>,
    #[serde(skip)]
    scratch_idx_bytes: Vec<u8>,
    #[serde(skip)]
    scratch_tex_rgba: Vec<u8>,
    #[serde(skip)]
    uploaded_tex_hashes: Vec<u64>,
    #[serde(skip)]
    last_vram_tex_epoch: u64,
    #[serde(skip)]
    last_vram_pal_epoch: u64,
    #[serde(skip)]
    sw_color_666a5: Vec<[u8; 4]>,
    #[serde(skip)]
    sw_depth: Vec<f32>,
}

impl Default for NdsGx3d {
    fn default() -> Self {
        Self::new()
    }
}

impl NdsGx3d {
    pub fn new() -> Self {
        Self {
            disp3dcnt: 0,
            alpha_test_ref: 0,
            clear_color: 0,
            clear_depth: 0x7FFF,
            clrimage_offset: 0,
            fog_color: 0,
            fog_offset: 0,
            fog_table: [0; 32],
            toon_table: [0; 32],
            edge_colors: [0; 8],
            gxstat_irq_mode: 0,
            packed_cmds: 0,
            pending_cmd: 0,
            pending_params: [0; 32],
            pending_param_count: 0,
            pending_param_target: 0,
            mtx_mode: 0,
            proj_mtx: Mat4Fixed::IDENTITY,
            pos_mtx: Mat4Fixed::IDENTITY,
            vec_mtx: Mat4Fixed::IDENTITY,
            tex_mtx: Mat4Fixed::IDENTITY,
            clip_mtx: Mat4Fixed::IDENTITY,
            clip_dirty: false,
            proj_stack: Mat4Fixed::IDENTITY,
            proj_stack_ptr: 0,
            pos_stack: vec![Mat4Fixed::IDENTITY; 32],
            vec_stack: vec![Mat4Fixed::IDENTITY; 32],
            pos_stack_ptr: 0,
            tex_stack: Mat4Fixed::IDENTITY,
            tex_stack_ptr: 0,
            mtx_stack_error: false,
            cur_vtx: [0; 3],
            cur_color: [31, 31, 31],
            cur_uv: [0; 2],
            raw_uv: [0; 2],
            diffuse_color: [0; 3],
            ambient_color: [0; 3],
            specular_color: [0; 3],
            emission_color: [0; 3],
            use_shininess_table: false,
            shininess_table: vec![0u8; 128],
            light_dir: [[0; 3]; 4],
            light_half: [[0; 3]; 4],
            light_color: [[0; 3]; 4],
            next_poly_attr: 0,
            cur_poly_attr: 0,
            teximage_param: 0,
            pltt_base: 0,
            viewport: [0, 0, 255, 191],
            in_prim: false,
            prim_type: 0,
            prim_vtx_indices: [0; 4],
            prim_vtx_count: 0,
            prim_strip_parity: false,
            box_test_inside: false,
            pos_result: [0; 4],
            vec_result: [0; 3],
            swap_pending: false,
            next_w_buffer: false,
            active_w_buffer: false,
            next_manual_sort: false,
            staging_verts: Vec::with_capacity(MAX_NDS_VERTICES),
            staging_tris: Vec::with_capacity(MAX_NDS_POLYGONS * 2),
            active_verts: Vec::with_capacity(MAX_NDS_VERTICES),
            active_tris: Vec::with_capacity(MAX_NDS_POLYGONS * 2),
            virtual_rtt_valid: [false; 4],
            scratch_vtx_bytes: Vec::with_capacity(
                MAX_NDS_VERTICES * SHADER_NDS_3D_VERTEX_STRIDE as usize,
            ),
            scratch_idx_bytes: Vec::with_capacity(MAX_NDS_POLYGONS * 6 * 2),
            scratch_tex_rgba: Vec::with_capacity(256 * 256 * 4),
            uploaded_tex_hashes: Vec::with_capacity(256),
            last_vram_tex_epoch: 0,
            last_vram_pal_epoch: 0,
            sw_color_666a5: vec![[0u8; 4]; SCREEN_W * SCREEN_H],
            sw_depth: vec![1.0f32; SCREEN_W * SCREEN_H],
        }
    }

    /// Re-initializes non-serialized scratch & host texture tracking caches after SaveState load.
    pub fn ensure_scratch_buffers(&mut self) {
        if self.pos_stack.len() < 32 {
            self.pos_stack.resize(32, Mat4Fixed::IDENTITY);
        }
        if self.vec_stack.len() < 32 {
            self.vec_stack.resize(32, Mat4Fixed::IDENTITY);
        }
        if self.shininess_table.len() < 128 {
            self.shininess_table.resize(128, 0);
        }
        if self.sw_color_666a5.len() != SCREEN_W * SCREEN_H {
            self.sw_color_666a5.resize(SCREEN_W * SCREEN_H, [0u8; 4]);
        }
        if self.sw_depth.len() != SCREEN_W * SCREEN_H {
            self.sw_depth.resize(SCREEN_W * SCREEN_H, 1.0);
        }
        if self.scratch_vtx_bytes.capacity()
            < MAX_NDS_VERTICES * SHADER_NDS_3D_VERTEX_STRIDE as usize
        {
            self.scratch_vtx_bytes
                .reserve(MAX_NDS_VERTICES * SHADER_NDS_3D_VERTEX_STRIDE as usize);
        }
        if self.scratch_idx_bytes.capacity() < MAX_NDS_POLYGONS * 6 * 2 {
            self.scratch_idx_bytes.reserve(MAX_NDS_POLYGONS * 6 * 2);
        }
        if self.uploaded_tex_hashes.capacity() < 256 {
            self.uploaded_tex_hashes.reserve(256);
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Clears the host-side uploaded texture hash set (forces re-upload on next frame).
    pub fn reset_host_texture_cache(&mut self) {
        self.uploaded_tex_hashes.clear();
    }

    /// Returns `GXSTAT` (`$0400_0600`): FIFO empty & ready, busy status, stack levels, box test result, IRQ mode.
    pub fn read_gxstat(&self) -> u32 {
        let mut s = 0u32;
        if self.box_test_inside {
            s |= 1 << 1;
        }
        s |= ((self.pos_stack_ptr & 0x1F) as u32) << 8;
        s |= ((self.proj_stack_ptr & 1) as u32) << 13;
        if self.mtx_stack_error {
            s |= 1 << 15;
        }
        // FIFO empty (bit 26) & less than half full (bit 25)
        s |= (1 << 25) | (1 << 26);
        if self.swap_pending {
            // Geometry Engine busy (bit 27) while awaiting VBlank SWAP_BUFFERS commit
            s |= 1 << 27;
        }
        s |= ((self.gxstat_irq_mode & 3) as u32) << 30;
        s
    }

    /// Writes `GXSTAT` low halfword (`$0400_0600`, bit 15 clears matrix stack error & pointers).
    #[inline]
    pub fn write_gxstat_lo(&mut self, val: u16) {
        if (val & (1 << 15)) != 0 {
            self.mtx_stack_error = false;
            self.proj_stack_ptr = 0;
            self.pos_stack_ptr = 0;
            self.tex_stack_ptr = 0;
        }
    }

    /// Writes `GXSTAT` high halfword (`$0400_0602`, bits 14..15 set FIFO IRQ mode).
    #[inline]
    pub fn write_gxstat_hi(&mut self, val: u16) {
        self.gxstat_irq_mode = ((val >> 14) & 3) as u8;
    }

    /// Writes `GXSTAT` (`$0400_0600`, bit 15 clears matrix stack error flag, bits 30..31 set IRQ mode).
    #[inline]
    pub fn write_gxstat(&mut self, val: u32) {
        self.write_gxstat_lo(val as u16);
        self.write_gxstat_hi((val >> 16) as u16);
    }

    /// Returns `true` when `GXSTAT` FIFO IRQ condition is currently met (`1 = < half`, `2 = empty`).
    #[inline]
    pub const fn gx_fifo_irq_active(&self) -> bool {
        matches!(self.gxstat_irq_mode, 1 | 2)
    }

    /// Reads 32-bit ARM9 GX MMIO register (`offset = addr & 0xFFF`, `0x320..=0x6A3`).
    pub fn read_mmio32(&mut self, offset: u32) -> u32 {
        match offset & 0xFFC {
            0x600 => self.read_gxstat(),
            0x604 => {
                ((self.staging_tris.len() as u32) & 0xFFFF)
                    | (((self.staging_verts.len() as u32) & 0xFFFF) << 16)
            }
            0x620 => self.pos_result[0] as u32,
            0x624 => self.pos_result[1] as u32,
            0x628 => self.pos_result[2] as u32,
            0x62C => self.pos_result[3] as u32,
            0x630 => {
                (self.vec_result[0] as u16 as u32) | ((self.vec_result[1] as u16 as u32) << 16)
            }
            0x634 => self.vec_result[2] as u16 as u32,
            0x640..=0x67C => {
                let idx = ((offset - 0x640) >> 2) as usize;
                self.clip_matrix().0[idx] as u32
            }
            0x680..=0x6A0 => {
                let idx = ((offset - 0x680) >> 2) as usize;
                let row = idx / 3;
                let col = idx % 3;
                self.vec_mtx.0[row * 4 + col] as u32
            }
            _ => 0,
        }
    }

    /// Writes 32-bit ARM9 GX MMIO register (`offset = addr & 0xFFF`, `0x320..=0x603`).
    pub fn write_mmio32(&mut self, offset: u32, val: u32) {
        let off = offset & 0xFFC;
        match off {
            0x330..=0x33C => {
                let i = ((off - 0x330) >> 1) as usize;
                self.edge_colors[i] = (val & 0x7FFF) as u16;
                self.edge_colors[i + 1] = ((val >> 16) & 0x7FFF) as u16;
            }
            0x340 => self.alpha_test_ref = (val & 0x1F) as u8,
            0x350 => self.clear_color = val & 0x3F1F_FFFF,
            0x354 => {
                self.clear_depth = (val & 0x7FFF) as u16;
                self.clrimage_offset = ((val >> 16) & 0xFFFF) as u16;
            }
            0x358 => self.fog_color = val & 0x001F_7FFF,
            0x35C => self.fog_offset = (val & 0x7FFF) as u16,
            0x360..=0x37C => {
                let base = (off - 0x360) as usize;
                for (k, &b) in val.to_le_bytes().iter().enumerate() {
                    self.fog_table[base + k] = b & 0x7F;
                }
            }
            0x380..=0x3BC => {
                let i = ((off - 0x380) >> 1) as usize;
                self.toon_table[i] = (val & 0x7FFF) as u16;
                self.toon_table[i + 1] = ((val >> 16) & 0x7FFF) as u16;
            }
            0x400..=0x43C => self.write_gxfifo(val),
            0x440..=0x5FC => {
                let cmd = ((off - 0x400) >> 2) as u8;
                self.write_cmd_port(cmd, val);
            }
            0x600 => self.write_gxstat(val),
            _ => {}
        }
    }

    /// Writes 16-bit ARM9 GX MMIO register (`offset = addr & 0xFFF`, `0x320..=0x3BF`, `0x600..=0x603`).
    pub fn write_mmio16(&mut self, offset: u32, val: u16) {
        let off = offset & 0xFFE;
        match off {
            0x330..=0x33E => {
                let i = ((off - 0x330) >> 1) as usize;
                self.edge_colors[i] = val & 0x7FFF;
            }
            0x340 => self.alpha_test_ref = (val & 0x1F) as u8,
            0x350 => self.clear_color = (self.clear_color & 0xFFFF_0000) | (val as u32),
            0x352 => {
                self.clear_color =
                    (self.clear_color & 0x0000_FFFF) | (((val as u32) << 16) & 0x3F1F_0000);
            }
            0x354 => self.clear_depth = val & 0x7FFF,
            0x356 => self.clrimage_offset = val,
            0x358 => self.fog_color = (self.fog_color & 0xFFFF_0000) | ((val & 0x7FFF) as u32),
            0x35A => {
                self.fog_color = (self.fog_color & 0x0000_FFFF) | (((val & 0x1F) as u32) << 16);
            }
            0x35C => self.fog_offset = val & 0x7FFF,
            0x360..=0x37E => {
                let base = (off - 0x360) as usize;
                let le = val.to_le_bytes();
                self.fog_table[base] = le[0] & 0x7F;
                self.fog_table[base + 1] = le[1] & 0x7F;
            }
            0x380..=0x3BE => {
                let i = ((off - 0x380) >> 1) as usize;
                self.toon_table[i] = val & 0x7FFF;
            }
            0x600 => self.write_gxstat_lo(val),
            0x602 => self.write_gxstat_hi(val),
            _ => {}
        }
    }

    /// Returns the up-to-date `Clip = Position × Projection` matrix (`$0400_0640..$0400_067F`).
    pub fn clip_matrix(&mut self) -> &Mat4Fixed {
        if self.clip_dirty {
            self.clip_mtx = Mat4Fixed::mul(&self.pos_mtx, &self.proj_mtx);
            self.clip_dirty = false;
        }
        &self.clip_mtx
    }

    /// Number of parameter words expected by GX command opcode `cmd`.
    pub const fn cmd_param_count(cmd: u8) -> u8 {
        match cmd {
            0x00 | 0x11 | 0x15 | 0x41 => 0,
            0x10 | 0x12 | 0x13 | 0x14 | 0x20 | 0x21 | 0x22 | 0x24 | 0x25 | 0x26 | 0x27 | 0x28
            | 0x29 | 0x2A | 0x2B | 0x30 | 0x31 | 0x32 | 0x33 | 0x40 | 0x50 | 0x60 | 0x72 => 1,
            0x23 | 0x71 => 2,
            0x1B | 0x1C | 0x70 => 3,
            0x1A => 9,
            0x17 | 0x19 => 12,
            0x16 | 0x18 => 16,
            0x34 => 32,
            _ => 0,
        }
    }

    /// Writes a 32-bit word to the packed GXFIFO port (`$0400_0400..$0400_043F`).
    pub fn write_gxfifo(&mut self, word: u32) {
        if self.pending_cmd != 0 {
            let idx = self.pending_param_count as usize;
            if idx < self.pending_params.len() {
                self.pending_params[idx] = word;
            }
            self.pending_param_count += 1;
            if self.pending_param_count >= self.pending_param_target {
                let cmd = self.pending_cmd;
                self.pending_cmd = 0;
                self.pending_param_count = 0;
                self.pending_param_target = 0;
                self.execute_command(cmd);
                self.drain_packed_zero_param_cmds();
            }
        } else {
            self.packed_cmds = word;
            self.drain_packed_zero_param_cmds();
        }
    }

    fn drain_packed_zero_param_cmds(&mut self) {
        while self.packed_cmds != 0 {
            let cmd = (self.packed_cmds & 0xFF) as u8;
            self.packed_cmds >>= 8;
            if cmd == 0 {
                continue;
            }
            let target = Self::cmd_param_count(cmd);
            if target == 0 {
                self.execute_command(cmd);
            } else {
                self.pending_cmd = cmd;
                self.pending_param_count = 0;
                self.pending_param_target = target;
                break;
            }
        }
    }

    /// Writes a parameter directly to a GX command port (`$0400_0440..$0400_05FF`,
    /// where `cmd = ((addr - 0x400) >> 2) as u8`).
    pub fn write_cmd_port(&mut self, cmd: u8, param: u32) {
        let target = Self::cmd_param_count(cmd);
        if target == 0 {
            self.pending_cmd = 0;
            self.pending_param_count = 0;
            self.execute_command(cmd);
            return;
        }
        if self.pending_cmd != cmd {
            self.pending_cmd = cmd;
            self.pending_param_count = 0;
            self.pending_param_target = target;
        }
        let idx = self.pending_param_count as usize;
        if idx < self.pending_params.len() {
            self.pending_params[idx] = param;
        }
        self.pending_param_count += 1;
        if self.pending_param_count >= self.pending_param_target {
            self.pending_cmd = 0;
            self.pending_param_count = 0;
            self.pending_param_target = 0;
            self.execute_command(cmd);
        }
    }

    /// Submits a complete GX command with an explicit parameter slice (ergonomic API & tests).
    pub fn submit_cmd(&mut self, cmd: u8, params: &[u32]) {
        let target = Self::cmd_param_count(cmd) as usize;
        if target == 0 {
            self.execute_command(cmd);
            return;
        }
        let n = params.len().min(32);
        self.pending_params[..n].copy_from_slice(&params[..n]);
        if n < target {
            self.pending_params[n..target].fill(0);
        }
        self.execute_command(cmd);
    }

    fn execute_command(&mut self, cmd: u8) {
        let p = self.pending_params;
        match cmd {
            // NOP
            0x00 => {}
            // MTX_MODE
            0x10 => self.mtx_mode = (p[0] & 3) as u8,
            // MTX_PUSH
            0x11 => match self.mtx_mode {
                0 => {
                    if self.proj_stack_ptr == 0 {
                        self.proj_stack = self.proj_mtx;
                        self.proj_stack_ptr = 1;
                    } else {
                        self.mtx_stack_error = true;
                    }
                }
                1 | 2 => {
                    let idx = (self.pos_stack_ptr & 0x1F) as usize;
                    if idx < 31 {
                        self.pos_stack[idx] = self.pos_mtx;
                        self.vec_stack[idx] = self.vec_mtx;
                    } else {
                        self.mtx_stack_error = true;
                    }
                    self.pos_stack_ptr = self.pos_stack_ptr.wrapping_add(1) & 0x3F;
                }
                _ => {
                    if self.tex_stack_ptr == 0 {
                        self.tex_stack = self.tex_mtx;
                        self.tex_stack_ptr = 1;
                    } else {
                        self.mtx_stack_error = true;
                    }
                }
            },
            // MTX_POP
            0x12 => match self.mtx_mode {
                0 => {
                    if self.proj_stack_ptr > 0 {
                        self.proj_stack_ptr = 0;
                        self.proj_mtx = self.proj_stack;
                        self.clip_dirty = true;
                    } else {
                        self.mtx_stack_error = true;
                    }
                }
                1 | 2 => {
                    let raw = (p[0] & 0x3F) as i8;
                    let delta = ((raw << 2) >> 2) as i32; // 6-bit signed
                    let next = (self.pos_stack_ptr as i32) - delta;
                    if !(0..32).contains(&next) {
                        self.mtx_stack_error = true;
                    }
                    self.pos_stack_ptr = (next & 0x3F) as u8;
                    let idx = (self.pos_stack_ptr & 0x1F) as usize;
                    self.pos_mtx = self.pos_stack[idx];
                    self.vec_mtx = self.vec_stack[idx];
                    self.clip_dirty = true;
                }
                _ => {
                    if self.tex_stack_ptr > 0 {
                        self.tex_stack_ptr = 0;
                        self.tex_mtx = self.tex_stack;
                    } else {
                        self.mtx_stack_error = true;
                    }
                }
            },
            // MTX_STORE
            0x13 => {
                let idx = (p[0] & 0x1F) as usize;
                match self.mtx_mode {
                    0 => self.proj_stack = self.proj_mtx,
                    1 | 2 => {
                        if idx < 31 {
                            self.pos_stack[idx] = self.pos_mtx;
                            self.vec_stack[idx] = self.vec_mtx;
                        } else {
                            self.mtx_stack_error = true;
                        }
                    }
                    _ => self.tex_stack = self.tex_mtx,
                }
            }
            // MTX_RESTORE
            0x14 => {
                let idx = (p[0] & 0x1F) as usize;
                match self.mtx_mode {
                    0 => {
                        self.proj_mtx = self.proj_stack;
                        self.clip_dirty = true;
                    }
                    1 | 2 => {
                        if idx < 31 {
                            self.pos_mtx = self.pos_stack[idx];
                            self.vec_mtx = self.vec_stack[idx];
                            self.clip_dirty = true;
                        } else {
                            self.mtx_stack_error = true;
                        }
                    }
                    _ => self.tex_mtx = self.tex_stack,
                }
            }
            // MTX_IDENTITY
            0x15 => self.load_current_mtx(Mat4Fixed::IDENTITY, true),
            // MTX_LOAD_4x4
            0x16 => {
                let mut m = [0i32; 16];
                for i in 0..16 {
                    m[i] = p[i] as i32;
                }
                self.load_current_mtx(Mat4Fixed(m), true);
            }
            // MTX_LOAD_4x3
            0x17 => {
                let mut m = Mat4Fixed::IDENTITY.0;
                for row in 0..4 {
                    m[row * 4] = p[row * 3] as i32;
                    m[row * 4 + 1] = p[row * 3 + 1] as i32;
                    m[row * 4 + 2] = p[row * 3 + 2] as i32;
                }
                self.load_current_mtx(Mat4Fixed(m), true);
            }
            // MTX_MULT_4x4
            0x18 => {
                let mut m = [0i32; 16];
                for i in 0..16 {
                    m[i] = p[i] as i32;
                }
                self.mult_current_mtx(&Mat4Fixed(m), true);
            }
            // MTX_MULT_4x3
            0x19 => {
                let mut m = Mat4Fixed::IDENTITY.0;
                for row in 0..4 {
                    m[row * 4] = p[row * 3] as i32;
                    m[row * 4 + 1] = p[row * 3 + 1] as i32;
                    m[row * 4 + 2] = p[row * 3 + 2] as i32;
                }
                self.mult_current_mtx(&Mat4Fixed(m), true);
            }
            // MTX_MULT_3x3
            0x1A => {
                let mut m = Mat4Fixed::IDENTITY.0;
                for row in 0..3 {
                    m[row * 4] = p[row * 3] as i32;
                    m[row * 4 + 1] = p[row * 3 + 1] as i32;
                    m[row * 4 + 2] = p[row * 3 + 2] as i32;
                }
                self.mult_current_mtx(&Mat4Fixed(m), true);
            }
            // MTX_SCALE (never modifies Vector matrix even in mode 2!)
            0x1B => {
                let mut m = Mat4Fixed::IDENTITY.0;
                m[0] = p[0] as i32;
                m[5] = p[1] as i32;
                m[10] = p[2] as i32;
                self.mult_current_mtx(&Mat4Fixed(m), false);
            }
            // MTX_TRANS
            0x1C => {
                let mut m = Mat4Fixed::IDENTITY.0;
                m[12] = p[0] as i32;
                m[13] = p[1] as i32;
                m[14] = p[2] as i32;
                self.mult_current_mtx(&Mat4Fixed(m), true);
            }
            // COLOR
            0x20 => {
                self.cur_color = unpack_rgb555_5(p[0]);
            }
            // NORMAL (evaluates lighting + texgen mode 2)
            0x21 => {
                let nx = sign_extend_10(p[0] & 0x3FF);
                let ny = sign_extend_10((p[0] >> 10) & 0x3FF);
                let nz = sign_extend_10((p[0] >> 20) & 0x3FF);
                self.apply_normal(nx, ny, nz);
            }
            // TEXCOORD
            0x22 => {
                let s = (p[0] & 0xFFFF) as i16;
                let t = ((p[0] >> 16) & 0xFFFF) as i16;
                self.raw_uv = [s, t];
                let texgen = (self.teximage_param >> 30) & 3;
                if texgen == 1 {
                    let tx = ((s as i64 * self.tex_mtx.0[0] as i64
                        + t as i64 * self.tex_mtx.0[4] as i64
                        + ((self.tex_mtx.0[8] as i64 + self.tex_mtx.0[12] as i64) << 4))
                        >> 12) as i16;
                    let ty = ((s as i64 * self.tex_mtx.0[1] as i64
                        + t as i64 * self.tex_mtx.0[5] as i64
                        + ((self.tex_mtx.0[9] as i64 + self.tex_mtx.0[13] as i64) << 4))
                        >> 12) as i16;
                    self.cur_uv = [tx, ty];
                } else {
                    self.cur_uv = [s, t];
                }
            }
            // VTX_16
            0x23 => {
                self.cur_vtx[0] = (p[0] & 0xFFFF) as i16;
                self.cur_vtx[1] = ((p[0] >> 16) & 0xFFFF) as i16;
                self.cur_vtx[2] = (p[1] & 0xFFFF) as i16;
                self.emit_vertex();
            }
            // VTX_10
            0x24 => {
                self.cur_vtx[0] = (sign_extend_10(p[0] & 0x3FF) << 6) as i16;
                self.cur_vtx[1] = (sign_extend_10((p[0] >> 10) & 0x3FF) << 6) as i16;
                self.cur_vtx[2] = (sign_extend_10((p[0] >> 20) & 0x3FF) << 6) as i16;
                self.emit_vertex();
            }
            // VTX_XY
            0x25 => {
                self.cur_vtx[0] = (p[0] & 0xFFFF) as i16;
                self.cur_vtx[1] = ((p[0] >> 16) & 0xFFFF) as i16;
                self.emit_vertex();
            }
            // VTX_XZ
            0x26 => {
                self.cur_vtx[0] = (p[0] & 0xFFFF) as i16;
                self.cur_vtx[2] = ((p[0] >> 16) & 0xFFFF) as i16;
                self.emit_vertex();
            }
            // VTX_YZ
            0x27 => {
                self.cur_vtx[1] = (p[0] & 0xFFFF) as i16;
                self.cur_vtx[2] = ((p[0] >> 16) & 0xFFFF) as i16;
                self.emit_vertex();
            }
            // VTX_DIFF
            0x28 => {
                let dx = sign_extend_10(p[0] & 0x3FF) as i16;
                let dy = sign_extend_10((p[0] >> 10) & 0x3FF) as i16;
                let dz = sign_extend_10((p[0] >> 20) & 0x3FF) as i16;
                self.cur_vtx[0] = self.cur_vtx[0].wrapping_add(dx);
                self.cur_vtx[1] = self.cur_vtx[1].wrapping_add(dy);
                self.cur_vtx[2] = self.cur_vtx[2].wrapping_add(dz);
                self.emit_vertex();
            }
            // POLYGON_ATTR
            0x29 => self.next_poly_attr = p[0],
            // TEXIMAGE_PARAM
            0x2A => self.teximage_param = p[0],
            // PLTT_BASE
            0x2B => self.pltt_base = (p[0] & 0x1FFF) as u16,
            // DIF_AMB
            0x30 => {
                self.diffuse_color = unpack_rgb555_5(p[0]);
                self.ambient_color = unpack_rgb555_5(p[0] >> 16);
                if (p[0] & (1 << 15)) != 0 {
                    self.cur_color = self.diffuse_color;
                }
            }
            // SPE_EMI
            0x31 => {
                self.specular_color = unpack_rgb555_5(p[0]);
                self.use_shininess_table = (p[0] & (1 << 15)) != 0;
                self.emission_color = unpack_rgb555_5(p[0] >> 16);
            }
            // LIGHT_VECTOR
            0x32 => {
                let idx = ((p[0] >> 30) & 3) as usize;
                let lx = sign_extend_10(p[0] & 0x3FF);
                let ly = sign_extend_10((p[0] >> 10) & 0x3FF);
                let lz = sign_extend_10((p[0] >> 20) & 0x3FF);
                let dir = self.vec_mtx.transform_vec(lx, ly, lz);
                self.light_dir[idx] = dir;
                // Half-vector = (light_dir + (0, 0, -512)) / 2 in 1.0.9 fixed point
                self.light_half[idx] = [dir[0] >> 1, dir[1] >> 1, (dir[2] - 0x200) >> 1];
            }
            // LIGHT_COLOR
            0x33 => {
                let idx = ((p[0] >> 30) & 3) as usize;
                self.light_color[idx] = unpack_rgb555_5(p[0]);
            }
            // SHININESS (128 bytes packed in 32 u32 words)
            0x34 => {
                if self.shininess_table.len() < 128 {
                    self.shininess_table.resize(128, 0);
                }
                for (i, &w) in p.iter().enumerate() {
                    let le = w.to_le_bytes();
                    self.shininess_table[i * 4..i * 4 + 4].copy_from_slice(&le);
                }
            }
            // BEGIN_VTXS
            0x40 => {
                self.in_prim = true;
                self.prim_type = (p[0] & 3) as u8;
                self.cur_poly_attr = self.next_poly_attr;
                self.prim_vtx_count = 0;
                self.prim_strip_parity = false;
            }
            // END_VTXS
            0x41 => {
                self.in_prim = false;
                self.prim_vtx_count = 0;
            }
            // SWAP_BUFFERS
            0x50 => {
                self.next_manual_sort = (p[0] & 1) != 0;
                self.next_w_buffer = (p[0] & 2) != 0;
                self.swap_pending = true;
            }
            // VIEWPORT
            0x60 => {
                self.viewport = [
                    (p[0] & 0xFF) as u8,
                    ((p[0] >> 8) & 0xFF) as u8,
                    ((p[0] >> 16) & 0xFF) as u8,
                    ((p[0] >> 24) & 0xFF) as u8,
                ];
            }
            // BOX_TEST
            0x70 => {
                let x = (p[0] & 0xFFFF) as i16 as i32;
                let y = ((p[0] >> 16) & 0xFFFF) as i16 as i32;
                let z = (p[1] & 0xFFFF) as i16 as i32;
                let w = ((p[1] >> 16) & 0xFFFF) as i16 as i32;
                let h = (p[2] & 0xFFFF) as i16 as i32;
                let d = ((p[2] >> 16) & 0xFFFF) as i16 as i32;
                let clip = *self.clip_matrix();
                // Outcode test across all 8 corners (if AND of outcodes == 0, box intersects frustum)
                let mut all_out = 0x3Fu8;
                for i in 0..8 {
                    let cx = x + if (i & 1) != 0 { w } else { 0 };
                    let cy = y + if (i & 2) != 0 { h } else { 0 };
                    let cz = z + if (i & 4) != 0 { d } else { 0 };
                    let c = clip.transform_vtx(cx, cy, cz);
                    let mut code = 0u8;
                    if c[0] < -c[3] {
                        code |= 1 << 0;
                    }
                    if c[0] > c[3] {
                        code |= 1 << 1;
                    }
                    if c[1] < -c[3] {
                        code |= 1 << 2;
                    }
                    if c[1] > c[3] {
                        code |= 1 << 3;
                    }
                    if c[2] < -c[3] {
                        code |= 1 << 4;
                    }
                    if c[2] > c[3] {
                        code |= 1 << 5;
                    }
                    all_out &= code;
                }
                self.box_test_inside = all_out == 0;
            }
            // POS_TEST
            0x71 => {
                let x = (p[0] & 0xFFFF) as i16 as i32;
                let y = ((p[0] >> 16) & 0xFFFF) as i16 as i32;
                let z = (p[1] & 0xFFFF) as i16 as i32;
                let clip = *self.clip_matrix();
                self.pos_result = clip.transform_vtx(x, y, z);
            }
            // VEC_TEST
            0x72 => {
                let nx = sign_extend_10(p[0] & 0x3FF);
                let ny = sign_extend_10((p[0] >> 10) & 0x3FF);
                let nz = sign_extend_10((p[0] >> 20) & 0x3FF);
                let v = self.vec_mtx.transform_vec(nx, ny, nz);
                self.vec_result = [v[0] as i16, v[1] as i16, v[2] as i16];
            }
            _ => {}
        }
    }

    fn load_current_mtx(&mut self, mtx: Mat4Fixed, affect_vec: bool) {
        match self.mtx_mode {
            0 => {
                self.proj_mtx = mtx;
                self.clip_dirty = true;
            }
            1 => {
                self.pos_mtx = mtx;
                self.clip_dirty = true;
            }
            2 => {
                self.pos_mtx = mtx;
                if affect_vec {
                    self.vec_mtx = mtx;
                }
                self.clip_dirty = true;
            }
            _ => self.tex_mtx = mtx,
        }
    }

    fn mult_current_mtx(&mut self, rhs: &Mat4Fixed, affect_vec: bool) {
        match self.mtx_mode {
            0 => {
                self.proj_mtx = Mat4Fixed::mul(rhs, &self.proj_mtx);
                self.clip_dirty = true;
            }
            1 => {
                self.pos_mtx = Mat4Fixed::mul(rhs, &self.pos_mtx);
                self.clip_dirty = true;
            }
            2 => {
                self.pos_mtx = Mat4Fixed::mul(rhs, &self.pos_mtx);
                if affect_vec {
                    self.vec_mtx = Mat4Fixed::mul(rhs, &self.vec_mtx);
                }
                self.clip_dirty = true;
            }
            _ => {
                self.tex_mtx = Mat4Fixed::mul(rhs, &self.tex_mtx);
            }
        }
    }

    fn apply_normal(&mut self, nx: i32, ny: i32, nz: i32) {
        // Texgen mode 2 (Normal source) uses untransformed 1.0.9 normal × TexMtx + raw_uv.
        if ((self.teximage_param >> 30) & 3) == 2 {
            let n = [nx as i64, ny as i64, nz as i64];
            let s = ((n[0] * self.tex_mtx.0[0] as i64
                + n[1] * self.tex_mtx.0[4] as i64
                + n[2] * self.tex_mtx.0[8] as i64)
                >> 21) as i16;
            let t = ((n[0] * self.tex_mtx.0[1] as i64
                + n[1] * self.tex_mtx.0[5] as i64
                + n[2] * self.tex_mtx.0[9] as i64)
                >> 21) as i16;
            self.cur_uv = [
                self.raw_uv[0].wrapping_add(s),
                self.raw_uv[1].wrapping_add(t),
            ];
        }

        let norm = self.vec_mtx.transform_vec(nx, ny, nz);
        let mut r = self.emission_color[0] as i32;
        let mut g = self.emission_color[1] as i32;
        let mut b = self.emission_color[2] as i32;

        // Evaluate all 4 enabled directional lights (`cur_poly_attr` or `next_poly_attr` bits 0..3)
        let light_mask = if self.in_prim {
            self.cur_poly_attr & 0x0F
        } else {
            self.next_poly_attr & 0x0F
        };

        for l in 0..4usize {
            if (light_mask & (1 << l)) == 0 {
                continue;
            }
            let ld = self.light_dir[l];
            let lh = self.light_half[l];
            let lc = self.light_color[l];

            // Diffuse dot = clamp(-dot(light_dir, normal) >> 9, 0..=512)
            let diff_dot =
                (-(ld[0] * norm[0] + ld[1] * norm[1] + ld[2] * norm[2]) >> 9).clamp(0, 512);
            // Specular dot = clamp(-dot(half_vec, normal) >> 9, 0..=512)
            let half_dot =
                (-(lh[0] * norm[0] + lh[1] * norm[1] + lh[2] * norm[2]) >> 9).clamp(0, 512);
            let mut shininess = ((half_dot * half_dot) >> 9).min(511);
            if self.use_shininess_table && self.shininess_table.len() >= 128 {
                shininess = (self.shininess_table[(shininess >> 2) as usize] as i32) << 1;
            }

            let contrib = |amb: u8, dif: u8, spe: u8, lcol: u8| -> i32 {
                let d_term = (dif as i32 * lcol as i32 * diff_dot + (31 * 256)) / (31 * 512);
                let s_term = (spe as i32 * lcol as i32 * shininess + (31 * 256)) / (31 * 512);
                let a_term = (amb as i32 * lcol as i32 + 15) / 31;
                d_term + s_term + a_term
            };

            r += contrib(
                self.ambient_color[0],
                self.diffuse_color[0],
                self.specular_color[0],
                lc[0],
            );
            g += contrib(
                self.ambient_color[1],
                self.diffuse_color[1],
                self.specular_color[1],
                lc[1],
            );
            b += contrib(
                self.ambient_color[2],
                self.diffuse_color[2],
                self.specular_color[2],
                lc[2],
            );
        }

        self.cur_color = [
            r.clamp(0, 31) as u8,
            g.clamp(0, 31) as u8,
            b.clamp(0, 31) as u8,
        ];
    }

    fn emit_vertex(&mut self) {
        if !self.in_prim || self.staging_verts.len() >= MAX_NDS_VERTICES {
            return;
        }

        let vx = self.cur_vtx[0] as i32;
        let vy = self.cur_vtx[1] as i32;
        let vz = self.cur_vtx[2] as i32;

        // Texgen mode 3 (Vertex source)
        let uv = if ((self.teximage_param >> 30) & 3) == 3 {
            let s = ((vx as i64 * self.tex_mtx.0[0] as i64
                + vy as i64 * self.tex_mtx.0[4] as i64
                + vz as i64 * self.tex_mtx.0[8] as i64)
                >> 24) as i16;
            let t = ((vx as i64 * self.tex_mtx.0[1] as i64
                + vy as i64 * self.tex_mtx.0[5] as i64
                + vz as i64 * self.tex_mtx.0[9] as i64)
                >> 24) as i16;
            [
                self.raw_uv[0].wrapping_add(s),
                self.raw_uv[1].wrapping_add(t),
            ]
        } else {
            self.cur_uv
        };

        let clip = self.clip_matrix().transform_vtx(vx, vy, vz);
        let v_idx = self.staging_verts.len() as u16;
        self.staging_verts.push(GxVertex {
            clip,
            color: self.cur_color,
            uv,
        });

        match self.prim_type {
            // 0: Separate Triangles
            0 => {
                self.prim_vtx_indices[self.prim_vtx_count as usize] = v_idx;
                self.prim_vtx_count += 1;
                if self.prim_vtx_count == 3 {
                    self.push_triangle(
                        self.prim_vtx_indices[0],
                        self.prim_vtx_indices[1],
                        self.prim_vtx_indices[2],
                    );
                    self.prim_vtx_count = 0;
                }
            }
            // 1: Separate Quads -> 2 triangles (0,1,2) & (0,2,3)
            1 => {
                self.prim_vtx_indices[self.prim_vtx_count as usize] = v_idx;
                self.prim_vtx_count += 1;
                if self.prim_vtx_count == 4 {
                    let [a, b, c, d] = self.prim_vtx_indices;
                    self.push_triangle(a, b, c);
                    self.push_triangle(a, c, d);
                    self.prim_vtx_count = 0;
                }
            }
            // 2: Triangle Strip (alternating winding)
            2 => {
                if self.prim_vtx_count < 3 {
                    self.prim_vtx_indices[self.prim_vtx_count as usize] = v_idx;
                    self.prim_vtx_count += 1;
                    if self.prim_vtx_count == 3 {
                        self.push_triangle(
                            self.prim_vtx_indices[0],
                            self.prim_vtx_indices[1],
                            self.prim_vtx_indices[2],
                        );
                        self.prim_strip_parity = true;
                    }
                } else {
                    self.prim_vtx_indices[0] = self.prim_vtx_indices[1];
                    self.prim_vtx_indices[1] = self.prim_vtx_indices[2];
                    self.prim_vtx_indices[2] = v_idx;
                    if self.prim_strip_parity {
                        self.push_triangle(
                            self.prim_vtx_indices[1],
                            self.prim_vtx_indices[0],
                            self.prim_vtx_indices[2],
                        );
                    } else {
                        self.push_triangle(
                            self.prim_vtx_indices[0],
                            self.prim_vtx_indices[1],
                            self.prim_vtx_indices[2],
                        );
                    }
                    self.prim_strip_parity = !self.prim_strip_parity;
                }
            }
            // 3: Quad Strip
            _ => {
                if self.prim_vtx_count < 4 {
                    self.prim_vtx_indices[self.prim_vtx_count as usize] = v_idx;
                    self.prim_vtx_count += 1;
                    if self.prim_vtx_count == 4 {
                        let [a, b, c, d] = self.prim_vtx_indices;
                        // NDS quad strip vertex order: (v0, v1, v3, v2)
                        self.push_triangle(a, b, d);
                        self.push_triangle(a, d, c);
                    }
                } else {
                    self.prim_vtx_indices[0] = self.prim_vtx_indices[2];
                    self.prim_vtx_indices[1] = self.prim_vtx_indices[3];
                    self.prim_vtx_indices[2] = v_idx;
                    self.prim_vtx_count = 3;
                }
            }
        }
    }

    fn push_triangle(&mut self, i0: u16, i1: u16, i2: u16) {
        if self.staging_tris.len() >= MAX_NDS_POLYGONS * 2 {
            return;
        }
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            self.staging_verts.get(i0 as usize),
            self.staging_verts.get(i1 as usize),
            self.staging_verts.get(i2 as usize),
        ) else {
            return;
        };

        // Face culling check using homogeneous 2D determinant (honors POLYGON_ATTR bits 6 & 7)
        let show_back = (self.cur_poly_attr & (1 << 6)) != 0;
        let show_front = (self.cur_poly_attr & (1 << 7)) != 0;
        if !show_back && !show_front {
            return;
        }
        if !(show_back && show_front) && v0.clip[3] > 0 && v1.clip[3] > 0 && v2.clip[3] > 0 {
            let x0 = v0.clip[0] as f64 / v0.clip[3] as f64;
            let y0 = v0.clip[1] as f64 / v0.clip[3] as f64;
            let x1 = v1.clip[0] as f64 / v1.clip[3] as f64;
            let y1 = v1.clip[1] as f64 / v1.clip[3] as f64;
            let x2 = v2.clip[0] as f64 / v2.clip[3] as f64;
            let y2 = v2.clip[1] as f64 / v2.clip[3] as f64;
            let cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
            let is_front = cross >= 0.0;
            if (is_front && !show_front) || (!is_front && !show_back) {
                return;
            }
        }

        self.staging_tris.push(GxTriangle {
            v: [i0, i1, i2],
            poly_attr: self.cur_poly_attr,
            tex_param: self.teximage_param,
            pltt_base: self.pltt_base,
            viewport: self.viewport,
        });
    }

    /// Commits staged geometry to the active render list when `SWAP_BUFFERS` is pending (called at VBlank).
    pub fn commit_swap_buffers(&mut self) {
        if !self.swap_pending {
            return;
        }
        self.swap_pending = false;
        self.active_w_buffer = self.next_w_buffer;
        core::mem::swap(&mut self.active_verts, &mut self.staging_verts);
        core::mem::swap(&mut self.active_tris, &mut self.staging_tris);
        self.staging_verts.clear();
        self.staging_tris.clear();
        self.in_prim = false;
        self.prim_vtx_count = 0;
        self.prim_strip_parity = false;
    }

    #[inline]
    pub fn active_vertex_count(&self) -> usize {
        self.active_verts.len()
    }

    #[inline]
    pub fn active_triangle_count(&self) -> usize {
        self.active_tris.len()
    }

    #[inline]
    pub fn staging_vertex_count(&self) -> usize {
        self.staging_verts.len()
    }

    #[inline]
    pub fn staging_triangle_count(&self) -> usize {
        self.staging_tris.len()
    }

    /// Builds the locked 64-byte `SHADER_NDS_3D` Uniform Slot 0 payload.
    pub fn encode_uniform_slot0(
        &self,
        internal_scale: u8,
    ) -> [u8; SHADER_NDS_3D_UNIFORM_SLOT0_BYTES] {
        let mut out = [0u8; SHADER_NDS_3D_UNIFORM_SLOT0_BYTES];
        let scale = clamp_3d_scale(internal_scale) as u32;
        let fog_shift = ((self.disp3dcnt >> 8) & 0x0F) as f32;
        let fog_enable = if (self.disp3dcnt & (1 << 7)) != 0 {
            1.0f32
        } else {
            0.0f32
        };
        let edge_enable = if (self.disp3dcnt & (1 << 5)) != 0 {
            1.0f32
        } else {
            0.0f32
        };
        let fog_rgba = unpack_clear_or_fog_color(self.fog_color);
        let clear_rgba = unpack_clear_or_fog_color(self.clear_color);

        // vec4<u32>: [disp3dcnt, alpha_test_ref, w_buffer, internal_scale]
        out[0..4].copy_from_slice(&(self.disp3dcnt as u32).to_le_bytes());
        out[4..8].copy_from_slice(&((self.alpha_test_ref & 0x1F) as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.active_w_buffer as u32).to_le_bytes());
        out[12..16].copy_from_slice(&scale.to_le_bytes());

        // vec4<f32>: fog_color
        write_vec4_f32(&mut out[16..32], fog_rgba);

        // vec4<f32>: [fog_offset, fog_shift, fog_enable, edge_enable]
        write_vec4_f32(
            &mut out[32..48],
            [
                (self.fog_offset & 0x7FFF) as f32 / 32767.0,
                fog_shift,
                fog_enable,
                edge_enable,
            ],
        );

        // vec4<f32>: clear_color
        write_vec4_f32(&mut out[48..64], clear_rgba);
        out
    }

    /// Builds the locked 640-byte `SHADER_NDS_3D` Uniform Slot 1 payload
    /// (`toon_table[32]: vec4<f32>` + `edge_colors[8]: vec4<f32>`).
    pub fn encode_uniform_slot1(&self) -> [u8; SHADER_NDS_3D_UNIFORM_SLOT1_BYTES] {
        let mut out = [0u8; SHADER_NDS_3D_UNIFORM_SLOT1_BYTES];
        for (i, &c) in self.toon_table.iter().enumerate() {
            write_vec4_f32(&mut out[i * 16..i * 16 + 16], rgb555_to_vec4(c, 1.0));
        }
        for (i, &c) in self.edge_colors.iter().enumerate() {
            let off = 512 + i * 16;
            write_vec4_f32(&mut out[off..off + 16], rgb555_to_vec4(c, 1.0));
        }
        out
    }

    /// Emits a deterministic `WGP1` v1 `SHADER_NDS_3D` command stream into any static-dispatch
    /// [`Wgp1Sink`] (zero `dyn`, zero per-frame allocations after initial warmup).
    ///
    /// `target_display_id` selects the NDS display receiving Engine A's 3D overlay (`0` = Top
    /// Screen, `1` = Bottom Touch Screen per `POWCNT1` bit 15 and `NdsConfig::swap_screens`).
    pub fn emit_gpu_commands<S: Wgp1Sink>(
        &mut self,
        sink: &mut S,
        vram: &NdsVram,
        internal_scale: u8,
        dispcap: Option<DispCapRequest>,
        target_display_id: u32,
    ) {
        self.ensure_scratch_buffers();
        let scale = clamp_3d_scale(internal_scale);

        // Invalidate uploaded-texture dedup set if texture or texture-palette VRAM changed.
        if vram.tex_epoch() != self.last_vram_tex_epoch
            || vram.tex_pal_epoch() != self.last_vram_pal_epoch
        {
            self.uploaded_tex_hashes.clear();
            self.last_vram_tex_epoch = vram.tex_epoch();
            self.last_vram_pal_epoch = vram.tex_pal_epoch();
        }

        sink.clear();

        // Skip emitting an empty no-op WGP1 pass when there are zero active triangles,
        // transparent clear alpha (0), and no active DISPCAPCNT GPU-RTT capture.
        // When clear_alpha > 0 (e.g. opaque black clear with 0 tris), keep emitting WGP1 so the
        // 3D clear color fills backdrop pixels where Engine A's 2D alpha mask is 0.
        let clear_alpha = (self.clear_color >> 16) & 0x1F;
        let has_active_dispcap = dispcap.is_some_and(|cap| cap.active && (cap.bank as usize) < 4);
        if self.active_tris.is_empty() && clear_alpha == 0 && !has_active_dispcap {
            return;
        }

        let clear_rgba_f = unpack_clear_or_fog_color(self.clear_color);
        let clear_rgba_u32 = ((clear_rgba_f[0] * 255.0).round() as u32)
            | (((clear_rgba_f[1] * 255.0).round() as u32) << 8)
            | (((clear_rgba_f[2] * 255.0).round() as u32) << 16)
            | (((clear_rgba_f[3] * 255.0).round() as u32) << 24);
        let clear_depth = (self.clear_depth & 0x7FFF) as f32 / 32767.0;

        sink.push_begin_pass(target_display_id & 1, 0x03, clear_rgba_u32, clear_depth);
        sink.push_bind_pipeline(ShaderPipelineId::Nds3d, 0);

        // Emit native 1× (256×192) viewport and scissor coordinates; the host renderer
        // (`webgpu-backend.ts` / `webgl2-backend.ts`) multiplies by `internal_scale` (`1×–4×`).
        let vp = self.viewport;
        let vp_w = (vp[2].saturating_sub(vp[0]) as u16 + 1).min(NDS_SCREEN_WIDTH);
        let vp_h = (vp[3].saturating_sub(vp[1]) as u16 + 1).min(NDS_SCREEN_HEIGHT);
        let vp_y_top = NDS_SCREEN_HEIGHT.saturating_sub(vp[3] as u16 + 1);
        sink.push_set_viewport(
            vp[0] as f32,
            vp_y_top as f32,
            vp_w as f32,
            vp_h as f32,
            0.0,
            1.0,
        );
        sink.push_set_scissor(vp[0] as u16, vp_y_top, vp_w, vp_h);

        let slot0 = self.encode_uniform_slot0(scale);
        let slot1 = self.encode_uniform_slot1();
        sink.push_set_uniforms(0, &slot0);
        sink.push_set_uniforms(1, &slot1);

        if !self.active_tris.is_empty() {
            // Pack triangle vertices (48 bytes each) and u16 indices in deterministic opaque-then-translucent order.
            self.scratch_vtx_bytes.clear();
            self.scratch_idx_bytes.clear();

            let tex_enabled_global = (self.disp3dcnt & 1) != 0;
            let alpha_test_en = (self.disp3dcnt & (1 << 2)) != 0;
            let mut vtx_out_count = 0u32;

            // Track draw batches by (tex_param, pltt_base, translucent).
            // Fixed-capacity stack/local batch grouping (no per-frame heap alloc beyond steady state).
            let tri_count = self.active_tris.len();
            for pass_translucent in [false, true] {
                for t_idx in 0..tri_count {
                    let tri = self.active_tris[t_idx];
                    let alpha5 = ((tri.poly_attr >> 16) & 0x1F) as u8;
                    let is_translucent = alpha5 > 0 && alpha5 < 31;
                    if is_translucent != pass_translucent {
                        continue;
                    }
                    let tex_fmt = ((tri.tex_param >> 26) & 7) as u8;
                    let textured = tex_enabled_global && tex_fmt != 0;
                    let tex_w = (8u32 << ((tri.tex_param >> 20) & 7).min(7)) as f32;
                    let tex_h = (8u32 << ((tri.tex_param >> 23) & 7).min(7)) as f32;
                    let poly_mode = ((tri.poly_attr >> 4) & 3) as u8;
                    let fog_en = (tri.poly_attr & (1 << 15)) != 0;
                    let poly_id = ((tri.poly_attr >> 24) & 0x3F) as u8;
                    let attr0 = pack_nds3d_attr0(
                        textured,
                        poly_mode,
                        fog_en,
                        alpha_test_en,
                        is_translucent,
                        poly_id,
                    );
                    let a_norm = if alpha5 == 0 {
                        1.0f32 // wireframe/opaque fallback
                    } else {
                        alpha5 as f32 / 31.0
                    };

                    for corner in 0..3 {
                        let gv = self.active_verts[tri.v[corner] as usize];
                        let clip_f = [
                            gv.clip[0] as f32 / 4096.0,
                            gv.clip[1] as f32 / 4096.0,
                            gv.clip[2] as f32 / 4096.0,
                            gv.clip[3] as f32 / 4096.0,
                        ];
                        let col_f = [
                            gv.color[0] as f32 / 31.0,
                            gv.color[1] as f32 / 31.0,
                            gv.color[2] as f32 / 31.0,
                            a_norm,
                        ];
                        // Normalized UV (`u / width, v / height`), where gv.uv is 12.4 fixed point.
                        let u_norm = (gv.uv[0] as f32 / 16.0) / tex_w;
                        let v_norm = (gv.uv[1] as f32 / 16.0) / tex_h;
                        // `attr[1]` carries W-depth scaled by 256.0 so `SHADER_NDS_3D`
                        // (`clamp(attr.y / 4096.0, 0.0, 1.0)`) matches `render_software_3d`'s
                        // `(w / 16.0).clamp(0.0, 1.0)` identically.
                        let attr = [attr0, clip_f[3] * 256.0];

                        push_f32(&mut self.scratch_vtx_bytes, clip_f[0]);
                        push_f32(&mut self.scratch_vtx_bytes, clip_f[1]);
                        push_f32(&mut self.scratch_vtx_bytes, clip_f[2]);
                        push_f32(&mut self.scratch_vtx_bytes, clip_f[3]);
                        push_f32(&mut self.scratch_vtx_bytes, col_f[0]);
                        push_f32(&mut self.scratch_vtx_bytes, col_f[1]);
                        push_f32(&mut self.scratch_vtx_bytes, col_f[2]);
                        push_f32(&mut self.scratch_vtx_bytes, col_f[3]);
                        push_f32(&mut self.scratch_vtx_bytes, u_norm);
                        push_f32(&mut self.scratch_vtx_bytes, v_norm);
                        push_f32(&mut self.scratch_vtx_bytes, attr[0]);
                        push_f32(&mut self.scratch_vtx_bytes, attr[1]);

                        let idx16 = vtx_out_count as u16;
                        self.scratch_idx_bytes
                            .extend_from_slice(&idx16.to_le_bytes());
                        vtx_out_count += 1;
                    }
                }
            }

            if vtx_out_count > 0 {
                sink.push_upload_vertices(
                    SHADER_NDS_3D_VERTEX_STRIDE,
                    vtx_out_count,
                    &self.scratch_vtx_bytes,
                );
                sink.push_upload_indices(INDEX_FORMAT_U16, vtx_out_count, &self.scratch_idx_bytes);

                // Emit coalesced texture/Virtual-RTT bindings & indexed draws.
                let mut cur_first_idx = 0u32;
                let mut batch_start = 0u32;
                let mut batch_key: Option<(bool, u32, u16)> = None;

                for pass_translucent in [false, true] {
                    for t_idx in 0..tri_count {
                        let tri = self.active_tris[t_idx];
                        let alpha5 = ((tri.poly_attr >> 16) & 0x1F) as u8;
                        let is_translucent = alpha5 > 0 && alpha5 < 31;
                        if is_translucent != pass_translucent {
                            continue;
                        }
                        let textured = tex_enabled_global && (((tri.tex_param >> 26) & 7) != 0);
                        let key = (
                            textured,
                            if textured { tri.tex_param } else { 0 },
                            if textured { tri.pltt_base } else { 0 },
                        );

                        if batch_key != Some(key) {
                            if batch_key.is_some() && cur_first_idx > batch_start {
                                sink.push_draw_indexed(
                                    TOPOLOGY_TRIANGLE_LIST,
                                    cur_first_idx - batch_start,
                                    batch_start,
                                    0,
                                );
                            }
                            batch_start = cur_first_idx;
                            batch_key = Some(key);
                            if key.0 {
                                self.bind_or_upload_texture(sink, vram, key.1, key.2);
                            }
                        }
                        cur_first_idx += 3;
                    }
                }

                if batch_key.is_some() && cur_first_idx > batch_start {
                    sink.push_draw_indexed(
                        TOPOLOGY_TRIANGLE_LIST,
                        cur_first_idx - batch_start,
                        batch_start,
                        0,
                    );
                }
            }
        }

        sink.push_end_pass();

        // Emit GPU→GPU Virtual RTT capture command if `DISPCAPCNT` captured this frame!
        if let Some(cap) = dispcap {
            if cap.active && (cap.bank as usize) < 4 {
                let flags = (cap.source_a_3d_only as u16) | ((cap.capture_mode as u16) << 1);
                sink.push_capture_virtual_rtt(cap.bank as u32, 0, flags, cap.width, cap.height);
                self.virtual_rtt_valid[cap.bank as usize] = true;
            }
        }
    }

    fn bind_or_upload_texture<S: Wgp1Sink>(
        &mut self,
        sink: &mut S,
        vram: &NdsVram,
        tex_param: u32,
        pltt_base: u16,
    ) {
        // If texture references a 16bpp Direct Color buffer aligned at a VRAM Texture slot
        // that holds an active GPU Virtual RTT capture, bind the Virtual RTT directly!
        let fmt = ((tex_param >> 26) & 7) as u8;
        let tex_addr = ((tex_param & 0xFFFF) as usize) << 3;
        let tex_slot = tex_addr >> 17; // 0..3 = 128 KiB slots
        if fmt == 7 && (tex_addr & 0x1FFFF) == 0 && tex_slot < 4 && self.virtual_rtt_valid[tex_slot]
        {
            sink.push_bind_virtual_rtt(0, tex_slot as u32);
            return;
        }

        if let Some(meta) =
            decode_nds_texture(vram, tex_param, pltt_base, &mut self.scratch_tex_rgba)
        {
            if !self.uploaded_tex_hashes.contains(&meta.content_hash) {
                let byte_len = (meta.width as usize) * (meta.height as usize) * 4;
                sink.push_upload_texture(
                    meta.content_hash,
                    meta.width,
                    meta.height,
                    TEX_FORMAT_RGBA8888,
                    meta.flags,
                    &self.scratch_tex_rgba[..byte_len],
                );
                if self.uploaded_tex_hashes.len() >= 256 {
                    self.uploaded_tex_hashes.remove(0);
                }
                self.uploaded_tex_hashes.push(meta.content_hash);
            }
            sink.push_bind_texture(0, meta.content_hash);
        }
    }

    /// Deterministic software 3D rasterizer rendering the active polygon list into internal
    /// `256 × 192` RGB666+Alpha5 buffer (for headless CLI/TUI display, `DISPCAPCNT` software
    /// fallback, and WebGPU/WebGL2 PSNR parity verification).
    pub fn render_software_3d(&mut self, vram: &NdsVram) {
        self.ensure_scratch_buffers();

        // Clear color & depth buffers
        let clear_r6 = ((self.clear_color & 0x1F) as u8) << 1;
        let clear_g6 = (((self.clear_color >> 5) & 0x1F) as u8) << 1;
        let clear_b6 = (((self.clear_color >> 10) & 0x1F) as u8) << 1;
        let clear_a5 = ((self.clear_color >> 16) & 0x1F) as u8;
        self.sw_color_666a5
            .fill([clear_r6, clear_g6, clear_b6, clear_a5]);
        let clear_d = (self.clear_depth & 0x7FFF) as f32 / 32767.0;
        self.sw_depth.fill(clear_d);

        let tri_count = self.active_tris.len();
        if tri_count == 0 {
            return;
        }

        const INV_16: f32 = 1.0 / 16.0;
        const INV_31: f32 = 1.0 / 31.0;
        const SCALE_255_TO_31: f32 = 31.0 / 255.0;

        let tex_enabled_global = (self.disp3dcnt & 1) != 0;
        let highlight_en = (self.disp3dcnt & (1 << 1)) != 0;
        let alpha_test_en = (self.disp3dcnt & (1 << 2)) != 0;
        let alpha_blend_en = (self.disp3dcnt & (1 << 3)) != 0;
        let fog_en_global = (self.disp3dcnt & (1 << 7)) != 0;
        let fog_alpha_only = (self.disp3dcnt & (1 << 6)) != 0;
        let fog_r6 = ((self.fog_color & 0x1F) as u8) << 1;
        let fog_g6 = (((self.fog_color >> 5) & 0x1F) as u8) << 1;
        let fog_b6 = (((self.fog_color >> 10) & 0x1F) as u8) << 1;
        let fog_offset = (self.fog_offset & 0x7FFF) as f32 / 32767.0;
        let fog_inv_range = 1.0 / (1.0 - fog_offset).max(1e-4);

        let mut last_tex_key: Option<(u32, u16)> = None;
        let mut last_tex_meta: Option<DecodedTextureMeta> = None;
        let mut has_translucent = false;

        for pass_translucent in [false, true] {
            if pass_translucent && !has_translucent {
                break;
            }
            for t_idx in 0..tri_count {
                let tri = self.active_tris[t_idx];
                let alpha5 = ((tri.poly_attr >> 16) & 0x1F) as u8;
                let is_translucent = alpha5 > 0 && alpha5 < 31;
                if !pass_translucent && is_translucent {
                    has_translucent = true;
                    continue;
                }
                if is_translucent != pass_translucent {
                    continue;
                }
                let poly_alpha = if alpha5 == 0 { 31 } else { alpha5 };

                let v0 = self.active_verts[tri.v[0] as usize];
                let v1 = self.active_verts[tri.v[1] as usize];
                let v2 = self.active_verts[tri.v[2] as usize];

                if v0.clip[3] <= 0 || v1.clip[3] <= 0 || v2.clip[3] <= 0 {
                    continue;
                }

                let vp_x0 = tri.viewport[0] as f32;
                let vp_x1 = tri.viewport[2] as f32;
                let vp_y_bot = tri.viewport[1] as f32;
                let vp_y_top = tri.viewport[3] as f32;
                let vp_w = (vp_x1 - vp_x0 + 1.0).max(1.0);
                let vp_h = (vp_y_top - vp_y_bot + 1.0).max(1.0);

                let project = |gv: GxVertex| -> [f32; 4] {
                    let w = gv.clip[3] as f32 * (1.0 / 4096.0);
                    let inv_w = 1.0 / w;
                    let ndc_x = (gv.clip[0] as f32 * (1.0 / 4096.0)) * inv_w;
                    let ndc_y = (gv.clip[1] as f32 * (1.0 / 4096.0)) * inv_w;
                    let ndc_z = (gv.clip[2] as f32 * (1.0 / 4096.0)) * inv_w;
                    let sx = vp_x0 + (ndc_x * 0.5 + 0.5) * vp_w;
                    // NDS viewport Y=0 is screen bottom (row 191), Y=191 is screen top (row 0)
                    let sy_nd = vp_y_bot + (ndc_y * 0.5 + 0.5) * vp_h;
                    let sy = (NDS_SCREEN_HEIGHT as f32 - 1.0) - sy_nd;
                    let depth = if self.active_w_buffer {
                        (w * INV_16).clamp(0.0, 1.0)
                    } else {
                        (ndc_z * 0.5 + 0.5).clamp(0.0, 1.0)
                    };
                    [sx, sy, depth, inv_w]
                };

                let p0 = project(v0);
                let p1 = project(v1);
                let p2 = project(v2);

                let area = edge_fn(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]);
                if area.abs() < 1e-5 {
                    continue;
                }
                let inv_area = 1.0 / area;

                let tri_min_x = p0[0].min(p1[0]).min(p2[0]);
                let tri_max_x = p0[0].max(p1[0]).max(p2[0]);
                let tri_min_y = p0[1].min(p1[1]).min(p2[1]);
                let tri_max_y = p0[1].max(p1[1]).max(p2[1]);
                if tri_max_x < 0.0
                    || tri_min_x >= SCREEN_W as f32
                    || tri_max_y < 0.0
                    || tri_min_y >= SCREEN_H as f32
                {
                    continue;
                }

                let min_x = tri_min_x.floor().max(0.0) as usize;
                let max_x = tri_max_x.ceil().min((SCREEN_W - 1) as f32) as usize;
                let min_y = tri_min_y.floor().max(0.0) as usize;
                let max_y = tri_max_y.ceil().min((SCREEN_H - 1) as f32) as usize;

                let tex_fmt = ((tri.tex_param >> 26) & 7) as u8;
                let textured = tex_enabled_global && tex_fmt != 0;
                if textured {
                    let key = (tri.tex_param, tri.pltt_base);
                    if last_tex_key != Some(key) {
                        last_tex_meta = decode_nds_texture(
                            vram,
                            tri.tex_param,
                            tri.pltt_base,
                            &mut self.scratch_tex_rgba,
                        );
                        last_tex_key = Some(key);
                    }
                }

                let tex_info = if textured {
                    last_tex_meta.map(|meta| {
                        let w = meta.width as usize;
                        let h = meta.height as usize;
                        (
                            w,
                            h as i32,
                            (meta.flags & tex_flags::REPEAT_S) != 0,
                            (meta.flags & tex_flags::FLIP_S) != 0,
                            (meta.flags & tex_flags::REPEAT_T) != 0,
                            (meta.flags & tex_flags::FLIP_T) != 0,
                            w * h * 4,
                        )
                    })
                } else {
                    None
                };

                let poly_mode = ((tri.poly_attr >> 4) & 3) as u8;
                let depth_equal = (tri.poly_attr & (1 << 14)) != 0;
                let update_depth = !is_translucent || (tri.poly_attr & (1 << 11)) != 0;
                let poly_fog = fog_en_global && (tri.poly_attr & (1 << 15)) != 0;

                // Hoist linear barycentric steps and per-triangle vertex attributes out of the span loop.
                let dw0_dx = (p2[1] - p1[1]) * inv_area;
                let dw1_dx = (p0[1] - p2[1]) * inv_area;
                let dw2_dx = (p1[1] - p0[1]) * inv_area;
                let dw0_dy = (p1[0] - p2[0]) * inv_area;
                let dw1_dy = (p2[0] - p0[0]) * inv_area;
                let dw2_dy = (p0[0] - p1[0]) * inv_area;
                let dd_dx = dw0_dx * p0[2] + dw1_dx * p1[2] + dw2_dx * p2[2];

                let fx0 = min_x as f32 + 0.5;
                let fy0 = min_y as f32 + 0.5;
                let mut w0_row = edge_fn(p1[0], p1[1], p2[0], p2[1], fx0, fy0) * inv_area;
                let mut w1_row = edge_fn(p2[0], p2[1], p0[0], p0[1], fx0, fy0) * inv_area;
                let mut w2_row = edge_fn(p0[0], p0[1], p1[0], p1[1], fx0, fy0) * inv_area;

                let span_hi_init = (max_x - min_x) as i32;
                let flat_color = v0.color == v1.color && v1.color == v2.color;
                let c0 = [v0.color[0] as f32, v0.color[1] as f32, v0.color[2] as f32];
                let c1 = [v1.color[0] as f32, v1.color[1] as f32, v1.color[2] as f32];
                let c2 = [v2.color[0] as f32, v2.color[1] as f32, v2.color[2] as f32];
                let uv0 = [v0.uv[0] as f32 * INV_16, v0.uv[1] as f32 * INV_16];
                let uv1 = [v1.uv[0] as f32 * INV_16, v1.uv[1] as f32 * INV_16];
                let uv2 = [v2.uv[0] as f32 * INV_16, v2.uv[1] as f32 * INV_16];
                let w_tol = 1e-6 * p0[3].abs().max(1.0);
                let const_w = (p0[3] - p1[3]).abs() <= w_tol && (p0[3] - p2[3]).abs() <= w_tol;

                let tex_slice = self.scratch_tex_rgba.as_slice();
                let toon_table = &self.toon_table;
                let alpha_test_ref = self.alpha_test_ref;

                for py in min_y..=max_y {
                    let mut lo = 0i32;
                    let mut hi = span_hi_init;
                    let inside_row = tighten_span(w0_row, dw0_dx, &mut lo, &mut hi)
                        && tighten_span(w1_row, dw1_dx, &mut lo, &mut hi)
                        && tighten_span(w2_row, dw2_dx, &mut lo, &mut hi);

                    if inside_row {
                        let dxf = lo as f32;
                        let mut w0 = w0_row + dw0_dx * dxf;
                        let mut w1 = w1_row + dw1_dx * dxf;
                        let mut w2 = w2_row + dw2_dx * dxf;
                        let mut depth = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];

                        let row_start = py * SCREEN_W;
                        let depth_row = &mut self.sw_depth[row_start..row_start + SCREEN_W];
                        let color_row = &mut self.sw_color_666a5[row_start..row_start + SCREEN_W];

                        for dx in lo..=hi {
                            let (cw0, cw1, cw2, cdepth) = (w0, w1, w2, depth);
                            w0 += dw0_dx;
                            w1 += dw1_dx;
                            w2 += dw2_dx;
                            depth += dd_dx;

                            if cw0 < 0.0 || cw1 < 0.0 || cw2 < 0.0 {
                                continue;
                            }

                            let px = min_x + dx as usize;
                            let old_d = depth_row[px];
                            let pass_depth = if depth_equal {
                                (cdepth - old_d).abs() < 0.002
                            } else {
                                cdepth < old_d
                            };
                            if !pass_depth {
                                continue;
                            }

                            let (bw0, bw1, bw2) = if const_w {
                                (cw0, cw1, cw2)
                            } else {
                                let w0_p0 = cw0 * p0[3];
                                let w1_p1 = cw1 * p1[3];
                                let w2_p2 = cw2 * p2[3];
                                let persp_denom = w0_p0 + w1_p1 + w2_p2;
                                if persp_denom <= 0.0 {
                                    continue;
                                }
                                let inv_persp = 1.0 / persp_denom;
                                (w0_p0 * inv_persp, w1_p1 * inv_persp, w2_p2 * inv_persp)
                            };

                            let (mut vr, mut vg, mut vb) = if flat_color {
                                (c0[0], c0[1], c0[2])
                            } else {
                                (
                                    (bw0 * c0[0] + bw1 * c1[0] + bw2 * c2[0]).clamp(0.0, 31.0),
                                    (bw0 * c0[1] + bw1 * c1[1] + bw2 * c2[1]).clamp(0.0, 31.0),
                                    (bw0 * c0[2] + bw1 * c1[2] + bw2 * c2[2]).clamp(0.0, 31.0),
                                )
                            };

                            // Toon / Highlight shading (poly_mode == 2)
                            let mut highlight_add = [0.0f32; 3];
                            if poly_mode == 2 {
                                let toon_c = toon_table[(vr.round() as usize).min(31)];
                                let tr = (toon_c & 0x1F) as f32;
                                let tg = ((toon_c >> 5) & 0x1F) as f32;
                                let tb = ((toon_c >> 10) & 0x1F) as f32;
                                if highlight_en {
                                    highlight_add = [tr, tg, tb];
                                } else {
                                    vr = tr;
                                    vg = tg;
                                    vb = tb;
                                }
                            }

                            let mut out_r = vr;
                            let mut out_g = vg;
                            let mut out_b = vb;
                            let mut out_a5 = poly_alpha;

                            if let Some((
                                tex_w,
                                tex_h_i32,
                                repeat_s,
                                flip_s,
                                repeat_t,
                                flip_t,
                                tex_byte_len,
                            )) = tex_info
                            {
                                let u_tex = bw0 * uv0[0] + bw1 * uv1[0] + bw2 * uv2[0];
                                let v_tex = bw0 * uv0[1] + bw1 * uv1[1] + bw2 * uv2[1];
                                let tx = sample_coord(
                                    u_tex.floor() as i32,
                                    tex_w as i32,
                                    repeat_s,
                                    flip_s,
                                );
                                let ty =
                                    sample_coord(v_tex.floor() as i32, tex_h_i32, repeat_t, flip_t);
                                let toff = (ty * tex_w + tx) * 4;
                                if toff + 3 < tex_byte_len && toff + 3 < tex_slice.len() {
                                    let ta5 = (tex_slice[toff + 3] as u16 * 31 / 255) as u8;
                                    if poly_mode != 1 {
                                        out_a5 = ((ta5 as u16 * poly_alpha as u16) / 31) as u8;
                                        if out_a5 == 0
                                            || (alpha_test_en && out_a5 <= alpha_test_ref)
                                        {
                                            continue;
                                        }
                                    }
                                    let tr = tex_slice[toff] as f32 * SCALE_255_TO_31;
                                    let tg = tex_slice[toff + 1] as f32 * SCALE_255_TO_31;
                                    let tb = tex_slice[toff + 2] as f32 * SCALE_255_TO_31;

                                    if poly_mode == 1 {
                                        // Decal mode
                                        let mix = ta5 as f32 * INV_31;
                                        let inv_mix = 1.0 - mix;
                                        out_r = tr * mix + vr * inv_mix;
                                        out_g = tg * mix + vg * inv_mix;
                                        out_b = tb * mix + vb * inv_mix;
                                    } else {
                                        // Modulate / Toon-Highlight
                                        out_r = (tr * vr) * INV_31 + highlight_add[0];
                                        out_g = (tg * vg) * INV_31 + highlight_add[1];
                                        out_b = (tb * vb) * INV_31 + highlight_add[2];
                                    }
                                }
                            } else if poly_mode == 2 && highlight_en {
                                out_r += highlight_add[0];
                                out_g += highlight_add[1];
                                out_b += highlight_add[2];
                            }

                            if out_a5 == 0 || (alpha_test_en && out_a5 <= alpha_test_ref) {
                                continue;
                            }

                            let mut r6 = (out_r.clamp(0.0, 31.0) * 2.0).round() as u8;
                            let mut g6 = (out_g.clamp(0.0, 31.0) * 2.0).round() as u8;
                            let mut b6 = (out_b.clamp(0.0, 31.0) * 2.0).round() as u8;

                            if poly_fog && cdepth > fog_offset {
                                let f = ((cdepth - fog_offset) * fog_inv_range).clamp(0.0, 1.0);
                                if !fog_alpha_only {
                                    let inv_f = 1.0 - f;
                                    r6 = ((r6 as f32) * inv_f + (fog_r6 as f32) * f).round() as u8;
                                    g6 = ((g6 as f32) * inv_f + (fog_g6 as f32) * f).round() as u8;
                                    b6 = ((b6 as f32) * inv_f + (fog_b6 as f32) * f).round() as u8;
                                }
                            }

                            if is_translucent && alpha_blend_en && color_row[px][3] > 0 {
                                let dst = color_row[px];
                                let a = (out_a5 as u16) + 1;
                                let inv = 32 - a;
                                r6 = (((r6 as u16 * a) + (dst[0] as u16 * inv)) >> 5).min(63) as u8;
                                g6 = (((g6 as u16 * a) + (dst[1] as u16 * inv)) >> 5).min(63) as u8;
                                b6 = (((b6 as u16 * a) + (dst[2] as u16 * inv)) >> 5).min(63) as u8;
                                out_a5 = out_a5.max(dst[3]);
                            }

                            color_row[px] = [r6.min(63), g6.min(63), b6.min(63), out_a5];
                            if update_depth {
                                depth_row[px] = cdepth;
                            }
                        }
                    }

                    w0_row += dw0_dy;
                    w1_row += dw1_dy;
                    w2_row += dw2_dy;
                }
            }
        }
    }

    /// Returns a scanline slice (`256 × [r6, g6, b6, alpha5]`) from the software 3D framebuffer
    /// ready to pass directly into [`crate::ppu2d::NdsPpu2d::render_scanline`].
    #[inline]
    pub fn software_scanline(&self, y: u16) -> Option<&[[u8; 4]; SCREEN_W]> {
        if y >= NDS_SCREEN_HEIGHT || self.sw_color_666a5.len() < SCREEN_W * SCREEN_H {
            return None;
        }
        let start = (y as usize) * SCREEN_W;
        self.sw_color_666a5[start..start + SCREEN_W].try_into().ok()
    }

    /// Exports the software 3D framebuffer as `256 × 192` RGBA8888 bytes (for CLI & PSNR checks).
    pub fn software_rgba8888(&self) -> Vec<u8> {
        let mut out = vec![0u8; SCREEN_W * SCREEN_H * 4];
        for (i, px) in self.sw_color_666a5.iter().enumerate() {
            out[i * 4] = (px[0] << 2) | (px[0] >> 4);
            out[i * 4 + 1] = (px[1] << 2) | (px[1] >> 4);
            out[i * 4 + 2] = (px[2] << 2) | (px[2] >> 4);
            out[i * 4 + 3] = (px[3] << 3) | (px[3] >> 2);
        }
        out
    }
}

#[inline]
fn sign_extend_10(v: u32) -> i32 {
    ((v << 22) as i32) >> 22
}

#[inline]
fn unpack_rgb555_5(raw: u32) -> [u8; 3] {
    [
        (raw & 0x1F) as u8,
        ((raw >> 5) & 0x1F) as u8,
        ((raw >> 10) & 0x1F) as u8,
    ]
}

#[inline]
fn unpack_clear_or_fog_color(raw: u32) -> [f32; 4] {
    [
        (raw & 0x1F) as f32 / 31.0,
        ((raw >> 5) & 0x1F) as f32 / 31.0,
        ((raw >> 10) & 0x1F) as f32 / 31.0,
        ((raw >> 16) & 0x1F) as f32 / 31.0,
    ]
}

#[inline]
fn rgb555_to_vec4(c: u16, a: f32) -> [f32; 4] {
    [
        (c & 0x1F) as f32 / 31.0,
        ((c >> 5) & 0x1F) as f32 / 31.0,
        ((c >> 10) & 0x1F) as f32 / 31.0,
        a,
    ]
}

#[inline]
fn write_vec4_f32(dst: &mut [u8], v: [f32; 4]) {
    dst[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
    dst[4..8].copy_from_slice(&v[1].to_bits().to_le_bytes());
    dst[8..12].copy_from_slice(&v[2].to_bits().to_le_bytes());
    dst[12..16].copy_from_slice(&v[3].to_bits().to_le_bytes());
}

#[inline]
fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_bits().to_le_bytes());
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

#[inline]
fn tighten_span(w_row: f32, dw_dx: f32, lo: &mut i32, hi: &mut i32) -> bool {
    if dw_dx > 0.0 {
        if w_row < 0.0 {
            let bound = (-w_row / dw_dx).floor() as i32;
            if bound > *lo {
                *lo = bound;
            }
        }
    } else if dw_dx < 0.0 {
        if w_row < 0.0 {
            return false;
        }
        let bound = (-w_row / dw_dx).ceil() as i32;
        if bound < *hi {
            *hi = bound;
        }
    } else if w_row < 0.0 {
        return false;
    }
    *lo <= *hi
}

#[inline]
fn sample_coord(c: i32, size: i32, repeat: bool, flip: bool) -> usize {
    if !repeat {
        return c.clamp(0, size - 1) as usize;
    }
    let mask = size - 1;
    let wrapped = c & mask;
    if flip && ((c & size) != 0) {
        (mask - wrapped) as usize
    } else {
        wrapped as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram::bank;
    use wasmulator_core_api::GpuCommandOpcode;

    #[test]
    fn gx3d_matrix_lighting_texture_decode_wgp1_emission_and_software_raster() {
        let mut vram = NdsVram::new();
        // Map Bank A -> 3D Texture Slot 0, Bank B -> 3D Texture Slot 1 (for 4x4 aux), Bank E -> TexPal
        vram.write_vramcnt(bank::A, 0x80 | 0x03); // Slot 0
        vram.write_vramcnt(bank::B, 0x80 | 0x03 | (1 << 3)); // Slot 1
        vram.write_vramcnt(bank::E, 0x80 | 0x03); // TexPal 0..3

        // Write an 8x8 Direct-Color 16bpp texture at offset 0 (opaque green 0x83E0)
        {
            let bank_a = vram.bank_slice_mut(bank::A);
            for i in 0..64 {
                let le = 0x83E0u16.to_le_bytes();
                bank_a[i * 2] = le[0];
                bank_a[i * 2 + 1] = le[1];
            }
        }
        // Also test 4×4 compressed texture decode (Format 5) at offset 0x1000
        {
            let bank_a = vram.bank_slice_mut(bank::A);
            // 4 blocks (8x8 = 2x2 blocks of 4x4): all texels code = 2 (c2 or interpolated)
            for b in 0..4 {
                bank_a[0x1000 + b * 4..0x1000 + b * 4 + 4]
                    .copy_from_slice(&0xAAAA_AAAAu32.to_le_bytes());
            }
            let bank_b = vram.bank_slice_mut(bank::B);
            // Aux index for 0x1000 is at Slot 1 + (0x1000 >> 1) = 0x800: mode=1 (50/50 lerp), pal offset 0
            for b in 0..4 {
                let aux = 1u16 << 14;
                bank_b[0x800 + b * 2..0x800 + b * 2 + 2].copy_from_slice(&aux.to_le_bytes());
            }
            let bank_e = vram.bank_slice_mut(bank::E);
            // c0 = red (0x001F), c1 = blue (0x7C00)
            bank_e[0..2].copy_from_slice(&0x001Fu16.to_le_bytes());
            bank_e[2..4].copy_from_slice(&0x7C00u16.to_le_bytes());
        }
        let mut rgba_4x4 = Vec::new();
        let tex_param_4x4 = (5 << 26) | (0x1000 >> 3); // 8x8 Format 5 at 0x1000
        let meta_4x4 = decode_nds_texture(&vram, tex_param_4x4, 0, &mut rgba_4x4).unwrap();
        assert_eq!((meta_4x4.width, meta_4x4.height), (8, 8));
        // Code 2 in mode 1 is 50/50 red + blue -> purple!
        assert!(rgba_4x4[0] > 100 && rgba_4x4[1] == 0 && rgba_4x4[2] > 100 && rgba_4x4[3] == 255);

        let mut gx = NdsGx3d::new();
        gx.disp3dcnt = 0x000D; // Textures + AlphaTest + AlphaBlend
        gx.clear_color = 0x001F_0000; // opaque black clear
        gx.toon_table[31] = 0x7FFF;
        gx.edge_colors[0] = 0x001F;

        // Test matrix stack + translation + POS_TEST
        gx.submit_cmd(0x10, &[0]); // Projection = Identity
        gx.submit_cmd(0x15, &[]);
        gx.submit_cmd(0x10, &[2]); // Pos+Vec = Identity
        gx.submit_cmd(0x15, &[]);
        gx.submit_cmd(0x11, &[]); // Push
        gx.submit_cmd(0x1C, &[0x0800, 0, 0]); // Translate X by +0.5
        gx.submit_cmd(0x71, &[0, 0]); // POS_TEST(0, 0, 0) -> X = +0.5 (0x0800)
        assert_eq!(gx.pos_result[0], 0x0800);
        gx.submit_cmd(0x12, &[1]); // Pop -> back to identity

        // Test BOX_TEST inside view frustum
        gx.submit_cmd(0x70, &[0, 0, 0x0800_0800]);
        assert!(gx.box_test_inside);
        assert_ne!(gx.read_gxstat() & (1 << 1), 0);

        // Configure lighting (Light 0 pointing -Z, white diffuse) & evaluate NORMAL (+Z)
        gx.submit_cmd(0x32, &[(((-512i32) & 0x3FF) as u32) << 20]); // Light 0 dir = (0, 0, -1)
        gx.submit_cmd(0x33, &[0x7FFF]); // White light 0
        gx.submit_cmd(0x30, &[0x7FFF]); // White diffuse
                                        // POLYGON_ATTR: light 0 on, front+back visible (bits 6|7), alpha=31, poly_id=5
        gx.submit_cmd(0x29, &[(5 << 24) | (31 << 16) | (3 << 6) | 1]);
        // Direct color 8x8 texture at offset 0 (Format 7)
        gx.submit_cmd(0x2A, &[7 << 26]);
        gx.submit_cmd(0x60, &[(191 << 24) | (255 << 16)]); // Viewport 0,0..255,191

        // Emit a centered green textured triangle covering (128, 96)
        gx.submit_cmd(0x40, &[0]); // BEGIN_VTXS Triangles
        gx.submit_cmd(0x21, &[(511 & 0x3FF) << 20]); // Normal +Z -> lit white
        assert_eq!(gx.cur_color, [31, 31, 31]);
        gx.submit_cmd(0x22, &[0]);
        gx.submit_cmd(
            0x23,
            &[
                ((-2048i16 as u16) as u32) | (((-2048i16 as u16) as u32) << 16),
                0,
            ],
        );
        gx.submit_cmd(0x22, &[8 << 4]);
        gx.submit_cmd(
            0x23,
            &[
                ((2048i16 as u16) as u32) | (((-2048i16 as u16) as u32) << 16),
                0,
            ],
        );
        gx.submit_cmd(0x22, &[(8 << 4) << 16]);
        gx.submit_cmd(0x23, &[(((2048i16 as u16) as u32) << 16), 0]);
        gx.submit_cmd(0x41, &[]); // END_VTXS

        // SWAP_BUFFERS with W-buffering enabled
        gx.submit_cmd(0x50, &[0x02]);
        gx.commit_swap_buffers();
        assert_eq!(gx.active_vertex_count(), 3);
        assert_eq!(gx.active_triangle_count(), 1);
        assert!(gx.active_w_buffer);

        // Emit WGP1 stream with Virtual RTT DISPCAPCNT capture (bank 2) at 2x internal scale
        let mut enc = Wgp1Encoder::with_capacity(4096);
        let cap = DispCapRequest {
            active: true,
            bank: 2,
            width: 256,
            height: 192,
            ..DispCapRequest::default()
        };
        gx.emit_gpu_commands(&mut enc, &vram, 2, Some(cap), 0);

        let ops: Vec<GpuCommandOpcode> = enc.iter().map(|c| c.opcode).collect();
        assert_eq!(
            ops,
            vec![
                GpuCommandOpcode::BeginPass,
                GpuCommandOpcode::BindPipeline,
                GpuCommandOpcode::SetViewport,
                GpuCommandOpcode::SetScissor,
                GpuCommandOpcode::SetUniforms,
                GpuCommandOpcode::SetUniforms,
                GpuCommandOpcode::UploadVertices,
                GpuCommandOpcode::UploadIndices,
                GpuCommandOpcode::UploadTexture,
                GpuCommandOpcode::BindTexture,
                GpuCommandOpcode::DrawIndexed,
                GpuCommandOpcode::EndPass,
                GpuCommandOpcode::CaptureVirtualRtt,
            ]
        );

        // Verify locked payload sizes & native 1× viewport/scissor + 256× W-depth scale
        for cmd in enc.iter() {
            match cmd.opcode {
                GpuCommandOpcode::SetViewport => {
                    let f = |i: usize| {
                        f32::from_bits(u32::from_le_bytes(
                            cmd.payload[i..i + 4].try_into().unwrap(),
                        ))
                    };
                    // Native 1× (256×192) even when internal_scale == 2 (host scales by internal_scale)
                    assert_eq!((f(0), f(4), f(8), f(12)), (0.0, 0.0, 256.0, 192.0));
                }
                GpuCommandOpcode::SetScissor => {
                    let u = |i: usize| u16::from_le_bytes([cmd.payload[i], cmd.payload[i + 1]]);
                    assert_eq!((u(0), u(2), u(4), u(6)), (0, 0, 256, 192));
                }
                GpuCommandOpcode::SetUniforms => {
                    let slot = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
                    let data_len =
                        u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap()) as usize;
                    if slot == 0 {
                        assert_eq!(data_len, SHADER_NDS_3D_UNIFORM_SLOT0_BYTES);
                    } else if slot == 1 {
                        assert_eq!(data_len, SHADER_NDS_3D_UNIFORM_SLOT1_BYTES);
                    }
                }
                GpuCommandOpcode::UploadVertices => {
                    let stride = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                    let count = u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap());
                    assert_eq!(stride, 48);
                    assert_eq!(count, 3);
                    assert_eq!(cmd.payload.len(), 8 + 3 * 48);
                    // Verify vertex 0 `attr[1]` (offset 8 + 44..48) == clip.w * 256.0 == 256.0
                    let w_depth =
                        f32::from_bits(u32::from_le_bytes(cmd.payload[52..56].try_into().unwrap()));
                    assert!((w_depth - 256.0).abs() < 1e-4);
                }
                GpuCommandOpcode::UploadIndices => {
                    let fmt = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                    let count = u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap());
                    assert_eq!(fmt, INDEX_FORMAT_U16);
                    assert_eq!(count, 3);
                    assert_eq!(cmd.payload.len(), 8 + 6);
                }
                _ => {}
            }
        }

        // Second emit without VRAM changes skips UploadTexture (64-bit hash dedup!)
        gx.emit_gpu_commands(&mut enc, &vram, 2, None, 0);
        assert!(!enc
            .iter()
            .any(|c| c.opcode == GpuCommandOpcode::UploadTexture));
        assert!(enc
            .iter()
            .any(|c| c.opcode == GpuCommandOpcode::BindTexture));

        // Verify GpuCommandBuffer directly produces deterministic WGP1 bytes
        let mut direct_buf = GpuCommandBuffer::with_capacity(4096);
        gx.reset_host_texture_cache();
        gx.emit_gpu_commands(&mut direct_buf, &vram, 2, None, 0);
        assert!(direct_buf
            .iter()
            .any(|c| c.opcode == GpuCommandOpcode::UploadVertices));
        assert!(direct_buf
            .iter()
            .any(|c| c.opcode == GpuCommandOpcode::UploadIndices));

        // Passing target_display_id = 1 routes BeginPass.render_target_id to Display 1 (Bottom).
        gx.reset_host_texture_cache();
        gx.emit_gpu_commands(&mut direct_buf, &vram, 2, None, 1);
        let begin_bot = direct_buf
            .iter()
            .find(|c| c.opcode == GpuCommandOpcode::BeginPass)
            .expect("missing BeginPass");
        assert_eq!(
            u32::from_le_bytes(begin_bot.payload[0..4].try_into().unwrap()),
            1
        );

        // Software 3D rasterizer renders visible green pixels inside the triangle!
        gx.render_software_3d(&vram);
        let center_line = gx.software_scanline(96).unwrap();
        let px = center_line[128];
        assert!(px[1] > 50 && px[0] == 0 && px[2] == 0 && px[3] == 31);

        // Serde SaveState round-trip
        let encoded = postcard::to_allocvec(&gx).unwrap();
        let mut decoded: NdsGx3d = postcard::from_bytes(&encoded).unwrap();
        decoded.ensure_scratch_buffers();
        assert_eq!(decoded.active_triangle_count(), 1);
        assert_eq!(decoded.disp3dcnt, gx.disp3dcnt);
        assert!(decoded.active_w_buffer);
    }

    #[test]
    fn emit_gpu_commands_skips_empty_transparent_but_keeps_opaque_clear_and_dispcap() {
        let vram = NdsVram::new();
        let mut gx = NdsGx3d::new();
        let mut buf = GpuCommandBuffer::with_capacity(1024);

        // 1. 0 active triangles + clear_alpha == 0 + no dispcap -> skip WGP1 emission!
        gx.clear_color = 0x0000_0000; // alpha = 0
        gx.emit_gpu_commands(&mut buf, &vram, 1, None, 1);
        assert!(buf.is_empty());
        assert_eq!(buf.command_count(), 0);

        // 2. 0 active triangles + clear_alpha == 31 (DQ4 Save Menu pattern) -> MUST emit WGP1!
        gx.clear_color = 0x001F_0000; // alpha = 31 (opaque black)
        gx.emit_gpu_commands(&mut buf, &vram, 1, None, 1);
        assert!(!buf.is_empty());
        assert!(buf.iter().any(|c| c.opcode == GpuCommandOpcode::BeginPass));
        assert!(buf.iter().any(|c| c.opcode == GpuCommandOpcode::EndPass));

        // 3. 0 active triangles + clear_alpha == 0 + active DISPCAPCNT -> MUST emit WGP1 + CaptureVirtualRtt!
        gx.clear_color = 0x0000_0000;
        let cap = DispCapRequest {
            active: true,
            bank: 2,
            width: 256,
            height: 192,
            ..DispCapRequest::default()
        };
        gx.emit_gpu_commands(&mut buf, &vram, 1, Some(cap), 0);
        assert!(!buf.is_empty());
        assert!(buf
            .iter()
            .any(|c| c.opcode == GpuCommandOpcode::CaptureVirtualRtt));
    }

    #[test]
    fn software_3d_span_tightening_matches_exact_edge_coverage() {
        let vram = NdsVram::new();
        let mut gx = NdsGx3d::new();
        gx.clear_color = 0x0000_0000;
        gx.clear_depth = 0x7FFF;

        // Directly populate CW, CCW, thin diagonal, and partially-offscreen perspective triangles.
        gx.active_verts = vec![
            // Tri 0 (CCW, flat W, red)
            GxVertex {
                clip: [-2048, -2048, 0, 4096],
                color: [31, 0, 0],
                uv: [0, 0],
            },
            GxVertex {
                clip: [2048, -2048, 0, 4096],
                color: [31, 0, 0],
                uv: [0, 0],
            },
            GxVertex {
                clip: [0, 2048, 0, 4096],
                color: [31, 0, 0],
                uv: [0, 0],
            },
            // Tri 1 (CW winding = negative screen area, varying W, green)
            GxVertex {
                clip: [0, 2048, -1024, 2048],
                color: [0, 31, 0],
                uv: [0, 0],
            },
            GxVertex {
                clip: [6144, 0, 0, 6144],
                color: [0, 31, 0],
                uv: [0, 0],
            },
            GxVertex {
                clip: [1024, -4096, 1024, 4096],
                color: [0, 31, 0],
                uv: [0, 0],
            },
            // Tri 2 (thin diagonal partially offscreen left/top, blue)
            GxVertex {
                clip: [-5000, 5000, 0, 4096],
                color: [0, 0, 31],
                uv: [0, 0],
            },
            GxVertex {
                clip: [1024, -1024, 0, 4096],
                color: [0, 0, 31],
                uv: [0, 0],
            },
            GxVertex {
                clip: [1152, -1024, 0, 4096],
                color: [0, 0, 31],
                uv: [0, 0],
            },
        ];
        gx.active_tris = vec![
            GxTriangle {
                v: [0, 1, 2],
                poly_attr: (31 << 16) | (3 << 6),
                tex_param: 0,
                pltt_base: 0,
                viewport: [0, 0, 255, 191],
            },
            GxTriangle {
                v: [3, 4, 5],
                poly_attr: (31 << 16) | (3 << 6),
                tex_param: 0,
                pltt_base: 0,
                viewport: [0, 0, 255, 191],
            },
            GxTriangle {
                v: [6, 7, 8],
                poly_attr: (31 << 16) | (3 << 6),
                tex_param: 0,
                pltt_base: 0,
                viewport: [0, 0, 255, 191],
            },
        ];

        gx.render_software_3d(&vram);

        // Verify all 3 triangles rasterized visible pixels (red, green, and blue diagonal)!
        let mut saw_red = 0usize;
        let mut saw_green = 0usize;
        let mut saw_blue = 0usize;
        for y in 0..NDS_SCREEN_HEIGHT {
            for &px in gx.software_scanline(y).unwrap() {
                if px[3] == 31 {
                    if px[0] > 50 && px[1] == 0 && px[2] == 0 {
                        saw_red += 1;
                    } else if px[1] > 50 && px[0] == 0 && px[2] == 0 {
                        saw_green += 1;
                    } else if px[2] > 50 && px[0] == 0 && px[1] == 0 {
                        saw_blue += 1;
                    }
                }
            }
        }
        assert!(saw_red > 2000, "expected CCW red triangle, got {saw_red}");
        assert!(
            saw_green > 500,
            "expected CW perspective green triangle, got {saw_green}"
        );
        assert!(
            saw_blue > 100,
            "expected clipped thin diagonal blue triangle, got {saw_blue}"
        );
    }

    #[test]
    fn commit_swap_buffers_mid_primitive_resets_state_without_panic() {
        let mut gx = NdsGx3d::new();
        // Front + back visible, opaque
        gx.submit_cmd(0x29, &[(31 << 16) | (3 << 6)]);

        let emit_vtx = |gx: &mut NdsGx3d, x: i16, y: i16| {
            let xy = (x as u16 as u32) | ((y as u16 as u32) << 16);
            gx.submit_cmd(0x23, &[xy, 0]);
        };

        // 1. Mid-quad swap: emit 1 full quad + 3 vertices of a second quad (leaving in_prim=true,
        //    prim_vtx_count=3, and stale indices [4, 5, 6] > 0), then SWAP_BUFFERS + commit.
        gx.submit_cmd(0x40, &[1]); // BEGIN_VTXS Separate Quads
        for i in 0..7i16 {
            emit_vtx(&mut gx, i * 64, (i & 1) * 64);
        }
        assert!(gx.in_prim);
        assert_eq!(gx.prim_vtx_count, 3);
        assert_eq!(gx.staging_vertex_count(), 7);
        assert_eq!(gx.staging_triangle_count(), 2);

        gx.submit_cmd(0x50, &[0]); // SWAP_BUFFERS mid-quad
        gx.commit_swap_buffers();

        assert!(!gx.in_prim);
        assert_eq!(gx.prim_vtx_count, 0);
        assert!(!gx.prim_strip_parity);
        assert_eq!(gx.staging_vertex_count(), 0);
        assert_eq!(gx.staging_triangle_count(), 0);
        assert_eq!(gx.active_vertex_count(), 7);
        assert_eq!(gx.active_triangle_count(), 2);

        // Submitting a vertex right after swap (without BEGIN_VTXS) must NOT panic or index stale verts.
        emit_vtx(&mut gx, 128, 128);
        assert_eq!(gx.staging_vertex_count(), 0);
        assert_eq!(gx.staging_triangle_count(), 0);

        // 2. Mid-triangle-strip swap: emit 3 vertices so prim_strip_parity == true, then swap.
        gx.submit_cmd(0x40, &[2]); // BEGIN_VTXS Triangle Strip
        emit_vtx(&mut gx, -1024, -1024);
        emit_vtx(&mut gx, 1024, -1024);
        emit_vtx(&mut gx, 0, 1024);
        assert!(gx.in_prim);
        assert_eq!(gx.prim_vtx_count, 3);
        assert!(gx.prim_strip_parity);
        assert_eq!(gx.staging_triangle_count(), 1);

        gx.submit_cmd(0x50, &[0]); // SWAP_BUFFERS mid-strip
        gx.commit_swap_buffers();

        assert!(!gx.in_prim);
        assert_eq!(gx.prim_vtx_count, 0);
        assert!(!gx.prim_strip_parity);
        assert_eq!(gx.staging_vertex_count(), 0);
        assert_eq!(gx.staging_triangle_count(), 0);

        // Post-swap stray vertex + fresh strip must both succeed cleanly without panic.
        emit_vtx(&mut gx, 512, 512);
        assert_eq!(gx.staging_vertex_count(), 0);

        gx.submit_cmd(0x40, &[2]); // New Triangle Strip
        emit_vtx(&mut gx, -512, -512);
        emit_vtx(&mut gx, 512, -512);
        emit_vtx(&mut gx, 0, 512);
        assert_eq!(gx.staging_vertex_count(), 3);
        assert_eq!(gx.staging_triangle_count(), 1);
    }

    #[test]
    fn push_triangle_ignores_out_of_bounds_vertex_indices() {
        let mut gx = NdsGx3d::new();
        gx.cur_poly_attr = (31 << 16) | (3 << 6);

        // Empty staging_verts: must ignore silently without panicking.
        gx.push_triangle(0, 1, 2);
        gx.push_triangle(260, 261, 262);
        assert_eq!(gx.staging_triangle_count(), 0);

        // Single staging vertex (reproducing `len is 1 but index is 260`): every OOB position is safe.
        gx.staging_verts.push(GxVertex {
            clip: [0, 0, 0, 4096],
            color: [31, 31, 31],
            uv: [0, 0],
        });
        gx.push_triangle(260, 0, 0);
        gx.push_triangle(0, 260, 0);
        gx.push_triangle(0, 0, 260);
        gx.push_triangle(u16::MAX, 0, 0);
        assert_eq!(gx.staging_triangle_count(), 0);

        // Valid in-bounds indices push normally.
        gx.staging_verts.push(GxVertex {
            clip: [2048, 0, 0, 4096],
            color: [31, 31, 31],
            uv: [0, 0],
        });
        gx.staging_verts.push(GxVertex {
            clip: [0, 2048, 0, 4096],
            color: [31, 31, 31],
            uv: [0, 0],
        });
        gx.push_triangle(0, 1, 2);
        assert_eq!(gx.staging_triangle_count(), 1);
    }

    #[test]
    fn gxstat_bit27_busy_tracks_swap_pending_lifecycle() {
        const GXSTAT_BUSY_BIT: u32 = 1 << 27;

        let mut gx = NdsGx3d::new();
        assert!(!gx.swap_pending);
        assert_eq!(gx.read_gxstat() & GXSTAT_BUSY_BIT, 0);
        assert_eq!(gx.read_mmio32(0x600) & GXSTAT_BUSY_BIT, 0);

        // SWAP_BUFFERS (0x50) sets swap_pending and exposes GXSTAT bit 27 = 1.
        gx.submit_cmd(0x50, &[0]);
        assert!(gx.swap_pending);
        assert_eq!(gx.read_gxstat() & GXSTAT_BUSY_BIT, GXSTAT_BUSY_BIT);
        assert_eq!(gx.read_mmio32(0x600) & GXSTAT_BUSY_BIT, GXSTAT_BUSY_BIT);

        // VBlank commit_swap_buffers() clears swap_pending and GXSTAT bit 27 back to 0.
        gx.commit_swap_buffers();
        assert!(!gx.swap_pending);
        assert_eq!(gx.read_gxstat() & GXSTAT_BUSY_BIT, 0);
        assert_eq!(gx.read_mmio32(0x600) & GXSTAT_BUSY_BIT, 0);

        // Redundant commit when no swap is pending keeps bit 27 cleared.
        gx.commit_swap_buffers();
        assert_eq!(gx.read_gxstat() & GXSTAT_BUSY_BIT, 0);
    }
}
