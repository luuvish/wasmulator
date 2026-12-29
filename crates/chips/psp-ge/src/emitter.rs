// SPDX-License-Identifier: MIT
//! Locked `WGP1` v1 `SHADER_PSP_GU` (`ShaderPipelineId::PspGu = 2`) command emitter,
//! exact 64-byte vertex & 128-byte Uniform Slot 0 encoders, and Virtual EDRAM RTT tracker
//! (`render_target_id = 0` primary `480×272` display, `1..=8` Virtual EDRAM RTTs).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{GpuCommandBuffer, ShaderPipelineId};

use crate::regs::{
    normalize_edram_or_ram_addr, BlendOp, ColorTestFunc, CompareFunc, FrameBufferPixelFormat,
    GeState, StencilOp, MAX_VIRTUAL_RTTS, PSP_EDRAM_BASE, PSP_SCREEN_HEIGHT, PSP_SCREEN_WIDTH,
};
use crate::texture::{TextureCache, TEX_FORMAT_RGBA8888};

/// Locked `SHADER_PSP_GU` vertex stride in bytes (`16 × f32 LE = 64 bytes`).
pub const SHADER_PSP_GU_VERTEX_STRIDE: u16 = 64;
/// Locked `SHADER_PSP_GU` Uniform Slot 0 payload length (`128 bytes LE`).
pub const SHADER_PSP_GU_UNIFORM_SLOT0_BYTES: usize = 128;
/// Locked `DrawIndexed`/`DrawArrays` topology code for Triangle List.
pub const TOPOLOGY_TRIANGLE_LIST: u32 = 3;
/// Locked `UploadIndices` format code for 16-bit unsigned indices.
pub const INDEX_FORMAT_U16: u16 = 0;
/// Locked `UploadIndices` format code for 32-bit unsigned indices.
pub const INDEX_FORMAT_U32: u16 = 1;
/// `CaptureVirtualRtt` flag bit opting into non-blocking 1-frame-delayed async CPU readback.
pub const CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK: u16 = 0x0100;

/// Hard safe per-frame vertex cap (~32 MiB vertex payload max) to prevent WASM OOM.
pub const MAX_FRAME_VERTICES: usize = 524_288;
/// Hard safe per-frame index cap (~6 MiB index payload max) to prevent WASM OOM.
pub const MAX_FRAME_INDICES: usize = 1_572_864;
/// Hard safe per-frame draw batch cap to prevent WASM OOM.
pub const MAX_FRAME_BATCHES: usize = 4_096;
/// Hard safe per-frame pass-clear cap to prevent unbounded clear accumulation.
pub const MAX_FRAME_PASS_CLEARS: usize = 256;

/// Locked `SHADER_PSP_GU` vertex `attr[0]` bitfield layout (exact `f32 <= 2^22`).
pub mod attr_bits {
    pub const TEXTURED: u32 = 1 << 0;
    pub const TEX_FUNC_SHIFT: u32 = 1;
    pub const TEX_FUNC_MASK: u32 = 0b111 << 1;
    pub const TEX_ALPHA: u32 = 1 << 4;
    pub const TEX_COLOR_DOUBLE: u32 = 1 << 5;
    pub const FOG_ENABLE: u32 = 1 << 6;
    pub const ALPHA_TEST_ENABLE: u32 = 1 << 7;
    pub const ALPHA_FUNC_SHIFT: u32 = 8;
    pub const ALPHA_FUNC_MASK: u32 = 0b111 << 8;
    pub const COLOR_TEST_ENABLE: u32 = 1 << 11;
    pub const COLOR_FUNC_SHIFT: u32 = 12;
    pub const COLOR_FUNC_MASK: u32 = 0b11 << 12;
    pub const THROUGH_MODE: u32 = 1 << 14;
    pub const SEPARATE_SPECULAR: u32 = 1 << 15;
    pub const CLAMP_U: u32 = 1 << 16;
    pub const CLAMP_V: u32 = 1 << 17;
    pub const NEAREST_FILTER: u32 = 1 << 18;
}

/// Locked `SHADER_PSP_GU` Uniform Slot 0 `gu_flags` bitfield (`bytes 0..4`).
pub mod gu_flags {
    pub const TEX: u32 = 1 << 0;
    pub const LIGHT: u32 = 1 << 1;
    pub const FOG: u32 = 1 << 2;
    pub const ALPHA_TEST: u32 = 1 << 3;
    pub const ALPHA_BLEND: u32 = 1 << 4;
    pub const DEPTH_TEST: u32 = 1 << 5;
    pub const COLOR_TEST: u32 = 1 << 6;
    pub const STENCIL_TEST: u32 = 1 << 7;
    pub const CLEAR_MODE: u32 = 1 << 8;
}

/// Clamps PSP 3D internal resolution scale to the official `1..=4` range.
#[inline]
pub const fn clamp_internal_scale(scale: u8) -> u8 {
    if scale < 1 {
        1
    } else if scale > 4 {
        4
    } else {
        scale
    }
}

/// Packs all locked `SHADER_PSP_GU` vertex `attr[0]` flags into an exact integer-valued `f32`
/// (`<= 2^19 < 2^22`, zero precision loss).
#[inline]
#[allow(clippy::too_many_arguments)]
pub const fn pack_psp_gu_attr0(
    textured: bool,
    tex_func: u8,
    tex_alpha: bool,
    tex_color_double: bool,
    fog_enable: bool,
    alpha_test_enable: bool,
    alpha_func: u8,
    color_test_enable: bool,
    color_func: u8,
    through_mode: bool,
    separate_specular: bool,
    clamp_u: bool,
    clamp_v: bool,
    nearest_filter: bool,
) -> f32 {
    let bits: u32 = (if textured { attr_bits::TEXTURED } else { 0 })
        | (((tex_func as u32) & 0x7) << attr_bits::TEX_FUNC_SHIFT)
        | (if tex_alpha { attr_bits::TEX_ALPHA } else { 0 })
        | (if tex_color_double {
            attr_bits::TEX_COLOR_DOUBLE
        } else {
            0
        })
        | (if fog_enable { attr_bits::FOG_ENABLE } else { 0 })
        | (if alpha_test_enable {
            attr_bits::ALPHA_TEST_ENABLE
        } else {
            0
        })
        | (((alpha_func as u32) & 0x7) << attr_bits::ALPHA_FUNC_SHIFT)
        | (if color_test_enable {
            attr_bits::COLOR_TEST_ENABLE
        } else {
            0
        })
        | (((color_func as u32) & 0x3) << attr_bits::COLOR_FUNC_SHIFT)
        | (if through_mode {
            attr_bits::THROUGH_MODE
        } else {
            0
        })
        | (if separate_specular {
            attr_bits::SEPARATE_SPECULAR
        } else {
            0
        })
        | (if clamp_u { attr_bits::CLAMP_U } else { 0 })
        | (if clamp_v { attr_bits::CLAMP_V } else { 0 })
        | (if nearest_filter {
            attr_bits::NEAREST_FILTER
        } else {
            0
        });
    bits as f32
}

/// Builds the locked `attr[0]` value directly from active `GeState` and `through_mode`.
#[inline]
pub const fn pack_attr0_from_state(state: &GeState, through_mode: bool) -> f32 {
    let textured = state.texture_enable && !state.clear_mode;
    let fog = state.fog_enable && !through_mode && !state.clear_mode;
    let alpha_test = state.alpha_test_enable && !state.clear_mode;
    let color_test = state.color_test_enable && !state.clear_mode;
    let sep_spec =
        state.lighting_enable && state.separate_specular && !through_mode && !state.clear_mode;
    pack_psp_gu_attr0(
        textured,
        state.tex_func as u8,
        state.tex_alpha_enable,
        state.tex_color_double,
        fog,
        alpha_test,
        state.alpha_test_func as u8,
        color_test,
        state.color_test_func as u8,
        through_mode,
        sep_spec,
        state.tex_clamp_u,
        state.tex_clamp_v,
        state.is_nearest_filter(),
    )
}

/// Unpacks `attr[0]` back into its exact `u32` bitfield.
#[inline]
pub fn unpack_psp_gu_attr0(attr0: f32) -> u32 {
    if attr0 <= 0.0 || !attr0.is_finite() {
        0
    } else {
        (attr0 + 0.5).floor() as u32
    }
}

/// One locked 64-byte (`16 × f32 LE`) `SHADER_PSP_GU` vertex.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PspGuVertex {
    /// `0..16`: OpenGL-style clip-space coordinates (`x,y ∈ [-w,w]`, `z ∈ [-w,w]`, `w > 0`).
    pub clip_pos: [f32; 4],
    /// `16..32`: Primary diffuse RGBA in `[0, 1]`.
    pub color: [f32; 4],
    /// `32..48`: `rgb` = separate specular `[0, 1]`, `w` = fog eye-space depth `fog_z`.
    pub specular: [f32; 4],
    /// `48..56`: Normalized texture coordinates `(u, v)`.
    pub uv: [f32; 2],
    /// `56..64`: `attr[0]` = packed u32 flags as exact f32 (`<= 2^22`), `attr[1]` = reserved `0.0`.
    pub attr: [f32; 2],
}

impl PspGuVertex {
    /// Appends this vertex as exactly 64 little-endian bytes (`16 × f32 LE`).
    #[inline]
    pub fn write_le_bytes(&self, out: &mut Vec<u8>) {
        for &v in &self.clip_pos {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.color {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.specular {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.uv {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.attr {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }

    /// Decodes one 64-byte little-endian `SHADER_PSP_GU` vertex slice.
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < SHADER_PSP_GU_VERTEX_STRIDE as usize {
            return None;
        }
        let read_f = |off: usize| -> f32 {
            f32::from_bits(u32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]))
        };
        Some(Self {
            clip_pos: [read_f(0), read_f(4), read_f(8), read_f(12)],
            color: [read_f(16), read_f(20), read_f(24), read_f(28)],
            specular: [read_f(32), read_f(36), read_f(40), read_f(44)],
            uv: [read_f(48), read_f(52)],
            attr: [read_f(56), read_f(60)],
        })
    }
}

/// Encodes the locked 128-byte little-endian `SHADER_PSP_GU` Uniform Slot 0 payload from `GeState`.
pub fn encode_uniform_slot0(
    state: &GeState,
    internal_scale: u8,
) -> [u8; SHADER_PSP_GU_UNIFORM_SLOT0_BYTES] {
    let mut out = [0u8; SHADER_PSP_GU_UNIFORM_SLOT0_BYTES];
    let scale = clamp_internal_scale(internal_scale) as u32;

    let flags: u32 = (if state.texture_enable {
        gu_flags::TEX
    } else {
        0
    }) | (if state.lighting_enable {
        gu_flags::LIGHT
    } else {
        0
    }) | (if state.fog_enable { gu_flags::FOG } else { 0 })
        | (if state.alpha_test_enable {
            gu_flags::ALPHA_TEST
        } else {
            0
        })
        | (if state.alpha_blend_enable {
            gu_flags::ALPHA_BLEND
        } else {
            0
        })
        | (if state.depth_test_enable {
            gu_flags::DEPTH_TEST
        } else {
            0
        })
        | (if state.color_test_enable {
            gu_flags::COLOR_TEST
        } else {
            0
        })
        | (if state.stencil_test_enable {
            gu_flags::STENCIL_TEST
        } else {
            0
        })
        | (if state.clear_mode {
            gu_flags::CLEAR_MODE
        } else {
            0
        });

    let alpha_params: u32 = (state.alpha_test_ref as u32)
        | ((state.alpha_test_mask as u32) << 8)
        | (((state.alpha_test_func as u32) & 0x7) << 16)
        | (scale << 24);

    let blend_op_packed: u32 = (state.blend_src_factor as u32 & 0x0F)
        | (((state.blend_dst_factor as u32) & 0x0F) << 4)
        | (((state.blend_op as u32) & 0x07) << 8);

    let stencil_ref_packed: u32 = (state.stencil_test_ref as u32)
        | ((state.stencil_test_mask as u32) << 8)
        | (((state.stencil_test_func as u32) & 0x07) << 16);

    // 0..16: u32 header fields
    out[0..4].copy_from_slice(&flags.to_le_bytes());
    out[4..8].copy_from_slice(&alpha_params.to_le_bytes());
    out[8..12].copy_from_slice(&(state.color_test_ref & 0x00FF_FFFF).to_le_bytes());
    out[12..16].copy_from_slice(&(state.color_test_mask & 0x00FF_FFFF).to_le_bytes());

    // 16..32: tex_env_color
    write_vec4(
        &mut out[16..32],
        [
            state.tex_env_color[0],
            state.tex_env_color[1],
            state.tex_env_color[2],
            1.0,
        ],
    );
    // 32..48: fog_color
    write_vec4(
        &mut out[32..48],
        [
            state.fog_color[0],
            state.fog_color[1],
            state.fog_color[2],
            1.0,
        ],
    );
    // 48..64: fog_params [fog_end, fog_dist, fog_enable (0/1), 0.0]
    write_vec4(
        &mut out[48..64],
        [
            state.fog_end,
            state.fog_dist,
            if state.fog_enable { 1.0 } else { 0.0 },
            0.0,
        ],
    );
    // 64..80: ambient_color
    write_vec4(&mut out[64..80], state.ambient_light);
    // 80..96: clear_color
    write_vec4(&mut out[80..96], state.last_clear_color);
    // 96..112: blend_fix_a [r, g, b, blend_op_packed as f32]
    write_vec4(
        &mut out[96..112],
        [
            state.blend_fix_a[0],
            state.blend_fix_a[1],
            state.blend_fix_a[2],
            blend_op_packed as f32,
        ],
    );
    // 112..128: blend_fix_b [r, g, b, stencil_ref_packed as f32]
    write_vec4(
        &mut out[112..128],
        [
            state.blend_fix_b[0],
            state.blend_fix_b[1],
            state.blend_fix_b[2],
            stencil_ref_packed as f32,
        ],
    );

    out
}

/// Decoded Uniform Slot 0 structure matching the 128-byte `SHADER_PSP_GU` contract.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DecodedUniformSlot0 {
    pub gu_flags: u32,
    pub alpha_ref: u8,
    pub alpha_mask: u8,
    pub alpha_func: CompareFunc,
    pub internal_scale: u8,
    pub color_test_ref: u32,
    pub color_test_mask: u32,
    pub tex_env_color: [f32; 4],
    pub fog_color: [f32; 4],
    pub fog_params: [f32; 4],
    pub ambient_color: [f32; 4],
    pub clear_color: [f32; 4],
    pub blend_fix_a: [f32; 4],
    pub blend_fix_b: [f32; 4],
}

impl DecodedUniformSlot0 {
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < SHADER_PSP_GU_UNIFORM_SLOT0_BYTES {
            return None;
        }
        let ru32 =
            |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let rf32 = |o: usize| f32::from_bits(ru32(o));
        let rvec4 = |o: usize| [rf32(o), rf32(o + 4), rf32(o + 8), rf32(o + 12)];
        let gu_flags = ru32(0);
        let alpha_params = ru32(4);
        Some(Self {
            gu_flags,
            alpha_ref: (alpha_params & 0xFF) as u8,
            alpha_mask: ((alpha_params >> 8) & 0xFF) as u8,
            alpha_func: CompareFunc::from_u8(((alpha_params >> 16) & 0x7) as u8),
            internal_scale: clamp_internal_scale(((alpha_params >> 24) & 0xFF) as u8),
            color_test_ref: ru32(8),
            color_test_mask: ru32(12),
            tex_env_color: rvec4(16),
            fog_color: rvec4(32),
            fog_params: rvec4(48),
            ambient_color: rvec4(64),
            clear_color: rvec4(80),
            blend_fix_a: rvec4(96),
            blend_fix_b: rvec4(112),
        })
    }
}

#[inline]
fn write_vec4(dst: &mut [u8], v: [f32; 4]) {
    dst[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
    dst[4..8].copy_from_slice(&v[1].to_bits().to_le_bytes());
    dst[8..12].copy_from_slice(&v[2].to_bits().to_le_bytes());
    dst[12..16].copy_from_slice(&v[3].to_bits().to_le_bytes());
}

/// Packs `[r, g, b, a]` in `[0.0, 1.0]` into little-endian `0xAABBGGRR` (`BeginPass::clear_rgba`).
#[inline]
pub fn pack_rgba_u32(rgba: [f32; 4]) -> u32 {
    let r = (rgba[0].clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (rgba[1].clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (rgba[2].clamp(0.0, 1.0) * 255.0).round() as u32;
    let a = (rgba[3].clamp(0.0, 1.0) * 255.0).round() as u32;
    r | (g << 8) | (b << 16) | (a << 24)
}

/// Active texture binding for a recorded draw batch.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum BatchTexture {
    #[default]
    None,
    /// Decoded texture stored in [`TextureCache`] keyed by 64-bit `xxhash64`.
    TextureHash(u64),
    /// Virtual EDRAM RTT texture (`rtt_id = 1..=8`) emitted via `BindVirtualRtt`.
    VirtualRtt(u32),
}

/// Per-batch snapshot of rasterizer state shared by both the `WGP1` emitter and SW3D rasterizer.
#[derive(Clone, Debug)]
pub struct DrawBatch {
    pub render_target_id: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub viewport: [f32; 4],
    pub depth_bounds: (f32, f32),
    pub scissor: [u16; 4],
    pub texture: BatchTexture,
    pub uniform_slot0: [u8; SHADER_PSP_GU_UNIFORM_SLOT0_BYTES],
    // Extended per-pixel raster state used by the SW3D reference rasterizer:
    pub clear_mode: bool,
    pub clear_color_enable: bool,
    pub clear_alpha_enable: bool,
    pub clear_depth_enable: bool,
    pub depth_test_enable: bool,
    pub depth_test_func: CompareFunc,
    pub depth_write_mask: bool,
    pub stencil_test_enable: bool,
    pub stencil_test_func: CompareFunc,
    pub stencil_test_ref: u8,
    pub stencil_test_mask: u8,
    pub stencil_sfail: StencilOp,
    pub stencil_zfail: StencilOp,
    pub stencil_zpass: StencilOp,
    pub alpha_blend_enable: bool,
    pub blend_op: BlendOp,
    pub blend_src_factor: u8,
    pub blend_dst_factor: u8,
    pub blend_fix_a: [f32; 3],
    pub blend_fix_b: [f32; 3],
    pub color_test_enable: bool,
    pub color_test_func: ColorTestFunc,
    pub color_test_ref: u32,
    pub color_test_mask: u32,
    pub logic_op_enable: bool,
    pub logic_op: u8,
    pub pixel_mask_rgb: u32,
    pub pixel_mask_alpha: u8,
}

/// Clear request recorded for a render pass (`BeginPass`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PassClearState {
    pub render_target_id: u32,
    pub before_batch: usize,
    pub clear_flags: u32,
    pub clear_rgba: u32,
    pub clear_depth: f32,
}

/// One frame's recorded draw batches & vertices shared between `WGP1` emission and SW3D.
#[derive(Clone, Debug, Default)]
pub struct GeFrame {
    pub vertices: Vec<PspGuVertex>,
    pub indices: Vec<u32>,
    pub batches: Vec<DrawBatch>,
    pub pass_clears: Vec<PassClearState>,
}

impl GeFrame {
    pub fn with_capacity(vtx_cap: usize, idx_cap: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(vtx_cap),
            indices: Vec::with_capacity(idx_cap),
            batches: Vec::with_capacity(64),
            pass_clears: Vec::with_capacity(8),
        }
    }

    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();
        self.pass_clears.clear();
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.batches.is_empty() && self.pass_clears.is_empty()
    }

    /// Returns `true` if any recorded pass clear or draw batch targets the primary display (`0`).
    #[inline]
    pub fn has_primary_pass(&self) -> bool {
        self.batches.iter().any(|b| b.render_target_id == 0)
            || self.pass_clears.iter().any(|c| c.render_target_id == 0)
    }

    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Returns `true` if `extra_verts` vertices, `extra_indices` indices, and one draw batch
    /// fit within the hard per-frame memory safety caps.
    #[inline]
    pub fn can_append(&self, extra_verts: usize, extra_indices: usize) -> bool {
        self.batches.len() < MAX_FRAME_BATCHES
            && self.vertices.len().saturating_add(extra_verts) <= MAX_FRAME_VERTICES
            && self.indices.len().saturating_add(extra_indices) <= MAX_FRAME_INDICES
    }

    /// Drops superseded pre-clear draws when a full-target clear overwrites the entire render
    /// target again within the same frame without presenting (e.g. GE stress benchmarks running
    /// tight clear+draw loops without VBlank waits).
    pub fn prune_superseded_before_full_clear(&mut self, rt_id: u32, clear_flags: u32) {
        if self.is_empty() {
            return;
        }
        // Never drop draws for a Virtual RTT already sampled as a texture earlier in this frame.
        if rt_id >= 1
            && self
                .batches
                .iter()
                .any(|b| b.texture == BatchTexture::VirtualRtt(rt_id))
        {
            return;
        }

        let clears_color = (clear_flags & 1) != 0;
        let clears_depth = (clear_flags & 2) != 0;
        let clears_stencil = (clear_flags & 4) != 0;
        if !clears_color {
            return;
        }
        let depth_covered = clears_depth
            || !self
                .batches
                .iter()
                .any(|b| b.render_target_id == rt_id && b.depth_test_enable);
        let stencil_covered = clears_stencil
            || !self
                .batches
                .iter()
                .any(|b| b.render_target_id == rt_id && b.stencil_test_enable);
        if !depth_covered || !stencil_covered {
            return;
        }

        let only_this_rt = self.batches.iter().all(|b| b.render_target_id == rt_id)
            && self.pass_clears.iter().all(|c| c.render_target_id == rt_id);
        if only_this_rt {
            self.clear();
        } else if self.pass_clears.len() >= MAX_FRAME_PASS_CLEARS {
            if let Some(pos) = self
                .pass_clears
                .iter()
                .position(|c| c.render_target_id == rt_id)
            {
                self.pass_clears.remove(pos);
            }
        }
    }

    /// Returns `true` if `rt_id` has a full color clear recorded in `pass_clears`.
    #[inline]
    pub fn has_color_clear_for(&self, rt_id: u32) -> bool {
        self.pass_clears
            .iter()
            .any(|c| c.render_target_id == rt_id && (c.clear_flags & 1) != 0)
    }

    /// Returns `true` if any batch or pass clear targets `rt_id`.
    #[inline]
    pub fn touches_target(&self, rt_id: u32) -> bool {
        self.batches.iter().any(|b| b.render_target_id == rt_id)
            || self.pass_clears.iter().any(|c| c.render_target_id == rt_id)
    }
}

/// One tracked Virtual EDRAM Render-To-Texture slot (`render_target_id = 1..=8`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualRttSlot {
    pub id: u32,
    pub fbp: u32,
    pub fbw: u16,
    pub width: u16,
    pub height: u16,
    pub psm: FrameBufferPixelFormat,
    pub active: bool,
    pub dirty: bool,
    pub readback_requested: bool,
    pub last_used_seq: u64,
}

impl VirtualRttSlot {
    const fn empty(id: u32) -> Self {
        Self {
            id,
            fbp: 0,
            fbw: 0,
            width: PSP_SCREEN_WIDTH,
            height: PSP_SCREEN_HEIGHT,
            psm: FrameBufferPixelFormat::Psm8888,
            active: false,
            dirty: false,
            readback_requested: false,
            last_used_seq: 0,
        }
    }
}

/// Tracks up to 8 Virtual EDRAM RTT targets (`render_target_id = 1..=8`) mapped from `FBP`
/// addresses, leaving `render_target_id = 0` for the primary `480×272` display framebuffer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualRttTracker {
    pub primary_fbp: u32,
    /// History of EDRAM addresses recently presented via `sceDisplaySetFrameBuf` (double/triple-buffer swap chain).
    #[serde(default)]
    pub known_display_fbps: [u32; 4],
    #[serde(default)]
    pub known_display_count: u8,
    slots: [VirtualRttSlot; MAX_VIRTUAL_RTTS],
    use_seq: u64,
}

impl Default for VirtualRttTracker {
    fn default() -> Self {
        Self::new(PSP_EDRAM_BASE)
    }
}

impl VirtualRttTracker {
    pub fn new(primary_fbp: u32) -> Self {
        let norm = normalize_edram_or_ram_addr(primary_fbp, true);
        Self {
            primary_fbp: norm,
            known_display_fbps: [norm, 0, 0, 0],
            known_display_count: 1,
            slots: [
                VirtualRttSlot::empty(1),
                VirtualRttSlot::empty(2),
                VirtualRttSlot::empty(3),
                VirtualRttSlot::empty(4),
                VirtualRttSlot::empty(5),
                VirtualRttSlot::empty(6),
                VirtualRttSlot::empty(7),
                VirtualRttSlot::empty(8),
            ],
            use_seq: 0,
        }
    }

    pub fn reset(&mut self, primary_fbp: u32) {
        *self = Self::new(primary_fbp);
    }

    #[inline]
    fn record_display_fbp(&mut self, norm: u32) {
        let count = (self.known_display_count as usize).min(self.known_display_fbps.len());
        if self.known_display_fbps[..count].contains(&norm) {
            return;
        }
        if count < self.known_display_fbps.len() {
            self.known_display_fbps[count] = norm;
            self.known_display_count = (count + 1) as u8;
        } else {
            self.known_display_fbps.rotate_left(1);
            self.known_display_fbps[3] = norm;
        }
    }

    #[inline]
    pub fn is_known_display_fbp(&self, fbp: u32) -> bool {
        let norm = normalize_edram_or_ram_addr(fbp, true);
        let count = (self.known_display_count as usize).min(self.known_display_fbps.len());
        self.known_display_fbps[..count].contains(&norm)
    }

    /// Allocates a spare Virtual RTT slot (`1..=8`) for a displaced `old_primary_fbp` that
    /// already received draws in the current frame, never colliding with `avoid_rtt_id`.
    fn alloc_displaced_primary_slot(
        &mut self,
        old_primary_fbp: u32,
        fbw: u16,
        psm: FrameBufferPixelFormat,
        avoid_rtt_id: Option<u32>,
    ) -> u32 {
        self.use_seq = self.use_seq.wrapping_add(1);
        let seq = self.use_seq;
        // Prefer first inactive slot (excluding `avoid_rtt_id`), else LRU slot (excluding `avoid_rtt_id`).
        let mut chosen = None;
        let mut oldest_seq = u64::MAX;
        for (i, s) in self.slots.iter().enumerate() {
            if Some(s.id) == avoid_rtt_id {
                continue;
            }
            if !s.active {
                chosen = Some(i);
                break;
            }
            if s.last_used_seq < oldest_seq {
                oldest_seq = s.last_used_seq;
                chosen = Some(i);
            }
        }
        let idx = chosen.unwrap_or(0);
        let slot = &mut self.slots[idx];
        slot.fbp = old_primary_fbp;
        slot.fbw = fbw.max(PSP_SCREEN_WIDTH);
        slot.width = PSP_SCREEN_WIDTH;
        slot.height = PSP_SCREEN_HEIGHT;
        slot.psm = psm;
        slot.active = true;
        slot.dirty = true;
        slot.readback_requested = false;
        slot.last_used_seq = seq;
        slot.id
    }

    /// Updates which EDRAM `FBP` address is treated as the primary display (`render_target_id = 0`).
    pub fn set_primary_fbp(&mut self, fbp: u32) {
        let norm = normalize_edram_or_ram_addr(fbp, true);
        self.record_display_fbp(self.primary_fbp);
        self.record_display_fbp(norm);
        self.primary_fbp = norm;
        for s in &mut self.slots {
            if s.active && s.fbp == norm {
                s.active = false;
                s.dirty = false;
                s.readback_requested = false;
            }
        }
    }

    /// Swaps `fbp` to primary display (`render_target_id = 0`) and remaps any already-recorded
    /// current-frame clears and draw batches targeting `fbp` from their temporary Virtual RTT slot
    /// (`1..=8`) to `0` (displacing any earlier `0` draws for the previous front buffer into a
    /// spare RTT slot so the two buffers never collide).
    pub fn swap_primary_fbp_and_remap(
        &mut self,
        fbp: u32,
        frame: &mut GeFrame,
        default_fbw: u16,
        default_psm: FrameBufferPixelFormat,
    ) {
        let new_norm = normalize_edram_or_ram_addr(fbp, true);
        let old_primary = self.primary_fbp;
        self.record_display_fbp(old_primary);
        self.record_display_fbp(new_norm);
        if new_norm == old_primary {
            return;
        }

        let old_rtt_id = self
            .slots
            .iter()
            .find(|s| s.active && s.fbp == new_norm)
            .map(|s| s.id);

        if frame.has_primary_pass() {
            let displaced_id = self.alloc_displaced_primary_slot(
                old_primary,
                default_fbw,
                default_psm,
                old_rtt_id,
            );
            for clear in &mut frame.pass_clears {
                if clear.render_target_id == 0 {
                    clear.render_target_id = displaced_id;
                }
            }
            for batch in &mut frame.batches {
                if batch.render_target_id == 0 {
                    batch.render_target_id = displaced_id;
                }
            }
        }

        self.primary_fbp = new_norm;
        if let Some(oid) = old_rtt_id {
            for s in &mut self.slots {
                if s.id == oid {
                    s.active = false;
                    s.dirty = false;
                    s.readback_requested = false;
                }
            }
            for clear in &mut frame.pass_clears {
                if clear.render_target_id == oid {
                    clear.render_target_id = 0;
                }
            }
            for batch in &mut frame.batches {
                if batch.render_target_id == oid {
                    batch.render_target_id = 0;
                }
            }
        }
    }

    /// Promotes a double/triple-buffered back-buffer render pass to primary (`render_target_id = 0`)
    /// at frame finalization when guest code waits for VBlank BEFORE calling `sceDisplaySetFrameBuf`
    /// (the standard PSPSDK `sceDisplayWaitVblankStart(); sceGuSwapBuffers();` pattern).
    ///
    /// Only triggers when:
    /// - The frame has recorded GE draws/clears, none of which targeted `render_target_id == 0`;
    /// - A tracked RTT slot matches a previously displayed swap-chain `FBP` (`known_display_fbps`);
    /// - That slot is NOT sampled as a `BatchTexture::VirtualRtt` in this frame and has NO pending
    ///   async CPU readback request (`readback_requested == false`).
    pub fn promote_swapchain_backbuffer(&mut self, frame: &mut GeFrame) -> bool {
        if frame.is_empty() || frame.has_primary_pass() {
            return false;
        }
        let mut candidate: Option<(usize, u32, u64)> = None;
        for (idx, s) in self.slots.iter().enumerate() {
            if !s.active || s.fbp == self.primary_fbp || s.readback_requested {
                continue;
            }
            if !self.is_known_display_fbp(s.fbp) {
                continue;
            }
            let rt_id = s.id;
            let has_draws_or_clears = frame.batches.iter().any(|b| b.render_target_id == rt_id)
                || frame
                    .pass_clears
                    .iter()
                    .any(|c| c.render_target_id == rt_id);
            if !has_draws_or_clears {
                continue;
            }
            let sampled_as_rtt = frame
                .batches
                .iter()
                .any(|b| b.texture == BatchTexture::VirtualRtt(rt_id));
            if sampled_as_rtt {
                continue;
            }
            if candidate.is_none_or(|(_, _, best_seq)| s.last_used_seq >= best_seq) {
                candidate = Some((idx, rt_id, s.last_used_seq));
            }
        }

        let Some((slot_idx, back_rtt_id, _)) = candidate else {
            return false;
        };

        for clear in &mut frame.pass_clears {
            if clear.render_target_id == back_rtt_id {
                clear.render_target_id = 0;
            }
        }
        for batch in &mut frame.batches {
            if batch.render_target_id == back_rtt_id {
                batch.render_target_id = 0;
            }
        }
        let slot = &mut self.slots[slot_idx];
        slot.active = false;
        slot.dirty = false;
        true
    }

    /// Maps an active draw `FBP` to `0` (primary display) or a tracked Virtual RTT slot `1..=8`.
    pub fn resolve_render_target(
        &mut self,
        fbp: u32,
        fbw: u16,
        width: u16,
        height: u16,
        psm: FrameBufferPixelFormat,
    ) -> u32 {
        let norm = normalize_edram_or_ram_addr(fbp, true);
        if norm == self.primary_fbp {
            return 0;
        }
        self.use_seq = self.use_seq.wrapping_add(1);
        let seq = self.use_seq;
        let w = width.clamp(1, PSP_SCREEN_WIDTH);
        let h = height.clamp(1, PSP_SCREEN_HEIGHT);

        // Reuse existing matching FBP slot.
        for s in &mut self.slots {
            if s.active && s.fbp == norm {
                s.fbw = fbw;
                s.width = w;
                s.height = h;
                s.psm = psm;
                s.dirty = true;
                s.last_used_seq = seq;
                return s.id;
            }
        }

        // Allocate first inactive slot, or deterministically evict LRU slot.
        let mut chosen = 0usize;
        let mut found_free = false;
        let mut oldest_seq = u64::MAX;
        for (i, s) in self.slots.iter().enumerate() {
            if !s.active {
                chosen = i;
                found_free = true;
                break;
            }
            if s.last_used_seq < oldest_seq {
                oldest_seq = s.last_used_seq;
                chosen = i;
            }
        }
        let _ = found_free;

        let slot = &mut self.slots[chosen];
        slot.fbp = norm;
        slot.fbw = fbw;
        slot.width = w;
        slot.height = h;
        slot.psm = psm;
        slot.active = true;
        slot.dirty = true;
        slot.readback_requested = false;
        slot.last_used_seq = seq;
        slot.id
    }

    /// Returns `Some(rtt_id)` (`1..=8`) if texture address `tbp0` matches an active Virtual RTT.
    #[inline]
    pub fn find_rtt_for_texture(&self, tbp0: u32) -> Option<u32> {
        let norm = normalize_edram_or_ram_addr(tbp0, false);
        for s in &self.slots {
            if s.active && s.fbp == norm {
                return Some(s.id);
            }
        }
        None
    }

    /// Marks the Virtual RTT slot containing `edram_addr` as requiring guest CPU async readback
    /// (`CaptureVirtualRtt` with `flags |= 0x0100`).
    pub fn request_cpu_readback(&mut self, edram_addr: u32) -> Option<u32> {
        let norm = normalize_edram_or_ram_addr(edram_addr, true);
        for s in &mut self.slots {
            if !s.active {
                continue;
            }
            let stride = (s.fbw as u32).max(s.width as u32);
            let byte_span = stride * (s.height as u32) * (s.psm.bytes_per_pixel() as u32);
            if norm >= s.fbp && norm < s.fbp.saturating_add(byte_span.max(1)) {
                s.readback_requested = true;
                return Some(s.id);
            }
        }
        None
    }

    /// Looks up slot metadata by `render_target_id` (`1..=8`).
    #[inline]
    pub fn slot(&self, rtt_id: u32) -> Option<&VirtualRttSlot> {
        if (1..=MAX_VIRTUAL_RTTS as u32).contains(&rtt_id) {
            Some(&self.slots[(rtt_id - 1) as usize])
        } else {
            None
        }
    }

    /// Returns all 8 slots for inspection.
    #[inline]
    pub fn slots(&self) -> &[VirtualRttSlot; MAX_VIRTUAL_RTTS] {
        &self.slots
    }

    /// Consumes and clears dirty/readback flags on `rtt_id` (`1..=8`), returning `(flags, w, h)`.
    pub fn take_capture_params(&mut self, rtt_id: u32) -> Option<(u16, u16, u16)> {
        if !(1..=MAX_VIRTUAL_RTTS as u32).contains(&rtt_id) {
            return None;
        }
        let s = &mut self.slots[(rtt_id - 1) as usize];
        if !s.active {
            return None;
        }
        let flags = if s.readback_requested {
            CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK
        } else {
            0
        };
        s.dirty = false;
        s.readback_requested = false;
        Some((flags, s.width, s.height))
    }
}

/// Deterministic `WGP1` v1 `SHADER_PSP_GU` command stream emitter (zero `dyn`).
#[derive(Clone, Debug, Default)]
pub struct Wgp1Emitter {
    scratch_vtx_bytes: Vec<u8>,
    scratch_idx_bytes: Vec<u8>,
}

impl Wgp1Emitter {
    pub fn new() -> Self {
        Self {
            scratch_vtx_bytes: Vec::with_capacity(4096 * SHADER_PSP_GU_VERTEX_STRIDE as usize),
            scratch_idx_bytes: Vec::with_capacity(8192 * 2),
        }
    }

    /// Emits a deterministic `WGP1` v1 `SHADER_PSP_GU` (`ShaderPipelineId::PspGu = 2`) stream
    /// into `out` from the recorded [`GeFrame`], deduplicating texture uploads through `tex_cache`
    /// and emitting Virtual EDRAM RTT `BindVirtualRtt`/`CaptureVirtualRtt` commands.
    pub fn emit_gpu_commands(
        &mut self,
        out: &mut GpuCommandBuffer,
        frame: &GeFrame,
        tex_cache: &mut TextureCache,
        rtt_tracker: &mut VirtualRttTracker,
        internal_scale: u8,
    ) {
        let _scale = clamp_internal_scale(internal_scale);
        out.clear();

        if frame.is_empty() {
            // Still honor explicit deferred CPU readback requests if any active RTT has one.
            Self::flush_deferred_rtt_readbacks(out, rtt_tracker);
            return;
        }

        // Pack all frame vertices once (64 B stride) and indices (u16 when <= 65535 verts, else u32).
        let use_u32_indices = frame.vertices.len() > u16::MAX as usize;
        self.scratch_vtx_bytes.clear();
        self.scratch_vtx_bytes
            .reserve(frame.vertices.len() * SHADER_PSP_GU_VERTEX_STRIDE as usize);
        for v in &frame.vertices {
            v.write_le_bytes(&mut self.scratch_vtx_bytes);
        }

        self.scratch_idx_bytes.clear();
        if use_u32_indices {
            self.scratch_idx_bytes.reserve(frame.indices.len() * 4);
            for &idx in &frame.indices {
                self.scratch_idx_bytes.extend_from_slice(&idx.to_le_bytes());
            }
        } else {
            self.scratch_idx_bytes.reserve(frame.indices.len() * 2);
            for &idx in &frame.indices {
                self.scratch_idx_bytes
                    .extend_from_slice(&(idx as u16).to_le_bytes());
            }
        }

        // Handle clear-only passes (no draw batches yet).
        if frame.batches.is_empty() {
            for clear in &frame.pass_clears {
                out.push_begin_pass(
                    clear.render_target_id,
                    clear.clear_flags,
                    clear.clear_rgba,
                    clear.clear_depth,
                );
                out.push_bind_pipeline(ShaderPipelineId::PspGu, 0);
                out.push_end_pass();
                if clear.render_target_id >= 1 {
                    if let Some((flags, w, h)) =
                        rtt_tracker.take_capture_params(clear.render_target_id)
                    {
                        out.push_capture_virtual_rtt(clear.render_target_id, 0, flags, w, h);
                    }
                }
            }
            Self::flush_deferred_rtt_readbacks(out, rtt_tracker);
            return;
        }

        // Emit render passes grouped by consecutive `render_target_id`, breaking passes whenever
        // a mid-frame pass-level clear occurs at `before_batch`.
        let mut used_clears = vec![false; frame.pass_clears.len()];
        let mut batch_idx = 0usize;
        let mut uploaded_geometry = false;

        while batch_idx < frame.batches.len() {
            // Emit any clear-only passes queued before `batch_idx` targeting a *different* RT.
            let rt_id = frame.batches[batch_idx].render_target_id;
            for (ci, c) in frame.pass_clears.iter().enumerate() {
                if !used_clears[ci] && c.before_batch <= batch_idx && c.render_target_id != rt_id {
                    used_clears[ci] = true;
                    out.push_begin_pass(
                        c.render_target_id,
                        c.clear_flags,
                        c.clear_rgba,
                        c.clear_depth,
                    );
                    out.push_bind_pipeline(ShaderPipelineId::PspGu, 0);
                    out.push_end_pass();
                    if c.render_target_id >= 1 {
                        if let Some((flags, w, h)) =
                            rtt_tracker.take_capture_params(c.render_target_id)
                        {
                            out.push_capture_virtual_rtt(c.render_target_id, 0, flags, w, h);
                        }
                    }
                }
            }

            let mut pass_end = batch_idx + 1;
            while pass_end < frame.batches.len()
                && frame.batches[pass_end].render_target_id == rt_id
                && !frame
                    .pass_clears
                    .iter()
                    .enumerate()
                    .any(|(ci, c)| !used_clears[ci] && c.before_batch == pass_end)
            {
                pass_end += 1;
            }

            // Match any recorded pass-level clear targeting `rt_id` at or before `batch_idx`.
            let mut clear_flags = 0u32;
            let mut clear_rgba = 0xFF00_0000u32;
            let mut clear_depth = 1.0f32;
            for (ci, c) in frame.pass_clears.iter().enumerate() {
                if !used_clears[ci] && c.before_batch <= batch_idx && c.render_target_id == rt_id {
                    used_clears[ci] = true;
                    clear_flags |= c.clear_flags;
                    clear_rgba = c.clear_rgba;
                    clear_depth = c.clear_depth;
                }
            }

            out.push_begin_pass(rt_id, clear_flags, clear_rgba, clear_depth);
            out.push_bind_pipeline(ShaderPipelineId::PspGu, 0);

            if !uploaded_geometry && !frame.vertices.is_empty() && !frame.indices.is_empty() {
                out.push_upload_vertices(
                    SHADER_PSP_GU_VERTEX_STRIDE,
                    frame.vertices.len() as u32,
                    &self.scratch_vtx_bytes,
                );
                out.push_upload_indices(
                    if use_u32_indices {
                        INDEX_FORMAT_U32
                    } else {
                        INDEX_FORMAT_U16
                    },
                    frame.indices.len() as u32,
                    &self.scratch_idx_bytes,
                );
                uploaded_geometry = true;
            }

            let mut cur_viewport: Option<[f32; 4]> = None;
            let mut cur_depth_bounds: Option<(f32, f32)> = None;
            let mut cur_scissor: Option<[u16; 4]> = None;
            let mut cur_uniform0: Option<[u8; SHADER_PSP_GU_UNIFORM_SLOT0_BYTES]> = None;
            let mut cur_tex: Option<BatchTexture> = None;
            let mut bound_virtual_rtt = false;

            for batch in &frame.batches[batch_idx..pass_end] {
                if cur_viewport != Some(batch.viewport)
                    || cur_depth_bounds != Some(batch.depth_bounds)
                {
                    out.push_set_viewport(
                        batch.viewport[0],
                        batch.viewport[1],
                        batch.viewport[2],
                        batch.viewport[3],
                        batch.depth_bounds.0,
                        batch.depth_bounds.1,
                    );
                    cur_viewport = Some(batch.viewport);
                    cur_depth_bounds = Some(batch.depth_bounds);
                }

                if cur_scissor != Some(batch.scissor) {
                    out.push_set_scissor(
                        batch.scissor[0],
                        batch.scissor[1],
                        batch.scissor[2],
                        batch.scissor[3],
                    );
                    cur_scissor = Some(batch.scissor);
                }

                if cur_uniform0.as_ref() != Some(&batch.uniform_slot0) {
                    out.push_set_uniforms(0, &batch.uniform_slot0);
                    cur_uniform0 = Some(batch.uniform_slot0);
                }

                if cur_tex != Some(batch.texture) {
                    match batch.texture {
                        BatchTexture::None => {}
                        BatchTexture::TextureHash(hash) => {
                            if !tex_cache.is_uploaded(hash) {
                                if let Some(decoded) = tex_cache.get(hash) {
                                    out.push_upload_texture(
                                        decoded.content_hash,
                                        decoded.width,
                                        decoded.height,
                                        TEX_FORMAT_RGBA8888,
                                        decoded.flags,
                                        &decoded.rgba,
                                    );
                                }
                                tex_cache.mark_uploaded(hash);
                            }
                            out.push_bind_texture(0, hash);
                            bound_virtual_rtt = false;
                        }
                        BatchTexture::VirtualRtt(rtt_id) => {
                            out.push_bind_virtual_rtt(0, rtt_id);
                            bound_virtual_rtt = true;
                        }
                    }
                    cur_tex = Some(batch.texture);
                }

                if batch.index_count > 0 {
                    out.push_draw_indexed(
                        TOPOLOGY_TRIANGLE_LIST,
                        batch.index_count,
                        batch.first_index,
                        0,
                    );
                }
            }

            // Unbind any sampled Virtual RTT before ending the pass so a subsequent pass
            // targeting that RTT cannot trip WebGPU simultaneous sample+render attachment hazards.
            if bound_virtual_rtt {
                out.push_bind_texture(0, 0);
            }

            out.push_end_pass();

            if rt_id >= 1 {
                if let Some((flags, w, h)) = rtt_tracker.take_capture_params(rt_id) {
                    out.push_capture_virtual_rtt(rt_id, 0, flags, w, h);
                }
            }

            batch_idx = pass_end;
        }

        // Emit any trailing unconsumed clear-only passes (recorded after the final draw batch).
        for (ci, c) in frame.pass_clears.iter().enumerate() {
            if !used_clears[ci] {
                out.push_begin_pass(
                    c.render_target_id,
                    c.clear_flags,
                    c.clear_rgba,
                    c.clear_depth,
                );
                out.push_bind_pipeline(ShaderPipelineId::PspGu, 0);
                out.push_end_pass();
                if c.render_target_id >= 1 {
                    if let Some((flags, w, h)) = rtt_tracker.take_capture_params(c.render_target_id)
                    {
                        out.push_capture_virtual_rtt(c.render_target_id, 0, flags, w, h);
                    }
                }
            }
        }

        // Flush any remaining requested async CPU readbacks on other active RTT slots.
        Self::flush_deferred_rtt_readbacks(out, rtt_tracker);
    }

    /// Emits a load-only `SHADER_PSP_GU` pass + `CaptureVirtualRtt` for any active Virtual RTT
    /// slot that has a pending deferred guest CPU readback request (`flags |= 0x0100`).
    fn flush_deferred_rtt_readbacks(
        out: &mut GpuCommandBuffer,
        rtt_tracker: &mut VirtualRttTracker,
    ) {
        for rtt_id in 1..=(MAX_VIRTUAL_RTTS as u32) {
            if let Some(slot) = rtt_tracker.slot(rtt_id) {
                if slot.active && slot.readback_requested {
                    if let Some((flags, w, h)) = rtt_tracker.take_capture_params(rtt_id) {
                        out.push_begin_pass(rtt_id, 0, 0, 1.0);
                        out.push_bind_pipeline(ShaderPipelineId::PspGu, 0);
                        out.push_end_pass();
                        out.push_capture_virtual_rtt(rtt_id, 0, flags, w, h);
                    }
                }
            }
        }
    }
}
