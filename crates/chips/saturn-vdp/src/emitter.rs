// SPDX-License-Identifier: MIT
//! Locked `WGP1` Emitter for Sega Saturn VDP1 & VDP2 (`SHADER_SATURN_VDP1`, raw pipeline ID `6`).
//!
//! Wire contract locked bit-for-bit with `apps/web/src/renderer/` (`saturn_vdp1.wgsl`,
//! `saturn_vdp1.glsl`, `saturn-vdp1-shaders.ts`) and `crates/host/renderer-wgpu`:
//! - **Vertex Stride = `48` bytes (`12 × f32` LE)**:
//!   - `@location(0) pos: vec4<f32>` = `[x_ndc, y_ndc, depth_z, q_persp]`
//!   - `@location(1) uv_tex: vec4<f32>` = `[u * q_persp, v * q_persp, tex_mode_f, mesh_flags_f]`
//!   - `@location(2) gouraud_color: vec4<f32>` = `[r, g, b, alpha]`
//! - **Slot 0 Uniform Buffer = `64` bytes (`16 × f32`/`u32` LE)**:
//!   - `viewport_params: [f32; 4]` = `[base_width, base_height, internal_scale, mesh_smooth_alpha]`
//!   - `clip_rect: [f32; 4]` = `[clip_x0, clip_y0, clip_x1, clip_y1]`
//!   - `color_offset: [f32; 4]` = `[off_r, off_g, off_b, cc_ratio]`
//!   - `flags_ext: [u32; 4]` = `[pass_kind, blend_mode, flags, priority_level]`
//! - **`BindPipeline.flags`**:
//!   - bits `0..=2`: `blend_mode` (`0=opaque, 1=half_trans, 2=additive, 3=ratio_alpha, 4=shadow`)
//!   - bits `3..=4`: `pass_kind` (`0=VDP1_RTT, 1=VDP2_COMPOSITE, 2=DIRECT_PRESENT`)
//!   - bits `5..=8`: `flags_ext[2]` (`clip_inside, clip_outside, vdp1_mesh_smooth, cram_shadow`)
//! - **Virtual RTT & Compositing Flow**:
//!   - Pass 0 (`render_target_id = 1`, Virtual RTT sized `base_w × base_h`, scaled `1×–4×` by GPU):
//!     emits all VDP1 commands + `CaptureVirtualRtt(1, 0, cap_flags, base_w, base_h)`.
//!   - Pass 1 (`render_target_id = 0`, Primary Display): VDP2 back-priority RGBA8888 plane
//!     (`tex_mode = 2.0`) -> VDP1 Virtual RTT `1` composite (`tex_mode = 3.0`,
//!     `BindVirtualRtt(0, 1)`) -> VDP2 front-priority overlay plane (`tex_mode = 2.0`,
//!     alpha mask where `vdp2_priority > vdp1_priority`).

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{GpuCommandBuffer, ShaderPipelineId};

use crate::util::{
    clamp_i32, clamp_internal_scale, decode_gouraud_5bit, decode_gouraud_tint, sqrt_f32, xxhash64,
};
use crate::vdp1::{Vdp1CapturedFrame, Vdp1CapturedPrimitive, Vdp1ClipMode, Vdp1PrimKind};
use crate::vdp1_raster::compute_distorted_quad_q;
use crate::vdp2::{vdp2_reg, DeinterlaceMode, Vdp2};
use crate::vdp2_render::{SaturnCompositeOutput, SpriteDecoder};

/// Reserved `ShaderPipelineId` raw value for `SHADER_SATURN_VDP1` (`docs/systems/saturn.md`).
pub const SATURN_VDP1_PIPELINE_RAW: u16 = 6;
/// Locked `SHADER_SATURN_VDP1` vertex stride in bytes (`12 × f32 LE = 48 bytes`).
pub const SHADER_SATURN_VDP1_VERTEX_STRIDE: u16 = 48;
/// Locked `SHADER_SATURN_VDP1` Uniform Slot 0 payload length (`64 bytes LE`).
pub const SHADER_SATURN_VDP1_UNIFORM_SLOT0_BYTES: usize = 64;
/// Virtual RTT render-target ID used for Pass 0 VDP1 framebuffer rendering.
pub const VDP1_VIRTUAL_RTT_ID: u32 = 1;
/// Primary display render-target ID used for Pass 1 VDP2 + VDP1 compositing.
pub const PRIMARY_DISPLAY_RT_ID: u32 = 0;
/// `DrawIndexed` triangle-list topology code.
pub const TOPOLOGY_TRIANGLE_LIST: u32 = 3;
/// `UploadIndices` format codes.
pub const INDEX_FORMAT_U16: u16 = 0;
pub const INDEX_FORMAT_U32: u16 = 1;
/// `UploadTexture` format code for RGBA8888 texels.
pub const TEX_FORMAT_RGBA8888: u16 = 0;
/// `CaptureVirtualRtt` flag bit requesting async 1-frame CPU readback.
pub const CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK: u16 = 0x0100;
/// Unclipped sentinel `clip_rect` (`[-1.0, -1.0, 4096.0, 4096.0]`).
pub const UNCLIPPED_RECT: [f32; 4] = [-1.0, -1.0, 4096.0, 4096.0];
/// Maximum cached GPU texture hashes retained before pruning (kept safely below
/// `HostWgpuRenderer`'s `256`-entry LRU texture cache cap so evicted host textures
/// are always re-uploaded).
pub const MAX_UPLOADED_TEX_HASHES: usize = 224;

/// `uv_tex.z` (`tex_mode_f`) mode constants.
pub mod tex_mode {
    pub const UNTEXTURED: f32 = 0.0;
    pub const VDP1_SPRITE: f32 = 1.0;
    pub const VDP2_PLANE: f32 = 2.0;
    pub const VDP1_RTT_BLIT: f32 = 3.0;
}

/// `uv_tex.w` (`mesh_flags_f`) bitmask constants (`u32(round(mesh_flags_f))`).
pub mod mesh_flag {
    pub const MESH_DITHER: u32 = 1 << 0;
    pub const MESH_SMOOTH_ALPHA: u32 = 1 << 1;
    pub const HALF_LUMINANCE: u32 = 1 << 2;
    pub const HALF_TRANSPARENT: u32 = 1 << 3;
    pub const GOURAUD_ACTIVE: u32 = 1 << 4;
    pub const SHADOW_SPRITE: u32 = 1 << 5;
}

/// Uniform Slot 0 `flags_ext[0]` (`pass_kind`) constants.
pub mod pass_kind {
    pub const VDP1_RTT: u32 = 0;
    pub const VDP2_COMPOSITE: u32 = 1;
    pub const DIRECT_PRESENT: u32 = 2;
}

/// Uniform Slot 0 `flags_ext[1]` (`blend_mode`) constants.
pub mod blend_mode {
    pub const OPAQUE: u32 = 0;
    pub const HALF_TRANS: u32 = 1;
    pub const ADDITIVE: u32 = 2;
    pub const RATIO_ALPHA: u32 = 3;
    pub const SHADOW: u32 = 4;
}

/// Uniform Slot 0 `flags_ext[2]` (`flags`) bitmask constants.
pub mod slot0_flag {
    pub const CLIP_INSIDE: u32 = 1 << 0;
    pub const CLIP_OUTSIDE: u32 = 1 << 1;
    pub const VDP1_MESH_SMOOTH: u32 = 1 << 2;
    pub const CRAM_SHADOW: u32 = 1 << 3;
}

/// Packs `BindPipeline(pipeline, flags)` bits locked with `apps/web` (`sat32x-web`):
/// - bits `0..=2`: `blend_mode` (`0..=4`)
/// - bits `3..=4`: `pass_kind` (`0..=2`)
/// - bits `5..=8`: `flags_ext[2]` (`clip_inside, clip_outside, vdp1_mesh_smooth, cram_shadow`)
#[inline]
pub const fn pack_pipeline_flags(blend: u32, pass: u32, flags: u32) -> u16 {
    ((blend & 0x7) | ((pass & 0x3) << 3) | ((flags & 0xF) << 5)) as u16
}

/// Presentation & GPU feature configuration for Sega Saturn VDP1 & VDP2.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SaturnVideoConfig {
    /// Internal VDP1 quad/3D resolution scaling factor (`1..=4`, default `1`).
    pub internal_scale: u8,
    /// When `false` (default), VDP1 mesh sprites use authentic hardware checkerboard dithering;
    /// when `true`, mesh sprites use smooth 50% alpha blending.
    pub mesh_smooth_alpha: bool,
    /// Deinterlacing algorithm for double-density interlaced modes (`×448/480/512`).
    pub deinterlace: DeinterlaceMode,
}

impl Default for SaturnVideoConfig {
    fn default() -> Self {
        Self {
            internal_scale: 1,
            mesh_smooth_alpha: false,
            deinterlace: DeinterlaceMode::Bob,
        }
    }
}

/// One locked `48`-byte (`12 × f32` LE) `SHADER_SATURN_VDP1` vertex.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct SaturnVdp1Vertex {
    /// `0..16`: `[x_ndc, y_ndc, depth_z, q_persp]`.
    pub pos: [f32; 4],
    /// `16..32`: `[u * q_persp, v * q_persp, tex_mode_f, mesh_flags_f]`.
    pub uv_tex: [f32; 4],
    /// `32..48`: `[r, g, b, alpha]` (untextured RGBA `[0, 1]`, or textured Gouraud signed tint).
    pub gouraud_color: [f32; 4],
}

impl SaturnVdp1Vertex {
    /// Appends this vertex as exactly `48` little-endian bytes (`12 × f32` LE).
    #[inline]
    pub fn write_le_bytes(&self, out: &mut Vec<u8>) {
        for &v in &self.pos {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.uv_tex {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.gouraud_color {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }

    /// Decodes one `48`-byte little-endian [`SaturnVdp1Vertex`] slice.
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < SHADER_SATURN_VDP1_VERTEX_STRIDE as usize {
            return None;
        }
        let rf = |off: usize| -> f32 {
            f32::from_bits(u32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]))
        };
        Some(Self {
            pos: [rf(0), rf(4), rf(8), rf(12)],
            uv_tex: [rf(16), rf(20), rf(24), rf(28)],
            gouraud_color: [rf(32), rf(36), rf(40), rf(44)],
        })
    }
}

/// Locked `64`-byte (`16 × f32`/`u32` LE) `SHADER_SATURN_VDP1` Uniform Slot 0 payload.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SaturnUniformSlot0 {
    /// `0..16`: `[base_width, base_height, internal_scale, mesh_smooth_alpha]`.
    pub viewport_params: [f32; 4],
    /// `16..32`: `[clip_x0, clip_y0, clip_x1, clip_y1]` (`[-1, -1, 4096, 4096]` when unclipped).
    pub clip_rect: [f32; 4],
    /// `32..48`: `[off_r, off_g, off_b, cc_ratio]`.
    pub color_offset: [f32; 4],
    /// `48..64`: `[pass_kind, blend_mode, flags, priority_level]`.
    pub flags_ext: [u32; 4],
}

impl SaturnUniformSlot0 {
    /// Encodes into the locked `64`-byte little-endian wire layout.
    pub fn to_le_bytes(&self) -> [u8; SHADER_SATURN_VDP1_UNIFORM_SLOT0_BYTES] {
        let mut out = [0u8; SHADER_SATURN_VDP1_UNIFORM_SLOT0_BYTES];
        let wf = |dst: &mut [u8], off: usize, v: [f32; 4]| {
            for (i, &f) in v.iter().enumerate() {
                dst[off + i * 4..off + i * 4 + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
        };
        let wu = |dst: &mut [u8], off: usize, v: [u32; 4]| {
            for (i, &u) in v.iter().enumerate() {
                dst[off + i * 4..off + i * 4 + 4].copy_from_slice(&u.to_le_bytes());
            }
        };
        wf(&mut out, 0, self.viewport_params);
        wf(&mut out, 16, self.clip_rect);
        wf(&mut out, 32, self.color_offset);
        wu(&mut out, 48, self.flags_ext);
        out
    }

    /// Decodes from a `64`-byte little-endian slice.
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < SHADER_SATURN_VDP1_UNIFORM_SLOT0_BYTES {
            return None;
        }
        let ru = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let rf = |off: usize| -> f32 { f32::from_bits(ru(off)) };
        Some(Self {
            viewport_params: [rf(0), rf(4), rf(8), rf(12)],
            clip_rect: [rf(16), rf(20), rf(24), rf(28)],
            color_offset: [rf(32), rf(36), rf(40), rf(44)],
            flags_ext: [ru(48), ru(52), ru(56), ru(60)],
        })
    }
}

#[derive(Clone, Debug)]
struct PassBatch {
    pipeline_flags: u16,
    scissor: [u16; 4],
    slot0: [u8; SHADER_SATURN_VDP1_UNIFORM_SLOT0_BYTES],
    texture_hash: Option<u64>,
    first_index: u32,
    index_count: u32,
}

/// Deterministic `WGP1` Emitter producing locked `SHADER_SATURN_VDP1` (`id = 6`) two-pass
/// Virtual RTT (`rt = 1`) -> Primary Display (`rt = 0`) command streams.
#[derive(Clone, Debug, Default)]
pub struct SaturnWgp1Emitter {
    vertices: Vec<SaturnVdp1Vertex>,
    indices: Vec<u32>,
    batches: Vec<PassBatch>,
    scratch_vtx: Vec<u8>,
    scratch_idx: Vec<u8>,
    scratch_tex_hashes: Vec<Option<u64>>,
    scratch_tex_rgba: Vec<u8>,
    /// Cache mapping `(raw_hash, cram_epoch, sp_decode_key)` -> decoded RGBA8888 content hash
    /// (`None` when all texels are transparent or hidden by `SPCTL` / priority 0) so unchanged
    /// VDP1 textures skip per-texel CRAM decoding and hashing on subsequent frames.
    tex_hash_cache: BTreeMap<(u64, u64, u32), Option<u64>>,
    uploaded_hashes: BTreeSet<u64>,
}

impl SaturnWgp1Emitter {
    pub fn new() -> Self {
        Self {
            vertices: Vec::with_capacity(1024),
            indices: Vec::with_capacity(2048),
            batches: Vec::with_capacity(64),
            scratch_vtx: Vec::with_capacity(1024 * SHADER_SATURN_VDP1_VERTEX_STRIDE as usize),
            scratch_idx: Vec::with_capacity(2048 * 2),
            scratch_tex_hashes: Vec::with_capacity(64),
            scratch_tex_rgba: Vec::with_capacity(4096),
            tex_hash_cache: BTreeMap::new(),
            uploaded_hashes: BTreeSet::new(),
        }
    }

    /// Clears the host-uploaded texture hash cache (forces full re-upload on next frame).
    pub fn invalidate_texture_cache(&mut self) {
        self.uploaded_hashes.clear();
        self.tex_hash_cache.clear();
    }

    /// Emits Pass 0 (`rt = 1` VDP1 Virtual RTT) and Pass 1 (`rt = 0` VDP2 + Virtual RTT composite)
    /// into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_frame(
        &mut self,
        out: &mut GpuCommandBuffer,
        pipeline: ShaderPipelineId,
        vdp1_frame: &Vdp1CapturedFrame,
        vdp2: &Vdp2,
        composite: &SaturnCompositeOutput,
        cfg: &SaturnVideoConfig,
        cpu_fb_read_requested: bool,
    ) {
        out.clear();

        if self.uploaded_hashes.len() > MAX_UPLOADED_TEX_HASHES {
            self.uploaded_hashes.clear();
            self.tex_hash_cache.clear();
        }
        if self.tex_hash_cache.len() > MAX_UPLOADED_TEX_HASHES {
            self.tex_hash_cache.clear();
        }

        let base_w_u16 = composite.width.max(1);
        let base_h_u16 = composite.height.max(1);
        let base_w = base_w_u16 as f32;
        let base_h = base_h_u16 as f32;
        let scale_f = clamp_internal_scale(cfg.internal_scale) as f32;
        let smooth_f = if cfg.mesh_smooth_alpha { 1.0 } else { 0.0 };
        let smooth_flag = if cfg.mesh_smooth_alpha {
            slot0_flag::VDP1_MESH_SMOOTH
        } else {
            0
        };

        // 1. Resolve all captured VDP1 sprite textures through VDP2 SPCTL (`SPCLMD`, `SPTYPE`,
        //    `SPWINEN`), `PRISA..PRISD` (priority 0 = hidden), `CRAOFB`, and CRAM, emitting any
        //    new UploadTexture commands directly BEFORE BeginPass (zero per-frame heap allocations).
        self.scratch_tex_hashes.clear();
        let is_8bpp = (vdp1_frame.tvmr & 7) == 1 || (vdp1_frame.tvmr & 7) == 3;
        let sp_dec = SpriteDecoder::from_vdp2(vdp2, is_8bpp);
        let sp_decode_key = sp_dec.decode_cache_key();
        let cram_lut = vdp2.cram_rgba_lut_if_fresh();

        for tex in &vdp1_frame.textures {
            let cache_key = (tex.raw_hash, vdp2.cram_epoch, sp_decode_key);
            if let Some(&cached_opt) = self.tex_hash_cache.get(&cache_key) {
                match cached_opt {
                    None => {
                        self.scratch_tex_hashes.push(None);
                        continue;
                    }
                    Some(cached_hash) if self.uploaded_hashes.contains(&cached_hash) => {
                        self.scratch_tex_hashes.push(Some(cached_hash));
                        continue;
                    }
                    Some(_) => {}
                }
            }

            let byte_len = tex.width as usize * tex.height as usize * 4;
            self.scratch_tex_rgba.resize(byte_len, 0);
            let mut any_visible = false;
            for (i, &raw) in tex.raw_pixels.iter().enumerate() {
                let c = if raw == 0 {
                    [0, 0, 0, 0]
                } else {
                    let sp = sp_dec.decode_opt_lut(raw, vdp2, cram_lut);
                    if sp.visible && sp.priority > 0 {
                        any_visible = true;
                        [sp.rgb[0], sp.rgb[1], sp.rgb[2], 255]
                    } else {
                        [0, 0, 0, 0]
                    }
                };
                let o = i * 4;
                self.scratch_tex_rgba[o..o + 4].copy_from_slice(&c);
            }
            if !any_visible {
                self.scratch_tex_hashes.push(None);
                self.tex_hash_cache.insert(cache_key, None);
                continue;
            }
            let hash = hash_rgba_texture(
                tex.width,
                tex.height,
                &self.scratch_tex_rgba[..byte_len],
                0x5644_5031_5350_5201,
            );
            self.scratch_tex_hashes.push(Some(hash));
            self.tex_hash_cache.insert(cache_key, Some(hash));
            if self.uploaded_hashes.insert(hash) {
                out.push_upload_texture(
                    hash,
                    tex.width,
                    tex.height,
                    TEX_FORMAT_RGBA8888,
                    0,
                    &self.scratch_tex_rgba[..byte_len],
                );
            }
        }

        // 2. Hash & directly upload VDP2 Back-Priority and Front-Priority Overlay textures
        //    (format = 0 RGBA8888, flags = 0 clamp+nearest) with zero intermediate clones!
        let vdp2_back_hash = hash_rgba_texture(
            base_w_u16,
            base_h_u16,
            &composite.vdp2_back_rgba,
            0x5644_5032_4241_434B,
        );
        if self.uploaded_hashes.insert(vdp2_back_hash) {
            out.push_upload_texture(
                vdp2_back_hash,
                base_w_u16,
                base_h_u16,
                TEX_FORMAT_RGBA8888,
                0,
                &composite.vdp2_back_rgba,
            );
        }

        let vdp2_front_hash = if composite.has_front_overlay {
            let h = hash_rgba_texture(
                base_w_u16,
                base_h_u16,
                &composite.vdp2_front_rgba,
                0x5644_5032_4652_4E54,
            );
            if self.uploaded_hashes.insert(h) {
                out.push_upload_texture(
                    h,
                    base_w_u16,
                    base_h_u16,
                    TEX_FORMAT_RGBA8888,
                    0,
                    &composite.vdp2_front_rgba,
                );
            }
            Some(h)
        } else {
            None
        };

        // ---- PASS 0: VDP1 Virtual RTT (render_target_id = 1) ----
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();

        let tex_hashes = core::mem::take(&mut self.scratch_tex_hashes);
        let prim_count = vdp1_frame.primitives.len();
        for (idx, prim) in vdp1_frame.primitives.iter().enumerate() {
            let depth_z = 1.0 - ((idx + 1) as f32) / ((prim_count + 2) as f32);
            self.collect_vdp1_primitive(
                prim,
                depth_z,
                base_w_u16,
                base_h_u16,
                scale_f,
                smooth_f,
                smooth_flag,
                cfg.mesh_smooth_alpha,
                &tex_hashes,
                &sp_dec,
                vdp2,
                cram_lut,
            );
        }
        self.scratch_tex_hashes = tex_hashes;

        let vdp1_clear_rgba = {
            let sp = sp_dec.decode_opt_lut(vdp1_frame.ewdr, vdp2, cram_lut);
            if sp.visible && sp.priority > 0 {
                u32::from_le_bytes([sp.rgb[0], sp.rgb[1], sp.rgb[2], 255])
            } else {
                0x0000_0000
            }
        };

        out.push_begin_pass(VDP1_VIRTUAL_RTT_ID, 3, vdp1_clear_rgba, 1.0);
        out.push_set_viewport(0.0, 0.0, base_w, base_h, 0.0, 1.0);

        if self.batches.is_empty() {
            let pflags = pack_pipeline_flags(blend_mode::OPAQUE, pass_kind::VDP1_RTT, smooth_flag);
            out.push_bind_pipeline(pipeline, pflags);
            let slot0 = SaturnUniformSlot0 {
                viewport_params: [base_w, base_h, scale_f, smooth_f],
                clip_rect: UNCLIPPED_RECT,
                color_offset: [0.0, 0.0, 0.0, 1.0],
                flags_ext: [pass_kind::VDP1_RTT, blend_mode::OPAQUE, smooth_flag, 0],
            }
            .to_le_bytes();
            out.push_set_uniforms(0, &slot0);
        } else {
            self.flush_pass_geometry(out, pipeline);
        }
        out.push_end_pass();

        let cap_flags = if cpu_fb_read_requested {
            CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK
        } else {
            0
        };
        out.push_capture_virtual_rtt(VDP1_VIRTUAL_RTT_ID, 0, cap_flags, base_w_u16, base_h_u16);

        // ---- PASS 1: Primary Display (render_target_id = 0) VDP2 + VDP1 Virtual RTT Composite ----
        let back_clear = u32::from_le_bytes(vdp2.back_screen_color(0));
        out.push_begin_pass(PRIMARY_DISPLAY_RT_ID, 3, back_clear, 1.0);
        out.push_set_viewport(0.0, 0.0, base_w, base_h, 0.0, 1.0);
        out.push_set_scissor(0, 0, base_w_u16, base_h_u16);

        // Pack 3 fullscreen quads (or 2 when no front overlay) on stack with zero heap allocations.
        let mut p1_verts = [SaturnVdp1Vertex::default(); 12];
        let mut p1_vlen = 0usize;
        let mut p1_indices = [0u16; 18];
        let mut p1_ilen = 0usize;

        let push_fullscreen_quad = |verts: &mut [SaturnVdp1Vertex; 12],
                                    vlen: &mut usize,
                                    idxs: &mut [u16; 18],
                                    ilen: &mut usize,
                                    depth_z: f32,
                                    tmode: f32,
                                    alpha: f32|
         -> u32 {
            let base_v = *vlen as u16;
            let first_i = *ilen as u32;
            let corners = [
                ([-1.0f32, 1.0], [0.0f32, 0.0]),
                ([1.0, 1.0], [1.0, 0.0]),
                ([1.0, -1.0], [1.0, 1.0]),
                ([-1.0, -1.0], [0.0, 1.0]),
            ];
            for (xy, uv) in corners {
                verts[*vlen] = SaturnVdp1Vertex {
                    pos: [xy[0], xy[1], depth_z, 1.0],
                    uv_tex: [uv[0], uv[1], tmode, 0.0],
                    gouraud_color: [0.0, 0.0, 0.0, alpha],
                };
                *vlen += 1;
            }
            idxs[*ilen..*ilen + 6].copy_from_slice(&[
                base_v,
                base_v + 1,
                base_v + 2,
                base_v,
                base_v + 2,
                base_v + 3,
            ]);
            *ilen += 6;
            first_i
        };

        let back_first_idx = push_fullscreen_quad(
            &mut p1_verts,
            &mut p1_vlen,
            &mut p1_indices,
            &mut p1_ilen,
            0.9,
            tex_mode::VDP2_PLANE,
            1.0,
        );

        // Compute Sprite layer VDP2 Color Offset & Color Calculation parameters for the RTT blit.
        let sp_off = vdp2.color_offset_for_layer(6);
        let sp_off_f = [
            (sp_off[0] as f32 / 255.0).clamp(-1.0, 1.0),
            (sp_off[1] as f32 / 255.0).clamp(-1.0, 1.0),
            (sp_off[2] as f32 / 255.0).clamp(-1.0, 1.0),
        ];
        let ccctl = vdp2.reg(vdp2_reg::CCCTL);
        let sp_cc_en = (ccctl & (1 << 6)) != 0;
        let cc_additive = (ccctl & 0x0100) != 0;
        let sp_ratio_raw = vdp2.sprite_cc_ratio(0);
        let sp_alpha = if sp_cc_en && !cc_additive {
            (32 - sp_ratio_raw.min(31)) as f32 / 32.0
        } else {
            1.0
        };
        let rtt_blend = if sp_cc_en && cc_additive {
            blend_mode::ADDITIVE
        } else {
            blend_mode::RATIO_ALPHA
        };
        let rtt_first_idx = push_fullscreen_quad(
            &mut p1_verts,
            &mut p1_vlen,
            &mut p1_indices,
            &mut p1_ilen,
            0.5,
            tex_mode::VDP1_RTT_BLIT,
            1.0,
        );

        let front_first_idx = vdp2_front_hash.map(|_| {
            push_fullscreen_quad(
                &mut p1_verts,
                &mut p1_vlen,
                &mut p1_indices,
                &mut p1_ilen,
                0.1,
                tex_mode::VDP2_PLANE,
                1.0,
            )
        });

        self.scratch_vtx.clear();
        for v in &p1_verts[..p1_vlen] {
            v.write_le_bytes(&mut self.scratch_vtx);
        }
        self.scratch_idx.clear();
        for &i in &p1_indices[..p1_ilen] {
            self.scratch_idx.extend_from_slice(&i.to_le_bytes());
        }
        out.push_upload_vertices(
            SHADER_SATURN_VDP1_VERTEX_STRIDE,
            p1_vlen as u32,
            &self.scratch_vtx,
        );
        out.push_upload_indices(INDEX_FORMAT_U16, p1_ilen as u32, &self.scratch_idx);

        // Draw 1: VDP2 Back-Priority RGBA8888 plane (`tex_mode = 2.0`, `opaque`)
        let back_pflags =
            pack_pipeline_flags(blend_mode::OPAQUE, pass_kind::VDP2_COMPOSITE, smooth_flag);
        out.push_bind_pipeline(pipeline, back_pflags);
        let back_slot0 = SaturnUniformSlot0 {
            viewport_params: [base_w, base_h, scale_f, smooth_f],
            clip_rect: UNCLIPPED_RECT,
            color_offset: [0.0, 0.0, 0.0, 1.0],
            flags_ext: [
                pass_kind::VDP2_COMPOSITE,
                blend_mode::OPAQUE,
                smooth_flag,
                0,
            ],
        }
        .to_le_bytes();
        out.push_set_uniforms(0, &back_slot0);
        out.push_bind_texture(0, vdp2_back_hash);
        out.push_draw_indexed(TOPOLOGY_TRIANGLE_LIST, 6, back_first_idx, 0);

        // Draw 2: VDP1 Virtual RTT 1 blit (`tex_mode = 3.0`, `BindVirtualRtt(0, 1)`)
        let rtt_pflags = pack_pipeline_flags(rtt_blend, pass_kind::VDP2_COMPOSITE, smooth_flag);
        out.push_bind_pipeline(pipeline, rtt_pflags);
        let rtt_slot0 = SaturnUniformSlot0 {
            viewport_params: [base_w, base_h, scale_f, smooth_f],
            clip_rect: UNCLIPPED_RECT,
            color_offset: [sp_off_f[0], sp_off_f[1], sp_off_f[2], sp_alpha],
            flags_ext: [
                pass_kind::VDP2_COMPOSITE,
                rtt_blend,
                smooth_flag,
                vdp2.sprite_priority(0) as u32,
            ],
        }
        .to_le_bytes();
        out.push_set_uniforms(0, &rtt_slot0);
        out.push_bind_virtual_rtt(0, VDP1_VIRTUAL_RTT_ID);
        out.push_draw_indexed(TOPOLOGY_TRIANGLE_LIST, 6, rtt_first_idx, 0);

        // Draw 3: VDP2 Front-Priority Overlay RGBA8888 plane (`tex_mode = 2.0`, `ratio_alpha`)
        if let (Some(front_hash), Some(first_i)) = (vdp2_front_hash, front_first_idx) {
            let front_pflags = pack_pipeline_flags(
                blend_mode::RATIO_ALPHA,
                pass_kind::VDP2_COMPOSITE,
                smooth_flag,
            );
            out.push_bind_pipeline(pipeline, front_pflags);
            let front_slot0 = SaturnUniformSlot0 {
                viewport_params: [base_w, base_h, scale_f, smooth_f],
                clip_rect: UNCLIPPED_RECT,
                color_offset: [0.0, 0.0, 0.0, 1.0],
                flags_ext: [
                    pass_kind::VDP2_COMPOSITE,
                    blend_mode::RATIO_ALPHA,
                    smooth_flag,
                    7,
                ],
            }
            .to_le_bytes();
            out.push_set_uniforms(0, &front_slot0);
            out.push_bind_texture(0, front_hash);
            out.push_draw_indexed(TOPOLOGY_TRIANGLE_LIST, 6, first_i, 0);
        }

        out.push_end_pass();
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_vdp1_primitive(
        &mut self,
        prim: &Vdp1CapturedPrimitive,
        depth_z: f32,
        base_w_u16: u16,
        base_h_u16: u16,
        scale_f: f32,
        smooth_f: f32,
        smooth_flag: u32,
        mesh_smooth_alpha: bool,
        tex_hashes: &[Option<u64>],
        sp_dec: &SpriteDecoder,
        vdp2: &Vdp2,
        cram_lut: Option<&[u32; 2048]>,
    ) {
        let base_w = base_w_u16 as f32;
        let base_h = base_h_u16 as f32;

        let mesh_on = (prim.cmdpmod & 0x0100) != 0;
        let cc = (prim.cmdpmod & 0x7) as u8;
        let mon = (prim.cmdpmod & 0x8000) != 0;
        let is_shadow = mon || (cc & 3) == 1;
        let is_half_lum = (cc & 3) == 2;
        let is_half_trans = (cc & 3) == 3;
        let is_gouraud = (cc & 4) != 0 && prim.gouraud.is_some();

        let mut mflags: u32 = 0;
        if mesh_on {
            mflags |= mesh_flag::MESH_DITHER;
            if mesh_smooth_alpha {
                mflags |= mesh_flag::MESH_SMOOTH_ALPHA;
            }
        }
        if is_half_lum {
            mflags |= mesh_flag::HALF_LUMINANCE;
        }
        if is_half_trans {
            mflags |= mesh_flag::HALF_TRANSPARENT;
        }
        if is_gouraud {
            mflags |= mesh_flag::GOURAUD_ACTIVE;
        }
        if is_shadow {
            mflags |= mesh_flag::SHADOW_SPRITE;
        }

        let bmode = if is_shadow {
            blend_mode::SHADOW
        } else if is_half_trans || (mesh_on && mesh_smooth_alpha) {
            blend_mode::HALF_TRANS
        } else {
            blend_mode::OPAQUE
        };

        // System clipping drives hardware scissor; user clipping drives Slot 0 `clip_rect` + `flags`.
        let sx1 = (prim.sys_clip[2] + 1).clamp(1, base_w_u16 as i32) as u16;
        let sy1 = (prim.sys_clip[3] + 1).clamp(1, base_h_u16 as i32) as u16;
        let scissor = [0u16, 0u16, sx1, sy1];

        let (clip_rect, clip_flags) = match prim.clip_mode {
            Vdp1ClipMode::SystemOnly => (UNCLIPPED_RECT, 0u32),
            Vdp1ClipMode::UserInside => (
                [
                    prim.user_clip[0] as f32,
                    prim.user_clip[1] as f32,
                    (prim.user_clip[2] + 1) as f32,
                    (prim.user_clip[3] + 1) as f32,
                ],
                slot0_flag::CLIP_INSIDE,
            ),
            Vdp1ClipMode::UserOutside => (
                [
                    prim.user_clip[0] as f32,
                    prim.user_clip[1] as f32,
                    (prim.user_clip[2] + 1) as f32,
                    (prim.user_clip[3] + 1) as f32,
                ],
                slot0_flag::CLIP_OUTSIDE,
            ),
        };

        let s0_flags = clip_flags | smooth_flag;
        let pflags = pack_pipeline_flags(bmode, pass_kind::VDP1_RTT, s0_flags);
        let slot0 = SaturnUniformSlot0 {
            viewport_params: [base_w, base_h, scale_f, smooth_f],
            clip_rect,
            color_offset: [0.0, 0.0, 0.0, 1.0],
            flags_ext: [pass_kind::VDP1_RTT, bmode, s0_flags, 0],
        }
        .to_le_bytes();

        let texture_hash = prim
            .texture_idx
            .and_then(|ti| tex_hashes.get(ti).copied().flatten());
        let first_index = self.indices.len() as u32;
        let to_ndc = |xy: [f32; 2]| -> [f32; 2] {
            [(xy[0] / base_w) * 2.0 - 1.0, 1.0 - (xy[1] / base_h) * 2.0]
        };

        match prim.kind {
            Vdp1PrimKind::TexturedQuad => {
                if texture_hash.is_none() {
                    return;
                }
                let expanded = expand_inclusive_quad(prim.verts);
                let q_persp = if prim.q_persp == [1.0, 1.0, 1.0, 1.0] {
                    [1.0, 1.0, 1.0, 1.0]
                } else {
                    compute_distorted_quad_q(expanded)
                };
                let base_v = self.vertices.len() as u32;
                for i in 0..4 {
                    let ndc = to_ndc(expanded[i]);
                    let q = q_persp[i].max(1e-4);
                    let uq = prim.uvs[i][0] * q;
                    let vq = prim.uvs[i][1] * q;
                    let gc = if let Some(g) = prim.gouraud {
                        let t = decode_gouraud_tint(g[i]);
                        [t[0], t[1], t[2], 1.0]
                    } else {
                        [0.0, 0.0, 0.0, 1.0]
                    };
                    self.vertices.push(SaturnVdp1Vertex {
                        pos: [ndc[0], ndc[1], depth_z, q],
                        uv_tex: [uq, vq, tex_mode::VDP1_SPRITE, mflags as f32],
                        gouraud_color: gc,
                    });
                }
                self.indices.extend_from_slice(&[
                    base_v,
                    base_v + 1,
                    base_v + 2,
                    base_v,
                    base_v + 2,
                    base_v + 3,
                ]);
            }
            Vdp1PrimKind::UntexturedQuad => {
                let (base_rgba, is_rgb_col) = if is_shadow {
                    if !sp_dec.any_priority_nonzero() {
                        return;
                    }
                    ([0.0, 0.0, 0.0, 1.0], false)
                } else {
                    let Some(resolved) =
                        resolve_untextured_cmdcolr(prim.cmdcolr, sp_dec, vdp2, cram_lut)
                    else {
                        return;
                    };
                    resolved
                };
                let expanded = expand_inclusive_quad(prim.verts);
                let base_v = self.vertices.len() as u32;
                for (i, &vert) in expanded.iter().enumerate() {
                    let ndc = to_ndc(vert);
                    let gc = untextured_corner_color(
                        base_rgba,
                        prim.cmdcolr,
                        is_rgb_col,
                        prim.gouraud,
                        i,
                    );
                    self.vertices.push(SaturnVdp1Vertex {
                        pos: [ndc[0], ndc[1], depth_z, 1.0],
                        uv_tex: [
                            prim.uvs[i][0],
                            prim.uvs[i][1],
                            tex_mode::UNTEXTURED,
                            mflags as f32,
                        ],
                        gouraud_color: gc,
                    });
                }
                self.indices.extend_from_slice(&[
                    base_v,
                    base_v + 1,
                    base_v + 2,
                    base_v,
                    base_v + 2,
                    base_v + 3,
                ]);
            }
            Vdp1PrimKind::Polyline => {
                let (base_rgba, is_rgb_col) = if is_shadow {
                    if !sp_dec.any_priority_nonzero() {
                        return;
                    }
                    ([0.0, 0.0, 0.0, 1.0], false)
                } else {
                    let Some(resolved) =
                        resolve_untextured_cmdcolr(prim.cmdcolr, sp_dec, vdp2, cram_lut)
                    else {
                        return;
                    };
                    resolved
                };
                let edges = [(0usize, 1usize), (1, 2), (2, 3), (3, 0)];
                for (i0, i1) in edges {
                    let c0 = untextured_corner_color(
                        base_rgba,
                        prim.cmdcolr,
                        is_rgb_col,
                        prim.gouraud,
                        i0,
                    );
                    let c1 = untextured_corner_color(
                        base_rgba,
                        prim.cmdcolr,
                        is_rgb_col,
                        prim.gouraud,
                        i1,
                    );
                    self.push_line_quad(
                        prim.verts[i0],
                        prim.verts[i1],
                        c0,
                        c1,
                        depth_z,
                        mflags as f32,
                        base_w,
                        base_h,
                    );
                }
            }
            Vdp1PrimKind::Line => {
                let (base_rgba, is_rgb_col) = if is_shadow {
                    if !sp_dec.any_priority_nonzero() {
                        return;
                    }
                    ([0.0, 0.0, 0.0, 1.0], false)
                } else {
                    let Some(resolved) =
                        resolve_untextured_cmdcolr(prim.cmdcolr, sp_dec, vdp2, cram_lut)
                    else {
                        return;
                    };
                    resolved
                };
                let c0 = untextured_corner_color(
                    base_rgba,
                    prim.cmdcolr,
                    is_rgb_col,
                    prim.gouraud,
                    0,
                );
                let c1 = untextured_corner_color(
                    base_rgba,
                    prim.cmdcolr,
                    is_rgb_col,
                    prim.gouraud,
                    1,
                );
                self.push_line_quad(
                    prim.verts[0],
                    prim.verts[1],
                    c0,
                    c1,
                    depth_z,
                    mflags as f32,
                    base_w,
                    base_h,
                );
            }
        }

        let added_indices = self.indices.len() as u32 - first_index;
        if added_indices == 0 {
            return;
        }

        if let Some(last) = self.batches.last_mut() {
            if last.pipeline_flags == pflags
                && last.scissor == scissor
                && last.slot0 == slot0
                && last.texture_hash == texture_hash
            {
                last.index_count += added_indices;
                return;
            }
        }

        self.batches.push(PassBatch {
            pipeline_flags: pflags,
            scissor,
            slot0,
            texture_hash,
            first_index,
            index_count: added_indices,
        });
    }

    /// Expands a 1-base-pixel screen-space line segment into a 2-triangle quad so lines scale
    /// crisply across `1×–4×` internal resolution in both WebGPU & WebGL2 triangle-list pipelines.
    #[allow(clippy::too_many_arguments)]
    fn push_line_quad(
        &mut self,
        p0: [f32; 2],
        p1: [f32; 2],
        c0: [f32; 4],
        c1: [f32; 4],
        depth_z: f32,
        mflags_f: f32,
        base_w: f32,
        base_h: f32,
    ) {
        let x0 = p0[0] + 0.5;
        let y0 = p0[1] + 0.5;
        let x1 = p1[0] + 0.5;
        let y1 = p1[1] + 0.5;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len = sqrt_f32(dx * dx + dy * dy);
        let (nx, ny, ex0, ey0, ex1, ey1) = if len < 1e-4 {
            (0.5f32, 0.0f32, x0, y0 - 0.5, x0, y0 + 0.5)
        } else {
            let inv = 0.5 / len;
            (-dy * inv, dx * inv, x0 - dx * inv, y0 - dy * inv, x1 + dx * inv, y1 + dy * inv)
        };

        let quad = [
            ([ex0 - nx, ey0 - ny], c0),
            ([ex0 + nx, ey0 + ny], c0),
            ([ex1 + nx, ey1 + ny], c1),
            ([ex1 - nx, ey1 - ny], c1),
        ];
        let base_v = self.vertices.len() as u32;
        for (xy, col) in quad {
            let xn = (xy[0] / base_w) * 2.0 - 1.0;
            let yn = 1.0 - (xy[1] / base_h) * 2.0;
            self.vertices.push(SaturnVdp1Vertex {
                pos: [xn, yn, depth_z, 1.0],
                uv_tex: [0.0, 0.0, tex_mode::UNTEXTURED, mflags_f],
                gouraud_color: col,
            });
        }
        self.indices.extend_from_slice(&[
            base_v,
            base_v + 1,
            base_v + 2,
            base_v,
            base_v + 2,
            base_v + 3,
        ]);
    }

    fn flush_pass_geometry(&mut self, out: &mut GpuCommandBuffer, pipeline: ShaderPipelineId) {
        let use_u32_idx = self.vertices.len() > u16::MAX as usize;
        self.scratch_vtx.clear();
        self.scratch_vtx
            .reserve(self.vertices.len() * SHADER_SATURN_VDP1_VERTEX_STRIDE as usize);
        for v in &self.vertices {
            v.write_le_bytes(&mut self.scratch_vtx);
        }

        self.scratch_idx.clear();
        if use_u32_idx {
            self.scratch_idx.reserve(self.indices.len() * 4);
            for &i in &self.indices {
                self.scratch_idx.extend_from_slice(&i.to_le_bytes());
            }
        } else {
            self.scratch_idx.reserve(self.indices.len() * 2);
            for &i in &self.indices {
                self.scratch_idx.extend_from_slice(&(i as u16).to_le_bytes());
            }
        }

        out.push_upload_vertices(
            SHADER_SATURN_VDP1_VERTEX_STRIDE,
            self.vertices.len() as u32,
            &self.scratch_vtx,
        );
        out.push_upload_indices(
            if use_u32_idx {
                INDEX_FORMAT_U32
            } else {
                INDEX_FORMAT_U16
            },
            self.indices.len() as u32,
            &self.scratch_idx,
        );

        let mut last_pipeline: Option<u16> = None;
        let mut last_scissor: Option<[u16; 4]> = None;

        for b in &self.batches {
            if last_pipeline != Some(b.pipeline_flags) {
                out.push_bind_pipeline(pipeline, b.pipeline_flags);
                last_pipeline = Some(b.pipeline_flags);
            }
            if last_scissor != Some(b.scissor) {
                out.push_set_scissor(b.scissor[0], b.scissor[1], b.scissor[2], b.scissor[3]);
                last_scissor = Some(b.scissor);
            }
            out.push_set_uniforms(0, &b.slot0);
            if let Some(hash) = b.texture_hash {
                out.push_bind_texture(0, hash);
            }
            out.push_draw_indexed(TOPOLOGY_TRIANGLE_LIST, b.index_count, b.first_index, 0);
        }
    }
}

/// Converts a Saturn VDP1 quad's 4 inclusive integer pixel coordinates `[A, B, C, D]`
/// into continuous GPU pixel-boundary coordinates suitable for top-left fill rasterization:
/// - Axis-aligned quads (including 1px strips and 1×1 dots, in any winding or flip) map
///   `[min_x..=max_x] × [min_y..=max_y]` cleanly to `[min_x, max_x + 1.0] × [min_y, max_y + 1.0]`.
/// - General distorted/rotated/perspective quads shift to pixel centers `(+0.5, +0.5)` and
///   expand edges outward by `0.5` pixel (clamped miter) so inclusive Saturn perimeter pixels
///   are covered cleanly without right/bottom 1px shrinkage.
pub(crate) fn expand_inclusive_quad(verts: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    let min_x = verts[0][0].min(verts[1][0]).min(verts[2][0]).min(verts[3][0]);
    let max_x = verts[0][0].max(verts[1][0]).max(verts[2][0]).max(verts[3][0]);
    let min_y = verts[0][1].min(verts[1][1]).min(verts[2][1]).min(verts[3][1]);
    let max_y = verts[0][1].max(verts[1][1]).max(verts[2][1]).max(verts[3][1]);

    const EPS: f32 = 1e-4;
    let is_axis_aligned = verts.iter().all(|v| {
        ((v[0] - min_x).abs() < EPS || (v[0] - max_x).abs() < EPS)
            && ((v[1] - min_y).abs() < EPS || (v[1] - max_y).abs() < EPS)
    }) && (0..4).all(|i| {
        let a = verts[i];
        let b = verts[(i + 1) & 3];
        (b[0] - a[0]).abs() < EPS || (b[1] - a[1]).abs() < EPS
    });

    if is_axis_aligned {
        let span_x = max_x - min_x;
        let span_y = max_y - min_y;
        if span_x > EPS && span_y > EPS {
            let mut out = verts;
            for v in &mut out {
                v[0] = if (v[0] - max_x).abs() < EPS {
                    max_x + 1.0
                } else {
                    min_x
                };
                v[1] = if (v[1] - max_y).abs() < EPS {
                    max_y + 1.0
                } else {
                    min_y
                };
            }
            return out;
        }
        if span_x <= EPS && span_y <= EPS {
            return [
                [min_x, min_y],
                [min_x + 1.0, min_y],
                [min_x + 1.0, min_y + 1.0],
                [min_x, min_y + 1.0],
            ];
        }
        if span_y <= EPS {
            let e01_spans_x = (verts[1][0] - verts[0][0]).abs() > EPS;
            let mut out = verts;
            for (i, v) in out.iter_mut().enumerate() {
                v[0] = if (v[0] - max_x).abs() < EPS {
                    max_x + 1.0
                } else {
                    min_x
                };
                let is_bottom = if e01_spans_x {
                    i == 2 || i == 3
                } else {
                    i == 1 || i == 2
                };
                v[1] = if is_bottom { min_y + 1.0 } else { min_y };
            }
            return out;
        }
        let e01_spans_y = (verts[1][1] - verts[0][1]).abs() > EPS;
        let mut out = verts;
        for (i, v) in out.iter_mut().enumerate() {
            v[1] = if (v[1] - max_y).abs() < EPS {
                max_y + 1.0
            } else {
                min_y
            };
            let is_right = if e01_spans_y {
                i == 2 || i == 3
            } else {
                i == 1 || i == 2
            };
            v[0] = if is_right { min_x + 1.0 } else { min_x };
        }
        return out;
    }

    // General distorted / rotated / perspective quad: determine screen-space winding (+X right, +Y down).
    let mut signed_area2 = 0.0f32;
    for i in 0..4 {
        let a = verts[i];
        let b = verts[(i + 1) & 3];
        signed_area2 += a[0] * b[1] - b[0] * a[1];
    }

    if signed_area2.abs() < 1e-3 {
        let mut best_d2 = 0.0f32;
        let mut p0 = verts[0];
        let mut p1 = verts[1];
        for i in 0..4 {
            for j in (i + 1)..4 {
                let dx = verts[j][0] - verts[i][0];
                let dy = verts[j][1] - verts[i][1];
                let d2 = dx * dx + dy * dy;
                if d2 > best_d2 {
                    best_d2 = d2;
                    p0 = verts[i];
                    p1 = verts[j];
                }
            }
        }
        if best_d2 < 1e-6 {
            return [
                [min_x, min_y],
                [min_x + 1.0, min_y],
                [min_x + 1.0, min_y + 1.0],
                [min_x, min_y + 1.0],
            ];
        }
        let len = sqrt_f32(best_d2);
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        // Distinguish truly collinear degenerate quads from zero-net-area self-intersecting (bowtie) quads.
        let mut max_perp = 0.0f32;
        for v in verts {
            let cross = ((v[0] - p0[0]) * dy - (v[1] - p0[1]) * dx).abs();
            if cross > max_perp {
                max_perp = cross;
            }
        }
        if max_perp > 0.05 * len {
            return [
                [verts[0][0] + 0.5, verts[0][1] + 0.5],
                [verts[1][0] + 0.5, verts[1][1] + 0.5],
                [verts[2][0] + 0.5, verts[2][1] + 0.5],
                [verts[3][0] + 0.5, verts[3][1] + 0.5],
            ];
        }
        let inv = 0.5 / len;
        let nx = -dy * inv;
        let ny = dx * inv;
        let ex0 = p0[0] + 0.5 - dx * inv;
        let ey0 = p0[1] + 0.5 - dy * inv;
        let ex1 = p1[0] + 0.5 + dx * inv;
        let ey1 = p1[1] + 0.5 + dy * inv;
        return [
            [ex0 - nx, ey0 - ny],
            [ex1 - nx, ey1 - ny],
            [ex1 + nx, ey1 + ny],
            [ex0 + nx, ey0 + ny],
        ];
    }

    let sign = if signed_area2 > 0.0 { 1.0f32 } else { -1.0f32 };
    let mut edge_normals: [Option<[f32; 2]>; 4] = [None; 4];
    for i in 0..4 {
        let a = verts[i];
        let b = verts[(i + 1) & 3];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len2 = dx * dx + dy * dy;
        if len2 > 1e-6 {
            let inv_len = sign / sqrt_f32(len2);
            edge_normals[i] = Some([dy * inv_len, -dx * inv_len]);
        }
    }

    let mut out = verts;
    for i in 0..4 {
        let mut prev_n = None;
        for step in 1..=4 {
            let e = (i + 4 - step) & 3;
            if let Some(n) = edge_normals[e] {
                prev_n = Some(n);
                break;
            }
        }
        let mut next_n = None;
        for step in 0..4 {
            let e = (i + step) & 3;
            if let Some(n) = edge_normals[e] {
                next_n = Some(n);
                break;
            }
        }
        let [ox, oy] = match (prev_n, next_n) {
            (Some(np), Some(nn)) => {
                let sx = np[0] + nn[0];
                let sy = np[1] + nn[1];
                let dot = np[0] * nn[0] + np[1] * nn[1];
                let denom = 1.0 + dot;
                if denom > 0.25 {
                    let scale = 0.5 / denom;
                    let mut mx = sx * scale;
                    let mut my = sy * scale;
                    let mlen2 = mx * mx + my * my;
                    if mlen2 > 1.0 {
                        let clamp_s = 1.0 / sqrt_f32(mlen2);
                        mx *= clamp_s;
                        my *= clamp_s;
                    }
                    [mx, my]
                } else {
                    [nn[0] * 0.5, nn[1] * 0.5]
                }
            }
            (Some(n), None) | (None, Some(n)) => [n[0] * 0.5, n[1] * 0.5],
            (None, None) => [0.0, 0.0],
        };
        out[i] = [verts[i][0] + 0.5 + ox, verts[i][1] + 0.5 + oy];
    }
    out
}

#[inline]
fn resolve_untextured_cmdcolr(
    cmdcolr: u16,
    sp_dec: &SpriteDecoder,
    vdp2: &Vdp2,
    cram_lut: Option<&[u32; 2048]>,
) -> Option<([f32; 4], bool)> {
    let sp = sp_dec.decode_opt_lut(cmdcolr, vdp2, cram_lut);
    if !sp.visible || sp.priority == 0 {
        return None;
    }
    Some((
        [
            sp.rgb[0] as f32 / 255.0,
            sp.rgb[1] as f32 / 255.0,
            sp.rgb[2] as f32 / 255.0,
            1.0,
        ],
        sp.is_rgb,
    ))
}

#[inline]
fn untextured_corner_color(
    base_rgba: [f32; 4],
    cmdcolr: u16,
    is_rgb: bool,
    gouraud: Option<[u16; 4]>,
    corner: usize,
) -> [f32; 4] {
    let Some(g) = gouraud else {
        return base_rgba;
    };
    if is_rgb && (cmdcolr & 0x8000) != 0 {
        let [gr, gg, gb] = decode_gouraud_5bit(g[corner]);
        let r = clamp_i32((cmdcolr & 0x1F) as i32 + gr - 16, 0, 31) as f32 / 31.0;
        let g_ch = clamp_i32(((cmdcolr >> 5) & 0x1F) as i32 + gg - 16, 0, 31) as f32 / 31.0;
        let b = clamp_i32(((cmdcolr >> 10) & 0x1F) as i32 + gb - 16, 0, 31) as f32 / 31.0;
        [r, g_ch, b, 1.0]
    } else {
        let tint = decode_gouraud_tint(g[corner]);
        [
            (base_rgba[0] + tint[0]).clamp(0.0, 1.0),
            (base_rgba[1] + tint[1]).clamp(0.0, 1.0),
            (base_rgba[2] + tint[2]).clamp(0.0, 1.0),
            1.0,
        ]
    }
}

#[inline]
fn hash_rgba_texture(width: u16, height: u16, rgba: &[u8], seed: u64) -> u64 {
    let dim_seed = seed ^ (((width as u64) << 16) | (height as u64));
    xxhash64(rgba, dim_seed)
}
