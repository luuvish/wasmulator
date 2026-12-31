// SPDX-License-Identifier: MIT
//! Phase 16 Sega Saturn VDP1 & VDP2 `SHADER_SATURN_VDP1` (`ShaderPipelineId::SaturnVdp1 = 6`)
//! WGSL shader, locked `WGP1` wire helpers, `wgpu` GPU pipeline/target state, and deterministic
//! CPU `SoftwareFallback` rasterizer.
//!
//! Matches the locked Phase 16 wire contract verified in `crates/chips/saturn-vdp/src/emitter.rs`
//! and `apps/web/src/renderer/` (`shaders/saturn_vdp1.wgsl`, `saturn-vdp1-shaders.ts`,
//! `gpu-command-decoder.ts`, `webgpu-backend.ts`):
//! - Default native resolution `(320, 224)` (or dynamic `16..=704 × 16..=512` from Slot 0
//!   `viewport_params[0..2]`), scaled cleanly at `1×..=4×`.
//! - Vertex stride = `48` bytes (`12 × f32` LE):
//!   - `@location(0) pos: vec4<f32>` = `[x_ndc, y_ndc, depth_z, q_persp]`
//!   - `@location(1) uv_tex: vec4<f32>` = `[u * q_persp, v * q_persp, tex_mode_f, mesh_flags_f]`
//!   - `@location(2) gouraud_color: vec4<f32>` = `[r, g, b, alpha]`
//! - Slot 0 Uniform Buffer = `64` bytes (`16 × f32`/`u32` LE):
//!   - `viewport_params: [f32; 4]` = `[base_width, base_height, internal_scale, mesh_smooth_alpha]`
//!   - `clip_rect: [f32; 4]` = `[clip_x0, clip_y0, clip_x1, clip_y1]`
//!   - `color_offset: [f32; 4]` = `[off_r, off_g, off_b, cc_ratio]`
//!   - `flags_ext: [u32; 4]` = `[pass_kind, blend_mode, flags, priority_level]`
//! - `BindPipeline(ShaderPipelineId::SaturnVdp1, flags)` (`u16` bits `0..=8`):
//!   - `bits 0..=2`: `blend_mode` (`0=opaque, 1=half_trans, 2=additive, 3=ratio_alpha, 4=shadow`)
//!   - `bits 3..=4`: `pass_kind` (`0=VDP1_RTT, 1=VDP2_COMPOSITE, 2=DIRECT_PRESENT`)
//!   - `bits 5..=8`: `flags_ext[2]` (`clip_inside, clip_outside, mesh_smooth, cram_shadow`)
//! - Virtual RTT (`Pass 0`: `rt=1` + `CaptureVirtualRtt(1, ...)` -> `Pass 1`: `rt=0` +
//!   `BindVirtualRtt(0, 1)`) with `4` Virtual RTT pool slots (`render_target_id = 1..=4`).

use std::collections::HashMap;

use wasmulator_core_api::{GpuCommandIter, GpuCommandOpcode};

use crate::n64_rdp::SwTexture;

/// Default native 1× Sega Saturn framebuffer dimensions (`320×224`).
pub(crate) const SATURN_VDP1_BASE_WIDTH: u16 = 320;
pub(crate) const SATURN_VDP1_BASE_HEIGHT: u16 = 224;
pub(crate) const SATURN_VDP1_MIN_WIDTH: u16 = 16;
pub(crate) const SATURN_VDP1_MAX_WIDTH: u16 = 704;
pub(crate) const SATURN_VDP1_MIN_HEIGHT: u16 = 16;
pub(crate) const SATURN_VDP1_MAX_HEIGHT: u16 = 512;

/// Locked `SHADER_SATURN_VDP1` vertex stride (`12 × f32 LE = 48 bytes`).
pub(crate) const SATURN_VDP1_VERTEX_STRIDE: u64 = 48;
/// Locked `SHADER_SATURN_VDP1` Uniform Slot 0 payload length (`64 bytes LE`).
pub(crate) const SATURN_VDP1_UNIFORM_SLOT0_BYTES: usize = 64;
/// Number of offscreen Sega Saturn Virtual RTT targets (`render_target_id = 1..=4`).
pub(crate) const SATURN_VIRTUAL_RTT_POOL_SIZE: usize = 4;

/// Locked `flags_ext[0]` (`pass_kind`) constants.
pub(crate) const SATURN_PASS_VDP1_RTT: u32 = 0;
#[allow(dead_code)]
pub(crate) const SATURN_PASS_VDP2_COMPOSITE: u32 = 1;
#[allow(dead_code)]
pub(crate) const SATURN_PASS_DIRECT_PRESENT: u32 = 2;

/// Locked `flags_ext[1]` & `BindPipeline.flags` bits `0..=2` (`blend_mode`) constants.
pub(crate) const SATURN_BLEND_OPAQUE: u32 = 0;
pub(crate) const SATURN_BLEND_HALF_TRANS: u32 = 1;
pub(crate) const SATURN_BLEND_ADDITIVE: u32 = 2;
pub(crate) const SATURN_BLEND_RATIO_ALPHA: u32 = 3;
pub(crate) const SATURN_BLEND_SHADOW: u32 = 4;

/// Locked vertex `uv_tex.z` (`tex_mode_f`) constants.
pub(crate) const SATURN_TEX_MODE_UNTEXTURED: u32 = 0;
#[allow(dead_code)]
pub(crate) const SATURN_TEX_MODE_VDP1_SPRITE: u32 = 1;
#[allow(dead_code)]
pub(crate) const SATURN_TEX_MODE_VDP2_PLANE: u32 = 2;
#[allow(dead_code)]
pub(crate) const SATURN_TEX_MODE_VDP1_RTT_BLIT: u32 = 3;

/// Locked vertex `uv_tex.w` (`mesh_flags_f`) bitmask constants.
pub(crate) const SATURN_MESH_FLAG_DITHER: u32 = 1 << 0;
pub(crate) const SATURN_MESH_FLAG_SMOOTH_ALPHA: u32 = 1 << 1;
pub(crate) const SATURN_MESH_FLAG_HALF_LUMINANCE: u32 = 1 << 2;
pub(crate) const SATURN_MESH_FLAG_HALF_TRANSPARENT: u32 = 1 << 3;
pub(crate) const SATURN_MESH_FLAG_GOURAUD_ACTIVE: u32 = 1 << 4;
pub(crate) const SATURN_MESH_FLAG_SHADOW_SPRITE: u32 = 1 << 5;

/// Locked Uniform Slot 0 `flags_ext[2]` (`flags`) & `BindPipeline.flags` bits `5..=8` constants.
pub(crate) const SATURN_FLAG_CLIP_INSIDE: u32 = 1 << 0;
pub(crate) const SATURN_FLAG_CLIP_OUTSIDE: u32 = 1 << 1;
pub(crate) const SATURN_FLAG_VDP1_MESH_SMOOTH: u32 = 1 << 2;
pub(crate) const SATURN_FLAG_CRAM_SHADOW: u32 = 1 << 3;

/// Dedicated Phase 16 host `wgpu` WGSL `SHADER_SATURN_VDP1` pipeline (`ShaderPipelineId = 6`),
/// kept byte-exact with `apps/web/src/renderer/shaders/saturn_vdp1.wgsl`.
pub(crate) const SATURN_VDP1_WGSL: &str = r#"// SPDX-License-Identifier: MIT
// Dedicated Phase 16 WebGPU WGSL SHADER_SATURN_VDP1 pipeline (ShaderPipelineId = 6):
// - Locked 48-byte SaturnVdp1Vertex layout:
//     @location(0) pos: vec4<f32>           = [x_ndc, y_ndc, depth_z, q_persp]
//     @location(1) uv_tex: vec4<f32>        = [u * q_persp, v * q_persp, tex_mode_f, mesh_flags_f]
//     @location(2) gouraud_color: vec4<f32> = [r, g, b, alpha]
// - Locked Uniform Slot 0 (64 B):
//     viewport_params: vec4<f32> = [base_width, base_height, internal_scale, mesh_smooth_alpha]
//     clip_rect:       vec4<f32> = [clip_x0, clip_y0, clip_x1, clip_y1]
//     color_offset:    vec4<f32> = [off_r, off_g, off_b, cc_ratio]
//     flags_ext:       vec4<u32> = [pass_kind, blend_mode, flags, priority_level]
// - Supports distorted-quad projective UV recovery (uv = uv_q / max(q_persp, 1e-6)),
//   VDP1 system/user clipping windows, checkerboard mesh dither vs smooth 50% alpha toggle,
//   half-luminance, half-transparent, Gouraud shading, shadow sprites, VDP2 color offset &
//   ratio/additive compositing, 1x-4x internal resolution scaling, and VDP1 Virtual RTT.

struct SaturnVdp1UniformSlot0 {
  viewport_params: vec4<f32>,
  clip_rect: vec4<f32>,
  color_offset: vec4<f32>,
  flags_ext: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u0: SaturnVdp1UniformSlot0;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsIn {
  @location(0) pos: vec4<f32>,
  @location(1) uv_tex: vec4<f32>,
  @location(2) gouraud_color: vec4<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv_q: vec2<f32>,
  @location(1) q_persp: f32,
  @location(2) tex_mode_f: f32,
  @location(3) mesh_flags_f: f32,
  @location(4) gouraud_color: vec4<f32>,
};

@vertex
fn vs_saturn_vdp1(in: VsIn) -> VsOut {
  var out: VsOut;
  let depth_z = clamp(in.pos.z, 0.0, 1.0);
  out.pos = vec4<f32>(in.pos.x, in.pos.y, depth_z, 1.0);
  out.uv_q = in.uv_tex.xy;
  out.q_persp = max(in.pos.w, 0.000001);
  out.tex_mode_f = in.uv_tex.z;
  out.mesh_flags_f = in.uv_tex.w;
  out.gouraud_color = in.gouraud_color;
  return out;
}

@fragment
fn fs_saturn_vdp1(in: VsOut) -> @location(0) vec4<f32> {
  // Distorted-quad projective UV recovery in uniform control flow prior to textureSample
  let uv = in.uv_q / max(in.q_persp, 0.000001);
  let sampled = textureSample(u_tex, u_sampler, uv);

  let internal_scale = max(u0.viewport_params.z, 1.0);
  let base_pos = in.pos.xy / internal_scale;
  let flags = u0.flags_ext.z;
  let clip_inside = (flags & 1u) != 0u;
  let clip_outside = (flags & 2u) != 0u;
  let in_clip_rect =
    base_pos.x >= u0.clip_rect.x &&
    base_pos.y >= u0.clip_rect.y &&
    base_pos.x <= u0.clip_rect.z &&
    base_pos.y <= u0.clip_rect.w;
  if (clip_inside && !in_clip_rect) {
    discard;
  }
  if (clip_outside && in_clip_rect) {
    discard;
  }

  let tex_mode = u32(max(0.0, floor(in.tex_mode_f + 0.5)));
  let mesh_flags = u32(max(0.0, floor(in.mesh_flags_f + 0.5)));
  let blend_mode = u0.flags_ext.y;

  var rgb = clamp(in.gouraud_color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  var alpha = clamp(in.gouraud_color.a, 0.0, 1.0);

  if (tex_mode != 0u) {
    if (sampled.a < 0.01) {
      discard;
    }
    rgb = sampled.rgb;
    alpha = sampled.a * clamp(in.gouraud_color.a, 0.0, 1.0);
  }

  // Mesh transparency: checkerboard dither vs smooth 50% alpha toggle
  if ((mesh_flags & 1u) != 0u) {
    let smooth_mesh =
      ((mesh_flags & 2u) != 0u) ||
      (u0.viewport_params.w >= 0.5) ||
      ((flags & 4u) != 0u);
    if (smooth_mesh) {
      alpha = alpha * 0.5;
    } else {
      let cx = u32(floor(max(0.0, in.pos.x)));
      let cy = u32(floor(max(0.0, in.pos.y)));
      if (((cx + cy) & 1u) == 1u) {
        discard;
      }
    }
  }

  // Half-luminance (mesh_flags bit 2)
  if ((mesh_flags & 4u) != 0u) {
    rgb = rgb * 0.5;
  }

  // Textured Gouraud signed additive tint (mesh_flags bit 4)
  if ((mesh_flags & 16u) != 0u && tex_mode != 0u) {
    rgb = clamp(rgb + in.gouraud_color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  }

  // Half-transparent (mesh_flags bit 3)
  if ((mesh_flags & 8u) != 0u) {
    alpha = alpha * 0.5;
  }

  // Ratio alpha blend scaling (blend_mode == 3)
  if (blend_mode == 3u) {
    alpha = alpha * clamp(u0.color_offset.w, 0.0, 1.0);
  }

  // Shadow sprite (mesh_flags bit 5 or blend_mode == 4): darken destination by 0.5
  let is_shadow = ((mesh_flags & 32u) != 0u) || (blend_mode == 4u);
  if (is_shadow) {
    rgb = vec3<f32>(0.0, 0.0, 0.0);
    alpha = 0.5;
  } else {
    // VDP2 Color Offset (color_offset.rgb)
    rgb = clamp(rgb + u0.color_offset.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if ((flags & 8u) != 0u) {
      rgb = rgb * 0.5;
    }
  }

  // Keep all 64 bytes of Uniform Slot 0 statically live
  let _keep = (u0.viewport_params.x + u0.viewport_params.y + f32(u0.flags_ext.x + u0.flags_ext.w)) * 0.0;
  return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(alpha + _keep, 0.0, 1.0));
}
"#;

/// Cache key identifying a unique `SHADER_SATURN_VDP1` `wgpu::RenderPipeline` configuration.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SaturnPipelineKey {
    pub topology: u8,
    /// `0=None`, `1=Uint16`, `2=Uint32` (only set for indexed strip topologies `2` / `4`).
    pub strip_index_fmt: u8,
    /// Effective hardware blend mode (`0=opaque, 1=half_trans, 2=additive, 3=ratio_alpha, 4=shadow`).
    pub blend_mode: u8,
}

/// Unpacks `BindPipeline(ShaderPipelineId::SaturnVdp1, flags)` into `(blend_mode, pass_kind, uniform_flags)`.
#[inline]
pub(crate) const fn unpack_saturn_bind_flags(flags: u16) -> (u32, u32, u32) {
    let raw_blend = (flags & 0x7) as u32;
    let blend_mode = if raw_blend > SATURN_BLEND_SHADOW {
        SATURN_BLEND_SHADOW
    } else {
        raw_blend
    };
    let raw_pass = ((flags >> 3) & 0x3) as u32;
    let pass_kind = if raw_pass > SATURN_PASS_DIRECT_PRESENT {
        SATURN_PASS_DIRECT_PRESENT
    } else {
        raw_pass
    };
    let uniform_flags = ((flags >> 5) & 0xF) as u32;
    (blend_mode, pass_kind, uniform_flags)
}

/// Resolves the effective hardware blend mode matching `apps/web/src/renderer/webgpu-backend.ts`.
///
/// When `blend_mode == OPAQUE` and smooth mesh alpha is enabled via `viewport_params[3] >= 0.5`
/// or `flags_ext[2] & VDP1_MESH_SMOOTH`, promotes to `HALF_TRANS` so smooth 50% alpha meshes
/// blend onto the target instead of overwriting with raw alpha = 0.5.
#[inline]
pub(crate) const fn effective_saturn_blend_mode(
    blend_mode: u32,
    mesh_smooth_param: bool,
    uniform_flags: u32,
) -> u8 {
    if blend_mode == SATURN_BLEND_OPAQUE {
        if mesh_smooth_param || (uniform_flags & SATURN_FLAG_VDP1_MESH_SMOOTH) != 0 {
            SATURN_BLEND_HALF_TRANS as u8
        } else {
            SATURN_BLEND_OPAQUE as u8
        }
    } else if blend_mode > SATURN_BLEND_SHADOW {
        SATURN_BLEND_SHADOW as u8
    } else {
        blend_mode as u8
    }
}

/// Maps WGP1 topology code (`0..=4`) to `wgpu::PrimitiveTopology`.
#[inline]
pub(crate) const fn map_saturn_topology(topology: u8) -> wgpu::PrimitiveTopology {
    match topology {
        0 => wgpu::PrimitiveTopology::PointList,
        1 => wgpu::PrimitiveTopology::LineList,
        2 => wgpu::PrimitiveTopology::LineStrip,
        4 => wgpu::PrimitiveTopology::TriangleStrip,
        _ => wgpu::PrimitiveTopology::TriangleList,
    }
}

/// Resolves a [`SaturnPipelineKey`] from WGP1 draw topology, optional index format, and effective blend mode.
#[inline]
pub(crate) const fn resolve_saturn_pipeline_key(
    topology: u32,
    indexed_format: Option<wgpu::IndexFormat>,
    effective_blend_mode: u8,
) -> SaturnPipelineKey {
    let topo = match topology {
        0..=4 => topology as u8,
        _ => 3,
    };
    let strip_index_fmt = if topo == 2 || topo == 4 {
        match indexed_format {
            Some(wgpu::IndexFormat::Uint16) => 1,
            Some(wgpu::IndexFormat::Uint32) => 2,
            None => 0,
        }
    } else {
        0
    };
    SaturnPipelineKey {
        topology: topo,
        strip_index_fmt,
        blend_mode: if effective_blend_mode > SATURN_BLEND_SHADOW as u8 {
            SATURN_BLEND_SHADOW as u8
        } else {
            effective_blend_mode
        },
    }
}

/// Maps Sega Saturn Virtual RTT `render_target_id` (`1..=4`) to 0-based GPU pool index (`0..=3`).
#[inline]
pub(crate) const fn resolve_saturn_rtt_index(rtt_id: u32) -> usize {
    if rtt_id >= 1 && rtt_id <= SATURN_VIRTUAL_RTT_POOL_SIZE as u32 {
        (rtt_id - 1) as usize
    } else {
        (rtt_id as usize) % SATURN_VIRTUAL_RTT_POOL_SIZE
    }
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32_le(bytes, off))
}

#[inline]
fn write_u32_le(bytes: &mut [u8], off: usize, val: u32) {
    bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn write_f32_le(bytes: &mut [u8], off: usize, val: f32) {
    bytes[off..off + 4].copy_from_slice(&val.to_bits().to_le_bytes());
}

/// Builds a default locked `64`-byte Uniform Slot 0 payload for `SHADER_SATURN_VDP1`.
pub(crate) fn default_saturn_slot0_bytes(
    scale: u8,
    base_w: u16,
    base_h: u16,
) -> [u8; SATURN_VDP1_UNIFORM_SLOT0_BYTES] {
    let mut out = [0u8; SATURN_VDP1_UNIFORM_SLOT0_BYTES];
    // viewport_params: [base_width, base_height, internal_scale, mesh_smooth_alpha]
    write_f32_le(&mut out, 0, base_w as f32);
    write_f32_le(&mut out, 4, base_h as f32);
    write_f32_le(&mut out, 8, scale.clamp(1, 4) as f32);
    write_f32_le(&mut out, 12, 0.0);
    // clip_rect: unclipped sentinel [-1, -1, 4096, 4096]
    write_f32_le(&mut out, 16, -1.0);
    write_f32_le(&mut out, 20, -1.0);
    write_f32_le(&mut out, 24, 4096.0);
    write_f32_le(&mut out, 28, 4096.0);
    // color_offset: [0, 0, 0, cc_ratio = 1.0]
    write_f32_le(&mut out, 32, 0.0);
    write_f32_le(&mut out, 36, 0.0);
    write_f32_le(&mut out, 40, 0.0);
    write_f32_le(&mut out, 44, 1.0);
    // flags_ext: [VDP1_RTT, OPAQUE, 0, 0]
    write_u32_le(&mut out, 48, SATURN_PASS_VDP1_RTT);
    write_u32_le(&mut out, 52, SATURN_BLEND_OPAQUE);
    write_u32_le(&mut out, 56, 0);
    write_u32_le(&mut out, 60, 0);
    out
}

/// Probes a `WGP1` `SHADER_SATURN_VDP1` stream for its active 1× display dimensions
/// (`viewport_params[0..2]`), defaulting cleanly to `(320, 224)`.
pub(crate) fn detect_saturn_display_dimensions(cmd_bytes: &[u8]) -> (u16, u16) {
    for cmd in GpuCommandIter::new(cmd_bytes) {
        if cmd.opcode == GpuCommandOpcode::SetUniforms && cmd.payload.len() >= 8 {
            let slot = read_u32_le(cmd.payload, 0);
            let data_len = read_u32_le(cmd.payload, 4) as usize;
            let data = &cmd.payload[8..cmd.payload.len().min(8 + data_len)];
            if slot == 0 && data.len() >= SATURN_VDP1_UNIFORM_SLOT0_BYTES {
                let wf = read_f32_le(data, 0);
                let hf = read_f32_le(data, 4);
                if wf.is_finite() && hf.is_finite() {
                    let w = wf.round() as i32;
                    let h = hf.round() as i32;
                    if w >= SATURN_VDP1_MIN_WIDTH as i32
                        && w <= SATURN_VDP1_MAX_WIDTH as i32
                        && h >= SATURN_VDP1_MIN_HEIGHT as i32
                        && h <= SATURN_VDP1_MAX_HEIGHT as i32
                    {
                        return (w as u16, h as u16);
                    }
                }
            }
        }
    }
    (SATURN_VDP1_BASE_WIDTH, SATURN_VDP1_BASE_HEIGHT)
}

/// Telemetry returned by [`execute_saturn_vdp1_software`].
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct SwSaturnVdp1Counters {
    pub command_count: u32,
    pub pass_count: u32,
    pub draw_calls: u32,
    pub textures_uploaded: u32,
    pub texture_cache_hits: u32,
    pub rtt_captures: u32,
    pub rtt_binds: u32,
    pub last_pipeline_flags: u16,
}

#[derive(Copy, Clone)]
struct SwSaturnSlot0 {
    viewport_params: [f32; 4],
    clip_rect: [f32; 4],
    color_offset: [f32; 4],
    flags_ext: [u32; 4],
}

impl SwSaturnSlot0 {
    fn from_bytes(bytes: &[u8]) -> Self {
        let rf = |off: usize| read_f32_le(bytes, off);
        let ru = |off: usize| read_u32_le(bytes, off);
        Self {
            viewport_params: [rf(0), rf(4), rf(8), rf(12)],
            clip_rect: [rf(16), rf(20), rf(24), rf(28)],
            color_offset: [rf(32), rf(36), rf(40), rf(44)],
            flags_ext: [ru(48), ru(52), ru(56), ru(60)],
        }
    }
}

#[inline]
fn quantize_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
}

fn sample_saturn_texture(tex: &SwTexture, u: f32, v: f32) -> [f32; 4] {
    let tw = tex.width as i32;
    let th = tex.height as i32;
    if tw <= 0 || th <= 0 || tex.rgba.len() < (tw as usize) * (th as usize) * 4 {
        return [1.0; 4];
    }
    let su = u.clamp(0.0, 1.0);
    let sv = v.clamp(0.0, 1.0);

    let read_px = |tx: i32, ty: i32| -> [f32; 4] {
        let cx = tx.clamp(0, tw - 1) as usize;
        let cy = ty.clamp(0, th - 1) as usize;
        let off = (cy * (tw as usize) + cx) * 4;
        [
            tex.rgba[off] as f32 / 255.0,
            tex.rgba[off + 1] as f32 / 255.0,
            tex.rgba[off + 2] as f32 / 255.0,
            tex.rgba[off + 3] as f32 / 255.0,
        ]
    };

    let linear = (tex.flags & 1) != 0;
    if !linear || (tw == 1 && th == 1) {
        let tx = ((su * tw as f32).floor() as i32).clamp(0, tw - 1);
        let ty = ((sv * th as f32).floor() as i32).clamp(0, th - 1);
        return read_px(tx, ty);
    }

    let fx = su * tw as f32 - 0.5;
    let fy = sv * th as f32 - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx_frac = fx - x0 as f32;
    let ty_frac = fy - y0 as f32;

    let c00 = read_px(x0, y0);
    let c10 = read_px(x0 + 1, y0);
    let c01 = read_px(x0, y0 + 1);
    let c11 = read_px(x0 + 1, y0 + 1);

    let mut out = [0.0f32; 4];
    for ch in 0..4 {
        let top = c00[ch] + (c10[ch] - c00[ch]) * tx_frac;
        let bot = c01[ch] + (c11[ch] - c01[ch]) * tx_frac;
        out[ch] = top + (bot - top) * ty_frac;
    }
    out
}

/// Deterministic CPU `SoftwareFallback` rasterizer for `SHADER_SATURN_VDP1` (`ShaderPipelineId = 6`).
///
/// Mirrors `SATURN_VDP1_WGSL` and `wgpu` blend equations bit-for-bit:
/// - 48-byte `SaturnVdp1Vertex` (`pos`, `uv_tex`, `gouraud_color`) & 64-byte Slot 0 uniform
/// - Distorted-quad projective UV recovery (`uv = uv_q / max(q_persp, 1e-6)`)
/// - System scissor & user clipping windows (`clip_inside` / `clip_outside` in base pixels)
/// - Mesh transparency: authentic checkerboard dither vs smooth 50% alpha toggle
/// - Half-luminance, half-transparent, textured Gouraud signed tint, shadow sprite darkening,
///   VDP2 Color Offset, `CRAM_SHADOW`, and all 5 blend modes (`opaque`, `half_trans`, `additive`,
///   `ratio_alpha`, `shadow`)
/// - `1×..=4×` internal resolution scaling and Virtual RTT Pass 0 (`rt=1..=4`) -> Pass 1 (`rt=0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_saturn_vdp1_software(
    cmd_bytes: &[u8],
    base_w: u16,
    base_h: u16,
    target_w: u16,
    target_h: u16,
    scale: u8,
    tex_cache: &mut HashMap<u64, SwTexture>,
    virtual_rtt_rgba: &mut [Vec<u8>],
) -> (Vec<u8>, SwSaturnVdp1Counters) {
    let w = target_w as usize;
    let h = target_h as usize;
    let byte_len = w * h * 4;

    // Fresh primary target cleared to opaque black.
    let mut primary_rgba = vec![0u8; byte_len];
    for chunk in primary_rgba.chunks_exact_mut(4) {
        chunk[3] = 0xFF;
    }

    let mut slot0 = SwSaturnSlot0::from_bytes(&default_saturn_slot0_bytes(scale, base_w, base_h));

    let mut viewport = [0.0f32, 0.0, target_w as f32, target_h as f32];
    let mut scissor = [0i32, 0, target_w as i32, target_h as i32];
    let mut active_rt_id: u32 = 0;
    let mut bound_tex_hash: Option<u64> = None;
    let mut bound_rtt_slot: Option<usize> = None;
    let mut cur_vertices: Vec<u8> = Vec::new();
    let mut cur_stride: usize = SATURN_VDP1_VERTEX_STRIDE as usize;
    let mut cur_indices: Vec<u8> = Vec::new();
    let mut cur_index_u32 = false;

    let mut counters = SwSaturnVdp1Counters::default();

    let resolve_cpu_slot = |rtt_id: u32, len: usize| -> usize {
        let idx = rtt_id as usize;
        if idx < len {
            idx
        } else {
            idx % len.max(1)
        }
    };

    // Unwritten Virtual RTTs initialize to transparent black `[0, 0, 0, 0]` so VDP2 back-plane
    // compositing cleanly discards unwritten VDP1 RTT pixels (`sampled.a < 0.01`).
    let ensure_rtt_buf = |rtts: &mut [Vec<u8>], slot: usize| {
        if rtts[slot].len() != byte_len {
            rtts[slot].clear();
            rtts[slot].resize(byte_len, 0);
        }
    };

    #[derive(Copy, Clone)]
    struct SwVert {
        sx: f32,
        sy: f32,
        q: f32,
        uv_qx: f32,
        uv_qy: f32,
        tex_mode_f: f32,
        mesh_flags_f: f32,
        gouraud: [f32; 4],
    }

    let read_vert = |verts: &[u8], stride: usize, idx: i32, vp: [f32; 4]| -> Option<SwVert> {
        if idx < 0 || stride < SATURN_VDP1_VERTEX_STRIDE as usize {
            return None;
        }
        let base_off = (idx as usize).checked_mul(stride)?;
        if base_off + (SATURN_VDP1_VERTEX_STRIDE as usize) > verts.len() {
            return None;
        }
        let rf = |o: usize| read_f32_le(verts, base_off + o);
        let ndc_x = rf(0);
        let ndc_y = rf(4);
        Some(SwVert {
            sx: vp[0] + (ndc_x * 0.5 + 0.5) * vp[2],
            sy: vp[1] + (0.5 - ndc_y * 0.5) * vp[3],
            q: rf(12).max(1e-6),
            uv_qx: rf(16),
            uv_qy: rf(20),
            tex_mode_f: rf(24),
            mesh_flags_f: rf(28),
            gouraud: [rf(32), rf(36), rf(40), rf(44)],
        })
    };

    enum BoundSampleSource<'a> {
        Texture(&'a SwTexture),
        UnwrittenRtt,
        DefaultWhite,
    }

    #[allow(clippy::too_many_arguments)]
    let shade_and_write = |px: usize,
                           py: usize,
                           uv_qx: f32,
                           uv_qy: f32,
                           q_persp: f32,
                           tex_mode_f: f32,
                           mesh_flags_f: f32,
                           gr: f32,
                           gg: f32,
                           gb: f32,
                           ga: f32,
                           slot0: &SwSaturnSlot0,
                           source: &BoundSampleSource<'_>,
                           target_buf: &mut [u8]| {
        let internal_scale = slot0.viewport_params[2].max(1.0);
        let base_x = (px as f32 + 0.5) / internal_scale;
        let base_y = (py as f32 + 0.5) / internal_scale;
        let flags = slot0.flags_ext[2];
        let clip_inside = (flags & SATURN_FLAG_CLIP_INSIDE) != 0;
        let clip_outside = (flags & SATURN_FLAG_CLIP_OUTSIDE) != 0;
        let in_clip_rect = base_x >= slot0.clip_rect[0]
            && base_y >= slot0.clip_rect[1]
            && base_x <= slot0.clip_rect[2]
            && base_y <= slot0.clip_rect[3];
        if clip_inside && !in_clip_rect {
            return;
        }
        if clip_outside && in_clip_rect {
            return;
        }

        let tex_mode = (tex_mode_f + 0.5).floor().max(0.0) as u32;
        let mesh_flags = (mesh_flags_f + 0.5).floor().max(0.0) as u32;
        let blend_mode = slot0.flags_ext[1];

        let mut rgb = [gr.clamp(0.0, 1.0), gg.clamp(0.0, 1.0), gb.clamp(0.0, 1.0)];
        let mut alpha = ga.clamp(0.0, 1.0);

        if tex_mode != SATURN_TEX_MODE_UNTEXTURED {
            let safe_q = q_persp.max(1e-6);
            let u = uv_qx / safe_q;
            let v = uv_qy / safe_q;
            let sampled = match source {
                BoundSampleSource::Texture(t) => sample_saturn_texture(t, u, v),
                BoundSampleSource::UnwrittenRtt => [0.0, 0.0, 0.0, 0.0],
                BoundSampleSource::DefaultWhite => [1.0, 1.0, 1.0, 1.0],
            };
            if sampled[3] < 0.01 {
                return;
            }
            rgb = [sampled[0], sampled[1], sampled[2]];
            alpha = sampled[3] * ga.clamp(0.0, 1.0);
        }

        // Mesh transparency: checkerboard dither vs smooth 50% alpha toggle
        let smooth_mesh = (mesh_flags & SATURN_MESH_FLAG_SMOOTH_ALPHA) != 0
            || slot0.viewport_params[3] >= 0.5
            || (flags & SATURN_FLAG_VDP1_MESH_SMOOTH) != 0;
        if (mesh_flags & SATURN_MESH_FLAG_DITHER) != 0 {
            if smooth_mesh {
                alpha *= 0.5;
            } else if ((px + py) & 1) == 1 {
                return;
            }
        }

        // Half-luminance (mesh_flags bit 2)
        if (mesh_flags & SATURN_MESH_FLAG_HALF_LUMINANCE) != 0 {
            rgb[0] *= 0.5;
            rgb[1] *= 0.5;
            rgb[2] *= 0.5;
        }

        // Textured Gouraud signed additive tint (mesh_flags bit 4)
        if (mesh_flags & SATURN_MESH_FLAG_GOURAUD_ACTIVE) != 0
            && tex_mode != SATURN_TEX_MODE_UNTEXTURED
        {
            rgb[0] = (rgb[0] + gr).clamp(0.0, 1.0);
            rgb[1] = (rgb[1] + gg).clamp(0.0, 1.0);
            rgb[2] = (rgb[2] + gb).clamp(0.0, 1.0);
        }

        // Half-transparent (mesh_flags bit 3)
        if (mesh_flags & SATURN_MESH_FLAG_HALF_TRANSPARENT) != 0 {
            alpha *= 0.5;
        }

        // Ratio alpha blend scaling (blend_mode == 3)
        if blend_mode == SATURN_BLEND_RATIO_ALPHA {
            alpha *= slot0.color_offset[3].clamp(0.0, 1.0);
        }

        // Shadow sprite (mesh_flags bit 5 or blend_mode == 4): darken destination by 0.5
        let is_shadow =
            (mesh_flags & SATURN_MESH_FLAG_SHADOW_SPRITE) != 0 || blend_mode == SATURN_BLEND_SHADOW;
        if is_shadow {
            rgb = [0.0, 0.0, 0.0];
            alpha = 0.5;
        } else {
            // VDP2 Color Offset (color_offset.rgb)
            rgb[0] = (rgb[0] + slot0.color_offset[0]).clamp(0.0, 1.0);
            rgb[1] = (rgb[1] + slot0.color_offset[1]).clamp(0.0, 1.0);
            rgb[2] = (rgb[2] + slot0.color_offset[2]).clamp(0.0, 1.0);
            if (flags & SATURN_FLAG_CRAM_SHADOW) != 0 {
                rgb[0] *= 0.5;
                rgb[1] *= 0.5;
                rgb[2] *= 0.5;
            }
        }

        let src_r = rgb[0].clamp(0.0, 1.0);
        let src_g = rgb[1].clamp(0.0, 1.0);
        let src_b = rgb[2].clamp(0.0, 1.0);
        let src_a = alpha.clamp(0.0, 1.0);

        // Apply exact hardware blend state matching `SaturnVdp1GpuState::ensure_pipeline`.
        let eff_blend =
            effective_saturn_blend_mode(blend_mode, slot0.viewport_params[3] >= 0.5, flags) as u32;
        let off = (py * w + px) * 4;
        let (out_r, out_g, out_b, out_a) = match eff_blend {
            SATURN_BLEND_ADDITIVE => {
                let dr = target_buf[off] as f32 / 255.0;
                let dg = target_buf[off + 1] as f32 / 255.0;
                let db = target_buf[off + 2] as f32 / 255.0;
                let da = target_buf[off + 3] as f32 / 255.0;
                (
                    (src_r * src_a + dr).clamp(0.0, 1.0),
                    (src_g * src_a + dg).clamp(0.0, 1.0),
                    (src_b * src_a + db).clamp(0.0, 1.0),
                    (src_a + da * (1.0 - src_a)).clamp(0.0, 1.0),
                )
            }
            SATURN_BLEND_SHADOW => {
                let dr = target_buf[off] as f32 / 255.0;
                let dg = target_buf[off + 1] as f32 / 255.0;
                let db = target_buf[off + 2] as f32 / 255.0;
                let da = target_buf[off + 3] as f32 / 255.0;
                let inv_a = 1.0 - src_a;
                (
                    (dr * inv_a).clamp(0.0, 1.0),
                    (dg * inv_a).clamp(0.0, 1.0),
                    (db * inv_a).clamp(0.0, 1.0),
                    da,
                )
            }
            SATURN_BLEND_HALF_TRANS | SATURN_BLEND_RATIO_ALPHA => {
                let dr = target_buf[off] as f32 / 255.0;
                let dg = target_buf[off + 1] as f32 / 255.0;
                let db = target_buf[off + 2] as f32 / 255.0;
                let da = target_buf[off + 3] as f32 / 255.0;
                let inv_a = 1.0 - src_a;
                (
                    (src_r * src_a + dr * inv_a).clamp(0.0, 1.0),
                    (src_g * src_a + dg * inv_a).clamp(0.0, 1.0),
                    (src_b * src_a + db * inv_a).clamp(0.0, 1.0),
                    (src_a + da * inv_a).clamp(0.0, 1.0),
                )
            }
            _ => (src_r, src_g, src_b, src_a),
        };

        target_buf[off] = quantize_u8(out_r);
        target_buf[off + 1] = quantize_u8(out_g);
        target_buf[off + 2] = quantize_u8(out_b);
        target_buf[off + 3] = quantize_u8(out_a);
    };

    #[allow(clippy::too_many_arguments)]
    let rasterize_tri = |v0: SwVert,
                         mut v1: SwVert,
                         mut v2: SwVert,
                         slot0: &SwSaturnSlot0,
                         source: &BoundSampleSource<'_>,
                         scissor: [i32; 4],
                         target_buf: &mut [u8]| {
        let mut area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
        if area.abs() < 1e-5 {
            return;
        }
        if area < 0.0 {
            std::mem::swap(&mut v1, &mut v2);
            area = -area;
        }
        let inv_area = 1.0 / area;

        // Top-left fill convention (matching Metal/Vulkan/DX12 & `executeSaturnVdp1CpuReference`)
        // so shared quad diagonals are never cracked or double-blended.
        let is_top_left =
            |a: &SwVert, b: &SwVert| -> bool { b.sy < a.sy || (b.sy == a.sy && b.sx > a.sx) };
        let tl0 = is_top_left(&v1, &v2);
        let tl1 = is_top_left(&v2, &v0);
        let tl2 = is_top_left(&v0, &v1);

        let sc_min_x = scissor[0].clamp(0, w as i32);
        let sc_min_y = scissor[1].clamp(0, h as i32);
        let sc_max_x = (scissor[0] + scissor[2]).clamp(0, w as i32) - 1;
        let sc_max_y = (scissor[1] + scissor[3]).clamp(0, h as i32) - 1;
        if sc_max_x < sc_min_x || sc_max_y < sc_min_y {
            return;
        }

        let min_x = v0.sx.min(v1.sx).min(v2.sx).floor() as i32;
        let max_x = v0.sx.max(v1.sx).max(v2.sx).ceil() as i32;
        let min_y = v0.sy.min(v1.sy).min(v2.sy).floor() as i32;
        let max_y = v0.sy.max(v1.sy).max(v2.sy).ceil() as i32;

        let x_start = min_x.max(sc_min_x);
        let x_end = max_x.min(sc_max_x);
        let y_start = min_y.max(sc_min_y);
        let y_end = max_y.min(sc_max_y);

        for py in y_start..=y_end {
            let cy = py as f32 + 0.5;
            for px in x_start..=x_end {
                let cx = px as f32 + 0.5;
                let e0 = (v1.sx - cx) * (v2.sy - cy) - (v1.sy - cy) * (v2.sx - cx);
                let e1 = (v2.sx - cx) * (v0.sy - cy) - (v2.sy - cy) * (v0.sx - cx);
                let e2 = (v0.sx - cx) * (v1.sy - cy) - (v0.sy - cy) * (v1.sx - cx);
                if e0 < 0.0 || (e0 == 0.0 && !tl0) {
                    continue;
                }
                if e1 < 0.0 || (e1 == 0.0 && !tl1) {
                    continue;
                }
                if e2 < 0.0 || (e2 == 0.0 && !tl2) {
                    continue;
                }
                let w0 = e0 * inv_area;
                let w1 = e1 * inv_area;
                let w2 = e2 * inv_area;

                let q = w0 * v0.q + w1 * v1.q + w2 * v2.q;
                let uv_qx = w0 * v0.uv_qx + w1 * v1.uv_qx + w2 * v2.uv_qx;
                let uv_qy = w0 * v0.uv_qy + w1 * v1.uv_qy + w2 * v2.uv_qy;
                let tex_mode_f = w0 * v0.tex_mode_f + w1 * v1.tex_mode_f + w2 * v2.tex_mode_f;
                let mesh_flags_f =
                    w0 * v0.mesh_flags_f + w1 * v1.mesh_flags_f + w2 * v2.mesh_flags_f;
                let gr = w0 * v0.gouraud[0] + w1 * v1.gouraud[0] + w2 * v2.gouraud[0];
                let gg = w0 * v0.gouraud[1] + w1 * v1.gouraud[1] + w2 * v2.gouraud[1];
                let gb = w0 * v0.gouraud[2] + w1 * v1.gouraud[2] + w2 * v2.gouraud[2];
                let ga = w0 * v0.gouraud[3] + w1 * v1.gouraud[3] + w2 * v2.gouraud[3];

                shade_and_write(
                    px as usize,
                    py as usize,
                    uv_qx,
                    uv_qy,
                    q,
                    tex_mode_f,
                    mesh_flags_f,
                    gr,
                    gg,
                    gb,
                    ga,
                    slot0,
                    source,
                    target_buf,
                );
            }
        }
    };

    let rasterize_line = |v0: SwVert,
                          v1: SwVert,
                          slot0: &SwSaturnSlot0,
                          source: &BoundSampleSource<'_>,
                          scissor: [i32; 4],
                          target_buf: &mut [u8]| {
        let sc_min_x = scissor[0].clamp(0, w as i32);
        let sc_min_y = scissor[1].clamp(0, h as i32);
        let sc_max_x = (scissor[0] + scissor[2]).clamp(0, w as i32);
        let sc_max_y = (scissor[1] + scissor[3]).clamp(0, h as i32);
        let steps = ((v1.sx - v0.sx).abs().max((v1.sy - v0.sy).abs()).ceil() as i32).max(1);
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let px = (v0.sx + (v1.sx - v0.sx) * t).floor() as i32;
            let py = (v0.sy + (v1.sy - v0.sy) * t).floor() as i32;
            if px < sc_min_x || px >= sc_max_x || py < sc_min_y || py >= sc_max_y {
                continue;
            }
            shade_and_write(
                px as usize,
                py as usize,
                v0.uv_qx + (v1.uv_qx - v0.uv_qx) * t,
                v0.uv_qy + (v1.uv_qy - v0.uv_qy) * t,
                v0.q + (v1.q - v0.q) * t,
                v0.tex_mode_f + (v1.tex_mode_f - v0.tex_mode_f) * t,
                v0.mesh_flags_f + (v1.mesh_flags_f - v0.mesh_flags_f) * t,
                v0.gouraud[0] + (v1.gouraud[0] - v0.gouraud[0]) * t,
                v0.gouraud[1] + (v1.gouraud[1] - v0.gouraud[1]) * t,
                v0.gouraud[2] + (v1.gouraud[2] - v0.gouraud[2]) * t,
                v0.gouraud[3] + (v1.gouraud[3] - v0.gouraud[3]) * t,
                slot0,
                source,
                target_buf,
            );
        }
    };

    for cmd in GpuCommandIter::new(cmd_bytes) {
        counters.command_count += 1;
        match cmd.opcode {
            GpuCommandOpcode::BeginPass => {
                counters.pass_count += 1;
                viewport = [0.0, 0.0, target_w as f32, target_h as f32];
                scissor = [0, 0, target_w as i32, target_h as i32];
                if cmd.payload.len() >= 16 {
                    active_rt_id = read_u32_le(cmd.payload, 0);
                    let clear_flags = read_u32_le(cmd.payload, 4);
                    let clear_rgba = read_u32_le(cmd.payload, 8);
                    let target_buf: &mut [u8] = if active_rt_id >= 1 {
                        let slot = resolve_cpu_slot(active_rt_id, virtual_rtt_rgba.len());
                        ensure_rtt_buf(virtual_rtt_rgba, slot);
                        &mut virtual_rtt_rgba[slot]
                    } else {
                        &mut primary_rgba
                    };
                    if (clear_flags & 1) != 0 {
                        let px = clear_rgba.to_le_bytes();
                        for chunk in target_buf.chunks_exact_mut(4) {
                            chunk.copy_from_slice(&px);
                        }
                    }
                } else {
                    active_rt_id = 0;
                }
            }
            GpuCommandOpcode::EndPass => {}
            GpuCommandOpcode::BindPipeline => {
                let flags = if cmd.flags != 0 {
                    cmd.flags
                } else if cmd.payload.len() >= 4 {
                    u16::from_le_bytes([cmd.payload[2], cmd.payload[3]])
                } else {
                    0
                };
                let (blend_mode, pass_kind, uniform_flags) = unpack_saturn_bind_flags(flags);
                slot0.viewport_params[2] = scale as f32;
                slot0.flags_ext[0] = pass_kind;
                slot0.flags_ext[1] = blend_mode;
                slot0.flags_ext[2] = uniform_flags;
                counters.last_pipeline_flags = flags;
            }
            GpuCommandOpcode::SetViewport if cmd.payload.len() >= 24 => {
                let sx = scale as f32;
                viewport = [
                    read_f32_le(cmd.payload, 0) * sx,
                    read_f32_le(cmd.payload, 4) * sx,
                    (read_f32_le(cmd.payload, 8) * sx).max(1.0),
                    (read_f32_le(cmd.payload, 12) * sx).max(1.0),
                ];
            }
            GpuCommandOpcode::SetScissor if cmd.payload.len() >= 8 => {
                let sx = scale as i32;
                let x = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]) as i32 * sx;
                let y = u16::from_le_bytes([cmd.payload[2], cmd.payload[3]]) as i32 * sx;
                let sw = u16::from_le_bytes([cmd.payload[4], cmd.payload[5]]) as i32 * sx;
                let sh = u16::from_le_bytes([cmd.payload[6], cmd.payload[7]]) as i32 * sx;
                scissor = [x, y, sw, sh];
            }
            GpuCommandOpcode::UploadTexture if cmd.payload.len() >= 20 => {
                let hash = u64::from_le_bytes(cmd.payload[0..8].try_into().unwrap_or([0; 8]));
                let tw = u16::from_le_bytes([cmd.payload[8], cmd.payload[9]]);
                let th = u16::from_le_bytes([cmd.payload[10], cmd.payload[11]]);
                let flags = u16::from_le_bytes([cmd.payload[14], cmd.payload[15]]);
                let data_len = read_u32_le(cmd.payload, 16) as usize;
                let texels = &cmd.payload[20..cmd.payload.len().min(20 + data_len)];
                if let std::collections::hash_map::Entry::Vacant(e) = tex_cache.entry(hash) {
                    counters.textures_uploaded += 1;
                    e.insert(SwTexture {
                        width: tw.max(1),
                        height: th.max(1),
                        flags,
                        rgba: texels.to_vec(),
                    });
                } else {
                    counters.texture_cache_hits += 1;
                }
            }
            GpuCommandOpcode::BindTexture if cmd.payload.len() >= 12 => {
                let hash = u64::from_le_bytes(cmd.payload[4..12].try_into().unwrap_or([0; 8]));
                bound_tex_hash = Some(hash);
                bound_rtt_slot = None;
                if tex_cache.contains_key(&hash) {
                    counters.texture_cache_hits += 1;
                }
            }
            GpuCommandOpcode::SetUniforms if cmd.payload.len() >= 8 => {
                let slot = read_u32_le(cmd.payload, 0);
                let data_len = read_u32_le(cmd.payload, 4) as usize;
                let data = &cmd.payload[8..cmd.payload.len().min(8 + data_len)];
                if slot == 0 && data.len() >= SATURN_VDP1_UNIFORM_SLOT0_BYTES {
                    slot0 = SwSaturnSlot0::from_bytes(data);
                    slot0.viewport_params[2] = scale as f32;
                }
            }
            GpuCommandOpcode::UploadVertices if cmd.payload.len() >= 8 => {
                let stride = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]) as usize;
                cur_stride = stride.max(SATURN_VDP1_VERTEX_STRIDE as usize);
                cur_vertices.clear();
                cur_vertices.extend_from_slice(&cmd.payload[8..]);
            }
            GpuCommandOpcode::UploadIndices if cmd.payload.len() >= 8 => {
                let fmt = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                cur_index_u32 = fmt == 1;
                cur_indices.clear();
                cur_indices.extend_from_slice(&cmd.payload[8..]);
            }
            GpuCommandOpcode::BindVirtualRtt if cmd.payload.len() >= 8 => {
                let rtt_id = read_u32_le(cmd.payload, 4);
                bound_rtt_slot = Some(resolve_cpu_slot(rtt_id, virtual_rtt_rgba.len()));
                bound_tex_hash = None;
                counters.rtt_binds += 1;
            }
            GpuCommandOpcode::CaptureVirtualRtt if cmd.payload.len() >= 4 => {
                let dst_slot =
                    resolve_cpu_slot(read_u32_le(cmd.payload, 0), virtual_rtt_rgba.len());
                if active_rt_id == 0 {
                    virtual_rtt_rgba[dst_slot] = primary_rgba.clone();
                } else {
                    let src_slot = resolve_cpu_slot(active_rt_id, virtual_rtt_rgba.len());
                    ensure_rtt_buf(virtual_rtt_rgba, src_slot);
                    if src_slot != dst_slot {
                        virtual_rtt_rgba[dst_slot] = virtual_rtt_rgba[src_slot].clone();
                    }
                }
                counters.rtt_captures += 1;
            }
            GpuCommandOpcode::DrawArrays if cmd.payload.len() >= 12 && !cur_vertices.is_empty() => {
                let topology = read_u32_le(cmd.payload, 0);
                let first_vertex = read_u32_le(cmd.payload, 4);
                let vertex_count = read_u32_le(cmd.payload, 8);
                if vertex_count > 0 {
                    counters.draw_calls += 1;
                    let rtt_snapshot = bound_rtt_slot.and_then(|s| {
                        virtual_rtt_rgba
                            .get(s)
                            .filter(|v| v.len() == byte_len)
                            .map(|v| SwTexture {
                                width: target_w,
                                height: target_h,
                                flags: 0,
                                rgba: v.clone(),
                            })
                    });
                    let source = if let Some(ref tex) = rtt_snapshot {
                        BoundSampleSource::Texture(tex)
                    } else if bound_rtt_slot.is_some() {
                        BoundSampleSource::UnwrittenRtt
                    } else if let Some(tex) = bound_tex_hash.and_then(|h| tex_cache.get(&h)) {
                        BoundSampleSource::Texture(tex)
                    } else {
                        BoundSampleSource::DefaultWhite
                    };
                    let target_buf: &mut [u8] = if active_rt_id >= 1 {
                        let slot = resolve_cpu_slot(active_rt_id, virtual_rtt_rgba.len());
                        ensure_rtt_buf(virtual_rtt_rgba, slot);
                        &mut virtual_rtt_rgba[slot]
                    } else {
                        &mut primary_rgba
                    };
                    match topology {
                        0 => {
                            // PointList
                            let sc_min_x = scissor[0].clamp(0, w as i32);
                            let sc_min_y = scissor[1].clamp(0, h as i32);
                            let sc_max_x = (scissor[0] + scissor[2]).clamp(0, w as i32);
                            let sc_max_y = (scissor[1] + scissor[3]).clamp(0, h as i32);
                            for i in 0..vertex_count {
                                if let Some(v) = read_vert(
                                    &cur_vertices,
                                    cur_stride,
                                    (first_vertex + i) as i32,
                                    viewport,
                                ) {
                                    let px = v.sx.floor() as i32;
                                    let py = v.sy.floor() as i32;
                                    if px >= sc_min_x
                                        && px < sc_max_x
                                        && py >= sc_min_y
                                        && py < sc_max_y
                                    {
                                        shade_and_write(
                                            px as usize,
                                            py as usize,
                                            v.uv_qx,
                                            v.uv_qy,
                                            v.q,
                                            v.tex_mode_f,
                                            v.mesh_flags_f,
                                            v.gouraud[0],
                                            v.gouraud[1],
                                            v.gouraud[2],
                                            v.gouraud[3],
                                            &slot0,
                                            &source,
                                            target_buf,
                                        );
                                    }
                                }
                            }
                        }
                        1 => {
                            // LineList
                            let mut i = 0u32;
                            while i + 1 < vertex_count {
                                if let (Some(v0), Some(v1)) = (
                                    read_vert(
                                        &cur_vertices,
                                        cur_stride,
                                        (first_vertex + i) as i32,
                                        viewport,
                                    ),
                                    read_vert(
                                        &cur_vertices,
                                        cur_stride,
                                        (first_vertex + i + 1) as i32,
                                        viewport,
                                    ),
                                ) {
                                    rasterize_line(v0, v1, &slot0, &source, scissor, target_buf);
                                }
                                i += 2;
                            }
                        }
                        2 => {
                            // LineStrip
                            for i in 0..vertex_count.saturating_sub(1) {
                                if let (Some(v0), Some(v1)) = (
                                    read_vert(
                                        &cur_vertices,
                                        cur_stride,
                                        (first_vertex + i) as i32,
                                        viewport,
                                    ),
                                    read_vert(
                                        &cur_vertices,
                                        cur_stride,
                                        (first_vertex + i + 1) as i32,
                                        viewport,
                                    ),
                                ) {
                                    rasterize_line(v0, v1, &slot0, &source, scissor, target_buf);
                                }
                            }
                        }
                        4 => {
                            // TriangleStrip
                            for i in 0..vertex_count.saturating_sub(2) {
                                if let (Some(v0), Some(v1), Some(v2)) = (
                                    read_vert(
                                        &cur_vertices,
                                        cur_stride,
                                        (first_vertex + i) as i32,
                                        viewport,
                                    ),
                                    read_vert(
                                        &cur_vertices,
                                        cur_stride,
                                        (first_vertex + i + 1) as i32,
                                        viewport,
                                    ),
                                    read_vert(
                                        &cur_vertices,
                                        cur_stride,
                                        (first_vertex + i + 2) as i32,
                                        viewport,
                                    ),
                                ) {
                                    rasterize_tri(v0, v1, v2, &slot0, &source, scissor, target_buf);
                                }
                            }
                        }
                        _ => {
                            // TriangleList
                            let mut i = 0u32;
                            while i + 2 < vertex_count {
                                if let (Some(v0), Some(v1), Some(v2)) = (
                                    read_vert(
                                        &cur_vertices,
                                        cur_stride,
                                        (first_vertex + i) as i32,
                                        viewport,
                                    ),
                                    read_vert(
                                        &cur_vertices,
                                        cur_stride,
                                        (first_vertex + i + 1) as i32,
                                        viewport,
                                    ),
                                    read_vert(
                                        &cur_vertices,
                                        cur_stride,
                                        (first_vertex + i + 2) as i32,
                                        viewport,
                                    ),
                                ) {
                                    rasterize_tri(v0, v1, v2, &slot0, &source, scissor, target_buf);
                                }
                                i += 3;
                            }
                        }
                    }
                }
            }
            GpuCommandOpcode::DrawIndexed
                if cmd.payload.len() >= 16
                    && !cur_vertices.is_empty()
                    && !cur_indices.is_empty() =>
            {
                let topology = read_u32_le(cmd.payload, 0);
                let index_count = read_u32_le(cmd.payload, 4);
                let first_index = read_u32_le(cmd.payload, 8);
                let base_vertex =
                    i32::from_le_bytes(cmd.payload[12..16].try_into().unwrap_or([0; 4]));
                if index_count > 0 {
                    counters.draw_calls += 1;
                    let rtt_snapshot = bound_rtt_slot.and_then(|s| {
                        virtual_rtt_rgba
                            .get(s)
                            .filter(|v| v.len() == byte_len)
                            .map(|v| SwTexture {
                                width: target_w,
                                height: target_h,
                                flags: 0,
                                rgba: v.clone(),
                            })
                    });
                    let source = if let Some(ref tex) = rtt_snapshot {
                        BoundSampleSource::Texture(tex)
                    } else if bound_rtt_slot.is_some() {
                        BoundSampleSource::UnwrittenRtt
                    } else if let Some(tex) = bound_tex_hash.and_then(|h| tex_cache.get(&h)) {
                        BoundSampleSource::Texture(tex)
                    } else {
                        BoundSampleSource::DefaultWhite
                    };
                    let target_buf: &mut [u8] = if active_rt_id >= 1 {
                        let slot = resolve_cpu_slot(active_rt_id, virtual_rtt_rgba.len());
                        ensure_rtt_buf(virtual_rtt_rgba, slot);
                        &mut virtual_rtt_rgba[slot]
                    } else {
                        &mut primary_rgba
                    };
                    let read_idx = |pos: u32| -> Option<i32> {
                        if cur_index_u32 {
                            let off = (pos as usize).checked_mul(4)?;
                            if off + 4 > cur_indices.len() {
                                return None;
                            }
                            Some(read_u32_le(&cur_indices, off) as i32 + base_vertex)
                        } else {
                            let off = (pos as usize).checked_mul(2)?;
                            if off + 2 > cur_indices.len() {
                                return None;
                            }
                            let raw = u16::from_le_bytes([cur_indices[off], cur_indices[off + 1]]);
                            Some(raw as i32 + base_vertex)
                        }
                    };
                    match topology {
                        1 => {
                            let mut i = 0u32;
                            while i + 1 < index_count {
                                if let (Some(i0), Some(i1)) =
                                    (read_idx(first_index + i), read_idx(first_index + i + 1))
                                {
                                    if let (Some(v0), Some(v1)) = (
                                        read_vert(&cur_vertices, cur_stride, i0, viewport),
                                        read_vert(&cur_vertices, cur_stride, i1, viewport),
                                    ) {
                                        rasterize_line(
                                            v0, v1, &slot0, &source, scissor, target_buf,
                                        );
                                    }
                                }
                                i += 2;
                            }
                        }
                        2 => {
                            for i in 0..index_count.saturating_sub(1) {
                                if let (Some(i0), Some(i1)) =
                                    (read_idx(first_index + i), read_idx(first_index + i + 1))
                                {
                                    if let (Some(v0), Some(v1)) = (
                                        read_vert(&cur_vertices, cur_stride, i0, viewport),
                                        read_vert(&cur_vertices, cur_stride, i1, viewport),
                                    ) {
                                        rasterize_line(
                                            v0, v1, &slot0, &source, scissor, target_buf,
                                        );
                                    }
                                }
                            }
                        }
                        4 => {
                            for i in 0..index_count.saturating_sub(2) {
                                if let (Some(i0), Some(i1), Some(i2)) = (
                                    read_idx(first_index + i),
                                    read_idx(first_index + i + 1),
                                    read_idx(first_index + i + 2),
                                ) {
                                    if let (Some(v0), Some(v1), Some(v2)) = (
                                        read_vert(&cur_vertices, cur_stride, i0, viewport),
                                        read_vert(&cur_vertices, cur_stride, i1, viewport),
                                        read_vert(&cur_vertices, cur_stride, i2, viewport),
                                    ) {
                                        rasterize_tri(
                                            v0, v1, v2, &slot0, &source, scissor, target_buf,
                                        );
                                    }
                                }
                            }
                        }
                        _ => {
                            let mut i = 0u32;
                            while i + 2 < index_count {
                                if let (Some(i0), Some(i1), Some(i2)) = (
                                    read_idx(first_index + i),
                                    read_idx(first_index + i + 1),
                                    read_idx(first_index + i + 2),
                                ) {
                                    if let (Some(v0), Some(v1), Some(v2)) = (
                                        read_vert(&cur_vertices, cur_stride, i0, viewport),
                                        read_vert(&cur_vertices, cur_stride, i1, viewport),
                                        read_vert(&cur_vertices, cur_stride, i2, viewport),
                                    ) {
                                        rasterize_tri(
                                            v0, v1, v2, &slot0, &source, scissor, target_buf,
                                        );
                                    }
                                }
                                i += 3;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    (primary_rgba, counters)
}

/// Recorded draw call within a single `SHADER_SATURN_VDP1` render pass.
pub(crate) struct SaturnRecordedDraw {
    pub pipeline_key: SaturnPipelineKey,
    pub slot0_offset: u32,
    pub linear_filter: bool,
    pub tex_hash: Option<u64>,
    pub rtt_saturn_idx: Option<usize>,
    pub vbo_offset: u64,
    pub vbo_len: u64,
    pub ibo_offset: u64,
    pub ibo_len: u64,
    pub index_format: wgpu::IndexFormat,
    pub is_indexed: bool,
    pub first: u32,
    pub count: u32,
    pub base_vertex: i32,
    pub viewport: Option<[f32; 6]>,
    pub scissor: Option<[u32; 4]>,
}

/// Per-resolution `SHADER_SATURN_VDP1` render targets and 4 offscreen Virtual RTT textures.
pub(crate) struct SaturnVdp1Targets {
    pub base_w: u16,
    pub base_h: u16,
    pub scale: u8,
    pub target_w: u16,
    pub target_h: u16,
    pub color_tex: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub _depth_tex: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    pub rtt_textures: [Option<(wgpu::Texture, wgpu::TextureView)>; SATURN_VIRTUAL_RTT_POOL_SIZE],
}

impl SaturnVdp1Targets {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        base_w: u16,
        base_h: u16,
        scale: u8,
    ) -> Self {
        let target_w = base_w.saturating_mul(scale as u16).max(1);
        let target_h = base_h.saturating_mul(scale as u16).max(1);
        let tex_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wmul-saturn-vdp1-color"),
            size: wgpu::Extent3d {
                width: target_w as u32,
                height: target_h as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: tex_usage,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wmul-saturn-vdp1-depth"),
            size: wgpu::Extent3d {
                width: target_w as u32,
                height: target_h as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth24Plus,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let targets = Self {
            base_w,
            base_h,
            scale,
            target_w,
            target_h,
            color_tex,
            color_view,
            _depth_tex: depth_tex,
            depth_view,
            rtt_textures: std::array::from_fn(|_| None),
        };
        targets.clear_primary(device, queue);
        targets
    }

    pub(crate) fn clear_primary(&self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wmul-saturn-clear-primary"),
        });
        {
            let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("wmul-saturn-clear-primary-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Allocates and clears Virtual RTT `saturn_idx` (`0..=3`) to transparent black `(0, 0, 0, 0)`
    /// on first touch so unwritten VDP1 RTT pixels stay transparent during VDP2 compositing.
    pub(crate) fn ensure_rtt(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        saturn_idx: usize,
    ) {
        if self.rtt_textures[saturn_idx].is_some() {
            return;
        }
        let tex_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wmul-saturn-virtual-rtt"),
            size: wgpu::Extent3d {
                width: self.target_w as u32,
                height: self.target_h as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: tex_usage,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wmul-saturn-clear-rtt"),
        });
        {
            let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("wmul-saturn-clear-rtt-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        queue.submit(Some(encoder.finish()));
        self.rtt_textures[saturn_idx] = Some((tex, view));
    }
}

/// Persistent static & dynamic `wgpu` state for `SHADER_SATURN_VDP1` (`ShaderPipelineId::SaturnVdp1 = 6`).
pub(crate) struct SaturnVdp1GpuState {
    pub bgl_main: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub shader_module: wgpu::ShaderModule,
    pub pipeline_cache: HashMap<SaturnPipelineKey, wgpu::RenderPipeline>,
    pub sampler_nearest: wgpu::Sampler,
    pub sampler_linear: wgpu::Sampler,
    pub slot0_stride: u32,
    pub slot0_capacity_slots: usize,
    pub slot0_buf: wgpu::Buffer,
    pub vbo_capacity: u64,
    pub vbo: wgpu::Buffer,
    pub ibo_capacity: u64,
    pub ibo: wgpu::Buffer,
    pub targets: Option<SaturnVdp1Targets>,
}

impl SaturnVdp1GpuState {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let slot0_stride = (SATURN_VDP1_UNIFORM_SLOT0_BYTES as u32).div_ceil(align) * align;

        let bgl_main = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wmul-saturn-vdp1-bgl0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(
                            SATURN_VDP1_UNIFORM_SLOT0_BYTES as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wmul-saturn-vdp1-pl"),
            bind_group_layouts: &[Some(&bgl_main)],
            immediate_size: 0,
        });

        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wmul-shader-saturn-vdp1"),
            source: wgpu::ShaderSource::Wgsl(SATURN_VDP1_WGSL.into()),
        });

        let sampler_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("wmul-saturn-vdp1-nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("wmul-saturn-vdp1-linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let slot0_capacity_slots = 64usize;
        let slot0_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-saturn-vdp1-slot0-ring"),
            size: (slot0_capacity_slots as u64) * (slot0_stride as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &slot0_buf,
            0,
            &default_saturn_slot0_bytes(1, SATURN_VDP1_BASE_WIDTH, SATURN_VDP1_BASE_HEIGHT),
        );

        let vbo_capacity = 128 * 1024u64;
        let vbo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-saturn-vdp1-vbo"),
            size: vbo_capacity,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let ibo_capacity = 32 * 1024u64;
        let ibo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-saturn-vdp1-ibo"),
            size: ibo_capacity,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            bgl_main,
            pipeline_layout,
            shader_module,
            pipeline_cache: HashMap::new(),
            sampler_nearest,
            sampler_linear,
            slot0_stride,
            slot0_capacity_slots,
            slot0_buf,
            vbo_capacity,
            vbo,
            ibo_capacity,
            ibo,
            targets: None,
        }
    }

    pub(crate) fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        base_w: u16,
        base_h: u16,
        scale: u8,
    ) {
        let need_new = self
            .targets
            .as_ref()
            .is_none_or(|t| t.base_w != base_w || t.base_h != base_h || t.scale != scale);
        if need_new {
            self.targets = Some(SaturnVdp1Targets::new(device, queue, base_w, base_h, scale));
        }
    }

    pub(crate) fn ensure_slot0_capacity(&mut self, device: &wgpu::Device, needed_slots: usize) {
        if needed_slots <= self.slot0_capacity_slots {
            return;
        }
        let next = needed_slots.next_power_of_two().max(64);
        self.slot0_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-saturn-vdp1-slot0-ring"),
            size: (next as u64) * (self.slot0_stride as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.slot0_capacity_slots = next;
    }

    pub(crate) fn ensure_vbo_capacity(&mut self, device: &wgpu::Device, needed_bytes: u64) {
        if needed_bytes <= self.vbo_capacity {
            return;
        }
        let next = needed_bytes.next_power_of_two().max(128 * 1024);
        self.vbo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-saturn-vdp1-vbo"),
            size: next,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.vbo_capacity = next;
    }

    pub(crate) fn ensure_ibo_capacity(&mut self, device: &wgpu::Device, needed_bytes: u64) {
        if needed_bytes <= self.ibo_capacity {
            return;
        }
        let next = needed_bytes.next_power_of_two().max(32 * 1024);
        self.ibo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-saturn-vdp1-ibo"),
            size: next,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.ibo_capacity = next;
    }

    pub(crate) fn ensure_pipeline(&mut self, device: &wgpu::Device, key: SaturnPipelineKey) {
        if self.pipeline_cache.contains_key(&key) {
            return;
        }
        let attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 16,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 32,
                shader_location: 2,
            },
        ];

        let blend = match key.blend_mode as u32 {
            SATURN_BLEND_ADDITIVE => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            SATURN_BLEND_SHADOW => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            SATURN_BLEND_HALF_TRANS | SATURN_BLEND_RATIO_ALPHA => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            _ => None,
        };

        let strip_index_format = match key.strip_index_fmt {
            1 => Some(wgpu::IndexFormat::Uint16),
            2 => Some(wgpu::IndexFormat::Uint32),
            _ => None,
        };

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("wmul-saturn-vdp1-pl"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.shader_module,
                entry_point: Some("vs_saturn_vdp1"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: SATURN_VDP1_VERTEX_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attrs,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: map_saturn_topology(key.topology),
                strip_index_format,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24Plus,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.shader_module,
                entry_point: Some("fs_saturn_vdp1"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipeline_cache.insert(key, pipeline);
    }

    pub(crate) fn create_main_bind_group(
        &self,
        device: &wgpu::Device,
        linear_filter: bool,
        tex_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let sampler = if linear_filter {
            &self.sampler_linear
        } else {
            &self.sampler_nearest
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wmul-saturn-vdp1-bg0"),
            layout: &self.bgl_main,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.slot0_buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(SATURN_VDP1_UNIFORM_SLOT0_BYTES as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(tex_view),
                },
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use wasmulator_core_api::{GpuCommandBuffer, ShaderPipelineId};

    use super::*;
    use crate::dc_pvr2::{
        default_dc_slot0_bytes, DC_DEPTH_GEQUAL, DC_FLAG_DEPTH_FUNC_SHIFT, DC_FLAG_DEPTH_WRITE,
        DC_PVR2_VERTEX_STRIDE,
    };
    use crate::HostWgpuRenderer;

    fn pack_saturn_bind_flags(blend_mode: u32, pass_kind: u32, uniform_flags: u32) -> u16 {
        ((blend_mode & 0x7) | ((pass_kind & 0x3) << 3) | ((uniform_flags & 0xF) << 5)) as u16
    }

    fn pack_saturn_slot0(
        viewport_params: [f32; 4],
        clip_rect: [f32; 4],
        color_offset: [f32; 4],
        flags_ext: [u32; 4],
    ) -> [u8; SATURN_VDP1_UNIFORM_SLOT0_BYTES] {
        let mut out = [0u8; SATURN_VDP1_UNIFORM_SLOT0_BYTES];
        for i in 0..4 {
            write_f32_le(&mut out, i * 4, viewport_params[i]);
            write_f32_le(&mut out, 16 + i * 4, clip_rect[i]);
            write_f32_le(&mut out, 32 + i * 4, color_offset[i]);
            write_u32_le(&mut out, 48 + i * 4, flags_ext[i]);
        }
        out
    }

    fn push_saturn_vertex(
        out: &mut Vec<u8>,
        pos: [f32; 4],
        uv_tex: [f32; 4],
        gouraud_color: [f32; 4],
    ) {
        for &v in &pos {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &uv_tex {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &gouraud_color {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_saturn_quad_arrays(
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        z: f32,
        q_top: f32,
        q_bot: f32,
        tex_mode: u32,
        mesh_flags: u32,
        colors: [[f32; 4]; 4],
    ) -> Vec<u8> {
        // Corners: TL(0), TR(1), BR(2), BL(3)
        let corners = [
            ([x0, y1, z, q_top], [0.0 * q_top, 0.0 * q_top], colors[0]),
            ([x1, y1, z, q_top], [1.0 * q_top, 0.0 * q_top], colors[1]),
            ([x1, y0, z, q_bot], [1.0 * q_bot, 1.0 * q_bot], colors[2]),
            ([x0, y0, z, q_bot], [0.0 * q_bot, 1.0 * q_bot], colors[3]),
        ];
        let mut out = Vec::with_capacity(6 * SATURN_VDP1_VERTEX_STRIDE as usize);
        for &idx in &[0usize, 1, 2, 0, 2, 3] {
            let (p, uvq, c) = corners[idx];
            push_saturn_vertex(
                &mut out,
                p,
                [uvq[0], uvq[1], tex_mode as f32, mesh_flags as f32],
                c,
            );
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn make_saturn_quad_4verts(
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        z: f32,
        q_top: f32,
        q_bot: f32,
        tex_mode: u32,
        mesh_flags: u32,
        color: [f32; 4],
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 * SATURN_VDP1_VERTEX_STRIDE as usize);
        let corners = [
            ([x0, y1, z, q_top], [0.0 * q_top, 0.0 * q_top]),
            ([x1, y1, z, q_top], [1.0 * q_top, 0.0 * q_top]),
            ([x1, y0, z, q_bot], [1.0 * q_bot, 1.0 * q_bot]),
            ([x0, y0, z, q_bot], [0.0 * q_bot, 1.0 * q_bot]),
        ];
        for (p, uvq) in corners {
            push_saturn_vertex(
                &mut out,
                p,
                [uvq[0], uvq[1], tex_mode as f32, mesh_flags as f32],
                color,
            );
        }
        out
    }

    fn make_two_tone_texture() -> Vec<u8> {
        // 4x4 texture: top 2 rows = red (240, 32, 32, 255), bottom 2 rows = blue (32, 64, 240, 255)
        let mut tex = vec![0u8; 4 * 4 * 4];
        for y in 0..4usize {
            for x in 0..4usize {
                let off = (y * 4 + x) * 4;
                if y < 2 {
                    tex[off..off + 4].copy_from_slice(&[240, 32, 32, 255]);
                } else {
                    tex[off..off + 4].copy_from_slice(&[32, 64, 240, 255]);
                }
            }
        }
        tex
    }

    fn px_at(rgba: &[u8], width: u16, x: u16, y: u16) -> [u8; 4] {
        let off = (y as usize * width as usize + x as usize) * 4;
        [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]]
    }

    fn compute_psnr_db(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return f64::INFINITY;
        }
        let mut sum_sq = 0.0f64;
        for (&pa, &pb) in a.iter().zip(b.iter()) {
            let d = pa as f64 - pb as f64;
            sum_sq += d * d;
        }
        let mse = sum_sq / (a.len() as f64);
        if mse <= 1e-12 {
            f64::INFINITY
        } else {
            10.0 * ((255.0 * 255.0) / mse).log10()
        }
    }

    fn assert_saturn_rgba_parity(a: &[u8], b: &[u8], max_tol: u8, label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: buffer length mismatch");
        let mut max_diff = 0u8;
        let mut worst_idx = 0usize;
        for (i, (&pa, &pb)) in a.iter().zip(b.iter()).enumerate() {
            let d = pa.abs_diff(pb);
            if d > max_diff {
                max_diff = d;
                worst_idx = i;
            }
        }
        assert!(
            max_diff <= max_tol,
            "{label}: max channel diff {max_diff} > {max_tol} at byte {worst_idx} (wgpu={}, sw={})",
            a[worst_idx],
            b[worst_idx]
        );
    }

    #[test]
    fn saturn_vdp1_wire_contract_and_wgsl_parity() {
        assert_eq!(ShaderPipelineId::SaturnVdp1 as u16, 6);
        assert_eq!(
            ShaderPipelineId::from_u16(6),
            Some(ShaderPipelineId::SaturnVdp1)
        );
        assert_eq!(SATURN_VDP1_VERTEX_STRIDE, 48);
        assert_eq!(SATURN_VDP1_UNIFORM_SLOT0_BYTES, 64);
        assert_eq!(SATURN_VDP1_BASE_WIDTH, 320);
        assert_eq!(SATURN_VDP1_BASE_HEIGHT, 224);
        assert_eq!(SATURN_VIRTUAL_RTT_POOL_SIZE, 4);

        // BindPipeline flags pack/unpack round-trip
        for blend in 0..=4u32 {
            for pass in 0..=2u32 {
                for uflags in [
                    0u32,
                    SATURN_FLAG_CLIP_INSIDE,
                    SATURN_FLAG_CLIP_OUTSIDE | SATURN_FLAG_VDP1_MESH_SMOOTH,
                    SATURN_FLAG_CLIP_INSIDE
                        | SATURN_FLAG_VDP1_MESH_SMOOTH
                        | SATURN_FLAG_CRAM_SHADOW,
                ] {
                    let packed = pack_saturn_bind_flags(blend, pass, uflags);
                    assert_eq!(unpack_saturn_bind_flags(packed), (blend, pass, uflags));
                }
            }
        }

        // Virtual RTT index mapping
        assert_eq!(resolve_saturn_rtt_index(1), 0);
        assert_eq!(resolve_saturn_rtt_index(4), 3);
        assert_eq!(resolve_saturn_rtt_index(5), 1);

        // Dimension probe from Slot 0 viewport_params[0..2]
        let mut cmd = GpuCommandBuffer::with_capacity(256);
        cmd.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, 0);
        cmd.push_set_uniforms(0, &default_saturn_slot0_bytes(2, 352, 240));
        assert_eq!(detect_saturn_display_dimensions(cmd.as_bytes()), (352, 240));

        let mut empty = GpuCommandBuffer::with_capacity(64);
        empty.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, 0);
        assert_eq!(
            detect_saturn_display_dimensions(empty.as_bytes()),
            (320, 224)
        );

        // Verify WGSL source matches `apps/web/src/renderer/shaders/saturn_vdp1.wgsl` verbatim
        assert!(SATURN_VDP1_WGSL.contains("struct SaturnVdp1UniformSlot0"));
        assert!(SATURN_VDP1_WGSL.contains("fn vs_saturn_vdp1("));
        assert!(SATURN_VDP1_WGSL.contains("fn fs_saturn_vdp1("));
        assert!(SATURN_VDP1_WGSL.contains("in.uv_q / max(in.q_persp, 0.000001)"));
        let web_wgsl_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../apps/web/src/renderer/shaders/saturn_vdp1.wgsl");
        if let Ok(web_wgsl) = std::fs::read_to_string(&web_wgsl_path) {
            assert_eq!(
                SATURN_VDP1_WGSL.trim_end(),
                web_wgsl.trim_end(),
                "SATURN_VDP1_WGSL in host renderer-wgpu must match apps/web/src/renderer/shaders/saturn_vdp1.wgsl verbatim"
            );
        }
    }

    #[test]
    fn saturn_vdp1_distorted_quad_projective_uv_gouraud_half_lum_half_trans_1x_and_4x() {
        let fb_w = 64u16;
        let fb_h = 64u16;
        let tex_hash = 0x5341_5455_524E_1001u64;
        let tex = make_two_tone_texture();

        let mut cmd = GpuCommandBuffer::with_capacity(8192);
        cmd.push_upload_texture(tex_hash, 4, 4, 0, 0, &tex);
        cmd.push_begin_pass(0, 3, u32::from_le_bytes([20, 40, 60, 255]), 1.0); // bg (20, 40, 60, 255)
        cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
        cmd.push_set_scissor(0, 0, fb_w, fb_h);

        let pflags_opq = pack_saturn_bind_flags(SATURN_BLEND_OPAQUE, SATURN_PASS_DIRECT_PRESENT, 0);
        let s0_opq = pack_saturn_slot0(
            [fb_w as f32, fb_h as f32, 1.0, 0.0],
            [-1.0, -1.0, 4096.0, 4096.0],
            [0.0, 0.0, 0.0, 1.0],
            [SATURN_PASS_DIRECT_PRESENT, SATURN_BLEND_OPAQUE, 0, 0],
        );
        cmd.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, pflags_opq);
        cmd.push_set_uniforms(0, &s0_opq);
        cmd.push_bind_texture(0, tex_hash);

        // Top-left quadrant (NDC x in [-1, 0], y in [0, 1]): uniform q=(1,1) -> y=8 samples red top half
        let q_affine = make_saturn_quad_arrays(
            -1.0,
            0.0,
            0.0,
            1.0,
            0.5,
            1.0,
            1.0,
            SATURN_TEX_MODE_VDP1_SPRITE,
            0,
            [[0.0, 0.0, 0.0, 1.0]; 4],
        );
        cmd.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 6, &q_affine);
        cmd.push_draw_arrays(3, 0, 6);

        // Top-right quadrant (NDC x in [0, 1], y in [0, 1]): distorted projective q_top=0.25, q_bot=4.0!
        // At t=0.25 (y=8, quarter down from top): v = (0.25*4) / (0.75*0.25 + 0.25*4) = 0.842 -> BLUE bottom half!
        let q_proj = make_saturn_quad_4verts(
            0.0,
            0.0,
            1.0,
            1.0,
            0.5,
            0.25,
            4.0,
            SATURN_TEX_MODE_VDP1_SPRITE,
            0,
            [0.0, 0.0, 0.0, 1.0],
        );
        let idxs_u16: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let mut idx_bytes = Vec::with_capacity(12);
        for i in idxs_u16 {
            idx_bytes.extend_from_slice(&i.to_le_bytes());
        }
        cmd.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 4, &q_proj);
        cmd.push_upload_indices(0, 6, &idx_bytes);
        cmd.push_draw_indexed(3, 6, 0, 0);

        // Bottom-left quadrant (NDC x in [-1, 0], y in [-1, 0]): Half-luminance + Gouraud signed additive tint (+0.25 G, -0.05 R)
        // Top half of texture is red (240/255=0.941, 32/255=0.125, 32/255=0.125)
        // -> half-lum: (0.471, 0.063, 0.063) -> +Gouraud (-0.05, +0.25, +0.10): (0.421, 0.313, 0.163) ~= (107, 80, 42)
        let q_gouraud = make_saturn_quad_arrays(
            -1.0,
            -1.0,
            0.0,
            0.0,
            0.5,
            1.0,
            1.0,
            SATURN_TEX_MODE_VDP1_SPRITE,
            SATURN_MESH_FLAG_HALF_LUMINANCE | SATURN_MESH_FLAG_GOURAUD_ACTIVE,
            [[-0.05, 0.25, 0.10, 1.0]; 4],
        );
        cmd.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 6, &q_gouraud);
        cmd.push_draw_arrays(3, 0, 6);

        // Bottom-right quadrant (NDC x in [0, 1], y in [-1, 0]): Half-transparent untextured quad
        // Source bright green (0, 255, 0) * half-trans (alpha=0.5) over bg (20, 40, 60):
        // -> (10, 148, 30)
        let pflags_ht =
            pack_saturn_bind_flags(SATURN_BLEND_HALF_TRANS, SATURN_PASS_DIRECT_PRESENT, 0);
        let s0_ht = pack_saturn_slot0(
            [fb_w as f32, fb_h as f32, 1.0, 0.0],
            [-1.0, -1.0, 4096.0, 4096.0],
            [0.0, 0.0, 0.0, 1.0],
            [SATURN_PASS_DIRECT_PRESENT, SATURN_BLEND_HALF_TRANS, 0, 0],
        );
        cmd.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, pflags_ht);
        cmd.push_set_uniforms(0, &s0_ht);
        let q_ht = make_saturn_quad_4verts(
            0.0,
            -1.0,
            1.0,
            0.0,
            0.5,
            1.0,
            1.0,
            SATURN_TEX_MODE_UNTEXTURED,
            SATURN_MESH_FLAG_HALF_TRANSPARENT,
            [0.0, 1.0, 0.0, 1.0],
        );
        let idxs_u32: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let mut idx32_bytes = Vec::with_capacity(24);
        for i in idxs_u32 {
            idx32_bytes.extend_from_slice(&i.to_le_bytes());
        }
        cmd.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 4, &q_ht);
        cmd.push_upload_indices(1, 6, &idx32_bytes);
        cmd.push_draw_indexed(3, 6, 0, 0);
        cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        for scale in [1u8, 4u8] {
            let rh = host.execute_wgp1(cmd.as_bytes(), scale).unwrap();
            let rs = sw.execute_wgp1(cmd.as_bytes(), scale).unwrap();
            let tw = fb_w * scale as u16;
            let th = fb_h * scale as u16;
            assert_eq!((rh.width, rh.height), (tw, th));
            assert_eq!((rs.width, rs.height), (tw, th));
            assert_eq!(host.last_saturn_pipeline_flags(), pflags_ht);
            assert_eq!(sw.last_saturn_pipeline_flags(), pflags_ht);

            for (tag, res) in [("wgpu", &rh), ("sw", &rs)] {
                // Top-left at base (16, 8): affine red top half
                let tl = px_at(&res.rgba, tw, 16 * scale as u16, 8 * scale as u16);
                assert!(
                    tl[0] >= 235 && tl[1] <= 36 && tl[2] <= 36,
                    "{tag} @{scale}x affine top-left should sample red, got {tl:?}"
                );
                // Top-right at base (48, 8): projective q=(0.25, 4.0) samples blue bottom half
                let tr = px_at(&res.rgba, tw, 48 * scale as u16, 8 * scale as u16);
                assert!(
                    tr[2] >= 235 && tr[0] <= 36,
                    "{tag} @{scale}x projective top-right should sample blue, got {tr:?}"
                );
                // Bottom-left at base (16, 40): half-lum + Gouraud tint on red top half ~(107, 80, 42)
                let bl = px_at(&res.rgba, tw, 16 * scale as u16, 40 * scale as u16);
                assert!(
                    bl[0].abs_diff(107) <= 3 && bl[1].abs_diff(80) <= 3 && bl[2].abs_diff(42) <= 3,
                    "{tag} @{scale}x half-lum+Gouraud expected ~(107, 80, 42), got {bl:?}"
                );
                // Bottom-right at base (48, 48): half-transparent green over (20, 40, 60) -> (10, 148, 30)
                let br = px_at(&res.rgba, tw, 48 * scale as u16, 48 * scale as u16);
                assert!(
                    br[0].abs_diff(10) <= 2 && br[1].abs_diff(148) <= 2 && br[2].abs_diff(30) <= 2,
                    "{tag} @{scale}x half-trans expected ~(10, 148, 30), got {br:?}"
                );
            }

            let psnr = compute_psnr_db(&rh.rgba, &rs.rgba);
            eprintln!(
                "[saturn-vdp1-proj-gouraud] backend={:?} scale={scale}x PSNR={psnr:.2} dB",
                host.backend_kind()
            );
            assert!(
                psnr >= 45.0,
                "distorted-quad + Gouraud parity @{scale}x PSNR {psnr:.2} dB < 45 dB"
            );
            assert_saturn_rgba_parity(&rh.rgba, &rs.rgba, 2, &format!("proj-gouraud @{scale}x"));
        }

        // Verify true perspective trapezoid distorted quad (top width 0.6, bottom width 1.8,
        // q_top = 4/3, q_bot = 4.0) with left-right split texture: vertical centerline x=32
        // stays cleanly split (left=red, right=blue) with zero diagonal kink at 1x & 4x.
        let mut lr_tex = vec![0u8; 4 * 4 * 4];
        for y in 0..4usize {
            for x in 0..4usize {
                let off = (y * 4 + x) * 4;
                if x < 2 {
                    lr_tex[off..off + 4].copy_from_slice(&[240, 24, 24, 255]);
                } else {
                    lr_tex[off..off + 4].copy_from_slice(&[24, 48, 240, 255]);
                }
            }
        }
        let h_lr = 0x5341_5455_524E_1002u64;
        let q_top = 4.0f32 / 3.0;
        let q_bot = 4.0f32;
        let trap_corners = [
            ([-0.3f32, 0.9, 0.5, q_top], [0.0 * q_top, 0.0 * q_top]),
            ([0.3, 0.9, 0.5, q_top], [1.0 * q_top, 0.0 * q_top]),
            ([0.9, -0.9, 0.5, q_bot], [1.0 * q_bot, 1.0 * q_bot]),
            ([-0.9, -0.9, 0.5, q_bot], [0.0 * q_bot, 1.0 * q_bot]),
        ];
        let mut trap_v = Vec::with_capacity(6 * SATURN_VDP1_VERTEX_STRIDE as usize);
        for &idx in &[0usize, 1, 2, 0, 2, 3] {
            let (p, uvq) = trap_corners[idx];
            push_saturn_vertex(
                &mut trap_v,
                p,
                [uvq[0], uvq[1], SATURN_TEX_MODE_VDP1_SPRITE as f32, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            );
        }
        let mut trap_cmd = GpuCommandBuffer::with_capacity(2048);
        trap_cmd.push_upload_texture(h_lr, 4, 4, 0, 0, &lr_tex);
        trap_cmd.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        trap_cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
        trap_cmd.push_set_scissor(0, 0, fb_w, fb_h);
        trap_cmd.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, pflags_opq);
        trap_cmd.push_set_uniforms(0, &s0_opq);
        trap_cmd.push_bind_texture(0, h_lr);
        trap_cmd.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 6, &trap_v);
        trap_cmd.push_draw_arrays(3, 0, 6);
        trap_cmd.push_end_pass();

        for scale in [1u8, 4u8] {
            let s = scale as u16;
            let tw = fb_w * s;
            let rh = host.execute_wgp1(trap_cmd.as_bytes(), scale).unwrap();
            let rs = sw.execute_wgp1(trap_cmd.as_bytes(), scale).unwrap();
            for (tag, res) in [("wgpu", &rh), ("sw", &rs)] {
                // Slightly left & right of centerline at y=16 (upper) and y=48 (lower)
                for by in [16u16, 48u16] {
                    let left = px_at(&res.rgba, tw, 28 * s, by * s);
                    let right = px_at(&res.rgba, tw, 36 * s, by * s);
                    assert!(
                        left[0] >= 235 && left[2] <= 30,
                        "{tag} @{scale}x trapezoid left(y={by}) expected red, got {left:?}"
                    );
                    assert!(
                        right[2] >= 235 && right[0] <= 30,
                        "{tag} @{scale}x trapezoid right(y={by}) expected blue, got {right:?}"
                    );
                }
            }
            let psnr = compute_psnr_db(&rh.rgba, &rs.rgba);
            eprintln!(
                "[saturn-vdp1-trapezoid] backend={:?} scale={scale}x PSNR={psnr:.2} dB",
                host.backend_kind()
            );
            assert!(
                psnr >= 45.0,
                "distorted trapezoid parity @{scale}x PSNR {psnr:.2} dB < 45 dB"
            );
        }
    }

    #[test]
    fn saturn_vdp1_mesh_checkerboard_dither_vs_smooth_alpha() {
        let fb_w = 64u16;
        let fb_h = 64u16;

        let build_mesh_stream = |smooth: bool| -> GpuCommandBuffer {
            let mut cmd = GpuCommandBuffer::with_capacity(2048);
            cmd.push_begin_pass(0, 3, 0xFFDC_2814, 1.0); // bg (20, 40, 220, 255)
            cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
            cmd.push_set_scissor(0, 0, fb_w, fb_h);

            let uflags = if smooth {
                SATURN_FLAG_VDP1_MESH_SMOOTH
            } else {
                0
            };
            let bmode = if smooth {
                SATURN_BLEND_HALF_TRANS
            } else {
                SATURN_BLEND_OPAQUE
            };
            let pflags = pack_saturn_bind_flags(bmode, SATURN_PASS_DIRECT_PRESENT, uflags);
            let s0 = pack_saturn_slot0(
                [
                    fb_w as f32,
                    fb_h as f32,
                    1.0,
                    if smooth { 1.0 } else { 0.0 },
                ],
                [-1.0, -1.0, 4096.0, 4096.0],
                [0.0, 0.0, 0.0, 1.0],
                [SATURN_PASS_DIRECT_PRESENT, bmode, uflags, 0],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, pflags);
            cmd.push_set_uniforms(0, &s0);

            let mflags = SATURN_MESH_FLAG_DITHER
                | if smooth {
                    SATURN_MESH_FLAG_SMOOTH_ALPHA
                } else {
                    0
                };
            let verts = make_saturn_quad_arrays(
                -0.75,
                -0.75,
                0.75,
                0.75,
                0.5,
                1.0,
                1.0,
                SATURN_TEX_MODE_UNTEXTURED,
                mflags,
                [[0.0, 1.0, 0.0, 1.0]; 4],
            );
            cmd.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 6, &verts);
            cmd.push_draw_arrays(3, 0, 6);
            cmd.push_end_pass();
            cmd
        };

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        // 1. Checkerboard dither at 1x and 2x
        let dither_cmd = build_mesh_stream(false);
        for scale in [1u8, 2u8] {
            let rh = host.execute_wgp1(dither_cmd.as_bytes(), scale).unwrap();
            let rs = sw.execute_wgp1(dither_cmd.as_bytes(), scale).unwrap();
            let tw = fb_w * scale as u16;
            for (tag, res) in [("wgpu", &rh), ("sw", &rs)] {
                let even = px_at(&res.rgba, tw, 24, 24); // (24+24)&1 == 0 -> sprite green
                let odd = px_at(&res.rgba, tw, 25, 24); // (25+24)&1 == 1 -> discarded (bg blue)
                assert_eq!(
                    even,
                    [0, 255, 0, 255],
                    "{tag} @{scale}x even pixel must keep sprite"
                );
                assert_eq!(
                    odd,
                    [20, 40, 220, 255],
                    "{tag} @{scale}x odd pixel must discard to bg"
                );
            }
            let psnr = compute_psnr_db(&rh.rgba, &rs.rgba);
            assert!(
                psnr >= 50.0,
                "mesh dither @{scale}x PSNR {psnr:.2} dB < 50 dB"
            );
            assert_saturn_rgba_parity(&rh.rgba, &rs.rgba, 1, &format!("mesh-dither @{scale}x"));
        }

        // 2. Smooth 50% alpha toggle at 1x and 2x: (0,255,0)*0.5 + (20,40,220)*0.5 = (10, 148, 110)
        let smooth_cmd = build_mesh_stream(true);
        for scale in [1u8, 2u8] {
            let rh = host.execute_wgp1(smooth_cmd.as_bytes(), scale).unwrap();
            let rs = sw.execute_wgp1(smooth_cmd.as_bytes(), scale).unwrap();
            let tw = fb_w * scale as u16;
            for (tag, res) in [("wgpu", &rh), ("sw", &rs)] {
                for (px, py) in [(24u16, 24u16), (25, 24), (24, 25), (25, 25)] {
                    let p = px_at(&res.rgba, tw, px, py);
                    assert!(
                        p[0].abs_diff(10) <= 2
                            && p[1].abs_diff(148) <= 2
                            && p[2].abs_diff(110) <= 2,
                        "{tag} @{scale}x smooth mesh ({px},{py}) expected ~(10, 148, 110), got {p:?}"
                    );
                }
            }
            let psnr = compute_psnr_db(&rh.rgba, &rs.rgba);
            assert!(
                psnr >= 50.0,
                "mesh smooth @{scale}x PSNR {psnr:.2} dB < 50 dB"
            );
            assert_saturn_rgba_parity(&rh.rgba, &rs.rgba, 2, &format!("mesh-smooth @{scale}x"));
        }

        // 3. Smooth mesh promoted automatically from OPAQUE + viewport_params.w = 1.0 (no blend_mode override)
        let mut promo_cmd = GpuCommandBuffer::with_capacity(2048);
        promo_cmd.push_begin_pass(0, 3, u32::from_le_bytes([20, 40, 220, 255]), 1.0);
        promo_cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
        promo_cmd.push_set_scissor(0, 0, fb_w, fb_h);
        promo_cmd.push_bind_pipeline(
            ShaderPipelineId::SaturnVdp1,
            pack_saturn_bind_flags(SATURN_BLEND_OPAQUE, SATURN_PASS_DIRECT_PRESENT, 0),
        );
        let s0_promo = pack_saturn_slot0(
            [fb_w as f32, fb_h as f32, 1.0, 1.0],
            [-1.0, -1.0, 4096.0, 4096.0],
            [0.0, 0.0, 0.0, 1.0],
            [SATURN_PASS_DIRECT_PRESENT, SATURN_BLEND_OPAQUE, 0, 0],
        );
        promo_cmd.push_set_uniforms(0, &s0_promo);
        let promo_verts = make_saturn_quad_arrays(
            -0.75,
            -0.75,
            0.75,
            0.75,
            0.5,
            1.0,
            1.0,
            SATURN_TEX_MODE_UNTEXTURED,
            SATURN_MESH_FLAG_DITHER,
            [[0.0, 1.0, 0.0, 1.0]; 4],
        );
        promo_cmd.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 6, &promo_verts);
        promo_cmd.push_draw_arrays(3, 0, 6);
        promo_cmd.push_end_pass();
        let rh_p = host.execute_wgp1(promo_cmd.as_bytes(), 1).unwrap();
        let rs_p = sw.execute_wgp1(promo_cmd.as_bytes(), 1).unwrap();
        for (tag, res) in [("wgpu", &rh_p), ("sw", &rs_p)] {
            let p = px_at(&res.rgba, fb_w, 25, 24);
            assert!(
                p[0].abs_diff(10) <= 2 && p[1].abs_diff(148) <= 2 && p[2].abs_diff(110) <= 2,
                "{tag} OPAQUE+smooth promotion expected ~(10, 148, 110), got {p:?}"
            );
        }
        assert_saturn_rgba_parity(&rh_p.rgba, &rs_p.rgba, 2, "mesh-smooth-opaque-promo @1x");
    }

    #[test]
    fn saturn_vdp1_clipping_windows_inside_outside_1x_and_4x() {
        let fb_w = 64u16;
        let fb_h = 64u16;

        let build_clip_stream = |clip_flag: u32, scissor_w: u16| -> GpuCommandBuffer {
            let mut cmd = GpuCommandBuffer::with_capacity(2048);
            cmd.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
            cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
            cmd.push_set_scissor(0, 0, scissor_w, fb_h);

            let pflags =
                pack_saturn_bind_flags(SATURN_BLEND_OPAQUE, SATURN_PASS_DIRECT_PRESENT, clip_flag);
            let s0 = pack_saturn_slot0(
                [fb_w as f32, fb_h as f32, 1.0, 0.0],
                [16.0, 16.0, 48.0, 48.0],
                [0.0, 0.0, 0.0, 1.0],
                [
                    SATURN_PASS_DIRECT_PRESENT,
                    SATURN_BLEND_OPAQUE,
                    clip_flag,
                    0,
                ],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, pflags);
            cmd.push_set_uniforms(0, &s0);

            let verts = make_saturn_quad_arrays(
                -1.0,
                -1.0,
                1.0,
                1.0,
                0.5,
                1.0,
                1.0,
                SATURN_TEX_MODE_UNTEXTURED,
                0,
                [[1.0, 1.0, 0.0, 1.0]; 4],
            );
            cmd.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 6, &verts);
            cmd.push_draw_arrays(3, 0, 6);
            cmd.push_end_pass();
            cmd
        };

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        let inside_cmd = build_clip_stream(SATURN_FLAG_CLIP_INSIDE, 56);
        let outside_cmd = build_clip_stream(SATURN_FLAG_CLIP_OUTSIDE, 56);

        for scale in [1u8, 4u8] {
            let s = scale as u16;
            let tw = fb_w * s;

            // Clip inside [16..48, 16..48] + scissor [0..56, 0..64]
            let rh_in = host.execute_wgp1(inside_cmd.as_bytes(), scale).unwrap();
            let rs_in = sw.execute_wgp1(inside_cmd.as_bytes(), scale).unwrap();
            for (tag, res) in [("wgpu", &rh_in), ("sw", &rs_in)] {
                assert_eq!(
                    px_at(&res.rgba, tw, 32 * s, 32 * s),
                    [255, 255, 0, 255],
                    "{tag} @{scale}x clip_inside center must draw"
                );
                assert_eq!(
                    px_at(&res.rgba, tw, 8 * s, 8 * s),
                    [0, 0, 0, 255],
                    "{tag} @{scale}x clip_inside outside rect must discard"
                );
                assert_eq!(
                    px_at(&res.rgba, tw, 60 * s, 32 * s),
                    [0, 0, 0, 255],
                    "{tag} @{scale}x outside scissor must be clipped"
                );
            }
            assert!(compute_psnr_db(&rh_in.rgba, &rs_in.rgba) >= 50.0);
            assert_saturn_rgba_parity(&rh_in.rgba, &rs_in.rgba, 1, &format!("clip-in @{scale}x"));

            // Clip outside [16..48, 16..48] + scissor [0..56, 0..64]
            let rh_out = host.execute_wgp1(outside_cmd.as_bytes(), scale).unwrap();
            let rs_out = sw.execute_wgp1(outside_cmd.as_bytes(), scale).unwrap();
            for (tag, res) in [("wgpu", &rh_out), ("sw", &rs_out)] {
                assert_eq!(
                    px_at(&res.rgba, tw, 32 * s, 32 * s),
                    [0, 0, 0, 255],
                    "{tag} @{scale}x clip_outside center must discard"
                );
                assert_eq!(
                    px_at(&res.rgba, tw, 8 * s, 8 * s),
                    [255, 255, 0, 255],
                    "{tag} @{scale}x clip_outside outside rect must draw"
                );
                assert_eq!(
                    px_at(&res.rgba, tw, 60 * s, 32 * s),
                    [0, 0, 0, 255],
                    "{tag} @{scale}x clip_outside beyond scissor must be clipped"
                );
            }
            assert!(compute_psnr_db(&rh_out.rgba, &rs_out.rgba) >= 50.0);
            assert_saturn_rgba_parity(
                &rh_out.rgba,
                &rs_out.rgba,
                1,
                &format!("clip-out @{scale}x"),
            );
        }
    }

    #[test]
    fn saturn_vdp1_virtual_rtt_two_pass_vdp2_compositing_color_offset_and_blends() {
        let fb_w = 64u16;
        let fb_h = 64u16;

        // VDP2 Back-Priority plane: solid dark slate (40, 80, 120, 255)
        let mut back_rgba = vec![0u8; fb_w as usize * fb_h as usize * 4];
        for px in back_rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[40, 80, 120, 255]);
        }
        // VDP2 Front-Priority overlay: opaque bright cyan (0, 240, 240, 255) in top-right corner
        // (x in 48..64, y in 0..16), transparent (0, 0, 0, 0) everywhere else!
        let mut front_rgba = vec![0u8; fb_w as usize * fb_h as usize * 4];
        for y in 0..16usize {
            for x in 48..64usize {
                let off = (y * fb_w as usize + x) * 4;
                front_rgba[off..off + 4].copy_from_slice(&[0, 240, 240, 255]);
            }
        }
        let sprite_tex = make_two_tone_texture();

        let h_back = 0x5644_5032_4241_434Bu64;
        let h_front = 0x5644_5032_4652_4E54u64;
        let h_spr = 0x5644_5031_5350_5201u64;

        let build_two_pass = |rtt_blend: u32, rtt_offset: [f32; 4], cram_shadow: bool| {
            let mut cmd = GpuCommandBuffer::with_capacity(16384);
            cmd.push_upload_texture(h_spr, 4, 4, 0, 0, &sprite_tex);
            cmd.push_upload_texture(h_back, fb_w, fb_h, 0, 0, &back_rgba);
            cmd.push_upload_texture(h_front, fb_w, fb_h, 0, 0, &front_rgba);

            // ---- PASS 0: VDP1 Virtual RTT (rt = 1, transparent clear) ----
            cmd.push_begin_pass(1, 3, 0x0000_0000, 1.0);
            cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
            cmd.push_set_scissor(0, 0, fb_w, fb_h);

            let p0_flags = pack_saturn_bind_flags(SATURN_BLEND_OPAQUE, SATURN_PASS_VDP1_RTT, 0);
            let p0_s0 = pack_saturn_slot0(
                [fb_w as f32, fb_h as f32, 1.0, 0.0],
                [-1.0, -1.0, 4096.0, 4096.0],
                [0.0, 0.0, 0.0, 1.0],
                [SATURN_PASS_VDP1_RTT, SATURN_BLEND_OPAQUE, 0, 0],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, p0_flags);
            cmd.push_set_uniforms(0, &p0_s0);
            cmd.push_bind_texture(0, h_spr);
            // Center textured sprite covering base [16..48, 16..48] (NDC [-0.5..0.5, -0.5..0.5])
            // plus a small sprite at top-right [48..64, 0..16] (NDC [0.5..1.0, 0.5..1.0]) that
            // will be occluded by VDP2 front overlay!
            let mut p0_verts = make_saturn_quad_arrays(
                -0.5,
                -0.5,
                0.5,
                0.5,
                0.5,
                1.0,
                1.0,
                SATURN_TEX_MODE_VDP1_SPRITE,
                0,
                [[0.0, 0.0, 0.0, 1.0]; 4],
            );
            p0_verts.extend_from_slice(&make_saturn_quad_arrays(
                0.5,
                0.5,
                1.0,
                1.0,
                0.5,
                1.0,
                1.0,
                SATURN_TEX_MODE_UNTEXTURED,
                0,
                [[1.0, 0.0, 1.0, 1.0]; 4],
            ));
            cmd.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 12, &p0_verts);
            cmd.push_draw_arrays(3, 0, 12);
            cmd.push_end_pass();
            cmd.push_capture_virtual_rtt(1, 0, 0, fb_w, fb_h);

            // ---- PASS 1: Primary Display (rt = 0) VDP2 Back -> VDP1 RTT -> VDP2 Front ----
            cmd.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
            cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
            cmd.push_set_scissor(0, 0, fb_w, fb_h);

            let mut p1_verts = Vec::new();
            p1_verts.extend_from_slice(&make_saturn_quad_4verts(
                -1.0,
                -1.0,
                1.0,
                1.0,
                0.9,
                1.0,
                1.0,
                SATURN_TEX_MODE_VDP2_PLANE,
                0,
                [0.0, 0.0, 0.0, 1.0],
            ));
            p1_verts.extend_from_slice(&make_saturn_quad_4verts(
                -1.0,
                -1.0,
                1.0,
                1.0,
                0.5,
                1.0,
                1.0,
                SATURN_TEX_MODE_VDP1_RTT_BLIT,
                if rtt_blend == SATURN_BLEND_SHADOW {
                    SATURN_MESH_FLAG_SHADOW_SPRITE
                } else {
                    0
                },
                [0.0, 0.0, 0.0, 1.0],
            ));
            p1_verts.extend_from_slice(&make_saturn_quad_4verts(
                -1.0,
                -1.0,
                1.0,
                1.0,
                0.1,
                1.0,
                1.0,
                SATURN_TEX_MODE_VDP2_PLANE,
                0,
                [0.0, 0.0, 0.0, 1.0],
            ));
            let mut p1_idx = Vec::with_capacity(18 * 2);
            for quad in 0..3u16 {
                let b = quad * 4;
                for i in [b, b + 1, b + 2, b, b + 2, b + 3] {
                    p1_idx.extend_from_slice(&i.to_le_bytes());
                }
            }
            cmd.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 12, &p1_verts);
            cmd.push_upload_indices(0, 18, &p1_idx);

            // Draw 1: VDP2 Back
            let back_pf =
                pack_saturn_bind_flags(SATURN_BLEND_OPAQUE, SATURN_PASS_VDP2_COMPOSITE, 0);
            let back_s0 = pack_saturn_slot0(
                [fb_w as f32, fb_h as f32, 1.0, 0.0],
                [-1.0, -1.0, 4096.0, 4096.0],
                [0.0, 0.0, 0.0, 1.0],
                [SATURN_PASS_VDP2_COMPOSITE, SATURN_BLEND_OPAQUE, 0, 0],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, back_pf);
            cmd.push_set_uniforms(0, &back_s0);
            cmd.push_bind_texture(0, h_back);
            cmd.push_draw_indexed(3, 6, 0, 0);

            // Draw 2: VDP1 Virtual RTT 1 composite
            let uflags = if cram_shadow {
                SATURN_FLAG_CRAM_SHADOW
            } else {
                0
            };
            let rtt_pf = pack_saturn_bind_flags(rtt_blend, SATURN_PASS_VDP2_COMPOSITE, uflags);
            let rtt_s0 = pack_saturn_slot0(
                [fb_w as f32, fb_h as f32, 1.0, 0.0],
                [-1.0, -1.0, 4096.0, 4096.0],
                rtt_offset,
                [SATURN_PASS_VDP2_COMPOSITE, rtt_blend, uflags, 4],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, rtt_pf);
            cmd.push_set_uniforms(0, &rtt_s0);
            cmd.push_bind_virtual_rtt(0, 1);
            cmd.push_draw_indexed(3, 6, 6, 0);

            // Draw 3: VDP2 Front overlay
            let front_pf =
                pack_saturn_bind_flags(SATURN_BLEND_RATIO_ALPHA, SATURN_PASS_VDP2_COMPOSITE, 0);
            let front_s0 = pack_saturn_slot0(
                [fb_w as f32, fb_h as f32, 1.0, 0.0],
                [-1.0, -1.0, 4096.0, 4096.0],
                [0.0, 0.0, 0.0, 1.0],
                [SATURN_PASS_VDP2_COMPOSITE, SATURN_BLEND_RATIO_ALPHA, 0, 7],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, front_pf);
            cmd.push_set_uniforms(0, &front_s0);
            cmd.push_bind_texture(0, h_front);
            cmd.push_draw_indexed(3, 6, 12, 0);
            cmd.push_end_pass();
            cmd
        };

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        // Case A: RATIO_ALPHA (cc_ratio = 0.75) + Color Offset (+0.05, +0.10, -0.05) at 1x & 4x
        let ratio_cmd = build_two_pass(SATURN_BLEND_RATIO_ALPHA, [0.05, 0.10, -0.05, 0.75], false);
        for scale in [1u8, 4u8] {
            let s = scale as u16;
            let tw = fb_w * s;
            let rh = host.execute_wgp1(ratio_cmd.as_bytes(), scale).unwrap();
            let rs = sw.execute_wgp1(ratio_cmd.as_bytes(), scale).unwrap();
            assert_eq!(rh.metrics.pass_count, 2);
            assert_eq!(rh.metrics.rtt_captures, 1);
            assert_eq!(rh.metrics.rtt_binds, 1);
            assert_eq!(rs.metrics.pass_count, 2);
            assert_eq!(rs.metrics.rtt_captures, 1);
            assert_eq!(rs.metrics.rtt_binds, 1);

            // Check captured Virtual RTT 1 itself matches between Wgpu and SW!
            let rtt_h = host.virtual_rtt_rgba(1).expect("wgpu rtt 1");
            let rtt_s = sw.virtual_rtt_rgba(1).expect("sw rtt 1");
            assert_eq!(rtt_h.len(), tw as usize * (fb_h * s) as usize * 4);
            assert_saturn_rgba_parity(rtt_h, rtt_s, 1, &format!("rtt1 capture @{scale}x"));

            for (tag, res) in [("wgpu", &rh), ("sw", &rs)] {
                // Outside VDP1 sprite (base 4, 4): untouched VDP2 back plane (40, 80, 120)
                assert_eq!(
                    px_at(&res.rgba, tw, 4 * s, 4 * s),
                    [40, 80, 120, 255],
                    "{tag} @{scale}x VDP2 back plane must show through transparent RTT"
                );
                // Top-right corner (base 56, 8): VDP2 front overlay cyan (0, 240, 240) occludes VDP1
                assert_eq!(
                    px_at(&res.rgba, tw, 56 * s, 8 * s),
                    [0, 240, 240, 255],
                    "{tag} @{scale}x VDP2 front overlay must occlude VDP1 sprite"
                );
                // Upper-center of VDP1 sprite (base 32, 24): red (240,32,32) + offset (+12.75,+25.5,-12.75)
                // = (252.75, 57.5, 19.25) blended at 0.75 over (40, 80, 120) -> ~(200, 63, 44)
                let mid = px_at(&res.rgba, tw, 32 * s, 24 * s);
                assert!(
                    mid[0].abs_diff(200) <= 3
                        && mid[1].abs_diff(63) <= 3
                        && mid[2].abs_diff(44) <= 3,
                    "{tag} @{scale}x ratio+offset expected ~(200, 63, 44), got {mid:?}"
                );
            }
            let psnr = compute_psnr_db(&rh.rgba, &rs.rgba);
            eprintln!(
                "[saturn-vdp1-rtt-ratio] backend={:?} scale={scale}x PSNR={psnr:.2} dB",
                host.backend_kind()
            );
            assert!(
                psnr >= 45.0,
                "RTT ratio @{scale}x PSNR {psnr:.2} dB < 45 dB"
            );
            assert_saturn_rgba_parity(&rh.rgba, &rs.rgba, 2, &format!("rtt-ratio @{scale}x"));
        }

        // Case B: ADDITIVE blend (back (40,80,120) + red sprite (240,32,32) -> (255, 112, 152))
        let add_cmd = build_two_pass(SATURN_BLEND_ADDITIVE, [0.0, 0.0, 0.0, 1.0], false);
        let rh_add = host.execute_wgp1(add_cmd.as_bytes(), 2).unwrap();
        let rs_add = sw.execute_wgp1(add_cmd.as_bytes(), 2).unwrap();
        for (tag, res) in [("wgpu", &rh_add), ("sw", &rs_add)] {
            let p = px_at(&res.rgba, fb_w * 2, 32 * 2, 24 * 2);
            assert!(
                p[0] >= 253 && p[1].abs_diff(112) <= 2 && p[2].abs_diff(152) <= 2,
                "{tag} additive RTT expected ~(255, 112, 152), got {p:?}"
            );
        }
        assert_saturn_rgba_parity(&rh_add.rgba, &rs_add.rgba, 2, "rtt-additive @2x");

        // Case C: SHADOW blend (darkens back (40,80,120) by 0.5 -> (20, 40, 60))
        let shad_cmd = build_two_pass(SATURN_BLEND_SHADOW, [0.0, 0.0, 0.0, 1.0], false);
        let rh_sh = host.execute_wgp1(shad_cmd.as_bytes(), 2).unwrap();
        let rs_sh = sw.execute_wgp1(shad_cmd.as_bytes(), 2).unwrap();
        for (tag, res) in [("wgpu", &rh_sh), ("sw", &rs_sh)] {
            let p = px_at(&res.rgba, fb_w * 2, 32 * 2, 24 * 2);
            assert!(
                p[0].abs_diff(20) <= 2 && p[1].abs_diff(40) <= 2 && p[2].abs_diff(60) <= 2,
                "{tag} shadow RTT expected ~(20, 40, 60), got {p:?}"
            );
            // Outside sprite stays untouched (40, 80, 120)
            assert_eq!(px_at(&res.rgba, fb_w * 2, 4 * 2, 4 * 2), [40, 80, 120, 255]);
        }
        assert_saturn_rgba_parity(&rh_sh.rgba, &rs_sh.rgba, 2, "rtt-shadow @2x");

        // Case D: CRAM_SHADOW flag (flags_ext[2] bit 3) halves RGB after color offset
        // Red (240, 32, 32) * 0.5 -> (120, 16, 16) with ratio = 1.0
        let cram_cmd = build_two_pass(SATURN_BLEND_RATIO_ALPHA, [0.0, 0.0, 0.0, 1.0], true);
        let rh_cram = host.execute_wgp1(cram_cmd.as_bytes(), 2).unwrap();
        let rs_cram = sw.execute_wgp1(cram_cmd.as_bytes(), 2).unwrap();
        for (tag, res) in [("wgpu", &rh_cram), ("sw", &rs_cram)] {
            let p = px_at(&res.rgba, fb_w * 2, 32 * 2, 24 * 2);
            assert!(
                p[0].abs_diff(120) <= 2 && p[1].abs_diff(16) <= 2 && p[2].abs_diff(16) <= 2,
                "{tag} CRAM_SHADOW RTT expected ~(120, 16, 16), got {p:?}"
            );
        }
        assert_saturn_rgba_parity(&rh_cram.rgba, &rs_cram.rgba, 2, "rtt-cram-shadow @2x");

        // Case E: Mid-pass CaptureVirtualRtt (before EndPass) + TriangleStrip topology
        let mut mid_cmd = GpuCommandBuffer::with_capacity(4096);
        let s0_mid = pack_saturn_slot0(
            [fb_w as f32, fb_h as f32, 1.0, 0.0],
            [-1.0, -1.0, 4096.0, 4096.0],
            [0.0, 0.0, 0.0, 1.0],
            [SATURN_PASS_VDP1_RTT, SATURN_BLEND_OPAQUE, 0, 0],
        );
        mid_cmd.push_begin_pass(1, 3, 0x0000_0000, 1.0);
        mid_cmd.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, 0);
        mid_cmd.push_set_uniforms(0, &s0_mid);
        // TriangleStrip quad: BL, BR, TL, TR
        let mut strip_v = Vec::with_capacity(4 * SATURN_VDP1_VERTEX_STRIDE as usize);
        for (xy, uv) in [
            ([-0.5f32, -0.5], [0.0f32, 1.0]),
            ([0.5, -0.5], [1.0, 1.0]),
            ([-0.5, 0.5], [0.0, 0.0]),
            ([0.5, 0.5], [1.0, 0.0]),
        ] {
            push_saturn_vertex(
                &mut strip_v,
                [xy[0], xy[1], 0.5, 1.0],
                [uv[0], uv[1], SATURN_TEX_MODE_UNTEXTURED as f32, 0.0],
                [0.2, 0.8, 0.4, 1.0],
            );
        }
        mid_cmd.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 4, &strip_v);
        mid_cmd.push_draw_arrays(4, 0, 4); // TriangleStrip
        mid_cmd.push_capture_virtual_rtt(1, 0, 0, fb_w, fb_h);
        mid_cmd.push_end_pass();
        mid_cmd.push_begin_pass(0, 3, 0xFF10_1010, 1.0);
        let s0_p1 = pack_saturn_slot0(
            [fb_w as f32, fb_h as f32, 1.0, 0.0],
            [-1.0, -1.0, 4096.0, 4096.0],
            [0.0, 0.0, 0.0, 1.0],
            [SATURN_PASS_VDP2_COMPOSITE, SATURN_BLEND_RATIO_ALPHA, 0, 0],
        );
        mid_cmd.push_bind_pipeline(
            ShaderPipelineId::SaturnVdp1,
            pack_saturn_bind_flags(SATURN_BLEND_RATIO_ALPHA, SATURN_PASS_VDP2_COMPOSITE, 0),
        );
        mid_cmd.push_set_uniforms(0, &s0_p1);
        mid_cmd.push_bind_virtual_rtt(0, 1);
        let full_q = make_saturn_quad_arrays(
            -1.0,
            -1.0,
            1.0,
            1.0,
            0.5,
            1.0,
            1.0,
            SATURN_TEX_MODE_VDP1_RTT_BLIT,
            0,
            [[0.0, 0.0, 0.0, 1.0]; 4],
        );
        mid_cmd.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 6, &full_q);
        mid_cmd.push_draw_arrays(3, 0, 6);
        mid_cmd.push_end_pass();

        let rh_mid = host.execute_wgp1(mid_cmd.as_bytes(), 1).unwrap();
        let rs_mid = sw.execute_wgp1(mid_cmd.as_bytes(), 1).unwrap();
        for (tag, res) in [("wgpu", &rh_mid), ("sw", &rs_mid)] {
            let c = px_at(&res.rgba, fb_w, 32, 32);
            assert!(
                c[0].abs_diff(51) <= 2 && c[1].abs_diff(204) <= 2 && c[2].abs_diff(102) <= 2,
                "{tag} mid-pass RTT strip expected ~(51, 204, 102), got {c:?}"
            );
            assert_eq!(px_at(&res.rgba, fb_w, 4, 4), [16, 16, 16, 255]);
        }
        assert_saturn_rgba_parity(&rh_mid.rgba, &rs_mid.rgba, 1, "rtt-midpass-strip @1x");
    }

    #[test]
    fn saturn_vdp1_zero_stale_frame_bleed_across_scale_and_pipeline_switches() {
        // 1. Bright 4x Saturn stream with Pass 0 RTT + Pass 1 primary
        let mut sat_bright = GpuCommandBuffer::with_capacity(4096);
        let s0_sat = pack_saturn_slot0(
            [64.0, 64.0, 4.0, 0.0],
            [-1.0, -1.0, 4096.0, 4096.0],
            [0.0, 0.0, 0.0, 1.0],
            [SATURN_PASS_VDP1_RTT, SATURN_BLEND_OPAQUE, 0, 0],
        );
        sat_bright.push_begin_pass(1, 3, 0xFFFF_00FF, 1.0); // Magenta RTT
        sat_bright.push_bind_pipeline(ShaderPipelineId::SaturnVdp1, 0);
        sat_bright.push_set_uniforms(0, &s0_sat);
        sat_bright.push_end_pass();
        sat_bright.push_capture_virtual_rtt(1, 0, 0, 64, 64);
        sat_bright.push_begin_pass(0, 3, 0xFF00_FFFF, 1.0); // Yellow primary
        sat_bright.push_set_uniforms(0, &s0_sat);
        sat_bright.push_end_pass();

        // 2. Minimal 1x Saturn stream that binds RTT 1 WITHOUT writing to RTT 1 (must NOT see 4x magenta!)
        let mut sat_clean = GpuCommandBuffer::with_capacity(2048);
        let s0_sat_1x = pack_saturn_slot0(
            [64.0, 64.0, 1.0, 0.0],
            [-1.0, -1.0, 4096.0, 4096.0],
            [0.0, 0.0, 0.0, 1.0],
            [SATURN_PASS_VDP2_COMPOSITE, SATURN_BLEND_RATIO_ALPHA, 0, 0],
        );
        sat_clean.push_begin_pass(0, 3, 0xFF20_1008, 1.0); // Dark blue-ish (8, 16, 32, 255)
        sat_clean.push_bind_pipeline(
            ShaderPipelineId::SaturnVdp1,
            pack_saturn_bind_flags(SATURN_BLEND_RATIO_ALPHA, SATURN_PASS_VDP2_COMPOSITE, 0),
        );
        sat_clean.push_set_uniforms(0, &s0_sat_1x);
        sat_clean.push_bind_virtual_rtt(0, 1);
        let full_rtt_quad = make_saturn_quad_arrays(
            -1.0,
            -1.0,
            1.0,
            1.0,
            0.5,
            1.0,
            1.0,
            SATURN_TEX_MODE_VDP1_RTT_BLIT,
            0,
            [[0.0, 0.0, 0.0, 1.0]; 4],
        );
        sat_clean.push_upload_vertices(SATURN_VDP1_VERTEX_STRIDE as u16, 6, &full_rtt_quad);
        sat_clean.push_draw_arrays(3, 0, 6);
        sat_clean.push_end_pass();

        // 3. 1x Dreamcast stream (ShaderPipelineId::DcPvr2)
        let mut dc_cmd = GpuCommandBuffer::with_capacity(2048);
        let dc_flags = DC_FLAG_DEPTH_WRITE | ((DC_DEPTH_GEQUAL as u16) << DC_FLAG_DEPTH_FUNC_SHIFT);
        dc_cmd.push_begin_pass(0, 3, 0xFF10_4020, 0.0); // Dark green (32, 64, 16, 255)
        dc_cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, dc_flags);
        dc_cmd.push_set_uniforms(0, &default_dc_slot0_bytes(1, 320, 240));
        let dc_dummy = vec![0u8; DC_PVR2_VERTEX_STRIDE as usize];
        dc_cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 1, &dc_dummy);
        dc_cmd.push_end_pass();

        // 4. 1x PSX stream (ShaderPipelineId::Psx3d)
        let mut psx_cmd = GpuCommandBuffer::with_capacity(512);
        psx_cmd.push_begin_pass(0, 3, 0xFF60_3010, 1.0); // Deep blue (16, 48, 96, 255)
        psx_cmd.push_bind_pipeline(ShaderPipelineId::Psx3d, 0);
        psx_cmd.push_end_pass();

        for (tag, mut renderer) in [
            ("wgpu", HostWgpuRenderer::new()),
            ("sw", HostWgpuRenderer::new_software_fallback()),
        ] {
            // Step 1: 4x Saturn populates rt=1 (magenta) and rt=0 (yellow)
            let r_4x = renderer.execute_wgp1(sat_bright.as_bytes(), 4).unwrap();
            assert_eq!((r_4x.width, r_4x.height), (256, 256));
            assert_eq!(px_at(&r_4x.rgba, 256, 128, 128), [255, 255, 0, 255]);
            assert!(renderer.virtual_rtt_rgba(1).is_some());

            // Step 2: Switch 4x Saturn -> 1x Saturn binding unwritten rt=1 -> zero magenta bleed!
            let r_1x = renderer.execute_wgp1(sat_clean.as_bytes(), 1).unwrap();
            assert_eq!((r_1x.width, r_1x.height), (64, 64));
            assert_eq!(
                px_at(&r_1x.rgba, 64, 32, 32),
                [8, 16, 32, 255],
                "{tag}: 4x->1x Saturn scale switch leaked stale RTT pixels"
            );
            assert!(
                renderer.virtual_rtt_rgba(1).is_none(),
                "{tag}: stale 4x RTT must be cleared after 4x->1x scale switch"
            );

            // Step 3: 4x Saturn -> 1x Dreamcast -> zero bleed + RTT cleared
            let _ = renderer.execute_wgp1(sat_bright.as_bytes(), 4).unwrap();
            assert!(renderer.virtual_rtt_rgba(1).is_some());
            let r_dc = renderer.execute_wgp1(dc_cmd.as_bytes(), 1).unwrap();
            assert_eq!((r_dc.width, r_dc.height), (320, 240));
            assert_eq!(
                px_at(&r_dc.rgba, 320, 160, 120),
                [32, 64, 16, 255],
                "{tag}: 4x Saturn -> 1x DC leaked stale pixels"
            );
            assert!(renderer.virtual_rtt_rgba(1).is_none());

            // Step 4: 4x Saturn -> 1x PSX -> zero bleed + RTT cleared
            let _ = renderer.execute_wgp1(sat_bright.as_bytes(), 4).unwrap();
            let r_psx = renderer.execute_wgp1(psx_cmd.as_bytes(), 1).unwrap();
            assert_eq!((r_psx.width, r_psx.height), (320, 240));
            assert_eq!(
                px_at(&r_psx.rgba, 320, 160, 120),
                [16, 48, 96, 255],
                "{tag}: 4x Saturn -> 1x PSX leaked stale pixels"
            );
            assert!(renderer.virtual_rtt_rgba(1).is_none());

            // Step 5: reset_3d_state clears flags & targets cleanly
            let _ = renderer.execute_wgp1(sat_clean.as_bytes(), 2).unwrap();
            assert_ne!(renderer.last_saturn_pipeline_flags(), 0);
            renderer.reset_3d_state();
            assert_eq!(renderer.last_saturn_pipeline_flags(), 0);
            assert!(renderer.virtual_rtt_rgba(1).is_none());
        }
    }
}
