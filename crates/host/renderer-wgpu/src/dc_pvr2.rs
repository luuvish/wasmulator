// SPDX-License-Identifier: MIT
//! Phase 15 Sega Dreamcast PowerVR2 CLX2 `SHADER_DC_PVR2` (`ShaderPipelineId::DcPvr2 = 5`)
//! WGSL shaders, locked `WGP1` wire helpers, and deterministic CPU `SoftwareFallback` rasterizer.
//!
//! Matches the locked Phase 15 wire contract verified in `crates/chips/dc-pvr2/src/emitter.rs`
//! and `apps/web/src/renderer/` (`shaders/dc_pvr2.wgsl`, `dc-pvr2-shaders.ts`,
//! `gpu-command-decoder.ts`, `webgpu-backend.ts`):
//! - Default native resolution `(640, 480)` (or dynamic `320..=640 × 240..=480` from Slot 0
//!   `pvr_params[0..2]`), scaled `1×..=4×`.
//! - `BindPipeline(ShaderPipelineId::DcPvr2, flags)` (`u16` bits `0..=15`):
//!   - `bits 0..=2`: `list_type` (`0=Opaque, 1=OpaqueMV, 2=Translucent, 3=TranslucentMV, 4=PunchThrough`)
//!   - `bit 3`: `depth_write`
//!   - `bits 4..=6`: `depth_func` (`0..=7`: Never, Less, Equal, LEqual, Greater, NotEqual, GEqual, Always)
//!   - `bit 7`: `use_alpha`
//!   - `bit 8`: `textured`
//!   - `bit 9`: `offset_color`
//!   - `bits 10..=11`: `fog_mode` (`0=Table, 1=Vert, 2=Off, 3=Table2`)
//!   - `bit 12`: `oit_preferred`
//!   - `bit 13`: `shadow_affected`
//!   - `bits 14..=15`: `cull_mode` (`0=None, 1=Small, 2=CullCCW, 3=CullCW`)
//! - `64`-byte `DcPvr2Vertex` stride (`pos: vec4`, `base_color: vec4`, `offset_color: vec4`,
//!   `uv_flags: vec4`), `96`-byte `SetUniforms(slot = 0)`, `512`-byte `SetUniforms(slot = 1)`
//!   128-entry logarithmic fog table, `UploadTexture.flags` (`DC_TEX_FLAG`), reverse-Z monotonic
//!   screen-space `pos.z = inv_w / (inv_w + 1.0)` (`pos.w = inv_w`, `clear_depth = 0.0`, default
//!   `GEqual`), per-pixel OIT fragment accumulation & back-to-front `(z_norm, node_idx)` resolve
//!   pass preserving submission order on equal-depth ties, 2-volume modifier shadow mask,
//!   punch-through alpha test, and 8 offscreen Virtual RTTs (`1..=8`).

use std::collections::HashMap;

use wasmulator_core_api::{GpuCommandIter, GpuCommandOpcode};

use crate::n64_rdp::SwTexture;

/// Default native 1× Dreamcast PowerVR2 framebuffer dimensions (`640×480`).
pub(crate) const DC_PVR2_BASE_WIDTH: u16 = 640;
pub(crate) const DC_PVR2_BASE_HEIGHT: u16 = 480;
pub(crate) const DC_PVR2_MIN_WIDTH: u16 = 320;
pub(crate) const DC_PVR2_MAX_WIDTH: u16 = 640;
pub(crate) const DC_PVR2_MIN_HEIGHT: u16 = 240;
pub(crate) const DC_PVR2_MAX_HEIGHT: u16 = 480;

/// Locked `SHADER_DC_PVR2` vertex stride (`16 × f32 LE = 64 bytes`).
pub(crate) const DC_PVR2_VERTEX_STRIDE: u64 = 64;
/// Locked `SHADER_DC_PVR2` Uniform Slot 0 payload length (`96 bytes LE`).
pub(crate) const DC_PVR2_UNIFORM_SLOT0_BYTES: usize = 96;
/// Locked `SHADER_DC_PVR2` Uniform Slot 1 fog table length (`128 × f32 LE = 512 bytes`).
pub(crate) const DC_PVR2_FOG_TABLE_ENTRIES: usize = 128;
pub(crate) const DC_PVR2_UNIFORM_SLOT1_BYTES: usize = DC_PVR2_FOG_TABLE_ENTRIES * 4;
/// Number of offscreen Dreamcast VRAM Virtual RTT targets (`render_target_id = 1..=8`).
pub(crate) const DC_VIRTUAL_RTT_POOL_SIZE: usize = 8;
/// Maximum OIT fragments resolved per pixel (matching `dc_pvr2.wgsl`).
const DC_OIT_MAX_FRAGS_PER_PIXEL: usize = 16;

/// Locked PowerVR2 list types (`BindPipeline` bits `0..=2`).
pub(crate) const DC_LIST_OPAQUE: u16 = 0;
pub(crate) const DC_LIST_OPAQUE_MV: u16 = 1;
pub(crate) const DC_LIST_TRANSLUCENT: u16 = 2;
pub(crate) const DC_LIST_TRANSLUCENT_MV: u16 = 3;
pub(crate) const DC_LIST_PUNCH_THROUGH: u16 = 4;

/// Locked `BindPipeline(ShaderPipelineId::DcPvr2, flags)` bit masks & shifts.
pub(crate) const DC_FLAG_LIST_TYPE_MASK: u16 = 0x0007;
pub(crate) const DC_FLAG_DEPTH_WRITE: u16 = 1 << 3;
pub(crate) const DC_FLAG_DEPTH_FUNC_SHIFT: u16 = 4;
pub(crate) const DC_FLAG_USE_ALPHA: u16 = 1 << 7;
pub(crate) const DC_FLAG_TEXTURED: u16 = 1 << 8;
pub(crate) const DC_FLAG_OFFSET_COLOR: u16 = 1 << 9;
pub(crate) const DC_FLAG_FOG_MODE_SHIFT: u16 = 10;
pub(crate) const DC_FLAG_OIT_PREFERRED: u16 = 1 << 12;
pub(crate) const DC_FLAG_SHADOW_AFFECTED: u16 = 1 << 13;
pub(crate) const DC_FLAG_CULL_MODE_SHIFT: u16 = 14;

/// Locked PowerVR2 reverse-Z (`1/w`) depth functions (`0..=7`).
pub(crate) const DC_DEPTH_NEVER: u8 = 0;
pub(crate) const DC_DEPTH_LESS: u8 = 1;
pub(crate) const DC_DEPTH_EQUAL: u8 = 2;
pub(crate) const DC_DEPTH_LEQUAL: u8 = 3;
pub(crate) const DC_DEPTH_GREATER: u8 = 4;
pub(crate) const DC_DEPTH_NOTEQUAL: u8 = 5;
pub(crate) const DC_DEPTH_GEQUAL: u8 = 6;
#[allow(dead_code)]
pub(crate) const DC_DEPTH_ALWAYS: u8 = 7;

/// Locked PowerVR2 face culling modes (`0..=3`).
#[allow(dead_code)]
pub(crate) const DC_CULL_NONE: u8 = 0;
#[allow(dead_code)]
pub(crate) const DC_CULL_SMALL: u8 = 1;
pub(crate) const DC_CULL_CCW: u8 = 2;
pub(crate) const DC_CULL_CW: u8 = 3;

/// Locked PowerVR2 fog modes (`0..=3`).
pub(crate) const DC_FOG_TABLE: u8 = 0;
pub(crate) const DC_FOG_VERTEX: u8 = 1;
pub(crate) const DC_FOG_OFF: u8 = 2;
pub(crate) const DC_FOG_TABLE2: u8 = 3;

/// Locked PowerVR2 `UploadTexture.flags` (`DC_TEX_FLAG`) bits.
pub(crate) const DC_TEX_FLAG_CLAMP_U: u32 = 1 << 0;
pub(crate) const DC_TEX_FLAG_CLAMP_V: u32 = 1 << 1;
pub(crate) const DC_TEX_FLAG_FLIP_U: u32 = 1 << 2;
pub(crate) const DC_TEX_FLAG_FLIP_V: u32 = 1 << 3;
pub(crate) const DC_TEX_FLAG_BILINEAR: u32 = 1 << 4;
pub(crate) const DC_TEX_FLAG_IGNORE_TEX_ALPHA: u32 = 1 << 5;

/// Locked PowerVR2 Slot 0 `flags_ext[3]` (`display_ctrl`) bits.
pub(crate) const DC_DISPLAY_CTRL_VGA: u32 = 1 << 0;
#[allow(dead_code)]
pub(crate) const DC_DISPLAY_CTRL_WIDESCREEN_16_9: u32 = 1 << 1;
pub(crate) const DC_DISPLAY_CTRL_OIT_ENABLED: u32 = 1 << 2;
pub(crate) const DC_DISPLAY_CTRL_MODVOL_ENABLED: u32 = 1 << 3;

/// Locked PowerVR2 alpha blending factors (`0..=7`).
pub(crate) const DC_BLEND_ZERO: u8 = 0;
pub(crate) const DC_BLEND_ONE: u8 = 1;
pub(crate) const DC_BLEND_OTHER_COLOR: u8 = 2;
pub(crate) const DC_BLEND_INV_OTHER_COLOR: u8 = 3;
pub(crate) const DC_BLEND_SRC_ALPHA: u8 = 4;
pub(crate) const DC_BLEND_INV_SRC_ALPHA: u8 = 5;
pub(crate) const DC_BLEND_DST_ALPHA: u8 = 6;
#[allow(dead_code)]
pub(crate) const DC_BLEND_INV_DST_ALPHA: u8 = 7;

/// Dedicated Phase 15 host `wgpu` WGSL `SHADER_DC_PVR2` pipeline (`ShaderPipelineId = 5`),
/// synchronized with `apps/web/src/renderer/shaders/dc_pvr2.wgsl`.
///
/// Uses `@group(0)` for dynamic Slot 0 uniforms, dynamic Slot 1 128-entry fog table, sampler,
/// and bound texture/RTT view, and `@group(1)` for per-pixel OIT linked-list storage buffers
/// (`oit_heads`, `oit_counter`, `oit_nodes`) and 2-volume modifier shadow mask (`mv_mask`).
pub(crate) const DC_PVR2_WGSL: &str = r#"// SPDX-License-Identifier: MIT
// Dedicated Phase 15 WebGPU First-Class WGSL SHADER_DC_PVR2 pipeline (ShaderPipelineId = 5):
// - Locked 64-byte DcPvr2Vertex layout (pos: vec4, base_color: vec4, offset_color: vec4, uv_flags: vec4)
// - Locked Uniform Slot 0 (96 B): fog_color, fog_vertex_color, blend_modes, pvr_params, fog_params, flags_ext
// - Locked Uniform Slot 1 (512 B): 128-entry PowerVR2 hardware fog table (32 x vec4<f32> = 128 x f32 LE)
// - First-Class Per-Pixel Order-Independent Transparency (OIT) fragment linked list &
//   back-to-front depth-sorted resolve pass + 2-Volume Modifier Volume shadow mask + shadow_scale
// - Supports 1x-4x internal scaling, punch-through alpha test, offset/specular RGB,
//   tex_env_mode (0..3), DC_TEX_FLAG (CLAMP/FLIP/BILINEAR/IGNORE_TEX_ALPHA), and 8 Virtual RTTs.

struct DcPvr2UniformSlot0 {
  fog_color: vec4<f32>,
  fog_vertex_color: vec4<f32>,
  blend_modes: vec4<u32>,
  pvr_params: vec4<f32>,
  fog_params: vec4<f32>,
  flags_ext: vec4<u32>,
};

struct DcPvr2FogTable {
  entries: array<vec4<f32>, 32>,
};

struct DcOitNode {
  color_packed: u32,
  depth_bits: u32,
  blend_packed: u32,
  next: u32,
};

@group(0) @binding(0) var<uniform> u0: DcPvr2UniformSlot0;
@group(0) @binding(1) var<uniform> u_fog: DcPvr2FogTable;
@group(0) @binding(2) var u_sampler: sampler;
@group(0) @binding(3) var u_tex: texture_2d<f32>;

@group(1) @binding(0) var<storage, read_write> oit_heads: array<atomic<u32>>;
@group(1) @binding(1) var<storage, read_write> oit_counter: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> oit_nodes: array<DcOitNode>;
@group(1) @binding(3) var<storage, read_write> mv_mask: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> opaque_depth: array<atomic<u32>>;

struct VsIn {
  @location(0) pos: vec4<f32>,
  @location(1) base_color: vec4<f32>,
  @location(2) offset_color: vec4<f32>,
  @location(3) uv_flags: vec4<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) base_color: vec4<f32>,
  @location(1) offset_color: vec4<f32>,
  @location(2) uv_flags: vec4<f32>,
};

fn dc_wrap_uv_axis(coord: f32, clamp_en: bool, flip_en: bool) -> f32 {
  if (clamp_en) {
    return clamp(coord, 0.0, 1.0);
  }
  if (flip_en) {
    let f = floor(coord);
    let frac = coord - f;
    let odd = (i32(f) & 1) != 0;
    return select(frac, 1.0 - frac, odd);
  }
  return fract(coord);
}

fn dc_fog_table_lookup(idx: u32) -> f32 {
  let clamped = min(idx, 127u);
  let v = u_fog.entries[clamped >> 2u];
  let lane = clamped & 3u;
  if (lane == 0u) { return v.x; }
  if (lane == 1u) { return v.y; }
  if (lane == 2u) { return v.z; }
  return v.w;
}

fn dc_eval_table_fog(z_norm: f32) -> f32 {
  let z_c = clamp(z_norm, 0.0, 0.999999);
  let inv_w = z_c / max(1.0 - z_c, 0.000001);
  let density = max(u0.fog_params.x, 0.000001);
  let val = clamp(inv_w * density, 1.0, 255.9999);
  let e = clamp(floor(log2(val)), 0.0, 7.0);
  let m_f = (val / exp2(e) - 1.0) * 16.0;
  let idx0 = u32(clamp(i32(e) * 16 + i32(floor(m_f)), 0, 127));
  let idx1 = min(idx0 + 1u, 127u);
  let raw = mix(dc_fog_table_lookup(idx0), dc_fog_table_lookup(idx1), fract(m_f));
  return clamp(raw, u0.fog_params.y, u0.fog_params.z);
}

fn dc_shade_fragment(in: VsOut, sampled_tex: vec4<f32>) -> vec4<f32> {
  let list_flags = u0.flags_ext.x;
  let tex_flags = u0.flags_ext.y;
  let use_alpha = (list_flags & 128u) != 0u;
  let textured = (list_flags & 256u) != 0u;
  let offset_en = (list_flags & 512u) != 0u;
  let fog_mode = (list_flags >> 10u) & 3u;
  let ignore_tex_alpha = (tex_flags & 32u) != 0u;

  var tex = sampled_tex;
  if (ignore_tex_alpha) {
    tex.a = 1.0;
  }

  let base = vec4<f32>(in.base_color.rgb, select(1.0, in.base_color.a, use_alpha));
  var col = base;
  if (textured) {
    let env_mode = u32(max(0.0, floor(in.uv_flags.z + 0.5))) & 3u;
    if (env_mode == 0u) {
      // Decal
      col = tex;
    } else if (env_mode == 1u) {
      // Modulate
      col = vec4<f32>(tex.rgb * base.rgb, tex.a);
    } else if (env_mode == 2u) {
      // DecalAlpha
      col = vec4<f32>(mix(base.rgb, tex.rgb, tex.a), base.a);
    } else {
      // ModulateAlpha
      col = vec4<f32>(tex.rgb * base.rgb, tex.a * base.a);
    }
  }

  if (offset_en) {
    col = vec4<f32>(clamp(col.rgb + in.offset_color.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), col.a);
  }

  if (fog_mode == 0u || fog_mode == 3u) {
    let fog_a = dc_eval_table_fog(in.pos.z);
    let out_a = select(col.a, fog_a, fog_mode == 3u);
    col = vec4<f32>(mix(col.rgb, u0.fog_color.rgb, fog_a), out_a);
  } else if (fog_mode == 1u) {
    let fog_a = clamp(in.offset_color.a, u0.fog_params.y, u0.fog_params.z);
    col = vec4<f32>(mix(col.rgb, u0.fog_vertex_color.rgb, fog_a), col.a);
  }

  return clamp(col, vec4<f32>(0.0), vec4<f32>(1.0));
}

fn dc_pack_rgba8(c: vec4<f32>) -> u32 {
  let cl = clamp(c, vec4<f32>(0.0), vec4<f32>(1.0));
  let r = u32(floor(cl.r * 255.0 + 0.5)) & 255u;
  let g = u32(floor(cl.g * 255.0 + 0.5)) & 255u;
  let b = u32(floor(cl.b * 255.0 + 0.5)) & 255u;
  let a = u32(floor(cl.a * 255.0 + 0.5)) & 255u;
  return r | (g << 8u) | (b << 16u) | (a << 24u);
}

fn dc_unpack_rgba8(p: u32) -> vec4<f32> {
  return vec4<f32>(
    f32(p & 255u) / 255.0,
    f32((p >> 8u) & 255u) / 255.0,
    f32((p >> 16u) & 255u) / 255.0,
    f32((p >> 24u) & 255u) / 255.0,
  );
}

fn dc_blend_factor(mode: u32, is_src: bool, src: vec4<f32>, dst: vec4<f32>) -> vec4<f32> {
  if (mode == 0u) { return vec4<f32>(0.0); }
  if (mode == 1u) { return vec4<f32>(1.0); }
  if (mode == 2u) { return select(src, dst, is_src); }
  if (mode == 3u) { return vec4<f32>(1.0) - select(src, dst, is_src); }
  if (mode == 4u) { return vec4<f32>(src.a); }
  if (mode == 5u) { return vec4<f32>(1.0 - src.a); }
  if (mode == 6u) { return vec4<f32>(dst.a); }
  return vec4<f32>(1.0 - dst.a);
}

fn dc_depth_test_pass(func: u32, incoming: f32, existing: f32) -> bool {
  let f = func & 7u;
  if (f == 0u) { return false; }
  if (f == 1u) { return incoming < existing; }
  if (f == 2u) { return abs(incoming - existing) <= 0.000001; }
  if (f == 3u) { return incoming <= existing + 0.000001; }
  if (f == 4u) { return incoming > existing; }
  if (f == 5u) { return abs(incoming - existing) > 0.000001; }
  if (f == 6u) { return incoming >= existing - 0.000001; }
  return true;
}

fn dc_update_opaque_depth(pidx: u32, depth_func: u32, depth_write: bool, raw_z: f32) -> bool {
  if (pidx >= arrayLength(&opaque_depth)) {
    return true;
  }
  let cur_z = select(raw_z, 0.0, raw_z <= 0.0);
  let cur_bits = bitcast<u32>(cur_z);
  let f = depth_func & 7u;
  if (depth_write) {
    if (f == 4u || f == 6u) {
      let prev_bits = atomicMax(&opaque_depth[pidx], cur_bits);
      return dc_depth_test_pass(depth_func, cur_z, bitcast<f32>(prev_bits));
    }
    if (f == 1u || f == 3u) {
      let prev_bits = atomicMin(&opaque_depth[pidx], cur_bits);
      return dc_depth_test_pass(depth_func, cur_z, bitcast<f32>(prev_bits));
    }
  }
  let existing_bits = atomicLoad(&opaque_depth[pidx]);
  let existing_z = bitcast<f32>(existing_bits);
  if (!dc_depth_test_pass(depth_func, cur_z, existing_z)) {
    return false;
  }
  if (depth_write) {
    atomicStore(&opaque_depth[pidx], cur_bits);
  }
  return true;
}

@vertex
fn vs_dc_pvr2(in: VsIn) -> VsOut {
  var out: VsOut;
  let inv_w = max(in.pos.w, 0.000001);
  let w_clip = 1.0 / inv_w;
  let depth_z = clamp(in.pos.z, 0.0, 1.0);
  out.pos = vec4<f32>(in.pos.x * w_clip, in.pos.y * w_clip, depth_z * w_clip, w_clip);
  out.base_color = in.base_color;
  out.offset_color = in.offset_color;
  out.uv_flags = in.uv_flags;
  return out;
}

@fragment
fn fs_dc_pvr2_opaque(in: VsOut) -> @location(0) vec4<f32> {
  let tex_flags = u0.flags_ext.y;
  let clamp_u = (tex_flags & 1u) != 0u;
  let clamp_v = (tex_flags & 2u) != 0u;
  let flip_u = (tex_flags & 4u) != 0u;
  let flip_v = (tex_flags & 8u) != 0u;
  let sample_uv = vec2<f32>(
    dc_wrap_uv_axis(in.uv_flags.x, clamp_u, flip_u),
    dc_wrap_uv_axis(in.uv_flags.y, clamp_v, flip_v),
  );
  let sampled_tex = textureSample(u_tex, u_sampler, sample_uv);
  let shaded = dc_shade_fragment(in, sampled_tex);

  let list_type = u0.flags_ext.x & 7u;
  let depth_write = (u0.flags_ext.x & 8u) != 0u;
  let depth_func = (u0.flags_ext.x >> 4u) & 7u;
  let target_w = max(1u, u32(floor(u0.pvr_params.x * max(1.0, u0.fog_params.w) + 0.5)));
  let px = u32(max(0.0, floor(in.pos.x)));
  let py = u32(max(0.0, floor(in.pos.y)));
  let pidx = py * target_w + px;
  let passed_z = dc_update_opaque_depth(pidx, depth_func, depth_write, clamp(in.pos.z, 0.0, 1.0));
  if (passed_z && (list_type == 0u || list_type == 4u) && pidx < arrayLength(&mv_mask)) {
    if ((u0.flags_ext.x & 8192u) != 0u) {
      atomicOr(&mv_mask[pidx], 8u);
    } else {
      atomicAnd(&mv_mask[pidx], ~8u);
    }
  }

  // Opaque passes (`list_type == 0`) always write alpha = 1.0 (consistent with PVR2 opaque
  // accumulation output), while non-OIT translucent Blend passes (`list_type == 2`) preserve
  // `shaded.a` for hardware alpha blending. Punch-through discard runs exclusively in
  // `fs_dc_pvr2_punch_through` (`list_type == 4`).
  let out_a = select(shaded.a, 1.0, list_type == 0u);
  let _keep = (u0.pvr_params.x + u0.pvr_params.y + f32(u0.blend_modes.x + u0.flags_ext.z)) * 0.0;
  return vec4<f32>(shaded.rgb, clamp(out_a + _keep, 0.0, 1.0));
}

@fragment
fn fs_dc_pvr2_punch_through(in: VsOut) -> @location(0) vec4<f32> {
  let tex_flags = u0.flags_ext.y;
  let clamp_u = (tex_flags & 1u) != 0u;
  let clamp_v = (tex_flags & 2u) != 0u;
  let flip_u = (tex_flags & 4u) != 0u;
  let flip_v = (tex_flags & 8u) != 0u;
  let sample_uv = vec2<f32>(
    dc_wrap_uv_axis(in.uv_flags.x, clamp_u, flip_u),
    dc_wrap_uv_axis(in.uv_flags.y, clamp_v, flip_v),
  );
  // Sample in uniform control flow prior to conditional punch-through discard
  let sampled_tex = textureSample(u_tex, u_sampler, sample_uv);
  let shaded = dc_shade_fragment(in, sampled_tex);

  let pt_ref = select(u0.pvr_params.z, in.uv_flags.w, in.uv_flags.w > 0.0);
  if (shaded.a < pt_ref) {
    discard;
  }

  let depth_write = (u0.flags_ext.x & 8u) != 0u;
  let depth_func = (u0.flags_ext.x >> 4u) & 7u;
  let target_w = max(1u, u32(floor(u0.pvr_params.x * max(1.0, u0.fog_params.w) + 0.5)));
  let px = u32(max(0.0, floor(in.pos.x)));
  let py = u32(max(0.0, floor(in.pos.y)));
  let pidx = py * target_w + px;
  let passed_z = dc_update_opaque_depth(pidx, depth_func, depth_write, clamp(in.pos.z, 0.0, 1.0));
  if (passed_z && pidx < arrayLength(&mv_mask)) {
    if ((u0.flags_ext.x & 8192u) != 0u) {
      atomicOr(&mv_mask[pidx], 8u);
    } else {
      atomicAnd(&mv_mask[pidx], ~8u);
    }
  }

  let _keep = (u0.pvr_params.x + u0.pvr_params.y + f32(u0.blend_modes.x + u0.flags_ext.z)) * 0.0;
  return vec4<f32>(shaded.rgb, clamp(shaded.a + _keep, 0.0, 1.0));
}

@fragment
fn fs_dc_pvr2_modvol(in: VsOut) -> @location(0) vec4<f32> {
  let target_w = max(1u, u32(floor(u0.pvr_params.x * max(1.0, u0.fog_params.w) + 0.5)));
  let px = u32(max(0.0, floor(in.pos.x)));
  let py = u32(max(0.0, floor(in.pos.y)));
  let pidx = py * target_w + px;
  let depth_func = (u0.flags_ext.x >> 4u) & 7u;
  if (pidx < arrayLength(&opaque_depth)) {
    let existing_z = bitcast<f32>(atomicLoad(&opaque_depth[pidx]));
    if (!dc_depth_test_pass(depth_func, clamp(in.pos.z, 0.0, 1.0), existing_z)) {
      return vec4<f32>(0.0);
    }
  }
  if (pidx < arrayLength(&mv_mask)) {
    let list_type = u0.flags_ext.x & 7u;
    let vol_bit = select(1u, 2u, list_type == 3u);
    let mv_tag = in.offset_color.a;
    if (mv_tag >= 1.5) {
      // LastPolygonExclude (2.0): mark excluded
      atomicOr(&mv_mask[pidx], 4u);
    } else if (mv_tag >= 0.5) {
      // FirstPolygonInclude (1.0): mark inside modifier volume
      atomicOr(&mv_mask[pidx], vol_bit);
    } else {
      // Other (0.0): parity toggle for general volume faces
      atomicXor(&mv_mask[pidx], vol_bit);
    }
  }
  return vec4<f32>(0.0);
}

@fragment
fn fs_dc_pvr2_oit_accum(in: VsOut) -> @location(0) vec4<f32> {
  let tex_flags = u0.flags_ext.y;
  let clamp_u = (tex_flags & 1u) != 0u;
  let clamp_v = (tex_flags & 2u) != 0u;
  let flip_u = (tex_flags & 4u) != 0u;
  let flip_v = (tex_flags & 8u) != 0u;
  let sample_uv = vec2<f32>(
    dc_wrap_uv_axis(in.uv_flags.x, clamp_u, flip_u),
    dc_wrap_uv_axis(in.uv_flags.y, clamp_v, flip_v),
  );
  let sampled_tex = textureSample(u_tex, u_sampler, sample_uv);
  let shaded = dc_shade_fragment(in, sampled_tex);

  let target_w = max(1u, u32(floor(u0.pvr_params.x * max(1.0, u0.fog_params.w) + 0.5)));
  let px = u32(max(0.0, floor(in.pos.x)));
  let py = u32(max(0.0, floor(in.pos.y)));
  let pidx = py * target_w + px;
  let depth_func = (u0.flags_ext.x >> 4u) & 7u;
  if (pidx < arrayLength(&opaque_depth)) {
    let existing_z = bitcast<f32>(atomicLoad(&opaque_depth[pidx]));
    if (!dc_depth_test_pass(depth_func, clamp(in.pos.z, 0.0, 1.0), existing_z)) {
      return vec4<f32>(0.0);
    }
  }

  let max_nodes = atomicLoad(&oit_counter[1]);
  let node_idx = atomicAdd(&oit_counter[0], 1u);
  if (node_idx < max_nodes && pidx < arrayLength(&oit_heads)) {
    let prev = atomicExchange(&oit_heads[pidx], node_idx);
    let shadow_bit = select(0u, 256u, (u0.flags_ext.x & 8192u) != 0u);
    let blend_packed = (u0.blend_modes.x & 7u) | ((u0.blend_modes.y & 7u) << 4u) | shadow_bit;
    oit_nodes[node_idx] = DcOitNode(
      dc_pack_rgba8(shaded),
      bitcast<u32>(in.pos.z),
      blend_packed,
      prev,
    );
  }
  return vec4<f32>(0.0);
}

struct ResolveVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_dc_pvr2_resolve(@builtin(vertex_index) vid: u32) -> ResolveVsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  let p = positions[vid];
  var out: ResolveVsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
  return out;
}

@fragment
fn fs_dc_pvr2_resolve(in: ResolveVsOut) -> @location(0) vec4<f32> {
  let target_w = max(1u, u32(floor(u0.pvr_params.x * max(1.0, u0.fog_params.w) + 0.5)));
  let px = u32(max(0.0, floor(in.pos.x)));
  let py = u32(max(0.0, floor(in.pos.y)));
  let pidx = py * target_w + px;

  var accum = textureSample(u_tex, u_sampler, in.uv);

  // Apply 2-volume modifier shadow darkening and clear per-pixel mask for next frame
  var mask: u32 = 0u;
  if (pidx < arrayLength(&mv_mask)) {
    mask = atomicExchange(&mv_mask[pidx], 0u);
  }
  let modvol_on = (u0.flags_ext.w & 8u) != 0u;
  let in_shadow = modvol_on && ((mask & 3u) != 0u) && ((mask & 4u) == 0u);
  let opaque_shadow_affected = (mask & 8u) != 0u;
  let shadow_scale = clamp(u0.pvr_params.w, 0.0, 1.0);
  if (in_shadow && opaque_shadow_affected) {
    accum = vec4<f32>(accum.rgb * shadow_scale, accum.a);
  }

  // Drain per-pixel OIT linked list (up to 16 fragments). Prepending via atomicExchange
  // visits nodes newest -> oldest; record each node's monotonic allocation index (`head`)
  // so equal-depth fragments resolve in original submission order (oldest -> newest).
  var head: u32 = 0xffffffffu;
  if (pidx < arrayLength(&oit_heads)) {
    head = atomicExchange(&oit_heads[pidx], 0xffffffffu);
  }
  var frags: array<DcOitNode, 16>;
  var frag_ids: array<u32, 16>;
  var count: u32 = 0u;
  while (head != 0xffffffffu && count < 16u) {
    let n = oit_nodes[head];
    frags[count] = n;
    frag_ids[count] = head;
    count = count + 1u;
    head = n.next;
  }

  // Insertion sort back-to-front by (depth ascending, node_idx ascending):
  // smaller depth = farther (blended first); equal-depth ties preserve painter's
  // submission order (smaller node_idx = older blended first, newest blended on top).
  for (var i: u32 = 1u; i < count; i = i + 1u) {
    let key = frags[i];
    let key_id = frag_ids[i];
    let key_z = bitcast<f32>(key.depth_bits);
    var j: u32 = i;
    while (j > 0u) {
      let prev_z = bitcast<f32>(frags[j - 1u].depth_bits);
      if (prev_z > key_z || (prev_z == key_z && frag_ids[j - 1u] > key_id)) {
        frags[j] = frags[j - 1u];
        frag_ids[j] = frag_ids[j - 1u];
        j = j - 1u;
      } else {
        break;
      }
    }
    frags[j] = key;
    frag_ids[j] = key_id;
  }

  for (var k: u32 = 0u; k < count; k = k + 1u) {
    let node = frags[k];
    var src = dc_unpack_rgba8(node.color_packed);
    if (in_shadow && (node.blend_packed & 256u) != 0u) {
      src = vec4<f32>(src.rgb * shadow_scale, src.a);
    }
    let src_mode = node.blend_packed & 7u;
    let dst_mode = (node.blend_packed >> 4u) & 7u;
    let sf = dc_blend_factor(src_mode, true, src, accum);
    let df = dc_blend_factor(dst_mode, false, src, accum);
    accum = clamp(src * sf + accum * df, vec4<f32>(0.0), vec4<f32>(1.0));
  }

  let _keep = (u_fog.entries[0].x + u0.fog_color.a + f32(u0.flags_ext.z)) * 0.0;
  return vec4<f32>(accum.rgb, clamp(accum.a + _keep, 0.0, 1.0));
}
"#;

/// Sub-pipeline pass kind for cached `wgpu::RenderPipeline` variants.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DcPassKind {
    Opaque,
    PunchThrough,
    ModVol,
    Oit,
    Blend,
}

/// Cache key identifying a unique `SHADER_DC_PVR2` `wgpu::RenderPipeline` configuration.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DcPipelineKey {
    pub pass_kind: DcPassKind,
    pub topology: u8,
    /// `0=None`, `1=Uint16`, `2=Uint32` (only set for indexed strip topologies).
    pub strip_index_fmt: u8,
    pub depth_write: bool,
    pub depth_func: u8,
    /// `0=None`, `1=Front` (`CULL_CCW`), `2=Back` (`CULL_CW`).
    pub cull_mode: u8,
    pub src_blend: u8,
    pub dst_blend: u8,
}

/// Maps Dreamcast `render_target_id` (`1..=8`) to 0-based GPU Virtual RTT index (`0..=7`).
#[inline]
pub(crate) const fn resolve_dc_rtt_index(rtt_id: u32) -> usize {
    if rtt_id >= 1 && rtt_id <= DC_VIRTUAL_RTT_POOL_SIZE as u32 {
        (rtt_id - 1) as usize
    } else {
        (rtt_id as usize) % DC_VIRTUAL_RTT_POOL_SIZE
    }
}

/// Maps Dreamcast PowerVR2 reverse-Z depth function (`0..=7`) to `wgpu::CompareFunction`.
#[inline]
pub(crate) const fn map_dc_depth_compare(func: u8) -> wgpu::CompareFunction {
    match func & 7 {
        DC_DEPTH_NEVER => wgpu::CompareFunction::Never,
        DC_DEPTH_LESS => wgpu::CompareFunction::Less,
        DC_DEPTH_EQUAL => wgpu::CompareFunction::Equal,
        DC_DEPTH_LEQUAL => wgpu::CompareFunction::LessEqual,
        DC_DEPTH_GREATER => wgpu::CompareFunction::Greater,
        DC_DEPTH_NOTEQUAL => wgpu::CompareFunction::NotEqual,
        DC_DEPTH_GEQUAL => wgpu::CompareFunction::GreaterEqual,
        _ => wgpu::CompareFunction::Always,
    }
}

/// Maps Dreamcast PowerVR2 blend factor (`0..=7`) to `wgpu::BlendFactor`.
#[inline]
pub(crate) const fn map_dc_blend_factor(mode: u8, is_src: bool) -> wgpu::BlendFactor {
    match mode & 7 {
        DC_BLEND_ZERO => wgpu::BlendFactor::Zero,
        DC_BLEND_ONE => wgpu::BlendFactor::One,
        DC_BLEND_OTHER_COLOR => {
            if is_src {
                wgpu::BlendFactor::Dst
            } else {
                wgpu::BlendFactor::Src
            }
        }
        DC_BLEND_INV_OTHER_COLOR => {
            if is_src {
                wgpu::BlendFactor::OneMinusDst
            } else {
                wgpu::BlendFactor::OneMinusSrc
            }
        }
        DC_BLEND_SRC_ALPHA => wgpu::BlendFactor::SrcAlpha,
        DC_BLEND_INV_SRC_ALPHA => wgpu::BlendFactor::OneMinusSrcAlpha,
        DC_BLEND_DST_ALPHA => wgpu::BlendFactor::DstAlpha,
        _ => wgpu::BlendFactor::OneMinusDstAlpha,
    }
}

/// Maps WGP1 topology code (`0..=4`) to `wgpu::PrimitiveTopology`.
#[inline]
pub(crate) const fn map_dc_topology(topology: u8) -> wgpu::PrimitiveTopology {
    match topology {
        0 => wgpu::PrimitiveTopology::PointList,
        1 => wgpu::PrimitiveTopology::LineList,
        2 => wgpu::PrimitiveTopology::LineStrip,
        4 => wgpu::PrimitiveTopology::TriangleStrip,
        _ => wgpu::PrimitiveTopology::TriangleList,
    }
}

/// Resolves a `DcPipelineKey` plus `(is_oit_accum, is_modvol)` flags from active Slot 0 & draw state.
pub(crate) fn resolve_dc_pipeline_key(
    topology: u32,
    indexed_format: Option<wgpu::IndexFormat>,
    list_flags: u16,
    slot0: &[u8; DC_PVR2_UNIFORM_SLOT0_BYTES],
) -> (DcPipelineKey, bool, bool) {
    let list_type = list_flags & DC_FLAG_LIST_TYPE_MASK;
    let depth_write = (list_flags & DC_FLAG_DEPTH_WRITE) != 0;
    let depth_func = ((list_flags >> DC_FLAG_DEPTH_FUNC_SHIFT) & 7) as u8;
    let oit_preferred = (list_flags & DC_FLAG_OIT_PREFERRED) != 0;
    let cull_bits = ((list_flags >> DC_FLAG_CULL_MODE_SHIFT) & 3) as u8;

    let src_blend = (read_u32_le(slot0, 32) & 7) as u8;
    let dst_blend = (read_u32_le(slot0, 36) & 7) as u8;
    let display_ctrl = read_u32_le(slot0, 92);
    let oit_enabled = (display_ctrl & DC_DISPLAY_CTRL_OIT_ENABLED) != 0;

    let is_modvol = list_type == DC_LIST_OPAQUE_MV || list_type == DC_LIST_TRANSLUCENT_MV;
    let is_translucent = list_type == DC_LIST_TRANSLUCENT;
    let is_punch_through = list_type == DC_LIST_PUNCH_THROUGH;
    let is_oit_accum = is_translucent && oit_preferred && oit_enabled;

    let pass_kind = if is_modvol {
        DcPassKind::ModVol
    } else if is_oit_accum {
        DcPassKind::Oit
    } else if is_translucent {
        DcPassKind::Blend
    } else if is_punch_through {
        DcPassKind::PunchThrough
    } else {
        DcPassKind::Opaque
    };

    // Under `FrontFace::Ccw`, screen-space CCW triangles are Front and screen-space CW are Back:
    // `CULL_CCW` -> `Face::Front`, `CULL_CW` -> `Face::Back`.
    let cull_mode = match cull_bits {
        DC_CULL_CCW => 1,
        DC_CULL_CW => 2,
        _ => 0,
    };

    let eff_depth_write = match pass_kind {
        DcPassKind::Opaque | DcPassKind::PunchThrough | DcPassKind::Blend => depth_write,
        DcPassKind::ModVol | DcPassKind::Oit => false,
    };
    let (sb, db) = if pass_kind == DcPassKind::Blend {
        (src_blend, dst_blend)
    } else {
        (0, 0)
    };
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

    (
        DcPipelineKey {
            pass_kind,
            topology: topo,
            strip_index_fmt,
            depth_write: eff_depth_write,
            depth_func,
            cull_mode,
            src_blend: sb,
            dst_blend: db,
        },
        is_oit_accum,
        is_modvol,
    )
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

/// Builds a default locked `96`-byte Uniform Slot 0 payload for Dreamcast PowerVR2.
pub(crate) fn default_dc_slot0_bytes(
    scale: u8,
    base_w: u16,
    base_h: u16,
) -> [u8; DC_PVR2_UNIFORM_SLOT0_BYTES] {
    let mut out = [0u8; DC_PVR2_UNIFORM_SLOT0_BYTES];
    // fog_color
    for (i, &v) in [0.05f32, 0.08, 0.14, 1.0].iter().enumerate() {
        write_f32_le(&mut out, i * 4, v);
    }
    // fog_vertex_color
    for (i, &v) in [0.05f32, 0.08, 0.14, 1.0].iter().enumerate() {
        write_f32_le(&mut out, 16 + i * 4, v);
    }
    // blend_modes: [SrcAlpha, InvSrcAlpha, 0, 0]
    write_u32_le(&mut out, 32, DC_BLEND_SRC_ALPHA as u32);
    write_u32_le(&mut out, 36, DC_BLEND_INV_SRC_ALPHA as u32);
    write_u32_le(&mut out, 40, 0);
    write_u32_le(&mut out, 44, 0);
    // pvr_params: [fb_w, fb_h, pt_alpha_ref, shadow_scale]
    write_f32_le(&mut out, 48, base_w as f32);
    write_f32_le(&mut out, 52, base_h as f32);
    write_f32_le(&mut out, 56, 0.5);
    write_f32_le(&mut out, 60, 0.5);
    // fog_params: [fog_density, fog_clamp_min, fog_clamp_max, internal_scale]
    write_f32_le(&mut out, 64, 128.0);
    write_f32_le(&mut out, 68, 0.0);
    write_f32_le(&mut out, 72, 1.0);
    write_f32_le(&mut out, 76, scale.clamp(1, 4) as f32);
    // flags_ext: [list_flags, tex_flags, palette_fmt, display_ctrl]
    let default_flags = DC_LIST_OPAQUE
        | DC_FLAG_DEPTH_WRITE
        | ((DC_DEPTH_GEQUAL as u16) << DC_FLAG_DEPTH_FUNC_SHIFT)
        | ((DC_FOG_OFF as u16) << DC_FLAG_FOG_MODE_SHIFT);
    let display_ctrl =
        DC_DISPLAY_CTRL_VGA | DC_DISPLAY_CTRL_OIT_ENABLED | DC_DISPLAY_CTRL_MODVOL_ENABLED;
    write_u32_le(&mut out, 80, default_flags as u32);
    write_u32_le(&mut out, 84, 0);
    write_u32_le(&mut out, 88, 0);
    write_u32_le(&mut out, 92, display_ctrl);
    out
}

/// Builds a default 128-entry PowerVR2 fog table (`idx 0 = 1.0`, `idx 127 = 0.0`).
pub(crate) fn default_dc_fog_table() -> [f32; DC_PVR2_FOG_TABLE_ENTRIES] {
    let mut table = [0.0f32; DC_PVR2_FOG_TABLE_ENTRIES];
    for (i, entry) in table.iter_mut().enumerate() {
        *entry = 1.0 - (i as f32) / ((DC_PVR2_FOG_TABLE_ENTRIES - 1) as f32);
    }
    table
}

/// Encodes the default 128-entry PowerVR2 fog table into `512` little-endian bytes.
pub(crate) fn default_dc_fog_table_bytes() -> [u8; DC_PVR2_UNIFORM_SLOT1_BYTES] {
    let table = default_dc_fog_table();
    let mut out = [0u8; DC_PVR2_UNIFORM_SLOT1_BYTES];
    for (i, &val) in table.iter().enumerate() {
        write_f32_le(&mut out, i * 4, val);
    }
    out
}

/// Probes a `WGP1` `SHADER_DC_PVR2` stream for its active 1× framebuffer dimensions
/// (from Slot 0 `pvr_params[0..2]`), defaulting cleanly to `(640, 480)`.
pub(crate) fn detect_dc_display_dimensions(cmd_bytes: &[u8]) -> (u16, u16) {
    for cmd in GpuCommandIter::new(cmd_bytes) {
        if cmd.opcode == GpuCommandOpcode::SetUniforms && cmd.payload.len() >= 8 {
            let slot = read_u32_le(cmd.payload, 0);
            let data_len = read_u32_le(cmd.payload, 4) as usize;
            let data = &cmd.payload[8..cmd.payload.len().min(8 + data_len)];
            if slot == 0 && data.len() >= DC_PVR2_UNIFORM_SLOT0_BYTES {
                let wf = read_f32_le(data, 48);
                let hf = read_f32_le(data, 52);
                if wf.is_finite() && hf.is_finite() {
                    let w = wf.round() as i32;
                    let h = hf.round() as i32;
                    if w >= DC_PVR2_MIN_WIDTH as i32
                        && w <= DC_PVR2_MAX_WIDTH as i32
                        && h >= DC_PVR2_MIN_HEIGHT as i32
                        && h <= DC_PVR2_MAX_HEIGHT as i32
                    {
                        return (w as u16, h as u16);
                    }
                }
            }
        }
    }
    (DC_PVR2_BASE_WIDTH, DC_PVR2_BASE_HEIGHT)
}

/// Encodes an unbounded positive `1/w` depth value into strictly monotonic `(0, 1)` `z_norm`
/// (`inv_w / (inv_w + 1.0)`), matching `dc-pvr2`'s locked `DcPvr2Vertex.pos.z` contract.
#[cfg(test)]
#[inline]
pub(crate) fn encode_dc_z_norm(inv_w: f32) -> f32 {
    let w = if inv_w.is_finite() {
        inv_w.max(1e-6)
    } else {
        1e-6
    };
    w / (w + 1.0)
}

/// Recovers unbounded `1/w` from monotonic `z_norm = inv_w / (inv_w + 1.0)` (matching
/// `DC_PVR2_WGSL::dc_eval_table_fog`).
#[inline]
pub(crate) fn decode_dc_z_norm_to_inv_w(z_norm: f32) -> f32 {
    let z_c = z_norm.clamp(0.0, 0.999_999);
    z_c / (1.0 - z_c).max(0.000_001)
}

/// Exact PowerVR2 128-entry logarithmic fog table lookup matching `DC_PVR2_WGSL`.
pub(crate) fn eval_dc_table_fog(
    z_norm: f32,
    fog_table: &[f32; DC_PVR2_FOG_TABLE_ENTRIES],
    density: f32,
    clamp_min: f32,
    clamp_max: f32,
) -> f32 {
    let inv_w = decode_dc_z_norm_to_inv_w(z_norm);
    let safe_density = density.max(1e-6);
    let val = (inv_w * safe_density).clamp(1.0, 255.9999);
    let e = val.log2().floor().clamp(0.0, 7.0);
    let m_f = (val / e.exp2() - 1.0) * 16.0;
    let idx0 = ((e as i32) * 16 + (m_f.floor() as i32)).clamp(0, 127) as usize;
    let idx1 = (idx0 + 1).min(127);
    let frac = m_f - m_f.floor();
    let raw = fog_table[idx0] + (fog_table[idx1] - fog_table[idx0]) * frac;
    raw.clamp(clamp_min, clamp_max)
}

/// Telemetry returned by [`execute_dc_pvr2_software`].
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct SwDcPvr2Counters {
    pub command_count: u32,
    pub pass_count: u32,
    pub draw_calls: u32,
    pub textures_uploaded: u32,
    pub texture_cache_hits: u32,
    pub rtt_captures: u32,
    pub rtt_binds: u32,
    pub oit_resolved: bool,
    pub modifier_volumes_applied: bool,
    pub last_pipeline_flags: u16,
}

#[derive(Copy, Clone)]
struct SwDcSlot0 {
    fog_color: [f32; 4],
    fog_vertex_color: [f32; 4],
    blend_modes: [u32; 4],
    pvr_params: [f32; 4],
    fog_params: [f32; 4],
    flags_ext: [u32; 4],
}

impl SwDcSlot0 {
    fn from_bytes(bytes: &[u8]) -> Self {
        let rf = |off: usize| read_f32_le(bytes, off);
        let ru = |off: usize| read_u32_le(bytes, off);
        Self {
            fog_color: [rf(0), rf(4), rf(8), rf(12)],
            fog_vertex_color: [rf(16), rf(20), rf(24), rf(28)],
            blend_modes: [ru(32), ru(36), ru(40), ru(44)],
            pvr_params: [rf(48), rf(52), rf(56), rf(60)],
            fog_params: [rf(64), rf(68), rf(72), rf(76)],
            flags_ext: [ru(80), ru(84), ru(88), ru(92)],
        }
    }
}

#[derive(Copy, Clone)]
struct SwDcOitFrag {
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    z_norm: f32,
    submit_order: u32,
    src_mode: u8,
    dst_mode: u8,
    shadow_affected: bool,
}

#[inline]
fn dc_depth_test_pass(func: u8, incoming_inv_w: f32, existing_inv_w: f32) -> bool {
    match func & 7 {
        DC_DEPTH_NEVER => false,
        DC_DEPTH_LESS => incoming_inv_w < existing_inv_w,
        DC_DEPTH_EQUAL => (incoming_inv_w - existing_inv_w).abs() <= 1e-6,
        DC_DEPTH_LEQUAL => incoming_inv_w <= existing_inv_w + 1e-6,
        DC_DEPTH_GREATER => incoming_inv_w > existing_inv_w,
        DC_DEPTH_NOTEQUAL => (incoming_inv_w - existing_inv_w).abs() > 1e-6,
        DC_DEPTH_GEQUAL => incoming_inv_w >= existing_inv_w - 1e-6,
        _ => true,
    }
}

#[inline]
fn dc_eval_blend_factor(mode: u8, is_src: bool, src: [f32; 4], dst: [f32; 4]) -> [f32; 4] {
    match mode & 7 {
        DC_BLEND_ZERO => [0.0; 4],
        DC_BLEND_ONE => [1.0; 4],
        DC_BLEND_OTHER_COLOR => {
            if is_src {
                dst
            } else {
                src
            }
        }
        DC_BLEND_INV_OTHER_COLOR => {
            let o = if is_src { dst } else { src };
            [1.0 - o[0], 1.0 - o[1], 1.0 - o[2], 1.0 - o[3]]
        }
        DC_BLEND_SRC_ALPHA => [src[3]; 4],
        DC_BLEND_INV_SRC_ALPHA => [1.0 - src[3]; 4],
        DC_BLEND_DST_ALPHA => [dst[3]; 4],
        _ => [1.0 - dst[3]; 4],
    }
}

#[inline]
fn dc_wrap_uv_axis(coord: f32, clamp_en: bool, flip_en: bool) -> f32 {
    if clamp_en {
        return coord.clamp(0.0, 1.0);
    }
    let f = coord.floor();
    let frac = coord - f;
    if flip_en && ((f as i32) & 1) != 0 {
        return 1.0 - frac;
    }
    frac
}

#[inline]
fn quantize_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
}

#[inline]
fn quantize_f32_rgba8(v: f32) -> f32 {
    (quantize_u8(v) as f32) / 255.0
}

fn sample_dc_texture(tex: &SwTexture, u: f32, v: f32, tex_flags: u32) -> [f32; 4] {
    let tw = tex.width as i32;
    let th = tex.height as i32;
    if tw <= 0 || th <= 0 || tex.rgba.len() < (tw as usize) * (th as usize) * 4 {
        return [1.0; 4];
    }
    let clamp_u = (tex_flags & DC_TEX_FLAG_CLAMP_U) != 0;
    let clamp_v = (tex_flags & DC_TEX_FLAG_CLAMP_V) != 0;
    let flip_u = (tex_flags & DC_TEX_FLAG_FLIP_U) != 0;
    let flip_v = (tex_flags & DC_TEX_FLAG_FLIP_V) != 0;
    let bilinear = (tex_flags & DC_TEX_FLAG_BILINEAR) != 0;
    let ignore_alpha = (tex_flags & DC_TEX_FLAG_IGNORE_TEX_ALPHA) != 0;

    let su = dc_wrap_uv_axis(u, clamp_u, flip_u);
    let sv = dc_wrap_uv_axis(v, clamp_v, flip_v);

    let read_px = |tx: i32, ty: i32| -> [f32; 4] {
        let cx = tx.clamp(0, tw - 1) as usize;
        let cy = ty.clamp(0, th - 1) as usize;
        let off = (cy * (tw as usize) + cx) * 4;
        [
            tex.rgba[off] as f32 / 255.0,
            tex.rgba[off + 1] as f32 / 255.0,
            tex.rgba[off + 2] as f32 / 255.0,
            if ignore_alpha {
                1.0
            } else {
                tex.rgba[off + 3] as f32 / 255.0
            },
        ]
    };

    if !bilinear || (tw == 1 && th == 1) {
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
    let wrap_idx = |idx: i32, size: i32, cl: bool| -> i32 {
        if cl {
            idx.clamp(0, size - 1)
        } else {
            idx.rem_euclid(size)
        }
    };
    let c00 = read_px(wrap_idx(x0, tw, clamp_u), wrap_idx(y0, th, clamp_v));
    let c10 = read_px(wrap_idx(x0 + 1, tw, clamp_u), wrap_idx(y0, th, clamp_v));
    let c01 = read_px(wrap_idx(x0, tw, clamp_u), wrap_idx(y0 + 1, th, clamp_v));
    let c11 = read_px(wrap_idx(x0 + 1, tw, clamp_u), wrap_idx(y0 + 1, th, clamp_v));

    let mut out = [0.0f32; 4];
    for ch in 0..4 {
        let top = c00[ch] + (c10[ch] - c00[ch]) * tx_frac;
        let bot = c01[ch] + (c11[ch] - c01[ch]) * tx_frac;
        out[ch] = top + (bot - top) * ty_frac;
    }
    out
}

/// Deterministic CPU `SoftwareFallback` rasterizer for `SHADER_DC_PVR2` (`ShaderPipelineId = 5`).
///
/// Implements bit-aligned parity with `DC_PVR2_WGSL` and `apps/web/src/renderer/`:
/// - Per-pixel OIT fragment accumulation (up to 16 fragments/pixel) & ascending `1/w` resolve
/// - 2-volume modifier shadow mask (`OpaqueMV`/`TranslucentMV`, `FirstPolygonInclude`,
///   `LastPolygonExclude`, parity toggle, `shadow_affected` bit 13, `shadow_scale`)
/// - Reverse-Z (`1/w`) depth functions `0..=7` (`clear_depth = 0.0`, default `GEqual`)
/// - `CULL_CCW` / `CULL_CW` winding, punch-through alpha test, `tex_env_mode 0..=3`,
///   `DC_TEX_FLAG`, `offset_color.rgb`, 128-entry `TABLE` & `TABLE2` fog + vertex fog,
///   `1×..=4×` internal scaling, 8 Virtual RTTs (`1..=8`), and clean primary stale-target reset.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_dc_pvr2_software(
    cmd_bytes: &[u8],
    base_w: u16,
    base_h: u16,
    target_w: u16,
    target_h: u16,
    scale: u8,
    tex_cache: &mut HashMap<u64, SwTexture>,
    virtual_rtt_rgba: &mut [Vec<u8>],
) -> (Vec<u8>, SwDcPvr2Counters) {
    let w = target_w as usize;
    let h = target_h as usize;
    let px_count = w * h;
    let byte_len = px_count * 4;

    // Fresh primary target cleared to opaque black + reverse-Z depth cleared to 0.0.
    let mut primary_rgba = vec![0u8; byte_len];
    for chunk in primary_rgba.chunks_exact_mut(4) {
        chunk[3] = 0xFF;
    }
    let mut depth_buf = vec![0.0f32; px_count];
    let mut mv_mask = vec![0u8; px_count];
    let mut oit_buckets: HashMap<usize, Vec<SwDcOitFrag>> = HashMap::new();

    let mut slot0 = SwDcSlot0::from_bytes(&default_dc_slot0_bytes(scale, base_w, base_h));
    let mut fog_table = default_dc_fog_table();
    let mut active_pipeline_flags = (slot0.flags_ext[0] & 0xFFFF) as u16;

    let mut viewport = [0.0f32, 0.0, target_w as f32, target_h as f32];
    let mut scissor = [0i32, 0, target_w as i32, target_h as i32];
    let mut active_rt_id: u32 = 0;
    let mut bound_tex_hash: Option<u64> = None;
    let mut bound_rtt_slot: Option<usize> = None;
    let mut cur_vertices: Vec<u8> = Vec::new();
    let mut cur_stride: usize = DC_PVR2_VERTEX_STRIDE as usize;
    let mut cur_indices: Vec<u8> = Vec::new();
    let mut cur_index_u32 = false;

    let mut oit_accumulated = false;
    let mut modvol_drawn = false;
    let mut counters = SwDcPvr2Counters {
        last_pipeline_flags: active_pipeline_flags,
        ..Default::default()
    };

    let resolve_cpu_slot = |rtt_id: u32, len: usize| -> usize {
        let idx = rtt_id as usize;
        if idx < len {
            idx
        } else {
            idx % len.max(1)
        }
    };

    let ensure_rtt_buf = |rtts: &mut [Vec<u8>], slot: usize| {
        if rtts[slot].len() != byte_len {
            rtts[slot].resize(byte_len, 0);
            for chunk in rtts[slot].chunks_exact_mut(4) {
                chunk[0] = 0;
                chunk[1] = 0;
                chunk[2] = 0;
                chunk[3] = 0xFF;
            }
        }
    };

    let resolve_oit_and_shadows = |target_buf: &mut [u8],
                                   slot0: &SwDcSlot0,
                                   mv_mask: &mut [u8],
                                   oit_buckets: &mut HashMap<usize, Vec<SwDcOitFrag>>,
                                   oit_accumulated: &mut bool,
                                   modvol_drawn: &mut bool,
                                   counters: &mut SwDcPvr2Counters| {
        let modvol_on = (slot0.flags_ext[3] & DC_DISPLAY_CTRL_MODVOL_ENABLED) != 0;
        let shadow_scale = slot0.pvr_params[3].clamp(0.0, 1.0);

        if modvol_on && *modvol_drawn {
            counters.modifier_volumes_applied = true;
            for (pidx, &mask) in mv_mask.iter().enumerate() {
                let in_shadow = (mask & 3) != 0 && (mask & 4) == 0;
                let opaque_affected = (mask & 8) != 0;
                if in_shadow && opaque_affected {
                    let off = pidx * 4;
                    let r = (target_buf[off] as f32 / 255.0) * shadow_scale;
                    let g = (target_buf[off + 1] as f32 / 255.0) * shadow_scale;
                    let b = (target_buf[off + 2] as f32 / 255.0) * shadow_scale;
                    target_buf[off] = quantize_u8(r);
                    target_buf[off + 1] = quantize_u8(g);
                    target_buf[off + 2] = quantize_u8(b);
                    counters.modifier_volumes_applied = true;
                }
            }
        }

        if !oit_buckets.is_empty() {
            for (&pidx, frags) in oit_buckets.iter_mut() {
                // Sort ascending by (z_norm, submit_order): smaller z_norm = farther
                // (blended first); equal-depth ties preserve original painter's order.
                frags.sort_by(|a, b| {
                    a.z_norm
                        .total_cmp(&b.z_norm)
                        .then_with(|| a.submit_order.cmp(&b.submit_order))
                });
                let mask = mv_mask[pidx];
                let in_shadow = modvol_on && (mask & 3) != 0 && (mask & 4) == 0;
                let off = pidx * 4;
                let mut dst = [
                    target_buf[off] as f32 / 255.0,
                    target_buf[off + 1] as f32 / 255.0,
                    target_buf[off + 2] as f32 / 255.0,
                    target_buf[off + 3] as f32 / 255.0,
                ];
                for f in frags.iter() {
                    let mut src = [f.r, f.g, f.b, f.a];
                    if in_shadow && f.shadow_affected {
                        src[0] *= shadow_scale;
                        src[1] *= shadow_scale;
                        src[2] *= shadow_scale;
                        counters.modifier_volumes_applied = true;
                    }
                    let sf = dc_eval_blend_factor(f.src_mode, true, src, dst);
                    let df = dc_eval_blend_factor(f.dst_mode, false, src, dst);
                    for ch in 0..4 {
                        dst[ch] = (src[ch] * sf[ch] + dst[ch] * df[ch]).clamp(0.0, 1.0);
                    }
                }
                target_buf[off] = quantize_u8(dst[0]);
                target_buf[off + 1] = quantize_u8(dst[1]);
                target_buf[off + 2] = quantize_u8(dst[2]);
                target_buf[off + 3] = quantize_u8(dst[3]);
            }
            counters.oit_resolved = true;
        }

        oit_buckets.clear();
        mv_mask.fill(0);
        *oit_accumulated = false;
        *modvol_drawn = false;
    };

    #[derive(Copy, Clone)]
    struct SwVert {
        sx: f32,
        sy: f32,
        z_norm: f32,
        persp_inv_w: f32,
        base: [f32; 4],
        offset: [f32; 4],
        u: f32,
        v: f32,
        tex_env: f32,
        pt_ref: f32,
    }

    let read_vert = |verts: &[u8], stride: usize, idx: i32, vp: [f32; 4]| -> Option<SwVert> {
        if idx < 0 || stride < DC_PVR2_VERTEX_STRIDE as usize {
            return None;
        }
        let base_off = (idx as usize).checked_mul(stride)?;
        if base_off + (DC_PVR2_VERTEX_STRIDE as usize) > verts.len() {
            return None;
        }
        let rf = |o: usize| read_f32_le(verts, base_off + o);
        let ndc_x = rf(0);
        let ndc_y = rf(4);
        let z_norm = rf(8).clamp(0.0, 1.0);
        let persp_inv_w = rf(12).max(1e-6);
        Some(SwVert {
            sx: vp[0] + (ndc_x * 0.5 + 0.5) * vp[2],
            sy: vp[1] + (0.5 - ndc_y * 0.5) * vp[3],
            z_norm,
            persp_inv_w,
            base: [rf(16), rf(20), rf(24), rf(28)],
            offset: [rf(32), rf(36), rf(40), rf(44)],
            u: rf(48),
            v: rf(52),
            tex_env: rf(56),
            pt_ref: rf(60),
        })
    };

    #[allow(clippy::too_many_arguments)]
    let rasterize_tri = |v0: SwVert,
                         v1: SwVert,
                         v2: SwVert,
                         slot0: &SwDcSlot0,
                         fog_table: &[f32; DC_PVR2_FOG_TABLE_ENTRIES],
                         active_tex: Option<&SwTexture>,
                         scissor: [i32; 4],
                         target_buf: &mut [u8],
                         depth_buf: &mut [f32],
                         mv_mask: &mut [u8],
                         oit_buckets: &mut HashMap<usize, Vec<SwDcOitFrag>>,
                         oit_accumulated: &mut bool,
                         modvol_drawn: &mut bool| {
        let area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
        if area.abs() < 1e-5 {
            return;
        }

        let list_flags = (slot0.flags_ext[0] & 0xFFFF) as u16;
        let tex_flags = slot0.flags_ext[1] | active_tex.map(|t| t.flags as u32).unwrap_or(0);
        let display_ctrl = slot0.flags_ext[3];
        let list_type = list_flags & DC_FLAG_LIST_TYPE_MASK;
        let depth_write = (list_flags & DC_FLAG_DEPTH_WRITE) != 0;
        let depth_func = ((list_flags >> DC_FLAG_DEPTH_FUNC_SHIFT) & 7) as u8;
        let use_alpha = (list_flags & DC_FLAG_USE_ALPHA) != 0;
        let textured = (list_flags & DC_FLAG_TEXTURED) != 0;
        let offset_en = (list_flags & DC_FLAG_OFFSET_COLOR) != 0;
        let fog_mode = ((list_flags >> DC_FLAG_FOG_MODE_SHIFT) & 3) as u8;
        let oit_preferred = (list_flags & DC_FLAG_OIT_PREFERRED) != 0;
        let shadow_affected = (list_flags & DC_FLAG_SHADOW_AFFECTED) != 0;
        let cull_mode = ((list_flags >> DC_FLAG_CULL_MODE_SHIFT) & 3) as u8;

        // Screen-space Y grows downward: area > 0 is CW, area < 0 is CCW.
        if cull_mode == DC_CULL_CCW && area < 0.0 {
            return;
        }
        if cull_mode == DC_CULL_CW && area > 0.0 {
            return;
        }

        let is_modvol = list_type == DC_LIST_OPAQUE_MV || list_type == DC_LIST_TRANSLUCENT_MV;
        let is_translucent = list_type == DC_LIST_TRANSLUCENT;
        let is_punch_through = list_type == DC_LIST_PUNCH_THROUGH;
        let use_oit = is_translucent
            && oit_preferred
            && (display_ctrl & DC_DISPLAY_CTRL_OIT_ENABLED) != 0;
        let modvol_on = (display_ctrl & DC_DISPLAY_CTRL_MODVOL_ENABLED) != 0;
        if is_modvol && !modvol_on {
            return;
        }

        let inv_area = 1.0 / area;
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
                let b0 = ((v1.sx - cx) * (v2.sy - cy) - (v2.sx - cx) * (v1.sy - cy)) * inv_area;
                let b1 = ((v2.sx - cx) * (v0.sy - cy) - (v0.sx - cx) * (v2.sy - cy)) * inv_area;
                let b2 = 1.0 - b0 - b1;
                if b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4 {
                    continue;
                }

                // Perspective-correct weights for attributes; linear screen-space `1/w` for depth/fog/OIT.
                let iw = b0 * v0.persp_inv_w + b1 * v1.persp_inv_w + b2 * v2.persp_inv_w;
                let (w0, w1, w2) = if iw > 1e-7 {
                    (
                        (b0 * v0.persp_inv_w) / iw,
                        (b1 * v1.persp_inv_w) / iw,
                        (b2 * v2.persp_inv_w) / iw,
                    )
                } else {
                    (b0, b1, b2)
                };
                // Evaluate linear screen-space depth in relative form (`z0 + b1*(z1-z0) + b2*(z2-z0)`)
                // matching GPU plane-equation interpolation so constant-depth coplanar triangles have
                // zero barycentric rounding error (bit-exact `z0`).
                let frag_z_norm = (v0.z_norm
                    + b1 * (v1.z_norm - v0.z_norm)
                    + b2 * (v2.z_norm - v0.z_norm))
                    .clamp(0.0, 1.0);
                let pidx = (py as usize) * w + (px as usize);

                if !dc_depth_test_pass(depth_func, frag_z_norm, depth_buf[pidx]) {
                    continue;
                }

                if is_modvol {
                    *modvol_drawn = true;
                    let vol_bit = if list_type == DC_LIST_TRANSLUCENT_MV {
                        2u8
                    } else {
                        1u8
                    };
                    let mv_tag = w0 * v0.offset[3] + w1 * v1.offset[3] + w2 * v2.offset[3];
                    if mv_tag >= 1.5 {
                        mv_mask[pidx] |= 4;
                    } else if mv_tag >= 0.5 {
                        mv_mask[pidx] |= vol_bit;
                    } else {
                        mv_mask[pidx] ^= vol_bit;
                    }
                    continue;
                }

                let base_r = w0 * v0.base[0] + w1 * v1.base[0] + w2 * v2.base[0];
                let base_g = w0 * v0.base[1] + w1 * v1.base[1] + w2 * v2.base[1];
                let base_b = w0 * v0.base[2] + w1 * v1.base[2] + w2 * v2.base[2];
                let base_a = if use_alpha {
                    w0 * v0.base[3] + w1 * v1.base[3] + w2 * v2.base[3]
                } else {
                    1.0
                };

                let mut r = base_r;
                let mut g = base_g;
                let mut b = base_b;
                let mut a = base_a;

                if textured {
                    let u = w0 * v0.u + w1 * v1.u + w2 * v2.u;
                    let v = w0 * v0.v + w1 * v1.v + w2 * v2.v;
                    let tex = active_tex
                        .map(|t| sample_dc_texture(t, u, v, tex_flags))
                        .unwrap_or([1.0; 4]);
                    let env_mode =
                        ((w0 * v0.tex_env + w1 * v1.tex_env + w2 * v2.tex_env + 0.5)
                            .floor()
                            .max(0.0) as u32)
                            & 3;
                    match env_mode {
                        0 => {
                            // Decal
                            r = tex[0];
                            g = tex[1];
                            b = tex[2];
                            a = tex[3];
                        }
                        1 => {
                            // Modulate
                            r = tex[0] * base_r;
                            g = tex[1] * base_g;
                            b = tex[2] * base_b;
                            a = tex[3];
                        }
                        2 => {
                            // DecalAlpha
                            let ta = tex[3];
                            r = base_r * (1.0 - ta) + tex[0] * ta;
                            g = base_g * (1.0 - ta) + tex[1] * ta;
                            b = base_b * (1.0 - ta) + tex[2] * ta;
                            a = base_a;
                        }
                        _ => {
                            // ModulateAlpha
                            r = tex[0] * base_r;
                            g = tex[1] * base_g;
                            b = tex[2] * base_b;
                            a = tex[3] * base_a;
                        }
                    }
                }

                if offset_en {
                    r = (r + w0 * v0.offset[0] + w1 * v1.offset[0] + w2 * v2.offset[0])
                        .clamp(0.0, 1.0);
                    g = (g + w0 * v0.offset[1] + w1 * v1.offset[1] + w2 * v2.offset[1])
                        .clamp(0.0, 1.0);
                    b = (b + w0 * v0.offset[2] + w1 * v1.offset[2] + w2 * v2.offset[2])
                        .clamp(0.0, 1.0);
                }

                if fog_mode == DC_FOG_TABLE || fog_mode == DC_FOG_TABLE2 {
                    let fog_a = eval_dc_table_fog(
                        frag_z_norm,
                        fog_table,
                        slot0.fog_params[0],
                        slot0.fog_params[1],
                        slot0.fog_params[2],
                    );
                    r = r * (1.0 - fog_a) + slot0.fog_color[0] * fog_a;
                    g = g * (1.0 - fog_a) + slot0.fog_color[1] * fog_a;
                    b = b * (1.0 - fog_a) + slot0.fog_color[2] * fog_a;
                    if fog_mode == DC_FOG_TABLE2 {
                        a = fog_a;
                    }
                } else if fog_mode == DC_FOG_VERTEX {
                    let raw_fog = w0 * v0.offset[3] + w1 * v1.offset[3] + w2 * v2.offset[3];
                    let fog_a = raw_fog.clamp(slot0.fog_params[1], slot0.fog_params[2]);
                    r = r * (1.0 - fog_a) + slot0.fog_vertex_color[0] * fog_a;
                    g = g * (1.0 - fog_a) + slot0.fog_vertex_color[1] * fog_a;
                    b = b * (1.0 - fog_a) + slot0.fog_vertex_color[2] * fog_a;
                }

                r = r.clamp(0.0, 1.0);
                g = g.clamp(0.0, 1.0);
                b = b.clamp(0.0, 1.0);
                a = a.clamp(0.0, 1.0);

                if is_punch_through {
                    let v_pt = w0 * v0.pt_ref + w1 * v1.pt_ref + w2 * v2.pt_ref;
                    let pt_ref = if v_pt > 0.0 { v_pt } else { slot0.pvr_params[2] };
                    if a < pt_ref {
                        continue;
                    }
                }

                if use_oit {
                    *oit_accumulated = true;
                    let list = oit_buckets.entry(pidx).or_default();
                    if list.len() < DC_OIT_MAX_FRAGS_PER_PIXEL {
                        let submit_order = list.len() as u32;
                        list.push(SwDcOitFrag {
                            r: quantize_f32_rgba8(r),
                            g: quantize_f32_rgba8(g),
                            b: quantize_f32_rgba8(b),
                            a: quantize_f32_rgba8(a),
                            z_norm: frag_z_norm,
                            submit_order,
                            src_mode: (slot0.blend_modes[0] & 7) as u8,
                            dst_mode: (slot0.blend_modes[1] & 7) as u8,
                            shadow_affected,
                        });
                    }
                    continue;
                }

                let off = pidx * 4;
                if is_translucent {
                    let dst = [
                        target_buf[off] as f32 / 255.0,
                        target_buf[off + 1] as f32 / 255.0,
                        target_buf[off + 2] as f32 / 255.0,
                        target_buf[off + 3] as f32 / 255.0,
                    ];
                    let src = [r, g, b, a];
                    let sf = dc_eval_blend_factor((slot0.blend_modes[0] & 7) as u8, true, src, dst);
                    let df =
                        dc_eval_blend_factor((slot0.blend_modes[1] & 7) as u8, false, src, dst);
                    target_buf[off] = quantize_u8(src[0] * sf[0] + dst[0] * df[0]);
                    target_buf[off + 1] = quantize_u8(src[1] * sf[1] + dst[1] * df[1]);
                    target_buf[off + 2] = quantize_u8(src[2] * sf[2] + dst[2] * df[2]);
                    target_buf[off + 3] = quantize_u8(src[3] * sf[3] + dst[3] * df[3]);
                    if depth_write {
                        depth_buf[pidx] = frag_z_norm;
                    }
                } else {
                    let out_a = if list_type == DC_LIST_OPAQUE { 1.0 } else { a };
                    target_buf[off] = quantize_u8(r);
                    target_buf[off + 1] = quantize_u8(g);
                    target_buf[off + 2] = quantize_u8(b);
                    target_buf[off + 3] = quantize_u8(out_a);
                    if depth_write {
                        depth_buf[pidx] = frag_z_norm;
                    }
                    if shadow_affected {
                        mv_mask[pidx] |= 8;
                    } else {
                        mv_mask[pidx] &= !8;
                    }
                }
            }
        }
    };

    let resolve_active = |active_rt_id: u32,
                              primary_rgba: &mut [u8],
                              virtual_rtt_rgba: &mut [Vec<u8>],
                              slot0: &SwDcSlot0,
                              mv_mask: &mut [u8],
                              oit_buckets: &mut HashMap<usize, Vec<SwDcOitFrag>>,
                              oit_accumulated: &mut bool,
                              modvol_drawn: &mut bool,
                              counters: &mut SwDcPvr2Counters| {
        if !*oit_accumulated && !*modvol_drawn {
            return;
        }
        if active_rt_id >= 1 {
            let slot = resolve_cpu_slot(active_rt_id, virtual_rtt_rgba.len());
            ensure_rtt_buf(virtual_rtt_rgba, slot);
            resolve_oit_and_shadows(
                &mut virtual_rtt_rgba[slot],
                slot0,
                mv_mask,
                oit_buckets,
                oit_accumulated,
                modvol_drawn,
                counters,
            );
        } else {
            resolve_oit_and_shadows(
                primary_rgba,
                slot0,
                mv_mask,
                oit_buckets,
                oit_accumulated,
                modvol_drawn,
                counters,
            );
        }
    };

    for cmd in GpuCommandIter::new(cmd_bytes) {
        counters.command_count += 1;
        match cmd.opcode {
            GpuCommandOpcode::Nop => {}
            GpuCommandOpcode::BeginPass => {
                resolve_active(
                    active_rt_id,
                    &mut primary_rgba,
                    virtual_rtt_rgba,
                    &slot0,
                    &mut mv_mask,
                    &mut oit_buckets,
                    &mut oit_accumulated,
                    &mut modvol_drawn,
                    &mut counters,
                );
                counters.pass_count += 1;
                let (rt_id, clear_flags, clear_rgba, clear_depth) = if cmd.payload.len() >= 16 {
                    (
                        read_u32_le(cmd.payload, 0),
                        read_u32_le(cmd.payload, 4),
                        read_u32_le(cmd.payload, 8),
                        read_f32_le(cmd.payload, 12).clamp(0.0, 1.0),
                    )
                } else {
                    (0, 0, 0xFF00_0000, 0.0)
                };
                active_rt_id = rt_id;
                viewport = [0.0, 0.0, target_w as f32, target_h as f32];
                scissor = [0, 0, target_w as i32, target_h as i32];

                let target_buf: &mut [u8] = if active_rt_id >= 1 {
                    let slot = resolve_cpu_slot(active_rt_id, virtual_rtt_rgba.len());
                    ensure_rtt_buf(virtual_rtt_rgba, slot);
                    &mut virtual_rtt_rgba[slot]
                } else {
                    &mut primary_rgba
                };
                if (clear_flags & 1) != 0 {
                    let r = (clear_rgba & 0xFF) as u8;
                    let g = ((clear_rgba >> 8) & 0xFF) as u8;
                    let b = ((clear_rgba >> 16) & 0xFF) as u8;
                    let a = ((clear_rgba >> 24) & 0xFF) as u8;
                    for chunk in target_buf.chunks_exact_mut(4) {
                        chunk[0] = r;
                        chunk[1] = g;
                        chunk[2] = b;
                        chunk[3] = a;
                    }
                    mv_mask.fill(0);
                    oit_buckets.clear();
                }
                if (clear_flags & 2) != 0 {
                    depth_buf.fill(clear_depth);
                }
            }
            GpuCommandOpcode::EndPass => {
                resolve_active(
                    active_rt_id,
                    &mut primary_rgba,
                    virtual_rtt_rgba,
                    &slot0,
                    &mut mv_mask,
                    &mut oit_buckets,
                    &mut oit_accumulated,
                    &mut modvol_drawn,
                    &mut counters,
                );
            }
            GpuCommandOpcode::BindPipeline => {
                let flags = if cmd.flags != 0 {
                    cmd.flags
                } else if cmd.payload.len() >= 4 {
                    u16::from_le_bytes([cmd.payload[2], cmd.payload[3]])
                } else {
                    0
                };
                active_pipeline_flags = flags;
                slot0.flags_ext[0] = flags as u32;
                slot0.fog_params[3] = scale as f32;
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
                if slot == 0 && data.len() >= DC_PVR2_UNIFORM_SLOT0_BYTES {
                    slot0 = SwDcSlot0::from_bytes(data);
                    slot0.fog_params[3] = scale as f32;
                    let u0_flags = (slot0.flags_ext[0] & 0xFFFF) as u16;
                    if u0_flags == 0 && active_pipeline_flags != 0 {
                        slot0.flags_ext[0] = active_pipeline_flags as u32;
                    } else {
                        active_pipeline_flags = u0_flags;
                    }
                    counters.last_pipeline_flags = active_pipeline_flags;
                } else if slot == 1 && data.len() >= DC_PVR2_UNIFORM_SLOT1_BYTES {
                    for (i, entry) in fog_table.iter_mut().enumerate() {
                        *entry = read_f32_le(data, i * 4);
                    }
                }
            }
            GpuCommandOpcode::UploadVertices if cmd.payload.len() >= 8 => {
                let stride = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]) as usize;
                cur_stride = stride.max(DC_PVR2_VERTEX_STRIDE as usize);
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
                resolve_active(
                    active_rt_id,
                    &mut primary_rgba,
                    virtual_rtt_rgba,
                    &slot0,
                    &mut mv_mask,
                    &mut oit_buckets,
                    &mut oit_accumulated,
                    &mut modvol_drawn,
                    &mut counters,
                );
                let dst_slot = resolve_cpu_slot(read_u32_le(cmd.payload, 0), virtual_rtt_rgba.len());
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
                if vertex_count >= 3 {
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
                    let active_tex: Option<&SwTexture> = if rtt_snapshot.is_some() {
                        rtt_snapshot.as_ref()
                    } else {
                        bound_tex_hash.and_then(|h| tex_cache.get(&h))
                    };
                    let target_buf: &mut [u8] = if active_rt_id >= 1 {
                        let slot = resolve_cpu_slot(active_rt_id, virtual_rtt_rgba.len());
                        ensure_rtt_buf(virtual_rtt_rgba, slot);
                        &mut virtual_rtt_rgba[slot]
                    } else {
                        &mut primary_rgba
                    };
                    if topology == 4 {
                        // TriangleStrip
                        for i in 0..vertex_count.saturating_sub(2) {
                            let (i0, i1, i2) = if (i & 1) == 0 {
                                (first_vertex + i, first_vertex + i + 1, first_vertex + i + 2)
                            } else {
                                (first_vertex + i + 1, first_vertex + i, first_vertex + i + 2)
                            };
                            if let (Some(v0), Some(v1), Some(v2)) = (
                                read_vert(&cur_vertices, cur_stride, i0 as i32, viewport),
                                read_vert(&cur_vertices, cur_stride, i1 as i32, viewport),
                                read_vert(&cur_vertices, cur_stride, i2 as i32, viewport),
                            ) {
                                rasterize_tri(
                                    v0,
                                    v1,
                                    v2,
                                    &slot0,
                                    &fog_table,
                                    active_tex,
                                    scissor,
                                    target_buf,
                                    &mut depth_buf,
                                    &mut mv_mask,
                                    &mut oit_buckets,
                                    &mut oit_accumulated,
                                    &mut modvol_drawn,
                                );
                            }
                        }
                    } else {
                        // TriangleList
                        let mut i = 0u32;
                        while i + 2 < vertex_count {
                            if let (Some(v0), Some(v1), Some(v2)) = (
                                read_vert(&cur_vertices, cur_stride, (first_vertex + i) as i32, viewport),
                                read_vert(&cur_vertices, cur_stride, (first_vertex + i + 1) as i32, viewport),
                                read_vert(&cur_vertices, cur_stride, (first_vertex + i + 2) as i32, viewport),
                            ) {
                                rasterize_tri(
                                    v0,
                                    v1,
                                    v2,
                                    &slot0,
                                    &fog_table,
                                    active_tex,
                                    scissor,
                                    target_buf,
                                    &mut depth_buf,
                                    &mut mv_mask,
                                    &mut oit_buckets,
                                    &mut oit_accumulated,
                                    &mut modvol_drawn,
                                );
                            }
                            i += 3;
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
                if index_count >= 3 {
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
                    let active_tex: Option<&SwTexture> = if rtt_snapshot.is_some() {
                        rtt_snapshot.as_ref()
                    } else {
                        bound_tex_hash.and_then(|h| tex_cache.get(&h))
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
                    if topology == 4 {
                        for i in 0..index_count.saturating_sub(2) {
                            let (p0, p1, p2) = if (i & 1) == 0 {
                                (first_index + i, first_index + i + 1, first_index + i + 2)
                            } else {
                                (first_index + i + 1, first_index + i, first_index + i + 2)
                            };
                            if let (Some(i0), Some(i1), Some(i2)) =
                                (read_idx(p0), read_idx(p1), read_idx(p2))
                            {
                                if let (Some(v0), Some(v1), Some(v2)) = (
                                    read_vert(&cur_vertices, cur_stride, i0, viewport),
                                    read_vert(&cur_vertices, cur_stride, i1, viewport),
                                    read_vert(&cur_vertices, cur_stride, i2, viewport),
                                ) {
                                    rasterize_tri(
                                        v0,
                                        v1,
                                        v2,
                                        &slot0,
                                        &fog_table,
                                        active_tex,
                                        scissor,
                                        target_buf,
                                        &mut depth_buf,
                                        &mut mv_mask,
                                        &mut oit_buckets,
                                        &mut oit_accumulated,
                                        &mut modvol_drawn,
                                    );
                                }
                            }
                        }
                    } else {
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
                                        v0,
                                        v1,
                                        v2,
                                        &slot0,
                                        &fog_table,
                                        active_tex,
                                        scissor,
                                        target_buf,
                                        &mut depth_buf,
                                        &mut mv_mask,
                                        &mut oit_buckets,
                                        &mut oit_accumulated,
                                        &mut modvol_drawn,
                                    );
                                }
                            }
                            i += 3;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    resolve_active(
        active_rt_id,
        &mut primary_rgba,
        virtual_rtt_rgba,
        &slot0,
        &mut mv_mask,
        &mut oit_buckets,
        &mut oit_accumulated,
        &mut modvol_drawn,
        &mut counters,
    );

    (primary_rgba, counters)
}

/// Recorded draw call within a single `SHADER_DC_PVR2` render pass.
pub(crate) struct DcRecordedDraw {
    pub pipeline_key: DcPipelineKey,
    pub slot0_offset: u32,
    pub slot1_offset: u32,
    pub sampler_key: u16,
    pub tex_hash: Option<u64>,
    pub rtt_dc_idx: Option<usize>,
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

/// Per-resolution `SHADER_DC_PVR2` render targets, OIT linked-list storage buffers,
/// 2-volume modifier shadow mask buffer, and 8 offscreen Virtual RTT textures.
pub(crate) struct DcPvr2Targets {
    pub base_w: u16,
    pub base_h: u16,
    pub scale: u8,
    pub target_w: u16,
    pub target_h: u16,
    pub opaque_color_tex: wgpu::Texture,
    pub opaque_color_view: wgpu::TextureView,
    pub color_tex: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub _depth_tex: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    pub _oit_max_nodes: u32,
    pub _oit_heads_buf: wgpu::Buffer,
    pub oit_counter_buf: wgpu::Buffer,
    pub oit_counter_reset_buf: wgpu::Buffer,
    pub _oit_nodes_buf: wgpu::Buffer,
    pub _mv_mask_buf: wgpu::Buffer,
    pub opaque_depth_buf: wgpu::Buffer,
    pub oit_bg: wgpu::BindGroup,
    pub rtt_textures: [Option<(wgpu::Texture, wgpu::TextureView)>; DC_VIRTUAL_RTT_POOL_SIZE],
}

impl DcPvr2Targets {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bgl_oit: &wgpu::BindGroupLayout,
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

        let opaque_color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wmul-dc-pvr2-opaque"),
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
        let opaque_color_view =
            opaque_color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wmul-dc-pvr2-color"),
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
            label: Some("wmul-dc-pvr2-depth"),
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

        let px_count = (target_w as usize).saturating_mul(target_h as usize).max(1);
        let oit_max_nodes = ((px_count as u64).saturating_mul(4)).clamp(1024, 2_097_152) as u32;

        let oit_heads_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-oit-heads"),
            size: (px_count * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let init_heads = vec![0xFFFF_FFFFu32; px_count];
        queue.write_buffer(&oit_heads_buf, 0, bytemuck::cast_slice(&init_heads));

        let oit_counter_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-oit-counter"),
            size: 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let counter_init = [0u32, oit_max_nodes];
        queue.write_buffer(&oit_counter_buf, 0, bytemuck::cast_slice(&counter_init));

        let oit_counter_reset_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-oit-counter-reset"),
            size: 8,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &oit_counter_reset_buf,
            0,
            bytemuck::cast_slice(&counter_init),
        );

        let oit_nodes_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-oit-nodes"),
            size: (oit_max_nodes as u64) * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let mv_mask_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-mv-mask"),
            size: (px_count * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let opaque_depth_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-opaque-depth"),
            size: (px_count * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let oit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wmul-dc-pvr2-oit-bg"),
            layout: bgl_oit,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: oit_heads_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: oit_counter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: oit_nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: mv_mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: opaque_depth_buf.as_entire_binding(),
                },
            ],
        });

        let targets = Self {
            base_w,
            base_h,
            scale,
            target_w,
            target_h,
            opaque_color_tex,
            opaque_color_view,
            color_tex,
            color_view,
            _depth_tex: depth_tex,
            depth_view,
            _oit_max_nodes: oit_max_nodes,
            _oit_heads_buf: oit_heads_buf,
            oit_counter_buf,
            oit_counter_reset_buf,
            _oit_nodes_buf: oit_nodes_buf,
            _mv_mask_buf: mv_mask_buf,
            opaque_depth_buf,
            oit_bg,
            rtt_textures: std::array::from_fn(|_| None),
        };
        targets.clear_primary(device, queue);
        targets
    }

    pub(crate) fn clear_primary(&self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wmul-dc-clear-primary"),
        });
        encoder.clear_buffer(&self.opaque_depth_buf, 0, None);
        {
            let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("wmul-dc-clear-primary-pass"),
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
                        load: wgpu::LoadOp::Clear(0.0),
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

    pub(crate) fn ensure_rtt(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dc_idx: usize,
    ) {
        if self.rtt_textures[dc_idx].is_some() {
            return;
        }
        let tex_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wmul-dc-virtual-rtt"),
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
            label: Some("wmul-dc-clear-rtt"),
        });
        {
            let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("wmul-dc-clear-rtt-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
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
        self.rtt_textures[dc_idx] = Some((tex, view));
    }
}

/// Persistent static & dynamic `wgpu` state for `SHADER_DC_PVR2` (`ShaderPipelineId::DcPvr2 = 5`).
pub(crate) struct DcPvr2GpuState {
    pub bgl_main: wgpu::BindGroupLayout,
    pub bgl_oit: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub shader_module: wgpu::ShaderModule,
    pub resolve_pipeline: wgpu::RenderPipeline,
    pub pipeline_cache: HashMap<DcPipelineKey, wgpu::RenderPipeline>,
    pub samplers: HashMap<u16, wgpu::Sampler>,
    pub slot0_stride: u32,
    pub slot0_capacity_slots: usize,
    pub slot0_buf: wgpu::Buffer,
    pub slot1_stride: u32,
    pub slot1_capacity_slots: usize,
    pub slot1_fog_buf: wgpu::Buffer,
    pub vbo_capacity: u64,
    pub vbo: wgpu::Buffer,
    pub ibo_capacity: u64,
    pub ibo: wgpu::Buffer,
    pub targets: Option<DcPvr2Targets>,
}

impl DcPvr2GpuState {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let slot0_stride = align;
        let slot1_stride = (DC_PVR2_UNIFORM_SLOT1_BYTES as u32).div_ceil(align) * align;

        let bgl_main = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wmul-dc-pvr2-bgl0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(
                            DC_PVR2_UNIFORM_SLOT0_BYTES as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(
                            DC_PVR2_UNIFORM_SLOT1_BYTES as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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

        let storage_rw = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let bgl_oit = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wmul-dc-pvr2-bgl1-oit"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: storage_rw,
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: storage_rw,
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: storage_rw,
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: storage_rw,
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: storage_rw,
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wmul-dc-pvr2-pl"),
            bind_group_layouts: &[Some(&bgl_main), Some(&bgl_oit)],
            immediate_size: 0,
        });

        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wmul-shader-dc-pvr2"),
            source: wgpu::ShaderSource::Wgsl(DC_PVR2_WGSL.into()),
        });

        let resolve_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("wmul-dc-pvr2-resolve-pl"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: Some("vs_dc_pvr2_resolve"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: Some("fs_dc_pvr2_resolve"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let slot0_capacity_slots = 64usize;
        let slot0_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-slot0-ring"),
            size: (slot0_capacity_slots as u64) * (slot0_stride as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &slot0_buf,
            0,
            &default_dc_slot0_bytes(1, DC_PVR2_BASE_WIDTH, DC_PVR2_BASE_HEIGHT),
        );

        let slot1_capacity_slots = 8usize;
        let slot1_fog_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-slot1-fog-ring"),
            size: (slot1_capacity_slots as u64) * (slot1_stride as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&slot1_fog_buf, 0, &default_dc_fog_table_bytes());

        let vbo_capacity = 128 * 1024u64;
        let vbo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-vbo"),
            size: vbo_capacity,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let ibo_capacity = 32 * 1024u64;
        let ibo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-ibo"),
            size: ibo_capacity,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            bgl_main,
            bgl_oit,
            pipeline_layout,
            shader_module,
            resolve_pipeline,
            pipeline_cache: HashMap::new(),
            samplers: HashMap::new(),
            slot0_stride,
            slot0_capacity_slots,
            slot0_buf,
            slot1_stride,
            slot1_capacity_slots,
            slot1_fog_buf,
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
            self.targets = Some(DcPvr2Targets::new(
                device,
                queue,
                &self.bgl_oit,
                base_w,
                base_h,
                scale,
            ));
        }
    }

    pub(crate) fn ensure_slot0_capacity(&mut self, device: &wgpu::Device, needed_slots: usize) {
        if needed_slots <= self.slot0_capacity_slots {
            return;
        }
        let next = needed_slots.next_power_of_two().max(64);
        self.slot0_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-slot0-ring"),
            size: (next as u64) * (self.slot0_stride as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.slot0_capacity_slots = next;
    }

    pub(crate) fn ensure_slot1_capacity(&mut self, device: &wgpu::Device, needed_slots: usize) {
        if needed_slots <= self.slot1_capacity_slots {
            return;
        }
        let next = needed_slots.next_power_of_two().max(8);
        self.slot1_fog_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-slot1-fog-ring"),
            size: (next as u64) * (self.slot1_stride as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.slot1_capacity_slots = next;
    }

    pub(crate) fn ensure_vbo_capacity(&mut self, device: &wgpu::Device, needed_bytes: u64) {
        if needed_bytes <= self.vbo_capacity {
            return;
        }
        let next = needed_bytes.next_power_of_two().max(128 * 1024);
        self.vbo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-dc-pvr2-vbo"),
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
            label: Some("wmul-dc-pvr2-ibo"),
            size: next,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.ibo_capacity = next;
    }

    pub(crate) fn ensure_sampler(&mut self, device: &wgpu::Device, tex_flags: u16) {
        let key = tex_flags & 0x1F;
        if self.samplers.contains_key(&key) {
            return;
        }
        let f = key as u32;
        let mode_u = if (f & DC_TEX_FLAG_CLAMP_U) != 0 {
            wgpu::AddressMode::ClampToEdge
        } else if (f & DC_TEX_FLAG_FLIP_U) != 0 {
            wgpu::AddressMode::MirrorRepeat
        } else {
            wgpu::AddressMode::Repeat
        };
        let mode_v = if (f & DC_TEX_FLAG_CLAMP_V) != 0 {
            wgpu::AddressMode::ClampToEdge
        } else if (f & DC_TEX_FLAG_FLIP_V) != 0 {
            wgpu::AddressMode::MirrorRepeat
        } else {
            wgpu::AddressMode::Repeat
        };
        let filter = if (f & DC_TEX_FLAG_BILINEAR) != 0 {
            wgpu::FilterMode::Linear
        } else {
            wgpu::FilterMode::Nearest
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("wmul-dc-pvr2-sampler"),
            address_mode_u: mode_u,
            address_mode_v: mode_v,
            mag_filter: filter,
            min_filter: filter,
            ..Default::default()
        });
        self.samplers.insert(key, sampler);
    }

    pub(crate) fn ensure_pipeline(&mut self, device: &wgpu::Device, key: DcPipelineKey) {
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
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 48,
                shader_location: 3,
            },
        ];
        let (entry_point, target_state) = match key.pass_kind {
            DcPassKind::Opaque => (
                "fs_dc_pvr2_opaque",
                wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                },
            ),
            DcPassKind::PunchThrough => (
                "fs_dc_pvr2_punch_through",
                wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                },
            ),
            DcPassKind::ModVol => (
                "fs_dc_pvr2_modvol",
                wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::empty(),
                },
            ),
            DcPassKind::Oit => (
                "fs_dc_pvr2_oit_accum",
                wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::empty(),
                },
            ),
            DcPassKind::Blend => {
                let sf = map_dc_blend_factor(key.src_blend, true);
                let df = map_dc_blend_factor(key.dst_blend, false);
                let comp = wgpu::BlendComponent {
                    src_factor: sf,
                    dst_factor: df,
                    operation: wgpu::BlendOperation::Add,
                };
                (
                    "fs_dc_pvr2_opaque",
                    wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState {
                            color: comp,
                            alpha: comp,
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    },
                )
            }
        };
        let cull_mode = match key.cull_mode {
            1 => Some(wgpu::Face::Front),
            2 => Some(wgpu::Face::Back),
            _ => None,
        };
        let strip_index_format = match key.strip_index_fmt {
            1 => Some(wgpu::IndexFormat::Uint16),
            2 => Some(wgpu::IndexFormat::Uint32),
            _ => None,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("wmul-dc-pvr2-pl"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.shader_module,
                entry_point: Some("vs_dc_pvr2"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: DC_PVR2_VERTEX_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attrs,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: map_dc_topology(key.topology),
                strip_index_format,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24Plus,
                depth_write_enabled: Some(key.depth_write),
                depth_compare: Some(map_dc_depth_compare(key.depth_func)),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.shader_module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(target_state)],
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipeline_cache.insert(key, pipeline);
    }

    pub(crate) fn create_main_bind_group(
        &self,
        device: &wgpu::Device,
        sampler: &wgpu::Sampler,
        tex_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wmul-dc-pvr2-bg0"),
            layout: &self.bgl_main,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.slot0_buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(DC_PVR2_UNIFORM_SLOT0_BYTES as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.slot1_fog_buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(DC_PVR2_UNIFORM_SLOT1_BYTES as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(tex_view),
                },
            ],
        })
    }
}

/// Writes bytes into a `wgpu::Buffer` at `offset`, zero-padding trailing bytes to 4-byte alignment.
pub(crate) fn write_buffer_aligned4(
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    offset: u64,
    data: &[u8],
) {
    if data.is_empty() {
        return;
    }
    if data.len().is_multiple_of(4) {
        queue.write_buffer(buf, offset, data);
    } else {
        let aligned = (data.len() + 3) & !3;
        let mut padded = vec![0u8; aligned];
        padded[..data.len()].copy_from_slice(data);
        queue.write_buffer(buf, offset, &padded);
    }
}

#[cfg(test)]
mod tests {
    use wasmulator_core_api::{GpuCommandBuffer, ShaderPipelineId};

    use super::*;
    use crate::HostWgpuRenderer;

    #[allow(clippy::too_many_arguments)]
    fn pack_dc_flags(
        list_type: u16,
        depth_write: bool,
        depth_func: u8,
        use_alpha: bool,
        textured: bool,
        offset_color: bool,
        fog_mode: u8,
        oit_preferred: bool,
        shadow_affected: bool,
        cull_mode: u8,
    ) -> u16 {
        (list_type & 7)
            | if depth_write { DC_FLAG_DEPTH_WRITE } else { 0 }
            | (((depth_func as u16) & 7) << DC_FLAG_DEPTH_FUNC_SHIFT)
            | if use_alpha { DC_FLAG_USE_ALPHA } else { 0 }
            | if textured { DC_FLAG_TEXTURED } else { 0 }
            | if offset_color { DC_FLAG_OFFSET_COLOR } else { 0 }
            | (((fog_mode as u16) & 3) << DC_FLAG_FOG_MODE_SHIFT)
            | if oit_preferred { DC_FLAG_OIT_PREFERRED } else { 0 }
            | if shadow_affected { DC_FLAG_SHADOW_AFFECTED } else { 0 }
            | (((cull_mode as u16) & 3) << DC_FLAG_CULL_MODE_SHIFT)
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_dc_slot0(
        fog_color: [f32; 4],
        fog_vertex_color: [f32; 4],
        blend_modes: [u32; 4],
        pvr_params: [f32; 4],
        fog_params: [f32; 4],
        flags_ext: [u32; 4],
    ) -> [u8; DC_PVR2_UNIFORM_SLOT0_BYTES] {
        let mut out = [0u8; DC_PVR2_UNIFORM_SLOT0_BYTES];
        for i in 0..4 {
            write_f32_le(&mut out, i * 4, fog_color[i]);
            write_f32_le(&mut out, 16 + i * 4, fog_vertex_color[i]);
            write_u32_le(&mut out, 32 + i * 4, blend_modes[i]);
            write_f32_le(&mut out, 48 + i * 4, pvr_params[i]);
            write_f32_le(&mut out, 64 + i * 4, fog_params[i]);
            write_u32_le(&mut out, 80 + i * 4, flags_ext[i]);
        }
        out
    }

    fn push_dc_vtx(
        out: &mut Vec<u8>,
        pos: [f32; 4],
        base: [f32; 4],
        offset: [f32; 4],
        uv_flags: [f32; 4],
    ) {
        for v in pos
            .into_iter()
            .chain(base)
            .chain(offset)
            .chain(uv_flags)
        {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_dc_quad(
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        inv_w: f32,
        base: [f32; 4],
        offset: [f32; 4],
        uv: [f32; 4],
        tex_env: u8,
        pt_ref: f32,
    ) -> Vec<u8> {
        let pts = [
            (x0, y1, uv[0], uv[1]),
            (x0, y0, uv[0], uv[3]),
            (x1, y0, uv[2], uv[3]),
            (x0, y1, uv[0], uv[1]),
            (x1, y0, uv[2], uv[3]),
            (x1, y1, uv[2], uv[1]),
        ];
        let z_norm = encode_dc_z_norm(inv_w);
        let mut out = Vec::with_capacity(6 * DC_PVR2_VERTEX_STRIDE as usize);
        for (x, y, u, v) in pts {
            push_dc_vtx(
                &mut out,
                [x, y, z_norm, inv_w],
                base,
                offset,
                [u, v, tex_env as f32, pt_ref],
            );
        }
        out
    }

    fn make_dc_tri(
        pts: [(f32, f32); 3],
        inv_w: f32,
        base: [f32; 4],
        offset: [f32; 4],
    ) -> Vec<u8> {
        let z_norm = encode_dc_z_norm(inv_w);
        let mut out = Vec::with_capacity(3 * DC_PVR2_VERTEX_STRIDE as usize);
        for (x, y) in pts {
            push_dc_vtx(&mut out, [x, y, z_norm, inv_w], base, offset, [0.0; 4]);
        }
        out
    }

    fn compute_psnr_db(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return f64::INFINITY;
        }
        let mut sq_err = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = x as f64 - y as f64;
            sq_err += d * d;
        }
        let mse = sq_err / (a.len() as f64);
        if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * ((255.0 * 255.0) / mse).log10()
        }
    }

    fn pack_fog_table(entries: &[f32; DC_PVR2_FOG_TABLE_ENTRIES]) -> [u8; DC_PVR2_UNIFORM_SLOT1_BYTES] {
        let mut out = [0u8; DC_PVR2_UNIFORM_SLOT1_BYTES];
        for (i, &val) in entries.iter().enumerate() {
            write_f32_le(&mut out, i * 4, val);
        }
        out
    }

    fn px_at(rgba: &[u8], w: u16, x: u16, y: u16) -> [u8; 4] {
        let off = (y as usize * w as usize + x as usize) * 4;
        [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]]
    }

    fn assert_dc_rgba_parity(host_rgba: &[u8], sw_rgba: &[u8], tol: u8, label: &str) {
        assert_eq!(host_rgba.len(), sw_rgba.len(), "{label}: RGBA length mismatch");
        let mut max_diff = 0u8;
        let mut mismatch_px = 0usize;
        for (a, b) in host_rgba.chunks_exact(4).zip(sw_rgba.chunks_exact(4)) {
            let d = a[0]
                .abs_diff(b[0])
                .max(a[1].abs_diff(b[1]))
                .max(a[2].abs_diff(b[2]))
                .max(a[3].abs_diff(b[3]));
            if d > max_diff {
                max_diff = d;
            }
            if d > tol {
                mismatch_px += 1;
            }
        }
        assert!(
            mismatch_px == 0,
            "{label}: {mismatch_px} pixel(s) exceeded tolerance {tol} (max_diff={max_diff})"
        );
    }

    fn assert_dc_interior_parity(
        host_rgba: &[u8],
        sw_rgba: &[u8],
        w: u16,
        h: u16,
        tol: u8,
        max_edge_px: usize,
        label: &str,
    ) {
        assert_eq!(host_rgba.len(), sw_rgba.len(), "{label}: RGBA length mismatch");
        let mut mismatch_px = 0usize;
        let mut worst = (0u16, 0u16, [0u8; 4], [0u8; 4]);
        let mut max_diff = 0u8;
        for y in 0..h {
            for x in 0..w {
                let a = px_at(host_rgba, w, x, y);
                let b = px_at(sw_rgba, w, x, y);
                let d = a[0]
                    .abs_diff(b[0])
                    .max(a[1].abs_diff(b[1]))
                    .max(a[2].abs_diff(b[2]))
                    .max(a[3].abs_diff(b[3]));
                if d > tol {
                    mismatch_px += 1;
                    if d > max_diff {
                        max_diff = d;
                        worst = (x, y, a, b);
                    }
                }
            }
        }
        assert!(
            mismatch_px <= max_edge_px,
            "{label}: {mismatch_px} pixel(s) exceeded tolerance {tol} (limit={max_edge_px}, max_diff={max_diff}, worst=({},{}): host={:?} sw={:?})",
            worst.0,
            worst.1,
            worst.2,
            worst.3
        );
    }

    #[test]
    fn dc_pvr2_wire_constants_default_640x480_and_wgsl_structure() {
        assert_eq!(ShaderPipelineId::DcPvr2 as u16, 5);
        assert_eq!(DC_PVR2_BASE_WIDTH, 640);
        assert_eq!(DC_PVR2_BASE_HEIGHT, 480);
        assert_eq!(DC_PVR2_VERTEX_STRIDE, 64);
        assert_eq!(DC_PVR2_UNIFORM_SLOT0_BYTES, 96);
        assert_eq!(DC_PVR2_UNIFORM_SLOT1_BYTES, 512);
        assert_eq!(DC_VIRTUAL_RTT_POOL_SIZE, 8);

        assert!(DC_PVR2_WGSL.contains("fn vs_dc_pvr2("));
        assert!(DC_PVR2_WGSL.contains("fn fs_dc_pvr2_opaque("));
        assert!(DC_PVR2_WGSL.contains("fn fs_dc_pvr2_punch_through("));
        assert!(DC_PVR2_WGSL.contains("fn fs_dc_pvr2_modvol("));
        assert!(DC_PVR2_WGSL.contains("fn fs_dc_pvr2_oit_accum("));
        assert!(DC_PVR2_WGSL.contains("fn vs_dc_pvr2_resolve("));
        assert!(DC_PVR2_WGSL.contains("fn fs_dc_pvr2_resolve("));
        assert!(DC_PVR2_WGSL.contains("dc_eval_table_fog(in.pos.z)"));
        assert!(DC_PVR2_WGSL.contains("let inv_w = z_c / max(1.0 - z_c, 0.000001);"));
        assert!(DC_PVR2_WGSL.contains("bitcast<u32>(in.pos.z)"));
        assert!(DC_PVR2_WGSL.contains("select(col.a, fog_a, fog_mode == 3u)"));
        assert!(DC_PVR2_WGSL.contains("select(shaded.a, 1.0, list_type == 0u)"));
        assert!(DC_PVR2_WGSL.contains("prev_z == key_z && frag_ids[j - 1u] > key_id"));

        // Default resolution (no Slot 0) must be (640, 480) at 1x and (1280, 960) at 2x.
        let mut cmd = GpuCommandBuffer::with_capacity(256);
        cmd.push_begin_pass(0, 3, 0xFF30_2010, 0.0);
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, DC_FLAG_DEPTH_WRITE | ((DC_DEPTH_GEQUAL as u16) << DC_FLAG_DEPTH_FUNC_SHIFT));
        cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();
        let r1_host = host.execute_wgp1(cmd.as_bytes(), 1).unwrap();
        let r1_sw = sw.execute_wgp1(cmd.as_bytes(), 1).unwrap();
        assert_eq!((r1_host.width, r1_host.height), (640, 480));
        assert_eq!((r1_sw.width, r1_sw.height), (640, 480));
        assert_eq!(px_at(&r1_host.rgba, 640, 320, 240), [0x10, 0x20, 0x30, 0xFF]);
        assert_dc_rgba_parity(&r1_host.rgba, &r1_sw.rgba, 0, "default 640x480 clear");

        let r2_host = host.execute_wgp1(cmd.as_bytes(), 2).unwrap();
        let r2_sw = sw.execute_wgp1(cmd.as_bytes(), 2).unwrap();
        assert_eq!((r2_host.width, r2_host.height), (1280, 960));
        assert_eq!((r2_sw.width, r2_sw.height), (1280, 960));
        assert_dc_rgba_parity(&r2_host.rgba, &r2_sw.rgba, 0, "default 640x480 @ 2x");
    }

    #[test]
    fn dc_pvr2_opaque_reverse_z_textures_offset_punch_through_and_scaling() {
        let fb_w = 320u16;
        let fb_h = 240u16;
        let display_ctrl =
            DC_DISPLAY_CTRL_VGA | DC_DISPLAY_CTRL_OIT_ENABLED | DC_DISPLAY_CTRL_MODVOL_ENABLED;

        // 2x2 RGBA texture: left column alpha=25 (fails PT ref 0.5), right column alpha=230 (passes PT).
        let tex_hash = 0x4443_5056_5232_0001u64;
        let tex_rgba: [u8; 16] = [
            255, 0, 0, 25, 0, 255, 0, 230,
            255, 0, 0, 25, 0, 255, 0, 230,
        ];
        let tex_flags = (DC_TEX_FLAG_CLAMP_U | DC_TEX_FLAG_CLAMP_V) as u16;

        let mut cmd = GpuCommandBuffer::with_capacity(4096);
        cmd.push_upload_texture(tex_hash, 2, 2, 0, tex_flags, &tex_rgba);
        cmd.push_begin_pass(0, 3, 0xFF10_1010, 0.0);
        cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
        cmd.push_set_scissor(0, 0, fb_w, fb_h);

        // 1. Opaque near quad (inv_w=0.8) on left half with offset_color (+0.5 green)
        let opq_flags = pack_dc_flags(
            DC_LIST_OPAQUE,
            true,
            DC_DEPTH_GEQUAL,
            false,
            false,
            true,
            DC_FOG_OFF,
            false,
            false,
            DC_CULL_NONE,
        );
        let slot0_opq = pack_dc_slot0(
            [0.0; 4],
            [0.0; 4],
            [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0],
            [fb_w as f32, fb_h as f32, 0.5, 0.5],
            [128.0, 0.0, 1.0, 1.0],
            [opq_flags as u32, 0, 0, display_ctrl],
        );
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, opq_flags);
        cmd.push_set_uniforms(0, &slot0_opq);
        let near_quad = make_dc_quad(
            -0.9,
            -0.5,
            -0.1,
            0.5,
            0.8,
            [0.5, 0.0, 0.0, 1.0],
            [0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            0,
            0.0,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &near_quad);
        cmd.push_draw_arrays(3, 0, 6);

        // 2. Opaque FAR quad (inv_w=0.3 < 0.8) covering same left half -> MUST be rejected by reverse-Z GEqual!
        let far_quad = make_dc_quad(
            -0.9,
            -0.5,
            -0.1,
            0.5,
            0.3,
            [0.0, 0.0, 1.0, 1.0],
            [0.0; 4],
            [0.0, 0.0, 1.0, 1.0],
            0,
            0.0,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &far_quad);
        cmd.push_draw_arrays(3, 0, 6);

        // 3. Punch-Through textured quad (DECAL, pt_alpha_ref=0.5) on right half
        let pt_flags = pack_dc_flags(
            DC_LIST_PUNCH_THROUGH,
            true,
            DC_DEPTH_GEQUAL,
            false,
            true,
            false,
            DC_FOG_OFF,
            false,
            false,
            DC_CULL_NONE,
        );
        let slot0_pt = pack_dc_slot0(
            [0.0; 4],
            [0.0; 4],
            [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0],
            [fb_w as f32, fb_h as f32, 0.5, 0.5],
            [128.0, 0.0, 1.0, 1.0],
            [pt_flags as u32, tex_flags as u32, 0, display_ctrl],
        );
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, pt_flags);
        cmd.push_set_uniforms(0, &slot0_pt);
        cmd.push_bind_texture(0, tex_hash);
        let pt_quad = make_dc_quad(
            0.1,
            -0.5,
            0.9,
            0.5,
            0.6,
            [1.0; 4],
            [0.0; 4],
            [0.0, 0.0, 1.0, 1.0],
            0, // Decal
            0.5,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &pt_quad);
        cmd.push_draw_arrays(3, 0, 6);
        cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        for scale in [1u8, 2u8] {
            let rh = host.execute_wgp1(cmd.as_bytes(), scale).unwrap();
            let rs = sw.execute_wgp1(cmd.as_bytes(), scale).unwrap();
            let tw = fb_w * scale as u16;
            let th = fb_h * scale as u16;
            assert_eq!((rh.width, rh.height), (tw, th));
            assert_eq!((rs.width, rs.height), (tw, th));

            // Left quad center (NDC -0.5, 0.0): near quad (0.5, 0.5, 0.0) won over far blue quad!
            for (tag, res) in [("wgpu", &rh), ("sw", &rs)] {
                let left = px_at(&res.rgba, tw, tw / 4, th / 2);
                assert!(
                    left[0].abs_diff(128) <= 2 && left[1].abs_diff(128) <= 2 && left[2] <= 2,
                    "{tag} @{scale}x left opaque+offset expected ~(128,128,0), got {left:?}"
                );
                // Punch-through left half (NDC +0.3 -> u=0.25 -> alpha=25 < 128) discarded -> clear (16,16,16)
                let pt_disc = px_at(&res.rgba, tw, (tw * 65) / 100, th / 2);
                assert_eq!(
                    pt_disc,
                    [16, 16, 16, 255],
                    "{tag} @{scale}x PT discard pixel must remain clear color"
                );
                // Punch-through right half (NDC +0.7 -> u=0.75 -> alpha=230 >= 128) kept -> green (0,255,0,230)
                let pt_keep = px_at(&res.rgba, tw, (tw * 85) / 100, th / 2);
                assert_eq!(
                    pt_keep,
                    [0, 255, 0, 230],
                    "{tag} @{scale}x PT kept pixel expected green texel"
                );
            }
            assert_dc_rgba_parity(
                &rh.rgba,
                &rs.rgba,
                2,
                &format!("opaque+reverseZ+PT @{scale}x"),
            );
        }
    }

    #[test]
    fn dc_pvr2_oit_back_to_front_depth_sort_independent_of_submission_order() {
        let fb_w = 320u16;
        let fb_h = 240u16;
        let display_ctrl =
            DC_DISPLAY_CTRL_VGA | DC_DISPLAY_CTRL_OIT_ENABLED | DC_DISPLAY_CTRL_MODVOL_ENABLED;

        let build_oit_stream = |near_first: bool, oit_enabled: bool| -> Vec<u8> {
            let mut cmd = GpuCommandBuffer::with_capacity(4096);
            cmd.push_begin_pass(0, 3, 0xFF20_2020, 0.0);
            cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
            cmd.push_set_scissor(0, 0, fb_w, fb_h);

            // Opaque backdrop (0, 0, 0.8) at inv_w = 0.2
            let opq_flags = pack_dc_flags(
                DC_LIST_OPAQUE,
                true,
                DC_DEPTH_GEQUAL,
                false,
                false,
                false,
                DC_FOG_OFF,
                false,
                false,
                DC_CULL_NONE,
            );
            let s0_opq = pack_dc_slot0(
                [0.0; 4],
                [0.0; 4],
                [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0],
                [fb_w as f32, fb_h as f32, 0.5, 0.5],
                [128.0, 0.0, 1.0, 1.0],
                [opq_flags as u32, 0, 0, display_ctrl],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, opq_flags);
            cmd.push_set_uniforms(0, &s0_opq);
            let bg_quad = make_dc_quad(
                -0.9,
                -0.9,
                0.9,
                0.9,
                0.2,
                [0.0, 0.0, 0.8, 1.0],
                [0.0; 4],
                [0.0, 0.0, 1.0, 1.0],
                0,
                0.0,
            );
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &bg_quad);
            cmd.push_draw_arrays(3, 0, 6);

            // Two overlapping translucent quads: Near Red (inv_w=0.85, a=0.5) & Far Green (inv_w=0.50, a=0.5)
            // plus an OCCLUDED translucent White quad BEHIND the opaque backdrop (inv_w=0.10 < 0.20)!
            let ctrl = if oit_enabled {
                display_ctrl
            } else {
                display_ctrl & !DC_DISPLAY_CTRL_OIT_ENABLED
            };
            let tr_flags = pack_dc_flags(
                DC_LIST_TRANSLUCENT,
                false,
                DC_DEPTH_GEQUAL,
                true,
                false,
                false,
                DC_FOG_OFF,
                oit_enabled,
                false,
                DC_CULL_NONE,
            );
            let s0_tr = pack_dc_slot0(
                [0.0; 4],
                [0.0; 4],
                [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0],
                [fb_w as f32, fb_h as f32, 0.5, 0.5],
                [128.0, 0.0, 1.0, 1.0],
                [tr_flags as u32, 0, 0, ctrl],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, tr_flags);
            cmd.push_set_uniforms(0, &s0_tr);

            let near_red = make_dc_quad(
                -0.5,
                -0.5,
                0.5,
                0.5,
                0.85,
                [1.0, 0.0, 0.0, 0.5],
                [0.0; 4],
                [0.0, 0.0, 1.0, 1.0],
                0,
                0.0,
            );
            let far_green = make_dc_quad(
                -0.5,
                -0.5,
                0.5,
                0.5,
                0.50,
                [0.0, 1.0, 0.0, 0.5],
                [0.0; 4],
                [0.0, 0.0, 1.0, 1.0],
                0,
                0.0,
            );
            if near_first {
                cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &near_red);
                cmd.push_draw_arrays(3, 0, 6);
                cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &far_green);
                cmd.push_draw_arrays(3, 0, 6);
            } else {
                cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &far_green);
                cmd.push_draw_arrays(3, 0, 6);
                cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &near_red);
                cmd.push_draw_arrays(3, 0, 6);
            }

            // Occluded translucent quad behind opaque backdrop (inv_w=0.10 < 0.20)
            let occluded = make_dc_quad(
                -0.8,
                -0.8,
                -0.6,
                0.8,
                0.10,
                [1.0, 1.0, 1.0, 0.9],
                [0.0; 4],
                [0.0, 0.0, 1.0, 1.0],
                0,
                0.0,
            );
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &occluded);
            cmd.push_draw_arrays(3, 0, 6);

            cmd.push_end_pass();
            cmd.as_bytes().to_vec()
        };

        let s_near_first = build_oit_stream(true, true);
        let s_far_first = build_oit_stream(false, true);

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        let h_nf = host.execute_wgp1(&s_near_first, 1).unwrap();
        assert!(host.last_dc_oit_resolved());
        let h_ff = host.execute_wgp1(&s_far_first, 1).unwrap();
        assert!(host.last_dc_oit_resolved());

        let sw_nf = sw.execute_wgp1(&s_near_first, 1).unwrap();
        assert!(sw.last_dc_oit_resolved());
        let sw_ff = sw.execute_wgp1(&s_far_first, 1).unwrap();
        assert!(sw.last_dc_oit_resolved());

        // Submission order MUST produce bit-identical RGBA on BOTH wgpu AND SoftwareFallback!
        assert_eq!(h_nf.rgba, h_ff.rgba, "wgpu OIT must be bit-identical regardless of order");
        assert_eq!(sw_nf.rgba, sw_ff.rgba, "SoftwareFallback OIT must be bit-identical regardless of order");

        // Analytic check at center (160, 120):
        // Opaque (0, 0, 0.8) -> Far Green 0.5 -> (0, 0.5, 0.4) -> Near Red 0.5 -> (0.5, 0.25, 0.2) ~= (128, 64, 51)
        for (tag, res) in [("wgpu", &h_nf), ("sw", &sw_nf)] {
            let c = px_at(&res.rgba, fb_w, 160, 120);
            assert!(
                c[0].abs_diff(128) <= 2 && c[1].abs_diff(64) <= 2 && c[2].abs_diff(51) <= 2,
                "{tag}: OIT center expected ~(128, 64, 51), got {c:?}"
            );
            // Occluded region (-0.7, 0) -> x=48, y=120 must stay pure Opaque Blue (0, 0, 204), NOT white!
            let occ = px_at(&res.rgba, fb_w, 48, 120);
            assert!(
                occ[0] <= 2 && occ[1] <= 2 && occ[2].abs_diff(204) <= 2,
                "{tag}: occluded OIT fragment must be rejected by opaque depth, got {occ:?}"
            );
        }
        assert_dc_rgba_parity(&h_nf.rgba, &sw_nf.rgba, 2, "OIT near-first parity");
        assert_dc_rgba_parity(&h_ff.rgba, &sw_ff.rgba, 2, "OIT far-first parity");

        // Non-OIT blend fallback (`oit_enabled = false`) matches submission order on BOTH wgpu & sw!
        let s_no_oit_nf = build_oit_stream(true, false);
        let h_no_oit = host.execute_wgp1(&s_no_oit_nf, 1).unwrap();
        let sw_no_oit = sw.execute_wgp1(&s_no_oit_nf, 1).unwrap();
        assert!(!host.last_dc_oit_resolved());
        assert!(!sw.last_dc_oit_resolved());
        let c_no = px_at(&h_no_oit.rgba, fb_w, 160, 120);
        assert!(c_no[1] > c_no[0], "Non-OIT near-first leaves far green on top: {c_no:?}");
        assert_dc_rgba_parity(&h_no_oit.rgba, &sw_no_oit.rgba, 2, "non-OIT blend parity");
    }

    #[test]
    fn dc_pvr2_two_volume_modifier_shadows_and_toggle() {
        let fb_w = 320u16;
        let fb_h = 240u16;

        let build_mv_stream = |modvol_enabled: bool| -> Vec<u8> {
            let display_ctrl = DC_DISPLAY_CTRL_VGA
                | DC_DISPLAY_CTRL_OIT_ENABLED
                | if modvol_enabled {
                    DC_DISPLAY_CTRL_MODVOL_ENABLED
                } else {
                    0
                };
            let mut cmd = GpuCommandBuffer::with_capacity(4096);
            cmd.push_begin_pass(0, 3, 0xFF10_1010, 0.0);
            cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
            cmd.push_set_scissor(0, 0, fb_w, fb_h);

            // 1a. Top half: shadow_affected = true Opaque Blue (0, 0, 0.8 -> 204)
            let opq_shadow_flags = pack_dc_flags(
                DC_LIST_OPAQUE,
                true,
                DC_DEPTH_GEQUAL,
                false,
                false,
                false,
                DC_FOG_OFF,
                false,
                true,
                DC_CULL_NONE,
            );
            let s0_opq_s = pack_dc_slot0(
                [0.0; 4],
                [0.0; 4],
                [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0],
                [fb_w as f32, fb_h as f32, 0.5, 0.5], // shadow_scale = 0.5
                [128.0, 0.0, 1.0, 1.0],
                [opq_shadow_flags as u32, 0, 0, display_ctrl],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, opq_shadow_flags);
            cmd.push_set_uniforms(0, &s0_opq_s);
            let top_quad = make_dc_quad(
                -0.9,
                0.0,
                0.9,
                0.9,
                0.2,
                [0.0, 0.0, 0.8, 1.0],
                [0.0; 4],
                [0.0, 0.0, 1.0, 1.0],
                0,
                0.0,
            );
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &top_quad);
            cmd.push_draw_arrays(3, 0, 6);

            // 1b. Bottom half: shadow_affected = false Opaque Blue (must NEVER darken!)
            let opq_unshadow_flags = pack_dc_flags(
                DC_LIST_OPAQUE,
                true,
                DC_DEPTH_GEQUAL,
                false,
                false,
                false,
                DC_FOG_OFF,
                false,
                false,
                DC_CULL_NONE,
            );
            let s0_opq_u = pack_dc_slot0(
                [0.0; 4],
                [0.0; 4],
                [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0],
                [fb_w as f32, fb_h as f32, 0.5, 0.5],
                [128.0, 0.0, 1.0, 1.0],
                [opq_unshadow_flags as u32, 0, 0, display_ctrl],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, opq_unshadow_flags);
            cmd.push_set_uniforms(0, &s0_opq_u);
            let bot_quad = make_dc_quad(
                -0.9,
                -0.9,
                0.9,
                0.0,
                0.2,
                [0.0, 0.0, 0.8, 1.0],
                [0.0; 4],
                [0.0, 0.0, 1.0, 1.0],
                0,
                0.0,
            );
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &bot_quad);
            cmd.push_draw_arrays(3, 0, 6);

            // 2a. Volume 1 (OpaqueMV): FirstPolygonInclude covering [-0.6, 0.6] x [-0.6, 0.6]
            let mv1_flags = pack_dc_flags(
                DC_LIST_OPAQUE_MV,
                false,
                DC_DEPTH_GEQUAL,
                false,
                false,
                false,
                DC_FOG_OFF,
                false,
                false,
                DC_CULL_NONE,
            );
            let s0_mv1 = pack_dc_slot0(
                [0.0; 4],
                [0.0; 4],
                [1, 0, 0, 0],
                [fb_w as f32, fb_h as f32, 0.5, 0.5],
                [128.0, 0.0, 1.0, 1.0],
                [mv1_flags as u32, 0, 0, display_ctrl],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, mv1_flags);
            cmd.push_set_uniforms(0, &s0_mv1);
            let mv_inc = make_dc_quad(
                -0.6,
                -0.6,
                0.6,
                0.6,
                0.5,
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0], // FirstPolygonInclude
                [0.0; 4],
                0,
                0.0,
            );
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &mv_inc);
            cmd.push_draw_arrays(3, 0, 6);

            // 2b. LastPolygonExclude on [0.0, 0.6] x [-0.6, 0.6]
            let mv_exc = make_dc_quad(
                0.0,
                -0.6,
                0.6,
                0.6,
                0.5,
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 2.0], // LastPolygonExclude
                [0.0; 4],
                0,
                0.0,
            );
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &mv_exc);
            cmd.push_draw_arrays(3, 0, 6);

            // 2c. Volume 2 (TranslucentMV): FirstPolygonInclude covering [0.65, 0.85] x [0.1, 0.8]
            let mv2_flags = pack_dc_flags(
                DC_LIST_TRANSLUCENT_MV,
                false,
                DC_DEPTH_GEQUAL,
                false,
                false,
                false,
                DC_FOG_OFF,
                false,
                false,
                DC_CULL_NONE,
            );
            let s0_mv2 = pack_dc_slot0(
                [0.0; 4],
                [0.0; 4],
                [1, 0, 0, 0],
                [fb_w as f32, fb_h as f32, 0.5, 0.5],
                [128.0, 0.0, 1.0, 1.0],
                [mv2_flags as u32, 0, 0, display_ctrl],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, mv2_flags);
            cmd.push_set_uniforms(0, &s0_mv2);
            let mv2_inc = make_dc_quad(
                0.65,
                0.1,
                0.85,
                0.8,
                0.5,
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0; 4],
                0,
                0.0,
            );
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &mv2_inc);
            cmd.push_draw_arrays(3, 0, 6);

            // 2d. Occluded MV quad BEHIND opaque backdrop (inv_w=0.05 < 0.20) on [-0.85, -0.65] x [0.1, 0.8]:
            //     MUST NOT darken pixels!
            let mv_occ = make_dc_quad(
                -0.85,
                0.1,
                -0.65,
                0.8,
                0.05,
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0; 4],
                0,
                0.0,
            );
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &mv_occ);
            cmd.push_draw_arrays(3, 0, 6);

            // 3. Shadow-affected translucent OIT Red quad (alpha 0.5) inside Volume 1 at [-0.55, -0.15] x [0.55, 0.85]
            //    Wait: Volume 1 extends up to y = 0.6, so at y = 0.57 it IS inside Volume 1 shadow,
            //    and at y = 0.75 it is OUTSIDE Volume 1 shadow!
            let tr_s_flags = pack_dc_flags(
                DC_LIST_TRANSLUCENT,
                false,
                DC_DEPTH_GEQUAL,
                true,
                false,
                false,
                DC_FOG_OFF,
                true,
                true,
                DC_CULL_NONE,
            );
            let s0_tr_s = pack_dc_slot0(
                [0.0; 4],
                [0.0; 4],
                [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0],
                [fb_w as f32, fb_h as f32, 0.5, 0.5],
                [128.0, 0.0, 1.0, 1.0],
                [tr_s_flags as u32, 0, 0, display_ctrl],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, tr_s_flags);
            cmd.push_set_uniforms(0, &s0_tr_s);
            let tr_shadow_quad = make_dc_quad(
                -0.55,
                0.50,
                -0.15,
                0.85,
                0.7,
                [1.0, 0.0, 0.0, 0.5],
                [0.0; 4],
                [0.0; 4],
                0,
                0.0,
            );
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &tr_shadow_quad);
            cmd.push_draw_arrays(3, 0, 6);

            cmd.push_end_pass();
            cmd.as_bytes().to_vec()
        };

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        let s_on = build_mv_stream(true);
        let rh = host.execute_wgp1(&s_on, 1).unwrap();
        let rs = sw.execute_wgp1(&s_on, 1).unwrap();
        assert!(host.last_dc_modifier_volumes_applied());
        assert!(sw.last_dc_modifier_volumes_applied());

        for (tag, res) in [("wgpu", &rh), ("sw", &rs)] {
            // Top-left inside Volume 1 Include (-0.3, +0.3) -> x=112, y=84: darkened 204 -> 102!
            let p_vol1 = px_at(&res.rgba, fb_w, 112, 84);
            assert!(
                p_vol1[2].abs_diff(102) <= 2,
                "{tag}: Volume 1 shadowed pixel expected B~102, got {p_vol1:?}"
            );
            // Top-right inside Include + LastPolygonExclude (+0.3, +0.3) -> x=208, y=84: unshadowed 204!
            let p_exc = px_at(&res.rgba, fb_w, 208, 84);
            assert!(
                p_exc[2].abs_diff(204) <= 2,
                "{tag}: Excluded MV pixel expected B~204, got {p_exc:?}"
            );
            // Far top-right inside Volume 2 TranslucentMV (+0.75, +0.4) -> x=280, y=72: darkened 102!
            let p_vol2 = px_at(&res.rgba, fb_w, 280, 72);
            assert!(
                p_vol2[2].abs_diff(102) <= 2,
                "{tag}: Volume 2 (TranslucentMV) shadowed pixel expected B~102, got {p_vol2:?}"
            );
            // Bottom-left inside Include MV, but shadow_affected = false (-0.3, -0.3) -> x=112, y=156: unshadowed 204!
            let p_unaff = px_at(&res.rgba, fb_w, 112, 156);
            assert!(
                p_unaff[2].abs_diff(204) <= 2,
                "{tag}: shadow_affected=false pixel expected B~204, got {p_unaff:?}"
            );
            // Occluded MV region (-0.75, +0.4) -> x=40, y=72: MV behind opaque must NOT darken -> B~204!
            let p_occ_mv = px_at(&res.rgba, fb_w, 40, 72);
            assert!(
                p_occ_mv[2].abs_diff(204) <= 2,
                "{tag}: occluded MV behind opaque must NOT shadow, got {p_occ_mv:?}"
            );
            // Shadow-affected OIT red inside Volume 1 (-0.35, +0.55) -> x=104, y=54:
            //   shadowed opaque (0,0,0.4) + shadowed red (0.5,0,0, a=0.5) => (0.25, 0, 0.2) ~= (64, 0, 51)!
            let p_oit_sh = px_at(&res.rgba, fb_w, 104, 54);
            assert!(
                p_oit_sh[0].abs_diff(64) <= 2 && p_oit_sh[2].abs_diff(51) <= 2,
                "{tag}: shadowed OIT translucent expected ~(64, 0, 51), got {p_oit_sh:?}"
            );
            // Same OIT red OUTSIDE Volume 1 (-0.35, +0.75) -> x=104, y=30:
            //   unshadowed opaque (0,0,0.8) + unshadowed red (1.0,0,0, a=0.5) => (0.5, 0, 0.4) ~= (128, 0, 102)!
            let p_oit_lit = px_at(&res.rgba, fb_w, 104, 30);
            assert!(
                p_oit_lit[0].abs_diff(128) <= 2 && p_oit_lit[2].abs_diff(102) <= 2,
                "{tag}: unshadowed OIT translucent expected ~(128, 0, 102), got {p_oit_lit:?}"
            );
        }
        assert_dc_rgba_parity(&rh.rgba, &rs.rgba, 2, "2-volume modifier shadow parity");

        // Disabling MODVOL_ENABLED disables all shadow darkening cleanly
        let s_off = build_mv_stream(false);
        let rh_off = host.execute_wgp1(&s_off, 1).unwrap();
        let rs_off = sw.execute_wgp1(&s_off, 1).unwrap();
        assert!(!host.last_dc_modifier_volumes_applied());
        assert!(!sw.last_dc_modifier_volumes_applied());
        assert!(px_at(&rh_off.rgba, fb_w, 112, 84)[2].abs_diff(204) <= 2);
        assert!(px_at(&rs_off.rgba, fb_w, 112, 84)[2].abs_diff(204) <= 2);
        assert_dc_rgba_parity(&rh_off.rgba, &rs_off.rgba, 2, "MV disabled parity");
    }

    #[test]
    fn dc_pvr2_table_table2_and_vertex_fog_parity() {
        let fb_w = 320u16;
        let fb_h = 240u16;
        let display_ctrl = DC_DISPLAY_CTRL_VGA | DC_DISPLAY_CTRL_OIT_ENABLED;
        let fog_table = [0.25f32; DC_PVR2_FOG_TABLE_ENTRIES];
        let fog_bytes = pack_fog_table(&fog_table);

        let run_fog = |list_type: u16, fog_mode: u8| -> (Vec<u8>, Vec<u8>) {
            let mut cmd = GpuCommandBuffer::with_capacity(2048);
            cmd.push_begin_pass(0, 3, 0xFF00_0000, 0.0);
            cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
            cmd.push_set_scissor(0, 0, fb_w, fb_h);
            cmd.push_set_uniforms(1, &fog_bytes);
            let flags = pack_dc_flags(
                list_type,
                true,
                DC_DEPTH_GEQUAL,
                true,
                false,
                false,
                fog_mode,
                false,
                false,
                DC_CULL_NONE,
            );
            let blend_modes = if list_type == DC_LIST_TRANSLUCENT {
                [DC_BLEND_ONE as u32, DC_BLEND_ZERO as u32, 0, 0]
            } else {
                [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0]
            };
            let s0 = pack_dc_slot0(
                [0.2, 0.4, 0.8, 1.0], // fog_color (TABLE / TABLE2)
                [0.0, 1.0, 0.0, 1.0], // fog_vertex_color (VERTEX)
                blend_modes,
                [fb_w as f32, fb_h as f32, 0.5, 0.5],
                [128.0, 0.0, 1.0, 1.0],
                [flags as u32, 0, 0, display_ctrl],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, flags);
            cmd.push_set_uniforms(0, &s0);
            let q = make_dc_quad(
                -0.6,
                -0.6,
                0.6,
                0.6,
                0.5,
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.5], // offset.a = 0.5 for VERTEX fog
                [0.0; 4],
                0,
                0.0,
            );
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &q);
            cmd.push_draw_arrays(3, 0, 6);
            cmd.push_end_pass();

            let mut host = HostWgpuRenderer::new();
            let mut sw = HostWgpuRenderer::new_software_fallback();
            (
                host.execute_wgp1(cmd.as_bytes(), 1).unwrap().rgba,
                sw.execute_wgp1(cmd.as_bytes(), 1).unwrap().rgba,
            )
        };

        // TABLE (0) on Opaque: mix((1,0,0), (0.2,0.4,0.8), 0.25) = (0.8, 0.1, 0.2) -> ~(204, 26, 51, 255)
        let (h_t0, s_t0) = run_fog(DC_LIST_OPAQUE, DC_FOG_TABLE);
        let c_t0 = px_at(&h_t0, fb_w, 160, 120);
        assert!(c_t0[0].abs_diff(204) <= 2 && c_t0[1].abs_diff(26) <= 2 && c_t0[2].abs_diff(51) <= 2);
        assert_eq!(c_t0[3], 255, "TABLE fog on opaque must output alpha = 255");
        assert_dc_rgba_parity(&h_t0, &s_t0, 2, "TABLE fog parity");

        // TABLE2 (3) on Opaque: PVR2 opaque pass still writes alpha = 1.0 (255)!
        let (h_t2_opq, s_t2_opq) = run_fog(DC_LIST_OPAQUE, DC_FOG_TABLE2);
        let c_t2_opq = px_at(&h_t2_opq, fb_w, 160, 120);
        assert!(
            c_t2_opq[0].abs_diff(204) <= 2 && c_t2_opq[3] == 255,
            "Opaque pass with TABLE2 must still write alpha = 255, got {c_t2_opq:?}"
        );
        assert_dc_rgba_parity(&h_t2_opq, &s_t2_opq, 2, "TABLE2 opaque parity");

        // TABLE2 (3) on Translucent (ONE, ZERO): same RGB, and alpha = fog_a = 0.25 -> ~64!
        let (h_t2, s_t2) = run_fog(DC_LIST_TRANSLUCENT, DC_FOG_TABLE2);
        let c_t2 = px_at(&h_t2, fb_w, 160, 120);
        assert!(
            c_t2[0].abs_diff(204) <= 2 && c_t2[3].abs_diff(64) <= 2,
            "TABLE2 fog on translucent must set col.a = fog_a (~64), got {c_t2:?}"
        );
        assert_dc_rgba_parity(&h_t2, &s_t2, 2, "TABLE2 translucent fog parity");

        // VERTEX (1): mix((1,0,0), (0,1,0), 0.5) = (0.5, 0.5, 0.0, 1.0) -> ~(128, 128, 0, 255)
        let (h_v, s_v) = run_fog(DC_LIST_OPAQUE, DC_FOG_VERTEX);
        let c_v = px_at(&h_v, fb_w, 160, 120);
        assert!(c_v[0].abs_diff(128) <= 2 && c_v[1].abs_diff(128) <= 2 && c_v[3] == 255);
        assert_dc_rgba_parity(&h_v, &s_v, 2, "VERTEX fog parity");
    }

    #[test]
    fn dc_pvr2_cull_ccw_and_cull_cw_winding_and_multi_upload_vbo_ibo_offsets() {
        let fb_w = 320u16;
        let fb_h = 240u16;
        let display_ctrl = DC_DISPLAY_CTRL_VGA;

        // Screen-space CW triangle (top -> bottom-right -> bottom-left) vs CCW triangle
        let cw_tri = make_dc_tri(
            [(0.0, 0.6), (0.6, -0.6), (-0.6, -0.6)],
            0.6,
            [1.0, 0.0, 0.0, 1.0],
            [0.0; 4],
        );
        let ccw_tri = make_dc_tri(
            [(0.0, 0.6), (-0.6, -0.6), (0.6, -0.6)],
            0.6,
            [0.0, 1.0, 0.0, 1.0],
            [0.0; 4],
        );

        let run_cull = |cull_mode: u8, tri: &[u8]| -> (Vec<u8>, Vec<u8>) {
            let mut cmd = GpuCommandBuffer::with_capacity(2048);
            cmd.push_begin_pass(0, 3, 0xFF00_0000, 0.0);
            cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
            cmd.push_set_scissor(0, 0, fb_w, fb_h);
            let flags = pack_dc_flags(
                DC_LIST_OPAQUE,
                true,
                DC_DEPTH_GEQUAL,
                false,
                false,
                false,
                DC_FOG_OFF,
                false,
                false,
                cull_mode,
            );
            let s0 = pack_dc_slot0(
                [0.0; 4],
                [0.0; 4],
                [1, 0, 0, 0],
                [fb_w as f32, fb_h as f32, 0.5, 0.5],
                [128.0, 0.0, 1.0, 1.0],
                [flags as u32, 0, 0, display_ctrl],
            );
            cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, flags);
            cmd.push_set_uniforms(0, &s0);
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 3, tri);
            cmd.push_draw_arrays(3, 0, 3);
            cmd.push_end_pass();

            let mut host = HostWgpuRenderer::new();
            let mut sw = HostWgpuRenderer::new_software_fallback();
            (
                host.execute_wgp1(cmd.as_bytes(), 1).unwrap().rgba,
                sw.execute_wgp1(cmd.as_bytes(), 1).unwrap().rgba,
            )
        };

        // CULL_CCW (2) -> Face::Front (with FrontFace::Ccw): keeps CW, culls CCW!
        let (h_ccw_cw, s_ccw_cw) = run_cull(DC_CULL_CCW, &cw_tri);
        let (h_ccw_ccw, s_ccw_ccw) = run_cull(DC_CULL_CCW, &ccw_tri);
        assert_eq!(px_at(&h_ccw_cw, fb_w, 160, 120), [255, 0, 0, 255]);
        assert_eq!(px_at(&h_ccw_ccw, fb_w, 160, 120), [0, 0, 0, 255]);
        assert_dc_interior_parity(&h_ccw_cw, &s_ccw_cw, fb_w, fb_h, 0, 400, "CULL_CCW keeps CW");
        assert_dc_rgba_parity(&h_ccw_ccw, &s_ccw_ccw, 0, "CULL_CCW culls CCW");

        // CULL_CW (3) -> Face::Back (with FrontFace::Ccw): culls CW, keeps CCW!
        let (h_cw_cw, s_cw_cw) = run_cull(DC_CULL_CW, &cw_tri);
        let (h_cw_ccw, s_cw_ccw) = run_cull(DC_CULL_CW, &ccw_tri);
        assert_eq!(px_at(&h_cw_cw, fb_w, 160, 120), [0, 0, 0, 255]);
        assert_eq!(px_at(&h_cw_ccw, fb_w, 160, 120), [0, 255, 0, 255]);
        assert_dc_rgba_parity(&h_cw_cw, &s_cw_cw, 0, "CULL_CW culls CW");
        assert_dc_interior_parity(&h_cw_ccw, &s_cw_ccw, fb_w, fb_h, 0, 400, "CULL_CW keeps CCW");

        // Multi-upload VBO/IBO advancing offsets in a SINGLE pass: 3 distinct regions + colors!
        let mut multi = GpuCommandBuffer::with_capacity(4096);
        multi.push_begin_pass(0, 3, 0xFF00_0000, 0.0);
        multi.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
        multi.push_set_scissor(0, 0, fb_w, fb_h);
        let opq = pack_dc_flags(
            DC_LIST_OPAQUE,
            true,
            DC_DEPTH_GEQUAL,
            false,
            false,
            false,
            DC_FOG_OFF,
            false,
            false,
            DC_CULL_NONE,
        );
        let s0 = pack_dc_slot0(
            [0.0; 4],
            [0.0; 4],
            [1, 0, 0, 0],
            [fb_w as f32, fb_h as f32, 0.5, 0.5],
            [128.0, 0.0, 1.0, 1.0],
            [opq as u32, 0, 0, display_ctrl],
        );
        multi.push_bind_pipeline(ShaderPipelineId::DcPvr2, opq);
        multi.push_set_uniforms(0, &s0);

        // Upload 1 (u16 odd 6-byte IBO): Left Red quad via indexed 2 triangles (6 u16 = 12 B) + 1 tri (6 B)
        let q_left = make_dc_quad(-0.9, -0.4, -0.4, 0.4, 0.5, [1.0, 0.0, 0.0, 1.0], [0.0; 4], [0.0; 4], 0, 0.0);
        let idx1_u16: Vec<u8> = [0u16, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect(); // 6 bytes (non-4B aligned!)
        multi.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &q_left);
        multi.push_upload_indices(0, 3, &idx1_u16);
        multi.push_draw_indexed(3, 3, 0, 0);

        // Upload 2 (u32 IBO): Center Green quad
        let q_mid = make_dc_quad(-0.25, -0.4, 0.25, 0.4, 0.5, [0.0, 1.0, 0.0, 1.0], [0.0; 4], [0.0; 4], 0, 0.0);
        let idx2_u32: Vec<u8> = [0u32, 1, 2, 3, 4, 5].iter().flat_map(|v| v.to_le_bytes()).collect();
        multi.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &q_mid);
        multi.push_upload_indices(1, 6, &idx2_u32);
        multi.push_draw_indexed(3, 6, 0, 0);

        // Upload 3 (DrawArrays): Right Blue quad
        let q_right = make_dc_quad(0.4, -0.4, 0.9, 0.4, 0.5, [0.0, 0.0, 1.0, 1.0], [0.0; 4], [0.0; 4], 0, 0.0);
        multi.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &q_right);
        multi.push_draw_arrays(3, 0, 6);
        multi.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();
        let rh = host.execute_wgp1(multi.as_bytes(), 1).unwrap();
        let rs = sw.execute_wgp1(multi.as_bytes(), 1).unwrap();
        for (tag, res) in [("wgpu", &rh), ("sw", &rs)] {
            // Left lower-left triangle of q_left: (-0.8, -0.2) -> x=32, y=144 -> Red
            assert_eq!(px_at(&res.rgba, fb_w, 32, 144), [255, 0, 0, 255], "{tag} left upload 1");
            // Center -> x=160, y=120 -> Green
            assert_eq!(px_at(&res.rgba, fb_w, 160, 120), [0, 255, 0, 255], "{tag} center upload 2");
            // Right -> x=264, y=120 -> Blue
            assert_eq!(px_at(&res.rgba, fb_w, 264, 120), [0, 0, 255, 255], "{tag} right upload 3");
        }
        assert_dc_interior_parity(&rh.rgba, &rs.rgba, fb_w, fb_h, 0, 300, "multi-upload VBO/IBO offsets");
    }

    #[test]
    fn dc_pvr2_virtual_rtt_offscreen_render_capture_and_bind() {
        let fb_w = 320u16;
        let fb_h = 240u16;
        let display_ctrl = DC_DISPLAY_CTRL_VGA | DC_DISPLAY_CTRL_OIT_ENABLED;
        let rtt_id = 8u32; // Exercise upper bound of 1..=8 Virtual RTT pool!

        let opq_plain = pack_dc_flags(
            DC_LIST_OPAQUE,
            true,
            DC_DEPTH_GEQUAL,
            false,
            false,
            false,
            DC_FOG_OFF,
            false,
            false,
            DC_CULL_NONE,
        );
        let opq_tex = pack_dc_flags(
            DC_LIST_OPAQUE,
            true,
            DC_DEPTH_GEQUAL,
            false,
            true,
            false,
            DC_FOG_OFF,
            false,
            false,
            DC_CULL_NONE,
        );
        let s0_plain = pack_dc_slot0(
            [0.0; 4],
            [0.0; 4],
            [1, 0, 0, 0],
            [fb_w as f32, fb_h as f32, 0.5, 0.5],
            [128.0, 0.0, 1.0, 1.0],
            [opq_plain as u32, 0, 0, display_ctrl],
        );
        let s0_tex = pack_dc_slot0(
            [0.0; 4],
            [0.0; 4],
            [1, 0, 0, 0],
            [fb_w as f32, fb_h as f32, 0.5, 0.5],
            [128.0, 0.0, 1.0, 1.0],
            [opq_tex as u32, DC_TEX_FLAG_CLAMP_U | DC_TEX_FLAG_CLAMP_V, 0, display_ctrl],
        );

        let mut cmd = GpuCommandBuffer::with_capacity(4096);
        // Pass 1: Render Magenta quad into offscreen Virtual RTT #8
        cmd.push_begin_pass(rtt_id, 3, 0xFF00_0000, 0.0);
        cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
        cmd.push_set_scissor(0, 0, fb_w, fb_h);
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, opq_plain);
        cmd.push_set_uniforms(0, &s0_plain);
        let rtt_quad = make_dc_quad(
            -1.0,
            -1.0,
            1.0,
            1.0,
            0.5,
            [1.0, 0.0, 1.0, 1.0],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &rtt_quad);
        cmd.push_draw_arrays(3, 0, 6);
        cmd.push_end_pass();
        cmd.push_capture_virtual_rtt(rtt_id, 0, 0x0100, fb_w, fb_h);

        // Pass 2: Render primary target sampling Virtual RTT #8 onto center quad
        cmd.push_begin_pass(0, 3, 0xFF10_2030, 0.0);
        cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
        cmd.push_set_scissor(0, 0, fb_w, fb_h);
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, opq_tex);
        cmd.push_set_uniforms(0, &s0_tex);
        cmd.push_bind_virtual_rtt(0, rtt_id);
        let sample_quad = make_dc_quad(
            -0.5,
            -0.5,
            0.5,
            0.5,
            0.7,
            [1.0; 4],
            [0.0; 4],
            [0.0, 0.0, 1.0, 1.0],
            0, // Decal
            0.0,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &sample_quad);
        cmd.push_draw_arrays(3, 0, 6);
        cmd.push_end_pass();

        // Pass 3: LoadOp::Load (clear_flags = 0) preserves Pass 2 and overlays a small Cyan quad!
        cmd.push_begin_pass(0, 0, 0, 0.0);
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, opq_plain);
        cmd.push_set_uniforms(0, &s0_plain);
        let overlay = make_dc_quad(
            -0.2,
            -0.2,
            0.2,
            0.2,
            0.9,
            [0.0, 1.0, 1.0, 1.0],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &overlay);
        cmd.push_draw_arrays(3, 0, 6);
        cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();
        let rh = host.execute_wgp1(cmd.as_bytes(), 1).unwrap();
        let rs = sw.execute_wgp1(cmd.as_bytes(), 1).unwrap();

        assert_eq!(rh.metrics.rtt_captures, 1);
        assert_eq!(rh.metrics.rtt_binds, 1);
        assert_eq!(rs.metrics.rtt_captures, 1);
        assert_eq!(rs.metrics.rtt_binds, 1);

        let rtt_h = host.virtual_rtt_rgba(rtt_id).expect("wgpu RTT #8 captured");
        let rtt_s = sw.virtual_rtt_rgba(rtt_id).expect("sw RTT #8 captured");
        assert_eq!(px_at(rtt_h, fb_w, 160, 120), [255, 0, 255, 255]);
        assert_dc_rgba_parity(rtt_h, rtt_s, 0, "RTT #8 capture parity");

        for (tag, res) in [("wgpu", &rh), ("sw", &rs)] {
            // Corner: Pass 2 clear color (0x30, 0x20, 0x10, 0xFF) preserved across Pass 3 Load!
            assert_eq!(px_at(&res.rgba, fb_w, 10, 10), [0x30, 0x20, 0x10, 0xFF], "{tag} corner");
            // Mid-ring (NDC -0.35, 0): sampled Magenta from RTT #8!
            assert_eq!(px_at(&res.rgba, fb_w, 104, 120), [255, 0, 255, 255], "{tag} RTT sample");
            // Center: Pass 3 Cyan overlay!
            assert_eq!(px_at(&res.rgba, fb_w, 160, 120), [0, 255, 255, 255], "{tag} Load overlay");
        }
        assert_dc_rgba_parity(&rh.rgba, &rs.rgba, 0, "Virtual RTT + multi-pass Load parity");
    }

    #[test]
    fn dc_pvr2_stale_target_clearing_and_reset_3d_state() {
        let fb_w = 320u16;
        let fb_h = 240u16;
        let display_ctrl = DC_DISPLAY_CTRL_VGA;
        let opq = pack_dc_flags(
            DC_LIST_OPAQUE,
            true,
            DC_DEPTH_GEQUAL,
            false,
            false,
            false,
            DC_FOG_OFF,
            false,
            false,
            DC_CULL_NONE,
        );
        let s0 = pack_dc_slot0(
            [0.0; 4],
            [0.0; 4],
            [1, 0, 0, 0],
            [fb_w as f32, fb_h as f32, 0.5, 0.5],
            [128.0, 0.0, 1.0, 1.0],
            [opq as u32, 0, 0, display_ctrl],
        );

        let build_solid_pass = |rt_id: u32, clear_flags: u32, color: [f32; 4], half: f32, capture: bool| -> Vec<u8> {
            let mut cmd = GpuCommandBuffer::with_capacity(2048);
            cmd.push_begin_pass(rt_id, clear_flags, 0xFF00_0000, 0.0);
            cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
            cmd.push_set_scissor(0, 0, fb_w, fb_h);
            cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, opq);
            cmd.push_set_uniforms(0, &s0);
            let q = make_dc_quad(-half, -half, half, half, 0.5, color, [0.0; 4], [0.0; 4], 0, 0.0);
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &q);
            cmd.push_draw_arrays(3, 0, 6);
            cmd.push_end_pass();
            if capture {
                cmd.push_capture_virtual_rtt(rt_id, 0, 0x0100, fb_w, fb_h);
            }
            cmd.as_bytes().to_vec()
        };

        let frame_red_primary = build_solid_pass(0, 3, [1.0, 0.0, 0.0, 1.0], 1.0, false);
        let frame_yellow_rtt_only = build_solid_pass(1, 3, [1.0, 1.0, 0.0, 1.0], 1.0, true);
        let frame_blue_no_clear = build_solid_pass(0, 0, [0.0, 0.0, 1.0, 1.0], 0.25, false);

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        // 1. Frame 1 draws bright Red to primary
        let f1_h = host.execute_wgp1(&frame_red_primary, 1).unwrap();
        let f1_s = sw.execute_wgp1(&frame_red_primary, 1).unwrap();
        assert_eq!(px_at(&f1_h.rgba, fb_w, 160, 120), [255, 0, 0, 255]);
        assert_dc_rgba_parity(&f1_h.rgba, &f1_s.rgba, 0, "Frame 1 red");

        // 2. Frame 2 is RTT-only (`cleared_primary == false`): primary MUST be black (no Red leak!)
        let f2_h = host.execute_wgp1(&frame_yellow_rtt_only, 1).unwrap();
        let f2_s = sw.execute_wgp1(&frame_yellow_rtt_only, 1).unwrap();
        assert_eq!(px_at(&f2_h.rgba, fb_w, 160, 120), [0, 0, 0, 255]);
        assert_eq!(px_at(&f2_s.rgba, fb_w, 160, 120), [0, 0, 0, 255]);
        assert_eq!(px_at(host.virtual_rtt_rgba(1).unwrap(), fb_w, 160, 120), [255, 255, 0, 255]);
        assert_dc_rgba_parity(&f2_h.rgba, &f2_s.rgba, 0, "RTT-only cleared_primary==false");

        // 3. Frame 3 draws Red again, then Frame 4 draws small center Blue with `clear_flags == 0`:
        //    outer pixels MUST be black (no stale Red from Frame 3!)
        let _ = host.execute_wgp1(&frame_red_primary, 1).unwrap();
        let _ = sw.execute_wgp1(&frame_red_primary, 1).unwrap();
        let f4_h = host.execute_wgp1(&frame_blue_no_clear, 1).unwrap();
        let f4_s = sw.execute_wgp1(&frame_blue_no_clear, 1).unwrap();
        assert_eq!(px_at(&f4_h.rgba, fb_w, 10, 10), [0, 0, 0, 255], "wgpu must not leak prior frame red");
        assert_eq!(px_at(&f4_h.rgba, fb_w, 160, 120), [0, 0, 255, 255]);
        assert_dc_rgba_parity(&f4_h.rgba, &f4_s.rgba, 0, "first_touch clear_flags==0");

        // 4. `reset_3d_state()` wipes Virtual RTTs and DC GPU targets cleanly
        host.reset_3d_state();
        sw.reset_3d_state();
        assert!(host.virtual_rtt_rgba(1).is_none());
        assert!(sw.virtual_rtt_rgba(1).is_none());
        assert!(!host.last_dc_oit_resolved());
        assert!(!host.last_dc_modifier_volumes_applied());

        let f5_h = host.execute_wgp1(&frame_yellow_rtt_only, 1).unwrap();
        let f5_s = sw.execute_wgp1(&frame_yellow_rtt_only, 1).unwrap();
        assert_eq!(px_at(&f5_h.rgba, fb_w, 160, 120), [0, 0, 0, 255]);
        assert_dc_rgba_parity(&f5_h.rgba, &f5_s.rgba, 0, "post reset_3d_state");
    }

    #[test]
    fn dc_pvr2_tex_env_modes_and_dc_tex_flags_parity() {
        let fb_w = 320u16;
        let fb_h = 240u16;
        let display_ctrl = DC_DISPLAY_CTRL_VGA;

        // 2x1 texture: left = Red alpha 128, right = Blue alpha 255
        let tex_hash = 0x4443_5445_5845_4E56u64;
        let tex_rgba: [u8; 8] = [255, 0, 0, 128, 0, 0, 255, 255];
        let tex_flags = (DC_TEX_FLAG_FLIP_U | DC_TEX_FLAG_CLAMP_V | DC_TEX_FLAG_IGNORE_TEX_ALPHA) as u16;

        let mut cmd = GpuCommandBuffer::with_capacity(4096);
        cmd.push_upload_texture(tex_hash, 2, 1, 0, tex_flags, &tex_rgba);
        cmd.push_begin_pass(0, 3, 0xFF00_0000, 0.0);
        cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
        cmd.push_set_scissor(0, 0, fb_w, fb_h);
        cmd.push_bind_texture(0, tex_hash);

        let flags = pack_dc_flags(
            DC_LIST_TRANSLUCENT,
            false,
            DC_DEPTH_GEQUAL,
            true,
            true,
            false,
            DC_FOG_OFF,
            false,
            false,
            DC_CULL_NONE,
        );
        // Deliberately pass tex_flags = 0 in Slot 0 to verify UploadTexture.flags propagates cleanly!
        // Use translucent (ONE, ZERO) blend to observe exact shaded.a = 1.0 * base.a = 128 directly.
        let s0 = pack_dc_slot0(
            [0.0; 4],
            [0.0; 4],
            [DC_BLEND_ONE as u32, DC_BLEND_ZERO as u32, 0, 0],
            [fb_w as f32, fb_h as f32, 0.5, 0.5],
            [128.0, 0.0, 1.0, 1.0],
            [flags as u32, 0, 0, display_ctrl],
        );
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, flags);
        cmd.push_set_uniforms(0, &s0);

        // ModulateAlpha (env=3) with base=(0.5, 1.0, 0.5, 0.5) and u in [0, 2] (FLIP_U mirrors [1,2] -> [1,0]!)
        // IGNORE_TEX_ALPHA forces tex.a = 1.0 so output alpha = 1.0 * base.a = 0.5 (~128).
        let q = make_dc_quad(
            -0.8,
            -0.6,
            0.8,
            0.6,
            0.5,
            [0.5, 1.0, 0.5, 0.5],
            [0.0; 4],
            [0.0, 0.0, 2.0, 1.0],
            3, // ModulateAlpha
            0.0,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &q);
        cmd.push_draw_arrays(3, 0, 6);
        cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();
        let rh = host.execute_wgp1(cmd.as_bytes(), 1).unwrap();
        let rs = sw.execute_wgp1(cmd.as_bytes(), 1).unwrap();

        for (tag, res) in [("wgpu", &rh), ("sw", &rs)] {
            // u = 0.25 -> left texel Red * base(0.5,1,0.5) = (128, 0, 0), alpha = 128 (IGNORE_TEX_ALPHA!)
            let p_u025 = px_at(&res.rgba, fb_w, 64, 120);
            assert!(
                p_u025[0].abs_diff(128) <= 2 && p_u025[2] <= 2 && p_u025[3].abs_diff(128) <= 2,
                "{tag}: u=0.25 expected ~(128, 0, 0, 128), got {p_u025:?}"
            );
            // u = 1.75 -> FLIP_U mirrors to 0.25 -> ALSO Red (128, 0, 0, 128)!
            let p_u175 = px_at(&res.rgba, fb_w, 256, 120);
            assert!(
                p_u175[0].abs_diff(128) <= 2 && p_u175[2] <= 2 && p_u175[3].abs_diff(128) <= 2,
                "{tag}: u=1.75 FLIP_U mirrored expected ~(128, 0, 0, 128), got {p_u175:?}"
            );
            // u = 0.75 -> right texel Blue * base(0.5,1,0.5) = (0, 0, 128, 128)
            let p_u075 = px_at(&res.rgba, fb_w, 128, 120);
            assert!(
                p_u075[0] <= 2 && p_u075[2].abs_diff(128) <= 2 && p_u075[3].abs_diff(128) <= 2,
                "{tag}: u=0.75 expected ~(0, 0, 128, 128), got {p_u075:?}"
            );
        }
        assert_dc_rgba_parity(&rh.rgba, &rs.rgba, 2, "DC_TEX_FLAG + tex_env_mode parity");
    }

    #[test]
    fn dc_pvr2_oit_equal_depth_coplanar_submission_order_parity() {
        let fb_w = 320u16;
        let fb_h = 240u16;
        let display_ctrl =
            DC_DISPLAY_CTRL_VGA | DC_DISPLAY_CTRL_OIT_ENABLED | DC_DISPLAY_CTRL_MODVOL_ENABLED;

        let mut cmd = GpuCommandBuffer::with_capacity(8192);
        cmd.push_begin_pass(0, 3, 0xFF00_0000, 0.0);
        cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
        cmd.push_set_scissor(0, 0, fb_w, fb_h);

        // Opaque black backdrop at inv_w = 0.2 (z_norm = 0.2 / 1.2)
        let opq_flags = pack_dc_flags(
            DC_LIST_OPAQUE,
            true,
            DC_DEPTH_GEQUAL,
            false,
            false,
            false,
            DC_FOG_OFF,
            false,
            false,
            DC_CULL_NONE,
        );
        let s0_opq = pack_dc_slot0(
            [0.0; 4],
            [0.0; 4],
            [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0],
            [fb_w as f32, fb_h as f32, 0.5, 0.5],
            [128.0, 0.0, 1.0, 1.0],
            [opq_flags as u32, 0, 0, display_ctrl],
        );
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, opq_flags);
        cmd.push_set_uniforms(0, &s0_opq);
        let bg = make_dc_quad(
            -1.0,
            -1.0,
            1.0,
            1.0,
            0.2,
            [0.0, 0.0, 0.0, 1.0],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &bg);
        cmd.push_draw_arrays(3, 0, 6);

        // OIT translucent pipeline
        let tr_flags = pack_dc_flags(
            DC_LIST_TRANSLUCENT,
            false,
            DC_DEPTH_GEQUAL,
            true,
            false,
            false,
            DC_FOG_OFF,
            true,
            false,
            DC_CULL_NONE,
        );
        let s0_tr = pack_dc_slot0(
            [0.0; 4],
            [0.0; 4],
            [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0],
            [fb_w as f32, fb_h as f32, 0.5, 0.5],
            [128.0, 0.0, 1.0, 1.0],
            [tr_flags as u32, 0, 0, display_ctrl],
        );
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, tr_flags);
        cmd.push_set_uniforms(0, &s0_tr);

        // Region 1 (left: x in [-0.9, -0.35]): 3 coplanar translucent quads A -> B -> C at
        // IDENTICAL inv_w = 1.0 (z_norm = 0.5) submitted in 3 separate draw calls.
        // Painter's order [A(Red 0.5), B(Green 0.5), C(Blue 0.5)] over black uniquely yields
        // RGB = (0.125, 0.25, 0.5) ~= (32, 64, 128) — newest C wins on top!
        let quad_a = make_dc_quad(
            -0.9,
            -0.6,
            -0.35,
            0.6,
            1.0,
            [1.0, 0.0, 0.0, 0.5],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        );
        let quad_b = make_dc_quad(
            -0.9,
            -0.6,
            -0.35,
            0.6,
            1.0,
            [0.0, 1.0, 0.0, 0.5],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        );
        let quad_c = make_dc_quad(
            -0.9,
            -0.6,
            -0.35,
            0.6,
            1.0,
            [0.0, 0.0, 1.0, 0.5],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        );
        for q in [&quad_a, &quad_b, &quad_c] {
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, q);
            cmd.push_draw_arrays(3, 0, 6);
        }

        // Region 2 (center: x in [-0.25, 0.25]): kos-test.elf regression repro — coplanar
        // opaque-alpha translucent blue bar submitted BEFORE yellow A1 text at identical
        // inv_w = 1.0 (z_norm = 0.5). Yellow text MUST survive on top (255, 255, 0), NOT blue!
        let bar_blue = make_dc_quad(
            -0.25,
            -0.6,
            0.25,
            0.6,
            1.0,
            [0.0, 0.2, 0.8, 1.0],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        );
        let text_yellow = make_dc_quad(
            -0.18,
            -0.3,
            0.18,
            0.3,
            1.0,
            [1.0, 1.0, 0.0, 1.0],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &bar_blue);
        cmd.push_draw_arrays(3, 0, 6);
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &text_yellow);
        cmd.push_draw_arrays(3, 0, 6);

        // Region 3 (right: x in [0.35, 0.9]): mixed depths + equal-depth tie at inv_w = 2.0
        // (z_norm = 2/3) submitted in scrambled depth order within a single draw batch:
        //   1) Near White (inv_w=5.0, a=0.25) — must sort LAST
        //   2) Coplanar A Red (inv_w=2.0, a=1.0) — must sort 2nd
        //   3) Far Magenta (inv_w=0.4, a=1.0) — must sort 1st (occluded by A)
        //   4) Coplanar B Cyan (inv_w=2.0, a=0.5) — must sort 3rd (over A -> 0.5, 0.5, 0.5)
        //   5) Coplanar C Yellow (inv_w=2.0, a=0.5) — must sort 4th (over B -> 0.75, 0.75, 0.25)
        //   After Near White (a=0.25): (0.8125, 0.8125, 0.4375) ~= (207, 207, 112).
        let mut mixed = Vec::new();
        mixed.extend_from_slice(&make_dc_quad(
            0.35,
            -0.6,
            0.9,
            0.6,
            5.0,
            [1.0, 1.0, 1.0, 0.25],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        ));
        mixed.extend_from_slice(&make_dc_quad(
            0.35,
            -0.6,
            0.9,
            0.6,
            2.0,
            [1.0, 0.0, 0.0, 1.0],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        ));
        mixed.extend_from_slice(&make_dc_quad(
            0.35,
            -0.6,
            0.9,
            0.6,
            0.4,
            [1.0, 0.0, 1.0, 1.0],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        ));
        mixed.extend_from_slice(&make_dc_quad(
            0.35,
            -0.6,
            0.9,
            0.6,
            2.0,
            [0.0, 1.0, 1.0, 0.5],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        ));
        mixed.extend_from_slice(&make_dc_quad(
            0.35,
            -0.6,
            0.9,
            0.6,
            2.0,
            [1.0, 1.0, 0.0, 0.5],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        ));
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 30, &mixed);
        cmd.push_draw_arrays(3, 0, 30);
        cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        for scale in [1u8, 2u8] {
            let rh = host.execute_wgp1(cmd.as_bytes(), scale).unwrap();
            let rs = sw.execute_wgp1(cmd.as_bytes(), scale).unwrap();
            assert!(host.last_dc_oit_resolved());
            assert!(sw.last_dc_oit_resolved());
            let tw = fb_w * scale as u16;
            let th = fb_h * scale as u16;

            for (tag, res) in [("wgpu", &rh), ("sw", &rs)] {
                // Region 1 center (NDC -0.625, 0.0) -> x = tw * 3 / 16
                let r1 = px_at(&res.rgba, tw, (tw * 3) / 16, th / 2);
                assert!(
                    r1[0].abs_diff(32) <= 2 && r1[1].abs_diff(64) <= 2 && r1[2].abs_diff(128) <= 2,
                    "{tag} @{scale}x equal-depth A->B->C expected ~(32, 64, 128), got {r1:?}"
                );
                // Region 2 center (NDC 0.0, 0.0): yellow text over blue bar
                let r2_text = px_at(&res.rgba, tw, tw / 2, th / 2);
                assert!(
                    r2_text[0] >= 253 && r2_text[1] >= 253 && r2_text[2] <= 2,
                    "{tag} @{scale}x kos-test yellow text over coplanar blue bar erased: {r2_text:?}"
                );
                // Region 2 border (NDC 0.0, 0.45): blue bar outside yellow text
                let r2_bar = px_at(&res.rgba, tw, tw / 2, (th * 27) / 100);
                assert!(
                    r2_bar[0] <= 2 && r2_bar[1].abs_diff(51) <= 2 && r2_bar[2].abs_diff(204) <= 2,
                    "{tag} @{scale}x blue bar region expected ~(0, 51, 204), got {r2_bar:?}"
                );
                // Region 3 center (NDC +0.625, 0.0) -> x = tw * 13 / 16
                let r3 = px_at(&res.rgba, tw, (tw * 13) / 16, th / 2);
                assert!(
                    r3[0].abs_diff(207) <= 2
                        && r3[1].abs_diff(207) <= 2
                        && r3[2].abs_diff(112) <= 2,
                    "{tag} @{scale}x mixed-depth + coplanar tie expected ~(207, 207, 112), got {r3:?}"
                );
            }

            let psnr = compute_psnr_db(&rh.rgba, &rs.rgba);
            eprintln!(
                "[dc-pvr2-oit-equal-depth] backend={:?} scale={scale}x PSNR={psnr:.2} dB",
                host.backend_kind()
            );
            assert!(
                psnr >= 45.0,
                "equal-depth OIT parity @{scale}x PSNR {psnr:.2} dB < 45 dB"
            );
            assert_dc_rgba_parity(&rh.rgba, &rs.rgba, 2, &format!("OIT equal-depth @{scale}x"));
        }
    }

    #[test]
    fn dc_pvr2_unbounded_inv_w_depth_ordering_and_table_fog_inversion() {
        // 1. Direct monotonic z_norm encoding & dc_eval_table_fog inversion checks
        let samples = [0.5f32, 1.0, 1.8, 2.0, 5.0, 8.0];
        let mut prev_z = 0.0f32;
        for &iw in &samples {
            let z = encode_dc_z_norm(iw);
            assert!(
                z > prev_z && z < 1.0,
                "z_norm({iw})={z} must be strictly monotonic in (0, 1)"
            );
            let recovered = decode_dc_z_norm_to_inv_w(z);
            assert!(
                (recovered - iw).abs() <= 1e-4,
                "decode(encode({iw}))={recovered} diverged"
            );
            prev_z = z;
        }

        // Linear ramp fog table `table[i] = i / 127.0` with density = 16.0:
        // inv_w = 0.5 -> val=8 (idx 48), 1.0 -> val=16 (idx 64),
        // inv_w = 2.0 -> val=32 (idx 80), 8.0 -> val=128 (idx 112).
        let mut ramp_table = [0.0f32; DC_PVR2_FOG_TABLE_ENTRIES];
        for (i, entry) in ramp_table.iter_mut().enumerate() {
            *entry = (i as f32) / 127.0;
        }
        let fog_checks: [(f32, usize); 4] = [(0.5, 48), (1.0, 64), (2.0, 80), (8.0, 112)];
        for &(iw, expected_idx) in &fog_checks {
            let z_norm = encode_dc_z_norm(iw);
            let got = eval_dc_table_fog(z_norm, &ramp_table, 16.0, 0.0, 1.0);
            let want = (expected_idx as f32) / 127.0;
            assert!(
                (got - want).abs() <= 1e-4,
                "eval_dc_table_fog(z_norm({iw})={z_norm}) = {got}, expected {want} (idx {expected_idx})"
            );
        }

        // 2. End-to-end Wgpu + SoftwareFallback unbounded inv_w > 1.0 depth ordering +
        //    opaque alpha = 1.0 (no PT discard on opaque) + table fog inversion!
        let fb_w = 320u16;
        let fb_h = 240u16;
        let display_ctrl = DC_DISPLAY_CTRL_VGA | DC_DISPLAY_CTRL_OIT_ENABLED;
        let fog_bytes = pack_fog_table(&ramp_table);

        let mut cmd = GpuCommandBuffer::with_capacity(8192);
        cmd.push_begin_pass(0, 3, 0xFF00_0000, 0.0);
        cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
        cmd.push_set_scissor(0, 0, fb_w, fb_h);
        cmd.push_set_uniforms(1, &fog_bytes);

        // Top half (y in [0.1, 0.9]): unbounded inv_w > 1.0 depth ordering & opaque alpha = 1.0
        let opq_gt = pack_dc_flags(
            DC_LIST_OPAQUE,
            true,
            DC_DEPTH_GREATER,
            true, // base.a = 0.1 < pt_ref 0.5 -> opaque MUST NOT discard & MUST write alpha = 255!
            false,
            false,
            DC_FOG_OFF,
            false,
            false,
            DC_CULL_NONE,
        );
        let s0_opq_gt = pack_dc_slot0(
            [0.0; 4],
            [0.0; 4],
            [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0],
            [fb_w as f32, fb_h as f32, 0.5, 0.5],
            [16.0, 0.0, 1.0, 1.0],
            [opq_gt as u32, 0, 0, display_ctrl],
        );
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, opq_gt);
        cmd.push_set_uniforms(0, &s0_opq_gt);

        // Top-left (x in [-0.9, -0.1]): inv_w = 1.8 (Blue) then inv_w = 2.0 (Yellow, alpha=0.1) with GREATER.
        // Previously [0,1] clamp collapsed both to 1.0 and GREATER rejected Yellow!
        let box_1p8 = make_dc_quad(
            -0.9,
            0.1,
            -0.1,
            0.9,
            1.8,
            [0.0, 0.0, 1.0, 1.0],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        );
        let hud_2p0 = make_dc_quad(
            -0.9,
            0.1,
            -0.1,
            0.9,
            2.0,
            [1.0, 1.0, 0.0, 0.1],
            [0.0; 4],
            [0.0; 4],
            0,
            0.5,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &box_1p8);
        cmd.push_draw_arrays(3, 0, 6);
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &hud_2p0);
        cmd.push_draw_arrays(3, 0, 6);

        // Top-right (x in [0.1, 0.9]): Opaque at inv_w = 2.0 (Red), then PunchThrough at
        // inv_w = 5.0 (Green, alpha=0.9 > pt_ref 0.5) with GREATER, then Opaque at inv_w = 1.8 (Blue).
        let base_2p0 = make_dc_quad(
            0.1,
            0.1,
            0.9,
            0.9,
            2.0,
            [1.0, 0.0, 0.0, 1.0],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &base_2p0);
        cmd.push_draw_arrays(3, 0, 6);

        let pt_gt = pack_dc_flags(
            DC_LIST_PUNCH_THROUGH,
            true,
            DC_DEPTH_GREATER,
            true,
            false,
            false,
            DC_FOG_OFF,
            false,
            false,
            DC_CULL_NONE,
        );
        let s0_pt_gt = pack_dc_slot0(
            [0.0; 4],
            [0.0; 4],
            [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0],
            [fb_w as f32, fb_h as f32, 0.5, 0.5],
            [16.0, 0.0, 1.0, 1.0],
            [pt_gt as u32, 0, 0, display_ctrl],
        );
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, pt_gt);
        cmd.push_set_uniforms(0, &s0_pt_gt);
        let pt_5p0 = make_dc_quad(
            0.1,
            0.1,
            0.9,
            0.9,
            5.0,
            [0.0, 1.0, 0.0, 0.9],
            [0.0; 4],
            [0.0; 4],
            0,
            0.5,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &pt_5p0);
        cmd.push_draw_arrays(3, 0, 6);

        // Behind inv_w = 5.0: inv_w = 2.0 Blue MUST be rejected!
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, opq_gt);
        cmd.push_set_uniforms(0, &s0_opq_gt);
        let behind_2p0 = make_dc_quad(
            0.1,
            0.1,
            0.9,
            0.9,
            2.0,
            [0.0, 0.0, 1.0, 1.0],
            [0.0; 4],
            [0.0; 4],
            0,
            0.0,
        );
        cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &behind_2p0);
        cmd.push_draw_arrays(3, 0, 6);

        // Bottom half (y in [-0.9, -0.1]): 4 strips with TABLE fog (density=16.0, fog_color=white,
        // base_color=black) at inv_w = 0.5, 1.0, 2.0, 8.0 to verify GPU + SW z_norm -> inv_w inversion!
        let fog_flags = pack_dc_flags(
            DC_LIST_OPAQUE,
            true,
            DC_DEPTH_GEQUAL,
            false,
            false,
            false,
            DC_FOG_TABLE,
            false,
            false,
            DC_CULL_NONE,
        );
        let s0_fog = pack_dc_slot0(
            [1.0, 1.0, 1.0, 1.0],
            [0.0; 4],
            [DC_BLEND_SRC_ALPHA as u32, DC_BLEND_INV_SRC_ALPHA as u32, 0, 0],
            [fb_w as f32, fb_h as f32, 0.5, 0.5],
            [16.0, 0.0, 1.0, 1.0],
            [fog_flags as u32, 0, 0, display_ctrl],
        );
        cmd.push_bind_pipeline(ShaderPipelineId::DcPvr2, fog_flags);
        cmd.push_set_uniforms(0, &s0_fog);
        let x_bands: [(f32, f32, f32, u8); 4] = [
            (-0.95, -0.55, 0.5, 96),  // idx 48 -> round(48/127 * 255) = 96
            (-0.45, -0.05, 1.0, 129), // idx 64 -> round(64/127 * 255) = 129
            (0.05, 0.45, 2.0, 161),   // idx 80 -> round(80/127 * 255) = 161
            (0.55, 0.95, 8.0, 225),   // idx 112 -> round(112/127 * 255) = 225
        ];
        for &(x0, x1, iw, _) in &x_bands {
            let strip = make_dc_quad(
                x0,
                -0.9,
                x1,
                -0.1,
                iw,
                [0.0, 0.0, 0.0, 1.0],
                [0.0; 4],
                [0.0; 4],
                0,
                0.0,
            );
            cmd.push_upload_vertices(DC_PVR2_VERTEX_STRIDE as u16, 6, &strip);
            cmd.push_draw_arrays(3, 0, 6);
        }
        cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();
        let rh = host.execute_wgp1(cmd.as_bytes(), 1).unwrap();
        let rs = sw.execute_wgp1(cmd.as_bytes(), 1).unwrap();

        for (tag, res) in [("wgpu", &rh), ("sw", &rs)] {
            // Top-left (NDC -0.5, +0.5 -> x=80, y=60): inv_w=2.0 Yellow beats 1.8 Blue, not PT-discarded, alpha=255!
            let tl = px_at(&res.rgba, fb_w, 80, 60);
            assert_eq!(
                tl,
                [255, 255, 0, 255],
                "{tag}: inv_w=2.0 must beat 1.8 with GREATER and write opaque alpha=255"
            );
            // Top-right (NDC +0.5, +0.5 -> x=240, y=60): inv_w=5.0 PT Green beats 2.0 Red and rejects 2.0 Blue!
            let tr = px_at(&res.rgba, fb_w, 240, 60);
            assert!(
                tr[0] == 0 && tr[1] == 255 && tr[2] == 0,
                "{tag}: inv_w=5.0 PT Green must beat 2.0 Red/Blue, got {tr:?}"
            );
            // Bottom 4 fog bands (NDC y = -0.5 -> y = 180)
            let band_xs = [40u16, 120, 200, 280];
            for (idx, (&bx, &(_, _, iw, expected_rgb))) in
                band_xs.iter().zip(x_bands.iter()).enumerate()
            {
                let p = px_at(&res.rgba, fb_w, bx, 180);
                assert!(
                    p[0].abs_diff(expected_rgb) <= 2
                        && p[1].abs_diff(expected_rgb) <= 2
                        && p[2].abs_diff(expected_rgb) <= 2
                        && p[3] == 255,
                    "{tag}: fog band {idx} (inv_w={iw}) expected ~({expected_rgb},{expected_rgb},{expected_rgb},255), got {p:?}"
                );
            }
        }
        let psnr = compute_psnr_db(&rh.rgba, &rs.rgba);
        eprintln!(
            "[dc-pvr2-unbounded-inv-w-fog] backend={:?} PSNR={psnr:.2} dB",
            host.backend_kind()
        );
        assert_dc_rgba_parity(
            &rh.rgba,
            &rs.rgba,
            2,
            "unbounded inv_w depth + fog inversion parity",
        );
    }
}
