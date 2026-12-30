// SPDX-License-Identifier: MIT
//! Phase 14 Nintendo 64 `SHADER_N64_RDP` (`ShaderPipelineId::N64Rdp = 4`) WGSL shaders,
//! locked `WGP1` wire helpers, and deterministic CPU software reference implementations
//! for both Compute Parallel LLE (`"RDP1"` Slot 4 + `K × 4 KiB` TMEM Slot 5) and HLE draw paths
//! plus VI AA/divot/gamma composite filtering.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use wasmulator_core_api::{GpuCommandIter, GpuCommandOpcode, ShaderPipelineId};

/// Default native 1× N64 VI framebuffer dimensions (`320×240`).
pub(crate) const N64_RDP_BASE_WIDTH: u16 = 320;
pub(crate) const N64_RDP_BASE_HEIGHT: u16 = 240;
pub(crate) const N64_RDP_MIN_WIDTH: u32 = 160;
pub(crate) const N64_RDP_MAX_WIDTH: u32 = 640;
pub(crate) const N64_RDP_MIN_HEIGHT: u32 = 120;
pub(crate) const N64_RDP_MAX_HEIGHT: u32 = 480;

/// Locked `SHADER_N64_RDP` HLE vertex stride (`12 × f32 LE = 48 bytes`).
pub(crate) const N64_RDP_VERTEX_STRIDE: u64 = 48;
/// Locked `SHADER_N64_RDP` Uniform Slot 0 payload length (`96 bytes LE`).
pub(crate) const N64_RDP_UNIFORM_SLOT0_BYTES: usize = 96;
/// `SetUniforms` slot carrying `"RDP1"` Compute LLE header + 64-bit command stream.
pub(crate) const N64_RDP_LLE_SLOT: u32 = 4;
/// `SetUniforms` slot carrying one or more `4096`-byte TMEM snapshots (`K × 4096` bytes).
pub(crate) const N64_RDP_TMEM_SLOT: u32 = 5;
/// N64 TMEM size per snapshot in bytes (`4 KiB`).
pub(crate) const N64_RDP_TMEM_BYTES: usize = 4096;
/// N64 TMEM size per snapshot in `u32` words (`1024`).
pub(crate) const N64_RDP_TMEM_WORDS: u32 = (N64_RDP_TMEM_BYTES / 4) as u32;
/// Locked `"TMEM"` Nop marker upper 16-bit prefix (`hi >> 16 == 0x0054`).
pub(crate) const N64_TMEM_MARKER_HI_PREFIX: u32 = 0x0054;
/// Locked `"TMEM"` Nop marker lower 32-bit magic (`0x544D_454D`).
pub(crate) const N64_TMEM_MARKER_LO: u32 = 0x544D_454D;
/// Locked `"RDP1"` little-endian magic (`0x31504452`).
pub(crate) const N64_RDP1_MAGIC: u32 = 0x3150_4452;
/// Locked `"RDP1"` header size (`8 × u32 LE = 32 bytes`).
pub(crate) const N64_RDP1_HEADER_BYTES: usize = 32;

/// `BindPipeline(ShaderPipelineId::N64Rdp, flags)` bit flags.
pub(crate) const N64_PIPELINE_FLAG_COMPUTE_LLE: u16 = 1 << 0;
pub(crate) const N64_PIPELINE_FLAG_VI_AA_DIVOT: u16 = 1 << 1;
pub(crate) const N64_PIPELINE_FLAG_VI_GAMMA: u16 = 1 << 2;
#[allow(dead_code)]
pub(crate) const N64_PIPELINE_FLAG_WIDESCREEN_16_9: u16 = 1 << 3;

/// `UploadTexture.flags` & Slot 0 `vi_flags[2]` (`N64_TEX_FLAG`) bit flags.
pub(crate) const N64_TEX_FLAG_TEXTURED: u32 = 1 << 0;
pub(crate) const N64_TEX_FLAG_CLAMP_S: u32 = 1 << 1;
pub(crate) const N64_TEX_FLAG_CLAMP_T: u32 = 1 << 2;
pub(crate) const N64_TEX_FLAG_MIRROR_S: u32 = 1 << 3;
pub(crate) const N64_TEX_FLAG_MIRROR_T: u32 = 1 << 4;
pub(crate) const N64_TEX_FLAG_BILINEAR: u32 = 1 << 5;
pub(crate) const N64_TEX_FLAG_FOG_ENABLE: u32 = 1 << 6;

/// Uniform struct bound at `@group(0) @binding(4)` for `cs_n64_rdp_lle`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct N64LleDispatchUniforms {
    pub target_w: u32,
    pub target_h: u32,
    pub row_stride_px: u32,
    pub scale: u32,
}

/// Dedicated Phase 14 WebGPU WGSL HLE `SHADER_N64_RDP` pipeline (`ShaderPipelineId = 4`),
/// synchronized with `apps/web/src/renderer/shaders/n64_rdp.wgsl`.
pub(crate) const N64_RDP_HLE_WGSL: &str = r#"// SPDX-License-Identifier: MIT
// Dedicated Phase 14 WebGPU WGSL HLE SHADER_N64_RDP pipeline (ShaderPipelineId = 4):
// - Locked 48-byte vertex layout (pos: vec4, color: vec4, uv: vec2, fog_z: vec2)
// - Locked Uniform Slot 0 (96 B): prim_color, env_color, fog_color, blend_color,
//   combine_regs [combine_hi, combine_lo, other_hi, other_lo], vi_flags [fb_w, fb_h, tex_flags, vi_ctrl]
// - Supports full 2-cycle N64 Color Combiner, clamp/mirror/wrap texture addressing, fog,
//   alpha compare & coverage discard, 1x-4x internal resolution scaling, and Virtual RTT sampling.

struct N64RdpUniformSlot0 {
  prim_color: vec4<f32>,
  env_color: vec4<f32>,
  fog_color: vec4<f32>,
  blend_color: vec4<f32>,
  combine_regs: vec4<u32>,
  vi_flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u0: N64RdpUniformSlot0;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsIn {
  @location(0) pos: vec4<f32>,
  @location(1) color: vec4<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) fog_z: vec2<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) fog_z: vec2<f32>,
};

fn n64_wrap_uv_axis(coord: f32, clamp_en: bool, mirror_en: bool) -> f32 {
  if (clamp_en) {
    return clamp(coord, 0.0, 1.0);
  }
  if (mirror_en) {
    let f = floor(coord);
    let frac = coord - f;
    let odd = (i32(f) & 1) != 0;
    return select(frac, 1.0 - frac, odd);
  }
  return fract(coord);
}

fn cc_rgb_a(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex0.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  if (sel == 7u) { return vec3<f32>(0.5); }
  return vec3<f32>(0.0);
}

fn cc_rgb_b(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex0.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u || sel == 7u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_rgb_c(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>, lod_frac: f32, prim_lod: f32) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex0.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  if (sel == 7u) { return vec3<f32>(comb.a); }
  if (sel == 8u || sel == 9u) { return vec3<f32>(tex0.a); }
  if (sel == 10u) { return vec3<f32>(prim.a); }
  if (sel == 11u) { return vec3<f32>(shade.a); }
  if (sel == 12u) { return vec3<f32>(env.a); }
  if (sel == 13u) { return vec3<f32>(lod_frac); }
  if (sel == 14u) { return vec3<f32>(prim_lod); }
  if (sel == 15u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_rgb_d(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u || sel == 2u) { return tex0.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_alpha_abd(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> f32 {
  if (sel == 0u) { return comb.a; }
  if (sel == 1u || sel == 2u) { return tex0.a; }
  if (sel == 3u) { return prim.a; }
  if (sel == 4u) { return shade.a; }
  if (sel == 5u) { return env.a; }
  if (sel == 6u) { return 1.0; }
  return 0.0;
}

fn cc_alpha_c(sel: u32, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>, lod_frac: f32, prim_lod: f32) -> f32 {
  if (sel == 0u) { return lod_frac; }
  if (sel == 1u || sel == 2u) { return tex0.a; }
  if (sel == 3u) { return prim.a; }
  if (sel == 4u) { return shade.a; }
  if (sel == 5u) { return env.a; }
  if (sel == 6u) { return prim_lod; }
  return 0.0;
}

@vertex
fn vs_n64_rdp(in: VsIn) -> VsOut {
  var out: VsOut;
  var pos = in.pos;
  let safe_w = select(pos.w, 1.0, abs(pos.w) < 0.00001);
  // Map OpenGL-style clip Z in [-w, w] cleanly into WebGPU [0, w] depth range
  pos.z = (pos.z + safe_w) * 0.5;
  out.pos = pos;
  out.color = in.color;
  out.uv = in.uv;
  out.fog_z = in.fog_z;
  return out;
}

@fragment
fn fs_n64_rdp(in: VsOut) -> @location(0) vec4<f32> {
  let tex_flags = u32(max(0.0, floor(u0.vi_flags.z + 0.5)));
  let v_textured = (tex_flags & 1u) != 0u;
  let clamp_s = (tex_flags & 2u) != 0u;
  let clamp_t = (tex_flags & 4u) != 0u;
  let mirror_s = (tex_flags & 8u) != 0u;
  let mirror_t = (tex_flags & 16u) != 0u;
  let fog_en = (tex_flags & 64u) != 0u;

  let sample_uv = vec2<f32>(
    n64_wrap_uv_axis(in.uv.x, clamp_s, mirror_s),
    n64_wrap_uv_axis(in.uv.y, clamp_t, mirror_t),
  );
  // Sample in uniform control flow prior to any conditional discard
  let sampled_tex = textureSample(u_tex, u_sampler, sample_uv);
  let tex0 = select(vec4<f32>(1.0), sampled_tex, v_textured);

  let combine_hi = u0.combine_regs.x;
  let combine_lo = u0.combine_regs.y;
  let other_hi = u0.combine_regs.z;
  let other_lo = u0.combine_regs.w;
  let cycle_type = (other_hi >> 20u) & 3u;
  let tex_lod_en = (other_hi & 0x10000u) != 0u;
  let prim_lod = clamp(in.fog_z.y, 0.0, 1.0);
  let lod_frac = select(1.0, 0.0, tex_lod_en);

  var combined = in.color;
  if (cycle_type == 2u) {
    // Copy mode outputs sampled texel directly
    combined = tex0;
  } else if (cycle_type == 3u) {
    // Fill mode outputs shade/fill color directly
    combined = vec4<f32>(in.color.rgb, 1.0);
  } else if (combine_hi != 0u || combine_lo != 0u) {
    let a_rgb0 = (combine_hi >> 20u) & 15u;
    let c_rgb0 = (combine_hi >> 15u) & 31u;
    let a_a0 = (combine_hi >> 12u) & 7u;
    let c_a0 = (combine_hi >> 9u) & 7u;
    let a_rgb1 = (combine_hi >> 5u) & 15u;
    let c_rgb1 = combine_hi & 31u;

    let b_rgb0 = (combine_lo >> 28u) & 15u;
    let b_rgb1 = (combine_lo >> 24u) & 15u;
    let a_a1 = (combine_lo >> 21u) & 7u;
    let c_a1 = (combine_lo >> 18u) & 7u;
    let d_rgb0 = (combine_lo >> 15u) & 7u;
    let b_a0 = (combine_lo >> 12u) & 7u;
    let d_a0 = (combine_lo >> 9u) & 7u;
    let d_rgb1 = (combine_lo >> 6u) & 7u;
    let b_a1 = (combine_lo >> 3u) & 7u;
    let d_a1 = combine_lo & 7u;

    let z4 = vec4<f32>(0.0);
    if (cycle_type == 1u) {
      let rgb0 = (cc_rgb_a(a_rgb0, z4, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_rgb_b(b_rgb0, z4, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_rgb_c(c_rgb0, z4, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_rgb_d(d_rgb0, z4, tex0, u0.prim_color, in.color, u0.env_color);
      let a0 = (cc_alpha_abd(a_a0, z4, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_alpha_abd(b_a0, z4, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_alpha_c(c_a0, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_alpha_abd(d_a0, z4, tex0, u0.prim_color, in.color, u0.env_color);
      let c0 = clamp(vec4<f32>(rgb0, a0), vec4<f32>(0.0), vec4<f32>(1.0));

      let rgb1 = (cc_rgb_a(a_rgb1, c0, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_rgb_b(b_rgb1, c0, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_rgb_c(c_rgb1, c0, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_rgb_d(d_rgb1, c0, tex0, u0.prim_color, in.color, u0.env_color);
      let a1 = (cc_alpha_abd(a_a1, c0, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_alpha_abd(b_a1, c0, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_alpha_c(c_a1, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_alpha_abd(d_a1, c0, tex0, u0.prim_color, in.color, u0.env_color);
      combined = clamp(vec4<f32>(rgb1, a1), vec4<f32>(0.0), vec4<f32>(1.0));
    } else {
      // Hardware 1-Cycle mode evaluates Cycle 1 fields directly (COMBINED = 0).
      let rgb1 = (cc_rgb_a(a_rgb1, z4, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_rgb_b(b_rgb1, z4, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_rgb_c(c_rgb1, z4, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_rgb_d(d_rgb1, z4, tex0, u0.prim_color, in.color, u0.env_color);
      let a1 = (cc_alpha_abd(a_a1, z4, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_alpha_abd(b_a1, z4, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_alpha_c(c_a1, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_alpha_abd(d_a1, z4, tex0, u0.prim_color, in.color, u0.env_color);
      combined = clamp(vec4<f32>(rgb1, a1), vec4<f32>(0.0), vec4<f32>(1.0));
    }
  } else if (v_textured) {
    combined = clamp(tex0 * in.color, vec4<f32>(0.0), vec4<f32>(1.0));
  }

  // Alpha compare & coverage discard (other_lo bit 0 = ALPHA_COMPARE_EN, bit 12 = CVG_X_ALPHA)
  let alpha_compare_en = (other_lo & 1u) != 0u;
  let cvg_x_alpha = (other_lo & 0x1000u) != 0u;
  if (cycle_type != 3u) {
    if (alpha_compare_en && combined.a < u0.blend_color.a) {
      discard;
    }
    if (cvg_x_alpha && combined.a < 0.004) {
      discard;
    }
  }

  // 1-Cycle blender (force_blend == 0): select Operand P via blend_m1a_0 (other_lo >> 30).
  let force_blend = (other_lo & 0x4000u) != 0u;
  var out_rgb = combined.rgb;
  var out_a = combined.a;
  if (cycle_type == 0u && !force_blend) {
    let p0 = (other_lo >> 30u) & 3u;
    if (p0 == 1u) {
      // Operand P = MEM_RGB preserves framebuffer destination via alpha=0 blend
      out_a = 0.0;
    } else if (p0 == 2u) {
      out_rgb = u0.blend_color.rgb;
      out_a = 1.0;
    } else if (p0 == 3u) {
      out_rgb = u0.fog_color.rgb;
      out_a = 1.0;
    }
  }

  // Distance fog (tex_flags bit 6)
  if (fog_en && cycle_type != 3u) {
    let fog_f = clamp(in.fog_z.x, 0.0, 1.0);
    out_rgb = mix(out_rgb, u0.fog_color.rgb, fog_f);
  }

  // Keep locked 96-byte Uniform Slot 0 layout statically live
  let _keep = (u0.vi_flags.x + u0.vi_flags.y + u0.vi_flags.w + u0.fog_color.a) * 0.0;
  return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(out_a + _keep, 0.0, 1.0));
}
"#;

/// Phase 14 Clean-Room WebGPU Compute Parallel LLE RDP (`"RDP1"` Slot 4 + 4 KiB TMEM Slot 5),
/// synchronized with `apps/web/src/renderer/shaders/n64_rdp_lle.compute.wgsl`.
pub(crate) const N64_RDP_LLE_COMPUTE_WGSL: &str = r#"// SPDX-License-Identifier: MIT
// Phase 14 Nintendo 64 Clean-Room WebGPU Compute Parallel LLE RDP (`ShaderPipelineId = 4`).
// Executes locked "RDP1" 64-bit RDP command lists directly into GPU-resident Virtual RDRAM
// color + Z/coverage buffers at 1x native or 2x/3x/4x compute supersampling:
// - Full triangle edge walking (Fill/Shade/Texture/Zbuf triangles 0x08..0x0F)
// - Complete 4 KiB TMEM lookup (RGBA16, RGBA32, CI4/CI8 + upper-TMEM TLUT, IA4/IA8/IA16, I4/I8)
//   with tile clamp / wrap / mirror / mask / shift and hardware odd-row ^ 4 swap
// - Exact 2-cycle Color Combiner ((A - B) * C + D for RGB & Alpha)
// - 16-bit Z-buffer depth compare/update + 3-bit coverage + alpha compare + 1/2-cycle blender
// - FillRectangle, TextureRectangle, TextureRectangleFlip, Copy, Fill, 1-cycle & 2-cycle modes.

struct N64LleDispatchUniforms {
  target_w: u32,
  target_h: u32,
  row_stride_px: u32,
  scale: u32,
};

struct RdpTile {
  fmt: u32,
  size: u32,
  line: u32,
  tmem_addr: u32,
  palette: u32,
  clamp_t: u32,
  mirror_t: u32,
  mask_t: u32,
  shift_t: u32,
  clamp_s: u32,
  mirror_s: u32,
  mask_s: u32,
  shift_s: u32,
  sl: f32,
  tl: f32,
  sh: f32,
  th: f32,
};

@group(0) @binding(0) var<storage, read> rdp_stream: array<u32>;
@group(0) @binding(1) var<storage, read> tmem: array<u32>;
@group(0) @binding(2) var<storage, read_write> rdram_color: array<u32>;
@group(0) @binding(3) var<storage, read_write> rdram_z: array<u32>;
@group(0) @binding(4) var<uniform> u_cfg: N64LleDispatchUniforms;

const RDP1_MAGIC: u32 = 0x31504452u;

fn unpack_rgba8(c: u32) -> vec4<f32> {
  return vec4<f32>(
    f32(c & 255u) / 255.0,
    f32((c >> 8u) & 255u) / 255.0,
    f32((c >> 16u) & 255u) / 255.0,
    f32((c >> 24u) & 255u) / 255.0,
  );
}

fn pack_rgba8(c: vec4<f32>) -> u32 {
  let r = u32(floor(clamp(c.r, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
  let g = u32(floor(clamp(c.g, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
  let b = u32(floor(clamp(c.b, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
  let a = u32(floor(clamp(c.a, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
  return r | (g << 8u) | (b << 16u) | (a << 24u);
}

fn unpack_rdp_color_be(word: u32) -> vec4<f32> {
  return vec4<f32>(
    f32((word >> 24u) & 255u) / 255.0,
    f32((word >> 16u) & 255u) / 255.0,
    f32((word >> 8u) & 255u) / 255.0,
    f32(word & 255u) / 255.0,
  );
}

fn decode_rgba16(px: u32) -> vec4<f32> {
  let r = f32((px >> 11u) & 31u) / 31.0;
  let g = f32((px >> 6u) & 31u) / 31.0;
  let b = f32((px >> 1u) & 31u) / 31.0;
  let a = select(0.0, 1.0, (px & 1u) != 0u);
  return vec4<f32>(r, g, b, a);
}

fn pack_rgba16(c: vec4<f32>) -> u32 {
  let r5 = u32(floor(clamp(c.r, 0.0, 1.0) * 31.0 + 0.5)) & 31u;
  let g5 = u32(floor(clamp(c.g, 0.0, 1.0) * 31.0 + 0.5)) & 31u;
  let b5 = u32(floor(clamp(c.b, 0.0, 1.0) * 31.0 + 0.5)) & 31u;
  let a1 = select(0u, 1u, c.a >= 0.5);
  return (r5 << 11u) | (g5 << 6u) | (b5 << 1u) | a1;
}

fn decode_z_word(raw16: u32) -> u32 {
  let z14 = (raw16 >> 2u) & 0x3fffu;
  let exp = (z14 >> 11u) & 7u;
  let mant = z14 & 0x7ffu;
  var base: u32 = 0u;
  var shift: u32 = 0u;
  if (exp == 0u) { base = 0x00000u; shift = 6u; }
  else if (exp == 1u) { base = 0x20000u; shift = 5u; }
  else if (exp == 2u) { base = 0x30000u; shift = 4u; }
  else if (exp == 3u) { base = 0x38000u; shift = 3u; }
  else if (exp == 4u) { base = 0x3c000u; shift = 2u; }
  else if (exp == 5u) { base = 0x3e000u; shift = 1u; }
  else if (exp == 6u) { base = 0x3f000u; shift = 0u; }
  else { base = 0x3f800u; shift = 0u; }
  return min(0x3ffffu, base + (mant << shift));
}

fn tmem_read_u8(byte_addr: u32, tmem_word_offset: u32) -> u32 {
  let a = byte_addr & 4095u;
  let word_idx = tmem_word_offset + (a >> 2u);
  if (word_idx >= arrayLength(&tmem)) {
    return 0u;
  }
  let word = tmem[word_idx];
  return (word >> ((a & 3u) * 8u)) & 255u;
}

fn tmem_read_u16_be(byte_addr: u32, tmem_word_offset: u32) -> u32 {
  return (tmem_read_u8(byte_addr, tmem_word_offset) << 8u)
    | tmem_read_u8(byte_addr + 1u, tmem_word_offset);
}

fn apply_tile_shift(coord: f32, shift: u32) -> f32 {
  if (shift == 0u) {
    return coord;
  }
  if (shift <= 10u) {
    return coord / f32(1u << shift);
  }
  return coord * f32(1u << (16u - shift));
}

fn wrap_tile_coord(raw_in: f32, lo: f32, hi: f32, clamp_en: u32, mirror_en: u32, mask: u32) -> i32 {
  var c = raw_in;
  if (clamp_en != 0u || mask == 0u) {
    c = clamp(c, lo, hi);
  }
  var ti = i32(floor(c - lo));
  if (mask != 0u) {
    let m_bits = min(mask, 10u);
    let wrap_mask = i32((1u << m_bits) - 1u);
    let mirror_bit = i32(1u << m_bits);
    if (mirror_en != 0u && ((ti & mirror_bit) != 0)) {
      ti = (~ti) & wrap_mask;
    } else {
      ti = ti & wrap_mask;
    }
  } else {
    ti = max(0, ti);
  }
  return ti;
}

fn sample_tmem_tile(tile: RdpTile, s_in: f32, t_in: f32, tlut_ia: bool, tmem_word_offset: u32) -> vec4<f32> {
  let s_shifted = apply_tile_shift(s_in, tile.shift_s);
  let t_shifted = apply_tile_shift(t_in, tile.shift_t);
  let si = u32(max(0, wrap_tile_coord(s_shifted, tile.sl, tile.sh, tile.clamp_s, tile.mirror_s, tile.mask_s)));
  let ti = u32(max(0, wrap_tile_coord(t_shifted, tile.tl, tile.th, tile.clamp_t, tile.mirror_t, tile.mask_t)));

  let row_bytes = max(8u, tile.line * 8u);
  let base = (tile.tmem_addr * 8u) + ti * row_bytes;
  // N64 TMEM hardware swaps 32-bit word pairs (^ 4) on odd scanlines (non-TLUT reads).
  let odd_xor = select(0u, 4u, (ti & 1u) != 0u);

  if (tile.fmt == 0u) {
    if (tile.size == 2u) {
      return decode_rgba16(tmem_read_u16_be((base + si * 2u) ^ odd_xor, tmem_word_offset));
    } else if (tile.size == 3u) {
      let addr_lo = ((base + si * 2u) ^ odd_xor) & 2047u;
      let rg = tmem_read_u16_be(addr_lo, tmem_word_offset);
      let ba = tmem_read_u16_be(addr_lo + 2048u, tmem_word_offset);
      return vec4<f32>(
        f32((rg >> 8u) & 255u) / 255.0,
        f32(rg & 255u) / 255.0,
        f32((ba >> 8u) & 255u) / 255.0,
        f32(ba & 255u) / 255.0,
      );
    }
  } else if (tile.fmt == 2u) {
    var ci_idx = 0u;
    if (tile.size == 0u) {
      let b = tmem_read_u8((base + (si >> 1u)) ^ odd_xor, tmem_word_offset);
      let nib = select((b >> 4u) & 15u, b & 15u, (si & 1u) != 0u);
      ci_idx = ((tile.palette & 15u) << 4u) | nib;
    } else {
      ci_idx = tmem_read_u8((base + si) ^ odd_xor, tmem_word_offset);
    }
    let tlut_val = tmem_read_u16_be(2048u + (ci_idx & 255u) * 8u, tmem_word_offset);
    if (tlut_ia) {
      let i_f = f32((tlut_val >> 8u) & 255u) / 255.0;
      let a_f = f32(tlut_val & 255u) / 255.0;
      return vec4<f32>(i_f, i_f, i_f, a_f);
    }
    return decode_rgba16(tlut_val);
  } else if (tile.fmt == 3u) {
    if (tile.size == 0u) {
      let b = tmem_read_u8((base + (si >> 1u)) ^ odd_xor, tmem_word_offset);
      let nib = select((b >> 4u) & 15u, b & 15u, (si & 1u) != 0u);
      let i_f = f32((nib >> 1u) & 7u) / 7.0;
      let a_f = select(0.0, 1.0, (nib & 1u) != 0u);
      return vec4<f32>(i_f, i_f, i_f, a_f);
    } else if (tile.size == 1u) {
      let b = tmem_read_u8((base + si) ^ odd_xor, tmem_word_offset);
      let i_f = f32((b >> 4u) & 15u) / 15.0;
      let a_f = f32(b & 15u) / 15.0;
      return vec4<f32>(i_f, i_f, i_f, a_f);
    } else {
      let w = tmem_read_u16_be((base + si * 2u) ^ odd_xor, tmem_word_offset);
      let i_f = f32((w >> 8u) & 255u) / 255.0;
      let a_f = f32(w & 255u) / 255.0;
      return vec4<f32>(i_f, i_f, i_f, a_f);
    }
  } else if (tile.fmt == 4u) {
    if (tile.size == 0u) {
      let b = tmem_read_u8((base + (si >> 1u)) ^ odd_xor, tmem_word_offset);
      let nib = select((b >> 4u) & 15u, b & 15u, (si & 1u) != 0u);
      let i_f = f32(nib) / 15.0;
      return vec4<f32>(i_f, i_f, i_f, i_f);
    } else {
      let i_f = f32(tmem_read_u8((base + si) ^ odd_xor, tmem_word_offset)) / 255.0;
      return vec4<f32>(i_f, i_f, i_f, i_f);
    }
  }
  return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}

fn cc_rgb_a(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, tex1: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>, noise: f32) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex1.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  if (sel == 7u) { return vec3<f32>(noise); }
  return vec3<f32>(0.0);
}

fn cc_rgb_b(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, tex1: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex1.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  if (sel == 7u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_rgb_c(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, tex1: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>, lod_frac: f32, prim_lod: f32) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex1.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  if (sel == 7u) { return vec3<f32>(comb.a); }
  if (sel == 8u) { return vec3<f32>(tex0.a); }
  if (sel == 9u) { return vec3<f32>(tex1.a); }
  if (sel == 10u) { return vec3<f32>(prim.a); }
  if (sel == 11u) { return vec3<f32>(shade.a); }
  if (sel == 12u) { return vec3<f32>(env.a); }
  if (sel == 13u) { return vec3<f32>(lod_frac); }
  if (sel == 14u) { return vec3<f32>(prim_lod); }
  if (sel == 15u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_rgb_d(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, tex1: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex1.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_alpha_abd(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, tex1: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> f32 {
  if (sel == 0u) { return comb.a; }
  if (sel == 1u) { return tex0.a; }
  if (sel == 2u) { return tex1.a; }
  if (sel == 3u) { return prim.a; }
  if (sel == 4u) { return shade.a; }
  if (sel == 5u) { return env.a; }
  if (sel == 6u) { return 1.0; }
  return 0.0;
}

fn cc_alpha_c(sel: u32, tex0: vec4<f32>, tex1: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>, lod_frac: f32, prim_lod: f32) -> f32 {
  if (sel == 0u) { return lod_frac; }
  if (sel == 1u) { return tex0.a; }
  if (sel == 2u) { return tex1.a; }
  if (sel == 3u) { return prim.a; }
  if (sel == 4u) { return shade.a; }
  if (sel == 5u) { return env.a; }
  if (sel == 6u) { return prim_lod; }
  return 0.0;
}

fn eval_combiner_2cycle(
  combine_hi: u32,
  combine_lo: u32,
  cycle_type: u32,
  tex0: vec4<f32>,
  tex1: vec4<f32>,
  prim: vec4<f32>,
  shade: vec4<f32>,
  env: vec4<f32>,
  lod_frac: f32,
  prim_lod: f32,
  noise: f32,
) -> vec4<f32> {
  let a_rgb0 = (combine_hi >> 20u) & 15u;
  let c_rgb0 = (combine_hi >> 15u) & 31u;
  let a_a0 = (combine_hi >> 12u) & 7u;
  let c_a0 = (combine_hi >> 9u) & 7u;
  let a_rgb1 = (combine_hi >> 5u) & 15u;
  let c_rgb1 = combine_hi & 31u;

  let b_rgb0 = (combine_lo >> 28u) & 15u;
  let b_rgb1 = (combine_lo >> 24u) & 15u;
  let a_a1 = (combine_lo >> 21u) & 7u;
  let c_a1 = (combine_lo >> 18u) & 7u;
  let d_rgb0 = (combine_lo >> 15u) & 7u;
  let b_a0 = (combine_lo >> 12u) & 7u;
  let d_a0 = (combine_lo >> 9u) & 7u;
  let d_rgb1 = (combine_lo >> 6u) & 7u;
  let b_a1 = (combine_lo >> 3u) & 7u;
  let d_a1 = combine_lo & 7u;

  let zero4 = vec4<f32>(0.0);
  if (cycle_type != 1u) {
    // Hardware 1-Cycle mode evaluates Cycle 1 fields directly (COMBINED = 0, TEXEL0 = tex0).
    let rgb1 = (cc_rgb_a(a_rgb1, zero4, tex0, tex1, prim, shade, env, noise) -
      cc_rgb_b(b_rgb1, zero4, tex0, tex1, prim, shade, env)) *
      cc_rgb_c(c_rgb1, zero4, tex0, tex1, prim, shade, env, lod_frac, prim_lod) +
      cc_rgb_d(d_rgb1, zero4, tex0, tex1, prim, shade, env);
    let a1 = (cc_alpha_abd(a_a1, zero4, tex0, tex1, prim, shade, env) -
      cc_alpha_abd(b_a1, zero4, tex0, tex1, prim, shade, env)) *
      cc_alpha_c(c_a1, tex0, tex1, prim, shade, env, lod_frac, prim_lod) +
      cc_alpha_abd(d_a1, zero4, tex0, tex1, prim, shade, env);
    return clamp(vec4<f32>(rgb1, a1), vec4<f32>(0.0), vec4<f32>(1.0));
  }

  let rgb0 = (cc_rgb_a(a_rgb0, zero4, tex0, tex1, prim, shade, env, noise) -
    cc_rgb_b(b_rgb0, zero4, tex0, tex1, prim, shade, env)) *
    cc_rgb_c(c_rgb0, zero4, tex0, tex1, prim, shade, env, lod_frac, prim_lod) +
    cc_rgb_d(d_rgb0, zero4, tex0, tex1, prim, shade, env);
  let a0 = (cc_alpha_abd(a_a0, zero4, tex0, tex1, prim, shade, env) -
    cc_alpha_abd(b_a0, zero4, tex0, tex1, prim, shade, env)) *
    cc_alpha_c(c_a0, tex0, tex1, prim, shade, env, lod_frac, prim_lod) +
    cc_alpha_abd(d_a0, zero4, tex0, tex1, prim, shade, env);
  let comb0 = clamp(vec4<f32>(rgb0, a0), vec4<f32>(0.0), vec4<f32>(1.0));

  let rgb1 = (cc_rgb_a(a_rgb1, comb0, tex1, tex0, prim, shade, env, noise) -
    cc_rgb_b(b_rgb1, comb0, tex1, tex0, prim, shade, env)) *
    cc_rgb_c(c_rgb1, comb0, tex1, tex0, prim, shade, env, lod_frac, prim_lod) +
    cc_rgb_d(d_rgb1, comb0, tex1, tex0, prim, shade, env);
  let a1 = (cc_alpha_abd(a_a1, comb0, tex1, tex0, prim, shade, env) -
    cc_alpha_abd(b_a1, comb0, tex1, tex0, prim, shade, env)) *
    cc_alpha_c(c_a1, tex1, tex0, prim, shade, env, lod_frac, prim_lod) +
    cc_alpha_abd(d_a1, comb0, tex1, tex0, prim, shade, env);
  return clamp(vec4<f32>(rgb1, a1), vec4<f32>(0.0), vec4<f32>(1.0));
}

fn select_blend_p(
  p_sel: u32,
  in_rgb: vec3<f32>,
  mem_rgb: vec3<f32>,
  blend_col: vec4<f32>,
  fog_col: vec4<f32>,
) -> vec3<f32> {
  if (p_sel == 1u) { return mem_rgb; }
  if (p_sel == 2u) { return blend_col.rgb; }
  if (p_sel == 3u) { return fog_col.rgb; }
  return in_rgb;
}

fn eval_blender_cycle(
  p_sel: u32,
  a_sel: u32,
  m_sel: u32,
  b_sel: u32,
  in_rgb: vec3<f32>,
  in_a: f32,
  mem_rgb: vec3<f32>,
  mem_a: f32,
  blend_col: vec4<f32>,
  fog_col: vec4<f32>,
  shade_a: f32,
) -> vec3<f32> {
  let p = select_blend_p(p_sel, in_rgb, mem_rgb, blend_col, fog_col);
  let m = select_blend_p(m_sel, in_rgb, mem_rgb, blend_col, fog_col);

  var a = in_a;
  if (a_sel == 1u) { a = fog_col.a; }
  else if (a_sel == 2u) { a = shade_a; }
  else if (a_sel == 3u) { a = 0.0; }

  var b = 1.0 - a;
  if (b_sel == 1u) { b = mem_a; }
  else if (b_sel == 2u) { b = 1.0; }
  else if (b_sel == 3u) { b = 0.0; }

  let denom = a + b;
  if (denom <= 0.0001) {
    return clamp(p, vec3<f32>(0.0), vec3<f32>(1.0));
  }
  return clamp((p * a + m * b) / denom, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn eval_rdp_blender(
  other_lo: u32,
  cycle_type: u32,
  cc_rgb: vec3<f32>,
  cc_a: f32,
  mem_rgb: vec3<f32>,
  mem_a: f32,
  blend_col: vec4<f32>,
  fog_col: vec4<f32>,
  shade_a: f32,
) -> vec3<f32> {
  let force_blend = (other_lo & 0x4000u) != 0u;
  let p0 = (other_lo >> 30u) & 3u;
  let a0 = (other_lo >> 26u) & 3u;
  let m0 = (other_lo >> 22u) & 3u;
  let b0 = (other_lo >> 18u) & 3u;
  if (cycle_type == 1u) {
    let c0 = eval_blender_cycle(p0, a0, m0, b0, cc_rgb, cc_a, mem_rgb, mem_a, blend_col, fog_col, shade_a);
    let p1 = (other_lo >> 28u) & 3u;
    if (force_blend) {
      let a1 = (other_lo >> 24u) & 3u;
      let m1 = (other_lo >> 20u) & 3u;
      let b1 = (other_lo >> 16u) & 3u;
      return eval_blender_cycle(p1, a1, m1, b1, c0, cc_a, mem_rgb, mem_a, blend_col, fog_col, shade_a);
    }
    return select_blend_p(p1, c0, mem_rgb, blend_col, fog_col);
  }
  if (force_blend) {
    return eval_blender_cycle(p0, a0, m0, b0, cc_rgb, cc_a, mem_rgb, mem_a, blend_col, fog_col, shade_a);
  }
  return select_blend_p(p0, cc_rgb, mem_rgb, blend_col, fog_col);
}

fn sign_extend_14(v: u32) -> i32 {
  let masked = v & 0x3fffu;
  return select(i32(masked), i32(masked) - 16384, (masked & 0x2000u) != 0u);
}

fn sign_extend_16(v: u32) -> i32 {
  let masked = v & 0xffffu;
  return select(i32(masked), i32(masked) - 65536, (masked & 0x8000u) != 0u);
}

fn combine_s16_u16_fixed(int_part: u32, frac_part: u32) -> f32 {
  let raw = (int_part << 16u) | (frac_part & 0xffffu);
  return f32(bitcast<i32>(raw)) / 65536.0;
}

@compute @workgroup_size(8, 8, 1)
fn cs_n64_rdp_lle(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= u_cfg.target_w || gid.y >= u_cfg.target_h) {
    return;
  }
  if (arrayLength(&rdp_stream) < 8u || rdp_stream[0] != RDP1_MAGIC) {
    return;
  }

  let cmd_count = rdp_stream[1];
  let fb_w = max(1u, rdp_stream[2]);
  let fb_h = max(1u, rdp_stream[3]);
  let fb_origin = rdp_stream[4] & 0x00ffffffu;
  let fb_format_size = rdp_stream[5];
  var zb_origin = rdp_stream[6] & 0x00ffffffu;
  let stream_flags = rdp_stream[7];
  let scale = max(1u, min(4u, select(u_cfg.scale, stream_flags & 15u, (stream_flags & 15u) != 0u)));

  let fx = (f32(gid.x) + 0.5) / f32(scale);
  let fy = (f32(gid.y) + 0.5) / f32(scale);
  let native_x = u32(floor(fx));
  let pidx = gid.y * u_cfg.row_stride_px + gid.x;

  var mem_color = unpack_rgba8(rdram_color[pidx]);
  var z_packed = rdram_z[pidx];
  var mem_z: u32 = z_packed & 0x3ffffu;
  var mem_cvg: u32 = (z_packed >> 18u) & 7u;

  var scissor_xl: f32 = 0.0;
  var scissor_yl: f32 = 0.0;
  var scissor_xh: f32 = f32(fb_w);
  var scissor_yh: f32 = f32(fb_h);
  var combine_hi: u32 = 0u;
  var combine_lo: u32 = 0u;
  var other_hi: u32 = 0u;
  var other_lo: u32 = 0u;
  var fill_color_raw: u32 = 0u;
  var prim_color = vec4<f32>(1.0);
  var prim_lod_frac: f32 = 0.0;
  var env_color = vec4<f32>(1.0);
  var fog_color = vec4<f32>(0.0);
  var blend_color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  var prim_z: u32 = 0x3ffffu;
  var color_img_size: u32 = fb_format_size & 3u;
  var color_dram_addr: u32 = fb_origin;
  var color_is_zbuf: bool = false;
  var active_tmem_word_offset: u32 = 0u;

  var tiles: array<RdpTile, 8>;
  for (var t: u32 = 0u; t < 8u; t = t + 1u) {
    tiles[t] = RdpTile(0u, 2u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0, 0.0, 0.0, 0.0);
  }

  let noise_hash = ((gid.x * 374761393u + gid.y * 668265263u) ^ (cmd_count * 1274126177u)) & 255u;
  let noise_f = f32(noise_hash) / 255.0;

  let max_words = (arrayLength(&rdp_stream) - 8u) / 2u;
  let limit = min(cmd_count, max_words);
  var idx: u32 = 0u;

  loop {
    if (idx >= limit) {
      break;
    }
    let hi = rdp_stream[8u + idx * 2u];
    let lo = rdp_stream[8u + idx * 2u + 1u];
    let op = (hi >> 24u) & 0x3fu;

    if (op == 0x00u) {
      if ((hi >> 16u) == 0x0054u && lo == 0x544d454du) {
        let snap_idx = hi & 0xffffu;
        let tmem_len = arrayLength(&tmem);
        let max_snap = select(0u, (tmem_len / 1024u) - 1u, tmem_len >= 1024u);
        active_tmem_word_offset = min(snap_idx, max_snap) * 1024u;
      }
      idx = idx + 1u;
    } else if (op == 0x3eu) {
      zb_origin = lo & 0x00ffffffu;
      color_is_zbuf = (color_dram_addr == zb_origin && zb_origin != 0u && zb_origin != fb_origin);
      idx = idx + 1u;
    } else if (op == 0x3fu) {
      color_img_size = (hi >> 19u) & 3u;
      color_dram_addr = lo & 0x00ffffffu;
      color_is_zbuf = (color_dram_addr == zb_origin && zb_origin != 0u && zb_origin != fb_origin);
      idx = idx + 1u;
    } else if (op == 0x3cu) {
      combine_hi = hi & 0x00ffffffu;
      combine_lo = lo;
      idx = idx + 1u;
    } else if (op == 0x3bu) {
      env_color = unpack_rdp_color_be(lo);
      idx = idx + 1u;
    } else if (op == 0x3au) {
      prim_lod_frac = f32(hi & 255u) / 255.0;
      prim_color = unpack_rdp_color_be(lo);
      idx = idx + 1u;
    } else if (op == 0x39u) {
      blend_color = unpack_rdp_color_be(lo);
      idx = idx + 1u;
    } else if (op == 0x38u) {
      fog_color = unpack_rdp_color_be(lo);
      idx = idx + 1u;
    } else if (op == 0x37u) {
      fill_color_raw = lo;
      idx = idx + 1u;
    } else if (op == 0x2fu) {
      other_hi = hi & 0x00ffffffu;
      other_lo = lo;
      idx = idx + 1u;
    } else if (op == 0x2eu) {
      prim_z = ((lo >> 16u) & 0xffffu) << 2u;
      idx = idx + 1u;
    } else if (op == 0x2du) {
      scissor_xl = f32((hi >> 12u) & 0xfffu) * 0.25;
      scissor_yl = f32(hi & 0xfffu) * 0.25;
      scissor_xh = f32((lo >> 12u) & 0xfffu) * 0.25;
      scissor_yh = f32(lo & 0xfffu) * 0.25;
      idx = idx + 1u;
    } else if (op == 0x35u) {
      let tid = (lo >> 24u) & 7u;
      tiles[tid].fmt = (hi >> 21u) & 7u;
      tiles[tid].size = (hi >> 19u) & 3u;
      tiles[tid].line = (hi >> 9u) & 0x1ffu;
      tiles[tid].tmem_addr = hi & 0x1ffu;
      tiles[tid].palette = (lo >> 20u) & 15u;
      tiles[tid].clamp_t = (lo >> 19u) & 1u;
      tiles[tid].mirror_t = (lo >> 18u) & 1u;
      tiles[tid].mask_t = (lo >> 14u) & 15u;
      tiles[tid].shift_t = (lo >> 10u) & 15u;
      tiles[tid].clamp_s = (lo >> 9u) & 1u;
      tiles[tid].mirror_s = (lo >> 8u) & 1u;
      tiles[tid].mask_s = (lo >> 4u) & 15u;
      tiles[tid].shift_s = lo & 15u;
      idx = idx + 1u;
    } else if (op == 0x32u || op == 0x34u) {
      let tid = (lo >> 24u) & 7u;
      tiles[tid].sl = f32((hi >> 12u) & 0xfffu) * 0.25;
      tiles[tid].tl = f32(hi & 0xfffu) * 0.25;
      tiles[tid].sh = f32((lo >> 12u) & 0xfffu) * 0.25;
      tiles[tid].th = f32(lo & 0xfffu) * 0.25;
      idx = idx + 1u;
    } else if (op == 0x36u) {
      let cycle_type = (other_hi >> 20u) & 3u;
      let xh_raw = f32((hi >> 12u) & 0xfffu) * 0.25;
      let yh_raw = f32(hi & 0xfffu) * 0.25;
      let xl_raw = f32((lo >> 12u) & 0xfffu) * 0.25;
      let yl_raw = f32(lo & 0xfffu) * 0.25;
      let pad_x = select(0.0, 1.0, cycle_type >= 2u);
      let pad_y = select(0.0, 1.0, cycle_type >= 2u);

      if (
        fx >= max(xl_raw, scissor_xl) &&
        fx < min(xh_raw + pad_x, scissor_xh) &&
        fy >= max(yl_raw, scissor_yl) &&
        fy < min(yh_raw + pad_y, scissor_yh)
      ) {
        if (cycle_type == 3u) {
          if (color_is_zbuf) {
            let z16 = select(fill_color_raw & 0xffffu, (fill_color_raw >> 16u) & 0xffffu, (native_x & 1u) == 0u);
            mem_z = decode_z_word(z16);
          } else {
            if (color_img_size == 3u) {
              mem_color = unpack_rdp_color_be(fill_color_raw);
            } else {
              let px16 = select(fill_color_raw & 0xffffu, (fill_color_raw >> 16u) & 0xffffu, (native_x & 1u) == 0u);
              mem_color = decode_rgba16(px16);
            }
            mem_color.a = 1.0;
            mem_cvg = 7u;
          }
        } else {
          let tex_lod_en = (other_hi & 0x10000u) != 0u;
          let lod_frac = select(1.0, 0.0, tex_lod_en);
          let cc = eval_combiner_2cycle(
            combine_hi, combine_lo, cycle_type,
            vec4<f32>(1.0), vec4<f32>(1.0), prim_color, vec4<f32>(1.0), env_color, lod_frac, prim_lod_frac, noise_f,
          );
          let alpha_cmp_en = (other_lo & 1u) != 0u;
          let thresh = select(blend_color.a, noise_f, (other_lo & 2u) != 0u);
          let cvg_x_alpha = (other_lo & 0x1000u) != 0u;
          if ((!alpha_cmp_en || cc.a >= thresh) && (!cvg_x_alpha || cc.a > 0.004)) {
            let out_rgb = eval_rdp_blender(
              other_lo, cycle_type, cc.rgb, cc.a, mem_color.rgb, mem_color.a, blend_color, fog_color, 1.0,
            );
            if (color_is_zbuf) {
              mem_z = decode_z_word(pack_rgba16(vec4<f32>(out_rgb, 1.0)));
            } else {
              mem_color = vec4<f32>(out_rgb, 1.0);
              mem_cvg = 7u;
            }
          }
        }
      }
      idx = idx + 1u;
    } else if (op == 0x24u || op == 0x25u) {
      if (idx + 1u < limit) {
        let hi2 = rdp_stream[8u + (idx + 1u) * 2u];
        let lo2 = rdp_stream[8u + (idx + 1u) * 2u + 1u];
        let cycle_type = (other_hi >> 20u) & 3u;
        let xh_raw = f32((hi >> 12u) & 0xfffu) * 0.25;
        let yh_raw = f32(hi & 0xfffu) * 0.25;
        let tid = (lo >> 24u) & 7u;
        let xl_raw = f32((lo >> 12u) & 0xfffu) * 0.25;
        let yl_raw = f32(lo & 0xfffu) * 0.25;
        let pad = select(0.0, 1.0, cycle_type >= 2u);

        if (
          fx >= max(xl_raw, scissor_xl) &&
          fx < min(xh_raw + pad, scissor_xh) &&
          fy >= max(yl_raw, scissor_yl) &&
          fy < min(yh_raw + pad, scissor_yh)
        ) {
          if (cycle_type == 3u) {
            if (color_is_zbuf) {
              let z16 = select(fill_color_raw & 0xffffu, (fill_color_raw >> 16u) & 0xffffu, (native_x & 1u) == 0u);
              mem_z = decode_z_word(z16);
            } else {
              if (color_img_size == 3u) {
                mem_color = unpack_rdp_color_be(fill_color_raw);
              } else {
                let px16 = select(fill_color_raw & 0xffffu, (fill_color_raw >> 16u) & 0xffffu, (native_x & 1u) == 0u);
                mem_color = decode_rgba16(px16);
              }
              mem_color.a = 1.0;
              mem_cvg = 7u;
            }
          } else {
            let s0 = f32(sign_extend_16((hi2 >> 16u) & 0xffffu)) / 32.0;
            let t0 = f32(sign_extend_16(hi2 & 0xffffu)) / 32.0;
            let dsdx = f32(sign_extend_16((lo2 >> 16u) & 0xffffu)) / 1024.0;
            let dtdy = f32(sign_extend_16(lo2 & 0xffffu)) / 1024.0;
            let dx = fx - xl_raw;
            let dy = fy - yl_raw;
            let s_step = select(dsdx, dsdx * 0.25, cycle_type == 2u);
            let s_coord = select(s0 + dx * s_step, s0 + dy * s_step, op == 0x25u);
            let t_coord = select(t0 + dy * dtdy, t0 + dx * dtdy, op == 0x25u);
            let tlut_ia = ((other_hi >> 14u) & 1u) != 0u;
            let tex0 = sample_tmem_tile(tiles[tid], s_coord, t_coord, tlut_ia, active_tmem_word_offset);
            let tex1 = sample_tmem_tile(tiles[(tid + 1u) & 7u], s_coord, t_coord, tlut_ia, active_tmem_word_offset);

            if (cycle_type == 2u) {
              let alpha_cmp_en = (other_lo & 1u) != 0u;
              let cvg_x_alpha = (other_lo & 0x1000u) != 0u;
              if ((!alpha_cmp_en || tex0.a >= blend_color.a) && (!cvg_x_alpha || tex0.a > 0.004)) {
                if (color_is_zbuf) {
                  mem_z = decode_z_word(pack_rgba16(vec4<f32>(tex0.rgb, 1.0)));
                } else {
                  mem_color = vec4<f32>(tex0.rgb, 1.0);
                  mem_cvg = 7u;
                }
              }
            } else {
              let tex_lod_en = (other_hi & 0x10000u) != 0u;
              let lod_frac = select(1.0, 0.0, tex_lod_en);
              let cc = eval_combiner_2cycle(
                combine_hi, combine_lo, cycle_type,
                tex0, tex1, prim_color, vec4<f32>(1.0), env_color, lod_frac, prim_lod_frac, noise_f,
              );
              let alpha_cmp_en = (other_lo & 1u) != 0u;
              let thresh = select(blend_color.a, noise_f, (other_lo & 2u) != 0u);
              let cvg_x_alpha = (other_lo & 0x1000u) != 0u;
              if ((!alpha_cmp_en || cc.a >= thresh) && (!cvg_x_alpha || cc.a > 0.004)) {
                let out_rgb = eval_rdp_blender(
                  other_lo, cycle_type, cc.rgb, cc.a, mem_color.rgb, mem_color.a, blend_color, fog_color, 1.0,
                );
                if (color_is_zbuf) {
                  mem_z = decode_z_word(pack_rgba16(vec4<f32>(out_rgb, 1.0)));
                } else {
                  mem_color = vec4<f32>(out_rgb, 1.0);
                  mem_cvg = 7u;
                }
              }
            }
          }
        }
      }
      idx = idx + 2u;
    } else if (op >= 0x08u && op <= 0x0fu) {
      let has_shade = (op & 4u) != 0u;
      let has_tex = (op & 2u) != 0u;
      let has_z = (op & 1u) != 0u;
      let word_len = 4u + select(0u, 8u, has_shade) + select(0u, 8u, has_tex) + select(0u, 2u, has_z);

      if (idx + word_len <= limit && fx >= scissor_xl && fx < scissor_xh && fy >= scissor_yl && fy < scissor_yh) {
        let lft = (hi >> 23u) & 1u;
        let tid = (hi >> 16u) & 7u;
        let yl = f32(sign_extend_14(hi & 0x3fffu)) * 0.25;
        let ym = f32(sign_extend_14((lo >> 16u) & 0x3fffu)) * 0.25;
        let yh = f32(sign_extend_14(lo & 0x3fffu)) * 0.25;

        if (fy >= yh && fy < yl) {
          let w1_hi = rdp_stream[8u + (idx + 1u) * 2u];
          let w1_lo = rdp_stream[8u + (idx + 1u) * 2u + 1u];
          let w2_hi = rdp_stream[8u + (idx + 2u) * 2u];
          let w2_lo = rdp_stream[8u + (idx + 2u) * 2u + 1u];
          let w3_hi = rdp_stream[8u + (idx + 3u) * 2u];
          let w3_lo = rdp_stream[8u + (idx + 3u) * 2u + 1u];

          let xl = f32(bitcast<i32>(w1_hi)) / 65536.0;
          let dxldy = f32(bitcast<i32>(w1_lo)) / 65536.0;
          let xh = f32(bitcast<i32>(w2_hi)) / 65536.0;
          let dxhdy = f32(bitcast<i32>(w2_lo)) / 65536.0;
          let xm = f32(bitcast<i32>(w3_hi)) / 65536.0;
          let dxmdy = f32(bitcast<i32>(w3_lo)) / 65536.0;

          let dy_top = fy - yh;
          let dy_mid = fy - ym;
          let x_major = xh + dxhdy * dy_top;
          let x_minor = select(xm + dxmdy * dy_top, xl + dxldy * dy_mid, fy >= ym);
          let x_left = select(x_minor, x_major, lft != 0u);
          let x_right = select(x_major, x_minor, lft != 0u);

          if (fx >= x_left && fx <= x_right) {
            let cycle_type = (other_hi >> 20u) & 3u;
            if (cycle_type == 3u) {
              // Hardware Fill mode writes fill_color directly (even/odd x & 1 halfword for 16-bit).
              if (color_is_zbuf) {
                let z16 = select(fill_color_raw & 0xffffu, (fill_color_raw >> 16u) & 0xffffu, (native_x & 1u) == 0u);
                mem_z = decode_z_word(z16);
              } else {
                if (color_img_size == 3u) {
                  mem_color = unpack_rdp_color_be(fill_color_raw);
                } else {
                  let px16 = select(fill_color_raw & 0xffffu, (fill_color_raw >> 16u) & 0xffffu, (native_x & 1u) == 0u);
                  mem_color = decode_rgba16(px16);
                }
                mem_color.a = 1.0;
                mem_cvg = 7u;
              }
            } else {
              let dx_span = fx - x_major;
              var cursor = idx + 4u;

              var shade = vec4<f32>(1.0);
              if (has_shade) {
                let s0_hi = rdp_stream[8u + cursor * 2u];
                let s0_lo = rdp_stream[8u + cursor * 2u + 1u];
                let s1_hi = rdp_stream[8u + (cursor + 1u) * 2u];
                let s1_lo = rdp_stream[8u + (cursor + 1u) * 2u + 1u];
                let s2_hi = rdp_stream[8u + (cursor + 2u) * 2u];
                let s2_lo = rdp_stream[8u + (cursor + 2u) * 2u + 1u];
                let s3_hi = rdp_stream[8u + (cursor + 3u) * 2u];
                let s3_lo = rdp_stream[8u + (cursor + 3u) * 2u + 1u];
                let s4_hi = rdp_stream[8u + (cursor + 4u) * 2u];
                let s4_lo = rdp_stream[8u + (cursor + 4u) * 2u + 1u];
                let s5_hi = rdp_stream[8u + (cursor + 5u) * 2u];
                let s5_lo = rdp_stream[8u + (cursor + 5u) * 2u + 1u];

                let r0 = combine_s16_u16_fixed((s0_hi >> 16u) & 0xffffu, (s2_hi >> 16u) & 0xffffu);
                let g0 = combine_s16_u16_fixed(s0_hi & 0xffffu, s2_hi & 0xffffu);
                let b0 = combine_s16_u16_fixed((s0_lo >> 16u) & 0xffffu, (s2_lo >> 16u) & 0xffffu);
                let a0 = combine_s16_u16_fixed(s0_lo & 0xffffu, s2_lo & 0xffffu);

                let drdx = combine_s16_u16_fixed((s1_hi >> 16u) & 0xffffu, (s3_hi >> 16u) & 0xffffu);
                let dgdx = combine_s16_u16_fixed(s1_hi & 0xffffu, s3_hi & 0xffffu);
                let dbdx = combine_s16_u16_fixed((s1_lo >> 16u) & 0xffffu, (s3_lo >> 16u) & 0xffffu);
                let dadx = combine_s16_u16_fixed(s1_lo & 0xffffu, s3_lo & 0xffffu);

                let drde = combine_s16_u16_fixed((s4_hi >> 16u) & 0xffffu, (rdp_stream[8u + (cursor + 6u) * 2u] >> 16u) & 0xffffu);
                let dgde = combine_s16_u16_fixed(s4_hi & 0xffffu, rdp_stream[8u + (cursor + 6u) * 2u] & 0xffffu);
                let dbde = combine_s16_u16_fixed((s4_lo >> 16u) & 0xffffu, (rdp_stream[8u + (cursor + 6u) * 2u + 1u] >> 16u) & 0xffffu);
                let dade = combine_s16_u16_fixed(s4_lo & 0xffffu, rdp_stream[8u + (cursor + 6u) * 2u + 1u] & 0xffffu);

                let _keep_dy = f32(s5_hi & 0u) + f32(s5_lo & 0u);
                shade = clamp(
                  vec4<f32>(
                    r0 + drde * dy_top + drdx * dx_span + _keep_dy,
                    g0 + dgde * dy_top + dgdx * dx_span,
                    b0 + dbde * dy_top + dbdx * dx_span,
                    a0 + dade * dy_top + dadx * dx_span,
                  ) / 255.0,
                  vec4<f32>(0.0),
                  vec4<f32>(1.0),
                );
                cursor = cursor + 8u;
              }

              var tex0 = vec4<f32>(1.0);
              var tex1 = vec4<f32>(1.0);
              if (has_tex) {
                let t0_hi = rdp_stream[8u + cursor * 2u];
                let t0_lo = rdp_stream[8u + cursor * 2u + 1u];
                let t1_hi = rdp_stream[8u + (cursor + 1u) * 2u];
                let t1_lo = rdp_stream[8u + (cursor + 1u) * 2u + 1u];
                let t2_hi = rdp_stream[8u + (cursor + 2u) * 2u];
                let t2_lo = rdp_stream[8u + (cursor + 2u) * 2u + 1u];
                let t3_hi = rdp_stream[8u + (cursor + 3u) * 2u];
                let t3_lo = rdp_stream[8u + (cursor + 3u) * 2u + 1u];
                let t4_hi = rdp_stream[8u + (cursor + 4u) * 2u];
                let t4_lo = rdp_stream[8u + (cursor + 4u) * 2u + 1u];
                let t6_hi = rdp_stream[8u + (cursor + 6u) * 2u];
                let t6_lo = rdp_stream[8u + (cursor + 6u) * 2u + 1u];

                let s_base = combine_s16_u16_fixed((t0_hi >> 16u) & 0xffffu, (t2_hi >> 16u) & 0xffffu);
                let t_base = combine_s16_u16_fixed(t0_hi & 0xffffu, t2_hi & 0xffffu);
                let w_base = combine_s16_u16_fixed((t0_lo >> 16u) & 0xffffu, (t2_lo >> 16u) & 0xffffu);

                let dsdx = combine_s16_u16_fixed((t1_hi >> 16u) & 0xffffu, (t3_hi >> 16u) & 0xffffu);
                let dtdx = combine_s16_u16_fixed(t1_hi & 0xffffu, t3_hi & 0xffffu);
                let dwdx = combine_s16_u16_fixed((t1_lo >> 16u) & 0xffffu, (t3_lo >> 16u) & 0xffffu);

                let dsde = combine_s16_u16_fixed((t4_hi >> 16u) & 0xffffu, (t6_hi >> 16u) & 0xffffu);
                let dtde = combine_s16_u16_fixed(t4_hi & 0xffffu, t6_hi & 0xffffu);
                let dwde = combine_s16_u16_fixed((t4_lo >> 16u) & 0xffffu, (t6_lo >> 16u) & 0xffffu);

                let s_raw = s_base + dsde * dy_top + dsdx * dx_span;
                let t_raw = t_base + dtde * dy_top + dtdx * dx_span;
                let w_raw = w_base + dwde * dy_top + dwdx * dx_span;

                let persp_en = ((other_hi >> 19u) & 1u) != 0u;
                var s_tex = s_raw / 32.0;
                var t_tex = t_raw / 32.0;
                if (persp_en && abs(w_raw) > 0.0001) {
                  let inv_w = 32768.0 / w_raw;
                  s_tex = (s_raw * inv_w) / 32.0;
                  t_tex = (t_raw * inv_w) / 32.0;
                }
                let tlut_ia = ((other_hi >> 14u) & 1u) != 0u;
                tex0 = sample_tmem_tile(tiles[tid], s_tex, t_tex, tlut_ia, active_tmem_word_offset);
                tex1 = sample_tmem_tile(tiles[(tid + 1u) & 7u], s_tex, t_tex, tlut_ia, active_tmem_word_offset);
                cursor = cursor + 8u;
              }

              var cur_z: u32 = prim_z;
              let z_source_prim = ((other_lo >> 2u) & 1u) != 0u;
              if (has_z && !z_source_prim) {
                let z0_hi = rdp_stream[8u + cursor * 2u];
                let z0_lo = rdp_stream[8u + cursor * 2u + 1u];
                let z1_hi = rdp_stream[8u + (cursor + 1u) * 2u];
                let z_val = (f32(bitcast<i32>(z0_hi)) + f32(bitcast<i32>(z1_hi)) * dy_top + f32(bitcast<i32>(z0_lo)) * dx_span) / 65536.0;
                cur_z = u32(clamp(z_val * 8.0, 0.0, 262143.0));
              }

              let z_compare_en = ((other_lo >> 4u) & 1u) != 0u;
              let z_update_en = ((other_lo >> 5u) & 1u) != 0u;
              let z_pass = !z_compare_en || (cur_z <= mem_z);

              if (z_pass) {
                let tex_lod_en = (other_hi & 0x10000u) != 0u;
                let lod_frac = select(1.0, 0.0, tex_lod_en);
                let cc = eval_combiner_2cycle(
                  combine_hi, combine_lo, cycle_type,
                  tex0, tex1, prim_color, shade, env_color, lod_frac, prim_lod_frac, noise_f,
                );
                let alpha_cmp_en = (other_lo & 1u) != 0u;
                let thresh = select(blend_color.a, noise_f, (other_lo & 2u) != 0u);
                let cvg_x_alpha = (other_lo & 0x1000u) != 0u;
                let alpha_pass = (!alpha_cmp_en || cc.a >= thresh) && (!cvg_x_alpha || cc.a > 0.004);

                if (alpha_pass) {
                  let out_rgb = eval_rdp_blender(
                    other_lo, cycle_type, cc.rgb, cc.a, mem_color.rgb, mem_color.a, blend_color, fog_color, shade.a,
                  );
                  if (color_is_zbuf) {
                    mem_z = decode_z_word(pack_rgba16(vec4<f32>(out_rgb, 1.0)));
                  } else {
                    mem_color = vec4<f32>(out_rgb, 1.0);
                    if (z_update_en) {
                      mem_z = cur_z;
                    }
                    mem_cvg = min(7u, mem_cvg + u32(clamp(cc.a * 7.0 + 0.5, 1.0, 7.0)));
                  }
                }
              }
            }
          }
        }
      }
      idx = idx + word_len;
    } else {
      idx = idx + 1u;
    }
  }

  rdram_color[pidx] = pack_rgba8(vec4<f32>(mem_color.rgb, 1.0));
  rdram_z[pidx] = (mem_z & 0x3ffffu) | ((mem_cvg & 7u) << 18u);
}
"#;

/// N64 VI AA/Divot (`u_mode & 1u`) + VI Gamma (`u_mode & 2u`) composite WGSL shader,
/// synchronized with `N64_RDP_COMPOSITE_WGSL` in `apps/web/src/renderer/n64-rdp-shaders.ts`.
pub(crate) const N64_RDP_COMPOSITE_WGSL: &str = r#"// SPDX-License-Identifier: MIT
struct WmulUniforms {
  u_resolution: vec2<f32>,
  u_source_size: vec2<f32>,
  u_params: vec4<f32>,
  u_uv_rect: vec4<f32>,
  u_frame: u32,
  u_mode: u32,
  u_lcd_gamma: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> u: WmulUniforms;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
  return out;
}

fn median3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
  return max(min(a, b), min(max(a, b), c));
}

fn apply_vi_gamma(color: vec3<f32>) -> vec3<f32> {
  return pow(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.8));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let uv = mix(u.u_uv_rect.xy, u.u_uv_rect.zw, in.uv);
  let src_dim = max(u.u_source_size, vec2<f32>(1.0, 1.0));
  let step_uv = vec2<f32>(1.0, 1.0) / src_dim;
  let center = textureSample(u_tex, u_sampler, uv).rgb;
  let left = textureSample(u_tex, u_sampler, clamp(uv - vec2<f32>(step_uv.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0))).rgb;
  let right = textureSample(u_tex, u_sampler, clamp(uv + vec2<f32>(step_uv.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0))).rgb;
  let up = textureSample(u_tex, u_sampler, clamp(uv - vec2<f32>(0.0, step_uv.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb;
  let down = textureSample(u_tex, u_sampler, clamp(uv + vec2<f32>(0.0, step_uv.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb;

  var color = center;
  if ((u.u_mode & 1u) != 0u) {
    let divot = median3(left, center, right);
    let aa_avg = (divot * 2.0 + left + right + up + down) / 6.0;
    let edge = length(left - right) + length(up - down);
    let blend_w = clamp(edge * 0.35, 0.0, 0.45);
    color = mix(divot, aa_avg, blend_w);
  }
  if ((u.u_mode & 2u) != 0u) {
    color = apply_vi_gamma(color);
  }
  let _keep = (u.u_resolution.x + u.u_params.x + f32(u.u_frame) + f32(u.u_lcd_gamma)) * 0.0;
  return vec4<f32>(clamp(color + vec3<f32>(_keep), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

#[inline]
fn rd_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
    ])
}

#[inline]
fn rd_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_bits(rd_u32_le(bytes, off))
}

/// Counts drawing opcodes (`FillRectangle`, `TextureRectangle[Flip]`, `Triangles 0x08..=0x0F`)
/// in a validated `"RDP1"` payload so `wgpu` and `SoftwareFallback` report identical `draw_calls`.
pub(crate) fn count_rdp1_draw_calls(rdp1_bytes: &[u8]) -> u32 {
    if !is_valid_rdp1_payload(rdp1_bytes) {
        return 0;
    }
    let cmd_count = rd_u32_le(rdp1_bytes, 4);
    let max_words = ((rdp1_bytes.len() - N64_RDP1_HEADER_BYTES) / 8) as u32;
    let limit = cmd_count.min(max_words);
    let mut draws = 0u32;
    let mut idx = 0u32;
    while idx < limit {
        let off = N64_RDP1_HEADER_BYTES + (idx as usize) * 8;
        let hi = rd_u32_le(rdp1_bytes, off);
        let op = (hi >> 24) & 0x3F;
        match op {
            0x36 => {
                draws += 1;
                idx += 1;
            }
            0x24 | 0x25 => {
                if idx + 1 < limit {
                    draws += 1;
                }
                idx += 2;
            }
            0x08..=0x0F => {
                let word_len = 4
                    + if (op & 4) != 0 { 8 } else { 0 }
                    + if (op & 2) != 0 { 8 } else { 0 }
                    + if (op & 1) != 0 { 2 } else { 0 };
                if idx + word_len <= limit {
                    draws += 1;
                }
                idx += word_len;
            }
            _ => {
                idx += 1;
            }
        }
    }
    draws
}

/// Validates a `SetUniforms(slot = 4)` `"RDP1"` Compute LLE header payload.
#[inline]
pub(crate) fn is_valid_rdp1_payload(data: &[u8]) -> bool {
    if data.len() < N64_RDP1_HEADER_BYTES {
        return false;
    }
    if rd_u32_le(data, 0) != N64_RDP1_MAGIC {
        return false;
    }
    let cmd_count = rd_u32_le(data, 4) as usize;
    let required = N64_RDP1_HEADER_BYTES.saturating_add(cmd_count.saturating_mul(8));
    data.len() >= required
}

/// Builds a default locked 96-byte Uniform Slot 0 buffer for `SHADER_N64_RDP`.
pub(crate) fn default_n64_slot0_bytes(scale: u8, fb_w: u16, fb_h: u16) -> [u8; N64_RDP_UNIFORM_SLOT0_BYTES] {
    let mut out = [0u8; N64_RDP_UNIFORM_SLOT0_BYTES];
    let write_f32 = |dst: &mut [u8], off: usize, v: f32| {
        dst[off..off + 4].copy_from_slice(&v.to_bits().to_le_bytes());
    };
    // prim_color = white, env_color = white
    for off in [0, 4, 8, 12, 16, 20, 24, 28] {
        write_f32(&mut out, off, 1.0);
    }
    // vi_flags = [fb_w, fb_h, 0.0, scale << 8]
    write_f32(&mut out, 80, fb_w as f32);
    write_f32(&mut out, 84, fb_h as f32);
    write_f32(&mut out, 88, 0.0);
    write_f32(&mut out, 92, ((scale.clamp(1, 4) as u32) << 8) as f32);
    out
}

/// Probes a `WGP1` `SHADER_N64_RDP` stream for dynamic native 1× display dimensions
/// from Slot 4 `"RDP1"` `(fb_w, fb_h)` or Slot 0 `vi_flags[0..2]`, defaulting to `(320, 240)`.
pub(crate) fn detect_n64_display_dimensions(cmd_bytes: &[u8]) -> (u16, u16) {
    let mut slot4_dims: Option<(u16, u16)> = None;
    let mut slot0_dims: Option<(u16, u16)> = None;

    for cmd in GpuCommandIter::new(cmd_bytes) {
        if cmd.opcode == GpuCommandOpcode::SetUniforms && cmd.payload.len() >= 8 {
            let slot = rd_u32_le(cmd.payload, 0);
            let data_len = rd_u32_le(cmd.payload, 4) as usize;
            let data = &cmd.payload[8..cmd.payload.len().min(8 + data_len)];
            if slot == N64_RDP_LLE_SLOT && is_valid_rdp1_payload(data) && slot4_dims.is_none() {
                let w = rd_u32_le(data, 8);
                let h = rd_u32_le(data, 12);
                if (N64_RDP_MIN_WIDTH..=N64_RDP_MAX_WIDTH).contains(&w)
                    && (N64_RDP_MIN_HEIGHT..=N64_RDP_MAX_HEIGHT).contains(&h)
                {
                    slot4_dims = Some((w as u16, h as u16));
                }
            } else if slot == 0 && data.len() >= N64_RDP_UNIFORM_SLOT0_BYTES && slot0_dims.is_none()
            {
                let wf = rd_f32_le(data, 80).round();
                let hf = rd_f32_le(data, 84).round();
                if wf.is_finite() && hf.is_finite() && wf >= 0.0 && hf >= 0.0 {
                    let w = wf as u32;
                    let h = hf as u32;
                    if (N64_RDP_MIN_WIDTH..=N64_RDP_MAX_WIDTH).contains(&w)
                        && (N64_RDP_MIN_HEIGHT..=N64_RDP_MAX_HEIGHT).contains(&h)
                    {
                        slot0_dims = Some((w as u16, h as u16));
                    }
                }
            }
        }
    }

    slot4_dims
        .or(slot0_dims)
        .unwrap_or((N64_RDP_BASE_WIDTH, N64_RDP_BASE_HEIGHT))
}

/// Pre-scanned N64 RDP stream metadata extracted in a single pass.
pub(crate) struct N64StreamProbe<'a> {
    pub bind_flags: u16,
    pub rdp1_bytes: Option<&'a [u8]>,
    pub tmem_bytes: Option<&'a [u8]>,
    pub clear_rgba: u32,
    pub clear_depth: f32,
    pub total_commands: u32,
    pub total_passes: u32,
}

pub(crate) fn probe_n64_stream(cmd_bytes: &[u8]) -> N64StreamProbe<'_> {
    let mut bind_flags = 0u16;
    let mut rdp1_bytes: Option<&[u8]> = None;
    let mut tmem_bytes: Option<&[u8]> = None;
    let mut clear_rgba = 0xFF00_0000u32;
    let mut clear_depth = 1.0f32;
    let mut saw_begin_pass = false;
    let mut total_commands = 0u32;
    let mut total_passes = 0u32;

    for cmd in GpuCommandIter::new(cmd_bytes) {
        total_commands += 1;
        match cmd.opcode {
            GpuCommandOpcode::BeginPass => {
                total_passes += 1;
                if !saw_begin_pass && cmd.payload.len() >= 16 {
                    clear_rgba = rd_u32_le(cmd.payload, 8);
                    clear_depth = rd_f32_le(cmd.payload, 12).clamp(0.0, 1.0);
                    saw_begin_pass = true;
                }
            }
            GpuCommandOpcode::BindPipeline if cmd.payload.len() >= 2 => {
                let raw = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                if ShaderPipelineId::from_u16(raw) == Some(ShaderPipelineId::N64Rdp) {
                    bind_flags = if cmd.payload.len() >= 4 {
                        u16::from_le_bytes([cmd.payload[2], cmd.payload[3]])
                    } else {
                        cmd.flags
                    };
                }
            }
            GpuCommandOpcode::SetUniforms if cmd.payload.len() >= 8 => {
                let slot = rd_u32_le(cmd.payload, 0);
                let data_len = rd_u32_le(cmd.payload, 4) as usize;
                let data = &cmd.payload[8..cmd.payload.len().min(8 + data_len)];
                if slot == N64_RDP_LLE_SLOT && is_valid_rdp1_payload(data) {
                    rdp1_bytes = Some(data);
                } else if slot == N64_RDP_TMEM_SLOT && data.len() >= N64_RDP_TMEM_BYTES {
                    let usable = (data.len() / N64_RDP_TMEM_BYTES) * N64_RDP_TMEM_BYTES;
                    tmem_bytes = Some(&data[..usable]);
                }
            }
            _ => {}
        }
    }

    N64StreamProbe {
        bind_flags,
        rdp1_bytes,
        tmem_bytes,
        clear_rgba,
        clear_depth,
        total_commands,
        total_passes,
    }
}

/// Computes VI composite mode bits (`bit 0 = VI AA/divot`, `bit 1 = VI gamma`) from `BindPipeline` flags.
#[inline]
pub(crate) fn n64_vi_mode_from_flags(bind_flags: u16) -> u32 {
    let mut mode = 0u32;
    if (bind_flags & N64_PIPELINE_FLAG_VI_AA_DIVOT) != 0 {
        mode |= 1;
    }
    if (bind_flags & N64_PIPELINE_FLAG_VI_GAMMA) != 0 {
        mode |= 2;
    }
    mode
}

/// Deterministic CPU VI AA/divot (`vi_mode & 1`) + VI gamma (`vi_mode & 2`) post-filter
/// matching `N64_RDP_COMPOSITE_WGSL`.
pub(crate) fn apply_n64_vi_post(rgba: &mut [u8], width: u16, height: u16, vi_mode: u32) {
    if vi_mode == 0 || width == 0 || height == 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if rgba.len() < w * h * 4 {
        return;
    }

    let src = rgba.to_vec();
    let sample_rgb = |x: usize, y: usize| -> [f32; 3] {
        let off = (y * w + x) * 4;
        [
            src[off] as f32 / 255.0,
            src[off + 1] as f32 / 255.0,
            src[off + 2] as f32 / 255.0,
        ]
    };
    let median3 = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> [f32; 3] {
        [
            a[0].min(b[0]).max(a[0].max(b[0]).min(c[0])),
            a[1].min(b[1]).max(a[1].max(b[1]).min(c[1])),
            a[2].min(b[2]).max(a[2].max(b[2]).min(c[2])),
        ]
    };
    let diff_len = |a: [f32; 3], b: [f32; 3]| -> f32 {
        let d0 = a[0] - b[0];
        let d1 = a[1] - b[1];
        let d2 = a[2] - b[2];
        (d0 * d0 + d1 * d1 + d2 * d2).sqrt()
    };

    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let center = sample_rgb(x, y);
            let mut color = center;

            if (vi_mode & 1) != 0 {
                let left = sample_rgb(xm, y);
                let right = sample_rgb(xp, y);
                let up = sample_rgb(x, ym);
                let down = sample_rgb(x, yp);
                let divot = median3(left, center, right);
                let aa_avg = [
                    (divot[0] * 2.0 + left[0] + right[0] + up[0] + down[0]) / 6.0,
                    (divot[1] * 2.0 + left[1] + right[1] + up[1] + down[1]) / 6.0,
                    (divot[2] * 2.0 + left[2] + right[2] + up[2] + down[2]) / 6.0,
                ];
                let edge = diff_len(left, right) + diff_len(up, down);
                let blend_w = (edge * 0.35).clamp(0.0, 0.45);
                color = [
                    divot[0] + (aa_avg[0] - divot[0]) * blend_w,
                    divot[1] + (aa_avg[1] - divot[1]) * blend_w,
                    divot[2] + (aa_avg[2] - divot[2]) * blend_w,
                ];
            }

            if (vi_mode & 2) != 0 {
                color = [
                    color[0].clamp(0.0, 1.0).powf(0.8),
                    color[1].clamp(0.0, 1.0).powf(0.8),
                    color[2].clamp(0.0, 1.0).powf(0.8),
                ];
            }

            let off = (y * w + x) * 4;
            rgba[off] = (color[0].clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
            rgba[off + 1] = (color[1].clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
            rgba[off + 2] = (color[2].clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
            rgba[off + 3] = 255;
        }
    }
}

// ============================================================================
// Deterministic CPU Reference Compute LLE ("RDP1") Rasterizer
// Matches `N64_RDP_LLE_COMPUTE_WGSL` (2-cycle combiner, TMEM odd-row ^ 4 swap
// + unswapped TLUT at 2048 + idx*8, Z z_val*8.0, 1/2-cycle blender, 1x..4x).
// ============================================================================

#[derive(Copy, Clone, Debug)]
struct SwRdpTile {
    fmt: u32,
    size: u32,
    line: u32,
    tmem_addr: u32,
    palette: u32,
    clamp_t: u32,
    mirror_t: u32,
    mask_t: u32,
    shift_t: u32,
    clamp_s: u32,
    mirror_s: u32,
    mask_s: u32,
    shift_s: u32,
    sl: f32,
    tl: f32,
    sh: f32,
    th: f32,
}

impl Default for SwRdpTile {
    fn default() -> Self {
        Self {
            fmt: 0,
            size: 2,
            line: 1,
            tmem_addr: 0,
            palette: 0,
            clamp_t: 0,
            mirror_t: 0,
            mask_t: 0,
            shift_t: 0,
            clamp_s: 0,
            mirror_s: 0,
            mask_s: 0,
            shift_s: 0,
            sl: 0.0,
            tl: 0.0,
            sh: 0.0,
            th: 0.0,
        }
    }
}

#[inline]
fn sw_unpack_rgba8(c: u32) -> [f32; 4] {
    [
        (c & 255) as f32 / 255.0,
        ((c >> 8) & 255) as f32 / 255.0,
        ((c >> 16) & 255) as f32 / 255.0,
        ((c >> 24) & 255) as f32 / 255.0,
    ]
}

#[inline]
fn sw_pack_rgba8(c: [f32; 4]) -> u32 {
    let r = ((c[0].clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u32) & 255;
    let g = ((c[1].clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u32) & 255;
    let b = ((c[2].clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u32) & 255;
    let a = ((c[3].clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u32) & 255;
    r | (g << 8) | (b << 16) | (a << 24)
}

#[inline]
fn sw_unpack_rdp_color_be(word: u32) -> [f32; 4] {
    [
        ((word >> 24) & 255) as f32 / 255.0,
        ((word >> 16) & 255) as f32 / 255.0,
        ((word >> 8) & 255) as f32 / 255.0,
        (word & 255) as f32 / 255.0,
    ]
}

#[inline]
fn sw_decode_rgba16(px: u32) -> [f32; 4] {
    [
        ((px >> 11) & 31) as f32 / 31.0,
        ((px >> 6) & 31) as f32 / 31.0,
        ((px >> 1) & 31) as f32 / 31.0,
        if (px & 1) != 0 { 1.0 } else { 0.0 },
    ]
}

#[inline]
fn sw_pack_rgba16(c: [f32; 4]) -> u32 {
    let r5 = ((c[0].clamp(0.0, 1.0) * 31.0 + 0.5).floor() as u32) & 31;
    let g5 = ((c[1].clamp(0.0, 1.0) * 31.0 + 0.5).floor() as u32) & 31;
    let b5 = ((c[2].clamp(0.0, 1.0) * 31.0 + 0.5).floor() as u32) & 31;
    let a1 = if c[3] >= 0.5 { 1 } else { 0 };
    (r5 << 11) | (g5 << 6) | (b5 << 1) | a1
}

#[inline]
fn sw_decode_z_word(raw16: u32) -> u32 {
    const Z_BASE: [u32; 8] = [
        0x0_0000, 0x2_0000, 0x3_0000, 0x3_8000, 0x3_C000, 0x3_E000, 0x3_F000, 0x3_F800,
    ];
    const Z_SHIFT: [u32; 8] = [6, 5, 4, 3, 2, 1, 0, 0];
    let z14 = (raw16 >> 2) & 0x3FFF;
    let exp = ((z14 >> 11) & 7) as usize;
    let mant = z14 & 0x7FF;
    (Z_BASE[exp] + (mant << Z_SHIFT[exp])).min(0x3_FFFF)
}

#[inline]
fn sw_tmem_read_u8(tmem: &[u8], byte_addr: u32, tmem_word_offset: u32) -> u32 {
    let a = byte_addr & 4095;
    let off = (tmem_word_offset as usize)
        .saturating_mul(4)
        .saturating_add(a as usize);
    tmem.get(off).copied().unwrap_or(0) as u32
}

#[inline]
fn sw_tmem_read_u16_be(tmem: &[u8], byte_addr: u32, tmem_word_offset: u32) -> u32 {
    (sw_tmem_read_u8(tmem, byte_addr, tmem_word_offset) << 8)
        | sw_tmem_read_u8(tmem, byte_addr.wrapping_add(1), tmem_word_offset)
}

#[inline]
fn sw_apply_tile_shift(coord: f32, shift: u32) -> f32 {
    if shift == 0 {
        coord
    } else if shift <= 10 {
        coord / (1u32 << shift) as f32
    } else {
        coord * (1u32 << (16 - shift)) as f32
    }
}

#[inline]
fn sw_wrap_tile_coord(
    raw_in: f32,
    lo: f32,
    hi: f32,
    clamp_en: u32,
    mirror_en: u32,
    mask: u32,
) -> i32 {
    let mut c = raw_in;
    if clamp_en != 0 || mask == 0 {
        c = c.clamp(lo, hi);
    }
    let mut ti = (c - lo).floor() as i32;
    if mask != 0 {
        let m_bits = mask.min(10);
        let wrap_mask = ((1u32 << m_bits) - 1) as i32;
        let mirror_bit = (1u32 << m_bits) as i32;
        if mirror_en != 0 && (ti & mirror_bit) != 0 {
            ti = (!ti) & wrap_mask;
        } else {
            ti &= wrap_mask;
        }
    } else {
        ti = ti.max(0);
    }
    ti
}

fn sw_sample_tmem_tile(
    tmem: &[u8],
    tile: &SwRdpTile,
    s_in: f32,
    t_in: f32,
    tlut_ia: bool,
    tmem_word_offset: u32,
) -> [f32; 4] {
    let s_shifted = sw_apply_tile_shift(s_in, tile.shift_s);
    let t_shifted = sw_apply_tile_shift(t_in, tile.shift_t);
    let si = sw_wrap_tile_coord(
        s_shifted,
        tile.sl,
        tile.sh,
        tile.clamp_s,
        tile.mirror_s,
        tile.mask_s,
    )
    .max(0) as u32;
    let ti = sw_wrap_tile_coord(
        t_shifted,
        tile.tl,
        tile.th,
        tile.clamp_t,
        tile.mirror_t,
        tile.mask_t,
    )
    .max(0) as u32;

    let row_bytes = (tile.line * 8).max(8);
    let base = tile.tmem_addr * 8 + ti * row_bytes;
    // Hardware N64 TMEM odd-row 32-bit word-pair swap (^ 4) on non-TLUT reads.
    let odd_xor = if (ti & 1) != 0 { 4u32 } else { 0u32 };

    match tile.fmt {
        0 => {
            if tile.size == 2 {
                sw_decode_rgba16(sw_tmem_read_u16_be(
                    tmem,
                    (base + si * 2) ^ odd_xor,
                    tmem_word_offset,
                ))
            } else if tile.size == 3 {
                let addr_lo = ((base + si * 2) ^ odd_xor) & 2047;
                let rg = sw_tmem_read_u16_be(tmem, addr_lo, tmem_word_offset);
                let ba = sw_tmem_read_u16_be(tmem, addr_lo + 2048, tmem_word_offset);
                [
                    ((rg >> 8) & 255) as f32 / 255.0,
                    (rg & 255) as f32 / 255.0,
                    ((ba >> 8) & 255) as f32 / 255.0,
                    (ba & 255) as f32 / 255.0,
                ]
            } else {
                [1.0, 1.0, 1.0, 1.0]
            }
        }
        2 => {
            let ci_idx = if tile.size == 0 {
                let b = sw_tmem_read_u8(tmem, (base + (si >> 1)) ^ odd_xor, tmem_word_offset);
                let nib = if (si & 1) != 0 {
                    b & 15
                } else {
                    (b >> 4) & 15
                };
                ((tile.palette & 15) << 4) | nib
            } else {
                sw_tmem_read_u8(tmem, (base + si) ^ odd_xor, tmem_word_offset)
            };
            // Upper-TMEM TLUT bank (2048 + idx * 8) stays unswapped.
            let tlut_val = sw_tmem_read_u16_be(tmem, 2048 + (ci_idx & 255) * 8, tmem_word_offset);
            if tlut_ia {
                let i_f = ((tlut_val >> 8) & 255) as f32 / 255.0;
                let a_f = (tlut_val & 255) as f32 / 255.0;
                [i_f, i_f, i_f, a_f]
            } else {
                sw_decode_rgba16(tlut_val)
            }
        }
        3 => {
            if tile.size == 0 {
                let b = sw_tmem_read_u8(tmem, (base + (si >> 1)) ^ odd_xor, tmem_word_offset);
                let nib = if (si & 1) != 0 {
                    b & 15
                } else {
                    (b >> 4) & 15
                };
                let i_f = ((nib >> 1) & 7) as f32 / 7.0;
                let a_f = if (nib & 1) != 0 { 1.0 } else { 0.0 };
                [i_f, i_f, i_f, a_f]
            } else if tile.size == 1 {
                let b = sw_tmem_read_u8(tmem, (base + si) ^ odd_xor, tmem_word_offset);
                let i_f = ((b >> 4) & 15) as f32 / 15.0;
                let a_f = (b & 15) as f32 / 15.0;
                [i_f, i_f, i_f, a_f]
            } else {
                let w = sw_tmem_read_u16_be(tmem, (base + si * 2) ^ odd_xor, tmem_word_offset);
                let i_f = ((w >> 8) & 255) as f32 / 255.0;
                let a_f = (w & 255) as f32 / 255.0;
                [i_f, i_f, i_f, a_f]
            }
        }
        4 => {
            if tile.size == 0 {
                let b = sw_tmem_read_u8(tmem, (base + (si >> 1)) ^ odd_xor, tmem_word_offset);
                let nib = if (si & 1) != 0 {
                    b & 15
                } else {
                    (b >> 4) & 15
                };
                let i_f = nib as f32 / 15.0;
                [i_f, i_f, i_f, i_f]
            } else {
                let i_f =
                    sw_tmem_read_u8(tmem, (base + si) ^ odd_xor, tmem_word_offset) as f32 / 255.0;
                [i_f, i_f, i_f, i_f]
            }
        }
        _ => [1.0, 1.0, 1.0, 1.0],
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn cc_rgb_a(
    sel: u32,
    comb: [f32; 4],
    tex0: [f32; 4],
    tex1: [f32; 4],
    prim: [f32; 4],
    shade: [f32; 4],
    env: [f32; 4],
    noise: f32,
) -> [f32; 3] {
    match sel {
        0 => [comb[0], comb[1], comb[2]],
        1 => [tex0[0], tex0[1], tex0[2]],
        2 => [tex1[0], tex1[1], tex1[2]],
        3 => [prim[0], prim[1], prim[2]],
        4 => [shade[0], shade[1], shade[2]],
        5 => [env[0], env[1], env[2]],
        6 => [1.0, 1.0, 1.0],
        7 => [noise, noise, noise],
        _ => [0.0, 0.0, 0.0],
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn cc_rgb_b(
    sel: u32,
    comb: [f32; 4],
    tex0: [f32; 4],
    tex1: [f32; 4],
    prim: [f32; 4],
    shade: [f32; 4],
    env: [f32; 4],
) -> [f32; 3] {
    match sel {
        0 => [comb[0], comb[1], comb[2]],
        1 => [tex0[0], tex0[1], tex0[2]],
        2 => [tex1[0], tex1[1], tex1[2]],
        3 => [prim[0], prim[1], prim[2]],
        4 => [shade[0], shade[1], shade[2]],
        5 => [env[0], env[1], env[2]],
        6 | 7 => [1.0, 1.0, 1.0],
        _ => [0.0, 0.0, 0.0],
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn cc_rgb_c(
    sel: u32,
    comb: [f32; 4],
    tex0: [f32; 4],
    tex1: [f32; 4],
    prim: [f32; 4],
    shade: [f32; 4],
    env: [f32; 4],
    lod_frac: f32,
    prim_lod: f32,
) -> [f32; 3] {
    match sel {
        0 => [comb[0], comb[1], comb[2]],
        1 => [tex0[0], tex0[1], tex0[2]],
        2 => [tex1[0], tex1[1], tex1[2]],
        3 => [prim[0], prim[1], prim[2]],
        4 => [shade[0], shade[1], shade[2]],
        5 => [env[0], env[1], env[2]],
        6 | 15 => [1.0, 1.0, 1.0],
        7 => [comb[3]; 3],
        8 => [tex0[3]; 3],
        9 => [tex1[3]; 3],
        10 => [prim[3]; 3],
        11 => [shade[3]; 3],
        12 => [env[3]; 3],
        13 => [lod_frac; 3],
        14 => [prim_lod; 3],
        _ => [0.0, 0.0, 0.0],
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn cc_rgb_d(
    sel: u32,
    comb: [f32; 4],
    tex0: [f32; 4],
    tex1: [f32; 4],
    prim: [f32; 4],
    shade: [f32; 4],
    env: [f32; 4],
) -> [f32; 3] {
    match sel {
        0 => [comb[0], comb[1], comb[2]],
        1 => [tex0[0], tex0[1], tex0[2]],
        2 => [tex1[0], tex1[1], tex1[2]],
        3 => [prim[0], prim[1], prim[2]],
        4 => [shade[0], shade[1], shade[2]],
        5 => [env[0], env[1], env[2]],
        6 => [1.0, 1.0, 1.0],
        _ => [0.0, 0.0, 0.0],
    }
}

#[inline]
fn cc_alpha_abd(
    sel: u32,
    comb: [f32; 4],
    tex0: [f32; 4],
    tex1: [f32; 4],
    prim: [f32; 4],
    shade: [f32; 4],
    env: [f32; 4],
) -> f32 {
    match sel {
        0 => comb[3],
        1 => tex0[3],
        2 => tex1[3],
        3 => prim[3],
        4 => shade[3],
        5 => env[3],
        6 => 1.0,
        _ => 0.0,
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn cc_alpha_c(
    sel: u32,
    tex0: [f32; 4],
    tex1: [f32; 4],
    prim: [f32; 4],
    shade: [f32; 4],
    env: [f32; 4],
    lod_frac: f32,
    prim_lod: f32,
) -> f32 {
    match sel {
        0 => lod_frac,
        1 => tex0[3],
        2 => tex1[3],
        3 => prim[3],
        4 => shade[3],
        5 => env[3],
        6 => prim_lod,
        _ => 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_combiner_2cycle(
    combine_hi: u32,
    combine_lo: u32,
    cycle_type: u32,
    tex0: [f32; 4],
    tex1: [f32; 4],
    prim: [f32; 4],
    shade: [f32; 4],
    env: [f32; 4],
    lod_frac: f32,
    prim_lod: f32,
    noise: f32,
) -> [f32; 4] {
    let a_rgb0 = (combine_hi >> 20) & 15;
    let c_rgb0 = (combine_hi >> 15) & 31;
    let a_a0 = (combine_hi >> 12) & 7;
    let c_a0 = (combine_hi >> 9) & 7;
    let a_rgb1 = (combine_hi >> 5) & 15;
    let c_rgb1 = combine_hi & 31;

    let b_rgb0 = (combine_lo >> 28) & 15;
    let b_rgb1 = (combine_lo >> 24) & 15;
    let a_a1 = (combine_lo >> 21) & 7;
    let c_a1 = (combine_lo >> 18) & 7;
    let d_rgb0 = (combine_lo >> 15) & 7;
    let b_a0 = (combine_lo >> 12) & 7;
    let d_a0 = (combine_lo >> 9) & 7;
    let d_rgb1 = (combine_lo >> 6) & 7;
    let b_a1 = (combine_lo >> 3) & 7;
    let d_a1 = combine_lo & 7;

    let z4 = [0.0; 4];
    if cycle_type != 1 {
        // Hardware 1-Cycle mode evaluates Cycle 1 fields directly (COMBINED = 0, TEXEL0 = tex0).
        let a1_rgb = cc_rgb_a(a_rgb1, z4, tex0, tex1, prim, shade, env, noise);
        let b1_rgb = cc_rgb_b(b_rgb1, z4, tex0, tex1, prim, shade, env);
        let c1_rgb = cc_rgb_c(c_rgb1, z4, tex0, tex1, prim, shade, env, lod_frac, prim_lod);
        let d1_rgb = cc_rgb_d(d_rgb1, z4, tex0, tex1, prim, shade, env);
        let a1 = (cc_alpha_abd(a_a1, z4, tex0, tex1, prim, shade, env)
            - cc_alpha_abd(b_a1, z4, tex0, tex1, prim, shade, env))
            * cc_alpha_c(c_a1, tex0, tex1, prim, shade, env, lod_frac, prim_lod)
            + cc_alpha_abd(d_a1, z4, tex0, tex1, prim, shade, env);
        return [
            ((a1_rgb[0] - b1_rgb[0]) * c1_rgb[0] + d1_rgb[0]).clamp(0.0, 1.0),
            ((a1_rgb[1] - b1_rgb[1]) * c1_rgb[1] + d1_rgb[1]).clamp(0.0, 1.0),
            ((a1_rgb[2] - b1_rgb[2]) * c1_rgb[2] + d1_rgb[2]).clamp(0.0, 1.0),
            a1.clamp(0.0, 1.0),
        ];
    }

    let a0_rgb = cc_rgb_a(a_rgb0, z4, tex0, tex1, prim, shade, env, noise);
    let b0_rgb = cc_rgb_b(b_rgb0, z4, tex0, tex1, prim, shade, env);
    let c0_rgb = cc_rgb_c(c_rgb0, z4, tex0, tex1, prim, shade, env, lod_frac, prim_lod);
    let d0_rgb = cc_rgb_d(d_rgb0, z4, tex0, tex1, prim, shade, env);
    let a0 = (cc_alpha_abd(a_a0, z4, tex0, tex1, prim, shade, env)
        - cc_alpha_abd(b_a0, z4, tex0, tex1, prim, shade, env))
        * cc_alpha_c(c_a0, tex0, tex1, prim, shade, env, lod_frac, prim_lod)
        + cc_alpha_abd(d_a0, z4, tex0, tex1, prim, shade, env);
    let comb0 = [
        ((a0_rgb[0] - b0_rgb[0]) * c0_rgb[0] + d0_rgb[0]).clamp(0.0, 1.0),
        ((a0_rgb[1] - b0_rgb[1]) * c0_rgb[1] + d0_rgb[1]).clamp(0.0, 1.0),
        ((a0_rgb[2] - b0_rgb[2]) * c0_rgb[2] + d0_rgb[2]).clamp(0.0, 1.0),
        a0.clamp(0.0, 1.0),
    ];

    let a1_rgb = cc_rgb_a(a_rgb1, comb0, tex1, tex0, prim, shade, env, noise);
    let b1_rgb = cc_rgb_b(b_rgb1, comb0, tex1, tex0, prim, shade, env);
    let c1_rgb = cc_rgb_c(
        c_rgb1, comb0, tex1, tex0, prim, shade, env, lod_frac, prim_lod,
    );
    let d1_rgb = cc_rgb_d(d_rgb1, comb0, tex1, tex0, prim, shade, env);
    let a1 = (cc_alpha_abd(a_a1, comb0, tex1, tex0, prim, shade, env)
        - cc_alpha_abd(b_a1, comb0, tex1, tex0, prim, shade, env))
        * cc_alpha_c(c_a1, tex1, tex0, prim, shade, env, lod_frac, prim_lod)
        + cc_alpha_abd(d_a1, comb0, tex1, tex0, prim, shade, env);
    [
        ((a1_rgb[0] - b1_rgb[0]) * c1_rgb[0] + d1_rgb[0]).clamp(0.0, 1.0),
        ((a1_rgb[1] - b1_rgb[1]) * c1_rgb[1] + d1_rgb[1]).clamp(0.0, 1.0),
        ((a1_rgb[2] - b1_rgb[2]) * c1_rgb[2] + d1_rgb[2]).clamp(0.0, 1.0),
        a1.clamp(0.0, 1.0),
    ]
}

#[inline]
fn sw_select_blend_p(
    p_sel: u32,
    in_rgb: [f32; 3],
    mem_rgb: [f32; 3],
    blend_col: [f32; 4],
    fog_col: [f32; 4],
) -> [f32; 3] {
    match p_sel {
        1 => mem_rgb,
        2 => [blend_col[0], blend_col[1], blend_col[2]],
        3 => [fog_col[0], fog_col[1], fog_col[2]],
        _ => in_rgb,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_blender_cycle(
    p_sel: u32,
    a_sel: u32,
    m_sel: u32,
    b_sel: u32,
    in_rgb: [f32; 3],
    in_a: f32,
    mem_rgb: [f32; 3],
    mem_a: f32,
    blend_col: [f32; 4],
    fog_col: [f32; 4],
    shade_a: f32,
) -> [f32; 3] {
    let p = sw_select_blend_p(p_sel, in_rgb, mem_rgb, blend_col, fog_col);
    let m = sw_select_blend_p(m_sel, in_rgb, mem_rgb, blend_col, fog_col);
    let a = match a_sel {
        1 => fog_col[3],
        2 => shade_a,
        3 => 0.0,
        _ => in_a,
    };
    let b = match b_sel {
        1 => mem_a,
        2 => 1.0,
        3 => 0.0,
        _ => 1.0 - a,
    };
    let denom = a + b;
    if denom <= 0.0001 {
        return [
            p[0].clamp(0.0, 1.0),
            p[1].clamp(0.0, 1.0),
            p[2].clamp(0.0, 1.0),
        ];
    }
    [
        ((p[0] * a + m[0] * b) / denom).clamp(0.0, 1.0),
        ((p[1] * a + m[1] * b) / denom).clamp(0.0, 1.0),
        ((p[2] * a + m[2] * b) / denom).clamp(0.0, 1.0),
    ]
}

#[allow(clippy::too_many_arguments)]
fn sw_eval_rdp_blender(
    other_lo: u32,
    cycle_type: u32,
    cc_rgb: [f32; 3],
    cc_a: f32,
    mem_rgb: [f32; 3],
    mem_a: f32,
    blend_col: [f32; 4],
    fog_col: [f32; 4],
    shade_a: f32,
) -> [f32; 3] {
    let force_blend = (other_lo & 0x4000) != 0;
    let p0 = (other_lo >> 30) & 3;
    let a0 = (other_lo >> 26) & 3;
    let m0 = (other_lo >> 22) & 3;
    let b0 = (other_lo >> 18) & 3;
    if cycle_type == 1 {
        let c0 = eval_blender_cycle(
            p0, a0, m0, b0, cc_rgb, cc_a, mem_rgb, mem_a, blend_col, fog_col, shade_a,
        );
        let p1 = (other_lo >> 28) & 3;
        if force_blend {
            let a1 = (other_lo >> 24) & 3;
            let m1 = (other_lo >> 20) & 3;
            let b1 = (other_lo >> 16) & 3;
            return eval_blender_cycle(
                p1, a1, m1, b1, c0, cc_a, mem_rgb, mem_a, blend_col, fog_col, shade_a,
            );
        }
        return sw_select_blend_p(p1, c0, mem_rgb, blend_col, fog_col);
    }
    if force_blend {
        return eval_blender_cycle(
            p0, a0, m0, b0, cc_rgb, cc_a, mem_rgb, mem_a, blend_col, fog_col, shade_a,
        );
    }
    sw_select_blend_p(p0, cc_rgb, mem_rgb, blend_col, fog_col)
}

#[inline]
fn sign_extend_14(v: u32) -> i32 {
    let masked = (v & 0x3FFF) as i32;
    if (masked & 0x2000) != 0 {
        masked - 16384
    } else {
        masked
    }
}

#[inline]
fn sign_extend_16(v: u32) -> i32 {
    let masked = (v & 0xFFFF) as i32;
    if (masked & 0x8000) != 0 {
        masked - 65536
    } else {
        masked
    }
}

#[inline]
fn combine_s16_u16_fixed(int_part: u32, frac_part: u32) -> f32 {
    let raw = (int_part << 16) | (frac_part & 0xFFFF);
    (raw as i32) as f32 / 65536.0
}

#[inline]
fn pixel_noise(x: u32, y: u32, cmd_count: u32) -> f32 {
    let h = (x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        ^ cmd_count.wrapping_mul(1_274_126_177))
        & 255;
    h as f32 / 255.0
}

/// Deterministic CPU reference execution of a locked `"RDP1"` Compute LLE packet + multi-snapshot TMEM.
/// Returns `(rgba8888, draw_calls)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_n64_rdp1_software(
    rdp1_bytes: &[u8],
    tmem: &[u8],
    target_w: u16,
    target_h: u16,
    scale: u8,
    clear_rgba: u32,
    clear_depth: f32,
) -> (Vec<u8>, u32) {
    let tw = target_w as u32;
    let th = target_h as u32;
    let px_count = (tw * th) as usize;
    let scale_u = (scale.clamp(1, 4)) as u32;
    let scale_f = scale_u as f32;

    let mut color_u32 = vec![clear_rgba; px_count];
    let z_clear = ((clear_depth.clamp(0.0, 1.0) * 262_143.0).round() as u32) & 0x3_FFFF;
    let mut z_buf = vec![z_clear; px_count];
    let mut cvg_buf = vec![0u8; px_count];

    if !is_valid_rdp1_payload(rdp1_bytes) {
        let mut rgba = vec![0u8; px_count * 4];
        for (i, &c) in color_u32.iter().enumerate() {
            rgba[i * 4..i * 4 + 4].copy_from_slice(&c.to_le_bytes());
        }
        return (rgba, 0);
    }

    let cmd_count = rd_u32_le(rdp1_bytes, 4);
    let fb_w = rd_u32_le(rdp1_bytes, 8).max(1);
    let fb_h = rd_u32_le(rdp1_bytes, 12).max(1);
    let fb_origin = rd_u32_le(rdp1_bytes, 16) & 0x00FF_FFFF;
    let fb_format_size = rd_u32_le(rdp1_bytes, 20);
    let mut zb_origin = rd_u32_le(rdp1_bytes, 24) & 0x00FF_FFFF;
    let max_words = ((rdp1_bytes.len() - N64_RDP1_HEADER_BYTES) / 8) as u32;
    let limit = cmd_count.min(max_words);
    let tmem_words = (tmem.len() / 4) as u32;
    let max_tmem_snap = if tmem_words >= N64_RDP_TMEM_WORDS {
        (tmem_words / N64_RDP_TMEM_WORDS) - 1
    } else {
        0
    };

    let read_cmd = |i: u32| -> (u32, u32) {
        let off = N64_RDP1_HEADER_BYTES + (i as usize) * 8;
        (rd_u32_le(rdp1_bytes, off), rd_u32_le(rdp1_bytes, off + 4))
    };

    let mut scissor_xl: f32 = 0.0;
    let mut scissor_yl: f32 = 0.0;
    let mut scissor_xh: f32 = fb_w as f32;
    let mut scissor_yh: f32 = fb_h as f32;
    let mut combine_hi: u32 = 0;
    let mut combine_lo: u32 = 0;
    let mut other_hi: u32 = 0;
    let mut other_lo: u32 = 0;
    let mut fill_color_raw: u32 = 0;
    let mut prim_color = [1.0f32; 4];
    let mut prim_lod_frac: f32 = 0.0;
    let mut env_color = [1.0f32; 4];
    let mut fog_color = [0.0f32; 4];
    let mut blend_color = [0.0f32, 0.0, 0.0, 1.0];
    let mut prim_z: u32 = 0x3_FFFF;
    let mut color_img_size: u32 = fb_format_size & 3;
    let mut color_dram_addr: u32 = fb_origin;
    let mut color_is_zbuf: bool = false;
    let mut active_tmem_word_offset: u32 = 0;
    let mut tiles = [SwRdpTile::default(); 8];

    let mut draw_calls = 0u32;
    let mut idx = 0u32;

    while idx < limit {
        let (hi, lo) = read_cmd(idx);
        let op = (hi >> 24) & 0x3F;

        match op {
            0x00 => {
                if (hi >> 16) == N64_TMEM_MARKER_HI_PREFIX && lo == N64_TMEM_MARKER_LO {
                    let snap_idx = hi & 0xFFFF;
                    active_tmem_word_offset = snap_idx.min(max_tmem_snap) * N64_RDP_TMEM_WORDS;
                }
                idx += 1;
            }
            0x3E => {
                zb_origin = lo & 0x00FF_FFFF;
                color_is_zbuf =
                    color_dram_addr == zb_origin && zb_origin != 0 && zb_origin != fb_origin;
                idx += 1;
            }
            0x3F => {
                color_img_size = (hi >> 19) & 3;
                color_dram_addr = lo & 0x00FF_FFFF;
                color_is_zbuf =
                    color_dram_addr == zb_origin && zb_origin != 0 && zb_origin != fb_origin;
                idx += 1;
            }
            0x3C => {
                combine_hi = hi & 0x00FF_FFFF;
                combine_lo = lo;
                idx += 1;
            }
            0x3B => {
                env_color = sw_unpack_rdp_color_be(lo);
                idx += 1;
            }
            0x3A => {
                prim_lod_frac = (hi & 255) as f32 / 255.0;
                prim_color = sw_unpack_rdp_color_be(lo);
                idx += 1;
            }
            0x39 => {
                blend_color = sw_unpack_rdp_color_be(lo);
                idx += 1;
            }
            0x38 => {
                fog_color = sw_unpack_rdp_color_be(lo);
                idx += 1;
            }
            0x37 => {
                fill_color_raw = lo;
                idx += 1;
            }
            0x2F => {
                other_hi = hi & 0x00FF_FFFF;
                other_lo = lo;
                idx += 1;
            }
            0x2E => {
                prim_z = ((lo >> 16) & 0xFFFF) << 2;
                idx += 1;
            }
            0x2D => {
                scissor_xl = ((hi >> 12) & 0xFFF) as f32 * 0.25;
                scissor_yl = (hi & 0xFFF) as f32 * 0.25;
                scissor_xh = ((lo >> 12) & 0xFFF) as f32 * 0.25;
                scissor_yh = (lo & 0xFFF) as f32 * 0.25;
                idx += 1;
            }
            0x35 => {
                let tid = ((lo >> 24) & 7) as usize;
                tiles[tid].fmt = (hi >> 21) & 7;
                tiles[tid].size = (hi >> 19) & 3;
                tiles[tid].line = (hi >> 9) & 0x1FF;
                tiles[tid].tmem_addr = hi & 0x1FF;
                tiles[tid].palette = (lo >> 20) & 15;
                tiles[tid].clamp_t = (lo >> 19) & 1;
                tiles[tid].mirror_t = (lo >> 18) & 1;
                tiles[tid].mask_t = (lo >> 14) & 15;
                tiles[tid].shift_t = (lo >> 10) & 15;
                tiles[tid].clamp_s = (lo >> 9) & 1;
                tiles[tid].mirror_s = (lo >> 8) & 1;
                tiles[tid].mask_s = (lo >> 4) & 15;
                tiles[tid].shift_s = lo & 15;
                idx += 1;
            }
            0x32 | 0x34 => {
                let tid = ((lo >> 24) & 7) as usize;
                tiles[tid].sl = ((hi >> 12) & 0xFFF) as f32 * 0.25;
                tiles[tid].tl = (hi & 0xFFF) as f32 * 0.25;
                tiles[tid].sh = ((lo >> 12) & 0xFFF) as f32 * 0.25;
                tiles[tid].th = (lo & 0xFFF) as f32 * 0.25;
                idx += 1;
            }
            0x36 => {
                // FillRectangle
                draw_calls += 1;
                let cycle_type = (other_hi >> 20) & 3;
                let tex_lod_en = (other_hi & 0x1_0000) != 0;
                let lod_frac = if tex_lod_en { 0.0 } else { 1.0 };
                let xh_raw = ((hi >> 12) & 0xFFF) as f32 * 0.25;
                let yh_raw = (hi & 0xFFF) as f32 * 0.25;
                let xl_raw = ((lo >> 12) & 0xFFF) as f32 * 0.25;
                let yl_raw = (lo & 0xFFF) as f32 * 0.25;
                let pad = if cycle_type >= 2 { 1.0 } else { 0.0 };

                let x_min_f = xl_raw.max(scissor_xl);
                let x_max_f = (xh_raw + pad).min(scissor_xh);
                let y_min_f = yl_raw.max(scissor_yl);
                let y_max_f = (yh_raw + pad).min(scissor_yh);

                if x_min_f < x_max_f && y_min_f < y_max_f {
                    let y0 = ((y_min_f * scale_f - 1.0).floor().max(0.0) as u32).min(th);
                    let y1 = ((y_max_f * scale_f + 1.0).ceil().max(0.0) as u32).min(th);
                    let x0 = ((x_min_f * scale_f - 1.0).floor().max(0.0) as u32).min(tw);
                    let x1 = ((x_max_f * scale_f + 1.0).ceil().max(0.0) as u32).min(tw);

                    for py in y0..y1 {
                        let fy = (py as f32 + 0.5) / scale_f;
                        if fy < y_min_f || fy >= y_max_f {
                            continue;
                        }
                        for px in x0..x1 {
                            let fx = (px as f32 + 0.5) / scale_f;
                            if fx < x_min_f || fx >= x_max_f {
                                continue;
                            }
                            let pidx = (py * tw + px) as usize;
                            let native_x = px / scale_u;
                            if cycle_type == 3 {
                                if color_is_zbuf {
                                    let z16 = if (native_x & 1) == 0 {
                                        (fill_color_raw >> 16) & 0xFFFF
                                    } else {
                                        fill_color_raw & 0xFFFF
                                    };
                                    z_buf[pidx] = sw_decode_z_word(z16);
                                } else {
                                    let mut mc = if color_img_size == 3 {
                                        sw_unpack_rdp_color_be(fill_color_raw)
                                    } else {
                                        let px16 = if (native_x & 1) == 0 {
                                            (fill_color_raw >> 16) & 0xFFFF
                                        } else {
                                            fill_color_raw & 0xFFFF
                                        };
                                        sw_decode_rgba16(px16)
                                    };
                                    mc[3] = 1.0;
                                    color_u32[pidx] = sw_pack_rgba8(mc);
                                    cvg_buf[pidx] = 7;
                                }
                            } else {
                                let noise_f = pixel_noise(px, py, cmd_count);
                                let cc = eval_combiner_2cycle(
                                    combine_hi,
                                    combine_lo,
                                    cycle_type,
                                    [1.0; 4],
                                    [1.0; 4],
                                    prim_color,
                                    [1.0; 4],
                                    env_color,
                                    lod_frac,
                                    prim_lod_frac,
                                    noise_f,
                                );
                                let alpha_cmp_en = (other_lo & 1) != 0;
                                let thresh = if (other_lo & 2) != 0 {
                                    noise_f
                                } else {
                                    blend_color[3]
                                };
                                let cvg_x_alpha = (other_lo & 0x1000) != 0;
                                if (!alpha_cmp_en || cc[3] >= thresh)
                                    && (!cvg_x_alpha || cc[3] > 0.004)
                                {
                                    let mem_c = sw_unpack_rgba8(color_u32[pidx]);
                                    let mem_rgb = [mem_c[0], mem_c[1], mem_c[2]];
                                    let out_rgb = sw_eval_rdp_blender(
                                        other_lo,
                                        cycle_type,
                                        [cc[0], cc[1], cc[2]],
                                        cc[3],
                                        mem_rgb,
                                        mem_c[3],
                                        blend_color,
                                        fog_color,
                                        1.0,
                                    );
                                    if color_is_zbuf {
                                        z_buf[pidx] = sw_decode_z_word(sw_pack_rgba16([
                                            out_rgb[0], out_rgb[1], out_rgb[2], 1.0,
                                        ]));
                                    } else {
                                        color_u32[pidx] =
                                            sw_pack_rgba8([out_rgb[0], out_rgb[1], out_rgb[2], 1.0]);
                                        cvg_buf[pidx] = 7;
                                    }
                                }
                            }
                        }
                    }
                }
                idx += 1;
            }
            0x24 | 0x25 => {
                // TextureRectangle / TextureRectangleFlip (2 64-bit words)
                if idx + 1 < limit {
                    draw_calls += 1;
                    let (hi2, lo2) = read_cmd(idx + 1);
                    let cycle_type = (other_hi >> 20) & 3;
                    let tex_lod_en = (other_hi & 0x1_0000) != 0;
                    let lod_frac = if tex_lod_en { 0.0 } else { 1.0 };
                    let xh_raw = ((hi >> 12) & 0xFFF) as f32 * 0.25;
                    let yh_raw = (hi & 0xFFF) as f32 * 0.25;
                    let tid = ((lo >> 24) & 7) as usize;
                    let xl_raw = ((lo >> 12) & 0xFFF) as f32 * 0.25;
                    let yl_raw = (lo & 0xFFF) as f32 * 0.25;
                    let pad = if cycle_type >= 2 { 1.0 } else { 0.0 };

                    let x_min_f = xl_raw.max(scissor_xl);
                    let x_max_f = (xh_raw + pad).min(scissor_xh);
                    let y_min_f = yl_raw.max(scissor_yl);
                    let y_max_f = (yh_raw + pad).min(scissor_yh);

                    if x_min_f < x_max_f && y_min_f < y_max_f {
                        let s0 = sign_extend_16((hi2 >> 16) & 0xFFFF) as f32 / 32.0;
                        let t0 = sign_extend_16(hi2 & 0xFFFF) as f32 / 32.0;
                        let dsdx = sign_extend_16((lo2 >> 16) & 0xFFFF) as f32 / 1024.0;
                        let dtdy = sign_extend_16(lo2 & 0xFFFF) as f32 / 1024.0;
                        let s_step = if cycle_type == 2 { dsdx * 0.25 } else { dsdx };
                        let tlut_ia = ((other_hi >> 14) & 1) != 0;
                        let flipped = op == 0x25;

                        let y0 = ((y_min_f * scale_f - 1.0).floor().max(0.0) as u32).min(th);
                        let y1 = ((y_max_f * scale_f + 1.0).ceil().max(0.0) as u32).min(th);
                        let x0 = ((x_min_f * scale_f - 1.0).floor().max(0.0) as u32).min(tw);
                        let x1 = ((x_max_f * scale_f + 1.0).ceil().max(0.0) as u32).min(tw);

                        for py in y0..y1 {
                            let fy = (py as f32 + 0.5) / scale_f;
                            if fy < y_min_f || fy >= y_max_f {
                                continue;
                            }
                            let dy = fy - yl_raw;
                            for px in x0..x1 {
                                let fx = (px as f32 + 0.5) / scale_f;
                                if fx < x_min_f || fx >= x_max_f {
                                    continue;
                                }
                                let pidx = (py * tw + px) as usize;
                                let native_x = px / scale_u;
                                if cycle_type == 3 {
                                    if color_is_zbuf {
                                        let z16 = if (native_x & 1) == 0 {
                                            (fill_color_raw >> 16) & 0xFFFF
                                        } else {
                                            fill_color_raw & 0xFFFF
                                        };
                                        z_buf[pidx] = sw_decode_z_word(z16);
                                    } else {
                                        let mut mc = if color_img_size == 3 {
                                            sw_unpack_rdp_color_be(fill_color_raw)
                                        } else {
                                            let px16 = if (native_x & 1) == 0 {
                                                (fill_color_raw >> 16) & 0xFFFF
                                            } else {
                                                fill_color_raw & 0xFFFF
                                            };
                                            sw_decode_rgba16(px16)
                                        };
                                        mc[3] = 1.0;
                                        color_u32[pidx] = sw_pack_rgba8(mc);
                                        cvg_buf[pidx] = 7;
                                    }
                                    continue;
                                }
                                let dx = fx - xl_raw;
                                let s_coord = if flipped {
                                    s0 + dy * s_step
                                } else {
                                    s0 + dx * s_step
                                };
                                let t_coord = if flipped {
                                    t0 + dx * dtdy
                                } else {
                                    t0 + dy * dtdy
                                };
                                let tex0 = sw_sample_tmem_tile(
                                    tmem,
                                    &tiles[tid],
                                    s_coord,
                                    t_coord,
                                    tlut_ia,
                                    active_tmem_word_offset,
                                );
                                let tex1 = sw_sample_tmem_tile(
                                    tmem,
                                    &tiles[(tid + 1) & 7],
                                    s_coord,
                                    t_coord,
                                    tlut_ia,
                                    active_tmem_word_offset,
                                );
                                if cycle_type == 2 {
                                    let alpha_cmp_en = (other_lo & 1) != 0;
                                    let cvg_x_alpha = (other_lo & 0x1000) != 0;
                                    if (!alpha_cmp_en || tex0[3] >= blend_color[3])
                                        && (!cvg_x_alpha || tex0[3] > 0.004)
                                    {
                                        if color_is_zbuf {
                                            z_buf[pidx] = sw_decode_z_word(sw_pack_rgba16([
                                                tex0[0], tex0[1], tex0[2], 1.0,
                                            ]));
                                        } else {
                                            color_u32[pidx] =
                                                sw_pack_rgba8([tex0[0], tex0[1], tex0[2], 1.0]);
                                            cvg_buf[pidx] = 7;
                                        }
                                    }
                                } else {
                                    let noise_f = pixel_noise(px, py, cmd_count);
                                    let cc = eval_combiner_2cycle(
                                        combine_hi,
                                        combine_lo,
                                        cycle_type,
                                        tex0,
                                        tex1,
                                        prim_color,
                                        [1.0; 4],
                                        env_color,
                                        lod_frac,
                                        prim_lod_frac,
                                        noise_f,
                                    );
                                    let alpha_cmp_en = (other_lo & 1) != 0;
                                    let thresh = if (other_lo & 2) != 0 {
                                        noise_f
                                    } else {
                                        blend_color[3]
                                    };
                                    let cvg_x_alpha = (other_lo & 0x1000) != 0;
                                    if (!alpha_cmp_en || cc[3] >= thresh)
                                        && (!cvg_x_alpha || cc[3] > 0.004)
                                    {
                                        let mem_c = sw_unpack_rgba8(color_u32[pidx]);
                                        let mem_rgb = [mem_c[0], mem_c[1], mem_c[2]];
                                        let out_rgb = sw_eval_rdp_blender(
                                            other_lo,
                                            cycle_type,
                                            [cc[0], cc[1], cc[2]],
                                            cc[3],
                                            mem_rgb,
                                            mem_c[3],
                                            blend_color,
                                            fog_color,
                                            1.0,
                                        );
                                        if color_is_zbuf {
                                            z_buf[pidx] = sw_decode_z_word(sw_pack_rgba16([
                                                out_rgb[0], out_rgb[1], out_rgb[2], 1.0,
                                            ]));
                                        } else {
                                            color_u32[pidx] = sw_pack_rgba8([
                                                out_rgb[0], out_rgb[1], out_rgb[2], 1.0,
                                            ]);
                                            cvg_buf[pidx] = 7;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                idx += 2;
            }
            0x08..=0x0F => {
                // Triangles (0x08..0x0F)
                let has_shade = (op & 4) != 0;
                let has_tex = (op & 2) != 0;
                let has_z = (op & 1) != 0;
                let word_len = 4
                    + if has_shade { 8 } else { 0 }
                    + if has_tex { 8 } else { 0 }
                    + if has_z { 2 } else { 0 };

                if idx + word_len <= limit {
                    draw_calls += 1;
                    let lft = (hi >> 23) & 1;
                    let tid = ((hi >> 16) & 7) as usize;
                    let yl = sign_extend_14(hi & 0x3FFF) as f32 * 0.25;
                    let ym = sign_extend_14((lo >> 16) & 0x3FFF) as f32 * 0.25;
                    let yh = sign_extend_14(lo & 0x3FFF) as f32 * 0.25;

                    let (w1_hi, w1_lo) = read_cmd(idx + 1);
                    let (w2_hi, w2_lo) = read_cmd(idx + 2);
                    let (w3_hi, w3_lo) = read_cmd(idx + 3);
                    let xl = (w1_hi as i32) as f32 / 65536.0;
                    let dxldy = (w1_lo as i32) as f32 / 65536.0;
                    let xh = (w2_hi as i32) as f32 / 65536.0;
                    let dxhdy = (w2_lo as i32) as f32 / 65536.0;
                    let xm = (w3_hi as i32) as f32 / 65536.0;
                    let dxmdy = (w3_lo as i32) as f32 / 65536.0;

                    let mut cursor = idx + 4;
                    let shade_coeffs = if has_shade {
                        let (s0_hi, s0_lo) = read_cmd(cursor);
                        let (s1_hi, s1_lo) = read_cmd(cursor + 1);
                        let (s2_hi, s2_lo) = read_cmd(cursor + 2);
                        let (s3_hi, s3_lo) = read_cmd(cursor + 3);
                        let (s4_hi, s4_lo) = read_cmd(cursor + 4);
                        let (s6_hi, s6_lo) = read_cmd(cursor + 6);
                        cursor += 8;
                        Some((
                            [
                                combine_s16_u16_fixed((s0_hi >> 16) & 0xFFFF, (s2_hi >> 16) & 0xFFFF),
                                combine_s16_u16_fixed(s0_hi & 0xFFFF, s2_hi & 0xFFFF),
                                combine_s16_u16_fixed((s0_lo >> 16) & 0xFFFF, (s2_lo >> 16) & 0xFFFF),
                                combine_s16_u16_fixed(s0_lo & 0xFFFF, s2_lo & 0xFFFF),
                            ],
                            [
                                combine_s16_u16_fixed((s1_hi >> 16) & 0xFFFF, (s3_hi >> 16) & 0xFFFF),
                                combine_s16_u16_fixed(s1_hi & 0xFFFF, s3_hi & 0xFFFF),
                                combine_s16_u16_fixed((s1_lo >> 16) & 0xFFFF, (s3_lo >> 16) & 0xFFFF),
                                combine_s16_u16_fixed(s1_lo & 0xFFFF, s3_lo & 0xFFFF),
                            ],
                            [
                                combine_s16_u16_fixed((s4_hi >> 16) & 0xFFFF, (s6_hi >> 16) & 0xFFFF),
                                combine_s16_u16_fixed(s4_hi & 0xFFFF, s6_hi & 0xFFFF),
                                combine_s16_u16_fixed((s4_lo >> 16) & 0xFFFF, (s6_lo >> 16) & 0xFFFF),
                                combine_s16_u16_fixed(s4_lo & 0xFFFF, s6_lo & 0xFFFF),
                            ],
                        ))
                    } else {
                        None
                    };

                    let tex_coeffs = if has_tex {
                        let (t0_hi, t0_lo) = read_cmd(cursor);
                        let (t1_hi, t1_lo) = read_cmd(cursor + 1);
                        let (t2_hi, t2_lo) = read_cmd(cursor + 2);
                        let (t3_hi, t3_lo) = read_cmd(cursor + 3);
                        let (t4_hi, t4_lo) = read_cmd(cursor + 4);
                        let (t6_hi, t6_lo) = read_cmd(cursor + 6);
                        cursor += 8;
                        Some((
                            [
                                combine_s16_u16_fixed((t0_hi >> 16) & 0xFFFF, (t2_hi >> 16) & 0xFFFF),
                                combine_s16_u16_fixed(t0_hi & 0xFFFF, t2_hi & 0xFFFF),
                                combine_s16_u16_fixed((t0_lo >> 16) & 0xFFFF, (t2_lo >> 16) & 0xFFFF),
                            ],
                            [
                                combine_s16_u16_fixed((t1_hi >> 16) & 0xFFFF, (t3_hi >> 16) & 0xFFFF),
                                combine_s16_u16_fixed(t1_hi & 0xFFFF, t3_hi & 0xFFFF),
                                combine_s16_u16_fixed((t1_lo >> 16) & 0xFFFF, (t3_lo >> 16) & 0xFFFF),
                            ],
                            [
                                combine_s16_u16_fixed((t4_hi >> 16) & 0xFFFF, (t6_hi >> 16) & 0xFFFF),
                                combine_s16_u16_fixed(t4_hi & 0xFFFF, t6_hi & 0xFFFF),
                                combine_s16_u16_fixed((t4_lo >> 16) & 0xFFFF, (t6_lo >> 16) & 0xFFFF),
                            ],
                        ))
                    } else {
                        None
                    };

                    let z_coeffs = if has_z {
                        let (z0_hi, z0_lo) = read_cmd(cursor);
                        let (z1_hi, _) = read_cmd(cursor + 1);
                        Some(((z0_hi as i32) as f32, (z0_lo as i32) as f32, (z1_hi as i32) as f32))
                    } else {
                        None
                    };

                    let y_min_f = yh.max(scissor_yl);
                    let y_max_f = yl.min(scissor_yh);
                    if y_min_f < y_max_f {
                        let y0 = ((y_min_f * scale_f - 1.0).floor().max(0.0) as u32).min(th);
                        let y1 = ((y_max_f * scale_f + 1.0).ceil().max(0.0) as u32).min(th);
                        let persp_en = ((other_hi >> 19) & 1) != 0;
                        let tlut_ia = ((other_hi >> 14) & 1) != 0;
                        let z_source_prim = ((other_lo >> 2) & 1) != 0;
                        let z_compare_en = ((other_lo >> 4) & 1) != 0;
                        let z_update_en = ((other_lo >> 5) & 1) != 0;
                        let cycle_type = (other_hi >> 20) & 3;
                        let tex_lod_en = (other_hi & 0x1_0000) != 0;
                        let lod_frac = if tex_lod_en { 0.0 } else { 1.0 };
                        let alpha_cmp_en = (other_lo & 1) != 0;
                        let cvg_x_alpha = (other_lo & 0x1000) != 0;

                        for py in y0..y1 {
                            let fy = (py as f32 + 0.5) / scale_f;
                            if fy < yh || fy >= yl || fy < scissor_yl || fy >= scissor_yh {
                                continue;
                            }
                            let dy_top = fy - yh;
                            let dy_mid = fy - ym;
                            let x_major = xh + dxhdy * dy_top;
                            let x_minor = if fy >= ym {
                                xl + dxldy * dy_mid
                            } else {
                                xm + dxmdy * dy_top
                            };
                            let (x_left, x_right) = if lft != 0 {
                                (x_major, x_minor)
                            } else {
                                (x_minor, x_major)
                            };
                            let sx0 = x_left.max(scissor_xl);
                            let sx1 = x_right.min(scissor_xh);
                            if sx0 > sx1 {
                                continue;
                            }
                            let x0 = ((sx0 * scale_f - 1.0).floor().max(0.0) as u32).min(tw);
                            let x1 = ((sx1 * scale_f + 1.0).ceil().max(0.0) as u32).min(tw);

                            for px in x0..x1 {
                                let fx = (px as f32 + 0.5) / scale_f;
                                if fx < x_left || fx > x_right || fx < scissor_xl || fx >= scissor_xh
                                {
                                    continue;
                                }
                                let pidx = (py * tw + px) as usize;
                                if cycle_type == 3 {
                                    // Hardware Fill mode writes fill_color directly (even/odd x & 1 halfword for 16-bit).
                                    let native_x = px / scale_u;
                                    if color_is_zbuf {
                                        let z16 = if (native_x & 1) == 0 {
                                            (fill_color_raw >> 16) & 0xFFFF
                                        } else {
                                            fill_color_raw & 0xFFFF
                                        };
                                        z_buf[pidx] = sw_decode_z_word(z16);
                                    } else {
                                        let mut mc = if color_img_size == 3 {
                                            sw_unpack_rdp_color_be(fill_color_raw)
                                        } else {
                                            let px16 = if (native_x & 1) == 0 {
                                                (fill_color_raw >> 16) & 0xFFFF
                                            } else {
                                                fill_color_raw & 0xFFFF
                                            };
                                            sw_decode_rgba16(px16)
                                        };
                                        mc[3] = 1.0;
                                        color_u32[pidx] = sw_pack_rgba8(mc);
                                        cvg_buf[pidx] = 7;
                                    }
                                    continue;
                                }

                                let dx_span = fx - x_major;

                                let cur_z = if let (Some((z0, dzdx, dzde)), false) =
                                    (z_coeffs, z_source_prim)
                                {
                                    let z_val = (z0 + dzde * dy_top + dzdx * dx_span) / 65536.0;
                                    (z_val * 8.0).clamp(0.0, 262_143.0) as u32
                                } else {
                                    prim_z
                                };

                                if z_compare_en && cur_z > z_buf[pidx] {
                                    continue;
                                }

                                let shade = if let Some((s0, sdx, sde)) = shade_coeffs {
                                    [
                                        ((s0[0] + sde[0] * dy_top + sdx[0] * dx_span) / 255.0)
                                            .clamp(0.0, 1.0),
                                        ((s0[1] + sde[1] * dy_top + sdx[1] * dx_span) / 255.0)
                                            .clamp(0.0, 1.0),
                                        ((s0[2] + sde[2] * dy_top + sdx[2] * dx_span) / 255.0)
                                            .clamp(0.0, 1.0),
                                        ((s0[3] + sde[3] * dy_top + sdx[3] * dx_span) / 255.0)
                                            .clamp(0.0, 1.0),
                                    ]
                                } else {
                                    [1.0; 4]
                                };

                                let (tex0, tex1) = if let Some((t0, tdx, tde)) = tex_coeffs {
                                    let s_raw = t0[0] + tde[0] * dy_top + tdx[0] * dx_span;
                                    let t_raw = t0[1] + tde[1] * dy_top + tdx[1] * dx_span;
                                    let w_raw = t0[2] + tde[2] * dy_top + tdx[2] * dx_span;
                                    let (s_tex, t_tex) = if persp_en && w_raw.abs() > 0.0001 {
                                        let inv_w = 32768.0 / w_raw;
                                        ((s_raw * inv_w) / 32.0, (t_raw * inv_w) / 32.0)
                                    } else {
                                        (s_raw / 32.0, t_raw / 32.0)
                                    };
                                    (
                                        sw_sample_tmem_tile(
                                            tmem,
                                            &tiles[tid],
                                            s_tex,
                                            t_tex,
                                            tlut_ia,
                                            active_tmem_word_offset,
                                        ),
                                        sw_sample_tmem_tile(
                                            tmem,
                                            &tiles[(tid + 1) & 7],
                                            s_tex,
                                            t_tex,
                                            tlut_ia,
                                            active_tmem_word_offset,
                                        ),
                                    )
                                } else {
                                    ([1.0; 4], [1.0; 4])
                                };

                                let noise_f = pixel_noise(px, py, cmd_count);
                                let cc = eval_combiner_2cycle(
                                    combine_hi,
                                    combine_lo,
                                    cycle_type,
                                    tex0,
                                    tex1,
                                    prim_color,
                                    shade,
                                    env_color,
                                    lod_frac,
                                    prim_lod_frac,
                                    noise_f,
                                );

                                let thresh = if (other_lo & 2) != 0 {
                                    noise_f
                                } else {
                                    blend_color[3]
                                };
                                let alpha_pass = (!alpha_cmp_en || cc[3] >= thresh)
                                    && (!cvg_x_alpha || cc[3] > 0.004);
                                if !alpha_pass {
                                    continue;
                                }

                                let mem_c = sw_unpack_rgba8(color_u32[pidx]);
                                let mem_rgb = [mem_c[0], mem_c[1], mem_c[2]];
                                let out_rgb = sw_eval_rdp_blender(
                                    other_lo,
                                    cycle_type,
                                    [cc[0], cc[1], cc[2]],
                                    cc[3],
                                    mem_rgb,
                                    mem_c[3],
                                    blend_color,
                                    fog_color,
                                    shade[3],
                                );

                                if color_is_zbuf {
                                    z_buf[pidx] = sw_decode_z_word(sw_pack_rgba16([
                                        out_rgb[0], out_rgb[1], out_rgb[2], 1.0,
                                    ]));
                                } else {
                                    color_u32[pidx] =
                                        sw_pack_rgba8([out_rgb[0], out_rgb[1], out_rgb[2], 1.0]);
                                    if z_update_en {
                                        z_buf[pidx] = cur_z;
                                    }
                                    let add_cvg = ((cc[3] * 7.0 + 0.5).clamp(1.0, 7.0)) as u8;
                                    cvg_buf[pidx] = (cvg_buf[pidx].saturating_add(add_cvg)).min(7);
                                }
                            }
                        }
                    }
                }
                idx += word_len;
            }
            _ => {
                idx += 1;
            }
        }
    }

    let mut rgba = vec![0u8; px_count * 4];
    for (i, &c) in color_u32.iter().enumerate() {
        rgba[i * 4..i * 4 + 4].copy_from_slice(&c.to_le_bytes());
    }
    (rgba, draw_calls)
}

// ============================================================================
// Deterministic CPU Reference HLE SHADER_N64_RDP Rasterizer
// Matches `N64_RDP_HLE_WGSL` (48 B vertices, 96 B Slot 0, 2-cycle combiner,
// clamp/mirror/wrap + bilinear/nearest texture sampling, fog, alpha compare,
// depth test, alpha blending, Virtual RTT bind/capture).
// ============================================================================

#[derive(Clone)]
pub(crate) struct SwTexture {
    pub width: u16,
    pub height: u16,
    pub flags: u16,
    pub rgba: Vec<u8>,
}

#[derive(Copy, Clone)]
struct SwN64Slot0 {
    prim_color: [f32; 4],
    env_color: [f32; 4],
    fog_color: [f32; 4],
    blend_color: [f32; 4],
    combine_regs: [u32; 4],
    vi_flags: [f32; 4],
}

impl SwN64Slot0 {
    fn from_bytes(bytes: &[u8]) -> Self {
        let f4 = |off: usize| -> [f32; 4] {
            [
                rd_f32_le(bytes, off),
                rd_f32_le(bytes, off + 4),
                rd_f32_le(bytes, off + 8),
                rd_f32_le(bytes, off + 12),
            ]
        };
        Self {
            prim_color: f4(0),
            env_color: f4(16),
            fog_color: f4(32),
            blend_color: f4(48),
            combine_regs: [
                rd_u32_le(bytes, 64),
                rd_u32_le(bytes, 68),
                rd_u32_le(bytes, 72),
                rd_u32_le(bytes, 76),
            ],
            vi_flags: f4(80),
        }
    }
}

#[inline]
fn n64_wrap_uv_axis(coord: f32, clamp_en: bool, mirror_en: bool) -> f32 {
    if clamp_en {
        return coord.clamp(0.0, 1.0);
    }
    if mirror_en {
        let f = coord.floor();
        let frac = coord - f;
        let odd = ((f as i32) & 1) != 0;
        return if odd { 1.0 - frac } else { frac };
    }
    coord - coord.floor()
}

#[allow(clippy::too_many_arguments)]
fn sample_sw_texture(
    tex: &SwTexture,
    u: f32,
    v: f32,
    clamp_s: bool,
    clamp_t: bool,
    mirror_s: bool,
    mirror_t: bool,
    bilinear: bool,
) -> [f32; 4] {
    let w = tex.width.max(1) as usize;
    let h = tex.height.max(1) as usize;
    if tex.rgba.len() < w * h * 4 {
        return [1.0; 4];
    }
    let su = n64_wrap_uv_axis(u, clamp_s, mirror_s);
    let sv = n64_wrap_uv_axis(v, clamp_t, mirror_t);

    let read_px = |ix: usize, iy: usize| -> [f32; 4] {
        let off = (iy * w + ix) * 4;
        [
            tex.rgba[off] as f32 / 255.0,
            tex.rgba[off + 1] as f32 / 255.0,
            tex.rgba[off + 2] as f32 / 255.0,
            tex.rgba[off + 3] as f32 / 255.0,
        ]
    };

    if !bilinear || (w == 1 && h == 1) {
        let tx = ((su * w as f32).floor() as i32).clamp(0, w as i32 - 1) as usize;
        let ty = ((sv * h as f32).floor() as i32).clamp(0, h as i32 - 1) as usize;
        return read_px(tx, ty);
    }

    let wrap_idx = |i: i32, dim: usize, clamp_en: bool, mirror_en: bool| -> usize {
        let d = dim as i32;
        if clamp_en {
            i.clamp(0, d - 1) as usize
        } else if mirror_en {
            let period = 2 * d;
            let m = i.rem_euclid(period);
            if m >= d {
                (period - 1 - m) as usize
            } else {
                m as usize
            }
        } else {
            i.rem_euclid(d) as usize
        }
    };

    let fx_coord = su * w as f32 - 0.5;
    let fy_coord = sv * h as f32 - 0.5;
    let x0_i = fx_coord.floor() as i32;
    let y0_i = fy_coord.floor() as i32;
    let fx = fx_coord - x0_i as f32;
    let fy = fy_coord - y0_i as f32;

    let x0 = wrap_idx(x0_i, w, clamp_s, mirror_s);
    let x1 = wrap_idx(x0_i + 1, w, clamp_s, mirror_s);
    let y0 = wrap_idx(y0_i, h, clamp_t, mirror_t);
    let y1 = wrap_idx(y0_i + 1, h, clamp_t, mirror_t);

    let c00 = read_px(x0, y0);
    let c10 = read_px(x1, y0);
    let c01 = read_px(x0, y1);
    let c11 = read_px(x1, y1);

    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let top = c00[c] + (c10[c] - c00[c]) * fx;
        let bot = c01[c] + (c11[c] - c01[c]) * fx;
        out[c] = top + (bot - top) * fy;
    }
    out
}

pub(crate) struct SwN64HleCounters {
    pub command_count: u32,
    pub pass_count: u32,
    pub draw_calls: u32,
    pub textures_uploaded: u32,
    pub texture_cache_hits: u32,
    pub rtt_captures: u32,
    pub rtt_binds: u32,
}

#[allow(clippy::too_many_arguments)]
fn rasterize_hle_tri(
    target_rgba: &mut [u8],
    depth_buf: &mut [f32],
    target_w: u16,
    target_h: u16,
    viewport: [f32; 6],
    scissor: [i32; 4],
    slot0: &SwN64Slot0,
    active_tex: Option<&SwTexture>,
    vertices: &[u8],
    stride: usize,
    i0: usize,
    i1: usize,
    i2: usize,
) {
    struct Vert {
        sx: f32,
        sy: f32,
        z: f32,
        inv_w: f32,
        color: [f32; 4],
        uv: [f32; 2],
        fog_z: [f32; 2],
    }

    let read_v = |idx: usize| -> Option<Vert> {
        let off = idx.checked_mul(stride)?;
        if off + 48 > vertices.len() {
            return None;
        }
        let cx = rd_f32_le(vertices, off);
        let cy = rd_f32_le(vertices, off + 4);
        let cz = rd_f32_le(vertices, off + 8);
        let cw = rd_f32_le(vertices, off + 12);
        let safe_w = if cw.abs() < 1e-5 { 1.0 } else { cw };
        let inv_w = 1.0 / safe_w;
        let ndc_x = cx * inv_w;
        let ndc_y = cy * inv_w;
        let ndc_z = cz * inv_w;
        let z01 = ((ndc_z + 1.0) * 0.5).clamp(0.0, 1.0);
        let z = viewport[4] + z01 * (viewport[5] - viewport[4]);
        Some(Vert {
            sx: viewport[0] + (ndc_x * 0.5 + 0.5) * viewport[2],
            sy: viewport[1] + (0.5 - ndc_y * 0.5) * viewport[3],
            z,
            inv_w,
            color: [
                rd_f32_le(vertices, off + 16),
                rd_f32_le(vertices, off + 20),
                rd_f32_le(vertices, off + 24),
                rd_f32_le(vertices, off + 28),
            ],
            uv: [rd_f32_le(vertices, off + 32), rd_f32_le(vertices, off + 36)],
            fog_z: [rd_f32_le(vertices, off + 40), rd_f32_le(vertices, off + 44)],
        })
    };

    let (Some(v0), Some(v1), Some(v2)) = (read_v(i0), read_v(i1), read_v(i2)) else {
        return;
    };

    let area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
    if area.abs() < 1e-5 {
        return;
    }
    let inv_area = 1.0 / area;

    let w_i = target_w as i32;
    let h_i = target_h as i32;
    let sc_x0 = scissor[0].clamp(0, w_i);
    let sc_y0 = scissor[1].clamp(0, h_i);
    let sc_x1 = (scissor[0] + scissor[2]).clamp(0, w_i);
    let sc_y1 = (scissor[1] + scissor[3]).clamp(0, h_i);

    let min_x = (v0.sx.min(v1.sx).min(v2.sx).floor() as i32).max(sc_x0);
    let max_x = (v0.sx.max(v1.sx).max(v2.sx).ceil() as i32).min(sc_x1 - 1);
    let min_y = (v0.sy.min(v1.sy).min(v2.sy).floor() as i32).max(sc_y0);
    let max_y = (v0.sy.max(v1.sy).max(v2.sy).ceil() as i32).min(sc_y1 - 1);
    if min_x > max_x || min_y > max_y {
        return;
    }

    let tex_flags = (slot0.vi_flags[2] + 0.5).floor().max(0.0) as u32;
    let v_textured = (tex_flags & N64_TEX_FLAG_TEXTURED) != 0;
    let clamp_s = (tex_flags & N64_TEX_FLAG_CLAMP_S) != 0;
    let clamp_t = (tex_flags & N64_TEX_FLAG_CLAMP_T) != 0;
    let mirror_s = (tex_flags & N64_TEX_FLAG_MIRROR_S) != 0;
    let mirror_t = (tex_flags & N64_TEX_FLAG_MIRROR_T) != 0;
    let bilinear = (tex_flags & N64_TEX_FLAG_BILINEAR) != 0
        || active_tex.is_some_and(|t| (t.flags as u32 & N64_TEX_FLAG_BILINEAR) != 0);
    let fog_en = (tex_flags & N64_TEX_FLAG_FOG_ENABLE) != 0;

    let combine_hi = slot0.combine_regs[0];
    let combine_lo = slot0.combine_regs[1];
    let other_hi = slot0.combine_regs[2];
    let other_lo = slot0.combine_regs[3];
    let cycle_type = (other_hi >> 20) & 3;
    let tex_lod_en = (other_hi & 0x1_0000) != 0;
    let alpha_cmp_en = (other_lo & 1) != 0;
    let cvg_x_alpha = (other_lo & 0x1000) != 0;
    let force_blend = (other_lo & 0x4000) != 0;

    let w_usize = target_w as usize;

    for py in min_y..=max_y {
        let cy = py as f32 + 0.5;
        for px in min_x..=max_x {
            let cx = px as f32 + 0.5;
            let b0 = ((v1.sx - cx) * (v2.sy - cy) - (v2.sx - cx) * (v1.sy - cy)) * inv_area;
            let b1 = ((v2.sx - cx) * (v0.sy - cy) - (v0.sx - cx) * (v2.sy - cy)) * inv_area;
            let b2 = 1.0 - b0 - b1;
            if b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4 {
                continue;
            }

            let z = b0 * v0.z + b1 * v1.z + b2 * v2.z;
            let pidx = py as usize * w_usize + px as usize;
            if z > depth_buf[pidx] {
                continue;
            }

            let w_interp = b0 * v0.inv_w + b1 * v1.inv_w + b2 * v2.inv_w;
            let inv_w_interp = if w_interp.abs() < 1e-6 {
                1.0
            } else {
                1.0 / w_interp
            };
            let k0 = b0 * v0.inv_w * inv_w_interp;
            let k1 = b1 * v1.inv_w * inv_w_interp;
            let k2 = b2 * v2.inv_w * inv_w_interp;

            let shade = [
                k0 * v0.color[0] + k1 * v1.color[0] + k2 * v2.color[0],
                k0 * v0.color[1] + k1 * v1.color[1] + k2 * v2.color[1],
                k0 * v0.color[2] + k1 * v1.color[2] + k2 * v2.color[2],
                k0 * v0.color[3] + k1 * v1.color[3] + k2 * v2.color[3],
            ];
            let u = k0 * v0.uv[0] + k1 * v1.uv[0] + k2 * v2.uv[0];
            let v = k0 * v0.uv[1] + k1 * v1.uv[1] + k2 * v2.uv[1];
            let fog_f = (k0 * v0.fog_z[0] + k1 * v1.fog_z[0] + k2 * v2.fog_z[0]).clamp(0.0, 1.0);
            let prim_lod =
                (k0 * v0.fog_z[1] + k1 * v1.fog_z[1] + k2 * v2.fog_z[1]).clamp(0.0, 1.0);
            let lod_frac = if tex_lod_en { 0.0 } else { 1.0 };

            let tex0 = if v_textured {
                if let Some(tex) = active_tex {
                    sample_sw_texture(tex, u, v, clamp_s, clamp_t, mirror_s, mirror_t, bilinear)
                } else {
                    [1.0; 4]
                }
            } else {
                [1.0; 4]
            };

            let combined = if cycle_type == 2 {
                tex0
            } else if cycle_type == 3 {
                [shade[0], shade[1], shade[2], 1.0]
            } else if combine_hi != 0 || combine_lo != 0 {
                eval_combiner_2cycle(
                    combine_hi,
                    combine_lo,
                    cycle_type,
                    tex0,
                    tex0,
                    slot0.prim_color,
                    shade,
                    slot0.env_color,
                    lod_frac,
                    prim_lod,
                    0.5,
                )
            } else if v_textured {
                [
                    (tex0[0] * shade[0]).clamp(0.0, 1.0),
                    (tex0[1] * shade[1]).clamp(0.0, 1.0),
                    (tex0[2] * shade[2]).clamp(0.0, 1.0),
                    (tex0[3] * shade[3]).clamp(0.0, 1.0),
                ]
            } else {
                shade
            };

            if cycle_type != 3 {
                if alpha_cmp_en && combined[3] < slot0.blend_color[3] {
                    continue;
                }
                if cvg_x_alpha && combined[3] < 0.004 {
                    continue;
                }
            }

            let mut out_rgb = [combined[0], combined[1], combined[2]];
            let mut out_a = combined[3];
            if cycle_type == 0 && !force_blend {
                let p0 = (other_lo >> 30) & 3;
                match p0 {
                    1 => {
                        out_a = 0.0;
                    }
                    2 => {
                        out_rgb = [
                            slot0.blend_color[0],
                            slot0.blend_color[1],
                            slot0.blend_color[2],
                        ];
                        out_a = 1.0;
                    }
                    3 => {
                        out_rgb = [slot0.fog_color[0], slot0.fog_color[1], slot0.fog_color[2]];
                        out_a = 1.0;
                    }
                    _ => {}
                }
            }

            if fog_en && cycle_type != 3 {
                out_rgb[0] = out_rgb[0] + (slot0.fog_color[0] - out_rgb[0]) * fog_f;
                out_rgb[1] = out_rgb[1] + (slot0.fog_color[1] - out_rgb[1]) * fog_f;
                out_rgb[2] = out_rgb[2] + (slot0.fog_color[2] - out_rgb[2]) * fog_f;
            }
            let src_a = out_a.clamp(0.0, 1.0);

            depth_buf[pidx] = z;
            let off = pidx * 4;
            let (final_r, final_g, final_b, final_a) = if src_a >= 0.9999 {
                (
                    out_rgb[0].clamp(0.0, 1.0),
                    out_rgb[1].clamp(0.0, 1.0),
                    out_rgb[2].clamp(0.0, 1.0),
                    1.0,
                )
            } else {
                let inv_a = 1.0 - src_a;
                let dst_r = target_rgba[off] as f32 / 255.0;
                let dst_g = target_rgba[off + 1] as f32 / 255.0;
                let dst_b = target_rgba[off + 2] as f32 / 255.0;
                let dst_a = target_rgba[off + 3] as f32 / 255.0;
                (
                    (out_rgb[0].clamp(0.0, 1.0) * src_a + dst_r * inv_a).clamp(0.0, 1.0),
                    (out_rgb[1].clamp(0.0, 1.0) * src_a + dst_g * inv_a).clamp(0.0, 1.0),
                    (out_rgb[2].clamp(0.0, 1.0) * src_a + dst_b * inv_a).clamp(0.0, 1.0),
                    (src_a + dst_a * inv_a).clamp(0.0, 1.0),
                )
            };

            target_rgba[off] = (final_r * 255.0 + 0.5).floor() as u8;
            target_rgba[off + 1] = (final_g * 255.0 + 0.5).floor() as u8;
            target_rgba[off + 2] = (final_b * 255.0 + 0.5).floor() as u8;
            target_rgba[off + 3] = (final_a * 255.0 + 0.5).floor() as u8;
        }
    }
}

/// Deterministic CPU reference execution of an HLE `SHADER_N64_RDP` `WGP1` stream.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_n64_hle_software(
    cmd_bytes: &[u8],
    base_w: u16,
    base_h: u16,
    target_w: u16,
    target_h: u16,
    scale: u8,
    tex_cache: &mut HashMap<u64, SwTexture>,
    virtual_rtt_rgba: &mut [Vec<u8>],
) -> (Vec<u8>, SwN64HleCounters) {
    let px_count = target_w as usize * target_h as usize;
    let byte_len = px_count * 4;
    let mut primary_rgba = vec![0u8; byte_len];
    for chunk in primary_rgba.chunks_exact_mut(4) {
        chunk[3] = 0xFF;
    }
    let mut depth_buf = vec![1.0f32; px_count];
    let mut cleared_primary = false;
    let mut cleared_rtt = vec![false; virtual_rtt_rgba.len()];

    let mut slot0 = SwN64Slot0::from_bytes(&default_n64_slot0_bytes(scale, base_w, base_h));
    let mut viewport = [0.0f32, 0.0, target_w as f32, target_h as f32, 0.0, 1.0];
    let mut scissor = [0i32, 0, target_w as i32, target_h as i32];
    let mut active_rt_id: u32 = 0;
    let mut bound_tex_hash: Option<u64> = None;
    let mut bound_rtt_slot: Option<usize> = None;
    let mut cur_vertices: Vec<u8> = Vec::new();
    let mut cur_stride: usize = N64_RDP_VERTEX_STRIDE as usize;
    let mut cur_indices: Vec<u8> = Vec::new();
    let mut cur_index_u32 = false;

    let mut counters = SwN64HleCounters {
        command_count: 0,
        pass_count: 0,
        draw_calls: 0,
        textures_uploaded: 0,
        texture_cache_hits: 0,
        rtt_captures: 0,
        rtt_binds: 0,
    };

    let resolve_slot = |rtt_id: u32, len: usize| -> usize {
        if (rtt_id as usize) < len {
            rtt_id as usize
        } else {
            (rtt_id as usize) % len.max(1)
        }
    };

    for cmd in GpuCommandIter::new(cmd_bytes) {
        counters.command_count += 1;
        match cmd.opcode {
            GpuCommandOpcode::BeginPass => {
                counters.pass_count += 1;
                if cmd.payload.len() >= 16 {
                    active_rt_id = rd_u32_le(cmd.payload, 0);
                    let clear_flags = rd_u32_le(cmd.payload, 4);
                    let clear_rgba = rd_u32_le(cmd.payload, 8);
                    let clear_depth = rd_f32_le(cmd.payload, 12).clamp(0.0, 1.0);
                    let clear_px = clear_rgba.to_le_bytes();

                    if active_rt_id >= 1 && !virtual_rtt_rgba.is_empty() {
                        let slot = resolve_slot(active_rt_id, virtual_rtt_rgba.len());
                        if virtual_rtt_rgba[slot].len() != byte_len {
                            virtual_rtt_rgba[slot].resize(byte_len, 0);
                            cleared_rtt[slot] = false;
                        }
                        let first_touch = !cleared_rtt[slot];
                        if first_touch || (clear_flags & 1) != 0 {
                            for chunk in virtual_rtt_rgba[slot].chunks_exact_mut(4) {
                                chunk.copy_from_slice(&clear_px);
                            }
                            cleared_rtt[slot] = true;
                        }
                        if first_touch || (clear_flags & 2) != 0 {
                            depth_buf.fill(clear_depth);
                        }
                    } else {
                        let first_touch = !cleared_primary;
                        if first_touch || (clear_flags & 1) != 0 {
                            for chunk in primary_rgba.chunks_exact_mut(4) {
                                chunk.copy_from_slice(&clear_px);
                            }
                            cleared_primary = true;
                        }
                        if first_touch || (clear_flags & 2) != 0 {
                            depth_buf.fill(clear_depth);
                        }
                    }
                }
                viewport = [0.0, 0.0, target_w as f32, target_h as f32, 0.0, 1.0];
                scissor = [0, 0, target_w as i32, target_h as i32];
            }
            GpuCommandOpcode::SetViewport if cmd.payload.len() >= 24 => {
                let s = scale as f32;
                viewport = [
                    rd_f32_le(cmd.payload, 0) * s,
                    rd_f32_le(cmd.payload, 4) * s,
                    (rd_f32_le(cmd.payload, 8) * s).max(1.0),
                    (rd_f32_le(cmd.payload, 12) * s).max(1.0),
                    rd_f32_le(cmd.payload, 16).clamp(0.0, 1.0),
                    rd_f32_le(cmd.payload, 20).clamp(0.0, 1.0),
                ];
            }
            GpuCommandOpcode::SetScissor if cmd.payload.len() >= 8 => {
                let s = scale as i32;
                let x = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]) as i32 * s;
                let y = u16::from_le_bytes([cmd.payload[2], cmd.payload[3]]) as i32 * s;
                let w = u16::from_le_bytes([cmd.payload[4], cmd.payload[5]]) as i32 * s;
                let h = u16::from_le_bytes([cmd.payload[6], cmd.payload[7]]) as i32 * s;
                scissor = [x, y, w, h];
            }
            GpuCommandOpcode::UploadTexture if cmd.payload.len() >= 20 => {
                let hash = u64::from_le_bytes(cmd.payload[0..8].try_into().unwrap_or([0; 8]));
                let tw = u16::from_le_bytes([cmd.payload[8], cmd.payload[9]]);
                let th = u16::from_le_bytes([cmd.payload[10], cmd.payload[11]]);
                let flags = u16::from_le_bytes([cmd.payload[14], cmd.payload[15]]);
                let data_len = rd_u32_le(cmd.payload, 16) as usize;
                let texels = &cmd.payload[20..cmd.payload.len().min(20 + data_len)];
                if tex_cache.contains_key(&hash) {
                    counters.texture_cache_hits += 1;
                } else {
                    if tex_cache.len() >= 256 {
                        if let Some(&evict_key) = tex_cache.keys().next() {
                            tex_cache.remove(&evict_key);
                        }
                    }
                    tex_cache.insert(
                        hash,
                        SwTexture {
                            width: tw.max(1),
                            height: th.max(1),
                            flags,
                            rgba: texels.to_vec(),
                        },
                    );
                    counters.textures_uploaded += 1;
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
            GpuCommandOpcode::BindVirtualRtt if cmd.payload.len() >= 8 => {
                let rtt_id = rd_u32_le(cmd.payload, 4);
                if !virtual_rtt_rgba.is_empty() {
                    bound_rtt_slot = Some(resolve_slot(rtt_id, virtual_rtt_rgba.len()));
                }
                bound_tex_hash = None;
                counters.rtt_binds += 1;
            }
            GpuCommandOpcode::CaptureVirtualRtt if cmd.payload.len() >= 4 => {
                let rtt_id = rd_u32_le(cmd.payload, 0);
                if !virtual_rtt_rgba.is_empty() {
                    let dst_slot = resolve_slot(rtt_id, virtual_rtt_rgba.len());
                    if active_rt_id == 0 {
                        virtual_rtt_rgba[dst_slot] = primary_rgba.clone();
                    } else {
                        let src_slot = resolve_slot(active_rt_id, virtual_rtt_rgba.len());
                        if src_slot != dst_slot {
                            let snap = virtual_rtt_rgba[src_slot].clone();
                            virtual_rtt_rgba[dst_slot] = snap;
                        }
                    }
                }
                counters.rtt_captures += 1;
            }
            GpuCommandOpcode::SetUniforms if cmd.payload.len() >= 8 => {
                let slot = rd_u32_le(cmd.payload, 0);
                let data_len = rd_u32_le(cmd.payload, 4) as usize;
                let data = &cmd.payload[8..cmd.payload.len().min(8 + data_len)];
                if slot == 0 && data.len() >= N64_RDP_UNIFORM_SLOT0_BYTES {
                    slot0 = SwN64Slot0::from_bytes(data);
                }
            }
            GpuCommandOpcode::UploadVertices if cmd.payload.len() >= 8 => {
                cur_stride =
                    u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]).max(48) as usize;
                cur_vertices.clear();
                cur_vertices.extend_from_slice(&cmd.payload[8..]);
            }
            GpuCommandOpcode::UploadIndices if cmd.payload.len() >= 8 => {
                let fmt = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                cur_index_u32 = fmt == 1;
                cur_indices.clear();
                cur_indices.extend_from_slice(&cmd.payload[8..]);
            }
            GpuCommandOpcode::DrawArrays if cmd.payload.len() >= 12 => {
                let topology = rd_u32_le(cmd.payload, 0);
                let first = rd_u32_le(cmd.payload, 4) as usize;
                let count = rd_u32_le(cmd.payload, 8) as usize;
                if count >= 3 && !cur_vertices.is_empty() {
                    counters.draw_calls += 1;
                    let rtt_tex_owned = bound_rtt_slot.and_then(|slot| {
                        let buf = virtual_rtt_rgba.get(slot)?;
                        if buf.len() >= byte_len {
                            Some(SwTexture {
                                width: target_w,
                                height: target_h,
                                flags: 0,
                                rgba: buf.clone(),
                            })
                        } else {
                            None
                        }
                    });
                    let active_tex: Option<&SwTexture> = rtt_tex_owned
                        .as_ref()
                        .or_else(|| bound_tex_hash.and_then(|h| tex_cache.get(&h)));

                    let target_buf: &mut [u8] = if active_rt_id >= 1 && !virtual_rtt_rgba.is_empty()
                    {
                        let slot = resolve_slot(active_rt_id, virtual_rtt_rgba.len());
                        if virtual_rtt_rgba[slot].len() != byte_len {
                            virtual_rtt_rgba[slot].resize(byte_len, 0);
                        }
                        &mut virtual_rtt_rgba[slot]
                    } else {
                        &mut primary_rgba
                    };

                    if topology == 4 {
                        for i in 0..count.saturating_sub(2) {
                            rasterize_hle_tri(
                                target_buf,
                                &mut depth_buf,
                                target_w,
                                target_h,
                                viewport,
                                scissor,
                                &slot0,
                                active_tex,
                                &cur_vertices,
                                cur_stride,
                                first + i,
                                first + i + 1,
                                first + i + 2,
                            );
                        }
                    } else {
                        let mut i = 0;
                        while i + 2 < count {
                            rasterize_hle_tri(
                                target_buf,
                                &mut depth_buf,
                                target_w,
                                target_h,
                                viewport,
                                scissor,
                                &slot0,
                                active_tex,
                                &cur_vertices,
                                cur_stride,
                                first + i,
                                first + i + 1,
                                first + i + 2,
                            );
                            i += 3;
                        }
                    }
                }
            }
            GpuCommandOpcode::DrawIndexed if cmd.payload.len() >= 16 => {
                let topology = rd_u32_le(cmd.payload, 0);
                let index_count = rd_u32_le(cmd.payload, 4) as usize;
                let first_index = rd_u32_le(cmd.payload, 8) as usize;
                let base_vertex = rd_u32_le(cmd.payload, 12) as i32;
                if index_count >= 3 && !cur_vertices.is_empty() && !cur_indices.is_empty() {
                    counters.draw_calls += 1;
                    let read_idx = |pos: usize| -> Option<usize> {
                        let raw = if cur_index_u32 {
                            let off = pos.checked_mul(4)?;
                            if off + 4 > cur_indices.len() {
                                return None;
                            }
                            rd_u32_le(&cur_indices, off) as i64
                        } else {
                            let off = pos.checked_mul(2)?;
                            if off + 2 > cur_indices.len() {
                                return None;
                            }
                            u16::from_le_bytes([cur_indices[off], cur_indices[off + 1]]) as i64
                        };
                        let adjusted = raw + base_vertex as i64;
                        if adjusted < 0 {
                            None
                        } else {
                            Some(adjusted as usize)
                        }
                    };

                    let rtt_tex_owned = bound_rtt_slot.and_then(|slot| {
                        let buf = virtual_rtt_rgba.get(slot)?;
                        if buf.len() >= byte_len {
                            Some(SwTexture {
                                width: target_w,
                                height: target_h,
                                flags: 0,
                                rgba: buf.clone(),
                            })
                        } else {
                            None
                        }
                    });
                    let active_tex: Option<&SwTexture> = rtt_tex_owned
                        .as_ref()
                        .or_else(|| bound_tex_hash.and_then(|h| tex_cache.get(&h)));

                    let target_buf: &mut [u8] = if active_rt_id >= 1 && !virtual_rtt_rgba.is_empty()
                    {
                        let slot = resolve_slot(active_rt_id, virtual_rtt_rgba.len());
                        if virtual_rtt_rgba[slot].len() != byte_len {
                            virtual_rtt_rgba[slot].resize(byte_len, 0);
                        }
                        &mut virtual_rtt_rgba[slot]
                    } else {
                        &mut primary_rgba
                    };

                    if topology == 4 {
                        for i in 0..index_count.saturating_sub(2) {
                            if let (Some(a), Some(b), Some(c)) = (
                                read_idx(first_index + i),
                                read_idx(first_index + i + 1),
                                read_idx(first_index + i + 2),
                            ) {
                                rasterize_hle_tri(
                                    target_buf,
                                    &mut depth_buf,
                                    target_w,
                                    target_h,
                                    viewport,
                                    scissor,
                                    &slot0,
                                    active_tex,
                                    &cur_vertices,
                                    cur_stride,
                                    a,
                                    b,
                                    c,
                                );
                            }
                        }
                    } else {
                        let mut i = 0;
                        while i + 2 < index_count {
                            if let (Some(a), Some(b), Some(c)) = (
                                read_idx(first_index + i),
                                read_idx(first_index + i + 1),
                                read_idx(first_index + i + 2),
                            ) {
                                rasterize_hle_tri(
                                    target_buf,
                                    &mut depth_buf,
                                    target_w,
                                    target_h,
                                    viewport,
                                    scissor,
                                    &slot0,
                                    active_tex,
                                    &cur_vertices,
                                    cur_stride,
                                    a,
                                    b,
                                    c,
                                );
                            }
                            i += 3;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    (primary_rgba, counters)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HostWgpuRenderer;
    use wasmulator_core_api::GpuCommandBuffer;

    #[test]
    fn n64_rdp_compute_lle_copy_mode_alpha_compare_default_blend_color_discards_transparent_texels()
    {
        // Regression for HelloWorldRDP16BPP Line 5:
        // Copy mode (`cycle_type = 2`) with `ALPHA_COMPARE_EN = 1` (`0x2F208000_00000001`)
        // and NO prior `SET_BLEND_COLOR` must default `blend_color.a` to `1.0`
        // (matching `n64-rcp` `RdpColors::default()` = `[0, 0, 0, 255]`), discarding
        // `alpha == 0` background texels while preserving `alpha == 1` glyph texels.
        assert!(
            N64_RDP_LLE_COMPUTE_WGSL.contains("var blend_color = vec4<f32>(0.0, 0.0, 0.0, 1.0);"),
            "N64_RDP_LLE_COMPUTE_WGSL must initialize blend_color.a to 1.0"
        );

        let fb_w: u32 = 160;
        let fb_h: u32 = 120;

        // 4 RGBA16 texels in row 0: [transparent black, opaque red, transparent black, opaque green]
        let mut tmem = vec![0u8; N64_RDP_TMEM_BYTES];
        // Texel 0: 0x0000 (alpha = 0)
        tmem[0] = 0x00;
        tmem[1] = 0x00;
        // Texel 1: 0xF801 (opaque red, alpha = 1)
        tmem[2] = 0xF8;
        tmem[3] = 0x01;
        // Texel 2: 0x0000 (alpha = 0)
        tmem[4] = 0x00;
        tmem[5] = 0x00;
        // Texel 3: 0x07C1 (opaque green, alpha = 1)
        tmem[6] = 0x07;
        tmem[7] = 0xC1;

        let cmds: [(u32, u32); 10] = [
            // SetColorImage: RGBA16, width = 160
            (0x3F00_0000 | (2 << 19) | (fb_w - 1), 0x0010_0000),
            // SetScissor: (0, 0) -> (160, 120)
            (0x2D00_0000, ((fb_w << 2) << 12) | (fb_h << 2)),
            // Fill yellow background (RGBA5551 0xFFC1)
            (0x2F00_0000 | (3 << 20), 0),
            (0x3700_0000, 0xFFC1_FFC1),
            (
                0x3600_0000 | (((fb_w - 1) << 2) << 12) | ((fb_h - 1) << 2),
                0,
            ),
            // SetTile RGBA16 line=1 tmem=0, SetTileSize (0,0)-(3,3)
            (0x3500_0000 | (2 << 19) | (1 << 9), 0),
            (0x3200_0000, ((3 << 2) << 12) | (3 << 2)),
            // Exact HelloWorldRDP16BPP Line 5 OTHER_MODES: Copy mode + ALPHA_COMPARE_EN = 1,
            // with NO prior SET_BLEND_COLOR.
            (0x2F20_8000, 0x0000_0001),
            // 2-word TextureRectangle (8..=11, 8..=11), dsdx=4.0 (Copy 1px/texel)
            (
                0x2400_0000 | ((11u32 << 2) << 12) | (11u32 << 2),
                ((8u32 << 2) << 12) | (8u32 << 2),
            ),
            (0, ((4u32 << 10) << 16) | (1u32 << 10)),
        ];

        let mut rdp1 = Vec::with_capacity(N64_RDP1_HEADER_BYTES + cmds.len() * 8);
        rdp1.extend_from_slice(&N64_RDP1_MAGIC.to_le_bytes());
        rdp1.extend_from_slice(&(cmds.len() as u32).to_le_bytes());
        rdp1.extend_from_slice(&fb_w.to_le_bytes());
        rdp1.extend_from_slice(&fb_h.to_le_bytes());
        rdp1.extend_from_slice(&0x0010_0000u32.to_le_bytes());
        rdp1.extend_from_slice(&2u32.to_le_bytes());
        rdp1.extend_from_slice(&0x0020_0000u32.to_le_bytes());
        rdp1.extend_from_slice(&1u32.to_le_bytes());
        for (hi, lo) in cmds {
            rdp1.extend_from_slice(&hi.to_le_bytes());
            rdp1.extend_from_slice(&lo.to_le_bytes());
        }

        // 1. Direct software reference (`execute_n64_rdp1_software`)
        let (sw_rgba, draw_calls) =
            execute_n64_rdp1_software(&rdp1, &tmem, fb_w as u16, fb_h as u16, 1, 0xFF00_0000, 1.0);
        assert_eq!(draw_calls, 2);

        // 2. Full WGP1 execution via both HostWgpuRenderer (WGSL compute) and software fallback
        let mut wgp1 = GpuCommandBuffer::with_capacity(8192);
        wgp1.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        wgp1.push_bind_pipeline(ShaderPipelineId::N64Rdp, N64_PIPELINE_FLAG_COMPUTE_LLE);
        wgp1.push_set_uniforms(N64_RDP_LLE_SLOT, &rdp1);
        wgp1.push_set_uniforms(N64_RDP_TMEM_SLOT, &tmem);
        wgp1.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();
        let host_res = host.execute_wgp1(wgp1.as_bytes(), 1).unwrap();
        let sw_res = sw.execute_wgp1(wgp1.as_bytes(), 1).unwrap();

        for (label, rgba, stride) in [
            ("execute_n64_rdp1_software", &sw_rgba, fb_w as usize),
            (
                "HostWgpuRenderer (compute WGSL)",
                &host_res.rgba,
                host_res.width as usize,
            ),
            (
                "HostWgpuRenderer (software fallback)",
                &sw_res.rgba,
                sw_res.width as usize,
            ),
        ] {
            let px = |x: usize, y: usize| -> [u8; 4] {
                let off = (y * stride + x) * 4;
                [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]]
            };
            // Transparent texels (x=8, x=10) must be discarded -> yellow background preserved!
            assert_eq!(
                px(8, 8),
                [255, 255, 0, 255],
                "{label}: alpha==0 texel at (8,8) must be discarded"
            );
            assert_eq!(
                px(10, 8),
                [255, 255, 0, 255],
                "{label}: alpha==0 texel at (10,8) must be discarded"
            );
            // Opaque texels (x=9 red, x=11 green) must pass alpha compare cleanly!
            assert_eq!(
                px(9, 8),
                [255, 0, 0, 255],
                "{label}: alpha==1 red texel at (9,8) must render"
            );
            assert_eq!(
                px(11, 8),
                [0, 255, 0, 255],
                "{label}: alpha==1 green texel at (11,8) must render"
            );
        }
    }
}
