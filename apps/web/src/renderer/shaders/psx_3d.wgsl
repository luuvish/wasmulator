// SPDX-License-Identifier: MIT
// Dedicated Phase 8 WebGPU WGSL SHADER_PSX_3D pipeline (ShaderPipelineId = 3):
// - Locked 48-byte vertex layout (clip_pos: vec4, color: vec4, uv: vec2, attr: vec2)
// - Locked Uniform Slot 0 (64 B): psx_flags, tex_window, internal_scale, blend_mode,
//   draw_area, display_area, clear_color
// - Supports 1x-4x internal resolution scaling, flat/Gouraud shading, textured primitives
//   (15-bit/CLUT/direct RGBA8888 with STP alpha encoding), GP0(E2) texture window mask/offset,
//   PSX color modulation (tex * color * 2.0), 4 PSX semi-transparency blend modes
//   (0.5B+0.5F, B+F, B-F, B+0.25F), transparent black (0x0000) alpha-test discard,
//   optional PGXP perspective-correct w interpolation, optional 4x4 PSX Bayer dithering /
//   24-bit True Color, and 1 MiB VRAM GPU->GPU Virtual RTT sampling.

struct Psx3dUniformSlot0 {
  psx_flags: u32,
  tex_window: u32,
  internal_scale: u32,
  blend_mode: u32,
  draw_area: vec4<f32>,
  display_area: vec4<f32>,
  clear_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u0: Psx3dUniformSlot0;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsIn {
  @location(0) clip_pos: vec4<f32>,
  @location(1) color: vec4<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) attr: vec2<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) @interpolate(flat) poly_flags: u32,
  @location(3) pgxp_depth: f32,
};

fn psx_bayer_4x4(x: u32, y: u32) -> f32 {
  var table = array<f32, 16>(
    -4.0,  0.0, -3.0,  1.0,
     2.0, -2.0,  3.0, -1.0,
    -3.0,  1.0, -4.0,  0.0,
     3.0, -1.0,  2.0, -2.0,
  );
  return table[((y & 3u) << 2u) | (x & 3u)];
}

@vertex
fn vs_psx_3d(in: VsIn) -> VsOut {
  var out: VsOut;
  var pos = in.clip_pos;
  let pgxp_on = (u0.psx_flags & 1u) != 0u;
  if (!pgxp_on && abs(pos.w) >= 0.00001) {
    // Authentic PS1 affine projection when PGXP is disabled (w = 1.0)
    pos = vec4<f32>(pos.x / pos.w, pos.y / pos.w, pos.z / pos.w, 1.0);
  }
  let safe_w = select(pos.w, 1.0, abs(pos.w) < 0.00001);
  // Map OpenGL-style clip Z in [-w, w] cleanly into WebGPU [0, w] depth range
  pos.z = (pos.z + safe_w) * 0.5;
  out.pos = pos;
  out.color = in.color;
  out.uv = in.uv;
  out.poly_flags = u32(max(0.0, floor(in.attr.x + 0.5)));
  out.pgxp_depth = in.attr.y;
  return out;
}

@fragment
fn fs_psx_3d(in: VsOut) -> @location(0) vec4<f32> {
  // Apply GP0(E2) texture window mask & offset in uniform control flow prior to sampling
  let mask_x = u0.tex_window & 31u;
  let mask_y = (u0.tex_window >> 5u) & 31u;
  let off_x = (u0.tex_window >> 10u) & 31u;
  let off_y = (u0.tex_window >> 15u) & 31u;

  var sample_uv = in.uv;
  if ((mask_x != 0u) || (mask_y != 0u)) {
    let tex_dim = max(vec2<f32>(textureDimensions(u_tex)), vec2<f32>(1.0, 1.0));
    let u_px = u32(i32(floor(in.uv.x * tex_dim.x))) & 255u;
    let v_px = u32(i32(floor(in.uv.y * tex_dim.y))) & 255u;
    let u_win = (u_px & (~(mask_x * 8u) & 255u)) | ((off_x & mask_x) * 8u);
    let v_win = (v_px & (~(mask_y * 8u) & 255u)) | ((off_y & mask_y) * 8u);
    sample_uv = (vec2<f32>(f32(u_win), f32(v_win)) + vec2<f32>(0.5, 0.5)) / tex_dim;
  }

  let sampled_tex = textureSample(u_tex, u_sampler, sample_uv);

  let flags = in.poly_flags;
  let v_textured = (flags & 1u) != 0u;
  let raw_tex = (flags & 2u) != 0u;
  let v_semi = (flags & 4u) != 0u;
  let v_dither = (flags & 32u) != 0u;
  let alpha_test_discard = (flags & 2048u) != 0u;

  let tex_enabled = v_textured && ((u0.psx_flags & 32u) == 0u);
  var rgb = clamp(in.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  var is_stp = true;

  if (tex_enabled) {
    // Discard PSX transparent black texels (15-bit 0x0000 -> alpha = 0.0)
    if (alpha_test_discard && (sampled_tex.a < 0.05)) {
      discard;
    }
    // PSX bit 15 (STP): texel.a >= 0.75 => STP=1 (semi-transparent eligible); 0.05..0.75 => STP=0 (opaque)
    is_stp = sampled_tex.a >= 0.75;
    if (raw_tex) {
      rgb = sampled_tex.rgb;
    } else {
      // PSX hardware color modulation: tex * vertex_color * 2.0 (0x80 = 0.5 is neutral 1.0x)
      rgb = clamp(sampled_tex.rgb * in.color.rgb * 2.0, vec3<f32>(0.0), vec3<f32>(1.0));
    }
  }

  // Optional 4x4 PSX Bayer dithering & 15-bit RGB555 quantization (bypassed in 24-bit True Color)
  let true_color_24 = (u0.psx_flags & 4u) != 0u;
  if (!true_color_24) {
    let dither_on = ((u0.psx_flags & 2u) != 0u) && v_dither;
    if (dither_on) {
      let scale_f = f32(max(1u, u0.internal_scale));
      let dx = u32(floor(max(0.0, in.pos.x) / scale_f)) & 3u;
      let dy = u32(floor(max(0.0, in.pos.y) / scale_f)) & 3u;
      let dither_off = psx_bayer_4x4(dx, dy);
      let c8 = clamp(floor(rgb * 255.0 + 0.5) + vec3<f32>(dither_off), vec3<f32>(0.0), vec3<f32>(255.0));
      rgb = floor(c8 / 8.0) / 31.0;
    } else {
      rgb = floor(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 31.0 + 0.5) / 31.0;
    }
  }

  // Sub-pass filtering (for exact 2-pass Mode 2 textured primitives with mixed STP=0/STP=1)
  let pixel_semi = v_semi && is_stp;
  let opaque_pass_only = (u0.psx_flags & 128u) != 0u;
  let semi_pass_only = (u0.psx_flags & 256u) != 0u;
  if (opaque_pass_only && pixel_semi) {
    discard;
  }
  if (semi_pass_only && !pixel_semi) {
    discard;
  }

  // Encode output RGBA for the active hardware blend pipeline:
  // 0 = Opaque, 1 = 0.5B+0.5F, 2 = B+F, 3 = B-F, 4 = B+0.25F
  var out_rgb = rgb;
  var out_a = 1.0;
  if (pixel_semi && (u0.blend_mode != 0u)) {
    if (u0.blend_mode == 1u) {
      out_rgb = rgb * 0.5;
      out_a = 0.5;
    } else if (u0.blend_mode == 2u) {
      out_rgb = rgb;
      out_a = 0.0;
    } else if (u0.blend_mode == 3u) {
      out_rgb = rgb;
      out_a = 0.0;
    } else {
      out_rgb = rgb * 0.25;
      out_a = 0.0;
    }
  }

  // Keep locked 64-byte Uniform Slot 0 layout statically live
  let _keep = (u0.draw_area.x + u0.display_area.x + u0.clear_color.a + in.pgxp_depth) * 0.0;
  return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(out_a + _keep, 0.0, 1.0));
}
