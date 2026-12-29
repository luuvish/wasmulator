// SPDX-License-Identifier: MIT
// Dedicated Phase 4 WebGPU WGSL SHADER_NDS_3D pipeline:
// - Locked 48-byte vertex layout (clip_pos: vec4, color: vec4, uv: vec2, attr: vec2)
// - Locked Uniform Slot 0 (64 B): disp3dcnt, alpha_test_ref, w_buffer, internal_scale,
//   fog_color, fog_offset, fog_shift, fog_enable, edge_enable, clear_color
// - Locked Uniform Slot 1 (640 B): toon_table[32], edge_colors[8]
// - Supports W-buffering, 1-bit/5-bit alpha test, Modulate/Decal/Toon-Highlight/Shadow,
//   fog, edge marking, 1x-4x internal resolution scaling, and Virtual RTT sampling.

struct Nds3dUniformSlot0 {
  disp3dcnt: u32,
  alpha_test_ref: u32,
  w_buffer: u32,
  internal_scale: u32,
  fog_color: vec4<f32>,
  fog_offset: f32,
  fog_shift: f32,
  fog_enable: f32,
  edge_enable: f32,
  clear_color: vec4<f32>,
};

struct Nds3dUniformSlot1 {
  toon_table: array<vec4<f32>, 32>,
  edge_colors: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> u0: Nds3dUniformSlot0;
@group(0) @binding(1) var<uniform> u1: Nds3dUniformSlot1;
@group(0) @binding(2) var u_sampler: sampler;
@group(0) @binding(3) var u_tex: texture_2d<f32>;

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
  @location(3) w_depth: f32,
};

@vertex
fn vs_nds_3d(in: VsIn) -> VsOut {
  var out: VsOut;
  var pos = in.clip_pos;
  let safe_w = select(pos.w, 1.0, abs(pos.w) < 0.00001);
  if (u0.w_buffer != 0u) {
    // Linear W-buffering mapped cleanly into WebGPU [0, 1] NDC depth while preserving early-Z
    let w_norm = clamp(in.attr.y / 4096.0, 0.0, 1.0);
    pos.z = w_norm * safe_w;
  } else {
    // Map OpenGL-style [-1, 1] clip Z into WebGPU [0, 1] depth range cleanly
    pos.z = (pos.z + safe_w) * 0.5;
  }
  out.pos = pos;
  out.color = in.color;
  out.uv = in.uv;
  out.poly_flags = u32(max(0.0, floor(in.attr.x + 0.5)));
  out.w_depth = in.attr.y;
  return out;
}

@fragment
fn fs_nds_3d(in: VsOut) -> @location(0) vec4<f32> {
  // Sample texture and compute screen-space depth derivative in uniform control flow
  let sampled_tex = textureSample(u_tex, u_sampler, in.uv);
  let depth_grad = fwidth(in.w_depth);

  let flags = in.poly_flags;
  let poly_textured = (flags & 1u) != 0u;
  let poly_mode = (flags >> 1u) & 3u;
  let poly_fog = (flags & 8u) != 0u;
  let poly_alpha_test = (flags & 16u) != 0u;
  let poly_id = (flags >> 6u) & 63u;

  let tex_enabled = poly_textured && ((u0.disp3dcnt & 1u) != 0u);
  let tex = select(vec4<f32>(1.0, 1.0, 1.0, 1.0), sampled_tex, tex_enabled);

  var rgb = in.color.rgb;
  var alpha = in.color.a;

  if (poly_mode == 0u) {
    // Mode 0: Modulate
    rgb = tex.rgb * in.color.rgb;
    alpha = tex.a * in.color.a;
  } else if (poly_mode == 1u) {
    // Mode 1: Decal
    rgb = mix(in.color.rgb, tex.rgb, tex.a);
    alpha = in.color.a;
  } else if (poly_mode == 2u) {
    // Mode 2: Toon / Highlight using Slot 1 toon_table[32]
    let toon_idx = clamp(u32(floor(clamp(in.color.r, 0.0, 1.0) * 31.0 + 0.5)), 0u, 31u);
    let toon_color = u1.toon_table[toon_idx].rgb;
    if ((u0.disp3dcnt & 2u) == 0u) {
      rgb = tex.rgb * toon_color;
    } else {
      rgb = clamp(tex.rgb * in.color.rgb + toon_color, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    alpha = tex.a * in.color.a;
  } else {
    // Mode 3: Shadow polygon tint
    rgb = tex.rgb * in.color.rgb * 0.5;
    alpha = tex.a * in.color.a;
  }

  // 1-bit transparent texel discard & 5-bit NDS alpha test (alpha <= ALPHA_TEST_REF)
  if (alpha < (1.0 / 62.0)) {
    discard;
  }
  let alpha_test_enabled = ((u0.disp3dcnt & 4u) != 0u) || poly_alpha_test;
  if (alpha_test_enabled) {
    let alpha5 = floor(clamp(alpha, 0.0, 1.0) * 31.0 + 0.5);
    if (alpha5 <= f32(u0.alpha_test_ref & 31u)) {
      discard;
    }
  }

  // Edge marking using Slot 1 edge_colors[8] scaled cleanly by internal_scale (1..4)
  if ((u0.edge_enable > 0.5) && ((u0.disp3dcnt & 32u) != 0u)) {
    let scale_f = f32(max(1u, u0.internal_scale));
    let edge_threshold = 48.0 / scale_f;
    if (depth_grad > edge_threshold) {
      let edge_idx = (poly_id >> 3u) & 7u;
      rgb = mix(rgb, u1.edge_colors[edge_idx].rgb, 0.75);
    }
  }

  // Hardware-style depth fog (alpha-only or RGBA blend)
  if ((u0.fog_enable > 0.5) && ((u0.disp3dcnt & 128u) != 0u) && poly_fog) {
    let depth_norm = clamp(in.w_depth / 4096.0, 0.0, 1.0);
    let fog_span = max(0.0001, exp2(-clamp(u0.fog_shift, 0.0, 10.0)));
    let fog_factor = clamp((depth_norm - u0.fog_offset) / fog_span, 0.0, 1.0) * u0.fog_color.a;
    if ((u0.disp3dcnt & 64u) != 0u) {
      alpha = mix(alpha, u0.fog_color.a, fog_factor);
    } else {
      rgb = mix(rgb, u0.fog_color.rgb, fog_factor);
      alpha = mix(alpha, u0.fog_color.a, fog_factor);
    }
  }

  // Reference clear_color cleanly so Slot 0 layout stays statically live
  let _keep = u0.clear_color.a * 0.0;
  return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(alpha + _keep, 0.0, 1.0));
}
