// SPDX-License-Identifier: MIT
// Embedded SHADER_NDS_3D sources (WGSL + GLSL ES 3.00) synchronized byte-for-byte with
// src/renderer/shaders/nds_3d.wgsl and src/renderer/shaders/nds_3d.glsl for both Vite and Node tests.

export const NDS_3D_WGSL = `// SPDX-License-Identifier: MIT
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
`;

export const NDS_3D_GLSL = `#version 300 es
// SPDX-License-Identifier: MIT
// Dedicated Phase 4 WebGL2 GLSL ES 3.00 SHADER_NDS_3D pipeline:
// - Locked 48-byte vertex layout (a_clip_pos: vec4, a_color: vec4, a_uv: vec2, a_attr: vec2)
// - Locked Uniform Slot 0 (64 B std140 UBO): disp3dcnt, alpha_test_ref, w_buffer, internal_scale,
//   fog_color, fog_offset, fog_shift, fog_enable, edge_enable, clear_color
// - Locked Uniform Slot 1 (640 B std140 UBO): toon_table[32], edge_colors[8]
// - Supports W-buffering, 1-bit/5-bit alpha test, Modulate/Decal/Toon-Highlight/Shadow,
//   fog, edge marking, 1x-4x internal resolution scaling, and Virtual RTT sampling.
precision highp float;
precision highp int;

layout(std140) uniform Nds3dUniformSlot0 {
  uint disp3dcnt;
  uint alpha_test_ref;
  uint w_buffer;
  uint internal_scale;
  vec4 fog_color;
  float fog_offset;
  float fog_shift;
  float fog_enable;
  float edge_enable;
  vec4 clear_color;
} u0;

#ifdef VERTEX_SHADER

layout(location = 0) in vec4 a_clip_pos;
layout(location = 1) in vec4 a_color;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec2 a_attr;

out vec4 v_color;
out vec2 v_uv;
flat out uint v_poly_flags;
out float v_w_depth;

void main() {
  vec4 pos = a_clip_pos;
  float safe_w = abs(pos.w) < 0.00001 ? 1.0 : pos.w;
  if (u0.w_buffer != 0u) {
    // Linear W-buffering mapped cleanly into WebGL2 [-1, 1] NDC depth (matches WebGPU [0, 1])
    float w_norm = clamp(a_attr.y / 4096.0, 0.0, 1.0);
    pos.z = (w_norm * 2.0 - 1.0) * safe_w;
  }
  gl_Position = pos;
  v_color = a_color;
  v_uv = a_uv;
  v_poly_flags = uint(max(0.0, floor(a_attr.x + 0.5)));
  v_w_depth = a_attr.y;
}

#else

layout(std140) uniform Nds3dUniformSlot1 {
  vec4 toon_table[32];
  vec4 edge_colors[8];
} u1;

uniform sampler2D u_tex;

in vec4 v_color;
in vec2 v_uv;
flat in uint v_poly_flags;
in float v_w_depth;

out vec4 fragColor;

void main() {
  vec4 sampled_tex = texture(u_tex, v_uv);
  float depth_grad = fwidth(v_w_depth);

  uint flags = v_poly_flags;
  bool poly_textured = (flags & 1u) != 0u;
  uint poly_mode = (flags >> 1u) & 3u;
  bool poly_fog = (flags & 8u) != 0u;
  bool poly_alpha_test = (flags & 16u) != 0u;
  uint poly_id = (flags >> 6u) & 63u;

  bool tex_enabled = poly_textured && ((u0.disp3dcnt & 1u) != 0u);
  vec4 tex = tex_enabled ? sampled_tex : vec4(1.0, 1.0, 1.0, 1.0);

  vec3 rgb = v_color.rgb;
  float alpha = v_color.a;

  if (poly_mode == 0u) {
    // Mode 0: Modulate
    rgb = tex.rgb * v_color.rgb;
    alpha = tex.a * v_color.a;
  } else if (poly_mode == 1u) {
    // Mode 1: Decal
    rgb = mix(v_color.rgb, tex.rgb, tex.a);
    alpha = v_color.a;
  } else if (poly_mode == 2u) {
    // Mode 2: Toon / Highlight using Slot 1 toon_table[32]
    uint toon_idx = clamp(uint(floor(clamp(v_color.r, 0.0, 1.0) * 31.0 + 0.5)), 0u, 31u);
    vec3 toon_color = u1.toon_table[toon_idx].rgb;
    if ((u0.disp3dcnt & 2u) == 0u) {
      rgb = tex.rgb * toon_color;
    } else {
      rgb = clamp(tex.rgb * v_color.rgb + toon_color, vec3(0.0), vec3(1.0));
    }
    alpha = tex.a * v_color.a;
  } else {
    // Mode 3: Shadow polygon tint
    rgb = tex.rgb * v_color.rgb * 0.5;
    alpha = tex.a * v_color.a;
  }

  // 1-bit transparent texel discard & 5-bit NDS alpha test (alpha <= ALPHA_TEST_REF)
  if (alpha < (1.0 / 62.0)) {
    discard;
  }
  bool alpha_test_enabled = ((u0.disp3dcnt & 4u) != 0u) || poly_alpha_test;
  if (alpha_test_enabled) {
    float alpha5 = floor(clamp(alpha, 0.0, 1.0) * 31.0 + 0.5);
    if (alpha5 <= float(u0.alpha_test_ref & 31u)) {
      discard;
    }
  }

  // Edge marking using Slot 1 edge_colors[8] scaled cleanly by internal_scale (1..4)
  if ((u0.edge_enable > 0.5) && ((u0.disp3dcnt & 32u) != 0u)) {
    float scale_f = float(max(1u, u0.internal_scale));
    float edge_threshold = 48.0 / scale_f;
    if (depth_grad > edge_threshold) {
      uint edge_idx = (poly_id >> 3u) & 7u;
      rgb = mix(rgb, u1.edge_colors[edge_idx].rgb, 0.75);
    }
  }

  // Hardware-style depth fog (alpha-only or RGBA blend)
  if ((u0.fog_enable > 0.5) && ((u0.disp3dcnt & 128u) != 0u) && poly_fog) {
    float depth_norm = clamp(v_w_depth / 4096.0, 0.0, 1.0);
    float fog_span = max(0.0001, exp2(-clamp(u0.fog_shift, 0.0, 10.0)));
    float fog_factor = clamp((depth_norm - u0.fog_offset) / fog_span, 0.0, 1.0) * u0.fog_color.a;
    if ((u0.disp3dcnt & 64u) != 0u) {
      alpha = mix(alpha, u0.fog_color.a, fog_factor);
    } else {
      rgb = mix(rgb, u0.fog_color.rgb, fog_factor);
      alpha = mix(alpha, u0.fog_color.a, fog_factor);
    }
  }

  float _keep = u0.clear_color.a * 0.0;
  fragColor = vec4(clamp(rgb, vec3(0.0), vec3(1.0)), clamp(alpha + _keep, 0.0, 1.0));
}

#endif
`;

export function buildNds3dGlslVertexSource(): string {
  return NDS_3D_GLSL.replace("#version 300 es\n", "#version 300 es\n#define VERTEX_SHADER\n");
}

export function buildNds3dGlslFragmentSource(): string {
  return NDS_3D_GLSL;
}

/**
 * Alpha-preserving 1x-4x 3D composite shader for WebGPU `presentDual2D`:
 * blends transparent 3D color-target pixels cleanly over the active target display's
 * (Display 0 or Display 1) 2D layers while preserving full 1x-4x internal resolution,
 * honoring the nearest-sampled per-pixel Engine A continuous 8-bit 2D-over-3D alpha
 * occlusion mask (`pass3d = 1.0 - mask2d.a`, `out_alpha = texel.a * pass3d`, discarding
 * when `out_alpha < 0.004` so opaque 2D/OBJ/windowed pixels stay 100% on top while
 * semi-transparent 2D layers smoothly blend over 3D), and applying optional NDS LCD
 * gamma/color correction.
 */
export const NDS_3D_COMPOSITE_WGSL = `// SPDX-License-Identifier: MIT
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
@group(0) @binding(3) var u_mask2d_sampler: sampler;
@group(0) @binding(4) var u_mask2d_tex: texture_2d<f32>;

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

fn apply_lcd_gamma(color: vec3<f32>) -> vec3<f32> {
  let lin = pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.4));
  let corrected = vec3<f32>(
    lin.r * 0.88 + lin.g * 0.09 + lin.b * 0.03,
    lin.r * 0.05 + lin.g * 0.86 + lin.b * 0.09,
    lin.r * 0.02 + lin.g * 0.12 + lin.b * 0.86,
  );
  return pow(clamp(corrected, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let uv = mix(u.u_uv_rect.xy, u.u_uv_rect.zw, in.uv);
  // Sample both textures in uniform control flow before conditional discard.
  let mask2d = textureSample(u_mask2d_tex, u_mask2d_sampler, uv);
  let texel = textureSample(u_tex, u_sampler, uv);
  let pass3d = 1.0 - mask2d.a;
  let out_alpha = texel.a * pass3d;
  if (out_alpha < 0.004) {
    discard;
  }
  var color = texel.rgb;
  if (u.u_lcd_gamma != 0u) {
    color = apply_lcd_gamma(color);
  }
  return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), out_alpha);
}
`;

/**
 * Alpha-preserving 1x-4x 3D composite fragment shader for WebGL2 `presentDual2D`
 * honoring the nearest-sampled per-pixel Engine A continuous 8-bit 2D-over-3D alpha
 * occlusion mask (`pass3d = 1.0 - mask2d.a`, `outAlpha = texel.a * pass3d`, discarding
 * when `outAlpha < 0.004`).
 */
export const NDS_3D_COMPOSITE_GLSL_FRAG = `#version 300 es
// SPDX-License-Identifier: MIT
precision highp float;

uniform sampler2D u_tex;
uniform sampler2D u_mask2d_tex;
uniform vec4 u_uv_rect;
uniform uint u_lcd_gamma;

in vec2 v_uv;
out vec4 fragColor;

vec3 applyLcdGamma(vec3 color) {
  vec3 lin = pow(max(color, vec3(0.0)), vec3(2.4));
  vec3 corrected = vec3(
    lin.r * 0.88 + lin.g * 0.09 + lin.b * 0.03,
    lin.r * 0.05 + lin.g * 0.86 + lin.b * 0.09,
    lin.r * 0.02 + lin.g * 0.12 + lin.b * 0.86
  );
  return pow(clamp(corrected, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
}

void main() {
  vec2 uv = mix(u_uv_rect.xy, u_uv_rect.zw, v_uv);
  // u_tex (WebGL2 3D FBO) uses bottom-left origin (u_uv_rect flips V: 1 -> 0),
  // whereas u_mask2d_tex (CPU-uploaded 2D surface) uses top-left origin (V: 0 -> 1).
  vec2 mask_uv = vec2(uv.x, 1.0 - uv.y);
  vec4 mask2d = texture(u_mask2d_tex, mask_uv);
  vec4 texel = texture(u_tex, uv);
  float pass3d = 1.0 - mask2d.a;
  float outAlpha = texel.a * pass3d;
  if (outAlpha < 0.004) {
    discard;
  }
  vec3 color = texel.rgb;
  if (u_lcd_gamma != 0u) {
    color = applyLcdGamma(color);
  }
  fragColor = vec4(clamp(color, vec3(0.0), vec3(1.0)), outAlpha);
}
`;
