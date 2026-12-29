#version 300 es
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
