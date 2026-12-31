#version 300 es
// SPDX-License-Identifier: MIT
// Dedicated Phase 16 WebGL2 GLSL ES 3.00 SHADER_SATURN_VDP1 pipeline (ShaderPipelineId = 6):
// - Locked 48-byte SaturnVdp1Vertex layout (a_pos, a_uv_tex, a_gouraud_color)
// - Locked Uniform Slot 0 (64 B std140 UBO): viewport_params, clip_rect, color_offset, flags_ext
// - Full visual parity with saturn_vdp1.wgsl: distorted-quad projective UV recovery,
//   clipping windows, checkerboard mesh dither vs smooth 50% alpha toggle, half-luminance,
//   half-transparent, Gouraud shading, shadow sprites, VDP2 color offset & ratio/additive
//   compositing, 1x-4x internal resolution scaling, and VDP1 Virtual RTT blitting.
precision highp float;
precision highp int;

layout(std140) uniform SaturnVdp1UniformSlot0 {
  vec4 viewport_params;
  vec4 clip_rect;
  vec4 color_offset;
  uvec4 flags_ext;
} u0;

#ifdef VERTEX_SHADER

layout(location = 0) in vec4 a_pos;
layout(location = 1) in vec4 a_uv_tex;
layout(location = 2) in vec4 a_gouraud_color;

out vec2 v_uv_q;
out float v_q_persp;
out float v_tex_mode_f;
out float v_mesh_flags_f;
out vec4 v_gouraud_color;

void main() {
  float depth_z = clamp(a_pos.z, 0.0, 1.0);
  gl_Position = vec4(a_pos.x, a_pos.y, depth_z * 2.0 - 1.0, 1.0);
  v_uv_q = a_uv_tex.xy;
  v_q_persp = max(a_pos.w, 0.000001);
  v_tex_mode_f = a_uv_tex.z;
  v_mesh_flags_f = a_uv_tex.w;
  v_gouraud_color = a_gouraud_color;
}

#else

uniform sampler2D u_tex;

in vec2 v_uv_q;
in float v_q_persp;
in float v_tex_mode_f;
in float v_mesh_flags_f;
in vec4 v_gouraud_color;

out vec4 fragColor;

void main() {
  uint tex_mode = uint(max(0.0, floor(v_tex_mode_f + 0.5)));
  uint mesh_flags = uint(max(0.0, floor(v_mesh_flags_f + 0.5)));
  uint blend_mode = u0.flags_ext.y;

  // Distorted-quad projective UV recovery; flip V for WebGL2 FBO Virtual RTT (tex_mode == 3)
  vec2 uv = v_uv_q / max(v_q_persp, 0.000001);
  vec2 sample_uv = (tex_mode == 3u) ? vec2(uv.x, 1.0 - uv.y) : uv;
  vec4 sampled = texture(u_tex, sample_uv);

  // Convert WebGL2 bottom-left gl_FragCoord.y to top-left screen coordinates for clipping & mesh
  float internal_scale = max(u0.viewport_params.z, 1.0);
  float target_h = max(1.0, u0.viewport_params.y) * internal_scale;
  float top_y = max(0.0, target_h - gl_FragCoord.y);
  vec2 base_pos = vec2(gl_FragCoord.x, top_y) / internal_scale;

  uint flags = u0.flags_ext.z;
  bool clip_inside = (flags & 1u) != 0u;
  bool clip_outside = (flags & 2u) != 0u;
  bool in_clip_rect =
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

  vec3 rgb = clamp(v_gouraud_color.rgb, vec3(0.0), vec3(1.0));
  float alpha = clamp(v_gouraud_color.a, 0.0, 1.0);

  if (tex_mode != 0u) {
    if (sampled.a < 0.01) {
      discard;
    }
    rgb = sampled.rgb;
    alpha = sampled.a * clamp(v_gouraud_color.a, 0.0, 1.0);
  }

  // Mesh transparency: checkerboard dither vs smooth 50% alpha toggle
  if ((mesh_flags & 1u) != 0u) {
    bool smooth_mesh =
      ((mesh_flags & 2u) != 0u) ||
      (u0.viewport_params.w >= 0.5) ||
      ((flags & 4u) != 0u);
    if (smooth_mesh) {
      alpha = alpha * 0.5;
    } else {
      uint cx = uint(floor(max(0.0, gl_FragCoord.x)));
      uint cy = uint(floor(max(0.0, top_y)));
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
    rgb = clamp(rgb + v_gouraud_color.rgb, vec3(0.0), vec3(1.0));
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
  bool is_shadow = ((mesh_flags & 32u) != 0u) || (blend_mode == 4u);
  if (is_shadow) {
    rgb = vec3(0.0, 0.0, 0.0);
    alpha = 0.5;
  } else {
    // VDP2 Color Offset (color_offset.rgb)
    rgb = clamp(rgb + u0.color_offset.rgb, vec3(0.0), vec3(1.0));
    if ((flags & 8u) != 0u) {
      rgb = rgb * 0.5;
    }
  }

  // Keep all 64 bytes of Uniform Slot 0 statically live
  float _keep = (u0.viewport_params.x + u0.viewport_params.y + float(u0.flags_ext.x + u0.flags_ext.w)) * 0.0;
  fragColor = vec4(clamp(rgb, vec3(0.0), vec3(1.0)), clamp(alpha + _keep, 0.0, 1.0));
}

#endif
