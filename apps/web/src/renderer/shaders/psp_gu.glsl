#version 300 es
// SPDX-License-Identifier: MIT
// Dedicated Phase 5 WebGL2 GLSL ES 3.00 SHADER_PSP_GU pipeline:
// - Locked 64-byte vertex layout (a_clip_pos: vec4, a_color: vec4, a_specular: vec4, a_uv: vec2, a_attr: vec2)
// - Locked Uniform Slot 0 (128 B std140 UBO): gu_flags, alpha_params, color_test_ref, color_test_mask,
//   tex_env_color, fog_color, fog_params, ambient_color, clear_color, blend_fix_a, blend_fix_b
// - Supports all 5 PSP TFX modes (MODULATE/DECAL/BLEND/REPLACE/ADD), TEX_ALPHA, 2x color double,
//   separate specular, eye-space fog (bypassed in 2D Through mode), masked 8-bit alpha test
//   (all 8 compare ops), 24-bit masked color test (all 4 ops), clear mode, 1x-4x internal scaling,
//   and Virtual EDRAM RTT sampling.
precision highp float;
precision highp int;

layout(std140) uniform PspGuUniformSlot0 {
  uint gu_flags;
  uint alpha_params;
  uint color_test_ref;
  uint color_test_mask;
  vec4 tex_env_color;
  vec4 fog_color;
  vec4 fog_params;
  vec4 ambient_color;
  vec4 clear_color;
  vec4 blend_fix_a;
  vec4 blend_fix_b;
} u0;

#ifdef VERTEX_SHADER

layout(location = 0) in vec4 a_clip_pos;
layout(location = 1) in vec4 a_color;
layout(location = 2) in vec4 a_specular;
layout(location = 3) in vec2 a_uv;
layout(location = 4) in vec2 a_attr;

out vec4 v_color;
out vec4 v_specular;
out vec2 v_uv;
flat out uint v_attr_flags;

void main() {
  gl_Position = a_clip_pos;
  v_color = a_color;
  v_specular = a_specular;
  v_uv = a_uv;
  v_attr_flags = uint(max(0.0, floor(a_attr.x + 0.5)));
}

#else

uniform sampler2D u_tex;

in vec4 v_color;
in vec4 v_specular;
in vec2 v_uv;
flat in uint v_attr_flags;

out vec4 fragColor;

bool pspAlphaTestPass(uint func, uint val, uint refVal) {
  if (func == 0u) {
    return false; // NEVER
  } else if (func == 1u) {
    return true; // ALWAYS
  } else if (func == 2u) {
    return val == refVal; // EQUAL
  } else if (func == 3u) {
    return val != refVal; // NOTEQUAL
  } else if (func == 4u) {
    return val < refVal; // LESS
  } else if (func == 5u) {
    return val <= refVal; // LEQUAL
  } else if (func == 6u) {
    return val > refVal; // GREATER
  }
  return val >= refVal; // GEQUAL (7)
}

bool pspColorTestPass(uint func, uint val, uint refVal) {
  if (func == 0u) {
    return false; // NEVER
  } else if (func == 1u) {
    return true; // ALWAYS
  } else if (func == 2u) {
    return val == refVal; // EQUAL
  }
  return val != refVal; // NOTEQUAL (3)
}

void main() {
  vec4 sampled_tex = texture(u_tex, v_uv);

  uint flags = v_attr_flags;
  bool v_textured = (flags & 1u) != 0u;
  uint tex_func = (flags >> 1u) & 7u;
  bool tex_alpha = (flags & 16u) != 0u;
  bool tex_double = (flags & 32u) != 0u;
  bool v_fog = (flags & 64u) != 0u;
  bool v_alpha_test = (flags & 128u) != 0u;
  uint v_alpha_func = (flags >> 8u) & 7u;
  bool v_color_test = (flags & 2048u) != 0u;
  uint v_color_func = (flags >> 12u) & 3u;
  bool through_mode = (flags & 16384u) != 0u;
  bool sep_spec = (flags & 32768u) != 0u;

  bool clear_mode = (u0.gu_flags & 256u) != 0u;

  vec3 rgb = v_color.rgb;
  float alpha = v_color.a;

  if (!clear_mode) {
    bool tex_enabled = v_textured && ((u0.gu_flags & 1u) != 0u);
    if (tex_enabled) {
      float color_scale = tex_double ? 2.0 : 1.0;
      if (tex_func == 0u) {
        // 0: MODULATE
        rgb = v_color.rgb * sampled_tex.rgb * color_scale;
        alpha = tex_alpha ? (v_color.a * sampled_tex.a) : v_color.a;
      } else if (tex_func == 1u) {
        // 1: DECAL
        rgb = (tex_alpha ? mix(v_color.rgb, sampled_tex.rgb, sampled_tex.a) : sampled_tex.rgb) * color_scale;
        alpha = v_color.a;
      } else if (tex_func == 2u) {
        // 2: BLEND
        rgb = mix(v_color.rgb, u0.tex_env_color.rgb, sampled_tex.rgb) * color_scale;
        alpha = tex_alpha ? (v_color.a * sampled_tex.a) : v_color.a;
      } else if (tex_func == 3u) {
        // 3: REPLACE
        rgb = sampled_tex.rgb * color_scale;
        alpha = tex_alpha ? sampled_tex.a : v_color.a;
      } else {
        // 4: ADD
        rgb = (v_color.rgb + sampled_tex.rgb) * color_scale;
        alpha = tex_alpha ? (v_color.a * sampled_tex.a) : v_color.a;
      }
      rgb = clamp(rgb, vec3(0.0), vec3(1.0));
      alpha = clamp(alpha, 0.0, 1.0);
    }

    // Separate specular contribution added after TFX
    if (sep_spec) {
      rgb = clamp(rgb + v_specular.rgb, vec3(0.0), vec3(1.0));
    }

    // Eye-space linear fog (bypassed in 2D Through mode)
    if (!through_mode && v_fog && ((u0.gu_flags & 4u) != 0u) && (u0.fog_params.z > 0.5)) {
      float fog_coef = clamp((u0.fog_params.x - v_specular.w) * u0.fog_params.y, 0.0, 1.0);
      rgb = mix(u0.fog_color.rgb, rgb, fog_coef);
    }

    // Masked 8-bit PSP alpha test
    bool alpha_test_on = v_alpha_test || ((u0.gu_flags & 8u) != 0u);
    if (alpha_test_on) {
      uint alpha_ref = u0.alpha_params & 255u;
      uint alpha_mask = (u0.alpha_params >> 8u) & 255u;
      uint alpha_func = v_alpha_test ? v_alpha_func : ((u0.alpha_params >> 16u) & 7u);
      uint a8 = uint(floor(clamp(alpha, 0.0, 1.0) * 255.0 + 0.5)) & alpha_mask;
      if (!pspAlphaTestPass(alpha_func, a8, alpha_ref & alpha_mask)) {
        discard;
      }
    }

    // Masked 24-bit PSP color test (0x00BBGGRR)
    bool color_test_on = v_color_test || ((u0.gu_flags & 64u) != 0u);
    if (color_test_on) {
      uint color_func = v_color_test ? v_color_func : 1u;
      uint r8 = uint(floor(clamp(rgb.r, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
      uint g8 = uint(floor(clamp(rgb.g, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
      uint b8 = uint(floor(clamp(rgb.b, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
      uint mask_bgr = u0.color_test_mask & 0x00ffffffu;
      uint val_bgr = (r8 | (g8 << 8u) | (b8 << 16u)) & mask_bgr;
      uint ref_bgr = u0.color_test_ref & mask_bgr;
      if (!pspColorTestPass(color_func, val_bgr, ref_bgr)) {
        discard;
      }
    }
  }

  float _keep = (u0.ambient_color.a + u0.clear_color.a + u0.blend_fix_a.a + u0.blend_fix_b.a) * 0.0;
  fragColor = vec4(clamp(rgb, vec3(0.0), vec3(1.0)), clamp(alpha + _keep, 0.0, 1.0));
}

#endif
