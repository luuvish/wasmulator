// SPDX-License-Identifier: MIT
// Embedded SHADER_PSP_GU sources (WGSL + GLSL ES 3.00) synchronized byte-for-byte with
// src/renderer/shaders/psp_gu.wgsl and src/renderer/shaders/psp_gu.glsl for both Vite and Node tests.

export const PSP_GU_WGSL = `// SPDX-License-Identifier: MIT
// Dedicated Phase 5 WebGPU WGSL SHADER_PSP_GU pipeline:
// - Locked 64-byte vertex layout (clip_pos: vec4, color: vec4, specular: vec4, uv: vec2, attr: vec2)
// - Locked Uniform Slot 0 (128 B): gu_flags, alpha_params, color_test_ref, color_test_mask,
//   tex_env_color, fog_color, fog_params, ambient_color, clear_color, blend_fix_a, blend_fix_b
// - Supports all 5 PSP TFX modes (MODULATE/DECAL/BLEND/REPLACE/ADD), TEX_ALPHA, 2x color double,
//   separate specular, eye-space fog (bypassed in 2D Through mode), masked 8-bit alpha test
//   (all 8 compare ops), 24-bit masked color test (all 4 ops), clear mode, 1x-4x internal scaling,
//   and Virtual EDRAM RTT sampling.

struct PspGuUniformSlot0 {
  gu_flags: u32,
  alpha_params: u32,
  color_test_ref: u32,
  color_test_mask: u32,
  tex_env_color: vec4<f32>,
  fog_color: vec4<f32>,
  fog_params: vec4<f32>,
  ambient_color: vec4<f32>,
  clear_color: vec4<f32>,
  blend_fix_a: vec4<f32>,
  blend_fix_b: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u0: PspGuUniformSlot0;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsIn {
  @location(0) clip_pos: vec4<f32>,
  @location(1) color: vec4<f32>,
  @location(2) specular: vec4<f32>,
  @location(3) uv: vec2<f32>,
  @location(4) attr: vec2<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) specular: vec4<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) @interpolate(flat) attr_flags: u32,
};

fn psp_alpha_test_pass(func: u32, val: u32, ref_val: u32) -> bool {
  if (func == 0u) {
    return false; // NEVER
  } else if (func == 1u) {
    return true; // ALWAYS
  } else if (func == 2u) {
    return val == ref_val; // EQUAL
  } else if (func == 3u) {
    return val != ref_val; // NOTEQUAL
  } else if (func == 4u) {
    return val < ref_val; // LESS
  } else if (func == 5u) {
    return val <= ref_val; // LEQUAL
  } else if (func == 6u) {
    return val > ref_val; // GREATER
  }
  return val >= ref_val; // GEQUAL (7)
}

fn psp_color_test_pass(func: u32, val: u32, ref_val: u32) -> bool {
  if (func == 0u) {
    return false; // NEVER
  } else if (func == 1u) {
    return true; // ALWAYS
  } else if (func == 2u) {
    return val == ref_val; // EQUAL
  }
  return val != ref_val; // NOTEQUAL (3)
}

@vertex
fn vs_psp_gu(in: VsIn) -> VsOut {
  var out: VsOut;
  var pos = in.clip_pos;
  let safe_w = select(pos.w, 1.0, abs(pos.w) < 0.00001);
  // Map OpenGL-style clip Z in [-w, w] cleanly into WebGPU [0, w] depth range
  pos.z = (pos.z + safe_w) * 0.5;
  out.pos = pos;
  out.color = in.color;
  out.specular = in.specular;
  out.uv = in.uv;
  out.attr_flags = u32(max(0.0, floor(in.attr.x + 0.5)));
  return out;
}

@fragment
fn fs_psp_gu(in: VsOut) -> @location(0) vec4<f32> {
  // Sample texture in uniform control flow prior to any conditional discard
  let sampled_tex = textureSample(u_tex, u_sampler, in.uv);

  let flags = in.attr_flags;
  let v_textured = (flags & 1u) != 0u;
  let tex_func = (flags >> 1u) & 7u;
  let tex_alpha = (flags & 16u) != 0u;
  let tex_double = (flags & 32u) != 0u;
  let v_fog = (flags & 64u) != 0u;
  let v_alpha_test = (flags & 128u) != 0u;
  let v_alpha_func = (flags >> 8u) & 7u;
  let v_color_test = (flags & 2048u) != 0u;
  let v_color_func = (flags >> 12u) & 3u;
  let through_mode = (flags & 16384u) != 0u;
  let sep_spec = (flags & 32768u) != 0u;

  let clear_mode = (u0.gu_flags & 256u) != 0u;

  var rgb = in.color.rgb;
  var alpha = in.color.a;

  if (!clear_mode) {
    let tex_enabled = v_textured && ((u0.gu_flags & 1u) != 0u);
    if (tex_enabled) {
      let color_scale = select(1.0, 2.0, tex_double);
      if (tex_func == 0u) {
        // 0: MODULATE
        rgb = in.color.rgb * sampled_tex.rgb * color_scale;
        alpha = select(in.color.a, in.color.a * sampled_tex.a, tex_alpha);
      } else if (tex_func == 1u) {
        // 1: DECAL
        rgb = select(sampled_tex.rgb, mix(in.color.rgb, sampled_tex.rgb, sampled_tex.a), tex_alpha) * color_scale;
        alpha = in.color.a;
      } else if (tex_func == 2u) {
        // 2: BLEND
        rgb = mix(in.color.rgb, u0.tex_env_color.rgb, sampled_tex.rgb) * color_scale;
        alpha = select(in.color.a, in.color.a * sampled_tex.a, tex_alpha);
      } else if (tex_func == 3u) {
        // 3: REPLACE
        rgb = sampled_tex.rgb * color_scale;
        alpha = select(in.color.a, sampled_tex.a, tex_alpha);
      } else {
        // 4: ADD
        rgb = (in.color.rgb + sampled_tex.rgb) * color_scale;
        alpha = select(in.color.a, in.color.a * sampled_tex.a, tex_alpha);
      }
      rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
      alpha = clamp(alpha, 0.0, 1.0);
    }

    // Separate specular contribution added after TFX
    if (sep_spec) {
      rgb = clamp(rgb + in.specular.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // Eye-space linear fog (bypassed in 2D Through mode)
    if (!through_mode && v_fog && ((u0.gu_flags & 4u) != 0u) && (u0.fog_params.z > 0.5)) {
      let fog_coef = clamp((u0.fog_params.x - in.specular.w) * u0.fog_params.y, 0.0, 1.0);
      rgb = mix(u0.fog_color.rgb, rgb, fog_coef);
    }

    // Masked 8-bit PSP alpha test
    let alpha_test_on = v_alpha_test || ((u0.gu_flags & 8u) != 0u);
    if (alpha_test_on) {
      let alpha_ref = u0.alpha_params & 255u;
      let alpha_mask = (u0.alpha_params >> 8u) & 255u;
      let alpha_func = select((u0.alpha_params >> 16u) & 7u, v_alpha_func, v_alpha_test);
      let a8 = u32(floor(clamp(alpha, 0.0, 1.0) * 255.0 + 0.5)) & alpha_mask;
      if (!psp_alpha_test_pass(alpha_func, a8, alpha_ref & alpha_mask)) {
        discard;
      }
    }

    // Masked 24-bit PSP color test (0x00BBGGRR)
    let color_test_on = v_color_test || ((u0.gu_flags & 64u) != 0u);
    if (color_test_on) {
      let color_func = select(1u, v_color_func, v_color_test);
      let r8 = u32(floor(clamp(rgb.r, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
      let g8 = u32(floor(clamp(rgb.g, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
      let b8 = u32(floor(clamp(rgb.b, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
      let mask_bgr = u0.color_test_mask & 0x00ffffffu;
      let val_bgr = (r8 | (g8 << 8u) | (b8 << 16u)) & mask_bgr;
      let ref_bgr = u0.color_test_ref & mask_bgr;
      if (!psp_color_test_pass(color_func, val_bgr, ref_bgr)) {
        discard;
      }
    }
  }

  // Keep locked 128-byte Uniform Slot 0 layout statically live
  let _keep = (u0.ambient_color.a + u0.clear_color.a + u0.blend_fix_a.a + u0.blend_fix_b.a) * 0.0;
  return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(alpha + _keep, 0.0, 1.0));
}
`;

export const PSP_GU_GLSL = `#version 300 es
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
`;

export function buildPspGuGlslVertexSource(): string {
  return PSP_GU_GLSL.replace("#version 300 es\n", "#version 300 es\n#define VERTEX_SHADER\n");
}

export function buildPspGuGlslFragmentSource(): string {
  return PSP_GU_GLSL;
}

/**
 * Opaque 1x-4x PSP GU 3D composite shader for WebGPU `present2D`:
 * presents the high-resolution `480x272 * scale` GU color target cleanly onto the 16:9 display
 * viewport while preserving optional handheld LCD gamma/color correction.
 * On PSP LCD hardware, EDRAM alpha stores stencil bits (not screen transparency), so alpha=0
 * clear backgrounds and opaque meshes with vertex alpha=0 must output opaque RGB (`alpha = 1.0`).
 */
export const PSP_GU_COMPOSITE_WGSL = `// SPDX-License-Identifier: MIT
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

fn apply_psp_lcd_gamma(color: vec3<f32>) -> vec3<f32> {
  let lin = pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.3));
  let corrected = vec3<f32>(
    lin.r * 0.92 + lin.g * 0.06 + lin.b * 0.02,
    lin.r * 0.03 + lin.g * 0.91 + lin.b * 0.06,
    lin.r * 0.02 + lin.g * 0.08 + lin.b * 0.90,
  );
  return pow(clamp(corrected, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let uv = mix(u.u_uv_rect.xy, u.u_uv_rect.zw, in.uv);
  let texel = textureSample(u_tex, u_sampler, uv);
  var color = texel.rgb;
  if (u.u_lcd_gamma != 0u) {
    color = apply_psp_lcd_gamma(color);
  }
  return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

/**
 * Opaque 1x-4x PSP GU 3D composite fragment shader for WebGL2 `present2D`.
 * On PSP LCD hardware, EDRAM alpha stores stencil bits (not screen transparency), so output alpha is 1.0.
 */
export const PSP_GU_COMPOSITE_GLSL_FRAG = `#version 300 es
// SPDX-License-Identifier: MIT
precision highp float;

uniform sampler2D u_tex;
uniform vec4 u_uv_rect;
uniform uint u_lcd_gamma;

in vec2 v_uv;
out vec4 fragColor;

vec3 applyPspLcdGamma(vec3 color) {
  vec3 lin = pow(max(color, vec3(0.0)), vec3(2.3));
  vec3 corrected = vec3(
    lin.r * 0.92 + lin.g * 0.06 + lin.b * 0.02,
    lin.r * 0.03 + lin.g * 0.91 + lin.b * 0.06,
    lin.r * 0.02 + lin.g * 0.08 + lin.b * 0.90
  );
  return pow(clamp(corrected, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
}

void main() {
  vec2 uv = mix(u_uv_rect.xy, u_uv_rect.zw, v_uv);
  vec4 texel = texture(u_tex, uv);
  vec3 color = texel.rgb;
  if (u_lcd_gamma != 0u) {
    color = applyPspLcdGamma(color);
  }
  fragColor = vec4(clamp(color, vec3(0.0), vec3(1.0)), 1.0);
}
`;
