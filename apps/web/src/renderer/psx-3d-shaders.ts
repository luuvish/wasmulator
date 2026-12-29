// SPDX-License-Identifier: MIT
// Embedded SHADER_PSX_3D sources (WGSL + GLSL ES 3.00) synchronized byte-for-byte with
// src/renderer/shaders/psx_3d.wgsl and src/renderer/shaders/psx_3d.glsl for both Vite and Node tests.

export const PSX_3D_WGSL = `// SPDX-License-Identifier: MIT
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
`;

export const PSX_3D_GLSL = `#version 300 es
// SPDX-License-Identifier: MIT
// Dedicated Phase 8 WebGL2 GLSL ES 3.00 SHADER_PSX_3D pipeline (ShaderPipelineId = 3):
// - Locked 48-byte vertex layout (a_clip_pos: vec4, a_color: vec4, a_uv: vec2, a_attr: vec2)
// - Locked Uniform Slot 0 (64 B std140 UBO): psx_flags, tex_window, internal_scale, blend_mode,
//   draw_area, display_area, clear_color
// - Exact visual parity with psx_3d.wgsl: 1x-4x internal resolution scaling, flat/Gouraud
//   shading, textured primitives (15-bit/CLUT/direct RGBA8888 with STP alpha encoding),
//   GP0(E2) texture window mask/offset, PSX color modulation (tex * color * 2.0), 4 PSX
//   semi-transparency blend modes (0.5B+0.5F, B+F, B-F, B+0.25F), transparent black (0x0000)
//   alpha-test discard, optional PGXP perspective-correct w interpolation, optional 4x4 PSX
//   Bayer dithering / 24-bit True Color, and 1 MiB VRAM GPU->GPU Virtual RTT sampling.
precision highp float;
precision highp int;

layout(std140) uniform Psx3dUniformSlot0 {
  uint psx_flags;
  uint tex_window;
  uint internal_scale;
  uint blend_mode;
  vec4 draw_area;
  vec4 display_area;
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
out float v_pgxp_depth;

void main() {
  vec4 pos = a_clip_pos;
  bool pgxp_on = (u0.psx_flags & 1u) != 0u;
  if (!pgxp_on && abs(pos.w) >= 0.00001) {
    // Authentic PS1 affine projection when PGXP is disabled (w = 1.0)
    pos = vec4(pos.x / pos.w, pos.y / pos.w, pos.z / pos.w, 1.0);
  }
  gl_Position = pos;
  v_color = a_color;
  v_uv = a_uv;
  v_poly_flags = uint(max(0.0, floor(a_attr.x + 0.5)));
  v_pgxp_depth = a_attr.y;
}

#else

uniform sampler2D u_tex;

in vec4 v_color;
in vec2 v_uv;
flat in uint v_poly_flags;
in float v_pgxp_depth;

out vec4 fragColor;

float psxBayer4x4(uint x, uint y) {
  const float table[16] = float[16](
    -4.0,  0.0, -3.0,  1.0,
     2.0, -2.0,  3.0, -1.0,
    -3.0,  1.0, -4.0,  0.0,
     3.0, -1.0,  2.0, -2.0
  );
  return table[((y & 3u) << 2u) | (x & 3u)];
}

void main() {
  // Apply GP0(E2) texture window mask & offset identically to psx_3d.wgsl
  uint mask_x = u0.tex_window & 31u;
  uint mask_y = (u0.tex_window >> 5u) & 31u;
  uint off_x = (u0.tex_window >> 10u) & 31u;
  uint off_y = (u0.tex_window >> 15u) & 31u;

  vec2 sample_uv = v_uv;
  if ((mask_x != 0u) || (mask_y != 0u)) {
    vec2 tex_dim = max(vec2(textureSize(u_tex, 0)), vec2(1.0, 1.0));
    uint u_px = uint(int(floor(v_uv.x * tex_dim.x))) & 255u;
    uint v_px = uint(int(floor(v_uv.y * tex_dim.y))) & 255u;
    uint u_win = (u_px & (~(mask_x * 8u) & 255u)) | ((off_x & mask_x) * 8u);
    uint v_win = (v_px & (~(mask_y * 8u) & 255u)) | ((off_y & mask_y) * 8u);
    sample_uv = (vec2(float(u_win), float(v_win)) + vec2(0.5, 0.5)) / tex_dim;
  }

  vec4 sampled_tex = texture(u_tex, sample_uv);

  uint flags = v_poly_flags;
  bool v_textured = (flags & 1u) != 0u;
  bool raw_tex = (flags & 2u) != 0u;
  bool v_semi = (flags & 4u) != 0u;
  bool v_dither = (flags & 32u) != 0u;
  bool alpha_test_discard = (flags & 2048u) != 0u;

  bool tex_enabled = v_textured && ((u0.psx_flags & 32u) == 0u);
  vec3 rgb = clamp(v_color.rgb, vec3(0.0), vec3(1.0));
  bool is_stp = true;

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
      rgb = clamp(sampled_tex.rgb * v_color.rgb * 2.0, vec3(0.0), vec3(1.0));
    }
  }

  // Optional 4x4 PSX Bayer dithering & 15-bit RGB555 quantization (bypassed in 24-bit True Color)
  bool true_color_24 = (u0.psx_flags & 4u) != 0u;
  if (!true_color_24) {
    bool dither_on = ((u0.psx_flags & 2u) != 0u) && v_dither;
    if (dither_on) {
      float scale_f = float(max(1u, u0.internal_scale));
      float target_h = max(1.0, u0.display_area.w) * scale_f;
      float top_y = max(0.0, target_h - gl_FragCoord.y);
      uint dx = uint(floor(max(0.0, gl_FragCoord.x) / scale_f)) & 3u;
      uint dy = uint(floor(top_y / scale_f)) & 3u;
      float dither_off = psxBayer4x4(dx, dy);
      vec3 c8 = clamp(floor(rgb * 255.0 + 0.5) + vec3(dither_off), vec3(0.0), vec3(255.0));
      rgb = floor(c8 / 8.0) / 31.0;
    } else {
      rgb = floor(clamp(rgb, vec3(0.0), vec3(1.0)) * 31.0 + 0.5) / 31.0;
    }
  }

  // Sub-pass filtering (for exact 2-pass Mode 2 textured primitives with mixed STP=0/STP=1)
  bool pixel_semi = v_semi && is_stp;
  bool opaque_pass_only = (u0.psx_flags & 128u) != 0u;
  bool semi_pass_only = (u0.psx_flags & 256u) != 0u;
  if (opaque_pass_only && pixel_semi) {
    discard;
  }
  if (semi_pass_only && !pixel_semi) {
    discard;
  }

  // Encode output RGBA for the active hardware blend pipeline:
  // 0 = Opaque, 1 = 0.5B+0.5F, 2 = B+F, 3 = B-F, 4 = B+0.25F
  vec3 out_rgb = rgb;
  float out_a = 1.0;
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

  float _keep = (u0.draw_area.x + u0.display_area.x + u0.clear_color.a + v_pgxp_depth) * 0.0;
  fragColor = vec4(clamp(out_rgb, vec3(0.0), vec3(1.0)), clamp(out_a + _keep, 0.0, 1.0));
}

#endif
`;

export function buildPsx3dGlslVertexSource(): string {
  return PSX_3D_GLSL.replace("#version 300 es\n", "#version 300 es\n#define VERTEX_SHADER\n");
}

export function buildPsx3dGlslFragmentSource(): string {
  return PSX_3D_GLSL;
}

/**
 * 1x-4x SHADER_PSX_3D display composite shader for WebGPU `present2D`:
 * composites the scaled PSX GPU color target cleanly onto the 4:3 CRT viewport.
 */
export const PSX_3D_COMPOSITE_WGSL = `// SPDX-License-Identifier: MIT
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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let uv = mix(u.u_uv_rect.xy, u.u_uv_rect.zw, in.uv);
  let texel = textureSample(u_tex, u_sampler, uv);
  return vec4<f32>(clamp(texel.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

/**
 * 1x-4x SHADER_PSX_3D display composite fragment shader for WebGL2 `present2D`.
 */
export const PSX_3D_COMPOSITE_GLSL_FRAG = `#version 300 es
// SPDX-License-Identifier: MIT
precision highp float;

uniform sampler2D u_tex;
uniform vec4 u_uv_rect;
uniform uint u_lcd_gamma;

in vec2 v_uv;
out vec4 fragColor;

void main() {
  vec2 uv = mix(u_uv_rect.xy, u_uv_rect.zw, v_uv);
  vec4 texel = texture(u_tex, uv);
  float _keep = float(u_lcd_gamma) * 0.0;
  fragColor = vec4(clamp(texel.rgb + _keep, vec3(0.0), vec3(1.0)), 1.0);
}
`;
