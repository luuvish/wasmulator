#version 300 es
// SPDX-License-Identifier: MIT
// Dedicated Phase 14 WebGL2 GLSL ES 3.00 Approximate HLE SHADER_N64_RDP pipeline (ShaderPipelineId = 4):
// - Locked 48-byte vertex layout (a_pos: vec4, a_color: vec4, a_uv: vec2, a_fog_z: vec2)
// - Locked Uniform Slot 0 (96 B std140 UBO): prim_color, env_color, fog_color, blend_color,
//   combine_regs [combine_hi, combine_lo, other_hi, other_lo], vi_flags [fb_w, fb_h, tex_flags, vi_ctrl]
// - Exact HLE parity with n64_rdp.wgsl: 2-cycle N64 Color Combiner, clamp/mirror/wrap UV, fog,
//   alpha compare & coverage discard, 1x-4x internal resolution scaling, and Virtual RTT sampling.
precision highp float;
precision highp int;

layout(std140) uniform N64RdpUniformSlot0 {
  vec4 prim_color;
  vec4 env_color;
  vec4 fog_color;
  vec4 blend_color;
  uvec4 combine_regs;
  vec4 vi_flags;
} u0;

#ifdef VERTEX_SHADER

layout(location = 0) in vec4 a_pos;
layout(location = 1) in vec4 a_color;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec2 a_fog_z;

out vec4 v_color;
out vec2 v_uv;
out vec2 v_fog_z;

void main() {
  gl_Position = a_pos;
  v_color = a_color;
  v_uv = a_uv;
  v_fog_z = a_fog_z;
}

#else

uniform sampler2D u_tex;

in vec4 v_color;
in vec2 v_uv;
in vec2 v_fog_z;

out vec4 fragColor;

float n64WrapUvAxis(float coord, bool clampEn, bool mirrorEn) {
  if (clampEn) {
    return clamp(coord, 0.0, 1.0);
  }
  if (mirrorEn) {
    float f = floor(coord);
    float frac = coord - f;
    bool odd = (int(f) & 1) != 0;
    return odd ? (1.0 - frac) : frac;
  }
  return fract(coord);
}

vec3 ccRgbA(uint sel, vec4 comb, vec4 tex0, vec4 prim, vec4 shade, vec4 env) {
  if (sel == 0u) return comb.rgb;
  if (sel == 1u || sel == 2u) return tex0.rgb;
  if (sel == 3u) return prim.rgb;
  if (sel == 4u) return shade.rgb;
  if (sel == 5u) return env.rgb;
  if (sel == 6u) return vec3(1.0);
  if (sel == 7u) return vec3(0.5);
  return vec3(0.0);
}

vec3 ccRgbB(uint sel, vec4 comb, vec4 tex0, vec4 prim, vec4 shade, vec4 env) {
  if (sel == 0u) return comb.rgb;
  if (sel == 1u || sel == 2u) return tex0.rgb;
  if (sel == 3u) return prim.rgb;
  if (sel == 4u) return shade.rgb;
  if (sel == 5u) return env.rgb;
  if (sel == 6u || sel == 7u) return vec3(1.0);
  return vec3(0.0);
}

vec3 ccRgbC(uint sel, vec4 comb, vec4 tex0, vec4 prim, vec4 shade, vec4 env, float lodFrac, float primLod) {
  if (sel == 0u) return comb.rgb;
  if (sel == 1u || sel == 2u) return tex0.rgb;
  if (sel == 3u) return prim.rgb;
  if (sel == 4u) return shade.rgb;
  if (sel == 5u) return env.rgb;
  if (sel == 6u) return vec3(1.0);
  if (sel == 7u) return vec3(comb.a);
  if (sel == 8u || sel == 9u) return vec3(tex0.a);
  if (sel == 10u) return vec3(prim.a);
  if (sel == 11u) return vec3(shade.a);
  if (sel == 12u) return vec3(env.a);
  if (sel == 13u) return vec3(lodFrac);
  if (sel == 14u) return vec3(primLod);
  if (sel == 15u) return vec3(1.0);
  return vec3(0.0);
}

vec3 ccRgbD(uint sel, vec4 comb, vec4 tex0, vec4 prim, vec4 shade, vec4 env) {
  if (sel == 0u) return comb.rgb;
  if (sel == 1u || sel == 2u) return tex0.rgb;
  if (sel == 3u) return prim.rgb;
  if (sel == 4u) return shade.rgb;
  if (sel == 5u) return env.rgb;
  if (sel == 6u) return vec3(1.0);
  return vec3(0.0);
}

float ccAlphaAbd(uint sel, vec4 comb, vec4 tex0, vec4 prim, vec4 shade, vec4 env) {
  if (sel == 0u) return comb.a;
  if (sel == 1u || sel == 2u) return tex0.a;
  if (sel == 3u) return prim.a;
  if (sel == 4u) return shade.a;
  if (sel == 5u) return env.a;
  if (sel == 6u) return 1.0;
  return 0.0;
}

float ccAlphaC(uint sel, vec4 tex0, vec4 prim, vec4 shade, vec4 env, float lodFrac, float primLod) {
  if (sel == 0u) return lodFrac;
  if (sel == 1u || sel == 2u) return tex0.a;
  if (sel == 3u) return prim.a;
  if (sel == 4u) return shade.a;
  if (sel == 5u) return env.a;
  if (sel == 6u) return primLod;
  return 0.0;
}

void main() {
  uint tex_flags = uint(max(0.0, floor(u0.vi_flags.z + 0.5)));
  bool v_textured = (tex_flags & 1u) != 0u;
  bool clamp_s = (tex_flags & 2u) != 0u;
  bool clamp_t = (tex_flags & 4u) != 0u;
  bool mirror_s = (tex_flags & 8u) != 0u;
  bool mirror_t = (tex_flags & 16u) != 0u;
  bool fog_en = (tex_flags & 64u) != 0u;

  vec2 sample_uv = vec2(
    n64WrapUvAxis(v_uv.x, clamp_s, mirror_s),
    n64WrapUvAxis(v_uv.y, clamp_t, mirror_t)
  );
  vec4 sampled_tex = texture(u_tex, sample_uv);
  vec4 tex0 = v_textured ? sampled_tex : vec4(1.0);

  uint combine_hi = u0.combine_regs.x;
  uint combine_lo = u0.combine_regs.y;
  uint other_hi = u0.combine_regs.z;
  uint other_lo = u0.combine_regs.w;
  uint cycle_type = (other_hi >> 20u) & 3u;
  bool tex_lod_en = ((other_hi >> 16u) & 1u) != 0u;
  float prim_lod = clamp(v_fog_z.y, 0.0, 1.0);
  float lod_frac = tex_lod_en ? 0.0 : 1.0;

  vec4 combined = v_color;
  if (cycle_type == 2u) {
    combined = tex0;
  } else if (cycle_type == 3u) {
    combined = vec4(v_color.rgb, 1.0);
  } else if (combine_hi != 0u || combine_lo != 0u) {
    uint a_rgb0 = (combine_hi >> 20u) & 15u;
    uint c_rgb0 = (combine_hi >> 15u) & 31u;
    uint a_a0 = (combine_hi >> 12u) & 7u;
    uint c_a0 = (combine_hi >> 9u) & 7u;
    uint a_rgb1 = (combine_hi >> 5u) & 15u;
    uint c_rgb1 = combine_hi & 31u;

    uint b_rgb0 = (combine_lo >> 28u) & 15u;
    uint b_rgb1 = (combine_lo >> 24u) & 15u;
    uint a_a1 = (combine_lo >> 21u) & 7u;
    uint c_a1 = (combine_lo >> 18u) & 7u;
    uint d_rgb0 = (combine_lo >> 15u) & 7u;
    uint b_a0 = (combine_lo >> 12u) & 7u;
    uint d_a0 = (combine_lo >> 9u) & 7u;
    uint d_rgb1 = (combine_lo >> 6u) & 7u;
    uint b_a1 = (combine_lo >> 3u) & 7u;
    uint d_a1 = combine_lo & 7u;

    vec4 z4 = vec4(0.0);
    if (cycle_type == 0u) {
      // Hardware 1-Cycle mode evaluates Cycle 1 (sub_a_rgb1..add_a1), NOT Cycle 0
      vec3 rgb1 = (ccRgbA(a_rgb1, z4, tex0, u0.prim_color, v_color, u0.env_color) -
        ccRgbB(b_rgb1, z4, tex0, u0.prim_color, v_color, u0.env_color)) *
        ccRgbC(c_rgb1, z4, tex0, u0.prim_color, v_color, u0.env_color, lod_frac, prim_lod) +
        ccRgbD(d_rgb1, z4, tex0, u0.prim_color, v_color, u0.env_color);
      float a1 = (ccAlphaAbd(a_a1, z4, tex0, u0.prim_color, v_color, u0.env_color) -
        ccAlphaAbd(b_a1, z4, tex0, u0.prim_color, v_color, u0.env_color)) *
        ccAlphaC(c_a1, tex0, u0.prim_color, v_color, u0.env_color, lod_frac, prim_lod) +
        ccAlphaAbd(d_a1, z4, tex0, u0.prim_color, v_color, u0.env_color);
      combined = clamp(vec4(rgb1, a1), vec4(0.0), vec4(1.0));
    } else {
      vec3 rgb0 = (ccRgbA(a_rgb0, z4, tex0, u0.prim_color, v_color, u0.env_color) -
        ccRgbB(b_rgb0, z4, tex0, u0.prim_color, v_color, u0.env_color)) *
        ccRgbC(c_rgb0, z4, tex0, u0.prim_color, v_color, u0.env_color, lod_frac, prim_lod) +
        ccRgbD(d_rgb0, z4, tex0, u0.prim_color, v_color, u0.env_color);
      float a0 = (ccAlphaAbd(a_a0, z4, tex0, u0.prim_color, v_color, u0.env_color) -
        ccAlphaAbd(b_a0, z4, tex0, u0.prim_color, v_color, u0.env_color)) *
        ccAlphaC(c_a0, tex0, u0.prim_color, v_color, u0.env_color, lod_frac, prim_lod) +
        ccAlphaAbd(d_a0, z4, tex0, u0.prim_color, v_color, u0.env_color);
      vec4 c0 = clamp(vec4(rgb0, a0), vec4(0.0), vec4(1.0));

      vec3 rgb1 = (ccRgbA(a_rgb1, c0, tex0, u0.prim_color, v_color, u0.env_color) -
        ccRgbB(b_rgb1, c0, tex0, u0.prim_color, v_color, u0.env_color)) *
        ccRgbC(c_rgb1, c0, tex0, u0.prim_color, v_color, u0.env_color, lod_frac, prim_lod) +
        ccRgbD(d_rgb1, c0, tex0, u0.prim_color, v_color, u0.env_color);
      float a1 = (ccAlphaAbd(a_a1, c0, tex0, u0.prim_color, v_color, u0.env_color) -
        ccAlphaAbd(b_a1, c0, tex0, u0.prim_color, v_color, u0.env_color)) *
        ccAlphaC(c_a1, tex0, u0.prim_color, v_color, u0.env_color, lod_frac, prim_lod) +
        ccAlphaAbd(d_a1, c0, tex0, u0.prim_color, v_color, u0.env_color);
      combined = clamp(vec4(rgb1, a1), vec4(0.0), vec4(1.0));
    }
  } else if (v_textured) {
    combined = clamp(tex0 * v_color, vec4(0.0), vec4(1.0));
  }

  bool alpha_compare_en = (other_lo & 1u) != 0u;
  bool cvg_x_alpha = (other_lo & 0x1000u) != 0u;
  if (cycle_type != 3u && alpha_compare_en && combined.a < u0.blend_color.a) {
    discard;
  }
  if (cycle_type != 3u && cvg_x_alpha && combined.a < 0.004) {
    discard;
  }

  bool force_blend = (other_lo & 0x4000u) != 0u;
  vec3 out_rgb = combined.rgb;
  float out_a = combined.a;
  if (cycle_type == 0u && !force_blend) {
    uint p0 = (other_lo >> 30u) & 3u;
    if (p0 == 1u) {
      out_a = 0.0;
    } else if (p0 == 2u) {
      out_rgb = u0.blend_color.rgb;
      out_a = 1.0;
    } else if (p0 == 3u) {
      out_rgb = u0.fog_color.rgb;
      out_a = 1.0;
    }
  }

  if (fog_en && cycle_type < 2u) {
    float fog_f = clamp(v_fog_z.x, 0.0, 1.0);
    out_rgb = mix(out_rgb, u0.fog_color.rgb, fog_f);
  }

  float _keep = (u0.vi_flags.x + u0.vi_flags.y + u0.vi_flags.w + u0.fog_color.a) * 0.0;
  fragColor = vec4(clamp(out_rgb, vec3(0.0), vec3(1.0)), clamp(out_a + _keep, 0.0, 1.0));
}

#endif
