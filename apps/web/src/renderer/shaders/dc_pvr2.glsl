#version 300 es
// SPDX-License-Identifier: MIT
// Dedicated Phase 15 WebGL2 GLSL ES 3.00 Approximate Fallback SHADER_DC_PVR2 (ShaderPipelineId = 5):
// - Locked 64-byte DcPvr2Vertex layout (a_pos, a_base_color, a_offset_color, a_uv_flags)
// - Locked Uniform Slot 0 (96 B std140 UBO): fog_color, fog_vertex_color, blend_modes,
//   pvr_params, fog_params, flags_ext
// - Locked Uniform Slot 1 (512 B std140 UBO): 128-entry PowerVR2 hardware fog table (32 x vec4)
// - Approximate WebGL2 fallback: depth-sorted / multi-pass alpha blend for translucent lists,
//   stencil / shadow-tint approximation for modifier volumes, punch-through alpha test,
//   128-entry logarithmic fog table, offset/specular RGB, 1x-4x internal scaling, and 8 Virtual RTTs.
precision highp float;
precision highp int;

layout(std140) uniform DcPvr2UniformSlot0 {
  vec4 fog_color;
  vec4 fog_vertex_color;
  uvec4 blend_modes;
  vec4 pvr_params;
  vec4 fog_params;
  uvec4 flags_ext;
} u0;

layout(std140) uniform DcPvr2FogTable {
  vec4 entries[32];
} u_fog;

#ifdef VERTEX_SHADER

layout(location = 0) in vec4 a_pos;
layout(location = 1) in vec4 a_base_color;
layout(location = 2) in vec4 a_offset_color;
layout(location = 3) in vec4 a_uv_flags;

out vec4 v_base_color;
out vec4 v_offset_color;
out vec4 v_uv_flags;

void main() {
  float inv_w = max(a_pos.w, 0.000001);
  float w_clip = 1.0 / inv_w;
  float depth_z = clamp(a_pos.z, 0.0, 1.0);
  // Map [0, 1] PVR2 1/w depth into WebGL2 [-1, 1] clip Z so gl_FragCoord.z equals linear depth_z
  gl_Position = vec4(a_pos.x * w_clip, a_pos.y * w_clip, (depth_z * 2.0 - 1.0) * w_clip, w_clip);
  v_base_color = a_base_color;
  v_offset_color = a_offset_color;
  v_uv_flags = a_uv_flags;
}

#else

uniform sampler2D u_tex;

in vec4 v_base_color;
in vec4 v_offset_color;
in vec4 v_uv_flags;

out vec4 fragColor;

float dcWrapUvAxis(float coord, bool clampEn, bool flipEn) {
  if (clampEn) {
    return clamp(coord, 0.0, 1.0);
  }
  if (flipEn) {
    float f = floor(coord);
    float frac = coord - f;
    bool odd = (int(f) & 1) != 0;
    return odd ? (1.0 - frac) : frac;
  }
  return fract(coord);
}

float dcFogTableLookup(uint idx) {
  uint clamped = min(idx, 127u);
  vec4 v = u_fog.entries[clamped >> 2u];
  uint lane = clamped & 3u;
  if (lane == 0u) return v.x;
  if (lane == 1u) return v.y;
  if (lane == 2u) return v.z;
  return v.w;
}

float dcEvalTableFog(float zNorm) {
  float z_c = clamp(zNorm, 0.0, 0.999999);
  float invW = z_c / max(1.0 - z_c, 0.000001);
  float density = max(u0.fog_params.x, 0.000001);
  float val = clamp(invW * density, 1.0, 255.9999);
  float e = clamp(floor(log2(val)), 0.0, 7.0);
  float m_f = (val / exp2(e) - 1.0) * 16.0;
  uint idx0 = uint(clamp(int(e) * 16 + int(floor(m_f)), 0, 127));
  uint idx1 = min(idx0 + 1u, 127u);
  float raw = mix(dcFogTableLookup(idx0), dcFogTableLookup(idx1), fract(m_f));
  return clamp(raw, u0.fog_params.y, u0.fog_params.z);
}

void main() {
  uint list_flags = u0.flags_ext.x;
  uint tex_flags = u0.flags_ext.y;
  uint list_type = list_flags & 7u;

  // Approximate modifier volume darkening pass in WebGL2 fallback
  if (list_type == 1u || list_type == 3u) {
    bool modvol_on = (u0.flags_ext.w & 8u) != 0u;
    if (!modvol_on || v_offset_color.a >= 1.5) {
      discard;
    }
    float shadow_scale = clamp(u0.pvr_params.w, 0.0, 1.0);
    fragColor = vec4(0.0, 0.0, 0.0, clamp(1.0 - shadow_scale, 0.0, 1.0));
    return;
  }

  bool clamp_u = (tex_flags & 1u) != 0u;
  bool clamp_v = (tex_flags & 2u) != 0u;
  bool flip_u = (tex_flags & 4u) != 0u;
  bool flip_v = (tex_flags & 8u) != 0u;
  bool ignore_tex_alpha = (tex_flags & 32u) != 0u;

  vec2 sample_uv = vec2(
    dcWrapUvAxis(v_uv_flags.x, clamp_u, flip_u),
    dcWrapUvAxis(v_uv_flags.y, clamp_v, flip_v)
  );
  vec4 tex = texture(u_tex, sample_uv);
  if (ignore_tex_alpha) {
    tex.a = 1.0;
  }

  bool use_alpha = (list_flags & 128u) != 0u;
  bool textured = (list_flags & 256u) != 0u;
  bool offset_en = (list_flags & 512u) != 0u;
  uint fog_mode = (list_flags >> 10u) & 3u;

  vec4 base = vec4(v_base_color.rgb, use_alpha ? v_base_color.a : 1.0);
  vec4 col = base;
  if (textured) {
    uint env_mode = uint(max(0.0, floor(v_uv_flags.z + 0.5))) & 3u;
    if (env_mode == 0u) {
      col = tex;
    } else if (env_mode == 1u) {
      col = vec4(tex.rgb * base.rgb, tex.a);
    } else if (env_mode == 2u) {
      col = vec4(mix(base.rgb, tex.rgb, tex.a), base.a);
    } else {
      col = vec4(tex.rgb * base.rgb, tex.a * base.a);
    }
  }

  if (offset_en) {
    col.rgb = clamp(col.rgb + v_offset_color.rgb, vec3(0.0), vec3(1.0));
  }

  if (fog_mode == 0u || fog_mode == 3u) {
    float fog_a = dcEvalTableFog(gl_FragCoord.z);
    col.rgb = mix(col.rgb, u0.fog_color.rgb, fog_a);
    if (fog_mode == 3u) {
      col.a = fog_a;
    }
  } else if (fog_mode == 1u) {
    float fog_a = clamp(v_offset_color.a, u0.fog_params.y, u0.fog_params.z);
    col.rgb = mix(col.rgb, u0.fog_vertex_color.rgb, fog_a);
  }

  col = clamp(col, vec4(0.0), vec4(1.0));

  if (list_type == 4u) {
    float pt_ref = v_uv_flags.w > 0.0 ? v_uv_flags.w : u0.pvr_params.z;
    if (col.a < pt_ref) {
      discard;
    }
  }

  float out_a = (list_type == 0u) ? 1.0 : col.a;
  float _keep = (u0.pvr_params.x + u0.pvr_params.y + float(u0.blend_modes.x + u0.flags_ext.z)) * 0.0;
  fragColor = vec4(col.rgb, clamp(out_a + _keep, 0.0, 1.0));
}

#endif
