// SPDX-License-Identifier: MIT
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
