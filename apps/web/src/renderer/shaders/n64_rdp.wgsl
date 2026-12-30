// SPDX-License-Identifier: MIT
// Dedicated Phase 14 WebGPU WGSL HLE SHADER_N64_RDP pipeline (ShaderPipelineId = 4):
// - Locked 48-byte vertex layout (pos: vec4, color: vec4, uv: vec2, fog_z: vec2)
// - Locked Uniform Slot 0 (96 B): prim_color, env_color, fog_color, blend_color,
//   combine_regs [combine_hi, combine_lo, other_hi, other_lo], vi_flags [fb_w, fb_h, tex_flags, vi_ctrl]
// - Supports full 2-cycle N64 Color Combiner, clamp/mirror/wrap texture addressing, fog,
//   alpha compare & coverage discard, 1x-4x internal resolution scaling, and Virtual RTT sampling.

struct N64RdpUniformSlot0 {
  prim_color: vec4<f32>,
  env_color: vec4<f32>,
  fog_color: vec4<f32>,
  blend_color: vec4<f32>,
  combine_regs: vec4<u32>,
  vi_flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u0: N64RdpUniformSlot0;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsIn {
  @location(0) pos: vec4<f32>,
  @location(1) color: vec4<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) fog_z: vec2<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) fog_z: vec2<f32>,
};

fn n64_wrap_uv_axis(coord: f32, clamp_en: bool, mirror_en: bool) -> f32 {
  if (clamp_en) {
    return clamp(coord, 0.0, 1.0);
  }
  if (mirror_en) {
    let f = floor(coord);
    let frac = coord - f;
    let odd = (i32(f) & 1) != 0;
    return select(frac, 1.0 - frac, odd);
  }
  return fract(coord);
}

fn cc_rgb_a(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex0.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  if (sel == 7u) { return vec3<f32>(0.5); }
  return vec3<f32>(0.0);
}

fn cc_rgb_b(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex0.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u || sel == 7u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_rgb_c(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>, lod_frac: f32, prim_lod: f32) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex0.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  if (sel == 7u) { return vec3<f32>(comb.a); }
  if (sel == 8u || sel == 9u) { return vec3<f32>(tex0.a); }
  if (sel == 10u) { return vec3<f32>(prim.a); }
  if (sel == 11u) { return vec3<f32>(shade.a); }
  if (sel == 12u) { return vec3<f32>(env.a); }
  if (sel == 13u) { return vec3<f32>(lod_frac); }
  if (sel == 14u) { return vec3<f32>(prim_lod); }
  if (sel == 15u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_rgb_d(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u || sel == 2u) { return tex0.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_alpha_abd(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> f32 {
  if (sel == 0u) { return comb.a; }
  if (sel == 1u || sel == 2u) { return tex0.a; }
  if (sel == 3u) { return prim.a; }
  if (sel == 4u) { return shade.a; }
  if (sel == 5u) { return env.a; }
  if (sel == 6u) { return 1.0; }
  return 0.0;
}

fn cc_alpha_c(sel: u32, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>, lod_frac: f32, prim_lod: f32) -> f32 {
  if (sel == 0u) { return lod_frac; }
  if (sel == 1u || sel == 2u) { return tex0.a; }
  if (sel == 3u) { return prim.a; }
  if (sel == 4u) { return shade.a; }
  if (sel == 5u) { return env.a; }
  if (sel == 6u) { return prim_lod; }
  return 0.0;
}

@vertex
fn vs_n64_rdp(in: VsIn) -> VsOut {
  var out: VsOut;
  var pos = in.pos;
  let safe_w = select(pos.w, 1.0, abs(pos.w) < 0.00001);
  // Map OpenGL-style clip Z in [-w, w] cleanly into WebGPU [0, w] depth range
  pos.z = (pos.z + safe_w) * 0.5;
  out.pos = pos;
  out.color = in.color;
  out.uv = in.uv;
  out.fog_z = in.fog_z;
  return out;
}

@fragment
fn fs_n64_rdp(in: VsOut) -> @location(0) vec4<f32> {
  let tex_flags = u32(max(0.0, floor(u0.vi_flags.z + 0.5)));
  let v_textured = (tex_flags & 1u) != 0u;
  let clamp_s = (tex_flags & 2u) != 0u;
  let clamp_t = (tex_flags & 4u) != 0u;
  let mirror_s = (tex_flags & 8u) != 0u;
  let mirror_t = (tex_flags & 16u) != 0u;
  let fog_en = (tex_flags & 64u) != 0u;

  let sample_uv = vec2<f32>(
    n64_wrap_uv_axis(in.uv.x, clamp_s, mirror_s),
    n64_wrap_uv_axis(in.uv.y, clamp_t, mirror_t),
  );
  // Sample in uniform control flow prior to any conditional discard
  let sampled_tex = textureSample(u_tex, u_sampler, sample_uv);
  let tex0 = select(vec4<f32>(1.0), sampled_tex, v_textured);

  let combine_hi = u0.combine_regs.x;
  let combine_lo = u0.combine_regs.y;
  let other_hi = u0.combine_regs.z;
  let other_lo = u0.combine_regs.w;
  let cycle_type = (other_hi >> 20u) & 3u;
  let tex_lod_en = ((other_hi >> 16u) & 1u) != 0u;
  let prim_lod = clamp(in.fog_z.y, 0.0, 1.0);
  let lod_frac = select(1.0, 0.0, tex_lod_en);

  var combined = in.color;
  if (cycle_type == 2u) {
    // Copy mode outputs sampled texel directly
    combined = tex0;
  } else if (cycle_type == 3u) {
    // Fill mode outputs shade/fill color directly
    combined = vec4<f32>(in.color.rgb, 1.0);
  } else if (combine_hi != 0u || combine_lo != 0u) {
    let a_rgb0 = (combine_hi >> 20u) & 15u;
    let c_rgb0 = (combine_hi >> 15u) & 31u;
    let a_a0 = (combine_hi >> 12u) & 7u;
    let c_a0 = (combine_hi >> 9u) & 7u;
    let a_rgb1 = (combine_hi >> 5u) & 15u;
    let c_rgb1 = combine_hi & 31u;

    let b_rgb0 = (combine_lo >> 28u) & 15u;
    let b_rgb1 = (combine_lo >> 24u) & 15u;
    let a_a1 = (combine_lo >> 21u) & 7u;
    let c_a1 = (combine_lo >> 18u) & 7u;
    let d_rgb0 = (combine_lo >> 15u) & 7u;
    let b_a0 = (combine_lo >> 12u) & 7u;
    let d_a0 = (combine_lo >> 9u) & 7u;
    let d_rgb1 = (combine_lo >> 6u) & 7u;
    let b_a1 = (combine_lo >> 3u) & 7u;
    let d_a1 = combine_lo & 7u;

    let z4 = vec4<f32>(0.0);
    if (cycle_type != 1u) {
      // Hardware 1-Cycle mode evaluates Cycle 1 (sub_a_rgb1..add_a1), NOT Cycle 0
      let rgb1 = (cc_rgb_a(a_rgb1, z4, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_rgb_b(b_rgb1, z4, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_rgb_c(c_rgb1, z4, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_rgb_d(d_rgb1, z4, tex0, u0.prim_color, in.color, u0.env_color);
      let a1 = (cc_alpha_abd(a_a1, z4, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_alpha_abd(b_a1, z4, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_alpha_c(c_a1, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_alpha_abd(d_a1, z4, tex0, u0.prim_color, in.color, u0.env_color);
      combined = clamp(vec4<f32>(rgb1, a1), vec4<f32>(0.0), vec4<f32>(1.0));
    } else {
      let rgb0 = (cc_rgb_a(a_rgb0, z4, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_rgb_b(b_rgb0, z4, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_rgb_c(c_rgb0, z4, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_rgb_d(d_rgb0, z4, tex0, u0.prim_color, in.color, u0.env_color);
      let a0 = (cc_alpha_abd(a_a0, z4, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_alpha_abd(b_a0, z4, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_alpha_c(c_a0, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_alpha_abd(d_a0, z4, tex0, u0.prim_color, in.color, u0.env_color);
      let c0 = clamp(vec4<f32>(rgb0, a0), vec4<f32>(0.0), vec4<f32>(1.0));

      let rgb1 = (cc_rgb_a(a_rgb1, c0, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_rgb_b(b_rgb1, c0, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_rgb_c(c_rgb1, c0, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_rgb_d(d_rgb1, c0, tex0, u0.prim_color, in.color, u0.env_color);
      let a1 = (cc_alpha_abd(a_a1, c0, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_alpha_abd(b_a1, c0, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_alpha_c(c_a1, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_alpha_abd(d_a1, c0, tex0, u0.prim_color, in.color, u0.env_color);
      combined = clamp(vec4<f32>(rgb1, a1), vec4<f32>(0.0), vec4<f32>(1.0));
    }
  } else if (v_textured) {
    combined = clamp(tex0 * in.color, vec4<f32>(0.0), vec4<f32>(1.0));
  }

  // Alpha compare & coverage discard (other_lo bit 0 = ALPHA_COMPARE_EN, bit 12 = CVG_X_ALPHA)
  let alpha_compare_en = (other_lo & 1u) != 0u;
  let cvg_x_alpha = (other_lo & 0x1000u) != 0u;
  if (cycle_type != 3u && alpha_compare_en && combined.a < u0.blend_color.a) {
    discard;
  }
  if (cycle_type != 3u && cvg_x_alpha && combined.a < 0.004) {
    discard;
  }

  // 1-Cycle Blender (force_blend == 0): select Operand P via blend_m1a_0()
  let force_blend = (other_lo & 0x4000u) != 0u;
  var out_rgb = combined.rgb;
  var out_a = combined.a;
  if (cycle_type == 0u && !force_blend) {
    let p0 = (other_lo >> 30u) & 3u;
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

  // Distance fog (tex_flags bit 6)
  if (fog_en && cycle_type < 2u) {
    let fog_f = clamp(in.fog_z.x, 0.0, 1.0);
    out_rgb = mix(out_rgb, u0.fog_color.rgb, fog_f);
  }

  // Keep locked 96-byte Uniform Slot 0 layout statically live
  let _keep = (u0.vi_flags.x + u0.vi_flags.y + u0.vi_flags.w + u0.fog_color.a) * 0.0;
  return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(out_a + _keep, 0.0, 1.0));
}
