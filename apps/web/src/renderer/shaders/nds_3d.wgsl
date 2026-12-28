// SPDX-License-Identifier: MIT
// Forward-compatible Phase 4 SHADER_NDS_3D pipeline scaffold (W-buffer, toon/highlight, fog, alpha).

struct Nds3dUniforms {
  u_viewport: vec4<f32>,
  u_fog_color: vec4<f32>,
  u_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_nds: Nds3dUniforms;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsIn {
  @location(0) clip_pos: vec4<f32>,
  @location(1) color: vec4<f32>,
  @location(2) uv: vec2<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) uv: vec2<f32>,
};

@vertex
fn vs_nds_3d(in: VsIn) -> VsOut {
  var out: VsOut;
  out.pos = in.clip_pos;
  out.color = in.color;
  out.uv = in.uv;
  return out;
}

@fragment
fn fs_nds_3d(in: VsOut) -> @location(0) vec4<f32> {
  let texel = textureSample(u_tex, u_sampler, in.uv);
  let shaded = texel * in.color;
  if (shaded.a < 0.03125) {
    discard;
  }
  return shaded + u_nds.u_fog_color * 0.0;
}
