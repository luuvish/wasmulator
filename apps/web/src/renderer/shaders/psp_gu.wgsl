// SPDX-License-Identifier: MIT
// Forward-compatible Phase 5 SHADER_PSP_GU pipeline scaffold (skinning, lighting, color key, stencil).

struct PspGuUniforms {
  u_world_view_proj: mat4x4<f32>,
  u_ambient: vec4<f32>,
  u_fog_color: vec4<f32>,
  u_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_gu: PspGuUniforms;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsIn {
  @location(0) pos: vec3<f32>,
  @location(1) color: vec4<f32>,
  @location(2) uv: vec2<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) uv: vec2<f32>,
};

@vertex
fn vs_psp_gu(in: VsIn) -> VsOut {
  var out: VsOut;
  out.pos = u_gu.u_world_view_proj * vec4<f32>(in.pos, 1.0);
  out.color = in.color;
  out.uv = in.uv;
  return out;
}

@fragment
fn fs_psp_gu(in: VsOut) -> @location(0) vec4<f32> {
  let texel = textureSample(u_tex, u_sampler, in.uv);
  return texel * in.color * max(u_gu.u_ambient, vec4<f32>(1.0));
}
