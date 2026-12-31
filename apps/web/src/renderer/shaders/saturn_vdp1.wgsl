// SPDX-License-Identifier: MIT
// Dedicated Phase 16 WebGPU WGSL SHADER_SATURN_VDP1 pipeline (ShaderPipelineId = 6):
// - Locked 48-byte SaturnVdp1Vertex layout:
//     @location(0) pos: vec4<f32>           = [x_ndc, y_ndc, depth_z, q_persp]
//     @location(1) uv_tex: vec4<f32>        = [u * q_persp, v * q_persp, tex_mode_f, mesh_flags_f]
//     @location(2) gouraud_color: vec4<f32> = [r, g, b, alpha]
// - Locked Uniform Slot 0 (64 B):
//     viewport_params: vec4<f32> = [base_width, base_height, internal_scale, mesh_smooth_alpha]
//     clip_rect:       vec4<f32> = [clip_x0, clip_y0, clip_x1, clip_y1]
//     color_offset:    vec4<f32> = [off_r, off_g, off_b, cc_ratio]
//     flags_ext:       vec4<u32> = [pass_kind, blend_mode, flags, priority_level]
// - Supports distorted-quad projective UV recovery (uv = uv_q / max(q_persp, 1e-6)),
//   VDP1 system/user clipping windows, checkerboard mesh dither vs smooth 50% alpha toggle,
//   half-luminance, half-transparent, Gouraud shading, shadow sprites, VDP2 color offset &
//   ratio/additive compositing, 1x-4x internal resolution scaling, and VDP1 Virtual RTT.

struct SaturnVdp1UniformSlot0 {
  viewport_params: vec4<f32>,
  clip_rect: vec4<f32>,
  color_offset: vec4<f32>,
  flags_ext: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u0: SaturnVdp1UniformSlot0;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsIn {
  @location(0) pos: vec4<f32>,
  @location(1) uv_tex: vec4<f32>,
  @location(2) gouraud_color: vec4<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv_q: vec2<f32>,
  @location(1) q_persp: f32,
  @location(2) tex_mode_f: f32,
  @location(3) mesh_flags_f: f32,
  @location(4) gouraud_color: vec4<f32>,
};

@vertex
fn vs_saturn_vdp1(in: VsIn) -> VsOut {
  var out: VsOut;
  let depth_z = clamp(in.pos.z, 0.0, 1.0);
  out.pos = vec4<f32>(in.pos.x, in.pos.y, depth_z, 1.0);
  out.uv_q = in.uv_tex.xy;
  out.q_persp = max(in.pos.w, 0.000001);
  out.tex_mode_f = in.uv_tex.z;
  out.mesh_flags_f = in.uv_tex.w;
  out.gouraud_color = in.gouraud_color;
  return out;
}

@fragment
fn fs_saturn_vdp1(in: VsOut) -> @location(0) vec4<f32> {
  // Distorted-quad projective UV recovery in uniform control flow prior to textureSample
  let uv = in.uv_q / max(in.q_persp, 0.000001);
  let sampled = textureSample(u_tex, u_sampler, uv);

  let internal_scale = max(u0.viewport_params.z, 1.0);
  let base_pos = in.pos.xy / internal_scale;
  let flags = u0.flags_ext.z;
  let clip_inside = (flags & 1u) != 0u;
  let clip_outside = (flags & 2u) != 0u;
  let in_clip_rect =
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

  let tex_mode = u32(max(0.0, floor(in.tex_mode_f + 0.5)));
  let mesh_flags = u32(max(0.0, floor(in.mesh_flags_f + 0.5)));
  let blend_mode = u0.flags_ext.y;

  var rgb = clamp(in.gouraud_color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  var alpha = clamp(in.gouraud_color.a, 0.0, 1.0);

  if (tex_mode != 0u) {
    if (sampled.a < 0.01) {
      discard;
    }
    rgb = sampled.rgb;
    alpha = sampled.a * clamp(in.gouraud_color.a, 0.0, 1.0);
  }

  // Mesh transparency: checkerboard dither vs smooth 50% alpha toggle
  if ((mesh_flags & 1u) != 0u) {
    let smooth_mesh =
      ((mesh_flags & 2u) != 0u) ||
      (u0.viewport_params.w >= 0.5) ||
      ((flags & 4u) != 0u);
    if (smooth_mesh) {
      alpha = alpha * 0.5;
    } else {
      let cx = u32(floor(max(0.0, in.pos.x)));
      let cy = u32(floor(max(0.0, in.pos.y)));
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
    rgb = clamp(rgb + in.gouraud_color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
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
  let is_shadow = ((mesh_flags & 32u) != 0u) || (blend_mode == 4u);
  if (is_shadow) {
    rgb = vec3<f32>(0.0, 0.0, 0.0);
    alpha = 0.5;
  } else {
    // VDP2 Color Offset (color_offset.rgb)
    rgb = clamp(rgb + u0.color_offset.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if ((flags & 8u) != 0u) {
      rgb = rgb * 0.5;
    }
  }

  // Keep all 64 bytes of Uniform Slot 0 statically live
  let _keep = (u0.viewport_params.x + u0.viewport_params.y + f32(u0.flags_ext.x + u0.flags_ext.w)) * 0.0;
  return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(alpha + _keep, 0.0, 1.0));
}
