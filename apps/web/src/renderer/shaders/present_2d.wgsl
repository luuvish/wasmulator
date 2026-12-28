// SPDX-License-Identifier: MIT
// Built-in WebGPU WGSL 2D presentation shader supporting 4 MIT post shaders:
// 0 = Nearest Integer, 1 = Sharp-Bilinear, 2 = Lightweight CRT, 3 = LCD Dot Grid.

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
  // Flip Y so top-left of source texture maps to top-left of viewport
  out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
  return out;
}

fn map_crop_uv(uv: vec2<f32>) -> vec2<f32> {
  return mix(u.u_uv_rect.xy, u.u_uv_rect.zw, uv);
}

fn sample_nearest(uv: vec2<f32>) -> vec3<f32> {
  let texel = (floor(uv * u.u_source_size) + vec2<f32>(0.5)) / u.u_source_size;
  return textureSampleLevel(u_tex, u_sampler, texel, 0.0).rgb;
}

fn sample_sharp_bilinear(uv: vec2<f32>, sharpness: f32) -> vec3<f32> {
  let texel = uv * u.u_source_size;
  let texel_floor = floor(texel);
  let f = texel - texel_floor;
  let scale = max(vec2<f32>(1.0), u.u_resolution / max(u.u_source_size, vec2<f32>(1.0)));
  let region = clamp(vec2<f32>(0.5) / (scale * max(0.25, sharpness)), vec2<f32>(0.001), vec2<f32>(0.5));
  let smooth_f = smoothstep(vec2<f32>(0.5) - region, vec2<f32>(0.5) + region, f);
  let sample_uv = (texel_floor + smooth_f + vec2<f32>(0.5)) / u.u_source_size;
  return textureSampleLevel(u_tex, u_sampler, clamp(sample_uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
}

fn apply_lcd_gamma(color: vec3<f32>) -> vec3<f32> {
  let lin = pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.4));
  let corrected = vec3<f32>(
    lin.r * 0.88 + lin.g * 0.09 + lin.b * 0.03,
    lin.r * 0.05 + lin.g * 0.86 + lin.b * 0.09,
    lin.r * 0.02 + lin.g * 0.12 + lin.b * 0.86,
  );
  return pow(clamp(corrected, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  var uv = in.uv;
  var color: vec3<f32>;

  if (u.u_mode == 0u) {
    // Nearest Integer
    color = sample_nearest(map_crop_uv(uv));
  } else if (u.u_mode == 1u) {
    // Sharp-Bilinear
    let sharpness = select(1.0, u.u_params.x, u.u_params.x > 0.0);
    color = sample_sharp_bilinear(map_crop_uv(uv), sharpness);
  } else if (u.u_mode == 2u) {
    // Lightweight CRT (subtle curvature, scanlines, aperture mask)
    let curve = clamp(u.u_params.x, 0.0, 0.25);
    let scan_strength = clamp(u.u_params.y, 0.0, 0.75);
    let mask_strength = clamp(u.u_params.z, 0.0, 0.45);
    let centered = uv * 2.0 - vec2<f32>(1.0);
    let r2 = dot(centered, centered);
    let warped = centered * (1.0 + curve * r2);
    let crt_uv = warped * 0.5 + vec2<f32>(0.5);
    if (crt_uv.x < 0.0 || crt_uv.x > 1.0 || crt_uv.y < 0.0 || crt_uv.y > 1.0) {
      return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let crop_uv = map_crop_uv(crt_uv);
    let base = sample_sharp_bilinear(crop_uv, 1.0);
    let scan_phase = sin(crop_uv.y * u.u_source_size.y * 3.14159265 * 2.0);
    let scanline = 1.0 - scan_strength * (0.5 - 0.5 * scan_phase);
    let px_col = u32(floor(in.pos.x)) % 3u;
    var mask = vec3<f32>(1.0);
    if (px_col == 0u) {
      mask = vec3<f32>(1.0, 1.0 - mask_strength, 1.0 - mask_strength);
    } else if (px_col == 1u) {
      mask = vec3<f32>(1.0 - mask_strength, 1.0, 1.0 - mask_strength);
    } else {
      mask = vec3<f32>(1.0 - mask_strength, 1.0 - mask_strength, 1.0);
    }
    let vig = clamp(1.0 - 0.14 * r2, 0.6, 1.0);
    color = base * scanline * mask * vig * 1.08;
  } else {
    // LCD Dot Grid
    let grid_strength = clamp(u.u_params.x, 0.0, 0.6);
    let subpixel_strength = clamp(u.u_params.y, 0.0, 0.35);
    let crop_uv = map_crop_uv(uv);
    let base = sample_nearest(crop_uv);
    let cell = fract(crop_uv * u.u_source_size);
    let border_x = smoothstep(0.0, 0.12, cell.x) * smoothstep(0.0, 0.12, 1.0 - cell.x);
    let border_y = smoothstep(0.0, 0.12, cell.y) * smoothstep(0.0, 0.12, 1.0 - cell.y);
    let grid = mix(1.0 - grid_strength, 1.0, border_x * border_y);
    let sub_idx = u32(floor(cell.x * 3.0));
    var sub = vec3<f32>(1.0);
    if (sub_idx == 0u) {
      sub = vec3<f32>(1.0 + subpixel_strength, 1.0 - subpixel_strength * 0.5, 1.0 - subpixel_strength * 0.5);
    } else if (sub_idx == 1u) {
      sub = vec3<f32>(1.0 - subpixel_strength * 0.5, 1.0 + subpixel_strength, 1.0 - subpixel_strength * 0.5);
    } else {
      sub = vec3<f32>(1.0 - subpixel_strength * 0.5, 1.0 - subpixel_strength * 0.5, 1.0 + subpixel_strength);
    }
    color = base * grid * sub;
  }

  if (u.u_lcd_gamma != 0u) {
    color = apply_lcd_gamma(color);
  }
  return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
