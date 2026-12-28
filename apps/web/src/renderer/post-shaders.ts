// SPDX-License-Identifier: MIT
// 4 built-in lightweight MIT post shaders + single-pass custom .wshader.json parser/validator.

import type { BuiltInShaderId, BuiltInShaderMeta, CustomShaderPreset } from "./types.js";

export const BUILT_IN_SHADERS: readonly BuiltInShaderMeta[] = [
  {
    id: "nearest-integer",
    name: "Nearest Integer",
    modeIndex: 0,
    description: "Pixel-perfect crisp nearest-neighbor scaling.",
    defaultParams: [0, 0, 0, 0],
    paramLabels: ["Unused", "Unused", "Unused", "Unused"],
  },
  {
    id: "sharp-bilinear",
    name: "Sharp-Bilinear",
    modeIndex: 1,
    description: "Fractional anti-aliased pixel edges without blurry smear.",
    defaultParams: [1.0, 0, 0, 0],
    paramLabels: ["Sharpness", "Unused", "Unused", "Unused"],
  },
  {
    id: "lightweight-crt",
    name: "Lightweight CRT",
    modeIndex: 2,
    description: "Subtle scanlines, mild barrel curvature, and aperture mask.",
    defaultParams: [0.05, 0.28, 0.12, 0],
    paramLabels: ["Curvature", "Scanlines", "Phosphor Mask", "Unused"],
  },
  {
    id: "lcd-dot-grid",
    name: "LCD Dot Grid",
    modeIndex: 3,
    description: "Handheld pixel gridlines and gentle sub-pixel separation.",
    defaultParams: [0.24, 0.12, 0, 0],
    paramLabels: ["Grid Strength", "Sub-Pixel Tint", "Unused", "Unused"],
  },
] as const;

export function getBuiltInShaderMeta(id: BuiltInShaderId): BuiltInShaderMeta {
  return BUILT_IN_SHADERS.find((s) => s.id === id) ?? BUILT_IN_SHADERS[0]!;
}

export const PRESENT_2D_WGSL = `// SPDX-License-Identifier: MIT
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
`;

export const PRESENT_2D_GLSL_VERT = `#version 300 es
// SPDX-License-Identifier: MIT
out vec2 v_uv;
void main() {
  vec2 positions[3] = vec2[3](
    vec2(-1.0, -1.0),
    vec2(3.0, -1.0),
    vec2(-1.0, 3.0)
  );
  vec2 p = positions[gl_VertexID];
  gl_Position = vec4(p, 0.0, 1.0);
  v_uv = vec2((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
}
`;

export const PRESENT_2D_GLSL_FRAG = `#version 300 es
// SPDX-License-Identifier: MIT
// Built-in WebGL2 GLSL ES 3.00 fragment shader supporting 4 MIT post shaders:
// 0 = Nearest Integer, 1 = Sharp-Bilinear, 2 = Lightweight CRT, 3 = LCD Dot Grid.
precision highp float;

uniform sampler2D u_tex;
uniform vec2 u_resolution;
uniform vec2 u_source_size;
uniform vec4 u_params;
uniform vec4 u_uv_rect;
uniform uint u_frame;
uniform uint u_mode;
uniform uint u_lcd_gamma;

in vec2 v_uv;
out vec4 fragColor;

vec2 mapCropUv(vec2 uv) {
  return mix(u_uv_rect.xy, u_uv_rect.zw, uv);
}

vec3 sampleNearest(vec2 uv) {
  vec2 texel = (floor(uv * u_source_size) + vec2(0.5)) / u_source_size;
  return texture(u_tex, texel).rgb;
}

vec3 sampleSharpBilinear(vec2 uv, float sharpness) {
  vec2 texel = uv * u_source_size;
  vec2 texelFloor = floor(texel);
  vec2 f = texel - texelFloor;
  vec2 scale = max(vec2(1.0), u_resolution / max(u_source_size, vec2(1.0)));
  vec2 region = clamp(vec2(0.5) / (scale * max(0.25, sharpness)), vec2(0.001), vec2(0.5));
  vec2 smoothF = smoothstep(vec2(0.5) - region, vec2(0.5) + region, f);
  vec2 sampleUv = (texelFloor + smoothF + vec2(0.5)) / u_source_size;
  return texture(u_tex, clamp(sampleUv, vec2(0.0), vec2(1.0))).rgb;
}

vec3 applyLcdGamma(vec3 color) {
  vec3 lin = pow(max(color, vec3(0.0)), vec3(2.4));
  vec3 corrected = vec3(
    lin.r * 0.88 + lin.g * 0.09 + lin.b * 0.03,
    lin.r * 0.05 + lin.g * 0.86 + lin.b * 0.09,
    lin.r * 0.02 + lin.g * 0.12 + lin.b * 0.86
  );
  return pow(clamp(corrected, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
}

void main() {
  // Reference u_frame cleanly so custom shader uniform reflection matches built-in layout
  float _frameKeep = float(u_frame & 1u) * 0.0;
  vec3 color;

  if (u_mode == 0u) {
    color = sampleNearest(mapCropUv(v_uv));
  } else if (u_mode == 1u) {
    float sharpness = u_params.x > 0.0 ? u_params.x : 1.0;
    color = sampleSharpBilinear(mapCropUv(v_uv), sharpness);
  } else if (u_mode == 2u) {
    float curve = clamp(u_params.x, 0.0, 0.25);
    float scanStrength = clamp(u_params.y, 0.0, 0.75);
    float maskStrength = clamp(u_params.z, 0.0, 0.45);
    vec2 centered = v_uv * 2.0 - vec2(1.0);
    float r2 = dot(centered, centered);
    vec2 warped = centered * (1.0 + curve * r2);
    vec2 crtUv = warped * 0.5 + vec2(0.5);
    if (crtUv.x < 0.0 || crtUv.x > 1.0 || crtUv.y < 0.0 || crtUv.y > 1.0) {
      fragColor = vec4(0.0, 0.0, 0.0, 1.0);
      return;
    }
    vec2 cropUv = mapCropUv(crtUv);
    vec3 base = sampleSharpBilinear(cropUv, 1.0);
    float scanPhase = sin(cropUv.y * u_source_size.y * 6.2831853);
    float scanline = 1.0 - scanStrength * (0.5 - 0.5 * scanPhase);
    int pxCol = int(floor(gl_FragCoord.x)) % 3;
    vec3 mask = vec3(1.0);
    if (pxCol == 0) {
      mask = vec3(1.0, 1.0 - maskStrength, 1.0 - maskStrength);
    } else if (pxCol == 1) {
      mask = vec3(1.0 - maskStrength, 1.0, 1.0 - maskStrength);
    } else {
      mask = vec3(1.0 - maskStrength, 1.0 - maskStrength, 1.0);
    }
    float vig = clamp(1.0 - 0.14 * r2, 0.6, 1.0);
    color = base * scanline * mask * vig * 1.08;
  } else {
    float gridStrength = clamp(u_params.x, 0.0, 0.6);
    float subpixelStrength = clamp(u_params.y, 0.0, 0.35);
    vec2 cropUv = mapCropUv(v_uv);
    vec3 base = sampleNearest(cropUv);
    vec2 cell = fract(cropUv * u_source_size);
    float borderX = smoothstep(0.0, 0.12, cell.x) * smoothstep(0.0, 0.12, 1.0 - cell.x);
    float borderY = smoothstep(0.0, 0.12, cell.y) * smoothstep(0.0, 0.12, 1.0 - cell.y);
    float grid = mix(1.0 - gridStrength, 1.0, borderX * borderY);
    int subIdx = int(floor(cell.x * 3.0));
    vec3 sub = vec3(1.0);
    if (subIdx == 0) {
      sub = vec3(1.0 + subpixelStrength, 1.0 - subpixelStrength * 0.5, 1.0 - subpixelStrength * 0.5);
    } else if (subIdx == 1) {
      sub = vec3(1.0 - subpixelStrength * 0.5, 1.0 + subpixelStrength, 1.0 - subpixelStrength * 0.5);
    } else {
      sub = vec3(1.0 - subpixelStrength * 0.5, 1.0 - subpixelStrength * 0.5, 1.0 + subpixelStrength);
    }
    color = base * grid * sub;
  }

  if (u_lcd_gamma != 0u) {
    color = applyLcdGamma(color);
  }
  fragColor = vec4(clamp(color + _frameKeep, vec3(0.0), vec3(1.0)), 1.0);
}
`;

export interface CustomShaderParseResult {
  readonly ok: boolean;
  readonly preset?: CustomShaderPreset;
  readonly error?: string;
}

const MAX_SHADER_SOURCE_CHARS = 64 * 1024;

/**
 * Parses and validates a single-pass `.wshader.json` custom shader preset:
 * `{ name: string, version: 1, wgsl?: string, glsl300?: string, params?: number[] }`
 */
export function parseCustomShaderPreset(jsonText: string): CustomShaderParseResult {
  if (jsonText.length > MAX_SHADER_SOURCE_CHARS * 2) {
    return { ok: false, error: "Custom shader preset exceeds 128 KiB safety limit." };
  }

  let raw: unknown;
  try {
    raw = JSON.parse(jsonText);
  } catch (err) {
    return {
      ok: false,
      error: `Invalid JSON in .wshader.json: ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    return { ok: false, error: "Custom shader preset must be a JSON object." };
  }

  const obj = raw as Record<string, unknown>;
  if (typeof obj.name !== "string" || obj.name.trim().length === 0) {
    return { ok: false, error: "Custom shader preset requires a non-empty string 'name'." };
  }
  if (obj.version !== 1) {
    return {
      ok: false,
      error: `Unsupported .wshader.json version '${String(obj.version)}' (expected version: 1).`,
    };
  }

  const wgsl = typeof obj.wgsl === "string" && obj.wgsl.trim().length > 0 ? obj.wgsl : undefined;
  const glsl300 =
    typeof obj.glsl300 === "string" && obj.glsl300.trim().length > 0 ? obj.glsl300 : undefined;

  if (!wgsl && !glsl300) {
    return {
      ok: false,
      error: "Custom shader preset must define at least one of 'wgsl' or 'glsl300'.",
    };
  }
  if (wgsl && wgsl.length > MAX_SHADER_SOURCE_CHARS) {
    return { ok: false, error: "Custom WGSL shader source exceeds 64 KiB limit." };
  }
  if (glsl300 && glsl300.length > MAX_SHADER_SOURCE_CHARS) {
    return { ok: false, error: "Custom GLSL300 shader source exceeds 64 KiB limit." };
  }

  const params: [number, number, number, number] = [0, 0, 0, 0];
  if (obj.params !== undefined) {
    if (!Array.isArray(obj.params) || obj.params.length > 4) {
      return { ok: false, error: "'params' must be an array of up to 4 finite numbers." };
    }
    for (let i = 0; i < obj.params.length; i++) {
      const v = obj.params[i];
      if (typeof v !== "number" || !Number.isFinite(v)) {
        return { ok: false, error: `Invalid numeric value at params[${i}].` };
      }
      params[i] = v;
    }
  }

  return {
    ok: true,
    preset: {
      name: obj.name.trim().slice(0, 64),
      version: 1,
      wgsl,
      glsl300,
      params,
    },
  };
}

/**
 * Ensures a custom WGSL fragment shader has the standard vertex entrypoint & uniform bindings
 * if the user supplied only a fragment shader (`@fragment fn fs_main(...)`).
 */
export function buildCustomWgslSource(userWgsl: string): string {
  if (userWgsl.includes("@vertex")) {
    return userWgsl;
  }
  return `// SPDX-License-Identifier: MIT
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

${userWgsl}
`;
}

/**
 * Normalizes a custom GLSL ES 3.00 fragment shader so `#version 300 es` is always line 1.
 */
export function buildCustomGlslFragSource(userGlsl: string): string {
  const trimmed = userGlsl.trimStart();
  if (trimmed.startsWith("#version 300 es")) {
    return trimmed;
  }
  return `#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform vec2 u_resolution;
uniform vec2 u_source_size;
uniform vec4 u_params;
uniform vec4 u_uv_rect;
uniform uint u_frame;
in vec2 v_uv;
out vec4 fragColor;
${trimmed}
`;
}
