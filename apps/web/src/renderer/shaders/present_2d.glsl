#version 300 es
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
