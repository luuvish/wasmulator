// SPDX-License-Identifier: MIT
//! Unified headless host `wgpu` renderer for all 16 emulated systems (Metal / Vulkan / DX12)
//! with clean deterministic software fallback when no GPU adapter is available.
//!
//! Capabilities:
//! - 2D presentation WGSL pipelines (`Nearest Integer`, `Sharp-Bilinear`, `Lightweight CRT`,
//!   `LCD Dot Grid`, plus validated single-pass `.wshader.json` custom WGSL with automatic
//!   fallback to `Nearest Integer` on validation error).
//! - `WGP1` 3D command-stream execution (`ShaderPipelineId`: `Present2D=0`, `Nds3d=1`,
//!   `PspGu=2`, `Psx3d=3`, `N64Rdp=4` HLE + `"RDP1"` Compute LLE + VI AA/divot/gamma,
//!   `DcPvr2=5` per-pixel OIT + 2-volume modifier shadow volumes + 128-entry fog table,
//!   `SaturnVdp1=6` distorted-quad projective UV + clipping windows + mesh dither/smooth +
//!   Gouraud + shadow + VDP2 Color Offset + Virtual RTT `rt=1 -> rt=0` compositing,
//!   `1×–4×` internal scaling, 64-bit texture hash cache, and GPU→GPU Virtual RTT pool).

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    GpuCommandIter, GpuCommandOpcode, PixelFormat, ShaderPipelineId, GPU_COMMAND_STREAM_MAGIC,
    GPU_COMMAND_STREAM_VERSION,
};

use crate::dc_pvr2::{
    default_dc_fog_table_bytes, default_dc_slot0_bytes, detect_dc_display_dimensions,
    execute_dc_pvr2_software, resolve_dc_pipeline_key, resolve_dc_rtt_index, write_buffer_aligned4,
    DcPassKind, DcPvr2GpuState, DcRecordedDraw, DC_DISPLAY_CTRL_MODVOL_ENABLED,
    DC_PVR2_UNIFORM_SLOT0_BYTES, DC_PVR2_UNIFORM_SLOT1_BYTES, DC_PVR2_VERTEX_STRIDE,
};
use crate::n64_rdp::{
    apply_n64_vi_post, count_rdp1_draw_calls, default_n64_slot0_bytes,
    detect_n64_display_dimensions, execute_n64_hle_software, execute_n64_rdp1_software,
    n64_vi_mode_from_flags, probe_n64_stream, N64LleDispatchUniforms, SwTexture,
    N64_PIPELINE_FLAG_COMPUTE_LLE, N64_RDP1_HEADER_BYTES, N64_RDP_COMPOSITE_WGSL,
    N64_RDP_HLE_WGSL, N64_RDP_LLE_COMPUTE_WGSL, N64_RDP_TMEM_BYTES, N64_RDP_UNIFORM_SLOT0_BYTES,
    N64_RDP_VERTEX_STRIDE, N64_TEX_FLAG_BILINEAR, N64_TEX_FLAG_CLAMP_S, N64_TEX_FLAG_CLAMP_T,
    N64_TEX_FLAG_MIRROR_S, N64_TEX_FLAG_MIRROR_T,
};
use crate::saturn_vdp1::{
    default_saturn_slot0_bytes, detect_saturn_display_dimensions, effective_saturn_blend_mode,
    execute_saturn_vdp1_software, resolve_saturn_pipeline_key, resolve_saturn_rtt_index,
    unpack_saturn_bind_flags, SaturnRecordedDraw, SaturnVdp1GpuState, SATURN_BLEND_OPAQUE,
    SATURN_BLEND_SHADOW, SATURN_VDP1_UNIFORM_SLOT0_BYTES, SATURN_VDP1_VERTEX_STRIDE,
};
use crate::{GpuBackendKind, RendererError};

const MAX_SHADER_SOURCE_CHARS: usize = 64 * 1024;
const MAX_TEXTURE_CACHE_ENTRIES: usize = 256;
/// Supports 0-based NDS banks (`0..=3`) and 1-based PSP/PSX/N64 Virtual RTTs (`1..=8`) cleanly.
const VIRTUAL_RTT_SLOTS: usize = 9;

#[inline]
fn resolve_virtual_rtt_slot(rtt_id: u32) -> usize {
    let idx = rtt_id as usize;
    if idx < VIRTUAL_RTT_SLOTS {
        idx
    } else {
        idx % VIRTUAL_RTT_SLOTS
    }
}

/// Built-in 2D post-processing shader IDs matching `apps/web/src/renderer/post-shaders.ts`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BuiltInPostShader {
    #[default]
    #[serde(rename = "nearest-integer")]
    NearestInteger = 0,
    #[serde(rename = "sharp-bilinear")]
    SharpBilinear = 1,
    #[serde(rename = "lightweight-crt")]
    LightweightCrt = 2,
    #[serde(rename = "lcd-dot-grid")]
    LcdDotGrid = 3,
}

impl BuiltInPostShader {
    pub fn from_slug(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "nearest" | "nearest-integer" | "nearest_integer" => Some(Self::NearestInteger),
            "sharp-bilinear" | "sharp_bilinear" => Some(Self::SharpBilinear),
            "crt" | "lightweight-crt" | "lightweight_crt" => Some(Self::LightweightCrt),
            "lcd" | "lcd-dot-grid" | "lcd_dot_grid" => Some(Self::LcdDotGrid),
            _ => None,
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::NearestInteger => "Nearest Integer",
            Self::SharpBilinear => "Sharp-Bilinear",
            Self::LightweightCrt => "Lightweight CRT",
            Self::LcdDotGrid => "LCD Dot Grid",
        }
    }

    pub const fn default_params(self) -> [f32; 4] {
        match self {
            Self::NearestInteger => [0.0, 0.0, 0.0, 0.0],
            Self::SharpBilinear => [1.0, 0.0, 0.0, 0.0],
            Self::LightweightCrt => [0.05, 0.28, 0.12, 0.0],
            Self::LcdDotGrid => [0.24, 0.12, 0.0, 0.0],
        }
    }
}

/// Validated single-pass `.wshader.json` custom shader preset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomShaderPreset {
    pub name: String,
    pub version: u32,
    #[serde(default)]
    pub wgsl: Option<String>,
    #[serde(default)]
    pub glsl300: Option<String>,
    #[serde(default)]
    pub params: [f32; 4],
}

/// Result of selecting a built-in or custom `.wshader.json` presentation shader.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderApplyResult {
    pub ok: bool,
    #[serde(rename = "activeShaderName")]
    pub active_shader_name: String,
    #[serde(rename = "fellBackToNearest")]
    pub fell_back_to_nearest: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

/// Output of a 2D host presentation render pass.
#[derive(Clone, Debug)]
pub struct Render2dResult {
    pub width: u16,
    pub height: u16,
    pub rgba: Vec<u8>,
    pub gpu_ms: f32,
    pub backend: GpuBackendKind,
}

/// Execution telemetry for a `WGP1` 3D command-stream frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Gpu3dMetrics {
    pub backend: GpuBackendKind,
    pub internal_scale: u8,
    pub target_width: u16,
    pub target_height: u16,
    pub command_count: u32,
    pub pass_count: u32,
    pub draw_calls: u32,
    pub textures_uploaded: u32,
    pub texture_cache_hits: u32,
    pub rtt_captures: u32,
    pub rtt_binds: u32,
    pub gpu_ms: f32,
}

/// Output of a `WGP1` 3D render pass.
#[derive(Clone, Debug)]
pub struct Render3dResult {
    pub width: u16,
    pub height: u16,
    pub rgba: Vec<u8>,
    pub metrics: Gpu3dMetrics,
}

/// Parses and structurally validates a single-pass `.wshader.json` preset.
pub fn parse_custom_shader_json(json_text: &str) -> Result<CustomShaderPreset, RendererError> {
    if json_text.len() > MAX_SHADER_SOURCE_CHARS * 2 {
        return Err(RendererError::Shader(String::from(
            "custom shader preset exceeds 128 KiB limit",
        )));
    }
    let val: serde_json::Value = serde_json::from_str(json_text)
        .map_err(|e| RendererError::Shader(format!("invalid .wshader.json: {e}")))?;
    let obj = val
        .as_object()
        .ok_or_else(|| RendererError::Shader(String::from("shader preset must be a JSON object")))?;

    let name = obj
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            RendererError::Shader(String::from(
                "custom shader preset requires non-empty string 'name'",
            ))
        })?
        .chars()
        .take(64)
        .collect::<String>();

    let version = obj
        .get("version")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| RendererError::Shader(String::from("missing integer 'version'")))?;
    if version != 1 {
        return Err(RendererError::Shader(format!(
            "unsupported .wshader.json version {version} (expected 1)"
        )));
    }

    let wgsl = obj
        .get("wgsl")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty());
    let glsl300 = obj
        .get("glsl300")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty());

    if wgsl.is_none() && glsl300.is_none() {
        return Err(RendererError::Shader(String::from(
            "custom shader preset requires 'wgsl' or 'glsl300'",
        )));
    }
    if let Some(ref w) = wgsl {
        if w.len() > MAX_SHADER_SOURCE_CHARS {
            return Err(RendererError::Shader(String::from(
                "custom WGSL source exceeds 64 KiB limit",
            )));
        }
    }

    let mut params = [0.0f32; 4];
    if let Some(raw_params) = obj.get("params") {
        let arr = raw_params.as_array().ok_or_else(|| {
            RendererError::Shader(String::from("'params' must be an array of up to 4 numbers"))
        })?;
        if arr.len() > 4 {
            return Err(RendererError::Shader(String::from(
                "'params' array supports at most 4 elements",
            )));
        }
        for (i, item) in arr.iter().enumerate() {
            let n = item.as_f64().ok_or_else(|| {
                RendererError::Shader(format!("invalid numeric value at params[{i}]"))
            })? as f32;
            if !n.is_finite() {
                return Err(RendererError::Shader(format!(
                    "non-finite numeric value at params[{i}]"
                )));
            }
            params[i] = n;
        }
    }

    Ok(CustomShaderPreset {
        name,
        version: 1,
        wgsl,
        glsl300,
        params,
    })
}

/// Prepends the canonical 2D vertex shader and `WmulUniforms` bindings if a user's custom
/// `.wshader.json` WGSL defines only `@fragment fn fs_main(...)`.
pub fn build_custom_wgsl_source(user_wgsl: &str) -> String {
    if user_wgsl.contains("@vertex") {
        return user_wgsl.to_string();
    }
    format!(
        r#"// SPDX-License-Identifier: MIT
struct WmulUniforms {{
  u_resolution: vec2<f32>,
  u_source_size: vec2<f32>,
  u_params: vec4<f32>,
  u_uv_rect: vec4<f32>,
  u_frame: u32,
  u_mode: u32,
  u_lcd_gamma: u32,
  _pad: u32,
}};

@group(0) @binding(0) var<uniform> u: WmulUniforms;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsOut {{
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
}};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {{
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
}}

{user_wgsl}
"#
    )
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct WmulUniforms {
    u_resolution: [f32; 2],
    u_source_size: [f32; 2],
    u_params: [f32; 4],
    u_uv_rect: [f32; 4],
    u_frame: u32,
    u_mode: u32,
    u_lcd_gamma: u32,
    _pad: u32,
}

const PRESENT_2D_WGSL: &str = r#"// SPDX-License-Identifier: MIT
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
  let uv = in.uv;
  var color: vec3<f32>;

  if (u.u_mode == 0u) {
    color = sample_nearest(map_crop_uv(uv));
  } else if (u.u_mode == 1u) {
    let sharpness = select(1.0, u.u_params.x, u.u_params.x > 0.0);
    color = sample_sharp_bilinear(map_crop_uv(uv), sharpness);
  } else if (u.u_mode == 2u) {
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
"#;

const NDS_3D_WGSL: &str = r#"// SPDX-License-Identifier: MIT
struct Nds3dUniformSlot0 {
  disp3dcnt: u32,
  alpha_test_ref: u32,
  w_buffer: u32,
  internal_scale: u32,
  fog_color: vec4<f32>,
  fog_offset: f32,
  fog_shift: f32,
  fog_enable: f32,
  edge_enable: f32,
  clear_color: vec4<f32>,
};

struct Nds3dUniformSlot1 {
  toon_table: array<vec4<f32>, 32>,
  edge_colors: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> u0: Nds3dUniformSlot0;
@group(0) @binding(1) var<uniform> u1: Nds3dUniformSlot1;
@group(0) @binding(2) var u_sampler: sampler;
@group(0) @binding(3) var u_tex: texture_2d<f32>;

struct VsIn {
  @location(0) clip_pos: vec4<f32>,
  @location(1) color: vec4<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) attr: vec2<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) @interpolate(flat) poly_flags: u32,
  @location(3) w_depth: f32,
};

@vertex
fn vs_nds_3d(in: VsIn) -> VsOut {
  var out: VsOut;
  var pos = in.clip_pos;
  let safe_w = select(pos.w, 1.0, abs(pos.w) < 0.00001);
  if (u0.w_buffer != 0u) {
    let w_norm = clamp(in.attr.y / 4096.0, 0.0, 1.0);
    pos.z = w_norm * safe_w;
  } else {
    pos.z = (pos.z + safe_w) * 0.5;
  }
  out.pos = pos;
  out.color = in.color;
  out.uv = in.uv;
  out.poly_flags = u32(max(0.0, floor(in.attr.x + 0.5)));
  out.w_depth = in.attr.y;
  return out;
}

@fragment
fn fs_nds_3d(in: VsOut) -> @location(0) vec4<f32> {
  let sampled_tex = textureSample(u_tex, u_sampler, in.uv);
  let depth_grad = fwidth(in.w_depth);

  let flags = in.poly_flags;
  let poly_textured = (flags & 1u) != 0u;
  let poly_mode = (flags >> 1u) & 3u;
  let poly_fog = (flags & 8u) != 0u;
  let poly_alpha_test = (flags & 16u) != 0u;
  let poly_id = (flags >> 6u) & 63u;

  let tex_enabled = poly_textured && ((u0.disp3dcnt & 1u) != 0u);
  let tex = select(vec4<f32>(1.0, 1.0, 1.0, 1.0), sampled_tex, tex_enabled);

  var rgb = in.color.rgb;
  var alpha = in.color.a;

  if (poly_mode == 0u) {
    rgb = tex.rgb * in.color.rgb;
    alpha = tex.a * in.color.a;
  } else if (poly_mode == 1u) {
    rgb = mix(in.color.rgb, tex.rgb, tex.a);
    alpha = in.color.a;
  } else if (poly_mode == 2u) {
    let toon_idx = clamp(u32(floor(clamp(in.color.r, 0.0, 1.0) * 31.0 + 0.5)), 0u, 31u);
    let toon_color = u1.toon_table[toon_idx].rgb;
    if ((u0.disp3dcnt & 2u) == 0u) {
      rgb = tex.rgb * toon_color;
    } else {
      rgb = clamp(tex.rgb * in.color.rgb + toon_color, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    alpha = tex.a * in.color.a;
  } else {
    rgb = tex.rgb * in.color.rgb * 0.5;
    alpha = tex.a * in.color.a;
  }

  if (alpha < (1.0 / 62.0)) {
    discard;
  }
  let alpha_test_enabled = ((u0.disp3dcnt & 4u) != 0u) || poly_alpha_test;
  if (alpha_test_enabled) {
    let alpha5 = floor(clamp(alpha, 0.0, 1.0) * 31.0 + 0.5);
    if (alpha5 <= f32(u0.alpha_test_ref & 31u)) {
      discard;
    }
  }

  if ((u0.edge_enable > 0.5) && ((u0.disp3dcnt & 32u) != 0u)) {
    let scale_f = f32(max(1u, u0.internal_scale));
    let edge_threshold = 48.0 / scale_f;
    if (depth_grad > edge_threshold) {
      let edge_idx = (poly_id >> 3u) & 7u;
      rgb = mix(rgb, u1.edge_colors[edge_idx].rgb, 0.75);
    }
  }

  if ((u0.fog_enable > 0.5) && ((u0.disp3dcnt & 128u) != 0u) && poly_fog) {
    let depth_norm = clamp(in.w_depth / 4096.0, 0.0, 1.0);
    let fog_span = max(0.0001, exp2(-clamp(u0.fog_shift, 0.0, 10.0)));
    let fog_factor = clamp((depth_norm - u0.fog_offset) / fog_span, 0.0, 1.0) * u0.fog_color.a;
    if ((u0.disp3dcnt & 64u) != 0u) {
      alpha = mix(alpha, u0.fog_color.a, fog_factor);
    } else {
      rgb = mix(rgb, u0.fog_color.rgb, fog_factor);
      alpha = mix(alpha, u0.fog_color.a, fog_factor);
    }
  }

  let _keep = u0.clear_color.a * 0.0;
  return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(alpha + _keep, 0.0, 1.0));
}
"#;

const PSP_GU_WGSL: &str = r#"// SPDX-License-Identifier: MIT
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
  if (func == 0u) { return false; }
  else if (func == 1u) { return true; }
  else if (func == 2u) { return val == ref_val; }
  else if (func == 3u) { return val != ref_val; }
  else if (func == 4u) { return val < ref_val; }
  else if (func == 5u) { return val <= ref_val; }
  else if (func == 6u) { return val > ref_val; }
  return val >= ref_val;
}

@vertex
fn vs_psp_gu(in: VsIn) -> VsOut {
  var out: VsOut;
  var pos = in.clip_pos;
  let safe_w = select(pos.w, 1.0, abs(pos.w) < 0.00001);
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
  let sampled_tex = textureSample(u_tex, u_sampler, in.uv);
  let flags = in.attr_flags;
  let v_textured = (flags & 1u) != 0u;
  let tex_func = (flags >> 1u) & 7u;
  let tex_alpha = (flags & 16u) != 0u;
  let tex_double = (flags & 32u) != 0u;
  let v_alpha_test = (flags & 128u) != 0u;
  let v_alpha_func = (flags >> 8u) & 7u;
  let sep_spec = (flags & 32768u) != 0u;
  let clear_mode = (u0.gu_flags & 256u) != 0u;

  var rgb = in.color.rgb;
  var alpha = in.color.a;

  if (!clear_mode) {
    let tex_enabled = v_textured && ((u0.gu_flags & 1u) != 0u);
    if (tex_enabled) {
      let color_scale = select(1.0, 2.0, tex_double);
      if (tex_func == 0u) {
        rgb = in.color.rgb * sampled_tex.rgb * color_scale;
        alpha = select(in.color.a, in.color.a * sampled_tex.a, tex_alpha);
      } else if (tex_func == 1u) {
        rgb = select(sampled_tex.rgb, mix(in.color.rgb, sampled_tex.rgb, sampled_tex.a), tex_alpha) * color_scale;
        alpha = in.color.a;
      } else if (tex_func == 2u) {
        rgb = mix(in.color.rgb, u0.tex_env_color.rgb, sampled_tex.rgb) * color_scale;
        alpha = select(in.color.a, in.color.a * sampled_tex.a, tex_alpha);
      } else if (tex_func == 3u) {
        rgb = sampled_tex.rgb * color_scale;
        alpha = select(in.color.a, sampled_tex.a, tex_alpha);
      } else {
        rgb = (in.color.rgb + sampled_tex.rgb) * color_scale;
        alpha = select(in.color.a, in.color.a * sampled_tex.a, tex_alpha);
      }
      rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
      alpha = clamp(alpha, 0.0, 1.0);
    }
    if (sep_spec) {
      rgb = clamp(rgb + in.specular.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    }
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
  }
  let _keep = (u0.fog_color.a + u0.fog_params.x + u0.ambient_color.a + u0.clear_color.a + u0.blend_fix_a.a + u0.blend_fix_b.a + f32(u0.color_test_ref & 1u) + f32(u0.color_test_mask & 1u)) * 0.0;
  return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(alpha + _keep, 0.0, 1.0));
}
"#;

const PSX_3D_WGSL: &str = r#"// SPDX-License-Identifier: MIT
struct Psx3dUniformSlot0 {
  psx_flags: u32,
  tex_window: u32,
  internal_scale: u32,
  blend_mode: u32,
  draw_area: vec4<f32>,
  display_area: vec4<f32>,
  clear_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u0: Psx3dUniformSlot0;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsIn {
  @location(0) clip_pos: vec4<f32>,
  @location(1) color: vec4<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) attr: vec2<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) @interpolate(flat) poly_flags: u32,
  @location(3) pgxp_depth: f32,
};

@vertex
fn vs_psx_3d(in: VsIn) -> VsOut {
  var out: VsOut;
  var pos = in.clip_pos;
  let pgxp_on = (u0.psx_flags & 1u) != 0u;
  if (!pgxp_on && abs(pos.w) >= 0.00001) {
    pos = vec4<f32>(pos.x / pos.w, pos.y / pos.w, pos.z / pos.w, 1.0);
  }
  let safe_w = select(pos.w, 1.0, abs(pos.w) < 0.00001);
  pos.z = (pos.z + safe_w) * 0.5;
  out.pos = pos;
  out.color = in.color;
  out.uv = in.uv;
  out.poly_flags = u32(max(0.0, floor(in.attr.x + 0.5)));
  out.pgxp_depth = in.attr.y;
  return out;
}

@fragment
fn fs_psx_3d(in: VsOut) -> @location(0) vec4<f32> {
  let sampled_tex = textureSample(u_tex, u_sampler, in.uv);
  let flags = in.poly_flags;
  let v_textured = (flags & 1u) != 0u;
  let raw_tex = (flags & 2u) != 0u;
  let alpha_test_discard = (flags & 2048u) != 0u;
  let tex_enabled = v_textured && ((u0.psx_flags & 32u) == 0u);

  var rgb = clamp(in.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  if (tex_enabled) {
    if (alpha_test_discard && (sampled_tex.a < 0.05)) {
      discard;
    }
    if (raw_tex) {
      rgb = sampled_tex.rgb;
    } else {
      rgb = clamp(sampled_tex.rgb * in.color.rgb * 2.0, vec3<f32>(0.0), vec3<f32>(1.0));
    }
  }
  let _keep = (u0.draw_area.x + u0.display_area.x + u0.clear_color.a + in.pgxp_depth + f32(u0.tex_window & 1u) + f32(u0.internal_scale & 1u) + f32(u0.blend_mode & 1u)) * 0.0;
  return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(1.0 + _keep, 0.0, 1.0));
}
"#;

#[inline]
fn align_copy_bytes_per_row(width: u32) -> u32 {
    let raw = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    raw.div_ceil(align) * align
}

#[inline]
fn unpack_rgba32_to_color(rgba: u32) -> wgpu::Color {
    wgpu::Color {
        r: (rgba & 0xFF) as f64 / 255.0,
        g: ((rgba >> 8) & 0xFF) as f64 / 255.0,
        b: ((rgba >> 16) & 0xFF) as f64 / 255.0,
        a: ((rgba >> 24) & 0xFF) as f64 / 255.0,
    }
}

struct CachedTexture3d {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    flags: u16,
}

struct WgpuGpuState {
    device: wgpu::Device,
    queue: wgpu::Queue,
    // 2D presentation resources
    bgl_2d: wgpu::BindGroupLayout,
    pipeline_layout_2d: wgpu::PipelineLayout,
    builtin_pipeline_2d: wgpu::RenderPipeline,
    custom_pipeline_2d: Option<wgpu::RenderPipeline>,
    uniform_buf_2d: wgpu::Buffer,
    sampler_nearest: wgpu::Sampler,
    sampler_linear: wgpu::Sampler,
    src_tex_2d: Option<(u16, u16, wgpu::Texture, wgpu::TextureView)>,
    dst_tex_2d: Option<(u16, u16, wgpu::Texture, wgpu::TextureView)>,
    staging_buf: Option<(u64, wgpu::Buffer)>,
    // 3D WGP1 resources (NDS / PSP / PSX / N64 RDP)
    bgl_nds: wgpu::BindGroupLayout,
    pipeline_nds_list: wgpu::RenderPipeline,
    pipeline_nds_strip: wgpu::RenderPipeline,
    nds_u0: wgpu::Buffer,
    nds_u1: wgpu::Buffer,
    bgl_psp: wgpu::BindGroupLayout,
    pipeline_psp_list: wgpu::RenderPipeline,
    pipeline_psp_strip: wgpu::RenderPipeline,
    psp_u0: wgpu::Buffer,
    bgl_psx: wgpu::BindGroupLayout,
    pipeline_psx_list: wgpu::RenderPipeline,
    pipeline_psx_strip: wgpu::RenderPipeline,
    psx_u0: wgpu::Buffer,
    // Phase 14 N64 RDP HLE + Compute LLE + VI composite resources
    bgl_n64_hle: wgpu::BindGroupLayout,
    pipeline_n64_list: wgpu::RenderPipeline,
    pipeline_n64_strip: wgpu::RenderPipeline,
    n64_u0: wgpu::Buffer,
    n64_samplers: HashMap<u16, wgpu::Sampler>,
    bgl_n64_lle: wgpu::BindGroupLayout,
    pipeline_n64_lle: wgpu::ComputePipeline,
    n64_lle_cfg_buf: wgpu::Buffer,
    n64_tmem_buf: (u64, wgpu::Buffer),
    n64_rdp_stream_buf: (u64, wgpu::Buffer),
    n64_lle_rdram: Option<(u16, u16, u32, wgpu::Buffer, wgpu::Buffer)>,
    pipeline_n64_composite: wgpu::RenderPipeline,
    n64_vi_out_tex: Option<(u16, u16, wgpu::Texture, wgpu::TextureView)>,
    // Phase 15 Dreamcast PowerVR2 OIT + 2-Volume Modifier Shadow resources
    dc_pvr2: DcPvr2GpuState,
    // Phase 16 Sega Saturn VDP1/VDP2 (`SHADER_SATURN_VDP1`) resources
    saturn_vdp1: SaturnVdp1GpuState,
    _default_white_tex: wgpu::Texture,
    default_white_view: wgpu::TextureView,
    tex_cache_3d: HashMap<u64, CachedTexture3d>,
    tex_cache_lru: VecDeque<u64>,
    target_3d: Option<(
        u16,
        u16,
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::Texture,
        wgpu::TextureView,
    )>,
    rtt_textures: [Option<(u16, u16, wgpu::Texture, wgpu::TextureView)>; VIRTUAL_RTT_SLOTS],
}

impl WgpuGpuState {
    fn try_init() -> Option<(Self, GpuBackendKind, String)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                apply_limit_buckets: false,
            }))
            .ok()
        })?;

        let info = adapter.get_info();
        let backend_kind = match info.backend {
            wgpu::Backend::Metal => GpuBackendKind::WgpuMetal,
            wgpu::Backend::Vulkan => GpuBackendKind::WgpuVulkan,
            wgpu::Backend::Dx12 => GpuBackendKind::WgpuDx12,
            _ => return None,
        };

        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("wasmulator-host-wgpu-device"),
                ..Default::default()
            }))
            .ok()?;

        // 2D presentation pipeline
        let bgl_2d = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wmul-2d-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout_2d = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wmul-2d-pl"),
            bind_group_layouts: &[Some(&bgl_2d)],
            immediate_size: 0,
        });

        let shader_2d = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wmul-present-2d"),
            source: wgpu::ShaderSource::Wgsl(PRESENT_2D_WGSL.into()),
        });
        let builtin_pipeline_2d = Self::create_2d_pipeline(&device, &pipeline_layout_2d, &shader_2d);

        let uniform_buf_2d = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-2d-uniforms"),
            size: std::mem::size_of::<WmulUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("wmul-sampler-nearest"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("wmul-sampler-linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Default 1x1 white RGBA texture for untextured 3D draws
        let default_white_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wmul-default-white"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &default_white_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255u8, 255, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let default_white_view =
            default_white_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // 3D pipelines: NDS (u0 + u1 + sampler + tex), PSP (u0 + sampler + tex), PSX (u0 + sampler + tex)
        let bgl_nds = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wmul-nds-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pl_nds = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wmul-nds-pl"),
            bind_group_layouts: &[Some(&bgl_nds)],
            immediate_size: 0,
        });
        let mod_nds = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wmul-nds-3d"),
            source: wgpu::ShaderSource::Wgsl(NDS_3D_WGSL.into()),
        });
        let attrs_48 = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 16,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 32,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 40,
                shader_location: 3,
            },
        ];
        let pipeline_nds_list = Self::create_3d_pipeline(
            &device,
            &pl_nds,
            &mod_nds,
            "vs_nds_3d",
            "fs_nds_3d",
            48,
            &attrs_48,
            wgpu::PrimitiveTopology::TriangleList,
        );
        let pipeline_nds_strip = Self::create_3d_pipeline(
            &device,
            &pl_nds,
            &mod_nds,
            "vs_nds_3d",
            "fs_nds_3d",
            48,
            &attrs_48,
            wgpu::PrimitiveTopology::TriangleStrip,
        );
        let nds_u0 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-nds-u0"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let nds_u1 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-nds-u1"),
            size: 640,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl_psp = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wmul-psp-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pl_psp = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wmul-psp-pl"),
            bind_group_layouts: &[Some(&bgl_psp)],
            immediate_size: 0,
        });
        let mod_psp = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wmul-psp-gu"),
            source: wgpu::ShaderSource::Wgsl(PSP_GU_WGSL.into()),
        });
        let attrs_64 = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 16,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 32,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 48,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 56,
                shader_location: 4,
            },
        ];
        let pipeline_psp_list = Self::create_3d_pipeline(
            &device,
            &pl_psp,
            &mod_psp,
            "vs_psp_gu",
            "fs_psp_gu",
            64,
            &attrs_64,
            wgpu::PrimitiveTopology::TriangleList,
        );
        let pipeline_psp_strip = Self::create_3d_pipeline(
            &device,
            &pl_psp,
            &mod_psp,
            "vs_psp_gu",
            "fs_psp_gu",
            64,
            &attrs_64,
            wgpu::PrimitiveTopology::TriangleStrip,
        );
        let psp_u0 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-psp-u0"),
            size: 128,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl_psx = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wmul-psx-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pl_psx = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wmul-psx-pl"),
            bind_group_layouts: &[Some(&bgl_psx)],
            immediate_size: 0,
        });
        let mod_psx = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wmul-psx-3d"),
            source: wgpu::ShaderSource::Wgsl(PSX_3D_WGSL.into()),
        });
        let pipeline_psx_list = Self::create_3d_pipeline(
            &device,
            &pl_psx,
            &mod_psx,
            "vs_psx_3d",
            "fs_psx_3d",
            48,
            &attrs_48,
            wgpu::PrimitiveTopology::TriangleList,
        );
        let pipeline_psx_strip = Self::create_3d_pipeline(
            &device,
            &pl_psx,
            &mod_psx,
            "vs_psx_3d",
            "fs_psx_3d",
            48,
            &attrs_48,
            wgpu::PrimitiveTopology::TriangleStrip,
        );
        let psx_u0 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-psx-u0"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Phase 14 N64 RDP HLE pipeline (`SHADER_N64_RDP`, 48-byte stride, 96-byte Slot 0)
        let bgl_n64_hle = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wmul-n64-hle-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pl_n64_hle = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wmul-n64-hle-pl"),
            bind_group_layouts: &[Some(&bgl_n64_hle)],
            immediate_size: 0,
        });
        let mod_n64_hle = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wmul-n64-rdp-hle"),
            source: wgpu::ShaderSource::Wgsl(N64_RDP_HLE_WGSL.into()),
        });
        let pipeline_n64_list = Self::create_3d_pipeline(
            &device,
            &pl_n64_hle,
            &mod_n64_hle,
            "vs_n64_rdp",
            "fs_n64_rdp",
            N64_RDP_VERTEX_STRIDE,
            &attrs_48,
            wgpu::PrimitiveTopology::TriangleList,
        );
        let pipeline_n64_strip = Self::create_3d_pipeline(
            &device,
            &pl_n64_hle,
            &mod_n64_hle,
            "vs_n64_rdp",
            "fs_n64_rdp",
            N64_RDP_VERTEX_STRIDE,
            &attrs_48,
            wgpu::PrimitiveTopology::TriangleStrip,
        );
        let n64_u0 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-n64-u0"),
            size: N64_RDP_UNIFORM_SLOT0_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&n64_u0, 0, &default_n64_slot0_bytes(1, 320, 240));

        // Phase 14 N64 RDP Compute Parallel LLE pipeline (`"RDP1"` Slot 4 + 4 KiB TMEM Slot 5)
        let bgl_n64_lle = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wmul-n64-lle-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl_n64_lle = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wmul-n64-lle-pl"),
            bind_group_layouts: &[Some(&bgl_n64_lle)],
            immediate_size: 0,
        });
        let mod_n64_lle = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wmul-n64-rdp-lle-compute"),
            source: wgpu::ShaderSource::Wgsl(N64_RDP_LLE_COMPUTE_WGSL.into()),
        });
        let pipeline_n64_lle = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wmul-n64-rdp-lle-compute-pl"),
            layout: Some(&pl_n64_lle),
            module: &mod_n64_lle,
            entry_point: Some("cs_n64_rdp_lle"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let n64_lle_cfg_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-n64-lle-cfg"),
            size: std::mem::size_of::<N64LleDispatchUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let init_tmem_cap = N64_RDP_TMEM_BYTES as u64;
        let n64_tmem_buf = (
            init_tmem_cap,
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wmul-n64-tmem"),
                size: init_tmem_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        );
        let init_rdp_stream_cap = 65_536u64;
        let n64_rdp_stream_buf = (
            init_rdp_stream_cap,
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wmul-n64-rdp-stream"),
                size: init_rdp_stream_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        );

        // Phase 14 N64 VI AA/divot/gamma composite pipeline (shares `pipeline_layout_2d`)
        let mod_n64_comp = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wmul-n64-vi-composite"),
            source: wgpu::ShaderSource::Wgsl(N64_RDP_COMPOSITE_WGSL.into()),
        });
        let pipeline_n64_composite =
            Self::create_2d_pipeline(&device, &pipeline_layout_2d, &mod_n64_comp);

        // Phase 15 Sega Dreamcast PowerVR2 (`SHADER_DC_PVR2`) resources
        let dc_pvr2 = DcPvr2GpuState::new(&device, &queue);

        // Phase 16 Sega Saturn VDP1/VDP2 (`SHADER_SATURN_VDP1`) resources
        let saturn_vdp1 = SaturnVdp1GpuState::new(&device, &queue);

        Some((
            Self {
                device,
                queue,
                bgl_2d,
                pipeline_layout_2d,
                builtin_pipeline_2d,
                custom_pipeline_2d: None,
                uniform_buf_2d,
                sampler_nearest,
                sampler_linear,
                src_tex_2d: None,
                dst_tex_2d: None,
                staging_buf: None,
                bgl_nds,
                pipeline_nds_list,
                pipeline_nds_strip,
                nds_u0,
                nds_u1,
                bgl_psp,
                pipeline_psp_list,
                pipeline_psp_strip,
                psp_u0,
                bgl_psx,
                pipeline_psx_list,
                pipeline_psx_strip,
                psx_u0,
                bgl_n64_hle,
                pipeline_n64_list,
                pipeline_n64_strip,
                n64_u0,
                n64_samplers: HashMap::new(),
                bgl_n64_lle,
                pipeline_n64_lle,
                n64_lle_cfg_buf,
                n64_tmem_buf,
                n64_rdp_stream_buf,
                n64_lle_rdram: None,
                pipeline_n64_composite,
                n64_vi_out_tex: None,
                dc_pvr2,
                saturn_vdp1,
                _default_white_tex: default_white_tex,
                default_white_view,
                tex_cache_3d: HashMap::new(),
                tex_cache_lru: VecDeque::new(),
                target_3d: None,
                rtt_textures: std::array::from_fn(|_| None),
            },
            backend_kind,
            info.name,
        ))
    }

    fn create_2d_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("wmul-2d-pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_3d_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        vs_entry: &str,
        fs_entry: &str,
        stride: u64,
        attributes: &[wgpu::VertexAttribute],
        topology: wgpu::PrimitiveTopology,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(fs_entry),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some(vs_entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: stride,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24Plus,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(fs_entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    fn ensure_staging_buffer(&mut self, needed_bytes: u64) -> &wgpu::Buffer {
        let realloc = self
            .staging_buf
            .as_ref()
            .is_none_or(|(cap, _)| *cap < needed_bytes);
        if realloc {
            let cap = needed_bytes.next_power_of_two().max(4096);
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wmul-readback-staging"),
                size: cap,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.staging_buf = Some((cap, buf));
        }
        &self.staging_buf.as_ref().expect("staging allocated").1
    }

    fn readback_texture(&mut self, texture: &wgpu::Texture, width: u16, height: u16) -> Result<Vec<u8>, RendererError> {
        let w = width as u32;
        let h = height as u32;
        let padded_bpr = align_copy_bytes_per_row(w);
        let unpadded_bpr = (w * 4) as usize;
        let total_bytes = padded_bpr as u64 * h as u64;

        // Allocate staging buffer before encoding so borrow scopes stay clean.
        let _ = self.ensure_staging_buffer(total_bytes);
        let staging = &self.staging_buf.as_ref().expect("staging").1;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wmul-readback-enc"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..total_bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| RendererError::Gpu(format!("GPU map_async channel error: {e}")))?
            .map_err(|e| RendererError::Gpu(format!("GPU map_async error: {e:?}")))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| RendererError::Gpu(format!("GPU get_mapped_range error: {e:?}")))?;
        let mut out = vec![0u8; unpadded_bpr * height as usize];
        for row in 0..height as usize {
            let src_start = row * padded_bpr as usize;
            let dst_start = row * unpadded_bpr;
            out[dst_start..dst_start + unpadded_bpr]
                .copy_from_slice(&mapped[src_start..src_start + unpadded_bpr]);
        }
        drop(mapped);
        staging.unmap();
        Ok(out)
    }

    fn try_compile_custom_2d(&mut self, full_wgsl: &str) -> Result<wgpu::RenderPipeline, String> {
        let guard = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("wmul-custom-2d"),
                source: wgpu::ShaderSource::Wgsl(full_wgsl.into()),
            });
        let pipeline = Self::create_2d_pipeline(&self.device, &self.pipeline_layout_2d, &module);
        if let Some(err) = pollster::block_on(guard.pop()) {
            return Err(format!("{err}"));
        }
        Ok(pipeline)
    }

    fn upload_3d_texture(&mut self, hash: u64, width: u16, height: u16, flags: u16, rgba: &[u8]) {
        if width == 0 || height == 0 || rgba.len() < width as usize * height as usize * 4 {
            return;
        }
        if self.tex_cache_3d.contains_key(&hash) {
            return;
        }
        if self.tex_cache_3d.len() >= MAX_TEXTURE_CACHE_ENTRIES {
            if let Some(oldest) = self.tex_cache_lru.pop_front() {
                self.tex_cache_3d.remove(&oldest);
            }
        }
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wmul-3d-tex"),
            size: wgpu::Extent3d {
                width: width as u32,
                height: height as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba[..width as usize * height as usize * 4],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width as u32 * 4),
                rows_per_image: Some(height as u32),
            },
            wgpu::Extent3d {
                width: width as u32,
                height: height as u32,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.tex_cache_3d.insert(
            hash,
            CachedTexture3d {
                _texture: tex,
                view,
                flags,
            },
        );
        self.tex_cache_lru.push_back(hash);
    }

    fn ensure_n64_sampler(&mut self, tex_flags: u16) {
        let key = tex_flags & 0x3F;
        if self.n64_samplers.contains_key(&key) {
            return;
        }
        let f32_bits = key as u32;
        let mode_u = if (f32_bits & N64_TEX_FLAG_CLAMP_S) != 0 {
            wgpu::AddressMode::ClampToEdge
        } else if (f32_bits & N64_TEX_FLAG_MIRROR_S) != 0 {
            wgpu::AddressMode::MirrorRepeat
        } else {
            wgpu::AddressMode::Repeat
        };
        let mode_v = if (f32_bits & N64_TEX_FLAG_CLAMP_T) != 0 {
            wgpu::AddressMode::ClampToEdge
        } else if (f32_bits & N64_TEX_FLAG_MIRROR_T) != 0 {
            wgpu::AddressMode::MirrorRepeat
        } else {
            wgpu::AddressMode::Repeat
        };
        let filter = if (f32_bits & N64_TEX_FLAG_BILINEAR) != 0 {
            wgpu::FilterMode::Linear
        } else {
            wgpu::FilterMode::Nearest
        };
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("wmul-n64-sampler"),
            address_mode_u: mode_u,
            address_mode_v: mode_v,
            mag_filter: filter,
            min_filter: filter,
            ..Default::default()
        });
        self.n64_samplers.insert(key, sampler);
    }

    fn ensure_rtt_texture(&mut self, slot: usize, width: u16, height: u16) {
        let need_rtt = self.rtt_textures[slot]
            .as_ref()
            .is_none_or(|(w, h, ..)| *w != width || *h != height);
        if need_rtt {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("wmul-virtual-rtt"),
                size: wgpu::Extent3d {
                    width: width as u32,
                    height: height as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.rtt_textures[slot] = Some((width, height, tex, view));
        }
    }

    fn ensure_n64_tmem_buffer(&mut self, needed_bytes: u64) {
        let aligned = needed_bytes.max(N64_RDP_TMEM_BYTES as u64);
        if aligned <= self.n64_tmem_buf.0 {
            return;
        }
        let cap = aligned.next_power_of_two().max(N64_RDP_TMEM_BYTES as u64);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-n64-tmem"),
            size: cap,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.n64_tmem_buf = (cap, buf);
    }

    fn ensure_n64_rdp_stream_buffer(&mut self, needed_bytes: u64) {
        if needed_bytes <= self.n64_rdp_stream_buf.0 {
            return;
        }
        let cap = needed_bytes.next_power_of_two().max(65_536);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-n64-rdp-stream"),
            size: cap,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.n64_rdp_stream_buf = (cap, buf);
    }

    fn ensure_n64_lle_buffers(&mut self, width: u16, height: u16) {
        let need_new = self
            .n64_lle_rdram
            .as_ref()
            .is_none_or(|(w, h, ..)| *w != width || *h != height);
        if need_new {
            let bpr = align_copy_bytes_per_row(width as u32);
            let row_stride_px = bpr / 4;
            let total_bytes = (bpr as u64) * (height as u64);
            let color_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wmul-n64-lle-rdram-color"),
                size: total_bytes.max(256),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let z_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wmul-n64-lle-rdram-z"),
                size: total_bytes.max(256),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.n64_lle_rdram = Some((width, height, row_stride_px, color_buf, z_buf));
        }
    }

    fn apply_n64_vi_composite_wgpu(
        &mut self,
        width: u16,
        height: u16,
        vi_mode: u32,
    ) -> Result<Vec<u8>, RendererError> {
        let need_out = self
            .n64_vi_out_tex
            .as_ref()
            .is_none_or(|(w, h, ..)| *w != width || *h != height);
        if need_out {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("wmul-n64-vi-out"),
                size: wgpu::Extent3d {
                    width: width as u32,
                    height: height as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.n64_vi_out_tex = Some((width, height, tex, view));
        }

        let uniforms = WmulUniforms {
            u_resolution: [width as f32, height as f32],
            u_source_size: [width as f32, height as f32],
            u_params: [0.0; 4],
            u_uv_rect: [0.0, 0.0, 1.0, 1.0],
            u_frame: 0,
            u_mode: vi_mode,
            u_lcd_gamma: 0,
            _pad: 0,
        };
        self.queue
            .write_buffer(&self.uniform_buf_2d, 0, bytemuck::bytes_of(&uniforms));

        let src_view = &self.target_3d.as_ref().expect("3d target").3;
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wmul-n64-vi-bg"),
            layout: &self.bgl_2d,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf_2d.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_nearest),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
            ],
        });

        let out_view = &self.n64_vi_out_tex.as_ref().expect("n64 vi out").3;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wmul-n64-vi-enc"),
            });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("wmul-n64-vi-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.pipeline_n64_composite);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.draw(0..3, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));

        let out_tex = self.n64_vi_out_tex.as_ref().expect("n64 vi out").2.clone();
        self.readback_texture(&out_tex, width, height)
    }

    fn clear_3d_target(&self, clear_color: wgpu::Color, clear_depth: f32) {
        let Some((_, _, _, ref color_view, _, ref depth_view)) = self.target_3d else {
            return;
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wmul-3d-clear-enc"),
            });
        {
            let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("wmul-3d-clear-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_depth),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        self.queue.submit(Some(encoder.finish()));
    }

    fn ensure_3d_target(&mut self, width: u16, height: u16) {
        let need_new = self
            .target_3d
            .as_ref()
            .is_none_or(|(w, h, ..)| *w != width || *h != height);
        if need_new {
            let color = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("wmul-3d-color-target"),
                size: wgpu::Extent3d {
                    width: width as u32,
                    height: height as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
            let depth = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("wmul-3d-depth-target"),
                size: wgpu::Extent3d {
                    width: width as u32,
                    height: height as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth24Plus,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
            self.target_3d = Some((width, height, color, color_view, depth, depth_view));
            self.clear_3d_target(wgpu::Color::BLACK, 1.0);
        }
    }
}

/// Unified host `wgpu` renderer (Metal / Vulkan / DX12) with deterministic CPU software fallback.
pub struct HostWgpuRenderer {
    gpu: Option<WgpuGpuState>,
    backend_kind: GpuBackendKind,
    adapter_name: String,
    active_builtin: BuiltInPostShader,
    active_params: [f32; 4],
    active_shader_name: String,
    using_custom_shader: bool,
    lcd_gamma: bool,
    rgb565_scratch: Vec<u8>,
    virtual_rtt_rgba: [Vec<u8>; VIRTUAL_RTT_SLOTS],
    n64_tmem: Vec<u8>,
    sw_tex_cache: HashMap<u64, SwTexture>,
    last_n64_compute_lle_dispatched: bool,
    n64_has_dispatched: bool,
    last_n64_pipeline_flags: u16,
    last_dc_oit_resolved: bool,
    last_dc_modifier_volumes_applied: bool,
    last_dc_pipeline_flags: u16,
    last_saturn_pipeline_flags: u16,
    last_saturn_dims: Option<(u16, u16, u8)>,
    last_wgp1_pipeline: Option<ShaderPipelineId>,
}

impl Default for HostWgpuRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl HostWgpuRenderer {
    /// Initializes a headless host `wgpu` device (Metal / Vulkan / DX12), falling back cleanly
    /// to deterministic software rendering if no compatible GPU adapter is present.
    pub fn new() -> Self {
        let (gpu, backend_kind, adapter_name) = match WgpuGpuState::try_init() {
            Some((state, kind, name)) => (Some(state), kind, name),
            None => (
                None,
                GpuBackendKind::SoftwareFallback,
                String::from("software-fallback"),
            ),
        };
        Self {
            gpu,
            backend_kind,
            adapter_name,
            active_builtin: BuiltInPostShader::NearestInteger,
            active_params: BuiltInPostShader::NearestInteger.default_params(),
            active_shader_name: BuiltInPostShader::NearestInteger
                .display_name()
                .to_string(),
            using_custom_shader: false,
            lcd_gamma: false,
            rgb565_scratch: Vec::new(),
            virtual_rtt_rgba: std::array::from_fn(|_| Vec::new()),
            n64_tmem: vec![0u8; N64_RDP_TMEM_BYTES],
            sw_tex_cache: HashMap::new(),
            last_n64_compute_lle_dispatched: false,
            n64_has_dispatched: false,
            last_n64_pipeline_flags: 0,
            last_dc_oit_resolved: false,
            last_dc_modifier_volumes_applied: false,
            last_dc_pipeline_flags: 0,
            last_saturn_pipeline_flags: 0,
            last_saturn_dims: None,
            last_wgp1_pipeline: None,
        }
    }

    /// Creates a renderer explicitly using deterministic CPU software fallback (useful for tests).
    pub fn new_software_fallback() -> Self {
        Self {
            gpu: None,
            backend_kind: GpuBackendKind::SoftwareFallback,
            adapter_name: String::from("software-fallback"),
            active_builtin: BuiltInPostShader::NearestInteger,
            active_params: BuiltInPostShader::NearestInteger.default_params(),
            active_shader_name: BuiltInPostShader::NearestInteger
                .display_name()
                .to_string(),
            using_custom_shader: false,
            lcd_gamma: false,
            rgb565_scratch: Vec::new(),
            virtual_rtt_rgba: std::array::from_fn(|_| Vec::new()),
            n64_tmem: vec![0u8; N64_RDP_TMEM_BYTES],
            sw_tex_cache: HashMap::new(),
            last_n64_compute_lle_dispatched: false,
            n64_has_dispatched: false,
            last_n64_pipeline_flags: 0,
            last_dc_oit_resolved: false,
            last_dc_modifier_volumes_applied: false,
            last_dc_pipeline_flags: 0,
            last_saturn_pipeline_flags: 0,
            last_saturn_dims: None,
            last_wgp1_pipeline: None,
        }
    }

    /// Clears all 3D render targets, Virtual RTT surfaces, N64 TMEM snapshots, and texture caches
    /// so `load_system` or rendering-mode switches never leak stale frames into subsequent output.
    pub fn reset_3d_state(&mut self) {
        for rtt in &mut self.virtual_rtt_rgba {
            rtt.clear();
        }
        self.n64_tmem.clear();
        self.n64_tmem.resize(N64_RDP_TMEM_BYTES, 0);
        self.sw_tex_cache.clear();
        self.last_n64_compute_lle_dispatched = false;
        self.n64_has_dispatched = false;
        self.last_n64_pipeline_flags = 0;
        self.last_dc_oit_resolved = false;
        self.last_dc_modifier_volumes_applied = false;
        self.last_dc_pipeline_flags = 0;
        self.last_saturn_pipeline_flags = 0;
        self.last_saturn_dims = None;
        self.last_wgp1_pipeline = None;
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.clear_3d_target(wgpu::Color::BLACK, 1.0);
            gpu.target_3d = None;
            gpu.rtt_textures = std::array::from_fn(|_| None);
            gpu.n64_lle_rdram = None;
            gpu.n64_vi_out_tex = None;
            gpu.dc_pvr2.targets = None;
            gpu.saturn_vdp1.targets = None;
            gpu.tex_cache_3d.clear();
            gpu.tex_cache_lru.clear();
            let zero_tmem = [0u8; N64_RDP_TMEM_BYTES];
            gpu.queue.write_buffer(&gpu.n64_tmem_buf.1, 0, &zero_tmem);
        }
    }

    #[inline]
    pub fn backend_kind(&self) -> GpuBackendKind {
        self.backend_kind
    }

    /// Returns `true` if the most recent `ShaderPipelineId::N64Rdp` frame executed via the
    /// `"RDP1"` Compute LLE path (native `wgpu` compute shader or deterministic CPU LLE).
    #[inline]
    pub fn last_n64_compute_lle_dispatched(&self) -> bool {
        self.last_n64_compute_lle_dispatched
    }

    /// Returns the `BindPipeline(ShaderPipelineId::N64Rdp, flags)` bitmask from the most recent N64 frame.
    #[inline]
    pub fn last_n64_pipeline_flags(&self) -> u16 {
        self.last_n64_pipeline_flags
    }

    /// Returns `true` if the most recent `ShaderPipelineId::DcPvr2` frame accumulated and
    /// back-to-front resolved per-pixel OIT translucent fragments.
    #[inline]
    pub fn last_dc_oit_resolved(&self) -> bool {
        self.last_dc_oit_resolved
    }

    /// Returns `true` if the most recent `ShaderPipelineId::DcPvr2` frame applied 2-volume
    /// modifier shadow darkening.
    #[inline]
    pub fn last_dc_modifier_volumes_applied(&self) -> bool {
        self.last_dc_modifier_volumes_applied
    }

    /// Returns the `BindPipeline(ShaderPipelineId::DcPvr2, flags)` bitmask from the most recent DC frame.
    #[inline]
    pub fn last_dc_pipeline_flags(&self) -> u16 {
        self.last_dc_pipeline_flags
    }

    /// Returns the `BindPipeline(ShaderPipelineId::SaturnVdp1, flags)` bitmask from the most recent Saturn frame.
    #[inline]
    pub fn last_saturn_pipeline_flags(&self) -> u16 {
        self.last_saturn_pipeline_flags
    }

    #[inline]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    #[inline]
    pub fn active_shader_name(&self) -> &str {
        &self.active_shader_name
    }

    pub fn set_lcd_gamma(&mut self, enabled: bool) {
        self.lcd_gamma = enabled;
    }

    pub fn set_built_in_shader(
        &mut self,
        shader: BuiltInPostShader,
        params: Option<[f32; 4]>,
    ) -> ShaderApplyResult {
        self.active_builtin = shader;
        self.active_params = params.unwrap_or_else(|| shader.default_params());
        self.active_shader_name = shader.display_name().to_string();
        self.using_custom_shader = false;
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.custom_pipeline_2d = None;
        }
        ShaderApplyResult {
            ok: true,
            active_shader_name: self.active_shader_name.clone(),
            fell_back_to_nearest: false,
            warning: None,
        }
    }

    /// Parses, validates, and compiles a single-pass `.wshader.json` custom WGSL shader.
    /// Automatically falls back to `Nearest Integer` on ANY parse or WGSL validation error.
    pub fn set_custom_shader_json(&mut self, json_text: &str) -> ShaderApplyResult {
        let preset = match parse_custom_shader_json(json_text) {
            Ok(p) => p,
            Err(err) => return self.fallback_to_nearest(err.to_string()),
        };

        let Some(wgsl_raw) = preset.wgsl.as_deref() else {
            return self.fallback_to_nearest(String::from(
                "host wgpu renderer requires a 'wgsl' shader field in .wshader.json",
            ));
        };

        let full_wgsl = build_custom_wgsl_source(wgsl_raw);

        if let Some(gpu) = self.gpu.as_mut() {
            match gpu.try_compile_custom_2d(&full_wgsl) {
                Ok(pipeline) => {
                    gpu.custom_pipeline_2d = Some(pipeline);
                    self.active_params = preset.params;
                    self.active_shader_name = preset.name;
                    self.using_custom_shader = true;
                    ShaderApplyResult {
                        ok: true,
                        active_shader_name: self.active_shader_name.clone(),
                        fell_back_to_nearest: false,
                        warning: None,
                    }
                }
                Err(val_err) => self.fallback_to_nearest(format!(
                    "WGSL validation failed; fell back to Nearest Integer: {val_err}"
                )),
            }
        } else {
            // Software fallback WGSL validation check.
            if let Err(reason) = validate_wgsl_fallback(&full_wgsl) {
                return self.fallback_to_nearest(format!(
                    "WGSL validation failed; fell back to Nearest Integer: {reason}"
                ));
            }
            self.active_params = preset.params;
            self.active_shader_name = preset.name;
            self.using_custom_shader = true;
            ShaderApplyResult {
                ok: true,
                active_shader_name: self.active_shader_name.clone(),
                fell_back_to_nearest: false,
                warning: None,
            }
        }
    }

    fn fallback_to_nearest(&mut self, warning: String) -> ShaderApplyResult {
        self.active_builtin = BuiltInPostShader::NearestInteger;
        self.active_params = BuiltInPostShader::NearestInteger.default_params();
        self.active_shader_name = BuiltInPostShader::NearestInteger
            .display_name()
            .to_string();
        self.using_custom_shader = false;
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.custom_pipeline_2d = None;
        }
        ShaderApplyResult {
            ok: false,
            active_shader_name: self.active_shader_name.clone(),
            fell_back_to_nearest: true,
            warning: Some(warning),
        }
    }

    /// Renders a 2D emulated surface through the active WGSL post shader on host `wgpu`
    /// (or deterministic software fallback) and returns RGBA8888 output pixels.
    #[allow(clippy::too_many_arguments)]
    pub fn render_2d(
        &mut self,
        src_width: u16,
        src_height: u16,
        src_format: PixelFormat,
        src_pixels: &[u8],
        out_width: u16,
        out_height: u16,
        frame_index: u32,
    ) -> Result<Render2dResult, RendererError> {
        let start = Instant::now();
        if src_width == 0 || src_height == 0 || out_width == 0 || out_height == 0 {
            return Err(RendererError::InvalidInput(String::from(
                "render_2d dimensions must be non-zero",
            )));
        }
        let expected_src = src_width as usize * src_height as usize * src_format.bytes_per_pixel();
        if src_pixels.len() < expected_src {
            return Err(RendererError::InvalidInput(format!(
                "render_2d source buffer too small: {} < {expected_src}",
                src_pixels.len()
            )));
        }

        // Convert RGB565 -> RGBA8888 if needed.
        let src_rgba: &[u8] = match src_format {
            PixelFormat::Rgba8888 => &src_pixels[..expected_src],
            PixelFormat::Rgb565 => {
                let px_count = src_width as usize * src_height as usize;
                self.rgb565_scratch.resize(px_count * 4, 0xFF);
                for i in 0..px_count {
                    let lo = src_pixels[i * 2] as u16;
                    let hi = src_pixels[i * 2 + 1] as u16;
                    let rgb = lo | (hi << 8);
                    let r5 = ((rgb >> 11) & 0x1F) as u8;
                    let g6 = ((rgb >> 5) & 0x3F) as u8;
                    let b5 = (rgb & 0x1F) as u8;
                    let off = i * 4;
                    self.rgb565_scratch[off] = (r5 << 3) | (r5 >> 2);
                    self.rgb565_scratch[off + 1] = (g6 << 2) | (g6 >> 4);
                    self.rgb565_scratch[off + 2] = (b5 << 3) | (b5 >> 2);
                    self.rgb565_scratch[off + 3] = 0xFF;
                }
                &self.rgb565_scratch
            }
        };

        if let Some(gpu) = self.gpu.as_mut() {
            // Reallocate source texture if dimensions changed.
            let need_src = gpu
                .src_tex_2d
                .as_ref()
                .is_none_or(|(w, h, ..)| *w != src_width || *h != src_height);
            if need_src {
                let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("wmul-2d-src"),
                    size: wgpu::Extent3d {
                        width: src_width as u32,
                        height: src_height as u32,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                gpu.src_tex_2d = Some((src_width, src_height, tex, view));
            }
            let (_, _, ref src_tex, ref src_view) = *gpu.src_tex_2d.as_ref().expect("src_tex");

            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: src_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                src_rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(src_width as u32 * 4),
                    rows_per_image: Some(src_height as u32),
                },
                wgpu::Extent3d {
                    width: src_width as u32,
                    height: src_height as u32,
                    depth_or_array_layers: 1,
                },
            );

            // Reallocate destination render target if output dimensions changed.
            let need_dst = gpu
                .dst_tex_2d
                .as_ref()
                .is_none_or(|(w, h, ..)| *w != out_width || *h != out_height);
            if need_dst {
                let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("wmul-2d-dst"),
                    size: wgpu::Extent3d {
                        width: out_width as u32,
                        height: out_height as u32,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                gpu.dst_tex_2d = Some((out_width, out_height, tex, view));
            }

            let uniforms = WmulUniforms {
                u_resolution: [out_width as f32, out_height as f32],
                u_source_size: [src_width as f32, src_height as f32],
                u_params: self.active_params,
                u_uv_rect: [0.0, 0.0, 1.0, 1.0],
                u_frame: frame_index,
                u_mode: self.active_builtin as u32,
                u_lcd_gamma: u32::from(self.lcd_gamma),
                _pad: 0,
            };
            gpu.queue
                .write_buffer(&gpu.uniform_buf_2d, 0, bytemuck::bytes_of(&uniforms));

            let sampler = match self.active_builtin {
                BuiltInPostShader::NearestInteger | BuiltInPostShader::LcdDotGrid
                    if !self.using_custom_shader =>
                {
                    &gpu.sampler_nearest
                }
                _ => &gpu.sampler_linear,
            };

            let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wmul-2d-bg"),
                layout: &gpu.bgl_2d,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu.uniform_buf_2d.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                ],
            });

            let dst_view = &gpu.dst_tex_2d.as_ref().expect("dst").3;
            let pipeline = if self.using_custom_shader {
                gpu.custom_pipeline_2d
                    .as_ref()
                    .unwrap_or(&gpu.builtin_pipeline_2d)
            } else {
                &gpu.builtin_pipeline_2d
            };

            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wmul-2d-enc"),
                });
            {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("wmul-2d-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: dst_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(pipeline);
                rpass.set_bind_group(0, &bind_group, &[]);
                rpass.draw(0..3, 0..1);
            }
            gpu.queue.submit(Some(encoder.finish()));

            // Readback rendered RGBA8888 target into CPU Vec<u8> for adaptive video encoder.
            let dst_tex_clone = gpu.dst_tex_2d.as_ref().expect("dst").2.clone();
            let rgba = gpu.readback_texture(&dst_tex_clone, out_width, out_height)?;
            return Ok(Render2dResult {
                width: out_width,
                height: out_height,
                rgba,
                gpu_ms: start.elapsed().as_secs_f32() * 1000.0,
                backend: self.backend_kind,
            });
        }

        // Deterministic software fallback (nearest/scanline scaling) when no GPU adapter exists.
        let rgba = software_render_2d(
            src_width,
            src_height,
            src_rgba,
            out_width,
            out_height,
            self.active_builtin,
            self.active_params,
        );
        Ok(Render2dResult {
            width: out_width,
            height: out_height,
            rgba,
            gpu_ms: start.elapsed().as_secs_f32() * 1000.0,
            backend: GpuBackendKind::SoftwareFallback,
        })
    }

    /// Executes a binary `WGP1` 3D command stream (`ShaderPipelineId` `0..=6`, `1×–4×` scaling,
    /// texture cache, Virtual RTTs, N64 RDP HLE + `"RDP1"` Compute LLE, Dreamcast PowerVR2
    /// OIT + 2-volume modifier shadow volumes, and Sega Saturn VDP1/VDP2 Virtual RTT compositing)
    /// on the host GPU (or deterministic software fallback).
    pub fn execute_wgp1(
        &mut self,
        cmd_bytes: &[u8],
        internal_scale: u8,
    ) -> Result<Render3dResult, RendererError> {
        let start = Instant::now();
        let scale = internal_scale.clamp(1, 4);

        if cmd_bytes.len() < 12 || cmd_bytes[0..4] != GPU_COMMAND_STREAM_MAGIC {
            return Err(RendererError::CommandStream(String::from(
                "invalid WGP1 command stream magic",
            )));
        }
        let ver = u16::from_le_bytes([cmd_bytes[4], cmd_bytes[5]]);
        if ver != GPU_COMMAND_STREAM_VERSION {
            return Err(RendererError::CommandStream(format!(
                "unsupported WGP1 version {ver}"
            )));
        }

        // First scan pipeline ID to pick canonical base resolution.
        let mut detected_pipeline = ShaderPipelineId::Nds3d;
        for cmd in GpuCommandIter::new(cmd_bytes) {
            if cmd.opcode == GpuCommandOpcode::BindPipeline && cmd.payload.len() >= 2 {
                let raw = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                if let Some(id) = ShaderPipelineId::from_u16(raw) {
                    detected_pipeline = id;
                    break;
                }
            }
        }
        if self
            .last_wgp1_pipeline
            .is_some_and(|prev| prev != detected_pipeline)
        {
            for rtt in &mut self.virtual_rtt_rgba {
                rtt.clear();
            }
            self.n64_has_dispatched = false;
            self.last_saturn_dims = None;
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.clear_3d_target(wgpu::Color::BLACK, 1.0);
                gpu.rtt_textures = std::array::from_fn(|_| None);
                gpu.dc_pvr2.targets = None;
                gpu.saturn_vdp1.targets = None;
            }
        }
        self.last_wgp1_pipeline = Some(detected_pipeline);

        if detected_pipeline == ShaderPipelineId::N64Rdp {
            return self.execute_wgp1_n64_rdp(cmd_bytes, scale, start);
        }
        if detected_pipeline == ShaderPipelineId::DcPvr2 {
            return self.execute_wgp1_dc_pvr2(cmd_bytes, scale, start);
        }
        if detected_pipeline == ShaderPipelineId::SaturnVdp1 {
            return self.execute_wgp1_saturn_vdp1(cmd_bytes, scale, start);
        }

        let (base_w, base_h) = match detected_pipeline {
            ShaderPipelineId::Present2D => (256u16, 240u16),
            ShaderPipelineId::Nds3d => (256u16, 192u16),
            ShaderPipelineId::PspGu => (480u16, 272u16),
            ShaderPipelineId::Psx3d => (320u16, 240u16),
            ShaderPipelineId::N64Rdp => detect_n64_display_dimensions(cmd_bytes),
            ShaderPipelineId::DcPvr2 => detect_dc_display_dimensions(cmd_bytes),
            ShaderPipelineId::SaturnVdp1 => detect_saturn_display_dimensions(cmd_bytes),
        };
        let target_w = base_w.saturating_mul(scale as u16);
        let target_h = base_h.saturating_mul(scale as u16);

        let mut metrics = Gpu3dMetrics {
            backend: self.backend_kind,
            internal_scale: scale,
            target_width: target_w,
            target_height: target_h,
            ..Default::default()
        };

        if let Some(gpu) = self.gpu.as_mut() {
            gpu.ensure_3d_target(target_w, target_h);

            // Track state across commands.
            let mut active_pipeline = detected_pipeline;
            let mut bound_tex_hash: Option<u64> = None;
            let mut bound_rtt_slot: Option<usize> = None;
            let mut cur_vertices: Vec<u8> = Vec::new();
            let mut cur_indices: Vec<u8> = Vec::new();
            let mut cur_index_format = wgpu::IndexFormat::Uint16;
            let mut cur_viewport: Option<[f32; 6]> = None;
            let mut cur_scissor: Option<[u32; 4]> = None;
            let mut clear_color = wgpu::Color::BLACK;
            let mut clear_depth = 1.0f32;
            let mut clear_flags = 3u32;
            let mut in_pass = false;
            let mut draws_in_pass: Vec<RecordedDraw> = Vec::new();
            let mut first_pass_submitted = false;

            for cmd in GpuCommandIter::new(cmd_bytes) {
                metrics.command_count += 1;
                match cmd.opcode {
                    GpuCommandOpcode::Nop => {}
                    GpuCommandOpcode::BeginPass => {
                        if cmd.payload.len() >= 16 {
                            clear_flags = u32::from_le_bytes(
                                cmd.payload[4..8].try_into().unwrap_or([0; 4]),
                            );
                            let clear_rgba = u32::from_le_bytes(
                                cmd.payload[8..12].try_into().unwrap_or([0; 4]),
                            );
                            clear_color = unpack_rgba32_to_color(clear_rgba);
                            clear_depth = f32::from_bits(u32::from_le_bytes(
                                cmd.payload[12..16].try_into().unwrap_or([0; 4]),
                            ))
                            .clamp(0.0, 1.0);
                        }
                        in_pass = true;
                        draws_in_pass.clear();
                        metrics.pass_count += 1;
                    }
                    GpuCommandOpcode::EndPass => {
                        if in_pass {
                            submit_wgp1_pass(
                                gpu,
                                target_w,
                                target_h,
                                !first_pass_submitted || (clear_flags & 1) != 0,
                                clear_color,
                                !first_pass_submitted || (clear_flags & 2) != 0,
                                clear_depth,
                                &draws_in_pass,
                            );
                            first_pass_submitted = true;
                            draws_in_pass.clear();
                            in_pass = false;
                        }
                    }
                    GpuCommandOpcode::BindPipeline => {
                        if cmd.payload.len() >= 2 {
                            let raw = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                            if let Some(id) = ShaderPipelineId::from_u16(raw) {
                                active_pipeline = id;
                            }
                        }
                    }
                    GpuCommandOpcode::SetViewport => {
                        if cmd.payload.len() >= 24 {
                            let read_f32 = |off: usize| {
                                f32::from_bits(u32::from_le_bytes([
                                    cmd.payload[off],
                                    cmd.payload[off + 1],
                                    cmd.payload[off + 2],
                                    cmd.payload[off + 3],
                                ]))
                            };
                            let sx = scale as f32;
                            cur_viewport = Some([
                                read_f32(0) * sx,
                                read_f32(4) * sx,
                                (read_f32(8) * sx).max(1.0),
                                (read_f32(12) * sx).max(1.0),
                                read_f32(16).clamp(0.0, 1.0),
                                read_f32(20).clamp(0.0, 1.0),
                            ]);
                        }
                    }
                    GpuCommandOpcode::SetScissor => {
                        if cmd.payload.len() >= 8 {
                            let sx = scale as u32;
                            let x = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]) as u32 * sx;
                            let y = u16::from_le_bytes([cmd.payload[2], cmd.payload[3]]) as u32 * sx;
                            let w = u16::from_le_bytes([cmd.payload[4], cmd.payload[5]]) as u32 * sx;
                            let h = u16::from_le_bytes([cmd.payload[6], cmd.payload[7]]) as u32 * sx;
                            cur_scissor = Some([x, y, w, h]);
                        }
                    }
                    GpuCommandOpcode::UploadTexture => {
                        if cmd.payload.len() >= 20 {
                            let hash = u64::from_le_bytes(
                                cmd.payload[0..8].try_into().unwrap_or([0; 8]),
                            );
                            let tw = u16::from_le_bytes([cmd.payload[8], cmd.payload[9]]);
                            let th = u16::from_le_bytes([cmd.payload[10], cmd.payload[11]]);
                            let flags = u16::from_le_bytes([cmd.payload[14], cmd.payload[15]]);
                            let data_len = u32::from_le_bytes(
                                cmd.payload[16..20].try_into().unwrap_or([0; 4]),
                            ) as usize;
                            let texels = &cmd.payload[20..cmd.payload.len().min(20 + data_len)];
                            if gpu.tex_cache_3d.contains_key(&hash) {
                                metrics.texture_cache_hits += 1;
                            } else {
                                gpu.upload_3d_texture(hash, tw, th, flags, texels);
                                metrics.textures_uploaded += 1;
                            }
                        }
                    }
                    GpuCommandOpcode::BindTexture => {
                        if cmd.payload.len() >= 12 {
                            let hash = u64::from_le_bytes(
                                cmd.payload[4..12].try_into().unwrap_or([0; 8]),
                            );
                            bound_tex_hash = Some(hash);
                            bound_rtt_slot = None;
                            if gpu.tex_cache_3d.contains_key(&hash) {
                                metrics.texture_cache_hits += 1;
                            }
                        }
                    }
                    GpuCommandOpcode::SetUniforms => {
                        if cmd.payload.len() >= 8 {
                            let slot = u32::from_le_bytes(
                                cmd.payload[0..4].try_into().unwrap_or([0; 4]),
                            );
                            let data_len = u32::from_le_bytes(
                                cmd.payload[4..8].try_into().unwrap_or([0; 4]),
                            ) as usize;
                            let data = &cmd.payload[8..cmd.payload.len().min(8 + data_len)];
                            match (active_pipeline, slot) {
                                (ShaderPipelineId::Nds3d, 0) if data.len() >= 64 => {
                                    gpu.queue.write_buffer(&gpu.nds_u0, 0, &data[..64]);
                                }
                                (ShaderPipelineId::Nds3d, 1) if data.len() >= 640 => {
                                    gpu.queue.write_buffer(&gpu.nds_u1, 0, &data[..640]);
                                }
                                (ShaderPipelineId::PspGu, 0) if data.len() >= 128 => {
                                    gpu.queue.write_buffer(&gpu.psp_u0, 0, &data[..128]);
                                }
                                (ShaderPipelineId::Psx3d, 0) if data.len() >= 64 => {
                                    gpu.queue.write_buffer(&gpu.psx_u0, 0, &data[..64]);
                                }
                                (ShaderPipelineId::N64Rdp, 0)
                                    if data.len() >= N64_RDP_UNIFORM_SLOT0_BYTES =>
                                {
                                    gpu.queue.write_buffer(
                                        &gpu.n64_u0,
                                        0,
                                        &data[..N64_RDP_UNIFORM_SLOT0_BYTES],
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    GpuCommandOpcode::UploadVertices => {
                        if cmd.payload.len() >= 8 {
                            cur_vertices.clear();
                            cur_vertices.extend_from_slice(&cmd.payload[8..]);
                        }
                    }
                    GpuCommandOpcode::UploadIndices => {
                        if cmd.payload.len() >= 8 {
                            let fmt = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                            cur_index_format = if fmt == 1 {
                                wgpu::IndexFormat::Uint32
                            } else {
                                wgpu::IndexFormat::Uint16
                            };
                            cur_indices.clear();
                            cur_indices.extend_from_slice(&cmd.payload[8..]);
                        }
                    }
                    GpuCommandOpcode::DrawArrays => {
                        if cmd.payload.len() >= 12 && !cur_vertices.is_empty() {
                            let topology = u32::from_le_bytes(
                                cmd.payload[0..4].try_into().unwrap_or([0; 4]),
                            );
                            let first_vertex = u32::from_le_bytes(
                                cmd.payload[4..8].try_into().unwrap_or([0; 4]),
                            );
                            let vertex_count = u32::from_le_bytes(
                                cmd.payload[8..12].try_into().unwrap_or([0; 4]),
                            );
                            if vertex_count > 0 {
                                draws_in_pass.push(RecordedDraw {
                                    pipeline: active_pipeline,
                                    is_strip: topology == 4,
                                    tex_hash: bound_tex_hash,
                                    rtt_slot: bound_rtt_slot,
                                    vertices: cur_vertices.clone(),
                                    indices: None,
                                    index_format: cur_index_format,
                                    first: first_vertex,
                                    count: vertex_count,
                                    base_vertex: 0,
                                    viewport: cur_viewport,
                                    scissor: cur_scissor,
                                });
                                metrics.draw_calls += 1;
                            }
                        }
                    }
                    GpuCommandOpcode::DrawIndexed => {
                        if cmd.payload.len() >= 16
                            && !cur_vertices.is_empty()
                            && !cur_indices.is_empty()
                        {
                            let topology = u32::from_le_bytes(
                                cmd.payload[0..4].try_into().unwrap_or([0; 4]),
                            );
                            let index_count = u32::from_le_bytes(
                                cmd.payload[4..8].try_into().unwrap_or([0; 4]),
                            );
                            let first_index = u32::from_le_bytes(
                                cmd.payload[8..12].try_into().unwrap_or([0; 4]),
                            );
                            let base_vertex = i32::from_le_bytes(
                                cmd.payload[12..16].try_into().unwrap_or([0; 4]),
                            );
                            if index_count > 0 {
                                draws_in_pass.push(RecordedDraw {
                                    pipeline: active_pipeline,
                                    is_strip: topology == 4,
                                    tex_hash: bound_tex_hash,
                                    rtt_slot: bound_rtt_slot,
                                    vertices: cur_vertices.clone(),
                                    indices: Some(cur_indices.clone()),
                                    index_format: cur_index_format,
                                    first: first_index,
                                    count: index_count,
                                    base_vertex,
                                    viewport: cur_viewport,
                                    scissor: cur_scissor,
                                });
                                metrics.draw_calls += 1;
                            }
                        }
                    }
                    GpuCommandOpcode::BindVirtualRtt => {
                        if cmd.payload.len() >= 8 {
                            let rtt_id = u32::from_le_bytes(
                                cmd.payload[4..8].try_into().unwrap_or([0; 4]),
                            );
                            bound_rtt_slot = Some(resolve_virtual_rtt_slot(rtt_id));
                            bound_tex_hash = None;
                            metrics.rtt_binds += 1;
                        }
                    }
                    GpuCommandOpcode::CaptureVirtualRtt => {
                        if cmd.payload.len() >= 4 {
                            let rtt_id = resolve_virtual_rtt_slot(u32::from_le_bytes(
                                cmd.payload[0..4].try_into().unwrap_or([0; 4]),
                            ));
                            gpu.ensure_rtt_texture(rtt_id, target_w, target_h);
                            if let (Some((_, _, src, ..)), Some((_, _, dst, _))) =
                                (&gpu.target_3d, &gpu.rtt_textures[rtt_id])
                            {
                                let mut enc = gpu.device.create_command_encoder(
                                    &wgpu::CommandEncoderDescriptor {
                                        label: Some("wmul-rtt-copy"),
                                    },
                                );
                                enc.copy_texture_to_texture(
                                    wgpu::TexelCopyTextureInfo {
                                        texture: src,
                                        mip_level: 0,
                                        origin: wgpu::Origin3d::ZERO,
                                        aspect: wgpu::TextureAspect::All,
                                    },
                                    wgpu::TexelCopyTextureInfo {
                                        texture: dst,
                                        mip_level: 0,
                                        origin: wgpu::Origin3d::ZERO,
                                        aspect: wgpu::TextureAspect::All,
                                    },
                                    wgpu::Extent3d {
                                        width: target_w as u32,
                                        height: target_h as u32,
                                        depth_or_array_layers: 1,
                                    },
                                );
                                gpu.queue.submit(Some(enc.finish()));
                                metrics.rtt_captures += 1;
                            }
                        }
                    }
                }
            }

            if in_pass {
                submit_wgp1_pass(
                    gpu,
                    target_w,
                    target_h,
                    !first_pass_submitted || (clear_flags & 1) != 0,
                    clear_color,
                    !first_pass_submitted || (clear_flags & 2) != 0,
                    clear_depth,
                    &draws_in_pass,
                );
                first_pass_submitted = true;
            }
            if !first_pass_submitted {
                gpu.clear_3d_target(wgpu::Color::BLACK, 1.0);
            }

            let target_tex = gpu.target_3d.as_ref().expect("3d target").2.clone();
            let rgba = gpu.readback_texture(&target_tex, target_w, target_h)?;
            if metrics.rtt_captures > 0 {
                self.virtual_rtt_rgba[0] = rgba.clone();
            }
            metrics.gpu_ms = start.elapsed().as_secs_f32() * 1000.0;
            return Ok(Render3dResult {
                width: target_w,
                height: target_h,
                rgba,
                metrics,
            });
        }

        // Software fallback WGP1 execution (clears target + rasterizes flat/vertex colors).
        let mut rgba = vec![0u8; target_w as usize * target_h as usize * 4];
        for chunk in rgba.chunks_exact_mut(4) {
            chunk[3] = 0xFF;
        }
        let mut cur_vertices: Vec<u8> = Vec::new();
        let mut cur_stride = 48usize;
        for cmd in GpuCommandIter::new(cmd_bytes) {
            metrics.command_count += 1;
            match cmd.opcode {
                GpuCommandOpcode::BeginPass => {
                    metrics.pass_count += 1;
                    if cmd.payload.len() >= 12 {
                        let clear_rgba =
                            u32::from_le_bytes(cmd.payload[8..12].try_into().unwrap_or([0; 4]));
                        let px = [
                            (clear_rgba & 0xFF) as u8,
                            ((clear_rgba >> 8) & 0xFF) as u8,
                            ((clear_rgba >> 16) & 0xFF) as u8,
                            ((clear_rgba >> 24) & 0xFF) as u8,
                        ];
                        for chunk in rgba.chunks_exact_mut(4) {
                            chunk.copy_from_slice(&px);
                        }
                    }
                }
                GpuCommandOpcode::UploadVertices if cmd.payload.len() >= 8 => {
                    cur_stride = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]).max(32) as usize;
                    cur_vertices.clear();
                    cur_vertices.extend_from_slice(&cmd.payload[8..]);
                }
                GpuCommandOpcode::DrawArrays if cmd.payload.len() >= 12 => {
                    let first = u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]))
                        as usize;
                    let count = u32::from_le_bytes(cmd.payload[8..12].try_into().unwrap_or([0; 4]))
                        as usize;
                    metrics.draw_calls += 1;
                    software_rasterize_triangles(
                        &mut rgba,
                        target_w,
                        target_h,
                        &cur_vertices,
                        cur_stride,
                        first,
                        count,
                    );
                }
                GpuCommandOpcode::DrawIndexed => {
                    metrics.draw_calls += 1;
                }
                GpuCommandOpcode::UploadTexture => {
                    metrics.textures_uploaded += 1;
                }
                GpuCommandOpcode::BindVirtualRtt => {
                    metrics.rtt_binds += 1;
                }
                GpuCommandOpcode::CaptureVirtualRtt => {
                    metrics.rtt_captures += 1;
                    if cmd.payload.len() >= 4 {
                        let slot = resolve_virtual_rtt_slot(u32::from_le_bytes(
                            cmd.payload[0..4].try_into().unwrap_or([0; 4]),
                        ));
                        self.virtual_rtt_rgba[slot] = rgba.clone();
                    }
                }
                _ => {}
            }
        }
        metrics.gpu_ms = start.elapsed().as_secs_f32() * 1000.0;
        Ok(Render3dResult {
            width: target_w,
            height: target_h,
            rgba,
            metrics,
        })
    }

    /// Executes a locked Phase 14 `WGP1` `SHADER_N64_RDP` (`ShaderPipelineId::N64Rdp = 4`)
    /// command stream using either:
    /// 1. Native `wgpu` Compute LLE (`"RDP1"` Slot 4 + 4 KiB TMEM Slot 5) / deterministic CPU LLE
    ///    when `BindPipeline(N64Rdp, flags)` bit 0 is set and Slot 4 carries a valid `"RDP1"` packet.
    /// 2. Native `wgpu` HLE (`48` B vertices, `96` B Slot 0, `UploadTexture.flags`, Virtual RTTs) /
    ///    deterministic CPU HLE otherwise.
    ///
    /// Both paths apply optional VI AA/divot (`bit 1`) and VI gamma (`bit 2`) filtering.
    fn execute_wgp1_n64_rdp(
        &mut self,
        cmd_bytes: &[u8],
        scale: u8,
        start: Instant,
    ) -> Result<Render3dResult, RendererError> {
        let (base_w, base_h) = detect_n64_display_dimensions(cmd_bytes);
        let target_w = base_w.saturating_mul(scale as u16);
        let target_h = base_h.saturating_mul(scale as u16);

        let probe = probe_n64_stream(cmd_bytes);
        self.last_n64_pipeline_flags = probe.bind_flags;

        if let Some(tmem) = probe.tmem_bytes {
            self.n64_tmem.clear();
            self.n64_tmem.extend_from_slice(tmem);
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.ensure_n64_tmem_buffer(tmem.len() as u64);
                gpu.queue.write_buffer(&gpu.n64_tmem_buf.1, 0, tmem);
            }
        }

        let vi_mode = n64_vi_mode_from_flags(probe.bind_flags);
        let prefer_compute_lle = (probe.bind_flags & N64_PIPELINE_FLAG_COMPUTE_LLE) != 0;
        let use_compute_lle = prefer_compute_lle && probe.rdp1_bytes.is_some();
        let mode_switched =
            self.n64_has_dispatched && use_compute_lle != self.last_n64_compute_lle_dispatched;
        self.n64_has_dispatched = true;
        self.last_n64_compute_lle_dispatched = use_compute_lle;
        if mode_switched {
            for rtt in &mut self.virtual_rtt_rgba {
                rtt.clear();
            }
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.clear_3d_target(wgpu::Color::BLACK, 1.0);
                gpu.rtt_textures = std::array::from_fn(|_| None);
            }
        }

        let mut metrics = Gpu3dMetrics {
            backend: self.backend_kind,
            internal_scale: scale,
            target_width: target_w,
            target_height: target_h,
            ..Default::default()
        };

        // 1. Compute Parallel LLE ("RDP1" Slot 4 + 4 KiB TMEM Slot 5) Path
        if let (true, Some(rdp1_bytes)) = (use_compute_lle, probe.rdp1_bytes) {
            metrics.command_count = probe.total_commands;
            metrics.pass_count = probe.total_passes.max(1);

            if let Some(gpu) = self.gpu.as_mut() {
                gpu.ensure_3d_target(target_w, target_h);
                gpu.ensure_n64_lle_buffers(target_w, target_h);

                // Patch header flags bits 0..3 with active supersampling scale.
                let aligned_len = ((rdp1_bytes.len() + 3) & !3).max(N64_RDP1_HEADER_BYTES);
                let mut patched = vec![0u8; aligned_len];
                patched[..rdp1_bytes.len()].copy_from_slice(rdp1_bytes);
                let cur_flags = u32::from_le_bytes([
                    patched[28],
                    patched[29],
                    patched[30],
                    patched[31],
                ]);
                let new_flags = (cur_flags & !0x0F) | ((scale as u32) & 0x0F);
                patched[28..32].copy_from_slice(&new_flags.to_le_bytes());
                gpu.ensure_n64_rdp_stream_buffer(aligned_len as u64);
                gpu.queue
                    .write_buffer(&gpu.n64_rdp_stream_buf.1, 0, &patched);

                let tmem_active_bytes =
                    (self.n64_tmem.len() as u64).max(N64_RDP_TMEM_BYTES as u64);
                gpu.ensure_n64_tmem_buffer(tmem_active_bytes);

                let (_, _, row_stride_px, ref color_buf, ref z_buf) =
                    *gpu.n64_lle_rdram.as_ref().expect("n64 lle rdram");
                let total_u32 = (row_stride_px as usize) * (target_h as usize);
                let clear_color_words = vec![probe.clear_rgba; total_u32];
                let z_clear =
                    ((probe.clear_depth.clamp(0.0, 1.0) * 262_143.0).round() as u32) & 0x3_FFFF;
                let clear_z_words = vec![z_clear; total_u32];
                gpu.queue
                    .write_buffer(color_buf, 0, bytemuck::cast_slice(&clear_color_words));
                gpu.queue
                    .write_buffer(z_buf, 0, bytemuck::cast_slice(&clear_z_words));

                let dispatch_cfg = N64LleDispatchUniforms {
                    target_w: target_w as u32,
                    target_h: target_h as u32,
                    row_stride_px,
                    scale: scale as u32,
                };
                gpu.queue
                    .write_buffer(&gpu.n64_lle_cfg_buf, 0, bytemuck::bytes_of(&dispatch_cfg));

                let compute_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wmul-n64-lle-bg"),
                    layout: &gpu.bgl_n64_lle,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gpu.n64_rdp_stream_buf.1.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &gpu.n64_tmem_buf.1,
                                offset: 0,
                                size: std::num::NonZeroU64::new(tmem_active_bytes),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: color_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: z_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu.n64_lle_cfg_buf.as_entire_binding(),
                        },
                    ],
                });

                let target_tex = gpu.target_3d.as_ref().expect("3d target").2.clone();
                let mut encoder =
                    gpu.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("wmul-n64-lle-enc"),
                        });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("wmul-n64-lle-pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&gpu.pipeline_n64_lle);
                    cpass.set_bind_group(0, &compute_bg, &[]);
                    cpass.dispatch_workgroups(
                        (target_w as u32).div_ceil(8),
                        (target_h as u32).div_ceil(8),
                        1,
                    );
                }
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: color_buf,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(row_stride_px * 4),
                            rows_per_image: Some(target_h as u32),
                        },
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &target_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: target_w as u32,
                        height: target_h as u32,
                        depth_or_array_layers: 1,
                    },
                );
                gpu.queue.submit(Some(encoder.finish()));
                metrics.draw_calls = count_rdp1_draw_calls(rdp1_bytes);

                // Honor any Virtual RTT capture commands present in the stream.
                let mut captured_slots: Vec<usize> = Vec::new();
                for cmd in GpuCommandIter::new(cmd_bytes) {
                    if cmd.opcode == GpuCommandOpcode::CaptureVirtualRtt && cmd.payload.len() >= 4 {
                        let slot = resolve_virtual_rtt_slot(u32::from_le_bytes(
                            cmd.payload[0..4].try_into().unwrap_or([0; 4]),
                        ));
                        gpu.ensure_rtt_texture(slot, target_w, target_h);
                        if let Some((_, _, ref dst, _)) = gpu.rtt_textures[slot] {
                            let mut enc = gpu.device.create_command_encoder(
                                &wgpu::CommandEncoderDescriptor {
                                    label: Some("wmul-n64-lle-rtt-copy"),
                                },
                            );
                            enc.copy_texture_to_texture(
                                wgpu::TexelCopyTextureInfo {
                                    texture: &target_tex,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                wgpu::TexelCopyTextureInfo {
                                    texture: dst,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                wgpu::Extent3d {
                                    width: target_w as u32,
                                    height: target_h as u32,
                                    depth_or_array_layers: 1,
                                },
                            );
                            gpu.queue.submit(Some(enc.finish()));
                            metrics.rtt_captures += 1;
                            captured_slots.push(slot);
                        }
                    }
                }

                let raw_rgba = if !captured_slots.is_empty() || vi_mode == 0 {
                    Some(gpu.readback_texture(&target_tex, target_w, target_h)?)
                } else {
                    None
                };
                if let Some(ref raw) = raw_rgba {
                    for slot in captured_slots {
                        self.virtual_rtt_rgba[slot] = raw.clone();
                    }
                }
                let rgba = if vi_mode != 0 {
                    gpu.apply_n64_vi_composite_wgpu(target_w, target_h, vi_mode)?
                } else {
                    raw_rgba.expect("raw readback")
                };
                metrics.gpu_ms = start.elapsed().as_secs_f32() * 1000.0;
                return Ok(Render3dResult {
                    width: target_w,
                    height: target_h,
                    rgba,
                    metrics,
                });
            }

            // Deterministic SoftwareFallback Compute LLE ("RDP1") execution
            let (mut rgba, lle_draws) = execute_n64_rdp1_software(
                rdp1_bytes,
                &self.n64_tmem,
                target_w,
                target_h,
                scale,
                probe.clear_rgba,
                probe.clear_depth,
            );
            metrics.draw_calls = lle_draws;
            for cmd in GpuCommandIter::new(cmd_bytes) {
                if cmd.opcode == GpuCommandOpcode::CaptureVirtualRtt && cmd.payload.len() >= 4 {
                    let slot = resolve_virtual_rtt_slot(u32::from_le_bytes(
                        cmd.payload[0..4].try_into().unwrap_or([0; 4]),
                    ));
                    self.virtual_rtt_rgba[slot] = rgba.clone();
                    metrics.rtt_captures += 1;
                }
            }
            if vi_mode != 0 {
                apply_n64_vi_post(&mut rgba, target_w, target_h, vi_mode);
            }
            metrics.gpu_ms = start.elapsed().as_secs_f32() * 1000.0;
            return Ok(Render3dResult {
                width: target_w,
                height: target_h,
                rgba,
                metrics,
            });
        }

        // 2. HLE SHADER_N64_RDP Vertex/Fragment Path (48 B vertices, 96 B Slot 0, Virtual RTT)
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.ensure_3d_target(target_w, target_h);

            let mut cur_slot0 = default_n64_slot0_bytes(scale, base_w, base_h);
            let mut bound_tex_hash: Option<u64> = None;
            let mut bound_rtt_slot: Option<usize> = None;
            let mut cur_vertices: Vec<u8> = Vec::new();
            let mut cur_indices: Vec<u8> = Vec::new();
            let mut cur_index_format = wgpu::IndexFormat::Uint16;
            let mut cur_viewport: Option<[f32; 6]> = None;
            let mut cur_scissor: Option<[u32; 4]> = None;
            let mut active_rt_id: u32 = 0;
            let mut clear_color = wgpu::Color::BLACK;
            let mut clear_depth = 1.0f32;
            let mut clear_flags = 3u32;
            let mut in_pass = false;
            let mut draws_in_pass: Vec<N64RecordedHleDraw> = Vec::new();
            let mut cleared_primary = false;
            let mut cleared_rtt = [false; VIRTUAL_RTT_SLOTS];

            let flush_pass = |gpu: &mut WgpuGpuState,
                              in_pass: &mut bool,
                              active_rt_id: u32,
                              clear_flags: u32,
                              clear_color: wgpu::Color,
                              clear_depth: f32,
                              cleared_primary: &mut bool,
                              cleared_rtt: &mut [bool; VIRTUAL_RTT_SLOTS],
                              draws: &mut Vec<N64RecordedHleDraw>| {
                if !*in_pass {
                    return;
                }
                let first_touch = if active_rt_id >= 1 {
                    let slot = resolve_virtual_rtt_slot(active_rt_id);
                    let f = !cleared_rtt[slot];
                    cleared_rtt[slot] = true;
                    f
                } else {
                    let f = !*cleared_primary;
                    *cleared_primary = true;
                    f
                };
                submit_n64_hle_pass(
                    gpu,
                    active_rt_id,
                    target_w,
                    target_h,
                    first_touch || (clear_flags & 1) != 0,
                    clear_color,
                    first_touch || (clear_flags & 2) != 0,
                    clear_depth,
                    draws,
                );
                draws.clear();
                *in_pass = false;
            };

            for cmd in GpuCommandIter::new(cmd_bytes) {
                metrics.command_count += 1;
                match cmd.opcode {
                    GpuCommandOpcode::Nop | GpuCommandOpcode::BindPipeline => {}
                    GpuCommandOpcode::BeginPass => {
                        flush_pass(
                            gpu,
                            &mut in_pass,
                            active_rt_id,
                            clear_flags,
                            clear_color,
                            clear_depth,
                            &mut cleared_primary,
                            &mut cleared_rtt,
                            &mut draws_in_pass,
                        );
                        if cmd.payload.len() >= 16 {
                            active_rt_id = u32::from_le_bytes(
                                cmd.payload[0..4].try_into().unwrap_or([0; 4]),
                            );
                            clear_flags = u32::from_le_bytes(
                                cmd.payload[4..8].try_into().unwrap_or([0; 4]),
                            );
                            let clear_rgba = u32::from_le_bytes(
                                cmd.payload[8..12].try_into().unwrap_or([0; 4]),
                            );
                            clear_color = unpack_rgba32_to_color(clear_rgba);
                            clear_depth = f32::from_bits(u32::from_le_bytes(
                                cmd.payload[12..16].try_into().unwrap_or([0; 4]),
                            ))
                            .clamp(0.0, 1.0);
                        } else {
                            active_rt_id = 0;
                        }
                        if active_rt_id >= 1 {
                            let slot = resolve_virtual_rtt_slot(active_rt_id);
                            gpu.ensure_rtt_texture(slot, target_w, target_h);
                        }
                        cur_viewport = None;
                        cur_scissor = None;
                        in_pass = true;
                        draws_in_pass.clear();
                        metrics.pass_count += 1;
                    }
                    GpuCommandOpcode::EndPass => {
                        flush_pass(
                            gpu,
                            &mut in_pass,
                            active_rt_id,
                            clear_flags,
                            clear_color,
                            clear_depth,
                            &mut cleared_primary,
                            &mut cleared_rtt,
                            &mut draws_in_pass,
                        );
                    }
                    GpuCommandOpcode::SetViewport if cmd.payload.len() >= 24 => {
                        let read_f32 = |off: usize| {
                            f32::from_bits(u32::from_le_bytes([
                                cmd.payload[off],
                                cmd.payload[off + 1],
                                cmd.payload[off + 2],
                                cmd.payload[off + 3],
                            ]))
                        };
                        let sx = scale as f32;
                        cur_viewport = Some([
                            read_f32(0) * sx,
                            read_f32(4) * sx,
                            (read_f32(8) * sx).max(1.0),
                            (read_f32(12) * sx).max(1.0),
                            read_f32(16).clamp(0.0, 1.0),
                            read_f32(20).clamp(0.0, 1.0),
                        ]);
                    }
                    GpuCommandOpcode::SetScissor if cmd.payload.len() >= 8 => {
                        let sx = scale as u32;
                        let x = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]) as u32 * sx;
                        let y = u16::from_le_bytes([cmd.payload[2], cmd.payload[3]]) as u32 * sx;
                        let w = u16::from_le_bytes([cmd.payload[4], cmd.payload[5]]) as u32 * sx;
                        let h = u16::from_le_bytes([cmd.payload[6], cmd.payload[7]]) as u32 * sx;
                        cur_scissor = Some([x, y, w, h]);
                    }
                    GpuCommandOpcode::UploadTexture if cmd.payload.len() >= 20 => {
                        let hash =
                            u64::from_le_bytes(cmd.payload[0..8].try_into().unwrap_or([0; 8]));
                        let tw = u16::from_le_bytes([cmd.payload[8], cmd.payload[9]]);
                        let th = u16::from_le_bytes([cmd.payload[10], cmd.payload[11]]);
                        let flags = u16::from_le_bytes([cmd.payload[14], cmd.payload[15]]);
                        let data_len = u32::from_le_bytes(
                            cmd.payload[16..20].try_into().unwrap_or([0; 4]),
                        ) as usize;
                        let texels = &cmd.payload[20..cmd.payload.len().min(20 + data_len)];
                        if gpu.tex_cache_3d.contains_key(&hash) {
                            metrics.texture_cache_hits += 1;
                        } else {
                            gpu.upload_3d_texture(hash, tw, th, flags, texels);
                            metrics.textures_uploaded += 1;
                        }
                    }
                    GpuCommandOpcode::BindTexture if cmd.payload.len() >= 12 => {
                        let hash =
                            u64::from_le_bytes(cmd.payload[4..12].try_into().unwrap_or([0; 8]));
                        bound_tex_hash = Some(hash);
                        bound_rtt_slot = None;
                        if gpu.tex_cache_3d.contains_key(&hash) {
                            metrics.texture_cache_hits += 1;
                        }
                    }
                    GpuCommandOpcode::SetUniforms if cmd.payload.len() >= 8 => {
                        let slot =
                            u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap_or([0; 4]));
                        let data_len =
                            u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]))
                                as usize;
                        let data = &cmd.payload[8..cmd.payload.len().min(8 + data_len)];
                        if slot == 0 && data.len() >= N64_RDP_UNIFORM_SLOT0_BYTES {
                            cur_slot0.copy_from_slice(&data[..N64_RDP_UNIFORM_SLOT0_BYTES]);
                        }
                    }
                    GpuCommandOpcode::UploadVertices if cmd.payload.len() >= 8 => {
                        cur_vertices.clear();
                        cur_vertices.extend_from_slice(&cmd.payload[8..]);
                    }
                    GpuCommandOpcode::UploadIndices if cmd.payload.len() >= 8 => {
                        let fmt = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                        cur_index_format = if fmt == 1 {
                            wgpu::IndexFormat::Uint32
                        } else {
                            wgpu::IndexFormat::Uint16
                        };
                        cur_indices.clear();
                        cur_indices.extend_from_slice(&cmd.payload[8..]);
                    }
                    GpuCommandOpcode::DrawArrays
                        if cmd.payload.len() >= 12 && !cur_vertices.is_empty() =>
                    {
                        let topology =
                            u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap_or([0; 4]));
                        let first_vertex =
                            u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]));
                        let vertex_count =
                            u32::from_le_bytes(cmd.payload[8..12].try_into().unwrap_or([0; 4]));
                        if vertex_count > 0 {
                            draws_in_pass.push(N64RecordedHleDraw {
                                is_strip: topology == 4,
                                tex_hash: bound_tex_hash,
                                rtt_slot: bound_rtt_slot,
                                slot0: cur_slot0,
                                vertices: cur_vertices.clone(),
                                indices: None,
                                index_format: cur_index_format,
                                first: first_vertex,
                                count: vertex_count,
                                base_vertex: 0,
                                viewport: cur_viewport,
                                scissor: cur_scissor,
                            });
                            metrics.draw_calls += 1;
                        }
                    }
                    GpuCommandOpcode::DrawIndexed
                        if cmd.payload.len() >= 16
                            && !cur_vertices.is_empty()
                            && !cur_indices.is_empty() =>
                    {
                        let topology =
                            u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap_or([0; 4]));
                        let index_count =
                            u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]));
                        let first_index =
                            u32::from_le_bytes(cmd.payload[8..12].try_into().unwrap_or([0; 4]));
                        let base_vertex =
                            i32::from_le_bytes(cmd.payload[12..16].try_into().unwrap_or([0; 4]));
                        if index_count > 0 {
                            draws_in_pass.push(N64RecordedHleDraw {
                                is_strip: topology == 4,
                                tex_hash: bound_tex_hash,
                                rtt_slot: bound_rtt_slot,
                                slot0: cur_slot0,
                                vertices: cur_vertices.clone(),
                                indices: Some(cur_indices.clone()),
                                index_format: cur_index_format,
                                first: first_index,
                                count: index_count,
                                base_vertex,
                                viewport: cur_viewport,
                                scissor: cur_scissor,
                            });
                            metrics.draw_calls += 1;
                        }
                    }
                    GpuCommandOpcode::BindVirtualRtt if cmd.payload.len() >= 8 => {
                        let rtt_id =
                            u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]));
                        bound_rtt_slot = Some(resolve_virtual_rtt_slot(rtt_id));
                        bound_tex_hash = None;
                        metrics.rtt_binds += 1;
                    }
                    GpuCommandOpcode::CaptureVirtualRtt if cmd.payload.len() >= 4 => {
                        flush_pass(
                            gpu,
                            &mut in_pass,
                            active_rt_id,
                            clear_flags,
                            clear_color,
                            clear_depth,
                            &mut cleared_primary,
                            &mut cleared_rtt,
                            &mut draws_in_pass,
                        );
                        let dst_slot = resolve_virtual_rtt_slot(u32::from_le_bytes(
                            cmd.payload[0..4].try_into().unwrap_or([0; 4]),
                        ));
                        gpu.ensure_rtt_texture(dst_slot, target_w, target_h);

                        let src_tex_opt = if active_rt_id == 0 {
                            if !cleared_primary {
                                gpu.clear_3d_target(wgpu::Color::BLACK, 1.0);
                                cleared_primary = true;
                            }
                            gpu.target_3d.as_ref().map(|(_, _, t, ..)| t.clone())
                        } else {
                            let src_slot = resolve_virtual_rtt_slot(active_rt_id);
                            if src_slot == dst_slot {
                                None
                            } else {
                                gpu.rtt_textures[src_slot]
                                    .as_ref()
                                    .map(|(_, _, t, _)| t.clone())
                            }
                        };
                        if let (Some(src_tex), Some((_, _, ref dst_tex, _))) =
                            (src_tex_opt, &gpu.rtt_textures[dst_slot])
                        {
                            let mut enc = gpu.device.create_command_encoder(
                                &wgpu::CommandEncoderDescriptor {
                                    label: Some("wmul-n64-rtt-copy"),
                                },
                            );
                            enc.copy_texture_to_texture(
                                wgpu::TexelCopyTextureInfo {
                                    texture: &src_tex,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                wgpu::TexelCopyTextureInfo {
                                    texture: dst_tex,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                wgpu::Extent3d {
                                    width: target_w as u32,
                                    height: target_h as u32,
                                    depth_or_array_layers: 1,
                                },
                            );
                            gpu.queue.submit(Some(enc.finish()));
                        }
                        if let Some(dst_tex) =
                            gpu.rtt_textures[dst_slot].as_ref().map(|(_, _, t, _)| t.clone())
                        {
                            self.virtual_rtt_rgba[dst_slot] =
                                gpu.readback_texture(&dst_tex, target_w, target_h)?;
                        }
                        metrics.rtt_captures += 1;
                    }
                    _ => {}
                }
            }

            flush_pass(
                gpu,
                &mut in_pass,
                active_rt_id,
                clear_flags,
                clear_color,
                clear_depth,
                &mut cleared_primary,
                &mut cleared_rtt,
                &mut draws_in_pass,
            );

            if !cleared_primary {
                gpu.clear_3d_target(wgpu::Color::BLACK, 1.0);
            }

            let rgba = if vi_mode != 0 {
                gpu.apply_n64_vi_composite_wgpu(target_w, target_h, vi_mode)?
            } else {
                let target_tex = gpu.target_3d.as_ref().expect("3d target").2.clone();
                gpu.readback_texture(&target_tex, target_w, target_h)?
            };
            metrics.gpu_ms = start.elapsed().as_secs_f32() * 1000.0;
            return Ok(Render3dResult {
                width: target_w,
                height: target_h,
                rgba,
                metrics,
            });
        }

        // Deterministic SoftwareFallback HLE SHADER_N64_RDP execution
        let (mut rgba, counters) = execute_n64_hle_software(
            cmd_bytes,
            base_w,
            base_h,
            target_w,
            target_h,
            scale,
            &mut self.sw_tex_cache,
            &mut self.virtual_rtt_rgba,
        );
        if vi_mode != 0 {
            apply_n64_vi_post(&mut rgba, target_w, target_h, vi_mode);
        }
        metrics.command_count = counters.command_count;
        metrics.pass_count = counters.pass_count;
        metrics.draw_calls = counters.draw_calls;
        metrics.textures_uploaded = counters.textures_uploaded;
        metrics.texture_cache_hits = counters.texture_cache_hits;
        metrics.rtt_captures = counters.rtt_captures;
        metrics.rtt_binds = counters.rtt_binds;
        metrics.gpu_ms = start.elapsed().as_secs_f32() * 1000.0;
        Ok(Render3dResult {
            width: target_w,
            height: target_h,
            rgba,
            metrics,
        })
    }

    /// Executes a locked Phase 15 `WGP1` `SHADER_DC_PVR2` (`ShaderPipelineId::DcPvr2 = 5`)
    /// command stream using either:
    /// 1. Native `wgpu` per-pixel OIT fragment linked list + 2-volume modifier shadow mask +
    ///    back-to-front `1/w` resolve pass + 128-entry logarithmic fog table + 8 Virtual RTTs.
    /// 2. Deterministic CPU `SoftwareFallback` with matching OIT, modifier shadows, fog, culling,
    ///    punch-through, scaling (`1×..=4×`), Virtual RTTs, and stale-target clearing.
    fn execute_wgp1_dc_pvr2(
        &mut self,
        cmd_bytes: &[u8],
        scale: u8,
        start: Instant,
    ) -> Result<Render3dResult, RendererError> {
        let (base_w, base_h) = detect_dc_display_dimensions(cmd_bytes);
        let target_w = base_w.saturating_mul(scale as u16);
        let target_h = base_h.saturating_mul(scale as u16);

        let mut metrics = Gpu3dMetrics {
            backend: self.backend_kind,
            internal_scale: scale,
            target_width: target_w,
            target_height: target_h,
            ..Default::default()
        };

        if let Some(gpu) = self.gpu.as_mut() {
            gpu.dc_pvr2
                .ensure_targets(&gpu.device, &gpu.queue, base_w, base_h, scale);

            // Pre-scan stream so dynamic uniform rings and advancing VBO/IBO buffers grow
            // BEFORE encoding any pass, guaranteeing multi-upload frames never clobber offset 0.
            let mut slot0_writes_needed = 2usize;
            let mut slot1_writes_needed = 1usize;
            let mut total_vbo_bytes = 0u64;
            let mut total_ibo_bytes = 0u64;
            for cmd in GpuCommandIter::new(cmd_bytes) {
                match cmd.opcode {
                    GpuCommandOpcode::DrawArrays
                    | GpuCommandOpcode::DrawIndexed
                    | GpuCommandOpcode::BeginPass
                    | GpuCommandOpcode::EndPass
                    | GpuCommandOpcode::CaptureVirtualRtt => {
                        slot0_writes_needed += 1;
                    }
                    GpuCommandOpcode::SetUniforms if cmd.payload.len() >= 8 => {
                        let slot =
                            u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap_or([0; 4]));
                        if slot == 1 {
                            slot1_writes_needed += 1;
                        }
                    }
                    GpuCommandOpcode::UploadVertices if cmd.payload.len() >= 8 => {
                        let aligned = ((cmd.payload.len() - 8 + 3) & !3).max(4) as u64;
                        total_vbo_bytes += aligned;
                    }
                    GpuCommandOpcode::UploadIndices if cmd.payload.len() >= 8 => {
                        let aligned = ((cmd.payload.len() - 8 + 3) & !3).max(4) as u64;
                        total_ibo_bytes += aligned;
                    }
                    _ => {}
                }
            }
            gpu.dc_pvr2
                .ensure_slot0_capacity(&gpu.device, slot0_writes_needed);
            gpu.dc_pvr2
                .ensure_slot1_capacity(&gpu.device, slot1_writes_needed);
            gpu.dc_pvr2.ensure_vbo_capacity(&gpu.device, total_vbo_bytes);
            gpu.dc_pvr2.ensure_ibo_capacity(&gpu.device, total_ibo_bytes);

            let mut cur_slot0 = default_dc_slot0_bytes(scale, base_w, base_h);
            let mut active_pipeline_flags =
                (u32::from_le_bytes([cur_slot0[80], cur_slot0[81], cur_slot0[82], cur_slot0[83]])
                    & 0xFFFF) as u16;
            self.last_dc_pipeline_flags = active_pipeline_flags;

            // Write initial default Slot 0 & Slot 1 fog table at ring index 0.
            gpu.queue.write_buffer(&gpu.dc_pvr2.slot0_buf, 0, &cur_slot0);
            gpu.queue.write_buffer(
                &gpu.dc_pvr2.slot1_fog_buf,
                0,
                &default_dc_fog_table_bytes(),
            );
            let mut next_slot0_idx = 1usize;
            let mut next_slot1_idx = 1usize;
            let mut active_slot1_offset = 0u32;

            let mut next_vbo_offset = 0u64;
            let mut active_vbo_offset = 0u64;
            let mut active_vbo_slice_len = 0u64;
            let mut active_vbo_data_len = 0usize;

            let mut next_ibo_offset = 0u64;
            let mut active_ibo_offset = 0u64;
            let mut active_ibo_slice_len = 0u64;
            let mut active_ibo_data_len = 0usize;
            let mut cur_index_format = wgpu::IndexFormat::Uint16;

            let mut bound_tex_hash: Option<u64> = None;
            let mut bound_rtt_dc_idx: Option<usize> = None;
            let mut bound_tex_flags: u16 = 0;

            let mut cur_viewport: Option<[f32; 6]> = None;
            let mut cur_scissor: Option<[u32; 4]> = None;
            let mut active_rt_id: u32 = 0;
            let mut clear_color = wgpu::Color::BLACK;
            let mut clear_depth = 0.0f32;
            let mut clear_flags = 3u32;
            let mut in_pass = false;
            let mut draws_in_pass: Vec<DcRecordedDraw> = Vec::new();
            let mut cleared_primary = false;
            let mut oit_drawn_any = false;
            let mut modvol_drawn_any = false;

            let flush_pass = |gpu: &mut WgpuGpuState,
                              in_pass: &mut bool,
                              active_rt_id: u32,
                              clear_flags: u32,
                              clear_color: wgpu::Color,
                              clear_depth: f32,
                              cleared_primary: &mut bool,
                              cur_slot0: &[u8; DC_PVR2_UNIFORM_SLOT0_BYTES],
                              next_slot0_idx: &mut usize,
                              active_slot1_offset: u32,
                              draws: &mut Vec<DcRecordedDraw>| {
                if !*in_pass {
                    return;
                }
                let first_touch_primary = if active_rt_id == 0 {
                    let f = !*cleared_primary;
                    *cleared_primary = true;
                    f
                } else {
                    false
                };
                let resolve_slot0_offset = (*next_slot0_idx as u32) * gpu.dc_pvr2.slot0_stride;
                *next_slot0_idx += 1;
                gpu.queue.write_buffer(
                    &gpu.dc_pvr2.slot0_buf,
                    resolve_slot0_offset as u64,
                    cur_slot0,
                );
                let clear_color_en = (clear_flags & 1) != 0 || first_touch_primary;
                let eff_clear_color = if (clear_flags & 1) != 0 {
                    clear_color
                } else {
                    wgpu::Color::BLACK
                };
                let clear_depth_en = (clear_flags & 2) != 0 || first_touch_primary;
                let eff_clear_depth = if (clear_flags & 2) != 0 {
                    clear_depth
                } else {
                    0.0
                };
                submit_dc_pvr2_pass(
                    gpu,
                    active_rt_id,
                    target_w,
                    target_h,
                    clear_color_en,
                    eff_clear_color,
                    clear_depth_en,
                    eff_clear_depth,
                    resolve_slot0_offset,
                    active_slot1_offset,
                    draws,
                );
                draws.clear();
                *in_pass = false;
            };

            for cmd in GpuCommandIter::new(cmd_bytes) {
                metrics.command_count += 1;
                match cmd.opcode {
                    GpuCommandOpcode::Nop => {}
                    GpuCommandOpcode::BeginPass => {
                        flush_pass(
                            gpu,
                            &mut in_pass,
                            active_rt_id,
                            clear_flags,
                            clear_color,
                            clear_depth,
                            &mut cleared_primary,
                            &cur_slot0,
                            &mut next_slot0_idx,
                            active_slot1_offset,
                            &mut draws_in_pass,
                        );
                        if cmd.payload.len() >= 16 {
                            active_rt_id = u32::from_le_bytes(
                                cmd.payload[0..4].try_into().unwrap_or([0; 4]),
                            );
                            clear_flags = u32::from_le_bytes(
                                cmd.payload[4..8].try_into().unwrap_or([0; 4]),
                            );
                            let clear_rgba = u32::from_le_bytes(
                                cmd.payload[8..12].try_into().unwrap_or([0; 4]),
                            );
                            clear_color = unpack_rgba32_to_color(clear_rgba);
                            clear_depth = f32::from_bits(u32::from_le_bytes(
                                cmd.payload[12..16].try_into().unwrap_or([0; 4]),
                            ))
                            .clamp(0.0, 1.0);
                        } else {
                            active_rt_id = 0;
                            clear_flags = 0;
                            clear_color = wgpu::Color::BLACK;
                            clear_depth = 0.0;
                        }
                        if active_rt_id >= 1 {
                            let dc_idx = resolve_dc_rtt_index(active_rt_id);
                            if let Some(targets) = gpu.dc_pvr2.targets.as_mut() {
                                targets.ensure_rtt(&gpu.device, &gpu.queue, dc_idx);
                            }
                        }
                        cur_viewport = None;
                        cur_scissor = None;
                        in_pass = true;
                        draws_in_pass.clear();
                        metrics.pass_count += 1;
                    }
                    GpuCommandOpcode::EndPass => {
                        flush_pass(
                            gpu,
                            &mut in_pass,
                            active_rt_id,
                            clear_flags,
                            clear_color,
                            clear_depth,
                            &mut cleared_primary,
                            &cur_slot0,
                            &mut next_slot0_idx,
                            active_slot1_offset,
                            &mut draws_in_pass,
                        );
                    }
                    GpuCommandOpcode::BindPipeline => {
                        let flags = if cmd.flags != 0 {
                            cmd.flags
                        } else if cmd.payload.len() >= 4 {
                            u16::from_le_bytes([cmd.payload[2], cmd.payload[3]])
                        } else {
                            0
                        };
                        active_pipeline_flags = flags;
                        cur_slot0[80..84].copy_from_slice(&(flags as u32).to_le_bytes());
                        cur_slot0[76..80].copy_from_slice(&(scale as f32).to_bits().to_le_bytes());
                        self.last_dc_pipeline_flags = flags;
                    }
                    GpuCommandOpcode::SetViewport if cmd.payload.len() >= 24 => {
                        let read_f32 = |off: usize| {
                            f32::from_bits(u32::from_le_bytes([
                                cmd.payload[off],
                                cmd.payload[off + 1],
                                cmd.payload[off + 2],
                                cmd.payload[off + 3],
                            ]))
                        };
                        let sx = scale as f32;
                        cur_viewport = Some([
                            read_f32(0) * sx,
                            read_f32(4) * sx,
                            (read_f32(8) * sx).max(1.0),
                            (read_f32(12) * sx).max(1.0),
                            read_f32(16).clamp(0.0, 1.0),
                            read_f32(20).clamp(0.0, 1.0),
                        ]);
                    }
                    GpuCommandOpcode::SetScissor if cmd.payload.len() >= 8 => {
                        let sx = scale as u32;
                        let x = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]) as u32 * sx;
                        let y = u16::from_le_bytes([cmd.payload[2], cmd.payload[3]]) as u32 * sx;
                        let w = u16::from_le_bytes([cmd.payload[4], cmd.payload[5]]) as u32 * sx;
                        let h = u16::from_le_bytes([cmd.payload[6], cmd.payload[7]]) as u32 * sx;
                        cur_scissor = Some([x, y, w, h]);
                    }
                    GpuCommandOpcode::UploadTexture if cmd.payload.len() >= 20 => {
                        let hash =
                            u64::from_le_bytes(cmd.payload[0..8].try_into().unwrap_or([0; 8]));
                        let tw = u16::from_le_bytes([cmd.payload[8], cmd.payload[9]]);
                        let th = u16::from_le_bytes([cmd.payload[10], cmd.payload[11]]);
                        let flags = u16::from_le_bytes([cmd.payload[14], cmd.payload[15]]);
                        let data_len = u32::from_le_bytes(
                            cmd.payload[16..20].try_into().unwrap_or([0; 4]),
                        ) as usize;
                        let texels = &cmd.payload[20..cmd.payload.len().min(20 + data_len)];
                        if gpu.tex_cache_3d.contains_key(&hash) {
                            metrics.texture_cache_hits += 1;
                        } else {
                            gpu.upload_3d_texture(hash, tw, th, flags, texels);
                            metrics.textures_uploaded += 1;
                        }
                    }
                    GpuCommandOpcode::BindTexture if cmd.payload.len() >= 12 => {
                        let hash =
                            u64::from_le_bytes(cmd.payload[4..12].try_into().unwrap_or([0; 8]));
                        bound_tex_hash = Some(hash);
                        bound_rtt_dc_idx = None;
                        if let Some(entry) = gpu.tex_cache_3d.get(&hash) {
                            bound_tex_flags = entry.flags;
                            metrics.texture_cache_hits += 1;
                        } else {
                            bound_tex_flags = 0;
                        }
                    }
                    GpuCommandOpcode::SetUniforms if cmd.payload.len() >= 8 => {
                        let slot =
                            u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap_or([0; 4]));
                        let data_len =
                            u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]))
                                as usize;
                        let data = &cmd.payload[8..cmd.payload.len().min(8 + data_len)];
                        if slot == 0 && data.len() >= DC_PVR2_UNIFORM_SLOT0_BYTES {
                            cur_slot0.copy_from_slice(&data[..DC_PVR2_UNIFORM_SLOT0_BYTES]);
                            // Keep target_w & internal_scale locked to the allocated OIT/MV buffer dimensions.
                            cur_slot0[48..52]
                                .copy_from_slice(&(base_w as f32).to_bits().to_le_bytes());
                            cur_slot0[52..56]
                                .copy_from_slice(&(base_h as f32).to_bits().to_le_bytes());
                            cur_slot0[76..80]
                                .copy_from_slice(&(scale as f32).to_bits().to_le_bytes());
                            let u0_flags = (u32::from_le_bytes([
                                cur_slot0[80],
                                cur_slot0[81],
                                cur_slot0[82],
                                cur_slot0[83],
                            ]) & 0xFFFF) as u16;
                            if u0_flags == 0 && active_pipeline_flags != 0 {
                                cur_slot0[80..84]
                                    .copy_from_slice(&(active_pipeline_flags as u32).to_le_bytes());
                            } else {
                                active_pipeline_flags = u0_flags;
                            }
                            self.last_dc_pipeline_flags = active_pipeline_flags;
                        } else if slot == 1 && data.len() >= DC_PVR2_UNIFORM_SLOT1_BYTES {
                            active_slot1_offset =
                                (next_slot1_idx as u32) * gpu.dc_pvr2.slot1_stride;
                            next_slot1_idx += 1;
                            gpu.queue.write_buffer(
                                &gpu.dc_pvr2.slot1_fog_buf,
                                active_slot1_offset as u64,
                                &data[..DC_PVR2_UNIFORM_SLOT1_BYTES],
                            );
                        }
                    }
                    GpuCommandOpcode::UploadVertices if cmd.payload.len() >= 8 => {
                        let data = &cmd.payload[8..];
                        let aligned = ((data.len() + 3) & !3).max(4) as u64;
                        active_vbo_offset = next_vbo_offset;
                        active_vbo_slice_len = aligned;
                        active_vbo_data_len = data.len();
                        if !data.is_empty() {
                            write_buffer_aligned4(
                                &gpu.queue,
                                &gpu.dc_pvr2.vbo,
                                active_vbo_offset,
                                data,
                            );
                        }
                        next_vbo_offset += aligned;
                    }
                    GpuCommandOpcode::UploadIndices if cmd.payload.len() >= 8 => {
                        let fmt = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                        cur_index_format = if fmt == 1 {
                            wgpu::IndexFormat::Uint32
                        } else {
                            wgpu::IndexFormat::Uint16
                        };
                        let data = &cmd.payload[8..];
                        let aligned = ((data.len() + 3) & !3).max(4) as u64;
                        active_ibo_offset = next_ibo_offset;
                        active_ibo_slice_len = aligned;
                        active_ibo_data_len = data.len();
                        if !data.is_empty() {
                            write_buffer_aligned4(
                                &gpu.queue,
                                &gpu.dc_pvr2.ibo,
                                active_ibo_offset,
                                data,
                            );
                        }
                        next_ibo_offset += aligned;
                    }
                    GpuCommandOpcode::DrawArrays
                        if cmd.payload.len() >= 12
                            && active_vbo_data_len >= DC_PVR2_VERTEX_STRIDE as usize =>
                    {
                        let topology =
                            u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap_or([0; 4]));
                        let first_vertex =
                            u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]));
                        let vertex_count =
                            u32::from_le_bytes(cmd.payload[8..12].try_into().unwrap_or([0; 4]));
                        if vertex_count > 0 {
                            if !in_pass {
                                in_pass = true;
                                clear_flags = 0;
                                clear_color = wgpu::Color::BLACK;
                                clear_depth = 0.0;
                                metrics.pass_count += 1;
                            }
                            metrics.draw_calls += 1;
                            let mut eff_slot0 = cur_slot0;
                            let s0_tex = u32::from_le_bytes([
                                eff_slot0[84],
                                eff_slot0[85],
                                eff_slot0[86],
                                eff_slot0[87],
                            ]);
                            let eff_tex = s0_tex | (bound_tex_flags as u32);
                            eff_slot0[84..88].copy_from_slice(&eff_tex.to_le_bytes());

                            let (pipeline_key, is_oit_accum, is_modvol) =
                                resolve_dc_pipeline_key(
                                    topology,
                                    None,
                                    active_pipeline_flags,
                                    &eff_slot0,
                                );
                            let display_ctrl = u32::from_le_bytes([
                                eff_slot0[92],
                                eff_slot0[93],
                                eff_slot0[94],
                                eff_slot0[95],
                            ]);
                            if !(is_modvol && (display_ctrl & DC_DISPLAY_CTRL_MODVOL_ENABLED) == 0)
                            {
                                let slot0_offset =
                                    (next_slot0_idx as u32) * gpu.dc_pvr2.slot0_stride;
                                next_slot0_idx += 1;
                                gpu.queue.write_buffer(
                                    &gpu.dc_pvr2.slot0_buf,
                                    slot0_offset as u64,
                                    &eff_slot0,
                                );
                                if is_oit_accum {
                                    oit_drawn_any = true;
                                }
                                if is_modvol {
                                    modvol_drawn_any = true;
                                }
                                draws_in_pass.push(DcRecordedDraw {
                                    pipeline_key,
                                    slot0_offset,
                                    slot1_offset: active_slot1_offset,
                                    sampler_key: (eff_tex & 0x1F) as u16,
                                    tex_hash: bound_tex_hash,
                                    rtt_dc_idx: bound_rtt_dc_idx,
                                    vbo_offset: active_vbo_offset,
                                    vbo_len: active_vbo_slice_len,
                                    ibo_offset: 0,
                                    ibo_len: 0,
                                    index_format: cur_index_format,
                                    is_indexed: false,
                                    first: first_vertex,
                                    count: vertex_count,
                                    base_vertex: 0,
                                    viewport: cur_viewport,
                                    scissor: cur_scissor,
                                });
                            }
                        }
                    }
                    GpuCommandOpcode::DrawIndexed
                        if cmd.payload.len() >= 16
                            && active_vbo_data_len >= DC_PVR2_VERTEX_STRIDE as usize
                            && active_ibo_data_len > 0 =>
                    {
                        let topology =
                            u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap_or([0; 4]));
                        let index_count =
                            u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]));
                        let first_index =
                            u32::from_le_bytes(cmd.payload[8..12].try_into().unwrap_or([0; 4]));
                        let base_vertex =
                            i32::from_le_bytes(cmd.payload[12..16].try_into().unwrap_or([0; 4]));
                        if index_count > 0 {
                            if !in_pass {
                                in_pass = true;
                                clear_flags = 0;
                                clear_color = wgpu::Color::BLACK;
                                clear_depth = 0.0;
                                metrics.pass_count += 1;
                            }
                            metrics.draw_calls += 1;
                            let mut eff_slot0 = cur_slot0;
                            let s0_tex = u32::from_le_bytes([
                                eff_slot0[84],
                                eff_slot0[85],
                                eff_slot0[86],
                                eff_slot0[87],
                            ]);
                            let eff_tex = s0_tex | (bound_tex_flags as u32);
                            eff_slot0[84..88].copy_from_slice(&eff_tex.to_le_bytes());

                            let (pipeline_key, is_oit_accum, is_modvol) =
                                resolve_dc_pipeline_key(
                                    topology,
                                    Some(cur_index_format),
                                    active_pipeline_flags,
                                    &eff_slot0,
                                );
                            let display_ctrl = u32::from_le_bytes([
                                eff_slot0[92],
                                eff_slot0[93],
                                eff_slot0[94],
                                eff_slot0[95],
                            ]);
                            if !(is_modvol && (display_ctrl & DC_DISPLAY_CTRL_MODVOL_ENABLED) == 0)
                            {
                                let slot0_offset =
                                    (next_slot0_idx as u32) * gpu.dc_pvr2.slot0_stride;
                                next_slot0_idx += 1;
                                gpu.queue.write_buffer(
                                    &gpu.dc_pvr2.slot0_buf,
                                    slot0_offset as u64,
                                    &eff_slot0,
                                );
                                if is_oit_accum {
                                    oit_drawn_any = true;
                                }
                                if is_modvol {
                                    modvol_drawn_any = true;
                                }
                                draws_in_pass.push(DcRecordedDraw {
                                    pipeline_key,
                                    slot0_offset,
                                    slot1_offset: active_slot1_offset,
                                    sampler_key: (eff_tex & 0x1F) as u16,
                                    tex_hash: bound_tex_hash,
                                    rtt_dc_idx: bound_rtt_dc_idx,
                                    vbo_offset: active_vbo_offset,
                                    vbo_len: active_vbo_slice_len,
                                    ibo_offset: active_ibo_offset,
                                    ibo_len: active_ibo_slice_len,
                                    index_format: cur_index_format,
                                    is_indexed: true,
                                    first: first_index,
                                    count: index_count,
                                    base_vertex,
                                    viewport: cur_viewport,
                                    scissor: cur_scissor,
                                });
                            }
                        }
                    }
                    GpuCommandOpcode::BindVirtualRtt if cmd.payload.len() >= 8 => {
                        let rtt_id =
                            u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]));
                        bound_rtt_dc_idx = Some(resolve_dc_rtt_index(rtt_id));
                        bound_tex_hash = None;
                        bound_tex_flags = 0;
                        metrics.rtt_binds += 1;
                    }
                    GpuCommandOpcode::CaptureVirtualRtt if cmd.payload.len() >= 4 => {
                        flush_pass(
                            gpu,
                            &mut in_pass,
                            active_rt_id,
                            clear_flags,
                            clear_color,
                            clear_depth,
                            &mut cleared_primary,
                            &cur_slot0,
                            &mut next_slot0_idx,
                            active_slot1_offset,
                            &mut draws_in_pass,
                        );
                        let rtt_id =
                            u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap_or([0; 4]));
                        let dst_dc_idx = resolve_dc_rtt_index(rtt_id);
                        let dst_cpu_slot = resolve_virtual_rtt_slot(rtt_id);
                        if let Some(targets) = gpu.dc_pvr2.targets.as_mut() {
                            targets.ensure_rtt(&gpu.device, &gpu.queue, dst_dc_idx);
                            let src_tex_opt = if active_rt_id == 0 {
                                if !cleared_primary {
                                    targets.clear_primary(&gpu.device, &gpu.queue);
                                    cleared_primary = true;
                                }
                                Some(targets.color_tex.clone())
                            } else {
                                let src_dc_idx = resolve_dc_rtt_index(active_rt_id);
                                if src_dc_idx == dst_dc_idx {
                                    None
                                } else {
                                    targets.ensure_rtt(&gpu.device, &gpu.queue, src_dc_idx);
                                    targets.rtt_textures[src_dc_idx]
                                        .as_ref()
                                        .map(|(t, _)| t.clone())
                                }
                            };
                            if let (Some(src_tex), Some((ref dst_tex, _))) =
                                (src_tex_opt, &targets.rtt_textures[dst_dc_idx])
                            {
                                let mut enc = gpu.device.create_command_encoder(
                                    &wgpu::CommandEncoderDescriptor {
                                        label: Some("wmul-dc-rtt-copy"),
                                    },
                                );
                                enc.copy_texture_to_texture(
                                    wgpu::TexelCopyTextureInfo {
                                        texture: &src_tex,
                                        mip_level: 0,
                                        origin: wgpu::Origin3d::ZERO,
                                        aspect: wgpu::TextureAspect::All,
                                    },
                                    wgpu::TexelCopyTextureInfo {
                                        texture: dst_tex,
                                        mip_level: 0,
                                        origin: wgpu::Origin3d::ZERO,
                                        aspect: wgpu::TextureAspect::All,
                                    },
                                    wgpu::Extent3d {
                                        width: target_w as u32,
                                        height: target_h as u32,
                                        depth_or_array_layers: 1,
                                    },
                                );
                                gpu.queue.submit(Some(enc.finish()));
                            }
                            if let Some(dst_tex) =
                                targets.rtt_textures[dst_dc_idx].as_ref().map(|(t, _)| t.clone())
                            {
                                self.virtual_rtt_rgba[dst_cpu_slot] =
                                    gpu.readback_texture(&dst_tex, target_w, target_h)?;
                            }
                        }
                        metrics.rtt_captures += 1;
                    }
                    _ => {}
                }
            }

            flush_pass(
                gpu,
                &mut in_pass,
                active_rt_id,
                clear_flags,
                clear_color,
                clear_depth,
                &mut cleared_primary,
                &cur_slot0,
                &mut next_slot0_idx,
                active_slot1_offset,
                &mut draws_in_pass,
            );

            if !cleared_primary {
                if let Some(targets) = gpu.dc_pvr2.targets.as_ref() {
                    targets.clear_primary(&gpu.device, &gpu.queue);
                }
            }

            let color_tex = gpu
                .dc_pvr2
                .targets
                .as_ref()
                .expect("dc targets")
                .color_tex
                .clone();
            let rgba = gpu.readback_texture(&color_tex, target_w, target_h)?;
            self.last_dc_oit_resolved = oit_drawn_any;
            self.last_dc_modifier_volumes_applied = modvol_drawn_any;
            metrics.gpu_ms = start.elapsed().as_secs_f32() * 1000.0;
            return Ok(Render3dResult {
                width: target_w,
                height: target_h,
                rgba,
                metrics,
            });
        }

        // Deterministic SoftwareFallback SHADER_DC_PVR2 execution
        let (rgba, counters) = execute_dc_pvr2_software(
            cmd_bytes,
            base_w,
            base_h,
            target_w,
            target_h,
            scale,
            &mut self.sw_tex_cache,
            &mut self.virtual_rtt_rgba,
        );
        self.last_dc_oit_resolved = counters.oit_resolved;
        self.last_dc_modifier_volumes_applied = counters.modifier_volumes_applied;
        self.last_dc_pipeline_flags = counters.last_pipeline_flags;
        metrics.command_count = counters.command_count;
        metrics.pass_count = counters.pass_count;
        metrics.draw_calls = counters.draw_calls;
        metrics.textures_uploaded = counters.textures_uploaded;
        metrics.texture_cache_hits = counters.texture_cache_hits;
        metrics.rtt_captures = counters.rtt_captures;
        metrics.rtt_binds = counters.rtt_binds;
        metrics.gpu_ms = start.elapsed().as_secs_f32() * 1000.0;
        Ok(Render3dResult {
            width: target_w,
            height: target_h,
            rgba,
            metrics,
        })
    }

    /// Executes a locked Phase 16 `WGP1` `SHADER_SATURN_VDP1` (`ShaderPipelineId::SaturnVdp1 = 6`)
    /// command stream using either:
    /// 1. Native `wgpu` (`WgpuMetal` / Vulkan / DX12) with 48-byte vertices, 64-byte Slot 0
    ///    dynamic uniform ring, projective UV recovery, clipping windows, checkerboard mesh dither
    ///    vs smooth 50% alpha, Gouraud shading, shadow sprites, VDP2 Color Offset, all 5 blend
    ///    modes, and 4 Virtual RTT targets (`rt=1..=4` -> `rt=0`) at `1×..=4×`.
    /// 2. Deterministic CPU `SoftwareFallback` with exact shader & blend-equation parity.
    fn execute_wgp1_saturn_vdp1(
        &mut self,
        cmd_bytes: &[u8],
        scale: u8,
        start: Instant,
    ) -> Result<Render3dResult, RendererError> {
        let (base_w, base_h) = detect_saturn_display_dimensions(cmd_bytes);
        let target_w = base_w.saturating_mul(scale as u16);
        let target_h = base_h.saturating_mul(scale as u16);

        // Clear cached CPU Virtual RTTs whenever resolution or internal scale changes so
        // stale frames never bleed across scale switches (e.g. `4x -> 1x`).
        if self
            .last_saturn_dims
            .is_some_and(|prev| prev != (base_w, base_h, scale))
        {
            for rtt in &mut self.virtual_rtt_rgba {
                rtt.clear();
            }
        }
        self.last_saturn_dims = Some((base_w, base_h, scale));

        let mut metrics = Gpu3dMetrics {
            backend: self.backend_kind,
            internal_scale: scale,
            target_width: target_w,
            target_height: target_h,
            ..Default::default()
        };

        if let Some(gpu) = self.gpu.as_mut() {
            gpu.saturn_vdp1
                .ensure_targets(&gpu.device, &gpu.queue, base_w, base_h, scale);

            // Pre-scan stream so dynamic uniform ring & advancing VBO/IBO grow before any pass.
            let mut slot0_writes_needed = 2usize;
            let mut total_vbo_bytes = 0u64;
            let mut total_ibo_bytes = 0u64;
            for cmd in GpuCommandIter::new(cmd_bytes) {
                match cmd.opcode {
                    GpuCommandOpcode::DrawArrays | GpuCommandOpcode::DrawIndexed => {
                        slot0_writes_needed += 1;
                    }
                    GpuCommandOpcode::UploadVertices if cmd.payload.len() >= 8 => {
                        let aligned = ((cmd.payload.len() - 8 + 3) & !3).max(4) as u64;
                        total_vbo_bytes += aligned;
                    }
                    GpuCommandOpcode::UploadIndices if cmd.payload.len() >= 8 => {
                        let aligned = ((cmd.payload.len() - 8 + 3) & !3).max(4) as u64;
                        total_ibo_bytes += aligned;
                    }
                    _ => {}
                }
            }
            gpu.saturn_vdp1
                .ensure_slot0_capacity(&gpu.device, slot0_writes_needed);
            gpu.saturn_vdp1
                .ensure_vbo_capacity(&gpu.device, total_vbo_bytes);
            gpu.saturn_vdp1
                .ensure_ibo_capacity(&gpu.device, total_ibo_bytes);

            let mut cur_slot0 = default_saturn_slot0_bytes(scale, base_w, base_h);
            gpu.queue
                .write_buffer(&gpu.saturn_vdp1.slot0_buf, 0, &cur_slot0);
            let mut active_blend_mode = SATURN_BLEND_OPAQUE;
            let mut active_uniform_flags = 0u32;
            let mut active_mesh_smooth = false;
            self.last_saturn_pipeline_flags = 0;

            let mut next_slot0_idx = 1usize;
            let mut next_vbo_offset = 0u64;
            let mut active_vbo_offset = 0u64;
            let mut active_vbo_slice_len = 0u64;
            let mut active_vbo_data_len = 0usize;

            let mut next_ibo_offset = 0u64;
            let mut active_ibo_offset = 0u64;
            let mut active_ibo_slice_len = 0u64;
            let mut active_ibo_data_len = 0usize;
            let mut cur_index_format = wgpu::IndexFormat::Uint16;

            let mut bound_tex_hash: Option<u64> = None;
            let mut bound_rtt_saturn_idx: Option<usize> = None;
            let mut bound_tex_flags: u16 = 0;

            let mut cur_viewport: Option<[f32; 6]> = None;
            let mut cur_scissor: Option<[u32; 4]> = None;
            let mut active_rt_id: u32 = 0;
            let mut clear_color = wgpu::Color::BLACK;
            let mut clear_depth = 1.0f32;
            let mut clear_flags = 3u32;
            let mut in_pass = false;
            let mut draws_in_pass: Vec<SaturnRecordedDraw> = Vec::new();
            let mut cleared_primary = false;

            let flush_pass = |gpu: &mut WgpuGpuState,
                              in_pass: &mut bool,
                              active_rt_id: u32,
                              clear_flags: u32,
                              clear_color: wgpu::Color,
                              clear_depth: f32,
                              cleared_primary: &mut bool,
                              draws: &mut Vec<SaturnRecordedDraw>| {
                if !*in_pass {
                    return;
                }
                let first_touch_primary = if active_rt_id == 0 {
                    let f = !*cleared_primary;
                    *cleared_primary = true;
                    f
                } else {
                    false
                };
                let clear_color_en = (clear_flags & 1) != 0 || first_touch_primary;
                let eff_clear_color = if (clear_flags & 1) != 0 {
                    clear_color
                } else {
                    wgpu::Color::BLACK
                };
                let clear_depth_en = (clear_flags & 2) != 0 || first_touch_primary;
                let eff_clear_depth = if (clear_flags & 2) != 0 {
                    clear_depth
                } else {
                    1.0
                };
                submit_saturn_vdp1_pass(
                    gpu,
                    active_rt_id,
                    target_w,
                    target_h,
                    clear_color_en,
                    eff_clear_color,
                    clear_depth_en,
                    eff_clear_depth,
                    draws,
                );
                draws.clear();
                *in_pass = false;
            };

            for cmd in GpuCommandIter::new(cmd_bytes) {
                metrics.command_count += 1;
                match cmd.opcode {
                    GpuCommandOpcode::Nop => {}
                    GpuCommandOpcode::BeginPass => {
                        flush_pass(
                            gpu,
                            &mut in_pass,
                            active_rt_id,
                            clear_flags,
                            clear_color,
                            clear_depth,
                            &mut cleared_primary,
                            &mut draws_in_pass,
                        );
                        if cmd.payload.len() >= 16 {
                            active_rt_id = u32::from_le_bytes(
                                cmd.payload[0..4].try_into().unwrap_or([0; 4]),
                            );
                            clear_flags = u32::from_le_bytes(
                                cmd.payload[4..8].try_into().unwrap_or([0; 4]),
                            );
                            let clear_rgba = u32::from_le_bytes(
                                cmd.payload[8..12].try_into().unwrap_or([0; 4]),
                            );
                            clear_color = unpack_rgba32_to_color(clear_rgba);
                            clear_depth = f32::from_bits(u32::from_le_bytes(
                                cmd.payload[12..16].try_into().unwrap_or([0; 4]),
                            ))
                            .clamp(0.0, 1.0);
                        } else {
                            active_rt_id = 0;
                            clear_flags = 0;
                            clear_color = wgpu::Color::BLACK;
                            clear_depth = 1.0;
                        }
                        if active_rt_id >= 1 {
                            let rtt_idx = resolve_saturn_rtt_index(active_rt_id);
                            if let Some(targets) = gpu.saturn_vdp1.targets.as_mut() {
                                targets.ensure_rtt(&gpu.device, &gpu.queue, rtt_idx);
                            }
                        }
                        cur_viewport = None;
                        cur_scissor = None;
                        in_pass = true;
                        draws_in_pass.clear();
                        metrics.pass_count += 1;
                    }
                    GpuCommandOpcode::EndPass => {
                        flush_pass(
                            gpu,
                            &mut in_pass,
                            active_rt_id,
                            clear_flags,
                            clear_color,
                            clear_depth,
                            &mut cleared_primary,
                            &mut draws_in_pass,
                        );
                    }
                    GpuCommandOpcode::BindPipeline => {
                        let flags = if cmd.flags != 0 {
                            cmd.flags
                        } else if cmd.payload.len() >= 4 {
                            u16::from_le_bytes([cmd.payload[2], cmd.payload[3]])
                        } else {
                            0
                        };
                        let (blend_mode, pass_kind, uniform_flags) =
                            unpack_saturn_bind_flags(flags);
                        active_blend_mode = blend_mode;
                        active_uniform_flags = uniform_flags;
                        cur_slot0[8..12]
                            .copy_from_slice(&(scale as f32).to_bits().to_le_bytes());
                        cur_slot0[48..52].copy_from_slice(&pass_kind.to_le_bytes());
                        cur_slot0[52..56].copy_from_slice(&blend_mode.to_le_bytes());
                        cur_slot0[56..60].copy_from_slice(&uniform_flags.to_le_bytes());
                        self.last_saturn_pipeline_flags = flags;
                    }
                    GpuCommandOpcode::SetViewport if cmd.payload.len() >= 24 => {
                        let read_f32 = |off: usize| {
                            f32::from_bits(u32::from_le_bytes([
                                cmd.payload[off],
                                cmd.payload[off + 1],
                                cmd.payload[off + 2],
                                cmd.payload[off + 3],
                            ]))
                        };
                        let sx = scale as f32;
                        cur_viewport = Some([
                            read_f32(0) * sx,
                            read_f32(4) * sx,
                            (read_f32(8) * sx).max(1.0),
                            (read_f32(12) * sx).max(1.0),
                            read_f32(16).clamp(0.0, 1.0),
                            read_f32(20).clamp(0.0, 1.0),
                        ]);
                    }
                    GpuCommandOpcode::SetScissor if cmd.payload.len() >= 8 => {
                        let sx = scale as u32;
                        let x = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]) as u32 * sx;
                        let y = u16::from_le_bytes([cmd.payload[2], cmd.payload[3]]) as u32 * sx;
                        let w = u16::from_le_bytes([cmd.payload[4], cmd.payload[5]]) as u32 * sx;
                        let h = u16::from_le_bytes([cmd.payload[6], cmd.payload[7]]) as u32 * sx;
                        cur_scissor = Some([x, y, w, h]);
                    }
                    GpuCommandOpcode::UploadTexture if cmd.payload.len() >= 20 => {
                        let hash =
                            u64::from_le_bytes(cmd.payload[0..8].try_into().unwrap_or([0; 8]));
                        let tw = u16::from_le_bytes([cmd.payload[8], cmd.payload[9]]);
                        let th = u16::from_le_bytes([cmd.payload[10], cmd.payload[11]]);
                        let flags = u16::from_le_bytes([cmd.payload[14], cmd.payload[15]]);
                        let data_len = u32::from_le_bytes(
                            cmd.payload[16..20].try_into().unwrap_or([0; 4]),
                        ) as usize;
                        let texels = &cmd.payload[20..cmd.payload.len().min(20 + data_len)];
                        if gpu.tex_cache_3d.contains_key(&hash) {
                            metrics.texture_cache_hits += 1;
                        } else {
                            gpu.upload_3d_texture(hash, tw, th, flags, texels);
                            metrics.textures_uploaded += 1;
                        }
                    }
                    GpuCommandOpcode::BindTexture if cmd.payload.len() >= 12 => {
                        let hash =
                            u64::from_le_bytes(cmd.payload[4..12].try_into().unwrap_or([0; 8]));
                        bound_tex_hash = Some(hash);
                        bound_rtt_saturn_idx = None;
                        if let Some(entry) = gpu.tex_cache_3d.get(&hash) {
                            bound_tex_flags = entry.flags;
                            metrics.texture_cache_hits += 1;
                        } else {
                            bound_tex_flags = 0;
                        }
                    }
                    GpuCommandOpcode::SetUniforms if cmd.payload.len() >= 8 => {
                        let slot =
                            u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap_or([0; 4]));
                        let data_len =
                            u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]))
                                as usize;
                        let data = &cmd.payload[8..cmd.payload.len().min(8 + data_len)];
                        if slot == 0 && data.len() >= SATURN_VDP1_UNIFORM_SLOT0_BYTES {
                            cur_slot0.copy_from_slice(&data[..SATURN_VDP1_UNIFORM_SLOT0_BYTES]);
                            cur_slot0[8..12]
                                .copy_from_slice(&(scale as f32).to_bits().to_le_bytes());
                            active_mesh_smooth = f32::from_bits(u32::from_le_bytes([
                                cur_slot0[12],
                                cur_slot0[13],
                                cur_slot0[14],
                                cur_slot0[15],
                            ])) >= 0.5;
                            active_blend_mode = u32::from_le_bytes([
                                cur_slot0[52],
                                cur_slot0[53],
                                cur_slot0[54],
                                cur_slot0[55],
                            ])
                            .min(SATURN_BLEND_SHADOW);
                            active_uniform_flags = u32::from_le_bytes([
                                cur_slot0[56],
                                cur_slot0[57],
                                cur_slot0[58],
                                cur_slot0[59],
                            ]);
                        }
                    }
                    GpuCommandOpcode::UploadVertices if cmd.payload.len() >= 8 => {
                        let data = &cmd.payload[8..];
                        let aligned = ((data.len() + 3) & !3).max(4) as u64;
                        active_vbo_offset = next_vbo_offset;
                        active_vbo_slice_len = aligned;
                        active_vbo_data_len = data.len();
                        if !data.is_empty() {
                            write_buffer_aligned4(
                                &gpu.queue,
                                &gpu.saturn_vdp1.vbo,
                                active_vbo_offset,
                                data,
                            );
                        }
                        next_vbo_offset += aligned;
                    }
                    GpuCommandOpcode::UploadIndices if cmd.payload.len() >= 8 => {
                        let fmt = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                        cur_index_format = if fmt == 1 {
                            wgpu::IndexFormat::Uint32
                        } else {
                            wgpu::IndexFormat::Uint16
                        };
                        let data = &cmd.payload[8..];
                        let aligned = ((data.len() + 3) & !3).max(4) as u64;
                        active_ibo_offset = next_ibo_offset;
                        active_ibo_slice_len = aligned;
                        active_ibo_data_len = data.len();
                        if !data.is_empty() {
                            write_buffer_aligned4(
                                &gpu.queue,
                                &gpu.saturn_vdp1.ibo,
                                active_ibo_offset,
                                data,
                            );
                        }
                        next_ibo_offset += aligned;
                    }
                    GpuCommandOpcode::DrawArrays
                        if cmd.payload.len() >= 12
                            && active_vbo_data_len >= SATURN_VDP1_VERTEX_STRIDE as usize =>
                    {
                        let topology =
                            u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap_or([0; 4]));
                        let first_vertex =
                            u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]));
                        let vertex_count =
                            u32::from_le_bytes(cmd.payload[8..12].try_into().unwrap_or([0; 4]));
                        if vertex_count > 0 {
                            if !in_pass {
                                in_pass = true;
                                clear_flags = 0;
                                clear_color = wgpu::Color::BLACK;
                                clear_depth = 1.0;
                                metrics.pass_count += 1;
                            }
                            metrics.draw_calls += 1;
                            let slot0_offset =
                                (next_slot0_idx as u32) * gpu.saturn_vdp1.slot0_stride;
                            next_slot0_idx += 1;
                            gpu.queue.write_buffer(
                                &gpu.saturn_vdp1.slot0_buf,
                                slot0_offset as u64,
                                &cur_slot0,
                            );
                            let eff_blend = effective_saturn_blend_mode(
                                active_blend_mode,
                                active_mesh_smooth,
                                active_uniform_flags,
                            );
                            let pipeline_key = resolve_saturn_pipeline_key(
                                topology,
                                None,
                                eff_blend,
                            );
                            draws_in_pass.push(SaturnRecordedDraw {
                                pipeline_key,
                                slot0_offset,
                                linear_filter: bound_rtt_saturn_idx.is_none()
                                    && (bound_tex_flags & 1) != 0,
                                tex_hash: bound_tex_hash,
                                rtt_saturn_idx: bound_rtt_saturn_idx,
                                vbo_offset: active_vbo_offset,
                                vbo_len: active_vbo_slice_len,
                                ibo_offset: 0,
                                ibo_len: 0,
                                index_format: cur_index_format,
                                is_indexed: false,
                                first: first_vertex,
                                count: vertex_count,
                                base_vertex: 0,
                                viewport: cur_viewport,
                                scissor: cur_scissor,
                            });
                        }
                    }
                    GpuCommandOpcode::DrawIndexed
                        if cmd.payload.len() >= 16
                            && active_vbo_data_len >= SATURN_VDP1_VERTEX_STRIDE as usize
                            && active_ibo_data_len > 0 =>
                    {
                        let topology =
                            u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap_or([0; 4]));
                        let index_count =
                            u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]));
                        let first_index =
                            u32::from_le_bytes(cmd.payload[8..12].try_into().unwrap_or([0; 4]));
                        let base_vertex =
                            i32::from_le_bytes(cmd.payload[12..16].try_into().unwrap_or([0; 4]));
                        if index_count > 0 {
                            if !in_pass {
                                in_pass = true;
                                clear_flags = 0;
                                clear_color = wgpu::Color::BLACK;
                                clear_depth = 1.0;
                                metrics.pass_count += 1;
                            }
                            metrics.draw_calls += 1;
                            let slot0_offset =
                                (next_slot0_idx as u32) * gpu.saturn_vdp1.slot0_stride;
                            next_slot0_idx += 1;
                            gpu.queue.write_buffer(
                                &gpu.saturn_vdp1.slot0_buf,
                                slot0_offset as u64,
                                &cur_slot0,
                            );
                            let eff_blend = effective_saturn_blend_mode(
                                active_blend_mode,
                                active_mesh_smooth,
                                active_uniform_flags,
                            );
                            let pipeline_key = resolve_saturn_pipeline_key(
                                topology,
                                Some(cur_index_format),
                                eff_blend,
                            );
                            draws_in_pass.push(SaturnRecordedDraw {
                                pipeline_key,
                                slot0_offset,
                                linear_filter: bound_rtt_saturn_idx.is_none()
                                    && (bound_tex_flags & 1) != 0,
                                tex_hash: bound_tex_hash,
                                rtt_saturn_idx: bound_rtt_saturn_idx,
                                vbo_offset: active_vbo_offset,
                                vbo_len: active_vbo_slice_len,
                                ibo_offset: active_ibo_offset,
                                ibo_len: active_ibo_slice_len,
                                index_format: cur_index_format,
                                is_indexed: true,
                                first: first_index,
                                count: index_count,
                                base_vertex,
                                viewport: cur_viewport,
                                scissor: cur_scissor,
                            });
                        }
                    }
                    GpuCommandOpcode::BindVirtualRtt if cmd.payload.len() >= 8 => {
                        let rtt_id =
                            u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap_or([0; 4]));
                        bound_rtt_saturn_idx = Some(resolve_saturn_rtt_index(rtt_id));
                        bound_tex_hash = None;
                        bound_tex_flags = 0;
                        metrics.rtt_binds += 1;
                    }
                    GpuCommandOpcode::CaptureVirtualRtt if cmd.payload.len() >= 4 => {
                        flush_pass(
                            gpu,
                            &mut in_pass,
                            active_rt_id,
                            clear_flags,
                            clear_color,
                            clear_depth,
                            &mut cleared_primary,
                            &mut draws_in_pass,
                        );
                        let rtt_id =
                            u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap_or([0; 4]));
                        let dst_idx = resolve_saturn_rtt_index(rtt_id);
                        let dst_cpu_slot = resolve_virtual_rtt_slot(rtt_id);
                        if let Some(targets) = gpu.saturn_vdp1.targets.as_mut() {
                            targets.ensure_rtt(&gpu.device, &gpu.queue, dst_idx);
                            let src_tex_opt = if active_rt_id == 0 {
                                if !cleared_primary {
                                    targets.clear_primary(&gpu.device, &gpu.queue);
                                    cleared_primary = true;
                                }
                                Some(targets.color_tex.clone())
                            } else {
                                let src_idx = resolve_saturn_rtt_index(active_rt_id);
                                if src_idx == dst_idx {
                                    None
                                } else {
                                    targets.ensure_rtt(&gpu.device, &gpu.queue, src_idx);
                                    targets.rtt_textures[src_idx]
                                        .as_ref()
                                        .map(|(t, _)| t.clone())
                                }
                            };
                            if let (Some(src_tex), Some((ref dst_tex, _))) =
                                (src_tex_opt, &targets.rtt_textures[dst_idx])
                            {
                                let mut enc = gpu.device.create_command_encoder(
                                    &wgpu::CommandEncoderDescriptor {
                                        label: Some("wmul-saturn-rtt-copy"),
                                    },
                                );
                                enc.copy_texture_to_texture(
                                    wgpu::TexelCopyTextureInfo {
                                        texture: &src_tex,
                                        mip_level: 0,
                                        origin: wgpu::Origin3d::ZERO,
                                        aspect: wgpu::TextureAspect::All,
                                    },
                                    wgpu::TexelCopyTextureInfo {
                                        texture: dst_tex,
                                        mip_level: 0,
                                        origin: wgpu::Origin3d::ZERO,
                                        aspect: wgpu::TextureAspect::All,
                                    },
                                    wgpu::Extent3d {
                                        width: target_w as u32,
                                        height: target_h as u32,
                                        depth_or_array_layers: 1,
                                    },
                                );
                                gpu.queue.submit(Some(enc.finish()));
                            }
                            if let Some(dst_tex) =
                                targets.rtt_textures[dst_idx].as_ref().map(|(t, _)| t.clone())
                            {
                                self.virtual_rtt_rgba[dst_cpu_slot] =
                                    gpu.readback_texture(&dst_tex, target_w, target_h)?;
                            }
                        }
                        metrics.rtt_captures += 1;
                    }
                    _ => {}
                }
            }

            flush_pass(
                gpu,
                &mut in_pass,
                active_rt_id,
                clear_flags,
                clear_color,
                clear_depth,
                &mut cleared_primary,
                &mut draws_in_pass,
            );

            if !cleared_primary {
                if let Some(targets) = gpu.saturn_vdp1.targets.as_ref() {
                    targets.clear_primary(&gpu.device, &gpu.queue);
                }
            }

            let color_tex = gpu
                .saturn_vdp1
                .targets
                .as_ref()
                .expect("saturn targets")
                .color_tex
                .clone();
            let rgba = gpu.readback_texture(&color_tex, target_w, target_h)?;
            metrics.gpu_ms = start.elapsed().as_secs_f32() * 1000.0;
            return Ok(Render3dResult {
                width: target_w,
                height: target_h,
                rgba,
                metrics,
            });
        }

        // Deterministic SoftwareFallback SHADER_SATURN_VDP1 execution
        let (rgba, counters) = execute_saturn_vdp1_software(
            cmd_bytes,
            base_w,
            base_h,
            target_w,
            target_h,
            scale,
            &mut self.sw_tex_cache,
            &mut self.virtual_rtt_rgba,
        );
        self.last_saturn_pipeline_flags = counters.last_pipeline_flags;
        metrics.command_count = counters.command_count;
        metrics.pass_count = counters.pass_count;
        metrics.draw_calls = counters.draw_calls;
        metrics.textures_uploaded = counters.textures_uploaded;
        metrics.texture_cache_hits = counters.texture_cache_hits;
        metrics.rtt_captures = counters.rtt_captures;
        metrics.rtt_binds = counters.rtt_binds;
        metrics.gpu_ms = start.elapsed().as_secs_f32() * 1000.0;
        Ok(Render3dResult {
            width: target_w,
            height: target_h,
            rgba,
            metrics,
        })
    }

    pub fn virtual_rtt_rgba(&self, rtt_id: u32) -> Option<&[u8]> {
        self.virtual_rtt_rgba
            .get(resolve_virtual_rtt_slot(rtt_id))
            .filter(|v| !v.is_empty())
            .map(Vec::as_slice)
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_saturn_vdp1_pass(
    gpu: &mut WgpuGpuState,
    active_rt_id: u32,
    target_w: u16,
    target_h: u16,
    clear_color_enabled: bool,
    clear_color: wgpu::Color,
    clear_depth_enabled: bool,
    clear_depth: f32,
    draws: &[SaturnRecordedDraw],
) {
    // Pre-ensure pipelines and any referenced RTT textures before taking shared borrows.
    for d in draws {
        gpu.saturn_vdp1.ensure_pipeline(&gpu.device, d.pipeline_key);
        if let Some(rtt_idx) = d.rtt_saturn_idx {
            if let Some(targets) = gpu.saturn_vdp1.targets.as_mut() {
                targets.ensure_rtt(&gpu.device, &gpu.queue, rtt_idx);
            }
        }
    }
    let active_rtt_idx = if active_rt_id >= 1 {
        let idx = resolve_saturn_rtt_index(active_rt_id);
        if let Some(targets) = gpu.saturn_vdp1.targets.as_mut() {
            targets.ensure_rtt(&gpu.device, &gpu.queue, idx);
        }
        Some(idx)
    } else {
        None
    };

    let Some(targets) = gpu.saturn_vdp1.targets.as_ref() else {
        return;
    };

    let mut draw_bgs: Vec<wgpu::BindGroup> = Vec::with_capacity(draws.len());
    for d in draws {
        let tex_view: &wgpu::TextureView = if let Some(rtt_idx) = d.rtt_saturn_idx {
            targets.rtt_textures[rtt_idx]
                .as_ref()
                .map(|(_, v)| v)
                .unwrap_or(&gpu.default_white_view)
        } else if let Some(hash) = d.tex_hash {
            gpu.tex_cache_3d
                .get(&hash)
                .map(|c| &c.view)
                .unwrap_or(&gpu.default_white_view)
        } else {
            &gpu.default_white_view
        };
        draw_bgs.push(gpu.saturn_vdp1.create_main_bind_group(
            &gpu.device,
            d.linear_filter,
            tex_view,
        ));
    }

    let dest_view: &wgpu::TextureView = if let Some(idx) = active_rtt_idx {
        targets.rtt_textures[idx]
            .as_ref()
            .map(|(_, v)| v)
            .unwrap_or(&targets.color_view)
    } else {
        &targets.color_view
    };

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wmul-saturn-vdp1-enc"),
        });
    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("wmul-saturn-vdp1-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dest_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if clear_color_enabled {
                        wgpu::LoadOp::Clear(clear_color)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: if clear_depth_enabled {
                        wgpu::LoadOp::Clear(clear_depth)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        for (d, bg) in draws.iter().zip(draw_bgs.iter()) {
            let Some(pipeline) = gpu.saturn_vdp1.pipeline_cache.get(&d.pipeline_key) else {
                continue;
            };
            if let Some([sx, sy, sw, sh]) = d.scissor {
                let sx = sx.min(target_w as u32);
                let sy = sy.min(target_h as u32);
                let sw = sw.min((target_w as u32).saturating_sub(sx));
                let sh = sh.min((target_h as u32).saturating_sub(sy));
                if sw == 0 || sh == 0 {
                    continue;
                }
                rpass.set_scissor_rect(sx, sy, sw, sh);
            } else {
                rpass.set_scissor_rect(0, 0, target_w as u32, target_h as u32);
            }
            if let Some([x, y, w, h, zmin, zmax]) = d.viewport {
                let x = x.clamp(0.0, (target_w as f32 - 1.0).max(0.0));
                let y = y.clamp(0.0, (target_h as f32 - 1.0).max(0.0));
                let w = w.clamp(1.0, (target_w as f32 - x).max(1.0));
                let h = h.clamp(1.0, (target_h as f32 - y).max(1.0));
                rpass.set_viewport(x, y, w, h, zmin, zmax);
            } else {
                rpass.set_viewport(0.0, 0.0, target_w as f32, target_h as f32, 0.0, 1.0);
            }

            rpass.set_pipeline(pipeline);
            rpass.set_bind_group(0, bg, &[d.slot0_offset]);
            rpass.set_vertex_buffer(
                0,
                gpu.saturn_vdp1
                    .vbo
                    .slice(d.vbo_offset..d.vbo_offset + d.vbo_len),
            );
            if d.is_indexed {
                rpass.set_index_buffer(
                    gpu.saturn_vdp1
                        .ibo
                        .slice(d.ibo_offset..d.ibo_offset + d.ibo_len),
                    d.index_format,
                );
                rpass.draw_indexed(d.first..d.first + d.count, d.base_vertex, 0..1);
            } else {
                rpass.draw(d.first..d.first + d.count, 0..1);
            }
        }
    }
    gpu.queue.submit(Some(encoder.finish()));
}

#[allow(clippy::too_many_arguments)]
fn submit_dc_pvr2_pass(
    gpu: &mut WgpuGpuState,
    active_rt_id: u32,
    target_w: u16,
    target_h: u16,
    clear_color_enabled: bool,
    clear_color: wgpu::Color,
    clear_depth_enabled: bool,
    clear_depth: f32,
    resolve_slot0_offset: u32,
    resolve_slot1_offset: u32,
    draws: &[DcRecordedDraw],
) {
    // Pre-ensure all pipelines, samplers, and RTT target textures before taking shared borrows.
    for d in draws {
        gpu.dc_pvr2.ensure_pipeline(&gpu.device, d.pipeline_key);
        gpu.dc_pvr2.ensure_sampler(&gpu.device, d.sampler_key);
    }
    let active_rtt_dc_idx = if active_rt_id >= 1 {
        let idx = resolve_dc_rtt_index(active_rt_id);
        if let Some(targets) = gpu.dc_pvr2.targets.as_mut() {
            targets.ensure_rtt(&gpu.device, &gpu.queue, idx);
        }
        Some(idx)
    } else {
        None
    };

    let Some(targets) = gpu.dc_pvr2.targets.as_ref() else {
        return;
    };

    // Build per-draw main bind groups (`@group(0)`) and the resolve pass bind group.
    let mut draw_bgs: Vec<wgpu::BindGroup> = Vec::with_capacity(draws.len());
    for d in draws {
        let tex_view: &wgpu::TextureView = if let Some(rtt_idx) = d.rtt_dc_idx {
            targets.rtt_textures[rtt_idx]
                .as_ref()
                .map(|(_, v)| v)
                .unwrap_or(&gpu.default_white_view)
        } else if let Some(hash) = d.tex_hash {
            gpu.tex_cache_3d
                .get(&hash)
                .map(|c| &c.view)
                .unwrap_or(&gpu.default_white_view)
        } else {
            &gpu.default_white_view
        };
        let sampler = gpu
            .dc_pvr2
            .samplers
            .get(&d.sampler_key)
            .unwrap_or(&gpu.sampler_nearest);
        draw_bgs.push(
            gpu.dc_pvr2
                .create_main_bind_group(&gpu.device, sampler, tex_view),
        );
    }

    let resolve_bg = gpu.dc_pvr2.create_main_bind_group(
        &gpu.device,
        &gpu.sampler_nearest,
        &targets.opaque_color_view,
    );

    let (dest_tex, dest_view): (&wgpu::Texture, &wgpu::TextureView) =
        if let Some(idx) = active_rtt_dc_idx {
            targets.rtt_textures[idx]
                .as_ref()
                .map(|(t, v)| (t, v))
                .unwrap_or((&targets.color_tex, &targets.color_view))
        } else {
            (&targets.color_tex, &targets.color_view)
        };

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wmul-dc-pvr2-enc"),
        });

    // Reset per-pass OIT linked-list allocator counter `[0, oit_max_nodes]`.
    encoder.copy_buffer_to_buffer(
        &targets.oit_counter_reset_buf,
        0,
        &targets.oit_counter_buf,
        0,
        8,
    );

    // Sync storage-backed `opaque_depth_buf` whenever hardware depth buffer is cleared.
    if clear_depth_enabled {
        if clear_depth == 0.0 {
            encoder.clear_buffer(&targets.opaque_depth_buf, 0, None);
        } else {
            let px_count = (target_w as usize).saturating_mul(target_h as usize).max(1);
            let fill = vec![clear_depth.to_bits(); px_count];
            gpu.queue
                .write_buffer(&targets.opaque_depth_buf, 0, bytemuck::cast_slice(&fill));
        }
    }

    // When preserving prior target contents (`Load`), copy resolved dest into `opaque_color_tex`.
    if !clear_color_enabled {
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: dest_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &targets.opaque_color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: target_w as u32,
                height: target_h as u32,
                depth_or_array_layers: 1,
            },
        );
    }

    // 1. Primary Geometry / Punch-Through / Modifier Volume / OIT Accumulation Pass(es).
    // Split on transitions between depth-writing passes (`Opaque`/`PunchThrough`/`Blend`) and
    // depth-reading storage passes (`ModVol`/`Oit`) so GPU storage writes to `opaque_depth` and
    // `mv_mask` are barrier-visible across Metal, Vulkan, and DX12.
    let mut subpasses: Vec<std::ops::Range<usize>> = Vec::new();
    if draws.is_empty() {
        subpasses.push(0..0);
    } else {
        let mut start = 0usize;
        let is_reader = |k: DcPassKind| matches!(k, DcPassKind::ModVol | DcPassKind::Oit);
        let mut cur_reader = is_reader(draws[0].pipeline_key.pass_kind);
        for (i, d) in draws.iter().enumerate().skip(1) {
            let r = is_reader(d.pipeline_key.pass_kind);
            if r != cur_reader {
                subpasses.push(start..i);
                start = i;
                cur_reader = r;
            }
        }
        subpasses.push(start..draws.len());
    }

    for (sp_idx, range) in subpasses.into_iter().enumerate() {
        let do_clear_color = sp_idx == 0 && clear_color_enabled;
        let do_clear_depth = sp_idx == 0 && clear_depth_enabled;
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("wmul-dc-pvr2-draw-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.opaque_color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if do_clear_color {
                        wgpu::LoadOp::Clear(clear_color)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: if do_clear_depth {
                        wgpu::LoadOp::Clear(clear_depth)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        for idx in range {
            let d = &draws[idx];
            let bg = &draw_bgs[idx];
            let Some(pipeline) = gpu.dc_pvr2.pipeline_cache.get(&d.pipeline_key) else {
                continue;
            };
            if let Some([sx, sy, sw, sh]) = d.scissor {
                let sx = sx.min(target_w as u32);
                let sy = sy.min(target_h as u32);
                let sw = sw.min((target_w as u32).saturating_sub(sx));
                let sh = sh.min((target_h as u32).saturating_sub(sy));
                if sw == 0 || sh == 0 {
                    continue;
                }
                rpass.set_scissor_rect(sx, sy, sw, sh);
            } else {
                rpass.set_scissor_rect(0, 0, target_w as u32, target_h as u32);
            }
            if let Some([x, y, w, h, zmin, zmax]) = d.viewport {
                let x = x.clamp(0.0, (target_w as f32 - 1.0).max(0.0));
                let y = y.clamp(0.0, (target_h as f32 - 1.0).max(0.0));
                let w = w.clamp(1.0, (target_w as f32 - x).max(1.0));
                let h = h.clamp(1.0, (target_h as f32 - y).max(1.0));
                rpass.set_viewport(x, y, w, h, zmin, zmax);
            } else {
                rpass.set_viewport(0.0, 0.0, target_w as f32, target_h as f32, 0.0, 1.0);
            }

            rpass.set_pipeline(pipeline);
            rpass.set_bind_group(0, bg, &[d.slot0_offset, d.slot1_offset]);
            rpass.set_bind_group(1, &targets.oit_bg, &[]);
            rpass.set_vertex_buffer(
                0,
                gpu.dc_pvr2
                    .vbo
                    .slice(d.vbo_offset..d.vbo_offset + d.vbo_len),
            );
            if d.is_indexed {
                rpass.set_index_buffer(
                    gpu.dc_pvr2
                        .ibo
                        .slice(d.ibo_offset..d.ibo_offset + d.ibo_len),
                    d.index_format,
                );
                rpass.draw_indexed(d.first..d.first + d.count, d.base_vertex, 0..1);
            } else {
                rpass.draw(d.first..d.first + d.count, 0..1);
            }
        }
    }

    // 2. Fullscreen Per-Pixel OIT Back-to-Front Depth-Sort + 2-Volume Modifier Shadow Resolve Pass
    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("wmul-dc-pvr2-resolve-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dest_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(&gpu.dc_pvr2.resolve_pipeline);
        rpass.set_bind_group(0, &resolve_bg, &[resolve_slot0_offset, resolve_slot1_offset]);
        rpass.set_bind_group(1, &targets.oit_bg, &[]);
        rpass.set_viewport(0.0, 0.0, target_w as f32, target_h as f32, 0.0, 1.0);
        rpass.draw(0..3, 0..1);
    }

    gpu.queue.submit(Some(encoder.finish()));
}

struct N64RecordedHleDraw {
    is_strip: bool,
    tex_hash: Option<u64>,
    rtt_slot: Option<usize>,
    slot0: [u8; N64_RDP_UNIFORM_SLOT0_BYTES],
    vertices: Vec<u8>,
    indices: Option<Vec<u8>>,
    index_format: wgpu::IndexFormat,
    first: u32,
    count: u32,
    base_vertex: i32,
    viewport: Option<[f32; 6]>,
    scissor: Option<[u32; 4]>,
}

#[allow(clippy::too_many_arguments)]
fn submit_n64_hle_pass(
    gpu: &mut WgpuGpuState,
    active_rt_id: u32,
    target_w: u16,
    target_h: u16,
    clear_color_enabled: bool,
    clear_color: wgpu::Color,
    clear_depth_enabled: bool,
    clear_depth: f32,
    draws: &[N64RecordedHleDraw],
) {
    // Pre-ensure all N64 samplers before taking immutable texture/view borrows.
    let mut sampler_keys: Vec<u16> = Vec::with_capacity(draws.len());
    for d in draws {
        let slot0_flags = (f32::from_bits(u32::from_le_bytes([
            d.slot0[88],
            d.slot0[89],
            d.slot0[90],
            d.slot0[91],
        ])) + 0.5)
            .floor()
            .max(0.0) as u16;
        let tex_flags = d
            .tex_hash
            .and_then(|h| gpu.tex_cache_3d.get(&h).map(|c| c.flags))
            .unwrap_or(slot0_flags);
        let key = (tex_flags | (slot0_flags & (N64_TEX_FLAG_BILINEAR as u16))) & 0x3F;
        gpu.ensure_n64_sampler(key);
        sampler_keys.push(key);
    }

    let active_rtt_slot = if active_rt_id >= 1 {
        Some(resolve_virtual_rtt_slot(active_rt_id))
    } else {
        None
    };

    let Some((_, _, _, ref primary_color_view, _, ref depth_view)) = gpu.target_3d else {
        return;
    };
    let color_view: &wgpu::TextureView = if let Some(slot) = active_rtt_slot {
        gpu.rtt_textures
            .get(slot)
            .and_then(|opt| opt.as_ref())
            .map(|(_, _, _, v)| v)
            .unwrap_or(primary_color_view)
    } else {
        primary_color_view
    };

    struct PreparedN64Draw {
        is_strip: bool,
        vb: wgpu::Buffer,
        ib: Option<wgpu::Buffer>,
        _u0: wgpu::Buffer,
        index_format: wgpu::IndexFormat,
        bg: wgpu::BindGroup,
        first: u32,
        count: u32,
        base_vertex: i32,
        viewport: Option<[f32; 6]>,
        scissor: Option<[u32; 4]>,
    }

    let mut prepared = Vec::with_capacity(draws.len());
    for (d, &smp_key) in draws.iter().zip(sampler_keys.iter()) {
        if d.vertices.len() < N64_RDP_VERTEX_STRIDE as usize {
            continue;
        }
        let vb = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-n64-vb"),
            size: ((d.vertices.len() + 3) & !3) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&vb, 0, &d.vertices);

        let ib = d.indices.as_ref().map(|idx_bytes| {
            let padded_len = ((idx_bytes.len() + 3) & !3).max(4);
            let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wmul-n64-ib"),
                size: padded_len as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut tmp = idx_bytes.clone();
            tmp.resize(padded_len, 0);
            gpu.queue.write_buffer(&buf, 0, &tmp);
            buf
        });

        let u0 = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-n64-draw-u0"),
            size: N64_RDP_UNIFORM_SLOT0_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&u0, 0, &d.slot0);

        let tex_view: &wgpu::TextureView = if let Some(slot) = d.rtt_slot {
            // Avoid sampling the active render target attachment simultaneously.
            if active_rtt_slot == Some(slot) {
                &gpu.default_white_view
            } else {
                gpu.rtt_textures
                    .get(slot)
                    .and_then(|opt| opt.as_ref())
                    .map(|(_, _, _, v)| v)
                    .unwrap_or(&gpu.default_white_view)
            }
        } else if let Some(hash) = d.tex_hash {
            gpu.tex_cache_3d
                .get(&hash)
                .map(|c| &c.view)
                .unwrap_or(&gpu.default_white_view)
        } else {
            &gpu.default_white_view
        };

        let sampler = gpu
            .n64_samplers
            .get(&smp_key)
            .unwrap_or(&gpu.sampler_nearest);

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wmul-n64-hle-bg"),
            layout: &gpu.bgl_n64_hle,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u0.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(tex_view),
                },
            ],
        });

        prepared.push(PreparedN64Draw {
            is_strip: d.is_strip,
            vb,
            ib,
            _u0: u0,
            index_format: d.index_format,
            bg,
            first: d.first,
            count: d.count,
            base_vertex: d.base_vertex,
            viewport: d.viewport,
            scissor: d.scissor,
        });
    }

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wmul-n64-hle-enc"),
        });
    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("wmul-n64-hle-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if clear_color_enabled {
                        wgpu::LoadOp::Clear(clear_color)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: if clear_depth_enabled {
                        wgpu::LoadOp::Clear(clear_depth)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        for pd in &prepared {
            let pipeline = if pd.is_strip {
                &gpu.pipeline_n64_strip
            } else {
                &gpu.pipeline_n64_list
            };
            rpass.set_pipeline(pipeline);
            rpass.set_bind_group(0, &pd.bg, &[]);
            rpass.set_vertex_buffer(0, pd.vb.slice(..));
            if let Some([x, y, w, h, zmin, zmax]) = pd.viewport {
                let x = x.clamp(0.0, target_w as f32 - 1.0);
                let y = y.clamp(0.0, target_h as f32 - 1.0);
                let w = w.clamp(1.0, (target_w as f32 - x).max(1.0));
                let h = h.clamp(1.0, (target_h as f32 - y).max(1.0));
                rpass.set_viewport(x, y, w, h, zmin, zmax);
            }
            if let Some([sx, sy, sw, sh]) = pd.scissor {
                let sx = sx.min(target_w as u32);
                let sy = sy.min(target_h as u32);
                let sw = sw.min((target_w as u32).saturating_sub(sx));
                let sh = sh.min((target_h as u32).saturating_sub(sy));
                if sw > 0 && sh > 0 {
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                }
            }
            if let Some(ref ib) = pd.ib {
                rpass.set_index_buffer(ib.slice(..), pd.index_format);
                rpass.draw_indexed(pd.first..pd.first + pd.count, pd.base_vertex, 0..1);
            } else {
                rpass.draw(pd.first..pd.first + pd.count, 0..1);
            }
        }
    }
    gpu.queue.submit(Some(encoder.finish()));
}

struct RecordedDraw {
    pipeline: ShaderPipelineId,
    is_strip: bool,
    tex_hash: Option<u64>,
    rtt_slot: Option<usize>,
    vertices: Vec<u8>,
    indices: Option<Vec<u8>>,
    index_format: wgpu::IndexFormat,
    first: u32,
    count: u32,
    base_vertex: i32,
    viewport: Option<[f32; 6]>,
    scissor: Option<[u32; 4]>,
}

#[allow(clippy::too_many_arguments)]
fn submit_wgp1_pass(
    gpu: &WgpuGpuState,
    target_w: u16,
    target_h: u16,
    clear_color_enabled: bool,
    clear_color: wgpu::Color,
    clear_depth_enabled: bool,
    clear_depth: f32,
    draws: &[RecordedDraw],
) {
    let Some((_, _, _, ref color_view, _, ref depth_view)) = gpu.target_3d else {
        return;
    };

    // Pre-allocate per-draw buffers & bind groups so they outlive the render pass borrow.
    struct PreparedDraw {
        pipeline_kind: ShaderPipelineId,
        is_strip: bool,
        vb: wgpu::Buffer,
        ib: Option<wgpu::Buffer>,
        index_format: wgpu::IndexFormat,
        bg: wgpu::BindGroup,
        first: u32,
        count: u32,
        base_vertex: i32,
        viewport: Option<[f32; 6]>,
        scissor: Option<[u32; 4]>,
    }

    let mut prepared = Vec::with_capacity(draws.len());
    for d in draws {
        let min_stride = match d.pipeline {
            ShaderPipelineId::PspGu => 64usize,
            _ => 48usize,
        };
        if d.vertices.len() < min_stride {
            continue;
        }
        let vb = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wmul-3d-vb"),
            size: ((d.vertices.len() + 3) & !3) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&vb, 0, &d.vertices);

        let ib = d.indices.as_ref().map(|idx_bytes| {
            let padded_len = ((idx_bytes.len() + 3) & !3).max(4);
            let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wmul-3d-ib"),
                size: padded_len as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut tmp = idx_bytes.clone();
            tmp.resize(padded_len, 0);
            gpu.queue.write_buffer(&buf, 0, &tmp);
            buf
        });

        let tex_view: &wgpu::TextureView = if let Some(slot) = d.rtt_slot {
            gpu.rtt_textures
                .get(slot)
                .and_then(|opt| opt.as_ref())
                .map(|(_, _, _, v)| v)
                .unwrap_or(&gpu.default_white_view)
        } else if let Some(hash) = d.tex_hash {
            gpu.tex_cache_3d
                .get(&hash)
                .map(|c| &c.view)
                .unwrap_or(&gpu.default_white_view)
        } else {
            &gpu.default_white_view
        };

        let bg = match d.pipeline {
            ShaderPipelineId::Nds3d | ShaderPipelineId::Present2D => {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wmul-nds-bg"),
                    layout: &gpu.bgl_nds,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gpu.nds_u0.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: gpu.nds_u1.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&gpu.sampler_nearest),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(tex_view),
                        },
                    ],
                })
            }
            ShaderPipelineId::PspGu => gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wmul-psp-bg"),
                layout: &gpu.bgl_psp,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu.psp_u0.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&gpu.sampler_linear),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(tex_view),
                    },
                ],
            }),
            ShaderPipelineId::Psx3d => gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wmul-psx-bg"),
                layout: &gpu.bgl_psx,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu.psx_u0.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&gpu.sampler_nearest),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(tex_view),
                    },
                ],
            }),
            ShaderPipelineId::N64Rdp | ShaderPipelineId::DcPvr2 | ShaderPipelineId::SaturnVdp1 => {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wmul-n64-bg"),
                    layout: &gpu.bgl_n64_hle,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gpu.n64_u0.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&gpu.sampler_nearest),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(tex_view),
                        },
                    ],
                })
            }
        };

        prepared.push(PreparedDraw {
            pipeline_kind: d.pipeline,
            is_strip: d.is_strip,
            vb,
            ib,
            index_format: d.index_format,
            bg,
            first: d.first,
            count: d.count,
            base_vertex: d.base_vertex,
            viewport: d.viewport,
            scissor: d.scissor,
        });
    }

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wmul-3d-enc"),
        });
    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("wmul-3d-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if clear_color_enabled {
                        wgpu::LoadOp::Clear(clear_color)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: if clear_depth_enabled {
                        wgpu::LoadOp::Clear(clear_depth)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        for pd in &prepared {
            let pipeline = match (pd.pipeline_kind, pd.is_strip) {
                (ShaderPipelineId::PspGu, false) => &gpu.pipeline_psp_list,
                (ShaderPipelineId::PspGu, true) => &gpu.pipeline_psp_strip,
                (ShaderPipelineId::Psx3d, false) => &gpu.pipeline_psx_list,
                (ShaderPipelineId::Psx3d, true) => &gpu.pipeline_psx_strip,
                (ShaderPipelineId::N64Rdp, false) => &gpu.pipeline_n64_list,
                (ShaderPipelineId::N64Rdp, true) => &gpu.pipeline_n64_strip,
                (_, false) => &gpu.pipeline_nds_list,
                (_, true) => &gpu.pipeline_nds_strip,
            };
            rpass.set_pipeline(pipeline);
            rpass.set_bind_group(0, &pd.bg, &[]);
            rpass.set_vertex_buffer(0, pd.vb.slice(..));
            if let Some([x, y, w, h, zmin, zmax]) = pd.viewport {
                let x = x.clamp(0.0, target_w as f32 - 1.0);
                let y = y.clamp(0.0, target_h as f32 - 1.0);
                let w = w.clamp(1.0, (target_w as f32 - x).max(1.0));
                let h = h.clamp(1.0, (target_h as f32 - y).max(1.0));
                rpass.set_viewport(x, y, w, h, zmin, zmax);
            }
            if let Some([sx, sy, sw, sh]) = pd.scissor {
                let sx = sx.min(target_w as u32);
                let sy = sy.min(target_h as u32);
                let sw = sw.min((target_w as u32).saturating_sub(sx));
                let sh = sh.min((target_h as u32).saturating_sub(sy));
                if sw > 0 && sh > 0 {
                    rpass.set_scissor_rect(sx, sy, sw, sh);
                }
            }
            if let Some(ref ib) = pd.ib {
                rpass.set_index_buffer(ib.slice(..), pd.index_format);
                rpass.draw_indexed(pd.first..pd.first + pd.count, pd.base_vertex, 0..1);
            } else {
                rpass.draw(pd.first..pd.first + pd.count, 0..1);
            }
        }
    }
    gpu.queue.submit(Some(encoder.finish()));
}

fn validate_wgsl_fallback(src: &str) -> Result<(), &'static str> {
    if !src.contains("@vertex") || !src.contains("@fragment") || !src.contains("fn fs_main") {
        return Err("missing required @vertex / @fragment fn fs_main entry points");
    }
    if src.contains("!!!") || !src.contains("return ") {
        return Err("invalid WGSL fragment body syntax");
    }
    let mut brace_depth = 0i32;
    let mut paren_depth = 0i32;
    for ch in src.chars() {
        match ch {
            '{' => brace_depth += 1,
            '}' => {
                brace_depth -= 1;
                if brace_depth < 0 {
                    return Err("unbalanced closing '}'");
                }
            }
            '(' => paren_depth += 1,
            ')' => {
                paren_depth -= 1;
                if paren_depth < 0 {
                    return Err("unbalanced closing ')'");
                }
            }
            _ => {}
        }
    }
    if brace_depth != 0 || paren_depth != 0 {
        return Err("unbalanced delimiters in WGSL source");
    }
    // Verify the fragment function body contains only well-formed semicolon-terminated statements.
    if let Some(fs_idx) = src.find("fn fs_main") {
        let tail = &src[fs_idx..];
        if let Some(open) = tail.find('{') {
            if let Some(close) = tail[open + 1..].rfind('}') {
                let body = tail[open + 1..open + 1 + close].trim();
                if body.is_empty() || !body.ends_with(';') {
                    return Err("fragment body statement must end with ';'");
                }
            }
        }
    }
    Ok(())
}

fn software_render_2d(
    src_w: u16,
    src_h: u16,
    src_rgba: &[u8],
    out_w: u16,
    out_h: u16,
    shader: BuiltInPostShader,
    params: [f32; 4],
) -> Vec<u8> {
    if src_w == out_w && src_h == out_h && shader == BuiltInPostShader::NearestInteger {
        return src_rgba.to_vec();
    }
    let mut out = vec![0u8; out_w as usize * out_h as usize * 4];
    let scan_strength = if shader == BuiltInPostShader::LightweightCrt {
        params[1].clamp(0.0, 0.75)
    } else {
        0.0
    };
    for y in 0..out_h as usize {
        let sy = (y * src_h as usize / out_h as usize).min(src_h as usize - 1);
        let scan_mul = if scan_strength > 0.0 && (y & 1) == 1 {
            1.0 - scan_strength * 0.5
        } else {
            1.0
        };
        for x in 0..out_w as usize {
            let sx = (x * src_w as usize / out_w as usize).min(src_w as usize - 1);
            let s_off = (sy * src_w as usize + sx) * 4;
            let d_off = (y * out_w as usize + x) * 4;
            out[d_off] = (src_rgba[s_off] as f32 * scan_mul).clamp(0.0, 255.0) as u8;
            out[d_off + 1] = (src_rgba[s_off + 1] as f32 * scan_mul).clamp(0.0, 255.0) as u8;
            out[d_off + 2] = (src_rgba[s_off + 2] as f32 * scan_mul).clamp(0.0, 255.0) as u8;
            out[d_off + 3] = 255;
        }
    }
    out
}

fn software_rasterize_triangles(
    rgba: &mut [u8],
    w: u16,
    h: u16,
    vertices: &[u8],
    stride: usize,
    first: usize,
    count: usize,
) {
    let read_f32 = |base: usize| -> f32 {
        f32::from_bits(u32::from_le_bytes([
            vertices[base],
            vertices[base + 1],
            vertices[base + 2],
            vertices[base + 3],
        ]))
    };

    let tris = count / 3;
    for t in 0..tris {
        let base_idx = first + t * 3;
        if (base_idx + 3) * stride > vertices.len() {
            break;
        }
        let mut pts = [(0.0f32, 0.0f32); 3];
        let mut color = [255u8; 4];
        for (k, pt) in pts.iter_mut().enumerate() {
            let off = (base_idx + k) * stride;
            let cx = read_f32(off);
            let cy = read_f32(off + 4);
            let cw = read_f32(off + 12);
            let inv_w = if cw.abs() < 1e-5 { 1.0 } else { 1.0 / cw };
            let ndc_x = cx * inv_w;
            let ndc_y = cy * inv_w;
            *pt = (
                (ndc_x * 0.5 + 0.5) * w as f32,
                (0.5 - ndc_y * 0.5) * h as f32,
            );
            if k == 0 {
                color[0] = (read_f32(off + 16).clamp(0.0, 1.0) * 255.0) as u8;
                color[1] = (read_f32(off + 20).clamp(0.0, 1.0) * 255.0) as u8;
                color[2] = (read_f32(off + 24).clamp(0.0, 1.0) * 255.0) as u8;
                color[3] = (read_f32(off + 28).clamp(0.0, 1.0) * 255.0) as u8;
            }
        }
        let min_x = pts[0].0.min(pts[1].0).min(pts[2].0).floor().max(0.0) as usize;
        let max_x = pts[0]
            .0
            .max(pts[1].0)
            .max(pts[2].0)
            .ceil()
            .min(w as f32 - 1.0) as usize;
        let min_y = pts[0].1.min(pts[1].1).min(pts[2].1).floor().max(0.0) as usize;
        let max_y = pts[0]
            .1
            .max(pts[1].1)
            .max(pts[2].1)
            .ceil()
            .min(h as f32 - 1.0) as usize;

        let edge = |a: (f32, f32), b: (f32, f32), p: (f32, f32)| {
            (p.0 - a.0) * (b.1 - a.1) - (p.1 - a.1) * (b.0 - a.0)
        };
        let area = edge(pts[0], pts[1], pts[2]);
        if area.abs() < 1e-4 {
            continue;
        }
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let p = (x as f32 + 0.5, y as f32 + 0.5);
                let e0 = edge(pts[0], pts[1], p);
                let e1 = edge(pts[1], pts[2], p);
                let e2 = edge(pts[2], pts[0], p);
                let inside = if area > 0.0 {
                    e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0
                } else {
                    e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0
                };
                if inside {
                    let off = (y * w as usize + x) * 4;
                    rgba[off..off + 4].copy_from_slice(&color);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::GpuCommandBuffer;

    #[test]
    fn host_wgpu_renderer_2d_shaders_and_invalid_custom_fallback() {
        let mut renderer = HostWgpuRenderer::new();
        eprintln!(
            "[renderer-wgpu] Detected host GPU backend: {:?} ({})",
            renderer.backend_kind(),
            renderer.adapter_name()
        );

        let w = 64u16;
        let h = 48u16;
        let mut src = vec![0u8; w as usize * h as usize * 4];
        for px in src.chunks_exact_mut(4) {
            px.copy_from_slice(&[0x20, 0x80, 0xE0, 0xFF]);
        }

        // Render with Nearest Integer
        let out = renderer
            .render_2d(w, h, PixelFormat::Rgba8888, &src, w, h, 1)
            .unwrap();
        assert_eq!(out.width, w);
        assert_eq!(out.height, h);
        assert_eq!(out.rgba.len(), src.len());
        // Center pixel matches solid input closely.
        let mid = ((h as usize / 2) * w as usize + (w as usize / 2)) * 4;
        assert!((out.rgba[mid] as i16 - 0x20).abs() <= 2);
        assert!((out.rgba[mid + 1] as i16 - 0x80).abs() <= 2);
        assert!((out.rgba[mid + 2] as i16 - 0xE0).abs() <= 2);

        // Render with Lightweight CRT and LCD Dot Grid
        assert!(renderer
            .set_built_in_shader(BuiltInPostShader::LightweightCrt, None)
            .ok);
        let crt = renderer
            .render_2d(w, h, PixelFormat::Rgba8888, &src, w * 2, h * 2, 2)
            .unwrap();
        assert_eq!(crt.rgba.len(), (w * 2) as usize * (h * 2) as usize * 4);

        assert!(renderer
            .set_built_in_shader(BuiltInPostShader::LcdDotGrid, None)
            .ok);
        let lcd = renderer
            .render_2d(w, h, PixelFormat::Rgba8888, &src, w, h, 3)
            .unwrap();
        assert_eq!(lcd.rgba.len(), src.len());

        // Valid custom .wshader.json compiles cleanly.
        let valid_custom = serde_json::json!({
            "name": "Invert Test",
            "version": 1,
            "wgsl": "@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> { let c = textureSample(u_tex, u_sampler, in.uv).rgb; return vec4<f32>(vec3<f32>(1.0) - c, 1.0); }",
            "params": [1.0, 0.0, 0.0, 0.0]
        })
        .to_string();
        let ok_res = renderer.set_custom_shader_json(&valid_custom);
        assert!(ok_res.ok, "valid custom shader failed: {:?}", ok_res.warning);
        assert!(!ok_res.fell_back_to_nearest);
        let inv = renderer
            .render_2d(w, h, PixelFormat::Rgba8888, &src, w, h, 4)
            .unwrap();
        assert_eq!(inv.rgba.len(), src.len());

        // Invalid custom .wshader.json MUST fall back cleanly to Nearest Integer.
        let broken_custom = serde_json::json!({
            "name": "Broken WGSL",
            "version": 1,
            "wgsl": "@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> { this is not valid wgsl !!! }"
        })
        .to_string();
        let fail_res = renderer.set_custom_shader_json(&broken_custom);
        assert!(!fail_res.ok);
        assert!(fail_res.fell_back_to_nearest);
        assert_eq!(renderer.active_shader_name(), "Nearest Integer");
        let after_fallback = renderer
            .render_2d(w, h, PixelFormat::Rgba8888, &src, w, h, 5)
            .unwrap();
        assert_eq!(after_fallback.rgba.len(), src.len());
    }

    #[test]
    fn host_wgpu_renderer_executes_wgp1_3d_stream_and_rtt() {
        let mut renderer = HostWgpuRenderer::new();
        let mut cmd = GpuCommandBuffer::with_capacity(1024);

        // Build a bright green fullscreen triangle using NDS 48-byte vertex layout.
        let mut verts = Vec::new();
        let push_v = |buf: &mut Vec<u8>, x: f32, y: f32| {
            for f in [
                x, y, 0.0, 1.0, // clip_pos
                0.0, 1.0, 0.25, 1.0, // color (bright green)
                0.0, 0.0, // uv
                0.0, 100.0, // attr (untextured, modulate)
            ] {
                buf.extend_from_slice(&f.to_le_bytes());
            }
        };
        push_v(&mut verts, -1.0, -1.0);
        push_v(&mut verts, 3.0, -1.0);
        push_v(&mut verts, -1.0, 3.0);

        let mut u0 = [0u8; 64];
        u0[12..16].copy_from_slice(&1u32.to_le_bytes()); // internal_scale = 1
        let u1 = [0u8; 640];

        // Clear to dark red (0xFF000040 -> R=0x40, G=0, B=0, A=0xFF), draw green triangle.
        cmd.push_begin_pass(0, 3, 0xFF00_0040, 1.0);
        cmd.push_bind_pipeline(ShaderPipelineId::Nds3d, 0);
        cmd.push_set_uniforms(0, &u0);
        cmd.push_set_uniforms(1, &u1);
        cmd.push_upload_vertices(48, 3, &verts);
        cmd.push_draw_arrays(3, 0, 3);
        cmd.push_end_pass();
        cmd.push_capture_virtual_rtt(0, 0, 0, 256, 192);

        let res = renderer.execute_wgp1(cmd.as_bytes(), 1).unwrap();
        assert_eq!(res.width, 256);
        assert_eq!(res.height, 192);
        assert_eq!(res.metrics.pass_count, 1);
        assert_eq!(res.metrics.draw_calls, 1);
        assert_eq!(res.metrics.rtt_captures, 1);
        assert!(renderer.virtual_rtt_rgba(0).is_some());

        // Center pixel should be green from the rasterized triangle!
        let mid = (96 * 256 + 128) * 4;
        assert!(
            res.rgba[mid + 1] > 200 && res.rgba[mid] < 20,
            "expected green 3D triangle at center, got {:?}",
            &res.rgba[mid..mid + 4]
        );
    }

    #[test]
    fn software_fallback_renderer_handles_2d_invalid_custom_and_wgp1_3d() {
        let mut sw = HostWgpuRenderer::new_software_fallback();
        assert_eq!(sw.backend_kind(), GpuBackendKind::SoftwareFallback);

        let src = vec![0x40u8; 32 * 32 * 4];
        let out = sw
            .render_2d(32, 32, PixelFormat::Rgba8888, &src, 64, 64, 1)
            .unwrap();
        assert_eq!(out.backend, GpuBackendKind::SoftwareFallback);
        assert_eq!(out.rgba.len(), 64 * 64 * 4);

        let broken = r#"{"name":"Bad","version":1,"wgsl":"@fragment fn fs_main() { !!! }"}"#;
        let res = sw.set_custom_shader_json(broken);
        assert!(!res.ok);
        assert!(res.fell_back_to_nearest);
        assert_eq!(sw.active_shader_name(), "Nearest Integer");

        let mut cmd = GpuCommandBuffer::with_capacity(256);
        cmd.push_begin_pass(0, 3, 0xFF22_4488, 1.0);
        cmd.push_bind_pipeline(ShaderPipelineId::Psx3d, 0);
        cmd.push_end_pass();
        cmd.push_capture_virtual_rtt(0, 0, 0, 320, 240);
        let r3d = sw.execute_wgp1(cmd.as_bytes(), 1).unwrap();
        assert_eq!(r3d.width, 320);
        assert_eq!(r3d.height, 240);
        assert_eq!(&r3d.rgba[0..4], &[0x88, 0x44, 0x22, 0xFF]);
    }

    // ------------------------------------------------------------------------
    // Phase 14 Nintendo 64 SHADER_N64_RDP (ShaderPipelineId::N64Rdp = 4) Tests
    // ------------------------------------------------------------------------

    fn push_n64_vtx(
        out: &mut Vec<u8>,
        pos: [f32; 4],
        color: [f32; 4],
        uv: [f32; 2],
        fog_z: [f32; 2],
    ) {
        for f in [
            pos[0], pos[1], pos[2], pos[3], color[0], color[1], color[2], color[3], uv[0], uv[1],
            fog_z[0], fog_z[1],
        ] {
            out.extend_from_slice(&f.to_bits().to_le_bytes());
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_n64_slot0(
        prim: [f32; 4],
        env: [f32; 4],
        fog: [f32; 4],
        blend: [f32; 4],
        combine_regs: [u32; 4],
        fb_w: u16,
        fb_h: u16,
        tex_flags: u32,
        vi_ctrl: u32,
    ) -> [u8; N64_RDP_UNIFORM_SLOT0_BYTES] {
        let mut out = [0u8; N64_RDP_UNIFORM_SLOT0_BYTES];
        let wf = |dst: &mut [u8], off: usize, v: [f32; 4]| {
            for (i, &f) in v.iter().enumerate() {
                dst[off + i * 4..off + i * 4 + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
        };
        wf(&mut out, 0, prim);
        wf(&mut out, 16, env);
        wf(&mut out, 32, fog);
        wf(&mut out, 48, blend);
        for (i, &u) in combine_regs.iter().enumerate() {
            out[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&u.to_le_bytes());
        }
        wf(
            &mut out,
            80,
            [fb_w as f32, fb_h as f32, tex_flags as f32, vi_ctrl as f32],
        );
        out
    }

    fn encode_rdp1_packet(
        fb_w: u32,
        fb_h: u32,
        fb_format_size: u32,
        flags: u32,
        cmds: &[(u32, u32)],
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(N64_RDP1_HEADER_BYTES + cmds.len() * 8);
        out.extend_from_slice(&crate::n64_rdp::N64_RDP1_MAGIC.to_le_bytes());
        out.extend_from_slice(&(cmds.len() as u32).to_le_bytes());
        out.extend_from_slice(&fb_w.to_le_bytes());
        out.extend_from_slice(&fb_h.to_le_bytes());
        out.extend_from_slice(&0x0010_0000u32.to_le_bytes()); // fb_origin
        out.extend_from_slice(&fb_format_size.to_le_bytes());
        out.extend_from_slice(&0x0020_0000u32.to_le_bytes()); // zb_origin
        out.extend_from_slice(&flags.to_le_bytes());
        for &(hi, lo) in cmds {
            out.extend_from_slice(&hi.to_le_bytes());
            out.extend_from_slice(&lo.to_le_bytes());
        }
        out
    }

    fn assert_rgba_parity(a: &[u8], b: &[u8], max_diff: i16, context: &str) {
        assert_eq!(a.len(), b.len(), "{context}: RGBA byte length mismatch");
        let mut worst = 0i16;
        let mut worst_idx = 0usize;
        for (i, (&ca, &cb)) in a.iter().zip(b.iter()).enumerate() {
            let d = (ca as i16 - cb as i16).abs();
            if d > worst {
                worst = d;
                worst_idx = i;
            }
        }
        assert!(
            worst <= max_diff,
            "{context}: max channel diff {worst} > {max_diff} at byte {worst_idx} ({} vs {})",
            a[worst_idx],
            b[worst_idx]
        );
    }

    #[test]
    fn n64_rdp_hle_draw_2cycle_combiner_textures_fog_and_scaling() {
        // 2-cycle combiner:
        //   Cycle 0 RGB: (TEX0 - 0) * PRIM + 0  (a=1, b=8, c=3, d=7)
        //   Cycle 1 RGB: (COMB - 0) * ENV  + 0  (a=0, b=8, c=5, d=7)
        //   Alpha (both): 1.0 (a=7, b=7, c=7, d=6)
        let combine_hi: u32 = (1 << 20) | (3 << 15) | (7 << 12) | (7 << 9) | 5;
        let combine_lo: u32 = (8 << 28)
            | (8 << 24)
            | (7 << 21)
            | (7 << 18)
            | (7 << 15)
            | (7 << 12)
            | (6 << 9)
            | (7 << 6)
            | (7 << 3)
            | 6;
        let other_hi: u32 = 1 << 20; // CycleType::TwoCycle (1)
        let other_lo: u32 = 0;

        // 2x2 RGBA8888 texture: solid (200, 100, 50, 255)
        let tex_rgba: [u8; 16] = [
            200, 100, 50, 255, 200, 100, 50, 255, 200, 100, 50, 255, 200, 100, 50, 255,
        ];
        let tex_hash: u64 = 0x6464_CAFE_1234_5678;
        let tex_flags: u32 = crate::n64_rdp::N64_TEX_FLAG_TEXTURED
            | N64_TEX_FLAG_CLAMP_S
            | N64_TEX_FLAG_CLAMP_T
            | crate::n64_rdp::N64_TEX_FLAG_FOG_ENABLE;

        // Two overlapping quads at different OpenGL clip Z values:
        //   Quad 0 (NEAR, z = -0.5 -> [0,1] depth 0.25): fog = 0.0 -> TEX0 * PRIM(1,1,1) * ENV(0.5, 1.0, 1.0) = (100, 100, 50)
        //   Quad 1 (FAR,  z = +0.5 -> [0,1] depth 0.75): covers entire screen with fog = 1.0 -> fog_color (0, 0, 200)
        let mut verts = Vec::new();
        // Quad 0: center box [-0.5, 0.5] x [-0.5, 0.5], z = -0.5 (in front!)
        for (x, y, u, v) in [
            (-0.5, 0.5, 0.0, 0.0),
            (0.5, 0.5, 1.0, 0.0),
            (0.5, -0.5, 1.0, 1.0),
            (-0.5, -0.5, 0.0, 1.0),
        ] {
            push_n64_vtx(&mut verts, [x, y, -0.5, 1.0], [1.0; 4], [u, v], [0.0, 0.0]);
        }
        // Quad 1: fullscreen [-1, 1] x [-1, 1], z = +0.5 (behind Quad 0!)
        for (x, y, u, v) in [
            (-1.0, 1.0, 0.0, 0.0),
            (1.0, 1.0, 1.0, 0.0),
            (1.0, -1.0, 1.0, 1.0),
            (-1.0, -1.0, 0.0, 1.0),
        ] {
            push_n64_vtx(&mut verts, [x, y, 0.5, 1.0], [1.0; 4], [u, v], [1.0, 0.0]);
        }
        let indices_u16: [u16; 12] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
        let mut idx_bytes = Vec::with_capacity(24);
        for i in indices_u16 {
            idx_bytes.extend_from_slice(&i.to_le_bytes());
        }

        let build_stream = |fb_w: u16, fb_h: u16| -> GpuCommandBuffer {
            let slot0 = pack_n64_slot0(
                [1.0, 1.0, 1.0, 1.0],
                [0.5, 1.0, 1.0, 1.0],
                [0.0, 0.0, 200.0 / 255.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
                [combine_hi, combine_lo, other_hi, other_lo],
                fb_w,
                fb_h,
                tex_flags,
                1 << 8,
            );
            let mut cmd = GpuCommandBuffer::with_capacity(2048);
            cmd.push_upload_texture(tex_hash, 2, 2, 0, (tex_flags & 0x3F) as u16, &tex_rgba);
            cmd.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
            cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, 0); // HLE mode (bit 0 = 0)
            cmd.push_set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
            cmd.push_set_scissor(0, 0, fb_w, fb_h);
            cmd.push_set_uniforms(0, &slot0);
            cmd.push_bind_texture(0, tex_hash);
            cmd.push_upload_vertices(N64_RDP_VERTEX_STRIDE as u16, 8, &verts);
            cmd.push_upload_indices(0, 12, &idx_bytes);
            cmd.push_draw_indexed(3, 6, 0, 0);
            cmd.push_draw_indexed(3, 6, 6, 0);
            cmd.push_end_pass();
            cmd
        };

        let stream_320 = build_stream(320, 240);
        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        // 1x native (320x240)
        let r_host_1x = host.execute_wgp1(stream_320.as_bytes(), 1).unwrap();
        let r_sw_1x = sw.execute_wgp1(stream_320.as_bytes(), 1).unwrap();
        assert!(!host.last_n64_compute_lle_dispatched());
        assert!(!sw.last_n64_compute_lle_dispatched());
        assert_eq!((r_host_1x.width, r_host_1x.height), (320, 240));
        assert_eq!((r_sw_1x.width, r_sw_1x.height), (320, 240));
        assert_eq!(r_host_1x.metrics.draw_calls, 2);
        assert_eq!(r_sw_1x.metrics.draw_calls, 2);

        // Center pixel: Quad 0 (near, no fog) => (100, 100, 50)
        let mid_1x = (120 * 320 + 160) * 4;
        for (label, res) in [("host", &r_host_1x), ("sw", &r_sw_1x)] {
            assert!(
                (res.rgba[mid_1x] as i16 - 100).abs() <= 2
                    && (res.rgba[mid_1x + 1] as i16 - 100).abs() <= 2
                    && (res.rgba[mid_1x + 2] as i16 - 50).abs() <= 2,
                "{label} 1x center mismatch: {:?}",
                &res.rgba[mid_1x..mid_1x + 4]
            );
            // Corner pixel (10, 10): Quad 1 (far, full fog) => (0, 0, 200)
            let corner = (10 * 320 + 10) * 4;
            assert!(
                res.rgba[corner] <= 2
                    && res.rgba[corner + 1] <= 2
                    && (res.rgba[corner + 2] as i16 - 200).abs() <= 2,
                "{label} 1x corner fog mismatch: {:?}",
                &res.rgba[corner..corner + 4]
            );
        }
        assert_rgba_parity(&r_host_1x.rgba, &r_sw_1x.rgba, 2, "N64 HLE 1x");

        // 2x scaling (640x480) + dynamic Slot 0 resolution (400x240 -> 800x480 at 2x)
        let r_host_2x = host.execute_wgp1(stream_320.as_bytes(), 2).unwrap();
        let r_sw_2x = sw.execute_wgp1(stream_320.as_bytes(), 2).unwrap();
        assert_eq!((r_host_2x.width, r_host_2x.height), (640, 480));
        assert_eq!((r_sw_2x.width, r_sw_2x.height), (640, 480));
        assert_eq!(r_host_2x.metrics.internal_scale, 2);
        assert_rgba_parity(&r_host_2x.rgba, &r_sw_2x.rgba, 2, "N64 HLE 2x");

        let stream_400 = build_stream(400, 240);
        let r_dyn = sw.execute_wgp1(stream_400.as_bytes(), 2).unwrap();
        assert_eq!((r_dyn.width, r_dyn.height), (800, 480));
    }

    #[test]
    fn n64_rdp_compute_lle_rdp1_tmem_odd_row_swap_tlut_zbuf_and_scaling() {
        // Populate 4 KiB TMEM snapshot:
        // 1) RGBA16 4x2 texture at tmem_addr=0, line=1 (8 bytes/row):
        //    Row 0 (even, unswapped): (0,0)=Red 0xF801, (1,0)=Green 0x07C1, (2,0)=Blue 0x003F, (3,0)=White 0xFFFF
        //    Row 1 (odd, hardware ^ 4 word-pair swapped):
        //      logical (0,1)=Cyan 0x07FF   stored at (8 + 0) ^ 4 = 12..14
        //      logical (2,1)=Yellow 0xFFC1 stored at (8 + 4) ^ 4 =  8..10
        let mut tmem = [0u8; N64_RDP_TMEM_BYTES];
        let write_be16 = |buf: &mut [u8], addr: usize, val: u16| {
            buf[addr] = (val >> 8) as u8;
            buf[addr + 1] = (val & 0xFF) as u8;
        };
        write_be16(&mut tmem, 0, 0xF801); // (0, 0) Red
        write_be16(&mut tmem, 2, 0x07C1); // (1, 0) Green
        write_be16(&mut tmem, 4, 0x003F); // (2, 0) Blue
        write_be16(&mut tmem, 6, 0xFFFF); // (3, 0) White
        write_be16(&mut tmem, 8 ^ 4, 0x07FF); // (0, 1) Cyan (odd row swapped -> byte 12)
        write_be16(&mut tmem, (8 + 4) ^ 4, 0xFFC1); // (2, 1) Yellow (odd row swapped -> byte 8)

        // 2) CI8 texture at tmem_addr=4 (byte 32), line=1 (8 bytes/row):
        //    Row 1 (odd, base=40): logical (0,1) holds palette index 5 at 40 ^ 4 = 44
        //    Upper-TMEM TLUT (UNSWAPPED!) at 2048 + 5 * 8 = Magenta 0xF83F
        tmem[40 ^ 4] = 5;
        write_be16(&mut tmem, 2048 + 5 * 8, 0xF83F);

        // Build RDP1 command list:
        // a) SetScissor 0..320 x 0..240
        // b) FillRectangle (0..320 x 0..240) in FILL mode with dark gray (0x4211_4211)
        // c) Tile 0 = RGBA16 at tmem=0, line=1; TextureRectangle (0..40 x 0..20) in COPY mode
        //    sampling (s=0..3, t=0..1) -> top half (y<10) samples row 0, bottom half (y>=10) samples row 1 (odd!)
        // d) Tile 1 = CI8 at tmem=4, line=1; TextureRectangle (40..60 x 0..20) in COPY mode
        //    sampling (s=0, t=1) -> Magenta via odd-row CI8 + unswapped TLUT!
        // e) 2-cycle combiner + Z-buffer triangles (0x0D Shade+Zbuf):
        //    - Near triangle (x=100..180, y=80..160, z_val=2000 -> cur_z=16000) Shade=(255,0,0), Env=(1,1,1) => Red
        //    - Far  triangle (x=140..220, y=80..160, z_val=10000 -> cur_z=80000) Shade=(0,255,0) => Green
        //      Overlap [140..180] MUST stay Red; non-overlap [180..220] MUST be Green!
        let mut rdp_cmds: Vec<(u32, u32)> = vec![
            // SetScissor (0,0)-(320,240) in 10.2 fixed
            (0x2D00_0000, ((320u32 << 2) << 12) | (240u32 << 2)),
            // SetOtherModes: Fill mode (cycle_type = 3)
            (0x2F00_0000 | (3 << 20), 0),
            // SetFillColor: dark slate 0x2109_2109 (R=4, G=4, B=4 -> ~33)
            (0x3700_0000, 0x2109_2109),
            // FillRectangle (0..319, 0..239)
            (0x3600_0000 | ((319u32 << 2) << 12) | (239u32 << 2), 0),
            // SetTile 0: fmt=0 (RGBA), size=2 (16b), line=1, tmem=0, clamp_s=1, clamp_t=1
            (0x3500_0000 | (2 << 19) | (1 << 9), (1 << 19) | (1 << 9)),
            // SetTileSize 0: sl=0, tl=0, sh=3.0 (12), th=1.0 (4)
            (0x3200_0000, (12 << 12) | 4),
            // SetOtherModes: Copy mode (cycle_type = 2)
            (0x2F00_0000 | (2 << 20), 0),
            // TextureRectangle (0..39, 0..19) using tile 0:
            //   dsdx = 0.1 * 4 * 1024 = 410 -> s_step = 0.1 texels/px (x=5 -> s=0.5->0, x=25 -> s=2.5->2)
            //   dtdy = 0.1 * 1024 = 102 -> t_step = 0.1 texels/px (y=5 -> t=0.5->0, y=15 -> t=1.5->1!)
            (0x2400_0000 | ((39u32 << 2) << 12) | (19u32 << 2), 0),
            (0, (410u32 << 16) | 102u32),
            // SetTile 1: fmt=2 (CI), size=1 (8b), line=1, tmem=4, clamp_s=1, clamp_t=1
            (
                0x3500_0000 | (2 << 21) | (1 << 19) | (1 << 9) | 4,
                (1 << 24) | (1 << 19) | (1 << 9),
            ),
            // SetTileSize 1: sl=0, tl=0, sh=3.0 (12), th=1.0 (4)
            (0x3200_0000, (1 << 24) | (12 << 12) | 4),
            // TextureRectangle (40..59, 0..19) tile 1: s0=0, t0=1.0 (32 in s10.5), dsdx=0, dtdy=0
            (
                0x2400_0000 | ((59u32 << 2) << 12) | (19u32 << 2),
                (1 << 24) | ((40u32 << 2) << 12),
            ),
            (32u32, 0),
        ];

        // 2-cycle combiner: Cycle 0 = SHADE * PRIM, Cycle 1 = COMB * ENV
        let combine_hi: u32 = (4 << 20) | (3 << 15) | (7 << 12) | (7 << 9) | 5;
        let combine_lo: u32 = (8 << 28)
            | (8 << 24)
            | (7 << 21)
            | (7 << 18)
            | (7 << 15)
            | (7 << 12)
            | (6 << 9)
            | (7 << 6)
            | (7 << 3)
            | 6;
        rdp_cmds.push((0x3C00_0000 | combine_hi, combine_lo));
        // SetPrimColor = white (0xFFFF_FFFF), SetEnvColor = white (0xFFFF_FFFF)
        rdp_cmds.push((0x3A00_0000, 0xFFFF_FFFF));
        rdp_cmds.push((0x3B00_0000, 0xFFFF_FFFF));
        // SetOtherModes: TwoCycle (1 << 20), z_compare_en (1 << 4) | z_update_en (1 << 5)
        rdp_cmds.push((0x2F00_0000 | (1 << 20), (1 << 4) | (1 << 5)));

        let push_rect_tri_shade_z = |cmds: &mut Vec<(u32, u32)>,
                                     x0: u32,
                                     x1: u32,
                                     y0: u32,
                                     y1: u32,
                                     rgba: [u32; 4],
                                     z_int: u32| {
            let yh = (y0 << 2) & 0x3FFF;
            let ym = (y0 << 2) & 0x3FFF;
            let yl = (y1 << 2) & 0x3FFF;
            cmds.push((0x0D00_0000 | (1 << 23) | yl, (ym << 16) | yh)); // lft=1
            cmds.push((x1 << 16, 0)); // xl, dxldy
            cmds.push((x0 << 16, 0)); // xh, dxhdy
            cmds.push((x1 << 16, 0)); // xm, dxmdy
            // 8 shade words: s0_hi=(R<<16|G), s0_lo=(B<<16|A), derivatives=0
            cmds.push(((rgba[0] << 16) | rgba[1], (rgba[2] << 16) | rgba[3]));
            for _ in 0..7 {
                cmds.push((0, 0));
            }
            // 2 Z words: z0_hi = z_int << 16, dzdx = 0, dzde = 0, dzdy = 0
            cmds.push((z_int << 16, 0));
            cmds.push((0, 0));
        };

        // Near Red triangle [100..180, 80..160], z_val = 2000 -> cur_z = 16000
        push_rect_tri_shade_z(&mut rdp_cmds, 100, 180, 80, 160, [255, 0, 0, 255], 2000);
        // Far Green triangle [140..220, 80..160], z_val = 10000 -> cur_z = 80000 (> 16000!)
        push_rect_tri_shade_z(&mut rdp_cmds, 140, 220, 80, 160, [0, 255, 0, 255], 10000);

        let rdp1 = encode_rdp1_packet(320, 240, 2, 1 | (1 << 4) | (1 << 5), &rdp_cmds);

        let mut cmd = GpuCommandBuffer::with_capacity(8192);
        cmd.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, N64_PIPELINE_FLAG_COMPUTE_LLE);
        cmd.push_set_uniforms(crate::n64_rdp::N64_RDP_LLE_SLOT, &rdp1);
        cmd.push_set_uniforms(crate::n64_rdp::N64_RDP_TMEM_SLOT, &tmem);
        cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        let r_host_1x = host.execute_wgp1(cmd.as_bytes(), 1).unwrap();
        let r_sw_1x = sw.execute_wgp1(cmd.as_bytes(), 1).unwrap();
        assert!(host.last_n64_compute_lle_dispatched());
        assert!(sw.last_n64_compute_lle_dispatched());
        assert_eq!((r_host_1x.width, r_host_1x.height), (320, 240));
        assert_eq!((r_sw_1x.width, r_sw_1x.height), (320, 240));
        assert_eq!(r_host_1x.metrics.draw_calls, 5);
        assert_eq!(r_sw_1x.metrics.draw_calls, 5);

        for (label, res) in [("host", &r_host_1x), ("sw", &r_sw_1x)] {
            let px = |x: usize, y: usize| -> [u8; 4] {
                let off = (y * 320 + x) * 4;
                [
                    res.rgba[off],
                    res.rgba[off + 1],
                    res.rgba[off + 2],
                    res.rgba[off + 3],
                ]
            };
            // Even row (y=4, x=5 => s=0, t=0): Red (255, 0, 0)
            let p_even = px(5, 4);
            assert!(
                p_even[0] > 240 && p_even[1] < 10 && p_even[2] < 10,
                "{label}: even row RGBA16 expected Red, got {p_even:?}"
            );
            // Odd row ^ 4 swap (y=14, x=5 => s=0, t=1): Cyan (0, 255, 255)
            let p_odd0 = px(5, 14);
            assert!(
                p_odd0[0] < 10 && p_odd0[1] > 240 && p_odd0[2] > 240,
                "{label}: odd row ^4 swap (0,1) expected Cyan, got {p_odd0:?}"
            );
            // Odd row ^ 4 swap (y=14, x=25 => s=2, t=1): Yellow (255, 255, 0)
            let p_odd2 = px(25, 14);
            assert!(
                p_odd2[0] > 240 && p_odd2[1] > 240 && p_odd2[2] < 10,
                "{label}: odd row ^4 swap (2,1) expected Yellow, got {p_odd2:?}"
            );
            // CI8 odd row + unswapped TLUT at 2048 + 5*8 (y=10, x=50): Magenta (255, 0, 255)
            let p_ci8 = px(50, 10);
            assert!(
                p_ci8[0] > 240 && p_ci8[1] < 10 && p_ci8[2] > 240,
                "{label}: CI8 + unswapped TLUT expected Magenta, got {p_ci8:?}"
            );
            // Z-buffer overlap (160, 120): Near Red (z=16000) MUST occlude Far Green (z=80000)
            let p_overlap = px(160, 120);
            assert!(
                p_overlap[0] > 240 && p_overlap[1] < 10 && p_overlap[2] < 10,
                "{label}: Z-buffer near overlap expected Red, got {p_overlap:?}"
            );
            // Non-overlapping far region (200, 120): Far Green
            let p_far = px(200, 120);
            assert!(
                p_far[0] < 10 && p_far[1] > 240 && p_far[2] < 10,
                "{label}: Z-buffer far non-overlap expected Green, got {p_far:?}"
            );
        }

        // Exact parity between host wgpu and deterministic SoftwareFallback!
        assert_rgba_parity(&r_host_1x.rgba, &r_sw_1x.rgba, 1, "N64 Compute LLE 1x");

        // 2x compute supersampling (640x480) + determinism check
        let r_host_2x = host.execute_wgp1(cmd.as_bytes(), 2).unwrap();
        let r_sw_2x = sw.execute_wgp1(cmd.as_bytes(), 2).unwrap();
        let r_sw_2x_repeat = sw.execute_wgp1(cmd.as_bytes(), 2).unwrap();
        assert_eq!((r_host_2x.width, r_host_2x.height), (640, 480));
        assert_eq!((r_sw_2x.width, r_sw_2x.height), (640, 480));
        assert_eq!(r_sw_2x.rgba, r_sw_2x_repeat.rgba);
        assert_rgba_parity(&r_host_2x.rgba, &r_sw_2x.rgba, 1, "N64 Compute LLE 2x");

        // Dynamic fb_w/fb_h from Slot 4 (400x240 -> 800x480 at 2x)
        let rdp1_400 = encode_rdp1_packet(400, 240, 2, 2, &rdp_cmds[..4]);
        let mut cmd_dyn = GpuCommandBuffer::with_capacity(512);
        cmd_dyn.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        cmd_dyn.push_bind_pipeline(ShaderPipelineId::N64Rdp, N64_PIPELINE_FLAG_COMPUTE_LLE);
        cmd_dyn.push_set_uniforms(crate::n64_rdp::N64_RDP_LLE_SLOT, &rdp1_400);
        cmd_dyn.push_end_pass();
        let r_dyn = sw.execute_wgp1(cmd_dyn.as_bytes(), 2).unwrap();
        assert_eq!((r_dyn.width, r_dyn.height), (800, 480));
    }

    #[test]
    fn n64_rdp_virtual_rtt_offscreen_capture_and_bind() {
        let mut verts = Vec::new();
        // Quad 0 (for offscreen RTT #1): solid bright yellow (1.0, 0.9, 0.1, 1.0)
        for (x, y) in [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
            push_n64_vtx(
                &mut verts,
                [x, y, 0.0, 1.0],
                [1.0, 0.9, 0.1, 1.0],
                [0.0, 0.0],
                [0.0, 0.0],
            );
        }
        // Quad 1 (for primary RT #0): white shade + UV [0..1] sampling Virtual RTT #1
        for (x, y, u, v) in [
            (-0.5, 0.5, 0.0, 0.0),
            (0.5, 0.5, 1.0, 0.0),
            (0.5, -0.5, 1.0, 1.0),
            (-0.5, -0.5, 0.0, 1.0),
        ] {
            push_n64_vtx(&mut verts, [x, y, 0.0, 1.0], [1.0; 4], [u, v], [0.0, 0.0]);
        }
        let mut idx_bytes = Vec::new();
        for i in [0u16, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7] {
            idx_bytes.extend_from_slice(&i.to_le_bytes());
        }

        let slot0_untextured = pack_n64_slot0(
            [1.0; 4],
            [1.0; 4],
            [0.0; 4],
            [0.0; 4],
            [0, 0, 0, 0],
            320,
            240,
            0,
            1 << 8,
        );
        let slot0_sample_rtt = pack_n64_slot0(
            [1.0; 4],
            [1.0; 4],
            [0.0; 4],
            [0.0; 4],
            [0, 0, 0, 0],
            320,
            240,
            crate::n64_rdp::N64_TEX_FLAG_TEXTURED | N64_TEX_FLAG_CLAMP_S | N64_TEX_FLAG_CLAMP_T,
            1 << 8,
        );

        let mut cmd = GpuCommandBuffer::with_capacity(2048);
        // Pass 1: render yellow quad directly to offscreen Virtual RTT #1
        cmd.push_begin_pass(1, 3, 0xFF00_0000, 1.0);
        cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, 0);
        cmd.push_set_viewport(0.0, 0.0, 320.0, 240.0, 0.0, 1.0);
        cmd.push_set_scissor(0, 0, 320, 240);
        cmd.push_set_uniforms(0, &slot0_untextured);
        cmd.push_upload_vertices(N64_RDP_VERTEX_STRIDE as u16, 8, &verts);
        cmd.push_upload_indices(0, 12, &idx_bytes);
        cmd.push_draw_indexed(3, 6, 0, 0);
        cmd.push_end_pass();
        cmd.push_capture_virtual_rtt(1, 0, 0x0100, 320, 240);

        // Pass 2: clear primary RT #0 to dark blue, bind Virtual RTT #1, draw centered quad
        cmd.push_begin_pass(0, 3, 0xFF80_1000, 1.0); // R=0, G=16, B=128
        cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, 0);
        cmd.push_set_viewport(0.0, 0.0, 320.0, 240.0, 0.0, 1.0);
        cmd.push_set_scissor(0, 0, 320, 240);
        cmd.push_set_uniforms(0, &slot0_sample_rtt);
        cmd.push_bind_virtual_rtt(0, 1);
        cmd.push_draw_indexed(3, 6, 6, 0);
        cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();
        let r_host = host.execute_wgp1(cmd.as_bytes(), 1).unwrap();
        let r_sw = sw.execute_wgp1(cmd.as_bytes(), 1).unwrap();

        for (label, renderer, res) in [("host", &host, &r_host), ("sw", &sw, &r_sw)] {
            assert_eq!(res.metrics.pass_count, 2, "{label}: pass_count");
            assert_eq!(res.metrics.rtt_captures, 1, "{label}: rtt_captures");
            assert_eq!(res.metrics.rtt_binds, 1, "{label}: rtt_binds");

            // Captured Virtual RTT #1 buffer must contain yellow!
            let rtt1 = renderer
                .virtual_rtt_rgba(1)
                .expect("Virtual RTT #1 captured");
            let mid = (120 * 320 + 160) * 4;
            assert!(
                rtt1[mid] > 240 && rtt1[mid + 1] > 220 && rtt1[mid + 2] < 40,
                "{label}: RTT #1 expected yellow, got {:?}",
                &rtt1[mid..mid + 4]
            );

            // Primary RT #0 center sampled RTT #1 => yellow; corner => dark blue background!
            assert!(
                res.rgba[mid] > 240 && res.rgba[mid + 1] > 220 && res.rgba[mid + 2] < 40,
                "{label}: primary center expected sampled yellow RTT, got {:?}",
                &res.rgba[mid..mid + 4]
            );
            let corner = (10 * 320 + 10) * 4;
            assert!(
                res.rgba[corner] < 10
                    && (res.rgba[corner + 1] as i16 - 16).abs() <= 2
                    && (res.rgba[corner + 2] as i16 - 128).abs() <= 2,
                "{label}: primary corner expected dark blue clear, got {:?}",
                &res.rgba[corner..corner + 4]
            );
        }
        assert_rgba_parity(&r_host.rgba, &r_sw.rgba, 2, "N64 Virtual RTT");
    }

    #[test]
    fn n64_rdp_vi_aa_divot_gamma_and_widescreen_flags() {
        // Fill 320x240 with mid-gray (128, 128, 128) + a 1-px white divot spike at (160, 120).
        let rdp_cmds: [(u32, u32); 6] = [
            (0x2D00_0000, ((320u32 << 2) << 12) | (240u32 << 2)),
            (0x2F00_0000 | (3 << 20), 0), // Fill mode
            (0x3F00_0000 | (3 << 19), 0), // RGBA32 color image size
            (0x3700_0000, 0x8080_80FF),   // Mid-gray (128, 128, 128)
            (0x3600_0000 | ((319u32 << 2) << 12) | (239u32 << 2), 0),
            (0x3700_0000, 0xFFFF_FFFF),   // White for 1-px spike next
        ];
        let mut spike_cmds = rdp_cmds.to_vec();
        // 1-pixel spike at (160, 120)
        spike_cmds.push((
            0x3600_0000 | ((160u32 << 2) << 12) | (120u32 << 2),
            ((160u32 << 2) << 12) | (120u32 << 2),
        ));
        let rdp1 = encode_rdp1_packet(320, 240, 3, 1, &spike_cmds);

        let build = |flags: u16| -> GpuCommandBuffer {
            let mut cmd = GpuCommandBuffer::with_capacity(512);
            cmd.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
            cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, flags);
            cmd.push_set_uniforms(crate::n64_rdp::N64_RDP_LLE_SLOT, &rdp1);
            cmd.push_end_pass();
            cmd
        };

        let raw_cmd = build(N64_PIPELINE_FLAG_COMPUTE_LLE);
        let vi_flags = N64_PIPELINE_FLAG_COMPUTE_LLE
            | crate::n64_rdp::N64_PIPELINE_FLAG_VI_AA_DIVOT
            | crate::n64_rdp::N64_PIPELINE_FLAG_VI_GAMMA
            | crate::n64_rdp::N64_PIPELINE_FLAG_WIDESCREEN_16_9;
        let vi_cmd = build(vi_flags);

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        let raw_sw = sw.execute_wgp1(raw_cmd.as_bytes(), 1).unwrap();
        let vi_host = host.execute_wgp1(vi_cmd.as_bytes(), 1).unwrap();
        let vi_sw = sw.execute_wgp1(vi_cmd.as_bytes(), 1).unwrap();

        assert_eq!(host.last_n64_pipeline_flags(), vi_flags);
        assert_eq!(sw.last_n64_pipeline_flags(), vi_flags);

        let spike_off = (120 * 320 + 160) * 4;
        let bg_off = (50 * 320 + 50) * 4;
        // Raw: spike is 255, flat background is 128
        assert_eq!(raw_sw.rgba[spike_off], 255);
        assert_eq!(raw_sw.rgba[bg_off], 128);

        // With VI AA/divot + VI gamma:
        // - Flat background lifts from 128 -> round((128/255)^0.8 * 255) = 147
        // - 1-px white spike is suppressed by divot median3(128, 255, 128) = 128 -> ~147!
        for (label, res) in [("host", &vi_host), ("sw", &vi_sw)] {
            assert!(
                (res.rgba[bg_off] as i16 - 147).abs() <= 2,
                "{label}: VI gamma bg expected ~147, got {}",
                res.rgba[bg_off]
            );
            assert!(
                res.rgba[spike_off] < 165,
                "{label}: VI divot should suppress 255 spike, got {}",
                res.rgba[spike_off]
            );
        }
        assert_rgba_parity(&vi_host.rgba, &vi_sw.rgba, 2, "N64 VI AA/Divot/Gamma");
    }

    #[test]
    fn n64_rdp_wire_constants_and_wgsl_shader_structure() {
        assert_eq!(ShaderPipelineId::N64Rdp as u16, 4);
        assert_eq!(N64_RDP_VERTEX_STRIDE, 48);
        assert_eq!(N64_RDP_UNIFORM_SLOT0_BYTES, 96);
        assert_eq!(crate::n64_rdp::N64_RDP1_MAGIC, u32::from_le_bytes(*b"RDP1"));
        assert_eq!(N64_RDP_TMEM_BYTES, 4096);

        assert!(N64_RDP_HLE_WGSL.contains("fn vs_n64_rdp"));
        assert!(N64_RDP_HLE_WGSL.contains("fn fs_n64_rdp"));
        assert!(N64_RDP_HLE_WGSL.contains("lod_frac"));
        assert!(N64_RDP_LLE_COMPUTE_WGSL.contains("fn cs_n64_rdp_lle"));
        assert!(N64_RDP_LLE_COMPUTE_WGSL.contains("odd_xor"));
        assert!(N64_RDP_LLE_COMPUTE_WGSL.contains("z_val * 8.0"));
        assert!(N64_RDP_LLE_COMPUTE_WGSL.contains("active_tmem_word_offset"));
        assert!(N64_RDP_LLE_COMPUTE_WGSL.contains("color_is_zbuf"));
        assert!(N64_RDP_LLE_COMPUTE_WGSL.contains("decode_z_word"));
        assert!(N64_RDP_LLE_COMPUTE_WGSL.contains("eval_rdp_blender"));
        assert!(N64_RDP_COMPOSITE_WGSL.contains("fn vs_main"));
        assert!(N64_RDP_COMPOSITE_WGSL.contains("fn fs_main"));
    }

    #[test]
    fn n64_rdp_cycle1_combiner_and_lod_fraction_default_hle_and_lle() {
        // Exact real-ROM PeterLemon 1-Cycle combiner (`SET_COMBINE = 3C0000C1_0F2001FF`):
        //   Cycle 0 fields are ALL ZERO (a_rgb0=0, b_rgb0=0, c_rgb0=0, d_rgb0=0, ...).
        //   Cycle 1 RGB   = (1 - 0) * TEXEL0 + 0
        //   Cycle 1 Alpha = (TEXEL0_A - 0) * LOD_FRACTION + 0
        // With `SET_OTHER_MODES = 2F002830_00404040` (CycleType::OneCycle, tex_lod_en=0,
        // force_blend=1, CLR_IN*A_IN + CLR_MEM*(1-A_IN)) and `prim_lod_frac = 0.0`,
        // `LOD_FRACTION` MUST default to 1.0 so opaque texels draw cyan and transparent texels
        // preserve the yellow background.
        let combine_hi: u32 = 0x0000_00C1;
        let combine_lo: u32 = 0x0F20_01FF;
        let other_hi_lod_off: u32 = 0x0000_2830; // OneCycle, tex_lod_en = 0
        let other_hi_lod_on: u32 = other_hi_lod_off | (1 << 16); // OneCycle, tex_lod_en = 1
        let other_lo_blend: u32 = 0x0040_4040; // force_blend=1, P=in, A=in_a, M=mem, B=1-a

        // 1. Compute LLE ("RDP1") path: 2x1 RGBA16 texture in TMEM:
        //    s=0: opaque Cyan (0x07FF), s=1: transparent Red (0xF800, alpha=0).
        let mut tmem = [0u8; N64_RDP_TMEM_BYTES];
        tmem[0] = 0x07;
        tmem[1] = 0xFF;
        tmem[2] = 0xF8;
        tmem[3] = 0x00;

        let build_lle_stream = |other_hi: u32| -> GpuCommandBuffer {
            let rdp_cmds: Vec<(u32, u32)> = vec![
                (0x2D00_0000, ((320u32 << 2) << 12) | (240u32 << 2)),
                // Clear background to Yellow (0xFFC1_FFC1) in Fill mode
                (0x2F00_0000 | (3 << 20), 0),
                (0x3700_0000, 0xFFC1_FFC1),
                (0x3600_0000 | ((319u32 << 2) << 12) | (239u32 << 2), 0),
                // Configure Tile 0: RGBA16 at tmem=0, line=1, clamp_s/t=1, sl=0..sh=1
                (0x3500_0000 | (2 << 19) | (1 << 9), (1 << 19) | (1 << 9)),
                (0x3200_0000, 4 << 12),
                // SetPrimColor with prim_lod_frac = 0 (must NOT clobber LOD_FRACTION when tex_lod_en=0!)
                (0x3A00_0000, 0x0000_0000),
                (0x3C00_0000 | combine_hi, combine_lo),
                (0x2F00_0000 | other_hi, other_lo_blend),
                // TextureRectangle (40..120, 40..120) with dsdx = 1/40 texel/px (26 in s5.10):
                //   x=50 -> s ~ 0.25 -> texel 0 (opaque Cyan)
                //   x=100 -> s ~ 1.5 -> clamped to texel 1 (transparent Red -> blends to Yellow!)
                (
                    0x2400_0000 | ((120u32 << 2) << 12) | (120u32 << 2),
                    ((40u32 << 2) << 12) | (40u32 << 2),
                ),
                (0, 26u32 << 16),
            ];
            let rdp1 = encode_rdp1_packet(320, 240, 2, 1 | (1 << 4), &rdp_cmds);
            let mut cmd = GpuCommandBuffer::with_capacity(1024);
            cmd.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
            cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, N64_PIPELINE_FLAG_COMPUTE_LLE);
            cmd.push_set_uniforms(crate::n64_rdp::N64_RDP_LLE_SLOT, &rdp1);
            cmd.push_set_uniforms(crate::n64_rdp::N64_RDP_TMEM_SLOT, &tmem);
            cmd.push_end_pass();
            cmd
        };

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        let lle_cmd = build_lle_stream(other_hi_lod_off);
        let lle_host = host.execute_wgp1(lle_cmd.as_bytes(), 1).unwrap();
        let lle_sw = sw.execute_wgp1(lle_cmd.as_bytes(), 1).unwrap();

        let opaque_off = (80 * 320 + 50) * 4;
        let transp_off = (80 * 320 + 100) * 4;
        for (label, res) in [("LLE host", &lle_host), ("LLE sw", &lle_sw)] {
            assert!(
                res.rgba[opaque_off] < 10
                    && res.rgba[opaque_off + 1] > 240
                    && res.rgba[opaque_off + 2] > 240,
                "{label}: Cycle-1 + lod_frac=1.0 opaque texel expected Cyan, got {:?}",
                &res.rgba[opaque_off..opaque_off + 4]
            );
            assert!(
                res.rgba[transp_off] > 240
                    && res.rgba[transp_off + 1] > 240
                    && res.rgba[transp_off + 2] < 10,
                "{label}: transparent texel expected Yellow background, got {:?}",
                &res.rgba[transp_off..transp_off + 4]
            );
        }
        assert_rgba_parity(&lle_host.rgba, &lle_sw.rgba, 1, "Cycle-1 LLE lod_frac=1.0");

        // When tex_lod_en = 1 and prim_lod_frac = 0, lod_frac = 0 -> alpha = 0 -> 100% yellow bg!
        let lle_lod_on_cmd = build_lle_stream(other_hi_lod_on);
        let lod_host = host.execute_wgp1(lle_lod_on_cmd.as_bytes(), 1).unwrap();
        let lod_sw = sw.execute_wgp1(lle_lod_on_cmd.as_bytes(), 1).unwrap();
        for (label, res) in [("LLE lod_en host", &lod_host), ("LLE lod_en sw", &lod_sw)] {
            assert!(
                res.rgba[opaque_off] > 240
                    && res.rgba[opaque_off + 1] > 240
                    && res.rgba[opaque_off + 2] < 10,
                "{label}: tex_lod_en=1 with prim_lod=0 expected Yellow background, got {:?}",
                &res.rgba[opaque_off..opaque_off + 4]
            );
        }
        assert_rgba_parity(&lod_host.rgba, &lod_sw.rgba, 1, "Cycle-1 LLE tex_lod_en=1");

        // 2. HLE vertex/fragment path with the exact same Cycle-1 `3C0000C1_0F2001FF` + `tex_lod_en=0`
        let tex_rgba: [u8; 8] = [0, 255, 255, 255, 255, 0, 0, 0]; // 2x1: Cyan opaque, Red alpha=0
        let tex_hash: u64 = 0xC1C1_10DF_0000_0001;
        let tex_flags = crate::n64_rdp::N64_TEX_FLAG_TEXTURED
            | N64_TEX_FLAG_CLAMP_S
            | N64_TEX_FLAG_CLAMP_T;
        let mut verts = Vec::new();
        for (x, y, u, v) in [
            (-1.0, 1.0, 0.0, 0.0),
            (1.0, 1.0, 1.0, 0.0),
            (1.0, -1.0, 1.0, 1.0),
            (-1.0, -1.0, 0.0, 1.0),
        ] {
            // fog_z.y = prim_lod = 0.0!
            push_n64_vtx(&mut verts, [x, y, 0.0, 1.0], [0.0; 4], [u, v], [0.0, 0.0]);
        }
        let mut idx_bytes = Vec::new();
        for i in [0u16, 1, 2, 0, 2, 3] {
            idx_bytes.extend_from_slice(&i.to_le_bytes());
        }
        let slot0 = pack_n64_slot0(
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
            [combine_hi, combine_lo, other_hi_lod_off, other_lo_blend],
            320,
            240,
            tex_flags,
            1 << 8,
        );
        let mut hle_cmd = GpuCommandBuffer::with_capacity(1024);
        hle_cmd.push_upload_texture(tex_hash, 2, 1, 0, (tex_flags & 0x3F) as u16, &tex_rgba);
        // Clear primary RT #0 to Yellow (RGBA LE = 0xFF00_FFFF)
        hle_cmd.push_begin_pass(0, 3, 0xFF00_FFFF, 1.0);
        hle_cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, 0);
        hle_cmd.push_set_viewport(0.0, 0.0, 320.0, 240.0, 0.0, 1.0);
        hle_cmd.push_set_scissor(0, 0, 320, 240);
        hle_cmd.push_set_uniforms(0, &slot0);
        hle_cmd.push_bind_texture(0, tex_hash);
        hle_cmd.push_upload_vertices(N64_RDP_VERTEX_STRIDE as u16, 4, &verts);
        hle_cmd.push_upload_indices(0, 6, &idx_bytes);
        hle_cmd.push_draw_indexed(3, 6, 0, 0);
        hle_cmd.push_end_pass();

        let hle_host = host.execute_wgp1(hle_cmd.as_bytes(), 1).unwrap();
        let hle_sw = sw.execute_wgp1(hle_cmd.as_bytes(), 1).unwrap();
        let left_off = (120 * 320 + 60) * 4;
        let right_off = (120 * 320 + 260) * 4;
        for (label, res) in [("HLE host", &hle_host), ("HLE sw", &hle_sw)] {
            assert!(
                res.rgba[left_off] < 10
                    && res.rgba[left_off + 1] > 240
                    && res.rgba[left_off + 2] > 240,
                "{label}: Cycle-1 HLE left expected Cyan, got {:?}",
                &res.rgba[left_off..left_off + 4]
            );
            assert!(
                res.rgba[right_off] > 240
                    && res.rgba[right_off + 1] > 240
                    && res.rgba[right_off + 2] < 10,
                "{label}: Cycle-1 HLE right transparent expected Yellow, got {:?}",
                &res.rgba[right_off..right_off + 4]
            );
        }
        assert_rgba_parity(&hle_host.rgba, &hle_sw.rgba, 2, "Cycle-1 HLE lod_frac=1.0");
    }

    #[test]
    fn n64_rdp_cycle1_blender_m1a0_blend_color_and_fog_hle_and_lle() {
        // Exact PeterLemon `Cycle1FillRectangle` & `Cycle1FillZBufferTriangle` setup:
        //   `SET_OTHER_MODES = 2F002830_80000000` (OneCycle, force_blend = 0, m1a_0 = 2 BLEND_COLOR)
        //   `SET_COMBINE = 0` (CC outputs black; color comes solely from Operand P = BLEND_COLOR!)
        let other_hi: u32 = 0x0000_2830; // OneCycle
        let other_lo_blend_p: u32 = 2 << 30; // m1a_0 = 2 (BLEND_COLOR), force_blend = 0
        let other_lo_fog_p: u32 = 3 << 30; // m1a_0 = 3 (FOG_COLOR), force_blend = 0
        let other_lo_mem_p: u32 = 1 << 30; // m1a_0 = 1 (MEM_RGB), force_blend = 0

        // 1. Compute LLE ("RDP1"): FillRectangle (Yellow BLEND_COLOR), FillTriangle (Red BLEND_COLOR),
        //    FillRectangle (Cyan FOG_COLOR), and FillRectangle (MEM_RGB preserving Yellow).
        let mut rdp_cmds: Vec<(u32, u32)> = vec![
            (0x2D00_0000, ((320u32 << 2) << 12) | (240u32 << 2)),
            (0x3C00_0000, 0x0000_0000),
            (0x3900_0000, 0xFFFF_00FF), // SetBlendColor = Yellow
            (0x3800_0000, 0x00FF_FFFF), // SetFogColor = Cyan
            (0x2F00_0000 | other_hi, other_lo_blend_p),
            // 1-Cycle FillRectangle (20..100, 20..100) -> Yellow via m1a_0=BLEND_COLOR
            (
                0x3600_0000 | ((100u32 << 2) << 12) | (100u32 << 2),
                ((20u32 << 2) << 12) | (20u32 << 2),
            ),
            // 1-Cycle FillRectangle (20..60, 20..100) with m1a_0=MEM_RGB -> MUST preserve Yellow!
            (0x2F00_0000 | other_hi, other_lo_mem_p),
            (
                0x3600_0000 | ((60u32 << 2) << 12) | (100u32 << 2),
                ((20u32 << 2) << 12) | (20u32 << 2),
            ),
            // 1-Cycle FillRectangle (120..200, 20..100) with m1a_0=FOG_COLOR -> Cyan!
            (0x2F00_0000 | other_hi, other_lo_fog_p),
            (
                0x3600_0000 | ((200u32 << 2) << 12) | (100u32 << 2),
                ((120u32 << 2) << 12) | (20u32 << 2),
            ),
            // 1-Cycle FillTriangle (0x08) [220..300, 20..100] with m1a_0=BLEND_COLOR=Red!
            (0x3900_0000, 0xFF00_00FF), // SetBlendColor = Red
            (0x2F00_0000 | other_hi, other_lo_blend_p),
        ];
        // FillTriangle (op=0x08, 4 words): rectangular span x=[220..300], y=[20..100]
        rdp_cmds.push((
            0x0800_0000 | (1 << 23) | (100u32 << 2),
            ((20u32 << 2) << 16) | (20u32 << 2),
        ));
        rdp_cmds.push((300u32 << 16, 0));
        rdp_cmds.push((220u32 << 16, 0));
        rdp_cmds.push((300u32 << 16, 0));

        let rdp1 = encode_rdp1_packet(320, 240, 2, 1, &rdp_cmds);
        let mut lle_cmd = GpuCommandBuffer::with_capacity(1024);
        lle_cmd.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        lle_cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, N64_PIPELINE_FLAG_COMPUTE_LLE);
        lle_cmd.push_set_uniforms(crate::n64_rdp::N64_RDP_LLE_SLOT, &rdp1);
        lle_cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();
        let lle_host = host.execute_wgp1(lle_cmd.as_bytes(), 1).unwrap();
        let lle_sw = sw.execute_wgp1(lle_cmd.as_bytes(), 1).unwrap();

        for (label, res) in [("LLE host", &lle_host), ("LLE sw", &lle_sw)] {
            let px = |x: usize, y: usize| -> [u8; 4] {
                let off = (y * 320 + x) * 4;
                [res.rgba[off], res.rgba[off + 1], res.rgba[off + 2], res.rgba[off + 3]]
            };
            let p_mem = px(40, 60); // m1a_0=MEM_RGB over Yellow
            assert!(
                p_mem[0] > 240 && p_mem[1] > 240 && p_mem[2] < 10,
                "{label}: m1a_0=MEM_RGB expected preserved Yellow, got {p_mem:?}"
            );
            let p_yel = px(80, 60); // m1a_0=BLEND_COLOR Yellow
            assert!(
                p_yel[0] > 240 && p_yel[1] > 240 && p_yel[2] < 10,
                "{label}: m1a_0=BLEND_COLOR expected Yellow, got {p_yel:?}"
            );
            let p_cyn = px(160, 60); // m1a_0=FOG_COLOR Cyan
            assert!(
                p_cyn[0] < 10 && p_cyn[1] > 240 && p_cyn[2] > 240,
                "{label}: m1a_0=FOG_COLOR expected Cyan, got {p_cyn:?}"
            );
            let p_red = px(260, 60); // Triangle m1a_0=BLEND_COLOR Red
            assert!(
                p_red[0] > 240 && p_red[1] < 10 && p_red[2] < 10,
                "{label}: Triangle m1a_0=BLEND_COLOR expected Red, got {p_red:?}"
            );
        }
        assert_rgba_parity(&lle_host.rgba, &lle_sw.rgba, 1, "Cycle-1 m1a_0 LLE");

        // 2. HLE path: same m1a_0 = BLEND_COLOR (Yellow) with black vertex color (alpha=0!)
        let mut verts = Vec::new();
        for (x, y) in [(-0.5, 0.5), (0.5, 0.5), (0.5, -0.5), (-0.5, -0.5)] {
            push_n64_vtx(&mut verts, [x, y, 0.0, 1.0], [0.0; 4], [0.0, 0.0], [0.0, 0.0]);
        }
        let mut idx_bytes = Vec::new();
        for i in [0u16, 1, 2, 0, 2, 3] {
            idx_bytes.extend_from_slice(&i.to_le_bytes());
        }
        let slot0_blend = pack_n64_slot0(
            [0.0; 4],
            [0.0; 4],
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [0, 0, other_hi, other_lo_blend_p],
            320,
            240,
            0,
            1 << 8,
        );
        let mut hle_cmd = GpuCommandBuffer::with_capacity(1024);
        hle_cmd.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        hle_cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, 0);
        hle_cmd.push_set_viewport(0.0, 0.0, 320.0, 240.0, 0.0, 1.0);
        hle_cmd.push_set_scissor(0, 0, 320, 240);
        hle_cmd.push_set_uniforms(0, &slot0_blend);
        hle_cmd.push_upload_vertices(N64_RDP_VERTEX_STRIDE as u16, 4, &verts);
        hle_cmd.push_upload_indices(0, 6, &idx_bytes);
        hle_cmd.push_draw_indexed(3, 6, 0, 0);
        hle_cmd.push_end_pass();

        let hle_host = host.execute_wgp1(hle_cmd.as_bytes(), 1).unwrap();
        let hle_sw = sw.execute_wgp1(hle_cmd.as_bytes(), 1).unwrap();
        let mid = (120 * 320 + 160) * 4;
        for (label, res) in [("HLE host", &hle_host), ("HLE sw", &hle_sw)] {
            assert!(
                res.rgba[mid] > 240 && res.rgba[mid + 1] > 240 && res.rgba[mid + 2] < 10,
                "{label}: HLE m1a_0=BLEND_COLOR expected Yellow, got {:?}",
                &res.rgba[mid..mid + 4]
            );
        }
        assert_rgba_parity(&hle_host.rgba, &hle_sw.rgba, 2, "Cycle-1 m1a_0 HLE");
    }

    #[test]
    fn n64_rdp_fill_triangle_16bit_striped_and_32bit_lle() {
        // FillTriangle (op=0x08) in CycleType::Fill (cycle_type = 3):
        //   - Triangle 1 (16-bit color image): striped SET_FILL_COLOR = 0xF801_003F
        //     (even native X = Red 0xF801, odd native X = Blue 0x003F)
        //   - Triangle 2 (32-bit color image): solid SET_FILL_COLOR = 0x00FF_80FF (Spring Green)
        let mut rdp_cmds: Vec<(u32, u32)> = vec![
            (0x2D00_0000, ((320u32 << 2) << 12) | (240u32 << 2)),
            (0x2F00_0000 | (3 << 20), 0), // CycleType::Fill
            // SetColorImage: RGBA16 (size=2), dram_addr = fb_origin (0x0010_0000)
            (0x3F00_0000 | (2 << 19) | 319, 0x0010_0000),
            (0x3700_0000, 0xF801_003F), // Striped: even=Red, odd=Blue
        ];
        // Triangle 1: x=[40..120], y=[40..120]
        rdp_cmds.push((
            0x0800_0000 | (1 << 23) | (120u32 << 2),
            ((40u32 << 2) << 16) | (40u32 << 2),
        ));
        rdp_cmds.push((120u32 << 16, 0));
        rdp_cmds.push((40u32 << 16, 0));
        rdp_cmds.push((120u32 << 16, 0));

        // Switch to 32-bit color image for Triangle 2
        rdp_cmds.push((0x3F00_0000 | (3 << 19) | 319, 0x0010_0000));
        rdp_cmds.push((0x3700_0000, 0x00FF_80FF));
        // Triangle 2: x=[180..260], y=[40..120]
        rdp_cmds.push((
            0x0800_0000 | (1 << 23) | (120u32 << 2),
            ((40u32 << 2) << 16) | (40u32 << 2),
        ));
        rdp_cmds.push((260u32 << 16, 0));
        rdp_cmds.push((180u32 << 16, 0));
        rdp_cmds.push((260u32 << 16, 0));

        let rdp1 = encode_rdp1_packet(320, 240, 2, 1, &rdp_cmds);
        let mut cmd = GpuCommandBuffer::with_capacity(1024);
        cmd.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, N64_PIPELINE_FLAG_COMPUTE_LLE);
        cmd.push_set_uniforms(crate::n64_rdp::N64_RDP_LLE_SLOT, &rdp1);
        cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();

        for scale in [1u8, 2u8] {
            let r_host = host.execute_wgp1(cmd.as_bytes(), scale).unwrap();
            let r_sw = sw.execute_wgp1(cmd.as_bytes(), scale).unwrap();
            let stride = 320usize * scale as usize;
            let s = scale as usize;

            for (label, res) in [("host", &r_host), ("sw", &r_sw)] {
                // Native x=60 (even) -> subpixel x = 60*s -> Red
                let even_off = (80 * s * stride + 60 * s) * 4;
                assert!(
                    res.rgba[even_off] > 240
                        && res.rgba[even_off + 1] < 10
                        && res.rgba[even_off + 2] < 10,
                    "{label} {scale}x: FillTriangle even x expected Red, got {:?}",
                    &res.rgba[even_off..even_off + 4]
                );
                // Native x=61 (odd) -> subpixel x = 61*s -> Blue
                let odd_off = (80 * s * stride + 61 * s) * 4;
                assert!(
                    res.rgba[odd_off] < 10
                        && res.rgba[odd_off + 1] < 10
                        && res.rgba[odd_off + 2] > 240,
                    "{label} {scale}x: FillTriangle odd x expected Blue, got {:?}",
                    &res.rgba[odd_off..odd_off + 4]
                );
                // Triangle 2 (32-bit): Spring Green (0, 255, 128)
                let t2_off = (80 * s * stride + 220 * s) * 4;
                assert!(
                    res.rgba[t2_off] < 10
                        && res.rgba[t2_off + 1] > 240
                        && (res.rgba[t2_off + 2] as i16 - 128).abs() <= 2,
                    "{label} {scale}x: FillTriangle 32-bit expected (0,255,128), got {:?}",
                    &res.rgba[t2_off..t2_off + 4]
                );
            }
            assert_rgba_parity(
                &r_host.rgba,
                &r_sw.rgba,
                1,
                &format!("FillTriangle striped {scale}x"),
            );
        }
    }

    #[test]
    fn n64_rdp_compute_lle_multi_snapshot_tmem_marker_and_load_tile() {
        // Locked multi-snapshot TMEM wire contract:
        //   - SetUniforms(slot = 5) carries K × 4096 bytes (here K = 2 -> 8192 bytes)
        //   - Nop marker (op=0x00): hi = 0x0054_0000 | snap_idx, lo = 0x544D_454D ("TMEM")
        //   - LoadTile (op=0x34) updates tiles[tid].sl/tl/sh/th directly (without SetTileSize)
        let mut multi_tmem = vec![0u8; N64_RDP_TMEM_BYTES * 2];
        let write_be16 = |buf: &mut [u8], addr: usize, val: u16| {
            buf[addr] = (val >> 8) as u8;
            buf[addr + 1] = (val & 0xFF) as u8;
        };
        // Snapshot 0 (offset 0): RGBA16 texels at tmem=0 are Red (0xF801),
        //   CI8 index 3 at tmem=4 (byte 32) -> TLUT[3] = Yellow (0xFFC1).
        for i in 0..4 {
            write_be16(&mut multi_tmem, i * 2, 0xF801);
        }
        multi_tmem[32] = 3;
        write_be16(&mut multi_tmem, 2048 + 3 * 8, 0xFFC1);

        // Snapshot 1 (offset 4096): EXACT SAME TMEM addresses, different textures!
        //   RGBA16 texels at tmem=0 are Green (0x07C1),
        //   CI8 index 3 at tmem=4 (byte 32) -> TLUT[3] = Magenta (0xF83F).
        let snap1 = N64_RDP_TMEM_BYTES;
        for i in 0..4 {
            write_be16(&mut multi_tmem, snap1 + i * 2, 0x07C1);
        }
        multi_tmem[snap1 + 32] = 3;
        write_be16(&mut multi_tmem, snap1 + 2048 + 3 * 8, 0xF83F);

        let tmem_marker = |snap_idx: u32| -> (u32, u32) {
            (0x0054_0000u32 | (snap_idx & 0xFFFF), 0x544D_454Du32)
        };

        let rdp_cmds: Vec<(u32, u32)> = vec![
            (0x2D00_0000, ((320u32 << 2) << 12) | (240u32 << 2)),
            (0x2F00_0000 | (2 << 20), 0), // CycleType::Copy
            // Tile 0: RGBA16 at tmem=0, line=1, clamp_s/t=1
            (0x3500_0000 | (2 << 19) | (1 << 9), (1 << 19) | (1 << 9)),
            // LoadTile (0x34) updates sl=0, tl=0, sh=3.0 (12), th=0.0 (no SetTileSize!)
            (0x3400_0000, 12 << 12),
            // Select Snapshot 0 -> draw left rect (20..70, 20..70) => Red!
            tmem_marker(0),
            (
                0x2400_0000 | ((70u32 << 2) << 12) | (70u32 << 2),
                ((20u32 << 2) << 12) | (20u32 << 2),
            ),
            (0, 0),
            // Select Snapshot 1 -> draw middle rect (100..150, 20..70) => Green!
            (0x3400_0000, 12 << 12),
            tmem_marker(1),
            (
                0x2400_0000 | ((150u32 << 2) << 12) | (70u32 << 2),
                ((100u32 << 2) << 12) | (20u32 << 2),
            ),
            (0, 0),
            // Out-of-bounds snapshot index 99 MUST clamp safely to Snapshot 1 (Green)!
            tmem_marker(99),
            (
                0x2400_0000 | ((230u32 << 2) << 12) | (70u32 << 2),
                ((180u32 << 2) << 12) | (20u32 << 2),
            ),
            (0, 0),
            // Tile 1: CI8 at tmem=4, line=1, clamp_s/t=1; switch back to Snapshot 0 (Yellow) then 1 (Magenta)
            (
                0x3500_0000 | (2 << 21) | (1 << 19) | (1 << 9) | 4,
                (1 << 24) | (1 << 19) | (1 << 9),
            ),
            (0x3400_0000, (1 << 24) | (4 << 12)),
            tmem_marker(0),
            (
                0x2400_0000 | ((70u32 << 2) << 12) | (160u32 << 2),
                (1 << 24) | ((20u32 << 2) << 12) | (110u32 << 2),
            ),
            (0, 0),
            tmem_marker(1),
            (
                0x2400_0000 | ((150u32 << 2) << 12) | (160u32 << 2),
                (1 << 24) | ((100u32 << 2) << 12) | (110u32 << 2),
            ),
            (0, 0),
        ];

        let rdp1 = encode_rdp1_packet(320, 240, 2, 1 | (1 << 4), &rdp_cmds);
        let mut cmd = GpuCommandBuffer::with_capacity(16_384);
        cmd.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, N64_PIPELINE_FLAG_COMPUTE_LLE);
        cmd.push_set_uniforms(crate::n64_rdp::N64_RDP_LLE_SLOT, &rdp1);
        cmd.push_set_uniforms(crate::n64_rdp::N64_RDP_TMEM_SLOT, &multi_tmem);
        cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();
        let r_host = host.execute_wgp1(cmd.as_bytes(), 1).unwrap();
        let r_sw = sw.execute_wgp1(cmd.as_bytes(), 1).unwrap();

        for (label, res) in [("host", &r_host), ("sw", &r_sw)] {
            let px = |x: usize, y: usize| -> [u8; 4] {
                let off = (y * 320 + x) * 4;
                [res.rgba[off], res.rgba[off + 1], res.rgba[off + 2], res.rgba[off + 3]]
            };
            let p_snap0 = px(45, 45);
            assert!(
                p_snap0[0] > 240 && p_snap0[1] < 10 && p_snap0[2] < 10,
                "{label}: snap 0 RGBA16 expected Red, got {p_snap0:?}"
            );
            let p_snap1 = px(125, 45);
            assert!(
                p_snap1[0] < 10 && p_snap1[1] > 240 && p_snap1[2] < 10,
                "{label}: snap 1 RGBA16 expected Green, got {p_snap1:?}"
            );
            let p_clamp = px(205, 45);
            assert!(
                p_clamp[0] < 10 && p_clamp[1] > 240 && p_clamp[2] < 10,
                "{label}: clamped snap 99 expected Green, got {p_clamp:?}"
            );
            let p_tlut0 = px(45, 135);
            assert!(
                p_tlut0[0] > 240 && p_tlut0[1] > 240 && p_tlut0[2] < 10,
                "{label}: snap 0 CI8+TLUT expected Yellow, got {p_tlut0:?}"
            );
            let p_tlut1 = px(125, 135);
            assert!(
                p_tlut1[0] > 240 && p_tlut1[1] < 10 && p_tlut1[2] > 240,
                "{label}: snap 1 CI8+TLUT expected Magenta, got {p_tlut1:?}"
            );
        }
        assert_rgba_parity(&r_host.rgba, &r_sw.rgba, 1, "Multi-snapshot TMEM LLE");

        // Backward compatibility: next frame uploads a single 4 KiB snapshot (Blue 0x003F)
        // and references snap_idx=1 -> MUST clamp to snap 0 (Blue) rather than reading stale snap 1!
        let mut single_tmem = [0u8; N64_RDP_TMEM_BYTES];
        for i in 0..4 {
            write_be16(&mut single_tmem, i * 2, 0x003F);
        }
        let rdp_single: Vec<(u32, u32)> = vec![
            (0x2D00_0000, ((320u32 << 2) << 12) | (240u32 << 2)),
            (0x2F00_0000 | (2 << 20), 0),
            (0x3500_0000 | (2 << 19) | (1 << 9), (1 << 19) | (1 << 9)),
            (0x3400_0000, 12 << 12),
            tmem_marker(1), // Must clamp to 0 because only 1 snapshot (4096 B) was uploaded!
            (
                0x2400_0000 | ((70u32 << 2) << 12) | (70u32 << 2),
                ((20u32 << 2) << 12) | (20u32 << 2),
            ),
            (0, 0),
        ];
        let rdp1_single = encode_rdp1_packet(320, 240, 2, 1 | (1 << 4), &rdp_single);
        let mut cmd2 = GpuCommandBuffer::with_capacity(8192);
        cmd2.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        cmd2.push_bind_pipeline(ShaderPipelineId::N64Rdp, N64_PIPELINE_FLAG_COMPUTE_LLE);
        cmd2.push_set_uniforms(crate::n64_rdp::N64_RDP_LLE_SLOT, &rdp1_single);
        cmd2.push_set_uniforms(crate::n64_rdp::N64_RDP_TMEM_SLOT, &single_tmem);
        cmd2.push_end_pass();

        let r2_host = host.execute_wgp1(cmd2.as_bytes(), 1).unwrap();
        let r2_sw = sw.execute_wgp1(cmd2.as_bytes(), 1).unwrap();
        let off = (45 * 320 + 45) * 4;
        for (label, res) in [("single host", &r2_host), ("single sw", &r2_sw)] {
            assert!(
                res.rgba[off] < 10 && res.rgba[off + 1] < 10 && res.rgba[off + 2] > 240,
                "{label}: single 4KiB TMEM expected clamped Blue, got {:?}",
                &res.rgba[off..off + 4]
            );
        }
        assert_rgba_parity(&r2_host.rgba, &r2_sw.rgba, 1, "Single 4KiB TMEM compat");
    }

    #[test]
    fn n64_rdp_compute_lle_set_color_image_zbuffer_routing() {
        // Header fb_origin = 0x0010_0000, zb_origin = 0x0020_0000.
        // 1) SetColorImage(0x0010_0000): Fill background Blue (0x003F_003F).
        // 2) SetColorImage(0x0020_0000): FillRectangle full screen with 0xFFFC_FFFC (max Z = 262143)
        //    -> MUST update mem_z and MUST NOT overwrite Blue mem_color!
        // 3) Still targeting 0x0020_0000: FillRectangle left half (0..159, 0..239) with 0x0000_0000 (Z = 0)
        //    -> MUST set mem_z = 0 on left half and MUST NOT overwrite Blue mem_color!
        // 4) SetColorImage(0x0010_0000): Draw Red Z-buffered triangle across x=[40..280], y=[60..180]
        //    at z_val = 2000 (cur_z = 16000) with z_compare_en | z_update_en:
        //    - Left half (80, 120): cur_z (16000) > mem_z (0) -> rejected -> stays Blue!
        //    - Right half (220, 120): cur_z (16000) <= mem_z (262143) -> passes -> Red!
        let mut rdp_cmds: Vec<(u32, u32)> = vec![
            (0x2D00_0000, ((320u32 << 2) << 12) | (240u32 << 2)),
            (0x2F00_0000 | (3 << 20), 0), // Fill mode
            // Fill Blue into primary color buffer 0x0010_0000
            (0x3F00_0000 | (2 << 19) | 319, 0x0010_0000),
            (0x3700_0000, 0x003F_003F),
            (0x3600_0000 | ((319u32 << 2) << 12) | (239u32 << 2), 0),
            // Route SetColorImage -> zb_origin (0x0020_0000): clear Z to max (0xFFFC)
            (0x3F00_0000 | (2 << 19) | 319, 0x0020_0000),
            (0x3700_0000, 0xFFFC_FFFC),
            (0x3600_0000 | ((319u32 << 2) << 12) | (239u32 << 2), 0),
            // Write near Z = 0 to left half of Z-buffer (still 0x0020_0000!)
            (0x3700_0000, 0x0000_0000),
            (0x3600_0000 | ((159u32 << 2) << 12) | (239u32 << 2), 0),
            // Switch back to color buffer 0x0010_0000
            (0x3F00_0000 | (2 << 19) | 319, 0x0010_0000),
            // 1-Cycle mode with m1a_0 = BLEND_COLOR (Red) + z_compare_en + z_update_en
            (0x3900_0000, 0xFF00_00FF),
            (0x2F00_0000, (2 << 30) | (1 << 4) | (1 << 5)),
        ];
        // FillZbufTriangle (op=0x09, 6 words: 4 edge + 2 Z): x=[40..280], y=[60..180], z=2000
        rdp_cmds.push((
            0x0900_0000 | (1 << 23) | (180u32 << 2),
            ((60u32 << 2) << 16) | (60u32 << 2),
        ));
        rdp_cmds.push((280u32 << 16, 0));
        rdp_cmds.push((40u32 << 16, 0));
        rdp_cmds.push((280u32 << 16, 0));
        rdp_cmds.push((2000u32 << 16, 0));
        rdp_cmds.push((0, 0));

        let rdp1 = encode_rdp1_packet(320, 240, 2, 1 | (1 << 5), &rdp_cmds);
        let mut cmd = GpuCommandBuffer::with_capacity(1024);
        cmd.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        cmd.push_bind_pipeline(ShaderPipelineId::N64Rdp, N64_PIPELINE_FLAG_COMPUTE_LLE);
        cmd.push_set_uniforms(crate::n64_rdp::N64_RDP_LLE_SLOT, &rdp1);
        cmd.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();
        let r_host = host.execute_wgp1(cmd.as_bytes(), 1).unwrap();
        let r_sw = sw.execute_wgp1(cmd.as_bytes(), 1).unwrap();

        for (label, res) in [("host", &r_host), ("sw", &r_sw)] {
            let px = |x: usize, y: usize| -> [u8; 4] {
                let off = (y * 320 + x) * 4;
                [res.rgba[off], res.rgba[off + 1], res.rgba[off + 2], res.rgba[off + 3]]
            };
            // Outside triangle (10, 10): MUST stay Blue (Z-buffer clears did NOT overwrite color!)
            let p_bg = px(10, 10);
            assert!(
                p_bg[0] < 10 && p_bg[1] < 10 && p_bg[2] > 240,
                "{label}: background expected Blue (uncorrupted by Z clear), got {p_bg:?}"
            );
            // Left half inside triangle (80, 120): occluded by Z=0 clear -> stays Blue!
            let p_left = px(80, 120);
            assert!(
                p_left[0] < 10 && p_left[1] < 10 && p_left[2] > 240,
                "{label}: left half expected Z-occluded Blue, got {p_left:?}"
            );
            // Right half inside triangle (220, 120): passed against Z=max -> Red!
            let p_right = px(220, 120);
            assert!(
                p_right[0] > 240 && p_right[1] < 10 && p_right[2] < 10,
                "{label}: right half expected Z-passed Red, got {p_right:?}"
            );
        }
        assert_rgba_parity(&r_host.rgba, &r_sw.rgba, 1, "SetColorImage Z-buffer routing");
    }

    #[test]
    fn n64_rdp_clears_stale_target_on_rtt_only_mode_switch_and_reset() {
        // Frame 1: Compute LLE fills entire 320x240 target bright Red.
        let lle_red_cmds: [(u32, u32); 4] = [
            (0x2D00_0000, ((320u32 << 2) << 12) | (240u32 << 2)),
            (0x2F00_0000 | (3 << 20), 0),
            (0x3700_0000, 0xF801_F801), // Red RGBA5551
            (0x3600_0000 | ((319u32 << 2) << 12) | (239u32 << 2), 0),
        ];
        let rdp1_red = encode_rdp1_packet(320, 240, 2, 1, &lle_red_cmds);
        let mut cmd_lle = GpuCommandBuffer::with_capacity(512);
        cmd_lle.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        cmd_lle.push_bind_pipeline(ShaderPipelineId::N64Rdp, N64_PIPELINE_FLAG_COMPUTE_LLE);
        cmd_lle.push_set_uniforms(crate::n64_rdp::N64_RDP_LLE_SLOT, &rdp1_red);
        cmd_lle.push_end_pass();

        // Build quad vertices for HLE passes
        let make_quad_verts = |rgba: [f32; 4]| -> Vec<u8> {
            let mut v = Vec::new();
            for (x, y) in [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                push_n64_vtx(&mut v, [x, y, 0.0, 1.0], rgba, [0.0, 0.0], [0.0, 0.0]);
            }
            v
        };
        let mut idx_bytes = Vec::new();
        for i in [0u16, 1, 2, 0, 2, 3] {
            idx_bytes.extend_from_slice(&i.to_le_bytes());
        }
        let slot0_plain = pack_n64_slot0(
            [1.0; 4],
            [1.0; 4],
            [0.0; 4],
            [0.0; 4],
            [0, 0, 0, 0],
            320,
            240,
            0,
            1 << 8,
        );

        // HLE RTT-only stream: draws Yellow ONLY into Virtual RTT #1 (NO BeginPass(0)!)
        let verts_yellow = make_quad_verts([1.0, 1.0, 0.0, 1.0]);
        let mut cmd_hle_rtt_only = GpuCommandBuffer::with_capacity(1024);
        cmd_hle_rtt_only.push_begin_pass(1, 3, 0xFF00_0000, 1.0);
        cmd_hle_rtt_only.push_bind_pipeline(ShaderPipelineId::N64Rdp, 0);
        cmd_hle_rtt_only.push_set_viewport(0.0, 0.0, 320.0, 240.0, 0.0, 1.0);
        cmd_hle_rtt_only.push_set_scissor(0, 0, 320, 240);
        cmd_hle_rtt_only.push_set_uniforms(0, &slot0_plain);
        cmd_hle_rtt_only.push_upload_vertices(N64_RDP_VERTEX_STRIDE as u16, 4, &verts_yellow);
        cmd_hle_rtt_only.push_upload_indices(0, 6, &idx_bytes);
        cmd_hle_rtt_only.push_draw_indexed(3, 6, 0, 0);
        cmd_hle_rtt_only.push_end_pass();
        cmd_hle_rtt_only.push_capture_virtual_rtt(1, 0, 0x0100, 320, 240);

        // HLE primary stream: draws Green into primary RT #0
        let verts_green = make_quad_verts([0.0, 1.0, 0.0, 1.0]);
        let mut cmd_hle_green = GpuCommandBuffer::with_capacity(1024);
        cmd_hle_green.push_begin_pass(0, 3, 0xFF00_0000, 1.0);
        cmd_hle_green.push_bind_pipeline(ShaderPipelineId::N64Rdp, 0);
        cmd_hle_green.push_set_viewport(0.0, 0.0, 320.0, 240.0, 0.0, 1.0);
        cmd_hle_green.push_set_scissor(0, 0, 320, 240);
        cmd_hle_green.push_set_uniforms(0, &slot0_plain);
        cmd_hle_green.push_upload_vertices(N64_RDP_VERTEX_STRIDE as u16, 4, &verts_green);
        cmd_hle_green.push_upload_indices(0, 6, &idx_bytes);
        cmd_hle_green.push_draw_indexed(3, 6, 0, 0);
        cmd_hle_green.push_end_pass();

        let mut host = HostWgpuRenderer::new();
        let mut sw = HostWgpuRenderer::new_software_fallback();
        let mid = (120 * 320 + 160) * 4;

        // 1. LLE Red frame
        let f1_host = host.execute_wgp1(cmd_lle.as_bytes(), 1).unwrap();
        let f1_sw = sw.execute_wgp1(cmd_lle.as_bytes(), 1).unwrap();
        assert!(f1_host.rgba[mid] > 240 && f1_sw.rgba[mid] > 240);

        // 2. Toggle LLE -> HLE with RTT-only frame: primary output MUST be cleared black (no Red leak!)
        let f2_host = host.execute_wgp1(cmd_hle_rtt_only.as_bytes(), 1).unwrap();
        let f2_sw = sw.execute_wgp1(cmd_hle_rtt_only.as_bytes(), 1).unwrap();
        for (label, renderer, res) in [("host", &host, &f2_host), ("sw", &sw, &f2_sw)] {
            assert_eq!(
                &res.rgba[mid..mid + 4],
                &[0, 0, 0, 255],
                "{label}: LLE->HLE RTT-only frame leaked stale pixels: {:?}",
                &res.rgba[mid..mid + 4]
            );
            let rtt1 = renderer.virtual_rtt_rgba(1).expect("RTT #1 captured");
            assert!(
                rtt1[mid] > 240 && rtt1[mid + 1] > 240 && rtt1[mid + 2] < 10,
                "{label}: RTT #1 expected Yellow, got {:?}",
                &rtt1[mid..mid + 4]
            );
        }
        assert_rgba_parity(&f2_host.rgba, &f2_sw.rgba, 0, "LLE->HLE RTT-only clear");

        // 3. Same-mode HLE Green primary frame -> HLE RTT-only frame: MUST NOT leak Green!
        let f3_host = host.execute_wgp1(cmd_hle_green.as_bytes(), 1).unwrap();
        let f3_sw = sw.execute_wgp1(cmd_hle_green.as_bytes(), 1).unwrap();
        assert!(f3_host.rgba[mid + 1] > 240 && f3_sw.rgba[mid + 1] > 240);

        let f4_host = host.execute_wgp1(cmd_hle_rtt_only.as_bytes(), 1).unwrap();
        let f4_sw = sw.execute_wgp1(cmd_hle_rtt_only.as_bytes(), 1).unwrap();
        for (label, res) in [("host", &f4_host), ("sw", &f4_sw)] {
            assert_eq!(
                &res.rgba[mid..mid + 4],
                &[0, 0, 0, 255],
                "{label}: HLE->HLE RTT-only frame leaked Green pixels: {:?}",
                &res.rgba[mid..mid + 4]
            );
        }
        assert_rgba_parity(&f4_host.rgba, &f4_sw.rgba, 0, "HLE->HLE RTT-only clear");

        // 4. `reset_3d_state()` (used on `load_system`) clears RTTs + target_3d cleanly.
        let _ = host.execute_wgp1(cmd_hle_green.as_bytes(), 1).unwrap();
        let _ = sw.execute_wgp1(cmd_hle_green.as_bytes(), 1).unwrap();
        host.reset_3d_state();
        sw.reset_3d_state();
        assert!(host.virtual_rtt_rgba(1).is_none());
        assert!(sw.virtual_rtt_rgba(1).is_none());

        let f5_host = host.execute_wgp1(cmd_hle_rtt_only.as_bytes(), 1).unwrap();
        let f5_sw = sw.execute_wgp1(cmd_hle_rtt_only.as_bytes(), 1).unwrap();
        assert_eq!(&f5_host.rgba[mid..mid + 4], &[0, 0, 0, 255]);
        assert_eq!(&f5_sw.rgba[mid..mid + 4], &[0, 0, 0, 255]);
        assert_rgba_parity(&f5_host.rgba, &f5_sw.rgba, 0, "Post reset_3d_state clear");
    }
}
