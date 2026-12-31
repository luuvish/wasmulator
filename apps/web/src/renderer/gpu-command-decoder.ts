// SPDX-License-Identifier: MIT
// Zero-copy binary decoder & encoder for the locked WGP1 v1 GpuCommandBuffer stream,
// SHADER_NDS_3D vertex/uniform layout helpers, non-blocking async 1-frame-delayed Virtual RTT
// readback cache, and deterministic CPU reference rasterizer + WebGPU/WebGL2 PSNR parity helper.

import { ShaderPipelineId, TextureHashCache, type Gpu3dExecutionMetrics } from "./types.js";

export const WGP1_MAGIC = [0x57, 0x47, 0x50, 0x31] as const; // "WGP1"
export const WGP1_VERSION = 1;
export const WGP1_HEADER_BYTES = 12;

export const NDS_3D_BASE_WIDTH = 256;
export const NDS_3D_BASE_HEIGHT = 192;
export const NDS_3D_VERTEX_STRIDE_BYTES = 48; // 12 x f32 LE
export const NDS_3D_UNIFORM_SLOT0_BYTES = 64;
export const NDS_3D_UNIFORM_SLOT1_BYTES = 640;

export const PSP_GU_BASE_WIDTH = 480;
export const PSP_GU_BASE_HEIGHT = 272;
export const PSP_GU_VERTEX_STRIDE_BYTES = 64; // 16 x f32 LE
export const PSP_GU_UNIFORM_SLOT0_BYTES = 128;

export const PSX_3D_BASE_WIDTH = 320;
export const PSX_3D_BASE_HEIGHT = 240;
export const PSX_3D_MIN_WIDTH = 256;
export const PSX_3D_MIN_HEIGHT = 240;
export const PSX_3D_MAX_WIDTH = 640;
export const PSX_3D_MAX_HEIGHT = 480;
export const PSX_VRAM_WIDTH = 1024;
export const PSX_VRAM_HEIGHT = 512;
export const PSX_VRAM_BYTES = PSX_VRAM_WIDTH * PSX_VRAM_HEIGHT * 2; // 1 MiB VRAM
export const PSX_3D_VERTEX_STRIDE_BYTES = 48; // 12 x f32 LE
export const PSX_3D_UNIFORM_SLOT0_BYTES = 64;

export const N64_RDP_BASE_WIDTH = 320;
export const N64_RDP_BASE_HEIGHT = 240;
export const N64_RDP_MIN_WIDTH = 160;
export const N64_RDP_MIN_HEIGHT = 120;
export const N64_RDP_MAX_WIDTH = 640;
export const N64_RDP_MAX_HEIGHT = 480;
export const N64_RDP_VERTEX_STRIDE_BYTES = 48; // 12 x f32 LE: pos(vec4), color(vec4), uv(vec2), fog_z(vec2)
export const N64_RDP_UNIFORM_SLOT0_BYTES = 96; // 4x vec4<f32> + vec4<u32> + vec4<f32>
export const N64_RDP_LLE_SLOT = 4;
export const N64_RDP_TMEM_SLOT = 5;
export const N64_RDP_TMEM_BYTES = 4096;
export const N64_RDP1_MAGIC = 0x31504452; // "RDP1" LE
export const N64_RDP1_HEADER_BYTES = 32; // 8 x u32 LE

export const DC_PVR2_BASE_WIDTH = 640;
export const DC_PVR2_BASE_HEIGHT = 480;
export const DC_PVR2_MIN_WIDTH = 320;
export const DC_PVR2_MIN_HEIGHT = 240;
export const DC_PVR2_MAX_WIDTH = 640;
export const DC_PVR2_MAX_HEIGHT = 480;
export const DC_PVR2_VERTEX_STRIDE_BYTES = 64; // 16 x f32 LE: pos(vec4), base_color(vec4), offset_color(vec4), uv_flags(vec4)
export const DC_PVR2_UNIFORM_SLOT0_BYTES = 96; // fog_color, fog_vertex_color, blend_modes(u32x4), pvr_params, fog_params, flags_ext(u32x4)
export const DC_PVR2_UNIFORM_SLOT1_BYTES = 512; // 128 x f32 LE PowerVR2 hardware fog table
export const DC_PVR2_FOG_TABLE_ENTRIES = 128;

export const SATURN_VDP1_BASE_WIDTH = 320;
export const SATURN_VDP1_BASE_HEIGHT = 224;
export const SATURN_VDP1_MIN_WIDTH = 16;
export const SATURN_VDP1_MIN_HEIGHT = 16;
export const SATURN_VDP1_MAX_WIDTH = 704;
export const SATURN_VDP1_MAX_HEIGHT = 512;
export const SATURN_VDP1_VERTEX_STRIDE_BYTES = 48; // 12 x f32 LE: pos(vec4), uv_tex(vec4), gouraud_color(vec4)
export const SATURN_VDP1_UNIFORM_SLOT0_BYTES = 64; // viewport_params, clip_rect, color_offset, flags_ext(u32x4)

export const NDS_VIRTUAL_RTT_POOL_SIZE = 4; // rtt_id 0..3 (NDS VRAM Banks A..D)
export const PSP_VIRTUAL_RTT_POOL_SIZE = 8; // render_target_id 1..8 (PSP Virtual EDRAM RTTs)
export const PSX_VIRTUAL_RTT_POOL_SIZE = 8; // render_target_id 1..8 (PSX 1 MiB VRAM Virtual RTTs)
export const N64_VIRTUAL_RTT_POOL_SIZE = 8; // render_target_id 1..8 (N64 Virtual RDRAM RTTs)
export const DC_VIRTUAL_RTT_POOL_SIZE = 8; // render_target_id 1..8 (DC PowerVR2 Virtual RTTs)
export const SATURN_VIRTUAL_RTT_POOL_SIZE = 4; // render_target_id 1..4 (Saturn VDP1 Virtual RTTs)
export const VIRTUAL_RTT_POOL_SIZE = 8; // Shared pool capacity (>= 8 for PSP, PSX, N64, DC & Saturn RTTs)

/** Exact wire opcodes matching `crates/core/api/src/video.rs::GpuCommandOpcode`. */
export const enum GpuCommandOpcode {
  Nop = 0x0000,
  BeginPass = 0x0001,
  EndPass = 0x0002,
  BindPipeline = 0x0003,
  SetViewport = 0x0004,
  SetScissor = 0x0005,
  UploadTexture = 0x0006,
  BindTexture = 0x0007,
  SetUniforms = 0x0008,
  UploadVertices = 0x0009,
  UploadIndices = 0x000a,
  DrawArrays = 0x000b,
  DrawIndexed = 0x000c,
  BindVirtualRtt = 0x000d,
  CaptureVirtualRtt = 0x000e,
}

export const enum GpuPrimitiveTopology {
  PointList = 0,
  LineList = 1,
  LineStrip = 2,
  TriangleList = 3,
  TriangleStrip = 4,
}

export const enum GpuIndexFormat {
  Uint16 = 0,
  Uint32 = 1,
}

/** Packed integer flags stored in vertex `attr.x` (exact integer-valued f32 <= 2^17). */
export const NDS_3D_ATTR_BIT = {
  TEXTURED: 1 << 0,
  POLY_MODE_SHIFT: 1,
  POLY_MODE_MASK: 0b11 << 1,
  FOG_ENABLE: 1 << 3,
  ALPHA_TEST: 1 << 4,
  TRANSLUCENT: 1 << 5,
  POLY_ID_SHIFT: 6,
  POLY_ID_MASK: 0x3f << 6,
} as const;

/** NDS DISP3DCNT control bits matching Uniform Slot 0 `disp3dcnt`. */
export const NDS_DISP3DCNT_BIT = {
  TEXTURE_MAPPING: 1 << 0,
  SHADING_HIGHLIGHT: 1 << 1,
  ALPHA_TEST: 1 << 2,
  ALPHA_BLENDING: 1 << 3,
  ANTIALIASING: 1 << 4,
  EDGE_MARKING: 1 << 5,
  FOG_ALPHA_ONLY: 1 << 6,
  FOG_ENABLE: 1 << 7,
} as const;

/** Texture sampling flags inside `UploadTexture.flags` for SHADER_NDS_3D. */
export const NDS_TEX_FLAG = {
  REPEAT_S: 1 << 0,
  REPEAT_T: 1 << 1,
  FLIP_S: 1 << 2,
  FLIP_T: 1 << 3,
} as const;

/** Texture sampling flags inside `UploadTexture.flags` for SHADER_PSP_GU. */
export const PSP_TEX_FLAG = {
  CLAMP_U: 1 << 0,
  CLAMP_V: 1 << 1,
  NEAREST: 1 << 2,
} as const;

/** PSP GE Texture Function (`TFX`) modes packed in `attr.x` bits 1..=3. */
export const PSP_TEX_FUNC = {
  MODULATE: 0,
  DECAL: 1,
  BLEND: 2,
  REPLACE: 3,
  ADD: 4,
} as const;

/** PSP GE Alpha Test comparison functions (`0..=7`). */
export const PSP_ALPHA_FUNC = {
  NEVER: 0,
  ALWAYS: 1,
  EQUAL: 2,
  NOTEQUAL: 3,
  LESS: 4,
  LEQUAL: 5,
  GREATER: 6,
  GEQUAL: 7,
} as const;

/** PSP GE Color Test comparison functions (`0..=3`). */
export const PSP_COLOR_FUNC = {
  NEVER: 0,
  ALWAYS: 1,
  EQUAL: 2,
  NOTEQUAL: 3,
} as const;

/**
 * Packed integer flags stored in SHADER_PSP_GU vertex `attr.x` (exact integer-valued f32 <= 2^22).
 * Shared byte-for-byte with `crates/chips/psp-ge/`.
 */
export const PSP_GU_ATTR_BIT = {
  TEXTURED: 1 << 0,
  TEX_FUNC_SHIFT: 1,
  TEX_FUNC_MASK: 0b111 << 1,
  TEX_ALPHA: 1 << 4,
  TEX_COLOR_DOUBLE: 1 << 5,
  FOG_ENABLE: 1 << 6,
  ALPHA_TEST_ENABLE: 1 << 7,
  ALPHA_FUNC_SHIFT: 8,
  ALPHA_FUNC_MASK: 0b111 << 8,
  COLOR_TEST_ENABLE: 1 << 11,
  COLOR_FUNC_SHIFT: 12,
  COLOR_FUNC_MASK: 0b11 << 12,
  THROUGH_MODE: 1 << 14,
  SEPARATE_SPECULAR: 1 << 15,
  CLAMP_U: 1 << 16,
  CLAMP_V: 1 << 17,
  NEAREST_FILTER: 1 << 18,
} as const;

/** PSP GE global render-state bits packed in Uniform Slot 0 `gu_flags` (offset 0..4). */
export const PSP_GU_FLAG_BIT = {
  TEX: 1 << 0,
  LIGHT: 1 << 1,
  FOG: 1 << 2,
  ALPHA_TEST: 1 << 3,
  ALPHA_BLEND: 1 << 4,
  DEPTH_TEST: 1 << 5,
  COLOR_TEST: 1 << 6,
  STENCIL_TEST: 1 << 7,
  CLEAR_MODE: 1 << 8,
} as const;

/** PSX GPU semi-transparency pipeline blend modes (BindPipeline.flags bits 0..2 & Uniform Slot 0 `blend_mode`). */
export const PSX_BLEND_MODE = {
  OPAQUE: 0,
  HALF_ADD: 1, // Mode 0: 0.5*B + 0.5*F
  ADD: 2, // Mode 1: B + F
  SUBTRACT: 3, // Mode 2: B - F
  ADD_QUARTER: 4, // Mode 3: B + 0.25*F
} as const;

/** PSX GPU `BindPipeline(ShaderPipelineId.Psx3d, flags)` bit definitions. */
export const PSX_PIPELINE_FLAG = {
  BLEND_MODE_MASK: 0x0007,
  MASK_CHECK: 1 << 3, // GP0(E6) bit 1: preserve pixels with mask bit = 1
  FORCE_MASK: 1 << 4, // GP0(E6) bit 0: set mask bit = 1 on drawn pixels
  OPAQUE_ONLY: 1 << 5, // Mode 2 pass 1: draw STP=0 texels only
  SEMI_ONLY: 1 << 6, // Mode 2 pass 2: draw STP=1 texels only
  DEPTH_TEST: 1 << 7, // Optional PGXP Z-buffer depth test (default 0 = painter's order)
} as const;

/** PSX texture source depth tags packed in vertex `attr.x` bits 9..=10. */
export const PSX_TEX_DEPTH = {
  CLUT4: 0,
  CLUT8: 1,
  DIRECT15: 2,
  VIRTUAL_RTT: 3,
} as const;

/** Texture sampling flags inside `UploadTexture.flags` for SHADER_PSX_3D. */
export const PSX_TEX_FLAG = {
  REPEAT_U: 1 << 0,
  REPEAT_V: 1 << 1,
  LINEAR: 1 << 2,
} as const;

/**
 * Packed integer primitive flags stored in SHADER_PSX_3D vertex `attr.x` (exact integer f32 <= 2^16).
 * Shared bit-for-bit with Wave 2 `crates/systems/sys-psx`.
 */
export const PSX_3D_ATTR_BIT = {
  TEXTURED: 1 << 0,
  RAW_TEXTURE: 1 << 1,
  SEMI_TRANSPARENT: 1 << 2,
  SEMI_MODE_SHIFT: 3,
  SEMI_MODE_MASK: 0b11 << 3,
  DITHER: 1 << 5,
  GOURAUD: 1 << 6,
  CHECK_MASK: 1 << 7,
  SET_MASK: 1 << 8,
  TEX_DEPTH_SHIFT: 9,
  TEX_DEPTH_MASK: 0b11 << 9,
  ALPHA_TEST_DISCARD: 1 << 11,
} as const;

/** PSX GPU global control bits packed in Uniform Slot 0 `psx_flags` (offset 0..4). */
export const PSX_3D_FLAG_BIT = {
  PGXP_ENABLED: 1 << 0,
  DITHER_ENABLED: 1 << 1,
  TRUE_COLOR_24: 1 << 2,
  MASK_CHECK: 1 << 3,
  FORCE_MASK: 1 << 4,
  TEXTURE_DISABLE: 1 << 5,
  INTERLACED_BOB: 1 << 6,
  OPAQUE_PASS_ONLY: 1 << 7,
  SEMI_PASS_ONLY: 1 << 8,
} as const;

/** Exact PS1 4x4 hardware Bayer dither offset matrix (row-major, signed offsets in [-4, +3]). */
export const PSX_BAYER_4X4_TABLE: readonly number[] = [
  -4, 0, -3, 1,
  2, -2, 3, -1,
  -3, 1, -4, 0,
  3, -1, 2, -2,
];

/** Locked N64 RDP `BindPipeline(ShaderPipelineId.N64Rdp = 4, flags)` bits matching `crates/chips/n64-rcp`. */
export const N64_PIPELINE_FLAG = {
  COMPUTE_LLE: 1 << 0, // WebGPU Compute Parallel LLE RDP preferred
  VI_AA_DIVOT: 1 << 1, // VI Anti-Aliasing + Divot filter
  VI_GAMMA: 1 << 2, // VI Gamma filter
  WIDESCREEN_16_9: 1 << 3, // Optional 16:9 widescreen mode
} as const;

/** Locked N64 RDP Slot 0 `vi_flags[2]` (`tex_flags`) bit layout matching `crates/chips/n64-rcp`. */
export const N64_TEX_FLAG = {
  TEXTURED: 1 << 0,
  CLAMP_S: 1 << 1,
  CLAMP_T: 1 << 2,
  MIRROR_S: 1 << 3,
  MIRROR_T: 1 << 4,
  BILINEAR: 1 << 5,
  FOG_ENABLE: 1 << 6,
} as const;

/** Locked N64 RDP Slot 0 `vi_flags[3]` (`vi_ctrl`) bit layout matching `crates/chips/n64-rcp`. */
export const N64_VI_CTRL_FLAG = {
  AA_DIVOT: 1 << 0,
  GAMMA: 1 << 1,
  WIDESCREEN_16_9: 1 << 2,
  INTERNAL_SCALE_SHIFT: 8,
  INTERNAL_SCALE_MASK: 0x0f << 8,
} as const;

/** Locked N64 RDP Slot 4 `"RDP1"` header `flags` bits matching `crates/chips/n64-rcp`. */
export const N64_RDP1_FLAG = {
  INTERNAL_SCALE_MASK: 0x0f,
  TMEM_DIRTY: 1 << 4,
  ZBUF_ENABLE: 1 << 5,
} as const;

/** Locked multi-snapshot TMEM switch marker encoded inside RDP Nop (`0x00`) words. */
export const N64_RDP_TMEM_MARKER_HI_PREFIX = 0x0054;
export const N64_RDP_TMEM_MARKER_LO = 0x544d454d; // ASCII "TMEM"

/** N64 RDP 64-bit command opcodes (bits 56..61, i.e. `(hi >>> 24) & 0x3f`). */
export const N64_RDP_CMD = {
  NOP: 0x00,
  FILL_TRIANGLE: 0x08,
  FILL_ZBUF_TRIANGLE: 0x09,
  TEXTURE_TRIANGLE: 0x0a,
  TEXTURE_ZBUF_TRIANGLE: 0x0b,
  SHADE_TRIANGLE: 0x0c,
  SHADE_ZBUF_TRIANGLE: 0x0d,
  SHADE_TEXTURE_TRIANGLE: 0x0e,
  SHADE_TEXTURE_ZBUF_TRIANGLE: 0x0f,
  TEXTURE_RECTANGLE: 0x24,
  TEXTURE_RECTANGLE_FLIP: 0x25,
  SYNC_LOAD: 0x26,
  SYNC_PIPE: 0x27,
  SYNC_TILE: 0x28,
  SYNC_FULL: 0x29,
  SET_SCISSOR: 0x2d,
  SET_PRIM_DEPTH: 0x2e,
  SET_OTHER_MODES: 0x2f,
  LOAD_TLUT: 0x30,
  SET_TILE_SIZE: 0x32,
  LOAD_BLOCK: 0x33,
  LOAD_TILE: 0x34,
  SET_TILE: 0x35,
  FILL_RECTANGLE: 0x36,
  SET_FILL_COLOR: 0x37,
  SET_FOG_COLOR: 0x38,
  SET_BLEND_COLOR: 0x39,
  SET_PRIM_COLOR: 0x3a,
  SET_ENV_COLOR: 0x3b,
  SET_COMBINE: 0x3c,
  SET_TEXTURE_IMAGE: 0x3d,
  SET_Z_IMAGE: 0x3e,
  SET_COLOR_IMAGE: 0x3f,
} as const;

/** Locked PowerVR2 list types (`BindPipeline(5, flags)` bits `0..2`). */
export const DC_LIST_TYPE = {
  OPAQUE: 0,
  OPAQUE_MV: 1,
  TRANSLUCENT: 2,
  TRANSLUCENT_MV: 3,
  PUNCH_THROUGH: 4,
} as const;

/** Locked `BindPipeline(ShaderPipelineId.DcPvr2 = 5, flags)` bit layout matching `crates/chips/dc-pvr2`. */
export const DC_PIPELINE_FLAG = {
  LIST_TYPE_MASK: 0x0007,
  DEPTH_WRITE: 1 << 3,
  DEPTH_FUNC_SHIFT: 4,
  DEPTH_FUNC_MASK: 0x0070,
  USE_ALPHA: 1 << 7,
  TEXTURED: 1 << 8,
  OFFSET_COLOR: 1 << 9,
  FOG_MODE_SHIFT: 10,
  FOG_MODE_MASK: 0x0c00,
  OIT_PREFERRED: 1 << 12,
  SHADOW_AFFECTED: 1 << 13,
  CULL_MODE_SHIFT: 14,
  CULL_MODE_MASK: 0xc000,
} as const;

/** Locked PowerVR2 reverse-Z (`1/w`) depth comparison functions (`0..=7`). */
export const DC_DEPTH_FUNC = {
  NEVER: 0,
  LESS: 1,
  EQUAL: 2,
  LEQUAL: 3,
  GREATER: 4,
  NOTEQUAL: 5,
  GEQUAL: 6,
  ALWAYS: 7,
} as const;

/** Locked PowerVR2 face culling modes (`0..=3`). */
export const DC_CULL_MODE = {
  NONE: 0,
  SMALL: 1,
  CULL_CCW: 2,
  CULL_CW: 3,
} as const;

/** Locked PowerVR2 fog modes (`0..=3`). */
export const DC_FOG_MODE = {
  TABLE: 0,
  VERTEX: 1,
  OFF: 2,
  TABLE2: 3,
} as const;

/** Locked PowerVR2 texture environment modes (`uv_flags.z`: `0..=3`). */
export const DC_TEX_ENV_MODE = {
  DECAL: 0,
  MODULATE: 1,
  DECAL_ALPHA: 2,
  MODULATE_ALPHA: 3,
} as const;

/** Locked PowerVR2 alpha blending factors (`blend_modes.x/y`: `0..=7`). */
export const DC_BLEND_FACTOR = {
  ZERO: 0,
  ONE: 1,
  OTHER_COLOR: 2,
  INV_OTHER_COLOR: 3,
  SRC_ALPHA: 4,
  INV_SRC_ALPHA: 5,
  DST_ALPHA: 6,
  INV_DST_ALPHA: 7,
} as const;

/** Locked PowerVR2 modifier volume polygon tags (`offset_color.a` on lists `1` and `3`). */
export const DC_MV_TAG = {
  OTHER: 0,
  FIRST_POLYGON_INCLUDE: 1,
  LAST_POLYGON_EXCLUDE: 2,
} as const;

/** Locked PowerVR2 `UploadTexture.flags` (`DC_TEX_FLAG`) bit layout. */
export const DC_TEX_FLAG = {
  CLAMP_U: 1 << 0,
  CLAMP_V: 1 << 1,
  FLIP_U: 1 << 2,
  FLIP_V: 1 << 3,
  BILINEAR: 1 << 4,
  IGNORE_TEX_ALPHA: 1 << 5,
  MIPMAPPED: 1 << 6,
  PVR_FMT_SHIFT: 8,
  PVR_FMT_MASK: 0x0f00,
} as const;

/** Locked PowerVR2 Slot 0 `flags_ext[3]` (`display_ctrl`) bit layout. */
export const DC_DISPLAY_CTRL_FLAG = {
  VGA: 1 << 0,
  WIDESCREEN_16_9: 1 << 1,
  OIT_ENABLED: 1 << 2,
  MODIFIER_VOLUMES: 1 << 3,
} as const;

/** Locked Sega Saturn `SHADER_SATURN_VDP1` (`ShaderPipelineId = 6`) pass kinds (`flags_ext[0]`). */
export const SATURN_PASS_KIND = {
  VDP1_RTT: 0,
  VDP2_COMPOSITE: 1,
  DIRECT_PRESENT: 2,
} as const;

/** Locked Sega Saturn `SHADER_SATURN_VDP1` blend modes (`flags_ext[1]` & `BindPipeline.flags` bits 0..2). */
export const SATURN_BLEND_MODE = {
  OPAQUE: 0,
  HALF_TRANS: 1,
  ADDITIVE: 2,
  RATIO_ALPHA: 3,
  SHADOW: 4,
} as const;

/** Locked Sega Saturn vertex `uv_tex.z` (`tex_mode_f`) modes (`0..3`). */
export const SATURN_TEX_MODE = {
  UNTEXTURED: 0,
  VDP1_TEXTURED: 1,
  VDP2_LAYER: 2,
  VDP1_RTT_BLIT: 3,
} as const;

/** Locked Sega Saturn vertex `uv_tex.w` (`mesh_flags_f`) bitmask (`0..5`). */
export const SATURN_MESH_FLAG = {
  MESH_DITHER: 1 << 0,
  MESH_SMOOTH: 1 << 1,
  HALF_LUM: 1 << 2,
  HALF_TRANS: 1 << 3,
  GOURAUD: 1 << 4,
  SHADOW: 1 << 5,
} as const;

/** Locked Sega Saturn Slot 0 `flags_ext[2]` (`flags`) bitmask. */
export const SATURN_UNIFORM_FLAG = {
  CLIP_INSIDE: 1 << 0,
  CLIP_OUTSIDE: 1 << 1,
  VDP1_MESH_SMOOTH: 1 << 2,
  CRAM_SHADOW: 1 << 3,
} as const;

/**
 * Locked Sega Saturn `BindPipeline(ShaderPipelineId.SaturnVdp1 = 6, flags)` bit layout
 * shared with `crates/chips/saturn-vdp`:
 * - bits `0..=2`: `blend_mode` (`0=opaque, 1=half_trans, 2=additive, 3=ratio_alpha, 4=shadow`)
 * - bits `3..=4`: `pass_kind` (`0=VDP1_RTT, 1=VDP2_COMPOSITE, 2=DIRECT_PRESENT`)
 * - bits `5..=8`: `flags_ext[2]` (`clip_inside, clip_outside, vdp1_mesh_smooth, cram_shadow`)
 */
export const SATURN_PIPELINE_FLAG = {
  BLEND_MODE_MASK: 0x0007,
  PASS_KIND_SHIFT: 3,
  PASS_KIND_MASK: 0x0018,
  UNIFORM_FLAGS_SHIFT: 5,
  UNIFORM_FLAGS_MASK: 0x01e0,
} as const;

/**
 * CaptureVirtualRtt flags:
 * - Bits 0..=2 carry NDS DISPCAPCNT hardware metadata (`bit0 = source_a_3d_only`, `bits1..2 = capture_mode`).
 * - Bit 8 (`0x0100`) opts into non-blocking 1-frame-delayed async CPU readback for direct guest VRAM reads.
 */
export const CAPTURE_RTT_FLAG = {
  SOURCE_A_3D_ONLY: 1 << 0,
  CAPTURE_MODE_MASK: 0b11 << 1,
  ASYNC_CPU_READBACK: 1 << 8,
} as const;

export type DecodedGpuCommand =
  | { readonly opcode: GpuCommandOpcode.Nop; readonly flags: number }
  | {
      readonly opcode: GpuCommandOpcode.BeginPass;
      readonly flags: number;
      readonly renderTargetId: number;
      readonly clearFlags: number;
      readonly clearRgba: number;
      readonly clearDepth: number;
    }
  | { readonly opcode: GpuCommandOpcode.EndPass; readonly flags: number }
  | {
      readonly opcode: GpuCommandOpcode.BindPipeline;
      readonly flags: number;
      readonly pipelineId: ShaderPipelineId;
    }
  | {
      readonly opcode: GpuCommandOpcode.SetViewport;
      readonly flags: number;
      readonly x: number;
      readonly y: number;
      readonly width: number;
      readonly height: number;
      readonly minDepth: number;
      readonly maxDepth: number;
    }
  | {
      readonly opcode: GpuCommandOpcode.SetScissor;
      readonly flags: number;
      readonly x: number;
      readonly y: number;
      readonly width: number;
      readonly height: number;
    }
  | {
      readonly opcode: GpuCommandOpcode.UploadTexture;
      readonly flags: number;
      readonly contentHash: bigint;
      readonly width: number;
      readonly height: number;
      readonly format: number;
      readonly texFlags: number;
      readonly data: Uint8Array;
    }
  | {
      readonly opcode: GpuCommandOpcode.BindTexture;
      readonly flags: number;
      readonly slot: number;
      readonly contentHash: bigint;
    }
  | {
      readonly opcode: GpuCommandOpcode.SetUniforms;
      readonly flags: number;
      readonly slot: number;
      readonly data: Uint8Array;
    }
  | {
      readonly opcode: GpuCommandOpcode.UploadVertices;
      readonly flags: number;
      readonly strideBytes: number;
      readonly vertexCount: number;
      readonly data: Uint8Array;
    }
  | {
      readonly opcode: GpuCommandOpcode.UploadIndices;
      readonly flags: number;
      readonly indexFormat: GpuIndexFormat;
      readonly indexCount: number;
      readonly data: Uint8Array;
    }
  | {
      readonly opcode: GpuCommandOpcode.DrawArrays;
      readonly flags: number;
      readonly topology: GpuPrimitiveTopology;
      readonly firstVertex: number;
      readonly vertexCount: number;
    }
  | {
      readonly opcode: GpuCommandOpcode.DrawIndexed;
      readonly flags: number;
      readonly topology: GpuPrimitiveTopology;
      readonly indexCount: number;
      readonly firstIndex: number;
      readonly baseVertex: number;
    }
  | {
      readonly opcode: GpuCommandOpcode.BindVirtualRtt;
      readonly flags: number;
      readonly slot: number;
      readonly rttId: number;
    }
  | {
      readonly opcode: GpuCommandOpcode.CaptureVirtualRtt;
      readonly flags: number;
      readonly rttId: number;
      readonly sourceDisplayId: number;
      readonly width: number;
      readonly height: number;
    };

export interface DecodedGpuStreamSummary {
  readonly valid: boolean;
  readonly version: number;
  readonly declaredCommands: number;
  readonly decodedCommands: number;
  readonly bytesConsumed: number;
}

export interface Nds3dUniformSlot0Data {
  disp3dcnt: number;
  alphaTestRef: number;
  wBuffer: number;
  internalScale: number;
  fogColor: [number, number, number, number];
  fogOffset: number;
  fogShift: number;
  fogEnable: number;
  edgeEnable: number;
  clearColor: [number, number, number, number];
}

export interface Nds3dUniformSlot1Data {
  toonTable: Array<[number, number, number, number]>; // 32 entries
  edgeColors: Array<[number, number, number, number]>; // 8 entries
}

export interface PspGuVertexAttrOptions {
  textured?: boolean;
  texFunc?: 0 | 1 | 2 | 3 | 4;
  texAlpha?: boolean;
  texColorDouble?: boolean;
  fogEnable?: boolean;
  alphaTestEnable?: boolean;
  alphaFunc?: 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7;
  colorTestEnable?: boolean;
  colorFunc?: 0 | 1 | 2 | 3;
  throughMode?: boolean;
  separateSpecular?: boolean;
  clampU?: boolean;
  clampV?: boolean;
  nearestFilter?: boolean;
}

export interface PspGuUniformSlot0Data {
  guFlags: number;
  alphaRef: number; // 0..255
  alphaMask: number; // 0..255
  alphaFunc: number; // 0..7
  internalScale: number; // 1..4
  colorTestRef: number; // 0x00BBGGRR
  colorTestMask: number; // 0x00BBGGRR
  texEnvColor: [number, number, number, number];
  fogColor: [number, number, number, number];
  fogParams: [number, number, number, number]; // [fog_end, fog_dist, fog_enable, 0.0]
  ambientColor: [number, number, number, number];
  clearColor: [number, number, number, number];
  blendFixA: [number, number, number, number];
  blendFixB: [number, number, number, number];
}

export function packPspGuVertexAttr(opts: PspGuVertexAttrOptions): number {
  let bits = 0;
  if (opts.textured) bits |= PSP_GU_ATTR_BIT.TEXTURED;
  bits |= ((opts.texFunc ?? 0) & 7) << PSP_GU_ATTR_BIT.TEX_FUNC_SHIFT;
  if (opts.texAlpha) bits |= PSP_GU_ATTR_BIT.TEX_ALPHA;
  if (opts.texColorDouble) bits |= PSP_GU_ATTR_BIT.TEX_COLOR_DOUBLE;
  if (opts.fogEnable) bits |= PSP_GU_ATTR_BIT.FOG_ENABLE;
  if (opts.alphaTestEnable) bits |= PSP_GU_ATTR_BIT.ALPHA_TEST_ENABLE;
  bits |= ((opts.alphaFunc ?? PSP_ALPHA_FUNC.ALWAYS) & 7) << PSP_GU_ATTR_BIT.ALPHA_FUNC_SHIFT;
  if (opts.colorTestEnable) bits |= PSP_GU_ATTR_BIT.COLOR_TEST_ENABLE;
  bits |= ((opts.colorFunc ?? PSP_COLOR_FUNC.ALWAYS) & 3) << PSP_GU_ATTR_BIT.COLOR_FUNC_SHIFT;
  if (opts.throughMode) bits |= PSP_GU_ATTR_BIT.THROUGH_MODE;
  if (opts.separateSpecular) bits |= PSP_GU_ATTR_BIT.SEPARATE_SPECULAR;
  if (opts.clampU) bits |= PSP_GU_ATTR_BIT.CLAMP_U;
  if (opts.clampV) bits |= PSP_GU_ATTR_BIT.CLAMP_V;
  if (opts.nearestFilter) bits |= PSP_GU_ATTR_BIT.NEAREST_FILTER;
  return bits;
}

export function unpackPspGuVertexAttr(rawAttrX: number): Required<PspGuVertexAttrOptions> {
  const bits = Math.max(0, Math.floor(rawAttrX + 0.5)) >>> 0;
  return {
    textured: (bits & PSP_GU_ATTR_BIT.TEXTURED) !== 0,
    texFunc: (((bits >>> PSP_GU_ATTR_BIT.TEX_FUNC_SHIFT) & 7) as 0 | 1 | 2 | 3 | 4),
    texAlpha: (bits & PSP_GU_ATTR_BIT.TEX_ALPHA) !== 0,
    texColorDouble: (bits & PSP_GU_ATTR_BIT.TEX_COLOR_DOUBLE) !== 0,
    fogEnable: (bits & PSP_GU_ATTR_BIT.FOG_ENABLE) !== 0,
    alphaTestEnable: (bits & PSP_GU_ATTR_BIT.ALPHA_TEST_ENABLE) !== 0,
    alphaFunc: (((bits >>> PSP_GU_ATTR_BIT.ALPHA_FUNC_SHIFT) & 7) as 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7),
    colorTestEnable: (bits & PSP_GU_ATTR_BIT.COLOR_TEST_ENABLE) !== 0,
    colorFunc: (((bits >>> PSP_GU_ATTR_BIT.COLOR_FUNC_SHIFT) & 3) as 0 | 1 | 2 | 3),
    throughMode: (bits & PSP_GU_ATTR_BIT.THROUGH_MODE) !== 0,
    separateSpecular: (bits & PSP_GU_ATTR_BIT.SEPARATE_SPECULAR) !== 0,
    clampU: (bits & PSP_GU_ATTR_BIT.CLAMP_U) !== 0,
    clampV: (bits & PSP_GU_ATTR_BIT.CLAMP_V) !== 0,
    nearestFilter: (bits & PSP_GU_ATTR_BIT.NEAREST_FILTER) !== 0,
  };
}

/** Default PSP packed blend control word: `src=2 (SRC_ALPHA) | (dst=3 (ONE_MINUS_SRC_ALPHA) << 4) | (op=0 (ADD) << 8)`. */
export const PSP_DEFAULT_BLEND_PACKED = 0x32;

/** PSP GE alpha blend equations (`0..=5`) packed in `blend_fix_a.w` bits `8..=10`. */
export const PSP_BLEND_OP = {
  ADD: 0,
  SUBTRACT: 1,
  REVERSE_SUBTRACT: 2,
  MIN: 3,
  MAX: 4,
  ABS: 5,
} as const;

/** PSP GE alpha blend factors (`0..=10`) packed in `blend_fix_a.w` bits `0..=3` (src) and `4..=7` (dst). */
export const PSP_BLEND_FACTOR = {
  COLOR: 0, // DST_COLOR for src, SRC_COLOR for dst
  ONE_MINUS_COLOR: 1,
  SRC_ALPHA: 2,
  ONE_MINUS_SRC_ALPHA: 3,
  DST_ALPHA: 4,
  ONE_MINUS_DST_ALPHA: 5,
  DOUBLE_SRC_ALPHA: 6,
  ONE_MINUS_DOUBLE_SRC_ALPHA: 7,
  DOUBLE_DST_ALPHA: 8,
  ONE_MINUS_DOUBLE_DST_ALPHA: 9,
  FIX: 10,
} as const;

export interface DecodedPspBlendState {
  readonly packed: number;
  readonly srcFactor: number;
  readonly dstFactor: number;
  readonly op: number;
  readonly fixA: readonly [number, number, number];
  readonly fixB: readonly [number, number, number];
}

export interface DecodedPspStencilState {
  readonly packed: number;
  readonly ref: number;
  readonly mask: number;
  readonly func: number;
}

export function decodePspBlendState(
  blendFixA: readonly [number, number, number, number],
  blendFixB: readonly [number, number, number, number],
): DecodedPspBlendState {
  const packed = Math.floor(Math.max(0, blendFixA[3]) + 0.5) >>> 0;
  return {
    packed,
    srcFactor: packed & 0x0f,
    dstFactor: (packed >>> 4) & 0x0f,
    op: (packed >>> 8) & 0x07,
    fixA: [blendFixA[0], blendFixA[1], blendFixA[2]],
    fixB: [blendFixB[0], blendFixB[1], blendFixB[2]],
  };
}

export function decodePspStencilState(
  blendFixB: readonly [number, number, number, number],
): DecodedPspStencilState {
  const packed = Math.floor(Math.max(0, blendFixB[3]) + 0.5) >>> 0;
  return {
    packed,
    ref: packed & 0xff,
    mask: (packed >>> 8) & 0xff,
    func: (packed >>> 16) & 0x07,
  };
}

export function createDefaultPspGuSlot0(internalScale: 1 | 2 | 3 | 4 = 1): PspGuUniformSlot0Data {
  return {
    guFlags: PSP_GU_FLAG_BIT.TEX | PSP_GU_FLAG_BIT.DEPTH_TEST | PSP_GU_FLAG_BIT.ALPHA_BLEND,
    alphaRef: 0,
    alphaMask: 0xff,
    alphaFunc: PSP_ALPHA_FUNC.ALWAYS,
    internalScale,
    colorTestRef: 0,
    colorTestMask: 0x00ffffff,
    texEnvColor: [1, 1, 1, 1],
    fogColor: [0, 0, 0, 1],
    fogParams: [1.0, 0.0, 0.0, 0.0],
    ambientColor: [1, 1, 1, 1],
    clearColor: [0, 0, 0, 0],
    blendFixA: [0, 0, 0, PSP_DEFAULT_BLEND_PACKED],
    blendFixB: [0, 0, 0, 0],
  };
}

export function packPspGuUniformSlot0(
  slot0: PspGuUniformSlot0Data,
  out = new Uint8Array(PSP_GU_UNIFORM_SLOT0_BYTES),
): Uint8Array {
  const view = new DataView(out.buffer, out.byteOffset, PSP_GU_UNIFORM_SLOT0_BYTES);
  const alphaParams =
    ((slot0.alphaRef & 0xff) |
      ((slot0.alphaMask & 0xff) << 8) |
      ((slot0.alphaFunc & 0x7) << 16) |
      ((Math.max(1, Math.min(4, slot0.internalScale | 0)) & 0xff) << 24)) >>>
    0;
  view.setUint32(0, slot0.guFlags >>> 0, true);
  view.setUint32(4, alphaParams, true);
  view.setUint32(8, slot0.colorTestRef & 0x00ffffff, true);
  view.setUint32(12, slot0.colorTestMask & 0x00ffffff, true);
  const writeVec4 = (offset: number, v: readonly [number, number, number, number]): void => {
    view.setFloat32(offset, v[0], true);
    view.setFloat32(offset + 4, v[1], true);
    view.setFloat32(offset + 8, v[2], true);
    view.setFloat32(offset + 12, v[3], true);
  };
  writeVec4(16, slot0.texEnvColor);
  writeVec4(32, slot0.fogColor);
  writeVec4(48, slot0.fogParams);
  writeVec4(64, slot0.ambientColor);
  writeVec4(80, slot0.clearColor);
  writeVec4(96, slot0.blendFixA);
  writeVec4(112, slot0.blendFixB);
  return out;
}

export function unpackPspGuUniformSlot0(bytes: Uint8Array): PspGuUniformSlot0Data {
  if (bytes.byteLength < PSP_GU_UNIFORM_SLOT0_BYTES) {
    return createDefaultPspGuSlot0(1);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, PSP_GU_UNIFORM_SLOT0_BYTES);
  const alphaParams = view.getUint32(4, true);
  const readVec4 = (offset: number): [number, number, number, number] => [
    view.getFloat32(offset, true),
    view.getFloat32(offset + 4, true),
    view.getFloat32(offset + 8, true),
    view.getFloat32(offset + 12, true),
  ];
  const rawScale = (alphaParams >>> 24) & 0xff;
  return {
    guFlags: view.getUint32(0, true),
    alphaRef: alphaParams & 0xff,
    alphaMask: (alphaParams >>> 8) & 0xff,
    alphaFunc: (alphaParams >>> 16) & 0x7,
    internalScale: Math.max(1, Math.min(4, rawScale || 1)),
    colorTestRef: view.getUint32(8, true) & 0x00ffffff,
    colorTestMask: view.getUint32(12, true) & 0x00ffffff,
    texEnvColor: readVec4(16),
    fogColor: readVec4(32),
    fogParams: readVec4(48),
    ambientColor: readVec4(64),
    clearColor: readVec4(80),
    blendFixA: readVec4(96),
    blendFixB: readVec4(112),
  };
}

/**
 * Fast zero-allocation probe scanning a WGP1 stream for its first `BindPipeline` command.
 * Returns `ShaderPipelineId.PspGu` for PSP GE streams, defaulting to `ShaderPipelineId.Nds3D`
 * when no explicit `BindPipeline` appears.
 */
export function detectGpuStreamPipeline(bytes: Uint8Array): ShaderPipelineId {
  for (const cmd of iterateGpuCommands(bytes)) {
    if (cmd.opcode === GpuCommandOpcode.BindPipeline) {
      return cmd.pipelineId;
    }
  }
  return ShaderPipelineId.Nds3D;
}

/** Maps PSP Virtual EDRAM `render_target_id` (`1..=8`) cleanly into 0-based pool index (`0..=7`). */
export function resolvePspRttSlotIndex(rttId: number): number {
  if (rttId >= 1 && rttId <= PSP_VIRTUAL_RTT_POOL_SIZE) {
    return rttId - 1;
  }
  return Math.max(0, rttId % PSP_VIRTUAL_RTT_POOL_SIZE);
}

export function packNds3dVertexAttr(opts: {
  textured?: boolean;
  polyMode?: 0 | 1 | 2 | 3;
  fogEnable?: boolean;
  alphaTest?: boolean;
  translucent?: boolean;
  polyId?: number;
}): number {
  let bits = 0;
  if (opts.textured) bits |= NDS_3D_ATTR_BIT.TEXTURED;
  bits |= ((opts.polyMode ?? 0) & 3) << NDS_3D_ATTR_BIT.POLY_MODE_SHIFT;
  if (opts.fogEnable) bits |= NDS_3D_ATTR_BIT.FOG_ENABLE;
  if (opts.alphaTest) bits |= NDS_3D_ATTR_BIT.ALPHA_TEST;
  if (opts.translucent) bits |= NDS_3D_ATTR_BIT.TRANSLUCENT;
  bits |= ((opts.polyId ?? 0) & 0x3f) << NDS_3D_ATTR_BIT.POLY_ID_SHIFT;
  return bits;
}

export function createDefaultNds3dSlot0(internalScale: 1 | 2 | 3 | 4 = 1): Nds3dUniformSlot0Data {
  return {
    disp3dcnt: NDS_DISP3DCNT_BIT.TEXTURE_MAPPING | NDS_DISP3DCNT_BIT.ALPHA_BLENDING,
    alphaTestRef: 0,
    wBuffer: 1,
    internalScale,
    fogColor: [0, 0, 0, 0],
    fogOffset: 0.5,
    fogShift: 2,
    fogEnable: 0,
    edgeEnable: 0,
    clearColor: [0, 0, 0, 0],
  };
}

export function packNds3dUniformSlot0(
  slot0: Nds3dUniformSlot0Data,
  out = new Uint8Array(NDS_3D_UNIFORM_SLOT0_BYTES),
): Uint8Array {
  const view = new DataView(out.buffer, out.byteOffset, NDS_3D_UNIFORM_SLOT0_BYTES);
  view.setUint32(0, slot0.disp3dcnt >>> 0, true);
  view.setUint32(4, slot0.alphaTestRef >>> 0, true);
  view.setUint32(8, slot0.wBuffer >>> 0, true);
  view.setUint32(12, slot0.internalScale >>> 0, true);
  view.setFloat32(16, slot0.fogColor[0], true);
  view.setFloat32(20, slot0.fogColor[1], true);
  view.setFloat32(24, slot0.fogColor[2], true);
  view.setFloat32(28, slot0.fogColor[3], true);
  view.setFloat32(32, slot0.fogOffset, true);
  view.setFloat32(36, slot0.fogShift, true);
  view.setFloat32(40, slot0.fogEnable, true);
  view.setFloat32(44, slot0.edgeEnable, true);
  view.setFloat32(48, slot0.clearColor[0], true);
  view.setFloat32(52, slot0.clearColor[1], true);
  view.setFloat32(56, slot0.clearColor[2], true);
  view.setFloat32(60, slot0.clearColor[3], true);
  return out;
}

export function unpackNds3dUniformSlot0(bytes: Uint8Array): Nds3dUniformSlot0Data {
  if (bytes.byteLength < NDS_3D_UNIFORM_SLOT0_BYTES) {
    return createDefaultNds3dSlot0(1);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, NDS_3D_UNIFORM_SLOT0_BYTES);
  return {
    disp3dcnt: view.getUint32(0, true),
    alphaTestRef: view.getUint32(4, true),
    wBuffer: view.getUint32(8, true),
    internalScale: view.getUint32(12, true),
    fogColor: [
      view.getFloat32(16, true),
      view.getFloat32(20, true),
      view.getFloat32(24, true),
      view.getFloat32(28, true),
    ],
    fogOffset: view.getFloat32(32, true),
    fogShift: view.getFloat32(36, true),
    fogEnable: view.getFloat32(40, true),
    edgeEnable: view.getFloat32(44, true),
    clearColor: [
      view.getFloat32(48, true),
      view.getFloat32(52, true),
      view.getFloat32(56, true),
      view.getFloat32(60, true),
    ],
  };
}

export function createDefaultNds3dSlot1(): Nds3dUniformSlot1Data {
  const toonTable: Array<[number, number, number, number]> = [];
  for (let i = 0; i < 32; i++) {
    const shade = i / 31;
    toonTable.push([shade, shade, shade, 1]);
  }
  const edgeColors: Array<[number, number, number, number]> = [];
  for (let i = 0; i < 8; i++) {
    edgeColors.push([0, 0, 0, 1]);
  }
  return { toonTable, edgeColors };
}

export function packNds3dUniformSlot1(
  slot1: Nds3dUniformSlot1Data,
  out = new Uint8Array(NDS_3D_UNIFORM_SLOT1_BYTES),
): Uint8Array {
  const view = new DataView(out.buffer, out.byteOffset, NDS_3D_UNIFORM_SLOT1_BYTES);
  for (let i = 0; i < 32; i++) {
    const c = slot1.toonTable[i] ?? [1, 1, 1, 1];
    const base = i * 16;
    view.setFloat32(base, c[0], true);
    view.setFloat32(base + 4, c[1], true);
    view.setFloat32(base + 8, c[2], true);
    view.setFloat32(base + 12, c[3], true);
  }
  for (let i = 0; i < 8; i++) {
    const c = slot1.edgeColors[i] ?? [0, 0, 0, 1];
    const base = 512 + i * 16;
    view.setFloat32(base, c[0], true);
    view.setFloat32(base + 4, c[1], true);
    view.setFloat32(base + 8, c[2], true);
    view.setFloat32(base + 12, c[3], true);
  }
  return out;
}

export function unpackNds3dUniformSlot1(bytes: Uint8Array): Nds3dUniformSlot1Data {
  if (bytes.byteLength < NDS_3D_UNIFORM_SLOT1_BYTES) {
    return createDefaultNds3dSlot1();
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, NDS_3D_UNIFORM_SLOT1_BYTES);
  const toonTable: Array<[number, number, number, number]> = [];
  for (let i = 0; i < 32; i++) {
    const base = i * 16;
    toonTable.push([
      view.getFloat32(base, true),
      view.getFloat32(base + 4, true),
      view.getFloat32(base + 8, true),
      view.getFloat32(base + 12, true),
    ]);
  }
  const edgeColors: Array<[number, number, number, number]> = [];
  for (let i = 0; i < 8; i++) {
    const base = 512 + i * 16;
    edgeColors.push([
      view.getFloat32(base, true),
      view.getFloat32(base + 4, true),
      view.getFloat32(base + 8, true),
      view.getFloat32(base + 12, true),
    ]);
  }
  return { toonTable, edgeColors };
}

export function isValidWgp1Header(bytes: Uint8Array): boolean {
  if (bytes.byteLength < WGP1_HEADER_BYTES) return false;
  if (
    bytes[0] !== WGP1_MAGIC[0] ||
    bytes[1] !== WGP1_MAGIC[1] ||
    bytes[2] !== WGP1_MAGIC[2] ||
    bytes[3] !== WGP1_MAGIC[3]
  ) {
    return false;
  }
  const version = bytes[4]! | (bytes[5]! << 8);
  return version === WGP1_VERSION;
}

/**
 * Zero-copy generator decoding every command inside a locked `WGP1` v1 stream.
 * All variable-length payload buffers (`data`) are direct `Uint8Array.subarray(...)` views
 * backed by `bytes.buffer` (zero allocations / zero copies).
 */
export function* iterateGpuCommands(bytes: Uint8Array): IterableIterator<DecodedGpuCommand> {
  if (!isValidWgp1Header(bytes)) return;

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const commandCount = view.getUint32(8, true);
  let offset = WGP1_HEADER_BYTES;

  for (let i = 0; i < commandCount; i++) {
    if (offset + 8 > bytes.byteLength) break;
    const rawOp = view.getUint16(offset, true);
    const flags = view.getUint16(offset + 2, true);
    const payloadLen = view.getUint32(offset + 4, true);
    const payloadStart = offset + 8;
    const payloadEnd = payloadStart + payloadLen;
    if (payloadEnd > bytes.byteLength) break;
    const paddedLen = (payloadLen + 3) & ~3;
    const nextOffset = payloadStart + paddedLen;
    if (nextOffset > bytes.byteLength) break;

    switch (rawOp) {
      case GpuCommandOpcode.Nop:
        yield { opcode: GpuCommandOpcode.Nop, flags };
        break;

      case GpuCommandOpcode.BeginPass:
        if (payloadLen >= 16) {
          yield {
            opcode: GpuCommandOpcode.BeginPass,
            flags,
            renderTargetId: view.getUint32(payloadStart, true),
            clearFlags: view.getUint32(payloadStart + 4, true),
            clearRgba: view.getUint32(payloadStart + 8, true),
            clearDepth: view.getFloat32(payloadStart + 12, true),
          };
        }
        break;

      case GpuCommandOpcode.EndPass:
        yield { opcode: GpuCommandOpcode.EndPass, flags };
        break;

      case GpuCommandOpcode.BindPipeline:
        if (payloadLen >= 4) {
          yield {
            opcode: GpuCommandOpcode.BindPipeline,
            flags: view.getUint16(payloadStart + 2, true),
            pipelineId: view.getUint16(payloadStart, true) as ShaderPipelineId,
          };
        }
        break;

      case GpuCommandOpcode.SetViewport:
        if (payloadLen >= 24) {
          yield {
            opcode: GpuCommandOpcode.SetViewport,
            flags,
            x: view.getFloat32(payloadStart, true),
            y: view.getFloat32(payloadStart + 4, true),
            width: view.getFloat32(payloadStart + 8, true),
            height: view.getFloat32(payloadStart + 12, true),
            minDepth: view.getFloat32(payloadStart + 16, true),
            maxDepth: view.getFloat32(payloadStart + 20, true),
          };
        }
        break;

      case GpuCommandOpcode.SetScissor:
        if (payloadLen >= 8) {
          yield {
            opcode: GpuCommandOpcode.SetScissor,
            flags,
            x: view.getUint16(payloadStart, true),
            y: view.getUint16(payloadStart + 2, true),
            width: view.getUint16(payloadStart + 4, true),
            height: view.getUint16(payloadStart + 6, true),
          };
        }
        break;

      case GpuCommandOpcode.UploadTexture:
        if (payloadLen >= 20) {
          const contentHash = view.getBigUint64(payloadStart, true);
          const width = view.getUint16(payloadStart + 8, true);
          const height = view.getUint16(payloadStart + 10, true);
          const format = view.getUint16(payloadStart + 12, true);
          const texFlags = view.getUint16(payloadStart + 14, true);
          const dataLen = view.getUint32(payloadStart + 16, true);
          const dataEnd = Math.min(payloadEnd, payloadStart + 20 + dataLen);
          yield {
            opcode: GpuCommandOpcode.UploadTexture,
            flags,
            contentHash,
            width,
            height,
            format,
            texFlags,
            data: bytes.subarray(payloadStart + 20, dataEnd),
          };
        }
        break;

      case GpuCommandOpcode.BindTexture:
        if (payloadLen >= 12) {
          yield {
            opcode: GpuCommandOpcode.BindTexture,
            flags,
            slot: view.getUint32(payloadStart, true),
            contentHash: view.getBigUint64(payloadStart + 4, true),
          };
        }
        break;

      case GpuCommandOpcode.SetUniforms:
        if (payloadLen >= 8) {
          const slot = view.getUint32(payloadStart, true);
          const dataLen = view.getUint32(payloadStart + 4, true);
          const dataEnd = Math.min(payloadEnd, payloadStart + 8 + dataLen);
          yield {
            opcode: GpuCommandOpcode.SetUniforms,
            flags,
            slot,
            data: bytes.subarray(payloadStart + 8, dataEnd),
          };
        }
        break;

      case GpuCommandOpcode.UploadVertices:
        if (payloadLen >= 8) {
          const strideBytes = view.getUint16(payloadStart, true);
          // payloadStart + 2..4 reserved
          const vertexCount = view.getUint32(payloadStart + 4, true);
          yield {
            opcode: GpuCommandOpcode.UploadVertices,
            flags,
            strideBytes,
            vertexCount,
            data: bytes.subarray(payloadStart + 8, payloadEnd),
          };
        }
        break;

      case GpuCommandOpcode.UploadIndices:
        if (payloadLen >= 8) {
          const indexFormat = view.getUint16(payloadStart, true) as GpuIndexFormat;
          // payloadStart + 2..4 reserved
          const indexCount = view.getUint32(payloadStart + 4, true);
          yield {
            opcode: GpuCommandOpcode.UploadIndices,
            flags,
            indexFormat,
            indexCount,
            data: bytes.subarray(payloadStart + 8, payloadEnd),
          };
        }
        break;

      case GpuCommandOpcode.DrawArrays:
        if (payloadLen >= 12) {
          yield {
            opcode: GpuCommandOpcode.DrawArrays,
            flags,
            topology: view.getUint32(payloadStart, true) as GpuPrimitiveTopology,
            firstVertex: view.getUint32(payloadStart + 4, true),
            vertexCount: view.getUint32(payloadStart + 8, true),
          };
        }
        break;

      case GpuCommandOpcode.DrawIndexed:
        if (payloadLen >= 16) {
          yield {
            opcode: GpuCommandOpcode.DrawIndexed,
            flags,
            topology: view.getUint32(payloadStart, true) as GpuPrimitiveTopology,
            indexCount: view.getUint32(payloadStart + 4, true),
            firstIndex: view.getUint32(payloadStart + 8, true),
            baseVertex: view.getInt32(payloadStart + 12, true),
          };
        }
        break;

      case GpuCommandOpcode.BindVirtualRtt:
        if (payloadLen >= 8) {
          yield {
            opcode: GpuCommandOpcode.BindVirtualRtt,
            flags,
            slot: view.getUint32(payloadStart, true),
            rttId: view.getUint32(payloadStart + 4, true),
          };
        }
        break;

      case GpuCommandOpcode.CaptureVirtualRtt:
        if (payloadLen >= 12) {
          yield {
            opcode: GpuCommandOpcode.CaptureVirtualRtt,
            flags: view.getUint16(payloadStart + 6, true),
            rttId: view.getUint32(payloadStart, true),
            sourceDisplayId: view.getUint16(payloadStart + 4, true),
            width: view.getUint16(payloadStart + 8, true),
            height: view.getUint16(payloadStart + 10, true),
          };
        }
        break;

      default:
        // Unknown opcode: stop cleanly on corrupted stream
        return;
    }

    offset = nextOffset;
  }
}

export function decodeGpuCommandStream(
  bytes: Uint8Array,
  onCommand?: (cmd: DecodedGpuCommand) => void,
): DecodedGpuStreamSummary {
  if (!isValidWgp1Header(bytes)) {
    return {
      valid: false,
      version: bytes.byteLength >= 6 ? bytes[4]! | (bytes[5]! << 8) : 0,
      declaredCommands: 0,
      decodedCommands: 0,
      bytesConsumed: 0,
    };
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const declaredCommands = view.getUint32(8, true);
  let decodedCommands = 0;
  for (const cmd of iterateGpuCommands(bytes)) {
    decodedCommands++;
    onCommand?.(cmd);
  }
  return {
    valid: true,
    version: WGP1_VERSION,
    declaredCommands,
    decodedCommands,
    bytesConsumed: bytes.byteLength,
  };
}

/**
 * Clean-room TypeScript encoder mirroring `crates/core/api/src/video.rs::GpuCommandBuffer`
 * byte-for-byte. Used by MockCore NDS and unit tests to emit real `WGP1` 3D command streams.
 */
export class GpuCommandStreamBuilder {
  private buf: Uint8Array;
  private view: DataView;
  private len = 0;
  private count = 0;

  constructor(initialCapacity = 4096) {
    this.buf = new Uint8Array(Math.max(64, initialCapacity));
    this.view = new DataView(this.buf.buffer);
    this.clear();
  }

  clear(): void {
    this.len = WGP1_HEADER_BYTES;
    this.count = 0;
    this.buf[0] = WGP1_MAGIC[0];
    this.buf[1] = WGP1_MAGIC[1];
    this.buf[2] = WGP1_MAGIC[2];
    this.buf[3] = WGP1_MAGIC[3];
    this.view.setUint16(4, WGP1_VERSION, true);
    this.view.setUint16(6, 0, true);
    this.view.setUint32(8, 0, true);
  }

  get commandCount(): number {
    return this.count;
  }

  get byteLength(): number {
    return this.len;
  }

  asBytes(): Uint8Array {
    return this.buf.subarray(0, this.len);
  }

  toOwnedBytes(): Uint8Array {
    return new Uint8Array(this.buf.subarray(0, this.len));
  }

  pushBeginPass(
    renderTargetId: number,
    clearFlags: number,
    clearRgba: number,
    clearDepth: number,
  ): void {
    const start = this.beginCommand(GpuCommandOpcode.BeginPass, 0, 16);
    this.view.setUint32(start, renderTargetId >>> 0, true);
    this.view.setUint32(start + 4, clearFlags >>> 0, true);
    this.view.setUint32(start + 8, clearRgba >>> 0, true);
    this.view.setFloat32(start + 12, clearDepth, true);
  }

  pushEndPass(): void {
    this.beginCommand(GpuCommandOpcode.EndPass, 0, 0);
  }

  pushBindPipeline(pipelineId: ShaderPipelineId, flags = 0): void {
    const start = this.beginCommand(GpuCommandOpcode.BindPipeline, flags, 4);
    this.view.setUint16(start, pipelineId & 0xffff, true);
    this.view.setUint16(start + 2, flags & 0xffff, true);
  }

  pushSetViewport(
    x: number,
    y: number,
    width: number,
    height: number,
    minDepth = 0,
    maxDepth = 1,
  ): void {
    const start = this.beginCommand(GpuCommandOpcode.SetViewport, 0, 24);
    this.view.setFloat32(start, x, true);
    this.view.setFloat32(start + 4, y, true);
    this.view.setFloat32(start + 8, width, true);
    this.view.setFloat32(start + 12, height, true);
    this.view.setFloat32(start + 16, minDepth, true);
    this.view.setFloat32(start + 20, maxDepth, true);
  }

  pushSetScissor(x: number, y: number, width: number, height: number): void {
    const start = this.beginCommand(GpuCommandOpcode.SetScissor, 0, 8);
    this.view.setUint16(start, x & 0xffff, true);
    this.view.setUint16(start + 2, y & 0xffff, true);
    this.view.setUint16(start + 4, width & 0xffff, true);
    this.view.setUint16(start + 6, height & 0xffff, true);
  }

  pushUploadTexture(
    contentHash: bigint,
    width: number,
    height: number,
    format: number,
    flags: number,
    texels: Uint8Array,
  ): void {
    const total = 20 + texels.byteLength;
    const start = this.beginCommand(GpuCommandOpcode.UploadTexture, flags, total);
    this.view.setBigUint64(start, contentHash, true);
    this.view.setUint16(start + 8, width & 0xffff, true);
    this.view.setUint16(start + 10, height & 0xffff, true);
    this.view.setUint16(start + 12, format & 0xffff, true);
    this.view.setUint16(start + 14, flags & 0xffff, true);
    this.view.setUint32(start + 16, texels.byteLength >>> 0, true);
    this.buf.set(texels, start + 20);
  }

  pushBindTexture(slot: number, contentHash: bigint): void {
    const start = this.beginCommand(GpuCommandOpcode.BindTexture, 0, 12);
    this.view.setUint32(start, slot >>> 0, true);
    this.view.setBigUint64(start + 4, contentHash, true);
  }

  pushSetUniforms(slot: number, data: Uint8Array): void {
    const total = 8 + data.byteLength;
    const start = this.beginCommand(GpuCommandOpcode.SetUniforms, 0, total);
    this.view.setUint32(start, slot >>> 0, true);
    this.view.setUint32(start + 4, data.byteLength >>> 0, true);
    this.buf.set(data, start + 8);
  }

  pushUploadVertices(strideBytes: number, vertexCount: number, data: Uint8Array): void {
    const total = 8 + data.byteLength;
    const start = this.beginCommand(GpuCommandOpcode.UploadVertices, 0, total);
    this.view.setUint16(start, strideBytes & 0xffff, true);
    this.view.setUint16(start + 2, 0, true);
    this.view.setUint32(start + 4, vertexCount >>> 0, true);
    this.buf.set(data, start + 8);
  }

  pushUploadIndices(indexFormat: GpuIndexFormat, indexCount: number, data: Uint8Array): void {
    const total = 8 + data.byteLength;
    const start = this.beginCommand(GpuCommandOpcode.UploadIndices, 0, total);
    this.view.setUint16(start, indexFormat & 0xffff, true);
    this.view.setUint16(start + 2, 0, true);
    this.view.setUint32(start + 4, indexCount >>> 0, true);
    this.buf.set(data, start + 8);
  }

  pushDrawArrays(topology: GpuPrimitiveTopology, firstVertex: number, vertexCount: number): void {
    const start = this.beginCommand(GpuCommandOpcode.DrawArrays, 0, 12);
    this.view.setUint32(start, topology >>> 0, true);
    this.view.setUint32(start + 4, firstVertex >>> 0, true);
    this.view.setUint32(start + 8, vertexCount >>> 0, true);
  }

  pushDrawIndexed(
    topology: GpuPrimitiveTopology,
    indexCount: number,
    firstIndex: number,
    baseVertex = 0,
  ): void {
    const start = this.beginCommand(GpuCommandOpcode.DrawIndexed, 0, 16);
    this.view.setUint32(start, topology >>> 0, true);
    this.view.setUint32(start + 4, indexCount >>> 0, true);
    this.view.setUint32(start + 8, firstIndex >>> 0, true);
    this.view.setInt32(start + 12, baseVertex | 0, true);
  }

  pushBindVirtualRtt(slot: number, rttId: number): void {
    const start = this.beginCommand(GpuCommandOpcode.BindVirtualRtt, 0, 8);
    this.view.setUint32(start, slot >>> 0, true);
    this.view.setUint32(start + 4, rttId >>> 0, true);
  }

  pushCaptureVirtualRtt(
    rttId: number,
    sourceDisplayId: number,
    flags: number,
    width: number,
    height: number,
  ): void {
    const start = this.beginCommand(GpuCommandOpcode.CaptureVirtualRtt, flags, 12);
    this.view.setUint32(start, rttId >>> 0, true);
    this.view.setUint16(start + 4, sourceDisplayId & 0xffff, true);
    this.view.setUint16(start + 6, flags & 0xffff, true);
    this.view.setUint16(start + 8, width & 0xffff, true);
    this.view.setUint16(start + 10, height & 0xffff, true);
  }

  private beginCommand(opcode: GpuCommandOpcode, flags: number, payloadLen: number): number {
    const padded = (payloadLen + 3) & ~3;
    const needed = this.len + 8 + padded;
    this.ensureCapacity(needed);
    const hdr = this.len;
    this.view.setUint16(hdr, opcode & 0xffff, true);
    this.view.setUint16(hdr + 2, flags & 0xffff, true);
    this.view.setUint32(hdr + 4, payloadLen >>> 0, true);
    const payloadStart = hdr + 8;
    // Zero trailing pad bytes for strict determinism
    for (let i = payloadLen; i < padded; i++) {
      this.buf[payloadStart + i] = 0;
    }
    this.len = payloadStart + padded;
    this.count = (this.count + 1) >>> 0;
    this.view.setUint32(8, this.count, true);
    return payloadStart;
  }

  private ensureCapacity(minBytes: number): void {
    if (minBytes <= this.buf.byteLength) return;
    let next = this.buf.byteLength;
    while (next < minBytes) next *= 2;
    const grown = new Uint8Array(next);
    grown.set(this.buf.subarray(0, this.len), 0);
    this.buf = grown;
    this.view = new DataView(this.buf.buffer);
  }
}

export function countSubmittedTriangles(
  topology: GpuPrimitiveTopology,
  elementCount: number,
): number {
  if (elementCount <= 0) return 0;
  switch (topology) {
    case GpuPrimitiveTopology.TriangleList:
      return Math.floor(elementCount / 3);
    case GpuPrimitiveTopology.TriangleStrip:
      return elementCount >= 3 ? elementCount - 2 : 0;
    default:
      return 0;
  }
}

export function unpackRgba32ToFloat4(rgba: number): [number, number, number, number] {
  const r = (rgba & 0xff) / 255;
  const g = ((rgba >>> 8) & 0xff) / 255;
  const b = ((rgba >>> 16) & 0xff) / 255;
  const a = ((rgba >>> 24) & 0xff) / 255;
  return [r, g, b, a];
}

/**
 * Box-filter downsamples a high-res (`1x-4x`) RGBA8888 capture buffer back to `1x` (256x192)
 * for rare guest CPU VRAM reads of `DISPCAPCNT` captures.
 */
export function downsampleRgbaTo1x(
  src: Uint8Array,
  srcWidth: number,
  srcHeight: number,
  scale: 1 | 2 | 3 | 4,
): Uint8Array {
  if (scale <= 1) {
    return new Uint8Array(src.subarray(0, srcWidth * srcHeight * 4));
  }
  const dstW = Math.max(1, Math.floor(srcWidth / scale));
  const dstH = Math.max(1, Math.floor(srcHeight / scale));
  const out = new Uint8Array(dstW * dstH * 4);
  const invSamples = 1 / (scale * scale);
  for (let dy = 0; dy < dstH; dy++) {
    for (let dx = 0; dx < dstW; dx++) {
      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;
      const sy0 = dy * scale;
      const sx0 = dx * scale;
      for (let ky = 0; ky < scale; ky++) {
        const rowOff = (sy0 + ky) * srcWidth;
        for (let kx = 0; kx < scale; kx++) {
          const off = (rowOff + sx0 + kx) * 4;
          r += src[off] ?? 0;
          g += src[off + 1] ?? 0;
          b += src[off + 2] ?? 0;
          a += src[off + 3] ?? 0;
        }
      }
      const dstOff = (dy * dstW + dx) * 4;
      out[dstOff] = Math.round(r * invSamples);
      out[dstOff + 1] = Math.round(g * invSamples);
      out[dstOff + 2] = Math.round(b * invSamples);
      out[dstOff + 3] = Math.round(a * invSamples);
    }
  }
  return out;
}

export interface AsyncReadbackSlotState {
  readonly rttId: number;
  inFlight: boolean;
  readyFrameIndex: number;
  lastRequestedFrame: number;
  completedReads: number;
  droppedBusyRequests: number;
  pixels1x: Uint8Array | null;
}

/**
 * Non-blocking 1-frame-delayed asynchronous Virtual RTT readback cache (`rtt_id 0..8`).
 * Never blocks synchronous `run_frame()` (no sync `gl.readPixels` / `await mapAsync` stalls):
 * callers invoke `scheduleReadback(...)` which returns the latest completed 1-frame-delayed
 * `1x` RGBA8888 snapshot immediately while updating the cache asynchronously in the background.
 */
export class AsyncVirtualRttReadbackCache {
  private readonly slots: AsyncReadbackSlotState[];

  constructor(poolSize = VIRTUAL_RTT_POOL_SIZE + 1) {
    this.slots = Array.from({ length: Math.max(1, poolSize) }, (_, rttId) => ({
      rttId,
      inFlight: false,
      readyFrameIndex: -1,
      lastRequestedFrame: -1,
      completedReads: 0,
      droppedBusyRequests: 0,
      pixels1x: null,
    }));
  }

  /**
   * Kicks off an asynchronous readback if the slot is idle and immediately returns
   * the most recently completed (typically 1-frame-delayed) `1x` RGBA8888 buffer.
   */
  scheduleReadback(
    rttId: number,
    frameIndex: number,
    scale: 1 | 2 | 3 | 4,
    srcWidth: number,
    srcHeight: number,
    startAsyncRead: () => Promise<Uint8Array | null>,
  ): Uint8Array | null {
    const slot = this.slots[rttId];
    if (!slot) return null;
    slot.lastRequestedFrame = frameIndex;

    if (slot.inFlight) {
      slot.droppedBusyRequests++;
      return slot.pixels1x;
    }

    slot.inFlight = true;
    void Promise.resolve()
      .then(() => startAsyncRead())
      .then((raw) => {
        if (raw && raw.byteLength >= srcWidth * srcHeight * 4) {
          slot.pixels1x = downsampleRgbaTo1x(raw, srcWidth, srcHeight, scale);
          slot.readyFrameIndex = frameIndex;
          slot.completedReads++;
        }
      })
      .catch(() => {
        // Non-fatal: keep last cached readback intact
      })
      .finally(() => {
        slot.inFlight = false;
      });

    return slot.pixels1x;
  }

  getCachedPixels(rttId: number): Uint8Array | null {
    return this.slots[rttId]?.pixels1x ?? null;
  }

  getSlotStats(rttId: number): Readonly<AsyncReadbackSlotState> | null {
    return this.slots[rttId] ?? null;
  }

  clear(): void {
    for (const s of this.slots) {
      s.inFlight = false;
      s.readyFrameIndex = -1;
      s.lastRequestedFrame = -1;
      s.pixels1x = null;
    }
  }
}

interface CpuRefTexture {
  readonly width: number;
  readonly height: number;
  readonly texFlags: number;
  readonly rgba: Uint8Array;
}

export interface CpuReference3dResult {
  readonly width: number;
  readonly height: number;
  readonly internalScale: 1 | 2 | 3 | 4;
  readonly pixels: Uint8Array;
  readonly rttPool: ReadonlyArray<Uint8Array | null>;
  readonly slot0: Nds3dUniformSlot0Data;
  readonly slot1: Nds3dUniformSlot1Data;
  readonly viewport: { readonly x: number; readonly y: number; readonly width: number; readonly height: number };
  readonly scissor: { readonly x: number; readonly y: number; readonly width: number; readonly height: number };
  readonly metrics: Gpu3dExecutionMetrics;
}

function sampleCpuTex(tex: CpuRefTexture, uIn: number, vIn: number): [number, number, number, number] {
  const wrapCoord = (c: number, repeat: boolean, flip: boolean): number => {
    if (!repeat) return Math.max(0, Math.min(0.999999, c));
    const floored = Math.floor(c);
    const frac = c - floored;
    if (flip && (floored & 1) !== 0) {
      return 1 - frac;
    }
    return frac;
  };
  const u = wrapCoord(uIn, (tex.texFlags & NDS_TEX_FLAG.REPEAT_S) !== 0, (tex.texFlags & NDS_TEX_FLAG.FLIP_S) !== 0);
  const v = wrapCoord(vIn, (tex.texFlags & NDS_TEX_FLAG.REPEAT_T) !== 0, (tex.texFlags & NDS_TEX_FLAG.FLIP_T) !== 0);
  const tx = Math.max(0, Math.min(tex.width - 1, Math.floor(u * tex.width)));
  const ty = Math.max(0, Math.min(tex.height - 1, Math.floor(v * tex.height)));
  const off = (ty * tex.width + tx) * 4;
  return [
    (tex.rgba[off] ?? 255) / 255,
    (tex.rgba[off + 1] ?? 255) / 255,
    (tex.rgba[off + 2] ?? 255) / 255,
    (tex.rgba[off + 3] ?? 255) / 255,
  ];
}

/**
 * Deterministic CPU reference implementation of the `WGP1` `SHADER_NDS_3D` pipeline.
 * Produces identical decoded draw state and reference RGBA8888 pixels at `1x-4x` scale for
 * unit-testing WebGPU vs WebGL2 draw-state & PSNR parity without requiring hardware GPU drivers.
 */
export function executeNds3dCpuReference(
  cmdBytes: Uint8Array,
  internalScale: 1 | 2 | 3 | 4 = 1,
): CpuReference3dResult {
  const t0 = performance.now();
  const scale = (Math.max(1, Math.min(4, internalScale | 0)) as 1 | 2 | 3 | 4);
  const width = NDS_3D_BASE_WIDTH * scale;
  const height = NDS_3D_BASE_HEIGHT * scale;
  const pixels = new Uint8Array(width * height * 4);
  const depthBuf = new Float32Array(width * height).fill(1.0);
  const rttPool: Array<Uint8Array | null> = Array.from({ length: VIRTUAL_RTT_POOL_SIZE }, () => null);
  const texCache = new TextureHashCache<CpuRefTexture>(256);

  let slot0 = createDefaultNds3dSlot0(scale);
  let slot1 = createDefaultNds3dSlot1();
  let viewport = { x: 0, y: 0, width, height };
  let scissor = { x: 0, y: 0, width, height };
  let activeTex: CpuRefTexture | null = null;
  let verticesF32: Float32Array = new Float32Array(0);
  let vertexStrideFloats = 12;
  let indicesU16: Uint16Array | null = null;
  let indicesU32: Uint32Array | null = null;

  let commandCount = 0;
  let passCount = 0;
  let drawCalls = 0;
  let trianglesSubmitted = 0;
  let texturesUploaded = 0;
  let textureCacheHits = 0;
  let rttCaptures = 0;
  let rttBinds = 0;

  const rasterizeTri = (i0: number, i1: number, i2: number): void => {
    const readV = (idx: number) => {
      const base = idx * vertexStrideFloats;
      if (base + 11 >= verticesF32.length) return null;
      const cx = verticesF32[base]!;
      const cy = verticesF32[base + 1]!;
      const cz = verticesF32[base + 2]!;
      const cw = Math.abs(verticesF32[base + 3]!) < 1e-5 ? 1.0 : verticesF32[base + 3]!;
      const ndcX = cx / cw;
      const ndcY = cy / cw;
      const ndcZ = slot0.wBuffer !== 0
        ? Math.max(0, Math.min(1, verticesF32[base + 11]! / 4096.0))
        : (cz / cw + 1.0) * 0.5;
      return {
        sx: viewport.x + (ndcX * 0.5 + 0.5) * viewport.width,
        sy: viewport.y + (0.5 - ndcY * 0.5) * viewport.height,
        z: ndcZ,
        r: verticesF32[base + 4]!,
        g: verticesF32[base + 5]!,
        b: verticesF32[base + 6]!,
        a: verticesF32[base + 7]!,
        u: verticesF32[base + 8]!,
        v: verticesF32[base + 9]!,
        flags: Math.max(0, Math.floor(verticesF32[base + 10]! + 0.5)) >>> 0,
        wDepth: verticesF32[base + 11]!,
      };
    };

    const v0 = readV(i0);
    const v1 = readV(i1);
    const v2 = readV(i2);
    if (!v0 || !v1 || !v2) return;

    const area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
    if (Math.abs(area) < 1e-5) return;
    const invArea = 1 / area;

    const minX = Math.max(scissor.x, Math.floor(Math.min(v0.sx, v1.sx, v2.sx)));
    const maxX = Math.min(scissor.x + scissor.width - 1, Math.ceil(Math.max(v0.sx, v1.sx, v2.sx)));
    const minY = Math.max(scissor.y, Math.floor(Math.min(v0.sy, v1.sy, v2.sy)));
    const maxY = Math.min(scissor.y + scissor.height - 1, Math.ceil(Math.max(v0.sy, v1.sy, v2.sy)));

    const flags = v0.flags;
    const polyTextured = (flags & 1) !== 0 && (slot0.disp3dcnt & 1) !== 0;
    const polyMode = (flags >>> 1) & 3;
    const polyFog = (flags & 8) !== 0;
    const polyAlphaTest = (flags & 16) !== 0;
    const alphaTestEnabled = (slot0.disp3dcnt & 4) !== 0 || polyAlphaTest;

    for (let py = minY; py <= maxY; py++) {
      if (py < 0 || py >= height) continue;
      for (let px = minX; px <= maxX; px++) {
        if (px < 0 || px >= width) continue;
        const cx = px + 0.5;
        const cy = py + 0.5;
        const w0 = ((v1.sx - cx) * (v2.sy - cy) - (v2.sx - cx) * (v1.sy - cy)) * invArea;
        const w1 = ((v2.sx - cx) * (v0.sy - cy) - (v0.sx - cx) * (v2.sy - cy)) * invArea;
        const w2 = 1 - w0 - w1;
        if (w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4) continue;

        const z = w0 * v0.z + w1 * v1.z + w2 * v2.z;
        const pidx = py * width + px;
        if (z > depthBuf[pidx]!) continue;

        const cr = w0 * v0.r + w1 * v1.r + w2 * v2.r;
        const cg = w0 * v0.g + w1 * v1.g + w2 * v2.g;
        const cb = w0 * v0.b + w1 * v1.b + w2 * v2.b;
        const ca = w0 * v0.a + w1 * v1.a + w2 * v2.a;
        const u = w0 * v0.u + w1 * v1.u + w2 * v2.u;
        const v = w0 * v0.v + w1 * v1.v + w2 * v2.v;
        const wDepth = w0 * v0.wDepth + w1 * v1.wDepth + w2 * v2.wDepth;

        const tex = polyTextured && activeTex ? sampleCpuTex(activeTex, u, v) : [1, 1, 1, 1];
        let r = cr;
        let g = cg;
        let b = cb;
        let a = ca;

        if (polyMode === 0) {
          r = tex[0]! * cr;
          g = tex[1]! * cg;
          b = tex[2]! * cb;
          a = tex[3]! * ca;
        } else if (polyMode === 1) {
          r = cr * (1 - tex[3]!) + tex[0]! * tex[3]!;
          g = cg * (1 - tex[3]!) + tex[1]! * tex[3]!;
          b = cb * (1 - tex[3]!) + tex[2]! * tex[3]!;
          a = ca;
        } else if (polyMode === 2) {
          const toonIdx = Math.max(0, Math.min(31, Math.floor(Math.max(0, Math.min(1, cr)) * 31 + 0.5)));
          const tc = slot1.toonTable[toonIdx] ?? [1, 1, 1, 1];
          if ((slot0.disp3dcnt & 2) === 0) {
            r = tex[0]! * tc[0];
            g = tex[1]! * tc[1];
            b = tex[2]! * tc[2];
          } else {
            r = Math.min(1, tex[0]! * cr + tc[0]);
            g = Math.min(1, tex[1]! * cg + tc[1]);
            b = Math.min(1, tex[2]! * cb + tc[2]);
          }
          a = tex[3]! * ca;
        } else {
          r = tex[0]! * cr * 0.5;
          g = tex[1]! * cg * 0.5;
          b = tex[2]! * cb * 0.5;
          a = tex[3]! * ca;
        }

        if (a < 1 / 62) continue;
        if (alphaTestEnabled) {
          const a5 = Math.floor(Math.max(0, Math.min(1, a)) * 31 + 0.5);
          if (a5 <= (slot0.alphaTestRef & 31)) continue;
        }

        if (slot0.fogEnable > 0.5 && (slot0.disp3dcnt & 128) !== 0 && polyFog) {
          const depthNorm = Math.max(0, Math.min(1, wDepth / 4096));
          const fogSpan = Math.max(0.0001, Math.pow(2, -Math.max(0, Math.min(10, slot0.fogShift))));
          const fogFactor = Math.max(0, Math.min(1, (depthNorm - slot0.fogOffset) / fogSpan)) * slot0.fogColor[3];
          if ((slot0.disp3dcnt & 64) !== 0) {
            a = a * (1 - fogFactor) + slot0.fogColor[3] * fogFactor;
          } else {
            r = r * (1 - fogFactor) + slot0.fogColor[0] * fogFactor;
            g = g * (1 - fogFactor) + slot0.fogColor[1] * fogFactor;
            b = b * (1 - fogFactor) + slot0.fogColor[2] * fogFactor;
            a = a * (1 - fogFactor) + slot0.fogColor[3] * fogFactor;
          }
        }

        depthBuf[pidx] = z;
        const off = pidx * 4;
        const dstA = (pixels[off + 3] ?? 0) / 255;
        if ((slot0.disp3dcnt & 8) !== 0 && a < 0.999 && dstA > 0) {
          const dr = (pixels[off] ?? 0) / 255;
          const dg = (pixels[off + 1] ?? 0) / 255;
          const db = (pixels[off + 2] ?? 0) / 255;
          pixels[off] = Math.round(Math.max(0, Math.min(1, r * a + dr * (1 - a))) * 255);
          pixels[off + 1] = Math.round(Math.max(0, Math.min(1, g * a + dg * (1 - a))) * 255);
          pixels[off + 2] = Math.round(Math.max(0, Math.min(1, b * a + db * (1 - a))) * 255);
          pixels[off + 3] = Math.round(Math.max(0, Math.min(1, a + dstA * (1 - a))) * 255);
        } else {
          pixels[off] = Math.round(Math.max(0, Math.min(1, r)) * 255);
          pixels[off + 1] = Math.round(Math.max(0, Math.min(1, g)) * 255);
          pixels[off + 2] = Math.round(Math.max(0, Math.min(1, b)) * 255);
          pixels[off + 3] = Math.round(Math.max(0, Math.min(1, a)) * 255);
        }
      }
    }
  };

  for (const cmd of iterateGpuCommands(cmdBytes)) {
    commandCount++;
    switch (cmd.opcode) {
      case GpuCommandOpcode.BeginPass: {
        passCount++;
        if ((cmd.clearFlags & 1) !== 0) {
          const r = cmd.clearRgba & 0xff;
          const g = (cmd.clearRgba >>> 8) & 0xff;
          const b = (cmd.clearRgba >>> 16) & 0xff;
          const a = (cmd.clearRgba >>> 24) & 0xff;
          for (let i = 0; i < pixels.length; i += 4) {
            pixels[i] = r;
            pixels[i + 1] = g;
            pixels[i + 2] = b;
            pixels[i + 3] = a;
          }
        }
        if ((cmd.clearFlags & 2) !== 0) {
          depthBuf.fill(cmd.clearDepth);
        }
        break;
      }
      case GpuCommandOpcode.SetViewport:
        viewport = {
          x: Math.round(cmd.x * scale),
          y: Math.round(cmd.y * scale),
          width: Math.max(1, Math.round(cmd.width * scale)),
          height: Math.max(1, Math.round(cmd.height * scale)),
        };
        break;
      case GpuCommandOpcode.SetScissor:
        scissor = {
          x: cmd.x * scale,
          y: cmd.y * scale,
          width: cmd.width * scale,
          height: cmd.height * scale,
        };
        break;
      case GpuCommandOpcode.UploadTexture: {
        const existing = texCache.get(cmd.contentHash);
        if (existing) {
          textureCacheHits++;
        } else {
          texturesUploaded++;
          texCache.set(cmd.contentHash, {
            width: Math.max(1, cmd.width),
            height: Math.max(1, cmd.height),
            texFlags: cmd.texFlags,
            rgba: new Uint8Array(cmd.data),
          });
        }
        break;
      }
      case GpuCommandOpcode.BindTexture:
        activeTex = texCache.get(cmd.contentHash) ?? null;
        break;
      case GpuCommandOpcode.SetUniforms:
        if (cmd.slot === 0) {
          slot0 = unpackNds3dUniformSlot0(cmd.data);
          slot0.internalScale = scale;
        } else if (cmd.slot === 1) {
          slot1 = unpackNds3dUniformSlot1(cmd.data);
        }
        break;
      case GpuCommandOpcode.UploadVertices: {
        vertexStrideFloats = Math.max(12, Math.floor(cmd.strideBytes / 4));
        const aligned = new Uint8Array(cmd.data.byteLength);
        aligned.set(cmd.data);
        verticesF32 = new Float32Array(aligned.buffer, 0, Math.floor(aligned.byteLength / 4));
        break;
      }
      case GpuCommandOpcode.UploadIndices: {
        const aligned = new Uint8Array(cmd.data.byteLength);
        aligned.set(cmd.data);
        if (cmd.indexFormat === GpuIndexFormat.Uint32) {
          indicesU32 = new Uint32Array(aligned.buffer, 0, cmd.indexCount);
          indicesU16 = null;
        } else {
          indicesU16 = new Uint16Array(aligned.buffer, 0, cmd.indexCount);
          indicesU32 = null;
        }
        break;
      }
      case GpuCommandOpcode.DrawArrays: {
        drawCalls++;
        trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
        if (cmd.topology === GpuPrimitiveTopology.TriangleList) {
          for (let i = 0; i + 2 < cmd.vertexCount; i += 3) {
            rasterizeTri(cmd.firstVertex + i, cmd.firstVertex + i + 1, cmd.firstVertex + i + 2);
          }
        } else if (cmd.topology === GpuPrimitiveTopology.TriangleStrip) {
          for (let i = 0; i + 2 < cmd.vertexCount; i++) {
            rasterizeTri(cmd.firstVertex + i, cmd.firstVertex + i + 1, cmd.firstVertex + i + 2);
          }
        }
        break;
      }
      case GpuCommandOpcode.DrawIndexed: {
        drawCalls++;
        trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
        const getIdx = (pos: number): number =>
          (indicesU32 ? (indicesU32[pos] ?? 0) : (indicesU16?.[pos] ?? 0)) + cmd.baseVertex;
        if (cmd.topology === GpuPrimitiveTopology.TriangleList) {
          for (let i = 0; i + 2 < cmd.indexCount; i += 3) {
            rasterizeTri(
              getIdx(cmd.firstIndex + i),
              getIdx(cmd.firstIndex + i + 1),
              getIdx(cmd.firstIndex + i + 2),
            );
          }
        } else if (cmd.topology === GpuPrimitiveTopology.TriangleStrip) {
          for (let i = 0; i + 2 < cmd.indexCount; i++) {
            rasterizeTri(
              getIdx(cmd.firstIndex + i),
              getIdx(cmd.firstIndex + i + 1),
              getIdx(cmd.firstIndex + i + 2),
            );
          }
        }
        break;
      }
      case GpuCommandOpcode.CaptureVirtualRtt: {
        rttCaptures++;
        const id = cmd.rttId & 3;
        rttPool[id] = new Uint8Array(pixels);
        break;
      }
      case GpuCommandOpcode.BindVirtualRtt: {
        rttBinds++;
        const id = cmd.rttId & 3;
        const captured = rttPool[id];
        if (captured) {
          activeTex = { width, height, texFlags: 0, rgba: captured };
        }
        break;
      }
      default:
        break;
    }
  }

  return {
    width,
    height,
    internalScale: scale,
    pixels,
    rttPool,
    slot0,
    slot1,
    viewport,
    scissor,
    metrics: {
      backend: "webgpu",
      internalScale: scale,
      targetWidth: width,
      targetHeight: height,
      commandCount,
      passCount,
      drawCalls,
      trianglesSubmitted,
      texturesUploaded,
      textureCacheHits,
      textureCacheSize: texCache.size,
      rttCaptures,
      rttBinds,
      gpuMs: performance.now() - t0,
    },
  };
}

/**
 * Computes Peak Signal-to-Noise Ratio (PSNR in dB) between two RGBA8888 buffers.
 * Returns `Infinity` for bit-exact identical frames; `>= 40 dB` indicates tight perceptual parity.
 */
export function computePsnrDb(a: Uint8Array, b: Uint8Array): number {
  const len = Math.min(a.byteLength, b.byteLength);
  if (len === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const diff = (a[i] ?? 0) - (b[i] ?? 0);
    sumSq += diff * diff;
  }
  if (sumSq === 0) return Number.POSITIVE_INFINITY;
  const mse = sumSq / len;
  return 10 * Math.log10((255 * 255) / mse);
}

export interface BackendParityReport {
  readonly drawStateExactMatch: boolean;
  readonly psnrDb: number;
  readonly passesPsnrThreshold: boolean;
  readonly mismatchReasons: readonly string[];
}

/**
 * Compares decoded draw-state telemetry between WebGPU and WebGL2 executions (and optional
 * RGBA8888 framebuffer captures via PSNR) at `1x`, `2x`, `3x`, or `4x` internal resolution.
 */
export function verifyWebGpuWebGl2Parity(
  webgpuMetrics: Gpu3dExecutionMetrics,
  webgl2Metrics: Gpu3dExecutionMetrics,
  webgpuPixels?: Uint8Array,
  webgl2Pixels?: Uint8Array,
  minPsnrDb = 40.0,
): BackendParityReport {
  const mismatchReasons: string[] = [];
  const compareFields: ReadonlyArray<keyof Gpu3dExecutionMetrics> = [
    "internalScale",
    "targetWidth",
    "targetHeight",
    "commandCount",
    "passCount",
    "drawCalls",
    "trianglesSubmitted",
    "texturesUploaded",
    "textureCacheHits",
    "textureCacheSize",
    "rttCaptures",
    "rttBinds",
  ];
  for (const field of compareFields) {
    if (webgpuMetrics[field] !== webgl2Metrics[field]) {
      mismatchReasons.push(
        `${field}: webgpu=${String(webgpuMetrics[field])} vs webgl2=${String(webgl2Metrics[field])}`,
      );
    }
  }
  const psnrDb =
    webgpuPixels && webgl2Pixels ? computePsnrDb(webgpuPixels, webgl2Pixels) : Number.POSITIVE_INFINITY;
  const passesPsnrThreshold = psnrDb >= minPsnrDb;
  if (!passesPsnrThreshold) {
    mismatchReasons.push(`PSNR ${psnrDb.toFixed(2)} dB < ${minPsnrDb} dB`);
  }
  return {
    drawStateExactMatch: mismatchReasons.length === 0,
    psnrDb,
    passesPsnrThreshold,
    mismatchReasons,
  };
}

export interface CpuReferencePspGuResult {
  readonly width: number;
  readonly height: number;
  readonly internalScale: 1 | 2 | 3 | 4;
  readonly pixels: Uint8Array;
  readonly rttPool: ReadonlyArray<Uint8Array | null>; // indices 0..7 correspond to render_target_id 1..8
  readonly rttDims: ReadonlyArray<{ readonly width: number; readonly height: number } | null>;
  readonly slot0: PspGuUniformSlot0Data;
  readonly viewport: { readonly x: number; readonly y: number; readonly width: number; readonly height: number };
  readonly scissor: { readonly x: number; readonly y: number; readonly width: number; readonly height: number };
  readonly metrics: Gpu3dExecutionMetrics;
}

function pspAlphaTestPass(func: number, val: number, refVal: number): boolean {
  switch (func & 7) {
    case PSP_ALPHA_FUNC.NEVER:
      return false;
    case PSP_ALPHA_FUNC.ALWAYS:
      return true;
    case PSP_ALPHA_FUNC.EQUAL:
      return val === refVal;
    case PSP_ALPHA_FUNC.NOTEQUAL:
      return val !== refVal;
    case PSP_ALPHA_FUNC.LESS:
      return val < refVal;
    case PSP_ALPHA_FUNC.LEQUAL:
      return val <= refVal;
    case PSP_ALPHA_FUNC.GREATER:
      return val > refVal;
    case PSP_ALPHA_FUNC.GEQUAL:
    default:
      return val >= refVal;
  }
}

function pspColorTestPass(func: number, val: number, refVal: number): boolean {
  switch (func & 3) {
    case PSP_COLOR_FUNC.NEVER:
      return false;
    case PSP_COLOR_FUNC.ALWAYS:
      return true;
    case PSP_COLOR_FUNC.EQUAL:
      return val === refVal;
    case PSP_COLOR_FUNC.NOTEQUAL:
    default:
      return val !== refVal;
  }
}

function evalPspBlendFactor(
  factor: number,
  srcRgb: readonly [number, number, number],
  srcA: number,
  dstRgb: readonly [number, number, number],
  dstA: number,
  fix: readonly [number, number, number],
  isSrc: boolean,
): readonly [number, number, number] {
  switch (factor & 0x0f) {
    case PSP_BLEND_FACTOR.COLOR:
      return isSrc ? dstRgb : srcRgb;
    case PSP_BLEND_FACTOR.ONE_MINUS_COLOR: {
      const base = isSrc ? dstRgb : srcRgb;
      return [1 - base[0], 1 - base[1], 1 - base[2]];
    }
    case PSP_BLEND_FACTOR.SRC_ALPHA:
      return [srcA, srcA, srcA];
    case PSP_BLEND_FACTOR.ONE_MINUS_SRC_ALPHA:
      return [1 - srcA, 1 - srcA, 1 - srcA];
    case PSP_BLEND_FACTOR.DST_ALPHA:
      return [dstA, dstA, dstA];
    case PSP_BLEND_FACTOR.ONE_MINUS_DST_ALPHA:
      return [1 - dstA, 1 - dstA, 1 - dstA];
    case PSP_BLEND_FACTOR.DOUBLE_SRC_ALPHA: {
      const a2 = Math.min(1, srcA * 2);
      return [a2, a2, a2];
    }
    case PSP_BLEND_FACTOR.ONE_MINUS_DOUBLE_SRC_ALPHA: {
      const a2 = Math.min(1, srcA * 2);
      return [1 - a2, 1 - a2, 1 - a2];
    }
    case PSP_BLEND_FACTOR.DOUBLE_DST_ALPHA: {
      const a2 = Math.min(1, dstA * 2);
      return [a2, a2, a2];
    }
    case PSP_BLEND_FACTOR.ONE_MINUS_DOUBLE_DST_ALPHA: {
      const a2 = Math.min(1, dstA * 2);
      return [1 - a2, 1 - a2, 1 - a2];
    }
    case PSP_BLEND_FACTOR.FIX:
      return fix;
    default:
      return [1, 1, 1];
  }
}

function samplePspCpuTex(
  tex: CpuRefTexture,
  uIn: number,
  vIn: number,
  clampU: boolean,
  clampV: boolean,
  nearest: boolean,
): [number, number, number, number] {
  if (tex.width <= 0 || tex.height <= 0 || tex.rgba.byteLength === 0) {
    return [1, 1, 1, 1];
  }
  const wrapCoord = (c: number, clamp: boolean): number => {
    if (clamp) return Math.max(0, Math.min(0.999999, c));
    return c - Math.floor(c);
  };
  const wrapIdx = (idx: number, dim: number, clamp: boolean): number => {
    if (clamp) return Math.max(0, Math.min(dim - 1, idx));
    const m = idx % dim;
    return m < 0 ? m + dim : m;
  };
  const readPx = (x: number, y: number): [number, number, number, number] => {
    const off = (y * tex.width + x) * 4;
    return [
      (tex.rgba[off] ?? 255) / 255,
      (tex.rgba[off + 1] ?? 255) / 255,
      (tex.rgba[off + 2] ?? 255) / 255,
      (tex.rgba[off + 3] ?? 255) / 255,
    ];
  };
  const u = wrapCoord(uIn, clampU);
  const v = wrapCoord(vIn, clampV);
  if (nearest) {
    const tx = Math.max(0, Math.min(tex.width - 1, Math.floor(u * tex.width)));
    const ty = Math.max(0, Math.min(tex.height - 1, Math.floor(v * tex.height)));
    return readPx(tx, ty);
  }
  const fx = u * tex.width - 0.5;
  const fy = v * tex.height - 0.5;
  const x0i = Math.floor(fx);
  const y0i = Math.floor(fy);
  const tx = fx - x0i;
  const ty = fy - y0i;
  const x0 = wrapIdx(x0i, tex.width, clampU);
  const x1 = wrapIdx(x0i + 1, tex.width, clampU);
  const y0 = wrapIdx(y0i, tex.height, clampV);
  const y1 = wrapIdx(y0i + 1, tex.height, clampV);
  const c00 = readPx(x0, y0);
  const c10 = readPx(x1, y0);
  const c01 = readPx(x0, y1);
  const c11 = readPx(x1, y1);
  return [
    (c00[0] * (1 - tx) + c10[0] * tx) * (1 - ty) + (c01[0] * (1 - tx) + c11[0] * tx) * ty,
    (c00[1] * (1 - tx) + c10[1] * tx) * (1 - ty) + (c01[1] * (1 - tx) + c11[1] * tx) * ty,
    (c00[2] * (1 - tx) + c10[2] * tx) * (1 - ty) + (c01[2] * (1 - tx) + c11[2] * tx) * ty,
    (c00[3] * (1 - tx) + c10[3] * tx) * (1 - ty) + (c01[3] * (1 - tx) + c11[3] * tx) * ty,
  ];
}

/**
 * Deterministic CPU reference implementation of the locked `WGP1` `SHADER_PSP_GU` pipeline
 * (`480x272`, `1x-4x`, 64-byte vertex stride, 128-byte Uniform Slot 0, 8 Virtual EDRAM RTTs).
 * Mirrors `psp_gu.wgsl`, `psp_gu.glsl`, and `crates/chips/psp-ge/src/sw_raster.rs` for PSNR & parity testing.
 */
export function executePspGuCpuReference(
  cmdBytes: Uint8Array,
  internalScale: 1 | 2 | 3 | 4 = 1,
): CpuReferencePspGuResult {
  const t0 = performance.now();
  const scale = (Math.max(1, Math.min(4, internalScale | 0)) as 1 | 2 | 3 | 4);
  const width = PSP_GU_BASE_WIDTH * scale;
  const height = PSP_GU_BASE_HEIGHT * scale;
  const primaryPixels = new Uint8Array(width * height * 4);
  const primaryDepthBuf = new Float32Array(width * height).fill(1.0);
  const primaryStencilBuf = new Uint8Array(width * height);
  const rttRenderTargets: Array<Uint8Array | null> = Array.from(
    { length: PSP_VIRTUAL_RTT_POOL_SIZE },
    () => null,
  );
  const rttDepthBufs: Array<Float32Array | null> = Array.from(
    { length: PSP_VIRTUAL_RTT_POOL_SIZE },
    () => null,
  );
  const rttStencilBufs: Array<Uint8Array | null> = Array.from(
    { length: PSP_VIRTUAL_RTT_POOL_SIZE },
    () => null,
  );
  const rttPool: Array<Uint8Array | null> = Array.from(
    { length: PSP_VIRTUAL_RTT_POOL_SIZE },
    () => null,
  );
  const rttDims: Array<{ readonly width: number; readonly height: number } | null> = Array.from(
    { length: PSP_VIRTUAL_RTT_POOL_SIZE },
    () => null,
  );
  const texCache = new TextureHashCache<CpuRefTexture>(256);

  let slot0 = createDefaultPspGuSlot0(scale);
  let viewport = { x: 0, y: 0, width, height };
  let depthMin = 0.0;
  let depthMax = 1.0;
  let scissor = { x: 0, y: 0, width, height };
  let activeTex: CpuRefTexture | null = null;
  let activeTargetPixels: Uint8Array = primaryPixels;
  let activeDepthBuf: Float32Array = primaryDepthBuf;
  let activeStencilBuf: Uint8Array = primaryStencilBuf;
  let activeRenderTargetId = 0;
  let verticesF32: Float32Array = new Float32Array(0);
  let vertexStrideFloats = 16;
  let indicesU16: Uint16Array | null = null;
  let indicesU32: Uint32Array | null = null;

  let commandCount = 0;
  let passCount = 0;
  let drawCalls = 0;
  let trianglesSubmitted = 0;
  let texturesUploaded = 0;
  let textureCacheHits = 0;
  let rttCaptures = 0;
  let rttBinds = 0;

  const ensureRttRenderBuffers = (rttIdx: number): {
    color: Uint8Array;
    depth: Float32Array;
    stencil: Uint8Array;
  } => {
    let color = rttRenderTargets[rttIdx];
    if (!color) {
      color = new Uint8Array(width * height * 4);
      rttRenderTargets[rttIdx] = color;
    }
    let depth = rttDepthBufs[rttIdx];
    if (!depth) {
      depth = new Float32Array(width * height).fill(1.0);
      rttDepthBufs[rttIdx] = depth;
    }
    let stencil = rttStencilBufs[rttIdx];
    if (!stencil) {
      stencil = new Uint8Array(width * height);
      rttStencilBufs[rttIdx] = stencil;
    }
    return { color, depth, stencil };
  };

  const rasterizeTri = (i0: number, i1: number, i2: number): void => {
    const readV = (idx: number) => {
      const base = idx * vertexStrideFloats;
      if (base + 15 >= verticesF32.length) return null;
      const cx = verticesF32[base]!;
      const cy = verticesF32[base + 1]!;
      const cz = verticesF32[base + 2]!;
      const cw = Math.abs(verticesF32[base + 3]!) < 1e-5 ? 1.0 : verticesF32[base + 3]!;
      const invW = 1.0 / cw;
      const ndcX = cx * invW;
      const ndcY = cy * invW;
      const z01 = Math.max(0, Math.min(1, (cz * invW + 1.0) * 0.5));
      const z = Math.max(0, Math.min(1, depthMin + z01 * (depthMax - depthMin)));
      return {
        sx: viewport.x + (ndcX * 0.5 + 0.5) * viewport.width,
        sy: viewport.y + (0.5 - ndcY * 0.5) * viewport.height,
        z,
        invW,
        r: verticesF32[base + 4]!,
        g: verticesF32[base + 5]!,
        b: verticesF32[base + 6]!,
        a: verticesF32[base + 7]!,
        sr: verticesF32[base + 8]!,
        sg: verticesF32[base + 9]!,
        sb: verticesF32[base + 10]!,
        fogZ: verticesF32[base + 11]!,
        u: verticesF32[base + 12]!,
        v: verticesF32[base + 13]!,
        flags: Math.max(0, Math.floor(verticesF32[base + 14]! + 0.5)) >>> 0,
      };
    };

    const v0 = readV(i0);
    const v1 = readV(i1);
    const v2 = readV(i2);
    if (!v0 || !v1 || !v2) return;

    const area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
    if (Math.abs(area) < 1e-5) return;
    const invArea = 1 / area;

    const minX = Math.max(scissor.x, Math.floor(Math.min(v0.sx, v1.sx, v2.sx)));
    const maxX = Math.min(scissor.x + scissor.width - 1, Math.ceil(Math.max(v0.sx, v1.sx, v2.sx)));
    const minY = Math.max(scissor.y, Math.floor(Math.min(v0.sy, v1.sy, v2.sy)));
    const maxY = Math.min(scissor.y + scissor.height - 1, Math.ceil(Math.max(v0.sy, v1.sy, v2.sy)));

    const flags = v0.flags;
    const vTextured = (flags & PSP_GU_ATTR_BIT.TEXTURED) !== 0;
    const texFunc = (flags >>> PSP_GU_ATTR_BIT.TEX_FUNC_SHIFT) & 7;
    const texAlpha = (flags & PSP_GU_ATTR_BIT.TEX_ALPHA) !== 0;
    const texDouble = (flags & PSP_GU_ATTR_BIT.TEX_COLOR_DOUBLE) !== 0;
    const vFog = (flags & PSP_GU_ATTR_BIT.FOG_ENABLE) !== 0;
    const vAlphaTest = (flags & PSP_GU_ATTR_BIT.ALPHA_TEST_ENABLE) !== 0;
    const vAlphaFunc = (flags >>> PSP_GU_ATTR_BIT.ALPHA_FUNC_SHIFT) & 7;
    const vColorTest = (flags & PSP_GU_ATTR_BIT.COLOR_TEST_ENABLE) !== 0;
    const vColorFunc = (flags >>> PSP_GU_ATTR_BIT.COLOR_FUNC_SHIFT) & 3;
    const throughMode = (flags & PSP_GU_ATTR_BIT.THROUGH_MODE) !== 0;
    const sepSpec = (flags & PSP_GU_ATTR_BIT.SEPARATE_SPECULAR) !== 0;
    const clampU =
      (flags & PSP_GU_ATTR_BIT.CLAMP_U) !== 0 ||
      ((activeTex?.texFlags ?? 0) & PSP_TEX_FLAG.CLAMP_U) !== 0;
    const clampV =
      (flags & PSP_GU_ATTR_BIT.CLAMP_V) !== 0 ||
      ((activeTex?.texFlags ?? 0) & PSP_TEX_FLAG.CLAMP_V) !== 0;
    const nearest =
      (flags & PSP_GU_ATTR_BIT.NEAREST_FILTER) !== 0 ||
      ((activeTex?.texFlags ?? 0) & PSP_TEX_FLAG.NEAREST) !== 0;

    const clearMode = (slot0.guFlags & PSP_GU_FLAG_BIT.CLEAR_MODE) !== 0;
    const depthTestOn = !clearMode && (slot0.guFlags & PSP_GU_FLAG_BIT.DEPTH_TEST) !== 0;
    const alphaBlendOn = !clearMode && (slot0.guFlags & PSP_GU_FLAG_BIT.ALPHA_BLEND) !== 0;
    const stencilTestOn = !clearMode && (slot0.guFlags & PSP_GU_FLAG_BIT.STENCIL_TEST) !== 0;
    const texEnabled = !clearMode && vTextured && (slot0.guFlags & PSP_GU_FLAG_BIT.TEX) !== 0;
    const blendState = alphaBlendOn ? decodePspBlendState(slot0.blendFixA, slot0.blendFixB) : null;
    const stencilState = stencilTestOn ? decodePspStencilState(slot0.blendFixB) : null;

    for (let py = minY; py <= maxY; py++) {
      if (py < 0 || py >= height) continue;
      for (let px = minX; px <= maxX; px++) {
        if (px < 0 || px >= width) continue;
        const cx = px + 0.5;
        const cy = py + 0.5;
        const w0 = ((v1.sx - cx) * (v2.sy - cy) - (v2.sx - cx) * (v1.sy - cy)) * invArea;
        const w1 = ((v2.sx - cx) * (v0.sy - cy) - (v0.sx - cx) * (v2.sy - cy)) * invArea;
        const w2 = 1 - w0 - w1;
        if (w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4) continue;

        const z = Math.max(0, Math.min(1, w0 * v0.z + w1 * v1.z + w2 * v2.z));
        const pidx = py * width + px;

        const pw0 = w0 * v0.invW;
        const pw1 = w1 * v1.invW;
        const pw2 = w2 * v2.invW;
        const psum = pw0 + pw1 + pw2;
        const bw0 = psum > 1e-8 ? pw0 / psum : w0;
        const bw1 = psum > 1e-8 ? pw1 / psum : w1;
        const bw2 = psum > 1e-8 ? pw2 / psum : w2;

        let r = bw0 * v0.r + bw1 * v1.r + bw2 * v2.r;
        let g = bw0 * v0.g + bw1 * v1.g + bw2 * v2.g;
        let b = bw0 * v0.b + bw1 * v1.b + bw2 * v2.b;
        let a = bw0 * v0.a + bw1 * v1.a + bw2 * v2.a;

        if (clearMode) {
          const off = pidx * 4;
          const a8 = Math.round(Math.max(0, Math.min(1, a)) * 255);
          activeTargetPixels[off] = Math.round(Math.max(0, Math.min(1, r)) * 255);
          activeTargetPixels[off + 1] = Math.round(Math.max(0, Math.min(1, g)) * 255);
          activeTargetPixels[off + 2] = Math.round(Math.max(0, Math.min(1, b)) * 255);
          activeTargetPixels[off + 3] = a8;
          activeStencilBuf[pidx] = a8;
          activeDepthBuf[pidx] = z;
          continue;
        }

        const sr = bw0 * v0.sr + bw1 * v1.sr + bw2 * v2.sr;
        const sg = bw0 * v0.sg + bw1 * v1.sg + bw2 * v2.sg;
        const sb = bw0 * v0.sb + bw1 * v1.sb + bw2 * v2.sb;
        const fogZ = bw0 * v0.fogZ + bw1 * v1.fogZ + bw2 * v2.fogZ;
        const u = bw0 * v0.u + bw1 * v1.u + bw2 * v2.u;
        const v = bw0 * v0.v + bw1 * v1.v + bw2 * v2.v;

        if (texEnabled) {
          const tex = activeTex
            ? samplePspCpuTex(activeTex, u, v, clampU, clampV, nearest)
            : [1, 1, 1, 1];
          const scaleC = texDouble ? 2.0 : 1.0;
          if (texFunc === PSP_TEX_FUNC.MODULATE) {
            r = r * tex[0]! * scaleC;
            g = g * tex[1]! * scaleC;
            b = b * tex[2]! * scaleC;
            a = texAlpha ? a * tex[3]! : a;
          } else if (texFunc === PSP_TEX_FUNC.DECAL) {
            if (texAlpha) {
              const ta = tex[3]!;
              r = (r * (1 - ta) + tex[0]! * ta) * scaleC;
              g = (g * (1 - ta) + tex[1]! * ta) * scaleC;
              b = (b * (1 - ta) + tex[2]! * ta) * scaleC;
            } else {
              r = tex[0]! * scaleC;
              g = tex[1]! * scaleC;
              b = tex[2]! * scaleC;
            }
          } else if (texFunc === PSP_TEX_FUNC.BLEND) {
            r = (r * (1 - tex[0]!) + slot0.texEnvColor[0] * tex[0]!) * scaleC;
            g = (g * (1 - tex[1]!) + slot0.texEnvColor[1] * tex[1]!) * scaleC;
            b = (b * (1 - tex[2]!) + slot0.texEnvColor[2] * tex[2]!) * scaleC;
            a = texAlpha ? a * tex[3]! : a;
          } else if (texFunc === PSP_TEX_FUNC.REPLACE) {
            r = tex[0]! * scaleC;
            g = tex[1]! * scaleC;
            b = tex[2]! * scaleC;
            a = texAlpha ? tex[3]! : a;
          } else {
            // ADD
            r = (r + tex[0]!) * scaleC;
            g = (g + tex[1]!) * scaleC;
            b = (b + tex[2]!) * scaleC;
            a = texAlpha ? a * tex[3]! : a;
          }
          r = Math.max(0, Math.min(1, r));
          g = Math.max(0, Math.min(1, g));
          b = Math.max(0, Math.min(1, b));
          a = Math.max(0, Math.min(1, a));
        }

        if (sepSpec) {
          r = Math.max(0, Math.min(1, r + sr));
          g = Math.max(0, Math.min(1, g + sg));
          b = Math.max(0, Math.min(1, b + sb));
        }

        if (
          !throughMode &&
          vFog &&
          (slot0.guFlags & PSP_GU_FLAG_BIT.FOG) !== 0 &&
          slot0.fogParams[2] > 0.5
        ) {
          const fogCoef = Math.max(
            0,
            Math.min(1, (slot0.fogParams[0] - fogZ) * slot0.fogParams[1]),
          );
          r = slot0.fogColor[0] * (1 - fogCoef) + r * fogCoef;
          g = slot0.fogColor[1] * (1 - fogCoef) + g * fogCoef;
          b = slot0.fogColor[2] * (1 - fogCoef) + b * fogCoef;
        }

        r = Math.max(0, Math.min(1, r));
        g = Math.max(0, Math.min(1, g));
        b = Math.max(0, Math.min(1, b));
        a = Math.max(0, Math.min(1, a));

        const alphaTestOn = vAlphaTest || (slot0.guFlags & PSP_GU_FLAG_BIT.ALPHA_TEST) !== 0;
        if (alphaTestOn) {
          const alphaFunc = vAlphaTest ? vAlphaFunc : slot0.alphaFunc;
          const mask = slot0.alphaMask & 0xff;
          const a8 = Math.floor(a * 255 + 0.5) & mask;
          if (!pspAlphaTestPass(alphaFunc, a8, slot0.alphaRef & mask)) {
            continue;
          }
        }

        const colorTestOn = vColorTest || (slot0.guFlags & PSP_GU_FLAG_BIT.COLOR_TEST) !== 0;
        if (colorTestOn) {
          const colorFunc = vColorTest ? vColorFunc : PSP_COLOR_FUNC.ALWAYS;
          const r8 = Math.floor(r * 255 + 0.5) & 0xff;
          const g8 = Math.floor(g * 255 + 0.5) & 0xff;
          const b8 = Math.floor(b * 255 + 0.5) & 0xff;
          const maskBgr = slot0.colorTestMask & 0x00ffffff;
          const valBgr = (r8 | (g8 << 8) | (b8 << 16)) & maskBgr;
          const refBgr = slot0.colorTestRef & maskBgr;
          if (!pspColorTestPass(colorFunc, valBgr, refBgr)) {
            continue;
          }
        }

        if (stencilState) {
          const curS = activeStencilBuf[pidx]!;
          if (
            !pspAlphaTestPass(
              stencilState.func,
              stencilState.ref & stencilState.mask,
              curS & stencilState.mask,
            )
          ) {
            continue;
          }
        }

        if (depthTestOn) {
          if (z > activeDepthBuf[pidx]!) continue;
          activeDepthBuf[pidx] = z;
        }

        if (stencilState) {
          activeStencilBuf[pidx] = stencilState.ref;
        }

        const off = pidx * 4;
        if (blendState) {
          const dr = (activeTargetPixels[off] ?? 0) / 255;
          const dg = (activeTargetPixels[off + 1] ?? 0) / 255;
          const db = (activeTargetPixels[off + 2] ?? 0) / 255;
          const da = (activeTargetPixels[off + 3] ?? 0) / 255;
          const srcRgb: readonly [number, number, number] = [r, g, b];
          const dstRgb: readonly [number, number, number] = [dr, dg, db];
          const sf = evalPspBlendFactor(
            blendState.srcFactor,
            srcRgb,
            a,
            dstRgb,
            da,
            blendState.fixA,
            true,
          );
          const df = evalPspBlendFactor(
            blendState.dstFactor,
            srcRgb,
            a,
            dstRgb,
            da,
            blendState.fixB,
            false,
          );
          for (let c = 0; c < 3; c++) {
            const s = srcRgb[c]!;
            const d = dstRgb[c]!;
            let outC: number;
            switch (blendState.op) {
              case PSP_BLEND_OP.SUBTRACT:
                outC = s * sf[c]! - d * df[c]!;
                break;
              case PSP_BLEND_OP.REVERSE_SUBTRACT:
                outC = d * df[c]! - s * sf[c]!;
                break;
              case PSP_BLEND_OP.MIN:
                outC = Math.min(s, d);
                break;
              case PSP_BLEND_OP.MAX:
                outC = Math.max(s, d);
                break;
              case PSP_BLEND_OP.ABS:
                outC = Math.abs(s - d);
                break;
              case PSP_BLEND_OP.ADD:
              default:
                outC = s * sf[c]! + d * df[c]!;
                break;
            }
            activeTargetPixels[off + c] = Math.round(Math.max(0, Math.min(1, outC)) * 255);
          }
          // PSP alpha blending preserves destination EDRAM alpha (stencil channel)
        } else {
          activeTargetPixels[off] = Math.round(r * 255);
          activeTargetPixels[off + 1] = Math.round(g * 255);
          activeTargetPixels[off + 2] = Math.round(b * 255);
          activeTargetPixels[off + 3] = Math.round(a * 255);
        }
      }
    }
  };

  for (const cmd of iterateGpuCommands(cmdBytes)) {
    commandCount++;
    switch (cmd.opcode) {
      case GpuCommandOpcode.BeginPass: {
        passCount++;
        activeRenderTargetId = cmd.renderTargetId;
        if (cmd.renderTargetId >= 1 && cmd.renderTargetId <= PSP_VIRTUAL_RTT_POOL_SIZE) {
          const rt = ensureRttRenderBuffers(cmd.renderTargetId - 1);
          activeTargetPixels = rt.color;
          activeDepthBuf = rt.depth;
          activeStencilBuf = rt.stencil;
        } else {
          activeTargetPixels = primaryPixels;
          activeDepthBuf = primaryDepthBuf;
          activeStencilBuf = primaryStencilBuf;
        }
        if ((cmd.clearFlags & 1) !== 0) {
          const r = cmd.clearRgba & 0xff;
          const g = (cmd.clearRgba >>> 8) & 0xff;
          const b = (cmd.clearRgba >>> 16) & 0xff;
          const a = (cmd.clearRgba >>> 24) & 0xff;
          for (let i = 0; i < activeTargetPixels.length; i += 4) {
            activeTargetPixels[i] = r;
            activeTargetPixels[i + 1] = g;
            activeTargetPixels[i + 2] = b;
            activeTargetPixels[i + 3] = a;
          }
        }
        if ((cmd.clearFlags & 2) !== 0) {
          activeDepthBuf.fill(cmd.clearDepth);
        }
        if ((cmd.clearFlags & 4) !== 0) {
          activeStencilBuf.fill((cmd.clearRgba >>> 24) & 0xff);
        }
        break;
      }
      case GpuCommandOpcode.SetViewport:
        viewport = {
          x: Math.round(cmd.x * scale),
          y: Math.round(cmd.y * scale),
          width: Math.max(1, Math.round(cmd.width * scale)),
          height: Math.max(1, Math.round(cmd.height * scale)),
        };
        depthMin = cmd.minDepth;
        depthMax = cmd.maxDepth;
        break;
      case GpuCommandOpcode.SetScissor:
        scissor = {
          x: cmd.x * scale,
          y: cmd.y * scale,
          width: cmd.width * scale,
          height: cmd.height * scale,
        };
        break;
      case GpuCommandOpcode.UploadTexture: {
        const existing = texCache.get(cmd.contentHash);
        if (existing) {
          textureCacheHits++;
        } else {
          texturesUploaded++;
          texCache.set(cmd.contentHash, {
            width: Math.max(1, cmd.width),
            height: Math.max(1, cmd.height),
            texFlags: cmd.texFlags,
            rgba: new Uint8Array(cmd.data),
          });
        }
        break;
      }
      case GpuCommandOpcode.BindTexture:
        activeTex = texCache.get(cmd.contentHash) ?? null;
        break;
      case GpuCommandOpcode.SetUniforms:
        if (cmd.slot === 0) {
          slot0 = unpackPspGuUniformSlot0(cmd.data);
          slot0.internalScale = scale;
        }
        break;
      case GpuCommandOpcode.UploadVertices: {
        vertexStrideFloats = Math.max(16, Math.floor(cmd.strideBytes / 4));
        const aligned = new Uint8Array(cmd.data.byteLength);
        aligned.set(cmd.data);
        verticesF32 = new Float32Array(aligned.buffer, 0, Math.floor(aligned.byteLength / 4));
        break;
      }
      case GpuCommandOpcode.UploadIndices: {
        const aligned = new Uint8Array(cmd.data.byteLength);
        aligned.set(cmd.data);
        if (cmd.indexFormat === GpuIndexFormat.Uint32) {
          indicesU32 = new Uint32Array(aligned.buffer, 0, cmd.indexCount);
          indicesU16 = null;
        } else {
          indicesU16 = new Uint16Array(aligned.buffer, 0, cmd.indexCount);
          indicesU32 = null;
        }
        break;
      }
      case GpuCommandOpcode.DrawArrays: {
        drawCalls++;
        trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
        if (cmd.topology === GpuPrimitiveTopology.TriangleList) {
          for (let i = 0; i + 2 < cmd.vertexCount; i += 3) {
            rasterizeTri(cmd.firstVertex + i, cmd.firstVertex + i + 1, cmd.firstVertex + i + 2);
          }
        } else if (cmd.topology === GpuPrimitiveTopology.TriangleStrip) {
          for (let i = 0; i + 2 < cmd.vertexCount; i++) {
            rasterizeTri(cmd.firstVertex + i, cmd.firstVertex + i + 1, cmd.firstVertex + i + 2);
          }
        }
        break;
      }
      case GpuCommandOpcode.DrawIndexed: {
        drawCalls++;
        trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
        const getIdx = (pos: number): number =>
          (indicesU32 ? (indicesU32[pos] ?? 0) : (indicesU16?.[pos] ?? 0)) + cmd.baseVertex;
        if (cmd.topology === GpuPrimitiveTopology.TriangleList) {
          for (let i = 0; i + 2 < cmd.indexCount; i += 3) {
            rasterizeTri(
              getIdx(cmd.firstIndex + i),
              getIdx(cmd.firstIndex + i + 1),
              getIdx(cmd.firstIndex + i + 2),
            );
          }
        } else if (cmd.topology === GpuPrimitiveTopology.TriangleStrip) {
          for (let i = 0; i + 2 < cmd.indexCount; i++) {
            rasterizeTri(
              getIdx(cmd.firstIndex + i),
              getIdx(cmd.firstIndex + i + 1),
              getIdx(cmd.firstIndex + i + 2),
            );
          }
        }
        break;
      }
      case GpuCommandOpcode.CaptureVirtualRtt: {
        rttCaptures++;
        const rttIdx = resolvePspRttSlotIndex(cmd.rttId);
        const srcBuf =
          activeRenderTargetId >= 1 && activeRenderTargetId <= PSP_VIRTUAL_RTT_POOL_SIZE
            ? ensureRttRenderBuffers(activeRenderTargetId - 1).color
            : primaryPixels;
        const capW = Math.max(1, Math.min(PSP_GU_BASE_WIDTH, cmd.width || PSP_GU_BASE_WIDTH)) * scale;
        const capH =
          Math.max(1, Math.min(PSP_GU_BASE_HEIGHT, cmd.height || PSP_GU_BASE_HEIGHT)) * scale;
        if (capW === width && capH === height) {
          const copy = new Uint8Array(srcBuf.byteLength);
          copy.set(srcBuf);
          rttPool[rttIdx] = copy;
        } else {
          const cropped = new Uint8Array(capW * capH * 4);
          const rowBytes = capW * 4;
          const srcStride = width * 4;
          for (let y = 0; y < capH; y++) {
            cropped.set(srcBuf.subarray(y * srcStride, y * srcStride + rowBytes), y * rowBytes);
          }
          rttPool[rttIdx] = cropped;
        }
        rttDims[rttIdx] = { width: capW, height: capH };
        break;
      }
      case GpuCommandOpcode.BindVirtualRtt: {
        rttBinds++;
        const rttIdx = resolvePspRttSlotIndex(cmd.rttId);
        const captured = rttPool[rttIdx];
        const dims = rttDims[rttIdx];
        if (captured && dims) {
          activeTex = { width: dims.width, height: dims.height, texFlags: 0, rgba: captured };
        } else {
          const fallbackRt = rttRenderTargets[rttIdx];
          if (fallbackRt) {
            activeTex = { width, height, texFlags: 0, rgba: fallbackRt };
          }
        }
        break;
      }
      default:
        break;
    }
  }

  return {
    width,
    height,
    internalScale: scale,
    pixels: primaryPixels,
    rttPool,
    rttDims,
    slot0,
    viewport,
    scissor,
    metrics: {
      backend: "webgpu",
      internalScale: scale,
      targetWidth: width,
      targetHeight: height,
      commandCount,
      passCount,
      drawCalls,
      trianglesSubmitted,
      texturesUploaded,
      textureCacheHits,
      textureCacheSize: texCache.size,
      rttCaptures,
      rttBinds,
      gpuMs: performance.now() - t0,
    },
  };
}

export interface Psx3dVertexAttrOptions {
  textured?: boolean;
  rawTexture?: boolean;
  semiTransparent?: boolean;
  semiMode?: 0 | 1 | 2 | 3;
  dither?: boolean;
  gouraud?: boolean;
  checkMask?: boolean;
  setMask?: boolean;
  texDepth?: 0 | 1 | 2 | 3;
  alphaTestDiscard?: boolean;
}

export interface PsxTexWindow {
  readonly maskX: number; // 0..31 (steps of 8 texels)
  readonly maskY: number; // 0..31 (steps of 8 texels)
  readonly offsetX: number; // 0..31 (steps of 8 texels)
  readonly offsetY: number; // 0..31 (steps of 8 texels)
}

export interface Psx3dUniformSlot0Data {
  psxFlags: number;
  texWindow: number; // GP0(E2) bits 0..19
  internalScale: number; // 1..4
  blendMode: number; // PSX_BLEND_MODE (0..4)
  drawArea: [number, number, number, number]; // [x, y, w, h]
  displayArea: [number, number, number, number]; // [x, y, dispW, dispH]
  clearColor: [number, number, number, number];
}

export function packPsx3dVertexAttr(opts: Psx3dVertexAttrOptions): number {
  let bits = 0;
  if (opts.textured) bits |= PSX_3D_ATTR_BIT.TEXTURED;
  if (opts.rawTexture) bits |= PSX_3D_ATTR_BIT.RAW_TEXTURE;
  if (opts.semiTransparent) bits |= PSX_3D_ATTR_BIT.SEMI_TRANSPARENT;
  bits |= ((opts.semiMode ?? 0) & 3) << PSX_3D_ATTR_BIT.SEMI_MODE_SHIFT;
  if (opts.dither) bits |= PSX_3D_ATTR_BIT.DITHER;
  if (opts.gouraud) bits |= PSX_3D_ATTR_BIT.GOURAUD;
  if (opts.checkMask) bits |= PSX_3D_ATTR_BIT.CHECK_MASK;
  if (opts.setMask) bits |= PSX_3D_ATTR_BIT.SET_MASK;
  bits |= ((opts.texDepth ?? PSX_TEX_DEPTH.DIRECT15) & 3) << PSX_3D_ATTR_BIT.TEX_DEPTH_SHIFT;
  if (opts.alphaTestDiscard ?? Boolean(opts.textured)) {
    bits |= PSX_3D_ATTR_BIT.ALPHA_TEST_DISCARD;
  }
  return bits;
}

export function unpackPsx3dVertexAttr(rawAttrX: number): Required<Psx3dVertexAttrOptions> {
  const bits = Math.max(0, Math.floor(rawAttrX + 0.5)) >>> 0;
  return {
    textured: (bits & PSX_3D_ATTR_BIT.TEXTURED) !== 0,
    rawTexture: (bits & PSX_3D_ATTR_BIT.RAW_TEXTURE) !== 0,
    semiTransparent: (bits & PSX_3D_ATTR_BIT.SEMI_TRANSPARENT) !== 0,
    semiMode: (((bits >>> PSX_3D_ATTR_BIT.SEMI_MODE_SHIFT) & 3) as 0 | 1 | 2 | 3),
    dither: (bits & PSX_3D_ATTR_BIT.DITHER) !== 0,
    gouraud: (bits & PSX_3D_ATTR_BIT.GOURAUD) !== 0,
    checkMask: (bits & PSX_3D_ATTR_BIT.CHECK_MASK) !== 0,
    setMask: (bits & PSX_3D_ATTR_BIT.SET_MASK) !== 0,
    texDepth: (((bits >>> PSX_3D_ATTR_BIT.TEX_DEPTH_SHIFT) & 3) as 0 | 1 | 2 | 3),
    alphaTestDiscard: (bits & PSX_3D_ATTR_BIT.ALPHA_TEST_DISCARD) !== 0,
  };
}

/** Packs GP0(E2) texture window parameters into bits 0..19 of `u0.tex_window`. */
export function packPsxTexWindow(win: PsxTexWindow): number {
  return (
    ((win.maskX & 31) |
      ((win.maskY & 31) << 5) |
      ((win.offsetX & 31) << 10) |
      ((win.offsetY & 31) << 15)) >>>
    0
  );
}

/** Unpacks bits 0..19 of `u0.tex_window` back into GP0(E2) mask/offset steps. */
export function unpackPsxTexWindow(packed: number): PsxTexWindow {
  const u = packed >>> 0;
  return {
    maskX: u & 31,
    maskY: (u >>> 5) & 31,
    offsetX: (u >>> 10) & 31,
    offsetY: (u >>> 15) & 31,
  };
}

/**
 * Encodes a 16-bit PSX ABGR1555 texel into SHADER_PSX_3D RGBA8888 format:
 * - `0x0000`: transparent black -> `[0, 0, 0, 0]` (discarded by alpha-test)
 * - non-zero with bit 15 (`STP`) = 0: opaque texel -> `[r8, g8, b8, 128]`
 * - any texel with bit 15 (`STP`) = 1 (incl. `0x8000`): STP-enabled -> `[r8, g8, b8, 255]`
 */
export function encodePsxTexel15ToRgba8(texel15: number): [number, number, number, number] {
  const v = texel15 & 0xffff;
  if (v === 0) {
    return [0, 0, 0, 0];
  }
  const r5 = v & 31;
  const g5 = (v >>> 5) & 31;
  const b5 = (v >>> 10) & 31;
  const stp = (v & 0x8000) !== 0;
  const expand = (c5: number): number => (c5 << 3) | (c5 >>> 2);
  return [expand(r5), expand(g5), expand(b5), stp ? 255 : 128];
}

export function createDefaultPsx3dSlot0(
  internalScale: 1 | 2 | 3 | 4 = 1,
  dispWidth = PSX_3D_BASE_WIDTH,
  dispHeight = PSX_3D_BASE_HEIGHT,
): Psx3dUniformSlot0Data {
  const w = Math.max(PSX_3D_MIN_WIDTH, Math.min(PSX_3D_MAX_WIDTH, dispWidth | 0));
  const h = Math.max(PSX_3D_MIN_HEIGHT, Math.min(PSX_3D_MAX_HEIGHT, dispHeight | 0));
  return {
    psxFlags: PSX_3D_FLAG_BIT.PGXP_ENABLED | PSX_3D_FLAG_BIT.DITHER_ENABLED,
    texWindow: 0,
    internalScale,
    blendMode: PSX_BLEND_MODE.OPAQUE,
    drawArea: [0, 0, w, h],
    displayArea: [0, 0, w, h],
    clearColor: [0, 0, 0, 1],
  };
}

export function packPsx3dUniformSlot0(
  slot0: Psx3dUniformSlot0Data,
  out = new Uint8Array(PSX_3D_UNIFORM_SLOT0_BYTES),
): Uint8Array {
  const view = new DataView(out.buffer, out.byteOffset, PSX_3D_UNIFORM_SLOT0_BYTES);
  view.setUint32(0, slot0.psxFlags >>> 0, true);
  view.setUint32(4, slot0.texWindow & 0x000fffff, true);
  view.setUint32(8, Math.max(1, Math.min(4, slot0.internalScale | 0)) >>> 0, true);
  view.setUint32(12, Math.max(0, Math.min(4, slot0.blendMode | 0)) >>> 0, true);
  const writeVec4 = (offset: number, v: readonly [number, number, number, number]): void => {
    view.setFloat32(offset, v[0], true);
    view.setFloat32(offset + 4, v[1], true);
    view.setFloat32(offset + 8, v[2], true);
    view.setFloat32(offset + 12, v[3], true);
  };
  writeVec4(16, slot0.drawArea);
  writeVec4(32, slot0.displayArea);
  writeVec4(48, slot0.clearColor);
  return out;
}

export function unpackPsx3dUniformSlot0(bytes: Uint8Array): Psx3dUniformSlot0Data {
  if (bytes.byteLength < PSX_3D_UNIFORM_SLOT0_BYTES) {
    return createDefaultPsx3dSlot0(1);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, PSX_3D_UNIFORM_SLOT0_BYTES);
  const readVec4 = (offset: number): [number, number, number, number] => [
    view.getFloat32(offset, true),
    view.getFloat32(offset + 4, true),
    view.getFloat32(offset + 8, true),
    view.getFloat32(offset + 12, true),
  ];
  const rawScale = view.getUint32(8, true);
  return {
    psxFlags: view.getUint32(0, true),
    texWindow: view.getUint32(4, true) & 0x000fffff,
    internalScale: Math.max(1, Math.min(4, rawScale || 1)),
    blendMode: Math.max(0, Math.min(4, view.getUint32(12, true))),
    drawArea: readVec4(16),
    displayArea: readVec4(32),
    clearColor: readVec4(48),
  };
}

/** Maps PSX Virtual VRAM `render_target_id` (`1..=8`) cleanly into 0-based pool index (`0..=7`). */
export function resolvePsxRttSlotIndex(rttId: number): number {
  if (rttId >= 1 && rttId <= PSX_VIRTUAL_RTT_POOL_SIZE) {
    return rttId - 1;
  }
  return Math.max(0, rttId % PSX_VIRTUAL_RTT_POOL_SIZE);
}

/**
 * Probes a `WGP1` `SHADER_PSX_3D` stream for its active 1x `displayArea` (`256..640` × `240..480`),
 * defaulting cleanly to `320×240` when no Slot 0 uniform precedes the pass.
 */
export function detectPsxDisplayDimensions(
  bytes: Uint8Array,
): { readonly width: number; readonly height: number } {
  for (const cmd of iterateGpuCommands(bytes)) {
    if (cmd.opcode === GpuCommandOpcode.SetUniforms && cmd.slot === 0) {
      if (cmd.data.byteLength >= PSX_3D_UNIFORM_SLOT0_BYTES) {
        const s0 = unpackPsx3dUniformSlot0(cmd.data);
        const w = Math.round(s0.displayArea[2]);
        const h = Math.round(s0.displayArea[3]);
        if (w >= PSX_3D_MIN_WIDTH && w <= PSX_3D_MAX_WIDTH && h >= PSX_3D_MIN_HEIGHT && h <= PSX_3D_MAX_HEIGHT) {
          return { width: w, height: h };
        }
      }
    }
  }
  return { width: PSX_3D_BASE_WIDTH, height: PSX_3D_BASE_HEIGHT };
}

export interface CpuReferencePsx3dResult {
  readonly width: number;
  readonly height: number;
  readonly displayWidth: number;
  readonly displayHeight: number;
  readonly internalScale: 1 | 2 | 3 | 4;
  readonly pixels: Uint8Array;
  readonly maskBuffer: Uint8Array;
  readonly rttPool: ReadonlyArray<Uint8Array | null>;
  readonly slot0: Psx3dUniformSlot0Data;
  readonly viewport: { readonly x: number; readonly y: number; readonly width: number; readonly height: number };
  readonly scissor: { readonly x: number; readonly y: number; readonly width: number; readonly height: number };
  readonly metrics: Gpu3dExecutionMetrics;
}

function samplePsxCpuTex(
  tex: CpuRefTexture,
  uIn: number,
  vIn: number,
  texWindow: number,
): [number, number, number, number] {
  const maskX = texWindow & 31;
  const maskY = (texWindow >>> 5) & 31;
  const offX = (texWindow >>> 10) & 31;
  const offY = (texWindow >>> 15) & 31;

  let sampleU = uIn;
  let sampleV = vIn;
  if (maskX !== 0 || maskY !== 0) {
    const uPx = Math.floor(uIn * tex.width) & 255;
    const vPx = Math.floor(vIn * tex.height) & 255;
    const uWin = (uPx & (~(maskX * 8) & 255)) | ((offX & maskX) * 8);
    const vWin = (vPx & (~(maskY * 8) & 255)) | ((offY & maskY) * 8);
    sampleU = (uWin + 0.5) / Math.max(1, tex.width);
    sampleV = (vWin + 0.5) / Math.max(1, tex.height);
  }

  const wrap = (c: number, repeat: boolean): number => {
    if (repeat) return c - Math.floor(c);
    return Math.max(0, Math.min(0.999999, c));
  };
  const u = wrap(sampleU, (tex.texFlags & PSX_TEX_FLAG.REPEAT_U) !== 0);
  const v = wrap(sampleV, (tex.texFlags & PSX_TEX_FLAG.REPEAT_V) !== 0);
  const tx = Math.max(0, Math.min(tex.width - 1, Math.floor(u * tex.width)));
  const ty = Math.max(0, Math.min(tex.height - 1, Math.floor(v * tex.height)));
  const off = (ty * tex.width + tx) * 4;
  return [
    (tex.rgba[off] ?? 255) / 255,
    (tex.rgba[off + 1] ?? 255) / 255,
    (tex.rgba[off + 2] ?? 255) / 255,
    (tex.rgba[off + 3] ?? 255) / 255,
  ];
}

/**
 * Deterministic CPU reference implementation of the locked `WGP1` `SHADER_PSX_3D` pipeline
 * (`ShaderPipelineId.Psx3d = 3`, 48-byte vertex stride, 64-byte Uniform Slot 0, dynamic
 * `256x240`..`640x480` scaled `1x-4x`, PGXP perspective vs affine interpolation, flat/Gouraud,
 * texture window mask/offset, `tex * color * 2.0` modulation, 4 PSX semi-transparency blend modes,
 * transparent black `0x0000` discard, mask bit check/set, 4x4 PSX Bayer dithering, and 1 MiB VRAM
 * Virtual RTT pool). Mirrors `psx_3d.wgsl` and `psx_3d.glsl` identically for PSNR parity testing.
 */
export function executePsx3dCpuReference(
  cmdBytes: Uint8Array,
  internalScale: 1 | 2 | 3 | 4 = 1,
): CpuReferencePsx3dResult {
  const t0 = performance.now();
  const scale = (Math.max(1, Math.min(4, internalScale | 0)) as 1 | 2 | 3 | 4);
  const disp = detectPsxDisplayDimensions(cmdBytes);
  const width = disp.width * scale;
  const height = disp.height * scale;
  const primaryPixels = new Uint8Array(width * height * 4);
  const depthBuf = new Float32Array(width * height).fill(1.0);
  const maskBuffer = new Uint8Array(width * height);
  const rttPool: Array<Uint8Array | null> = Array.from(
    { length: PSX_VIRTUAL_RTT_POOL_SIZE },
    () => null,
  );
  const texCache = new TextureHashCache<CpuRefTexture>(256);

  let slot0 = createDefaultPsx3dSlot0(scale, disp.width, disp.height);
  let viewport = { x: 0, y: 0, width, height };
  let scissor = { x: 0, y: 0, width, height };
  let activeTex: CpuRefTexture | null = null;
  let activeTargetPixels: Uint8Array = primaryPixels;
  let activeRenderTargetId = 0;
  let activePipelineFlags = 0;
  let verticesF32: Float32Array = new Float32Array(0);
  let vertexStrideFloats = 12;
  let indicesU16: Uint16Array | null = null;
  let indicesU32: Uint32Array | null = null;

  let commandCount = 0;
  let passCount = 0;
  let drawCalls = 0;
  let trianglesSubmitted = 0;
  let texturesUploaded = 0;
  let textureCacheHits = 0;
  let rttCaptures = 0;
  let rttBinds = 0;

  const ensureRttBuffer = (rttIdx: number): Uint8Array => {
    let buf = rttPool[rttIdx];
    if (!buf) {
      buf = new Uint8Array(width * height * 4);
      rttPool[rttIdx] = buf;
    }
    return buf;
  };

  const rasterizeTri = (i0: number, i1: number, i2: number): void => {
    const pgxpOn = (slot0.psxFlags & PSX_3D_FLAG_BIT.PGXP_ENABLED) !== 0;
    const readV = (idx: number) => {
      const base = idx * vertexStrideFloats;
      if (base + 11 >= verticesF32.length) return null;
      const cx = verticesF32[base]!;
      const cy = verticesF32[base + 1]!;
      const cz = verticesF32[base + 2]!;
      const rawW = verticesF32[base + 3]!;
      const safeW = Math.abs(rawW) < 1e-5 ? 1.0 : rawW;
      const ndcX = cx / safeW;
      const ndcY = cy / safeW;
      const ndcZ = (cz / safeW + 1.0) * 0.5;
      const invW = pgxpOn ? 1.0 / safeW : 1.0;
      return {
        sx: viewport.x + (ndcX * 0.5 + 0.5) * viewport.width,
        sy: viewport.y + (0.5 - ndcY * 0.5) * viewport.height,
        z: ndcZ,
        invW,
        r: verticesF32[base + 4]!,
        g: verticesF32[base + 5]!,
        b: verticesF32[base + 6]!,
        a: verticesF32[base + 7]!,
        u: verticesF32[base + 8]!,
        v: verticesF32[base + 9]!,
        flags: Math.max(0, Math.floor(verticesF32[base + 10]! + 0.5)) >>> 0,
      };
    };

    const v0 = readV(i0);
    const v1 = readV(i1);
    const v2 = readV(i2);
    if (!v0 || !v1 || !v2) return;

    const area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
    if (Math.abs(area) < 1e-5) return;
    const invArea = 1 / area;

    const minX = Math.max(scissor.x, Math.floor(Math.min(v0.sx, v1.sx, v2.sx)));
    const maxX = Math.min(scissor.x + scissor.width - 1, Math.ceil(Math.max(v0.sx, v1.sx, v2.sx)));
    const minY = Math.max(scissor.y, Math.floor(Math.min(v0.sy, v1.sy, v2.sy)));
    const maxY = Math.min(scissor.y + scissor.height - 1, Math.ceil(Math.max(v0.sy, v1.sy, v2.sy)));

    const flags = v0.flags;
    const vTextured = (flags & PSX_3D_ATTR_BIT.TEXTURED) !== 0;
    const rawTex = (flags & PSX_3D_ATTR_BIT.RAW_TEXTURE) !== 0;
    const vSemi = (flags & PSX_3D_ATTR_BIT.SEMI_TRANSPARENT) !== 0;
    const vDither = (flags & PSX_3D_ATTR_BIT.DITHER) !== 0;
    const alphaTestDiscard = (flags & PSX_3D_ATTR_BIT.ALPHA_TEST_DISCARD) !== 0;
    const texEnabled = vTextured && (slot0.psxFlags & PSX_3D_FLAG_BIT.TEXTURE_DISABLE) === 0;
    const trueColor24 = (slot0.psxFlags & PSX_3D_FLAG_BIT.TRUE_COLOR_24) !== 0;
    const ditherOn = !trueColor24 && (slot0.psxFlags & PSX_3D_FLAG_BIT.DITHER_ENABLED) !== 0 && vDither;
    const maskCheck =
      (activePipelineFlags & PSX_PIPELINE_FLAG.MASK_CHECK) !== 0 ||
      (slot0.psxFlags & PSX_3D_FLAG_BIT.MASK_CHECK) !== 0 ||
      (flags & PSX_3D_ATTR_BIT.CHECK_MASK) !== 0;
    const forceMask =
      (activePipelineFlags & PSX_PIPELINE_FLAG.FORCE_MASK) !== 0 ||
      (slot0.psxFlags & PSX_3D_FLAG_BIT.FORCE_MASK) !== 0 ||
      (flags & PSX_3D_ATTR_BIT.SET_MASK) !== 0;
    const depthTestOn = (activePipelineFlags & PSX_PIPELINE_FLAG.DEPTH_TEST) !== 0;
    const opaquePassOnly =
      (activePipelineFlags & PSX_PIPELINE_FLAG.OPAQUE_ONLY) !== 0 ||
      (slot0.psxFlags & PSX_3D_FLAG_BIT.OPAQUE_PASS_ONLY) !== 0;
    const semiPassOnly =
      (activePipelineFlags & PSX_PIPELINE_FLAG.SEMI_ONLY) !== 0 ||
      (slot0.psxFlags & PSX_3D_FLAG_BIT.SEMI_PASS_ONLY) !== 0;
    const activeBlend =
      (activePipelineFlags & PSX_PIPELINE_FLAG.BLEND_MODE_MASK) !== 0
        ? (activePipelineFlags & PSX_PIPELINE_FLAG.BLEND_MODE_MASK)
        : slot0.blendMode;

    for (let py = minY; py <= maxY; py++) {
      if (py < 0 || py >= height) continue;
      for (let px = minX; px <= maxX; px++) {
        if (px < 0 || px >= width) continue;
        const cx = px + 0.5;
        const cy = py + 0.5;
        const b0 = ((v1.sx - cx) * (v2.sy - cy) - (v2.sx - cx) * (v1.sy - cy)) * invArea;
        const b1 = ((v2.sx - cx) * (v0.sy - cy) - (v0.sx - cx) * (v2.sy - cy)) * invArea;
        const b2 = 1 - b0 - b1;
        if (b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4) continue;

        const pidx = py * width + px;
        if (maskCheck && maskBuffer[pidx] !== 0) continue;

        const z = b0 * v0.z + b1 * v1.z + b2 * v2.z;
        if (depthTestOn && z > depthBuf[pidx]!) continue;

        // Perspective-correct (PGXP) vs affine (authentic PS1) attribute interpolation
        let w0 = b0;
        let w1 = b1;
        let w2 = b2;
        if (pgxpOn) {
          const p0 = b0 * v0.invW;
          const p1 = b1 * v1.invW;
          const p2 = b2 * v2.invW;
          const invSum = 1.0 / Math.max(1e-7, p0 + p1 + p2);
          w0 = p0 * invSum;
          w1 = p1 * invSum;
          w2 = p2 * invSum;
        }

        const cr = Math.max(0, Math.min(1, w0 * v0.r + w1 * v1.r + w2 * v2.r));
        const cg = Math.max(0, Math.min(1, w0 * v0.g + w1 * v1.g + w2 * v2.g));
        const cb = Math.max(0, Math.min(1, w0 * v0.b + w1 * v1.b + w2 * v2.b));
        const u = w0 * v0.u + w1 * v1.u + w2 * v2.u;
        const v = w0 * v0.v + w1 * v1.v + w2 * v2.v;

        let r = cr;
        let g = cg;
        let b = cb;
        let isStp = true;

        if (texEnabled) {
          const tex = activeTex ? samplePsxCpuTex(activeTex, u, v, slot0.texWindow) : [1, 1, 1, 1];
          if (alphaTestDiscard && tex[3]! < 0.05) continue;
          isStp = tex[3]! >= 0.75;
          if (rawTex) {
            r = tex[0]!;
            g = tex[1]!;
            b = tex[2]!;
          } else {
            r = Math.max(0, Math.min(1, tex[0]! * cr * 2.0));
            g = Math.max(0, Math.min(1, tex[1]! * cg * 2.0));
            b = Math.max(0, Math.min(1, tex[2]! * cb * 2.0));
          }
        }

        if (!trueColor24) {
          if (ditherOn) {
            const dx = Math.floor(px / scale) & 3;
            const dy = Math.floor(py / scale) & 3;
            const ditherOff = PSX_BAYER_4X4_TABLE[(dy << 2) | dx]!;
            const applyDither = (ch: number): number => {
              const c8 = Math.max(0, Math.min(255, Math.floor(ch * 255.0 + 0.5) + ditherOff));
              return Math.floor(c8 / 8.0) / 31.0;
            };
            r = applyDither(r);
            g = applyDither(g);
            b = applyDither(b);
          } else {
            r = Math.floor(Math.max(0, Math.min(1, r)) * 31.0 + 0.5) / 31.0;
            g = Math.floor(Math.max(0, Math.min(1, g)) * 31.0 + 0.5) / 31.0;
            b = Math.floor(Math.max(0, Math.min(1, b)) * 31.0 + 0.5) / 31.0;
          }
        }

        const pixelSemi = vSemi && isStp;
        if (opaquePassOnly && pixelSemi) continue;
        if (semiPassOnly && !pixelSemi) continue;

        if (depthTestOn) {
          depthBuf[pidx] = z;
        }
        if (forceMask) {
          maskBuffer[pidx] = 1;
        }

        const off = pidx * 4;
        const dr = (activeTargetPixels[off] ?? 0) / 255;
        const dg = (activeTargetPixels[off + 1] ?? 0) / 255;
        const db = (activeTargetPixels[off + 2] ?? 0) / 255;
        let outR = r;
        let outG = g;
        let outB = b;

        if (pixelSemi && activeBlend !== PSX_BLEND_MODE.OPAQUE) {
          if (activeBlend === PSX_BLEND_MODE.HALF_ADD) {
            outR = 0.5 * dr + 0.5 * r;
            outG = 0.5 * dg + 0.5 * g;
            outB = 0.5 * db + 0.5 * b;
          } else if (activeBlend === PSX_BLEND_MODE.ADD) {
            outR = dr + r;
            outG = dg + g;
            outB = db + b;
          } else if (activeBlend === PSX_BLEND_MODE.SUBTRACT) {
            outR = dr - r;
            outG = dg - g;
            outB = db - b;
          } else {
            outR = dr + 0.25 * r;
            outG = dg + 0.25 * g;
            outB = db + 0.25 * b;
          }
        }

        activeTargetPixels[off] = Math.round(Math.max(0, Math.min(1, outR)) * 255);
        activeTargetPixels[off + 1] = Math.round(Math.max(0, Math.min(1, outG)) * 255);
        activeTargetPixels[off + 2] = Math.round(Math.max(0, Math.min(1, outB)) * 255);
        activeTargetPixels[off + 3] = 255;
      }
    }
  };

  for (const cmd of iterateGpuCommands(cmdBytes)) {
    commandCount++;
    switch (cmd.opcode) {
      case GpuCommandOpcode.BeginPass: {
        passCount++;
        activeRenderTargetId = cmd.renderTargetId;
        if (cmd.renderTargetId >= 1 && cmd.renderTargetId <= PSX_VIRTUAL_RTT_POOL_SIZE) {
          activeTargetPixels = ensureRttBuffer(cmd.renderTargetId - 1);
        } else {
          activeTargetPixels = primaryPixels;
        }
        if ((cmd.clearFlags & 1) !== 0) {
          const r = cmd.clearRgba & 0xff;
          const g = (cmd.clearRgba >>> 8) & 0xff;
          const b = (cmd.clearRgba >>> 16) & 0xff;
          const a = (cmd.clearRgba >>> 24) & 0xff;
          for (let i = 0; i < activeTargetPixels.length; i += 4) {
            activeTargetPixels[i] = r;
            activeTargetPixels[i + 1] = g;
            activeTargetPixels[i + 2] = b;
            activeTargetPixels[i + 3] = a;
          }
        }
        if ((cmd.clearFlags & 2) !== 0) {
          depthBuf.fill(cmd.clearDepth);
          maskBuffer.fill(0);
        }
        break;
      }
      case GpuCommandOpcode.BindPipeline: {
        activePipelineFlags = cmd.flags;
        slot0.blendMode = cmd.flags & PSX_PIPELINE_FLAG.BLEND_MODE_MASK;
        break;
      }
      case GpuCommandOpcode.SetViewport:
        viewport = {
          x: Math.round(cmd.x * scale),
          y: Math.round(cmd.y * scale),
          width: Math.max(1, Math.round(cmd.width * scale)),
          height: Math.max(1, Math.round(cmd.height * scale)),
        };
        break;
      case GpuCommandOpcode.SetScissor:
        scissor = {
          x: cmd.x * scale,
          y: cmd.y * scale,
          width: cmd.width * scale,
          height: cmd.height * scale,
        };
        break;
      case GpuCommandOpcode.UploadTexture: {
        const existing = texCache.get(cmd.contentHash);
        if (existing) {
          textureCacheHits++;
        } else {
          texturesUploaded++;
          texCache.set(cmd.contentHash, {
            width: Math.max(1, cmd.width),
            height: Math.max(1, cmd.height),
            texFlags: cmd.texFlags,
            rgba: new Uint8Array(cmd.data),
          });
        }
        break;
      }
      case GpuCommandOpcode.BindTexture:
        activeTex = texCache.get(cmd.contentHash) ?? null;
        break;
      case GpuCommandOpcode.SetUniforms:
        if (cmd.slot === 0) {
          slot0 = unpackPsx3dUniformSlot0(cmd.data);
          slot0.internalScale = scale;
        }
        break;
      case GpuCommandOpcode.UploadVertices: {
        vertexStrideFloats = Math.max(12, Math.floor(cmd.strideBytes / 4));
        const aligned = new Uint8Array(cmd.data.byteLength);
        aligned.set(cmd.data);
        verticesF32 = new Float32Array(aligned.buffer, 0, Math.floor(aligned.byteLength / 4));
        break;
      }
      case GpuCommandOpcode.UploadIndices: {
        const aligned = new Uint8Array(cmd.data.byteLength);
        aligned.set(cmd.data);
        if (cmd.indexFormat === GpuIndexFormat.Uint32) {
          indicesU32 = new Uint32Array(aligned.buffer, 0, cmd.indexCount);
          indicesU16 = null;
        } else {
          indicesU16 = new Uint16Array(aligned.buffer, 0, cmd.indexCount);
          indicesU32 = null;
        }
        break;
      }
      case GpuCommandOpcode.DrawArrays: {
        drawCalls++;
        trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
        if (cmd.topology === GpuPrimitiveTopology.TriangleList) {
          for (let i = 0; i + 2 < cmd.vertexCount; i += 3) {
            rasterizeTri(cmd.firstVertex + i, cmd.firstVertex + i + 1, cmd.firstVertex + i + 2);
          }
        } else if (cmd.topology === GpuPrimitiveTopology.TriangleStrip) {
          for (let i = 0; i + 2 < cmd.vertexCount; i++) {
            rasterizeTri(cmd.firstVertex + i, cmd.firstVertex + i + 1, cmd.firstVertex + i + 2);
          }
        }
        break;
      }
      case GpuCommandOpcode.DrawIndexed: {
        drawCalls++;
        trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
        const getIdx = (pos: number): number =>
          (indicesU32 ? (indicesU32[pos] ?? 0) : (indicesU16?.[pos] ?? 0)) + cmd.baseVertex;
        if (cmd.topology === GpuPrimitiveTopology.TriangleList) {
          for (let i = 0; i + 2 < cmd.indexCount; i += 3) {
            rasterizeTri(
              getIdx(cmd.firstIndex + i),
              getIdx(cmd.firstIndex + i + 1),
              getIdx(cmd.firstIndex + i + 2),
            );
          }
        } else if (cmd.topology === GpuPrimitiveTopology.TriangleStrip) {
          for (let i = 0; i + 2 < cmd.indexCount; i++) {
            rasterizeTri(
              getIdx(cmd.firstIndex + i),
              getIdx(cmd.firstIndex + i + 1),
              getIdx(cmd.firstIndex + i + 2),
            );
          }
        }
        break;
      }
      case GpuCommandOpcode.CaptureVirtualRtt: {
        rttCaptures++;
        const rttIdx = resolvePsxRttSlotIndex(cmd.rttId);
        const srcBuf =
          activeRenderTargetId >= 1 && activeRenderTargetId <= PSX_VIRTUAL_RTT_POOL_SIZE
            ? ensureRttBuffer(activeRenderTargetId - 1)
            : primaryPixels;
        const dstBuf = ensureRttBuffer(rttIdx);
        if (dstBuf !== srcBuf) {
          dstBuf.set(srcBuf);
        }
        break;
      }
      case GpuCommandOpcode.BindVirtualRtt: {
        rttBinds++;
        const rttIdx = resolvePsxRttSlotIndex(cmd.rttId);
        const captured = rttPool[rttIdx];
        if (captured) {
          activeTex = { width, height, texFlags: 0, rgba: captured };
        }
        break;
      }
      default:
        break;
    }
  }

  return {
    width,
    height,
    displayWidth: disp.width,
    displayHeight: disp.height,
    internalScale: scale,
    pixels: primaryPixels,
    maskBuffer,
    rttPool,
    slot0,
    viewport,
    scissor,
    metrics: {
      backend: "webgpu",
      internalScale: scale,
      targetWidth: width,
      targetHeight: height,
      commandCount,
      passCount,
      drawCalls,
      trianglesSubmitted,
      texturesUploaded,
      textureCacheHits,
      textureCacheSize: texCache.size,
      rttCaptures,
      rttBinds,
      gpuMs: performance.now() - t0,
    },
  };
}

export interface N64RdpUniformSlot0Data {
  primColor: [number, number, number, number];
  envColor: [number, number, number, number];
  fogColor: [number, number, number, number];
  blendColor: [number, number, number, number];
  combineRegs: [number, number, number, number]; // [combine_hi, combine_lo, other_hi, other_lo]
  viFlags: [number, number, number, number]; // [fb_w, fb_h, tex_flags, vi_ctrl]
}

export interface N64Rdp1Header {
  readonly magic: number;
  readonly cmdCount: number;
  readonly fbWidth: number;
  readonly fbHeight: number;
  readonly fbOrigin: number;
  readonly fbFormatSize: number; // ((format & 7) << 2) | (size & 3)
  readonly zbOrigin: number;
  readonly flags: number; // bits 0..3 = scale (1..4), bit 4 = tmem_dirty, bit 5 = zbuf_enable
}

export interface N64Rdp1Command64 {
  readonly hi: number;
  readonly lo: number;
}

export interface N64Rdp1Payload {
  readonly header: N64Rdp1Header;
  readonly commands: readonly N64Rdp1Command64[];
}

export function packN64ViCtrl(opts: {
  aaDivot?: boolean;
  gamma?: boolean;
  widescreen16x9?: boolean;
  internalScale?: 1 | 2 | 3 | 4;
}): number {
  let ctrl = 0;
  if (opts.aaDivot) ctrl |= N64_VI_CTRL_FLAG.AA_DIVOT;
  if (opts.gamma) ctrl |= N64_VI_CTRL_FLAG.GAMMA;
  if (opts.widescreen16x9) ctrl |= N64_VI_CTRL_FLAG.WIDESCREEN_16_9;
  const scale = Math.max(1, Math.min(4, (opts.internalScale ?? 1) | 0));
  ctrl |= (scale & 0x0f) << N64_VI_CTRL_FLAG.INTERNAL_SCALE_SHIFT;
  return ctrl >>> 0;
}

export function createDefaultN64RdpSlot0(
  internalScale: 1 | 2 | 3 | 4 = 1,
  fbWidth = N64_RDP_BASE_WIDTH,
  fbHeight = N64_RDP_BASE_HEIGHT,
): N64RdpUniformSlot0Data {
  const w = Math.max(N64_RDP_MIN_WIDTH, Math.min(N64_RDP_MAX_WIDTH, fbWidth | 0));
  const h = Math.max(N64_RDP_MIN_HEIGHT, Math.min(N64_RDP_MAX_HEIGHT, fbHeight | 0));
  return {
    primColor: [1, 1, 1, 1],
    envColor: [1, 1, 1, 1],
    fogColor: [0, 0, 0, 1],
    blendColor: [0, 0, 0, 0],
    // Standard 1-cycle / 2-cycle SHADE combiner: (0 - 0) * 0 + SHADE (a=15, b=15, c=31, d=4 in both cycles)
    combineRegs: [0x00ffffff, 0xfffe793c, 0x00000000, 0x00000000],
    viFlags: [
      w,
      h,
      0,
      packN64ViCtrl({ aaDivot: true, gamma: true, widescreen16x9: false, internalScale }),
    ],
  };
}

export function packN64RdpUniformSlot0(
  slot0: N64RdpUniformSlot0Data,
  out = new Uint8Array(N64_RDP_UNIFORM_SLOT0_BYTES),
): Uint8Array {
  const view = new DataView(out.buffer, out.byteOffset, N64_RDP_UNIFORM_SLOT0_BYTES);
  const writeVec4 = (offset: number, v: readonly [number, number, number, number]): void => {
    view.setFloat32(offset, v[0], true);
    view.setFloat32(offset + 4, v[1], true);
    view.setFloat32(offset + 8, v[2], true);
    view.setFloat32(offset + 12, v[3], true);
  };
  writeVec4(0, slot0.primColor);
  writeVec4(16, slot0.envColor);
  writeVec4(32, slot0.fogColor);
  writeVec4(48, slot0.blendColor);
  view.setUint32(64, slot0.combineRegs[0] >>> 0, true);
  view.setUint32(68, slot0.combineRegs[1] >>> 0, true);
  view.setUint32(72, slot0.combineRegs[2] >>> 0, true);
  view.setUint32(76, slot0.combineRegs[3] >>> 0, true);
  writeVec4(80, slot0.viFlags);
  return out;
}

export function unpackN64RdpUniformSlot0(bytes: Uint8Array): N64RdpUniformSlot0Data {
  if (bytes.byteLength < N64_RDP_UNIFORM_SLOT0_BYTES) {
    return createDefaultN64RdpSlot0(1);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, N64_RDP_UNIFORM_SLOT0_BYTES);
  const readVec4 = (offset: number): [number, number, number, number] => [
    view.getFloat32(offset, true),
    view.getFloat32(offset + 4, true),
    view.getFloat32(offset + 8, true),
    view.getFloat32(offset + 12, true),
  ];
  return {
    primColor: readVec4(0),
    envColor: readVec4(16),
    fogColor: readVec4(32),
    blendColor: readVec4(48),
    combineRegs: [
      view.getUint32(64, true),
      view.getUint32(68, true),
      view.getUint32(72, true),
      view.getUint32(76, true),
    ],
    viFlags: readVec4(80),
  };
}

export function isValidN64Rdp1Payload(bytes: Uint8Array): boolean {
  if (bytes.byteLength < N64_RDP1_HEADER_BYTES) return false;
  const view = new DataView(bytes.buffer, bytes.byteOffset, N64_RDP1_HEADER_BYTES);
  if (view.getUint32(0, true) !== N64_RDP1_MAGIC) return false;
  const cmdCount = view.getUint32(4, true);
  return bytes.byteLength >= N64_RDP1_HEADER_BYTES + cmdCount * 8;
}

export function packN64Rdp1Payload(
  header: Omit<N64Rdp1Header, "magic" | "cmdCount">,
  commands: readonly N64Rdp1Command64[],
): Uint8Array {
  const out = new Uint8Array(N64_RDP1_HEADER_BYTES + commands.length * 8);
  const view = new DataView(out.buffer);
  view.setUint32(0, N64_RDP1_MAGIC, true);
  view.setUint32(4, commands.length >>> 0, true);
  view.setUint32(8, Math.max(1, header.fbWidth | 0) >>> 0, true);
  view.setUint32(12, Math.max(1, header.fbHeight | 0) >>> 0, true);
  view.setUint32(16, header.fbOrigin >>> 0, true);
  view.setUint32(20, header.fbFormatSize >>> 0, true);
  view.setUint32(24, header.zbOrigin >>> 0, true);
  view.setUint32(28, header.flags >>> 0, true);
  for (let i = 0; i < commands.length; i++) {
    const off = N64_RDP1_HEADER_BYTES + i * 8;
    view.setUint32(off, commands[i]!.hi >>> 0, true);
    view.setUint32(off + 4, commands[i]!.lo >>> 0, true);
  }
  return out;
}

export function unpackN64Rdp1Payload(bytes: Uint8Array): N64Rdp1Payload | null {
  if (!isValidN64Rdp1Payload(bytes)) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const cmdCount = view.getUint32(4, true);
  const header: N64Rdp1Header = {
    magic: view.getUint32(0, true),
    cmdCount,
    fbWidth: Math.max(1, view.getUint32(8, true)),
    fbHeight: Math.max(1, view.getUint32(12, true)),
    fbOrigin: view.getUint32(16, true),
    fbFormatSize: view.getUint32(20, true),
    zbOrigin: view.getUint32(24, true),
    flags: view.getUint32(28, true),
  };
  const commands: N64Rdp1Command64[] = [];
  for (let i = 0; i < cmdCount; i++) {
    const off = N64_RDP1_HEADER_BYTES + i * 8;
    commands.push({
      hi: view.getUint32(off, true),
      lo: view.getUint32(off + 4, true),
    });
  }
  return { header, commands };
}

/** Maps N64 Virtual RDRAM RTT `render_target_id` (`1..=8`) cleanly into 0-based pool index (`0..=7`). */
export function resolveN64RttSlotIndex(rttId: number): number {
  if (rttId >= 1 && rttId <= N64_VIRTUAL_RTT_POOL_SIZE) {
    return rttId - 1;
  }
  return Math.max(0, rttId % N64_VIRTUAL_RTT_POOL_SIZE);
}

/**
 * Probes a `WGP1` `SHADER_N64_RDP` stream for its active 1x VI/framebuffer dimensions
 * (checking Slot 4 `"RDP1"` header and Slot 0 `vi_flags[0..1]`), defaulting cleanly to `320×240`.
 */
export function detectN64DisplayDimensions(
  bytes: Uint8Array,
): { readonly width: number; readonly height: number } {
  for (const cmd of iterateGpuCommands(bytes)) {
    if (cmd.opcode === GpuCommandOpcode.SetUniforms) {
      if (cmd.slot === N64_RDP_LLE_SLOT && isValidN64Rdp1Payload(cmd.data)) {
        const view = new DataView(cmd.data.buffer, cmd.data.byteOffset, N64_RDP1_HEADER_BYTES);
        const w = view.getUint32(8, true);
        const h = view.getUint32(12, true);
        if (w >= N64_RDP_MIN_WIDTH && w <= N64_RDP_MAX_WIDTH && h >= N64_RDP_MIN_HEIGHT && h <= N64_RDP_MAX_HEIGHT) {
          return { width: w, height: h };
        }
      }
      if (cmd.slot === 0 && cmd.data.byteLength >= N64_RDP_UNIFORM_SLOT0_BYTES) {
        const s0 = unpackN64RdpUniformSlot0(cmd.data);
        const w = Math.round(s0.viFlags[0]);
        const h = Math.round(s0.viFlags[1]);
        if (w >= N64_RDP_MIN_WIDTH && w <= N64_RDP_MAX_WIDTH && h >= N64_RDP_MIN_HEIGHT && h <= N64_RDP_MAX_HEIGHT) {
          return { width: w, height: h };
        }
      }
    }
  }
  return { width: N64_RDP_BASE_WIDTH, height: N64_RDP_BASE_HEIGHT };
}

/**
 * Clean-room N64 TMEM texel decoder supporting RGBA16, RGBA32, CI4/CI8 (+ upper-TMEM TLUT),
 * IA4/IA8/IA16, and I4/I8, matching `n64_rdp_lle.compute.wgsl` identically.
 */
export function decodeN64TmemTexel(
  tmem: Uint8Array,
  format: number,
  size: number,
  tmemWordAddr: number,
  lineWords: number,
  palette: number,
  s: number,
  t: number,
  tlutIa = false,
): [number, number, number, number] {
  const readU8 = (addr: number): number => tmem[addr & 4095] ?? 0;
  const readU16Be = (addr: number): number => (readU8(addr) << 8) | readU8(addr + 1);
  const decodeRgba16 = (px: number): [number, number, number, number] => [
    ((px >>> 11) & 31) / 31,
    ((px >>> 6) & 31) / 31,
    ((px >>> 1) & 31) / 31,
    (px & 1) !== 0 ? 1 : 0,
  ];
  const rowBytes = Math.max(8, (lineWords | 0) * 8);
  const ti = Math.max(0, t | 0);
  const base = ((tmemWordAddr | 0) * 8 + ti * rowBytes) & 4095;
  const si = Math.max(0, s | 0);
  // N64 TMEM hardware swaps 32-bit word pairs (^ 4) on odd scanlines (non-TLUT reads).
  const oddXor = (ti & 1) !== 0 ? 4 : 0;

  if (format === 0) {
    if (size === 2) return decodeRgba16(readU16Be((base + si * 2) ^ oddXor));
    if (size === 3) {
      const addrLo = ((base + si * 2) ^ oddXor) & 2047;
      const rg = readU16Be(addrLo);
      const ba = readU16Be(addrLo + 2048);
      return [((rg >>> 8) & 255) / 255, (rg & 255) / 255, ((ba >>> 8) & 255) / 255, (ba & 255) / 255];
    }
  } else if (format === 2) {
    let ciIdx: number;
    if (size === 0) {
      const b = readU8((base + (si >>> 1)) ^ oddXor);
      const nib = (si & 1) !== 0 ? b & 15 : (b >>> 4) & 15;
      ciIdx = ((palette & 15) << 4) | nib;
    } else {
      ciIdx = readU8((base + si) ^ oddXor);
    }
    const tlutVal = readU16Be(2048 + (ciIdx & 255) * 8);
    if (tlutIa) {
      const iF = ((tlutVal >>> 8) & 255) / 255;
      return [iF, iF, iF, (tlutVal & 255) / 255];
    }
    return decodeRgba16(tlutVal);
  } else if (format === 3) {
    if (size === 0) {
      const b = readU8((base + (si >>> 1)) ^ oddXor);
      const nib = (si & 1) !== 0 ? b & 15 : (b >>> 4) & 15;
      const iF = ((nib >>> 1) & 7) / 7;
      return [iF, iF, iF, (nib & 1) !== 0 ? 1 : 0];
    }
    if (size === 1) {
      const b = readU8((base + si) ^ oddXor);
      const iF = ((b >>> 4) & 15) / 15;
      return [iF, iF, iF, (b & 15) / 15];
    }
    const w = readU16Be((base + si * 2) ^ oddXor);
    const iF = ((w >>> 8) & 255) / 255;
    return [iF, iF, iF, (w & 255) / 255];
  } else if (format === 4) {
    if (size === 0) {
      const b = readU8((base + (si >>> 1)) ^ oddXor);
      const nib = (si & 1) !== 0 ? b & 15 : (b >>> 4) & 15;
      const iF = nib / 15;
      return [iF, iF, iF, iF];
    }
    const iF = readU8((base + si) ^ oddXor) / 255;
    return [iF, iF, iF, iF];
  }
  return [1, 1, 1, 1];
}

export interface CpuReferenceN64RdpResult {
  readonly width: number;
  readonly height: number;
  readonly displayWidth: number;
  readonly displayHeight: number;
  readonly internalScale: 1 | 2 | 3 | 4;
  readonly computeLleExecuted: boolean;
  readonly bindPipelineFlags: number;
  readonly pixels: Uint8Array;
  readonly rttPool: ReadonlyArray<Uint8Array | null>;
  readonly slot0: N64RdpUniformSlot0Data;
  readonly rdp1Payload: N64Rdp1Payload | null;
  readonly tmemLoaded: boolean;
  readonly metrics: Gpu3dExecutionMetrics;
}

function evalN64CcRgb(
  selA: number,
  selB: number,
  selC: number,
  selD: number,
  comb: readonly [number, number, number, number],
  tex0: readonly [number, number, number, number],
  tex1: readonly [number, number, number, number],
  prim: readonly [number, number, number, number],
  shade: readonly [number, number, number, number],
  env: readonly [number, number, number, number],
  lodFrac: number,
  primLod: number,
  noise = 0.5,
): [number, number, number] {
  const pickA = (s: number): readonly [number, number, number] => {
    switch (s) {
      case 0: return [comb[0], comb[1], comb[2]];
      case 1: return [tex0[0], tex0[1], tex0[2]];
      case 2: return [tex1[0], tex1[1], tex1[2]];
      case 3: return [prim[0], prim[1], prim[2]];
      case 4: return [shade[0], shade[1], shade[2]];
      case 5: return [env[0], env[1], env[2]];
      case 6: return [1, 1, 1];
      case 7: return [noise, noise, noise];
      default: return [0, 0, 0];
    }
  };
  const pickB = (s: number): readonly [number, number, number] => {
    if (s === 6 || s === 7) return [1, 1, 1];
    return pickA(s);
  };
  const pickC = (s: number): readonly [number, number, number] => {
    if (s <= 6) return pickA(s);
    switch (s) {
      case 7: return [comb[3], comb[3], comb[3]];
      case 8: return [tex0[3], tex0[3], tex0[3]];
      case 9: return [tex1[3], tex1[3], tex1[3]];
      case 10: return [prim[3], prim[3], prim[3]];
      case 11: return [shade[3], shade[3], shade[3]];
      case 12: return [env[3], env[3], env[3]];
      case 13: return [lodFrac, lodFrac, lodFrac];
      case 14: return [primLod, primLod, primLod];
      case 15: return [1, 1, 1];
      default: return [0, 0, 0];
    }
  };
  const pickD = (s: number): readonly [number, number, number] => (s <= 6 ? pickA(s) : [0, 0, 0]);
  const a = pickA(selA);
  const b = pickB(selB);
  const c = pickC(selC);
  const d = pickD(selD);
  return [
    Math.max(0, Math.min(1, (a[0] - b[0]) * c[0] + d[0])),
    Math.max(0, Math.min(1, (a[1] - b[1]) * c[1] + d[1])),
    Math.max(0, Math.min(1, (a[2] - b[2]) * c[2] + d[2])),
  ];
}

function evalN64CcAlpha(
  selA: number,
  selB: number,
  selC: number,
  selD: number,
  comb: readonly [number, number, number, number],
  tex0: readonly [number, number, number, number],
  tex1: readonly [number, number, number, number],
  prim: readonly [number, number, number, number],
  shade: readonly [number, number, number, number],
  env: readonly [number, number, number, number],
  lodFrac: number,
  primLod: number,
): number {
  const pickAbd = (s: number): number => {
    switch (s) {
      case 0: return comb[3];
      case 1: return tex0[3];
      case 2: return tex1[3];
      case 3: return prim[3];
      case 4: return shade[3];
      case 5: return env[3];
      case 6: return 1;
      default: return 0;
    }
  };
  const pickC = (s: number): number => {
    if (s === 0) return lodFrac;
    if (s === 6) return primLod;
    return pickAbd(s);
  };
  return Math.max(0, Math.min(1, (pickAbd(selA) - pickAbd(selB)) * pickC(selC) + pickAbd(selD)));
}

function evalN64Combiner2Cycle(
  combineHi: number,
  combineLo: number,
  cycleType: number,
  tex0: readonly [number, number, number, number],
  tex1: readonly [number, number, number, number],
  prim: readonly [number, number, number, number],
  shade: readonly [number, number, number, number],
  env: readonly [number, number, number, number],
  lodFrac: number,
  primLod: number,
  noise: number,
): [number, number, number, number] {
  const aRgb0 = (combineHi >>> 20) & 15;
  const cRgb0 = (combineHi >>> 15) & 31;
  const aA0 = (combineHi >>> 12) & 7;
  const cA0 = (combineHi >>> 9) & 7;
  const aRgb1 = (combineHi >>> 5) & 15;
  const cRgb1 = combineHi & 31;

  const bRgb0 = (combineLo >>> 28) & 15;
  const bRgb1 = (combineLo >>> 24) & 15;
  const aA1 = (combineLo >>> 21) & 7;
  const cA1 = (combineLo >>> 18) & 7;
  const dRgb0 = (combineLo >>> 15) & 7;
  const bA0 = (combineLo >>> 12) & 7;
  const dA0 = (combineLo >>> 9) & 7;
  const dRgb1 = (combineLo >>> 6) & 7;
  const bA1 = (combineLo >>> 3) & 7;
  const dA1 = combineLo & 7;

  const z4: [number, number, number, number] = [0, 0, 0, 0];
  if (cycleType !== 1) {
    // Hardware 1-Cycle mode evaluates Cycle 1 (sub_a_rgb1..add_a1), NOT Cycle 0
    const rgb1 = evalN64CcRgb(aRgb1, bRgb1, cRgb1, dRgb1, z4, tex0, tex1, prim, shade, env, lodFrac, primLod, noise);
    const a1 = evalN64CcAlpha(aA1, bA1, cA1, dA1, z4, tex0, tex1, prim, shade, env, lodFrac, primLod);
    return [rgb1[0], rgb1[1], rgb1[2], a1];
  }

  const rgb0 = evalN64CcRgb(aRgb0, bRgb0, cRgb0, dRgb0, z4, tex0, tex1, prim, shade, env, lodFrac, primLod, noise);
  const a0 = evalN64CcAlpha(aA0, bA0, cA0, dA0, z4, tex0, tex1, prim, shade, env, lodFrac, primLod);
  const c0: [number, number, number, number] = [rgb0[0], rgb0[1], rgb0[2], a0];

  const rgb1 = evalN64CcRgb(aRgb1, bRgb1, cRgb1, dRgb1, c0, tex1, tex0, prim, shade, env, lodFrac, primLod, noise);
  const a1 = evalN64CcAlpha(aA1, bA1, cA1, dA1, c0, tex1, tex0, prim, shade, env, lodFrac, primLod);
  return [rgb1[0], rgb1[1], rgb1[2], a1];
}

function selectN64BlendP(
  pSel: number,
  inRgb: readonly [number, number, number],
  memRgb: readonly [number, number, number],
  blendCol: readonly [number, number, number, number],
  fogCol: readonly [number, number, number, number],
): [number, number, number] {
  if (pSel === 1) return [memRgb[0], memRgb[1], memRgb[2]];
  if (pSel === 2) return [blendCol[0], blendCol[1], blendCol[2]];
  if (pSel === 3) return [fogCol[0], fogCol[1], fogCol[2]];
  return [inRgb[0], inRgb[1], inRgb[2]];
}

function evalN64BlenderCycle(
  pSel: number,
  aSel: number,
  mSel: number,
  bSel: number,
  inRgb: readonly [number, number, number],
  inA: number,
  memRgb: readonly [number, number, number],
  memA: number,
  blendCol: readonly [number, number, number, number],
  fogCol: readonly [number, number, number, number],
  shadeA: number,
): [number, number, number] {
  const p = selectN64BlendP(pSel, inRgb, memRgb, blendCol, fogCol);
  const m = selectN64BlendP(mSel, inRgb, memRgb, blendCol, fogCol);
  let a = inA;
  if (aSel === 1) a = fogCol[3];
  else if (aSel === 2) a = shadeA;
  else if (aSel === 3) a = 0;

  let b = 1 - a;
  if (bSel === 1) b = memA;
  else if (bSel === 2) b = 1;
  else if (bSel === 3) b = 0;

  const denom = a + b;
  if (denom <= 0.0001) {
    return [
      Math.max(0, Math.min(1, p[0])),
      Math.max(0, Math.min(1, p[1])),
      Math.max(0, Math.min(1, p[2])),
    ];
  }
  return [
    Math.max(0, Math.min(1, (p[0] * a + m[0] * b) / denom)),
    Math.max(0, Math.min(1, (p[1] * a + m[1] * b) / denom)),
    Math.max(0, Math.min(1, (p[2] * a + m[2] * b) / denom)),
  ];
}

function applyN64RdpBlender(
  cycleType: number,
  otherLo: number,
  cc: readonly [number, number, number, number],
  memRgb: readonly [number, number, number],
  memA: number,
  blendCol: readonly [number, number, number, number],
  fogCol: readonly [number, number, number, number],
  shadeA: number,
): [number, number, number] {
  const forceBlend = (otherLo & 0x4000) !== 0;
  const p0 = (otherLo >>> 30) & 3;
  const a0 = (otherLo >>> 26) & 3;
  const m0 = (otherLo >>> 22) & 3;
  const b0 = (otherLo >>> 18) & 3;
  const inRgb: [number, number, number] = [cc[0], cc[1], cc[2]];
  if (cycleType === 1) {
    const c0 = evalN64BlenderCycle(p0, a0, m0, b0, inRgb, cc[3], memRgb, memA, blendCol, fogCol, shadeA);
    const p1 = (otherLo >>> 28) & 3;
    if (forceBlend) {
      const a1 = (otherLo >>> 24) & 3;
      const m1 = (otherLo >>> 20) & 3;
      const b1 = (otherLo >>> 16) & 3;
      return evalN64BlenderCycle(p1, a1, m1, b1, c0, cc[3], memRgb, memA, blendCol, fogCol, shadeA);
    }
    return selectN64BlendP(p1, c0, memRgb, blendCol, fogCol);
  }
  if (forceBlend) {
    return evalN64BlenderCycle(p0, a0, m0, b0, inRgb, cc[3], memRgb, memA, blendCol, fogCol, shadeA);
  }
  return selectN64BlendP(p0, inRgb, memRgb, blendCol, fogCol);
}

function decodeN64ZWord(raw16: number): number {
  const z14 = (raw16 >>> 2) & 0x3fff;
  const exp = (z14 >>> 11) & 7;
  const mant = z14 & 0x7ff;
  switch (exp) {
    case 0: return mant << 6;
    case 1: return 0x20000 + (mant << 5);
    case 2: return 0x30000 + (mant << 4);
    case 3: return 0x38000 + (mant << 3);
    case 4: return 0x3c000 + (mant << 2);
    case 5: return 0x3e000 + (mant << 1);
    case 6: return 0x3f000 + mant;
    default: return 0x3f800 + mant;
  }
}

function packN64Rgba16(rgb: readonly [number, number, number]): number {
  const r5 = Math.floor(Math.max(0, Math.min(1, rgb[0])) * 31 + 0.5) & 31;
  const g5 = Math.floor(Math.max(0, Math.min(1, rgb[1])) * 31 + 0.5) & 31;
  const b5 = Math.floor(Math.max(0, Math.min(1, rgb[2])) * 31 + 0.5) & 31;
  return (r5 << 11) | (g5 << 6) | (b5 << 1) | 1;
}

function decodeN64Rgba16(px: number): [number, number, number, number] {
  return [
    ((px >>> 11) & 31) / 31,
    ((px >>> 6) & 31) / 31,
    ((px >>> 1) & 31) / 31,
    (px & 1) !== 0 ? 1 : 0,
  ];
}

function unpackN64RdpColorBe(word: number): [number, number, number, number] {
  return [
    ((word >>> 24) & 255) / 255,
    ((word >>> 16) & 255) / 255,
    ((word >>> 8) & 255) / 255,
    (word & 255) / 255,
  ];
}

interface CpuRefRdpTile {
  fmt: number;
  size: number;
  line: number;
  tmemAddr: number;
  palette: number;
  clampT: number;
  mirrorT: number;
  maskT: number;
  shiftT: number;
  clampS: number;
  mirrorS: number;
  maskS: number;
  shiftS: number;
  sl: number;
  tl: number;
  sh: number;
  th: number;
}

function applyN64TileShift(coord: number, shift: number): number {
  if (shift === 0) return coord;
  if (shift <= 10) return coord / (1 << shift);
  return coord * (1 << (16 - shift));
}

function wrapN64TileCoord(
  rawIn: number,
  lo: number,
  hi: number,
  clampEn: number,
  mirrorEn: number,
  mask: number,
): number {
  let c = rawIn;
  if (clampEn !== 0 || mask === 0) {
    c = Math.max(lo, Math.min(hi, c));
  }
  let ti = Math.floor(c - lo);
  if (mask !== 0) {
    const mBits = Math.min(mask, 10);
    const wrapMask = (1 << mBits) - 1;
    const mirrorBit = 1 << mBits;
    if (mirrorEn !== 0 && (ti & mirrorBit) !== 0) {
      ti = (~ti) & wrapMask;
    } else {
      ti = ti & wrapMask;
    }
  } else {
    ti = Math.max(0, ti);
  }
  return ti;
}

function sampleN64TileFromTmem(
  tile: CpuRefRdpTile,
  activeTmem: Uint8Array,
  sIn: number,
  tIn: number,
  tlutIa: boolean,
): [number, number, number, number] {
  const sShifted = applyN64TileShift(sIn, tile.shiftS);
  const tShifted = applyN64TileShift(tIn, tile.shiftT);
  const si = Math.max(0, wrapN64TileCoord(sShifted, tile.sl, tile.sh, tile.clampS, tile.mirrorS, tile.maskS));
  const ti = Math.max(0, wrapN64TileCoord(tShifted, tile.tl, tile.th, tile.clampT, tile.mirrorT, tile.maskT));
  return decodeN64TmemTexel(
    activeTmem,
    tile.fmt,
    tile.size,
    tile.tmemAddr,
    tile.line,
    tile.palette,
    si,
    ti,
    tlutIa,
  );
}

function signExtend14(v: number): number {
  const m = v & 0x3fff;
  return (m & 0x2000) !== 0 ? m - 16384 : m;
}

function signExtend16(v: number): number {
  const m = v & 0xffff;
  return (m & 0x8000) !== 0 ? m - 65536 : m;
}

function combineS16U16Fixed(intPart: number, fracPart: number): number {
  return ((((intPart & 0xffff) << 16) | (fracPart & 0xffff)) | 0) / 65536;
}

/**
 * Deterministic CPU reference implementation of the locked `WGP1` `SHADER_N64_RDP` pipeline
 * (`ShaderPipelineId.N64Rdp = 4`), covering both WebGPU Compute Parallel LLE (`"RDP1"` Slot 4 +
 * 4096 B TMEM Slot 5 when `BindPipeline` bit 0 is set) and HLE / WebGL2 fallback (`48` B vertices,
 * `96` B Slot 0, 2-cycle combiner, fog, alpha compare/coverage, 1x-4x scaling, 8 Virtual RTTs).
 */
export function executeN64RdpCpuReference(
  cmdBytes: Uint8Array,
  internalScale: 1 | 2 | 3 | 4 = 1,
  allowComputeLle = true,
): CpuReferenceN64RdpResult {
  const t0 = performance.now();
  const scale = (Math.max(1, Math.min(4, internalScale | 0)) as 1 | 2 | 3 | 4);
  const disp = detectN64DisplayDimensions(cmdBytes);
  const width = disp.width * scale;
  const height = disp.height * scale;
  const pixels = new Uint8Array(width * height * 4);
  const depthBuf = new Float32Array(width * height).fill(1.0);
  const rttPool: Array<Uint8Array | null> = Array.from({ length: N64_VIRTUAL_RTT_POOL_SIZE }, () => null);
  const texCache = new TextureHashCache<CpuRefTexture>(256);
  let tmem = new Uint8Array(N64_RDP_TMEM_BYTES);

  let slot0 = createDefaultN64RdpSlot0(scale, disp.width, disp.height);
  let rdp1Payload: N64Rdp1Payload | null = null;
  let tmemLoaded = false;
  let bindPipelineFlags = 0;
  let viewport = { x: 0, y: 0, width, height };
  let scissor = { x: 0, y: 0, width, height };
  let activeTex: CpuRefTexture | null = null;
  let activeTargetPixels: Uint8Array = pixels;
  let activeRenderTargetId = 0;
  let verticesF32 = new Float32Array(0);
  let vertexStrideFloats = 12;
  let indicesU16: Uint16Array | null = null;
  let indicesU32: Uint32Array | null = null;

  let commandCount = 0;
  let passCount = 0;
  let drawCalls = 0;
  let trianglesSubmitted = 0;
  let texturesUploaded = 0;
  let textureCacheHits = 0;
  let rttCaptures = 0;
  let rttBinds = 0;

  // Probe whether Compute LLE path is requested & valid
  let probedBindFlags = 0;
  let probedRdp1: N64Rdp1Payload | null = null;
  for (const cmd of iterateGpuCommands(cmdBytes)) {
    if (cmd.opcode === GpuCommandOpcode.BindPipeline && cmd.pipelineId === ShaderPipelineId.N64Rdp) {
      probedBindFlags = cmd.flags;
    } else if (cmd.opcode === GpuCommandOpcode.SetUniforms) {
      if (cmd.slot === N64_RDP_LLE_SLOT) {
        probedRdp1 = unpackN64Rdp1Payload(cmd.data);
      } else if (cmd.slot === N64_RDP_TMEM_SLOT && cmd.data.byteLength >= N64_RDP_TMEM_BYTES) {
        const snapBytes =
          Math.floor(cmd.data.byteLength / N64_RDP_TMEM_BYTES) * N64_RDP_TMEM_BYTES;
        tmem = new Uint8Array(snapBytes);
        tmem.set(cmd.data.subarray(0, snapBytes));
        tmemLoaded = true;
      }
    }
  }

  const computeLleExecuted =
    allowComputeLle &&
    (probedBindFlags & N64_PIPELINE_FLAG.COMPUTE_LLE) !== 0 &&
    probedRdp1 !== null;

  if (computeLleExecuted && probedRdp1) {
    bindPipelineFlags = probedBindFlags;
    rdp1Payload = probedRdp1;
    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      if (cmd.opcode === GpuCommandOpcode.BeginPass) passCount++;
      if (cmd.opcode === GpuCommandOpcode.SetUniforms && cmd.slot === 0) {
        slot0 = unpackN64RdpUniformSlot0(cmd.data);
      }
    }
    const zBuf = new Uint32Array(width * height).fill(0x3ffff);
    const cvgBuf = new Uint8Array(width * height);
    const fbOrigin = probedRdp1.header.fbOrigin & 0x00ffffff;
    let zbOrigin = probedRdp1.header.zbOrigin & 0x00ffffff;
    let colorDramAddr = fbOrigin;
    let colorIsZbuf = false;
    let colorImgSize = probedRdp1.header.fbFormatSize & 3;
    const maxTmemByteOffset = Math.max(0, tmem.byteLength - N64_RDP_TMEM_BYTES);
    let activeTmemByteOffset = 0;
    let activeTmem = tmem.subarray(0, N64_RDP_TMEM_BYTES);

    let fillColorRaw = 0;
    let combineHi = 0;
    let combineLo = 0;
    let otherHi = 0;
    let otherLo = 0;
    let primColor: [number, number, number, number] = [1, 1, 1, 1];
    let primLodFrac = 0;
    let envColor: [number, number, number, number] = [1, 1, 1, 1];
    let fogColor: [number, number, number, number] = [0, 0, 0, 0];
    let blendColor: [number, number, number, number] = [0, 0, 0, 1];
    let primZ = 0x3ffff;
    let scXl = 0;
    let scYl = 0;
    let scXh = Math.max(1, probedRdp1.header.fbWidth);
    let scYh = Math.max(1, probedRdp1.header.fbHeight);
    const tiles: CpuRefRdpTile[] = Array.from({ length: 8 }, () => ({
      fmt: 0,
      size: 2,
      line: 1,
      tmemAddr: 0,
      palette: 0,
      clampT: 0,
      mirrorT: 0,
      maskT: 0,
      shiftT: 0,
      clampS: 0,
      mirrorS: 0,
      maskS: 0,
      shiftS: 0,
      sl: 0,
      tl: 0,
      sh: 0,
      th: 0,
    }));

    const cmds = probedRdp1.commands;
    const cmdCount = cmds.length;
    const pixelNoise = (px: number, py: number): number => {
      const h =
        (Math.imul(px, 374761393) + Math.imul(py, 668265263)) ^ Math.imul(cmdCount, 1274126177);
      return (h & 255) / 255;
    };
    const writePixelRgb = (pidx: number, rgb: readonly [number, number, number]): void => {
      const off = pidx * 4;
      pixels[off] = Math.floor(Math.max(0, Math.min(1, rgb[0])) * 255 + 0.5);
      pixels[off + 1] = Math.floor(Math.max(0, Math.min(1, rgb[1])) * 255 + 0.5);
      pixels[off + 2] = Math.floor(Math.max(0, Math.min(1, rgb[2])) * 255 + 0.5);
      pixels[off + 3] = 255;
    };
    const readPixelRgb = (pidx: number): [number, number, number] => {
      const off = pidx * 4;
      return [
        (pixels[off] ?? 0) / 255,
        (pixels[off + 1] ?? 0) / 255,
        (pixels[off + 2] ?? 0) / 255,
      ];
    };
    const writeFillModePixel = (pidx: number, fx: number): void => {
      const natX = Math.max(0, Math.floor(fx));
      const px16 = (natX & 1) === 0 ? (fillColorRaw >>> 16) & 0xffff : fillColorRaw & 0xffff;
      if (colorIsZbuf) {
        zBuf[pidx] = decodeN64ZWord(px16);
      } else {
        const c = colorImgSize === 3 ? unpackN64RdpColorBe(fillColorRaw) : decodeN64Rgba16(px16);
        writePixelRgb(pidx, [c[0], c[1], c[2]]);
        cvgBuf[pidx] = 7;
      }
    };

    for (let i = 0; i < cmds.length; i++) {
      const { hi, lo } = cmds[i]!;
      const op = (hi >>> 24) & 0x3f;
      if (op === N64_RDP_CMD.NOP) {
        if (
          ((hi >>> 16) & 0xffff) === N64_RDP_TMEM_MARKER_HI_PREFIX &&
          (lo >>> 0) === N64_RDP_TMEM_MARKER_LO
        ) {
          const snapIdx = hi & 0xffff;
          activeTmemByteOffset = Math.min(snapIdx * N64_RDP_TMEM_BYTES, maxTmemByteOffset);
          activeTmem = tmem.subarray(activeTmemByteOffset, activeTmemByteOffset + N64_RDP_TMEM_BYTES);
        }
      } else if (op === N64_RDP_CMD.SET_Z_IMAGE) {
        zbOrigin = lo & 0x00ffffff;
        colorIsZbuf = zbOrigin !== 0 && colorDramAddr === zbOrigin && zbOrigin !== fbOrigin;
      } else if (op === N64_RDP_CMD.SET_COLOR_IMAGE) {
        colorImgSize = (hi >>> 19) & 3;
        colorDramAddr = lo & 0x00ffffff;
        colorIsZbuf = zbOrigin !== 0 && colorDramAddr === zbOrigin && zbOrigin !== fbOrigin;
      } else if (op === N64_RDP_CMD.SET_COMBINE) {
        combineHi = hi & 0x00ffffff;
        combineLo = lo >>> 0;
      } else if (op === N64_RDP_CMD.SET_ENV_COLOR) {
        envColor = unpackN64RdpColorBe(lo >>> 0);
      } else if (op === N64_RDP_CMD.SET_PRIM_COLOR) {
        primLodFrac = (hi & 255) / 255;
        primColor = unpackN64RdpColorBe(lo >>> 0);
      } else if (op === N64_RDP_CMD.SET_BLEND_COLOR) {
        blendColor = unpackN64RdpColorBe(lo >>> 0);
      } else if (op === N64_RDP_CMD.SET_FOG_COLOR) {
        fogColor = unpackN64RdpColorBe(lo >>> 0);
      } else if (op === N64_RDP_CMD.SET_FILL_COLOR) {
        fillColorRaw = lo >>> 0;
      } else if (op === N64_RDP_CMD.SET_OTHER_MODES) {
        otherHi = hi & 0x00ffffff;
        otherLo = lo >>> 0;
      } else if (op === N64_RDP_CMD.SET_PRIM_DEPTH) {
        primZ = ((lo >>> 16) & 0xffff) << 2;
      } else if (op === N64_RDP_CMD.SET_SCISSOR) {
        scXl = ((hi >>> 12) & 0xfff) * 0.25;
        scYl = (hi & 0xfff) * 0.25;
        scXh = ((lo >>> 12) & 0xfff) * 0.25;
        scYh = (lo & 0xfff) * 0.25;
      } else if (op === N64_RDP_CMD.SET_TILE) {
        const tid = (lo >>> 24) & 7;
        const tile = tiles[tid]!;
        tile.fmt = (hi >>> 21) & 7;
        tile.size = (hi >>> 19) & 3;
        tile.line = (hi >>> 9) & 0x1ff;
        tile.tmemAddr = hi & 0x1ff;
        tile.palette = (lo >>> 20) & 15;
        tile.clampT = (lo >>> 19) & 1;
        tile.mirrorT = (lo >>> 18) & 1;
        tile.maskT = (lo >>> 14) & 15;
        tile.shiftT = (lo >>> 10) & 15;
        tile.clampS = (lo >>> 9) & 1;
        tile.mirrorS = (lo >>> 8) & 1;
        tile.maskS = (lo >>> 4) & 15;
        tile.shiftS = lo & 15;
      } else if (op === N64_RDP_CMD.SET_TILE_SIZE || op === N64_RDP_CMD.LOAD_TILE) {
        const tid = (lo >>> 24) & 7;
        const tile = tiles[tid]!;
        tile.sl = ((hi >>> 12) & 0xfff) * 0.25;
        tile.tl = (hi & 0xfff) * 0.25;
        tile.sh = ((lo >>> 12) & 0xfff) * 0.25;
        tile.th = (lo & 0xfff) * 0.25;
      } else if (op === N64_RDP_CMD.FILL_RECTANGLE) {
        const cycleType = (otherHi >>> 20) & 3;
        const pad = cycleType >= 2 ? 1 : 0;
        const xMinF = Math.max(((lo >>> 12) & 0xfff) * 0.25, scXl);
        const yMinF = Math.max((lo & 0xfff) * 0.25, scYl);
        const xMaxF = Math.min(((hi >>> 12) & 0xfff) * 0.25 + pad, scXh);
        const yMaxF = Math.min((hi & 0xfff) * 0.25 + pad, scYh);
        if (xMinF < xMaxF && yMinF < yMaxF) {
          const x0 = Math.max(0, Math.min(width, Math.floor(xMinF * scale - 1)));
          const x1 = Math.max(0, Math.min(width, Math.ceil(xMaxF * scale + 1)));
          const y0 = Math.max(0, Math.min(height, Math.floor(yMinF * scale - 1)));
          const y1 = Math.max(0, Math.min(height, Math.ceil(yMaxF * scale + 1)));
          const texLodEn = ((otherHi >>> 16) & 1) !== 0;
          const lodFrac = texLodEn ? 0.0 : 1.0;
          const alphaCmpEn = (otherLo & 1) !== 0;
          const ditherAlpha = (otherLo & 2) !== 0;
          const cvgXAlpha = (otherLo & 0x1000) !== 0;
          const white: [number, number, number, number] = [1, 1, 1, 1];
          for (let py = y0; py < y1; py++) {
            const fy = (py + 0.5) / scale;
            if (fy < yMinF || fy >= yMaxF) continue;
            for (let px = x0; px < x1; px++) {
              const fx = (px + 0.5) / scale;
              if (fx < xMinF || fx >= xMaxF) continue;
              const pidx = py * width + px;
              if (cycleType === 3) {
                writeFillModePixel(pidx, fx);
              } else {
                const noiseF = pixelNoise(px, py);
                const cc = evalN64Combiner2Cycle(
                  combineHi, combineLo, cycleType,
                  white, white, primColor, white, envColor, lodFrac, primLodFrac, noiseF,
                );
                const thresh = ditherAlpha ? noiseF : blendColor[3];
                if ((!alphaCmpEn || cc[3] >= thresh) && (!cvgXAlpha || cc[3] > 0.004)) {
                  const memRgb = readPixelRgb(pidx);
                  const memA = (pixels[pidx * 4 + 3] ?? 255) / 255;
                  const outRgb = applyN64RdpBlender(
                    cycleType, otherLo, cc, memRgb, memA, blendColor, fogColor, 1.0,
                  );
                  if (colorIsZbuf) {
                    zBuf[pidx] = decodeN64ZWord(packN64Rgba16(outRgb));
                  } else {
                    writePixelRgb(pidx, outRgb);
                    cvgBuf[pidx] = 7;
                  }
                }
              }
            }
          }
        }
        drawCalls++;
      } else if (op === N64_RDP_CMD.TEXTURE_RECTANGLE || op === N64_RDP_CMD.TEXTURE_RECTANGLE_FLIP) {
        if (i + 1 < cmds.length) {
          const { hi: hi2, lo: lo2 } = cmds[i + 1]!;
          const cycleType = (otherHi >>> 20) & 3;
          const xhRaw = ((hi >>> 12) & 0xfff) * 0.25;
          const yhRaw = (hi & 0xfff) * 0.25;
          const tid = (lo >>> 24) & 7;
          const xlRaw = ((lo >>> 12) & 0xfff) * 0.25;
          const ylRaw = (lo & 0xfff) * 0.25;
          const pad = cycleType >= 2 ? 1 : 0;
          const xMinF = Math.max(xlRaw, scXl);
          const yMinF = Math.max(ylRaw, scYl);
          const xMaxF = Math.min(xhRaw + pad, scXh);
          const yMaxF = Math.min(yhRaw + pad, scYh);
          if (xMinF < xMaxF && yMinF < yMaxF) {
            const x0 = Math.max(0, Math.min(width, Math.floor(xMinF * scale - 1)));
            const x1 = Math.max(0, Math.min(width, Math.ceil(xMaxF * scale + 1)));
            const y0 = Math.max(0, Math.min(height, Math.floor(yMinF * scale - 1)));
            const y1 = Math.max(0, Math.min(height, Math.ceil(yMaxF * scale + 1)));
            const s0 = signExtend16((hi2 >>> 16) & 0xffff) / 32;
            const t0Tex = signExtend16(hi2 & 0xffff) / 32;
            const dsdx = signExtend16((lo2 >>> 16) & 0xffff) / 1024;
            const dtdy = signExtend16(lo2 & 0xffff) / 1024;
            const sStep = cycleType === 2 ? dsdx * 0.25 : dsdx;
            const flip = op === N64_RDP_CMD.TEXTURE_RECTANGLE_FLIP;
            const tlutIa = ((otherHi >>> 14) & 1) !== 0;
            const texLodEn = ((otherHi >>> 16) & 1) !== 0;
            const lodFrac = texLodEn ? 0.0 : 1.0;
            const alphaCmpEn = (otherLo & 1) !== 0;
            const ditherAlpha = (otherLo & 2) !== 0;
            const cvgXAlpha = (otherLo & 0x1000) !== 0;
            const tile0 = tiles[tid]!;
            const tile1 = tiles[(tid + 1) & 7]!;
            const white: [number, number, number, number] = [1, 1, 1, 1];
            for (let py = y0; py < y1; py++) {
              const fy = (py + 0.5) / scale;
              if (fy < yMinF || fy >= yMaxF) continue;
              const dy = fy - ylRaw;
              for (let px = x0; px < x1; px++) {
                const fx = (px + 0.5) / scale;
                if (fx < xMinF || fx >= xMaxF) continue;
                const pidx = py * width + px;
                if (cycleType === 3) {
                  writeFillModePixel(pidx, fx);
                  continue;
                }
                const dx = fx - xlRaw;
                const sCoord = flip ? s0 + dy * sStep : s0 + dx * sStep;
                const tCoord = flip ? t0Tex + dx * dtdy : t0Tex + dy * dtdy;
                const tex0 = sampleN64TileFromTmem(tile0, activeTmem, sCoord, tCoord, tlutIa);
                if (cycleType === 2) {
                  if ((!alphaCmpEn || tex0[3] >= blendColor[3]) && (!cvgXAlpha || tex0[3] > 0.004)) {
                    if (colorIsZbuf) {
                      zBuf[pidx] = decodeN64ZWord(packN64Rgba16([tex0[0], tex0[1], tex0[2]]));
                    } else {
                      writePixelRgb(pidx, [tex0[0], tex0[1], tex0[2]]);
                      cvgBuf[pidx] = 7;
                    }
                  }
                } else {
                  const tex1 =
                    cycleType === 1
                      ? sampleN64TileFromTmem(tile1, activeTmem, sCoord, tCoord, tlutIa)
                      : tex0;
                  const noiseF = pixelNoise(px, py);
                  const cc = evalN64Combiner2Cycle(
                    combineHi, combineLo, cycleType,
                    tex0, tex1, primColor, white, envColor, lodFrac, primLodFrac, noiseF,
                  );
                  const thresh = ditherAlpha ? noiseF : blendColor[3];
                  if ((!alphaCmpEn || cc[3] >= thresh) && (!cvgXAlpha || cc[3] > 0.004)) {
                    const memRgb = readPixelRgb(pidx);
                    const memA = (pixels[pidx * 4 + 3] ?? 255) / 255;
                    const outRgb = applyN64RdpBlender(
                      cycleType, otherLo, cc, memRgb, memA, blendColor, fogColor, 1.0,
                    );
                    if (colorIsZbuf) {
                      zBuf[pidx] = decodeN64ZWord(packN64Rgba16(outRgb));
                    } else {
                      writePixelRgb(pidx, outRgb);
                      cvgBuf[pidx] = 7;
                    }
                  }
                }
              }
            }
          }
        }
        drawCalls++;
        i++;
      } else if (op >= N64_RDP_CMD.FILL_TRIANGLE && op <= N64_RDP_CMD.SHADE_TEXTURE_ZBUF_TRIANGLE) {
        const hasShade = (op & 4) !== 0;
        const hasTex = (op & 2) !== 0;
        const hasZ = (op & 1) !== 0;
        const wLen = 4 + (hasShade ? 8 : 0) + (hasTex ? 8 : 0) + (hasZ ? 2 : 0);
        if (i + wLen <= cmds.length) {
          const lft = (hi >>> 23) & 1;
          const tid = (hi >>> 16) & 7;
          const yl = signExtend14(hi & 0x3fff) * 0.25;
          const ym = signExtend14((lo >>> 16) & 0x3fff) * 0.25;
          const yh = signExtend14(lo & 0x3fff) * 0.25;

          const w1 = cmds[i + 1]!;
          const w2 = cmds[i + 2]!;
          const w3 = cmds[i + 3]!;
          const xl = (w1.hi | 0) / 65536;
          const dxldy = (w1.lo | 0) / 65536;
          const xh = (w2.hi | 0) / 65536;
          const dxhdy = (w2.lo | 0) / 65536;
          const xm = (w3.hi | 0) / 65536;
          const dxmdy = (w3.lo | 0) / 65536;

          const yMinF = Math.max(yh, scYl);
          const yMaxF = Math.min(yl, scYh);
          if (yMinF < yMaxF) {
            const cycleType = (otherHi >>> 20) & 3;
            let cursor = i + 4;
            let r0 = 255, g0 = 255, b0 = 255, a0 = 255;
            let drdx = 0, dgdx = 0, dbdx = 0, dadx = 0;
            let drde = 0, dgde = 0, dbde = 0, dade = 0;
            if (hasShade) {
              const s0 = cmds[cursor]!;
              const s1 = cmds[cursor + 1]!;
              const s2 = cmds[cursor + 2]!;
              const s3 = cmds[cursor + 3]!;
              const s4 = cmds[cursor + 4]!;
              const s6 = cmds[cursor + 6]!;
              r0 = combineS16U16Fixed((s0.hi >>> 16) & 0xffff, (s2.hi >>> 16) & 0xffff);
              g0 = combineS16U16Fixed(s0.hi & 0xffff, s2.hi & 0xffff);
              b0 = combineS16U16Fixed((s0.lo >>> 16) & 0xffff, (s2.lo >>> 16) & 0xffff);
              a0 = combineS16U16Fixed(s0.lo & 0xffff, s2.lo & 0xffff);
              drdx = combineS16U16Fixed((s1.hi >>> 16) & 0xffff, (s3.hi >>> 16) & 0xffff);
              dgdx = combineS16U16Fixed(s1.hi & 0xffff, s3.hi & 0xffff);
              dbdx = combineS16U16Fixed((s1.lo >>> 16) & 0xffff, (s3.lo >>> 16) & 0xffff);
              dadx = combineS16U16Fixed(s1.lo & 0xffff, s3.lo & 0xffff);
              drde = combineS16U16Fixed((s4.hi >>> 16) & 0xffff, (s6.hi >>> 16) & 0xffff);
              dgde = combineS16U16Fixed(s4.hi & 0xffff, s6.hi & 0xffff);
              dbde = combineS16U16Fixed((s4.lo >>> 16) & 0xffff, (s6.lo >>> 16) & 0xffff);
              dade = combineS16U16Fixed(s4.lo & 0xffff, s6.lo & 0xffff);
              cursor += 8;
            }
            let sBase = 0, tBase = 0, wBase = 0;
            let dsdx = 0, dtdx = 0, dwdx = 0;
            let dsde = 0, dtde = 0, dwde = 0;
            if (hasTex) {
              const t0c = cmds[cursor]!;
              const t1c = cmds[cursor + 1]!;
              const t2c = cmds[cursor + 2]!;
              const t3c = cmds[cursor + 3]!;
              const t4c = cmds[cursor + 4]!;
              const t6c = cmds[cursor + 6]!;
              sBase = combineS16U16Fixed((t0c.hi >>> 16) & 0xffff, (t2c.hi >>> 16) & 0xffff);
              tBase = combineS16U16Fixed(t0c.hi & 0xffff, t2c.hi & 0xffff);
              wBase = combineS16U16Fixed((t0c.lo >>> 16) & 0xffff, (t2c.lo >>> 16) & 0xffff);
              dsdx = combineS16U16Fixed((t1c.hi >>> 16) & 0xffff, (t3c.hi >>> 16) & 0xffff);
              dtdx = combineS16U16Fixed(t1c.hi & 0xffff, t3c.hi & 0xffff);
              dwdx = combineS16U16Fixed((t1c.lo >>> 16) & 0xffff, (t3c.lo >>> 16) & 0xffff);
              dsde = combineS16U16Fixed((t4c.hi >>> 16) & 0xffff, (t6c.hi >>> 16) & 0xffff);
              dtde = combineS16U16Fixed(t4c.hi & 0xffff, t6c.hi & 0xffff);
              dwde = combineS16U16Fixed((t4c.lo >>> 16) & 0xffff, (t6c.lo >>> 16) & 0xffff);
              cursor += 8;
            }
            let z0HiI = 0, z0LoI = 0, z1HiI = 0;
            if (hasZ) {
              const z0c = cmds[cursor]!;
              const z1c = cmds[cursor + 1]!;
              z0HiI = z0c.hi | 0;
              z0LoI = z0c.lo | 0;
              z1HiI = z1c.hi | 0;
            }

            const perspEn = ((otherHi >>> 19) & 1) !== 0;
            const tlutIa = ((otherHi >>> 14) & 1) !== 0;
            const texLodEn = ((otherHi >>> 16) & 1) !== 0;
            const lodFrac = texLodEn ? 0.0 : 1.0;
            const zSourcePrim = ((otherLo >>> 2) & 1) !== 0;
            const zCompareEn = ((otherLo >>> 4) & 1) !== 0;
            const zUpdateEn = ((otherLo >>> 5) & 1) !== 0;
            const alphaCmpEn = (otherLo & 1) !== 0;
            const ditherAlpha = (otherLo & 2) !== 0;
            const cvgXAlpha = (otherLo & 0x1000) !== 0;
            const tile0 = tiles[tid]!;
            const tile1 = tiles[(tid + 1) & 7]!;
            const white: [number, number, number, number] = [1, 1, 1, 1];

            const y0 = Math.max(0, Math.min(height, Math.floor(yMinF * scale - 1)));
            const y1 = Math.max(0, Math.min(height, Math.ceil(yMaxF * scale + 1)));
            for (let py = y0; py < y1; py++) {
              const fy = (py + 0.5) / scale;
              if (fy < yMinF || fy >= yMaxF) continue;
              const dyTop = fy - yh;
              const dyMid = fy - ym;
              const xMajor = xh + dxhdy * dyTop;
              const xMinor = fy >= ym ? xl + dxldy * dyMid : xm + dxmdy * dyTop;
              const xLeft = lft !== 0 ? xMajor : xMinor;
              const xRight = lft !== 0 ? xMinor : xMajor;
              const spanMinX = Math.max(xLeft, scXl);
              const spanMaxX = Math.min(xRight, scXh);
              if (spanMinX > spanMaxX) continue;

              const x0 = Math.max(0, Math.min(width, Math.floor(spanMinX * scale - 1)));
              const x1 = Math.max(0, Math.min(width, Math.ceil(spanMaxX * scale + 1)));
              for (let px = x0; px < x1; px++) {
                const fx = (px + 0.5) / scale;
                if (fx < scXl || fx >= scXh || fx < xLeft || fx > xRight) continue;
                const pidx = py * width + px;
                if (cycleType === 3) {
                  writeFillModePixel(pidx, fx);
                  continue;
                }
                const dxSpan = fx - xMajor;
                let curZ = primZ;
                if (hasZ && !zSourcePrim) {
                  const zVal = (z0HiI + z1HiI * dyTop + z0LoI * dxSpan) / 65536;
                  curZ = Math.floor(Math.max(0, Math.min(262143, zVal * 8.0)));
                }
                if (zCompareEn && curZ > zBuf[pidx]!) continue;

                const shade: [number, number, number, number] = hasShade
                  ? [
                      Math.max(0, Math.min(1, (r0 + drde * dyTop + drdx * dxSpan) / 255)),
                      Math.max(0, Math.min(1, (g0 + dgde * dyTop + dgdx * dxSpan) / 255)),
                      Math.max(0, Math.min(1, (b0 + dbde * dyTop + dbdx * dxSpan) / 255)),
                      Math.max(0, Math.min(1, (a0 + dade * dyTop + dadx * dxSpan) / 255)),
                    ]
                  : white;

                let tex0: [number, number, number, number] = white;
                let tex1: [number, number, number, number] = white;
                if (hasTex) {
                  const sRaw = sBase + dsde * dyTop + dsdx * dxSpan;
                  const tRaw = tBase + dtde * dyTop + dtdx * dxSpan;
                  const wRaw = wBase + dwde * dyTop + dwdx * dxSpan;
                  let sTex = sRaw / 32;
                  let tTex = tRaw / 32;
                  if (perspEn && Math.abs(wRaw) > 0.0001) {
                    const invW = 32768 / wRaw;
                    sTex = (sRaw * invW) / 32;
                    tTex = (tRaw * invW) / 32;
                  }
                  tex0 = sampleN64TileFromTmem(tile0, activeTmem, sTex, tTex, tlutIa);
                  tex1 =
                    cycleType === 1
                      ? sampleN64TileFromTmem(tile1, activeTmem, sTex, tTex, tlutIa)
                      : tex0;
                }

                const noiseF = pixelNoise(px, py);
                const cc = evalN64Combiner2Cycle(
                  combineHi, combineLo, cycleType,
                  tex0, tex1, primColor, shade, envColor, lodFrac, primLodFrac, noiseF,
                );
                const thresh = ditherAlpha ? noiseF : blendColor[3];
                if ((alphaCmpEn && cc[3] < thresh) || (cvgXAlpha && cc[3] <= 0.004)) {
                  continue;
                }
                const memRgb = readPixelRgb(pidx);
                const memA = (pixels[pidx * 4 + 3] ?? 255) / 255;
                const outRgb = applyN64RdpBlender(
                  cycleType, otherLo, cc, memRgb, memA, blendColor, fogColor, shade[3],
                );
                if (colorIsZbuf) {
                  zBuf[pidx] = decodeN64ZWord(packN64Rgba16(outRgb));
                } else {
                  writePixelRgb(pidx, outRgb);
                  if (zUpdateEn) {
                    zBuf[pidx] = curZ;
                  }
                  cvgBuf[pidx] = Math.min(
                    7,
                    (cvgBuf[pidx] ?? 0) + Math.floor(Math.max(1, Math.min(7, cc[3] * 7 + 0.5))),
                  );
                }
              }
            }
          }
        }
        trianglesSubmitted++;
        drawCalls++;
        i += wLen - 1;
      }
    }

    return {
      width,
      height,
      displayWidth: disp.width,
      displayHeight: disp.height,
      internalScale: scale,
      computeLleExecuted: true,
      bindPipelineFlags,
      pixels,
      rttPool,
      slot0,
      rdp1Payload,
      tmemLoaded,
      metrics: {
        backend: "webgpu",
        internalScale: scale,
        targetWidth: width,
        targetHeight: height,
        commandCount,
        passCount,
        drawCalls,
        trianglesSubmitted,
        texturesUploaded,
        textureCacheHits,
        textureCacheSize: texCache.size,
        rttCaptures,
        rttBinds,
        gpuMs: performance.now() - t0,
        computeLleDispatched: true,
      },
    };
  }

  const ensureRttBuffer = (rttIdx: number): Uint8Array => {
    let buf = rttPool[rttIdx];
    if (!buf) {
      buf = new Uint8Array(width * height * 4);
      rttPool[rttIdx] = buf;
    }
    return buf;
  };

  const wrapAxis = (coord: number, clampEn: boolean, mirrorEn: boolean): number => {
    if (clampEn) return Math.max(0, Math.min(0.999999, coord));
    const f = Math.floor(coord);
    const frac = coord - f;
    if (mirrorEn && (f & 1) !== 0) return 1 - frac;
    return frac;
  };

  const rasterizeHleTri = (i0: number, i1: number, i2: number): void => {
    const readV = (idx: number) => {
      const base = idx * vertexStrideFloats;
      if (base + 11 >= verticesF32.length) return null;
      const cx = verticesF32[base]!;
      const cy = verticesF32[base + 1]!;
      const cz = verticesF32[base + 2]!;
      const cw = Math.abs(verticesF32[base + 3]!) < 1e-5 ? 1.0 : verticesF32[base + 3]!;
      return {
        sx: viewport.x + ((cx / cw) * 0.5 + 0.5) * viewport.width,
        sy: viewport.y + (0.5 - (cy / cw) * 0.5) * viewport.height,
        z: Math.max(0, Math.min(1, (cz / cw + 1.0) * 0.5)),
        r: verticesF32[base + 4]!,
        g: verticesF32[base + 5]!,
        b: verticesF32[base + 6]!,
        a: verticesF32[base + 7]!,
        u: verticesF32[base + 8]!,
        v: verticesF32[base + 9]!,
        fog: verticesF32[base + 10]!,
        primLod: verticesF32[base + 11]!,
      };
    };
    const v0 = readV(i0);
    const v1 = readV(i1);
    const v2 = readV(i2);
    if (!v0 || !v1 || !v2) return;
    const area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
    if (Math.abs(area) < 1e-5) return;
    const invArea = 1 / area;

    const minX = Math.max(scissor.x, Math.floor(Math.min(v0.sx, v1.sx, v2.sx)));
    const maxX = Math.min(scissor.x + scissor.width - 1, Math.ceil(Math.max(v0.sx, v1.sx, v2.sx)));
    const minY = Math.max(scissor.y, Math.floor(Math.min(v0.sy, v1.sy, v2.sy)));
    const maxY = Math.min(scissor.y + scissor.height - 1, Math.ceil(Math.max(v0.sy, v1.sy, v2.sy)));

    const texFlags = Math.max(0, Math.floor(slot0.viFlags[2] + 0.5)) >>> 0;
    const vTextured = (texFlags & N64_TEX_FLAG.TEXTURED) !== 0;
    const clampS = (texFlags & N64_TEX_FLAG.CLAMP_S) !== 0;
    const clampT = (texFlags & N64_TEX_FLAG.CLAMP_T) !== 0;
    const mirrorS = (texFlags & N64_TEX_FLAG.MIRROR_S) !== 0;
    const mirrorT = (texFlags & N64_TEX_FLAG.MIRROR_T) !== 0;
    const fogEn = (texFlags & N64_TEX_FLAG.FOG_ENABLE) !== 0;

    const [combineHi, combineLo, otherHi, otherLo] = slot0.combineRegs;
    const cycleType = (otherHi >>> 20) & 3;
    const alphaCmpEn = (otherLo & 1) !== 0;
    const cvgXAlpha = (otherLo & 0x1000) !== 0;

    for (let py = minY; py <= maxY; py++) {
      if (py < 0 || py >= height) continue;
      for (let px = minX; px <= maxX; px++) {
        if (px < 0 || px >= width) continue;
        const cx = px + 0.5;
        const cy = py + 0.5;
        const w0 = ((v1.sx - cx) * (v2.sy - cy) - (v2.sx - cx) * (v1.sy - cy)) * invArea;
        const w1 = ((v2.sx - cx) * (v0.sy - cy) - (v0.sx - cx) * (v2.sy - cy)) * invArea;
        const w2 = 1 - w0 - w1;
        if (w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4) continue;

        const z = w0 * v0.z + w1 * v1.z + w2 * v2.z;
        const pidx = py * width + px;
        if (z > depthBuf[pidx]!) continue;

        const shade: [number, number, number, number] = [
          w0 * v0.r + w1 * v1.r + w2 * v2.r,
          w0 * v0.g + w1 * v1.g + w2 * v2.g,
          w0 * v0.b + w1 * v1.b + w2 * v2.b,
          w0 * v0.a + w1 * v1.a + w2 * v2.a,
        ];
        const u = w0 * v0.u + w1 * v1.u + w2 * v2.u;
        const v = w0 * v0.v + w1 * v1.v + w2 * v2.v;
        const fogF = Math.max(0, Math.min(1, w0 * v0.fog + w1 * v1.fog + w2 * v2.fog));
        const primLod = Math.max(0, Math.min(1, w0 * v0.primLod + w1 * v1.primLod + w2 * v2.primLod));

        let tex0: [number, number, number, number] = [1, 1, 1, 1];
        if (vTextured && activeTex) {
          const su = wrapAxis(u, clampS, mirrorS);
          const sv = wrapAxis(v, clampT, mirrorT);
          const tx = Math.max(0, Math.min(activeTex.width - 1, Math.floor(su * activeTex.width)));
          const ty = Math.max(0, Math.min(activeTex.height - 1, Math.floor(sv * activeTex.height)));
          const toff = (ty * activeTex.width + tx) * 4;
          tex0 = [
            (activeTex.rgba[toff] ?? 255) / 255,
            (activeTex.rgba[toff + 1] ?? 255) / 255,
            (activeTex.rgba[toff + 2] ?? 255) / 255,
            (activeTex.rgba[toff + 3] ?? 255) / 255,
          ];
        }

        const texLodEn = ((otherHi >>> 16) & 1) !== 0;
        const lodFrac = texLodEn ? 0.0 : 1.0;

        let comb: [number, number, number, number] = [...shade];
        if (cycleType === 2) {
          comb = tex0;
        } else if (cycleType === 3) {
          comb = [shade[0], shade[1], shade[2], 1];
        } else if (combineHi !== 0 || combineLo !== 0) {
          comb = evalN64Combiner2Cycle(
            combineHi,
            combineLo,
            cycleType,
            tex0,
            tex0,
            slot0.primColor,
            shade,
            slot0.envColor,
            lodFrac,
            primLod,
            0.5,
          );
        } else if (vTextured) {
          comb = [tex0[0] * shade[0], tex0[1] * shade[1], tex0[2] * shade[2], tex0[3] * shade[3]];
        }

        if (cycleType !== 3 && alphaCmpEn && comb[3] < slot0.blendColor[3]) continue;
        if (cycleType !== 3 && cvgXAlpha && comb[3] < 0.004) continue;

        const forceBlend = (otherLo & 0x4000) !== 0;
        let outR = comb[0];
        let outG = comb[1];
        let outB = comb[2];
        let outA = comb[3];
        if (cycleType === 0 && !forceBlend) {
          const p0 = (otherLo >>> 30) & 3;
          if (p0 === 1) {
            const curOff = pidx * 4;
            outR = (activeTargetPixels[curOff] ?? 0) / 255;
            outG = (activeTargetPixels[curOff + 1] ?? 0) / 255;
            outB = (activeTargetPixels[curOff + 2] ?? 0) / 255;
            outA = 1;
          } else if (p0 === 2) {
            outR = slot0.blendColor[0];
            outG = slot0.blendColor[1];
            outB = slot0.blendColor[2];
            outA = 1;
          } else if (p0 === 3) {
            outR = slot0.fogColor[0];
            outG = slot0.fogColor[1];
            outB = slot0.fogColor[2];
            outA = 1;
          }
        }
        if (fogEn && cycleType < 2) {
          outR = outR * (1 - fogF) + slot0.fogColor[0] * fogF;
          outG = outG * (1 - fogF) + slot0.fogColor[1] * fogF;
          outB = outB * (1 - fogF) + slot0.fogColor[2] * fogF;
        }

        depthBuf[pidx] = z;
        const off = pidx * 4;
        activeTargetPixels[off] = Math.round(Math.max(0, Math.min(1, outR)) * 255);
        activeTargetPixels[off + 1] = Math.round(Math.max(0, Math.min(1, outG)) * 255);
        activeTargetPixels[off + 2] = Math.round(Math.max(0, Math.min(1, outB)) * 255);
        activeTargetPixels[off + 3] = Math.round(Math.max(0, Math.min(1, outA)) * 255);
      }
    }
  };

  for (const cmd of iterateGpuCommands(cmdBytes)) {
    commandCount++;
    switch (cmd.opcode) {
      case GpuCommandOpcode.BeginPass: {
        passCount++;
        activeRenderTargetId = cmd.renderTargetId;
        activeTargetPixels =
          cmd.renderTargetId >= 1 && cmd.renderTargetId <= N64_VIRTUAL_RTT_POOL_SIZE
            ? ensureRttBuffer(cmd.renderTargetId - 1)
            : pixels;
        if ((cmd.clearFlags & 1) !== 0) {
          const r = cmd.clearRgba & 0xff;
          const g = (cmd.clearRgba >>> 8) & 0xff;
          const b = (cmd.clearRgba >>> 16) & 0xff;
          const a = (cmd.clearRgba >>> 24) & 0xff;
          for (let i = 0; i < activeTargetPixels.length; i += 4) {
            activeTargetPixels[i] = r;
            activeTargetPixels[i + 1] = g;
            activeTargetPixels[i + 2] = b;
            activeTargetPixels[i + 3] = a;
          }
        }
        if ((cmd.clearFlags & 2) !== 0) {
          depthBuf.fill(cmd.clearDepth);
        }
        break;
      }
      case GpuCommandOpcode.BindPipeline: {
        bindPipelineFlags = cmd.flags;
        break;
      }
      case GpuCommandOpcode.SetViewport:
        viewport = {
          x: Math.round(cmd.x * scale),
          y: Math.round(cmd.y * scale),
          width: Math.max(1, Math.round(cmd.width * scale)),
          height: Math.max(1, Math.round(cmd.height * scale)),
        };
        break;
      case GpuCommandOpcode.SetScissor:
        scissor = {
          x: cmd.x * scale,
          y: cmd.y * scale,
          width: cmd.width * scale,
          height: cmd.height * scale,
        };
        break;
      case GpuCommandOpcode.UploadTexture: {
        const existing = texCache.get(cmd.contentHash);
        if (existing) {
          textureCacheHits++;
        } else {
          texturesUploaded++;
          texCache.set(cmd.contentHash, {
            width: Math.max(1, cmd.width),
            height: Math.max(1, cmd.height),
            texFlags: cmd.texFlags,
            rgba: new Uint8Array(cmd.data),
          });
        }
        break;
      }
      case GpuCommandOpcode.BindTexture:
        activeTex = texCache.get(cmd.contentHash) ?? null;
        break;
      case GpuCommandOpcode.SetUniforms:
        if (cmd.slot === 0) {
          slot0 = unpackN64RdpUniformSlot0(cmd.data);
        } else if (cmd.slot === N64_RDP_LLE_SLOT) {
          rdp1Payload = unpackN64Rdp1Payload(cmd.data);
        }
        break;
      case GpuCommandOpcode.UploadVertices: {
        vertexStrideFloats = Math.max(12, Math.floor(cmd.strideBytes / 4));
        const aligned = new Uint8Array(cmd.data.byteLength);
        aligned.set(cmd.data);
        verticesF32 = new Float32Array(aligned.buffer, 0, Math.floor(aligned.byteLength / 4));
        break;
      }
      case GpuCommandOpcode.UploadIndices: {
        const aligned = new Uint8Array(cmd.data.byteLength);
        aligned.set(cmd.data);
        if (cmd.indexFormat === GpuIndexFormat.Uint32) {
          indicesU32 = new Uint32Array(aligned.buffer, 0, cmd.indexCount);
          indicesU16 = null;
        } else {
          indicesU16 = new Uint16Array(aligned.buffer, 0, cmd.indexCount);
          indicesU32 = null;
        }
        break;
      }
      case GpuCommandOpcode.DrawArrays: {
        drawCalls++;
        trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
        if (cmd.topology === GpuPrimitiveTopology.TriangleList) {
          for (let i = 0; i + 2 < cmd.vertexCount; i += 3) {
            rasterizeHleTri(cmd.firstVertex + i, cmd.firstVertex + i + 1, cmd.firstVertex + i + 2);
          }
        } else if (cmd.topology === GpuPrimitiveTopology.TriangleStrip) {
          for (let i = 0; i + 2 < cmd.vertexCount; i++) {
            rasterizeHleTri(cmd.firstVertex + i, cmd.firstVertex + i + 1, cmd.firstVertex + i + 2);
          }
        }
        break;
      }
      case GpuCommandOpcode.DrawIndexed: {
        drawCalls++;
        trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
        const getIdx = (pos: number): number =>
          (indicesU32 ? (indicesU32[pos] ?? 0) : (indicesU16?.[pos] ?? 0)) + cmd.baseVertex;
        if (cmd.topology === GpuPrimitiveTopology.TriangleList) {
          for (let i = 0; i + 2 < cmd.indexCount; i += 3) {
            rasterizeHleTri(
              getIdx(cmd.firstIndex + i),
              getIdx(cmd.firstIndex + i + 1),
              getIdx(cmd.firstIndex + i + 2),
            );
          }
        } else if (cmd.topology === GpuPrimitiveTopology.TriangleStrip) {
          for (let i = 0; i + 2 < cmd.indexCount; i++) {
            rasterizeHleTri(
              getIdx(cmd.firstIndex + i),
              getIdx(cmd.firstIndex + i + 1),
              getIdx(cmd.firstIndex + i + 2),
            );
          }
        }
        break;
      }
      case GpuCommandOpcode.CaptureVirtualRtt: {
        rttCaptures++;
        const rttIdx = resolveN64RttSlotIndex(cmd.rttId);
        const srcBuf =
          activeRenderTargetId >= 1 && activeRenderTargetId <= N64_VIRTUAL_RTT_POOL_SIZE
            ? ensureRttBuffer(activeRenderTargetId - 1)
            : pixels;
        const dstBuf = ensureRttBuffer(rttIdx);
        if (dstBuf !== srcBuf) dstBuf.set(srcBuf);
        break;
      }
      case GpuCommandOpcode.BindVirtualRtt: {
        rttBinds++;
        const rttIdx = resolveN64RttSlotIndex(cmd.rttId);
        const captured = rttPool[rttIdx];
        if (captured) {
          activeTex = { width, height, texFlags: 0, rgba: captured };
        }
        break;
      }
      default:
        break;
    }
  }

  return {
    width,
    height,
    displayWidth: disp.width,
    displayHeight: disp.height,
    internalScale: scale,
    computeLleExecuted: false,
    bindPipelineFlags,
    pixels,
    rttPool,
    slot0,
    rdp1Payload,
    tmemLoaded,
    metrics: {
      backend: "webgpu",
      internalScale: scale,
      targetWidth: width,
      targetHeight: height,
      commandCount,
      passCount,
      drawCalls,
      trianglesSubmitted,
      texturesUploaded,
      textureCacheHits,
      textureCacheSize: texCache.size,
      rttCaptures,
      rttBinds,
      gpuMs: performance.now() - t0,
      computeLleDispatched: false,
    },
  };
}

// ============================================================================
// Phase 15: Sega Dreamcast PowerVR2 (`ShaderPipelineId.DcPvr2 = 5`) Helpers
// ============================================================================

export interface DcPvr2BindFlagsOptions {
  listType?: 0 | 1 | 2 | 3 | 4;
  depthWrite?: boolean;
  depthFunc?: 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7;
  useAlpha?: boolean;
  textured?: boolean;
  offsetColor?: boolean;
  fogMode?: 0 | 1 | 2 | 3;
  oitPreferred?: boolean;
  shadowAffected?: boolean;
  cullMode?: 0 | 1 | 2 | 3;
}

export function packDcPvr2BindFlags(opts: DcPvr2BindFlagsOptions): number {
  let flags = (opts.listType ?? DC_LIST_TYPE.OPAQUE) & 7;
  if (opts.depthWrite ?? true) flags |= DC_PIPELINE_FLAG.DEPTH_WRITE;
  flags |= ((opts.depthFunc ?? DC_DEPTH_FUNC.GEQUAL) & 7) << DC_PIPELINE_FLAG.DEPTH_FUNC_SHIFT;
  if (opts.useAlpha) flags |= DC_PIPELINE_FLAG.USE_ALPHA;
  if (opts.textured) flags |= DC_PIPELINE_FLAG.TEXTURED;
  if (opts.offsetColor) flags |= DC_PIPELINE_FLAG.OFFSET_COLOR;
  flags |= ((opts.fogMode ?? DC_FOG_MODE.OFF) & 3) << DC_PIPELINE_FLAG.FOG_MODE_SHIFT;
  if (opts.oitPreferred) flags |= DC_PIPELINE_FLAG.OIT_PREFERRED;
  if (opts.shadowAffected) flags |= DC_PIPELINE_FLAG.SHADOW_AFFECTED;
  flags |= ((opts.cullMode ?? DC_CULL_MODE.NONE) & 3) << DC_PIPELINE_FLAG.CULL_MODE_SHIFT;
  return flags & 0xffff;
}

export function unpackDcPvr2BindFlags(flags: number): Required<DcPvr2BindFlagsOptions> {
  const f = flags & 0xffff;
  return {
    listType: ((f & 7) as 0 | 1 | 2 | 3 | 4),
    depthWrite: (f & DC_PIPELINE_FLAG.DEPTH_WRITE) !== 0,
    depthFunc: (((f >>> DC_PIPELINE_FLAG.DEPTH_FUNC_SHIFT) & 7) as
      | 0
      | 1
      | 2
      | 3
      | 4
      | 5
      | 6
      | 7),
    useAlpha: (f & DC_PIPELINE_FLAG.USE_ALPHA) !== 0,
    textured: (f & DC_PIPELINE_FLAG.TEXTURED) !== 0,
    offsetColor: (f & DC_PIPELINE_FLAG.OFFSET_COLOR) !== 0,
    fogMode: (((f >>> DC_PIPELINE_FLAG.FOG_MODE_SHIFT) & 3) as 0 | 1 | 2 | 3),
    oitPreferred: (f & DC_PIPELINE_FLAG.OIT_PREFERRED) !== 0,
    shadowAffected: (f & DC_PIPELINE_FLAG.SHADOW_AFFECTED) !== 0,
    cullMode: (((f >>> DC_PIPELINE_FLAG.CULL_MODE_SHIFT) & 3) as 0 | 1 | 2 | 3),
  };
}

export function packDcPvr2DisplayCtrl(opts: {
  vga?: boolean;
  widescreen16x9?: boolean;
  oitEnabled?: boolean;
  modifierVolumes?: boolean;
}): number {
  let ctrl = 0;
  if (opts.vga ?? true) ctrl |= DC_DISPLAY_CTRL_FLAG.VGA;
  if (opts.widescreen16x9) ctrl |= DC_DISPLAY_CTRL_FLAG.WIDESCREEN_16_9;
  if (opts.oitEnabled ?? true) ctrl |= DC_DISPLAY_CTRL_FLAG.OIT_ENABLED;
  if (opts.modifierVolumes ?? true) ctrl |= DC_DISPLAY_CTRL_FLAG.MODIFIER_VOLUMES;
  return ctrl >>> 0;
}

export interface DcPvr2UniformSlot0Data {
  fogColor: [number, number, number, number];
  fogVertexColor: [number, number, number, number];
  blendModes: [number, number, number, number]; // [src_blend, dst_blend, src_select, dst_select]
  pvrParams: [number, number, number, number]; // [fb_w, fb_h, pt_alpha_ref, shadow_scale]
  fogParams: [number, number, number, number]; // [fog_density, fog_clamp_min, fog_clamp_max, internal_scale]
  flagsExt: [number, number, number, number]; // [list_flags, tex_flags, palette_fmt, display_ctrl]
}

export function createDefaultDcPvr2Slot0(
  internalScale: 1 | 2 | 3 | 4 = 1,
  fbWidth = DC_PVR2_BASE_WIDTH,
  fbHeight = DC_PVR2_BASE_HEIGHT,
): DcPvr2UniformSlot0Data {
  return {
    fogColor: [0.05, 0.08, 0.14, 1.0],
    fogVertexColor: [0.05, 0.08, 0.14, 1.0],
    blendModes: [DC_BLEND_FACTOR.SRC_ALPHA, DC_BLEND_FACTOR.INV_SRC_ALPHA, 0, 0],
    pvrParams: [fbWidth, fbHeight, 0.5, 0.5],
    fogParams: [128.0, 0.0, 1.0, internalScale],
    flagsExt: [
      packDcPvr2BindFlags({ listType: DC_LIST_TYPE.OPAQUE, depthWrite: true, depthFunc: DC_DEPTH_FUNC.GEQUAL }),
      0,
      0,
      packDcPvr2DisplayCtrl({ vga: true, widescreen16x9: false, oitEnabled: true, modifierVolumes: true }),
    ],
  };
}

export function packDcPvr2UniformSlot0(
  slot0: DcPvr2UniformSlot0Data,
  out = new Uint8Array(DC_PVR2_UNIFORM_SLOT0_BYTES),
): Uint8Array {
  const view = new DataView(out.buffer, out.byteOffset, DC_PVR2_UNIFORM_SLOT0_BYTES);
  const writeF4 = (off: number, v: readonly [number, number, number, number]): void => {
    view.setFloat32(off, v[0], true);
    view.setFloat32(off + 4, v[1], true);
    view.setFloat32(off + 8, v[2], true);
    view.setFloat32(off + 12, v[3], true);
  };
  const writeU4 = (off: number, v: readonly [number, number, number, number]): void => {
    view.setUint32(off, v[0] >>> 0, true);
    view.setUint32(off + 4, v[1] >>> 0, true);
    view.setUint32(off + 8, v[2] >>> 0, true);
    view.setUint32(off + 12, v[3] >>> 0, true);
  };
  writeF4(0, slot0.fogColor);
  writeF4(16, slot0.fogVertexColor);
  writeU4(32, slot0.blendModes);
  writeF4(48, slot0.pvrParams);
  writeF4(64, slot0.fogParams);
  writeU4(80, slot0.flagsExt);
  return out;
}

export function unpackDcPvr2UniformSlot0(bytes: Uint8Array): DcPvr2UniformSlot0Data {
  if (bytes.byteLength < DC_PVR2_UNIFORM_SLOT0_BYTES) {
    return createDefaultDcPvr2Slot0();
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, DC_PVR2_UNIFORM_SLOT0_BYTES);
  const readF4 = (off: number): [number, number, number, number] => [
    view.getFloat32(off, true),
    view.getFloat32(off + 4, true),
    view.getFloat32(off + 8, true),
    view.getFloat32(off + 12, true),
  ];
  const readU4 = (off: number): [number, number, number, number] => [
    view.getUint32(off, true),
    view.getUint32(off + 4, true),
    view.getUint32(off + 8, true),
    view.getUint32(off + 12, true),
  ];
  return {
    fogColor: readF4(0),
    fogVertexColor: readF4(16),
    blendModes: readU4(32),
    pvrParams: readF4(48),
    fogParams: readF4(64),
    flagsExt: readU4(80),
  };
}

/** Creates a default 128-entry PowerVR2 fog table (`idx 0` = farthest = 1.0, `idx 127` = nearest = 0.0). */
export function createDefaultDcPvr2FogTable(): Float32Array {
  const table = new Float32Array(DC_PVR2_FOG_TABLE_ENTRIES);
  for (let i = 0; i < DC_PVR2_FOG_TABLE_ENTRIES; i++) {
    table[i] = 1.0 - i / (DC_PVR2_FOG_TABLE_ENTRIES - 1);
  }
  return table;
}

export function packDcPvr2FogTable(
  entries: ArrayLike<number>,
  out = new Uint8Array(DC_PVR2_UNIFORM_SLOT1_BYTES),
): Uint8Array {
  const view = new DataView(out.buffer, out.byteOffset, DC_PVR2_UNIFORM_SLOT1_BYTES);
  for (let i = 0; i < DC_PVR2_FOG_TABLE_ENTRIES; i++) {
    const raw = i < entries.length ? Number(entries[i]) : 0.0;
    view.setFloat32(i * 4, Number.isFinite(raw) ? Math.max(0, Math.min(1, raw)) : 0.0, true);
  }
  return out;
}

export function unpackDcPvr2FogTable(bytes: Uint8Array): Float32Array {
  const table = new Float32Array(DC_PVR2_FOG_TABLE_ENTRIES);
  if (bytes.byteLength < DC_PVR2_UNIFORM_SLOT1_BYTES) {
    return createDefaultDcPvr2FogTable();
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, DC_PVR2_UNIFORM_SLOT1_BYTES);
  for (let i = 0; i < DC_PVR2_FOG_TABLE_ENTRIES; i++) {
    table[i] = view.getFloat32(i * 4, true);
  }
  return table;
}

/**
 * Exact PowerVR2 128-entry logarithmic fog table lookup matching `dc_pvr2.wgsl` and `dc_pvr2.glsl`.
 * Recovers linear `inv_w = z_c / max(1.0 - z_c, 0.000001)` from monotonic screen-space
 * `z_norm = inv_w / (inv_w + 1.0)`.
 */
export function evalDcPvr2TableFog(
  zNorm: number,
  fogTable: ArrayLike<number>,
  density: number,
  clampMin = 0.0,
  clampMax = 1.0,
): number {
  const zC = Math.max(0.0, Math.min(0.999999, zNorm));
  const invW = zC / Math.max(1.0 - zC, 0.000001);
  const safeDensity = Math.max(density, 1e-6);
  const val = Math.max(1.0, Math.min(255.9999, invW * safeDensity));
  const e = Math.max(0, Math.min(7, Math.floor(Math.log2(val))));
  const mF = (val / Math.pow(2, e) - 1.0) * 16.0;
  const idx0 = Math.max(0, Math.min(127, e * 16 + Math.floor(mF)));
  const idx1 = Math.min(127, idx0 + 1);
  const frac = mF - Math.floor(mF);
  const t0 = fogTable[idx0] ?? 0;
  const t1 = fogTable[idx1] ?? t0;
  const raw = t0 + (t1 - t0) * frac;
  return Math.max(clampMin, Math.min(clampMax, raw));
}

/** Maps Dreamcast Virtual RTT `render_target_id` (`1..=8`) cleanly into 0-based pool index (`0..=7`). */
export function resolveDcRttSlotIndex(rttId: number): number {
  if (rttId >= 1 && rttId <= DC_VIRTUAL_RTT_POOL_SIZE) {
    return rttId - 1;
  }
  return Math.max(0, rttId % DC_VIRTUAL_RTT_POOL_SIZE);
}

/**
 * Probes a `WGP1` `SHADER_DC_PVR2` stream for its active 1x framebuffer dimensions
 * (checking Slot 0 `pvr_params[0..1]`), defaulting cleanly to `640x480`.
 */
export function detectDcDisplayDimensions(
  bytes: Uint8Array,
): { readonly width: number; readonly height: number } {
  for (const cmd of iterateGpuCommands(bytes)) {
    if (
      cmd.opcode === GpuCommandOpcode.SetUniforms &&
      cmd.slot === 0 &&
      cmd.data.byteLength >= DC_PVR2_UNIFORM_SLOT0_BYTES
    ) {
      const s0 = unpackDcPvr2UniformSlot0(cmd.data);
      const w = Math.round(s0.pvrParams[0]);
      const h = Math.round(s0.pvrParams[1]);
      if (
        w >= DC_PVR2_MIN_WIDTH &&
        w <= DC_PVR2_MAX_WIDTH &&
        h >= DC_PVR2_MIN_HEIGHT &&
        h <= DC_PVR2_MAX_HEIGHT
      ) {
        return { width: w, height: h };
      }
    }
  }
  return { width: DC_PVR2_BASE_WIDTH, height: DC_PVR2_BASE_HEIGHT };
}

export interface CpuReferenceDcPvr2Result {
  readonly width: number;
  readonly height: number;
  readonly displayWidth: number;
  readonly displayHeight: number;
  readonly internalScale: 1 | 2 | 3 | 4;
  readonly oitResolved: boolean;
  readonly modifierVolumesApplied: boolean;
  readonly pixels: Uint8Array;
  readonly rttPool: ReadonlyArray<Uint8Array | null>;
  readonly slot0: DcPvr2UniformSlot0Data;
  readonly fogTable: Float32Array;
  readonly metrics: Gpu3dExecutionMetrics;
}

function dcDepthTestPass(func: number, incomingInvW: number, existingInvW: number): boolean {
  switch (func & 7) {
    case DC_DEPTH_FUNC.NEVER:
      return false;
    case DC_DEPTH_FUNC.LESS:
      return incomingInvW < existingInvW;
    case DC_DEPTH_FUNC.EQUAL:
      return Math.abs(incomingInvW - existingInvW) <= 1e-6;
    case DC_DEPTH_FUNC.LEQUAL:
      return incomingInvW <= existingInvW + 1e-6;
    case DC_DEPTH_FUNC.GREATER:
      return incomingInvW > existingInvW;
    case DC_DEPTH_FUNC.NOTEQUAL:
      return Math.abs(incomingInvW - existingInvW) > 1e-6;
    case DC_DEPTH_FUNC.GEQUAL:
      return incomingInvW >= existingInvW - 1e-6;
    case DC_DEPTH_FUNC.ALWAYS:
    default:
      return true;
  }
}

function dcEvalBlendFactor(
  mode: number,
  isSrc: boolean,
  src: readonly [number, number, number, number],
  dst: readonly [number, number, number, number],
): [number, number, number, number] {
  switch (mode & 7) {
    case DC_BLEND_FACTOR.ZERO:
      return [0, 0, 0, 0];
    case DC_BLEND_FACTOR.ONE:
      return [1, 1, 1, 1];
    case DC_BLEND_FACTOR.OTHER_COLOR: {
      const o = isSrc ? dst : src;
      return [o[0], o[1], o[2], o[3]];
    }
    case DC_BLEND_FACTOR.INV_OTHER_COLOR: {
      const o = isSrc ? dst : src;
      return [1 - o[0], 1 - o[1], 1 - o[2], 1 - o[3]];
    }
    case DC_BLEND_FACTOR.SRC_ALPHA:
      return [src[3], src[3], src[3], src[3]];
    case DC_BLEND_FACTOR.INV_SRC_ALPHA:
      return [1 - src[3], 1 - src[3], 1 - src[3], 1 - src[3]];
    case DC_BLEND_FACTOR.DST_ALPHA:
      return [dst[3], dst[3], dst[3], dst[3]];
    case DC_BLEND_FACTOR.INV_DST_ALPHA:
    default:
      return [1 - dst[3], 1 - dst[3], 1 - dst[3], 1 - dst[3]];
  }
}

function dcWrapUvAxisCpu(coord: number, clampEn: boolean, flipEn: boolean): number {
  if (clampEn) {
    return Math.max(0, Math.min(1, coord));
  }
  const f = Math.floor(coord);
  const frac = coord - f;
  if (flipEn && (f & 1) !== 0) {
    return 1 - frac;
  }
  return frac;
}

/**
 * Deterministic CPU reference rasterizer for `SHADER_DC_PVR2` (`ShaderPipelineId.DcPvr2 = 5`):
 * - Supports full WebGPU-equivalent per-pixel OIT back-to-front depth-sorted translucency
 *   (`allowOit = true`) AND submission-order WebGL2 approximate fallback (`allowOit = false`)
 * - 2-Volume Modifier Volume shadow darkening (`list_type 1/3`, `FirstPolygonInclude` /
 *   `LastPolygonExclude` / parity, `shadow_affected` bit 13, `shadow_scale`)
 * - Reverse-Z (`1/w`) depth functions `0..7` (`clear_depth = 0.0`, default `GEQUAL`)
 * - Punch-through alpha test (`list_type = 4`), `tex_env_mode 0..3`, `DC_TEX_FLAG`
 *   (`CLAMP/FLIP/BILINEAR/IGNORE_TEX_ALPHA`), `offset_color.rgb`, 128-entry hardware fog table
 *   & vertex fog, `1x-4x` internal scaling, and 8 Virtual RTTs.
 */
export function executeDcPvr2CpuReference(
  cmdBytes: Uint8Array,
  internalScale: 1 | 2 | 3 | 4 = 1,
  allowOit = true,
): CpuReferenceDcPvr2Result {
  const t0 = performance.now();
  const scale = (Math.max(1, Math.min(4, internalScale | 0)) as 1 | 2 | 3 | 4);
  const disp = detectDcDisplayDimensions(cmdBytes);
  const width = disp.width * scale;
  const height = disp.height * scale;
  const pixelCount = width * height;

  const pixels = new Uint8Array(pixelCount * 4);
  const depthBuf = new Float32Array(pixelCount); // Reverse-Z 1/w cleared to 0.0
  const mvMask = new Uint8Array(pixelCount); // bit0=vol0, bit1=vol1, bit2=exclude, bit3=opaqueShadowAffected

  interface DcOitFrag {
    r: number;
    g: number;
    b: number;
    a: number;
    invW: number;
    seq: number;
    srcMode: number;
    dstMode: number;
    shadowAffected: boolean;
  }
  const oitBuckets = new Map<number, DcOitFrag[]>();
  let oitSubmissionSeq = 0;

  const rttPool: Array<Uint8Array | null> = new Array(DC_VIRTUAL_RTT_POOL_SIZE).fill(null);
  const texCache = new TextureHashCache<{
    width: number;
    height: number;
    texFlags: number;
    rgba: Uint8Array;
  }>(512);

  let slot0 = createDefaultDcPvr2Slot0(scale, disp.width, disp.height);
  let fogTable = createDefaultDcPvr2FogTable();
  let activePipelineFlags = slot0.flagsExt[0];
  let activeTex: { width: number; height: number; texFlags: number; rgba: Uint8Array } | null =
    null;
  let verticesF32 = new Float32Array(0);
  let vertexStrideFloats = 16;
  let indicesU16: Uint16Array | null = null;
  let indicesU32: Uint32Array | null = null;
  let viewport = { x: 0, y: 0, width, height };
  let scissor = { x: 0, y: 0, width, height };
  let activeRenderTargetId = 0;
  let activeTargetPixels: Uint8Array = pixels;

  let commandCount = 0;
  let passCount = 0;
  let drawCalls = 0;
  let trianglesSubmitted = 0;
  let texturesUploaded = 0;
  let textureCacheHits = 0;
  let rttCaptures = 0;
  let rttBinds = 0;
  let oitAccumulated = false;
  let oitResolved = false;
  let modvolDrawn = false;
  let modifierVolumesApplied = false;

  const ensureRttBuffer = (rttIdx: number): Uint8Array => {
    let buf = rttPool[rttIdx];
    if (!buf) {
      buf = new Uint8Array(pixelCount * 4);
      rttPool[rttIdx] = buf;
    }
    return buf;
  };

  const sampleTex = (
    tex: { width: number; height: number; texFlags: number; rgba: Uint8Array },
    u: number,
    v: number,
    texFlags: number,
  ): [number, number, number, number] => {
    const clampU = (texFlags & DC_TEX_FLAG.CLAMP_U) !== 0;
    const clampV = (texFlags & DC_TEX_FLAG.CLAMP_V) !== 0;
    const flipU = (texFlags & DC_TEX_FLAG.FLIP_U) !== 0;
    const flipV = (texFlags & DC_TEX_FLAG.FLIP_V) !== 0;
    const bilinear = (texFlags & DC_TEX_FLAG.BILINEAR) !== 0;
    const ignoreAlpha = (texFlags & DC_TEX_FLAG.IGNORE_TEX_ALPHA) !== 0;
    const su = dcWrapUvAxisCpu(u, clampU, flipU);
    const sv = dcWrapUvAxisCpu(v, clampV, flipV);

    const readPx = (tx: number, ty: number): [number, number, number, number] => {
      const cx = Math.max(0, Math.min(tex.width - 1, tx));
      const cy = Math.max(0, Math.min(tex.height - 1, ty));
      const off = (cy * tex.width + cx) * 4;
      return [
        (tex.rgba[off] ?? 255) / 255,
        (tex.rgba[off + 1] ?? 255) / 255,
        (tex.rgba[off + 2] ?? 255) / 255,
        ignoreAlpha ? 1.0 : (tex.rgba[off + 3] ?? 255) / 255,
      ];
    };

    if (!bilinear || (tex.width === 1 && tex.height === 1)) {
      const tx = Math.min(tex.width - 1, Math.floor(su * tex.width));
      const ty = Math.min(tex.height - 1, Math.floor(sv * tex.height));
      return readPx(tx, ty);
    }

    const fx = su * tex.width - 0.5;
    const fy = sv * tex.height - 0.5;
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const txFrac = fx - x0;
    const tyFrac = fy - y0;
    const wrapIdx = (idx: number, size: number, cl: boolean): number => {
      if (cl) return Math.max(0, Math.min(size - 1, idx));
      return ((idx % size) + size) % size;
    };
    const c00 = readPx(wrapIdx(x0, tex.width, clampU), wrapIdx(y0, tex.height, clampV));
    const c10 = readPx(wrapIdx(x0 + 1, tex.width, clampU), wrapIdx(y0, tex.height, clampV));
    const c01 = readPx(wrapIdx(x0, tex.width, clampU), wrapIdx(y0 + 1, tex.height, clampV));
    const c11 = readPx(wrapIdx(x0 + 1, tex.width, clampU), wrapIdx(y0 + 1, tex.height, clampV));
    const out: [number, number, number, number] = [0, 0, 0, 0];
    for (let ch = 0; ch < 4; ch++) {
      const top = c00[ch]! + (c10[ch]! - c00[ch]!) * txFrac;
      const bot = c01[ch]! + (c11[ch]! - c01[ch]!) * txFrac;
      out[ch] = top + (bot - top) * tyFrac;
    }
    return out;
  };

  const resolveOitAndShadows = (targetBuf: Uint8Array): void => {
    const modvolOn = (slot0.flagsExt[3] & DC_DISPLAY_CTRL_FLAG.MODIFIER_VOLUMES) !== 0;
    const shadowScale = Math.max(0, Math.min(1, slot0.pvrParams[3]));

    if (modvolOn && modvolDrawn) {
      for (let pidx = 0; pidx < pixelCount; pidx++) {
        const mask = mvMask[pidx]!;
        const inShadow = (mask & 3) !== 0 && (mask & 4) === 0;
        const opaqueAffected = (mask & 8) !== 0;
        if (inShadow && opaqueAffected) {
          const off = pidx * 4;
          targetBuf[off] = Math.round(targetBuf[off]! * shadowScale);
          targetBuf[off + 1] = Math.round(targetBuf[off + 1]! * shadowScale);
          targetBuf[off + 2] = Math.round(targetBuf[off + 2]! * shadowScale);
          modifierVolumesApplied = true;
        }
      }
    }

    if (oitBuckets.size > 0) {
      for (const [pidx, frags] of oitBuckets.entries()) {
        // Sort ascending by z_norm: smaller = farther (drawn first), larger = nearer (drawn last);
        // tie-break equal-depth fragments in original submission order (oldest -> newest).
        frags.sort((a, b) => a.invW - b.invW || a.seq - b.seq);
        const mask = mvMask[pidx]!;
        const inShadow = modvolOn && (mask & 3) !== 0 && (mask & 4) === 0;
        const off = pidx * 4;
        let dst: [number, number, number, number] = [
          targetBuf[off]! / 255,
          targetBuf[off + 1]! / 255,
          targetBuf[off + 2]! / 255,
          targetBuf[off + 3]! / 255,
        ];
        for (const f of frags) {
          let sr = f.r;
          let sg = f.g;
          let sb = f.b;
          if (inShadow && f.shadowAffected) {
            sr *= shadowScale;
            sg *= shadowScale;
            sb *= shadowScale;
            modifierVolumesApplied = true;
          }
          const src: [number, number, number, number] = [sr, sg, sb, f.a];
          const sf = dcEvalBlendFactor(f.srcMode, true, src, dst);
          const df = dcEvalBlendFactor(f.dstMode, false, src, dst);
          dst = [
            Math.max(0, Math.min(1, src[0] * sf[0] + dst[0] * df[0])),
            Math.max(0, Math.min(1, src[1] * sf[1] + dst[1] * df[1])),
            Math.max(0, Math.min(1, src[2] * sf[2] + dst[2] * df[2])),
            Math.max(0, Math.min(1, src[3] * sf[3] + dst[3] * df[3])),
          ];
        }
        targetBuf[off] = Math.round(dst[0] * 255);
        targetBuf[off + 1] = Math.round(dst[1] * 255);
        targetBuf[off + 2] = Math.round(dst[2] * 255);
        targetBuf[off + 3] = Math.round(dst[3] * 255);
      }
      oitResolved = true;
    }

    oitBuckets.clear();
    mvMask.fill(0);
    oitAccumulated = false;
    modvolDrawn = false;
  };

  const rasterizeTri = (i0: number, i1: number, i2: number): void => {
    const readV = (idx: number) => {
      const base = idx * vertexStrideFloats;
      if (base + 15 >= verticesF32.length) return null;
      const ndcX = verticesF32[base]!;
      const ndcY = verticesF32[base + 1]!;
      const invW = Math.max(0, Math.min(1, verticesF32[base + 2]!));
      const perspInvW = Math.max(1e-6, verticesF32[base + 3]!);
      return {
        sx: viewport.x + (ndcX * 0.5 + 0.5) * viewport.width,
        sy: viewport.y + (0.5 - ndcY * 0.5) * viewport.height,
        invW,
        perspInvW,
        r: verticesF32[base + 4]!,
        g: verticesF32[base + 5]!,
        b: verticesF32[base + 6]!,
        a: verticesF32[base + 7]!,
        or: verticesF32[base + 8]!,
        og: verticesF32[base + 9]!,
        ob: verticesF32[base + 10]!,
        oa: verticesF32[base + 11]!,
        u: verticesF32[base + 12]!,
        v: verticesF32[base + 13]!,
        texEnv: verticesF32[base + 14]!,
        ptAlphaRef: verticesF32[base + 15]!,
      };
    };

    const v0 = readV(i0);
    const v1 = readV(i1);
    const v2 = readV(i2);
    if (!v0 || !v1 || !v2) return;

    const area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
    if (Math.abs(area) < 1e-5) return;

    const listFlags = slot0.flagsExt[0] >>> 0;
    const texFlags = (slot0.flagsExt[1] | (activeTex?.texFlags ?? 0)) >>> 0;
    const displayCtrl = slot0.flagsExt[3] >>> 0;
    const listType = listFlags & 7;
    const depthWrite = (listFlags & DC_PIPELINE_FLAG.DEPTH_WRITE) !== 0;
    const depthFunc = (listFlags >>> DC_PIPELINE_FLAG.DEPTH_FUNC_SHIFT) & 7;
    const useAlpha = (listFlags & DC_PIPELINE_FLAG.USE_ALPHA) !== 0;
    const textured = (listFlags & DC_PIPELINE_FLAG.TEXTURED) !== 0;
    const offsetEn = (listFlags & DC_PIPELINE_FLAG.OFFSET_COLOR) !== 0;
    const fogMode = (listFlags >>> DC_PIPELINE_FLAG.FOG_MODE_SHIFT) & 3;
    const oitPreferred = (listFlags & DC_PIPELINE_FLAG.OIT_PREFERRED) !== 0;
    const shadowAffected = (listFlags & DC_PIPELINE_FLAG.SHADOW_AFFECTED) !== 0;
    const cullMode = (listFlags >>> DC_PIPELINE_FLAG.CULL_MODE_SHIFT) & 3;

    // Screen-space Y grows downward: area > 0 corresponds to CW winding, area < 0 to CCW winding
    if (cullMode === DC_CULL_MODE.CULL_CCW && area < 0) return;
    if (cullMode === DC_CULL_MODE.CULL_CW && area > 0) return;

    const isModVol = listType === DC_LIST_TYPE.OPAQUE_MV || listType === DC_LIST_TYPE.TRANSLUCENT_MV;
    const isTranslucent = listType === DC_LIST_TYPE.TRANSLUCENT;
    const isPunchThrough = listType === DC_LIST_TYPE.PUNCH_THROUGH;
    const useOit =
      allowOit &&
      isTranslucent &&
      oitPreferred &&
      (displayCtrl & DC_DISPLAY_CTRL_FLAG.OIT_ENABLED) !== 0;
    const modvolOn = (displayCtrl & DC_DISPLAY_CTRL_FLAG.MODIFIER_VOLUMES) !== 0;
    if (isModVol && !modvolOn) return;

    const invArea = 1 / area;
    const minX = Math.max(scissor.x, Math.floor(Math.min(v0.sx, v1.sx, v2.sx)));
    const maxX = Math.min(scissor.x + scissor.width - 1, Math.ceil(Math.max(v0.sx, v1.sx, v2.sx)));
    const minY = Math.max(scissor.y, Math.floor(Math.min(v0.sy, v1.sy, v2.sy)));
    const maxY = Math.min(scissor.y + scissor.height - 1, Math.ceil(Math.max(v0.sy, v1.sy, v2.sy)));

    for (let py = minY; py <= maxY; py++) {
      if (py < 0 || py >= height) continue;
      for (let px = minX; px <= maxX; px++) {
        if (px < 0 || px >= width) continue;
        const cx = px + 0.5;
        const cy = py + 0.5;
        const b0 = ((v1.sx - cx) * (v2.sy - cy) - (v2.sx - cx) * (v1.sy - cy)) * invArea;
        const b1 = ((v2.sx - cx) * (v0.sy - cy) - (v0.sx - cx) * (v2.sy - cy)) * invArea;
        const b2 = 1 - b0 - b1;
        if (b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4) continue;

        // Perspective-correct interpolation using invW = 1/w_clip; evaluate linear screen-space
        // z_norm in relative plane-equation form so coplanar primitives never suffer +/-1 ULP flips.
        const iw = b0 * v0.perspInvW + b1 * v1.perspInvW + b2 * v2.perspInvW;
        const w0 = iw > 1e-7 ? (b0 * v0.perspInvW) / iw : b0;
        const w1 = iw > 1e-7 ? (b1 * v1.perspInvW) / iw : b1;
        const w2 = iw > 1e-7 ? (b2 * v2.perspInvW) / iw : b2;
        const fragInvW = Math.max(
          0,
          Math.min(1, v0.invW + b1 * (v1.invW - v0.invW) + b2 * (v2.invW - v0.invW)),
        );
        const pidx = py * width + px;

        if (!dcDepthTestPass(depthFunc, fragInvW, depthBuf[pidx]!)) continue;

        if (isModVol) {
          modvolDrawn = true;
          const volBit = listType === DC_LIST_TYPE.TRANSLUCENT_MV ? 2 : 1;
          const mvTag = w0 * v0.oa + w1 * v1.oa + w2 * v2.oa;
          if (mvTag >= 1.5) {
            mvMask[pidx] = (mvMask[pidx]! | 4) & 0xff;
          } else if (mvTag >= 0.5) {
            mvMask[pidx] = (mvMask[pidx]! | volBit) & 0xff;
          } else {
            mvMask[pidx] = (mvMask[pidx]! ^ volBit) & 0xff;
          }
          continue;
        }

        const baseR = w0 * v0.r + w1 * v1.r + w2 * v2.r;
        const baseG = w0 * v0.g + w1 * v1.g + w2 * v2.g;
        const baseB = w0 * v0.b + w1 * v1.b + w2 * v2.b;
        const baseA = useAlpha ? w0 * v0.a + w1 * v1.a + w2 * v2.a : 1.0;

        let r = baseR;
        let g = baseG;
        let b = baseB;
        let a = baseA;

        if (textured) {
          const u = w0 * v0.u + w1 * v1.u + w2 * v2.u;
          const v = w0 * v0.v + w1 * v1.v + w2 * v2.v;
          const tex: [number, number, number, number] = activeTex
            ? sampleTex(activeTex, u, v, texFlags)
            : [1, 1, 1, 1];
          const envMode = Math.max(0, Math.floor(w0 * v0.texEnv + w1 * v1.texEnv + w2 * v2.texEnv + 0.5)) & 3;
          if (envMode === DC_TEX_ENV_MODE.DECAL) {
            r = tex[0];
            g = tex[1];
            b = tex[2];
            a = tex[3];
          } else if (envMode === DC_TEX_ENV_MODE.MODULATE) {
            r = tex[0] * baseR;
            g = tex[1] * baseG;
            b = tex[2] * baseB;
            a = tex[3];
          } else if (envMode === DC_TEX_ENV_MODE.DECAL_ALPHA) {
            const ta = tex[3];
            r = baseR * (1 - ta) + tex[0] * ta;
            g = baseG * (1 - ta) + tex[1] * ta;
            b = baseB * (1 - ta) + tex[2] * ta;
            a = baseA;
          } else {
            r = tex[0] * baseR;
            g = tex[1] * baseG;
            b = tex[2] * baseB;
            a = tex[3] * baseA;
          }
        }

        if (offsetEn) {
          r = Math.min(1, r + (w0 * v0.or + w1 * v1.or + w2 * v2.or));
          g = Math.min(1, g + (w0 * v0.og + w1 * v1.og + w2 * v2.og));
          b = Math.min(1, b + (w0 * v0.ob + w1 * v1.ob + w2 * v2.ob));
        }

        if (fogMode === DC_FOG_MODE.TABLE || fogMode === DC_FOG_MODE.TABLE2) {
          const fogA = evalDcPvr2TableFog(
            fragInvW,
            fogTable,
            slot0.fogParams[0],
            slot0.fogParams[1],
            slot0.fogParams[2],
          );
          r = r * (1 - fogA) + slot0.fogColor[0] * fogA;
          g = g * (1 - fogA) + slot0.fogColor[1] * fogA;
          b = b * (1 - fogA) + slot0.fogColor[2] * fogA;
          if (fogMode === DC_FOG_MODE.TABLE2) {
            a = fogA;
          }
        } else if (fogMode === DC_FOG_MODE.VERTEX) {
          const rawFog = w0 * v0.oa + w1 * v1.oa + w2 * v2.oa;
          const fogA = Math.max(slot0.fogParams[1], Math.min(slot0.fogParams[2], rawFog));
          r = r * (1 - fogA) + slot0.fogVertexColor[0] * fogA;
          g = g * (1 - fogA) + slot0.fogVertexColor[1] * fogA;
          b = b * (1 - fogA) + slot0.fogVertexColor[2] * fogA;
        }

        r = Math.max(0, Math.min(1, r));
        g = Math.max(0, Math.min(1, g));
        b = Math.max(0, Math.min(1, b));
        a = Math.max(0, Math.min(1, a));

        if (isPunchThrough) {
          const vPt = w0 * v0.ptAlphaRef + w1 * v1.ptAlphaRef + w2 * v2.ptAlphaRef;
          const ptRef = vPt > 0 ? vPt : slot0.pvrParams[2];
          if (a < ptRef) continue;
        }

        if (useOit) {
          oitAccumulated = true;
          let list = oitBuckets.get(pidx);
          if (!list) {
            list = [];
            oitBuckets.set(pidx, list);
          }
          if (list.length < 16) {
            list.push({
              r,
              g,
              b,
              a,
              invW: fragInvW,
              seq: oitSubmissionSeq++,
              srcMode: slot0.blendModes[0] & 7,
              dstMode: slot0.blendModes[1] & 7,
              shadowAffected,
            });
          }
          continue;
        }

        const off = pidx * 4;
        if (isTranslucent) {
          const dst: [number, number, number, number] = [
            activeTargetPixels[off]! / 255,
            activeTargetPixels[off + 1]! / 255,
            activeTargetPixels[off + 2]! / 255,
            activeTargetPixels[off + 3]! / 255,
          ];
          const src: [number, number, number, number] = [r, g, b, a];
          const sf = dcEvalBlendFactor(slot0.blendModes[0] & 7, true, src, dst);
          const df = dcEvalBlendFactor(slot0.blendModes[1] & 7, false, src, dst);
          activeTargetPixels[off] = Math.round(Math.max(0, Math.min(1, src[0] * sf[0] + dst[0] * df[0])) * 255);
          activeTargetPixels[off + 1] = Math.round(Math.max(0, Math.min(1, src[1] * sf[1] + dst[1] * df[1])) * 255);
          activeTargetPixels[off + 2] = Math.round(Math.max(0, Math.min(1, src[2] * sf[2] + dst[2] * df[2])) * 255);
          activeTargetPixels[off + 3] = Math.round(Math.max(0, Math.min(1, src[3] * sf[3] + dst[3] * df[3])) * 255);
          if (depthWrite) depthBuf[pidx] = fragInvW;
        } else {
          const outA = listType === DC_LIST_TYPE.OPAQUE ? 1.0 : a;
          activeTargetPixels[off] = Math.round(r * 255);
          activeTargetPixels[off + 1] = Math.round(g * 255);
          activeTargetPixels[off + 2] = Math.round(b * 255);
          activeTargetPixels[off + 3] = Math.round(outA * 255);
          if (depthWrite) depthBuf[pidx] = fragInvW;
          if (shadowAffected) {
            mvMask[pidx] = (mvMask[pidx]! | 8) & 0xff;
          } else {
            mvMask[pidx] = (mvMask[pidx]! & ~8) & 0xff;
          }
        }
      }
    }
  };

  for (const cmd of iterateGpuCommands(cmdBytes)) {
    commandCount++;
    switch (cmd.opcode) {
      case GpuCommandOpcode.BeginPass: {
        if (oitAccumulated || modvolDrawn) {
          resolveOitAndShadows(activeTargetPixels);
        }
        passCount++;
        activeRenderTargetId = cmd.renderTargetId;
        activeTargetPixels =
          cmd.renderTargetId >= 1 && cmd.renderTargetId <= DC_VIRTUAL_RTT_POOL_SIZE
            ? ensureRttBuffer(cmd.renderTargetId - 1)
            : pixels;
        if ((cmd.clearFlags & 1) !== 0) {
          const r = cmd.clearRgba & 0xff;
          const g = (cmd.clearRgba >>> 8) & 0xff;
          const b = (cmd.clearRgba >>> 16) & 0xff;
          const a = (cmd.clearRgba >>> 24) & 0xff;
          for (let i = 0; i < activeTargetPixels.length; i += 4) {
            activeTargetPixels[i] = r;
            activeTargetPixels[i + 1] = g;
            activeTargetPixels[i + 2] = b;
            activeTargetPixels[i + 3] = a;
          }
          mvMask.fill(0);
          oitBuckets.clear();
        }
        if ((cmd.clearFlags & 2) !== 0) {
          depthBuf.fill(cmd.clearDepth);
        }
        break;
      }
      case GpuCommandOpcode.EndPass: {
        if (oitAccumulated || modvolDrawn) {
          resolveOitAndShadows(activeTargetPixels);
        }
        break;
      }
      case GpuCommandOpcode.BindPipeline: {
        activePipelineFlags = cmd.flags & 0xffff;
        slot0.flagsExt[0] = activePipelineFlags;
        break;
      }
      case GpuCommandOpcode.SetViewport:
        viewport = {
          x: Math.round(cmd.x * scale),
          y: Math.round(cmd.y * scale),
          width: Math.max(1, Math.round(cmd.width * scale)),
          height: Math.max(1, Math.round(cmd.height * scale)),
        };
        break;
      case GpuCommandOpcode.SetScissor:
        scissor = {
          x: Math.round(cmd.x * scale),
          y: Math.round(cmd.y * scale),
          width: Math.round(cmd.width * scale),
          height: Math.round(cmd.height * scale),
        };
        break;
      case GpuCommandOpcode.UploadTexture: {
        const existing = texCache.get(cmd.contentHash);
        if (existing) {
          textureCacheHits++;
        } else {
          texturesUploaded++;
          texCache.set(cmd.contentHash, {
            width: Math.max(1, cmd.width),
            height: Math.max(1, cmd.height),
            texFlags: cmd.texFlags,
            rgba: new Uint8Array(cmd.data),
          });
        }
        break;
      }
      case GpuCommandOpcode.BindTexture:
        activeTex = texCache.get(cmd.contentHash) ?? null;
        break;
      case GpuCommandOpcode.SetUniforms:
        if (cmd.slot === 0 && cmd.data.byteLength >= DC_PVR2_UNIFORM_SLOT0_BYTES) {
          slot0 = unpackDcPvr2UniformSlot0(cmd.data);
          slot0.fogParams[3] = scale;
          if (slot0.flagsExt[0] === 0 && activePipelineFlags !== 0) {
            slot0.flagsExt[0] = activePipelineFlags;
          } else {
            activePipelineFlags = slot0.flagsExt[0] & 0xffff;
          }
        } else if (cmd.slot === 1 && cmd.data.byteLength >= DC_PVR2_UNIFORM_SLOT1_BYTES) {
          fogTable = unpackDcPvr2FogTable(cmd.data);
        }
        break;
      case GpuCommandOpcode.UploadVertices: {
        vertexStrideFloats = Math.max(16, Math.floor(cmd.strideBytes / 4));
        const aligned = new Uint8Array(cmd.data.byteLength);
        aligned.set(cmd.data);
        verticesF32 = new Float32Array(aligned.buffer, 0, Math.floor(aligned.byteLength / 4));
        break;
      }
      case GpuCommandOpcode.UploadIndices: {
        const aligned = new Uint8Array(cmd.data.byteLength);
        aligned.set(cmd.data);
        if (cmd.indexFormat === GpuIndexFormat.Uint32) {
          indicesU32 = new Uint32Array(aligned.buffer, 0, cmd.indexCount);
          indicesU16 = null;
        } else {
          indicesU16 = new Uint16Array(aligned.buffer, 0, cmd.indexCount);
          indicesU32 = null;
        }
        break;
      }
      case GpuCommandOpcode.DrawArrays: {
        drawCalls++;
        trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
        if (cmd.topology === GpuPrimitiveTopology.TriangleList) {
          for (let i = 0; i + 2 < cmd.vertexCount; i += 3) {
            rasterizeTri(cmd.firstVertex + i, cmd.firstVertex + i + 1, cmd.firstVertex + i + 2);
          }
        } else if (cmd.topology === GpuPrimitiveTopology.TriangleStrip) {
          for (let i = 0; i + 2 < cmd.vertexCount; i++) {
            if ((i & 1) === 0) {
              rasterizeTri(cmd.firstVertex + i, cmd.firstVertex + i + 1, cmd.firstVertex + i + 2);
            } else {
              rasterizeTri(cmd.firstVertex + i + 1, cmd.firstVertex + i, cmd.firstVertex + i + 2);
            }
          }
        }
        break;
      }
      case GpuCommandOpcode.DrawIndexed: {
        drawCalls++;
        trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
        const getIdx = (pos: number): number =>
          (indicesU32 ? (indicesU32[pos] ?? 0) : (indicesU16?.[pos] ?? 0)) + cmd.baseVertex;
        if (cmd.topology === GpuPrimitiveTopology.TriangleList) {
          for (let i = 0; i + 2 < cmd.indexCount; i += 3) {
            rasterizeTri(
              getIdx(cmd.firstIndex + i),
              getIdx(cmd.firstIndex + i + 1),
              getIdx(cmd.firstIndex + i + 2),
            );
          }
        } else if (cmd.topology === GpuPrimitiveTopology.TriangleStrip) {
          for (let i = 0; i + 2 < cmd.indexCount; i++) {
            const a = getIdx(cmd.firstIndex + i);
            const b = getIdx(cmd.firstIndex + i + 1);
            const c = getIdx(cmd.firstIndex + i + 2);
            if ((i & 1) === 0) rasterizeTri(a, b, c);
            else rasterizeTri(b, a, c);
          }
        }
        break;
      }
      case GpuCommandOpcode.CaptureVirtualRtt: {
        if (oitAccumulated || modvolDrawn) {
          resolveOitAndShadows(activeTargetPixels);
        }
        rttCaptures++;
        const rttIdx = resolveDcRttSlotIndex(cmd.rttId);
        const srcBuf =
          activeRenderTargetId >= 1 && activeRenderTargetId <= DC_VIRTUAL_RTT_POOL_SIZE
            ? ensureRttBuffer(activeRenderTargetId - 1)
            : pixels;
        const dstBuf = ensureRttBuffer(rttIdx);
        if (dstBuf !== srcBuf) dstBuf.set(srcBuf);
        break;
      }
      case GpuCommandOpcode.BindVirtualRtt: {
        rttBinds++;
        const rttIdx = resolveDcRttSlotIndex(cmd.rttId);
        const captured = rttPool[rttIdx];
        if (captured) {
          activeTex = { width, height, texFlags: 0, rgba: captured };
        }
        break;
      }
      default:
        break;
    }
  }

  if (oitAccumulated || modvolDrawn) {
    resolveOitAndShadows(activeTargetPixels);
  }

  return {
    width,
    height,
    displayWidth: disp.width,
    displayHeight: disp.height,
    internalScale: scale,
    oitResolved,
    modifierVolumesApplied,
    pixels,
    rttPool,
    slot0,
    fogTable,
    metrics: {
      backend: allowOit ? "webgpu" : "webgl2",
      internalScale: scale,
      targetWidth: width,
      targetHeight: height,
      commandCount,
      passCount,
      drawCalls,
      trianglesSubmitted,
      texturesUploaded,
      textureCacheHits,
      textureCacheSize: texCache.size,
      rttCaptures,
      rttBinds,
      gpuMs: performance.now() - t0,
      oitResolved,
      modifierVolumesApplied,
    },
  };
}

// ============================================================================
// Phase 16: Sega Saturn VDP1/VDP2 (`ShaderPipelineId.SaturnVdp1 = 6`) Helpers
// ============================================================================

export interface SaturnVdp1BindFlagsOptions {
  blendMode?: 0 | 1 | 2 | 3 | 4;
  passKind?: 0 | 1 | 2;
  uniformFlags?: number;
}

export function packSaturnVdp1BindFlags(opts: SaturnVdp1BindFlagsOptions): number {
  const blend = (opts.blendMode ?? SATURN_BLEND_MODE.OPAQUE) & 7;
  const passKind = (opts.passKind ?? SATURN_PASS_KIND.VDP1_RTT) & 3;
  const uFlags = (opts.uniformFlags ?? 0) & 0x0f;
  return (
    (blend |
      (passKind << SATURN_PIPELINE_FLAG.PASS_KIND_SHIFT) |
      (uFlags << SATURN_PIPELINE_FLAG.UNIFORM_FLAGS_SHIFT)) &
    0xffff
  );
}

export function unpackSaturnVdp1BindFlags(flags: number): Required<SaturnVdp1BindFlagsOptions> {
  const f = flags & 0xffff;
  return {
    blendMode: (Math.min(4, f & 7) as 0 | 1 | 2 | 3 | 4),
    passKind: (Math.min(2, (f >>> SATURN_PIPELINE_FLAG.PASS_KIND_SHIFT) & 3) as 0 | 1 | 2),
    uniformFlags: (f >>> SATURN_PIPELINE_FLAG.UNIFORM_FLAGS_SHIFT) & 0x0f,
  };
}

export interface SaturnVdp1UniformSlot0Data {
  viewportParams: [number, number, number, number]; // [base_w, base_h, internal_scale, mesh_smooth_alpha]
  clipRect: [number, number, number, number]; // [clip_x0, clip_y0, clip_x1, clip_y1]
  colorOffset: [number, number, number, number]; // [off_r, off_g, off_b, cc_ratio]
  flagsExt: [number, number, number, number]; // [pass_kind, blend_mode, flags, priority_level]
}

export function createDefaultSaturnVdp1Slot0(
  internalScale: 1 | 2 | 3 | 4 = 1,
  baseWidth = SATURN_VDP1_BASE_WIDTH,
  baseHeight = SATURN_VDP1_BASE_HEIGHT,
): SaturnVdp1UniformSlot0Data {
  return {
    viewportParams: [baseWidth, baseHeight, internalScale, 0.0],
    clipRect: [-1.0, -1.0, 4096.0, 4096.0],
    colorOffset: [0.0, 0.0, 0.0, 1.0],
    flagsExt: [SATURN_PASS_KIND.VDP1_RTT, SATURN_BLEND_MODE.OPAQUE, 0, 0],
  };
}

export function packSaturnVdp1UniformSlot0(
  slot0: SaturnVdp1UniformSlot0Data,
  out = new Uint8Array(SATURN_VDP1_UNIFORM_SLOT0_BYTES),
): Uint8Array {
  const view = new DataView(out.buffer, out.byteOffset, SATURN_VDP1_UNIFORM_SLOT0_BYTES);
  const writeF4 = (off: number, v: readonly [number, number, number, number]): void => {
    view.setFloat32(off, v[0], true);
    view.setFloat32(off + 4, v[1], true);
    view.setFloat32(off + 8, v[2], true);
    view.setFloat32(off + 12, v[3], true);
  };
  const writeU4 = (off: number, v: readonly [number, number, number, number]): void => {
    view.setUint32(off, v[0] >>> 0, true);
    view.setUint32(off + 4, v[1] >>> 0, true);
    view.setUint32(off + 8, v[2] >>> 0, true);
    view.setUint32(off + 12, v[3] >>> 0, true);
  };
  writeF4(0, slot0.viewportParams);
  writeF4(16, slot0.clipRect);
  writeF4(32, slot0.colorOffset);
  writeU4(48, slot0.flagsExt);
  return out;
}

export function unpackSaturnVdp1UniformSlot0(bytes: Uint8Array): SaturnVdp1UniformSlot0Data {
  if (bytes.byteLength < SATURN_VDP1_UNIFORM_SLOT0_BYTES) {
    return createDefaultSaturnVdp1Slot0();
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, SATURN_VDP1_UNIFORM_SLOT0_BYTES);
  const readF4 = (off: number): [number, number, number, number] => [
    view.getFloat32(off, true),
    view.getFloat32(off + 4, true),
    view.getFloat32(off + 8, true),
    view.getFloat32(off + 12, true),
  ];
  const readU4 = (off: number): [number, number, number, number] => [
    view.getUint32(off, true),
    view.getUint32(off + 4, true),
    view.getUint32(off + 8, true),
    view.getUint32(off + 12, true),
  ];
  return {
    viewportParams: readF4(0),
    clipRect: readF4(16),
    colorOffset: readF4(32),
    flagsExt: readU4(48),
  };
}

/** Maps Saturn Virtual RTT `render_target_id` (`1..=4`) cleanly into 0-based pool index (`0..=3`). */
export function resolveSaturnRttSlotIndex(rttId: number): number {
  if (rttId >= 1 && rttId <= SATURN_VIRTUAL_RTT_POOL_SIZE) {
    return rttId - 1;
  }
  return Math.max(0, rttId % SATURN_VIRTUAL_RTT_POOL_SIZE);
}

/**
 * Probes a `WGP1` `SHADER_SATURN_VDP1` stream for its active 1x display dimensions
 * (`viewport_params[0..1]`), defaulting cleanly to `320x224`.
 */
export function detectSaturnDisplayDimensions(
  bytes: Uint8Array,
): { readonly width: number; readonly height: number } {
  for (const cmd of iterateGpuCommands(bytes)) {
    if (
      cmd.opcode === GpuCommandOpcode.SetUniforms &&
      cmd.slot === 0 &&
      cmd.data.byteLength >= SATURN_VDP1_UNIFORM_SLOT0_BYTES
    ) {
      const s0 = unpackSaturnVdp1UniformSlot0(cmd.data);
      const w = Math.round(s0.viewportParams[0]);
      const h = Math.round(s0.viewportParams[1]);
      if (
        w >= SATURN_VDP1_MIN_WIDTH &&
        w <= SATURN_VDP1_MAX_WIDTH &&
        h >= SATURN_VDP1_MIN_HEIGHT &&
        h <= SATURN_VDP1_MAX_HEIGHT
      ) {
        return { width: w, height: h };
      }
    }
  }
  return { width: SATURN_VDP1_BASE_WIDTH, height: SATURN_VDP1_BASE_HEIGHT };
}

export interface CpuReferenceSaturnVdp1Result {
  readonly width: number;
  readonly height: number;
  readonly displayWidth: number;
  readonly displayHeight: number;
  readonly internalScale: 1 | 2 | 3 | 4;
  readonly pixels: Uint8Array;
  readonly rttPool: ReadonlyArray<Uint8Array | null>;
  readonly slot0: SaturnVdp1UniformSlot0Data;
  readonly metrics: Gpu3dExecutionMetrics;
}

/**
 * Deterministic CPU reference rasterizer for `SHADER_SATURN_VDP1` (`ShaderPipelineId.SaturnVdp1 = 6`):
 * - Locked 48-byte vertex layout (`pos`, `uv_tex`, `gouraud_color`) & 64-byte Slot-0 uniform
 * - Distorted-quad projective UV recovery (`uv = uv_q / max(q_persp, 1e-6)`)
 * - System/user clipping windows (`clip_inside` / `clip_outside` in base pixels)
 * - Mesh transparency (authentic checkerboard dither vs smooth 50% alpha toggle)
 * - Half-luminance, half-transparent, textured Gouraud signed tint, shadow sprites, VDP2 color offset,
 *   ratio/additive/shadow blending, 1x-4x internal resolution scaling, and Virtual RTT `rt=1 -> rt=0`.
 */
export function executeSaturnVdp1CpuReference(
  cmdBytes: Uint8Array,
  internalScale: 1 | 2 | 3 | 4 = 1,
): CpuReferenceSaturnVdp1Result {
  const t0 = performance.now();
  const scale = (Math.max(1, Math.min(4, internalScale | 0)) as 1 | 2 | 3 | 4);
  const disp = detectSaturnDisplayDimensions(cmdBytes);
  const width = disp.width * scale;
  const height = disp.height * scale;
  const pixelCount = width * height;

  const pixels = new Uint8Array(pixelCount * 4);
  const rttPool: Array<Uint8Array | null> = new Array(SATURN_VIRTUAL_RTT_POOL_SIZE).fill(null);
  const texCache = new TextureHashCache<{
    width: number;
    height: number;
    texFlags: number;
    rgba: Uint8Array;
  }>(512);

  let slot0 = createDefaultSaturnVdp1Slot0(scale, disp.width, disp.height);
  let activeTex: { width: number; height: number; texFlags: number; rgba: Uint8Array } | null = null;
  let verticesF32 = new Float32Array(0);
  let vertexStrideFloats = 12;
  let indicesU16: Uint16Array | null = null;
  let indicesU32: Uint32Array | null = null;
  let viewport = { x: 0, y: 0, width, height };
  let scissor = { x: 0, y: 0, width, height };
  let activeRenderTargetId = 0;
  let activeTargetPixels: Uint8Array = pixels;

  let commandCount = 0;
  let passCount = 0;
  let drawCalls = 0;
  let trianglesSubmitted = 0;
  let texturesUploaded = 0;
  let textureCacheHits = 0;
  let rttCaptures = 0;
  let rttBinds = 0;

  const ensureRttBuffer = (rttIdx: number): Uint8Array => {
    let buf = rttPool[rttIdx];
    if (!buf) {
      buf = new Uint8Array(pixelCount * 4);
      rttPool[rttIdx] = buf;
    }
    return buf;
  };

  const sampleNearestClamp = (
    tex: { width: number; height: number; rgba: Uint8Array },
    u: number,
    v: number,
  ): [number, number, number, number] => {
    const cu = Math.max(0, Math.min(0.999999, u));
    const cv = Math.max(0, Math.min(0.999999, v));
    const tx = Math.max(0, Math.min(tex.width - 1, Math.floor(cu * tex.width)));
    const ty = Math.max(0, Math.min(tex.height - 1, Math.floor(cv * tex.height)));
    const off = (ty * tex.width + tx) * 4;
    return [
      (tex.rgba[off] ?? 255) / 255,
      (tex.rgba[off + 1] ?? 255) / 255,
      (tex.rgba[off + 2] ?? 255) / 255,
      (tex.rgba[off + 3] ?? 255) / 255,
    ];
  };

  const shadeAndWritePixel = (
    px: number,
    py: number,
    uvQx: number,
    uvQy: number,
    qPersp: number,
    texMode: number,
    meshFlags: number,
    gr: number,
    gg: number,
    gb: number,
    ga: number,
  ): void => {
    const uScale = Math.max(1, slot0.viewportParams[2] || scale);
    const baseX = (px + 0.5) / uScale;
    const baseY = (py + 0.5) / uScale;
    const flags = slot0.flagsExt[2] >>> 0;
    const clipInside = (flags & SATURN_UNIFORM_FLAG.CLIP_INSIDE) !== 0;
    const clipOutside = (flags & SATURN_UNIFORM_FLAG.CLIP_OUTSIDE) !== 0;
    const inClip =
      baseX >= slot0.clipRect[0] &&
      baseY >= slot0.clipRect[1] &&
      baseX <= slot0.clipRect[2] &&
      baseY <= slot0.clipRect[3];
    if (clipInside && !inClip) return;
    if (clipOutside && inClip) return;

    const blendMode = slot0.flagsExt[1] >>> 0;
    const clamp01 = (x: number): number => (x <= 0 ? 0 : x >= 1 ? 1 : x);

    let r = clamp01(gr);
    let g = clamp01(gg);
    let b = clamp01(gb);
    let a = clamp01(ga);

    if (texMode !== SATURN_TEX_MODE.UNTEXTURED) {
      const safeQ = Math.max(qPersp, 1e-6);
      const u = uvQx / safeQ;
      const v = uvQy / safeQ;
      const sampled = activeTex
        ? sampleNearestClamp(activeTex, u, v)
        : [1, 1, 1, 1] as [number, number, number, number];
      if (sampled[3] < 0.01) return;
      r = sampled[0];
      g = sampled[1];
      b = sampled[2];
      a = sampled[3] * clamp01(ga);
    }

    const smoothMesh =
      (meshFlags & SATURN_MESH_FLAG.MESH_SMOOTH) !== 0 ||
      slot0.viewportParams[3] >= 0.5 ||
      (flags & SATURN_UNIFORM_FLAG.VDP1_MESH_SMOOTH) !== 0;

    if ((meshFlags & SATURN_MESH_FLAG.MESH_DITHER) !== 0) {
      if (smoothMesh) {
        a *= 0.5;
      } else if (((px + py) & 1) === 1) {
        return;
      }
    }

    if ((meshFlags & SATURN_MESH_FLAG.HALF_LUM) !== 0) {
      r *= 0.5;
      g *= 0.5;
      b *= 0.5;
    }

    if ((meshFlags & SATURN_MESH_FLAG.GOURAUD) !== 0 && texMode !== SATURN_TEX_MODE.UNTEXTURED) {
      r = clamp01(r + gr);
      g = clamp01(g + gg);
      b = clamp01(b + gb);
    }

    if ((meshFlags & SATURN_MESH_FLAG.HALF_TRANS) !== 0) {
      a *= 0.5;
    }

    if (blendMode === SATURN_BLEND_MODE.RATIO_ALPHA) {
      a *= clamp01(slot0.colorOffset[3]);
    }

    const isShadow =
      (meshFlags & SATURN_MESH_FLAG.SHADOW) !== 0 || blendMode === SATURN_BLEND_MODE.SHADOW;

    const off = (py * width + px) * 4;
    const dr = (activeTargetPixels[off] ?? 0) / 255;
    const dg = (activeTargetPixels[off + 1] ?? 0) / 255;
    const db = (activeTargetPixels[off + 2] ?? 0) / 255;
    const da = (activeTargetPixels[off + 3] ?? 0) / 255;

    let outR: number;
    let outG: number;
    let outB: number;
    let outA: number;

    if (isShadow) {
      outR = dr * 0.5;
      outG = dg * 0.5;
      outB = db * 0.5;
      outA = da;
    } else {
      r = clamp01(r + slot0.colorOffset[0]);
      g = clamp01(g + slot0.colorOffset[1]);
      b = clamp01(b + slot0.colorOffset[2]);
      if ((flags & SATURN_UNIFORM_FLAG.CRAM_SHADOW) !== 0) {
        r *= 0.5;
        g *= 0.5;
        b *= 0.5;
      }

      const useSmoothOpaqueBlend =
        blendMode === SATURN_BLEND_MODE.OPAQUE &&
        (smoothMesh && (meshFlags & SATURN_MESH_FLAG.MESH_DITHER) !== 0 ||
          (flags & SATURN_UNIFORM_FLAG.VDP1_MESH_SMOOTH) !== 0);

      if (blendMode === SATURN_BLEND_MODE.ADDITIVE) {
        outR = clamp01(r * a + dr);
        outG = clamp01(g * a + dg);
        outB = clamp01(b * a + db);
        outA = clamp01(a + da * (1 - a));
      } else if (
        blendMode === SATURN_BLEND_MODE.HALF_TRANS ||
        blendMode === SATURN_BLEND_MODE.RATIO_ALPHA ||
        useSmoothOpaqueBlend
      ) {
        outR = clamp01(r * a + dr * (1 - a));
        outG = clamp01(g * a + dg * (1 - a));
        outB = clamp01(b * a + db * (1 - a));
        outA = clamp01(a + da * (1 - a));
      } else {
        outR = r;
        outG = g;
        outB = b;
        outA = a;
      }
    }

    activeTargetPixels[off] = Math.round(clamp01(outR) * 255);
    activeTargetPixels[off + 1] = Math.round(clamp01(outG) * 255);
    activeTargetPixels[off + 2] = Math.round(clamp01(outB) * 255);
    activeTargetPixels[off + 3] = Math.round(clamp01(outA) * 255);
  };

  const readVertex = (idx: number) => {
    const base = idx * vertexStrideFloats;
    if (base + 11 >= verticesF32.length) return null;
    const ndcX = verticesF32[base]!;
    const ndcY = verticesF32[base + 1]!;
    return {
      sx: viewport.x + (ndcX * 0.5 + 0.5) * viewport.width,
      sy: viewport.y + (0.5 - ndcY * 0.5) * viewport.height,
      q: Math.max(verticesF32[base + 3]!, 1e-6),
      uvQx: verticesF32[base + 4]!,
      uvQy: verticesF32[base + 5]!,
      texMode: Math.max(0, Math.floor(verticesF32[base + 6]! + 0.5)) >>> 0,
      meshFlags: Math.max(0, Math.floor(verticesF32[base + 7]! + 0.5)) >>> 0,
      r: verticesF32[base + 8]!,
      g: verticesF32[base + 9]!,
      b: verticesF32[base + 10]!,
      a: verticesF32[base + 11]!,
    };
  };

  const rasterizeTri = (i0: number, i1: number, i2: number): void => {
    let v0 = readVertex(i0);
    let v1 = readVertex(i1);
    let v2 = readVertex(i2);
    if (!v0 || !v1 || !v2) return;

    let area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
    if (Math.abs(area) < 1e-5) return;
    if (area < 0) {
      const tmp = v1;
      v1 = v2;
      v2 = tmp;
      area = -area;
    }
    const invArea = 1 / area;
    const isTopLeft = (a: typeof v0, b: typeof v0): boolean =>
      b.sy < a.sy || (b.sy === a.sy && b.sx > a.sx);
    const tl0 = isTopLeft(v1, v2);
    const tl1 = isTopLeft(v2, v0);
    const tl2 = isTopLeft(v0, v1);

    const minX = Math.max(scissor.x, Math.floor(Math.min(v0.sx, v1.sx, v2.sx)));
    const maxX = Math.min(scissor.x + scissor.width - 1, Math.ceil(Math.max(v0.sx, v1.sx, v2.sx)));
    const minY = Math.max(scissor.y, Math.floor(Math.min(v0.sy, v1.sy, v2.sy)));
    const maxY = Math.min(scissor.y + scissor.height - 1, Math.ceil(Math.max(v0.sy, v1.sy, v2.sy)));

    for (let py = minY; py <= maxY; py++) {
      if (py < 0 || py >= height) continue;
      for (let px = minX; px <= maxX; px++) {
        if (px < 0 || px >= width) continue;
        const cx = px + 0.5;
        const cy = py + 0.5;
        // Bit-exact antisymmetric edge cross products + top-left fill convention
        // so shared quad diagonals are never double-blended or cracked.
        const e0 = (v1.sx - cx) * (v2.sy - cy) - (v1.sy - cy) * (v2.sx - cx);
        const e1 = (v2.sx - cx) * (v0.sy - cy) - (v2.sy - cy) * (v0.sx - cx);
        const e2 = (v0.sx - cx) * (v1.sy - cy) - (v0.sy - cy) * (v1.sx - cx);
        if (e0 < 0 || (e0 === 0 && !tl0)) continue;
        if (e1 < 0 || (e1 === 0 && !tl1)) continue;
        if (e2 < 0 || (e2 === 0 && !tl2)) continue;
        const w0 = e0 * invArea;
        const w1 = e1 * invArea;
        const w2 = e2 * invArea;

        const q = w0 * v0.q + w1 * v1.q + w2 * v2.q;
        const uvQx = w0 * v0.uvQx + w1 * v1.uvQx + w2 * v2.uvQx;
        const uvQy = w0 * v0.uvQy + w1 * v1.uvQy + w2 * v2.uvQy;
        const gr = w0 * v0.r + w1 * v1.r + w2 * v2.r;
        const gg = w0 * v0.g + w1 * v1.g + w2 * v2.g;
        const gb = w0 * v0.b + w1 * v1.b + w2 * v2.b;
        const ga = w0 * v0.a + w1 * v1.a + w2 * v2.a;

        shadeAndWritePixel(px, py, uvQx, uvQy, q, v0.texMode, v0.meshFlags, gr, gg, gb, ga);
      }
    }
  };

  const rasterizeLine = (i0: number, i1: number): void => {
    const v0 = readVertex(i0);
    const v1 = readVertex(i1);
    if (!v0 || !v1) return;
    const steps = Math.max(1, Math.ceil(Math.max(Math.abs(v1.sx - v0.sx), Math.abs(v1.sy - v0.sy))));
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const px = Math.floor(v0.sx + (v1.sx - v0.sx) * t);
      const py = Math.floor(v0.sy + (v1.sy - v0.sy) * t);
      if (
        px < scissor.x ||
        px >= scissor.x + scissor.width ||
        py < scissor.y ||
        py >= scissor.y + scissor.height ||
        px < 0 ||
        px >= width ||
        py < 0 ||
        py >= height
      ) {
        continue;
      }
      shadeAndWritePixel(
        px,
        py,
        v0.uvQx + (v1.uvQx - v0.uvQx) * t,
        v0.uvQy + (v1.uvQy - v0.uvQy) * t,
        v0.q + (v1.q - v0.q) * t,
        v0.texMode,
        v0.meshFlags,
        v0.r + (v1.r - v0.r) * t,
        v0.g + (v1.g - v0.g) * t,
        v0.b + (v1.b - v0.b) * t,
        v0.a + (v1.a - v0.a) * t,
      );
    }
  };

  for (const cmd of iterateGpuCommands(cmdBytes)) {
    commandCount++;
    switch (cmd.opcode) {
      case GpuCommandOpcode.BeginPass: {
        passCount++;
        activeRenderTargetId = cmd.renderTargetId;
        activeTargetPixels =
          cmd.renderTargetId >= 1 && cmd.renderTargetId <= SATURN_VIRTUAL_RTT_POOL_SIZE
            ? ensureRttBuffer(cmd.renderTargetId - 1)
            : pixels;
        if ((cmd.clearFlags & 1) !== 0) {
          const r = cmd.clearRgba & 0xff;
          const g = (cmd.clearRgba >>> 8) & 0xff;
          const b = (cmd.clearRgba >>> 16) & 0xff;
          const a = (cmd.clearRgba >>> 24) & 0xff;
          for (let i = 0; i < activeTargetPixels.length; i += 4) {
            activeTargetPixels[i] = r;
            activeTargetPixels[i + 1] = g;
            activeTargetPixels[i + 2] = b;
            activeTargetPixels[i + 3] = a;
          }
        }
        break;
      }
      case GpuCommandOpcode.BindPipeline: {
        const dec = unpackSaturnVdp1BindFlags(cmd.flags);
        slot0.flagsExt[0] = dec.passKind;
        slot0.flagsExt[1] = dec.blendMode;
        slot0.flagsExt[2] = dec.uniformFlags;
        break;
      }
      case GpuCommandOpcode.SetViewport:
        viewport = {
          x: Math.round(cmd.x * scale),
          y: Math.round(cmd.y * scale),
          width: Math.max(1, Math.round(cmd.width * scale)),
          height: Math.max(1, Math.round(cmd.height * scale)),
        };
        break;
      case GpuCommandOpcode.SetScissor:
        scissor = {
          x: cmd.x * scale,
          y: cmd.y * scale,
          width: cmd.width * scale,
          height: cmd.height * scale,
        };
        break;
      case GpuCommandOpcode.UploadTexture: {
        const existing = texCache.get(cmd.contentHash);
        if (existing) {
          textureCacheHits++;
        } else {
          texturesUploaded++;
          texCache.set(cmd.contentHash, {
            width: Math.max(1, cmd.width),
            height: Math.max(1, cmd.height),
            texFlags: cmd.texFlags,
            rgba: new Uint8Array(cmd.data),
          });
        }
        break;
      }
      case GpuCommandOpcode.BindTexture:
        activeTex = texCache.get(cmd.contentHash) ?? null;
        break;
      case GpuCommandOpcode.SetUniforms:
        if (cmd.slot === 0 && cmd.data.byteLength >= SATURN_VDP1_UNIFORM_SLOT0_BYTES) {
          slot0 = unpackSaturnVdp1UniformSlot0(cmd.data);
          slot0.viewportParams[2] = scale;
        }
        break;
      case GpuCommandOpcode.UploadVertices: {
        vertexStrideFloats = Math.max(12, Math.floor(cmd.strideBytes / 4));
        const aligned = new Uint8Array(cmd.data.byteLength);
        aligned.set(cmd.data);
        verticesF32 = new Float32Array(aligned.buffer, 0, Math.floor(aligned.byteLength / 4));
        break;
      }
      case GpuCommandOpcode.UploadIndices: {
        const aligned = new Uint8Array(cmd.data.byteLength);
        aligned.set(cmd.data);
        if (cmd.indexFormat === GpuIndexFormat.Uint32) {
          indicesU32 = new Uint32Array(aligned.buffer, 0, cmd.indexCount);
          indicesU16 = null;
        } else {
          indicesU16 = new Uint16Array(aligned.buffer, 0, cmd.indexCount);
          indicesU32 = null;
        }
        break;
      }
      case GpuCommandOpcode.DrawArrays: {
        drawCalls++;
        trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
        if (cmd.topology === GpuPrimitiveTopology.TriangleList) {
          for (let i = 0; i + 2 < cmd.vertexCount; i += 3) {
            rasterizeTri(cmd.firstVertex + i, cmd.firstVertex + i + 1, cmd.firstVertex + i + 2);
          }
        } else if (cmd.topology === GpuPrimitiveTopology.TriangleStrip) {
          for (let i = 0; i + 2 < cmd.vertexCount; i++) {
            rasterizeTri(cmd.firstVertex + i, cmd.firstVertex + i + 1, cmd.firstVertex + i + 2);
          }
        } else if (cmd.topology === GpuPrimitiveTopology.LineList) {
          for (let i = 0; i + 1 < cmd.vertexCount; i += 2) {
            rasterizeLine(cmd.firstVertex + i, cmd.firstVertex + i + 1);
          }
        } else if (cmd.topology === GpuPrimitiveTopology.LineStrip) {
          for (let i = 0; i + 1 < cmd.vertexCount; i++) {
            rasterizeLine(cmd.firstVertex + i, cmd.firstVertex + i + 1);
          }
        }
        break;
      }
      case GpuCommandOpcode.DrawIndexed: {
        drawCalls++;
        trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
        const getIdx = (pos: number): number =>
          (indicesU32 ? (indicesU32[pos] ?? 0) : (indicesU16?.[pos] ?? 0)) + cmd.baseVertex;
        if (cmd.topology === GpuPrimitiveTopology.TriangleList) {
          for (let i = 0; i + 2 < cmd.indexCount; i += 3) {
            rasterizeTri(
              getIdx(cmd.firstIndex + i),
              getIdx(cmd.firstIndex + i + 1),
              getIdx(cmd.firstIndex + i + 2),
            );
          }
        } else if (cmd.topology === GpuPrimitiveTopology.TriangleStrip) {
          for (let i = 0; i + 2 < cmd.indexCount; i++) {
            rasterizeTri(
              getIdx(cmd.firstIndex + i),
              getIdx(cmd.firstIndex + i + 1),
              getIdx(cmd.firstIndex + i + 2),
            );
          }
        } else if (cmd.topology === GpuPrimitiveTopology.LineList) {
          for (let i = 0; i + 1 < cmd.indexCount; i += 2) {
            rasterizeLine(getIdx(cmd.firstIndex + i), getIdx(cmd.firstIndex + i + 1));
          }
        } else if (cmd.topology === GpuPrimitiveTopology.LineStrip) {
          for (let i = 0; i + 1 < cmd.indexCount; i++) {
            rasterizeLine(getIdx(cmd.firstIndex + i), getIdx(cmd.firstIndex + i + 1));
          }
        }
        break;
      }
      case GpuCommandOpcode.CaptureVirtualRtt: {
        rttCaptures++;
        const rttIdx = resolveSaturnRttSlotIndex(cmd.rttId);
        const srcBuf =
          activeRenderTargetId >= 1 && activeRenderTargetId <= SATURN_VIRTUAL_RTT_POOL_SIZE
            ? ensureRttBuffer(activeRenderTargetId - 1)
            : pixels;
        const dstBuf = ensureRttBuffer(rttIdx);
        if (dstBuf !== srcBuf) dstBuf.set(srcBuf);
        break;
      }
      case GpuCommandOpcode.BindVirtualRtt: {
        rttBinds++;
        const rttIdx = resolveSaturnRttSlotIndex(cmd.rttId);
        const captured = rttPool[rttIdx];
        if (captured) {
          activeTex = { width, height, texFlags: 0, rgba: captured };
        }
        break;
      }
      default:
        break;
    }
  }

  return {
    width,
    height,
    displayWidth: disp.width,
    displayHeight: disp.height,
    internalScale: scale,
    pixels,
    rttPool,
    slot0,
    metrics: {
      backend: "webgpu",
      internalScale: scale,
      targetWidth: width,
      targetHeight: height,
      commandCount,
      passCount,
      drawCalls,
      trianglesSubmitted,
      texturesUploaded,
      textureCacheHits,
      textureCacheSize: texCache.size,
      rttCaptures,
      rttBinds,
      gpuMs: performance.now() - t0,
    },
  };
}
