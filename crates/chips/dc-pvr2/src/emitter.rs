// SPDX-License-Identifier: MIT
//! Locked `WGP1` Emitter for Sega Dreamcast PowerVR2 CLX2 (`SHADER_DC_PVR2`, raw pipeline ID `5`).
//!
//! Wire contract locked bit-for-bit with `apps/web/src/renderer/`:
//! - `BindPipeline(pipeline, flags)`:
//!   - `bits 0..=2`: `list_type` (`0=Opaque, 1=OpaqueMV, 2=Translucent, 3=TranslucentMV, 4=PunchThrough`)
//!   - `bit 3`: `depth_write`
//!   - `bits 4..=6`: `depth_func` (`0..=7`: Never, Less, Eq, LEq, Greater, NEq, GEq, Always)
//!   - `bit 7`: `use_alpha`
//!   - `bit 8`: `textured`
//!   - `bit 9`: `offset_color`
//!   - `bits 10..=11`: `fog_mode` (`0=Table, 1=Vert, 2=Off, 3=Table2`)
//!   - `bit 12`: `oit_preferred`
//!   - `bit 13`: `shadow_affected`
//!   - `bits 14..=15`: `cull_mode` (`0=None, 1=Small, 2=CullCCW, 3=CullCW`)
//! - `64`-byte `DcPvr2Vertex` stride (`16 × f32` LE):
//!   - `pos: vec4<f32>` (`x, y` clip NDC `[-1, 1]`, `z = 1/w` depth `[0..1]`, `w = 1/w` perspective)
//!   - `base_color: vec4<f32>`
//!   - `offset_color: vec4<f32>` (`a = fog_alpha / mv_tag`)
//!   - `uv_flags: vec4<f32>` (`u`, `v`, `tex_env_mode (0..3)`, `pt_alpha_ref`)
//! - `SetUniforms(slot = 0)` (`96` bytes LE):
//!   - `fog_color: vec4<f32>`, `fog_vertex_color: vec4<f32>`,
//!     `blend_modes: vec4<u32>` (`src_blend 0..7`, `dst_blend 0..7`, `src_select`, `dst_select`),
//!     `pvr_params: vec4<f32>` (`fb_w`, `fb_h`, `pt_alpha_ref`, `shadow_scale`),
//!     `fog_params: vec4<f32>` (`fog_density`, `fog_clamp_min`, `fog_clamp_max`, `internal_scale`),
//!     `flags_ext: vec4<u32>` (`list_flags`, `tex_flags`, `palette_fmt`, `display_ctrl`)
//! - `SetUniforms(slot = 1)` (`512` bytes, `128 × f32` LE): `FOG_TABLE` when fog enabled.
//! - `UploadTexture.flags` (`DC_TEX_FLAG`): `bit0=CLAMP_U`, `bit1=CLAMP_V`, `bit2=FLIP_U`,
//!   `bit3=FLIP_V`, `bit4=BILINEAR`, `bit5=IGNORE_TEX_ALPHA`, `bit6=MIPMAPPED`,
//!   `bits 8..=11=pvr_fmt (0..6)`.
//! - `BindVirtualRtt` / `CaptureVirtualRtt` for `8 MiB` VRAM render-to-texture passes.

use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use wasmulator_core_api::{GpuCommandBuffer, ShaderPipelineId};

use crate::regs::{Pvr2Regs, FOG_TABLE_ENTRIES};
use crate::ta::{ListType, PolygonGlobal, TaModifierTri, TaTriangle, TaVertex, TileAccelerator};
use crate::texture::{DcTextureCache, TextureDescriptor};
use crate::vram::{Pvr2Vram, PVR2_VRAM_MASK};

/// Reserved `ShaderPipelineId` raw value for `SHADER_DC_PVR2` (`docs/systems/dc.md`).
pub const DC_PVR2_PIPELINE_RAW: u16 = 5;
/// Locked `SHADER_DC_PVR2` vertex stride in bytes (`16 × f32 LE = 64 bytes`).
pub const SHADER_DC_PVR2_VERTEX_STRIDE: u16 = 64;
/// Locked `SHADER_DC_PVR2` Uniform Slot 0 payload length (`96 bytes LE`).
pub const SHADER_DC_PVR2_UNIFORM_SLOT0_BYTES: usize = 96;
/// Locked `SHADER_DC_PVR2` Uniform Slot 1 payload length (`128 × f32 LE = 512 bytes`).
pub const SHADER_DC_PVR2_UNIFORM_SLOT1_BYTES: usize = FOG_TABLE_ENTRIES * 4;
/// `DrawIndexed` triangle-list topology code.
pub const TOPOLOGY_TRIANGLE_LIST: u32 = 3;
/// `UploadIndices` format codes.
pub const INDEX_FORMAT_U16: u16 = 0;
pub const INDEX_FORMAT_U32: u16 = 1;
/// `UploadTexture` format code for decoded RGBA8888 texels.
pub const TEX_FORMAT_RGBA8888: u16 = 0;
/// `CaptureVirtualRtt` flag bit requesting async 1-frame CPU readback.
pub const CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK: u16 = 0x0100;
/// Maximum tracked Virtual VRAM RTT slots (`render_target_id = 1..=8`).
pub const MAX_VIRTUAL_RTTS: usize = 8;

/// `BindPipeline(pipeline, flags)` bit definitions (locked bit-for-bit with `apps/web`).
pub mod dc_pipeline_flags {
    pub const LIST_TYPE_MASK: u16 = 0x0007;
    pub const LIST_TYPE_SHIFT: u16 = 0;
    pub const DEPTH_WRITE: u16 = 1 << 3;
    pub const DEPTH_FUNC_SHIFT: u16 = 4;
    pub const DEPTH_FUNC_MASK: u16 = 0x0007 << 4;
    pub const USE_ALPHA: u16 = 1 << 7;
    pub const TEXTURED: u16 = 1 << 8;
    pub const OFFSET_COLOR: u16 = 1 << 9;
    pub const FOG_MODE_SHIFT: u16 = 10;
    pub const FOG_MODE_MASK: u16 = 0x0003 << 10;
    pub const OIT_PREFERRED: u16 = 1 << 12;
    pub const SHADOW_AFFECTED: u16 = 1 << 13;
    pub const CULL_MODE_SHIFT: u16 = 14;
    pub const CULL_MODE_MASK: u16 = 0x0003 << 14;
}

/// Slot 0 `flags_ext[3]` (`display_ctrl`) bit definitions.
pub mod display_ctrl_bits {
    pub const VGA: u32 = 1 << 0;
    pub const WIDESCREEN_16_9: u32 = 1 << 1;
    pub const OIT_ENABLED: u32 = 1 << 2;
    pub const MODVOL_ENABLED: u32 = 1 << 3;
}

/// Clamps Dreamcast PowerVR2 internal resolution scaling to `1..=4`.
#[inline]
pub const fn clamp_internal_scale(scale: u8) -> u8 {
    if scale < 1 {
        1
    } else if scale > 4 {
        4
    } else {
        scale
    }
}

/// Presentation & GPU feature configuration forwarded into `BindPipeline` and Uniform Slot 0.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DcVideoConfig {
    /// Prefer WebGPU per-pixel Order-Independent Transparency (`BindPipeline` bit 12).
    pub oit_enabled: bool,
    /// Enable 2-volume Modifier Volumes / shadow passes (`display_ctrl` bit 3).
    pub modifier_volumes_enabled: bool,
    /// Optional 16:9 widescreen aspect hack (`display_ctrl` bit 1, off by default).
    pub widescreen_16_9: bool,
    /// VGA progressive cable mode (`display_ctrl` bit 0, true by default).
    pub vga_mode: bool,
    /// Internal PowerVR2 3D resolution scaling factor `1..=4`.
    pub internal_scale: u8,
}

impl Default for DcVideoConfig {
    fn default() -> Self {
        Self {
            oit_enabled: true,
            modifier_volumes_enabled: true,
            widescreen_16_9: false,
            vga_mode: true,
            internal_scale: 1,
        }
    }
}

impl DcVideoConfig {
    /// Encodes Slot 0 `flags_ext[3]` (`display_ctrl`).
    #[inline]
    pub const fn display_ctrl_bits(&self) -> u32 {
        (if self.vga_mode {
            display_ctrl_bits::VGA
        } else {
            0
        }) | (if self.widescreen_16_9 {
            display_ctrl_bits::WIDESCREEN_16_9
        } else {
            0
        }) | (if self.oit_enabled {
            display_ctrl_bits::OIT_ENABLED
        } else {
            0
        }) | (if self.modifier_volumes_enabled {
            display_ctrl_bits::MODVOL_ENABLED
        } else {
            0
        })
    }
}

/// Packs the locked 16-bit `BindPipeline(pipeline, flags)` bitfield for a polygon header.
#[inline]
pub const fn pack_pipeline_flags(global: &PolygonGlobal, cfg: &DcVideoConfig) -> u16 {
    let list_type = (global.list_type as u16) & 7;
    let depth_write = if global.depth_write() {
        dc_pipeline_flags::DEPTH_WRITE
    } else {
        0
    };
    let depth_func = ((global.depth_func() as u16) & 7) << dc_pipeline_flags::DEPTH_FUNC_SHIFT;
    let use_alpha = if global.use_alpha() {
        dc_pipeline_flags::USE_ALPHA
    } else {
        0
    };
    let textured = if global.textured {
        dc_pipeline_flags::TEXTURED
    } else {
        0
    };
    let offset_color = if global.offset_color {
        dc_pipeline_flags::OFFSET_COLOR
    } else {
        0
    };
    let fog_mode = ((global.fog_mode() as u16) & 3) << dc_pipeline_flags::FOG_MODE_SHIFT;
    let oit_preferred = if cfg.oit_enabled {
        dc_pipeline_flags::OIT_PREFERRED
    } else {
        0
    };
    let shadow_affected = if global.shadow {
        dc_pipeline_flags::SHADOW_AFFECTED
    } else {
        0
    };
    let cull_mode = ((global.cull_mode() as u16) & 3) << dc_pipeline_flags::CULL_MODE_SHIFT;

    list_type
        | depth_write
        | depth_func
        | use_alpha
        | textured
        | offset_color
        | fog_mode
        | oit_preferred
        | shadow_affected
        | cull_mode
}

/// Packs the locked 16-bit `BindPipeline` bitfield for a Modifier Volume draw batch.
#[inline]
pub const fn pack_mv_pipeline_flags(
    is_translucent: bool,
    cull_mode: u8,
    cfg: &DcVideoConfig,
) -> u16 {
    let list_type = if is_translucent {
        ListType::TranslucentModifierVolume as u16
    } else {
        ListType::OpaqueModifierVolume as u16
    };
    let depth_func = 6u16 << dc_pipeline_flags::DEPTH_FUNC_SHIFT; // GEq
    let fog_off = 2u16 << dc_pipeline_flags::FOG_MODE_SHIFT;
    let oit_preferred = if cfg.oit_enabled {
        dc_pipeline_flags::OIT_PREFERRED
    } else {
        0
    };
    let cull = ((cull_mode as u16) & 3) << dc_pipeline_flags::CULL_MODE_SHIFT;
    list_type | depth_func | fog_off | oit_preferred | cull
}

/// Encodes an unbounded positive `1/w` depth value into `(0.0, 1.0)` via the strictly
/// monotonic bijection `z_norm = inv_w / (inv_w + 1.0)`.
///
/// Preserves all hardware depth comparisons (`Less`, `Equal`, `LEqual`, `Greater`, `NotEqual`,
/// `GEqual`) for arbitrary `inv_w > 0` (including `inv_w > 1.0` such as `1.8, 2.0, 5.0, 8.0`).
/// Host shaders recover `inv_w = z_norm / max(1.0 - z_norm, 1e-6)` for `FOG_TABLE` evaluation.
#[inline]
pub fn encode_inv_w_depth(inv_w: f32) -> f32 {
    if !inv_w.is_finite() || inv_w <= 0.0 {
        0.0
    } else {
        inv_w / (inv_w + 1.0)
    }
}

/// One locked `64`-byte (`16 × f32` LE) `SHADER_DC_PVR2` vertex.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct DcPvr2Vertex {
    /// `0..16`: `[x_ndc, y_ndc, z = inv_w / (inv_w + 1.0) in (0..1), w = inv_w (>0)]`.
    pub pos: [f32; 4],
    /// `16..32`: `[r, g, b, a]` base color in `[0, 1]`.
    pub base_color: [f32; 4],
    /// `32..48`: `[r, g, b, fog_alpha_or_mv_tag]` offset/specular color.
    pub offset_color: [f32; 4],
    /// `48..64`: `[u, v, tex_env_mode (0..3), pt_alpha_ref (0..1)]`.
    pub uv_flags: [f32; 4],
}

impl DcPvr2Vertex {
    /// Converts a screen-space [`TaVertex`] into a locked `64`-byte [`DcPvr2Vertex`].
    #[inline]
    pub fn from_ta_vertex(
        v: &TaVertex,
        fb_w: f32,
        fb_h: f32,
        tex_env_mode: u8,
        pt_alpha_ref: f32,
    ) -> Self {
        let x_ndc = (v.x / fb_w) * 2.0 - 1.0;
        let y_ndc = 1.0 - (v.y / fb_h) * 2.0;
        let inv_w = if v.inv_w.is_finite() {
            v.inv_w.max(1e-6)
        } else {
            1e-6
        };
        let z_norm = encode_inv_w_depth(inv_w);
        Self {
            pos: [x_ndc, y_ndc, z_norm, inv_w],
            base_color: v.base_color,
            offset_color: v.offset_color,
            uv_flags: [v.u, v.v, (tex_env_mode & 3) as f32, pt_alpha_ref],
        }
    }

    /// Converts a modifier-volume position into a locked `64`-byte [`DcPvr2Vertex`].
    #[inline]
    pub fn from_mv_pos(p: [f32; 3], fb_w: f32, fb_h: f32, mv_tag: f32) -> Self {
        let x_ndc = (p[0] / fb_w) * 2.0 - 1.0;
        let y_ndc = 1.0 - (p[1] / fb_h) * 2.0;
        let inv_w = if p[2].is_finite() {
            p[2].max(1e-6)
        } else {
            1e-6
        };
        let z_norm = encode_inv_w_depth(inv_w);
        Self {
            pos: [x_ndc, y_ndc, z_norm, inv_w],
            base_color: [0.0, 0.0, 0.0, 1.0],
            offset_color: [0.0, 0.0, 0.0, mv_tag],
            uv_flags: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Appends this vertex as exactly `64` little-endian bytes (`16 × f32` LE).
    #[inline]
    pub fn write_le_bytes(&self, out: &mut Vec<u8>) {
        for &v in &self.pos {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.base_color {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.offset_color {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.uv_flags {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }

    /// Decodes one `64`-byte little-endian [`DcPvr2Vertex`] slice.
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < SHADER_DC_PVR2_VERTEX_STRIDE as usize {
            return None;
        }
        let rf = |off: usize| -> f32 {
            f32::from_bits(u32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]))
        };
        Some(Self {
            pos: [rf(0), rf(4), rf(8), rf(12)],
            base_color: [rf(16), rf(20), rf(24), rf(28)],
            offset_color: [rf(32), rf(36), rf(40), rf(44)],
            uv_flags: [rf(48), rf(52), rf(56), rf(60)],
        })
    }
}

/// Decoded snapshot of the locked `96`-byte `SetUniforms(slot = 0)` payload.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DcUniformSlot0 {
    pub fog_color: [f32; 4],
    pub fog_vertex_color: [f32; 4],
    /// `[src_blend (0..7), dst_blend (0..7), src_select (0..1), dst_select (0..1)]`.
    pub blend_modes: [u32; 4],
    /// `[fb_w, fb_h, pt_alpha_ref, shadow_scale]`.
    pub pvr_params: [f32; 4],
    /// `[fog_density, fog_clamp_min, fog_clamp_max, internal_scale]`.
    pub fog_params: [f32; 4],
    /// `[list_flags, tex_flags, palette_fmt, display_ctrl]`.
    pub flags_ext: [u32; 4],
}

impl DcUniformSlot0 {
    /// Builds Slot 0 uniforms directly from PVR2 registers, polygon/MV state, and video config.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        regs: &Pvr2Regs,
        cfg: &DcVideoConfig,
        fb_w: f32,
        fb_h: f32,
        list_flags: u16,
        tex_flags: u16,
        blend_modes: [u32; 4],
    ) -> Self {
        let (fog_min, fog_max) = regs.fog_clamp_range_f32();
        let shadow_scale = if regs.simple_shadow_enabled() {
            regs.shadow_scale_f32()
        } else {
            1.0
        };
        Self {
            fog_color: regs.fog_color_ram_f32(),
            fog_vertex_color: regs.fog_color_vert_f32(),
            blend_modes,
            pvr_params: [fb_w, fb_h, regs.pt_alpha_ref_f32(), shadow_scale],
            fog_params: [
                regs.fog_density_f32(),
                fog_min,
                fog_max,
                clamp_internal_scale(cfg.internal_scale) as f32,
            ],
            flags_ext: [
                list_flags as u32,
                tex_flags as u32,
                regs.pal_ram_ctrl & 3,
                cfg.display_ctrl_bits(),
            ],
        }
    }

    /// Encodes into the locked `96`-byte little-endian wire layout.
    pub fn to_le_bytes(&self) -> [u8; SHADER_DC_PVR2_UNIFORM_SLOT0_BYTES] {
        let mut out = [0u8; SHADER_DC_PVR2_UNIFORM_SLOT0_BYTES];
        let wf = |dst: &mut [u8], off: usize, v: [f32; 4]| {
            for (i, &f) in v.iter().enumerate() {
                dst[off + i * 4..off + i * 4 + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
        };
        let wu = |dst: &mut [u8], off: usize, v: [u32; 4]| {
            for (i, &u) in v.iter().enumerate() {
                dst[off + i * 4..off + i * 4 + 4].copy_from_slice(&u.to_le_bytes());
            }
        };
        wf(&mut out, 0, self.fog_color);
        wf(&mut out, 16, self.fog_vertex_color);
        wu(&mut out, 32, self.blend_modes);
        wf(&mut out, 48, self.pvr_params);
        wf(&mut out, 64, self.fog_params);
        wu(&mut out, 80, self.flags_ext);
        out
    }

    /// Decodes from a `96`-byte little-endian slice.
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < SHADER_DC_PVR2_UNIFORM_SLOT0_BYTES {
            return None;
        }
        let ru = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let rf = |off: usize| -> f32 { f32::from_bits(ru(off)) };
        Some(Self {
            fog_color: [rf(0), rf(4), rf(8), rf(12)],
            fog_vertex_color: [rf(16), rf(20), rf(24), rf(28)],
            blend_modes: [ru(32), ru(36), ru(40), ru(44)],
            pvr_params: [rf(48), rf(52), rf(56), rf(60)],
            fog_params: [rf(64), rf(68), rf(72), rf(76)],
            flags_ext: [ru(80), ru(84), ru(88), ru(92)],
        })
    }
}

/// Encodes the 128-entry hardware fog table into the locked `512`-byte `SetUniforms(slot = 1)` payload.
pub fn encode_fog_table_slot1(regs: &Pvr2Regs) -> [u8; SHADER_DC_PVR2_UNIFORM_SLOT1_BYTES] {
    let table = regs.fog_table_f32();
    let mut out = [0u8; SHADER_DC_PVR2_UNIFORM_SLOT1_BYTES];
    for (i, &f) in table.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&f.to_bits().to_le_bytes());
    }
    out
}

/// One Virtual VRAM render-target slot (`render_target_id = 1..=8`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DcVirtualRttSlot {
    pub id: u32,
    pub vram_addr: u32,
    pub width: u16,
    pub height: u16,
    pub active: bool,
    pub dirty: bool,
    pub readback_requested: bool,
    pub last_used_seq: u64,
}

/// Tracks `8 MiB` VRAM offscreen render-to-texture passes (`render_target_id = 1..=8`) vs primary (`0`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DcVirtualRttTracker {
    pub primary_fb_addr: u32,
    slots: [DcVirtualRttSlot; MAX_VIRTUAL_RTTS],
    use_seq: u64,
}

impl Default for DcVirtualRttTracker {
    fn default() -> Self {
        Self::new(0)
    }
}

impl DcVirtualRttTracker {
    pub fn new(primary_fb_addr: u32) -> Self {
        let mut slots = [DcVirtualRttSlot::default(); MAX_VIRTUAL_RTTS];
        for (i, slot) in slots.iter_mut().enumerate() {
            slot.id = (i + 1) as u32;
        }
        Self {
            primary_fb_addr: primary_fb_addr & PVR2_VRAM_MASK,
            slots,
            use_seq: 0,
        }
    }

    pub fn reset(&mut self, primary_fb_addr: u32) {
        *self = Self::new(primary_fb_addr);
    }

    /// Resolves `fb_w_sof1` into `0` (primary display) or `1..=8` (offscreen VRAM Virtual RTT).
    pub fn resolve_target(&mut self, vram_addr: u32, width: u16, height: u16) -> u32 {
        let addr = vram_addr & PVR2_VRAM_MASK;
        if addr == self.primary_fb_addr {
            return 0;
        }
        self.use_seq = self.use_seq.wrapping_add(1);
        let seq = self.use_seq;
        let w = width.clamp(16, 1024);
        let h = height.clamp(16, 1024);

        for s in &mut self.slots {
            if s.active && s.vram_addr == addr {
                s.width = w;
                s.height = h;
                s.dirty = true;
                s.last_used_seq = seq;
                return s.id;
            }
        }

        let mut chosen = 0usize;
        let mut oldest = u64::MAX;
        for (i, s) in self.slots.iter().enumerate() {
            if !s.active {
                chosen = i;
                break;
            }
            if s.last_used_seq < oldest {
                oldest = s.last_used_seq;
                chosen = i;
            }
        }
        let s = &mut self.slots[chosen];
        s.vram_addr = addr;
        s.width = w;
        s.height = h;
        s.active = true;
        s.dirty = true;
        s.readback_requested = false;
        s.last_used_seq = seq;
        s.id
    }

    /// Returns `Some(rtt_id)` if `tex_vram_addr` matches an active Virtual RTT framebuffer.
    #[inline]
    pub fn find_rtt_for_texture(&self, tex_vram_addr: u32) -> Option<u32> {
        let addr = tex_vram_addr & PVR2_VRAM_MASK;
        for s in &self.slots {
            if s.active && s.vram_addr == addr {
                return Some(s.id);
            }
        }
        None
    }

    /// Deactivates any active Virtual RTT slot currently mapped to `vram_addr` (e.g., when
    /// `FB_R_SOF1` flips to scan out that VRAM region as the primary display framebuffer).
    pub fn deactivate_addr(&mut self, vram_addr: u32) -> Option<u32> {
        let addr = vram_addr & PVR2_VRAM_MASK;
        for s in &mut self.slots {
            if s.active && s.vram_addr == addr {
                s.active = false;
                s.dirty = false;
                s.readback_requested = false;
                return Some(s.id);
            }
        }
        None
    }

    /// Marks the Virtual RTT covering `vram_addr` for async 1-frame CPU readback.
    pub fn request_cpu_readback(&mut self, vram_addr: u32) -> Option<u32> {
        let addr = vram_addr & PVR2_VRAM_MASK;
        for s in &mut self.slots {
            if !s.active {
                continue;
            }
            let span = (s.width as u32) * (s.height as u32) * 2;
            if addr >= s.vram_addr && addr < s.vram_addr.saturating_add(span.max(1)) {
                s.readback_requested = true;
                return Some(s.id);
            }
        }
        None
    }

    /// Consumes capture metadata `(flags, width, height)` for `rtt_id` (`1..=8`).
    pub fn take_capture_params(&mut self, rtt_id: u32) -> Option<(u16, u16, u16)> {
        if !(1..=MAX_VIRTUAL_RTTS as u32).contains(&rtt_id) {
            return None;
        }
        let s = &mut self.slots[(rtt_id - 1) as usize];
        if !s.active {
            return None;
        }
        let flags = if s.readback_requested {
            CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK
        } else {
            0
        };
        s.dirty = false;
        s.readback_requested = false;
        Some((flags, s.width, s.height))
    }

    #[inline]
    pub fn slots(&self) -> &[DcVirtualRttSlot; MAX_VIRTUAL_RTTS] {
        &self.slots
    }
}

#[derive(Clone, Debug)]
struct DcDrawBatch {
    pipeline_flags: u16,
    scissor: [u16; 4],
    uniform_slot0: [u8; SHADER_DC_PVR2_UNIFORM_SLOT0_BYTES],
    texture_hash: Option<u64>,
    virtual_rtt_bind: Option<u32>,
    first_index: u32,
    index_count: u32,
    uses_fog: bool,
}

/// Deterministic `WGP1` Emitter translating PowerVR2 TA lists, textures, fog tables, and
/// Virtual RTT targets into a locked `SHADER_DC_PVR2` (`5`) command stream.
#[derive(Clone, Debug, Default)]
pub struct DcWgp1Emitter {
    vertices: Vec<DcPvr2Vertex>,
    indices: Vec<u32>,
    batches: Vec<DcDrawBatch>,
    scratch_vtx: Vec<u8>,
    scratch_idx: Vec<u8>,
}

impl DcWgp1Emitter {
    pub fn new() -> Self {
        Self {
            vertices: Vec::with_capacity(2048),
            indices: Vec::with_capacity(4096),
            batches: Vec::with_capacity(64),
            scratch_vtx: Vec::with_capacity(2048 * SHADER_DC_PVR2_VERTEX_STRIDE as usize),
            scratch_idx: Vec::with_capacity(4096 * 2),
        }
    }

    /// Emits a deterministic `WGP1` stream for the active TA frame into `out`.
    ///
    /// Accepts `pipeline: ShaderPipelineId` from the caller (`ShaderPipelineId::DcPvr2`,
    /// raw value `DC_PVR2_PIPELINE_RAW = 5`).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_frame(
        &mut self,
        out: &mut GpuCommandBuffer,
        pipeline: ShaderPipelineId,
        ta: &TileAccelerator,
        regs: &Pvr2Regs,
        vram: &Pvr2Vram,
        tex_cache: &mut DcTextureCache,
        rtt_tracker: &mut DcVirtualRttTracker,
        cfg: &DcVideoConfig,
    ) {
        let _ = self.emit_frame_tracked(
            out,
            pipeline,
            ta,
            regs,
            vram,
            tex_cache,
            rtt_tracker,
            cfg,
            None,
        );
    }

    /// Emits a deterministic `WGP1` pass into `out`, returning the resolved `render_target_id`
    /// (`0` = primary display, `1..=8` = Virtual RTT) and optionally logging newly uploaded
    /// texture content hashes for unpresented-frame rollback.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_frame_tracked(
        &mut self,
        out: &mut GpuCommandBuffer,
        pipeline: ShaderPipelineId,
        ta: &TileAccelerator,
        regs: &Pvr2Regs,
        vram: &Pvr2Vram,
        tex_cache: &mut DcTextureCache,
        rtt_tracker: &mut DcVirtualRttTracker,
        cfg: &DcVideoConfig,
        mut uploaded_hashes: Option<&mut Vec<u64>>,
    ) -> u32 {
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();

        let (fb_w_u16, fb_h_u16) = regs.render_dimensions();
        let fb_w = fb_w_u16 as f32;
        let fb_h = fb_h_u16 as f32;
        let (clip_min_x, clip_max_x, clip_min_y, clip_max_y) = regs.fb_clip_rect();
        let fb_clip = [
            clip_min_x.min(fb_w_u16),
            clip_min_y.min(fb_h_u16),
            clip_max_x.min(fb_w_u16),
            clip_max_y.min(fb_h_u16),
        ];

        // Resolve primary display (`0`) vs offscreen VRAM Virtual RTT (`1..=8`).
        let rt_id = rtt_tracker.resolve_target(regs.fb_w_sof1, fb_w_u16, fb_h_u16);

        // Assemble batches in canonical PowerVR2 deferred pass order:
        // 1) Opaque (0) -> 2) PunchThrough (4) -> 3) OpaqueMV (1) -> 4) TranslucentMV (3) -> 5) Translucent (2)
        self.collect_poly_list(
            &ta.opaque,
            regs,
            vram,
            tex_cache,
            rtt_tracker,
            cfg,
            fb_w,
            fb_h,
            fb_clip,
        );
        self.collect_poly_list(
            &ta.punch_through,
            regs,
            vram,
            tex_cache,
            rtt_tracker,
            cfg,
            fb_w,
            fb_h,
            fb_clip,
        );
        if cfg.modifier_volumes_enabled {
            self.collect_mv_list(&ta.opaque_mv, regs, cfg, fb_w, fb_h, fb_clip);
            self.collect_mv_list(&ta.translucent_mv, regs, cfg, fb_w, fb_h, fb_clip);
        }
        self.collect_poly_list(
            &ta.translucent,
            regs,
            vram,
            tex_cache,
            rtt_tracker,
            cfg,
            fb_w,
            fb_h,
            fb_clip,
        );

        // Upload any newly decoded textures BEFORE BeginPass.
        for batch in &self.batches {
            if let Some(hash) = batch.texture_hash {
                if let Some(tex) = tex_cache.take_pending_upload(hash) {
                    out.push_upload_texture(
                        tex.content_hash,
                        tex.width,
                        tex.height,
                        TEX_FORMAT_RGBA8888,
                        tex.upload_flags,
                        &tex.rgba,
                    );
                    if let Some(ref mut log) = uploaded_hashes {
                        log.push(tex.content_hash);
                    }
                }
            }
        }

        // Compute clear color from VO_BORDER_COL (RGBA8888 packed as 0xAABBGGRR or 0xRRGGBBAA:
        // matches BeginPass clear_rgba convention in apps/web).
        let border = regs.border_rgba8888();
        let clear_rgba = u32::from_le_bytes(border);
        let clear_depth = encode_inv_w_depth(regs.backgnd_depth());

        out.push_begin_pass(rt_id, 3, clear_rgba, clear_depth);
        out.push_set_viewport(0.0, 0.0, fb_w, fb_h, 0.0, 1.0);

        if self.batches.is_empty() {
            // Still bind default pipeline & slot 0 so empty clear frames stay valid.
            let default_flags = pack_pipeline_flags(&PolygonGlobal::default(), cfg);
            out.push_bind_pipeline(pipeline, default_flags);
            let slot0 = DcUniformSlot0::build(
                regs,
                cfg,
                fb_w,
                fb_h,
                default_flags,
                0,
                [1, 0, 0, 0],
            )
            .to_le_bytes();
            out.push_set_uniforms(0, &slot0);
            out.push_end_pass();
            if rt_id >= 1 {
                if let Some((cap_flags, cw, ch)) = rtt_tracker.take_capture_params(rt_id) {
                    out.push_capture_virtual_rtt(rt_id, 0, cap_flags, cw, ch);
                }
            }
            return rt_id;
        }

        let any_fog = self.batches.iter().any(|b| b.uses_fog);
        if any_fog {
            let slot1 = encode_fog_table_slot1(regs);
            out.push_set_uniforms(1, &slot1);
        }

        // Pack 64-byte DcPvr2Vertex array & indices once for this pass.
        let use_u32_idx = self.vertices.len() > u16::MAX as usize;
        self.scratch_vtx.clear();
        self.scratch_vtx
            .reserve(self.vertices.len() * SHADER_DC_PVR2_VERTEX_STRIDE as usize);
        for v in &self.vertices {
            v.write_le_bytes(&mut self.scratch_vtx);
        }
        self.scratch_idx.clear();
        if use_u32_idx {
            self.scratch_idx.reserve(self.indices.len() * 4);
            for &idx in &self.indices {
                self.scratch_idx.extend_from_slice(&idx.to_le_bytes());
            }
        } else {
            self.scratch_idx.reserve(self.indices.len() * 2);
            for &idx in &self.indices {
                self.scratch_idx
                    .extend_from_slice(&(idx as u16).to_le_bytes());
            }
        }

        out.push_upload_vertices(
            SHADER_DC_PVR2_VERTEX_STRIDE,
            self.vertices.len() as u32,
            &self.scratch_vtx,
        );
        out.push_upload_indices(
            if use_u32_idx {
                INDEX_FORMAT_U32
            } else {
                INDEX_FORMAT_U16
            },
            self.indices.len() as u32,
            &self.scratch_idx,
        );

        let mut last_pipeline: Option<u16> = None;
        let mut last_scissor: Option<[u16; 4]> = None;

        for batch in &self.batches {
            if last_pipeline != Some(batch.pipeline_flags) {
                out.push_bind_pipeline(pipeline, batch.pipeline_flags);
                last_pipeline = Some(batch.pipeline_flags);
            }
            if last_scissor != Some(batch.scissor) {
                out.push_set_scissor(
                    batch.scissor[0],
                    batch.scissor[1],
                    batch.scissor[2],
                    batch.scissor[3],
                );
                last_scissor = Some(batch.scissor);
            }
            out.push_set_uniforms(0, &batch.uniform_slot0);
            if let Some(rtt_src) = batch.virtual_rtt_bind {
                out.push_bind_virtual_rtt(0, rtt_src);
            } else if let Some(hash) = batch.texture_hash {
                out.push_bind_texture(0, hash);
            }
            out.push_draw_indexed(
                TOPOLOGY_TRIANGLE_LIST,
                batch.index_count,
                batch.first_index,
                0,
            );
        }

        out.push_end_pass();

        if rt_id >= 1 {
            if let Some((cap_flags, cw, ch)) = rtt_tracker.take_capture_params(rt_id) {
                out.push_capture_virtual_rtt(rt_id, 0, cap_flags, cw, ch);
            }
        }
        rt_id
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_poly_list(
        &mut self,
        tris: &[TaTriangle],
        regs: &Pvr2Regs,
        vram: &Pvr2Vram,
        tex_cache: &mut DcTextureCache,
        rtt_tracker: &DcVirtualRttTracker,
        cfg: &DcVideoConfig,
        fb_w: f32,
        fb_h: f32,
        fb_clip: [u16; 4],
    ) {
        let pt_ref = regs.pt_alpha_ref_f32();
        for tri in tris {
            let g = &tri.global;
            let pflags = pack_pipeline_flags(g, cfg);
            let mut tex_flags = 0u16;
            let mut texture_hash = None;
            let mut virtual_rtt_bind = None;

            if g.textured {
                let desc = TextureDescriptor::from_tsp_tcw(g.tsp, g.tcw);
                tex_flags = desc.upload_flags;
                if let Some(rtt_src) = rtt_tracker.find_rtt_for_texture(desc.vram_addr) {
                    virtual_rtt_bind = Some(rtt_src);
                } else {
                    let hash = tex_cache.get_or_decode(desc, vram, regs);
                    texture_hash = Some(hash);
                }
            }

            let blend_modes = [
                g.src_blend() as u32,
                g.dst_blend() as u32,
                g.src_select() as u32,
                g.dst_select() as u32,
            ];
            let slot0 =
                DcUniformSlot0::build(regs, cfg, fb_w, fb_h, pflags, tex_flags, blend_modes)
                    .to_le_bytes();

            let (sx, sy, ex, ey) = if g.user_clip_mode == 2 {
                (
                    fb_clip[0].max(tri.user_clip.min_x),
                    fb_clip[1].max(tri.user_clip.min_y),
                    fb_clip[2].min(tri.user_clip.max_x),
                    fb_clip[3].min(tri.user_clip.max_y),
                )
            } else {
                (fb_clip[0], fb_clip[1], fb_clip[2], fb_clip[3])
            };
            let sw = ex.saturating_sub(sx).max(1);
            let sh = ey.saturating_sub(sy).max(1);
            let scissor = [sx, sy, sw, sh];

            let base_v = self.vertices.len() as u32;
            let first_idx = self.indices.len() as u32;
            let tex_env = g.tex_env_mode();
            let flat_base = tri.verts[2].base_color;
            let flat_offset = tri.verts[2].offset_color;
            for v in &tri.verts {
                let mut dv = DcPvr2Vertex::from_ta_vertex(v, fb_w, fb_h, tex_env, pt_ref);
                if !g.gouraud {
                    dv.base_color = flat_base;
                    dv.offset_color = flat_offset;
                }
                self.vertices.push(dv);
            }
            self.indices.push(base_v);
            self.indices.push(base_v + 1);
            self.indices.push(base_v + 2);

            let uses_fog = g.fog_mode() != 2;

            if let Some(last) = self.batches.last_mut() {
                if last.pipeline_flags == pflags
                    && last.scissor == scissor
                    && last.uniform_slot0 == slot0
                    && last.texture_hash == texture_hash
                    && last.virtual_rtt_bind == virtual_rtt_bind
                {
                    last.index_count += 3;
                    last.uses_fog |= uses_fog;
                    continue;
                }
            }

            self.batches.push(DcDrawBatch {
                pipeline_flags: pflags,
                scissor,
                uniform_slot0: slot0,
                texture_hash,
                virtual_rtt_bind,
                first_index: first_idx,
                index_count: 3,
                uses_fog,
            });
        }
    }

    fn collect_mv_list(
        &mut self,
        tris: &[TaModifierTri],
        regs: &Pvr2Regs,
        cfg: &DcVideoConfig,
        fb_w: f32,
        fb_h: f32,
        fb_clip: [u16; 4],
    ) {
        let sw = fb_clip[2].saturating_sub(fb_clip[0]).max(1);
        let sh = fb_clip[3].saturating_sub(fb_clip[1]).max(1);
        let scissor = [fb_clip[0], fb_clip[1], sw, sh];

        for tri in tris {
            let pflags = pack_mv_pipeline_flags(tri.is_translucent, tri.cull_mode, cfg);
            let slot0 =
                DcUniformSlot0::build(regs, cfg, fb_w, fb_h, pflags, 0, [1, 0, 0, 0]).to_le_bytes();
            let mv_tag = tri.mode.as_tag_f32();

            let base_v = self.vertices.len() as u32;
            let first_idx = self.indices.len() as u32;
            for &pos in &tri.verts {
                self.vertices
                    .push(DcPvr2Vertex::from_mv_pos(pos, fb_w, fb_h, mv_tag));
            }
            self.indices.push(base_v);
            self.indices.push(base_v + 1);
            self.indices.push(base_v + 2);

            if let Some(last) = self.batches.last_mut() {
                if last.pipeline_flags == pflags
                    && last.scissor == scissor
                    && last.uniform_slot0 == slot0
                    && last.texture_hash.is_none()
                    && last.virtual_rtt_bind.is_none()
                {
                    last.index_count += 3;
                    continue;
                }
            }

            self.batches.push(DcDrawBatch {
                pipeline_flags: pflags,
                scissor,
                uniform_slot0: slot0,
                texture_hash: None,
                virtual_rtt_bind: None,
                first_index: first_idx,
                index_count: 3,
                uses_fog: false,
            });
        }
    }
}
