// SPDX-License-Identifier: MIT
//! Clean-room Sega Saturn VDP1 & VDP2 Chip Crate (`wasmulator-saturn-vdp`):
//! - **VDP1 (`512 KiB` VRAM + `2 × 256 KiB` Double-Buffered Framebuffers + Registers
//!   `TVMR`/`FBCR`/`PTMR`/`EWDR`/`EWLR`/`EWRR`/`ENDR`/`EDSR`/`LOPR`/`COPR`/`MODR`)**:
//!   Full command-table executor (Jump/Call/Return/Skip, System/User Clipping, Local Coordinates,
//!   Normal/Scaled/Distorted Quad Sprites, Non-Textured Polygons, Polylines, Lines, End Codes,
//!   `CMDPMOD` color modes `0..=5`, Gouraud shading tables, half-luminance, half-transparent,
//!   mesh checkerboard or smooth alpha toggle, flip X/Y), deterministic SW rasterizer, and
//!   per-draw/swap `WGP1` snapshots immune to subsequent command-table overwrites.
//! - **VDP2 (`512 KiB` VRAM + `4 KiB` CRAM RGB555/RGB888 + Registers `0x000..=0x11E`)**:
//!   Dynamic resolution from `TVMD` (`320/352/640/704 × 224/240/256/448/480/512`, Bob/Weave
//!   deinterlace), `NBG0`–`NBG3` (cell & bitmap, line scroll, vertical cell scroll, zoom, mosaic),
//!   `RBG0` & `RBG1` (dual rotation parameter tables `RA`/`RB`, 3D perspective & horizon
//!   coefficient tables, rotation parameter windows), Back Screen & Line Color Screen,
//!   `W0`/`W1` + Sprite Window, Color Calculation (ratio/additive), Color Offset, Shadow sprites,
//!   and 8-level per-pixel Priority Mixer unifying VDP1 + VDP2.
//! - **Locked `WGP1` `SHADER_SATURN_VDP1` (`ShaderPipelineId = 6`) Emitter**:
//!   48-byte vertex stride (`12 × f32` LE), 64-byte Slot 0 uniform buffer, and Virtual RTT
//!   Pass 0 (`render_target_id = 1`, `1×–4×`) -> Pass 1 (`render_target_id = 0` VDP2 back +
//!   VDP1 Virtual RTT + VDP2 front overlay).

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod emitter;
pub mod util;
pub mod vdp1;
pub mod vdp1_raster;
pub mod vdp2;
pub mod vdp2_render;

#[cfg(test)]
mod tests;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{GpuCommandBuffer, PixelFormat, ShaderPipelineId, VideoSink};

pub use emitter::{
    blend_mode, mesh_flag, pack_pipeline_flags, pass_kind, slot0_flag, tex_mode,
    SaturnUniformSlot0, SaturnVdp1Vertex, SaturnVideoConfig, SaturnWgp1Emitter,
    CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK, INDEX_FORMAT_U16, INDEX_FORMAT_U32,
    MAX_UPLOADED_TEX_HASHES, PRIMARY_DISPLAY_RT_ID, SATURN_VDP1_PIPELINE_RAW,
    SHADER_SATURN_VDP1_UNIFORM_SLOT0_BYTES, SHADER_SATURN_VDP1_VERTEX_STRIDE, TEX_FORMAT_RGBA8888,
    TOPOLOGY_TRIANGLE_LIST, UNCLIPPED_RECT, VDP1_VIRTUAL_RTT_ID,
};
pub use util::{
    clamp_i32, clamp_internal_scale, decode_gouraud_5bit, decode_gouraud_tint,
    decode_saturn_rgb555, decode_saturn_rgb888, encode_saturn_rgb555, encode_saturn_rgb888,
    expand5_to_8, norm_to_u8, rgb555_apply_gouraud, rgb555_half_blend, rgb555_half_lum,
    sign_extend_11, sign_extend_9, sign_extend_u32, sqrt_f32, xxhash64,
};
pub use vdp1::{
    vdp1_cmd_end, vdp1_cmd_local_coord, vdp1_cmd_system_clip, vdp1_cmd_user_clip, vdp1_reg, Vdp1,
    Vdp1CapturedFrame, Vdp1CapturedPrimitive, Vdp1CapturedTexture, Vdp1ClipMode, Vdp1Command,
    Vdp1PrimKind, Vdp1Regs, Vdp1WriteEffect, VDP1_FB_BYTES, VDP1_FB_MASK, VDP1_MAX_COMMANDS,
    VDP1_VRAM_BYTES, VDP1_VRAM_MASK,
};
pub use vdp1_raster::{compute_distorted_quad_q, decode_vdp1_sprite_raw};
pub use vdp2::{
    vdp2_reg, CramMode, DeinterlaceMode, RotationParams, Vdp2, VDP2_CRAM_BYTES, VDP2_CRAM_MASK,
    VDP2_REG_COUNT, VDP2_VRAM_BYTES, VDP2_VRAM_MASK,
};
pub use vdp2_render::{
    decode_sprite_pixel, decode_vdp1_texel_rgba8888, render_vdp2_composite,
    render_vdp2_composite_into, DecodedSpritePixel, LayerId, SaturnCompositeOutput,
};

/// Unified Sega Saturn Video Subsystem pairing VDP1 (Quad/Sprite Engine) and VDP2
/// (Background/Rotation/Priority Compositor) with deterministic SW output and locked `WGP1`
/// `SHADER_SATURN_VDP1` emission.
///
/// Guest silicon state (`vdp1`, `vdp2`, `video_cfg`, `frames_rendered`) serializes cleanly via
/// `serde`; transient host buffers (`emitter`, `last_composite`) are skipped and rebuilt
/// deterministically on [`SaturnVdp::post_load_restore`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SaturnVdp {
    pub vdp1: Vdp1,
    pub vdp2: Vdp2,
    pub video_cfg: SaturnVideoConfig,
    /// Total frames composited via [`SaturnVdp::render_frame`].
    pub frames_rendered: u64,

    #[cfg_attr(feature = "serde", serde(skip))]
    pub emitter: SaturnWgp1Emitter,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub last_composite: SaturnCompositeOutput,
    #[cfg_attr(feature = "serde", serde(skip))]
    composite_fresh: bool,
}

impl Default for SaturnVdp {
    fn default() -> Self {
        Self::new()
    }
}

impl SaturnVdp {
    pub fn new() -> Self {
        Self {
            vdp1: Vdp1::new(),
            vdp2: Vdp2::new(),
            video_cfg: SaturnVideoConfig::default(),
            frames_rendered: 0,
            emitter: SaturnWgp1Emitter::new(),
            last_composite: SaturnCompositeOutput::default(),
            composite_fresh: false,
        }
    }

    /// Resets VDP1, VDP2, frame counters, and transient GPU caches while preserving `video_cfg`.
    pub fn reset(&mut self) {
        self.vdp1.reset();
        self.vdp2.reset();
        self.frames_rendered = 0;
        self.emitter = SaturnWgp1Emitter::new();
        self.last_composite = SaturnCompositeOutput::default();
        self.composite_fresh = false;
    }

    /// Validates RAM sizes and rebuilds transient caches after SaveState deserialization.
    pub fn post_load_restore(&mut self) {
        self.vdp1.post_load_restore();
        self.vdp2.post_load_restore();
        self.video_cfg.internal_scale = clamp_internal_scale(self.video_cfg.internal_scale);
        self.emitter = SaturnWgp1Emitter::new();
        self.last_composite = SaturnCompositeOutput::default();
        self.composite_fresh = false;
    }

    /// Updates presentation / scaling / mesh / deinterlace settings.
    pub fn set_video_config(&mut self, cfg: SaturnVideoConfig) {
        self.video_cfg = cfg;
        self.video_cfg.internal_scale = clamp_internal_scale(cfg.internal_scale);
    }

    /// Sets PAL (`true`, 50 Hz) vs NTSC (`false`, 59.94 Hz) VDP2 timing.
    #[inline]
    pub fn set_pal(&mut self, is_pal: bool) {
        self.vdp2.is_pal = is_pal;
    }

    /// Writes a 16-bit VDP1 MMIO register, forwarding the active `mesh_smooth_alpha` setting.
    #[inline]
    pub fn vdp1_reg_write_u16(&mut self, addr: u32, val: u16) {
        self.vdp1
            .reg_write_u16(addr, val, self.video_cfg.mesh_smooth_alpha);
    }

    /// Reads a 16-bit VDP1 MMIO register.
    #[inline]
    pub fn vdp1_reg_read_u16(&self, addr: u32) -> u16 {
        self.vdp1.reg_read_u16(addr)
    }

    /// Manually swaps VDP1 double-buffered framebuffers (and triggers `PTMR=2` auto-draw).
    #[inline]
    pub fn vdp1_swap_framebuffers(&mut self) {
        self.vdp1
            .swap_framebuffers(self.video_cfg.mesh_smooth_alpha);
    }

    /// Advances VDP2 by one scanline, returning `true` when entering VBlank (and driving VDP1's
    /// VBlank framebuffer swap / erase / `PTMR=2` auto-draw).
    pub fn step_scanline(&mut self) -> bool {
        let entered_vblank = self.vdp2.step_scanline();
        if entered_vblank {
            self.vdp1.on_vblank_in(self.video_cfg.mesh_smooth_alpha);
        }
        entered_vblank
    }

    /// Renders the complete deterministic SW VDP2 + VDP1 composite into `self.last_composite`
    /// (updating both final SW RGBA8888 and split VDP2 back/front planes for `WGP1` Pass 1)
    /// while reusing persistent scratch buffers with zero per-frame heap allocations.
    pub fn render_frame(&mut self) -> &SaturnCompositeOutput {
        render_vdp2_composite_into(
            &mut self.vdp2,
            &self.vdp1,
            self.video_cfg.deinterlace,
            true,
            &mut self.last_composite,
        );
        self.composite_fresh = true;
        self.frames_rendered = self.frames_rendered.wrapping_add(1);
        &self.last_composite
    }

    /// Renders the current frame and presents it to a 2D [`VideoSink`] (`display_id = 0`).
    pub fn render_to_sink(&mut self, sink: &mut dyn VideoSink) {
        let field = self.vdp2.interlace_field();
        let comp = self.render_frame();
        let w = comp.width;
        let h = comp.height;
        if let Some(mut surf) = sink.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            let row_bytes = w as usize * 4;
            for y in 0..h {
                let src_off = y as usize * row_bytes;
                if let Some(dst_row) = surf.row_mut(y) {
                    dst_row.copy_from_slice(&comp.rgba[src_off..src_off + row_bytes]);
                }
            }
        }
        sink.present(0, w, h, PixelFormat::Rgba8888, field);
    }

    /// Clears `out` and emits the locked `WGP1` `SHADER_SATURN_VDP1` (`ShaderPipelineId = 6`)
    /// two-pass Virtual RTT (`rt = 1`) -> Primary Display (`rt = 0`) command stream.
    ///
    /// Uses the VDP1 primitive/texture snapshot captured at draw/swap completion so guest
    /// command-table overwrites for the following frame never truncate `WGP1`.
    pub fn emit_gpu_commands(&mut self, out: &mut GpuCommandBuffer, pipeline: ShaderPipelineId) {
        let (disp_w, disp_h) = self.vdp2.display_dimensions();
        if !self.composite_fresh
            || self.last_composite.width != disp_w
            || self.last_composite.height != disp_h
            || self.last_composite.rgba.len() != disp_w as usize * disp_h as usize * 4
        {
            render_vdp2_composite_into(
                &mut self.vdp2,
                &self.vdp1,
                self.video_cfg.deinterlace,
                true,
                &mut self.last_composite,
            );
        }
        self.composite_fresh = false;
        self.vdp2.ensure_cram_rgba_lut();
        let readback = self.vdp1.cpu_fb_read_requested;
        self.vdp1.cpu_fb_read_requested = false;
        let vdp1_snap = self.vdp1.active_captured_frame();
        self.emitter.emit_frame(
            out,
            pipeline,
            vdp1_snap,
            &self.vdp2,
            &self.last_composite,
            &self.video_cfg,
            readback,
        );
    }
}
