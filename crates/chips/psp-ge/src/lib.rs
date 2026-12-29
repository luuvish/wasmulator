// SPDX-License-Identifier: MIT
//! Clean-room PSP GE/GU 3D Command Processor, `WGP1` `SHADER_PSP_GU` Emitter,
//! Virtual EDRAM RTT Tracker, and Software 3D Reference Rasterizer (`wasmulator-psp-ge`).

#![forbid(unsafe_code)]

pub mod dl;
pub mod emitter;
pub mod regs;
pub mod sw_raster;
pub mod texture;
pub mod vertex;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::GpuCommandBuffer;

pub use dl::{
    DisplayListProcessor, FlatGeMemory, GeCallFrame, GeCallback, GeEvent, GeListStatus, GeMemory,
    GeStepMetrics, NoopGeCallback, DEFAULT_MAX_DL_STEPS,
};
pub use emitter::{
    attr_bits, clamp_internal_scale, encode_uniform_slot0, gu_flags, pack_attr0_from_state,
    pack_psp_gu_attr0, pack_rgba_u32, unpack_psp_gu_attr0, BatchTexture, DecodedUniformSlot0,
    DrawBatch, GeFrame, PassClearState, PspGuVertex, VirtualRttSlot, VirtualRttTracker,
    Wgp1Emitter, CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK, INDEX_FORMAT_U16, INDEX_FORMAT_U32,
    MAX_FRAME_BATCHES, MAX_FRAME_INDICES, MAX_FRAME_PASS_CLEARS, MAX_FRAME_VERTICES,
    SHADER_PSP_GU_UNIFORM_SLOT0_BYTES, SHADER_PSP_GU_VERTEX_STRIDE, TOPOLOGY_TRIANGLE_LIST,
};
pub use regs::{
    cmd, encode_ge_float24, ge_float24, is_edram_addr, normalize_edram_or_ram_addr, pack_ge_cmd,
    unpack_rgb24, BlendOp, ClutPixelFormat, ColorTestFunc, CompareFunc, FrameBufferPixelFormat,
    GeLight, GeState, LightKind, LightType, PatchPrimType, PrimType, StencilOp, TexFunc,
    TexMapMode, TexProjMode, TexturePixelFormat, GE_CALL_STACK_DEPTH, GE_CLUT_RAM_BYTES,
    MAT4X3_IDENTITY, MAT4X4_IDENTITY, MAX_VIRTUAL_RTTS, PSP_EDRAM_BASE, PSP_EDRAM_SIZE,
    PSP_SCREEN_HEIGHT, PSP_SCREEN_WIDTH,
};
pub use sw_raster::SwRasterizer;
pub use texture::{
    compute_texture_hash, decode_ge_texture, execute_cload, lookup_clut, swizzle_16x8,
    tex_upload_flags, texture_upload_flags, unpack_4444, unpack_5551, unpack_5650, unpack_8888,
    unswizzle_16x8, DecodedTexture, TextureCache, TEX_FORMAT_RGBA8888,
};
pub use vertex::{
    bspline_cubic_basis, evaluate_bbox, execute_bezier, execute_prim, execute_spline,
    fetch_raw_vertex, mul_mat4x3_point, mul_mat4x3_vec, mul_mat4x4_point,
    transform_and_light_vertex, DecodedRawVertex, GeDrawMetrics, VertexFormat,
};

/// Unified PSP GE/GU 3D engine combining guest register/CLUT/display-list state (serialized via
/// `serde`) with transient host-only texture cache, frame staging, `WGP1` emitter, and SW3D
/// reference rasterizer (skipped during guest snapshot serialization).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PspGe {
    pub state: GeState,
    pub dl: DisplayListProcessor,
    pub rtt_tracker: VirtualRttTracker,
    pub internal_scale: u8,

    // Transient host-only runtime state (excluded from guest SaveStates)
    #[serde(skip)]
    pub frame: GeFrame,
    #[serde(skip)]
    pub tex_cache: TextureCache,
    #[serde(skip)]
    pub emitter: Wgp1Emitter,
    #[serde(skip)]
    pub sw_raster: SwRasterizer,
    #[serde(skip)]
    pub edram_sync_dirty: bool,
}

impl Default for PspGe {
    fn default() -> Self {
        Self::new()
    }
}

impl PspGe {
    /// Creates a new PSP GE engine at `1×` internal scale (`480 × 272`).
    pub fn new() -> Self {
        Self {
            state: GeState::new(),
            dl: DisplayListProcessor::new(),
            rtt_tracker: VirtualRttTracker::new(PSP_EDRAM_BASE),
            internal_scale: 1,
            frame: GeFrame::with_capacity(4096, 8192),
            tex_cache: TextureCache::new(),
            emitter: Wgp1Emitter::new(),
            sw_raster: SwRasterizer::new(),
            edram_sync_dirty: false,
        }
    }

    /// Resets all guest state and clears host caches/buffers.
    pub fn reset(&mut self) {
        self.state.reset();
        self.dl.reset();
        self.rtt_tracker.reset(PSP_EDRAM_BASE);
        self.frame.clear();
        self.tex_cache.clear();
        self.sw_raster.clear_primary([0, 0, 0, 255], 1.0, 0);
        self.edram_sync_dirty = false;
    }

    /// Re-initializes transient host scratch buffers after loading a guest `serde` snapshot.
    pub fn post_load_restore(&mut self) {
        self.internal_scale = clamp_internal_scale(self.internal_scale);
        self.frame = GeFrame::with_capacity(4096, 8192);
        self.tex_cache = TextureCache::new();
        self.emitter = Wgp1Emitter::new();
        self.sw_raster = SwRasterizer::new();
        self.edram_sync_dirty = false;
    }

    /// Configures the `1×..=4×` internal resolution scale encoded into `SHADER_PSP_GU` Uniform Slot 0.
    pub fn set_internal_scale(&mut self, scale: u8) {
        self.internal_scale = clamp_internal_scale(scale);
    }

    /// Updates the primary display framebuffer EDRAM address (`render_target_id = 0`),
    /// remapping any current-frame clears and draw batches already recorded for `fbp` from
    /// their Virtual RTT slot (`1..=8`) to `0` while displacing any earlier `0` draws cleanly.
    pub fn set_primary_fbp(&mut self, fbp: u32) {
        self.rtt_tracker.swap_primary_fbp_and_remap(
            fbp,
            &mut self.frame,
            self.state.fbw,
            self.state.fb_psm,
        );
    }

    /// Finalizes double/triple-buffered back-buffer promotion before WGP1 emission or SW3D render.
    pub fn finalize_frame_targets(&mut self) {
        self.rtt_tracker
            .promote_swapchain_backbuffer(&mut self.frame);
    }

    /// Clears the staged frame draw batches before processing a new frame's display lists.
    pub fn begin_frame(&mut self) {
        self.frame.clear();
        self.edram_sync_dirty = false;
    }

    /// Returns work metrics recorded by the most recent display-list execution step.
    #[inline]
    pub const fn last_step_metrics(&self) -> GeStepMetrics {
        self.dl.last_step_metrics()
    }

    /// Resets the session-wide uploaded `xxhash64` texture deduplication cache.
    pub fn clear_texture_cache(&mut self) {
        self.tex_cache.clear();
    }

    /// Enqueues and immediately runs a display list to completion/stall using the default no-op
    /// callback handler.
    pub fn execute_list<M: GeMemory>(
        &mut self,
        mem: &mut M,
        list_addr: u32,
        stall_addr: u32,
    ) -> GeListStatus {
        let mut noop = NoopGeCallback;
        self.execute_list_with_callback(mem, list_addr, stall_addr, &mut noop, DEFAULT_MAX_DL_STEPS)
    }

    /// Enqueues and steps a display list with a static-dispatch [`GeCallback`] and explicit step limit.
    pub fn execute_list_with_callback<M: GeMemory, C: GeCallback>(
        &mut self,
        mem: &mut M,
        list_addr: u32,
        stall_addr: u32,
        cb: &mut C,
        max_steps: usize,
    ) -> GeListStatus {
        self.dl.start_list(list_addr, stall_addr);
        let status = self.dl.step_list_with_sw_raster(
            mem,
            &mut self.state,
            &mut self.frame,
            &mut self.tex_cache,
            &mut self.rtt_tracker,
            Some(&mut self.sw_raster),
            cb,
            self.internal_scale,
            max_steps,
        );
        if self.dl.last_step_metrics().drew_geometry {
            self.edram_sync_dirty = true;
        }
        status
    }

    /// Updates a stalled display list's stall address and continues executing.
    pub fn update_stall_and_step<M: GeMemory, C: GeCallback>(
        &mut self,
        mem: &mut M,
        new_stall_addr: u32,
        cb: &mut C,
        max_steps: usize,
    ) -> GeListStatus {
        self.dl.update_stall_addr(new_stall_addr);
        let status = self.dl.step_list_with_sw_raster(
            mem,
            &mut self.state,
            &mut self.frame,
            &mut self.tex_cache,
            &mut self.rtt_tracker,
            Some(&mut self.sw_raster),
            cb,
            self.internal_scale,
            max_steps,
        );
        if self.dl.last_step_metrics().drew_geometry {
            self.edram_sync_dirty = true;
        }
        status
    }

    /// Rasterizes pending `self.frame` geometry via `SwRasterizer` and writes color (`FBP`) and
    /// 16-bit depth (`ZBP`) back into guest EDRAM so guest CPU readbacks (e.g. `GEBENCH`
    /// coverage probes) observe accurate pixels deterministically.
    pub fn flush_sw_to_edram<M: GeMemory>(&mut self, mem: &mut M) {
        if !self.edram_sync_dirty || self.frame.is_empty() {
            self.edram_sync_dirty = false;
            return;
        }
        // Seed any non-cleared target from guest EDRAM first so CPU-written pixels are preserved.
        if self.frame.touches_target(0) && !self.frame.has_color_clear_for(0) {
            self.sw_raster.seed_color_from_mem(
                mem,
                self.rtt_tracker.primary_fbp,
                self.state.fbw,
                self.state.fb_psm,
                0,
                (PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT),
            );
        }
        for slot in self.rtt_tracker.slots() {
            if slot.active
                && self.frame.touches_target(slot.id)
                && !self.frame.has_color_clear_for(slot.id)
            {
                self.sw_raster.seed_color_from_mem(
                    mem,
                    slot.fbp,
                    slot.fbw,
                    slot.psm,
                    slot.id,
                    (slot.width, slot.height),
                );
            }
        }

        self.sw_raster
            .render_frame(&self.frame, &self.tex_cache, &self.rtt_tracker);

        if self.frame.touches_target(0) {
            self.sw_raster.writeback_color_to_mem(
                mem,
                self.rtt_tracker.primary_fbp,
                self.state.fbw,
                self.state.fb_psm,
                0,
            );
        }
        for slot in self.rtt_tracker.slots() {
            if slot.active && self.frame.touches_target(slot.id) {
                self.sw_raster
                    .writeback_color_to_mem(mem, slot.fbp, slot.fbw, slot.psm, slot.id);
            }
        }
        let z_rt = self
            .frame
            .batches
            .last()
            .map(|b| b.render_target_id)
            .unwrap_or(0);
        self.sw_raster
            .writeback_depth_to_mem(mem, &self.state, z_rt);
        self.edram_sync_dirty = false;
    }

    /// Notifies the Virtual EDRAM RTT tracker that guest CPU code read from `edram_addr`,
    /// causing the next `CaptureVirtualRtt` for that slot to set `flags |= 0x0100`.
    pub fn request_edram_cpu_readback(&mut self, edram_addr: u32) -> Option<u32> {
        self.rtt_tracker.request_cpu_readback(edram_addr)
    }

    /// Emits the deterministic `WGP1` v1 `SHADER_PSP_GU` (`ShaderPipelineId::PspGu = 2`) stream
    /// for the current frame into `out`.
    pub fn emit_gpu_commands(&mut self, out: &mut GpuCommandBuffer) {
        self.finalize_frame_targets();
        self.emitter.emit_gpu_commands(
            out,
            &self.frame,
            &mut self.tex_cache,
            &mut self.rtt_tracker,
            self.internal_scale,
        );
    }

    /// Renders the current frame into the internal `480 × 272` RGBA8888 software reference buffer.
    pub fn render_software_3d(&mut self) -> &[u8] {
        self.finalize_frame_targets();
        self.sw_raster
            .render_frame(&self.frame, &self.tex_cache, &self.rtt_tracker);
        self.sw_raster.color_rgba8888()
    }
}
