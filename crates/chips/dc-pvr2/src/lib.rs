// SPDX-License-Identifier: MIT
//! Clean-room Sega Dreamcast PowerVR2 CLX2 Coprocessor (`wasmulator-dc-pvr2`):
//! - **Tile Accelerator (TA)**: Complete 32B/64B Store-Queue & DMA FIFO parser handling Global
//!   Polygon/Modifier/Sprite headers, Vertex Types 0–17, `EndOfList (0x00)`, `UserTileClip (0x01)`,
//!   and `ObjectListSet (0x02)` across all 5 hardware polygon lists (`Opaque`, `OpaqueMV`,
//!   `Translucent`, `TranslucentMV`, `PunchThrough`).
//! - **Texture Decoder & 64-bit Content-Hash Cache**: Morton Z-order de-twiddling, VQ 256-entry
//!   2×2 codebook decompression, stride/non-twiddled layouts, YUV422, 4bpp/8bpp `PALETTE_RAM`,
//!   ARGB1555/RGB565/ARGB4444/BumpMap, and hardware mipmap offsets.
//! - **Holly / SPG / Display / Fog / Palette Registers & `8 MiB` VRAM**: Complete MMIO register
//!   bank (`ID = 0x17FD_11DB`), 64-bit linear & 32-bit bank-interleaved VRAM views, SPG scanline
//!   timing, and Virtual RTT detection.
//! - **Deterministic Software Reference PowerVR2 Rasterizer**: Per-pixel OIT depth-sorted
//!   translucency, 2-volume shadow/modifier mask, punch-through alpha test, 128-entry fog table +
//!   per-vertex fog, offset/specular RGB, and point/bilinear texture filtering.
//! - **Locked `WGP1` Emitter** (`DC_PVR2_PIPELINE_RAW = 5`): Emits `64`-byte `DcPvr2Vertex`,
//!   `96`-byte `SetUniforms(slot = 0)`, `512`-byte `SetUniforms(slot = 1)` fog table,
//!   `DC_TEX_FLAG`, and `BindVirtualRtt`/`CaptureVirtualRtt`.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod emitter;
pub mod raster;
pub mod regs;
pub mod ta;
pub mod texture;
pub mod vram;

#[cfg(test)]
mod tests;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{GpuCommandBuffer, ShaderPipelineId};

pub use emitter::{
    clamp_internal_scale, dc_pipeline_flags, display_ctrl_bits, encode_fog_table_slot1,
    encode_inv_w_depth, pack_mv_pipeline_flags, pack_pipeline_flags, DcPvr2Vertex, DcUniformSlot0,
    DcVideoConfig, DcVirtualRttSlot, DcVirtualRttTracker, DcWgp1Emitter,
    CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK, DC_PVR2_PIPELINE_RAW, INDEX_FORMAT_U16, INDEX_FORMAT_U32,
    MAX_VIRTUAL_RTTS, SHADER_DC_PVR2_UNIFORM_SLOT0_BYTES, SHADER_DC_PVR2_UNIFORM_SLOT1_BYTES,
    SHADER_DC_PVR2_VERTEX_STRIDE, TEX_FORMAT_RGBA8888, TOPOLOGY_TRIANGLE_LIST,
};
pub use raster::{blend_pvr2, read_display_vram_rgba8888, SwRasterizer, MAX_OIT_LAYERS_PER_PIXEL};
pub use regs::{
    decode_argb1555, decode_argb4444, decode_rgb565, encode_argb1555, encode_argb4444,
    encode_rgb565, reg, FbReadFormat, FbWriteFormat, PaletteFormat, Pvr2Interrupts, Pvr2Regs,
    RegWriteEffect, FOG_TABLE_ENTRIES, PALETTE_RAM_ENTRIES, PVR2_ID_VALUE, PVR2_REVISION_VALUE,
};
pub use ta::{
    decode_packed_argb, decode_uv16, encode_uv16, ta_cmd_end_of_list, ta_cmd_object_list_set,
    ta_cmd_polygon_global, ta_cmd_sprite_global, ta_cmd_user_tile_clip, ta_vtx_type0, ta_vtx_type3,
    ta_vtx_type17_mv, ColorType, ListType, ModifierMode, PolygonGlobal, TaModifierTri, TaTriangle,
    TaVertex, TileAccelerator, TileClipRect, MAX_TA_MODIFIER_TRIS, MAX_TA_TRIANGLES,
};
pub use texture::{
    compute_texture_content_hash, dc_tex_flag, decode_bumpmap, decode_mipmap_chain_rgba8888,
    decode_texture_rgba8888, decode_yuv422_pair, dim_log2, mipmap_base_offset, twiddle_index,
    CachedDcTexture, DcTextureCache, PvrPixelFormat, TextureDescriptor, MIP_OFFSET_16BPP,
    MIP_OFFSET_4BPP, MIP_OFFSET_8BPP, MIP_OFFSET_VQ,
};
pub use vram::{
    ceil_f32, floor_f32, fract_f32, log2_f32, map_32bit_to_64bit, map_64bit_to_32bit, norm_to_u8,
    pow2_i32, xxhash64, Pvr2Vram, PVR2_VRAM_BYTES, PVR2_VRAM_MASK, VRAM_DIRTY_WORDS,
    VRAM_PAGE_SHIFT,
};

/// Unified Dreamcast PowerVR2 CLX2 Coprocessor combining Holly/SPG/Fog/Palette registers,
/// `8 MiB` VRAM, Tile Accelerator, deterministic SW reference rasterizer, and `WGP1` emitter.
///
/// Guest silicon state (`regs`, `vram`, `ta`, `rtt_tracker`, `irqs`, `video_cfg`, `frame_rendered`)
/// is serialized cleanly via `serde`, while transient host caches (`tex_cache`, `rasterizer`,
/// `emitter`) are skipped and rebuilt transparently via [`Pvr2::post_load_restore`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Pvr2 {
    pub regs: Pvr2Regs,
    pub vram: Pvr2Vram,
    pub ta: TileAccelerator,
    pub rtt_tracker: DcVirtualRttTracker,
    pub irqs: Pvr2Interrupts,
    pub video_cfg: DcVideoConfig,
    /// True once `STARTRENDER` has triggered at least once since the last `consume_render_ready`.
    pub render_ready: bool,
    /// Total frames rendered via `STARTRENDER`.
    pub frames_rendered: u64,

    #[cfg_attr(feature = "serde", serde(skip))]
    pub tex_cache: DcTextureCache,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub rasterizer: SwRasterizer,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub emitter: DcWgp1Emitter,

    /// Per-frame `WGP1` command stream snapshotted at `STARTRENDER` (before guest `TA_LIST_INIT`
    /// wipes `self.ta`), accumulating multi-`STARTRENDER` RTT + primary passes in one frame.
    #[cfg_attr(feature = "serde", serde(skip))]
    captured_wgp1: GpuCommandBuffer,
    /// True once at least one `STARTRENDER` has populated `captured_wgp1`.
    #[cfg_attr(feature = "serde", serde(skip))]
    has_captured_wgp1: bool,
    /// When true, the next `STARTRENDER` resets `captured_wgp1` to begin a fresh frame.
    #[cfg_attr(feature = "serde", serde(skip))]
    wgp1_reset_next: bool,
    /// Number of passes accumulated in the current `captured_wgp1` frame.
    #[cfg_attr(feature = "serde", serde(skip))]
    captured_wgp1_passes: u32,
    /// Texture content hashes uploaded into `captured_wgp1` that have not yet been delivered
    /// via `emit_gpu_commands` (re-marked unloaded if overwritten without being presented).
    #[cfg_attr(feature = "serde", serde(skip))]
    wgp1_unflushed_tex_hashes: alloc::vec::Vec<u64>,
}

impl Default for Pvr2 {
    fn default() -> Self {
        Self::new()
    }
}

impl Pvr2 {
    /// Creates a new PowerVR2 CLX2 instance with `8 MiB` VRAM and `640×480` VGA defaults.
    pub fn new() -> Self {
        Self {
            regs: Pvr2Regs::new(),
            vram: Pvr2Vram::new(),
            ta: TileAccelerator::new(),
            rtt_tracker: DcVirtualRttTracker::new(0),
            irqs: Pvr2Interrupts::default(),
            video_cfg: DcVideoConfig::default(),
            render_ready: false,
            frames_rendered: 0,
            tex_cache: DcTextureCache::new(),
            rasterizer: SwRasterizer::new(),
            emitter: DcWgp1Emitter::new(),
            captured_wgp1: GpuCommandBuffer::with_capacity(4096),
            has_captured_wgp1: false,
            wgp1_reset_next: false,
            captured_wgp1_passes: 0,
            wgp1_unflushed_tex_hashes: alloc::vec::Vec::new(),
        }
    }

    /// Resets all PowerVR2 registers, VRAM, TA lists, interrupts, and host caches while
    /// preserving `video_cfg`.
    pub fn reset(&mut self) {
        self.regs = Pvr2Regs::new();
        self.vram.reset();
        self.ta.list_init();
        self.rtt_tracker.reset(0);
        self.irqs = Pvr2Interrupts::default();
        self.render_ready = false;
        self.frames_rendered = 0;
        self.tex_cache.clear();
        self.rasterizer = SwRasterizer::new();
        self.emitter = DcWgp1Emitter::new();
        self.captured_wgp1.clear();
        self.has_captured_wgp1 = false;
        self.wgp1_reset_next = false;
        self.captured_wgp1_passes = 0;
        self.wgp1_unflushed_tex_hashes.clear();
    }

    /// Re-initializes transient host caches and validates VRAM/table invariants after SaveState load.
    pub fn post_load_restore(&mut self) {
        self.regs.post_load_restore();
        self.vram.post_load_restore();
        self.video_cfg.internal_scale = clamp_internal_scale(self.video_cfg.internal_scale);
        self.tex_cache = DcTextureCache::new();
        self.rasterizer = SwRasterizer::new();
        self.emitter = DcWgp1Emitter::new();
        self.captured_wgp1 = GpuCommandBuffer::with_capacity(4096);
        self.has_captured_wgp1 = false;
        self.wgp1_reset_next = false;
        self.captured_wgp1_passes = 0;
        self.wgp1_unflushed_tex_hashes = alloc::vec::Vec::new();
    }

    /// Updates presentation / scaling / OIT / modifier-volume configuration.
    pub fn set_video_config(&mut self, cfg: DcVideoConfig) {
        self.video_cfg = cfg;
        self.video_cfg.internal_scale = clamp_internal_scale(cfg.internal_scale);
    }

    /// Sets the primary display framebuffer VRAM origin (`render_target_id = 0`).
    pub fn set_primary_fb_addr(&mut self, vram_addr: u32) {
        self.rtt_tracker.primary_fb_addr = vram_addr & PVR2_VRAM_MASK;
    }

    /// Consumes and clears all pending PowerVR2 / Holly interrupt flags.
    #[inline]
    pub fn take_interrupts(&mut self) -> Pvr2Interrupts {
        self.irqs.take_all()
    }

    /// Reads a 32-bit PowerVR2 MMIO register (`0x005F_8000..=0x005F_9FFF` or `0x0000..=0x1FFF`).
    #[inline]
    pub fn mmio_read_u32(&self, addr: u32) -> u32 {
        self.regs.read_u32(addr)
    }

    /// Writes a 32-bit PowerVR2 MMIO register and executes any hardware side-effect
    /// (`SOFTRESET`, `TA_LIST_INIT`, `TA_LIST_CONT`, `STARTRENDER`).
    pub fn mmio_write_u32(&mut self, addr: u32, val: u32) {
        match self.regs.write_u32(addr, val) {
            RegWriteEffect::SoftReset(bits) => {
                if (bits & 1) != 0 {
                    self.ta.list_init();
                }
                if (bits & 2) != 0 {
                    self.render_ready = false;
                }
            }
            RegWriteEffect::TaListInit => {
                self.ta.list_init();
            }
            RegWriteEffect::TaListContinue => {
                self.ta.list_continue();
            }
            RegWriteEffect::StartRender => {
                self.start_render(true);
            }
            RegWriteEffect::PaletteDirty | RegWriteEffect::FogDirty | RegWriteEffect::None => {}
        }
    }

    /// Submits one 32-byte Store-Queue burst into the TA Polygon FIFO (`0x1000_0000`).
    #[inline]
    pub fn ta_submit_32b(&mut self, bytes: &[u8; 32]) {
        self.ta.submit_32b(bytes, &mut self.irqs);
    }

    /// Submits one 32-byte TA packet as `8 × u32` words into the TA Polygon FIFO.
    #[inline]
    pub fn ta_submit_words(&mut self, words: &[u32; 8]) {
        self.ta.submit_words(words, &mut self.irqs);
    }

    /// Submits an arbitrary DMA byte stream into the TA Polygon FIFO.
    #[inline]
    pub fn ta_submit_dma(&mut self, bytes: &[u8]) {
        self.ta.submit_dma(bytes, &mut self.irqs);
    }

    /// Submits a single 32-bit word into the TA Polygon FIFO.
    #[inline]
    pub fn ta_submit_u32(&mut self, word: u32) {
        self.ta.submit_u32(word, &mut self.irqs);
    }

    /// Submits a 32-byte burst to the TA YUV420→YUV422 macroblock converter (`0x1080_0000`),
    /// writing decoded YUV422 data into VRAM at `TA_YUV_TEX_BASE`.
    pub fn ta_submit_yuv_32b(&mut self, bytes: &[u8; 32]) {
        let dst = self
            .regs
            .ta_yuv_tex_base
            .wrapping_add(self.regs.ta_yuv_tex_cnt.wrapping_mul(32));
        self.vram.write64_slice(dst, bytes);
        self.regs.ta_yuv_tex_cnt = self.regs.ta_yuv_tex_cnt.wrapping_add(1);
        let u_blocks = (self.regs.ta_yuv_tex_ctrl & 0x3F) + 1;
        let v_blocks = ((self.regs.ta_yuv_tex_ctrl >> 8) & 0x3F) + 1;
        // 16×16 YUV420 macroblock = 384 bytes = 12 × 32B packets
        let expected_packets = u_blocks * v_blocks * 12;
        if self.regs.ta_yuv_tex_cnt >= expected_packets {
            self.regs.ta_yuv_tex_cnt = 0;
            self.irqs.end_of_yuv = true;
        }
    }

    /// Executes a `STARTRENDER` pass: classifies primary (`rt = 0`) vs off-screen Virtual RTT
    /// (`rt = 1..=8`) targets, snapshots/appends the locked `WGP1` pass before subsequent
    /// `TA_LIST_INIT` calls clear `self.ta`, optionally runs the deterministic SW reference
    /// rasterizer (writing RGBA8888 & VRAM `FB_W_SOF1`), and raises `EndOfRenderIsp`/`Tsp`/`Video` IRQs.
    pub fn start_render(&mut self, run_sw_rasterizer: bool) {
        // Classify double-buffered display frames (`rt = 0`) vs off-screen Virtual RTT (`rt = 1..=8`):
        // A pass writing to the active display SOF (`FB_R_SOF1`/`FB_R_SOF2`) OR to a display-sized
        // framebuffer that is not already an active off-screen RTT texture maps to primary `rt = 0`.
        let fb_w_addr = self.regs.fb_w_sof1 & PVR2_VRAM_MASK;
        let fb_r1_addr = self.regs.fb_r_sof1 & PVR2_VRAM_MASK;
        let fb_r2_addr = self.regs.fb_r_sof2 & PVR2_VRAM_MASK;
        let interlaced = (self.regs.spg_control & (1 << 4)) != 0;
        let (disp_w, disp_h) = self.regs.display_dimensions();
        let (raw_w, raw_h) = self.regs.raw_display_dimensions();
        let (rend_w, rend_h) = self.regs.render_dimensions();

        let matches_display_sof =
            fb_w_addr == fb_r1_addr || (interlaced && fb_w_addr == fb_r2_addr);
        let matches_display_size =
            (rend_w == disp_w && rend_h == disp_h) || (rend_w == raw_w && rend_h == raw_h);
        let is_existing_rtt = self.rtt_tracker.find_rtt_for_texture(fb_w_addr).is_some();

        if matches_display_sof || (matches_display_size && !is_existing_rtt) {
            self.rtt_tracker.primary_fb_addr = fb_w_addr;
            if matches_display_sof && is_existing_rtt {
                self.rtt_tracker.deactivate_addr(fb_w_addr);
            }
        } else if self.rtt_tracker.primary_fb_addr == fb_w_addr {
            // Avoid colliding an off-screen RTT at address 0 with the initial default primary_fb_addr.
            self.rtt_tracker.primary_fb_addr = fb_r1_addr;
        }

        // Snapshot/append WGP1 BEFORE SwRasterizer modifies VRAM and BEFORE guest calls TA_LIST_INIT!
        if self.wgp1_reset_next || self.captured_wgp1_passes >= (MAX_VIRTUAL_RTTS as u32 + 1) {
            for hash in self.wgp1_unflushed_tex_hashes.drain(..) {
                self.tex_cache.mark_unloaded(hash);
            }
            self.captured_wgp1.clear();
            self.captured_wgp1_passes = 0;
            self.wgp1_reset_next = false;
        }
        let rt_id = self.emitter.emit_frame_tracked(
            &mut self.captured_wgp1,
            ShaderPipelineId::DcPvr2,
            &self.ta,
            &self.regs,
            &self.vram,
            &mut self.tex_cache,
            &mut self.rtt_tracker,
            &self.video_cfg,
            Some(&mut self.wgp1_unflushed_tex_hashes),
        );
        self.has_captured_wgp1 = true;
        self.captured_wgp1_passes = self.captured_wgp1_passes.saturating_add(1);
        if rt_id == 0 {
            self.wgp1_reset_next = true;
        }

        if run_sw_rasterizer {
            self.rasterizer.render_scene_with_options(
                &self.ta,
                &self.regs,
                &mut self.vram,
                &mut self.tex_cache,
                self.video_cfg.modifier_volumes_enabled,
                self.video_cfg.oit_enabled,
                rt_id >= 1,
            );
        }
        self.render_ready = true;
        self.frames_rendered = self.frames_rendered.wrapping_add(1);
        self.irqs.end_of_render_isp = true;
        self.irqs.end_of_render_tsp = true;
        self.irqs.end_of_render_video = true;
    }

    /// Clears `out` and emits the deterministic locked `WGP1` `SHADER_DC_PVR2` (`5`) command stream.
    ///
    /// When `STARTRENDER` has captured one or more passes (e.g., off-screen RTT + primary display),
    /// copies the captured `STARTRENDER` snapshot (surviving mid-frame `TA_LIST_INIT` wipes and
    /// preserving the last completed frame across frames without `STARTRENDER`). Falls back to
    /// emitting directly from `self.ta` if `start_render` was never called.
    pub fn emit_gpu_commands(&mut self, out: &mut GpuCommandBuffer, pipeline: ShaderPipelineId) {
        if self.has_captured_wgp1 && pipeline == ShaderPipelineId::DcPvr2 {
            *out = self.captured_wgp1.clone();
            self.wgp1_unflushed_tex_hashes.clear();
            self.wgp1_reset_next = true;
            return;
        }
        out.clear();
        self.emit_gpu_pass(out, pipeline);
    }

    /// Appends the current TA render pass into `out` (supports multi-`STARTRENDER` Virtual RTT
    /// + primary display passes within a single `GpuCommandBuffer`).
    pub fn emit_gpu_pass(&mut self, out: &mut GpuCommandBuffer, pipeline: ShaderPipelineId) {
        self.emitter.emit_frame(
            out,
            pipeline,
            &self.ta,
            &self.regs,
            &self.vram,
            &mut self.tex_cache,
            &mut self.rtt_tracker,
            &self.video_cfg,
        );
    }

    /// Advances the Sync Pulse Generator (SPG) by one scanline, updating `SPG_STATUS` and IRQs.
    #[inline]
    pub fn step_scanline(&mut self) {
        self.regs.step_scanline(&mut self.irqs);
    }

    /// Reads the active display framebuffer out of VRAM (`FB_R_SOF1`/`FB_R_CTRL`/`FB_R_SIZE`)
    /// as `(width, height, rgba8888)`.
    #[inline]
    pub fn read_display_rgba8888(&self) -> (u16, u16, alloc::vec::Vec<u8>) {
        read_display_vram_rgba8888(&self.regs, &self.vram)
    }

    // ---- VRAM Read/Write Helpers (64-bit linear & 32-bit interleaved) ----

    #[inline]
    pub fn vram64_read_u32(&mut self, addr: u32) -> u32 {
        let _ = self.rtt_tracker.request_cpu_readback(addr);
        self.vram.read64_u32(addr)
    }

    #[inline]
    pub fn vram64_write_u32(&mut self, addr: u32, val: u32) {
        self.vram.write64_u32(addr, val);
    }

    #[inline]
    pub fn vram32_read_u32(&mut self, addr: u32) -> u32 {
        let mapped = map_32bit_to_64bit(addr) as u32;
        let _ = self.rtt_tracker.request_cpu_readback(mapped);
        self.vram.read32_area_u32(addr)
    }

    #[inline]
    pub fn vram32_write_u32(&mut self, addr: u32, val: u32) {
        self.vram.write32_area_u32(addr, val);
    }
}
