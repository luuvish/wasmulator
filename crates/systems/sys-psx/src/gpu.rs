// SPDX-License-Identifier: MIT
//! Clean-room PS1 Graphics Processing Unit (`GP0` `0x1F80_1810` / `GP1` `0x1F80_1814`):
//! - Full `1 MiB` (`1024 × 512` 16-bit) VRAM + `GP0`/`GP1` command packet FIFO
//! - Software 2D/3D rasterizer into `1 MiB` VRAM (for headless CLI / PNG / TUI / 2D presentation)
//! - Deterministic `WGP1` `SHADER_PSX_3D` (`ShaderPipelineId::Psx3d = 3`) command emitter strictly
//!   matching `#57` & `apps/web/src/renderer/{psx-3d-shaders,gpu-command-decoder}.ts`:
//!   - Locked 48-byte (`12 × f32 LE`) vertex layout + 64-byte Uniform Slot 0
//!   - Official `1×–4×` scaling + PGXP high-precision vertices side-tracked from COP2 GTE
//!   - 4/8/15-bit CLUT & direct textures with 64-bit content hashing & exact 15-bit STP alpha
//!   - All 4 semi-transparency blend modes (incl. 2-pass Mode 2 `B - F` for mixed STP textures)
//!   - Mask bit check/set, GP0(E2) texture window, 4×4 PSX Bayer dithering, 24-bit True Color
//!   - `1 MiB` VRAM GPU->GPU Virtual RTT IDs `1..=8` with async CPU readback flag (`0x0100`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    GpuCommandBuffer, InterlaceField, PixelFormat, ShaderPipelineId, VideoSink,
};
use wasmulator_cpu_mips_r3000a::{GteState, PgxpVertex};

use crate::profile::PsxVideoOptions;

/// PS1 Interrupt bit for VBlank (`IRQ0`).
pub const IRQ_VBLANK: u32 = 1 << 0;
/// PS1 Interrupt bit for GPU `GP0(0x1F)` command (`IRQ1`).
pub const IRQ_GPU: u32 = 1 << 1;

/// PS1 VRAM horizontal width in 16-bit halfwords (`1024`).
pub const VRAM_WIDTH: usize = 1024;
/// PS1 VRAM vertical height in scanlines (`512`).
pub const VRAM_HEIGHT: usize = 512;
/// PS1 VRAM halfword count (`1024 × 512 = 524,288` halfwords = `1 MiB`).
pub const VRAM_HALFWORDS: usize = VRAM_WIDTH * VRAM_HEIGHT;
/// PS1 VRAM byte size (`1 MiB`).
pub const VRAM_BYTES: usize = VRAM_HALFWORDS * 2;

/// Locked `SHADER_PSX_3D` vertex stride (`48` bytes = `12 × f32 LE`).
pub const PSX_3D_VERTEX_STRIDE_BYTES: u16 = 48;
/// Locked `SHADER_PSX_3D` Uniform Slot 0 size (`64` bytes).
pub const PSX_3D_UNIFORM_SLOT0_BYTES: usize = 64;

/// Exact PS1 4×4 hardware Bayer dither matrix matching `apps/web::PSX_BAYER_4X4_TABLE`.
const PSX_BAYER_4X4: [i32; 16] = [
    -4, 0, -3, 1, //
    2, -2, 3, -1, //
    -3, 1, -4, 0, //
    3, -1, 2, -2, //
];

/// Locked `SHADER_PSX_3D` vertex `attr.x` flag bits (`#57` / `PSX_3D_ATTR_BIT`).
pub mod psx_attr_bit {
    pub const TEXTURED: u32 = 1 << 0;
    pub const RAW_TEXTURE: u32 = 1 << 1;
    pub const SEMI_TRANSPARENT: u32 = 1 << 2;
    pub const SEMI_MODE_SHIFT: u32 = 3;
    pub const DITHER: u32 = 1 << 5;
    pub const GOURAUD: u32 = 1 << 6;
    pub const CHECK_MASK: u32 = 1 << 7;
    pub const SET_MASK: u32 = 1 << 8;
    pub const TEX_DEPTH_SHIFT: u32 = 9;
    pub const ALPHA_TEST_DISCARD: u32 = 1 << 11;
}

/// Locked `SHADER_PSX_3D` Uniform Slot 0 `psx_flags` bits (`#57` / `PSX_3D_FLAG_BIT`).
pub mod psx_flag_bit {
    pub const PGXP_ENABLED: u32 = 1 << 0;
    pub const DITHER_ENABLED: u32 = 1 << 1;
    pub const TRUE_COLOR_24: u32 = 1 << 2;
    pub const MASK_CHECK: u32 = 1 << 3;
    pub const FORCE_MASK: u32 = 1 << 4;
    pub const TEXTURE_DISABLE: u32 = 1 << 5;
    pub const INTERLACED_BOB: u32 = 1 << 6;
    pub const OPAQUE_PASS_ONLY: u32 = 1 << 7;
    pub const SEMI_PASS_ONLY: u32 = 1 << 8;
}

/// Locked `SHADER_PSX_3D` `BindPipeline(3, flags)` bits (`#57` / `PSX_PIPELINE_FLAG`).
pub mod psx_pipe_flag {
    pub const BLEND_OPAQUE: u16 = 0;
    pub const BLEND_HALF_ADD: u16 = 1;
    pub const BLEND_ADD: u16 = 2;
    pub const BLEND_SUBTRACT: u16 = 3;
    pub const BLEND_ADD_QUARTER: u16 = 4;
    pub const MASK_CHECK: u16 = 1 << 3;
    pub const FORCE_MASK: u16 = 1 << 4;
    pub const OPAQUE_ONLY: u16 = 1 << 5;
    pub const SEMI_ONLY: u16 = 1 << 6;
    pub const DEPTH_TEST: u16 = 1 << 7;
}

/// Locked `CaptureVirtualRtt` async CPU readback opt-in bit (`0x0100`).
pub const CAPTURE_RTT_ASYNC_READBACK: u16 = 1 << 8;

/// Topology constants matching `apps/web::GpuPrimitiveTopology`.
const TOPO_LINE_LIST: u32 = 1;
const TOPO_TRIANGLE_LIST: u32 = 3;

/// Cached PGXP entry associating an integer GTE `(sx, sy)` with high-precision `(x, y, z, w)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct PgxpCacheEntry {
    sx: i16,
    sy: i16,
    vertex: PgxpVertex,
}

/// Virtual VRAM Render-To-Texture slot descriptor (`1..=8`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct VirtualRttSlot {
    active: bool,
    x: u16,
    y: u16,
    w: u16,
    h: u16,
    readback_requested: bool,
}

/// Active VRAM transfer state for `GP0(A0)` CPU->VRAM or `GP0(C0)` VRAM->CPU.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum VramTransferMode {
    #[default]
    None,
    CpuToVram {
        dst_x: u16,
        dst_y: u16,
        width: u16,
        height: u16,
        cur_x: u16,
        cur_y: u16,
    },
    VramToCpu {
        src_x: u16,
        src_y: u16,
        width: u16,
        height: u16,
        cur_x: u16,
        cur_y: u16,
    },
}

/// Single parsed vertex ready for both software rasterization and `WGP1` `SHADER_PSX_3D`.
#[derive(Copy, Clone, Debug)]
struct DrawVertex {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
    r: u8,
    g: u8,
    b: u8,
    u: u8,
    v: u8,
    has_pgxp: bool,
}

/// Recorded draw call buffered within the current frame for deterministic `WGP1` emission.
#[derive(Clone, Debug)]
struct WgpDrawOp {
    render_target_id: u32,
    topology: u32,
    pipeline_flags: u16,
    blend_mode: u32,
    tex_window: u32,
    draw_area: [u16; 4], // [x1, y1, x2, y2]
    tex_hash: Option<u64>,
    virtual_rtt_bind: Option<u32>,
    vertices: Vec<[f32; 12]>,
}

/// Pending texture upload deduplicated by 64-bit content hash for the current frame.
#[derive(Clone, Debug)]
struct WgpTexUpload {
    content_hash: u64,
    width: u16,
    height: u16,
    tex_flags: u16,
    rgba: Vec<u8>,
}

/// Pending Virtual RTT capture operation for the current frame.
#[derive(Copy, Clone, Debug)]
struct WgpRttCapture {
    rtt_id: u32,
    flags: u16,
    width: u16,
    height: u16,
}

/// Guest-only serializable register & timing state of [`PsxGpu`] (VRAM is saved in `"GPU_VRAM"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PsxGpuRegState {
    pub gpustat_texpage: u32,
    pub tex_window: u32,
    pub draw_area_x1: u16,
    pub draw_area_y1: u16,
    pub draw_area_x2: u16,
    pub draw_area_y2: u16,
    pub draw_offset_x: i16,
    pub draw_offset_y: i16,
    pub force_set_mask: bool,
    pub check_mask: bool,
    pub allow_tex_disable: bool,
    pub rect_tex_x_flip: bool,
    pub rect_tex_y_flip: bool,
    pub display_disabled: bool,
    pub dma_direction: u8,
    pub disp_vram_x: u16,
    pub disp_vram_y: u16,
    pub h_disp_start: u16,
    pub h_disp_end: u16,
    pub v_disp_start: u16,
    pub v_disp_end: u16,
    pub hres1: u8,
    pub hres2: u8,
    pub vres: bool,
    pub is_pal_video: bool,
    pub color_depth_24: bool,
    pub interlace: bool,
    pub reverse_flag: bool,
    pub irq_flag: bool,
    pub odd_field: bool,
    pub gpuread_latch: u32,
    pub cmd_fifo: Vec<u32>,
    pub cmd_expected: usize,
    pub cmd_polyline: bool,
    pub cmd_polyline_gouraud: bool,
    transfer: VramTransferMode,
    pgxp_cache: Vec<PgxpCacheEntry>,
    pgxp_cursor: usize,
    virtual_rtts: [VirtualRttSlot; 8],
    pub clear_rgba: u32,
    pub frame_clear_pending: bool,
    pub vram_display_dirty: bool,
}

/// Cached texture page entry `(tpage_word, clut_word) -> (content_hash, width, height)`.
type TexPageCacheEntry = ((u16, u16), (u64, u16, u16));

/// Complete PlayStation 1 GPU (`1 MiB` VRAM + SW2D/3D rasterizer + `WGP1` `SHADER_PSX_3D`).
pub struct PsxGpu {
    /// `1 MiB` (`1024 × 512`) 16-bit VRAM (`0xABGR1555`, bit 15 = mask / STP).
    pub vram: Vec<u16>,
    /// Guest register & FIFO state.
    pub reg: PsxGpuRegState,
    /// Active video presentation options (scale, PGXP, dither, 24-bit, Bob).
    pub video_options: PsxVideoOptions,
    /// When `true`, rasterizes primitives directly into `vram` for headless CLI/PNG/TUI.
    pub software_3d_enabled: bool,
    /// Per-frame recorded `WGP1` texture uploads & draw calls (cleared every `begin_frame`).
    wgp_textures: Vec<WgpTexUpload>,
    wgp_uploaded_hashes: Vec<u64>,
    /// Fast `(tpage_word, clut_word) -> (hash, w, h)` cache cleared whenever VRAM changes.
    tex_page_cache: Vec<TexPageCacheEntry>,
    wgp_draws: Vec<WgpDrawOp>,
    wgp_rtt_captures: Vec<WgpRttCapture>,
    /// Last frame telemetry for `DebugInspector`.
    pub last_primitives_drawn: u32,
    pub last_wgp1_commands: u32,
    pub last_wgp1_bytes: u32,
    /// Set whenever a GP0 polygon command completes while PGXP is enabled so `PsxBus` can sync GTE.
    pub pgxp_sync_requested: bool,
}

impl Default for PsxGpu {
    fn default() -> Self {
        Self::new(PsxVideoOptions::default(), true)
    }
}

impl PsxGpu {
    pub fn new(video_options: PsxVideoOptions, software_3d_enabled: bool) -> Self {
        Self {
            vram: vec![0u16; VRAM_HALFWORDS],
            reg: PsxGpuRegState {
                gpustat_texpage: 0,
                tex_window: 0,
                draw_area_x1: 0,
                draw_area_y1: 0,
                draw_area_x2: 319,
                draw_area_y2: 239,
                draw_offset_x: 0,
                draw_offset_y: 0,
                force_set_mask: false,
                check_mask: false,
                allow_tex_disable: false,
                rect_tex_x_flip: false,
                rect_tex_y_flip: false,
                display_disabled: false,
                dma_direction: 0,
                disp_vram_x: 0,
                disp_vram_y: 0,
                h_disp_start: 0x260,
                h_disp_end: 0xC60,
                v_disp_start: 0x10,
                v_disp_end: 0x100,
                hres1: 1, // 320 px default
                hres2: 0,
                vres: false, // 240 lines default
                is_pal_video: false,
                color_depth_24: false,
                interlace: false,
                reverse_flag: false,
                irq_flag: false,
                odd_field: false,
                gpuread_latch: 0,
                cmd_fifo: Vec::with_capacity(16),
                cmd_expected: 0,
                cmd_polyline: false,
                cmd_polyline_gouraud: false,
                transfer: VramTransferMode::None,
                pgxp_cache: vec![PgxpCacheEntry::default(); 256],
                pgxp_cursor: 0,
                virtual_rtts: [VirtualRttSlot::default(); 8],
                clear_rgba: 0xFF00_0000,
                frame_clear_pending: true,
                vram_display_dirty: false,
            },
            video_options: video_options.clamped(),
            software_3d_enabled,
            wgp_textures: Vec::with_capacity(32),
            wgp_uploaded_hashes: Vec::with_capacity(32),
            tex_page_cache: Vec::with_capacity(32),
            wgp_draws: Vec::with_capacity(256),
            wgp_rtt_captures: Vec::with_capacity(8),
            last_primitives_drawn: 0,
            last_wgp1_commands: 0,
            last_wgp1_bytes: 0,
            pgxp_sync_requested: false,
        }
    }

    pub fn reset(&mut self) {
        self.vram.fill(0);
        self.gp1_reset();
        self.wgp_textures.clear();
        self.wgp_uploaded_hashes.clear();
        self.tex_page_cache.clear();
        self.wgp_draws.clear();
        self.wgp_rtt_captures.clear();
        self.last_primitives_drawn = 0;
        self.last_wgp1_commands = 0;
        self.last_wgp1_bytes = 0;
        self.pgxp_sync_requested = false;
    }

    fn gp1_reset(&mut self) {
        self.reg.gpustat_texpage = 0;
        self.reg.tex_window = 0;
        self.reg.draw_area_x1 = 0;
        self.reg.draw_area_y1 = 0;
        self.reg.draw_area_x2 = 319;
        self.reg.draw_area_y2 = 239;
        self.reg.draw_offset_x = 0;
        self.reg.draw_offset_y = 0;
        self.reg.force_set_mask = false;
        self.reg.check_mask = false;
        self.reg.allow_tex_disable = false;
        self.reg.rect_tex_x_flip = false;
        self.reg.rect_tex_y_flip = false;
        self.reg.display_disabled = false;
        self.reg.dma_direction = 0;
        self.reg.disp_vram_x = 0;
        self.reg.disp_vram_y = 0;
        self.reg.h_disp_start = 0x260;
        self.reg.h_disp_end = 0xC60;
        self.reg.v_disp_start = 0x10;
        self.reg.v_disp_end = 0x100;
        self.reg.hres1 = 1;
        self.reg.hres2 = 0;
        self.reg.vres = false;
        self.reg.is_pal_video = false;
        self.reg.color_depth_24 = false;
        self.reg.interlace = false;
        self.reg.reverse_flag = false;
        self.reg.irq_flag = false;
        self.reg.odd_field = false;
        self.reg.gpuread_latch = 0;
        self.reg.cmd_fifo.clear();
        self.reg.cmd_expected = 0;
        self.reg.cmd_polyline = false;
        self.reg.cmd_polyline_gouraud = false;
        self.reg.transfer = VramTransferMode::None;
        for e in &mut self.reg.pgxp_cache {
            *e = PgxpCacheEntry::default();
        }
        self.reg.pgxp_cursor = 0;
        self.reg.virtual_rtts = [VirtualRttSlot::default(); 8];
        self.reg.clear_rgba = 0xFF00_0000;
        self.reg.frame_clear_pending = true;
        self.reg.vram_display_dirty = false;
    }

    /// Starts a new frame's WGP1 command recording batch.
    pub fn begin_frame(&mut self) {
        self.wgp_textures.clear();
        self.wgp_uploaded_hashes.clear();
        self.tex_page_cache.clear();
        self.wgp_draws.clear();
        self.wgp_rtt_captures.clear();
        self.reg.frame_clear_pending = false;
    }

    /// Toggles odd/even interlace field at VBlank.
    pub fn on_vblank(&mut self) {
        self.reg.odd_field = !self.reg.odd_field;
    }

    /// Records the latest PGXP vertices from COP2 GTE (`SXY0..2`) into the side-channel table.
    pub fn record_pgxp_from_gte(&mut self, gte: &GteState) {
        if !self.video_options.pgxp_enabled || !gte.pgxp_enabled {
            return;
        }
        for i in 0..3 {
            let v = gte.pgxp_sxy[i];
            if v.valid && v.w.is_finite() && v.w > 0.0001 {
                let sx = gte.sxy[i][0];
                let sy = gte.sxy[i][1];
                self.record_pgxp_vertex(sx, sy, v);
            }
        }
    }

    /// Explicitly records a single PGXP high-precision projected vertex `(sx, sy) -> PgxpVertex`.
    pub fn record_pgxp_vertex(&mut self, sx: i16, sy: i16, vertex: PgxpVertex) {
        if !vertex.valid || !vertex.w.is_finite() || vertex.w <= 0.0001 {
            return;
        }
        // Update existing matching entry if already cached to avoid duplicates.
        for entry in &mut self.reg.pgxp_cache {
            if entry.vertex.valid && entry.sx == sx && entry.sy == sy {
                entry.vertex = vertex;
                return;
            }
        }
        let idx = self.reg.pgxp_cursor % self.reg.pgxp_cache.len();
        self.reg.pgxp_cache[idx] = PgxpCacheEntry { sx, sy, vertex };
        self.reg.pgxp_cursor = (idx + 1) % self.reg.pgxp_cache.len();
    }

    fn lookup_pgxp(&self, sx: i16, sy: i16) -> Option<PgxpVertex> {
        if !self.video_options.pgxp_enabled {
            return None;
        }
        // Search newest-first for exact `(sx, sy)` match.
        let len = self.reg.pgxp_cache.len();
        for step in 0..len {
            let idx = (self.reg.pgxp_cursor + len - 1 - step) % len;
            let e = self.reg.pgxp_cache[idx];
            if e.vertex.valid && e.sx == sx && e.sy == sy {
                return Some(e.vertex);
            }
        }
        None
    }

    /// Returns active 1× display resolution `(width, height)` in `256..=640` × `240..=480`.
    pub fn display_dimensions(&self) -> (u16, u16) {
        let w = if self.reg.hres2 != 0 {
            368
        } else {
            match self.reg.hres1 & 3 {
                0 => 256,
                1 => 320,
                2 => 512,
                _ => 640,
            }
        };
        let h = if self.reg.vres && self.reg.interlace {
            480
        } else {
            240
        };
        (w, h)
    }

    /// Returns the exact PS1 GPU video dotclock divider (`53.2224 MHz / div`) for Timer 0 Dotclock.
    #[inline]
    pub const fn dotclock_divider(&self) -> u32 {
        if self.reg.hres2 != 0 {
            7 // 368px
        } else {
            match self.reg.hres1 & 3 {
                0 => 10, // 256px
                1 => 8,  // 320px
                2 => 5,  // 512px
                _ => 4,  // 640px
            }
        }
    }

    /// Reads `GPUSTAT` (`0x1F80_1814`).
    pub fn read_gpustat(&self) -> u32 {
        let mut s = self.reg.gpustat_texpage & 0x0000_07FF; // bits 0..=10
        if self.reg.force_set_mask {
            s |= 1 << 11;
        }
        if self.reg.check_mask {
            s |= 1 << 12;
        }
        if self.reg.interlace && self.reg.odd_field {
            s |= 1 << 13;
        }
        if self.reg.reverse_flag {
            s |= 1 << 14;
        }
        if (self.reg.gpustat_texpage & (1 << 11)) != 0 {
            s |= 1 << 15; // Texture disable
        }
        s |= u32::from(self.reg.hres2 & 1) << 16;
        s |= u32::from(self.reg.hres1 & 3) << 17;
        if self.reg.vres {
            s |= 1 << 19;
        }
        if self.reg.is_pal_video {
            s |= 1 << 20;
        }
        if self.reg.color_depth_24 {
            s |= 1 << 21;
        }
        if self.reg.interlace {
            s |= 1 << 22;
        }
        if self.reg.display_disabled {
            s |= 1 << 23;
        }
        if self.reg.irq_flag {
            s |= 1 << 24;
        }
        // Bit 25: DMA / Data Request
        let dma_req = match self.reg.dma_direction & 3 {
            0 => false,
            1 | 2 => true, // FIFO / CPU->GP0 always ready
            3 => matches!(self.reg.transfer, VramTransferMode::VramToCpu { .. }),
            _ => false,
        };
        if dma_req {
            s |= 1 << 25;
        }
        // Bits 26..28: Ready for cmd word, Ready to send VRAM to CPU, Ready for DMA block
        s |= 1 << 26;
        if matches!(self.reg.transfer, VramTransferMode::VramToCpu { .. }) {
            s |= 1 << 27;
        }
        s |= 1 << 28;
        s |= u32::from(self.reg.dma_direction & 3) << 29;
        if self.reg.odd_field {
            s |= 1 << 31;
        }
        s
    }

    /// Reads `GPUREAD` (`0x1F80_1810`): streams VRAM->CPU halfwords when active, else returns latch.
    pub fn read_gpuread(&mut self) -> u32 {
        if matches!(self.reg.transfer, VramTransferMode::VramToCpu { .. }) {
            let lo = self.pop_vram_read_u16();
            let hi = self.pop_vram_read_u16();
            return u32::from(lo) | (u32::from(hi) << 16);
        }
        self.reg.gpuread_latch
    }

    /// Side-effect-free peek of `GPUREAD`.
    pub const fn peek_gpuread(&self) -> u32 {
        self.reg.gpuread_latch
    }

    /// Writes a 32-bit command/data word to `GP1` (`0x1F80_1814`).
    pub fn write_gp1(&mut self, word: u32) {
        let cmd = (word >> 24) & 0xFF;
        let param = word & 0x00FF_FFFF;
        match cmd {
            0x00 => self.gp1_reset(),
            0x01 => {
                self.reg.cmd_fifo.clear();
                self.reg.cmd_expected = 0;
                self.reg.cmd_polyline = false;
                self.reg.transfer = VramTransferMode::None;
            }
            0x02 => {
                self.reg.irq_flag = false;
            }
            0x03 => {
                self.reg.display_disabled = (param & 1) != 0;
            }
            0x04 => {
                self.reg.dma_direction = (param & 3) as u8;
            }
            0x05 => {
                self.reg.disp_vram_x = (param & 0x3FE) as u16;
                self.reg.disp_vram_y = ((param >> 10) & 0x1FF) as u16;
            }
            0x06 => {
                self.reg.h_disp_start = (param & 0xFFF) as u16;
                self.reg.h_disp_end = ((param >> 12) & 0xFFF) as u16;
            }
            0x07 => {
                self.reg.v_disp_start = (param & 0x3FF) as u16;
                self.reg.v_disp_end = ((param >> 10) & 0x3FF) as u16;
            }
            0x08 => {
                self.reg.hres1 = (param & 0x03) as u8;
                self.reg.vres = (param & 0x04) != 0;
                self.reg.is_pal_video = (param & 0x08) != 0;
                self.reg.color_depth_24 = (param & 0x10) != 0;
                self.reg.interlace = (param & 0x20) != 0;
                self.reg.hres2 = ((param >> 6) & 0x01) as u8;
                self.reg.reverse_flag = (param & 0x80) != 0;
            }
            0x09 => {
                // GP1(0x09): Allow Texture Disable (controls whether GP0(E1)/tpage bit 11 writes GPUSTAT.15).
                self.reg.allow_tex_disable = (param & 1) != 0;
            }
            0x10..=0x1F => {
                self.reg.gpuread_latch = match param & 0x0F {
                    2 => self.reg.tex_window,
                    3 => {
                        u32::from(self.reg.draw_area_x1 & 0x3FF)
                            | (u32::from(self.reg.draw_area_y1 & 0x3FF) << 10)
                    }
                    4 => {
                        u32::from(self.reg.draw_area_x2 & 0x3FF)
                            | (u32::from(self.reg.draw_area_y2 & 0x3FF) << 10)
                    }
                    5 => {
                        let ox = (self.reg.draw_offset_x as u32) & 0x7FF;
                        let oy = (self.reg.draw_offset_y as u32) & 0x7FF;
                        ox | (oy << 11)
                    }
                    7 => 2, // GPU type = 2
                    _ => 0,
                };
            }
            _ => {}
        }
    }

    /// Writes a 32-bit word to `GP0` (`0x1F80_1810`); returns `IRQ_GPU` if `GP0(0x1F)` fired.
    pub fn write_gp0(&mut self, word: u32) -> u32 {
        // Active CPU->VRAM transfer streams raw halfwords directly into VRAM.
        if matches!(self.reg.transfer, VramTransferMode::CpuToVram { .. }) {
            self.push_vram_write_u16((word & 0xFFFF) as u16);
            if matches!(self.reg.transfer, VramTransferMode::CpuToVram { .. }) {
                self.push_vram_write_u16((word >> 16) as u16);
            }
            return 0;
        }

        if self.reg.cmd_expected == 0 && !self.reg.cmd_polyline {
            let cmd = (word >> 24) & 0xFF;
            // Handle single-word environment & control commands immediately.
            match cmd {
                0x00 => return 0, // NOP
                0x01 => {
                    self.tex_page_cache.clear();
                    return 0;
                }
                0x1F => {
                    self.reg.irq_flag = true;
                    return IRQ_GPU;
                }
                0xE1 => {
                    let mut tp = word & 0x0000_07FF;
                    if self.reg.allow_tex_disable && (word & (1 << 11)) != 0 {
                        tp |= 1 << 11;
                    }
                    self.reg.gpustat_texpage = tp;
                    self.reg.rect_tex_x_flip = (word & (1 << 12)) != 0;
                    self.reg.rect_tex_y_flip = (word & (1 << 13)) != 0;
                    return 0;
                }
                0xE2 => {
                    self.reg.tex_window = word & 0x000F_FFFF;
                    return 0;
                }
                0xE3 => {
                    self.reg.draw_area_x1 = (word & 0x3FF) as u16;
                    self.reg.draw_area_y1 = ((word >> 10) & 0x3FF) as u16;
                    return 0;
                }
                0xE4 => {
                    self.reg.draw_area_x2 = (word & 0x3FF) as u16;
                    self.reg.draw_area_y2 = ((word >> 10) & 0x3FF) as u16;
                    return 0;
                }
                0xE5 => {
                    self.reg.draw_offset_x = sign_extend_11(word & 0x7FF);
                    self.reg.draw_offset_y = sign_extend_11((word >> 11) & 0x7FF);
                    return 0;
                }
                0xE6 => {
                    self.reg.force_set_mask = (word & 1) != 0;
                    self.reg.check_mask = (word & 2) != 0;
                    return 0;
                }
                _ => {}
            }

            // Multi-word commands
            self.reg.cmd_fifo.clear();
            self.reg.cmd_fifo.push(word);
            if (0x20..=0x3F).contains(&cmd) && self.video_options.pgxp_enabled {
                // Yield immediately after header word so PsxMachine snapshots GTE PGXP vertices
                // before the polygon's final word dispatches `exec_polygon`.
                self.pgxp_sync_requested = true;
            }
            let (expected, polyline, gouraud) = gp0_command_length(cmd);
            if polyline {
                self.reg.cmd_polyline = true;
                self.reg.cmd_polyline_gouraud = gouraud;
                self.reg.cmd_expected = 0;
                return 0;
            }
            if expected <= 1 {
                self.execute_gp0_packet();
                return 0;
            }
            self.reg.cmd_expected = expected;
            return 0;
        }

        // Accumulate multi-word packet or polyline stream.
        if self.reg.cmd_polyline {
            if (word & 0xF000_F000) == 0x5000_5000 && self.reg.cmd_fifo.len() >= 3 {
                self.execute_gp0_polyline();
                self.reg.cmd_fifo.clear();
                self.reg.cmd_polyline = false;
            } else if self.reg.cmd_fifo.len() < 1024 {
                self.reg.cmd_fifo.push(word);
            }
            return 0;
        }

        self.reg.cmd_fifo.push(word);
        if self.reg.cmd_fifo.len() >= self.reg.cmd_expected {
            self.execute_gp0_packet();
            self.reg.cmd_fifo.clear();
            self.reg.cmd_expected = 0;
        }
        0
    }

    fn push_vram_write_u16(&mut self, half: u16) {
        if let VramTransferMode::CpuToVram {
            dst_x,
            dst_y,
            width,
            height,
            cur_x,
            cur_y,
        } = &mut self.reg.transfer
        {
            let x = (usize::from(*dst_x) + usize::from(*cur_x)) & (VRAM_WIDTH - 1);
            let y = (usize::from(*dst_y) + usize::from(*cur_y)) & (VRAM_HEIGHT - 1);
            let idx = y * VRAM_WIDTH + x;
            let allow = !self.reg.check_mask || (self.vram[idx] & 0x8000) == 0;
            if allow {
                self.vram[idx] = if self.reg.force_set_mask {
                    half | 0x8000
                } else {
                    half
                };
            }
            *cur_x += 1;
            if *cur_x >= *width {
                *cur_x = 0;
                *cur_y += 1;
                if *cur_y >= *height {
                    let dx = *dst_x;
                    let dy = *dst_y;
                    let w = *width;
                    let h = *height;
                    self.reg.transfer = VramTransferMode::None;
                    self.tex_page_cache.clear();
                    if self.overlaps_display(dx, dy, w, h) {
                        self.reg.vram_display_dirty = true;
                    }
                }
            }
        }
    }

    fn pop_vram_read_u16(&mut self) -> u16 {
        if let VramTransferMode::VramToCpu {
            src_x,
            src_y,
            width,
            height,
            cur_x,
            cur_y,
        } = &mut self.reg.transfer
        {
            let x = (usize::from(*src_x) + usize::from(*cur_x)) & (VRAM_WIDTH - 1);
            let y = (usize::from(*src_y) + usize::from(*cur_y)) & (VRAM_HEIGHT - 1);
            let val = self.vram[y * VRAM_WIDTH + x];
            *cur_x += 1;
            if *cur_x >= *width {
                *cur_x = 0;
                *cur_y += 1;
                if *cur_y >= *height {
                    self.reg.transfer = VramTransferMode::None;
                }
            }
            val
        } else {
            0
        }
    }

    fn overlaps_display(&self, x: u16, y: u16, w: u16, h: u16) -> bool {
        let (dw, dh) = self.display_dimensions();
        let x2 = x.saturating_add(w);
        let y2 = y.saturating_add(h);
        let dx2 = self.reg.disp_vram_x.saturating_add(dw);
        let dy2 = self.reg.disp_vram_y.saturating_add(dh);
        x < dx2 && x2 > self.reg.disp_vram_x && y < dy2 && y2 > self.reg.disp_vram_y
    }

    /// Resolves whether the current draw area targets the primary display (`0`) or an offscreen
    /// Virtual VRAM RTT slot (`1..=8`).
    fn resolve_active_render_target(&mut self) -> u32 {
        let x1 = self.reg.draw_area_x1;
        let y1 = self.reg.draw_area_y1;
        let x2 = self.reg.draw_area_x2;
        let y2 = self.reg.draw_area_y2;
        let w = x2.saturating_sub(x1).saturating_add(1);
        let h = y2.saturating_sub(y1).saturating_add(1);
        if self.overlaps_display(x1, y1, w, h) {
            return 0;
        }
        // Match or allocate a Virtual RTT slot `1..=8` for offscreen VRAM drawing!
        for (i, slot) in self.reg.virtual_rtts.iter().enumerate() {
            if slot.active && slot.x == x1 && slot.y == y1 {
                return (i + 1) as u32;
            }
        }
        for (i, slot) in self.reg.virtual_rtts.iter_mut().enumerate() {
            if !slot.active {
                *slot = VirtualRttSlot {
                    active: true,
                    x: x1,
                    y: y1,
                    w,
                    h,
                    readback_requested: false,
                };
                return (i + 1) as u32;
            }
        }
        // Reuse slot 1 deterministically if all 8 slots are occupied.
        self.reg.virtual_rtts[0] = VirtualRttSlot {
            active: true,
            x: x1,
            y: y1,
            w,
            h,
            readback_requested: false,
        };
        1
    }

    fn find_virtual_rtt_at(&self, x: u16, y: u16) -> Option<u32> {
        for (i, slot) in self.reg.virtual_rtts.iter().enumerate() {
            if slot.active
                && x >= slot.x
                && x < slot.x.saturating_add(slot.w)
                && y >= slot.y
                && y < slot.y.saturating_add(slot.h)
            {
                return Some((i + 1) as u32);
            }
        }
        None
    }

    fn execute_gp0_packet(&mut self) {
        if self.reg.cmd_fifo.is_empty() {
            return;
        }
        let w0 = self.reg.cmd_fifo[0];
        let cmd = (w0 >> 24) & 0xFF;
        match cmd {
            // GP0(0x02): Quick Fill Rectangle in VRAM
            0x02 => self.exec_fill_rect(),
            // GP0(0x20..=0x3F): Triangles & Quads (Flat/Gouraud, Textured/Untextured, Semi/Opaque)
            0x20..=0x3F => self.exec_polygon(cmd as u8),
            // GP0(0x40..=0x5F): Flat / Gouraud Lines (2-vertex)
            0x40..=0x5F => self.exec_line(cmd as u8),
            // GP0(0x60..=0x7F): Rectangles / Sprites
            0x60..=0x7F => self.exec_rect(cmd as u8),
            // GP0(0x80..=0x9F): VRAM-to-VRAM Blit
            0x80..=0x9F => self.exec_vram_to_vram(),
            // GP0(0xA0..=0xBF): CPU-to-VRAM Blit Setup
            0xA0..=0xBF => {
                if self.reg.cmd_fifo.len() >= 3 {
                    let dst = self.reg.cmd_fifo[1];
                    let dim = self.reg.cmd_fifo[2];
                    let dst_x = (dst & 0x3FF) as u16;
                    let dst_y = ((dst >> 16) & 0x1FF) as u16;
                    let width = {
                        let w = (dim & 0x3FF) as u16;
                        if w == 0 {
                            1024
                        } else {
                            w
                        }
                    };
                    let height = {
                        let h = ((dim >> 16) & 0x1FF) as u16;
                        if h == 0 {
                            512
                        } else {
                            h
                        }
                    };
                    self.reg.transfer = VramTransferMode::CpuToVram {
                        dst_x,
                        dst_y,
                        width,
                        height,
                        cur_x: 0,
                        cur_y: 0,
                    };
                }
            }
            // GP0(0xC0..=0xDF): VRAM-to-CPU Readback Setup
            0xC0..=0xDF if self.reg.cmd_fifo.len() >= 3 => {
                let src = self.reg.cmd_fifo[1];
                let dim = self.reg.cmd_fifo[2];
                let src_x = (src & 0x3FF) as u16;
                let src_y = ((src >> 16) & 0x1FF) as u16;
                let width = {
                    let w = (dim & 0x3FF) as u16;
                    if w == 0 {
                        1024
                    } else {
                        w
                    }
                };
                let height = {
                    let h = ((dim >> 16) & 0x1FF) as u16;
                    if h == 0 {
                        512
                    } else {
                        h
                    }
                };
                // Trigger non-blocking async CPU readback flag on matching Virtual RTT slot!
                if let Some(rtt_id) = self.find_virtual_rtt_at(src_x, src_y) {
                    let idx = (rtt_id - 1) as usize;
                    self.reg.virtual_rtts[idx].readback_requested = true;
                    self.wgp_rtt_captures.push(WgpRttCapture {
                        rtt_id,
                        flags: CAPTURE_RTT_ASYNC_READBACK,
                        width,
                        height,
                    });
                }
                self.reg.transfer = VramTransferMode::VramToCpu {
                    src_x,
                    src_y,
                    width,
                    height,
                    cur_x: 0,
                    cur_y: 0,
                };
            }
            _ => {}
        }
    }

    fn exec_fill_rect(&mut self) {
        if self.reg.cmd_fifo.len() < 3 {
            return;
        }
        let color = self.reg.cmd_fifo[0];
        let pos = self.reg.cmd_fifo[1];
        let dim = self.reg.cmd_fifo[2];
        let r = (color & 0xFF) as u8;
        let g = ((color >> 8) & 0xFF) as u8;
        let b = ((color >> 16) & 0xFF) as u8;
        let x0 = (pos & 0x3F0) as usize; // 16-pixel aligned on PS1 hardware
        let y0 = ((pos >> 16) & 0x1FF) as usize;
        let w = (((dim & 0x3FF) + 0x0F) & !0x0F) as usize;
        let h = ((dim >> 16) & 0x1FF) as usize;
        let px15 = rgb888_to_rgb555(r, g, b);

        for dy in 0..h {
            let y = (y0 + dy) & (VRAM_HEIGHT - 1);
            let row = y * VRAM_WIDTH;
            if x0 + w <= VRAM_WIDTH {
                self.vram[row + x0..row + x0 + w].fill(px15);
            } else {
                let first = VRAM_WIDTH - x0;
                self.vram[row + x0..row + VRAM_WIDTH].fill(px15);
                let rem = (w - first).min(VRAM_WIDTH);
                self.vram[row..row + rem].fill(px15);
            }
        }
        self.tex_page_cache.clear();

        if self.overlaps_display(x0 as u16, y0 as u16, w as u16, h as u16) {
            let clear_rgba =
                u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16) | 0xFF00_0000;
            let (dw, dh) = self.display_dimensions();
            if w >= usize::from(dw) && h >= usize::from(dh) && self.wgp_draws.is_empty() {
                self.reg.clear_rgba = clear_rgba;
                self.reg.frame_clear_pending = true;
            } else {
                // Emit filled untextured quad into WGP1 stream cleanly!
                self.push_wgp_solid_rect(x0 as f32, y0 as f32, w as f32, h as f32, r, g, b, false);
            }
        }
        self.last_primitives_drawn = self.last_primitives_drawn.saturating_add(1);
    }

    fn exec_vram_to_vram(&mut self) {
        if self.reg.cmd_fifo.len() < 4 {
            return;
        }
        let src = self.reg.cmd_fifo[1];
        let dst = self.reg.cmd_fifo[2];
        let dim = self.reg.cmd_fifo[3];
        let sx0 = (src & 0x3FF) as usize;
        let sy0 = ((src >> 16) & 0x1FF) as usize;
        let dx0 = (dst & 0x3FF) as usize;
        let dy0 = ((dst >> 16) & 0x1FF) as usize;
        let w = {
            let v = (dim & 0x3FF) as usize;
            if v == 0 {
                1024
            } else {
                v
            }
        };
        let h = {
            let v = ((dim >> 16) & 0x1FF) as usize;
            if v == 0 {
                512
            } else {
                v
            }
        };

        // PS1 GPU hardware copies VRAM-to-VRAM row-by-row top-to-bottom in-place via a
        // 16-halfword VRAM read/write burst buffer (preserving exact hardware overlap behavior).
        let mut line_buf = [0u16; 16];
        for row in 0..h {
            let sy = (sy0 + row) & (VRAM_HEIGHT - 1);
            let dy = (dy0 + row) & (VRAM_HEIGHT - 1);
            let srow = sy * VRAM_WIDTH;
            let drow = dy * VRAM_WIDTH;
            let mut col = 0usize;
            while col < w {
                let sx_cur = (sx0 + col) & (VRAM_WIDTH - 1);
                let chunk = (w - col).min(16 - (sx_cur & 15));
                for (i, slot) in line_buf.iter_mut().take(chunk).enumerate() {
                    let sx = (sx0 + col + i) & (VRAM_WIDTH - 1);
                    *slot = self.vram[srow + sx];
                }
                for (i, &px) in line_buf.iter().take(chunk).enumerate() {
                    let dx = (dx0 + col + i) & (VRAM_WIDTH - 1);
                    let dst_off = drow + dx;
                    if !self.reg.check_mask || (self.vram[dst_off] & 0x8000) == 0 {
                        self.vram[dst_off] = if self.reg.force_set_mask {
                            px | 0x8000
                        } else {
                            px
                        };
                    }
                }
                col += chunk;
            }
        }

        // Virtual RTT GPU->GPU copy tracking:
        self.tex_page_cache.clear();
        if let Some(src_rtt) = self.find_virtual_rtt_at(sx0 as u16, sy0 as u16) {
            self.wgp_rtt_captures.push(WgpRttCapture {
                rtt_id: src_rtt,
                flags: 0,
                width: w as u16,
                height: h as u16,
            });
            if self.overlaps_display(dx0 as u16, dy0 as u16, w as u16, h as u16) {
                self.push_wgp_rtt_blit(src_rtt, dx0 as f32, dy0 as f32, w as f32, h as f32);
            }
        } else if self.overlaps_display(dx0 as u16, dy0 as u16, w as u16, h as u16) {
            self.reg.vram_display_dirty = true;
        }
        self.last_primitives_drawn = self.last_primitives_drawn.saturating_add(1);
    }

    fn exec_polygon(&mut self, cmd: u8) {
        let gouraud = (cmd & 0x10) != 0;
        let is_quad = (cmd & 0x08) != 0;
        let textured = (cmd & 0x04) != 0;
        let semi = (cmd & 0x02) != 0;
        let raw_tex = (cmd & 0x01) != 0;
        let vcount = if is_quad { 4usize } else { 3usize };

        let mut verts = [DrawVertex {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
            r: 0,
            g: 0,
            b: 0,
            u: 0,
            v: 0,
            has_pgxp: false,
        }; 4];

        let mut cursor = 0usize;
        let base_color = self.reg.cmd_fifo[0];
        let mut clut_word = 0u16;
        let mut tpage_word = (self.reg.gpustat_texpage & 0x1FF) as u16;

        for (i, slot) in verts.iter_mut().take(vcount).enumerate() {
            let col = if i == 0 {
                cursor += 1;
                base_color
            } else if gouraud {
                let c = self.reg.cmd_fifo.get(cursor).copied().unwrap_or(base_color);
                cursor += 1;
                c
            } else {
                base_color
            };

            let xy = self.reg.cmd_fifo.get(cursor).copied().unwrap_or(0);
            cursor += 1;
            let raw_x = sign_extend_11(xy & 0x7FF);
            let raw_y = sign_extend_11((xy >> 16) & 0x7FF);

            let (vx, vy, vz, vw, has_pgxp) = if let Some(pgxp) = self.lookup_pgxp(raw_x, raw_y) {
                (
                    pgxp.x + f32::from(self.reg.draw_offset_x),
                    pgxp.y + f32::from(self.reg.draw_offset_y),
                    pgxp.z,
                    pgxp.w,
                    true,
                )
            } else {
                (
                    f32::from(raw_x) + f32::from(self.reg.draw_offset_x),
                    f32::from(raw_y) + f32::from(self.reg.draw_offset_y),
                    0.0,
                    1.0,
                    false,
                )
            };

            let (u, v) = if textured {
                let uv_word = self.reg.cmd_fifo.get(cursor).copied().unwrap_or(0);
                cursor += 1;
                if i == 0 {
                    clut_word = (uv_word >> 16) as u16;
                } else if i == 1 {
                    tpage_word = (uv_word >> 16) as u16;
                    // Textured polygon updates GPUSTAT texpage bits 0..8 and bit 11 (if allowed),
                    // preserving bits 9 (dither) and 10 (draw to display area).
                    let mut tp =
                        (self.reg.gpustat_texpage & 0x0600) | (u32::from(tpage_word) & 0x01FF);
                    if self.reg.allow_tex_disable && (tpage_word & (1 << 11)) != 0 {
                        tp |= 1 << 11;
                    }
                    self.reg.gpustat_texpage = tp;
                }
                ((uv_word & 0xFF) as u8, ((uv_word >> 8) & 0xFF) as u8)
            } else {
                (0, 0)
            };

            *slot = DrawVertex {
                x: vx,
                y: vy,
                z: vz,
                w: vw,
                r: (col & 0xFF) as u8,
                g: ((col >> 8) & 0xFF) as u8,
                b: ((col >> 16) & 0xFF) as u8,
                u,
                v,
                has_pgxp,
            };
        }

        let semi_mode = ((self.reg.gpustat_texpage >> 5) & 3) as u8;
        let tex_depth = ((self.reg.gpustat_texpage >> 7) & 3) as u8;
        let dither =
            (gouraud || (textured && !raw_tex)) && (self.reg.gpustat_texpage & (1 << 9)) != 0;

        // 1. Software rasterize into 1 MiB VRAM when SW3D is enabled.
        if self.software_3d_enabled {
            self.sw_rasterize_tri(
                verts[0], verts[1], verts[2], textured, raw_tex, semi, semi_mode, dither,
                tpage_word, clut_word,
            );
            if is_quad {
                self.sw_rasterize_tri(
                    verts[1], verts[2], verts[3], textured, raw_tex, semi, semi_mode, dither,
                    tpage_word, clut_word,
                );
            }
        }

        // 2. Record deterministic WGP1 SHADER_PSX_3D draw call(s).
        let tri_verts: Vec<DrawVertex> = if is_quad {
            vec![verts[0], verts[1], verts[2], verts[1], verts[2], verts[3]]
        } else {
            vec![verts[0], verts[1], verts[2]]
        };
        self.record_wgp_triangles(
            &tri_verts, textured, raw_tex, semi, semi_mode, dither, gouraud, tex_depth, tpage_word,
            clut_word,
        );

        self.last_primitives_drawn =
            self.last_primitives_drawn
                .saturating_add(if is_quad { 2 } else { 1 });
    }

    fn exec_line(&mut self, cmd: u8) {
        let gouraud = (cmd & 0x10) != 0;
        let semi = (cmd & 0x02) != 0;
        let c0 = self.reg.cmd_fifo[0];
        let p0 = self.reg.cmd_fifo.get(1).copied().unwrap_or(0);
        let (c1, p1) = if gouraud {
            (
                self.reg.cmd_fifo.get(2).copied().unwrap_or(c0),
                self.reg.cmd_fifo.get(3).copied().unwrap_or(p0),
            )
        } else {
            (c0, self.reg.cmd_fifo.get(2).copied().unwrap_or(p0))
        };
        self.emit_line_segment(c0, p0, c1, p1, gouraud, semi);
    }

    fn execute_gp0_polyline(&mut self) {
        let cmd = (self.reg.cmd_fifo[0] >> 24) as u8;
        let gouraud = self.reg.cmd_polyline_gouraud;
        let semi = (cmd & 0x02) != 0;
        let base_c = self.reg.cmd_fifo[0];

        let mut pts: Vec<(u32, u32)> = Vec::new();
        if gouraud {
            let mut i = 0usize;
            while i + 1 < self.reg.cmd_fifo.len() {
                pts.push((self.reg.cmd_fifo[i], self.reg.cmd_fifo[i + 1]));
                i += 2;
            }
        } else {
            for &p in self.reg.cmd_fifo.iter().skip(1) {
                pts.push((base_c, p));
            }
        }
        for pair in pts.windows(2) {
            self.emit_line_segment(pair[0].0, pair[0].1, pair[1].0, pair[1].1, gouraud, semi);
        }
    }

    fn emit_line_segment(&mut self, c0: u32, p0: u32, c1: u32, p1: u32, gouraud: bool, semi: bool) {
        let x0 = sign_extend_11(p0 & 0x7FF) + self.reg.draw_offset_x;
        let y0 = sign_extend_11((p0 >> 16) & 0x7FF) + self.reg.draw_offset_y;
        let x1 = sign_extend_11(p1 & 0x7FF) + self.reg.draw_offset_x;
        let y1 = sign_extend_11((p1 >> 16) & 0x7FF) + self.reg.draw_offset_y;
        let r0 = (c0 & 0xFF) as u8;
        let g0 = ((c0 >> 8) & 0xFF) as u8;
        let b0 = ((c0 >> 16) & 0xFF) as u8;
        let r1 = (c1 & 0xFF) as u8;
        let g1 = ((c1 >> 8) & 0xFF) as u8;
        let b1 = ((c1 >> 16) & 0xFF) as u8;
        let semi_mode = ((self.reg.gpustat_texpage >> 5) & 3) as u8;
        let dither = (self.reg.gpustat_texpage & (1 << 9)) != 0;

        if self.software_3d_enabled {
            self.sw_rasterize_line(
                x0, y0, r0, g0, b0, x1, y1, r1, g1, b1, semi, semi_mode, dither,
            );
        }

        // Emit LineList into WGP1
        let rt = self.resolve_active_render_target();
        let blend_mode = if semi { u32::from(semi_mode) + 1 } else { 0 };
        let pipe_flags = self.build_pipeline_flags(blend_mode as u16, false, false);
        let attr_bits = self.pack_attr_bits(false, false, semi, semi_mode, dither, gouraud, 2);
        let v0 = self.pack_wgp_vertex(
            rt,
            DrawVertex {
                x: f32::from(x0),
                y: f32::from(y0),
                z: 0.0,
                w: 1.0,
                r: r0,
                g: g0,
                b: b0,
                u: 0,
                v: 0,
                has_pgxp: false,
            },
            false,
            false,
            256.0,
            256.0,
            attr_bits,
        );
        let v1 = self.pack_wgp_vertex(
            rt,
            DrawVertex {
                x: f32::from(x1),
                y: f32::from(y1),
                z: 0.0,
                w: 1.0,
                r: r1,
                g: g1,
                b: b1,
                u: 0,
                v: 0,
                has_pgxp: false,
            },
            false,
            false,
            256.0,
            256.0,
            attr_bits,
        );
        self.wgp_draws.push(WgpDrawOp {
            render_target_id: rt,
            topology: TOPO_LINE_LIST,
            pipeline_flags: pipe_flags,
            blend_mode,
            tex_window: self.reg.tex_window,
            draw_area: [
                self.reg.draw_area_x1,
                self.reg.draw_area_y1,
                self.reg.draw_area_x2,
                self.reg.draw_area_y2,
            ],
            tex_hash: None,
            virtual_rtt_bind: None,
            vertices: vec![v0, v1],
        });
        self.last_primitives_drawn = self.last_primitives_drawn.saturating_add(1);
    }

    fn exec_rect(&mut self, cmd: u8) {
        let size_code = (cmd >> 3) & 3;
        let textured = (cmd & 0x04) != 0;
        let semi = (cmd & 0x02) != 0;
        let raw_tex = (cmd & 0x01) != 0;

        let color = self.reg.cmd_fifo[0];
        let r = (color & 0xFF) as u8;
        let g = ((color >> 8) & 0xFF) as u8;
        let b = ((color >> 16) & 0xFF) as u8;

        let xy = self.reg.cmd_fifo.get(1).copied().unwrap_or(0);
        let x0 = sign_extend_11(xy & 0x7FF) + self.reg.draw_offset_x;
        let y0 = sign_extend_11((xy >> 16) & 0x7FF) + self.reg.draw_offset_y;

        let mut cursor = 2usize;
        let (u0, v0, clut_word) = if textured {
            let uv = self.reg.cmd_fifo.get(cursor).copied().unwrap_or(0);
            cursor += 1;
            (
                (uv & 0xFF) as u8,
                ((uv >> 8) & 0xFF) as u8,
                (uv >> 16) as u16,
            )
        } else {
            (0, 0, 0)
        };

        let (w, h) = match size_code {
            0 => {
                let dim = self.reg.cmd_fifo.get(cursor).copied().unwrap_or(0);
                ((dim & 0x3FF) as i16, ((dim >> 16) & 0x1FF) as i16)
            }
            1 => (1, 1),
            2 => (8, 8),
            _ => (16, 16),
        };
        if w <= 0 || h <= 0 {
            return;
        }

        let tpage_word = (self.reg.gpustat_texpage & 0x1FF) as u16;
        let semi_mode = ((self.reg.gpustat_texpage >> 5) & 3) as u8;
        let tex_depth = ((self.reg.gpustat_texpage >> 7) & 3) as u8;

        if self.software_3d_enabled {
            self.sw_rasterize_rect(
                x0, y0, w, h, r, g, b, u0, v0, textured, raw_tex, semi, semi_mode, tpage_word,
                clut_word,
            );
        }

        let u1 = u0.saturating_add(w.min(255) as u8);
        let v1 = v0.saturating_add(h.min(255) as u8);
        let (ul, ur) = if self.reg.rect_tex_x_flip {
            let start = u0.saturating_add(1);
            (start, start.saturating_sub(w.min(255) as u8))
        } else {
            (u0, u1)
        };
        let (vt, vb) = if self.reg.rect_tex_y_flip {
            (v0, v0.saturating_sub(h.min(255) as u8))
        } else {
            (v0, v1)
        };

        let mk = |x: i16, y: i16, u: u8, v: u8| DrawVertex {
            x: f32::from(x),
            y: f32::from(y),
            z: 0.0,
            w: 1.0,
            r,
            g,
            b,
            u,
            v,
            has_pgxp: false,
        };
        let tl = mk(x0, y0, ul, vt);
        let tr = mk(x0 + w, y0, ur, vt);
        let bl = mk(x0, y0 + h, ul, vb);
        let br = mk(x0 + w, y0 + h, ur, vb);

        self.record_wgp_triangles(
            &[tl, tr, bl, tr, bl, br],
            textured,
            raw_tex,
            semi,
            semi_mode,
            false, // PS1 rectangles do not apply dithering
            false,
            tex_depth,
            tpage_word,
            clut_word,
        );
        self.last_primitives_drawn = self.last_primitives_drawn.saturating_add(1);
    }

    #[allow(clippy::too_many_arguments)]
    fn record_wgp_triangles(
        &mut self,
        verts: &[DrawVertex],
        textured: bool,
        raw_tex: bool,
        semi: bool,
        semi_mode: u8,
        dither: bool,
        gouraud: bool,
        tex_depth: u8,
        tpage_word: u16,
        clut_word: u16,
    ) {
        let rt = self.resolve_active_render_target();
        let tex_disabled = (self.reg.gpustat_texpage & (1 << 11)) != 0;
        let use_tex = textured && !tex_disabled;

        let mut tex_hash = None;
        let mut virtual_rtt_bind = None;
        let mut tex_w = 256.0f32;
        let mut tex_h = 256.0f32;
        let mut eff_depth = tex_depth & 3;

        if use_tex {
            let tpage_x = (tpage_word & 0x0F) * 64;
            let tpage_y = ((tpage_word >> 4) & 0x01) * 256;
            if let Some(rtt_id) = self.find_virtual_rtt_at(tpage_x, tpage_y) {
                if rtt_id != rt {
                    virtual_rtt_bind = Some(rtt_id);
                    eff_depth = 3; // PSX_TEX_DEPTH.VIRTUAL_RTT
                }
            }
            if virtual_rtt_bind.is_none() {
                let (hash, w, h) = self.ensure_wgp_texture(tpage_word, clut_word);
                tex_hash = Some(hash);
                tex_w = f32::from(w);
                tex_h = f32::from(h);
            }
        }

        let blend_mode = if semi { u32::from(semi_mode) + 1 } else { 0 };
        let attr_bits = self.pack_attr_bits(
            use_tex, raw_tex, semi, semi_mode, dither, gouraud, eff_depth,
        );

        let mut packed_verts = Vec::with_capacity(verts.len());
        for &v in verts {
            packed_verts
                .push(self.pack_wgp_vertex(rt, v, use_tex, raw_tex, tex_w, tex_h, attr_bits));
        }

        let draw_area = [
            self.reg.draw_area_x1,
            self.reg.draw_area_y1,
            self.reg.draw_area_x2,
            self.reg.draw_area_y2,
        ];

        // Mode 2 (`B - F`, blend_mode == 3) with textured semi-transparency needs exact 2-pass:
        // Pass 1: Opaque (`STP=0` texels), Pass 2: Subtract (`STP=1` texels).
        if use_tex && semi && blend_mode == 3 {
            let p1_flags = self.build_pipeline_flags(psx_pipe_flag::BLEND_OPAQUE, true, false);
            let p2_flags = self.build_pipeline_flags(psx_pipe_flag::BLEND_SUBTRACT, false, true);
            self.wgp_draws.push(WgpDrawOp {
                render_target_id: rt,
                topology: TOPO_TRIANGLE_LIST,
                pipeline_flags: p1_flags,
                blend_mode: 0,
                tex_window: self.reg.tex_window,
                draw_area,
                tex_hash,
                virtual_rtt_bind,
                vertices: packed_verts.clone(),
            });
            self.wgp_draws.push(WgpDrawOp {
                render_target_id: rt,
                topology: TOPO_TRIANGLE_LIST,
                pipeline_flags: p2_flags,
                blend_mode: 3,
                tex_window: self.reg.tex_window,
                draw_area,
                tex_hash,
                virtual_rtt_bind,
                vertices: packed_verts,
            });
        } else {
            let pipe_flags = self.build_pipeline_flags(blend_mode as u16, false, false);
            self.wgp_draws.push(WgpDrawOp {
                render_target_id: rt,
                topology: TOPO_TRIANGLE_LIST,
                pipeline_flags: pipe_flags,
                blend_mode,
                tex_window: self.reg.tex_window,
                draw_area,
                tex_hash,
                virtual_rtt_bind,
                vertices: packed_verts,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_wgp_solid_rect(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: u8,
        g: u8,
        b: u8,
        semi: bool,
    ) {
        let mk = |vx: f32, vy: f32| DrawVertex {
            x: vx,
            y: vy,
            z: 0.0,
            w: 1.0,
            r,
            g,
            b,
            u: 0,
            v: 0,
            has_pgxp: false,
        };
        let verts = [
            mk(x, y),
            mk(x + w, y),
            mk(x, y + h),
            mk(x + w, y),
            mk(x, y + h),
            mk(x + w, y + h),
        ];
        self.record_wgp_triangles(&verts, false, false, semi, 0, false, false, 2, 0, 0);
    }

    fn push_wgp_rtt_blit(&mut self, rtt_id: u32, dx: f32, dy: f32, w: f32, h: f32) {
        let attr_bits = self.pack_attr_bits(true, true, false, 0, false, false, 3);
        let mk = |x: f32, y: f32, u: f32, v: f32| -> [f32; 12] {
            let (ndc_x, ndc_y) = self.screen_to_ndc(0, x, y);
            [
                ndc_x,
                ndc_y,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                u,
                v,
                attr_bits as f32,
                0.0,
            ]
        };
        let tl = mk(dx, dy, 0.0, 0.0);
        let tr = mk(dx + w, dy, 1.0, 0.0);
        let bl = mk(dx, dy + h, 0.0, 1.0);
        let br = mk(dx + w, dy + h, 1.0, 1.0);
        let pipe_flags = self.build_pipeline_flags(0, false, false);
        self.wgp_draws.push(WgpDrawOp {
            render_target_id: 0,
            topology: TOPO_TRIANGLE_LIST,
            pipeline_flags: pipe_flags,
            blend_mode: 0,
            tex_window: 0,
            draw_area: [
                self.reg.draw_area_x1,
                self.reg.draw_area_y1,
                self.reg.draw_area_x2,
                self.reg.draw_area_y2,
            ],
            tex_hash: None,
            virtual_rtt_bind: Some(rtt_id),
            vertices: vec![tl, tr, bl, tr, bl, br],
        });
    }

    #[inline]
    fn screen_to_ndc(&self, render_target_id: u32, x: f32, y: f32) -> (f32, f32) {
        if (1..=8).contains(&render_target_id) {
            let slot = self.reg.virtual_rtts[(render_target_id - 1) as usize];
            if slot.active && slot.w > 0 && slot.h > 0 {
                let ndc_x = ((x - f32::from(slot.x)) / f32::from(slot.w)) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((y - f32::from(slot.y)) / f32::from(slot.h)) * 2.0;
                return (ndc_x, ndc_y);
            }
        }
        let (dw, dh) = self.display_dimensions();
        let dx = f32::from(self.reg.disp_vram_x);
        let dy = f32::from(self.reg.disp_vram_y);
        let ndc_x = ((x - dx) / f32::from(dw)) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((y - dy) / f32::from(dh)) * 2.0;
        (ndc_x, ndc_y)
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_wgp_vertex(
        &self,
        render_target_id: u32,
        v: DrawVertex,
        textured: bool,
        raw_tex: bool,
        tex_w: f32,
        tex_h: f32,
        attr_bits: u32,
    ) -> [f32; 12] {
        let (ndc_x, ndc_y) = self.screen_to_ndc(render_target_id, v.x, v.y);
        let (clip_x, clip_y, clip_z, clip_w, pgxp_depth) =
            if self.video_options.pgxp_enabled && v.has_pgxp && v.w > 0.0001 {
                let w = v.w;
                let ndc_z = ((v.z / 32768.0).clamp(0.0, 1.0)) * 2.0 - 1.0;
                (ndc_x * w, ndc_y * w, ndc_z * w, w, v.z)
            } else {
                (ndc_x, ndc_y, 0.0, 1.0, 0.0)
            };

        // For PSX modulated textures (`tex * color * 2.0`), 0x80 must map to exact 0.5 (1.0x).
        let denom = if textured && !raw_tex { 256.0 } else { 255.0 };
        let cr = (f32::from(v.r) / denom).clamp(0.0, 1.0);
        let cg = (f32::from(v.g) / denom).clamp(0.0, 1.0);
        let cb = (f32::from(v.b) / denom).clamp(0.0, 1.0);

        [
            clip_x,
            clip_y,
            clip_z,
            clip_w,
            cr,
            cg,
            cb,
            1.0,
            f32::from(v.u) / tex_w.max(1.0),
            f32::from(v.v) / tex_h.max(1.0),
            attr_bits as f32,
            pgxp_depth,
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_attr_bits(
        &self,
        textured: bool,
        raw_tex: bool,
        semi: bool,
        semi_mode: u8,
        dither: bool,
        gouraud: bool,
        tex_depth: u8,
    ) -> u32 {
        let mut bits = 0u32;
        if textured {
            bits |= psx_attr_bit::TEXTURED | psx_attr_bit::ALPHA_TEST_DISCARD;
        }
        if raw_tex {
            bits |= psx_attr_bit::RAW_TEXTURE;
        }
        if semi {
            bits |= psx_attr_bit::SEMI_TRANSPARENT;
        }
        bits |= u32::from(semi_mode & 3) << psx_attr_bit::SEMI_MODE_SHIFT;
        if dither {
            bits |= psx_attr_bit::DITHER;
        }
        if gouraud {
            bits |= psx_attr_bit::GOURAUD;
        }
        if self.reg.check_mask {
            bits |= psx_attr_bit::CHECK_MASK;
        }
        if self.reg.force_set_mask {
            bits |= psx_attr_bit::SET_MASK;
        }
        bits |= u32::from(tex_depth & 3) << psx_attr_bit::TEX_DEPTH_SHIFT;
        bits
    }

    fn build_pipeline_flags(&self, blend_mode: u16, opaque_only: bool, semi_only: bool) -> u16 {
        let mut f = blend_mode & 0x0007;
        if self.reg.check_mask {
            f |= psx_pipe_flag::MASK_CHECK;
        }
        if self.reg.force_set_mask {
            f |= psx_pipe_flag::FORCE_MASK;
        }
        if opaque_only {
            f |= psx_pipe_flag::OPAQUE_ONLY;
        }
        if semi_only {
            f |= psx_pipe_flag::SEMI_ONLY;
        }
        f
    }

    /// Decodes a `256×256` PSX texture page (4-bit CLUT, 8-bit CLUT, or 15-bit direct) into
    /// RGBA8888 with exact STP alpha encoding (`0x0000 -> 0`, `STP=0 -> 128`, `STP=1 -> 255`)
    /// and a deterministic 64-bit FNV-1a content hash.
    fn ensure_wgp_texture(&mut self, tpage_word: u16, clut_word: u16) -> (u64, u16, u16) {
        let key = (tpage_word & 0x01FF, clut_word);
        if let Some(&(_, cached)) = self.tex_page_cache.iter().find(|(k, _)| *k == key) {
            return cached;
        }
        let width = 256usize;
        let height = 256usize;
        let mut rgba = vec![0u8; width * height * 4];
        let depth = (tpage_word >> 7) & 3;
        let base_x = usize::from(tpage_word & 0x0F) * 64;
        let base_y = usize::from((tpage_word >> 4) & 1) * 256;
        let clut_x = usize::from(clut_word & 0x3F) * 16;
        let clut_y = usize::from((clut_word >> 6) & 0x1FF);

        for ty in 0..height {
            let vy = (base_y + ty) & (VRAM_HEIGHT - 1);
            let vrow = vy * VRAM_WIDTH;
            for tx in 0..width {
                let raw15 = match depth {
                    0 => {
                        // 4-bit CLUT
                        let vx = (base_x + (tx >> 2)) & (VRAM_WIDTH - 1);
                        let word = self.vram[vrow + vx];
                        let nibble = ((word >> ((tx & 3) * 4)) & 0xF) as usize;
                        let cx = (clut_x + nibble) & (VRAM_WIDTH - 1);
                        self.vram[clut_y * VRAM_WIDTH + cx]
                    }
                    1 => {
                        // 8-bit CLUT
                        let vx = (base_x + (tx >> 1)) & (VRAM_WIDTH - 1);
                        let word = self.vram[vrow + vx];
                        let idx = if (tx & 1) == 0 {
                            (word & 0xFF) as usize
                        } else {
                            (word >> 8) as usize
                        };
                        let cx = (clut_x + idx) & (VRAM_WIDTH - 1);
                        self.vram[clut_y * VRAM_WIDTH + cx]
                    }
                    _ => {
                        // 15-bit direct
                        let vx = (base_x + tx) & (VRAM_WIDTH - 1);
                        self.vram[vrow + vx]
                    }
                };
                let encoded = encode_texel15_to_rgba8(raw15);
                let dst = (ty * width + tx) * 4;
                rgba[dst..dst + 4].copy_from_slice(&encoded);
            }
        }

        let hash = hash_texture_64(&rgba, width as u16, height as u16, 0);
        if !self.wgp_uploaded_hashes.contains(&hash) {
            self.wgp_uploaded_hashes.push(hash);
            self.wgp_textures.push(WgpTexUpload {
                content_hash: hash,
                width: width as u16,
                height: height as u16,
                tex_flags: 0, // Clamp + Nearest
                rgba,
            });
        }
        let result = (hash, width as u16, height as u16);
        self.tex_page_cache.push((key, result));
        result
    }

    /// Emits the complete, deterministic `WGP1` `SHADER_PSX_3D` (`ShaderPipelineId::Psx3d = 3`)
    /// command stream for the current frame strictly matching `#57`.
    pub fn emit_wgp1(&mut self, out: &mut GpuCommandBuffer) {
        out.clear();
        let (disp_w, disp_h) = self.display_dimensions();
        let scale = u32::from(self.video_options.resolution_scale.clamp(1, 4));

        // If display VRAM was modified directly by CPU->VRAM or VRAM->VRAM with no 3D draws
        // clearing it, upload the 1× VRAM display region as a textured full-screen quad first!
        let mut bg_upload: Option<(u64, u16, u16, Vec<u8>)> = None;
        if self.reg.vram_display_dirty || (self.wgp_draws.is_empty() && !self.reg.display_disabled)
        {
            let mut rgba = vec![0u8; usize::from(disp_w) * usize::from(disp_h) * 4];
            self.extract_display_rgba(&mut rgba, disp_w, disp_h);
            // Only upload background if non-black or explicitly marked dirty from VRAM transfer.
            let any_nonzero = self.reg.vram_display_dirty
                || rgba
                    .chunks_exact(4)
                    .any(|px| px[0] != 0 || px[1] != 0 || px[2] != 0);
            if any_nonzero {
                let hash = hash_texture_64(&rgba, disp_w, disp_h, 0);
                bg_upload = Some((hash, disp_w, disp_h, rgba));
            }
            self.reg.vram_display_dirty = false;
        }

        // 1. Upload all unique textures for this frame up front.
        if let Some((hash, w, h, ref rgba)) = bg_upload {
            out.push_upload_texture(hash, w, h, 0, 0, rgba);
        }
        for tex in &self.wgp_textures {
            out.push_upload_texture(
                tex.content_hash,
                tex.width,
                tex.height,
                0,
                tex.tex_flags,
                &tex.rgba,
            );
        }

        // 2. Pack initial Uniform Slot 0 (64 bytes).
        let base_slot0 = self.pack_uniform_slot0(0, self.reg.tex_window, 0);

        // 3. Emit any offscreen Virtual RTT passes (`render_target_id 1..=8`) before primary pass.
        for rtt_id in 1..=8u32 {
            let has_ops = self.wgp_draws.iter().any(|d| d.render_target_id == rtt_id);
            if !has_ops {
                continue;
            }
            out.push_begin_pass(rtt_id, 3, self.reg.clear_rgba, 1.0);
            out.push_set_uniforms(0, &base_slot0);
            out.push_set_viewport(0.0, 0.0, f32::from(disp_w), f32::from(disp_h), 0.0, 1.0);
            self.emit_pass_draws(out, rtt_id, disp_w, disp_h);
            out.push_end_pass();
        }

        // 4. Emit Primary Display Pass (`render_target_id = 0`).
        let clear_flags = if self.reg.frame_clear_pending || bg_upload.is_some() {
            3u32 // Clear Color + Depth/Stencil
        } else {
            2u32 // Preserve prior color target, clear Depth/Stencil
        };
        out.push_begin_pass(0, clear_flags, self.reg.clear_rgba, 1.0);
        out.push_set_uniforms(0, &base_slot0);
        out.push_set_viewport(0.0, 0.0, f32::from(disp_w), f32::from(disp_h), 0.0, 1.0);
        out.push_set_scissor(0, 0, disp_w, disp_h);
        out.push_bind_pipeline(ShaderPipelineId::Psx3d, psx_pipe_flag::BLEND_OPAQUE);

        // Emit VRAM background quad if CPU->VRAM / MDEC / 2D bitmap updated display area.
        if let Some((hash, _, _, _)) = bg_upload {
            let attr = (psx_attr_bit::TEXTURED
                | psx_attr_bit::RAW_TEXTURE
                | (2 << psx_attr_bit::TEX_DEPTH_SHIFT)) as f32;
            let quad: [[f32; 12]; 6] = [
                [-1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, attr, 0.0],
                [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, attr, 0.0],
                [
                    -1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, attr, 0.0,
                ],
                [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, attr, 0.0],
                [
                    -1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, attr, 0.0,
                ],
                [1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, attr, 0.0],
            ];
            let vbytes = pack_vertices_le(&quad);
            out.push_bind_texture(0, hash);
            out.push_upload_vertices(PSX_3D_VERTEX_STRIDE_BYTES, 6, &vbytes);
            out.push_draw_arrays(TOPO_TRIANGLE_LIST, 0, 6);
        }

        // Emit all primary pass 3D/2D draw calls.
        self.emit_pass_draws(out, 0, disp_w, disp_h);
        out.push_end_pass();

        // 5. Emit any Virtual RTT capture / async readback commands.
        for cap in &self.wgp_rtt_captures {
            out.push_capture_virtual_rtt(
                cap.rtt_id,
                0,
                cap.flags,
                cap.width.clamp(1, disp_w),
                cap.height.clamp(1, disp_h),
            );
        }

        let _ = scale;
        self.last_wgp1_commands = out.command_count();
        self.last_wgp1_bytes = out.len() as u32;
    }

    fn emit_pass_draws(&self, out: &mut GpuCommandBuffer, rt_id: u32, disp_w: u16, disp_h: u16) {
        let mut last_pipe_flags = u16::MAX;
        let mut last_tex_window = u32::MAX;
        let mut last_blend_mode = u32::MAX;
        let mut last_scissor = [u16::MAX; 4];

        for op in self
            .wgp_draws
            .iter()
            .filter(|d| d.render_target_id == rt_id)
        {
            if op.vertices.is_empty() {
                continue;
            }
            // Scissor relative to target origin (clamped cleanly to target bounds)
            let sc = if rt_id == 0 {
                let sx = op.draw_area[0]
                    .saturating_sub(self.reg.disp_vram_x)
                    .min(disp_w.saturating_sub(1));
                let sy = op.draw_area[1]
                    .saturating_sub(self.reg.disp_vram_y)
                    .min(disp_h.saturating_sub(1));
                let sx2 = op.draw_area[2]
                    .saturating_sub(self.reg.disp_vram_x)
                    .saturating_add(1)
                    .min(disp_w);
                let sy2 = op.draw_area[3]
                    .saturating_sub(self.reg.disp_vram_y)
                    .saturating_add(1)
                    .min(disp_h);
                let sw = sx2.saturating_sub(sx).max(1);
                let sh = sy2.saturating_sub(sy).max(1);
                [sx, sy, sw, sh]
            } else {
                [0, 0, disp_w, disp_h]
            };
            if sc != last_scissor {
                out.push_set_scissor(sc[0], sc[1], sc[2], sc[3]);
                last_scissor = sc;
            }

            if op.tex_window != last_tex_window || op.blend_mode != last_blend_mode {
                let extra_flags = (if (op.pipeline_flags & psx_pipe_flag::OPAQUE_ONLY) != 0 {
                    psx_flag_bit::OPAQUE_PASS_ONLY
                } else {
                    0
                }) | (if (op.pipeline_flags & psx_pipe_flag::SEMI_ONLY) != 0 {
                    psx_flag_bit::SEMI_PASS_ONLY
                } else {
                    0
                });
                let s0 = self.pack_uniform_slot0(extra_flags, op.tex_window, op.blend_mode);
                out.push_set_uniforms(0, &s0);
                last_tex_window = op.tex_window;
                last_blend_mode = op.blend_mode;
            }

            if op.pipeline_flags != last_pipe_flags {
                out.push_bind_pipeline(ShaderPipelineId::Psx3d, op.pipeline_flags);
                last_pipe_flags = op.pipeline_flags;
            }

            if let Some(rtt) = op.virtual_rtt_bind {
                out.push_bind_virtual_rtt(0, rtt);
            } else if let Some(hash) = op.tex_hash {
                out.push_bind_texture(0, hash);
            }

            let vbytes = pack_vertices_le(&op.vertices);
            out.push_upload_vertices(
                PSX_3D_VERTEX_STRIDE_BYTES,
                op.vertices.len() as u32,
                &vbytes,
            );
            out.push_draw_arrays(op.topology, 0, op.vertices.len() as u32);
        }
    }

    /// Packs the exact locked 64-byte `SHADER_PSX_3D` Uniform Slot 0 (`#57`).
    pub fn pack_uniform_slot0(
        &self,
        extra_psx_flags: u32,
        tex_window: u32,
        blend_mode: u32,
    ) -> [u8; PSX_3D_UNIFORM_SLOT0_BYTES] {
        let mut flags = extra_psx_flags;
        if self.video_options.pgxp_enabled {
            flags |= psx_flag_bit::PGXP_ENABLED;
        }
        if self.video_options.dithering {
            flags |= psx_flag_bit::DITHER_ENABLED;
        }
        if self.video_options.true_color_24 || self.reg.color_depth_24 {
            flags |= psx_flag_bit::TRUE_COLOR_24;
        }
        if self.reg.check_mask {
            flags |= psx_flag_bit::MASK_CHECK;
        }
        if self.reg.force_set_mask {
            flags |= psx_flag_bit::FORCE_MASK;
        }
        if (self.reg.gpustat_texpage & (1 << 11)) != 0 {
            flags |= psx_flag_bit::TEXTURE_DISABLE;
        }
        if self.video_options.deinterlace_bob && self.reg.interlace {
            flags |= psx_flag_bit::INTERLACED_BOB;
        }

        let (disp_w, disp_h) = self.display_dimensions();
        let draw_w = self
            .reg
            .draw_area_x2
            .saturating_sub(self.reg.draw_area_x1)
            .saturating_add(1);
        let draw_h = self
            .reg
            .draw_area_y2
            .saturating_sub(self.reg.draw_area_y1)
            .saturating_add(1);

        let cr = (self.reg.clear_rgba & 0xFF) as f32 / 255.0;
        let cg = ((self.reg.clear_rgba >> 8) & 0xFF) as f32 / 255.0;
        let cb = ((self.reg.clear_rgba >> 16) & 0xFF) as f32 / 255.0;
        let ca = ((self.reg.clear_rgba >> 24) & 0xFF) as f32 / 255.0;

        let mut out = [0u8; PSX_3D_UNIFORM_SLOT0_BYTES];
        out[0..4].copy_from_slice(&flags.to_le_bytes());
        out[4..8].copy_from_slice(&(tex_window & 0x000F_FFFF).to_le_bytes());
        out[8..12].copy_from_slice(
            &u32::from(self.video_options.resolution_scale.clamp(1, 4)).to_le_bytes(),
        );
        out[12..16].copy_from_slice(&blend_mode.min(4).to_le_bytes());
        write_vec4(
            &mut out[16..32],
            [
                f32::from(self.reg.draw_area_x1),
                f32::from(self.reg.draw_area_y1),
                f32::from(draw_w),
                f32::from(draw_h),
            ],
        );
        write_vec4(
            &mut out[32..48],
            [
                f32::from(self.reg.disp_vram_x),
                f32::from(self.reg.disp_vram_y),
                f32::from(disp_w),
                f32::from(disp_h),
            ],
        );
        write_vec4(&mut out[48..64], [cr, cg, cb, ca]);
        out
    }

    /// Presents the active `1 MiB` VRAM display region onto `VideoSink` (Rgba8888, 15-bit or 24-bit).
    pub fn present_2d(&self, video: &mut dyn VideoSink) {
        let (disp_w, disp_h) = self.display_dimensions();
        let field = if self.reg.interlace {
            if self.reg.odd_field {
                InterlaceField::Odd
            } else {
                InterlaceField::Even
            }
        } else {
            InterlaceField::Progressive
        };

        if let Some(mut surf) = video.surface_mut(0, disp_w, disp_h, PixelFormat::Rgba8888) {
            if self.reg.display_disabled {
                surf.clear_rgba8888([0, 0, 0, 255]);
            } else {
                let stride = surf.stride_bytes as usize;
                for y in 0..usize::from(disp_h) {
                    let row = &mut surf.pixels[y * stride..y * stride + usize::from(disp_w) * 4];
                    self.extract_display_scanline(row, y, disp_w);
                }
            }
        }
        video.present(0, disp_w, disp_h, PixelFormat::Rgba8888, field);
    }

    fn extract_display_rgba(&self, dst: &mut [u8], disp_w: u16, disp_h: u16) {
        let row_bytes = usize::from(disp_w) * 4;
        for y in 0..usize::from(disp_h) {
            let row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
            self.extract_display_scanline(row, y, disp_w);
        }
    }

    fn extract_display_scanline(&self, row: &mut [u8], y: usize, disp_w: u16) {
        let vy = (usize::from(self.reg.disp_vram_y) + y) & (VRAM_HEIGHT - 1);
        let vrow = vy * VRAM_WIDTH;
        let base_x = usize::from(self.reg.disp_vram_x);

        if self.reg.color_depth_24 {
            // 24-bit display mode: 3 bytes per pixel packed across 16-bit VRAM words
            let byte_base = base_x * 2;
            for x in 0..usize::from(disp_w) {
                let b_off = byte_base + x * 3;
                let r = self.read_vram_row_byte(vrow, b_off);
                let g = self.read_vram_row_byte(vrow, b_off + 1);
                let b = self.read_vram_row_byte(vrow, b_off + 2);
                let dst = x * 4;
                row[dst] = r;
                row[dst + 1] = g;
                row[dst + 2] = b;
                row[dst + 3] = 255;
            }
        } else if base_x + usize::from(disp_w) <= VRAM_WIDTH {
            let src = &self.vram[vrow + base_x..vrow + base_x + usize::from(disp_w)];
            for (&px, dst) in src.iter().zip(row.chunks_exact_mut(4)) {
                let r5 = (px & 0x1F) as u8;
                let g5 = ((px >> 5) & 0x1F) as u8;
                let b5 = ((px >> 10) & 0x1F) as u8;
                dst[0] = (r5 << 3) | (r5 >> 2);
                dst[1] = (g5 << 3) | (g5 >> 2);
                dst[2] = (b5 << 3) | (b5 >> 2);
                dst[3] = 255;
            }
        } else {
            for x in 0..usize::from(disp_w) {
                let vx = (base_x + x) & (VRAM_WIDTH - 1);
                let px = self.vram[vrow + vx];
                let r5 = (px & 0x1F) as u8;
                let g5 = ((px >> 5) & 0x1F) as u8;
                let b5 = ((px >> 10) & 0x1F) as u8;
                let dst = x * 4;
                row[dst] = (r5 << 3) | (r5 >> 2);
                row[dst + 1] = (g5 << 3) | (g5 >> 2);
                row[dst + 2] = (b5 << 3) | (b5 >> 2);
                row[dst + 3] = 255;
            }
        }
    }

    #[inline]
    fn read_vram_row_byte(&self, vrow: usize, byte_x: usize) -> u8 {
        let half_x = (byte_x >> 1) & (VRAM_WIDTH - 1);
        let half = self.vram[vrow + half_x];
        if (byte_x & 1) == 0 {
            (half & 0xFF) as u8
        } else {
            (half >> 8) as u8
        }
    }

    // ---- Software 2D/3D Rasterizer (into 1 MiB VRAM) ----

    #[inline]
    fn sample_vram_texel(&self, u: u8, v: u8, tpage: u16, clut: u16) -> u16 {
        let mask_x = (self.reg.tex_window & 31) as u8;
        let mask_y = ((self.reg.tex_window >> 5) & 31) as u8;
        let off_x = ((self.reg.tex_window >> 10) & 31) as u8;
        let off_y = ((self.reg.tex_window >> 15) & 31) as u8;
        let uw = (u & !(mask_x.wrapping_mul(8))) | ((off_x & mask_x).wrapping_mul(8));
        let vw = (v & !(mask_y.wrapping_mul(8))) | ((off_y & mask_y).wrapping_mul(8));

        let depth = (tpage >> 7) & 3;
        let base_x = usize::from(tpage & 0x0F) * 64;
        let base_y = usize::from((tpage >> 4) & 1) * 256;
        let vy = (base_y + usize::from(vw)) & (VRAM_HEIGHT - 1);
        let vrow = vy * VRAM_WIDTH;

        match depth {
            0 => {
                let vx = (base_x + usize::from(uw >> 2)) & (VRAM_WIDTH - 1);
                let word = self.vram[vrow + vx];
                let nib = usize::from((word >> ((uw & 3) * 4)) & 0xF);
                let cx = (usize::from(clut & 0x3F) * 16 + nib) & (VRAM_WIDTH - 1);
                let cy = usize::from((clut >> 6) & 0x1FF);
                self.vram[cy * VRAM_WIDTH + cx]
            }
            1 => {
                let vx = (base_x + usize::from(uw >> 1)) & (VRAM_WIDTH - 1);
                let word = self.vram[vrow + vx];
                let idx = if (uw & 1) == 0 {
                    usize::from(word & 0xFF)
                } else {
                    usize::from(word >> 8)
                };
                let cx = (usize::from(clut & 0x3F) * 16 + idx) & (VRAM_WIDTH - 1);
                let cy = usize::from((clut >> 6) & 0x1FF);
                self.vram[cy * VRAM_WIDTH + cx]
            }
            _ => {
                let vx = (base_x + usize::from(uw)) & (VRAM_WIDTH - 1);
                self.vram[vrow + vx]
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sw_put_pixel(
        &mut self,
        px: i32,
        py: i32,
        r8: i32,
        g8: i32,
        b8: i32,
        semi: bool,
        semi_mode: u8,
        dither: bool,
        stp_bit: bool,
    ) {
        if px < i32::from(self.reg.draw_area_x1)
            || px > i32::from(self.reg.draw_area_x2)
            || py < i32::from(self.reg.draw_area_y1)
            || py > i32::from(self.reg.draw_area_y2)
            || px < 0
            || py < 0
            || px >= VRAM_WIDTH as i32
            || py >= VRAM_HEIGHT as i32
        {
            return;
        }
        let idx = (py as usize) * VRAM_WIDTH + (px as usize);
        let bg = self.vram[idx];
        if self.reg.check_mask && (bg & 0x8000) != 0 {
            return;
        }

        let mut r = r8.clamp(0, 255);
        let mut g = g8.clamp(0, 255);
        let mut b = b8.clamp(0, 255);

        if semi {
            let br = i32::from((bg & 0x1F) << 3);
            let bgc = i32::from(((bg >> 5) & 0x1F) << 3);
            let bb = i32::from(((bg >> 10) & 0x1F) << 3);
            match semi_mode & 3 {
                0 => {
                    r = (br + r) >> 1;
                    g = (bgc + g) >> 1;
                    b = (bb + b) >> 1;
                }
                1 => {
                    r = (br + r).min(255);
                    g = (bgc + g).min(255);
                    b = (bb + b).min(255);
                }
                2 => {
                    r = (br - r).max(0);
                    g = (bgc - g).max(0);
                    b = (bb - b).max(0);
                }
                _ => {
                    r = (br + (r >> 2)).min(255);
                    g = (bgc + (g >> 2)).min(255);
                    b = (bb + (b >> 2)).min(255);
                }
            }
        }

        if dither && self.video_options.dithering {
            let off = PSX_BAYER_4X4[(((py & 3) << 2) | (px & 3)) as usize];
            r = (r + off).clamp(0, 255);
            g = (g + off).clamp(0, 255);
            b = (b + off).clamp(0, 255);
        }

        let mask = if self.reg.force_set_mask || stp_bit {
            0x8000u16
        } else {
            0u16
        };
        self.vram[idx] = rgb888_to_rgb555(r as u8, g as u8, b as u8) | mask;
    }

    #[allow(clippy::too_many_arguments)]
    fn sw_rasterize_tri(
        &mut self,
        v0: DrawVertex,
        mut v1: DrawVertex,
        mut v2: DrawVertex,
        textured: bool,
        raw_tex: bool,
        semi: bool,
        semi_mode: u8,
        dither: bool,
        tpage: u16,
        clut: u16,
    ) {
        // Exact PS1 hardware integer screen coordinates & top-left fill rule (eliminates
        // shared-edge seams on semi-transparent quads and half-pixel edge shift).
        let x0 = v0.x.round() as i32;
        let y0 = v0.y.round() as i32;
        let mut x1 = v1.x.round() as i32;
        let mut y1 = v1.y.round() as i32;
        let mut x2 = v2.x.round() as i32;
        let mut y2 = v2.y.round() as i32;

        // Hardware PS1 GPU drops polygons whose bounding span exceeds 1023 px wide or 511 px tall.
        let tri_min_x = x0.min(x1).min(x2);
        let tri_max_x = x0.max(x1).max(x2);
        let tri_min_y = y0.min(y1).min(y2);
        let tri_max_y = y0.max(y1).max(y2);
        if (tri_max_x - tri_min_x) >= 1024 || (tri_max_y - tri_min_y) >= 512 {
            return;
        }

        let mut area =
            i64::from(x1 - x0) * i64::from(y2 - y0) - i64::from(x2 - x0) * i64::from(y1 - y0);
        if area == 0 {
            return;
        }
        if area < 0 {
            core::mem::swap(&mut x1, &mut x2);
            core::mem::swap(&mut y1, &mut y2);
            core::mem::swap(&mut v1, &mut v2);
            area = -area;
        }

        let min_x = tri_min_x.max(i32::from(self.reg.draw_area_x1)).max(0);
        let max_x = tri_max_x
            .min(i32::from(self.reg.draw_area_x2))
            .min(VRAM_WIDTH as i32 - 1);
        let min_y = tri_min_y.max(i32::from(self.reg.draw_area_y1)).max(0);
        let max_y = tri_max_y
            .min(i32::from(self.reg.draw_area_y2))
            .min(VRAM_HEIGHT as i32 - 1);
        if min_x > max_x || min_y > max_y {
            return;
        }

        // Edge function: edge(a -> b, p) = (bx - ax)*(py - ay) - (by - ay)*(px - ax).
        // With area > 0 in Y-down screen space, interior pixels satisfy e0 >= 0, e1 >= 0, e2 >= 0.
        // Top-left rule: inclusive (bias=0) for top edges (ay == by && bx > ax) and left edges (by < ay),
        // exclusive (bias=-1) otherwise.
        let is_top_left =
            |ax: i32, ay: i32, bx: i32, by: i32| -> bool { (ay == by && bx > ax) || (by < ay) };
        let bias0: i64 = if is_top_left(x1, y1, x2, y2) { 0 } else { -1 };
        let bias1: i64 = if is_top_left(x2, y2, x0, y0) { 0 } else { -1 };
        let bias2: i64 = if is_top_left(x0, y0, x1, y1) { 0 } else { -1 };

        // Incremental integer edge steps per +1 in X and +1 in Y.
        let a0 = i64::from(y1 - y2); // de0/dx = -(y2 - y1)
        let b0 = i64::from(x2 - x1); // de0/dy
        let a1 = i64::from(y2 - y0);
        let b1 = i64::from(x0 - x2);
        let a2 = i64::from(y0 - y1);
        let b2 = i64::from(x1 - x0);

        let edge_init = |ax: i32, ay: i32, bx: i32, by: i32, px: i32, py: i32| -> i64 {
            i64::from(bx - ax) * i64::from(py - ay) - i64::from(by - ay) * i64::from(px - ax)
        };
        let mut e0_row = edge_init(x1, y1, x2, y2, min_x, min_y);
        let mut e1_row = edge_init(x2, y2, x0, y0, min_x, min_y);
        let mut e2_row = edge_init(x0, y0, x1, y1, min_x, min_y);

        let tex_en = textured && (self.reg.gpustat_texpage & (1 << 11)) == 0;
        let inv_area = 1.0 / (area as f64);
        let r0 = f64::from(v0.r);
        let r1 = f64::from(v1.r);
        let r2 = f64::from(v2.r);
        let g0 = f64::from(v0.g);
        let g1 = f64::from(v1.g);
        let g2 = f64::from(v2.g);
        let b0c = f64::from(v0.b);
        let b1c = f64::from(v1.b);
        let b2c = f64::from(v2.b);

        // Fast path for opaque untextured triangles without mask checking.
        if !tex_en && !semi && !self.reg.check_mask {
            let dither_active = dither && self.video_options.dithering;
            let mask = if self.reg.force_set_mask {
                0x8000u16
            } else {
                0u16
            };
            for py in min_y..=max_y {
                let mut e0 = e0_row;
                let mut e1 = e1_row;
                let mut e2 = e2_row;
                let row = &mut self.vram[(py as usize) * VRAM_WIDTH..];
                let dither_row = ((py & 3) << 2) as usize;
                for px in min_x..=max_x {
                    if (e0 + bias0) >= 0 && (e1 + bias1) >= 0 && (e2 + bias2) >= 0 {
                        let w0 = (e0 as f64) * inv_area;
                        let w1 = (e1 as f64) * inv_area;
                        let w2 = (e2 as f64) * inv_area;
                        let mut r = ((w0 * r0 + w1 * r1 + w2 * r2).clamp(0.0, 255.0) + 0.5) as i32;
                        let mut g = ((w0 * g0 + w1 * g1 + w2 * g2).clamp(0.0, 255.0) + 0.5) as i32;
                        let mut b =
                            ((w0 * b0c + w1 * b1c + w2 * b2c).clamp(0.0, 255.0) + 0.5) as i32;
                        if dither_active {
                            let off = PSX_BAYER_4X4[dither_row | (px & 3) as usize];
                            r = (r + off).clamp(0, 255);
                            g = (g + off).clamp(0, 255);
                            b = (b + off).clamp(0, 255);
                        } else {
                            r = r.min(255);
                            g = g.min(255);
                            b = b.min(255);
                        }
                        row[px as usize] = rgb888_to_rgb555(r as u8, g as u8, b as u8) | mask;
                    }
                    e0 += a0;
                    e1 += a1;
                    e2 += a2;
                }
                e0_row += b0;
                e1_row += b1;
                e2_row += b2;
            }
            return;
        }

        for py in min_y..=max_y {
            let mut e0 = e0_row;
            let mut e1 = e1_row;
            let mut e2 = e2_row;
            for px in min_x..=max_x {
                if (e0 + bias0) >= 0 && (e1 + bias1) >= 0 && (e2 + bias2) >= 0 {
                    let w0 = (e0 as f64) * inv_area;
                    let w1 = (e1 as f64) * inv_area;
                    let w2 = (e2 as f64) * inv_area;
                    let vr = ((w0 * r0 + w1 * r1 + w2 * r2).clamp(0.0, 255.0) + 0.5) as i32;
                    let vg = ((w0 * g0 + w1 * g1 + w2 * g2).clamp(0.0, 255.0) + 0.5) as i32;
                    let vb = ((w0 * b0c + w1 * b1c + w2 * b2c).clamp(0.0, 255.0) + 0.5) as i32;

                    if tex_en {
                        let u = (w0 * f64::from(v0.u) + w1 * f64::from(v1.u) + w2 * f64::from(v2.u))
                            .clamp(0.0, 255.0) as u8;
                        let v = (w0 * f64::from(v0.v) + w1 * f64::from(v1.v) + w2 * f64::from(v2.v))
                            .clamp(0.0, 255.0) as u8;
                        let tex15 = self.sample_vram_texel(u, v, tpage, clut);
                        if tex15 != 0 {
                            let stp = (tex15 & 0x8000) != 0;
                            let tr = i32::from((tex15 & 0x1F) << 3);
                            let tg = i32::from(((tex15 >> 5) & 0x1F) << 3);
                            let tb = i32::from(((tex15 >> 10) & 0x1F) << 3);
                            let (r, g, b) = if raw_tex {
                                (tr, tg, tb)
                            } else {
                                ((tr * vr) >> 7, (tg * vg) >> 7, (tb * vb) >> 7)
                            };
                            self.sw_put_pixel(px, py, r, g, b, semi && stp, semi_mode, dither, stp);
                        }
                    } else {
                        self.sw_put_pixel(px, py, vr, vg, vb, semi, semi_mode, dither, false);
                    }
                }
                e0 += a0;
                e1 += a1;
                e2 += a2;
            }
            e0_row += b0;
            e1_row += b1;
            e2_row += b2;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sw_rasterize_line(
        &mut self,
        x0: i16,
        y0: i16,
        r0: u8,
        g0: u8,
        b0: u8,
        x1: i16,
        y1: i16,
        r1: u8,
        g1: u8,
        b1: u8,
        semi: bool,
        semi_mode: u8,
        dither: bool,
    ) {
        let dx = i32::from(x1) - i32::from(x0);
        let dy = i32::from(y1) - i32::from(y0);
        let steps = dx.abs().max(dy.abs());
        if steps == 0 {
            self.sw_put_pixel(
                i32::from(x0),
                i32::from(y0),
                i32::from(r0),
                i32::from(g0),
                i32::from(b0),
                semi,
                semi_mode,
                dither,
                false,
            );
            return;
        }
        let inv = 1.0 / (steps as f32);
        for i in 0..=steps {
            let t = (i as f32) * inv;
            let px = (f32::from(x0) + (dx as f32) * t).round() as i32;
            let py = (f32::from(y0) + (dy as f32) * t).round() as i32;
            let r = (f32::from(r0) + (f32::from(r1) - f32::from(r0)) * t).round() as i32;
            let g = (f32::from(g0) + (f32::from(g1) - f32::from(g0)) * t).round() as i32;
            let b = (f32::from(b0) + (f32::from(b1) - f32::from(b0)) * t).round() as i32;
            self.sw_put_pixel(px, py, r, g, b, semi, semi_mode, dither, false);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sw_rasterize_rect(
        &mut self,
        x0: i16,
        y0: i16,
        w: i16,
        h: i16,
        r: u8,
        g: u8,
        b: u8,
        u0: u8,
        v0: u8,
        textured: bool,
        raw_tex: bool,
        semi: bool,
        semi_mode: u8,
        tpage: u16,
        clut: u16,
    ) {
        let tex_en = textured && (self.reg.gpustat_texpage & (1 << 11)) == 0;
        for dy in 0..i32::from(h) {
            let py = i32::from(y0) + dy;
            let tv = if self.reg.rect_tex_y_flip {
                u8::try_from((i32::from(v0) - dy) & 0xFF).unwrap_or(0)
            } else {
                v0.wrapping_add(dy as u8)
            };
            for dx in 0..i32::from(w) {
                let px = i32::from(x0) + dx;
                if tex_en {
                    let tu = if self.reg.rect_tex_x_flip {
                        u8::try_from((i32::from(u0) + 1 - dx) & 0xFF).unwrap_or(0)
                    } else {
                        u0.wrapping_add(dx as u8)
                    };
                    let tex15 = self.sample_vram_texel(tu, tv, tpage, clut);
                    if tex15 == 0 {
                        continue;
                    }
                    let stp = (tex15 & 0x8000) != 0;
                    let tr = i32::from((tex15 & 0x1F) << 3);
                    let tg = i32::from(((tex15 >> 5) & 0x1F) << 3);
                    let tb = i32::from(((tex15 >> 10) & 0x1F) << 3);
                    let (cr, cg, cb) = if raw_tex {
                        (tr, tg, tb)
                    } else {
                        (
                            (tr * i32::from(r)) >> 7,
                            (tg * i32::from(g)) >> 7,
                            (tb * i32::from(b)) >> 7,
                        )
                    };
                    self.sw_put_pixel(px, py, cr, cg, cb, semi && stp, semi_mode, false, stp);
                } else {
                    self.sw_put_pixel(
                        px,
                        py,
                        i32::from(r),
                        i32::from(g),
                        i32::from(b),
                        semi,
                        semi_mode,
                        false,
                        false,
                    );
                }
            }
        }
    }

    /// Exports VRAM as raw little-endian bytes (`1 MiB`) for `WMLT` SaveStates.
    pub fn export_vram_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(VRAM_BYTES);
        for &h in &self.vram {
            out.extend_from_slice(&h.to_le_bytes());
        }
        out
    }

    /// Restores VRAM from raw little-endian bytes (`1 MiB`).
    pub fn import_vram_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.len() != VRAM_BYTES {
            return false;
        }
        for (dst, chunk) in self.vram.iter_mut().zip(bytes.chunks_exact(2)) {
            *dst = u16::from_le_bytes([chunk[0], chunk[1]]);
        }
        true
    }
}

/// Returns `(word_count, is_polyline, is_gouraud_polyline)` for a GP0 command byte.
const fn gp0_command_length(cmd: u32) -> (usize, bool, bool) {
    match cmd {
        0x02 => (3, false, false), // FillRect
        // Polygons (0x20..=0x3F)
        0x20..=0x3F => {
            let gouraud = (cmd & 0x10) != 0;
            let quad = (cmd & 0x08) != 0;
            let tex = (cmd & 0x04) != 0;
            let v = if quad { 4 } else { 3 };
            let words = 1 + v + if tex { v } else { 0 } + if gouraud { v - 1 } else { 0 };
            (words, false, false)
        }
        // Lines & Polylines (0x40..=0x5F)
        0x40..=0x5F => {
            let gouraud = (cmd & 0x10) != 0;
            let poly = (cmd & 0x08) != 0;
            if poly {
                (0, true, gouraud)
            } else if gouraud {
                (4, false, false)
            } else {
                (3, false, false)
            }
        }
        // Rectangles (0x60..=0x7F)
        0x60..=0x7F => {
            let variable = ((cmd >> 3) & 3) == 0;
            let tex = (cmd & 0x04) != 0;
            let words = 2 + if tex { 1 } else { 0 } + if variable { 1 } else { 0 };
            (words, false, false)
        }
        0x80..=0x9F => (4, false, false), // VRAM->VRAM
        0xA0..=0xDF => (3, false, false), // CPU<->VRAM header
        _ => (1, false, false),
    }
}

#[inline]
const fn sign_extend_11(v: u32) -> i16 {
    let raw = (v & 0x7FF) as i16;
    if (raw & 0x400) != 0 {
        raw - 0x800
    } else {
        raw
    }
}

#[inline]
const fn rgb888_to_rgb555(r: u8, g: u8, b: u8) -> u16 {
    ((r >> 3) as u16) | (((g >> 3) as u16) << 5) | (((b >> 3) as u16) << 10)
}

/// Exact 15-bit PSX texel -> `SHADER_PSX_3D` RGBA8888 encoder matching `#57` &
/// `apps/web::encodePsxTexel15ToRgba8`.
#[inline]
pub const fn encode_texel15_to_rgba8(texel15: u16) -> [u8; 4] {
    if texel15 == 0 {
        return [0, 0, 0, 0];
    }
    let r5 = (texel15 & 31) as u8;
    let g5 = ((texel15 >> 5) & 31) as u8;
    let b5 = ((texel15 >> 10) & 31) as u8;
    let a = if (texel15 & 0x8000) != 0 { 255 } else { 128 };
    [
        (r5 << 3) | (r5 >> 2),
        (g5 << 3) | (g5 >> 2),
        (b5 << 3) | (b5 >> 2),
        a,
    ]
}

/// Deterministic 64-bit FNV-1a content hash for texture caching across frames.
fn hash_texture_64(rgba: &[u8], width: u16, height: u16, tex_flags: u16) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for b in width
        .to_le_bytes()
        .into_iter()
        .chain(height.to_le_bytes())
        .chain(tex_flags.to_le_bytes())
    {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    // Hash 64-bit chunks for high throughput in WASM & native.
    let chunks = rgba.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h ^= w;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    for &b in rem {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    if h == 0 {
        1
    } else {
        h
    }
}

#[inline]
fn write_vec4(dst: &mut [u8], v: [f32; 4]) {
    dst[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
    dst[4..8].copy_from_slice(&v[1].to_bits().to_le_bytes());
    dst[8..12].copy_from_slice(&v[2].to_bits().to_le_bytes());
    dst[12..16].copy_from_slice(&v[3].to_bits().to_le_bytes());
}

fn pack_vertices_le(verts: &[[f32; 12]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(verts.len() * (PSX_3D_VERTEX_STRIDE_BYTES as usize));
    for v in verts {
        for &f in v {
            out.extend_from_slice(&f.to_bits().to_le_bytes());
        }
    }
    out
}
