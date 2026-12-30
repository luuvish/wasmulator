// SPDX-License-Identifier: MIT
//! Clean-room Nintendo 64 RDP (Reality Display Processor) DP MMIO registers, complete 64-bit
//! command parser (`0x00..=0x3F`), combiner/other-modes/scissor/color state, raw command log
//! for WebGPU Compute LLE RDP, and deterministic reference rasterizer dispatch.

pub mod raster;
pub mod tmem;

use alloc::vec::Vec;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::emitter::{encode_tmem_select_nop, N64RdpVertex, RdpFrame, MAX_TMEM_SNAPSHOTS};
use crate::memory::{xxhash64, RcpMemory, RDRAM_ADDR_MASK};

pub use tmem::{ImageFormat, ImageSize, RdpConvert, RdpTextureImage, RdpTile, Tmem, TMEM_BYTES};

/// Maximum 64-bit RDP command words buffered per frame for WebGPU Compute LLE emission.
pub const MAX_RECORDED_RDP_WORDS: usize = 262_144;

/// DP MMIO register physical addresses (`0x0410_0000..=0x0410_001F`).
pub mod dp_mmio {
    pub const DP_START: u32 = 0x0410_0000;
    pub const DP_END: u32 = 0x0410_0004;
    pub const DP_CURRENT: u32 = 0x0410_0008;
    pub const DP_STATUS: u32 = 0x0410_000C;
    pub const DP_CLOCK: u32 = 0x0410_0010;
    pub const DP_BUSY: u32 = 0x0410_0014;
    pub const DP_PIPE_BUSY: u32 = 0x0410_0018;
    pub const DP_TMEM_BUSY: u32 = 0x0410_001C;
}

/// `DP_STATUS` read-register bit definitions (`0x0410_000C`).
pub mod dp_status {
    pub const XBUS_DMEM_DMA: u32 = 1 << 0;
    pub const FREEZE: u32 = 1 << 1;
    pub const FLUSH: u32 = 1 << 2;
    pub const START_GCLK: u32 = 1 << 3;
    pub const TMEM_BUSY: u32 = 1 << 4;
    pub const PIPE_BUSY: u32 = 1 << 5;
    pub const CMD_BUSY: u32 = 1 << 6;
    pub const CBUF_READY: u32 = 1 << 7;
    pub const DMA_BUSY: u32 = 1 << 8;
    pub const END_VALID: u32 = 1 << 9;
    pub const START_VALID: u32 = 1 << 10;
}

/// `DP_STATUS` write-command bit definitions (`0x0410_000C`).
pub mod dp_status_write {
    pub const CLR_XBUS_DMEM_DMA: u32 = 1 << 0;
    pub const SET_XBUS_DMEM_DMA: u32 = 1 << 1;
    pub const CLR_FREEZE: u32 = 1 << 2;
    pub const SET_FREEZE: u32 = 1 << 3;
    pub const CLR_FLUSH: u32 = 1 << 4;
    pub const SET_FLUSH: u32 = 1 << 5;
    pub const CLR_TMEM_CTR: u32 = 1 << 6;
    pub const CLR_PIPE_CTR: u32 = 1 << 7;
    pub const CLR_CMD_CTR: u32 = 1 << 8;
    pub const CLR_CLOCK_CTR: u32 = 1 << 9;
}

/// All 64-bit RDP command opcodes (`bits 56..61`).
pub mod rdp_cmd {
    pub const NOP: u8 = 0x00;
    pub const FILL_TRIANGLE: u8 = 0x08;
    pub const FILL_ZBUF_TRIANGLE: u8 = 0x09;
    pub const TEXTURE_TRIANGLE: u8 = 0x0A;
    pub const TEXTURE_ZBUF_TRIANGLE: u8 = 0x0B;
    pub const SHADE_TRIANGLE: u8 = 0x0C;
    pub const SHADE_ZBUF_TRIANGLE: u8 = 0x0D;
    pub const SHADE_TEXTURE_TRIANGLE: u8 = 0x0E;
    pub const SHADE_ZBUF_TEXTURE_TRIANGLE: u8 = 0x0F;
    pub const TEXTURE_RECTANGLE: u8 = 0x24;
    pub const TEXTURE_RECTANGLE_FLIP: u8 = 0x25;
    pub const SYNC_LOAD: u8 = 0x26;
    pub const SYNC_PIPE: u8 = 0x27;
    pub const SYNC_TILE: u8 = 0x28;
    pub const SYNC_FULL: u8 = 0x29;
    pub const SET_KEY_GB: u8 = 0x2A;
    pub const SET_KEY_R: u8 = 0x2B;
    pub const SET_CONVERT: u8 = 0x2C;
    pub const SET_SCISSOR: u8 = 0x2D;
    pub const SET_PRIM_DEPTH: u8 = 0x2E;
    pub const SET_OTHER_MODES: u8 = 0x2F;
    pub const LOAD_TLUT: u8 = 0x30;
    pub const SET_TILE_SIZE: u8 = 0x32;
    pub const LOAD_BLOCK: u8 = 0x33;
    pub const LOAD_TILE: u8 = 0x34;
    pub const SET_TILE: u8 = 0x35;
    pub const FILL_RECTANGLE: u8 = 0x36;
    pub const SET_FILL_COLOR: u8 = 0x37;
    pub const SET_FOG_COLOR: u8 = 0x38;
    pub const SET_BLEND_COLOR: u8 = 0x39;
    pub const SET_PRIM_COLOR: u8 = 0x3A;
    pub const SET_ENV_COLOR: u8 = 0x3B;
    pub const SET_COMBINE: u8 = 0x3C;
    pub const SET_TEXTURE_IMAGE: u8 = 0x3D;
    pub const SET_Z_IMAGE: u8 = 0x3E;
    pub const SET_COLOR_IMAGE: u8 = 0x3F;
}

/// Returns the total number of 64-bit doublewords consumed by RDP opcode `op` (`0..=63`).
#[inline]
pub const fn rdp_command_words(op: u8) -> usize {
    match op & 0x3F {
        rdp_cmd::FILL_TRIANGLE => 4,
        rdp_cmd::FILL_ZBUF_TRIANGLE => 6,
        rdp_cmd::TEXTURE_TRIANGLE => 12,
        rdp_cmd::TEXTURE_ZBUF_TRIANGLE => 14,
        rdp_cmd::SHADE_TRIANGLE => 12,
        rdp_cmd::SHADE_ZBUF_TRIANGLE => 14,
        rdp_cmd::SHADE_TEXTURE_TRIANGLE => 20,
        rdp_cmd::SHADE_ZBUF_TEXTURE_TRIANGLE => 22,
        rdp_cmd::TEXTURE_RECTANGLE | rdp_cmd::TEXTURE_RECTANGLE_FLIP => 2,
        _ => 1,
    }
}

/// RDP pipeline cycle type (`OtherModes` bits `52..53`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum CycleType {
    #[default]
    OneCycle = 0,
    TwoCycle = 1,
    Copy = 2,
    Fill = 3,
}

impl CycleType {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 3 {
            0 => Self::OneCycle,
            1 => Self::TwoCycle,
            2 => Self::Copy,
            _ => Self::Fill,
        }
    }
}

/// Decoded RDP `SetOtherModes` (`0x2F`) state (exact raw `hi` / `lo` + helper accessors).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RdpOtherModes {
    /// Upper 24 bits of `SetOtherModes` (bits `32..55` of the 64-bit command).
    pub hi: u32,
    /// Lower 32 bits of `SetOtherModes` (bits `0..31` of the 64-bit command).
    pub lo: u32,
}

impl RdpOtherModes {
    #[inline]
    pub const fn cycle_type(&self) -> CycleType {
        CycleType::from_u8(((self.hi >> 20) & 3) as u8)
    }

    #[inline]
    pub const fn persp_tex_en(&self) -> bool {
        (self.hi & (1 << 19)) != 0
    }

    #[inline]
    pub const fn detail_tex_en(&self) -> bool {
        (self.hi & (1 << 18)) != 0
    }

    #[inline]
    pub const fn sharpen_tex_en(&self) -> bool {
        (self.hi & (1 << 17)) != 0
    }

    #[inline]
    pub const fn tex_lod_en(&self) -> bool {
        (self.hi & (1 << 16)) != 0
    }

    #[inline]
    pub const fn tlut_en(&self) -> bool {
        (self.hi & (1 << 15)) != 0
    }

    #[inline]
    pub const fn tlut_ia16(&self) -> bool {
        (self.hi & (1 << 14)) != 0
    }

    /// Texture filter mode (`0` = point, `2` = bilinear, `3` = average).
    #[inline]
    pub const fn sample_type(&self) -> u8 {
        ((self.hi >> 12) & 3) as u8
    }

    #[inline]
    pub const fn bilinear(&self) -> bool {
        self.sample_type() != 0
    }

    #[inline]
    pub const fn rgb_dither_sel(&self) -> u8 {
        ((self.hi >> 6) & 3) as u8
    }

    #[inline]
    pub const fn alpha_dither_sel(&self) -> u8 {
        ((self.hi >> 4) & 3) as u8
    }

    #[inline]
    pub const fn blend_m1a_0(&self) -> u8 {
        ((self.lo >> 30) & 3) as u8
    }

    #[inline]
    pub const fn blend_m1a_1(&self) -> u8 {
        ((self.lo >> 28) & 3) as u8
    }

    #[inline]
    pub const fn blend_m1b_0(&self) -> u8 {
        ((self.lo >> 26) & 3) as u8
    }

    #[inline]
    pub const fn blend_m1b_1(&self) -> u8 {
        ((self.lo >> 24) & 3) as u8
    }

    #[inline]
    pub const fn blend_m2a_0(&self) -> u8 {
        ((self.lo >> 22) & 3) as u8
    }

    #[inline]
    pub const fn blend_m2a_1(&self) -> u8 {
        ((self.lo >> 20) & 3) as u8
    }

    #[inline]
    pub const fn blend_m2b_0(&self) -> u8 {
        ((self.lo >> 18) & 3) as u8
    }

    #[inline]
    pub const fn blend_m2b_1(&self) -> u8 {
        ((self.lo >> 16) & 3) as u8
    }

    #[inline]
    pub const fn force_blend(&self) -> bool {
        (self.lo & (1 << 14)) != 0
    }

    #[inline]
    pub const fn alpha_cvg_select(&self) -> bool {
        (self.lo & (1 << 13)) != 0
    }

    #[inline]
    pub const fn cvg_x_alpha(&self) -> bool {
        (self.lo & (1 << 12)) != 0
    }

    #[inline]
    pub const fn z_mode(&self) -> u8 {
        ((self.lo >> 10) & 3) as u8
    }

    #[inline]
    pub const fn image_read_en(&self) -> bool {
        (self.lo & (1 << 6)) != 0
    }

    #[inline]
    pub const fn z_update_en(&self) -> bool {
        (self.lo & (1 << 5)) != 0
    }

    #[inline]
    pub const fn z_compare_en(&self) -> bool {
        (self.lo & (1 << 4)) != 0
    }

    #[inline]
    pub const fn antialias_en(&self) -> bool {
        (self.lo & (1 << 3)) != 0
    }

    #[inline]
    pub const fn z_source_sel_prim(&self) -> bool {
        (self.lo & (1 << 2)) != 0
    }

    #[inline]
    pub const fn dither_alpha_en(&self) -> bool {
        (self.lo & (1 << 1)) != 0
    }

    #[inline]
    pub const fn alpha_compare_en(&self) -> bool {
        (self.lo & (1 << 0)) != 0
    }
}

/// Decoded RDP 2-cycle Color Combiner (`SetCombine` `0x3C`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RdpCombineMode {
    pub hi: u32,
    pub lo: u32,
}

impl RdpCombineMode {
    #[inline]
    pub const fn sub_a_rgb0(&self) -> u8 {
        ((self.hi >> 20) & 0xF) as u8
    }
    #[inline]
    pub const fn mul_rgb0(&self) -> u8 {
        ((self.hi >> 15) & 0x1F) as u8
    }
    #[inline]
    pub const fn sub_a_a0(&self) -> u8 {
        ((self.hi >> 12) & 0x7) as u8
    }
    #[inline]
    pub const fn mul_a0(&self) -> u8 {
        ((self.hi >> 9) & 0x7) as u8
    }
    #[inline]
    pub const fn sub_a_rgb1(&self) -> u8 {
        ((self.hi >> 5) & 0xF) as u8
    }
    #[inline]
    pub const fn mul_rgb1(&self) -> u8 {
        (self.hi & 0x1F) as u8
    }
    #[inline]
    pub const fn sub_b_rgb0(&self) -> u8 {
        ((self.lo >> 28) & 0xF) as u8
    }
    #[inline]
    pub const fn sub_b_rgb1(&self) -> u8 {
        ((self.lo >> 24) & 0xF) as u8
    }
    #[inline]
    pub const fn sub_a_a1(&self) -> u8 {
        ((self.lo >> 21) & 0x7) as u8
    }
    #[inline]
    pub const fn mul_a1(&self) -> u8 {
        ((self.lo >> 18) & 0x7) as u8
    }
    #[inline]
    pub const fn add_rgb0(&self) -> u8 {
        ((self.lo >> 15) & 0x7) as u8
    }
    #[inline]
    pub const fn sub_b_a0(&self) -> u8 {
        ((self.lo >> 12) & 0x7) as u8
    }
    #[inline]
    pub const fn add_a0(&self) -> u8 {
        ((self.lo >> 9) & 0x7) as u8
    }
    #[inline]
    pub const fn add_rgb1(&self) -> u8 {
        ((self.lo >> 6) & 0x7) as u8
    }
    #[inline]
    pub const fn sub_b_a1(&self) -> u8 {
        ((self.lo >> 3) & 0x7) as u8
    }
    #[inline]
    pub const fn add_a1(&self) -> u8 {
        (self.lo & 0x7) as u8
    }
}

/// RDP scissor rectangle (`SetScissor` `0x2D`, coordinates stored in 10.2 fixed point).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RdpScissor {
    pub xh: u16,
    pub yh: u16,
    pub xl: u16,
    pub yl: u16,
    pub field: bool,
    pub odd: bool,
}

impl Default for RdpScissor {
    fn default() -> Self {
        Self {
            xh: 0,
            yh: 0,
            xl: 320 << 2,
            yl: 240 << 2,
            field: false,
            odd: false,
        }
    }
}

impl RdpScissor {
    #[inline]
    pub const fn min_x(&self) -> i32 {
        (self.xh >> 2) as i32
    }
    #[inline]
    pub const fn min_y(&self) -> i32 {
        (self.yh >> 2) as i32
    }
    #[inline]
    pub const fn max_x(&self) -> i32 {
        (self.xl >> 2) as i32
    }
    #[inline]
    pub const fn max_y(&self) -> i32 {
        (self.yl >> 2) as i32
    }
}

/// Active RDRAM color framebuffer target (`SetColorImage` `0x3F`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RdpColorImage {
    pub format: ImageFormat,
    pub size: ImageSize,
    /// Width in pixels (`1..=1024`).
    pub width: u16,
    /// 24-bit physical RDRAM address.
    pub dram_addr: u32,
}

impl Default for RdpColorImage {
    fn default() -> Self {
        Self {
            format: ImageFormat::Rgba,
            size: ImageSize::Bpp16,
            width: 320,
            dram_addr: 0,
        }
    }
}

impl RdpColorImage {
    /// Encodes `(format << 2) | size` matching `SetColorImage` bits `55..51` and the locked
    /// `WGP1` Slot 4 `"RDP1"` header `fb_format_size` field.
    #[inline]
    pub const fn format_size_code(&self) -> u32 {
        (((self.format as u32) & 7) << 2) | ((self.size as u32) & 3)
    }
}

/// Chroma-keying registers (`SetKeyR` `0x2B`, `SetKeyGB` `0x2A`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RdpKey {
    pub center: [u8; 3],
    pub scale: [u8; 3],
    pub width: [u16; 3],
}

/// RDP constant color registers (`Fill`, `Fog`, `Blend`, `Prim`, `Env`, `PrimDepth`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RdpColors {
    /// Raw 32-bit `SetFillColor` word (2×RGBA5551 in 16-bit mode or 1×RGBA8888 in 32-bit mode).
    pub fill_color: u32,
    pub fog_color: [u8; 4],
    pub blend_color: [u8; 4],
    pub prim_color: [u8; 4],
    pub prim_min_level: u8,
    pub prim_lod_frac: u8,
    pub env_color: [u8; 4],
    pub prim_z: u16,
    pub prim_dz: u16,
}

impl Default for RdpColors {
    fn default() -> Self {
        Self {
            fill_color: 0,
            fog_color: [0, 0, 0, 255],
            blend_color: [0, 0, 0, 255],
            prim_color: [255, 255, 255, 255],
            prim_min_level: 0,
            prim_lod_frac: 0,
            env_color: [255, 255, 255, 255],
            prim_z: 0,
            prim_dz: 0,
        }
    }
}

/// Complete Nintendo 64 RDP silicon state (fully serializable via `serde`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Rdp {
    // DP MMIO registers
    pub dp_start: u32,
    pub dp_end: u32,
    pub dp_current: u32,
    pub dp_status: u32,
    pub dp_clock: u32,
    pub dp_busy: u32,
    pub dp_pipe_busy: u32,
    pub dp_tmem_busy: u32,
    /// Pending MI DP interrupt line (raised by `SyncFull` `0x29`).
    pub dp_irq_pending: bool,

    // Pipeline state
    pub other_modes: RdpOtherModes,
    pub combine: RdpCombineMode,
    pub scissor: RdpScissor,
    pub color_image: RdpColorImage,
    pub z_image_addr: u32,
    pub texture_image: RdpTextureImage,
    pub tiles: [RdpTile; 8],
    pub colors: RdpColors,
    pub convert: RdpConvert,
    pub key: RdpKey,
    pub tmem: Tmem,

    /// Deterministic PRNG state for RDP noise/dither (reproducible across CLI & WASM).
    pub noise_seed: u32,
    /// Enables direct LLE reference software rasterization into RDRAM (default `true`).
    pub sw_raster_enabled: bool,

    // Per-frame transient buffers (excluded from SaveState snapshots)
    #[cfg_attr(feature = "serde", serde(skip))]
    pub recorded_cmds: Vec<u64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub tmem_snapshots: Vec<[u8; TMEM_BYTES]>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub tmem_snapshot_hashes: Vec<u64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub frame_z_image_addr: u32,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub frame_non_z_color_image: Option<RdpColorImage>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub frame_used_zbuf: bool,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub tmem_dirty: bool,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub pending_cmd_buf: Vec<u64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub last_tile_used: u8,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub commands_executed: u64,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub pixels_written: u64,
}

impl Default for Rdp {
    fn default() -> Self {
        Self::new()
    }
}

impl Rdp {
    pub fn new() -> Self {
        Self {
            dp_start: 0,
            dp_end: 0,
            dp_current: 0,
            dp_status: dp_status::CBUF_READY,
            dp_clock: 0,
            dp_busy: 0,
            dp_pipe_busy: 0,
            dp_tmem_busy: 0,
            dp_irq_pending: false,
            other_modes: RdpOtherModes::default(),
            combine: RdpCombineMode::default(),
            scissor: RdpScissor::default(),
            color_image: RdpColorImage::default(),
            z_image_addr: 0,
            texture_image: RdpTextureImage::default(),
            tiles: [RdpTile::default(); 8],
            colors: RdpColors::default(),
            convert: RdpConvert::default(),
            key: RdpKey::default(),
            tmem: Tmem::new(),
            noise_seed: 0x1337_BEEF,
            sw_raster_enabled: true,
            recorded_cmds: Vec::new(),
            tmem_snapshots: Vec::new(),
            tmem_snapshot_hashes: Vec::new(),
            frame_z_image_addr: 0,
            frame_non_z_color_image: None,
            frame_used_zbuf: false,
            tmem_dirty: false,
            pending_cmd_buf: Vec::new(),
            last_tile_used: 0,
            commands_executed: 0,
            pixels_written: 0,
        }
    }

    pub fn reset(&mut self) {
        let sw_en = self.sw_raster_enabled;
        *self = Self::new();
        self.sw_raster_enabled = sw_en;
    }

    /// Clears per-frame recorded RDP commands, TMEM snapshots, and counters at frame start.
    pub fn begin_frame(&mut self) {
        self.recorded_cmds.clear();
        self.tmem_snapshots.clear();
        self.tmem_snapshot_hashes.clear();
        self.frame_z_image_addr = self.z_image_addr;
        self.frame_non_z_color_image = None;
        self.frame_used_zbuf = false;
        self.pixels_written = 0;
    }

    /// Captures and hash-deduplicates the current `4096`-byte `tmem.data` into
    /// `tmem_snapshots` (capped at `MAX_TMEM_SNAPSHOTS = 128`), returning its 0-based index.
    pub fn capture_tmem_snapshot(&mut self) -> u16 {
        let hash = xxhash64(&self.tmem.data, 0);
        for (idx, &existing_hash) in self.tmem_snapshot_hashes.iter().enumerate() {
            if existing_hash == hash && self.tmem_snapshots[idx] == self.tmem.data {
                return idx as u16;
            }
        }
        if self.tmem_snapshots.len() < MAX_TMEM_SNAPSHOTS {
            let idx = self.tmem_snapshots.len() as u16;
            self.tmem_snapshots.push(self.tmem.data);
            self.tmem_snapshot_hashes.push(hash);
            idx
        } else {
            let last = MAX_TMEM_SNAPSHOTS - 1;
            self.tmem_snapshots[last] = self.tmem.data;
            self.tmem_snapshot_hashes[last] = hash;
            last as u16
        }
    }

    /// Captures/dedups current TMEM state and appends the locked 64-bit `"TMEM"` Nop select
    /// marker to `recorded_cmds` right after a `LoadTlut` / `LoadBlock` / `LoadTile`.
    #[inline]
    fn record_tmem_snapshot_marker(&mut self) {
        let snap_idx = self.capture_tmem_snapshot();
        if self.recorded_cmds.len() < MAX_RECORDED_RDP_WORDS {
            self.recorded_cmds.push(encode_tmem_select_nop(snap_idx));
        }
    }

    /// Returns the next deterministic 8-bit RDP noise value.
    #[inline]
    pub fn next_noise(&mut self) -> u8 {
        self.noise_seed = self
            .noise_seed
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        (self.noise_seed >> 24) as u8
    }

    /// Writes `DP_START` (`0x0410_0000`).
    pub fn write_dp_start(&mut self, val: u32) {
        if (self.dp_status & dp_status::START_VALID) == 0 {
            self.dp_start = val & 0x00FF_FFF8;
            self.dp_status |= dp_status::START_VALID;
        }
    }

    /// Writes `DP_END` (`0x0410_0004`) and processes any queued commands from RDRAM or XBUS DMEM.
    pub fn write_dp_end<M: RcpMemory>(&mut self, val: u32, mem: &mut M, dmem: &[u8; 4096]) {
        self.write_dp_end_with_frame(val, mem, dmem, None);
    }

    /// Internal helper forwarding optional HLE `RdpFrame` when processing `DP_END`.
    pub(crate) fn write_dp_end_with_frame<M: RcpMemory>(
        &mut self,
        val: u32,
        mem: &mut M,
        dmem: &[u8; 4096],
        hle_frame: Option<&mut RdpFrame>,
    ) {
        self.dp_end = val & 0x00FF_FFF8;
        if (self.dp_status & dp_status::START_VALID) != 0 {
            self.dp_current = self.dp_start;
            self.dp_status &= !dp_status::START_VALID;
        }
        self.process_command_fifo(mem, dmem, hle_frame);
    }

    /// Writes `DP_STATUS` (`0x0410_000C`) applying hardware set/clear control bits.
    pub fn write_dp_status<M: RcpMemory>(&mut self, val: u32, mem: &mut M, dmem: &[u8; 4096]) {
        self.write_dp_status_with_frame(val, mem, dmem, None);
    }

    /// Internal helper forwarding optional HLE `RdpFrame` when unfreezing `DP_STATUS`.
    pub(crate) fn write_dp_status_with_frame<M: RcpMemory>(
        &mut self,
        val: u32,
        mem: &mut M,
        dmem: &[u8; 4096],
        hle_frame: Option<&mut RdpFrame>,
    ) {
        use dp_status as s;
        use dp_status_write as w;

        match (
            val & w::CLR_XBUS_DMEM_DMA != 0,
            val & w::SET_XBUS_DMEM_DMA != 0,
        ) {
            (true, false) => self.dp_status &= !s::XBUS_DMEM_DMA,
            (false, true) => self.dp_status |= s::XBUS_DMEM_DMA,
            _ => {}
        }
        let was_frozen = (self.dp_status & s::FREEZE) != 0;
        match (val & w::CLR_FREEZE != 0, val & w::SET_FREEZE != 0) {
            (true, false) => self.dp_status &= !s::FREEZE,
            (false, true) => self.dp_status |= s::FREEZE,
            _ => {}
        }
        match (val & w::CLR_FLUSH != 0, val & w::SET_FLUSH != 0) {
            (true, false) => self.dp_status &= !s::FLUSH,
            (false, true) => self.dp_status |= s::FLUSH,
            _ => {}
        }
        if (val & w::CLR_TMEM_CTR) != 0 {
            self.dp_tmem_busy = 0;
        }
        if (val & w::CLR_PIPE_CTR) != 0 {
            self.dp_pipe_busy = 0;
        }
        if (val & w::CLR_CMD_CTR) != 0 {
            self.dp_busy = 0;
        }
        if (val & w::CLR_CLOCK_CTR) != 0 {
            self.dp_clock = 0;
        }

        if was_frozen && (self.dp_status & s::FREEZE) == 0 {
            self.process_command_fifo(mem, dmem, hle_frame);
        }
    }

    /// MMIO read handler for DP registers (`0x0410_0000..=0x0410_001F`).
    pub fn mmio_read(&self, addr: u32) -> u32 {
        match addr & 0x0FFF_FFFC {
            dp_mmio::DP_START => self.dp_start,
            dp_mmio::DP_END => self.dp_end,
            dp_mmio::DP_CURRENT => self.dp_current,
            dp_mmio::DP_STATUS => self.dp_status,
            dp_mmio::DP_CLOCK => self.dp_clock,
            dp_mmio::DP_BUSY => self.dp_busy,
            dp_mmio::DP_PIPE_BUSY => self.dp_pipe_busy,
            dp_mmio::DP_TMEM_BUSY => self.dp_tmem_busy,
            _ => 0,
        }
    }

    /// MMIO write handler for DP registers (`0x0410_0000..=0x0410_001F`).
    pub fn mmio_write<M: RcpMemory>(&mut self, addr: u32, val: u32, mem: &mut M, dmem: &[u8; 4096]) {
        match addr & 0x0FFF_FFFC {
            dp_mmio::DP_START => self.write_dp_start(val),
            dp_mmio::DP_END => self.write_dp_end(val, mem, dmem),
            dp_mmio::DP_STATUS => self.write_dp_status(val, mem, dmem),
            _ => {}
        }
    }

    /// Reads and executes all 64-bit commands between `dp_current` and `dp_end` from RDRAM or XBUS DMEM.
    pub fn process_command_fifo<M: RcpMemory>(
        &mut self,
        mem: &mut M,
        dmem: &[u8; 4096],
        mut hle_frame: Option<&mut RdpFrame>,
    ) {
        if (self.dp_status & dp_status::FREEZE) != 0 {
            return;
        }
        let xbus = (self.dp_status & dp_status::XBUS_DMEM_DMA) != 0;
        let mask = if xbus { 0x0FF8 } else { 0x00FF_FFF8 };
        let mut cur = self.dp_current & mask;
        let end = self.dp_end & mask;

        let mut safety = 0usize;
        while cur < end && safety < 65_536 {
            safety += 1;
            let word = if xbus {
                let off = cur as usize & 0x0FF8;
                u64::from_be_bytes([
                    dmem[off],
                    dmem[off + 1],
                    dmem[off + 2],
                    dmem[off + 3],
                    dmem[off + 4],
                    dmem[off + 5],
                    dmem[off + 6],
                    dmem[off + 7],
                ])
            } else {
                mem.read_u64_be(cur)
            };
            cur = cur.wrapping_add(8) & mask;
            self.push_command_word(word, mem, hle_frame.as_deref_mut());
        }
        self.dp_current = cur;
        self.dp_status &= !(dp_status::CMD_BUSY | dp_status::PIPE_BUSY | dp_status::TMEM_BUSY);
        self.dp_status |= dp_status::CBUF_READY;
    }

    /// Feeds a single 64-bit RDP command word into the parser, executing complete commands
    /// (including multi-word triangles and texture rectangles) immediately.
    pub fn push_command_word<M: RcpMemory>(
        &mut self,
        word: u64,
        mem: &mut M,
        hle_frame: Option<&mut RdpFrame>,
    ) {
        self.pending_cmd_buf.push(word);
        let op = ((self.pending_cmd_buf[0] >> 56) & 0x3F) as u8;
        let needed = rdp_command_words(op);
        if self.pending_cmd_buf.len() < needed {
            return;
        }
        let words = core::mem::take(&mut self.pending_cmd_buf);
        self.execute_command(&words, mem, hle_frame);
    }

    /// Feeds a complete slice of 64-bit RDP command words (may contain multiple commands).
    pub fn execute_command_stream<M: RcpMemory>(
        &mut self,
        words: &[u64],
        mem: &mut M,
        mut hle_frame: Option<&mut RdpFrame>,
    ) {
        for &w in words {
            self.push_command_word(w, mem, hle_frame.as_deref_mut());
        }
    }

    /// Executes one complete decoded RDP command (`words.len() == rdp_command_words(op)`).
    pub fn execute_command<M: RcpMemory>(
        &mut self,
        words: &[u64],
        mem: &mut M,
        hle_frame: Option<&mut RdpFrame>,
    ) {
        if words.is_empty() {
            return;
        }
        // Record raw 64-bit command words for the WebGPU Compute Parallel LLE RDP payload.
        if self.recorded_cmds.len() + words.len() <= MAX_RECORDED_RDP_WORDS {
            self.recorded_cmds.extend_from_slice(words);
        }

        let w0 = words[0];
        let op = ((w0 >> 56) & 0x3F) as u8;
        self.commands_executed = self.commands_executed.wrapping_add(1);
        self.dp_clock = self.dp_clock.wrapping_add(words.len() as u32 * 4);

        match op {
            rdp_cmd::NOP | rdp_cmd::SYNC_LOAD | rdp_cmd::SYNC_PIPE | rdp_cmd::SYNC_TILE => {}
            rdp_cmd::SYNC_FULL => {
                self.dp_irq_pending = true;
            }
            rdp_cmd::FILL_TRIANGLE..=rdp_cmd::SHADE_ZBUF_TEXTURE_TRIANGLE => {
                self.dp_busy = self.dp_busy.wrapping_add(16);
                self.dp_pipe_busy = self.dp_pipe_busy.wrapping_add(16);
                let tile_idx = ((w0 >> 48) & 7) as u8;
                self.last_tile_used = tile_idx;
                // Preserve pre-existing TMEM at snapshot 0 if a textured draw precedes any Load*.
                if (op & 2) != 0 && self.tmem_snapshots.is_empty() {
                    let _ = self.capture_tmem_snapshot();
                }
                if self.sw_raster_enabled {
                    raster::rasterize_triangle(self, words, mem);
                }
                if let Some(frame) = hle_frame {
                    self.emit_lle_triangle_to_hle_frame(words, frame);
                }
            }
            rdp_cmd::TEXTURE_RECTANGLE | rdp_cmd::TEXTURE_RECTANGLE_FLIP => {
                if words.len() >= 2 {
                    self.dp_busy = self.dp_busy.wrapping_add(8);
                    self.dp_pipe_busy = self.dp_pipe_busy.wrapping_add(8);
                    let flip = op == rdp_cmd::TEXTURE_RECTANGLE_FLIP;
                    let tile_idx = ((w0 >> 24) & 7) as u8;
                    self.last_tile_used = tile_idx;
                    if self.tmem_snapshots.is_empty() {
                        let _ = self.capture_tmem_snapshot();
                    }
                    if self.sw_raster_enabled {
                        raster::rasterize_texture_rect(self, w0, words[1], flip, mem);
                    }
                    if let Some(frame) = hle_frame {
                        self.emit_lle_texrect_to_hle_frame(w0, words[1], flip, frame);
                    }
                }
            }
            rdp_cmd::SET_KEY_GB => {
                self.key.width[1] = ((w0 >> 44) & 0xFFF) as u16;
                self.key.width[2] = ((w0 >> 32) & 0xFFF) as u16;
                self.key.center[1] = ((w0 >> 24) & 0xFF) as u8;
                self.key.scale[1] = ((w0 >> 16) & 0xFF) as u8;
                self.key.center[2] = ((w0 >> 8) & 0xFF) as u8;
                self.key.scale[2] = (w0 & 0xFF) as u8;
            }
            rdp_cmd::SET_KEY_R => {
                self.key.width[0] = ((w0 >> 16) & 0xFFF) as u16;
                self.key.center[0] = ((w0 >> 8) & 0xFF) as u8;
                self.key.scale[0] = (w0 & 0xFF) as u8;
            }
            rdp_cmd::SET_CONVERT => {
                let sext9 = |v: u64| -> i16 { (((v & 0x1FF) as i16) << 7) >> 7 };
                self.convert = RdpConvert {
                    k0: sext9(w0 >> 45),
                    k1: sext9(w0 >> 36),
                    k2: sext9(w0 >> 27),
                    k3: sext9(w0 >> 18),
                    k4: sext9(w0 >> 9),
                    k5: sext9(w0),
                };
            }
            rdp_cmd::SET_SCISSOR => {
                self.scissor = RdpScissor {
                    xh: ((w0 >> 44) & 0xFFF) as u16,
                    yh: ((w0 >> 32) & 0xFFF) as u16,
                    field: ((w0 >> 25) & 1) != 0,
                    odd: ((w0 >> 24) & 1) != 0,
                    xl: ((w0 >> 12) & 0xFFF) as u16,
                    yl: (w0 & 0xFFF) as u16,
                };
            }
            rdp_cmd::SET_PRIM_DEPTH => {
                self.colors.prim_z = ((w0 >> 16) & 0xFFFF) as u16;
                self.colors.prim_dz = (w0 & 0xFFFF) as u16;
            }
            rdp_cmd::SET_OTHER_MODES => {
                self.other_modes.hi = ((w0 >> 32) & 0x00FF_FFFF) as u32;
                self.other_modes.lo = (w0 & 0xFFFF_FFFF) as u32;
                if self.other_modes.z_compare_en() || self.other_modes.z_update_en() {
                    self.frame_used_zbuf = true;
                }
            }
            rdp_cmd::LOAD_TLUT => {
                let sl = ((w0 >> 44) & 0xFFF) as u16;
                let tl = ((w0 >> 32) & 0xFFF) as u16;
                let tile_idx = ((w0 >> 24) & 7) as usize;
                let sh = ((w0 >> 12) & 0xFFF) as u16;
                let th = (w0 & 0xFFF) as u16;
                self.tmem
                    .load_tlut(mem, &self.texture_image, &mut self.tiles[tile_idx], sl, tl, sh, th);
                self.tmem_dirty = true;
                self.record_tmem_snapshot_marker();
                self.dp_tmem_busy = self.dp_tmem_busy.wrapping_add(8);
            }
            rdp_cmd::SET_TILE_SIZE => {
                let sl = ((w0 >> 44) & 0xFFF) as u16;
                let tl = ((w0 >> 32) & 0xFFF) as u16;
                let tile_idx = ((w0 >> 24) & 7) as usize;
                let sh = ((w0 >> 12) & 0xFFF) as u16;
                let th = (w0 & 0xFFF) as u16;
                let tile = &mut self.tiles[tile_idx];
                tile.sl = sl;
                tile.tl = tl;
                tile.sh = sh;
                tile.th = th;
            }
            rdp_cmd::LOAD_BLOCK => {
                let sl = ((w0 >> 44) & 0xFFF) as u16;
                let tl = ((w0 >> 32) & 0xFFF) as u16;
                let tile_idx = ((w0 >> 24) & 7) as usize;
                let sh = ((w0 >> 12) & 0xFFF) as u16;
                let dxt = (w0 & 0xFFF) as u16;
                self.tmem.load_block(
                    mem,
                    &self.texture_image,
                    &mut self.tiles[tile_idx],
                    sl,
                    tl,
                    sh,
                    dxt,
                );
                self.tmem_dirty = true;
                self.record_tmem_snapshot_marker();
                self.dp_tmem_busy = self.dp_tmem_busy.wrapping_add(16);
            }
            rdp_cmd::LOAD_TILE => {
                let sl = ((w0 >> 44) & 0xFFF) as u16;
                let tl = ((w0 >> 32) & 0xFFF) as u16;
                let tile_idx = ((w0 >> 24) & 7) as usize;
                let sh = ((w0 >> 12) & 0xFFF) as u16;
                let th = (w0 & 0xFFF) as u16;
                self.tmem.load_tile(
                    mem,
                    &self.texture_image,
                    &mut self.tiles[tile_idx],
                    sl,
                    tl,
                    sh,
                    th,
                );
                self.tmem_dirty = true;
                self.record_tmem_snapshot_marker();
                self.dp_tmem_busy = self.dp_tmem_busy.wrapping_add(16);
            }
            rdp_cmd::SET_TILE => {
                let tile_idx = ((w0 >> 24) & 7) as usize;
                let tile = &mut self.tiles[tile_idx];
                tile.format = ImageFormat::from_u8(((w0 >> 53) & 7) as u8);
                tile.size = ImageSize::from_u8(((w0 >> 51) & 3) as u8);
                tile.line = ((w0 >> 41) & 0x1FF) as u16;
                tile.tmem = ((w0 >> 32) & 0x1FF) as u16;
                tile.palette = ((w0 >> 20) & 0xF) as u8;
                tile.clamp_t = ((w0 >> 19) & 1) != 0;
                tile.mirror_t = ((w0 >> 18) & 1) != 0;
                tile.mask_t = ((w0 >> 14) & 0xF) as u8;
                tile.shift_t = ((w0 >> 10) & 0xF) as u8;
                tile.clamp_s = ((w0 >> 9) & 1) != 0;
                tile.mirror_s = ((w0 >> 8) & 1) != 0;
                tile.mask_s = ((w0 >> 4) & 0xF) as u8;
                tile.shift_s = (w0 & 0xF) as u8;
            }
            rdp_cmd::FILL_RECTANGLE => {
                self.dp_busy = self.dp_busy.wrapping_add(4);
                if self.sw_raster_enabled {
                    raster::rasterize_fill_rect(self, w0, mem);
                }
                if let Some(frame) = hle_frame {
                    self.emit_lle_fillrect_to_hle_frame(w0, frame);
                }
            }
            rdp_cmd::SET_FILL_COLOR => {
                self.colors.fill_color = (w0 & 0xFFFF_FFFF) as u32;
            }
            rdp_cmd::SET_FOG_COLOR => {
                self.colors.fog_color = [
                    ((w0 >> 24) & 0xFF) as u8,
                    ((w0 >> 16) & 0xFF) as u8,
                    ((w0 >> 8) & 0xFF) as u8,
                    (w0 & 0xFF) as u8,
                ];
            }
            rdp_cmd::SET_BLEND_COLOR => {
                self.colors.blend_color = [
                    ((w0 >> 24) & 0xFF) as u8,
                    ((w0 >> 16) & 0xFF) as u8,
                    ((w0 >> 8) & 0xFF) as u8,
                    (w0 & 0xFF) as u8,
                ];
            }
            rdp_cmd::SET_PRIM_COLOR => {
                self.colors.prim_min_level = ((w0 >> 40) & 0x1F) as u8;
                self.colors.prim_lod_frac = ((w0 >> 32) & 0xFF) as u8;
                self.colors.prim_color = [
                    ((w0 >> 24) & 0xFF) as u8,
                    ((w0 >> 16) & 0xFF) as u8,
                    ((w0 >> 8) & 0xFF) as u8,
                    (w0 & 0xFF) as u8,
                ];
            }
            rdp_cmd::SET_ENV_COLOR => {
                self.colors.env_color = [
                    ((w0 >> 24) & 0xFF) as u8,
                    ((w0 >> 16) & 0xFF) as u8,
                    ((w0 >> 8) & 0xFF) as u8,
                    (w0 & 0xFF) as u8,
                ];
            }
            rdp_cmd::SET_COMBINE => {
                self.combine.hi = ((w0 >> 32) & 0x00FF_FFFF) as u32;
                self.combine.lo = (w0 & 0xFFFF_FFFF) as u32;
            }
            rdp_cmd::SET_TEXTURE_IMAGE => {
                self.texture_image = RdpTextureImage {
                    format: ImageFormat::from_u8(((w0 >> 53) & 7) as u8),
                    size: ImageSize::from_u8(((w0 >> 51) & 3) as u8),
                    width: (((w0 >> 32) & 0x3FF) as u16) + 1,
                    dram_addr: (w0 as u32) & RDRAM_ADDR_MASK,
                };
            }
            rdp_cmd::SET_Z_IMAGE => {
                self.z_image_addr = (w0 as u32) & RDRAM_ADDR_MASK;
                if self.z_image_addr != 0 {
                    self.frame_z_image_addr = self.z_image_addr;
                }
            }
            rdp_cmd::SET_COLOR_IMAGE => {
                self.color_image = RdpColorImage {
                    format: ImageFormat::from_u8(((w0 >> 53) & 7) as u8),
                    size: ImageSize::from_u8(((w0 >> 51) & 3) as u8),
                    width: (((w0 >> 32) & 0x3FF) as u16) + 1,
                    dram_addr: (w0 as u32) & RDRAM_ADDR_MASK,
                };
                let z_addr = if self.z_image_addr != 0 {
                    self.z_image_addr
                } else {
                    self.frame_z_image_addr
                };
                if z_addr == 0 || self.color_image.dram_addr != z_addr {
                    self.frame_non_z_color_image = Some(self.color_image);
                }
            }
            _ => {}
        }
    }

    /// Reads the active RDRAM `ColorImage` (`width × height`) as tightly packed RGBA8888 bytes.
    pub fn read_color_image_rgba8888<M: RcpMemory>(&self, mem: &M, height: u16) -> Vec<u8> {
        let w = self.color_image.width as usize;
        let h = height as usize;
        let mut out = alloc::vec![0u8; w * h * 4];
        let base = self.color_image.dram_addr;
        for y in 0..h {
            for x in 0..w {
                let dst = (y * w + x) * 4;
                let px = match self.color_image.size {
                    ImageSize::Bpp16 => {
                        let raw = mem.read_u16_be(base.wrapping_add(((y * w + x) * 2) as u32));
                        Tmem::unpack_rgba16(raw)
                    }
                    ImageSize::Bpp32 => {
                        let a = base.wrapping_add(((y * w + x) * 4) as u32);
                        [
                            mem.read_u8(a),
                            mem.read_u8(a.wrapping_add(1)),
                            mem.read_u8(a.wrapping_add(2)),
                            mem.read_u8(a.wrapping_add(3)),
                        ]
                    }
                    ImageSize::Bpp8 => {
                        let v = mem.read_u8(base.wrapping_add((y * w + x) as u32));
                        [v, v, v, 0xFF]
                    }
                    ImageSize::Bpp4 => [0, 0, 0, 0xFF],
                };
                out[dst..dst + 4].copy_from_slice(&px);
            }
        }
        out
    }

    /// Projects a screen-space coordinate `(x, y)` into OpenGL NDC `[-1, 1]` for HLE fallback.
    #[inline]
    fn screen_to_ndc(&self, x: f32, y: f32) -> (f32, f32) {
        let fb_w = (self.color_image.width as f32).max(1.0);
        let fb_h = (self.scissor.max_y() as f32).max(240.0);
        let nx = (x / fb_w) * 2.0 - 1.0;
        let ny = 1.0 - (y / fb_h) * 2.0;
        (nx, ny)
    }

    /// Decodes `self.colors.fill_color` into normalized RGBA `[0, 1]` for HLE `CycleType::Fill`.
    #[inline]
    fn fill_color_rgba_f32(&self) -> [f32; 4] {
        let rgba = match self.color_image.size {
            ImageSize::Bpp32 => self.colors.fill_color.to_be_bytes(),
            ImageSize::Bpp8 => {
                let v = (self.colors.fill_color >> 24) as u8;
                [v, v, v, 0xFF]
            }
            _ => Tmem::unpack_rgba16((self.colors.fill_color >> 16) as u16),
        };
        [
            rgba[0] as f32 / 255.0,
            rgba[1] as f32 / 255.0,
            rgba[2] as f32 / 255.0,
            1.0,
        ]
    }

    /// Emits a quad into `frame` for an LLE `FillRectangle` so WebGL2 HLE fallback stays in sync.
    fn emit_lle_fillrect_to_hle_frame(&self, w0: u64, frame: &mut RdpFrame) {
        let xl = (((w0 >> 44) & 0xFFF) as f32) * 0.25;
        let yl = (((w0 >> 32) & 0xFFF) as f32) * 0.25;
        let xh = (((w0 >> 12) & 0xFFF) as f32) * 0.25;
        let yh = ((w0 & 0xFFF) as f32) * 0.25;
        let cycle = self.other_modes.cycle_type();
        let (x1, y1) = if matches!(cycle, CycleType::Fill | CycleType::Copy) {
            (xl + 1.0, yl + 1.0)
        } else {
            (xl, yl)
        };
        let col = if cycle == CycleType::Fill {
            self.fill_color_rgba_f32()
        } else {
            [1.0, 1.0, 1.0, 1.0]
        };
        let (nx0, ny0) = self.screen_to_ndc(xh, yh);
        let (nx1, ny1) = self.screen_to_ndc(x1, y1);
        let lod = self.colors.prim_lod_frac as f32 / 255.0;
        let v0 = N64RdpVertex {
            pos: [nx0, ny0, 0.0, 1.0],
            color: col,
            uv: [0.0, 0.0],
            fog_z: [0.0, lod],
        };
        let v1 = N64RdpVertex {
            pos: [nx1, ny0, 0.0, 1.0],
            color: col,
            uv: [1.0, 0.0],
            fog_z: [0.0, lod],
        };
        let v2 = N64RdpVertex {
            pos: [nx1, ny1, 0.0, 1.0],
            color: col,
            uv: [1.0, 1.0],
            fog_z: [0.0, lod],
        };
        let v3 = N64RdpVertex {
            pos: [nx0, ny1, 0.0, 1.0],
            color: col,
            uv: [0.0, 1.0],
            fog_z: [0.0, lod],
        };
        frame.push_quad(self, false, 0, [v0, v1, v2, v3]);
    }

    /// Emits a textured quad into `frame` for an LLE `TextureRectangle`/`TextureRectangleFlip`.
    fn emit_lle_texrect_to_hle_frame(&self, w0: u64, w1: u64, flip: bool, frame: &mut RdpFrame) {
        let xl = (((w0 >> 44) & 0xFFF) as f32) * 0.25;
        let yl = (((w0 >> 32) & 0xFFF) as f32) * 0.25;
        let tile_idx = ((w0 >> 24) & 7) as u8;
        let xh = (((w0 >> 12) & 0xFFF) as f32) * 0.25;
        let yh = ((w0 & 0xFFF) as f32) * 0.25;
        let s0 = (((w1 >> 48) & 0xFFFF) as i16 as f32) / 32.0;
        let t0 = (((w1 >> 32) & 0xFFFF) as i16 as f32) / 32.0;
        let raw_dsdx = (((w1 >> 16) & 0xFFFF) as i16 as f32) / 1024.0;
        let dtdy = ((w1 & 0xFFFF) as i16 as f32) / 1024.0;

        let cycle = self.other_modes.cycle_type();
        let (x1, y1) = if matches!(cycle, CycleType::Fill | CycleType::Copy) {
            (xl + 1.0, yl + 1.0)
        } else {
            (xl, yl)
        };
        let dsdx = if cycle == CycleType::Copy {
            raw_dsdx * 0.25
        } else {
            raw_dsdx
        };

        let tile = &self.tiles[tile_idx as usize];
        let tw = (tile.width_texels() as f32).max(1.0);
        let th = (tile.height_texels() as f32).max(1.0);
        let w = (x1 - xh).max(1.0);
        let h = (y1 - yh).max(1.0);
        let s_origin = s0 - (tile.sl as f32) * 0.25;
        let t_origin = t0 - (tile.tl as f32) * 0.25;
        let s1 = s_origin + dsdx * if flip { h } else { w };
        let t1 = t_origin + dtdy * if flip { w } else { h };

        let (nx0, ny0) = self.screen_to_ndc(xh, yh);
        let (nx1, ny1) = self.screen_to_ndc(x1, y1);
        let u0 = s_origin / tw;
        let v0_uv = t_origin / th;
        let u1 = s1 / tw;
        let v1_uv = t1 / th;
        let lod = self.colors.prim_lod_frac as f32 / 255.0;
        let col = if cycle == CycleType::Fill {
            self.fill_color_rgba_f32()
        } else {
            [1.0, 1.0, 1.0, 1.0]
        };

        let (uv_tr, uv_bl) = if flip {
            ([u0, v1_uv], [u1, v0_uv])
        } else {
            ([u1, v0_uv], [u0, v1_uv])
        };
        let verts = [
            N64RdpVertex {
                pos: [nx0, ny0, 0.0, 1.0],
                color: col,
                uv: [u0, v0_uv],
                fog_z: [0.0, lod],
            },
            N64RdpVertex {
                pos: [nx1, ny0, 0.0, 1.0],
                color: col,
                uv: uv_tr,
                fog_z: [0.0, lod],
            },
            N64RdpVertex {
                pos: [nx1, ny1, 0.0, 1.0],
                color: col,
                uv: [u1, v1_uv],
                fog_z: [0.0, lod],
            },
            N64RdpVertex {
                pos: [nx0, ny1, 0.0, 1.0],
                color: col,
                uv: uv_bl,
                fog_z: [0.0, lod],
            },
        ];
        frame.push_quad(self, cycle != CycleType::Fill, tile_idx, verts);
    }

    /// Emits a projected HLE triangle into `frame` from an LLE RDP triangle command (`0x08..=0x0F`).
    fn emit_lle_triangle_to_hle_frame(&self, words: &[u64], frame: &mut RdpFrame) {
        if words.len() < 4 {
            return;
        }
        let op = ((words[0] >> 56) & 0x3F) as u8;
        let has_shade = (op & 4) != 0;
        let has_tex = (op & 2) != 0;
        let tile_idx = ((words[0] >> 48) & 7) as u8;
        let cycle = self.other_modes.cycle_type();

        let sext14_i32 = |v: u64| -> i32 { ((((v & 0x3FFF) as i16) << 2) >> 2) as i32 };
        let yl_q = sext14_i32(words[0] >> 32);
        let ym_q = sext14_i32(words[0] >> 16);
        let yh_q = sext14_i32(words[0]);
        let yl = yl_q as f32 * 0.25;
        let ym = ym_q as f32 * 0.25;
        let yh = yh_q as f32 * 0.25;
        let xl = ((words[1] >> 32) as i32 as f32) / 65536.0;
        let xh = ((words[2] >> 32) as i32 as f32) / 65536.0;
        let dxhdy = (words[2] as i32 as f32) / 65536.0;
        let xm = ((words[3] >> 32) as i32 as f32) / 65536.0;
        let dxmdy = (words[3] as i32 as f32) / 65536.0;

        let x_top = xh;
        let x_mid_l = if ym_q == yh_q {
            xl
        } else {
            xm + dxmdy * (ym - yh)
        };
        let x_bot_h = xh + dxhdy * (yl - yh);

        let col = if cycle == CycleType::Fill {
            self.fill_color_rgba_f32()
        } else if has_shade && words.len() >= 12 {
            let r = (((words[4] >> 48) & 0xFFFF) as i16 as f32 / 255.0).clamp(0.0, 1.0);
            let g = (((words[4] >> 32) & 0xFFFF) as i16 as f32 / 255.0).clamp(0.0, 1.0);
            let b = (((words[4] >> 16) & 0xFFFF) as i16 as f32 / 255.0).clamp(0.0, 1.0);
            let a = ((words[4] & 0xFFFF) as i16 as f32 / 255.0).clamp(0.0, 1.0);
            [r, g, b, a]
        } else {
            [
                self.colors.prim_color[0] as f32 / 255.0,
                self.colors.prim_color[1] as f32 / 255.0,
                self.colors.prim_color[2] as f32 / 255.0,
                self.colors.prim_color[3] as f32 / 255.0,
            ]
        };

        let (nx0, ny0) = self.screen_to_ndc(x_top, yh);
        let (nx1, ny1) = self.screen_to_ndc(x_mid_l, ym);
        let (nx2, ny2) = self.screen_to_ndc(x_bot_h, yl);
        let lod = self.colors.prim_lod_frac as f32 / 255.0;
        let verts = [
            N64RdpVertex {
                pos: [nx0, ny0, 0.0, 1.0],
                color: col,
                uv: [0.0, 0.0],
                fog_z: [0.0, lod],
            },
            N64RdpVertex {
                pos: [nx1, ny1, 0.0, 1.0],
                color: col,
                uv: [1.0, 0.0],
                fog_z: [0.0, lod],
            },
            N64RdpVertex {
                pos: [nx2, ny2, 0.0, 1.0],
                color: col,
                uv: [0.5, 1.0],
                fog_z: [0.0, lod],
            },
        ];
        frame.push_triangle(self, has_tex && cycle != CycleType::Fill, tile_idx, verts);
    }
}
