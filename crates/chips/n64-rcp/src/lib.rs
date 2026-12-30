// SPDX-License-Identifier: MIT
//! Clean-room Nintendo 64 Reality Coprocessor (`wasmulator-n64-rcp`):
//! - **Full Clean-Room LLE RSP (@ 62.5 MHz)**: `4 KiB` IMEM + `4 KiB` DMEM, all `SP_*` MMIO & DMA,
//!   complete scalar MIPS subset + `LWC2`/`SWC2` vector loads/stores, complete 128-bit VU with safe
//!   `wasm32 simd128` (`i16x8`/`i32x4`) fast paths & bit-identical portable scalar fallback.
//! - **Clean-Room HLE RSP Fast Path** (`RspMode::Lle` default / `RspMode::Hle`): microcode family
//!   detector and decoders for `Fast3D`, `F3DEX`, `F3DEX2`, `S2DEX`, and `ASP` audio ABI.
//! - **Full Clean-Room LLE RDP + `4 KiB` TMEM + Deterministic Reference Software Rasterizer**
//!   directly mutating RDRAM `ColorImage` & `ZImage` (`RGBA16`/`RGBA32`, 2-cycle combiner, Z-buf,
//!   alpha compare/dither, blender, scissor, Fill/Copy/1-cycle/2-cycle).
//! - **Locked Dual-Mode `WGP1` Emitter** (`N64_RDP_PIPELINE_RAW = 4`): emits BOTH the WebGPU
//!   Compute Parallel LLE RDP payload (`SetUniforms(slot = 4)` `"RDP1"` + `slot = 5` `4096`B TMEM)
//!   AND the HLE vertex/fragment draw stream (`48`B stride, `96`B `slot = 0`, Virtual RTTs) for
//!   WebGPU HLE & approximate WebGL2 fallback.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod disasm;
pub mod emitter;
pub mod memory;
pub mod rdp;
pub mod rsp;
mod serde_helpers;

#[cfg(test)]
mod tests;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{GpuCommandBuffer, ShaderPipelineId};

pub use disasm::{disassemble_rdp, disassemble_rsp, COP0_NAMES, GPR_NAMES};
pub use emitter::{
    clamp_internal_scale, compute_header_flags, encode_tmem_select_nop, pipeline_flags, tex_flags,
    tex_upload_flags, vi_ctrl_bits, CachedTexture, N64ComputeLleHeader, N64RdpVertex,
    N64UniformSlot0, N64VideoConfig, RdpDrawBatch, RdpFrame, TextureCache, VirtualRttSlot,
    VirtualRttTracker, Wgp1Emitter, CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK, INDEX_FORMAT_U16,
    INDEX_FORMAT_U32, MAX_FRAME_BATCHES, MAX_FRAME_INDICES, MAX_FRAME_VERTICES,
    MAX_TMEM_SNAPSHOTS, MAX_VIRTUAL_RTTS, N64_COMPUTE_LLE_HEADER_BYTES, N64_COMPUTE_LLE_MAGIC,
    N64_COMPUTE_LLE_UNIFORM_SLOT, N64_COMPUTE_TMEM_UNIFORM_SLOT, N64_RDP_PIPELINE_RAW,
    N64_TMEM_SELECT_NOP_HI_TAG, N64_TMEM_SELECT_NOP_LO_MAGIC, SHADER_N64_RDP_UNIFORM_SLOT0_BYTES,
    SHADER_N64_RDP_VERTEX_STRIDE, TEX_FORMAT_RGBA8888, TOPOLOGY_TRIANGLE_LIST,
};
pub use memory::{xxhash64, FlatRdram, RcpMemory, N64_RDRAM_4MB, N64_RDRAM_8MB, RDRAM_ADDR_MASK};
pub use rdp::raster::{decode_z_word, encode_z_word, evaluate_combiner};
pub use rdp::tmem::{
    ImageFormat, ImageSize, RdpConvert, RdpTextureImage, RdpTile, Tmem, TMEM_BYTES,
};
pub use rdp::{
    dp_mmio, dp_status, dp_status_write, rdp_cmd, rdp_command_words, CycleType, Rdp, RdpColorImage,
    RdpColors, RdpCombineMode, RdpKey, RdpOtherModes, RdpScissor, MAX_RECORDED_RDP_WORDS,
};
pub use rsp::hle::{
    detect_microcode_family, task_type, try_execute_hle_task, AspAudioState, HleResult,
    MicrocodeFamily, OsTask, OSTASK_DMEM_OFFSET,
};
pub use rsp::vu::{simd as vu_simd, VuState, RCP_LUT, RSQ_LUT};
pub use rsp::{
    sp_mmio, sp_status, sp_status_write, Rsp, RspMode, RSP_CLOCK_HZ, RSP_DMEM_BYTES, RSP_IMEM_BYTES,
};

/// Unified Nintendo 64 Reality Coprocessor (`RSP` + `RDP` + dual-mode `WGP1` emitter).
///
/// Guest silicon state (`rsp`, `rdp`, `video_cfg`) is serialized cleanly via `serde`, while
/// transient host caches (`frame`, `tex_cache`, `emitter`) are skipped and rebuilt on restore.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Rcp {
    pub rsp: Rsp,
    pub rdp: Rdp,
    pub video_cfg: N64VideoConfig,

    #[cfg_attr(feature = "serde", serde(skip))]
    pub frame: RdpFrame,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub tex_cache: TextureCache,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub emitter: Wgp1Emitter,
}

impl Default for Rcp {
    fn default() -> Self {
        Self::new()
    }
}

impl Rcp {
    /// Creates a new N64 RCP defaulting to cycle-accurate LLE RSP (`RspMode::Lle`) and WebGPU
    /// Compute Parallel LLE RDP preferred (`prefer_compute_lle = true`).
    pub fn new() -> Self {
        Self {
            rsp: Rsp::new(),
            rdp: Rdp::new(),
            video_cfg: N64VideoConfig::default(),
            frame: RdpFrame::with_capacity(2048, 4096),
            tex_cache: TextureCache::new(),
            emitter: Wgp1Emitter::new(),
        }
    }

    /// Resets RSP, RDP, and host caches while keeping current `RspMode` and `N64VideoConfig`.
    pub fn reset(&mut self) {
        self.rsp.reset();
        self.rdp.reset();
        self.frame.clear();
        self.frame.video_cfg = self.video_cfg;
        self.tex_cache.clear();
    }

    /// Re-initializes transient host staging buffers after loading a `serde` SaveState.
    pub fn post_load_restore(&mut self) {
        self.video_cfg.internal_scale = clamp_internal_scale(self.video_cfg.internal_scale);
        self.frame = RdpFrame::with_capacity(2048, 4096);
        self.frame.video_cfg = self.video_cfg;
        self.tex_cache = TextureCache::new();
        self.emitter = Wgp1Emitter::new();
        self.rdp.tmem_dirty = true;
        self.rdp.tmem_snapshots.clear();
        self.rdp.tmem_snapshot_hashes.clear();
    }

    /// Selects RSP execution mode (`RspMode::Lle` default, or `RspMode::Hle`).
    pub fn set_rsp_mode(&mut self, mode: RspMode) {
        self.rsp.mode = mode;
    }

    /// Updates presentation / Compute-LLE / VI / scaling configuration.
    pub fn set_video_config(&mut self, cfg: N64VideoConfig) {
        self.video_cfg = cfg;
        self.video_cfg.internal_scale = clamp_internal_scale(cfg.internal_scale);
        self.frame.video_cfg = self.video_cfg;
    }

    /// Sets the primary VI framebuffer RDRAM origin (`render_target_id = 0`).
    pub fn set_primary_fb_addr(&mut self, dram_addr: u32) {
        self.frame.rtt_tracker.primary_fb_addr = dram_addr & RDRAM_ADDR_MASK;
    }

    /// Clears per-frame staged HLE geometry & recorded LLE RDP command log.
    pub fn begin_frame(&mut self) {
        self.frame.clear();
        self.frame.video_cfg = self.video_cfg;
        self.rdp.begin_frame();
    }

    /// Consumes pending MI SP and DP interrupt flags (`(sp_irq, dp_irq)`).
    #[inline]
    pub fn take_interrupts(&mut self) -> (bool, bool) {
        let sp = self.rsp.sp_irq_pending;
        let dp = self.rdp.dp_irq_pending;
        self.rsp.sp_irq_pending = false;
        self.rdp.dp_irq_pending = false;
        (sp, dp)
    }

    /// Unified MMIO read covering SP DMEM (`0x0400_0000`), SP IMEM (`0x0400_1000`),
    /// SP registers (`0x0404_0000`, `0x0408_0000`), and DP registers (`0x0410_0000`).
    pub fn mmio_read_u32(&mut self, phys_addr: u32) -> u32 {
        match phys_addr {
            0x0400_0000..=0x0400_0FFF => self.rsp.read_dmem_u32((phys_addr & 0xFFF) as usize),
            0x0400_1000..=0x0400_1FFF => self.rsp.read_imem_u32((phys_addr & 0xFFF) as usize),
            0x0404_0000..=0x0408_FFFF => self.rsp.mmio_read(phys_addr),
            0x0410_0000..=0x041F_FFFF => self.rdp.mmio_read(phys_addr),
            _ => 0,
        }
    }

    /// Unified MMIO write covering SP DMEM, SP IMEM, SP registers, and DP registers.
    ///
    /// When `SP_STATUS` clears `HALT` while `RspMode::Hle` is active, automatically attempts
    /// clean-room HLE `OSTask` dispatch (`Fast3D`/`F3DEX`/`F3DEX2`/`S2DEX`/`ASP`) before falling
    /// back to LLE RSP if the microcode is custom/unrecognized.
    pub fn mmio_write_u32<M: RcpMemory>(&mut self, phys_addr: u32, val: u32, mem: &mut M) {
        match phys_addr {
            0x0400_0000..=0x0400_0FFF => {
                self.rsp.write_dmem_u32((phys_addr & 0xFFF) as usize, val);
            }
            0x0400_1000..=0x0400_1FFF => {
                self.rsp.write_imem_u32((phys_addr & 0xFFF) as usize, val);
            }
            0x0404_0000..=0x0408_FFFF => {
                let was_halted = self.rsp.is_halted();
                self.rsp.mmio_write(phys_addr, val, mem);
                if was_halted && !self.rsp.is_halted() && self.rsp.mode == RspMode::Hle {
                    let _ = try_execute_hle_task(
                        &mut self.rsp,
                        &mut self.rdp,
                        mem,
                        &mut self.frame,
                        None,
                    );
                }
            }
            0x0410_0000..=0x041F_FFFF => {
                if (phys_addr & 0x0FFF_FFFC) == dp_mmio::DP_END {
                    self.rdp.dp_end = val & 0x00FF_FFF8;
                    if (self.rdp.dp_status & dp_status::START_VALID) != 0 {
                        self.rdp.dp_current = self.rdp.dp_start;
                        self.rdp.dp_status &= !dp_status::START_VALID;
                    }
                    self.rdp
                        .process_command_fifo(mem, &self.rsp.dmem, Some(&mut self.frame));
                } else {
                    self.rdp.mmio_write(phys_addr, val, mem, &self.rsp.dmem);
                }
            }
            _ => {}
        }
    }

    /// Steps the RSP up to `max_cycles` in LLE mode (no-op if halted).
    pub fn step_rsp<M: RcpMemory>(&mut self, mem: &mut M, max_cycles: u32) -> u32 {
        self.rsp
            .run_lle_with_frame(&mut self.rdp, mem, max_cycles, Some(&mut self.frame))
    }

    /// Explicitly runs an HLE RSP task (with optional explicit [`MicrocodeFamily`] override).
    pub fn run_hle_task<M: RcpMemory>(
        &mut self,
        mem: &mut M,
        override_family: Option<MicrocodeFamily>,
    ) -> HleResult {
        try_execute_hle_task(
            &mut self.rsp,
            &mut self.rdp,
            mem,
            &mut self.frame,
            override_family,
        )
    }

    /// Feeds raw 64-bit RDP command words directly into the RDP parser, reference rasterizer,
    /// Compute LLE log, and HLE fallback frame.
    pub fn execute_rdp_commands<M: RcpMemory>(&mut self, words: &[u64], mem: &mut M) {
        self.rdp
            .execute_command_stream(words, mem, Some(&mut self.frame));
    }

    /// Emits the deterministic dual-mode `WGP1` stream into `out` (`pipeline` is passed by the
    /// caller so Wave 1 does not modify `crates/core/api`; Wave 2 passes `ShaderPipelineId::N64Rdp`).
    pub fn emit_gpu_commands(&mut self, out: &mut GpuCommandBuffer, pipeline: ShaderPipelineId) {
        self.emitter.emit_gpu_commands(
            out,
            pipeline,
            &mut self.rdp,
            &mut self.frame,
            &mut self.tex_cache,
            &self.video_cfg,
        );
    }
}
