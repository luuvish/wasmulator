// SPDX-License-Identifier: MIT
//! Complete clean-room PlayStation 1 / PSX system engine ([`PsxMachine`]) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`]:
//! - MIPS I R3000A @ `33.8688 MHz` + COP0 + 4 KiB I-Cache + COP2 GTE + PGXP (`wasmulator-cpu-mips-r3000a`)
//! - `2 MiB` Main RAM + 4 KiB Dirty-Page Rewind + `1 KiB` Scratchpad + `1 MiB` VRAM + `512 KiB` SPU RAM
//! - Complete GPU (`GP0`/`GP1` + SW2D/3D + locked `WGP1` `SHADER_PSX_3D` `1×–4×` + PGXP + Virtual RTT)
//! - Clean-room MDEC, 24-ch SPU + 44.1->48 kHz SIMD windowed-Sinc `DrcResampler`, CD-ROM/CHD streaming
//!   & multi-disc hot-swap, 4P Multitap DualShock + Rumble + dual `128 KiB` persistent Memory Cards
//! - Clean-Room HLE BIOS (`A0`/`B0`/`C0`, `PS-X EXE`, ISO9660 `SYSTEM.CNF`) seamlessly overridden
//!   when optional `512 KiB` BYO `psx-bios` is mounted
//! - Guest-only TLV `WMLT` SaveState (`MAIN_RAM` fast path for stride-6 Dirty-Page Rewind)
//! - PSX GameShark / Action Replay + Raw RAM cheats via `CheatEngine`.

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{parse_cue, parse_m3u, CdImage, OpenedDisc, CHD_MAGIC, PSX_EXE_MAGIC};
use wasmulator_core_api::{
    AudioSink, BlockStorage, Breakpoint, BreakpointKind, CheatTable, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, Machine, ResetKind, SaveStateError,
    SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_mips_r3000a::{cop0, CpuR3000a, R3000aState};
use wasmulator_runtime_common::{
    CheatEngine, DrcConfig, DrcResampler, DrcResamplerSnapshot, Sha256, PAGE_SHIFT,
};
use wasmulator_sound_psx_spu::PsxSpuSnapshot;

use crate::bus::{PsxBus, IRQ_SPU};
use crate::cdrom::PsxCdromSnapshot;
use crate::dma::PsxDma;
use crate::gpu::{PsxGpuRegState, IRQ_VBLANK};
use crate::hle_bios::{
    boot_iso9660_disc, build_synthetic_smoke_psx_exe, detect_pal_region_from_disc, load_psx_exe,
    sync_pad_buffers_to_ram, PsxHleBios,
};
use crate::mdec::PsxMdec;
use crate::profile::{
    clamp_3d_scale, firmware_ids, media_slots, PsxConfig, PsxControllerMode, PsxRegion,
    PsxVideoOptions, PSX_AUDIO_SAMPLE_RATE_HZ_EXACT, PSX_BIOS_BYTES, PSX_CYCLES_PER_AUDIO_SAMPLE,
    PSX_DESCRIPTOR, PSX_MAIN_RAM_BYTES, PSX_MEMORY_CARD_BYTES, PSX_NTSC_CYCLES_PER_SCANLINE,
    PSX_NTSC_SCANLINES, PSX_PAL_CYCLES_PER_SCANLINE, PSX_PAL_DESCRIPTOR, PSX_PAL_SCANLINES,
    PSX_SCRATCHPAD_BYTES,
};
use crate::sio::PsxSio;
use crate::timers::PsxTimers;

/// Current WMLT SaveState schema version for `SystemId::Psx`.
pub const PSX_SCHEMA_VERSION: u16 = 1;

/// Execution quantum per scanline block chunk (R3000A CPU cycles).
const CPU_QUANTUM_CYCLES: u32 = 512;

/// Retained boot payload so `reset(ResetKind::Hard)` deterministically reloads the mounted title.
#[derive(Clone, Debug)]
enum BootSource {
    SyntheticSmoke,
    PsxExe {
        bytes: Vec<u8>,
        fingerprint: [u8; 32],
        detected_pal: bool,
    },
    OpticalDisc {
        fingerprint: [u8; 32],
        detected_pal: bool,
    },
}

/// Guest-only serializable peripheral snapshot (`PERIPH` TLV section).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct PsxPeripheralsSnapshot {
    i_stat: u32,
    i_mask: u32,
    mem_ctrl: [u32; 9],
    ram_size_reg: u32,
    cache_ctrl: u32,
    dma: PsxDma,
    timers: PsxTimers,
    mdec: PsxMdec,
    cdrom: PsxCdromSnapshot,
    sio: PsxSio,
    hle: PsxHleBios,
}

/// Guest-only serializable scheduler & resampler snapshot (`SCHED` TLV section).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PsxSchedulerState {
    pub config: PsxConfig,
    pub detected_pal: bool,
    pub frame_number: u64,
    pub audio_cycle_acc: u32,
    pub media_fingerprint: [u8; 32],
    pub resampler: DrcResamplerSnapshot,
}

/// Zero-allocation wrapper counting stereo frames emitted by `DrcResampler`.
struct CountingAudioSink<'a> {
    inner: &'a mut dyn AudioSink,
    frames_written: u32,
}

impl AudioSink for CountingAudioSink<'_> {
    #[inline]
    fn sample_rate_hz(&self) -> u32 {
        self.inner.sample_rate_hz()
    }

    #[inline]
    fn push_stereo_f32(&mut self, interleaved: &[f32]) {
        self.frames_written = self
            .frames_written
            .saturating_add((interleaved.len() / 2) as u32);
        self.inner.push_stereo_f32(interleaved);
    }

    #[inline]
    fn buffer_fill_ratio(&self) -> f32 {
        self.inner.buffer_fill_ratio()
    }
}

/// Complete clean-room PlayStation 1 / PSX system engine implementing [`Machine`] and
/// [`DebugInspector`].
pub struct PsxMachine {
    pub(crate) config: PsxConfig,
    pub(crate) cpu: CpuR3000a,
    pub(crate) bus: PsxBus,
    resampler: DrcResampler,
    cheats: CheatEngine,
    mc_storage: [Option<Box<dyn BlockStorage>>; 2],
    boot_source: BootSource,
    pub(crate) detected_pal: bool,
    pub(crate) media_fingerprint: [u8; 32],
    pub(crate) frame_number: u64,
    audio_cycle_acc: u32,
    audio_mix_scratch: Vec<f32>,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for PsxMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl PsxMachine {
    /// Creates a new PSX machine for CLI/TUI/native use (SW3D enabled, preloaded with the
    /// clean-room synthetic smoke `PS-X EXE`).
    pub fn new() -> Self {
        Self::with_config(PsxConfig::default())
    }

    /// Creates a new PSX machine tailored for browser Web Workers (`WasmulatorPsx`):
    /// hardware `WGP1` `SHADER_PSX_3D` (`1×–4×` + PGXP, SW3D disabled).
    pub fn new_for_wasm() -> Self {
        Self::with_config(PsxConfig::for_wasm())
    }

    /// Creates a new PSX machine with explicit [`PsxConfig`].
    pub fn with_config(config: PsxConfig) -> Self {
        let mut cpu = CpuR3000a::new();
        cpu.set_pgxp_enabled(config.video.pgxp_enabled);
        let bus = PsxBus::new(config);
        let mut machine = Self {
            config,
            cpu,
            bus,
            resampler: DrcResampler::new(DrcConfig::new(
                PSX_AUDIO_SAMPLE_RATE_HZ_EXACT,
                CANONICAL_SAMPLE_RATE_HZ as f64,
            )),
            cheats: CheatEngine::new(),
            mc_storage: [None, None],
            boot_source: BootSource::SyntheticSmoke,
            detected_pal: false,
            media_fingerprint: [0u8; 32],
            frame_number: 0,
            audio_cycle_acc: 0,
            audio_mix_scratch: Vec::with_capacity(2048 * 2),
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    #[inline]
    pub const fn config(&self) -> PsxConfig {
        self.config
    }

    #[inline]
    pub const fn cpu(&self) -> &CpuR3000a {
        &self.cpu
    }

    #[inline]
    pub fn cpu_mut(&mut self) -> &mut CpuR3000a {
        &mut self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &PsxBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut PsxBus {
        &mut self.bus
    }

    #[inline]
    pub const fn frame_number(&self) -> u64 {
        self.frame_number
    }

    /// Returns `true` when effective timing is PAL (`50.00 Hz`), else NTSC (`59.94 Hz`).
    #[inline]
    pub const fn effective_is_pal(&self) -> bool {
        self.config.region.is_pal(self.detected_pal)
    }

    /// Sets NTSC / PAL / Auto region selection cleanly.
    pub fn set_region(&mut self, region: PsxRegion) {
        self.config.region = region;
        let is_pal = self.effective_is_pal();
        self.bus.cdrom.is_pal_region = is_pal;
        self.bus.gpu.reg.is_pal_video = is_pal;
    }

    /// Updates hardware 3D & presentation video options (`1×–4×`, PGXP, dithering, 24-bit, Bob).
    pub fn set_video_options(&mut self, options: PsxVideoOptions) {
        let clamped = options.clamped();
        self.config.video = clamped;
        self.bus.gpu.video_options = clamped;
        self.cpu.set_pgxp_enabled(clamped.pgxp_enabled);
    }

    /// Returns current [`PsxVideoOptions`].
    #[inline]
    pub const fn video_options(&self) -> PsxVideoOptions {
        self.config.video
    }

    /// Switches SIO0 controller mode (`Digital` `0x41` vs `DualShock` `0x73` + Rumble).
    pub fn set_controller_mode(&mut self, mode: PsxControllerMode) {
        self.config.controller_mode = mode;
        self.bus.sio.set_controller_mode(mode);
    }

    /// Enables or disables software 2D/3D rasterization into VRAM.
    pub fn set_software_3d_enabled(&mut self, enabled: bool) {
        self.config.software_3d_enabled = enabled;
        self.bus.gpu.software_3d_enabled = enabled;
    }

    /// Unmounts an optional BYO firmware slot (`psx-bios`), reverting cleanly to HLE BIOS.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id != firmware_ids::BIOS {
            return Err(CoreError::InvalidState(format!(
                "unknown PSX firmware slot '{slot_id}'"
            )));
        }
        self.bus.byo_bios = None;
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Exports raw `128 KiB` Memory Card bytes for `mc0` (`slot 1`) or `mc1` (`slot 2`).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::MC0 => self.bus.sio.memcards[0].data.clone(),
            media_slots::MC1 => self.bus.sio.memcards[1].data.clone(),
            _ => Vec::new(),
        }
    }

    /// Hot-swaps a new optical disc into `DiscTray` **without resetting CPU or RAM**, cycling
    /// lid open->close so running multi-disc titles detect disc insertion via `Getstat` bit 4.
    pub fn swap_disc(&mut self, storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let disc = open_optical_disc(storage)?;
        let fp = disc.disc_fingerprint();
        self.bus.cdrom.hot_swap_disc(disc);
        self.media_fingerprint = fp;
        if let BootSource::OpticalDisc { fingerprint, .. } = &mut self.boot_source {
            *fingerprint = fp;
        }
        Ok(())
    }

    /// Mounts a `.cue` disc paired with its backing binary file(s) directly (used by CLI/tests).
    pub fn mount_cue_disc(
        &mut self,
        cue_text: &str,
        files: Vec<Box<dyn BlockStorage>>,
    ) -> Result<(), CoreError> {
        let opened = OpenedDisc::open_cue(cue_text, files)
            .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
        self.mount_opened_disc(Box::new(opened))
    }

    /// Mounts an already-opened [`CdImage`] into slot 0 and boots it cleanly.
    pub fn mount_opened_disc(&mut self, disc: Box<dyn CdImage>) -> Result<(), CoreError> {
        let fp = disc.disc_fingerprint();
        self.bus.cdrom.mount_disc(disc);
        self.boot_source = BootSource::OpticalDisc {
            fingerprint: fp,
            detected_pal: false,
        };
        self.media_fingerprint = fp;
        self.frame_number = 0;
        self.audio_cycle_acc = 0;
        self.resampler.reset();
        self.boot_current_source()
    }

    fn boot_current_source(&mut self) -> Result<(), CoreError> {
        self.bus.reset();
        self.cpu.reset();
        self.cpu.set_pgxp_enabled(self.config.video.pgxp_enabled);

        // If a user-supplied 512 KiB BYO BIOS is mounted, boot natively from 0xBFC0_0000!
        if self.bus.byo_bios.is_some() {
            self.cpu.set_pc(0xBFC0_0000);
            self.cpu.cop0_mut().sr = cop0::sr::BEV | cop0::sr::CU2;
            let is_pal = self.effective_is_pal();
            self.bus.cdrom.is_pal_region = is_pal;
            self.bus.gpu.reg.is_pal_video = is_pal;
            self.flush_dma_icache_invalidations();
            return Ok(());
        }

        // Clean-Room HLE BIOS boot path:
        match self.boot_source.clone() {
            BootSource::SyntheticSmoke => {
                let smoke = build_synthetic_smoke_psx_exe();
                self.media_fingerprint = sha256_bytes(&smoke);
                self.detected_pal = false;
                load_psx_exe(&smoke, &mut self.bus, self.cpu.state_mut())
                    .map_err(CoreError::InvalidMedia)?;
            }
            BootSource::PsxExe {
                bytes,
                fingerprint,
                detected_pal,
            } => {
                self.media_fingerprint = fingerprint;
                self.detected_pal = detected_pal;
                load_psx_exe(&bytes, &mut self.bus, self.cpu.state_mut())
                    .map_err(CoreError::InvalidMedia)?;
            }
            BootSource::OpticalDisc { fingerprint, .. } => {
                self.media_fingerprint = fingerprint;
                match boot_iso9660_disc(&mut self.bus, self.cpu.state_mut()) {
                    Ok((_hdr, is_pal)) => {
                        self.detected_pal = is_pal;
                        if let BootSource::OpticalDisc { detected_pal, .. } = &mut self.boot_source
                        {
                            *detected_pal = is_pal;
                        }
                    }
                    Err(_) => {
                        // Audio-only or raw data disc without SYSTEM.CNF: boot into clean HLE idle.
                        let smoke = build_synthetic_smoke_psx_exe();
                        let _ = load_psx_exe(&smoke, &mut self.bus, self.cpu.state_mut());
                        self.detected_pal = false;
                    }
                }
            }
        }

        let is_pal = self.effective_is_pal();
        self.bus.cdrom.is_pal_region = is_pal;
        self.bus.gpu.reg.is_pal_video = is_pal;
        self.cpu.set_pgxp_enabled(self.config.video.pgxp_enabled);
        self.flush_dma_icache_invalidations();
        Ok(())
    }

    #[inline]
    fn flush_dma_icache_invalidations(&mut self) {
        if self.bus.dma_invalidated_any {
            self.bus.dma_invalidated_any = false;
            for word_idx in 0..self.bus.dma_invalidated_pages.len() {
                let mut bits = self.bus.dma_invalidated_pages[word_idx];
                if bits == 0 {
                    continue;
                }
                self.bus.dma_invalidated_pages[word_idx] = 0;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let page = (word_idx << 6) | tz;
                    self.cpu.invalidate_page((page as u32) << PAGE_SHIFT);
                    bits &= bits - 1;
                }
            }
        }
        if self.bus.hle.flush_icache_requested {
            self.bus.hle.flush_icache_requested = false;
            self.cpu.flush_icache();
        }
        if self.bus.cache_ctrl_dirty {
            self.bus.cache_ctrl_dirty = false;
            self.cpu.set_cache_control(self.bus.cache_ctrl);
        }
    }

    /// Advances subsystems (timers, DMA4, SIO0, CD-ROM, SPU 44.1 kHz audio) by `cycles` R3000A cycles.
    fn advance_peripherals(&mut self, cycles: u32, record_audio: bool) {
        let dotclock_div = self.bus.gpu.dotclock_divider();
        let mut irq = 0u32;
        irq |= self.bus.timers.tick_with_dotclock(cycles, dotclock_div);
        irq |= self.bus.sio.tick(cycles);
        irq |= self.bus.cdrom.tick(cycles);
        self.bus.i_stat |= irq;
        if self.bus.dma.dma4_busy_cycles > 0 {
            self.bus.tick_dma4(cycles);
            self.flush_dma_icache_invalidations();
        }

        self.audio_cycle_acc = self.audio_cycle_acc.wrapping_add(cycles);
        while self.audio_cycle_acc >= PSX_CYCLES_PER_AUDIO_SAMPLE {
            self.audio_cycle_acc -= PSX_CYCLES_PER_AUDIO_SAMPLE;
            let (cd_l, cd_r) = self.bus.cdrom.pop_audio_sample();
            let (l, r) = self.bus.spu.step_sample_f32(cd_l, cd_r);
            if self.bus.spu.irq_pending() {
                self.bus.i_stat |= IRQ_SPU;
            }
            if record_audio {
                self.audio_mix_scratch.push(l);
                self.audio_mix_scratch.push(r);
            }
        }
    }

    #[inline]
    fn sync_post_cpu_chunk(&mut self) {
        if self.config.video.pgxp_enabled
            && (self.cpu.gte().pgxp_sxy[2].valid || self.cpu.gte().pgxp_sxy[0].valid)
        {
            self.bus.gpu.record_pgxp_from_gte(self.cpu.gte());
        }
        if self.bus.dma.pending_channels != 0 {
            self.bus.service_pending_dma();
        }
        self.flush_dma_icache_invalidations();
        self.bus.yield_requested = false;
    }

    fn flush_audio_frame(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let raw_rate = sink.sample_rate_hz();
        let host_rate = f64::from(if raw_rate == 0 {
            CANONICAL_SAMPLE_RATE_HZ
        } else {
            raw_rate.max(8_000)
        });
        self.resampler
            .set_rates(PSX_AUDIO_SAMPLE_RATE_HZ_EXACT, host_rate);
        self.resampler.update_drc(drc_fill_ratio);

        let mut counting = CountingAudioSink {
            inner: sink,
            frames_written: 0,
        };
        self.resampler
            .push_stereo_slice(&self.audio_mix_scratch, &mut counting);
        self.audio_mix_scratch.clear();
        counting.frames_written
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let pc = self.cpu.pc();
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled && bp.cpu_id == 0 && bp.kind == BreakpointKind::Execute && bp.addr == pc
            })
            .map(|bp| bp.id)
    }
}

impl Machine for PsxMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        if self.effective_is_pal() {
            &PSX_PAL_DESCRIPTOR
        } else {
            &PSX_DESCRIPTOR
        }
    }

    fn reset(&mut self, kind: ResetKind) {
        if kind == ResetKind::Hard {
            self.frame_number = 0;
            self.audio_cycle_acc = 0;
            self.resampler.reset();
        }
        let _ = self.boot_current_source();
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        // Apply any cheats registered via `Machine::sync_cheats` at frame boundary (zero hot-loop cost).
        if self.cheats.table().has_active_cheats() {
            let cheats = self.cheats.clone();
            cheats.apply_frame_to_inspector(self);
        }

        self.bus.sio.update_input(ctx.input);
        self.bus.gpu.begin_frame();
        self.audio_mix_scratch.clear();

        let is_pal = self.effective_is_pal();
        let total_lines = if is_pal {
            PSX_PAL_SCANLINES
        } else {
            PSX_NTSC_SCANLINES
        };
        let active_lines = if is_pal { 288u16 } else { 240u16 };
        let cycles_per_line = if is_pal {
            PSX_PAL_CYCLES_PER_SCANLINE
        } else {
            PSX_NTSC_CYCLES_PER_SCANLINE
        };

        let mut total_cycles = 0u64;
        let mut total_instrs = 0u64;

        self.bus.timers.set_vblank(false);

        for line in 0..total_lines {
            if line == active_lines {
                self.bus.timers.set_vblank(true);
                self.bus.gpu.on_vblank();
                self.bus.i_stat |= IRQ_VBLANK;
                if self.bus.is_hle_bios_active() {
                    self.bus.hle.vblank_count = self.bus.hle.vblank_count.wrapping_add(1);
                    self.bus.hle.deliver_event(0xF200_0000, 0x0002);
                    if self.bus.hle.pad_enabled {
                        sync_pad_buffers_to_ram(&mut self.bus);
                    }
                }
            }

            let hblank_cycles = 348u32;
            let active_line_cycles = cycles_per_line.saturating_sub(hblank_cycles);
            let mut line_pos = 0u32;
            self.bus.timers.in_hblank = false;
            let mut hblank_entered = false;

            while line_pos < cycles_per_line {
                let line_rem = cycles_per_line - line_pos;
                let fine_timers =
                    self.bus.timers.fine_sync_cycles > 0 || self.bus.timers.timers[0].sync_enable();
                if fine_timers && !hblank_entered && line_pos >= active_line_cycles {
                    hblank_entered = true;
                    let h_irq = self.bus.timers.set_hblank(true);
                    self.bus.i_stat |= h_irq;
                }

                // Run full scanline chunks by default (DMA/PGXP/CACHE_CTRL yield immediately),
                // dropping to fine granularity only while SIO0 ACK, timed DMA4, or root timers
                // are actively polled.
                let mut quantum = if fine_timers {
                    let seg_rem = if !hblank_entered {
                        active_line_cycles - line_pos
                    } else {
                        line_rem
                    };
                    if self.bus.timers.fine_sync_cycles > 0 {
                        seg_rem.min(16)
                    } else {
                        seg_rem
                    }
                } else {
                    line_rem
                };
                if self.bus.dma.dma4_busy_cycles > 0 {
                    quantum = quantum.min(self.bus.dma.dma4_busy_cycles.min(16));
                }
                if self.bus.sio.ack_cycles > 0 {
                    quantum = quantum.min(self.bus.sio.ack_cycles.min(CPU_QUANTUM_CYCLES));
                }
                quantum = quantum.max(1);

                self.bus.yield_requested = false;
                let ran = self.cpu.step_block(&mut self.bus, quantum).max(1);
                self.sync_post_cpu_chunk();
                self.advance_peripherals(ran, true);
                total_cycles = total_cycles.saturating_add(u64::from(ran));
                total_instrs = total_instrs.saturating_add(u64::from(ran));
                line_pos = line_pos.saturating_add(ran);
            }

            if !hblank_entered {
                let h_irq = self.bus.timers.set_hblank(true);
                self.bus.i_stat |= h_irq;
            }
            self.bus.timers.in_hblank = false;
        }

        // Emit deterministic WGP1 `SHADER_PSX_3D` command stream if host supplied a buffer.
        let gpu_command_bytes = if let Some(gpu_buf) = ctx.gpu_commands.as_deref_mut() {
            self.bus.gpu.emit_wgp1(gpu_buf);
            if gpu_buf.is_empty() {
                0
            } else {
                gpu_buf.len() as u32
            }
        } else {
            0
        };

        // Present 2D VRAM display surface when requested.
        if ctx.present_video {
            self.bus.gpu.present_2d(ctx.video);
        }

        // Resample 44.1 kHz SPU + CD-DA/XA stereo PCM -> 48 kHz DRC host sink.
        let audio_frames_produced = self.flush_audio_frame(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.saturating_add(1);

        Ok(FrameStats {
            cycles_executed: total_cycles,
            instructions_executed: total_instrs,
            frame_number: self.frame_number,
            audio_frames_produced,
            gpu_command_bytes,
            video_updated: ctx.present_video,
            persistent_dirty: self.bus.sio.any_memcard_dirty(),
            rumble: self.bus.sio.rumble_state(),
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.sio.update_input(ctx.input);
        let mut ran_total = 0u32;
        let mut instrs = 0u32;
        let mut hit_bp = None;

        while ran_total < max_cycles {
            let ran = self.cpu.step(&mut self.bus).max(1);
            self.sync_post_cpu_chunk();
            self.advance_peripherals(ran, false);
            ran_total = ran_total.saturating_add(ran);
            instrs = instrs.saturating_add(1);
            if let Some(bp) = self.check_exec_breakpoint() {
                hit_bp = Some(bp);
                break;
            }
        }

        Ok(StepStats {
            cycles_executed: ran_total,
            instructions_executed: instrs,
            frame_completed: false,
            hit_breakpoint: hit_bp,
        })
    }

    fn step_instruction(
        &mut self,
        ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        self.bus.sio.update_input(ctx.input);
        self.flush_dma_icache_invalidations();

        if let Some(p) = probe {
            let snap = self.cpu.trace_snapshot(&self.bus);
            let mut regs16 = [0u32; 16];
            regs16.copy_from_slice(&snap.gpr[0..16]);
            let rec = CpuTraceRecord {
                cpu_id: 0,
                cycle: snap.cycles,
                pc: snap.pc,
                opcode: snap.opcode,
                regs: regs16,
                flags: snap.sr,
            };
            p.on_cpu_trace(&rec);
        }

        let ran = self.cpu.step(&mut self.bus).max(1);
        self.sync_post_cpu_chunk();
        self.advance_peripherals(ran, false);
        let hit_bp = self.check_exec_breakpoint();

        Ok(StepStats {
            cycles_executed: ran,
            instructions_executed: 1,
            frame_completed: false,
            hit_breakpoint: hit_bp,
        })
    }

    fn mount_media(
        &mut self,
        slot_id: u8,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        match slot_id {
            media_slots::DISC => {
                if storage.len() < 8 {
                    return Err(CoreError::InvalidMedia(String::from(
                        "PSX media image is smaller than 8 bytes",
                    )));
                }
                let mut magic = [0u8; 8];
                storage.read_exact_at(0, &mut magic)?;

                // 1. Direct PS-X EXE homebrew executable (`"PS-X EXE"`)
                if &magic == PSX_EXE_MAGIC {
                    let bytes = storage.read_all()?;
                    let fp = sha256_bytes(&bytes);
                    let pal = detect_pal_region_from_disc(None, Some(&bytes), None);
                    self.boot_source = BootSource::PsxExe {
                        bytes,
                        fingerprint: fp,
                        detected_pal: pal,
                    };
                    self.frame_number = 0;
                    self.audio_cycle_acc = 0;
                    self.resampler.reset();
                    return self.boot_current_source();
                }

                // 2. Optical disc image (CHD v4/v5 `MComprHD` or raw `.bin`/`.iso` streamed via BlockStorage!)
                let disc = open_optical_disc(storage)?;
                self.mount_opened_disc(disc)
            }
            media_slots::MC0 | media_slots::MC1 => {
                let mc_idx = usize::from(slot_id - media_slots::MC0);
                if !storage.is_empty() {
                    let raw = storage.read_all()?;
                    self.bus.sio.memcards[mc_idx].load_bytes(&raw);
                }
                self.mc_storage[mc_idx] = Some(storage);
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::DISC => {
                self.bus.cdrom.tray.eject();
                self.boot_source = BootSource::SyntheticSmoke;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::MC0 | media_slots::MC1 => {
                self.flush_persistent_storage()?;
                let mc_idx = usize::from(slot_id - media_slots::MC0);
                self.mc_storage[mc_idx] = None;
                self.bus.sio.memcards[mc_idx].inserted = false;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        if slot_id != firmware_ids::BIOS {
            return Err(CoreError::InvalidState(format!(
                "unsupported PSX firmware slot '{slot_id}'"
            )));
        }
        if data.len() != PSX_BIOS_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "invalid PSX BIOS size ({} B); expected exactly {} B (512 KiB)",
                data.len(),
                PSX_BIOS_BYTES
            )));
        }
        self.bus.byo_bios = Some(data);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // Section 1: "MAIN_RAM" (exact tag matching RewindBuffer's SparseDirtyXorLz4 fast path!)
        writer.write_section_bytes("MAIN_RAM", 1, &self.bus.ram)?;

        // Section 2: "SCRATCH" (1 KiB Scratchpad)
        writer.write_section_bytes("SCRATCH", 1, &self.bus.scratchpad)?;

        // Section 3: "CPU_R3K" (guest-only R3000aState; never serializes DecodedBlockCache!)
        let cpu_raw = postcard::to_allocvec(self.cpu.state())
            .map_err(|e| CoreError::SaveState(SaveStateError::SerializationError(e.to_string())))?;
        writer.write_section_bytes("CPU_R3K", 1, &cpu_raw)?;

        // Section 4: "GPU_VRAM" (1 MiB VRAM)
        let vram_raw = self.bus.gpu.export_vram_bytes();
        writer.write_section_bytes("GPU_VRAM", 1, &vram_raw)?;

        // Section 5: "GPU_REG"
        let gpu_reg_raw = postcard::to_allocvec(&self.bus.gpu.reg)
            .map_err(|e| CoreError::SaveState(SaveStateError::SerializationError(e.to_string())))?;
        writer.write_section_bytes("GPU_REG", 1, &gpu_reg_raw)?;

        // Section 6: "SPU"
        let spu_snap = self.bus.spu.save_state();
        let spu_raw = postcard::to_allocvec(&spu_snap)
            .map_err(|e| CoreError::SaveState(SaveStateError::SerializationError(e.to_string())))?;
        writer.write_section_bytes("SPU", 1, &spu_raw)?;

        // Section 7: "PERIPH" (DMA, Timers, MDEC, CD-ROM, SIO0 + Memory Cards, HLE, IRQ, MEM_CTRL)
        let periph = PsxPeripheralsSnapshot {
            i_stat: self.bus.i_stat,
            i_mask: self.bus.i_mask,
            mem_ctrl: self.bus.mem_ctrl,
            ram_size_reg: self.bus.ram_size_reg,
            cache_ctrl: self.bus.cache_ctrl,
            dma: self.bus.dma.clone(),
            timers: self.bus.timers.clone(),
            mdec: self.bus.mdec.clone(),
            cdrom: self.bus.cdrom.save_state(),
            sio: self.bus.sio.clone(),
            hle: self.bus.hle.clone(),
        };
        let periph_raw = postcard::to_allocvec(&periph)
            .map_err(|e| CoreError::SaveState(SaveStateError::SerializationError(e.to_string())))?;
        writer.write_section_bytes("PERIPH", 1, &periph_raw)?;

        // Section 8: "SCHED"
        let sched = PsxSchedulerState {
            config: self.config,
            detected_pal: self.detected_pal,
            frame_number: self.frame_number,
            audio_cycle_acc: self.audio_cycle_acc,
            media_fingerprint: self.media_fingerprint,
            resampler: self.resampler.snapshot(),
        };
        let sched_raw = postcard::to_allocvec(&sched)
            .map_err(|e| CoreError::SaveState(SaveStateError::SerializationError(e.to_string())))?;
        writer.write_section_bytes("SCHED", 1, &sched_raw)?;

        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        let (_, ram_bytes) = reader.read_section_bytes("MAIN_RAM")?;
        if ram_bytes.len() != PSX_MAIN_RAM_BYTES {
            return Err(CoreError::SaveState(SaveStateError::SerializationError(
                format!(
                    "invalid MAIN_RAM length {} (expected {})",
                    ram_bytes.len(),
                    PSX_MAIN_RAM_BYTES
                ),
            )));
        }

        let (_, scratch_bytes) = reader.read_section_bytes("SCRATCH")?;
        if scratch_bytes.len() != PSX_SCRATCHPAD_BYTES {
            return Err(CoreError::SaveState(SaveStateError::SerializationError(
                String::from("invalid SCRATCH length"),
            )));
        }

        let (_, cpu_raw) = reader.read_section_bytes("CPU_R3K")?;
        let cpu_state: R3000aState = postcard::from_bytes(cpu_raw)
            .map_err(|e| CoreError::SaveState(SaveStateError::SerializationError(e.to_string())))?;

        let (_, vram_raw) = reader.read_section_bytes("GPU_VRAM")?;
        let (_, gpu_reg_raw) = reader.read_section_bytes("GPU_REG")?;
        let gpu_reg: PsxGpuRegState = postcard::from_bytes(gpu_reg_raw)
            .map_err(|e| CoreError::SaveState(SaveStateError::SerializationError(e.to_string())))?;

        let (_, spu_raw) = reader.read_section_bytes("SPU")?;
        let spu_snap: PsxSpuSnapshot = postcard::from_bytes(spu_raw)
            .map_err(|e| CoreError::SaveState(SaveStateError::SerializationError(e.to_string())))?;

        let (_, periph_raw) = reader.read_section_bytes("PERIPH")?;
        let periph: PsxPeripheralsSnapshot = postcard::from_bytes(periph_raw)
            .map_err(|e| CoreError::SaveState(SaveStateError::SerializationError(e.to_string())))?;

        let (_, sched_raw) = reader.read_section_bytes("SCHED")?;
        let sched: PsxSchedulerState = postcard::from_bytes(sched_raw)
            .map_err(|e| CoreError::SaveState(SaveStateError::SerializationError(e.to_string())))?;

        // Commit validated snapshot atomically.
        self.bus.ram.copy_from_slice(ram_bytes);
        self.bus.dirty_pages.mark_all_dirty();
        self.bus.scratchpad.copy_from_slice(scratch_bytes);
        self.cpu.load_state(cpu_state);
        if !self.bus.gpu.import_vram_bytes(vram_raw) {
            return Err(CoreError::SaveState(SaveStateError::SerializationError(
                String::from("invalid GPU_VRAM length"),
            )));
        }
        self.bus.gpu.reg = gpu_reg;
        if !self.bus.spu.load_state(&spu_snap) {
            return Err(CoreError::SaveState(SaveStateError::SerializationError(
                String::from("invalid SPU snapshot"),
            )));
        }

        self.bus.i_stat = periph.i_stat;
        self.bus.i_mask = periph.i_mask;
        self.bus.mem_ctrl = periph.mem_ctrl;
        self.bus.ram_size_reg = periph.ram_size_reg;
        self.bus.cache_ctrl = periph.cache_ctrl;
        self.bus.dma = periph.dma;
        self.bus.timers = periph.timers;
        self.bus.mdec = periph.mdec;
        self.bus.cdrom.load_state(&periph.cdrom);
        self.bus.sio = periph.sio;
        self.bus.hle = periph.hle;

        self.config = sched.config;
        self.config.video.resolution_scale = clamp_3d_scale(self.config.video.resolution_scale);
        self.bus.gpu.video_options = self.config.video;
        self.bus.gpu.software_3d_enabled = self.config.software_3d_enabled;
        self.cpu.set_pgxp_enabled(self.config.video.pgxp_enabled);
        self.detected_pal = sched.detected_pal;
        self.frame_number = sched.frame_number;
        self.audio_cycle_acc = sched.audio_cycle_acc;
        self.media_fingerprint = sched.media_fingerprint;
        self.resampler.restore(&sched.resampler);
        self.audio_mix_scratch.clear();
        self.bus.yield_requested = false;

        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.dirty_pages.take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.cheats.replace_table(cheats.clone());
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        for slot in 0..2usize {
            if self.bus.sio.memcards[slot].dirty {
                if let Some(storage) = self.mc_storage[slot].as_mut() {
                    if storage.is_writable() {
                        let data = &self.bus.sio.memcards[slot].data;
                        let write_len = data.len().min(PSX_MEMORY_CARD_BYTES);
                        storage.write_at(0, &data[..write_len])?;
                        storage.flush()?;
                    }
                }
                self.bus.sio.memcards[slot].dirty = false;
            }
        }
        Ok(())
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.media_fingerprint
    }
}

/// Opens a single-file optical disc image (CHD v4/v5 or raw `.bin`/`.iso`) synchronously via
/// [`BlockStorage`] with zero whole-disc RAM copy.
fn open_optical_disc(mut storage: Box<dyn BlockStorage>) -> Result<Box<dyn CdImage>, CoreError> {
    let total = storage.len();
    let probe_len = total.min(256) as usize;
    let mut head = vec![0u8; probe_len];
    if probe_len > 0 {
        storage.read_exact_at(0, &mut head)?;
    }

    // Reject standalone text `.cue` or `.m3u` passed without companion binary files cleanly.
    if probe_len >= 8 && head[0..8] != CHD_MAGIC {
        if let Ok(text) = core::str::from_utf8(&head) {
            let trimmed = text.trim_start();
            if (trimmed.starts_with("FILE ") || trimmed.starts_with("REM "))
                && parse_cue(trimmed).is_ok()
            {
                return Err(CoreError::InvalidMedia(String::from(
                    "cue sheet requires paired .bin track file(s); use mount_cue_disc or pass the .bin/.chd/.iso directly",
                )));
            }
            if total <= 4096
                && trimmed
                    .lines()
                    .next()
                    .is_some_and(|l| l.ends_with(".cue") || l.ends_with(".chd"))
            {
                let _ = parse_m3u(trimmed);
                return Err(CoreError::InvalidMedia(String::from(
                    "m3u playlist references external disc files; mount individual discs via mount_media / swap_disc",
                )));
            }
        }
    }

    let opened =
        OpenedDisc::open_auto(storage).map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
    Ok(Box::new(opened))
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}
