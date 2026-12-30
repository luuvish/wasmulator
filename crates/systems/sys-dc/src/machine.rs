// SPDX-License-Identifier: MIT
//! Complete clean-room Sega Dreamcast system engine ([`DcMachine`]) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`]:
//! - Hitachi SH-4 @ `200 MHz` (`wasmulator-cpu-sh4`) with Stage 1 (`DecodedBlockCache`),
//!   Stage 2A (`Sh4WasmJitBackend` under `wasm-jit`), and Stage 2B (`Sh4NativeJitBackend`
//!   Cranelift under `native-jit`).
//! - `16 MiB` Main RAM + `8 MiB` PowerVR2 VRAM + `2 MiB` AICA Wave RAM (`26 MiB` total) wired
//!   into `RewindBuffer`'s `SparseDirtyXorLz4` `"MAIN_RAM"` fast path (zero serde overhead!).
//! - PowerVR2 CLX2 (`wasmulator-dc-pvr2`): Store Queue / Ch2 DMA TA parsing across all 5 lists
//!   (`Opaque`, `OpaqueMV`, `Translucent` OIT, `TranslucentMV`, `PunchThrough`), SW reference
//!   rasterizer (`640×480` on `display_id = 0`), and locked `WGP1` `ShaderPipelineId::DcPvr2` (`5`).
//! - Yamaha AICA (`wasmulator-sound-aica` reusing `wasmulator-cpu-arm`): 64-ch PCM/ADPCM + 128-step
//!   DSP + ARM7DI @ `2.8224 MHz` + Red Book CD-DA `EXTS` -> 16-tap+ SIMD windowed-Sinc 48 kHz DRC.
//! - Maple Bus 4P controllers (D-Pad, A/B/X/Y/Start, `LX/LY`, Analog `LT/RT` triggers), 4P Jump
//!   Pack Rumble (`FrameStats.rumble`), and 4× `128 KiB` persistent VMUs + live `48 × 32` VMU LCD
//!   on **`display_id = 1`**.
//! - Clean-Room HLE BIOS + optional local BYO `dc-bios` (`2 MiB`) / `dc-flash` (`128 KiB`).

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{parse_gdi, CdImage, OpenedDisc};
use wasmulator_core_api::{
    AudioSink, BlockStorage, Breakpoint, BreakpointKind, CheatTable, CheatWidth, CoreError,
    CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats, InterlaceField, Machine,
    MemoryBlockStorage, PixelFormat, ResetKind, SaveStateReader, SaveStateWriter, ShaderPipelineId,
    StepStats, SystemDescriptor, SystemId, CANONICAL_SAMPLE_RATE_HZ,
};
#[cfg(feature = "native-jit")]
use wasmulator_cpu_sh4::Sh4NativeJitBackend;
#[cfg(feature = "wasm-jit")]
use wasmulator_cpu_sh4::{BlockExecutor, Sh4WasmJitBackend};
use wasmulator_cpu_sh4::{BusSh4, DmacChannel, Sh4Cpu, Sh4State};
use wasmulator_dc_pvr2::{
    clamp_internal_scale, DcVideoConfig, DcVirtualRttTracker, Pvr2Interrupts, Pvr2Regs,
    TileAccelerator, PVR2_VRAM_BYTES,
};
use wasmulator_runtime::{
    sha256, CheatEngine, DrcConfig, DrcResampler, DrcResamplerSnapshot, PAGE_SHIFT,
};
use wasmulator_sound_aica::{
    AicaIntc, AicaRtc, Arm7Tdmi, Channel, Dsp, AICA_CHANNEL_COUNT, AICA_RAM_BYTES,
    AICA_SAMPLE_RATE_HZ,
};

use crate::bus::{DcBus, DcPeripheralsSnapshot, MAIN_RAM_PAGES};
use crate::hle_bios::{
    handle_syscall, install_hle_bios_boot_env, DC_BOOT_ENTRY_PC,
};
use crate::loader::{
    load_disc_boot_binary, load_elf_sh4, load_flat_bin, open_auto_media, AutoDetectedMedia,
    LoadedMediaKind,
};
use crate::profile::{
    firmware_ids, media_slots, DcCableKind, DcConfig, DcMapleSlotKind, DcRegion, DcVideoOptions,
    DC_BIOS_BYTES, DC_DESCRIPTOR, DC_DISPLAY_HEIGHT, DC_DISPLAY_WIDTH, DC_FLASH_BYTES,
    DC_MAIN_RAM_BYTES, DC_NTSC_CYCLES_PER_FRAME, DC_NTSC_DESCRIPTOR, DC_NTSC_SCANLINES,
    DC_PAL_CYCLES_PER_FRAME, DC_PAL_DESCRIPTOR, DC_PAL_SCANLINES, DC_TOTAL_DIRTY_RAM_BYTES,
    DC_VGA_CYCLES_PER_FRAME, DC_VGA_SCANLINES, DC_VMU_BYTES,
};
use crate::test_rom::build_synthetic_smoke_bin;

/// Current `WMLT` SaveState schema version for `SystemId::Dc` (`16`).
pub const DC_SCHEMA_VERSION: u16 = 1;

/// Execution quantum per SH-4 scheduling slice within a scanline.
const CPU_QUANTUM_CYCLES: u32 = 4_096;

/// Guest-only PowerVR2 state serialized WITHOUT duplicating `8 MiB` `vram.data` (stored in raw
/// zero-serde `MAIN_RAM` section for fast `WMLT` + `SparseDirtyXorLz4` Rewind!).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Pvr2StateSnapshot {
    regs: Pvr2Regs,
    ta: TileAccelerator,
    rtt_tracker: DcVirtualRttTracker,
    irqs: Pvr2Interrupts,
    video_cfg: DcVideoConfig,
    render_ready: bool,
    frames_rendered: u64,
    vram_write_epoch: u64,
}

/// Guest-only Yamaha AICA state serialized WITHOUT duplicating `2 MiB` `wave_ram` (stored in raw
/// zero-serde `MAIN_RAM` section!).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct AicaStateSnapshot {
    arm: Arm7Tdmi,
    channels: Vec<Channel>,
    dsp: Dsp,
    intc: AicaIntc,
    rtc: AicaRtc,
    mvol: u8,
    mono: bool,
    dac18b: bool,
    mem8mb: bool,
    mslc: u8,
    afset: u8,
    mrwinh: u8,
    arm_reset: bool,
    arm_cycle_overshoot: u32,
    total_samples: u64,
}

/// Serializable scheduler, config, audio accumulator, and resampler snapshot (`SCHED` section).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DcSchedulerState {
    pub config: DcConfig,
    pub detected_pal: bool,
    pub entry_pc: u32,
    pub frame_number: u64,
    pub audio_sample_accum: u64,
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

/// Clean-room Sega Dreamcast system engine implementing [`Machine`] and [`DebugInspector`].
pub struct DcMachine {
    pub(crate) config: DcConfig,
    pub(crate) cpu: Sh4Cpu,
    #[cfg(feature = "wasm-jit")]
    pub(crate) wasm_jit: Sh4WasmJitBackend,
    #[cfg(feature = "native-jit")]
    pub(crate) native_jit: Sh4NativeJitBackend,
    #[cfg(feature = "native-jit")]
    use_native_jit: bool,
    pub(crate) bus: DcBus,
    resampler: DrcResampler,
    cheats: CheatEngine,
    vmu_storage: [Option<Box<dyn BlockStorage>>; 4],
    /// Ephemeral staged `.gdi` track blobs populated via `mount_gdi_track` before `load_gdi_manifest`.
    staged_gdi_tracks: Vec<(String, Vec<u8>)>,
    pub(crate) media_kind: LoadedMediaKind,
    /// Retained copy of user-mounted standalone `.elf` / `.bin` so `reset(Hard)` reloads cleanly.
    user_program_bytes: Option<Vec<u8>>,
    pub(crate) entry_pc: u32,
    pub(crate) detected_pal: bool,
    pub(crate) media_fingerprint: [u8; 32],
    pub(crate) frame_number: u64,
    audio_sample_accum: u64,
    audio_scratch: Vec<f32>,
    pub(crate) last_gpu_cmd_count: u32,
    pub(crate) last_gpu_cmd_bytes: u32,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for DcMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl DcMachine {
    /// Creates a new Sega Dreamcast machine for CLI/native/testing use, preloaded with the
    /// clean-room built-in SH-4 smoke workload.
    pub fn new() -> Self {
        Self::with_config(DcConfig::default())
    }

    /// Creates a new Sega Dreamcast machine configured for browser Web Workers (`WasmulatorDc`).
    pub fn new_for_wasm() -> Self {
        Self::with_config(DcConfig::for_wasm())
    }

    /// Creates a new Sega Dreamcast machine with Stage 2B Cranelift native JIT enabled.
    #[cfg(feature = "native-jit")]
    pub fn new_with_native_jit() -> Self {
        let mut m = Self::with_config(DcConfig::default());
        m.set_native_jit_enabled(true);
        m
    }

    /// Creates a new Sega Dreamcast machine with explicit [`DcConfig`].
    pub fn with_config(config: DcConfig) -> Self {
        let mut bus = DcBus::new(config.cable, config.region, false);
        bus.software_3d_enabled = config.software_3d_enabled;
        bus.maple.port_slots = config.maple_ports;
        let smoke = build_synthetic_smoke_bin();
        let smoke_fp = sha256(&smoke);

        let mut machine = Self {
            config,
            cpu: Sh4Cpu::new(),
            #[cfg(feature = "wasm-jit")]
            wasm_jit: Sh4WasmJitBackend::default(),
            #[cfg(feature = "native-jit")]
            native_jit: Sh4NativeJitBackend::new(),
            #[cfg(feature = "native-jit")]
            use_native_jit: false,
            bus,
            resampler: DrcResampler::new(DrcConfig::new(
                f64::from(AICA_SAMPLE_RATE_HZ),
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
            cheats: CheatEngine::new(),
            vmu_storage: [None, None, None, None],
            staged_gdi_tracks: Vec::new(),
            media_kind: LoadedMediaKind::BuiltInSmoke,
            user_program_bytes: None,
            entry_pc: DC_BOOT_ENTRY_PC,
            detected_pal: false,
            media_fingerprint: smoke_fp,
            frame_number: 0,
            audio_sample_accum: 0,
            audio_scratch: Vec::with_capacity(1024 * 2),
            last_gpu_cmd_count: 0,
            last_gpu_cmd_bytes: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    #[inline]
    pub const fn config(&self) -> DcConfig {
        self.config
    }

    #[inline]
    pub const fn cpu(&self) -> &Sh4Cpu {
        &self.cpu
    }

    #[inline]
    pub fn cpu_mut(&mut self) -> &mut Sh4Cpu {
        &mut self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &DcBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut DcBus {
        &mut self.bus
    }

    #[inline]
    pub const fn frame_number(&self) -> u64 {
        self.frame_number
    }

    #[cfg(feature = "wasm-jit")]
    #[inline]
    pub const fn wasm_jit(&self) -> &Sh4WasmJitBackend {
        &self.wasm_jit
    }

    #[cfg(feature = "native-jit")]
    #[inline]
    pub const fn native_jit(&self) -> &Sh4NativeJitBackend {
        &self.native_jit
    }

    /// Enables or disables Stage 2A `Sh4WasmJitBackend` (`false` = Stage 1 IR cache).
    #[inline]
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        self.config.use_wasm_jit = enabled;
        #[cfg(feature = "wasm-jit")]
        self.wasm_jit.invalidate_all();
    }

    /// Enables or disables Stage 2B Cranelift native JIT (`Sh4NativeJitBackend`).
    #[cfg(feature = "native-jit")]
    #[inline]
    pub fn set_native_jit_enabled(&mut self, enabled: bool) {
        if enabled != self.use_native_jit {
            self.native_jit.invalidate_all();
        }
        self.use_native_jit = enabled;
    }

    #[cfg(feature = "native-jit")]
    #[inline]
    pub const fn native_jit_enabled(&self) -> bool {
        self.use_native_jit
    }

    /// Returns `true` when effective region timing is PAL (`50.00 Hz` on RGB/Composite).
    #[inline]
    pub const fn effective_is_pal(&self) -> bool {
        match self.config.region {
            DcRegion::Pal => true,
            DcRegion::NtscU | DcRegion::NtscJ => false,
            DcRegion::Auto => self.detected_pal,
        }
    }

    pub fn set_region(&mut self, region: DcRegion) {
        self.config.region = region;
    }

    pub fn set_cable(&mut self, cable: DcCableKind) {
        self.config.cable = cable;
        self.bus.cable = cable;
        self.sync_pvr2_video_config();
    }

    pub fn set_video_options(&mut self, mut options: DcVideoOptions) {
        options.internal_scale = clamp_internal_scale(options.internal_scale);
        self.config.video = options;
        self.sync_pvr2_video_config();
    }

    #[inline]
    pub const fn video_options(&self) -> DcVideoOptions {
        self.config.video
    }

    pub fn set_maple_port(&mut self, port: u8, slot: DcMapleSlotKind) {
        let idx = port as usize;
        if idx < 4 {
            self.config.maple_ports[idx] = slot;
            self.bus.maple.port_slots[idx] = slot;
        }
    }

    pub fn set_software_3d_enabled(&mut self, enabled: bool) {
        self.config.software_3d_enabled = enabled;
        self.bus.software_3d_enabled = enabled;
    }

    /// Stages a companion `.gdi` track file in memory prior to calling [`Self::load_gdi_manifest`].
    pub fn mount_gdi_track(&mut self, name: &str, bytes: Vec<u8>) {
        let key = gdi_track_basename(name);
        if let Some((_, existing)) = self
            .staged_gdi_tracks
            .iter_mut()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
        {
            *existing = bytes;
        } else {
            self.staged_gdi_tracks.push((key.to_string(), bytes));
        }
    }

    /// Clears all staged `.gdi` companion track blobs.
    pub fn clear_gdi_tracks(&mut self) {
        self.staged_gdi_tracks.clear();
    }

    /// Parses `gdi_text` and mounts the resulting multi-track Dreamcast GD-ROM using track blobs
    /// previously staged via [`Self::mount_gdi_track`].
    pub fn load_gdi_manifest(&mut self, gdi_text: &str) -> Result<(), CoreError> {
        let sheet = parse_gdi(gdi_text)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to parse Dreamcast GDI: {e}")))?;

        // Validate every referenced track file is staged before consuming any blobs.
        let mut resolved_indices: Vec<usize> = Vec::with_capacity(sheet.tracks.len());
        let mut use_counts = vec![0usize; self.staged_gdi_tracks.len()];
        for tr in &sheet.tracks {
            let want = gdi_track_basename(&tr.filename);
            let idx = self
                .staged_gdi_tracks
                .iter()
                .position(|(k, _)| k.eq_ignore_ascii_case(want))
                .ok_or_else(|| {
                    CoreError::InvalidMedia(format!(
                        "missing staged GDI track file '{}'",
                        tr.filename
                    ))
                })?;
            resolved_indices.push(idx);
            use_counts[idx] += 1;
        }

        let mut files: Vec<Box<dyn BlockStorage>> = Vec::with_capacity(sheet.tracks.len());
        for idx in resolved_indices {
            use_counts[idx] -= 1;
            let bytes = if use_counts[idx] == 0 {
                core::mem::take(&mut self.staged_gdi_tracks[idx].1)
            } else {
                self.staged_gdi_tracks[idx].1.clone()
            };
            files.push(Box::new(MemoryBlockStorage::new_read_only(bytes)));
        }

        let result = self.mount_gdi(gdi_text, files);
        self.staged_gdi_tracks.clear();
        result
    }

    /// Mounts a multi-track Dreamcast `.gdi` sheet backed by per-track [`BlockStorage`] files.
    pub fn mount_gdi(
        &mut self,
        gdi_text: &str,
        files: Vec<Box<dyn BlockStorage>>,
    ) -> Result<(), CoreError> {
        let disc = OpenedDisc::open_gdi(gdi_text, files)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to open Dreamcast GDI: {e}")))?;
        self.mount_disc_image(Box::new(disc), false)
    }

    /// Mounts or hot-swaps a [`CdImage`] directly into the GD-ROM tray.
    pub fn mount_disc_image(
        &mut self,
        disc: Box<dyn CdImage>,
        hot_swap: bool,
    ) -> Result<(), CoreError> {
        if hot_swap {
            self.bus.gdrom.hot_swap_disc(disc);
            if let Ok(active) = self.bus.gdrom.tray.active_disc() {
                self.media_fingerprint = active.disc_fingerprint();
            }
            return Ok(());
        }
        self.bus.gdrom.mount_disc(disc);
        self.user_program_bytes = None;
        self.media_kind = LoadedMediaKind::Disc;
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Hot-swaps an optical disc image (`BlockStorage`) without resetting CPU/RAM.
    pub fn swap_disc(&mut self, storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        match open_auto_media(storage)? {
            AutoDetectedMedia::Disc(disc) => self.mount_disc_image(disc, true),
            AutoDetectedMedia::Elf { bytes, fingerprint } => {
                self.media_kind = LoadedMediaKind::Elf;
                self.user_program_bytes = Some(bytes);
                self.media_fingerprint = fingerprint;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            AutoDetectedMedia::FlatBin { bytes, fingerprint } => {
                self.media_kind = LoadedMediaKind::FlatBin;
                self.user_program_bytes = Some(bytes);
                self.media_fingerprint = fingerprint;
                self.reset(ResetKind::Hard);
                Ok(())
            }
        }
    }

    /// Unmounts an optional BYO firmware slot (`"dc-bios"` or `"dc-flash"`), reverting to HLE.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::BIOS) {
            self.bus.clear_byo_bios();
            self.reset(ResetKind::Hard);
            Ok(())
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::FLASH) {
            self.bus
                .clear_byo_flash(self.config.region, self.effective_is_pal());
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown Dreamcast firmware slot '{slot_id}'"
            )))
        }
    }

    /// Exports `128 KiB` VMU flash bytes for persistent slots `1..=4` (`VMU_A1..VMU_D1`).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        if (media_slots::VMU_A1..=media_slots::VMU_D1).contains(&slot_id) {
            let idx = usize::from(slot_id - media_slots::VMU_A1);
            self.bus.maple.vmus[idx].flash.clone()
        } else {
            Vec::new()
        }
    }

    #[inline]
    pub fn is_persistent_dirty(&self) -> bool {
        self.bus.maple.any_vmu_dirty()
    }

    fn sync_pvr2_video_config(&mut self) {
        self.bus
            .pvr2
            .set_video_config(self.config.video.to_pvr2_video_config(self.config.cable));
        self.bus.cable = self.config.cable;
        self.bus.software_3d_enabled = self.config.software_3d_enabled;
        self.bus.maple.port_slots = self.config.maple_ports;
    }

    fn invalidate_all_cpu_caches(&mut self) {
        self.cpu.invalidate_all();
        #[cfg(feature = "wasm-jit")]
        self.wasm_jit.invalidate_all();
        #[cfg(feature = "native-jit")]
        self.native_jit.invalidate_all();
    }

    fn flush_smc_invalidations(&mut self) {
        if self.bus.full_icache_dirty {
            self.invalidate_all_cpu_caches();
            self.bus.full_icache_dirty = false;
            self.bus.smc_any = false;
            self.bus.smc_pages.fill(0);
            return;
        }
        if !self.bus.smc_any {
            return;
        }
        for (word_idx, word) in self.bus.smc_pages.iter_mut().enumerate() {
            let mut w = *word;
            if w == 0 {
                continue;
            }
            *word = 0;
            let base = word_idx << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let phys = 0x0C00_0000u32 | (((base + tz) << PAGE_SHIFT) as u32);
                self.cpu.invalidate_page(phys);
                #[cfg(feature = "wasm-jit")]
                self.wasm_jit.invalidate_page(phys);
                #[cfg(feature = "native-jit")]
                self.native_jit.invalidate_page(phys);
                w &= w - 1;
            }
        }
        self.bus.smc_any = false;
    }

    fn execute_cpu_quantum(&mut self, max_cycles: u32) -> u32 {
        self.flush_smc_invalidations();
        self.bus.yield_requested = false;

        let ran = {
            #[cfg(feature = "native-jit")]
            if self.use_native_jit {
                self.cpu
                    .step_with_executor(&mut self.native_jit, &mut self.bus, max_cycles)
            } else {
                #[cfg(feature = "wasm-jit")]
                if self.config.use_wasm_jit {
                    self.cpu
                        .step_with_executor(&mut self.wasm_jit, &mut self.bus, max_cycles)
                } else {
                    self.cpu.step_block(&mut self.bus, max_cycles)
                }
                #[cfg(not(feature = "wasm-jit"))]
                {
                    self.cpu.step_block(&mut self.bus, max_cycles)
                }
            }

            #[cfg(all(not(feature = "native-jit"), feature = "wasm-jit"))]
            if self.config.use_wasm_jit {
                self.cpu
                    .step_with_executor(&mut self.wasm_jit, &mut self.bus, max_cycles)
            } else {
                self.cpu.step_block(&mut self.bus, max_cycles)
            }

            #[cfg(all(not(feature = "native-jit"), not(feature = "wasm-jit")))]
            {
                self.cpu.step_block(&mut self.bus, max_cycles)
            }
        };

        self.service_pending_bus_events();
        ran
    }

    /// Services deferred Holly Ch2 DMA triggers (`SB_C2DST = 1` when SH-4 `DMAOR.DME` + `CHCR2`
    /// are armed) and pending clean-room HLE BIOS syscalls right after a CPU step/quantum returns.
    fn service_pending_bus_events(&mut self) {
        if self.bus.holly.c2dst != 0 {
            let dmac = &self.cpu.state().periph.dmac;
            if dmac.master_enabled() && dmac.channels[2].is_armed() {
                let ch = dmac.channels[2];
                let unit = ch.unit_bytes();
                let raw_count = ch.dmatcr & 0x00FF_FFFF;
                let total_bytes = if raw_count == 0 {
                    self.bus.holly.c2dlen
                } else {
                    raw_count.saturating_mul(unit)
                };
                let sar = ch.sar;
                let dar = ch.dar;
                let planned = if self.bus.holly.c2dlen > 0 {
                    self.bus.holly.c2dlen.min(total_bytes)
                } else {
                    total_bytes
                };
                if self.bus.on_dmac_transfer(2, sar, dar, total_bytes) {
                    let c = &mut self.cpu.state_mut().periph.dmac.channels[2];
                    match c.src_mode() {
                        1 => c.sar = c.sar.wrapping_add(planned),
                        2 => c.sar = c.sar.wrapping_sub(planned),
                        _ => {}
                    }
                    match c.dst_mode() {
                        1 => c.dar = c.dar.wrapping_add(planned),
                        2 => c.dar = c.dar.wrapping_sub(planned),
                        _ => {}
                    }
                    c.dmatcr = 0;
                    c.chcr |= DmacChannel::CHCR_TE;
                    self.bus.sync_pvr2_interrupts();
                    self.bus.sync_external_interrupts();
                }
            }
        }
        if let Some(syscall_id) = self.bus.pending_hle_syscall.take() {
            handle_syscall(syscall_id, &mut self.cpu, &mut self.bus);
            self.flush_smc_invalidations();
        }
    }

    /// Advances Yamaha AICA (64-ch + 128-step DSP + reused ARM7DI @ 2.8224 MHz) and Red Book
    /// CD-DA streaming for `sh4_cycles` elapsed SH-4 cycles.
    fn step_aica_for_cycles(&mut self, sh4_cycles: u32, record_audio: bool) {
        self.audio_sample_accum = self
            .audio_sample_accum
            .saturating_add(u64::from(sh4_cycles).saturating_mul(u64::from(AICA_SAMPLE_RATE_HZ)));
        let cpu_hz = u64::from(crate::profile::DC_CPU_CLOCK_HZ);
        let samples = (self.audio_sample_accum / cpu_hz) as usize;
        self.audio_sample_accum %= cpu_hz;
        if samples == 0 {
            return;
        }
        let arm_running = !self.bus.aica.arm_in_reset();
        if arm_running {
            self.bus.aica_arm_ran = true;
        }
        let cdda_active = self.bus.gdrom.cdda_playing && !self.bus.gdrom.cdda_paused;
        for _ in 0..samples {
            if cdda_active {
                let (cl, cr) = self.bus.gdrom.step_cdda_sample();
                self.bus.aica.set_cdda_input(cl, cr);
            } else {
                self.bus.aica.set_cdda_input(0, 0);
            }
            let (l, r) = self.bus.aica.step_sample_f32();
            if record_audio {
                self.audio_scratch.push(l);
                self.audio_scratch.push(r);
            }
        }
        self.bus.sync_external_interrupts();
    }

    fn flush_audio_frame(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let raw_out = sink.sample_rate_hz();
        let out_rate = f64::from(if raw_out == 0 {
            CANONICAL_SAMPLE_RATE_HZ
        } else {
            raw_out.max(8_000)
        });
        self.resampler
            .set_rates(f64::from(AICA_SAMPLE_RATE_HZ), out_rate);
        self.resampler.update_drc(drc_fill_ratio);

        let mut counting = CountingAudioSink {
            inner: sink,
            frames_written: 0,
        };
        self.resampler
            .push_stereo_slice(&self.audio_scratch, &mut counting);
        self.audio_scratch.clear();
        counting.frames_written
    }

    /// Applies active Dreamcast CodeBreaker & Raw little-endian RAM cheats directly to 16 MiB
    /// Main RAM at each frame boundary.
    fn apply_active_ram_cheats(&mut self) {
        if !self.cheats.table().has_active_cheats() {
            return;
        }
        let mut dirty_pages: Vec<usize> = Vec::new();
        self.cheats.apply_frame_ram_cheats(
            &mut self.bus.main_ram,
            |ram, region_id, addr, width| {
                if region_id != 0 {
                    return None;
                }
                let off = (addr & 0x00FF_FFFF) as usize;
                let n = width.byte_len();
                if off + n > ram.len() {
                    return None;
                }
                Some(match width {
                    CheatWidth::U8 => u32::from(ram[off]),
                    CheatWidth::U16 => u32::from(u16::from_le_bytes([ram[off], ram[off + 1]])),
                    CheatWidth::U32 => u32::from_le_bytes([
                        ram[off],
                        ram[off + 1],
                        ram[off + 2],
                        ram[off + 3],
                    ]),
                })
            },
            |ram, region_id, addr, val, width| {
                if region_id != 0 {
                    return;
                }
                let off = (addr & 0x00FF_FFFF) as usize;
                let n = width.byte_len();
                if off + n > ram.len() {
                    return;
                }
                let bytes = val.to_le_bytes();
                ram[off..off + n].copy_from_slice(&bytes[..n]);
                dirty_pages.push(off);
            },
        );
        for off in dirty_pages {
            self.bus.mark_main_ram_page(off);
        }
    }

    fn present_primary_video(&self, ctx: &mut FrameContext<'_>) {
        // Always scan out via PowerVR2 `FB_R_SOF1`/`FB_R_CTRL`/`FB_R_SIZE` in VRAM so both
        // PVR2 `STARTRENDER` writebacks (including double-buffered swaps) and direct-VRAM apps
        // display accurately with zero stale SW rasterizer buffer override.
        let (dw, dh, vec_px) = self.bus.pvr2.read_display_rgba8888();
        let cw = dw.min(DC_DISPLAY_WIDTH);
        let ch = dh.min(DC_DISPLAY_HEIGHT);
        if let Some(mut surf) = ctx.video.surface_mut(0, cw, ch, PixelFormat::Rgba8888) {
            let src_stride = (dw as usize) * 4;
            let copy_row = (cw as usize) * 4;
            for y in 0..ch {
                if let Some(dst_row) = surf.row_mut(y) {
                    let s = (y as usize) * src_stride;
                    if s + copy_row <= vec_px.len() {
                        dst_row[..copy_row].copy_from_slice(&vec_px[s..s + copy_row]);
                    }
                }
            }
        }
        ctx.video.present(
            0,
            cw,
            ch,
            PixelFormat::Rgba8888,
            InterlaceField::Progressive,
        );
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let sh4_pc = self.cpu.pc();
        let arm_pc = self.bus.aica.arm().pc();
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.kind == BreakpointKind::Execute
                    && ((bp.cpu_id == 0 && bp.addr == sh4_pc)
                        || (bp.cpu_id == 1 && !self.bus.aica.arm_in_reset() && bp.addr == arm_pc))
            })
            .map(|bp| bp.id)
    }

    fn check_mem_breakpoint(&self, addr: u32, is_write: bool) -> Option<u32> {
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
                    && bp.addr == addr
                    && matches!(
                        (bp.kind, is_write),
                        (BreakpointKind::Read, false)
                            | (BreakpointKind::Write, true)
                            | (BreakpointKind::ReadWrite, _)
                    )
            })
            .map(|bp| bp.id)
    }
}

impl Machine for DcMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        if self.config.cable == DcCableKind::Vga {
            &DC_DESCRIPTOR
        } else if self.effective_is_pal() {
            &DC_PAL_DESCRIPTOR
        } else {
            &DC_NTSC_DESCRIPTOR
        }
    }

    fn reset(&mut self, kind: ResetKind) {
        if kind == ResetKind::Hard {
            self.frame_number = 0;
            self.audio_sample_accum = 0;
            self.resampler.reset();
            self.audio_scratch.clear();
        }
        let is_pal = self.effective_is_pal();
        self.bus
            .reset(self.config.region, is_pal, kind == ResetKind::Hard);
        self.sync_pvr2_video_config();

        if !self.bus.hle_bios_active {
            // BYO Dreamcast BIOS (`dc-bios`) mounted: cold boot from architectural SH-4 reset PC `0xA000_0000`!
            self.cpu.reset();
            self.entry_pc = Sh4State::RESET_PC;
            self.bus.mark_all_dirty();
            self.invalidate_all_cpu_caches();
            return;
        }

        // Clean-Room HLE BIOS boot path (zero proprietary BIOS bytes!).
        let mut entry = DC_BOOT_ENTRY_PC;
        match self.media_kind {
            LoadedMediaKind::BuiltInSmoke => {
                let smoke = build_synthetic_smoke_bin();
                if let Ok(pc) = load_flat_bin(&smoke, &mut self.bus.main_ram) {
                    entry = pc;
                }
                self.detected_pal = false;
            }
            LoadedMediaKind::Elf => {
                if let Some(ref bytes) = self.user_program_bytes {
                    if let Ok(pc) = load_elf_sh4(bytes, &mut self.bus.main_ram) {
                        entry = pc;
                    }
                }
            }
            LoadedMediaKind::FlatBin => {
                if let Some(ref bytes) = self.user_program_bytes {
                    if let Ok(pc) = load_flat_bin(bytes, &mut self.bus.main_ram) {
                        entry = pc;
                    }
                }
            }
            LoadedMediaKind::Disc => {
                if let Ok(disc) = self.bus.gdrom.tray.active_disc_mut() {
                    if let Ok(res) = load_disc_boot_binary(disc, &mut self.bus.main_ram) {
                        entry = res.entry_pc;
                        self.detected_pal = res.detected_pal;
                        self.media_fingerprint = res.fingerprint;
                    }
                }
            }
        }

        self.entry_pc = entry;
        let eff_pal = self.effective_is_pal();
        install_hle_bios_boot_env(
            &mut self.cpu,
            &mut self.bus.main_ram,
            entry,
            self.config.region,
            eff_pal,
        );
        self.bus.mark_all_dirty();
        self.invalidate_all_cpu_caches();
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.apply_active_ram_cheats();
        self.bus.maple.update_input(ctx.input);
        self.sync_pvr2_video_config();
        self.audio_scratch.clear();

        let (total_lines, frame_cycles) = if self.config.cable == DcCableKind::Vga {
            (DC_VGA_SCANLINES, DC_VGA_CYCLES_PER_FRAME)
        } else if self.effective_is_pal() {
            (DC_PAL_SCANLINES, DC_PAL_CYCLES_PER_FRAME)
        } else {
            (DC_NTSC_SCANLINES, DC_NTSC_CYCLES_PER_FRAME)
        };
        let base_cycles_per_line = frame_cycles / u32::from(total_lines);
        let extra_cycles = frame_cycles % u32::from(total_lines);

        let mut total_cycles = 0u64;
        let mut total_instrs = 0u64;

        for line in 0..total_lines {
            self.bus.pvr2.step_scanline();
            self.bus.sync_pvr2_interrupts();
            self.bus.sync_external_interrupts();

            let line_budget = base_cycles_per_line + u32::from(line < extra_cycles as u16);
            let mut line_ran = 0u32;

            while line_ran < line_budget {
                let left = line_budget - line_ran;
                let cap = if self.cpu.sleeping() {
                    left
                } else {
                    left.min(CPU_QUANTUM_CYCLES)
                };
                let ran = self.execute_cpu_quantum(cap).max(1);
                self.step_aica_for_cycles(ran, true);
                total_cycles = total_cycles.saturating_add(u64::from(ran));
                total_instrs = total_instrs.saturating_add(u64::from(ran));
                line_ran = line_ran.saturating_add(ran);
            }
        }

        // Emit locked WGP1 `ShaderPipelineId::DcPvr2` (`5`) command stream on presented frames.
        let gpu_command_bytes = if ctx.present_video {
            if let Some(gpu_buf) = ctx.gpu_commands.as_deref_mut() {
                self.bus
                    .pvr2
                    .emit_gpu_commands(gpu_buf, ShaderPipelineId::DcPvr2);
                self.last_gpu_cmd_count = gpu_buf.command_count();
                self.last_gpu_cmd_bytes = if gpu_buf.is_empty() {
                    0
                } else {
                    gpu_buf.len() as u32
                };
                self.last_gpu_cmd_bytes
            } else {
                self.last_gpu_cmd_count = 0;
                self.last_gpu_cmd_bytes = 0;
                0
            }
        } else {
            self.last_gpu_cmd_count = 0;
            self.last_gpu_cmd_bytes = 0;
            0
        };

        // Present primary 640×480 PVR2 display (`display_id = 0`) & 48×32 VMU LCD (`display_id = 1`).
        if ctx.present_video {
            self.present_primary_video(ctx);
            let vmu_enabled =
                self.config.video.show_vmu_lcd && self.config.maple_ports[0].has_vmu();
            self.bus.maple.vmus[0].present_lcd(ctx.video, vmu_enabled);
        }

        let audio_frames_produced = self.flush_audio_frame(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        Ok(FrameStats {
            cycles_executed: total_cycles,
            instructions_executed: total_instrs,
            frame_number: self.frame_number,
            audio_frames_produced,
            gpu_command_bytes,
            video_updated: ctx.present_video,
            persistent_dirty: self.is_persistent_dirty(),
            rumble: self.bus.maple.rumble_state(),
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.maple.update_input(ctx.input);
        let has_bp = self.breakpoints.iter().any(|bp| bp.enabled);
        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;

        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut hit_bp = None;

        while cycles < max_cycles {
            if !has_bp {
                let rem = (max_cycles - cycles).clamp(1, CPU_QUANTUM_CYCLES);
                let ran = self.execute_cpu_quantum(rem).max(1);
                self.step_aica_for_cycles(ran, false);
                cycles = cycles.saturating_add(ran);
                instrs = instrs.saturating_add(ran);
            } else {
                self.flush_smc_invalidations();
                self.bus.last_mem_access = None;
                let ran = self.cpu.step(&mut self.bus).max(1);
                self.service_pending_bus_events();
                self.step_aica_for_cycles(ran, false);
                cycles = cycles.saturating_add(ran);
                instrs = instrs.saturating_add(1);
                if has_mem_bp {
                    if let Some((addr, _, is_w)) = self.bus.last_mem_access {
                        if let Some(id) = self.check_mem_breakpoint(addr, is_w) {
                            hit_bp = Some(id);
                            break;
                        }
                    }
                }
                if let Some(id) = self.check_exec_breakpoint() {
                    hit_bp = Some(id);
                    break;
                }
            }
        }

        self.bus.track_mem_access = false;
        Ok(StepStats {
            cycles_executed: cycles,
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
        self.bus.maple.update_input(ctx.input);
        self.flush_smc_invalidations();

        if let Some(p) = probe {
            let snap = self.cpu.trace_snapshot(&self.bus);
            let rec = CpuTraceRecord {
                cpu_id: 0,
                cycle: snap.cycles,
                pc: snap.pc,
                opcode: u32::from(snap.opcode),
                regs: snap.r,
                flags: snap.sr,
            };
            p.on_cpu_trace(&rec);
        }

        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;
        self.bus.last_mem_access = None;

        let ran = self.cpu.step(&mut self.bus).max(1);
        self.service_pending_bus_events();
        self.step_aica_for_cycles(ran, false);

        self.bus.track_mem_access = false;
        let hit_bp = if has_mem_bp {
            self.bus
                .last_mem_access
                .and_then(|(a, _, w)| self.check_mem_breakpoint(a, w))
                .or_else(|| self.check_exec_breakpoint())
        } else {
            self.check_exec_breakpoint()
        };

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
            media_slots::DISC => match open_auto_media(storage)? {
                AutoDetectedMedia::Disc(disc) => self.mount_disc_image(disc, false),
                AutoDetectedMedia::Elf { bytes, fingerprint } => {
                    self.bus.gdrom.eject_disc();
                    self.media_kind = LoadedMediaKind::Elf;
                    self.user_program_bytes = Some(bytes);
                    self.media_fingerprint = fingerprint;
                    self.detected_pal = false;
                    self.reset(ResetKind::Hard);
                    Ok(())
                }
                AutoDetectedMedia::FlatBin { bytes, fingerprint } => {
                    self.bus.gdrom.eject_disc();
                    self.media_kind = LoadedMediaKind::FlatBin;
                    self.user_program_bytes = Some(bytes);
                    self.media_fingerprint = fingerprint;
                    self.detected_pal = false;
                    self.reset(ResetKind::Hard);
                    Ok(())
                }
            },
            media_slots::VMU_A1..=media_slots::VMU_D1 => {
                let idx = usize::from(slot_id - media_slots::VMU_A1);
                if !storage.is_empty() {
                    let raw = storage.read_all()?;
                    self.bus.maple.vmus[idx].load_flash_bytes(&raw);
                }
                self.vmu_storage[idx] = Some(storage);
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::DISC => {
                let _ = self.flush_persistent_storage();
                self.bus.gdrom.eject_disc();
                self.user_program_bytes = None;
                self.media_kind = LoadedMediaKind::BuiltInSmoke;
                self.media_fingerprint = sha256(&build_synthetic_smoke_bin());
                self.detected_pal = false;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::VMU_A1..=media_slots::VMU_D1 => {
                let _ = self.flush_persistent_storage();
                let idx = usize::from(slot_id - media_slots::VMU_A1);
                self.vmu_storage[idx] = None;
                self.bus.maple.vmus[idx] = crate::vmu::VmuUnit::new();
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, bytes: Vec<u8>) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::BIOS) {
            if bytes.len() != DC_BIOS_BYTES {
                return Err(CoreError::InvalidMedia(format!(
                    "Dreamcast dc-bios must be exactly {DC_BIOS_BYTES} bytes (got {})",
                    bytes.len()
                )));
            }
            self.bus.mount_byo_bios(bytes);
            self.reset(ResetKind::Hard);
            Ok(())
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::FLASH) {
            if bytes.len() != DC_FLASH_BYTES {
                return Err(CoreError::InvalidMedia(format!(
                    "Dreamcast dc-flash must be exactly {DC_FLASH_BYTES} bytes (got {})",
                    bytes.len()
                )));
            }
            self.bus.mount_byo_flash(bytes);
            Ok(())
        } else {
            Err(CoreError::InvalidMedia(format!(
                "unknown Dreamcast firmware slot '{slot_id}'"
            )))
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // 1. MAIN_RAM: raw zero-serde 26 MiB contiguous slices `[16 MiB RAM | 8 MiB VRAM | 2 MiB AICA]`
        //    wired directly into `RewindBuffer`'s `SparseDirtyXorLz4` fast path!
        writer.write_section_slices(
            "MAIN_RAM",
            1,
            &[
                &self.bus.main_ram,
                &self.bus.pvr2.vram.data,
                &self.bus.aica.core.wave_ram,
            ],
        )?;

        // 2. CPU_SH4: pure guest-only Hitachi SH-4 state (excludes IR & Stage 2A/2B JIT caches)
        writer.write_section_serde("CPU_SH4", 1, self.cpu.state())?;

        // 3. PVR2: guest-only registers, TA, RTT tracker, IRQs, video_cfg (without 8 MiB VRAM)
        let pvr2_snap = Pvr2StateSnapshot {
            regs: self.bus.pvr2.regs.clone(),
            ta: self.bus.pvr2.ta.clone(),
            rtt_tracker: self.bus.pvr2.rtt_tracker.clone(),
            irqs: self.bus.pvr2.irqs,
            video_cfg: self.bus.pvr2.video_cfg,
            render_ready: self.bus.pvr2.render_ready,
            frames_rendered: self.bus.pvr2.frames_rendered,
            vram_write_epoch: self.bus.pvr2.vram.write_epoch,
        };
        writer.write_section_serde("PVR2", 1, &pvr2_snap)?;

        // 4. AICA: guest-only ARM7DI + 64 channels + 128-step DSP + timers + INTC + RTC (without 2 MiB RAM)
        let aica_snap = AicaStateSnapshot {
            arm: self.bus.aica.arm.clone(),
            channels: self.bus.aica.core.channels.to_vec(),
            dsp: self.bus.aica.core.dsp.clone(),
            intc: self.bus.aica.core.intc.clone(),
            rtc: self.bus.aica.core.rtc,
            mvol: self.bus.aica.core.mvol,
            mono: self.bus.aica.core.mono,
            dac18b: self.bus.aica.core.dac18b,
            mem8mb: self.bus.aica.core.mem8mb,
            mslc: self.bus.aica.core.mslc,
            afset: self.bus.aica.core.afset,
            mrwinh: self.bus.aica.core.mrwinh,
            arm_reset: self.bus.aica.core.arm_reset,
            arm_cycle_overshoot: self.bus.aica.core.arm_cycle_overshoot,
            total_samples: self.bus.aica.core.total_samples,
        };
        writer.write_section_serde("AICA", 1, &aica_snap)?;

        // 5. PERIPH: Holly SB, Maple + 4× VMUs, GD-ROM snapshot, HLE BIOS, Flash, Loopback BBA
        let periph = self.bus.peripherals_snapshot();
        writer.write_section_serde("PERIPH", 1, &periph)?;

        // 6. SCHED: config, region, entry_pc, frame_number, audio accum, fingerprint, resampler
        let sched = DcSchedulerState {
            config: self.config,
            detected_pal: self.detected_pal,
            entry_pc: self.entry_pc,
            frame_number: self.frame_number,
            audio_sample_accum: self.audio_sample_accum,
            media_fingerprint: self.media_fingerprint,
            resampler: self.resampler.snapshot(),
        };
        writer.write_section_serde("SCHED", 1, &sched)?;

        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Dc, DC_SCHEMA_VERSION)?;

        // Decode and validate ALL sections atomically BEFORE mutating `self`.
        let (ram_ver, ram_bytes) = reader.read_section_bytes("MAIN_RAM")?;
        if ram_ver != 1 || ram_bytes.len() != DC_TOTAL_DIRTY_RAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid Dreamcast MAIN_RAM section (ver={ram_ver}, len={})",
                ram_bytes.len()
            )));
        }
        let cpu_state: Sh4State = reader.read_section_exact_version("CPU_SH4", 1)?;
        let pvr2_snap: Pvr2StateSnapshot = reader.read_section_exact_version("PVR2", 1)?;
        let aica_snap: AicaStateSnapshot = reader.read_section_exact_version("AICA", 1)?;
        if aica_snap.channels.len() != AICA_CHANNEL_COUNT {
            return Err(CoreError::InvalidState(format!(
                "invalid AICA channel count {} (expected {AICA_CHANNEL_COUNT})",
                aica_snap.channels.len()
            )));
        }
        let periph: DcPeripheralsSnapshot = reader.read_section_exact_version("PERIPH", 1)?;
        let sched: DcSchedulerState = reader.read_section_exact_version("SCHED", 1)?;

        // Commit validated snapshot atomically.
        let main_end = DC_MAIN_RAM_BYTES;
        let vram_end = main_end + PVR2_VRAM_BYTES;
        self.bus.main_ram.copy_from_slice(&ram_bytes[..main_end]);
        self.bus
            .pvr2
            .vram
            .data
            .copy_from_slice(&ram_bytes[main_end..vram_end]);
        self.bus
            .aica
            .core
            .wave_ram
            .copy_from_slice(&ram_bytes[vram_end..vram_end + AICA_RAM_BYTES]);

        self.cpu.load_state(cpu_state);
        self.invalidate_all_cpu_caches();

        self.bus.pvr2.regs = pvr2_snap.regs;
        self.bus.pvr2.ta = pvr2_snap.ta;
        self.bus.pvr2.rtt_tracker = pvr2_snap.rtt_tracker;
        self.bus.pvr2.irqs = pvr2_snap.irqs;
        self.bus.pvr2.video_cfg = pvr2_snap.video_cfg;
        self.bus.pvr2.render_ready = pvr2_snap.render_ready;
        self.bus.pvr2.frames_rendered = pvr2_snap.frames_rendered;
        self.bus.pvr2.post_load_restore();

        self.bus.aica.arm = aica_snap.arm;
        for (dst, src) in self
            .bus
            .aica
            .core
            .channels
            .iter_mut()
            .zip(aica_snap.channels)
        {
            *dst = src;
        }
        self.bus.aica.core.dsp = aica_snap.dsp;
        self.bus.aica.core.intc = aica_snap.intc;
        self.bus.aica.core.rtc = aica_snap.rtc;
        self.bus.aica.core.mvol = aica_snap.mvol;
        self.bus.aica.core.mono = aica_snap.mono;
        self.bus.aica.core.dac18b = aica_snap.dac18b;
        self.bus.aica.core.mem8mb = aica_snap.mem8mb;
        self.bus.aica.core.mslc = aica_snap.mslc;
        self.bus.aica.core.afset = aica_snap.afset;
        self.bus.aica.core.mrwinh = aica_snap.mrwinh;
        self.bus.aica.core.arm_reset = aica_snap.arm_reset;
        self.bus.aica.core.arm_cycle_overshoot = aica_snap.arm_cycle_overshoot;
        self.bus.aica.core.total_samples = aica_snap.total_samples;
        self.bus.aica.post_load_restore();

        self.bus.restore_peripherals(periph);

        // Preserve host-only execution flags while restoring guest state.
        let keep_wasm_jit = self.config.use_wasm_jit;
        let keep_sw_3d = self.config.software_3d_enabled;
        self.config = sched.config;
        self.config.use_wasm_jit = keep_wasm_jit;
        self.config.software_3d_enabled = keep_sw_3d;
        self.sync_pvr2_video_config();

        self.detected_pal = sched.detected_pal;
        self.entry_pc = sched.entry_pc;
        self.frame_number = sched.frame_number;
        self.audio_sample_accum = sched.audio_sample_accum;
        self.media_fingerprint = sched.media_fingerprint;
        self.resampler.restore(&sched.resampler);
        self.audio_scratch.clear();
        self.bus.mark_all_dirty();
        self.bus.pvr2.vram.write_epoch = pvr2_snap.vram_write_epoch;
        self.bus.full_icache_dirty = false;
        self.bus.smc_any = false;
        self.bus.smc_pages.fill(0);

        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.take_combined_dirty_pages(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.cheats.replace_table(cheats.clone());
        self.apply_active_ram_cheats();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        for idx in 0..4usize {
            if self.bus.maple.vmus[idx].dirty {
                if let Some(store) = self.vmu_storage[idx].as_mut() {
                    if store.is_writable() {
                        let data = &self.bus.maple.vmus[idx].flash;
                        let write_len = data.len().min(DC_VMU_BYTES);
                        let _ = store.write_at(0, &data[..write_len])?;
                        store.flush()?;
                    }
                }
                self.bus.maple.vmus[idx].dirty = false;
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

/// Extracts the normalized filename component from a `.gdi` track path (handles `/` and `\`).
fn gdi_track_basename(name: &str) -> &str {
    name.trim()
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(name.trim())
}

/// Ensures `MAIN_RAM_PAGES` constant matches `16 MiB` (`4096` pages).
const _: () = assert!(MAIN_RAM_PAGES == 4096);
