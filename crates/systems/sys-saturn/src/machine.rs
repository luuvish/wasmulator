// SPDX-License-Identifier: MIT
//! Complete clean-room Sega Saturn system engine ([`SaturnMachine`]) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`]:
//! - **Dual Hitachi SH-2 (`wasmulator-cpu-sh2`)**: Master + Slave SH-2 @ `28.63636 MHz`
//!   (`26.8741 MHz` in 320px dot-clock mode) with deterministic lockstep quantum interleaving,
//!   `MINIT`/`SINIT` FRT `FTI` synchronization, Main-RAM-only exact Dirty-Page + dual-SH-2 SMC
//!   invalidation, and 3-way execution (Stage 1 IR, Stage 2A `wasm-jit`, Stage 2B Cranelift
//!   `native-jit`).
//! - **SCU + `14.3 MHz` SCU DSP**: 3-level Direct/Indirect DMA (`D0`/`D1`/`D2`), Timers 0/1,
//!   prioritized `IMS`/`IST` SH-2 IRL dispatch, and clean-room VLIW SCU DSP (`DMA D0` + `ENDI`).
//! - **SMPC + RTC + 2P 6-Button & 3D Control Pad**: locked `#476` bitmask `0x00C0_0BFF` +
//!   3D Pad analog `LX/LY/LT/RT`.
//! - **Reused Motorola 68EC000 (`wasmulator-cpu-m68k`) @ `11.2896 MHz` + Yamaha YMF292-F SCSP
//!   (`wasmulator-sound-scsp`)** + Red Book CD-DA routed into SCSP `EXTS` -> 48 kHz 16-tap+
//!   SIMD windowed-Sinc `DrcResampler`.
//! - **VDP1 + VDP2 (`wasmulator-saturn-vdp`)**: dynamic `320×224..704×480/512`, SW composite,
//!   and locked `WGP1` with **`ShaderPipelineId::SaturnVdp1`** (`6`, Virtual RTT `rt=1 -> rt=0`).
//! - **CD Block (`wasmulator-cdrom-drive`)** + Internal `32 KiB` Backup RAM (slot `1`) +
//!   Cartridge Slot (`Auto`/`None`/`1 MiB RAM`/`4 MiB RAM`/`512 KiB Backup`/`4 MiB Backup`/`ROM`,
//!   Cart Backup on slot `2`) + Clean-Room HLE BIOS + Optional BYO `saturn-bios` (`512 KiB`).
//! - `SaturnActionReplayDecoder` cheats, Adaptive Dirty-Page XOR+`lz4` Rewind, `WMLT` SaveState,
//!   Quad-CPU `DebugInspector`, and `BuiltInSmoke`.

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{parse_cue, CdImage, OpenedDisc, TrackMode, RAW_SECTOR_SIZE};
use wasmulator_core_api::{
    AudioSink, BlockStorage, Breakpoint, BreakpointKind, CheatTable, CheatWidth, CoreError,
    CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats, Machine,
    MemoryBlockStorage, ResetKind, SaveStateReader, SaveStateWriter, ShaderPipelineId, StepStats,
    SystemDescriptor, SystemId, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_m68k::{CpuM68k, M68kSaveState};
#[cfg(feature = "native-jit")]
use wasmulator_cpu_sh2::Sh2NativeJitBackend;
#[cfg(feature = "wasm-jit")]
use wasmulator_cpu_sh2::{BlockExecutor, Sh2WasmJitBackend};
use wasmulator_cpu_sh2::{Sh2Cpu, Sh2State};
use wasmulator_runtime::{
    sha256, CheatEngine, DrcConfig, DrcResampler, DrcResamplerSnapshot, PAGE_SHIFT,
    SATURN_CHEAT_REGION_WRAM_H, SATURN_CHEAT_REGION_WRAM_L,
};
use wasmulator_saturn_vdp::{
    clamp_internal_scale, SaturnVideoConfig, Vdp1CapturedFrame, Vdp1Regs, VDP1_FB_BYTES,
    VDP1_VRAM_BYTES, VDP2_VRAM_BYTES,
};
use wasmulator_sound_scsp::{
    Dsp as ScspDsp, MidiFifo, ScspIntc, Slot as ScspSlot, SCSP_M68K_CYCLES_PER_SAMPLE,
    SCSP_RAM_BYTES, SCSP_SAMPLE_RATE_HZ, SCSP_SLOT_COUNT, SCSP_SOUS_SIZE,
};

use crate::bus::{
    MasterBusView, SaturnBus, SaturnPeripheralsSnapshot, ScspM68kBus, SlaveBusView,
    BUS_WRITER_EXTERNAL, BUS_WRITER_MASTER, BUS_WRITER_SLAVE, SATURN_BASE_DIRTY_RAM_BYTES,
};
use crate::hle_bios::{
    handle_hle_syscall, install_hle_bios_boot_env, HLE_SLAVE_IDLE_PC, SATURN_SLAVE_ENTRY_MAILBOX,
    SATURN_SLAVE_INITIAL_SP, SATURN_SLAVE_VBR,
};
use crate::loader::{
    load_disc_boot_binary, load_elf_sh2, load_flat_bin, open_auto_media, AutoDetectedMedia,
    LoadedMediaKind, SATURN_BOOT_ENTRY_PC,
};
use crate::profile::{
    firmware_ids, media_slots, SaturnCartSlot, SaturnClockSpeed, SaturnConfig, SaturnPadMode,
    SaturnRegion, SaturnVideoOptions, SATURN_BIOS_BYTES, SATURN_BUP_INT_BYTES, SATURN_DESCRIPTOR,
    SATURN_NTSC_SCANLINES, SATURN_PAL_DESCRIPTOR, SATURN_PAL_SCANLINES, SATURN_WRAM_H_BYTES,
    SATURN_WRAM_L_BYTES,
};
use crate::scu::{dma_factor, scu_irq};
use crate::smpc::SmpcEvent;
use crate::test_rom::build_synthetic_smoke_bin;

/// Current `WMLT` SaveState schema version for `SystemId::Saturn` (`17`).
pub const SATURN_SCHEMA_VERSION: u16 = 1;

/// Lockstep Dual-SH-2 interleaving quantum (cycles) when both Master & Slave SH-2 are running.
const DUAL_SH2_QUANTUM_CYCLES: u32 = 512;
/// Master-only SH-2 quantum (cycles) when Slave SH-2 is powered off (`SSHOFF`).
const MASTER_ONLY_QUANTUM_CYCLES: u32 = 2_048;

/// Guest-only VDP1+VDP2 state serialized WITHOUT duplicating `1.5 MiB` VRAM/FB bulk arrays
/// (stored in zero-serde `MAIN_RAM` section for fast `WMLT` + `SparseDirtyXorLz4` Rewind!).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct VdpStateSnapshot {
    vdp1_draw_fb_idx: usize,
    vdp1_regs: Vdp1Regs,
    vdp1_sys_clip: [i32; 2],
    vdp1_user_clip: [i32; 4],
    vdp1_local_coord: [i32; 2],
    vdp1_draw_end_irq: bool,
    vdp1_frames_drawn: u64,
    vdp1_cpu_fb_read_requested: bool,
    vdp1_captured_draw: Vdp1CapturedFrame,
    vdp1_captured_display: Vdp1CapturedFrame,
    vdp1_has_swapped_capture: bool,
    vdp2_cram: Vec<u8>,
    vdp2_regs: Vec<u16>,
    vdp2_is_pal: bool,
    vdp2_vcnt: u16,
    vdp2_hcnt: u16,
    vdp2_in_vblank: bool,
    vdp2_in_hblank: bool,
    vdp2_odd_field: bool,
    vdp2_cram_epoch: u64,
    video_cfg: SaturnVideoConfig,
}

/// Guest-only SCSP + 68EC000 sound state serialized WITHOUT duplicating `512 KiB` Sound RAM.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ScspSoundSnapshot {
    m68k: M68kSaveState,
    m68k_enabled: bool,
    m68k_cycle_overshoot: u32,
    slots: Vec<ScspSlot>,
    sous: Vec<i16>,
    sous_ptr: u8,
    dsp: ScspDsp,
    intc: ScspIntc,
    mvol: u8,
    dac18b: bool,
    mem4mb: bool,
    mslc: u8,
    dmea: u32,
    drga: u16,
    dtlg: u16,
    dgate: bool,
    ddir: bool,
    midi_in: MidiFifo,
    midi_out: MidiFifo,
    total_samples: u64,
}

/// Serializable Saturn scheduler, config, audio accumulator, and resampler snapshot (`SCHED`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SaturnSchedulerState {
    pub config: SaturnConfig,
    pub detected_region: Option<SaturnRegion>,
    pub slave_enabled: bool,
    pub entry_pc: u32,
    pub frame_number: u64,
    pub audio_sample_accum: u64,
    pub dsp_cycle_accum: u32,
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

/// Clean-room Sega Saturn system engine implementing [`Machine`] and [`DebugInspector`].
pub struct SaturnMachine {
    pub(crate) config: SaturnConfig,
    pub(crate) master_cpu: Sh2Cpu,
    pub(crate) slave_cpu: Sh2Cpu,
    pub(crate) slave_enabled: bool,
    #[cfg(feature = "wasm-jit")]
    pub(crate) master_wasm_jit: Sh2WasmJitBackend,
    #[cfg(feature = "wasm-jit")]
    pub(crate) slave_wasm_jit: Sh2WasmJitBackend,
    #[cfg(feature = "native-jit")]
    pub(crate) master_native_jit: Sh2NativeJitBackend,
    #[cfg(feature = "native-jit")]
    pub(crate) slave_native_jit: Sh2NativeJitBackend,
    #[cfg(feature = "native-jit")]
    use_native_jit: bool,
    pub(crate) m68k: CpuM68k,
    pub(crate) m68k_enabled: bool,
    m68k_cycle_overshoot: u32,
    pub(crate) bus: SaturnBus,
    resampler: DrcResampler,
    cheats: CheatEngine,
    bup_internal_storage: Option<Box<dyn BlockStorage>>,
    bup_cart_storage: Option<Box<dyn BlockStorage>>,
    staged_cue_tracks: Vec<(String, Vec<u8>)>,
    pub(crate) media_kind: LoadedMediaKind,
    user_program_bytes: Option<Vec<u8>>,
    pub(crate) entry_pc: u32,
    pub(crate) detected_region: Option<SaturnRegion>,
    pub(crate) media_fingerprint: [u8; 32],
    pub(crate) frame_number: u64,
    audio_sample_accum: u64,
    dsp_cycle_accum: u32,
    audio_scratch: Vec<f32>,
    pub(crate) last_gpu_cmd_count: u32,
    pub(crate) last_gpu_cmd_bytes: u32,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for SaturnMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl SaturnMachine {
    /// Creates a new Sega Saturn machine for CLI/native/testing use, preloaded with `BuiltInSmoke`.
    pub fn new() -> Self {
        Self::with_config(SaturnConfig::default())
    }

    /// Creates a new Sega Saturn machine configured for browser Web Workers (`WasmulatorSaturn`).
    pub fn new_for_wasm() -> Self {
        Self::with_config(SaturnConfig::for_wasm())
    }

    /// Creates a new Sega Saturn machine with Stage 2B Cranelift native JIT enabled.
    #[cfg(feature = "native-jit")]
    pub fn new_with_native_jit() -> Self {
        let mut m = Self::with_config(SaturnConfig::default());
        m.set_native_jit_enabled(true);
        m
    }

    /// Creates a new Sega Saturn machine with explicit [`SaturnConfig`].
    pub fn with_config(config: SaturnConfig) -> Self {
        let bus = SaturnBus::new(config.region, None, config.cart_slot, config.pad_mode);
        let smoke = build_synthetic_smoke_bin();
        let smoke_fp = sha256(&smoke);

        let mut machine = Self {
            config,
            master_cpu: Sh2Cpu::new_master(),
            slave_cpu: Sh2Cpu::new_slave(),
            slave_enabled: false,
            #[cfg(feature = "wasm-jit")]
            master_wasm_jit: Sh2WasmJitBackend::default(),
            #[cfg(feature = "wasm-jit")]
            slave_wasm_jit: Sh2WasmJitBackend::default(),
            #[cfg(feature = "native-jit")]
            master_native_jit: Sh2NativeJitBackend::new(),
            #[cfg(feature = "native-jit")]
            slave_native_jit: Sh2NativeJitBackend::new(),
            #[cfg(feature = "native-jit")]
            use_native_jit: false,
            m68k: CpuM68k::new(),
            m68k_enabled: false,
            m68k_cycle_overshoot: 0,
            bus,
            resampler: DrcResampler::new(DrcConfig::new(
                f64::from(SCSP_SAMPLE_RATE_HZ),
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
            cheats: CheatEngine::new(),
            bup_internal_storage: None,
            bup_cart_storage: None,
            staged_cue_tracks: Vec::new(),
            media_kind: LoadedMediaKind::BuiltInSmoke,
            user_program_bytes: None,
            entry_pc: SATURN_BOOT_ENTRY_PC,
            detected_region: None,
            media_fingerprint: smoke_fp,
            frame_number: 0,
            audio_sample_accum: 0,
            dsp_cycle_accum: 0,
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
    pub const fn config(&self) -> SaturnConfig {
        self.config
    }

    #[inline]
    pub const fn master_cpu(&self) -> &Sh2Cpu {
        &self.master_cpu
    }

    #[inline]
    pub fn master_cpu_mut(&mut self) -> &mut Sh2Cpu {
        &mut self.master_cpu
    }

    #[inline]
    pub const fn slave_cpu(&self) -> &Sh2Cpu {
        &self.slave_cpu
    }

    #[inline]
    pub fn slave_cpu_mut(&mut self) -> &mut Sh2Cpu {
        &mut self.slave_cpu
    }

    #[inline]
    pub const fn slave_enabled(&self) -> bool {
        self.slave_enabled
    }

    #[inline]
    pub const fn m68k(&self) -> &CpuM68k {
        &self.m68k
    }

    #[inline]
    pub const fn m68k_enabled(&self) -> bool {
        self.m68k_enabled
    }

    #[inline]
    pub const fn bus(&self) -> &SaturnBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut SaturnBus {
        &mut self.bus
    }

    #[inline]
    pub const fn frame_number(&self) -> u64 {
        self.frame_number
    }

    #[cfg(feature = "wasm-jit")]
    #[inline]
    pub const fn master_wasm_jit(&self) -> &Sh2WasmJitBackend {
        &self.master_wasm_jit
    }

    #[cfg(feature = "wasm-jit")]
    #[inline]
    pub const fn slave_wasm_jit(&self) -> &Sh2WasmJitBackend {
        &self.slave_wasm_jit
    }

    #[cfg(feature = "native-jit")]
    #[inline]
    pub const fn master_native_jit(&self) -> &Sh2NativeJitBackend {
        &self.master_native_jit
    }

    #[cfg(feature = "native-jit")]
    #[inline]
    pub const fn slave_native_jit(&self) -> &Sh2NativeJitBackend {
        &self.slave_native_jit
    }

    /// Enables or disables Stage 2A `Sh2WasmJitBackend` (`false` = Stage 1 IR cache).
    #[inline]
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        self.config.use_wasm_jit = enabled;
        self.master_cpu.invalidate_all();
        self.slave_cpu.invalidate_all();
        #[cfg(feature = "wasm-jit")]
        {
            self.master_wasm_jit.invalidate_all();
            self.slave_wasm_jit.invalidate_all();
        }
    }

    /// Enables or disables Stage 2B Cranelift native JIT (`Sh2NativeJitBackend`).
    #[cfg(feature = "native-jit")]
    #[inline]
    pub fn set_native_jit_enabled(&mut self, enabled: bool) {
        if enabled != self.use_native_jit {
            self.master_cpu.invalidate_all();
            self.slave_cpu.invalidate_all();
            self.master_native_jit.invalidate_all();
            self.slave_native_jit.invalidate_all();
        }
        self.use_native_jit = enabled;
    }

    #[cfg(feature = "native-jit")]
    #[inline]
    pub const fn native_jit_enabled(&self) -> bool {
        self.use_native_jit
    }

    #[inline]
    pub const fn effective_is_pal(&self) -> bool {
        self.config.region.is_pal(self.detected_region)
    }

    #[inline]
    pub const fn clock_speed(&self) -> SaturnClockSpeed {
        self.bus.smpc.clock_speed
    }

    pub fn set_region(&mut self, region: SaturnRegion) {
        self.config.region = region;
        self.bus.smpc.area_code = region.smpc_area_code(self.detected_region);
        self.bus.vdp.set_pal(self.effective_is_pal());
    }

    pub fn set_cart_slot(&mut self, slot: SaturnCartSlot) {
        self.config.cart_slot = slot;
        self.bus.backup_cart.set_cart_slot(slot);
        self.bus.dirty_cart_ram.mark_all_dirty();
    }

    pub fn set_pad_mode(&mut self, mode: SaturnPadMode) {
        self.config.pad_mode = mode;
        self.bus.smpc.pad_mode = mode;
    }

    pub fn set_video_options(&mut self, mut options: SaturnVideoOptions) {
        options.internal_scale = clamp_internal_scale(options.internal_scale);
        self.config.video = options;
        self.sync_vdp_video_config();
    }

    #[inline]
    pub const fn video_options(&self) -> SaturnVideoOptions {
        self.config.video
    }

    fn sync_vdp_video_config(&mut self) {
        self.bus
            .vdp
            .set_video_config(self.config.video.to_vdp_video_config());
        self.bus.vdp.set_pal(self.effective_is_pal());
        self.bus.smpc.pad_mode = self.config.pad_mode;
    }

    /// Stages a companion `.cue` track file in memory prior to calling [`Self::load_cue_manifest`].
    pub fn mount_cue_track(&mut self, name: &str, bytes: Vec<u8>) {
        let key = cue_track_basename(name);
        if let Some((_, existing)) = self
            .staged_cue_tracks
            .iter_mut()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
        {
            *existing = bytes;
        } else {
            self.staged_cue_tracks.push((key.to_string(), bytes));
        }
    }

    /// Clears all staged `.cue` companion track blobs.
    pub fn clear_cue_tracks(&mut self) {
        self.staged_cue_tracks.clear();
    }

    /// Parses `cue_text` and mounts the resulting multi-track Sega Saturn CD-ROM using track blobs
    /// previously staged via [`Self::mount_cue_track`]. Missing optional audio-only track files
    /// fall back to silent audio sectors while missing data tracks fail cleanly.
    pub fn load_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        let sheet = parse_cue(cue_text)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to parse Saturn CUE: {e}")))?;

        let mut resolved: Vec<Option<usize>> = Vec::with_capacity(sheet.files.len());
        let mut use_counts = vec![0usize; self.staged_cue_tracks.len()];
        for cf in &sheet.files {
            let want = cue_track_basename(&cf.filename);
            if let Some(idx) = self
                .staged_cue_tracks
                .iter()
                .position(|(k, _)| k.eq_ignore_ascii_case(want))
            {
                resolved.push(Some(idx));
                use_counts[idx] += 1;
            } else if !cf.tracks.is_empty()
                && cf.tracks.iter().all(|t| matches!(t.mode, TrackMode::Audio))
            {
                // Optional Red Book audio track omitted from archive (e.g. Disasteroids.zip)
                resolved.push(None);
            } else {
                return Err(CoreError::InvalidMedia(format!(
                    "missing staged CUE track file '{}'",
                    cf.filename
                )));
            }
        }

        let mut files: Vec<Box<dyn BlockStorage>> = Vec::with_capacity(sheet.files.len());
        for entry in resolved {
            if let Some(idx) = entry {
                use_counts[idx] -= 1;
                let bytes = if use_counts[idx] == 0 {
                    core::mem::take(&mut self.staged_cue_tracks[idx].1)
                } else {
                    self.staged_cue_tracks[idx].1.clone()
                };
                files.push(Box::new(MemoryBlockStorage::new_read_only(bytes)));
            } else {
                // Silent 1-sector raw audio fallback
                files.push(Box::new(MemoryBlockStorage::new_read_only(vec![
                    0u8;
                    RAW_SECTOR_SIZE
                ])));
            }
        }

        let result = self.mount_cue(cue_text, files);
        self.staged_cue_tracks.clear();
        result
    }

    /// Mounts a `.cue` sheet backed by per-track [`BlockStorage`] files (data + optional CD-DA).
    pub fn mount_cue(
        &mut self,
        cue_text: &str,
        files: Vec<Box<dyn BlockStorage>>,
    ) -> Result<(), CoreError> {
        let disc = OpenedDisc::open_cue(cue_text, files)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to open Saturn CUE: {e}")))?;
        self.mount_disc_image(Box::new(disc), false)
    }

    /// Mounts or hot-swaps a [`CdImage`] directly into the CD Block tray.
    pub fn mount_disc_image(
        &mut self,
        disc: Box<dyn CdImage>,
        hot_swap: bool,
    ) -> Result<(), CoreError> {
        if hot_swap {
            self.bus.cdblock.hot_swap_disc(disc);
            if let Ok(active) = self.bus.cdblock.tray.active_disc() {
                self.media_fingerprint = active.disc_fingerprint();
            }
            return Ok(());
        }
        self.bus.cdblock.mount_disc(disc);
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

    /// Unmounts an optional BYO firmware slot (`"saturn-bios"`), reverting to Clean-Room HLE BIOS.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::BIOS) {
            self.bus.clear_byo_bios();
            self.reset(ResetKind::Hard);
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown Saturn firmware slot '{slot_id}'"
            )))
        }
    }

    /// Exports persistent Backup RAM bytes for slot `1` (Internal `32 KiB`) or slot `2` (Cart).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::BUP_INTERNAL => self.bus.backup_cart.internal_bup.clone(),
            media_slots::BUP_CART => self.bus.backup_cart.cart_bup.clone(),
            _ => Vec::new(),
        }
    }

    #[inline]
    pub const fn is_persistent_dirty(&self) -> bool {
        self.bus.backup_cart.any_dirty()
    }

    // ---- Exact Dual-SH-2 Main-RAM SMC Cache Invalidation ----

    fn invalidate_all_cpu_caches(&mut self) {
        self.master_cpu.invalidate_all();
        self.slave_cpu.invalidate_all();
        #[cfg(feature = "wasm-jit")]
        {
            self.master_wasm_jit.invalidate_all();
            self.slave_wasm_jit.invalidate_all();
        }
        #[cfg(feature = "native-jit")]
        {
            self.master_native_jit.invalidate_all();
            self.slave_native_jit.invalidate_all();
        }
    }

    fn invalidate_master_phys_page(&mut self, phys: u32) {
        self.master_cpu.invalidate_page(phys);
        #[cfg(feature = "wasm-jit")]
        self.master_wasm_jit.invalidate_page(phys);
        #[cfg(feature = "native-jit")]
        self.master_native_jit.invalidate_page(phys);
    }

    fn invalidate_slave_phys_page(&mut self, phys: u32) {
        self.slave_cpu.invalidate_page(phys);
        #[cfg(feature = "wasm-jit")]
        self.slave_wasm_jit.invalidate_page(phys);
        #[cfg(feature = "native-jit")]
        self.slave_native_jit.invalidate_page(phys);
    }

    fn flush_smc_for_master(&mut self) {
        if !self.bus.smc_master_any {
            return;
        }
        let h_words = self.bus.smc_master_wram_h;
        let l_words = self.bus.smc_master_wram_l;
        self.bus.smc_master_wram_h = [0; 4];
        self.bus.smc_master_wram_l = [0; 4];
        self.bus.smc_master_any = false;

        for (wi, mut w) in h_words.into_iter().enumerate() {
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let phys = 0x0600_0000u32 | (((base + tz) << PAGE_SHIFT) as u32);
                self.invalidate_master_phys_page(phys);
                w &= w - 1;
            }
        }
        for (wi, mut w) in l_words.into_iter().enumerate() {
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let phys = 0x0020_0000u32 | (((base + tz) << PAGE_SHIFT) as u32);
                self.invalidate_master_phys_page(phys);
                w &= w - 1;
            }
        }
    }

    fn flush_smc_for_slave(&mut self) {
        if !self.bus.smc_slave_any {
            return;
        }
        let h_words = self.bus.smc_slave_wram_h;
        let l_words = self.bus.smc_slave_wram_l;
        self.bus.smc_slave_wram_h = [0; 4];
        self.bus.smc_slave_wram_l = [0; 4];
        self.bus.smc_slave_any = false;

        for (wi, mut w) in h_words.into_iter().enumerate() {
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let phys = 0x0600_0000u32 | (((base + tz) << PAGE_SHIFT) as u32);
                self.invalidate_slave_phys_page(phys);
                w &= w - 1;
            }
        }
        for (wi, mut w) in l_words.into_iter().enumerate() {
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let phys = 0x0020_0000u32 | (((base + tz) << PAGE_SHIFT) as u32);
                self.invalidate_slave_phys_page(phys);
                w &= w - 1;
            }
        }
    }

    fn flush_smc_invalidations(&mut self) {
        self.flush_smc_for_master();
        self.flush_smc_for_slave();
    }

    // ---- Dual SH-2 Execution & Bus Event Servicing ----

    fn execute_master_quantum(&mut self, max_cycles: u32) -> u32 {
        self.flush_smc_for_master();
        self.bus.yield_requested = false;
        self.bus.active_writer = BUS_WRITER_MASTER;
        let mut view = MasterBusView(&mut self.bus);

        #[cfg(feature = "native-jit")]
        let ran = if self.use_native_jit {
            self.master_cpu
                .step_with_executor(&mut self.master_native_jit, &mut view, max_cycles)
        } else {
            #[cfg(feature = "wasm-jit")]
            if self.config.use_wasm_jit {
                self.master_cpu
                    .step_with_executor(&mut self.master_wasm_jit, &mut view, max_cycles)
            } else {
                self.master_cpu.step_block(&mut view, max_cycles)
            }
            #[cfg(not(feature = "wasm-jit"))]
            {
                self.master_cpu.step_block(&mut view, max_cycles)
            }
        };

        #[cfg(all(not(feature = "native-jit"), feature = "wasm-jit"))]
        let ran = if self.config.use_wasm_jit {
            self.master_cpu
                .step_with_executor(&mut self.master_wasm_jit, &mut view, max_cycles)
        } else {
            self.master_cpu.step_block(&mut view, max_cycles)
        };

        #[cfg(all(not(feature = "native-jit"), not(feature = "wasm-jit")))]
        let ran = self.master_cpu.step_block(&mut view, max_cycles);

        self.bus.active_writer = BUS_WRITER_EXTERNAL;
        self.service_pending_events(ran);
        ran
    }

    fn execute_slave_quantum(&mut self, max_cycles: u32) -> u32 {
        if !self.slave_enabled || max_cycles == 0 {
            return 0;
        }
        self.flush_smc_for_slave();
        self.bus.yield_requested = false;
        self.bus.active_writer = BUS_WRITER_SLAVE;
        let mut view = SlaveBusView(&mut self.bus);

        #[cfg(feature = "native-jit")]
        let ran = if self.use_native_jit {
            self.slave_cpu
                .step_with_executor(&mut self.slave_native_jit, &mut view, max_cycles)
        } else {
            #[cfg(feature = "wasm-jit")]
            if self.config.use_wasm_jit {
                self.slave_cpu
                    .step_with_executor(&mut self.slave_wasm_jit, &mut view, max_cycles)
            } else {
                self.slave_cpu.step_block(&mut view, max_cycles)
            }
            #[cfg(not(feature = "wasm-jit"))]
            {
                self.slave_cpu.step_block(&mut view, max_cycles)
            }
        };

        #[cfg(all(not(feature = "native-jit"), feature = "wasm-jit"))]
        let ran = if self.config.use_wasm_jit {
            self.slave_cpu
                .step_with_executor(&mut self.slave_wasm_jit, &mut view, max_cycles)
        } else {
            self.slave_cpu.step_block(&mut view, max_cycles)
        };

        #[cfg(all(not(feature = "native-jit"), not(feature = "wasm-jit")))]
        let ran = self.slave_cpu.step_block(&mut view, max_cycles);

        self.bus.active_writer = BUS_WRITER_EXTERNAL;
        self.service_pending_events(0);
        ran
    }

    /// Services `MINIT`/`SINIT` FRT `FTI` pulses, SMPC commands (`SSHON`/`SNDON`/`CKCHG*`/etc.),
    /// Clean-Room HLE BIOS syscalls, SCU Direct/Indirect DMA, and `14.3 MHz` SCU DSP steps!
    fn service_pending_events(&mut self, master_cycles: u32) {
        // 1. Deliver MINIT -> Slave SH-2 FTI & SINIT -> Master SH-2 FTI immediately!
        if self.bus.pending_slave_fti {
            self.bus.pending_slave_fti = false;
            self.slave_cpu.trigger_fti();
        }
        if self.bus.pending_master_fti {
            self.bus.pending_master_fti = false;
            self.master_cpu.trigger_fti();
        }

        // 2. Service Clean-Room HLE BIOS syscalls
        if let Some(syscall_id) = self.bus.pending_hle_syscall.take() {
            handle_hle_syscall(syscall_id, &mut self.master_cpu, &mut self.bus);
            self.flush_smc_invalidations();
        }

        // 3. Service SMPC side-effect events
        if !self.bus.smpc.pending_events.is_empty() {
            let events: Vec<SmpcEvent> = self.bus.smpc.pending_events.drain(..).collect();
            for ev in events {
                match ev {
                    SmpcEvent::SlaveOn => {
                        self.slave_enabled = true;
                        self.slave_cpu.reset();
                        self.slave_cpu.set_slave(true);
                        if self.bus.hle_bios_active {
                            let mailbox_pc =
                                self.bus.read_u32_phys(SATURN_SLAVE_ENTRY_MAILBOX & 0x1FFF_FFFF);
                            let start_pc = if mailbox_pc != 0 {
                                mailbox_pc
                            } else {
                                HLE_SLAVE_IDLE_PC
                            };
                            self.slave_cpu.set_pc(start_pc);
                            self.slave_cpu.set_gpr(15, SATURN_SLAVE_INITIAL_SP);
                            self.slave_cpu.set_vbr(SATURN_SLAVE_VBR);
                            self.slave_cpu.set_sr(0x0000_0000);
                        } else {
                            let mut view = SlaveBusView(&mut self.bus);
                            self.slave_cpu.power_on_reset(&mut view);
                        }
                    }
                    SmpcEvent::SlaveOff => {
                        self.slave_enabled = false;
                        self.slave_cpu.reset();
                        self.slave_cpu.set_slave(true);
                    }
                    SmpcEvent::SoundOn => {
                        self.m68k_enabled = true;
                        self.m68k_cycle_overshoot = 0;
                        let mut m68k_bus = ScspM68kBus {
                            scsp: &mut self.bus.scsp,
                            dirty_scsp_ram: &mut self.bus.dirty_scsp_ram,
                        };
                        self.m68k.reset(&mut m68k_bus);
                    }
                    SmpcEvent::SoundOff => {
                        self.m68k_enabled = false;
                        self.m68k_cycle_overshoot = 0;
                    }
                    SmpcEvent::CdOn | SmpcEvent::CdOff => {}
                    SmpcEvent::SystemReset => {
                        self.reset(ResetKind::Soft);
                        return;
                    }
                    SmpcEvent::ClockChange(spd) => {
                        self.slave_enabled = false;
                        self.m68k_enabled = false;
                        self.bus.smpc.nmi_pending = true;
                        if self.bus.hle_bios_active {
                            self.bus.write_u32_phys(
                                0x0600_0324,
                                u32::from(spd == SaturnClockSpeed::Clk352),
                            );
                            self.master_cpu.cache_mut().associative_purge(0x0600_0324);
                            self.slave_cpu.cache_mut().associative_purge(0x0600_0324);
                        }
                    }
                    SmpcEvent::RequestNmi => {
                        self.bus.smpc.nmi_pending = true;
                    }
                    SmpcEvent::RaiseSmpcIrq => {
                        self.bus.scu.raise_irq(scu_irq::SMPC);
                    }
                }
            }
        }

        // 4. Service SCU DMA + 14.3 MHz SCU DSP (half of SH-2 clock cycles)
        self.dsp_cycle_accum = self.dsp_cycle_accum.saturating_add(master_cycles);
        let dsp_steps = self.dsp_cycle_accum / 2;
        self.dsp_cycle_accum %= 2;
        if self.bus.pending_scu_service || (dsp_steps > 0 && self.bus.scu.dsp.ex) {
            self.bus.service_scu(dsp_steps);
            self.flush_smc_invalidations();
        }

        // 5. Check Sprite Draw End DMA factor
        if (self.bus.scu.ist & scu_irq::SPRITE_DRAW_END) != 0 {
            self.bus.trigger_scu_dma_factor(dma_factor::SPRITE_DRAW_END);
        }
    }

    /// Advances Motorola 68EC000 (`11.2896 MHz` = `256` cycles / `44.1 kHz` sample), Yamaha SCSP,
    /// and Red Book CD-DA streaming for `sh2_cycles` elapsed SH-2 cycles.
    fn step_sound_for_cycles(&mut self, sh2_cycles: u32, record_audio: bool) {
        let cpu_hz = u64::from(self.bus.smpc.clock_speed.cpu_clock_hz());
        self.audio_sample_accum = self
            .audio_sample_accum
            .saturating_add(u64::from(sh2_cycles).saturating_mul(u64::from(SCSP_SAMPLE_RATE_HZ)));
        let samples = (self.audio_sample_accum / cpu_hz) as usize;
        self.audio_sample_accum %= cpu_hz;
        if samples == 0 {
            return;
        }

        let prev_scu_irq = self.bus.scsp.scu_irq_pending();
        for _ in 0..samples {
            // 1. Step Motorola 68EC000 (`256` cycles per 44.1 kHz SCSP sample) when SNDON active.
            if self.m68k_enabled {
                let target = SCSP_M68K_CYCLES_PER_SAMPLE.saturating_sub(self.m68k_cycle_overshoot);
                if target > 0 {
                    let mut m68k_bus = ScspM68kBus {
                        scsp: &mut self.bus.scsp,
                        dirty_scsp_ram: &mut self.bus.dirty_scsp_ram,
                    };
                    let ran = self.m68k.run_cycles(&mut m68k_bus, target);
                    self.m68k_cycle_overshoot = ran.saturating_sub(target);
                } else {
                    self.m68k_cycle_overshoot = self
                        .m68k_cycle_overshoot
                        .saturating_sub(SCSP_M68K_CYCLES_PER_SAMPLE);
                }
            }

            // 2. Feed Red Book CD-DA stereo into SCSP EXTS[0..1].
            if self.bus.cdblock.cdda_playing {
                let (cl, cr) = self.bus.cdblock.step_cdda_sample();
                self.bus.scsp.set_cdda_input(cl, cr);
            } else {
                self.bus.scsp.set_cdda_input(0, 0);
            }

            // 3. Render one 44.1 kHz SCSP stereo sample.
            let (l, r) = self.bus.scsp.step_sample_f32();
            if record_audio {
                self.audio_scratch.push(l);
                self.audio_scratch.push(r);
            }
        }

        // Edge-trigger SCU Sound Request IRQ & DMA factor 5 when SCSP asserts MCIPD & MCIEB.
        let now_scu_irq = self.bus.scsp.scu_irq_pending();
        if now_scu_irq && !prev_scu_irq {
            self.bus.scu.raise_irq(scu_irq::SOUND_REQUEST);
            self.bus.trigger_scu_dma_factor(dma_factor::SOUND_REQ);
        }
    }

    fn flush_audio_frame(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let raw_out = sink.sample_rate_hz();
        let out_rate = f64::from(if raw_out == 0 {
            CANONICAL_SAMPLE_RATE_HZ
        } else {
            raw_out.max(8_000)
        });
        self.resampler
            .set_rates(f64::from(SCSP_SAMPLE_RATE_HZ), out_rate);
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

    /// Applies active Sega Saturn Action Replay & Raw Big-Endian RAM cheats to WRAM-H (`0`) and
    /// WRAM-L (`1`) once per frame, marking dirty & SMC pages cleanly.
    fn apply_active_ram_cheats(&mut self) {
        if !self.cheats.table().has_active_cheats() {
            return;
        }
        let mut dirty_h: Vec<usize> = Vec::new();
        let mut dirty_l: Vec<usize> = Vec::new();
        let mut banks = (&mut self.bus.wram_h, &mut self.bus.wram_l);
        self.cheats.apply_frame_ram_cheats(
            &mut banks,
            |(hi, lo), region_id, addr, width| {
                let ram: &[u8] = match region_id {
                    SATURN_CHEAT_REGION_WRAM_H => hi,
                    SATURN_CHEAT_REGION_WRAM_L => lo,
                    _ => return None,
                };
                let off = (addr & 0x000F_FFFF) as usize;
                let n = width.byte_len();
                if off + n > ram.len() {
                    return None;
                }
                Some(match width {
                    CheatWidth::U8 => u32::from(ram[off]),
                    CheatWidth::U16 => u32::from(u16::from_be_bytes([ram[off], ram[off + 1]])),
                    CheatWidth::U32 => u32::from_be_bytes([
                        ram[off],
                        ram[off + 1],
                        ram[off + 2],
                        ram[off + 3],
                    ]),
                })
            },
            |(hi, lo), region_id, addr, val, width| {
                let (ram, dirty): (&mut [u8], &mut Vec<usize>) = match region_id {
                    SATURN_CHEAT_REGION_WRAM_H => (hi, &mut dirty_h),
                    SATURN_CHEAT_REGION_WRAM_L => (lo, &mut dirty_l),
                    _ => return,
                };
                let off = (addr & 0x000F_FFFF) as usize;
                let n = width.byte_len();
                if off + n > ram.len() {
                    return;
                }
                match width {
                    CheatWidth::U8 => ram[off] = val as u8,
                    CheatWidth::U16 => {
                        let b = (val as u16).to_be_bytes();
                        ram[off] = b[0];
                        ram[off + 1] = b[1];
                    }
                    CheatWidth::U32 => {
                        let b = val.to_be_bytes();
                        ram[off..off + 4].copy_from_slice(&b);
                    }
                }
                dirty.push(off);
            },
        );
        for off in dirty_h {
            self.bus.mark_wram_h_page(off);
        }
        for off in dirty_l {
            self.bus.mark_wram_l_page(off);
        }
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let m_pc = self.master_cpu.pc();
        let s_pc = self.slave_cpu.pc();
        let dsp_pc = u32::from(self.bus.scu.dsp.pc);
        let m68k_pc = self.m68k.pc;
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.kind == BreakpointKind::Execute
                    && ((bp.cpu_id == 0 && bp.addr == m_pc)
                        || (bp.cpu_id == 1 && self.slave_enabled && bp.addr == s_pc)
                        || (bp.cpu_id == 2 && self.bus.scu.dsp.ex && bp.addr == dsp_pc)
                        || (bp.cpu_id == 3 && self.m68k_enabled && bp.addr == m68k_pc))
            })
            .map(|bp| bp.id)
    }

    fn check_mem_breakpoint(&self, addr: u32, is_write: bool) -> Option<u32> {
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id <= 1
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

impl Machine for SaturnMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        if self.effective_is_pal() {
            &SATURN_PAL_DESCRIPTOR
        } else {
            &SATURN_DESCRIPTOR
        }
    }

    fn reset(&mut self, kind: ResetKind) {
        if kind == ResetKind::Hard {
            self.frame_number = 0;
            self.audio_sample_accum = 0;
            self.dsp_cycle_accum = 0;
            self.resampler.reset();
            self.audio_scratch.clear();
        }
        self.slave_enabled = false;
        self.m68k_enabled = false;
        self.m68k_cycle_overshoot = 0;

        self.bus
            .reset(self.config.region, self.detected_region, kind == ResetKind::Hard);
        self.sync_vdp_video_config();

        if !self.bus.hle_bios_active {
            // Optional local BYO `saturn-bios` (512 KiB) mounted: architectural SH-2 cold reset!
            {
                let mut view = MasterBusView(&mut self.bus);
                self.master_cpu.power_on_reset(&mut view);
            }
            self.slave_cpu.reset();
            self.slave_cpu.set_slave(true);
            self.entry_pc = self.master_cpu.pc();
            self.bus.mark_all_dirty();
            self.invalidate_all_cpu_caches();
            return;
        }

        // Clean-Room HLE BIOS boot path (zero proprietary BIOS bytes!).
        let mut entry = SATURN_BOOT_ENTRY_PC;
        match self.media_kind {
            LoadedMediaKind::BuiltInSmoke => {
                let smoke = build_synthetic_smoke_bin();
                if let Ok(pc) = load_flat_bin(&smoke, &mut self.bus.wram_h) {
                    entry = pc;
                }
                self.detected_region = None;
                self.bus.backup_cart.set_disc_cart_hint(None);
            }
            LoadedMediaKind::Elf => {
                if let Some(ref bytes) = self.user_program_bytes {
                    if let Ok(pc) =
                        load_elf_sh2(bytes, &mut self.bus.wram_h, &mut self.bus.wram_l)
                    {
                        entry = pc;
                    }
                }
            }
            LoadedMediaKind::FlatBin => {
                if let Some(ref bytes) = self.user_program_bytes {
                    if let Ok(pc) = load_flat_bin(bytes, &mut self.bus.wram_h) {
                        entry = pc;
                    }
                }
            }
            LoadedMediaKind::Disc => {
                if let Ok(disc) = self.bus.cdblock.tray.active_disc_mut() {
                    if let Ok(res) =
                        load_disc_boot_binary(disc, &mut self.bus.wram_h, &mut self.bus.wram_l)
                    {
                        entry = res.entry_pc;
                        self.detected_region = res.detected_region;
                        self.media_fingerprint = res.fingerprint;
                        self.bus.backup_cart.set_disc_cart_hint(res.cart_hint);
                    }
                }
            }
        }

        self.entry_pc = entry;
        self.bus.smpc.area_code = self.config.region.smpc_area_code(self.detected_region);
        self.bus.vdp.set_pal(self.effective_is_pal());
        install_hle_bios_boot_env(&mut self.master_cpu, &mut self.slave_cpu, &mut self.bus, entry);
        self.bus.mark_all_dirty();
        self.invalidate_all_cpu_caches();
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.apply_active_ram_cheats();
        self.bus.smpc.update_input(ctx.input);
        self.sync_vdp_video_config();
        self.audio_scratch.clear();

        let is_pal = self.effective_is_pal();
        self.bus.smpc.rtc.tick_frame(is_pal);
        self.bus.cdblock.step_data_frame(is_pal);

        let total_lines = if is_pal {
            SATURN_PAL_SCANLINES
        } else {
            SATURN_NTSC_SCANLINES
        };
        let frame_cycles = self.bus.smpc.clock_speed.cycles_per_frame(is_pal);
        let base_cycles_per_line = frame_cycles / u32::from(total_lines);
        let extra_cycles = frame_cycles % u32::from(total_lines);

        let mut total_cycles = 0u64;
        let mut total_instrs = 0u64;

        for line in 0..total_lines {
            let prev_vblank = self.bus.vdp.vdp2.in_vblank;
            let entered_vblank = self.bus.vdp.step_scanline();
            let now_vblank = self.bus.vdp.vdp2.in_vblank;
            let vcnt = self.bus.vdp.vdp2.vcnt;

            // VDP1 auto-draw on VBlank swap (PTMR = 2) can also raise SPRITE_DRAW_END!
            if self.bus.vdp.vdp1.take_draw_end_irq() {
                self.bus.scu.raise_irq(scu_irq::SPRITE_DRAW_END);
                self.bus.dirty_vdp1_fb.mark_all_dirty();
                self.bus.trigger_scu_dma_factor(dma_factor::SPRITE_DRAW_END);
            }

            // VBlank-In & VBlank-Out SCU IRQs + DMA factors
            if entered_vblank {
                self.bus.scu.raise_irq(scu_irq::VBLANK_IN);
                self.bus.trigger_scu_dma_factor(dma_factor::VBLANK_IN);
            } else if prev_vblank && !now_vblank {
                self.bus.scu.raise_irq(scu_irq::VBLANK_OUT);
                self.bus.trigger_scu_dma_factor(dma_factor::VBLANK_OUT);
            }

            // HBlank-In SCU IRQ + DMA factor (active display scanlines)
            if !now_vblank {
                self.bus.scu.raise_irq(scu_irq::HBLANK_IN);
                self.bus.trigger_scu_dma_factor(dma_factor::HBLANK_IN);
            }

            // SCU Timer 0 (scanline compare) & Timer 1 (dot compare)
            let (t0_fired, t1_fired) = self.bus.scu.on_scanline(vcnt);
            if t0_fired {
                self.bus.trigger_scu_dma_factor(dma_factor::TIMER_0);
            }
            if t1_fired {
                self.bus.trigger_scu_dma_factor(dma_factor::TIMER_1);
            }

            let line_budget = base_cycles_per_line + u32::from(line < extra_cycles as u16);
            let mut line_ran = 0u32;

            while line_ran < line_budget {
                let left = line_budget - line_ran;
                let quantum = if self.slave_enabled {
                    left.min(DUAL_SH2_QUANTUM_CYCLES)
                } else if self.master_cpu.sleeping() {
                    left
                } else {
                    left.min(MASTER_ONLY_QUANTUM_CYCLES)
                };

                let m_ran = self.execute_master_quantum(quantum).max(1);
                let s_ran = if self.slave_enabled {
                    self.execute_slave_quantum(m_ran)
                } else {
                    0
                };
                self.step_sound_for_cycles(m_ran, true);

                total_cycles = total_cycles.saturating_add(u64::from(m_ran));
                total_instrs = total_instrs.saturating_add(u64::from(m_ran) + u64::from(s_ran));
                line_ran = line_ran.saturating_add(m_ran);
            }
        }

        // Present SW VDP2+VDP1 composite (`display_id = 0`) and emit locked `WGP1`
        // `ShaderPipelineId::SaturnVdp1` (`6`, Pass 0 Virtual RTT `rt=1` -> Pass 1 `rt=0`)!
        let mut gpu_command_bytes = 0u32;
        if ctx.present_video {
            self.bus.vdp.render_to_sink(ctx.video);
            if let Some(gpu_buf) = ctx.gpu_commands.as_deref_mut() {
                self.bus
                    .vdp
                    .emit_gpu_commands(gpu_buf, ShaderPipelineId::SaturnVdp1);
                self.last_gpu_cmd_count = gpu_buf.command_count();
                self.last_gpu_cmd_bytes = if gpu_buf.is_empty() {
                    0
                } else {
                    gpu_buf.len() as u32
                };
                gpu_command_bytes = self.last_gpu_cmd_bytes;
            } else {
                self.last_gpu_cmd_count = 0;
                self.last_gpu_cmd_bytes = 0;
            }
        } else {
            self.last_gpu_cmd_count = 0;
            self.last_gpu_cmd_bytes = 0;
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
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.smpc.update_input(ctx.input);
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
                let rem = (max_cycles - cycles).clamp(1, DUAL_SH2_QUANTUM_CYCLES);
                let ran = self.execute_master_quantum(rem).max(1);
                if self.slave_enabled {
                    let _ = self.execute_slave_quantum(ran);
                }
                self.step_sound_for_cycles(ran, false);
                cycles = cycles.saturating_add(ran);
                instrs = instrs.saturating_add(ran);
            } else {
                self.flush_smc_invalidations();
                self.bus.last_mem_access = None;
                let ran = {
                    let mut view = MasterBusView(&mut self.bus);
                    self.master_cpu.step(&mut view).max(1)
                };
                self.service_pending_events(ran);
                if self.slave_enabled {
                    let mut view = SlaveBusView(&mut self.bus);
                    let _ = self.slave_cpu.step(&mut view);
                }
                self.step_sound_for_cycles(ran, false);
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
        self.bus.smpc.update_input(ctx.input);
        self.flush_smc_invalidations();

        if let Some(p) = probe {
            let snap = {
                let view = MasterBusView(&mut self.bus);
                self.master_cpu.trace_snapshot(&view)
            };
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

        let ran = {
            let mut view = MasterBusView(&mut self.bus);
            self.master_cpu.step(&mut view).max(1)
        };
        self.service_pending_events(ran);
        if self.slave_enabled {
            let mut view = SlaveBusView(&mut self.bus);
            let _ = self.slave_cpu.step(&mut view);
        }
        self.step_sound_for_cycles(ran, false);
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
                    self.bus.cdblock.eject_disc();
                    self.media_kind = LoadedMediaKind::Elf;
                    self.user_program_bytes = Some(bytes);
                    self.media_fingerprint = fingerprint;
                    self.detected_region = None;
                    self.reset(ResetKind::Hard);
                    Ok(())
                }
                AutoDetectedMedia::FlatBin { bytes, fingerprint } => {
                    self.bus.cdblock.eject_disc();
                    self.media_kind = LoadedMediaKind::FlatBin;
                    self.user_program_bytes = Some(bytes);
                    self.media_fingerprint = fingerprint;
                    self.detected_region = None;
                    self.reset(ResetKind::Hard);
                    Ok(())
                }
            },
            media_slots::BUP_INTERNAL => {
                if !storage.is_empty() {
                    let raw = storage.read_all()?;
                    self.bus.backup_cart.load_internal_bup(&raw);
                }
                self.bup_internal_storage = Some(storage);
                Ok(())
            }
            media_slots::BUP_CART => {
                if !storage.is_empty() {
                    let raw = storage.read_all()?;
                    self.bus.backup_cart.load_cart_bup(&raw);
                } else {
                    self.bus.backup_cart.cart_bup_mounted = true;
                    self.bus.backup_cart.apply_slot_resolution();
                }
                self.bup_cart_storage = Some(storage);
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::DISC => {
                let _ = self.flush_persistent_storage();
                self.bus.cdblock.eject_disc();
                self.user_program_bytes = None;
                self.media_kind = LoadedMediaKind::BuiltInSmoke;
                self.media_fingerprint = sha256(&build_synthetic_smoke_bin());
                self.detected_region = None;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::BUP_INTERNAL => {
                let _ = self.flush_persistent_storage();
                self.bup_internal_storage = None;
                Ok(())
            }
            media_slots::BUP_CART => {
                let _ = self.flush_persistent_storage();
                self.bup_cart_storage = None;
                self.bus.backup_cart.cart_bup_mounted = false;
                self.bus.backup_cart.apply_slot_resolution();
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, bytes: Vec<u8>) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::BIOS) {
            if bytes.len() != SATURN_BIOS_BYTES {
                return Err(CoreError::InvalidMedia(format!(
                    "Saturn saturn-bios must be exactly {SATURN_BIOS_BYTES} bytes (got {})",
                    bytes.len()
                )));
            }
            self.bus.mount_byo_bios(bytes);
            self.reset(ResetKind::Hard);
            Ok(())
        } else {
            Err(CoreError::InvalidMedia(format!(
                "unknown Saturn firmware slot '{slot_id}'"
            )))
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // 1. MAIN_RAM: raw zero-serde contiguous slices for `RewindBuffer`'s `SparseDirtyXorLz4`:
        //    [WRAM-H (1 MiB) | WRAM-L (1 MiB) | VDP1 VRAM (512 KiB) | VDP1 FB0 (256 KiB) |
        //     VDP1 FB1 (256 KiB) | VDP2 VRAM (512 KiB) | SCSP RAM (512 KiB) | Ext Cart RAM]
        writer.write_section_slices(
            "MAIN_RAM",
            1,
            &[
                &self.bus.wram_h,
                &self.bus.wram_l,
                &self.bus.vdp.vdp1.vram,
                &self.bus.vdp.vdp1.fb[0],
                &self.bus.vdp.vdp1.fb[1],
                &self.bus.vdp.vdp2.vram,
                &self.bus.scsp.sound_ram,
                &self.bus.backup_cart.ext_ram,
            ],
        )?;

        // 2. CPU_SH2: pure guest-only Master + Slave SH-2 architectural states (zero JIT caches)
        writer.write_section_serde("CPU_MSH2", 1, self.master_cpu.state())?;
        writer.write_section_serde("CPU_SSH2", 1, self.slave_cpu.state())?;

        // 3. VDP: guest-only VDP1 + VDP2 registers/CRAM/counters (without VRAM/FB bulk arrays)
        let vdp_snap = VdpStateSnapshot {
            vdp1_draw_fb_idx: self.bus.vdp.vdp1.draw_fb_idx,
            vdp1_regs: self.bus.vdp.vdp1.regs.clone(),
            vdp1_sys_clip: self.bus.vdp.vdp1.sys_clip,
            vdp1_user_clip: self.bus.vdp.vdp1.user_clip,
            vdp1_local_coord: self.bus.vdp.vdp1.local_coord,
            vdp1_draw_end_irq: self.bus.vdp.vdp1.draw_end_irq,
            vdp1_frames_drawn: self.bus.vdp.vdp1.frames_drawn,
            vdp1_cpu_fb_read_requested: self.bus.vdp.vdp1.cpu_fb_read_requested,
            vdp1_captured_draw: self.bus.vdp.vdp1.captured_draw.clone(),
            vdp1_captured_display: self.bus.vdp.vdp1.captured_display.clone(),
            vdp1_has_swapped_capture: self.bus.vdp.vdp1.has_swapped_capture,
            vdp2_cram: self.bus.vdp.vdp2.cram.clone(),
            vdp2_regs: self.bus.vdp.vdp2.regs.clone(),
            vdp2_is_pal: self.bus.vdp.vdp2.is_pal,
            vdp2_vcnt: self.bus.vdp.vdp2.vcnt,
            vdp2_hcnt: self.bus.vdp.vdp2.hcnt,
            vdp2_in_vblank: self.bus.vdp.vdp2.in_vblank,
            vdp2_in_hblank: self.bus.vdp.vdp2.in_hblank,
            vdp2_odd_field: self.bus.vdp.vdp2.odd_field,
            vdp2_cram_epoch: self.bus.vdp.vdp2.cram_epoch,
            video_cfg: self.bus.vdp.video_cfg,
        };
        writer.write_section_serde("VDP", 1, &vdp_snap)?;

        // 4. SCSP_68K: guest-only 68EC000 + SCSP 32 slots + 128-step DSP + timers/INTC/MIDI
        let scsp_snap = ScspSoundSnapshot {
            m68k: self.m68k.save_state(),
            m68k_enabled: self.m68k_enabled,
            m68k_cycle_overshoot: self.m68k_cycle_overshoot,
            slots: self.bus.scsp.slots.to_vec(),
            sous: self.bus.scsp.sous.to_vec(),
            sous_ptr: self.bus.scsp.sous_ptr,
            dsp: self.bus.scsp.dsp.clone(),
            intc: self.bus.scsp.intc.clone(),
            mvol: self.bus.scsp.mvol,
            dac18b: self.bus.scsp.dac18b,
            mem4mb: self.bus.scsp.mem4mb,
            mslc: self.bus.scsp.mslc,
            dmea: self.bus.scsp.dmea,
            drga: self.bus.scsp.drga,
            dtlg: self.bus.scsp.dtlg,
            dgate: self.bus.scsp.dgate,
            ddir: self.bus.scsp.ddir,
            midi_in: self.bus.scsp.midi_in,
            midi_out: self.bus.scsp.midi_out,
            total_samples: self.bus.scsp.total_samples,
        };
        writer.write_section_serde("SCSP_68K", 1, &scsp_snap)?;

        // 5. PERIPH: SCU + SCU DSP + SMPC + CD Block + Internal/Cart Backup RAM + HLE BIOS
        let periph = self.bus.peripherals_snapshot();
        writer.write_section_serde("PERIPH", 1, &periph)?;

        // 6. SCHED: config, detected_region, slave_enabled, frame_number, audio/DSP accum, resampler
        let sched = SaturnSchedulerState {
            config: self.config,
            detected_region: self.detected_region,
            slave_enabled: self.slave_enabled,
            entry_pc: self.entry_pc,
            frame_number: self.frame_number,
            audio_sample_accum: self.audio_sample_accum,
            dsp_cycle_accum: self.dsp_cycle_accum,
            media_fingerprint: self.media_fingerprint,
            resampler: self.resampler.snapshot(),
        };
        writer.write_section_serde("SCHED", 1, &sched)?;

        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Saturn, SATURN_SCHEMA_VERSION)?;

        // Decode and validate ALL sections atomically BEFORE mutating `self`.
        let (ram_ver, ram_bytes) = reader.read_section_bytes("MAIN_RAM")?;
        if ram_ver != 1 || ram_bytes.len() < SATURN_BASE_DIRTY_RAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid Saturn MAIN_RAM section (ver={ram_ver}, len={})",
                ram_bytes.len()
            )));
        }
        let ext_ram_len = ram_bytes.len() - SATURN_BASE_DIRTY_RAM_BYTES;
        if ext_ram_len != 0 && ext_ram_len != 1024 * 1024 && ext_ram_len != 4 * 1024 * 1024 {
            return Err(CoreError::InvalidState(format!(
                "invalid Saturn Extended Cart RAM length ({ext_ram_len})"
            )));
        }

        let m_state: Sh2State = reader.read_section_exact_version("CPU_MSH2", 1)?;
        let s_state: Sh2State = reader.read_section_exact_version("CPU_SSH2", 1)?;
        let vdp_snap: VdpStateSnapshot = reader.read_section_exact_version("VDP", 1)?;
        let scsp_snap: ScspSoundSnapshot = reader.read_section_exact_version("SCSP_68K", 1)?;
        if scsp_snap.slots.len() != SCSP_SLOT_COUNT || scsp_snap.sous.len() != SCSP_SOUS_SIZE {
            return Err(CoreError::InvalidState(String::from(
                "invalid Saturn SCSP slot or SOUS length",
            )));
        }
        let periph: SaturnPeripheralsSnapshot = reader.read_section_exact_version("PERIPH", 1)?;
        let sched: SaturnSchedulerState = reader.read_section_exact_version("SCHED", 1)?;

        // Commit validated snapshot atomically.
        let mut cursor = 0usize;
        self.bus
            .wram_h
            .copy_from_slice(&ram_bytes[cursor..cursor + SATURN_WRAM_H_BYTES]);
        cursor += SATURN_WRAM_H_BYTES;
        self.bus
            .wram_l
            .copy_from_slice(&ram_bytes[cursor..cursor + SATURN_WRAM_L_BYTES]);
        cursor += SATURN_WRAM_L_BYTES;
        self.bus
            .vdp
            .vdp1
            .vram
            .copy_from_slice(&ram_bytes[cursor..cursor + VDP1_VRAM_BYTES]);
        cursor += VDP1_VRAM_BYTES;
        self.bus
            .vdp
            .vdp1
            .fb[0]
            .copy_from_slice(&ram_bytes[cursor..cursor + VDP1_FB_BYTES]);
        cursor += VDP1_FB_BYTES;
        self.bus
            .vdp
            .vdp1
            .fb[1]
            .copy_from_slice(&ram_bytes[cursor..cursor + VDP1_FB_BYTES]);
        cursor += VDP1_FB_BYTES;
        self.bus
            .vdp
            .vdp2
            .vram
            .copy_from_slice(&ram_bytes[cursor..cursor + VDP2_VRAM_BYTES]);
        cursor += VDP2_VRAM_BYTES;
        self.bus
            .scsp
            .sound_ram
            .copy_from_slice(&ram_bytes[cursor..cursor + SCSP_RAM_BYTES]);
        cursor += SCSP_RAM_BYTES;
        self.bus.backup_cart.ext_ram = ram_bytes[cursor..cursor + ext_ram_len].to_vec();

        self.master_cpu.load_state(m_state);
        self.slave_cpu.load_state(s_state);
        self.invalidate_all_cpu_caches();

        self.bus.vdp.vdp1.draw_fb_idx = vdp_snap.vdp1_draw_fb_idx;
        self.bus.vdp.vdp1.regs = vdp_snap.vdp1_regs;
        self.bus.vdp.vdp1.sys_clip = vdp_snap.vdp1_sys_clip;
        self.bus.vdp.vdp1.user_clip = vdp_snap.vdp1_user_clip;
        self.bus.vdp.vdp1.local_coord = vdp_snap.vdp1_local_coord;
        self.bus.vdp.vdp1.draw_end_irq = vdp_snap.vdp1_draw_end_irq;
        self.bus.vdp.vdp1.frames_drawn = vdp_snap.vdp1_frames_drawn;
        self.bus.vdp.vdp1.cpu_fb_read_requested = vdp_snap.vdp1_cpu_fb_read_requested;
        self.bus.vdp.vdp1.captured_draw = vdp_snap.vdp1_captured_draw;
        self.bus.vdp.vdp1.captured_display = vdp_snap.vdp1_captured_display;
        self.bus.vdp.vdp1.has_swapped_capture = vdp_snap.vdp1_has_swapped_capture;
        self.bus.vdp.vdp2.cram = vdp_snap.vdp2_cram;
        self.bus.vdp.vdp2.regs = vdp_snap.vdp2_regs;
        self.bus.vdp.vdp2.is_pal = vdp_snap.vdp2_is_pal;
        self.bus.vdp.vdp2.vcnt = vdp_snap.vdp2_vcnt;
        self.bus.vdp.vdp2.hcnt = vdp_snap.vdp2_hcnt;
        self.bus.vdp.vdp2.in_vblank = vdp_snap.vdp2_in_vblank;
        self.bus.vdp.vdp2.in_hblank = vdp_snap.vdp2_in_hblank;
        self.bus.vdp.vdp2.odd_field = vdp_snap.vdp2_odd_field;
        self.bus.vdp.vdp2.cram_epoch = vdp_snap.vdp2_cram_epoch;
        self.bus.vdp.video_cfg = vdp_snap.video_cfg;
        self.bus.vdp.post_load_restore();

        self.m68k.load_state(&scsp_snap.m68k);
        self.m68k_enabled = scsp_snap.m68k_enabled;
        self.m68k_cycle_overshoot = scsp_snap.m68k_cycle_overshoot;
        for (dst, src) in self.bus.scsp.slots.iter_mut().zip(scsp_snap.slots) {
            *dst = src;
        }
        self.bus.scsp.sous.copy_from_slice(&scsp_snap.sous);
        self.bus.scsp.sous_ptr = scsp_snap.sous_ptr;
        self.bus.scsp.dsp = scsp_snap.dsp;
        self.bus.scsp.intc = scsp_snap.intc;
        self.bus.scsp.mvol = scsp_snap.mvol;
        self.bus.scsp.dac18b = scsp_snap.dac18b;
        self.bus.scsp.mem4mb = scsp_snap.mem4mb;
        self.bus.scsp.mslc = scsp_snap.mslc;
        self.bus.scsp.dmea = scsp_snap.dmea;
        self.bus.scsp.drga = scsp_snap.drga;
        self.bus.scsp.dtlg = scsp_snap.dtlg;
        self.bus.scsp.dgate = scsp_snap.dgate;
        self.bus.scsp.ddir = scsp_snap.ddir;
        self.bus.scsp.midi_in = scsp_snap.midi_in;
        self.bus.scsp.midi_out = scsp_snap.midi_out;
        self.bus.scsp.total_samples = scsp_snap.total_samples;
        self.bus.scsp.post_load_restore();

        self.bus.restore_peripherals(periph);

        let keep_wasm_jit = self.config.use_wasm_jit;
        self.config = sched.config;
        self.config.use_wasm_jit = keep_wasm_jit;
        self.sync_vdp_video_config();

        self.detected_region = sched.detected_region;
        self.slave_enabled = sched.slave_enabled;
        self.entry_pc = sched.entry_pc;
        self.frame_number = sched.frame_number;
        self.audio_sample_accum = sched.audio_sample_accum;
        self.dsp_cycle_accum = sched.dsp_cycle_accum;
        self.media_fingerprint = sched.media_fingerprint;
        self.resampler.restore(&sched.resampler);
        self.audio_scratch.clear();
        self.bus.mark_all_dirty();
        self.bus.smc_master_wram_h = [0; 4];
        self.bus.smc_master_wram_l = [0; 4];
        self.bus.smc_master_any = false;
        self.bus.smc_slave_wram_h = [0; 4];
        self.bus.smc_slave_wram_l = [0; 4];
        self.bus.smc_slave_any = false;
        self.bus.active_writer = BUS_WRITER_EXTERNAL;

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
        if self.bus.backup_cart.internal_dirty {
            if let Some(store) = self.bup_internal_storage.as_mut() {
                if store.is_writable() {
                    let data = &self.bus.backup_cart.internal_bup;
                    let n = data.len().min(SATURN_BUP_INT_BYTES);
                    let _ = store.write_at(0, &data[..n])?;
                    store.flush()?;
                }
            }
            self.bus.backup_cart.internal_dirty = false;
        }
        if self.bus.backup_cart.cart_bup_dirty {
            if let Some(store) = self.bup_cart_storage.as_mut() {
                if store.is_writable() && !self.bus.backup_cart.cart_bup.is_empty() {
                    let data = &self.bus.backup_cart.cart_bup;
                    let _ = store.write_at(0, data)?;
                    store.flush()?;
                }
            }
            self.bus.backup_cart.cart_bup_dirty = false;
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

fn cue_track_basename(name: &str) -> &str {
    name.rsplit(['/', '\\']).next().unwrap_or(name).trim()
}
