// SPDX-License-Identifier: MIT
//! Complete clean-room Fujitsu FM Towns system engine (`FmTownsMachine`, `SystemId::FmTowns = 24`)
//! implementing [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`].
//!
//! - Profiles: `FmTowns16` (16 MHz 2–6 MiB), `FmTowns20` (20 MHz 2–10 MiB), `FmTowns33`
//!   (33 MHz + 80387 x87 FPU 2–32 MiB).
//! - Static-dispatch 3-stage CPU execution (zero `dyn` in hot loops):
//!   - Stage 1: [`DecodedBlockCache`]
//!   - Stage 2A (`jit-wasm`, opt-in, defaults to `use_wasm_jit = false`): `WasmJitExecutor`
//!   - Stage 2B (`native-jit`, opt-in): Cranelift `NativeJitExecutor`
//! - Full 32-bit physical `$8000_0000+` VRAM / Sprite / Kanji ROM / RF5C68 / CMOS windows,
//!   Dual-Layer Towns CRTC + 1024-Sprite engine, YM2612 + RF5C68 + CD-DA + PIT 48 kHz DRC audio,
//!   CDC CD-ROM + Dual uPD765A FDD + CoW `WCOV` SCSI HDD + 8 KiB CMOS RAM.
//! - Deterministic `WMLT` SaveState (`FMTOWNS_SCHEMA_VERSION = 1`), Dirty-Page Rewind,
//!   `FmTownsCheatDecoder` Region 0 Main RAM cheats, and clean-room HLE Towns BIOS + optional
//!   local BYO firmware (`fmtowns-sys`, `fmtowns-dos`, `fmtowns-f20`, `fmtowns-fnt`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatKind, CheatTable, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, InterlaceField, Machine, PixelFormat,
    ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
#[cfg(feature = "native-jit")]
use wasmulator_cpu_x86::NativeJitExecutor;
#[cfg(feature = "jit-wasm")]
use wasmulator_cpu_x86::WasmJitExecutor;
use wasmulator_cpu_x86::{seg, BlockExecutor, DecodedBlockCache, X86Bus, X86Snapshot, X86State};
use wasmulator_runtime::{sha256, FMTOWNS_CHEAT_REGION_RAM};

use crate::audio::FmTownsAudioState;
use crate::bus::{
    FmTownsBus, FmTownsBusState, DIRTY_PAGE_WORDS, RAM_CHUNK_BYTES, RAM_TOUCHED_WORDS,
};
use crate::chipset::irq;
use crate::cow::CowOverlayStats;
use crate::hle_bios::init_hle_bios_and_boot;
use crate::profile::{
    firmware_ids, firmware_sizes, media_slots, FmTownsConfig, FmTownsProfile, FmTownsScanlineMode,
    FMTOWNS_CMOS_BYTES, FMTOWNS_DESCRIPTOR, FMTOWNS_DESCRIPTOR_16, FMTOWNS_DESCRIPTOR_20,
};
use crate::smoke_rom::FmTownsSmokeScenario;
use crate::storage::FmTownsStorageState;
use crate::video::{FmTownsVideoState, SPRITE_RAM_BYTES, VRAM_BYTES};

/// Current `WMLT` SaveState schema version for `SystemId::FmTowns` (`24`).
pub const FMTOWNS_SCHEMA_VERSION: u16 = 1;

/// Serializable scheduler & configuration SaveState section (`"SCHEDULER"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct FmTownsSchedulerState {
    config: FmTownsConfig,
    frame_number: u64,
    media_fingerprints: [[u8; 32]; 5],
}

/// Complete clean-room Fujitsu FM Towns system engine implementing [`Machine`].
pub struct FmTownsMachine {
    pub(crate) config: FmTownsConfig,
    pub(crate) cpu: X86State,
    pub(crate) stage1: DecodedBlockCache,
    #[cfg(feature = "jit-wasm")]
    pub(crate) wasm_jit: WasmJitExecutor,
    #[cfg(feature = "native-jit")]
    pub(crate) native_jit: NativeJitExecutor,
    #[cfg(feature = "native-jit")]
    use_native_jit: bool,
    pub(crate) bus: FmTownsBus,
    override_scenario: Option<FmTownsSmokeScenario>,
    media_fingerprints: [[u8; 32]; 5],
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for FmTownsMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl FmTownsMachine {
    /// Creates a new default FM Towns machine (`FmTowns33`, 16 MiB RAM, `off` scanlines,
    /// `use_wasm_jit = false`).
    pub fn new() -> Self {
        Self::with_config(FmTownsConfig::default())
    }

    /// Creates a new FM Towns machine for browser Web Workers (`WasmulatorFmTowns`,
    /// strictly defaulting `use_wasm_jit = false`).
    pub fn new_for_wasm() -> Self {
        Self::with_config(FmTownsConfig::default())
    }

    /// Creates an `FmTowns16` machine (`16 MHz 386DX`, `4 MiB` RAM, `use_wasm_jit = false`).
    pub fn fmtowns16() -> Self {
        Self::with_config(FmTownsConfig::for_profile(FmTownsProfile::FmTowns16))
    }

    /// Creates an `FmTowns20` machine (`20 MHz 386DX`, `8 MiB` RAM, `use_wasm_jit = false`).
    pub fn fmtowns20() -> Self {
        Self::with_config(FmTownsConfig::for_profile(FmTownsProfile::FmTowns20))
    }

    /// Creates an `FmTowns33` machine (`33 MHz 386DX + 80387 x87`, `16 MiB` RAM, `use_wasm_jit = false`).
    pub fn fmtowns33() -> Self {
        Self::with_config(FmTownsConfig::for_profile(FmTownsProfile::FmTowns33))
    }

    /// Creates an `FmTowns33` machine with Stage 2B Cranelift native JIT enabled.
    #[cfg(feature = "native-jit")]
    pub fn new_with_native_jit() -> Self {
        let mut m = Self::new();
        m.set_native_jit_enabled(true);
        m
    }

    /// Creates a new FM Towns machine with explicit [`FmTownsConfig`].
    pub fn with_config(config: FmTownsConfig) -> Self {
        let cfg = config.normalized();
        let cpu = X86State::new(cfg.profile.cpu_model());
        #[cfg(feature = "jit-wasm")]
        let mut wasm_jit = WasmJitExecutor::new();
        #[cfg(feature = "jit-wasm")]
        wasm_jit.set_enabled(cfg.use_wasm_jit);
        #[cfg(feature = "native-jit")]
        let mut native_jit = NativeJitExecutor::new();
        #[cfg(feature = "native-jit")]
        native_jit.set_enabled(false);

        let mut machine = Self {
            config: cfg,
            cpu,
            stage1: DecodedBlockCache::new(),
            #[cfg(feature = "jit-wasm")]
            wasm_jit,
            #[cfg(feature = "native-jit")]
            native_jit,
            #[cfg(feature = "native-jit")]
            use_native_jit: false,
            bus: FmTownsBus::new(cfg),
            override_scenario: None,
            media_fingerprints: [[0u8; 32]; 5],
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    /// Creates a new FM Towns machine preconfigured to boot a specific synthetic smoke scenario.
    pub fn with_smoke_scenario(config: FmTownsConfig, scenario: FmTownsSmokeScenario) -> Self {
        let mut m = Self::with_config(config);
        m.override_scenario = Some(scenario);
        m.reset(ResetKind::Hard);
        m
    }

    /// Selects a synthetic smoke scenario and performs a clean hard reset.
    pub fn load_smoke_scenario(&mut self, scenario: FmTownsSmokeScenario) {
        self.override_scenario = Some(scenario);
        self.reset(ResetKind::Hard);
    }

    #[inline]
    pub const fn config(&self) -> FmTownsConfig {
        self.config
    }

    #[inline]
    pub const fn cpu_state(&self) -> &X86State {
        &self.cpu
    }

    #[inline]
    pub fn cpu_state_mut(&mut self) -> &mut X86State {
        &mut self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &FmTownsBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut FmTownsBus {
        &mut self.bus
    }

    /// Recommended adaptive Dirty-Page XOR+lz4 rewind stride (`4..=8`) for active RAM size.
    #[inline]
    pub const fn recommended_rewind_stride(&self) -> u8 {
        self.config.recommended_rewind_stride()
    }

    /// Atomically applies [`FmTownsConfig`]. Returns `true` if rewind history should be cleared
    /// (i.e., `profile` or `ram_mb` changed).
    pub fn set_config(&mut self, config: FmTownsConfig) -> bool {
        let next = config.normalized();
        let hw_changed = self.config.profile != next.profile || self.config.ram_mb != next.ram_mb;
        let scanlines_changed = self.config.scanline_mode != next.scanline_mode;

        self.config = next;
        self.set_use_wasm_jit(next.use_wasm_jit);
        self.bus.reconfigure(next);

        if hw_changed {
            self.reset(ResetKind::Hard);
        } else if scanlines_changed {
            self.bus.video.render_frame();
        }
        hw_changed
    }

    /// Sets hardware profile and RAM size in MiB (clamped to profile limits).
    /// Returns `true` if hardware configuration changed (rewind should clear).
    pub fn set_profile(&mut self, profile: FmTownsProfile, ram_mb: u8) -> bool {
        let next = FmTownsConfig {
            profile,
            ram_mb: profile.clamp_ram_mb(ram_mb),
            ..self.config
        };
        self.set_config(next)
    }

    /// Sets RAM size in MiB (clamped to active profile's valid bounds).
    pub fn set_ram_mb(&mut self, ram_mb: u8) -> bool {
        self.set_profile(self.config.profile, ram_mb)
    }

    /// Sets optional CRT scanline mode (`"off"`, `"15khz"`, `"31khz"`) without resetting.
    pub fn set_scanline_mode(&mut self, mode: FmTownsScanlineMode) {
        if self.config.scanline_mode != mode {
            self.config.scanline_mode = mode;
            self.bus.video.scanline_mode = mode;
            self.bus.video.render_frame();
        }
    }

    /// Enables or disables opt-in Stage 2A `jit-wasm` execution (default `false`).
    /// Does not disable Stage 2B Cranelift `use_native_jit` on native hosts (`WH-13a`).
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        #[cfg(feature = "jit-wasm")]
        {
            self.config.use_wasm_jit = enabled;
            self.wasm_jit.set_enabled(enabled);
            if enabled {
                self.wasm_jit.invalidate_all();
            }
            self.stage1.invalidate_all();
        }
        #[cfg(not(feature = "jit-wasm"))]
        {
            let _ = enabled;
            self.config.use_wasm_jit = false;
        }
    }

    #[inline]
    pub const fn use_wasm_jit(&self) -> bool {
        self.config.use_wasm_jit
    }

    /// Enables or disables Stage 2B Cranelift native JIT execution (CLI/native builds).
    #[cfg(feature = "native-jit")]
    pub fn set_native_jit_enabled(&mut self, enabled: bool) {
        self.use_native_jit = enabled;
        self.native_jit.set_enabled(enabled);
        self.invalidate_all_executors();
    }

    /// Returns whether Stage 2B Cranelift native JIT is enabled.
    #[cfg(feature = "native-jit")]
    #[inline]
    pub const fn native_jit_enabled(&self) -> bool {
        self.use_native_jit
    }

    /// Borrows the Stage 2B Cranelift [`NativeJitExecutor`] for host telemetry inspection.
    #[cfg(feature = "native-jit")]
    #[inline]
    pub const fn native_jit(&self) -> &NativeJitExecutor {
        &self.native_jit
    }

    /// Toggles debug video layer visibility (`Page 0`, `Page 1`, `1024 Sprites`).
    pub fn set_layer_visibility(&mut self, page0: bool, page1: bool, sprites: bool) {
        self.bus.video.show_page0 = page0;
        self.bus.video.show_page1 = page1;
        self.bus.video.show_sprites = sprites;
        self.bus.video.render_frame();
    }

    /// Unmounts an optional local BYO firmware slot (`fmtowns-sys`, `fmtowns-dos`, `fmtowns-f20`,
    /// `fmtowns-fnt`), seamlessly reverting to clean-room HLE Towns BIOS & embedded `jis-font`.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        match slot_id {
            firmware_ids::SYS => {
                self.bus.byo_sys = None;
                self.invalidate_all_executors();
                Ok(())
            }
            firmware_ids::DOS => {
                self.bus.byo_dos = None;
                Ok(())
            }
            firmware_ids::F20 => {
                self.bus.video.byo_f20 = None;
                Ok(())
            }
            firmware_ids::FNT => {
                self.bus.video.byo_fnt = None;
                Ok(())
            }
            other => Err(CoreError::InvalidState(format!(
                "unknown FM Towns firmware slot '{other}'"
            ))),
        }
    }

    // ---- Media Persistence, CoW SCSI HDD Overlay, CUE Staging & Telemetry ----

    /// Returns `true` when media slot `slot_id` (`1=FDD0`, `2=FDD1`, `3=HDD0`, `4=CMOS`) has unflushed writes.
    pub fn media_slot_dirty(&self, slot_id: u8) -> bool {
        match slot_id {
            media_slots::FDD0 | media_slots::FDD1 | media_slots::HDD0 => {
                self.bus.storage.is_slot_dirty(slot_id)
            }
            media_slots::CMOS => self.bus.chipset.cmos_dirty,
            _ => false,
        }
    }

    /// Exports persistent bytes for slot `1` (FDD0), `2` (FDD1), `3` (HDD0 `WCOV` overlay),
    /// or `4` (8 KiB CMOS RAM).
    pub fn export_media_bytes(&mut self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::FDD0 => self.bus.storage.export_fdd_bytes(0),
            media_slots::FDD1 => self.bus.storage.export_fdd_bytes(1),
            media_slots::HDD0 => self.bus.storage.scsi.export_overlay(),
            media_slots::CMOS => self.bus.chipset.cmos_ram.clone(),
            _ => Vec::new(),
        }
    }

    /// Imports sparse `WCOV` Copy-on-Write overlay bytes onto SCSI HDD slot `3`
    /// (empty slice cleanly resets overlay to 0 dirty blocks).
    pub fn import_cow_overlay(
        &mut self,
        slot_id: u8,
        overlay_bytes: &[u8],
    ) -> Result<(), CoreError> {
        if slot_id != media_slots::HDD0 {
            return Err(CoreError::InvalidSlot(slot_id));
        }
        self.bus
            .storage
            .scsi
            .import_overlay(overlay_bytes)
            .map_err(CoreError::Storage)
    }

    /// Exports sparse `WCOV` Copy-on-Write overlay bytes for SCSI HDD slot `3`.
    pub fn export_cow_overlay(&self, slot_id: u8) -> Vec<u8> {
        if slot_id == media_slots::HDD0 {
            self.bus.storage.scsi.export_overlay()
        } else {
            Vec::new()
        }
    }

    /// Returns SCSI HDD CoW overlay telemetry struct.
    pub fn cow_stats(&self) -> CowOverlayStats {
        self.bus.storage.scsi.cow_stats()
    }

    /// Returns locked camelCase JSON CoW SCSI HDD telemetry (`#12`):
    /// `{"mounted":bool,"dirtyBlocks":u32,"totalOverlayBytes":u64,"baseSizeBytes":u64}`.
    pub fn cow_stats_json(&self) -> String {
        self.bus.storage.scsi.cow_stats().to_json_string()
    }

    /// Returns locked camelCase JSON JIT telemetry (`#12`, `WH-13b`):
    /// `{"enabled":bool,"blocksCompiled":u64,"blocksExecuted":u64,"smcInvalidations":u64,"bailouts":u64}`.
    pub fn jit_stats_json(&self) -> String {
        #[cfg(feature = "native-jit")]
        if self.use_native_jit {
            let ns = self.native_jit.stats();
            return format!(
                "{{\"enabled\":true,\"blocksCompiled\":{},\"blocksExecuted\":{},\"smcInvalidations\":{},\"bailouts\":{}}}",
                ns.native_cache.blocks_compiled,
                ns.jit_hits,
                ns.native_cache.smc_invalidations,
                ns.native_cache.bailouts
            );
        }
        #[cfg(feature = "jit-wasm")]
        {
            let st = self.wasm_jit.jit_stats();
            format!(
                "{{\"enabled\":{},\"blocksCompiled\":{},\"blocksExecuted\":{},\"smcInvalidations\":{},\"bailouts\":{}}}",
                self.wasm_jit.enabled(),
                st.blocks_compiled,
                st.blocks_executed,
                st.smc_invalidations,
                st.bailouts
            )
        }
        #[cfg(not(feature = "jit-wasm"))]
        {
            String::from(
                "{\"enabled\":false,\"blocksCompiled\":0,\"blocksExecuted\":0,\"smcInvalidations\":0,\"bailouts\":0}",
            )
        }
    }

    /// Stages a companion `.cue` track file (`name`, `bytes`) prior to [`Self::load_cue_manifest`]
    /// or [`Self::swap_cue_manifest`].
    pub fn mount_cue_track(&mut self, name: String, bytes: Vec<u8>) {
        self.bus.storage.cdc.stage_cue_track(name, bytes);
    }

    /// Parses a `.cue` manifest using previously staged track files and mounts it into CD-ROM slot `0`.
    pub fn load_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        self.bus.storage.cdc.load_cue_manifest(cue_text)?;
        if let Ok(disc) = self.bus.storage.cdc.tray.active_disc() {
            self.media_fingerprints[usize::from(media_slots::CDROM)] = disc.disc_fingerprint();
        }
        Ok(())
    }

    /// Parses a `.cue` manifest using previously staged track files and hot-swaps CD-ROM slot `0`
    /// without resetting CPU or guest RAM (`WH-05`).
    pub fn swap_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        self.bus.storage.cdc.swap_cue_manifest(cue_text)?;
        if let Ok(disc) = self.bus.storage.cdc.tray.active_disc() {
            self.media_fingerprints[usize::from(media_slots::CDROM)] = disc.disc_fingerprint();
        }
        Ok(())
    }

    /// Hot-swaps a CD-ROM image in slot `0` without wiping RAM.
    pub fn swap_disc(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let fp = Self::fingerprint_storage(storage.as_mut());
        self.bus.storage.cdc.swap_storage(storage)?;
        self.media_fingerprints[usize::from(media_slots::CDROM)] = fp;
        Ok(())
    }

    // ---- Internal Execution & Cache Coherency Helpers ----

    #[inline]
    pub(crate) fn invalidate_all_executors(&mut self) {
        self.stage1.invalidate_all();
        #[cfg(feature = "jit-wasm")]
        self.wasm_jit.invalidate_all();
        #[cfg(feature = "native-jit")]
        self.native_jit.invalidate_all();
    }

    #[inline]
    fn invalidate_page_executors(&mut self, phys_addr: u32) {
        self.stage1.invalidate_page(phys_addr);
        #[cfg(feature = "jit-wasm")]
        self.wasm_jit.invalidate_page(phys_addr);
        #[cfg(feature = "native-jit")]
        self.native_jit.invalidate_page(phys_addr);
    }

    #[inline]
    fn sync_dma_smc(&mut self) {
        if self.bus.dma_smc_dirty {
            self.bus.dma_smc_dirty = false;
            if self.bus.smc_dirty_all {
                self.bus.smc_dirty_all = false;
                self.bus.smc_dirty_range = None;
                self.cpu.mark_smc_all();
            } else if let Some((start, end)) = self.bus.smc_dirty_range.take() {
                let len = end.saturating_sub(start).max(1);
                self.cpu.mark_smc_range(start, len);
            } else {
                self.cpu.mark_smc_all();
            }
        }
        if self.cpu.has_dirty_pages() {
            if self.cpu.dirty_overflow {
                self.invalidate_all_executors();
            } else {
                let count = usize::from(self.cpu.dirty_page_count);
                for i in 0..count {
                    let page = self.cpu.dirty_pages[i];
                    self.invalidate_page_executors(page);
                }
            }
            self.cpu.clear_dirty_pages();
        }
    }

    /// Executes `max_cycles` through the active static-dispatch CPU backend (zero `dyn`).
    #[inline]
    fn execute_cpu_block(&mut self, max_cycles: u32) -> u32 {
        self.sync_dma_smc();
        #[cfg(feature = "native-jit")]
        if self.use_native_jit {
            return self
                .native_jit
                .execute_block(&mut self.cpu, &mut self.bus, max_cycles);
        }
        #[cfg(feature = "jit-wasm")]
        if self.config.use_wasm_jit {
            return self
                .wasm_jit
                .execute_block(&mut self.cpu, &mut self.bus, max_cycles);
        }
        self.stage1
            .execute_block(&mut self.cpu, &mut self.bus, max_cycles)
    }

    /// Executes `target_cycles` while honoring mid-slice `X86Bus::should_yield` returns for
    /// DMA/HLE SMC invalidation, soft resets, and on-demand timer/HSYNC catch-up (`FMT-02`, `FMT-04`).
    fn execute_cpu_slice(&mut self, target_cycles: u32) -> u32 {
        if target_cycles == 0 {
            return 0;
        }
        let mut elapsed = 0u32;
        let mut zero_iters = 0u32;
        while elapsed < target_cycles {
            let rem = target_cycles - elapsed;
            let ran = self.execute_cpu_block(rem);
            self.bus.time_sync_yield = false;
            elapsed = elapsed.saturating_add(ran);
            self.sync_dma_smc();
            if ran > 0 {
                self.bus.step_devices(ran);
                zero_iters = 0;
            } else {
                zero_iters += 1;
                if zero_iters > 64 {
                    break;
                }
            }
            self.handle_soft_reset_if_pending();
        }
        elapsed
    }

    fn handle_soft_reset_if_pending(&mut self) {
        if !self.bus.chipset.soft_reset_requested {
            return;
        }
        self.bus.chipset.soft_reset_requested = false;
        self.cpu.reset();
        self.invalidate_all_executors();
        if self.bus.byo_sys.is_none() {
            init_hle_bios_and_boot(&mut self.cpu, &mut self.bus, self.override_scenario);
            self.sync_dma_smc();
        }
    }

    fn fingerprint_storage(storage: &mut dyn BlockStorage) -> [u8; 32] {
        let total = storage.len();
        if total <= 2 * 1024 * 1024 {
            if let Ok(all) = storage.read_all() {
                return sha256(&all);
            }
        }
        let mut sample = Vec::with_capacity(8 + 65_536);
        sample.extend_from_slice(&total.to_le_bytes());
        let head = (total.min(32_768)) as usize;
        let mut buf = vec![0u8; head];
        if storage.read_exact_at(0, &mut buf).is_ok() {
            sample.extend_from_slice(&buf);
        }
        if total > 65_536 {
            let mut tail = vec![0u8; 32_768];
            if storage.read_exact_at(total - 32_768, &mut tail).is_ok() {
                sample.extend_from_slice(&tail);
            }
        }
        sha256(&sample)
    }

    fn present_current_framebuffer(&self, ctx: &mut FrameContext<'_>) {
        let width = self.bus.video.active_width;
        let height = self.bus.video.active_height;
        let active_bytes = (width as usize) * (height as usize) * 4;
        if let Some(surf) = ctx
            .video
            .surface_mut(0, width, height, PixelFormat::Rgba8888)
        {
            let copy_len = active_bytes.min(surf.pixels.len());
            surf.pixels[..copy_len].copy_from_slice(&self.bus.video.framebuffer[..copy_len]);
        }
        ctx.video.present(
            0,
            width,
            height,
            PixelFormat::Rgba8888,
            InterlaceField::Progressive,
        );
    }
}

impl Machine for FmTownsMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        match self.config.profile {
            FmTownsProfile::FmTowns16 => &FMTOWNS_DESCRIPTOR_16,
            FmTownsProfile::FmTowns20 => &FMTOWNS_DESCRIPTOR_20,
            FmTownsProfile::FmTowns33 => &FMTOWNS_DESCRIPTOR,
        }
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = matches!(kind, ResetKind::Hard);
        self.cpu = X86State::new(self.config.profile.cpu_model());
        self.cpu.reset();
        self.bus.reset(hard);
        self.frame_number = 0;

        if self.bus.byo_sys.is_none() {
            init_hle_bios_and_boot(&mut self.cpu, &mut self.bus, self.override_scenario);
        }
        self.invalidate_all_executors();
        self.bus.dma_smc_dirty = false;
        self.bus.smc_dirty_all = false;
        self.bus.smc_dirty_range = None;
        self.bus.time_sync_yield = false;
        self.cpu.clear_dirty_pages();
        self.bus.video.render_frame();
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        // 1. Apply 128-byte InputFrame (16×8 JIS/Intl keyboard, 2P 6-btn Towns Pads, 2-btn Bus Mouse)
        if self
            .bus
            .chipset
            .kbd
            .apply_matrix(ctx.input.keyboard_matrix, ctx.input.keyboard_layout)
        {
            self.bus.chipset.pic.raise_irq(irq::KEYBOARD);
        } else {
            self.bus.chipset.pic.lower_irq(irq::KEYBOARD);
        }
        self.bus.chipset.gameport.apply_input(ctx.input);

        // 2. Execute 1 video frame with per-scanline stepping (`525` lines 31 kHz / `262` lines 15 kHz),
        //    Active + HBlank sub-slices (cycle-accurate `hsync_active`), per-scanline latching/rendering
        //    for mid-frame raster splits, unclamped VBlank line-compare IRQs, and >15 kHz YM2612/PIT IRQ
        //    precision (`FMT-04`, `FMT-02`).
        let total_budget = self.config.profile.cycles_per_frame();
        let total_lines = self.bus.video.total_scanlines().max(1);
        let latched_dims = (self.bus.video.active_width, self.bus.video.active_height);

        let mut frame_cycles_run = 0u32;
        for line in 0..total_lines {
            let line_start =
                ((u64::from(line) * u64::from(total_budget)) / u64::from(total_lines)) as u32;
            let line_end =
                ((u64::from(line + 1) * u64::from(total_budget)) / u64::from(total_lines)) as u32;
            let line_budget = line_end.saturating_sub(line_start).max(1);
            let active_end = line_start + ((line_budget * 4) / 5).max(1);

            if self.bus.video.begin_scanline(line, line_budget) {
                self.bus.chipset.pic.raise_irq(irq::VSYNC);
            }

            // Phase A: Active display (~80% of scanline, hsync_active = false)
            let active_target = active_end.saturating_sub(frame_cycles_run);
            if active_target > 0 {
                let ran = self.execute_cpu_slice(active_target);
                frame_cycles_run = frame_cycles_run.saturating_add(ran);
            }

            // Latch & render this visible scanline at end of Active display (mid-frame raster splits!)
            if ctx.present_video && line < self.bus.video.active_height {
                self.bus.video.render_scanline(line as usize);
            }

            // Phase B: HBlank / HSYNC (~20% of scanline, hsync_active = true)
            let hblank_target = line_end.saturating_sub(frame_cycles_run);
            if hblank_target > 0 {
                let ran = self.execute_cpu_slice(hblank_target);
                frame_cycles_run = frame_cycles_run.saturating_add(ran);
            }
        }

        // 3. Advance deterministic frame counter & OKI MSM58321 calendar clock (60 fps)
        self.frame_number = self.frame_number.wrapping_add(1);
        self.bus.chipset.rtc.tick_frame(60);

        // 4. Present dual-layer CRTC + 1024-Sprite RGBA8888 output
        if ctx.present_video {
            // If CRTC dimensions changed mid-frame, do one full clean render at the new dimensions
            if (self.bus.video.active_width, self.bus.video.active_height) != latched_dims {
                self.bus.video.render_frame();
            }
            self.present_current_framebuffer(ctx);
        }

        // 5. Flush 48 kHz 16-tap+ SIMD Sinc DRC audio
        let audio_frames = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);

        Ok(FrameStats {
            cycles_executed: u64::from(frame_cycles_run),
            instructions_executed: u64::from(frame_cycles_run) / 4,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty: self.bus.storage.any_dirty() || self.bus.chipset.cmos_dirty,
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        if cycles == 0 {
            if ctx.present_video {
                self.present_current_framebuffer(ctx);
            }
            return Ok(StepStats {
                cycles_executed: 0,
                instructions_executed: 0,
                frame_completed: false,
                hit_breakpoint: None,
            });
        }
        let executed = self.execute_cpu_slice(cycles);
        Ok(StepStats {
            cycles_executed: executed,
            instructions_executed: (executed / 4).max(1),
            frame_completed: false,
            hit_breakpoint: None,
        })
    }

    fn step_instruction(
        &mut self,
        _ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        self.sync_dma_smc();
        let pc_before = self.cpu.effective_eip();
        let lin_pc = self.cpu.segs[seg::CS].base.wrapping_add(pc_before);
        let phys_pc = self
            .cpu
            .translate_linear_peek(&self.bus, lin_pc)
            .unwrap_or(lin_pc);
        let opcode = self.bus.peek8(phys_pc);

        let res = self.cpu.step_one_budgeted(&mut self.bus, u32::MAX);
        self.bus.time_sync_yield = false;
        self.sync_dma_smc();
        self.bus.step_devices(res.cycles);
        self.handle_soft_reset_if_pending();

        if let Some(p) = probe {
            let s = &self.cpu;
            let mut regs = [0u32; 16];
            regs[..8].copy_from_slice(&s.gpr);
            regs[8] = u32::from(s.segs[seg::CS].selector);
            regs[9] = u32::from(s.segs[seg::DS].selector);
            regs[10] = u32::from(s.segs[seg::ES].selector);
            regs[11] = u32::from(s.segs[seg::SS].selector);
            regs[12] = s.cr0;
            regs[13] = s.cr3;
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: s.cycles,
                pc: pc_before,
                opcode: u32::from(opcode),
                regs,
                flags: s.eflags,
            });
        }

        let cur_eip = self.cpu.effective_eip();
        let hit_bp = self
            .breakpoints
            .iter()
            .find(|bp| bp.enabled && bp.kind == BreakpointKind::Execute && bp.addr == cur_eip)
            .map(|bp| bp.id);

        Ok(StepStats {
            cycles_executed: res.cycles,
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
        let fp = Self::fingerprint_storage(storage.as_mut());
        match slot_id {
            media_slots::CDROM => {
                self.bus.storage.cdc.mount_storage(storage)?;
                self.media_fingerprints[0] = fp;
                Ok(())
            }
            media_slots::FDD0 => {
                self.bus.storage.mount_fdd(0, storage)?;
                self.media_fingerprints[1] = fp;
                Ok(())
            }
            media_slots::FDD1 => {
                self.bus.storage.mount_fdd(1, storage)?;
                self.media_fingerprints[2] = fp;
                Ok(())
            }
            media_slots::HDD0 => {
                self.bus.storage.scsi.mount_hdd(storage)?;
                self.media_fingerprints[3] = fp;
                Ok(())
            }
            media_slots::CMOS => {
                let bytes = storage.read_all()?;
                if bytes.is_empty() || bytes.len() > FMTOWNS_CMOS_BYTES * 2 {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid FM Towns CMOS save size {} bytes (expected {} bytes)",
                        bytes.len(),
                        FMTOWNS_CMOS_BYTES
                    )));
                }
                self.bus.chipset.load_cmos_bytes(&bytes);
                self.media_fingerprints[4] = fp;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CDROM => {
                self.bus.storage.cdc.eject();
                self.media_fingerprints[0] = [0u8; 32];
                Ok(())
            }
            media_slots::FDD0 => {
                self.bus.storage.eject_fdd(0);
                self.media_fingerprints[1] = [0u8; 32];
                Ok(())
            }
            media_slots::FDD1 => {
                self.bus.storage.eject_fdd(1);
                self.media_fingerprints[2] = [0u8; 32];
                Ok(())
            }
            media_slots::HDD0 => {
                self.bus.storage.scsi.eject_hdd();
                self.media_fingerprints[3] = [0u8; 32];
                Ok(())
            }
            media_slots::CMOS => {
                crate::chipset::FmTownsChipset::init_default_cmos(
                    &mut self.bus.chipset.cmos_ram,
                    self.config.profile,
                );
                self.bus.chipset.cmos_dirty = false;
                self.media_fingerprints[4] = [0u8; 32];
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        let len = data.len();
        match slot_id {
            firmware_ids::SYS => {
                if len != firmware_sizes::SYS_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected {} bytes)",
                        firmware_sizes::SYS_BYTES
                    )));
                }
                self.bus.byo_sys = Some(data);
                self.invalidate_all_executors();
                Ok(())
            }
            firmware_ids::DOS => {
                if len != firmware_sizes::DOS_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected {} bytes)",
                        firmware_sizes::DOS_BYTES
                    )));
                }
                self.bus.byo_dos = Some(data);
                Ok(())
            }
            firmware_ids::F20 => {
                if len != firmware_sizes::F20_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected {} bytes)",
                        firmware_sizes::F20_BYTES
                    )));
                }
                self.bus.video.byo_f20 = Some(data);
                Ok(())
            }
            firmware_ids::FNT => {
                if len != firmware_sizes::FNT_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected {} bytes)",
                        firmware_sizes::FNT_BYTES
                    )));
                }
                self.bus.video.byo_fnt = Some(data);
                Ok(())
            }
            other => Err(CoreError::InvalidState(format!(
                "unknown FM Towns firmware slot '{other}'"
            ))),
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        let cpu_snap = self.cpu.snapshot();
        writer.write_section_serde("CPU_X86", 1, &cpu_snap)?;

        // Sparse Main+Extended RAM: serialize only touched 64 KiB chunks (keeps SaveState <= 50 ms!)
        let mut touched_count = 0usize;
        for &w in &self.bus.ram_touched {
            touched_count += w.count_ones() as usize;
        }
        if touched_count == 0 {
            writer.write_section_bytes("MAIN_RAM", 1, &[])?;
        } else {
            let max_chunks = self.bus.ram.len() / RAM_CHUNK_BYTES;
            let mut packed = Vec::with_capacity(touched_count * RAM_CHUNK_BYTES);
            for chunk in 0..max_chunks {
                let word = chunk >> 6;
                if word < RAM_TOUCHED_WORDS
                    && (self.bus.ram_touched[word] & (1u64 << (chunk & 63))) != 0
                {
                    let start = chunk * RAM_CHUNK_BYTES;
                    packed.extend_from_slice(&self.bus.ram[start..start + RAM_CHUNK_BYTES]);
                }
            }
            writer.write_section_bytes("MAIN_RAM", 1, &packed)?;
        }

        if self.bus.vram_touched {
            writer.write_section_bytes("VRAM", 1, &self.bus.video.vram)?;
        } else {
            writer.write_section_bytes("VRAM", 1, &[])?;
        }

        if self.bus.sprite_ram_touched {
            writer.write_section_bytes("SPRITE_RAM", 1, &self.bus.video.sprite_ram)?;
        } else {
            writer.write_section_bytes("SPRITE_RAM", 1, &[])?;
        }

        writer.write_section_serde("VIDEO", 1, &self.bus.video.save_state())?;
        writer.write_section_serde("AUDIO", 1, &self.bus.audio.save_state())?;
        writer.write_section_serde("STORAGE", 1, &self.bus.storage.save_state())?;
        writer.write_section_serde("BUS", 1, &self.bus.save_bus_state())?;

        let sched = FmTownsSchedulerState {
            config: self.config,
            frame_number: self.frame_number,
            media_fingerprints: self.media_fingerprints,
        };
        writer.write_section_serde("SCHEDULER", 1, &sched)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::FmTowns, FMTOWNS_SCHEMA_VERSION)?;

        let cpu_snap: X86Snapshot = reader.read_section_exact_version("CPU_X86", 1)?;

        let (v_ram, b_ram) = reader.read_section_bytes("MAIN_RAM")?;
        let (v_vr, b_vr) = reader.read_section_bytes("VRAM")?;
        let (v_sp, b_sp) = reader.read_section_bytes("SPRITE_RAM")?;
        if v_ram != 1
            || v_vr != 1
            || (!b_vr.is_empty() && b_vr.len() != VRAM_BYTES)
            || v_sp != 1
            || (!b_sp.is_empty() && b_sp.len() != SPRITE_RAM_BYTES)
        {
            return Err(CoreError::InvalidState(String::from(
                "invalid FM Towns RAM/VRAM/SPRITE_RAM savestate section",
            )));
        }

        let video_sec: FmTownsVideoState = reader.read_section_exact_version("VIDEO", 1)?;
        let audio_sec: FmTownsAudioState = reader.read_section_exact_version("AUDIO", 1)?;
        let storage_sec: FmTownsStorageState = reader.read_section_exact_version("STORAGE", 1)?;
        let bus_sec: FmTownsBusState = reader.read_section_exact_version("BUS", 1)?;
        let sched_sec: FmTownsSchedulerState = reader.read_section_exact_version("SCHEDULER", 1)?;

        // Validate exact sparse MAIN_RAM length before mutating live machine state (`FMT-21`)
        let normalized_cfg = sched_sec.config.normalized();
        let expected_max_chunks = normalized_cfg.ram_bytes() / RAM_CHUNK_BYTES;
        let mut expected_touched_chunks = 0usize;
        for chunk in 0..expected_max_chunks {
            let word = chunk >> 6;
            if word < RAM_TOUCHED_WORDS
                && word < bus_sec.ram_touched.len()
                && (bus_sec.ram_touched[word] & (1u64 << (chunk & 63))) != 0
            {
                expected_touched_chunks += 1;
            }
        }
        let expected_touched_bytes = expected_touched_chunks * RAM_CHUNK_BYTES;
        if b_ram.len() != expected_touched_bytes {
            return Err(CoreError::InvalidState(format!(
                "invalid FM Towns MAIN_RAM savestate size: got {} bytes, expected {} bytes for {} touched chunks",
                b_ram.len(),
                expected_touched_bytes,
                expected_touched_chunks
            )));
        }

        // Commit restored guest state atomically (preserving host JIT preference cleanly)
        let host_wasm_jit = self.config.use_wasm_jit;
        let restored_cfg = FmTownsConfig {
            use_wasm_jit: host_wasm_jit,
            ..normalized_cfg
        };
        self.config = restored_cfg;
        self.bus.reconfigure(restored_cfg);
        self.cpu.restore(&cpu_snap);
        self.frame_number = sched_sec.frame_number;
        self.media_fingerprints = sched_sec.media_fingerprints;

        self.bus.load_bus_state(&bus_sec);

        // Unpack sparse 64 KiB Main RAM chunks
        self.bus.ram.fill(0);
        let max_chunks = self.bus.ram.len() / RAM_CHUNK_BYTES;
        let mut cursor = 0usize;
        for chunk in 0..max_chunks {
            let word = chunk >> 6;
            if word < RAM_TOUCHED_WORDS
                && (self.bus.ram_touched[word] & (1u64 << (chunk & 63))) != 0
            {
                let start = chunk * RAM_CHUNK_BYTES;
                self.bus.ram[start..start + RAM_CHUNK_BYTES]
                    .copy_from_slice(&b_ram[cursor..cursor + RAM_CHUNK_BYTES]);
                cursor += RAM_CHUNK_BYTES;
            }
        }

        if b_vr.is_empty() {
            self.bus.video.vram.fill(0);
        } else {
            self.bus.video.vram.copy_from_slice(b_vr);
        }
        if b_sp.is_empty() {
            self.bus.video.sprite_ram.fill(0);
        } else {
            self.bus.video.sprite_ram.copy_from_slice(b_sp);
        }

        self.bus.video.load_state(&video_sec);
        self.bus.audio.load_state(&audio_sec);
        self.bus.storage.load_state(&storage_sec)?;
        self.bus.dirty_pages = [u64::MAX; DIRTY_PAGE_WORDS];
        self.bus.dma_smc_dirty = false;
        self.bus.smc_dirty_all = false;
        self.bus.smc_dirty_range = None;
        self.bus.time_sync_yield = false;
        self.cpu.clear_dirty_pages();
        self.invalidate_all_executors();

        // Immediately re-render framebuffer so Rewind & paused loads show exact pixels!
        self.bus.video.render_frame();
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.take_dirty_pages(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        let mut modified = false;
        for entry in cheats.active_ram_cheats() {
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            {
                if region_id != FMTOWNS_CHEAT_REGION_RAM {
                    continue;
                }
                let byte_len = width.byte_len();
                let val_bytes = value.to_le_bytes();
                let cmp_bytes = compare.map(u32::to_le_bytes);

                // Compare-guard check across the full width before writing
                if let Some(cb) = cmp_bytes {
                    let mut matched = true;
                    for (i, &expected) in cb.iter().enumerate().take(byte_len) {
                        let target = addr.wrapping_add(i as u32) as usize;
                        if target >= self.bus.ram.len() || self.bus.ram[target] != expected {
                            matched = false;
                            break;
                        }
                    }
                    if !matched {
                        continue;
                    }
                }

                for (i, &vb) in val_bytes.iter().take(byte_len).enumerate() {
                    let paddr = addr.wrapping_add(i as u32);
                    let target = paddr as usize;
                    if target < self.bus.ram.len() {
                        self.bus.write_ram_byte(paddr, vb);
                        modified = true;
                    }
                }
            }
        }
        if modified {
            self.invalidate_all_executors();
        }
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus.storage.flush_all()?;
        self.bus.chipset.cmos_dirty = false;
        Ok(())
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        let mut buf = [0u8; 32 * 5];
        for (i, fp) in self.media_fingerprints.iter().enumerate() {
            buf[i * 32..(i + 1) * 32].copy_from_slice(fp);
        }
        sha256(&buf)
    }
}
