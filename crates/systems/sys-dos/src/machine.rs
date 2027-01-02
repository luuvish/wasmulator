// SPDX-License-Identifier: MIT
//! Complete clean-room IBM PC / MS-DOS system engine (`DosMachine`, `SystemId::Dos = 23`)
//! implementing [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`].
//!
//! - Hardware profiles: `PcXt8086` (8086 @ 4.77 MHz, 640 KiB), `PcAt286` (80286 @ 12 MHz, 1–4 MiB),
//!   and `Pc386Dx` (80386DX @ 33 MHz + 80387 x87 FPU, 1–64 MiB).
//! - Zero-`dyn` static-dispatch 3-stage x86 execution:
//!   - Stage 1 [`DecodedBlockCache`] (default everywhere)
//!   - Stage 2A `WasmJitExecutor` (`jit-wasm`, opt-in defaulting `use_wasm_jit = false`)
//!   - Stage 2B Cranelift `NativeJitExecutor` (`native-jit`, opt-in for native CLI/host).
//! - Full clean-room HLE PC BIOS & DOS Kernel (`INT 10h/13h/15h/16h/1Ah/21h/33h` + EMS 4.0 /
//!   XMS 3.0 / DPMI 0.9 / MSCDEX) + optional local BYO `"dos-bios"` / `"dos-vgabios"`.
//! - Sparse `WMLT` SaveState (`<= 50 ms`), adaptive 4 KiB Dirty-Page Rewind, `DosCheatDecoder`
//!   Region 0 Main RAM cheats, and sparse `WCOV` v1 CoW IDE HDD overlay.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatKind, CheatTable, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, InterlaceField, Machine,
    MemoryBlockStorage, PixelFormat, ResetKind, SaveStateReader, SaveStateWriter, StepStats,
    SystemDescriptor, SystemId,
};
#[cfg(feature = "native-jit")]
use wasmulator_cpu_x86::NativeJitExecutor;
#[cfg(feature = "jit-wasm")]
use wasmulator_cpu_x86::WasmJitExecutor;
use wasmulator_cpu_x86::{
    seg, BlockExecutor, DecodedBlockCache, SegmentReg, X86Bus, X86Snapshot, X86State,
};
use wasmulator_runtime::{sha256, DOS_CHEAT_REGION_RAM};

use crate::audio::DosAudioState;
use crate::bus::{
    DosBus, DosBusState, DIRTY_PAGE_WORDS, DPMI_SCRATCH_BYTES, EXT_RAM_CHUNK_BYTES,
    EXT_RAM_TOUCHED_WORDS,
};
use crate::chipset::irq;
use crate::cow::CowOverlayStats;
use crate::hle_bios::{init_hle_bios_and_boot, sync_kbd_fifo_to_bda};
use crate::hle_dos::load_dos_executable;
use crate::profile::{
    firmware_ids, firmware_sizes, media_slots, DosConfig, DosProfile, DOS_CONV_RAM_BYTES,
    DOS_DESCRIPTOR, DOS_DESCRIPTOR_60, DOS_DESCRIPTOR_AT, DOS_DESCRIPTOR_AT_60, DOS_DESCRIPTOR_XT,
};
use crate::smoke_rom::{
    build_synthetic_smoke_cdrom_cue_and_bin, build_synthetic_smoke_fdd_image,
    build_synthetic_smoke_hdd_image, SmokeCase,
};
use crate::storage::DosStorageState;
use crate::video::{DosVideoState, DOS_VRAM_BYTES, VRAM_CHUNK_BYTES};

/// Current `WMLT` SaveState schema version for `SystemId::Dos` (`23`).
pub const DOS_SCHEMA_VERSION: u16 = 1;

/// Serializable scheduler & configuration SaveState section (`"SCHED"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct DosSchedulerState {
    config: DosConfig,
    frame_number: u64,
    built_in_smoke_active: bool,
    active_smoke_case: Option<u8>,
}

/// Complete IBM PC / MS-DOS system engine implementing [`Machine`] and [`DebugInspector`].
pub struct DosMachine {
    pub(crate) config: DosConfig,
    pub(crate) cpu_state: X86State,
    pub(crate) stage1: DecodedBlockCache,
    #[cfg(feature = "jit-wasm")]
    pub(crate) wasm_jit: WasmJitExecutor,
    #[cfg(feature = "native-jit")]
    pub(crate) native_jit: NativeJitExecutor,
    #[cfg(feature = "native-jit")]
    use_native_jit: bool,
    pub(crate) bus: DosBus,
    media_fingerprints: [[u8; 32]; 5],
    built_in_smoke_active: bool,
    active_smoke_case: Option<SmokeCase>,
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for DosMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl DosMachine {
    /// Creates a new IBM PC 386DX MS-DOS machine (`16 MiB` RAM, `use_wasm_jit = false`),
    /// preloaded with the built-in clean-room synthetic smoke until user media is mounted.
    pub fn new() -> Self {
        Self::with_config(DosConfig::default())
    }

    /// Creates a new DOS machine configured for browser Web Workers (`WasmulatorDos`).
    pub fn new_for_wasm() -> Self {
        Self::with_config(DosConfig::default())
    }

    /// Creates a new DOS machine for a specific [`DosProfile`].
    pub fn with_profile(profile: DosProfile) -> Self {
        Self::with_config(DosConfig::for_profile(profile))
    }

    /// Convenience constructor for IBM PC/XT 8086 (`1 MiB`, `640 KiB` Conv RAM).
    pub fn pcxt8086() -> Self {
        Self::with_config(DosConfig::pcxt8086())
    }

    /// Convenience constructor for IBM PC/AT 80286 (`4 MiB` RAM).
    pub fn pcat286() -> Self {
        Self::with_config(DosConfig::pcat286())
    }

    /// Convenience constructor for IBM PC 386DX (`16 MiB` RAM).
    pub fn pc386dx() -> Self {
        Self::with_config(DosConfig::pc386dx())
    }

    /// Creates a new DOS machine preloaded with one of the 5 clean-room synthetic smoke cases.
    pub fn with_smoke_case(case: SmokeCase) -> Self {
        let mut m = Self::with_config(case.recommended_config());
        m.load_smoke_case(case);
        m
    }

    /// Creates a new DOS machine with Stage 2B Cranelift native JIT enabled.
    #[cfg(feature = "native-jit")]
    pub fn new_with_native_jit() -> Self {
        let mut m = Self::with_config(DosConfig::default());
        m.set_native_jit_enabled(true);
        m
    }

    /// Creates a new DOS machine with explicit [`DosConfig`].
    pub fn with_config(config: DosConfig) -> Self {
        let cfg = config.normalized();
        #[cfg(feature = "jit-wasm")]
        let mut wasm_jit = WasmJitExecutor::new();
        #[cfg(feature = "jit-wasm")]
        wasm_jit.set_enabled(cfg.use_wasm_jit);

        let mut machine = Self {
            config: cfg,
            cpu_state: X86State::new(cfg.profile.cpu_model()),
            stage1: DecodedBlockCache::new(),
            #[cfg(feature = "jit-wasm")]
            wasm_jit,
            #[cfg(feature = "native-jit")]
            native_jit: NativeJitExecutor::new(),
            #[cfg(feature = "native-jit")]
            use_native_jit: false,
            bus: DosBus::new(cfg),
            media_fingerprints: [[0u8; 32]; 5],
            built_in_smoke_active: true,
            active_smoke_case: None,
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    #[inline]
    pub const fn config(&self) -> DosConfig {
        self.config
    }

    #[inline]
    pub const fn cpu_state(&self) -> &X86State {
        &self.cpu_state
    }

    #[inline]
    pub fn cpu_state_mut(&mut self) -> &mut X86State {
        &mut self.cpu_state
    }

    #[inline]
    pub const fn bus(&self) -> &DosBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut DosBus {
        &mut self.bus
    }

    /// Invalidates all Stage 1 / Stage 2A / Stage 2B compiled block caches.
    pub fn invalidate_all_caches(&mut self) {
        self.stage1.invalidate_all();
        #[cfg(feature = "jit-wasm")]
        self.wasm_jit.invalidate_all();
        #[cfg(feature = "native-jit")]
        self.native_jit.invalidate_all();
    }

    /// Invalidates the 4 KiB physical page containing `phys_addr` across all active caches.
    #[inline]
    pub fn invalidate_page(&mut self, phys_addr: u32) {
        self.stage1.invalidate_page(phys_addr);
        #[cfg(feature = "jit-wasm")]
        self.wasm_jit.invalidate_page(phys_addr);
        #[cfg(feature = "native-jit")]
        self.native_jit.invalidate_page(phys_addr);
    }

    // ========================================================================
    // Public Configuration & Control APIs (Wave 2B CLI / Engine / Server / WASM)
    // ========================================================================

    /// Applies complete [`DosConfig`] atomically. Returns `true` if profile or RAM changed
    /// (requiring a hardware reset & rewind clear).
    pub fn set_config(&mut self, config: DosConfig) -> bool {
        #[allow(unused_mut)]
        let mut next = config.normalized();
        #[cfg(not(feature = "jit-wasm"))]
        {
            next.use_wasm_jit = false;
        }
        let hw_changed = self.config.profile != next.profile || self.config.ram_mb != next.ram_mb;
        let video_changed = self.config.cga_composite != next.cga_composite;

        self.config = next;
        #[cfg(feature = "jit-wasm")]
        self.wasm_jit.set_enabled(next.use_wasm_jit);

        self.bus.reconfigure(next);
        if hw_changed {
            self.cpu_state = X86State::new(next.profile.cpu_model());
            self.invalidate_all_caches();
            self.reset(ResetKind::Hard);
        } else if video_changed {
            self.bus.video.render_frame();
        }
        hw_changed
    }

    /// Updates hardware profile & RAM size (`ram_mb` clamped per profile). Returns `true` if reset occurred.
    pub fn set_profile(&mut self, profile: DosProfile, ram_mb: Option<u8>) -> bool {
        let mut next = self.config;
        next.profile = profile;
        next.ram_mb = profile.clamp_ram_mb(ram_mb.unwrap_or(self.config.ram_mb));
        self.set_config(next)
    }

    /// Sets RAM size in MiB (clamped to active profile bounds). Returns `true` if RAM changed.
    pub fn set_ram_mb(&mut self, ram_mb: u8) -> bool {
        let mut next = self.config;
        next.ram_mb = next.profile.clamp_ram_mb(ram_mb);
        self.set_config(next)
    }

    /// Toggles mathematical NTSC CGA composite artifact-color decoding cleanly without reset.
    pub fn set_cga_composite(&mut self, cga_composite: bool) {
        if self.config.cga_composite != cga_composite {
            self.config.cga_composite = cga_composite;
            self.bus.video.cga_composite = cga_composite;
            self.bus.video.render_frame();
        }
    }

    /// Enables or disables opt-in Stage 2A `jit-wasm` execution (default `false`).
    /// Never disables Stage 2B Cranelift `native-jit` when `jit-wasm` is not compiled (`WH-13a`).
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        #[cfg(feature = "jit-wasm")]
        {
            self.config.use_wasm_jit = enabled;
            self.wasm_jit.set_enabled(enabled);
        }
        #[cfg(not(feature = "jit-wasm"))]
        {
            let _ = enabled;
            self.config.use_wasm_jit = false;
        }
    }

    /// Enables or disables Stage 2B Cranelift native JIT execution (native hosts only;
    /// no-op when compiled without the `native-jit` feature).
    pub fn set_native_jit_enabled(&mut self, enabled: bool) {
        #[cfg(feature = "native-jit")]
        {
            if !self.use_native_jit && enabled {
                self.native_jit.invalidate_all();
            }
            self.use_native_jit = enabled;
            self.native_jit.set_enabled(enabled);
        }
        #[cfg(not(feature = "native-jit"))]
        {
            let _ = enabled;
        }
    }

    /// Returns `true` when Stage 2B Cranelift native JIT execution is active.
    #[inline]
    pub const fn native_jit_enabled(&self) -> bool {
        #[cfg(feature = "native-jit")]
        {
            self.use_native_jit
        }
        #[cfg(not(feature = "native-jit"))]
        {
            false
        }
    }

    /// Loads one of the 5 clean-room synthetic smoke cases matching `tests/suites/dos.toml`,
    /// attaching synthetic FDD/HDD/CD-ROM media automatically for [`SmokeCase::CowHddFddMscdex`].
    pub fn load_smoke_case(&mut self, case: SmokeCase) {
        self.active_smoke_case = Some(case);
        self.built_in_smoke_active = true;
        if case == SmokeCase::CowHddFddMscdex {
            let fdd = build_synthetic_smoke_fdd_image();
            let hdd = build_synthetic_smoke_hdd_image();
            let (cue, bin) = build_synthetic_smoke_cdrom_cue_and_bin();
            let _ = self
                .bus
                .storage
                .mount_fdd(0, Box::new(MemoryBlockStorage::new_writable(fdd)));
            let _ = self
                .bus
                .storage
                .mount_hdd(Box::new(MemoryBlockStorage::new_read_only(hdd)));
            self.bus.storage.mount_cue_track("smoke_cd.bin", bin);
            let _ = self.bus.storage.load_cue_manifest(&cue);
        }
        self.reset(ResetKind::Hard);
    }

    /// Loads a synthetic smoke case by canonical `tests/suites/dos.toml` name.
    pub fn load_smoke_case_by_name(&mut self, name: &str) -> bool {
        if let Some(case) = SmokeCase::from_name(name) {
            self.load_smoke_case(case);
            true
        } else {
            false
        }
    }

    /// Unmounts an optional BYO firmware slot (`"dos-bios"`, `"dos-vgabios"`), restoring HLE BIOS.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        match slot_id {
            firmware_ids::BIOS => {
                self.bus.byo_bios = None;
                self.invalidate_all_caches();
                Ok(())
            }
            firmware_ids::VGABIOS => {
                self.bus.byo_vgabios = None;
                self.invalidate_all_caches();
                Ok(())
            }
            other => Err(CoreError::InvalidState(format!(
                "unknown DOS firmware slot '{other}'"
            ))),
        }
    }

    // ---- Media Dirty, CoW Overlay, CUE/Disc Swap & Telemetry APIs ----

    pub fn media_slot_dirty(&self, slot_id: u8) -> bool {
        self.bus.storage.is_slot_dirty(slot_id)
    }

    pub fn import_cow_overlay(
        &mut self,
        slot_id: u8,
        overlay_bytes: &[u8],
    ) -> Result<(), CoreError> {
        if slot_id != media_slots::HDD_C {
            return Err(CoreError::InvalidSlot(slot_id));
        }
        self.bus
            .storage
            .import_hdd_overlay(overlay_bytes)
            .map_err(CoreError::Storage)
    }

    pub fn export_cow_overlay(&self, slot_id: u8) -> Vec<u8> {
        if slot_id == media_slots::HDD_C {
            self.bus.storage.export_hdd_overlay()
        } else {
            Vec::new()
        }
    }

    pub fn export_media_bytes(&mut self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::FDD_A => self.bus.storage.export_fdd_bytes(0),
            media_slots::FDD_B => self.bus.storage.export_fdd_bytes(1),
            media_slots::HDD_C => self.bus.storage.export_hdd_overlay(),
            _ => Vec::new(),
        }
    }

    pub fn cow_stats(&self) -> CowOverlayStats {
        self.bus.storage.hdd_cow_stats()
    }

    /// Locked `#12` JSON: `{"mounted":bool,"dirtyBlocks":u32,"totalOverlayBytes":u64,"baseSizeBytes":u64}`.
    pub fn cow_stats_json(&self) -> String {
        self.bus.storage.hdd_cow_stats().to_json_string()
    }

    /// Locked `#12` JSON: `{"enabled":bool,"blocksCompiled":u64,"blocksExecuted":u64,"smcInvalidations":u64,"bailouts":u64}`.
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

    pub fn mount_cue_track(&mut self, name: &str, bytes: Vec<u8>) {
        self.bus.storage.mount_cue_track(name, bytes);
    }

    pub fn load_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        self.bus.storage.load_cue_manifest(cue_text)?;
        self.media_fingerprints[usize::from(media_slots::CDROM)] = sha256(cue_text.as_bytes());
        Ok(())
    }

    /// Hot-swaps a multi-file `.cue`+`.bin` CD-ROM image without resetting guest RAM (`WH-05`).
    pub fn swap_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        self.bus.storage.swap_cue_manifest(cue_text)?;
        self.media_fingerprints[usize::from(media_slots::CDROM)] = sha256(cue_text.as_bytes());
        Ok(())
    }

    pub fn swap_disc(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let fp = Self::fingerprint_storage(storage.as_mut());
        self.bus.storage.swap_cdrom(storage)?;
        self.media_fingerprints[usize::from(media_slots::CDROM)] = fp;
        Ok(())
    }

    // ---- Internal Execution Helpers ----

    #[inline]
    fn step_cpu_block(&mut self, budget: u32) -> u32 {
        #[cfg(feature = "native-jit")]
        if self.use_native_jit {
            return self
                .native_jit
                .execute_block(&mut self.cpu_state, &mut self.bus, budget);
        }
        #[cfg(feature = "jit-wasm")]
        if self.config.use_wasm_jit {
            return self
                .wasm_jit
                .execute_block(&mut self.cpu_state, &mut self.bus, budget);
        }
        self.stage1
            .execute_block(&mut self.cpu_state, &mut self.bus, budget)
    }

    fn has_any_bootable_user_media(&self) -> bool {
        self.bus.storage.exec_bytes.is_some()
            || self.bus.storage.fdc.is_disk_mounted(0)
            || self.bus.storage.hdd.is_some()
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
        let head = total.min(32_768) as usize;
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

    /// Drains any hardware DMA SMC dirty pages (FDC / SB16 0xE2) into all active JIT/IR caches (`DOS-01`).
    #[inline]
    fn drain_dma_smc_dirty(&mut self) {
        if !self.bus.has_dma_smc_dirty() {
            return;
        }
        if self.bus.dma_smc_dirty_overflow {
            self.invalidate_all_caches();
        } else {
            let count = usize::from(self.bus.dma_smc_dirty_count);
            let pages = self.bus.dma_smc_dirty_pages;
            for &page in pages.iter().take(count) {
                self.invalidate_page(page);
            }
        }
        self.bus.clear_dma_smc_dirty();
    }

    /// Computes event-driven sub-slice CPU quantum (`DOS-02`) balancing hardware accuracy
    /// (PIT high-rate IRQs, `$61` 15.08 µs toggle, Gameport RC, AdLib 80 µs Timer 1, FDC DMA)
    /// with peak Stage 1 / Stage 2 throughput.
    #[inline]
    fn next_subslice_quantum(&self, remaining: u32) -> u32 {
        let base_q = match self.config.profile {
            DosProfile::PcXt8086 => 256u32,
            DosProfile::PcAt286 => 512u32,
            DosProfile::Pc386Dx => 1024u32,
        };
        let mut q = remaining.min(base_q);
        if self.bus.high_res_poll_cycles > 0 || self.bus.audio.opl_timer_running() {
            q = q.min(32);
        } else if self.bus.chipset.gameport.any_active() {
            q = q.min(128);
        } else if self.bus.storage.fdc_is_active() {
            q = q.min(256);
        }
        let cpu_hz = self.config.profile.cpu_clock_hz();
        let pit_next = self.bus.chipset.pit.cycles_until_ch0_irq(cpu_hz);
        if pit_next < q {
            q = pit_next.max(64).min(remaining);
        }
        let rtc_next = self.bus.chipset.cmos.cycles_until_periodic_irq(cpu_hz);
        if rtc_next < q {
            q = rtc_next.max(64).min(remaining);
        }
        q.max(1)
    }

    /// Runs `budget` CPU cycles using adaptive sub-slice scheduling + device stepping + SMC drain.
    fn run_subslice_budget(
        &mut self,
        budget: u32,
        vblank_start: Option<u32>,
        frame_base: u32,
    ) -> u32 {
        let mut elapsed = 0u32;
        while elapsed < budget {
            let cur_pos = frame_base.saturating_add(elapsed);
            let seg_rem = if let Some(vb) = vblank_start {
                self.bus.video.in_vblank = cur_pos >= vb;
                self.bus.video.in_hblank = ((cur_pos / 256) & 1) != 0;
                if cur_pos < vb {
                    (vb - cur_pos).min(budget - elapsed)
                } else {
                    budget - elapsed
                }
            } else {
                budget - elapsed
            };
            let q = self.next_subslice_quantum(seg_rem);
            self.bus.in_cpu_slice = true;
            self.bus.yield_requested = false;
            let executed = self.step_cpu_block(q);
            self.bus.in_cpu_slice = false;
            self.bus.yield_requested = false;

            self.bus.step_devices(executed);
            self.bus.commit_post_slice_events();
            self.drain_dma_smc_dirty();
            self.handle_soft_reset_if_pending();
            elapsed = elapsed.saturating_add(executed.max(1));
        }
        elapsed
    }

    fn handle_soft_reset_if_pending(&mut self) {
        if !self.bus.chipset.soft_reset_requested {
            return;
        }
        self.bus.chipset.soft_reset_requested = false;
        self.bus.chipset.port_92 &= !0x01; // Clear Fast Reset bit 0 (`DOS-19`)
        let shutdown_code = self.bus.chipset.cmos.ram[0x0F];
        self.cpu_state.reset();
        self.invalidate_all_caches();
        if self.bus.byo_bios.is_none() {
            if shutdown_code == 0x05 || shutdown_code == 0x0A {
                // IBM PC/AT 286 PM->RM warm-return via BDA `0040:0067` (`DOS-19`)
                self.bus.chipset.cmos.ram[0x0F] = 0x00;
                if shutdown_code == 0x05 {
                    self.bus.chipset.pic.write_master_cmd(0x20);
                    self.bus.chipset.pic.write_slave_cmd(0x20);
                }
                let ret_ip = self.bus.peek_conv_ram16(0x0467);
                let ret_cs = self.bus.peek_conv_ram16(0x0469);
                self.cpu_state.segs[seg::CS] = SegmentReg::new_real_code(ret_cs);
                self.cpu_state.segs[seg::DS] = SegmentReg::new_real(0);
                self.cpu_state.segs[seg::ES] = SegmentReg::new_real(0);
                self.cpu_state.segs[seg::SS] = SegmentReg::new_real(0);
                self.cpu_state.eip = u32::from(ret_ip);
            } else {
                init_hle_bios_and_boot(&mut self.cpu_state, &mut self.bus);
            }
        }
    }

    fn present_current_framebuffer(&self, ctx: &mut FrameContext<'_>) {
        let width = self.bus.video.active_width.max(320);
        let height = self.bus.video.active_height.max(200);
        let active_bytes = usize::from(width) * usize::from(height) * 4;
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

impl Machine for DosMachine {
    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }

    fn descriptor(&self) -> &'static SystemDescriptor {
        let hz70 = self.bus.video.is_70hz_mode();
        match (self.config.profile, hz70) {
            (DosProfile::PcXt8086, _) => &DOS_DESCRIPTOR_XT,
            (DosProfile::PcAt286, true) => &DOS_DESCRIPTOR_AT,
            (DosProfile::PcAt286, false) => &DOS_DESCRIPTOR_AT_60,
            (DosProfile::Pc386Dx, true) => &DOS_DESCRIPTOR,
            (DosProfile::Pc386Dx, false) => &DOS_DESCRIPTOR_60,
        }
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = matches!(kind, ResetKind::Hard);
        self.cpu_state.reset();
        self.invalidate_all_caches();
        self.bus.reset(hard);
        self.frame_number = 0;

        if self.bus.byo_bios.is_none() {
            init_hle_bios_and_boot(&mut self.cpu_state, &mut self.bus);
            let should_load_smoke = self.active_smoke_case.is_some()
                || (self.built_in_smoke_active && !self.has_any_bootable_user_media());
            if should_load_smoke {
                let case = self
                    .active_smoke_case
                    .unwrap_or_else(|| SmokeCase::default_for_config(self.config));
                let com = case.build_com_program();
                self.bus.dos.vfs_insert("SMOKE.COM", com.clone());
                let _ = load_dos_executable(&mut self.cpu_state, &mut self.bus, &com, "");
            }
        }
        self.bus.video.render_frame();
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        // 1. Apply 128-byte InputFrame (16x8 PC Keyboard, PS/2 & COM1 Serial Mouse, 2P Gameport)
        if self
            .bus
            .chipset
            .kbd
            .apply_keyboard_matrix(ctx.input.keyboard_matrix)
        {
            self.bus.chipset.pic.raise_irq(irq::KEYBOARD);
        }
        sync_kbd_fifo_to_bda(&mut self.bus);
        if self.bus.chipset.kbd.apply_mouse_input(ctx.input) {
            self.bus.chipset.pic.raise_irq(irq::PS2_MOUSE);
        }
        if self.bus.chipset.com1.apply_mouse_input(ctx.input) {
            self.bus.chipset.pic.raise_irq(irq::COM1);
        }
        self.bus.chipset.gameport.apply_input(ctx.input);

        // 2. Execute 1 video frame using event-driven sub-slice scheduling (75% active + 25% VBlank)
        let fps_70 = self.bus.video.is_70hz_mode();
        let total_budget = self.config.profile.cycles_per_frame(fps_70);
        let vblank_start = (total_budget * 3) / 4;
        let executed = self.run_subslice_budget(total_budget, Some(vblank_start), 0);
        let total_cycles = u64::from(executed);

        // Advance frame counters & deterministic MC146818 CMOS/RTC
        self.frame_number = self.frame_number.wrapping_add(1);
        self.bus.video.blink_counter = self.bus.video.blink_counter.wrapping_add(1);
        self.bus
            .chipset
            .cmos
            .tick_frame(if fps_70 { 70 } else { 60 });

        // 3. Render & present CGA/EGA/VGA/SVGA VBE 2.0 framebuffer
        if ctx.present_video {
            self.bus.video.render_frame();
            self.present_current_framebuffer(ctx);
        }

        // 4. Flush 48 kHz 16-tap+ SIMD windowed-Sinc DRC-resampled stereo audio
        let audio_frames = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);

        Ok(FrameStats {
            cycles_executed: total_cycles,
            instructions_executed: total_cycles / 4,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty: self.bus.storage.any_dirty(),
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
        let executed = self.run_subslice_budget(cycles, None, 0);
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
        let pc_before = self.cpu_state.effective_eip();
        let lin_pc = self.cpu_state.segs[seg::CS].base.wrapping_add(pc_before);
        let opcode = self.bus.peek8(lin_pc);
        let res = self.cpu_state.step_one(&mut self.bus);
        if self.cpu_state.dirty_overflow {
            self.invalidate_all_caches();
        } else {
            for i in 0..usize::from(self.cpu_state.dirty_page_count) {
                self.invalidate_page(self.cpu_state.dirty_pages[i]);
            }
        }
        self.cpu_state.clear_dirty_pages();
        self.bus.step_devices(res.cycles);
        self.bus.commit_post_slice_events();
        self.drain_dma_smc_dirty();
        self.handle_soft_reset_if_pending();

        if let Some(p) = probe {
            let s = &self.cpu_state;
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

        let cur_eip = self.cpu_state.effective_eip();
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
            media_slots::FDD_A | media_slots::FDD_B => {
                let drv = usize::from(slot_id);
                self.bus.storage.mount_fdd(drv, storage)?;
                self.media_fingerprints[drv] = fp;
                if slot_id == media_slots::FDD_A {
                    self.built_in_smoke_active = false;
                    self.active_smoke_case = None;
                }
                Ok(())
            }
            media_slots::HDD_C => {
                self.bus.storage.mount_hdd(storage)?;
                self.media_fingerprints[2] = fp;
                self.built_in_smoke_active = false;
                self.active_smoke_case = None;
                Ok(())
            }
            media_slots::CDROM => {
                self.bus.storage.mount_cdrom(storage)?;
                self.media_fingerprints[3] = fp;
                Ok(())
            }
            media_slots::EXEC => {
                let bytes = storage.read_all()?;
                self.bus.storage.mount_exec(None, bytes)?;
                self.media_fingerprints[4] = fp;
                self.built_in_smoke_active = false;
                self.active_smoke_case = None;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::FDD_A | media_slots::FDD_B => {
                let drv = usize::from(slot_id);
                self.bus.storage.eject_fdd(drv);
                self.media_fingerprints[drv] = [0u8; 32];
                Ok(())
            }
            media_slots::HDD_C => {
                self.bus.storage.eject_hdd();
                self.media_fingerprints[2] = [0u8; 32];
                Ok(())
            }
            media_slots::CDROM => {
                self.bus.storage.eject_cdrom();
                self.media_fingerprints[3] = [0u8; 32];
                Ok(())
            }
            media_slots::EXEC => {
                self.bus.storage.eject_exec();
                self.media_fingerprints[4] = [0u8; 32];
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        let len = data.len();
        match slot_id {
            firmware_ids::BIOS => {
                if len != firmware_sizes::BIOS_64K && len != firmware_sizes::BIOS_128K {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} B (expected 65536 or 131072 B)"
                    )));
                }
                self.bus.byo_bios = Some(data);
                self.invalidate_all_caches();
                Ok(())
            }
            firmware_ids::VGABIOS => {
                if len != firmware_sizes::VGABIOS_32K && len != firmware_sizes::VGABIOS_64K {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} B (expected 32768 or 65536 B)"
                    )));
                }
                self.bus.byo_vgabios = Some(data);
                self.invalidate_all_caches();
                Ok(())
            }
            other => Err(CoreError::InvalidState(format!(
                "unknown DOS firmware slot '{other}'"
            ))),
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        let cpu_snap = self.cpu_state.snapshot();
        writer.write_section_serde("CPU_X86", 1, &cpu_snap)?;

        writer.write_section_bytes("CONV_RAM", 1, &self.bus.conv_ram)?;

        // Sparse Extended RAM: serialize ONLY touched 64 KiB chunks (`<= 50 ms`!)
        let mut ext_touched = 0usize;
        for &w in &self.bus.ext_ram_touched {
            ext_touched += w.count_ones() as usize;
        }
        if ext_touched == 0 || self.bus.ext_ram.is_empty() {
            writer.write_section_bytes("EXT_RAM", 1, &[])?;
        } else {
            let max_chunks = self.bus.ext_ram.len() / EXT_RAM_CHUNK_BYTES;
            let mut packed = Vec::with_capacity(ext_touched * EXT_RAM_CHUNK_BYTES);
            for chunk in 0..max_chunks {
                let w = chunk >> 6;
                if w < EXT_RAM_TOUCHED_WORDS
                    && (self.bus.ext_ram_touched[w] & (1u64 << (chunk & 63))) != 0
                {
                    let start = chunk * EXT_RAM_CHUNK_BYTES;
                    packed.extend_from_slice(&self.bus.ext_ram[start..start + EXT_RAM_CHUNK_BYTES]);
                }
            }
            writer.write_section_bytes("EXT_RAM", 1, &packed)?;
        }

        // Sparse VRAM: serialize ONLY touched 64 KiB chunks of the 4 MiB SVGA/VGA VRAM!
        let vram_touched_cnt = self.bus.video.vram_touched.count_ones() as usize;
        if vram_touched_cnt == 0 {
            writer.write_section_bytes("VRAM", 1, &[])?;
        } else {
            let mut packed = Vec::with_capacity(vram_touched_cnt * VRAM_CHUNK_BYTES);
            for chunk in 0..(DOS_VRAM_BYTES / VRAM_CHUNK_BYTES) {
                if (self.bus.video.vram_touched & (1u64 << chunk)) != 0 {
                    let start = chunk * VRAM_CHUNK_BYTES;
                    packed.extend_from_slice(&self.bus.video.vram[start..start + VRAM_CHUNK_BYTES]);
                }
            }
            writer.write_section_bytes("VRAM", 1, &packed)?;
        }

        if self.bus.dpmi_scratch_touched {
            writer.write_section_bytes("DPMI_SCR", 1, &self.bus.dpmi_scratch)?;
        } else {
            writer.write_section_bytes("DPMI_SCR", 1, &[])?;
        }

        writer.write_section_serde("VIDEO", 1, &self.bus.video.save_state())?;
        writer.write_section_serde("AUDIO", 1, &self.bus.audio.save_state())?;
        writer.write_section_serde("STORAGE", 1, &self.bus.storage.save_state())?;
        writer.write_section_serde("BUS", 1, &self.bus.save_bus_state())?;

        let sched = DosSchedulerState {
            config: self.config,
            frame_number: self.frame_number,
            built_in_smoke_active: self.built_in_smoke_active,
            active_smoke_case: self.active_smoke_case.map(|c| match c {
                SmokeCase::VgaMode13hSb16 => 0,
                SmokeCase::Xt8086CgaComposite => 1,
                SmokeCase::At286EgaModeXOpl3 => 2,
                SmokeCase::Vbe2LfbDpmi => 3,
                SmokeCase::CowHddFddMscdex => 4,
            }),
        };
        writer.write_section_serde("SCHED", 1, &sched)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Dos, DOS_SCHEMA_VERSION)?;

        let cpu_snap: X86Snapshot = reader.read_section_exact_version("CPU_X86", 1)?;

        let (v_conv, b_conv) = reader.read_section_bytes("CONV_RAM")?;
        if v_conv != 1 || b_conv.len() != DOS_CONV_RAM_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid CONV_RAM savestate section",
            )));
        }

        let (v_ext, b_ext) = reader.read_section_bytes("EXT_RAM")?;
        let (v_vram, b_vram) = reader.read_section_bytes("VRAM")?;
        let (v_dpmi, b_dpmi) = reader.read_section_bytes("DPMI_SCR")?;
        if v_ext != 1
            || v_vram != 1
            || v_dpmi != 1
            || (!b_dpmi.is_empty() && b_dpmi.len() != DPMI_SCRATCH_BYTES)
        {
            return Err(CoreError::InvalidState(String::from(
                "invalid DOS RAM/VRAM savestate section",
            )));
        }

        let video_sec: DosVideoState = reader.read_section_exact_version("VIDEO", 1)?;
        let audio_sec: DosAudioState = reader.read_section_exact_version("AUDIO", 1)?;
        let storage_sec: DosStorageState = reader.read_section_exact_version("STORAGE", 1)?;
        let bus_sec: DosBusState = reader.read_section_exact_version("BUS", 1)?;
        let sched_sec: DosSchedulerState = reader.read_section_exact_version("SCHED", 1)?;

        // Commit restored state atomically
        self.config = sched_sec.config.normalized();
        self.bus.reconfigure(self.config);
        self.cpu_state.restore(&cpu_snap);
        self.invalidate_all_caches();
        #[cfg(feature = "jit-wasm")]
        self.wasm_jit.set_enabled(self.config.use_wasm_jit);

        self.frame_number = sched_sec.frame_number;
        self.built_in_smoke_active = sched_sec.built_in_smoke_active;
        self.active_smoke_case = match sched_sec.active_smoke_case {
            Some(0) => Some(SmokeCase::VgaMode13hSb16),
            Some(1) => Some(SmokeCase::Xt8086CgaComposite),
            Some(2) => Some(SmokeCase::At286EgaModeXOpl3),
            Some(3) => Some(SmokeCase::Vbe2LfbDpmi),
            Some(4) => Some(SmokeCase::CowHddFddMscdex),
            _ => None,
        };

        self.bus.conv_ram.copy_from_slice(b_conv);
        self.bus.load_bus_state(&bus_sec);

        // Restore sparse Extended RAM chunks
        self.bus.ext_ram.fill(0);
        let max_ext_chunks = self.bus.ext_ram.len() / EXT_RAM_CHUNK_BYTES;
        let mut cursor = 0usize;
        for chunk in 0..max_ext_chunks {
            let w = chunk >> 6;
            if w < EXT_RAM_TOUCHED_WORDS
                && (self.bus.ext_ram_touched[w] & (1u64 << (chunk & 63))) != 0
            {
                let start = chunk * EXT_RAM_CHUNK_BYTES;
                if cursor + EXT_RAM_CHUNK_BYTES <= b_ext.len() {
                    self.bus.ext_ram[start..start + EXT_RAM_CHUNK_BYTES]
                        .copy_from_slice(&b_ext[cursor..cursor + EXT_RAM_CHUNK_BYTES]);
                }
                cursor += EXT_RAM_CHUNK_BYTES;
            }
        }

        // Restore sparse VRAM chunks
        self.bus.video.vram.fill(0);
        self.bus.video.load_state(&video_sec);
        let mut v_cur = 0usize;
        for chunk in 0..(DOS_VRAM_BYTES / VRAM_CHUNK_BYTES) {
            if (self.bus.video.vram_touched & (1u64 << chunk)) != 0 {
                let start = chunk * VRAM_CHUNK_BYTES;
                if v_cur + VRAM_CHUNK_BYTES <= b_vram.len() {
                    self.bus.video.vram[start..start + VRAM_CHUNK_BYTES]
                        .copy_from_slice(&b_vram[v_cur..v_cur + VRAM_CHUNK_BYTES]);
                }
                v_cur += VRAM_CHUNK_BYTES;
            }
        }

        if b_dpmi.is_empty() {
            self.bus.dpmi_scratch.fill(0);
        } else {
            self.bus.dpmi_scratch.copy_from_slice(b_dpmi);
        }

        self.bus.audio.load_state(&audio_sec);
        self.bus.storage.load_state(&storage_sec)?;
        self.bus.dirty_pages = [u64::MAX; DIRTY_PAGE_WORDS];

        // Immediately re-render framebuffer so Rewind & SaveState loads never display stale pixels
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
                if region_id != DOS_CHEAT_REGION_RAM {
                    continue;
                }
                let byte_len = width.byte_len();
                let val_bytes = value.to_le_bytes();
                let cmp_bytes = compare.map(u32::to_le_bytes);

                // Compare full multi-byte value before writing if compare guard is present
                if let Some(cb) = cmp_bytes {
                    let mut matched = true;
                    for (i, &expected) in cb.iter().take(byte_len).enumerate() {
                        let p = addr.wrapping_add(i as u32);
                        if self.bus.peek8(p) != expected {
                            matched = false;
                            break;
                        }
                    }
                    if !matched {
                        continue;
                    }
                }

                for (i, &b) in val_bytes.iter().take(byte_len).enumerate() {
                    let p = addr.wrapping_add(i as u32);
                    if (p as usize) < self.bus.conv_ram.len() {
                        self.bus.conv_ram[p as usize] = b;
                        self.bus.mark_phys_page_dirty(p);
                        self.invalidate_page(p);
                        modified = true;
                    } else if p >= 0x0010_0000 {
                        let ext_off = (p - 0x0010_0000) as usize;
                        if ext_off < self.bus.ext_ram.len() {
                            self.bus.ext_ram[ext_off] = b;
                            self.bus.mark_ext_chunk_touched(ext_off);
                            self.bus.mark_phys_page_dirty(p);
                            self.invalidate_page(p);
                            modified = true;
                        }
                    }
                }
            }
        }
        if modified {
            self.cpu_state.tlb.flush_all();
        }
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus.storage.flush_all()
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        let mut combined = [0u8; 32 * 5];
        for (i, fp) in self.media_fingerprints.iter().enumerate() {
            combined[i * 32..(i + 1) * 32].copy_from_slice(fp);
        }
        if combined.iter().all(|&b| b == 0) {
            [0u8; 32]
        } else {
            sha256(&combined)
        }
    }
}
