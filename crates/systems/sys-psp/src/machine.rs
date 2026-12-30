// SPDX-License-Identifier: MIT
//! Complete clean-room PSP system engine ([`PspMachine`]) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`]:
//! - Allegrex MIPS32 R2 + FPU + 128-register VFPU (`wasmulator-cpu-mips-allegrex`) with
//!   selectable Stage 1 (`DecodedBlockCache`) and Stage 2 (`WasmJitBackend`) executors.
//! - 32/64 MiB Main RAM + 2 MiB EDRAM + 16 KiB Scratchpad with 4 KiB Fastmem & Dirty-Page
//!   write-watch driving both CPU SMC invalidation and O(dirty) Adaptive Rewind.
//! - Clean-room HLE OS Kernel (`ThreadMan`, `SysMem`, `IoFileMgr`, `sceUmd`, `sceDisplay`,
//!   `sceGe`, `sceCtrl`, `sceAudio`, `sceSasCore`, `sceMpeg`, `sceAtrac3plus`, `sceMp3`,
//!   `sceRtc`, `scePower`, `sceUtility` JSON bridge, `sceFont`, loopback `sceNet*`).
//! - Zero-key ELF/PRX/PBP/ISO/CSO loader + built-in synthetic smoke homebrew ELF.
//! - 8-section guest-only `WMLT` SaveState (`≤ 50 ms`) compatible with `RewindBuffer`'s
//!   `SparseDirtyXorLz4` `MAIN_RAM` fast path.
//! - 44.1 kHz -> 48 kHz 16-tap+ SIMD windowed-Sinc `DrcResampler`.
//! - Per-frame CWCheat + Raw RAM cheat support (zero hot-loop cost).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    AudioSink, BlockStorage, Breakpoint, BreakpointKind, CheatKind, CheatTable, CoreError,
    CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats, Machine,
    MemoryBlockStorage, ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor,
    SystemId, CANONICAL_SAMPLE_RATE_HZ,
};
#[cfg(feature = "native-jit")]
use wasmulator_cpu_mips_allegrex::AllegrexNativeJitBackend;
use wasmulator_cpu_mips_allegrex::{
    AllegrexCpu, AllegrexState, BlockExecutor, EmbeddedWasmRunner, WasmJitBackend,
};
use wasmulator_psp_ge::PspGe;
use wasmulator_runtime_common::{DrcConfig, DrcResampler, DrcResamplerSnapshot, PAGE_SHIFT};
use wasmulator_sound_psp::{PspAudioMixerSnapshot, SasCore};

use crate::bus::{
    PspBus, EDRAM_BYTES, MAIN_RAM_BASE, MAX_MAIN_RAM_BYTES, SCRATCHPAD_BYTES, USER_RAM_BASE,
};
use crate::hle::{PspHleKernel, PspUtilityDialogRequest};
use crate::loader::{
    build_synthetic_smoke_elf, fingerprint_executable, load_elf_or_prx, parse_pbp, SfoMetadata,
    UmdDisc, CSO_MAGIC, ELF_MAGIC, ENCRYPTED_PSP_MAGIC, ENCRYPTED_PSP_NOTICE, PBP_MAGIC,
};
use crate::profile::{
    clamp_3d_scale, firmware_ids, media_slots, PspConfig, PSP_AUDIO_SAMPLE_RATE_HZ,
    PSP_AUDIO_SAMPLE_RATE_HZ_EXACT, PSP_DESCRIPTOR, PSP_FPS_DEN, PSP_FPS_NUM,
};

/// Current WMLT SaveState schema version for `SystemId::Psp`.
pub const PSP_SCHEMA_VERSION: u16 = 1;

/// Execution quantum per scheduler check inside `run_frame` (CPU cycles).
const CPU_QUANTUM_CYCLES: u32 = 4_096;

/// Serializable scheduler, timing, and resampler snapshot (`SCHEDULER` section).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PspSchedulerState {
    pub config: PspConfig,
    pub frame_number: u64,
    pub frame_us_rem: u64,
    pub audio_sample_rem: u64,
    pub media_fingerprint: [u8; 32],
    pub resampler: DrcResamplerSnapshot,
}

/// Retained boot payload so `reset(ResetKind::Hard)` deterministically reloads the mounted title.
#[derive(Clone, Debug)]
enum BootSource {
    SyntheticSmoke,
    ExecutableBytes {
        elf_bytes: Vec<u8>,
        sfo: Option<SfoMetadata>,
        fingerprint: [u8; 32],
    },
    UmdMounted,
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

/// Clean-room PSP system engine implementing [`Machine`] and [`DebugInspector`].
pub struct PspMachine {
    pub(crate) config: PspConfig,
    pub(crate) cpu: AllegrexCpu,
    pub(crate) jit: WasmJitBackend<EmbeddedWasmRunner>,
    #[cfg(feature = "native-jit")]
    pub(crate) native_jit: AllegrexNativeJitBackend,
    #[cfg(feature = "native-jit")]
    use_native_jit: bool,
    pub(crate) bus: PspBus,
    resampler: DrcResampler,
    ms0_storage: Option<Box<dyn BlockStorage>>,
    boot_source: BootSource,
    pub(crate) title_sfo: Option<SfoMetadata>,
    pub(crate) media_fingerprint: [u8; 32],
    pub(crate) frame_number: u64,
    frame_us_rem: u64,
    audio_sample_rem: u64,
    audio_mix_scratch: Vec<f32>,
    pub(crate) last_gpu_cmd_count: u32,
    pub(crate) last_gpu_cmd_bytes: u32,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for PspMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl PspMachine {
    /// Creates a new PSP machine for CLI/TUI/native use (SW3D enabled, headless utility
    /// auto-confirm enabled) preloaded with the clean-room synthetic smoke homebrew ELF.
    pub fn new() -> Self {
        Self::with_config(PspConfig::default())
    }

    /// Creates a new PSP machine configured for browser Web Workers (`WasmulatorPsp`):
    /// hardware `WGP1` `SHADER_PSP_GU` (`1×–4×`, SW3D disabled) and Web modal `sceUtility` flow.
    pub fn new_for_wasm() -> Self {
        Self::with_config(PspConfig::for_wasm())
    }

    /// Creates a new PSP machine with Stage 2B native Cranelift JIT enabled.
    #[cfg(feature = "native-jit")]
    pub fn new_with_native_jit() -> Self {
        Self::with_config_native_jit(PspConfig::default())
    }

    /// Creates a new PSP machine with explicit [`PspConfig`] and Stage 2B native Cranelift JIT enabled.
    #[cfg(feature = "native-jit")]
    pub fn with_config_native_jit(config: PspConfig) -> Self {
        let mut machine = Self::with_config(config);
        machine.set_native_jit_enabled(true);
        machine
    }

    /// Creates a new PSP machine with explicit [`PspConfig`].
    pub fn with_config(config: PspConfig) -> Self {
        let bus = PspBus::new(config);
        let mut machine = Self {
            config,
            cpu: AllegrexCpu::new(),
            jit: WasmJitBackend::new(),
            #[cfg(feature = "native-jit")]
            native_jit: AllegrexNativeJitBackend::new(),
            #[cfg(feature = "native-jit")]
            use_native_jit: false,
            bus,
            resampler: DrcResampler::new(DrcConfig::new(
                PSP_AUDIO_SAMPLE_RATE_HZ_EXACT,
                CANONICAL_SAMPLE_RATE_HZ as f64,
            )),
            ms0_storage: None,
            boot_source: BootSource::SyntheticSmoke,
            title_sfo: None,
            media_fingerprint: [0u8; 32],
            frame_number: 0,
            frame_us_rem: 0,
            audio_sample_rem: 0,
            audio_mix_scratch: vec![0.0f32; 2048 * 2],
            last_gpu_cmd_count: 0,
            last_gpu_cmd_bytes: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    #[inline]
    pub const fn config(&self) -> PspConfig {
        self.config
    }

    #[inline]
    pub const fn cpu(&self) -> &AllegrexCpu {
        &self.cpu
    }

    #[inline]
    pub fn cpu_mut(&mut self) -> &mut AllegrexCpu {
        &mut self.cpu
    }

    #[inline]
    pub const fn jit(&self) -> &WasmJitBackend<EmbeddedWasmRunner> {
        &self.jit
    }

    #[inline]
    pub const fn bus(&self) -> &PspBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut PspBus {
        &mut self.bus
    }

    #[inline]
    pub fn title_sfo(&self) -> Option<&SfoMetadata> {
        self.title_sfo.as_ref()
    }

    /// Returns the total emulated frame counter since boot/reset (restored across SaveState loads).
    #[inline]
    pub const fn frame_number(&self) -> u64 {
        self.frame_number
    }

    /// Sets the official `1×–4×` internal GU 3D resolution scale factor.
    #[inline]
    pub fn set_psp_3d_scale(&mut self, scale: u8) {
        let clamped = clamp_3d_scale(scale);
        self.config.internal_3d_scale = clamped;
        self.bus.config.internal_3d_scale = clamped;
        self.bus.ge.set_internal_scale(clamped);
    }

    /// Enables or disables headless software 3D rasterization into the 2D `VideoSink`.
    #[inline]
    pub fn set_software_3d_enabled(&mut self, enabled: bool) {
        self.config.software_3d_enabled = enabled;
        self.bus.config.software_3d_enabled = enabled;
    }

    /// Enables or disables Stage 2 `WasmJitBackend` execution (`false` = Stage 1 IR cache).
    #[inline]
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        self.config.use_wasm_jit = enabled;
        self.bus.config.use_wasm_jit = enabled;
    }

    /// Enables or disables Stage 2B native Cranelift JIT execution (`AllegrexNativeJitBackend`).
    #[cfg(feature = "native-jit")]
    #[inline]
    pub fn set_native_jit_enabled(&mut self, enabled: bool) {
        if enabled != self.use_native_jit {
            self.native_jit.invalidate_all();
        }
        self.use_native_jit = enabled;
    }

    /// Returns `true` when Stage 2B native Cranelift JIT execution is enabled.
    #[cfg(feature = "native-jit")]
    #[inline]
    pub const fn native_jit_enabled(&self) -> bool {
        self.use_native_jit
    }

    /// Returns an immutable reference to the Stage 2B native Cranelift JIT backend.
    #[cfg(feature = "native-jit")]
    #[inline]
    pub const fn native_jit(&self) -> &AllegrexNativeJitBackend {
        &self.native_jit
    }

    /// Returns a mutable reference to the Stage 2B native Cranelift JIT backend.
    #[cfg(feature = "native-jit")]
    #[inline]
    pub fn native_jit_mut(&mut self) -> &mut AllegrexNativeJitBackend {
        &mut self.native_jit
    }

    /// Enables or disables deterministic headless auto-confirmation of `sceUtility` dialogs.
    #[inline]
    pub fn set_headless_utility_auto_confirm(&mut self, enabled: bool) {
        self.config.headless_utility_auto_confirm = enabled;
        self.bus.config.headless_utility_auto_confirm = enabled;
    }

    /// Enables or disables PSP LCD color/gamma correction LUT.
    #[inline]
    pub fn set_lcd_color_correction(&mut self, enabled: bool) {
        self.config.lcd_color_correction = enabled;
        self.bus.config.lcd_color_correction = enabled;
    }

    /// Polls any pending `sceUtility` modal request as JSON matching `apps/web/src/abi/types.ts`
    /// (`PspUtilityDialogRequest`), or returns `""` when no dialog awaits host input.
    pub fn poll_utility_dialog_json(&mut self) -> String {
        self.bus.hle.sys_net.poll_utility_dialog_json()
    }

    /// Polls any pending `sceUtility` request as a typed Rust enum.
    pub fn poll_utility_dialog(&mut self) -> Option<PspUtilityDialogRequest> {
        let raw = self.poll_utility_dialog_json();
        if raw.is_empty() {
            None
        } else {
            serde_json::from_str(&raw).ok()
        }
    }

    /// Delivers a host `PspUtilityDialogResponse` JSON string back into the active `sceUtility`
    /// dialog state machine.
    pub fn respond_utility_dialog_json(&mut self, json: &str) -> Result<(), CoreError> {
        self.bus
            .hle
            .sys_net
            .respond_utility_dialog_json(json, &mut self.bus.mem, &mut self.bus.hle.io)
            .map_err(CoreError::InvalidState)
    }

    /// Convenience helper to mount an ELF/PRX/PBP/ISO/CSO byte slice directly into Slot 0.
    pub fn load_executable_bytes(&mut self, bytes: Vec<u8>) -> Result<(), CoreError> {
        self.mount_media(
            media_slots::UMD_DISC,
            Box::new(MemoryBlockStorage::new_read_only(bytes)),
        )
    }

    /// Exports writable media bytes (Slot 1 = `ms0:/` Memory Stick `WMS0` container).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        if slot_id == media_slots::MEMORY_STICK {
            self.bus.hle.io.export_ms0_container()
        } else {
            Vec::new()
        }
    }

    /// Clears an optional BYO firmware/font slot (`psp-font`), reverting cleanly to open fallback.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id == firmware_ids::FONT {
            self.bus.font_firmware = None;
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown PSP firmware slot '{slot_id}'"
            )))
        }
    }

    // ---- Internal Boot & SMC Coherence ----

    fn boot_current_source(&mut self) -> Result<(), CoreError> {
        self.cpu.reset();
        self.jit.invalidate_all();
        #[cfg(feature = "native-jit")]
        self.native_jit.invalidate_all();
        self.bus.reset();

        let (elf_bytes, args_str, sfo, fp) = match &self.boot_source {
            BootSource::SyntheticSmoke => {
                let bytes = build_synthetic_smoke_elf();
                let fp = fingerprint_executable(&bytes);
                (
                    bytes,
                    "ms0:/PSP/GAME/SMOKE/EBOOT.PBP\0",
                    Some(SfoMetadata {
                        title: String::from("wasmulator PSP Smoke"),
                        disc_id: String::from("WMLT00001"),
                        disc_version: String::from("1.00"),
                        category: String::from("MG"),
                        memsize: 0,
                    }),
                    fp,
                )
            }
            BootSource::ExecutableBytes {
                elf_bytes,
                sfo,
                fingerprint,
            } => (
                elf_bytes.clone(),
                "ms0:/PSP/GAME/HOMEBREW/EBOOT.PBP\0",
                sfo.clone(),
                *fingerprint,
            ),
            BootSource::UmdMounted => {
                let Some(disc) = self.bus.umd.as_mut() else {
                    return Ok(());
                };
                let bytes = disc.extract_boot_executable()?;
                let sfo = disc.sfo.clone();
                let fp = disc.fingerprint;
                (bytes, "disc0:/PSP_GAME/SYSDIR/BOOT.BIN\0", sfo, fp)
            }
        };

        let loaded = load_elf_or_prx(&elf_bytes, &mut self.bus.mem, &mut self.bus.hle)?;
        self.title_sfo = sfo;
        self.media_fingerprint = fp;

        self.bus.hle.threads.init_main_thread(
            &loaded.module_name,
            loaded.entry_pc,
            loaded.gp,
            0x0004_0000, // 256 KiB main user thread stack
            args_str.as_bytes(),
            &mut self.bus.mem,
            &mut self.bus.hle.sysmem,
            self.cpu.state_mut(),
        );

        self.cpu.invalidate_all();
        self.jit.invalidate_all();
        #[cfg(feature = "native-jit")]
        self.native_jit.invalidate_all();
        self.bus.mem.mark_all_dirty();
        self.bus.mem.full_icache_dirty = false;
        self.bus.mem.smc_any = false;
        self.bus.mem.smc_pages.fill(0);
        Ok(())
    }

    #[inline(always)]
    fn flush_smc_invalidations(&mut self) {
        if self.bus.mem.full_icache_dirty {
            self.cpu.invalidate_all();
            self.jit.invalidate_all();
            #[cfg(feature = "native-jit")]
            self.native_jit.invalidate_all();
            self.bus.mem.full_icache_dirty = false;
            self.bus.mem.smc_any = false;
            self.bus.mem.smc_pages.fill(0);
            return;
        }
        if !self.bus.mem.smc_any {
            return;
        }
        for (word_idx, word) in self.bus.mem.smc_pages.iter_mut().enumerate() {
            let mut w = *word;
            if w == 0 {
                continue;
            }
            *word = 0;
            let base_page = word_idx << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                w &= w - 1;
                let offset = ((base_page + tz) as u32) << PAGE_SHIFT;
                let va = MAIN_RAM_BASE | offset;
                self.cpu.invalidate_page(va);
                self.cpu.invalidate_page(0x4800_0000 | offset);
                self.cpu.invalidate_page(0x8800_0000 | offset);
                self.cpu.invalidate_page(0xA800_0000 | offset);
                if self.config.use_wasm_jit {
                    self.jit.invalidate_page(va);
                    self.jit.invalidate_page(0x4800_0000 | offset);
                    self.jit.invalidate_page(0x8800_0000 | offset);
                    self.jit.invalidate_page(0xA800_0000 | offset);
                }
                #[cfg(feature = "native-jit")]
                if self.use_native_jit {
                    self.native_jit.invalidate_page(va);
                    self.native_jit.invalidate_page(0x4800_0000 | offset);
                    self.native_jit.invalidate_page(0x8800_0000 | offset);
                    self.native_jit.invalidate_page(0xA800_0000 | offset);
                }
            }
        }
        self.bus.mem.smc_any = false;
    }

    #[inline]
    fn next_frame_duration_us(&mut self) -> u64 {
        // Exact rational microseconds per frame: (1_000_000 * 1_001) / 60_000 = 16_683.333... us
        let num = 1_000_000u64 * u64::from(PSP_FPS_DEN) + self.frame_us_rem;
        let den = u64::from(PSP_FPS_NUM);
        self.frame_us_rem = num % den;
        num / den
    }

    #[inline]
    fn next_frame_audio_samples(&mut self) -> usize {
        // Exact rational 44,100 Hz samples per frame: (44_100 * 1_001) / 60_000 = 735.735 samples
        let num =
            u64::from(PSP_AUDIO_SAMPLE_RATE_HZ) * u64::from(PSP_FPS_DEN) + self.audio_sample_rem;
        let den = u64::from(PSP_FPS_NUM);
        self.audio_sample_rem = num % den;
        (num / den) as usize
    }

    fn flush_audio_frame(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let native_frames = self.next_frame_audio_samples();
        let needed_elems = native_frames * 2;
        if self.audio_mix_scratch.len() < needed_elems {
            self.audio_mix_scratch.resize(needed_elems, 0.0);
        }
        self.bus
            .audio
            .mix_interleaved_f32(&mut self.audio_mix_scratch[..needed_elems]);

        // Wake any guest thread blocked on `sceAudio*Blocking` now that mixer ring drained.
        if self
            .bus
            .hle
            .poll_audio_drain_waiters(&mut self.bus.audio, &self.bus.mem)
            && !self.bus.hle.threads.has_runnable_thread()
        {
            self.bus.hle.threads.reschedule(self.cpu.state_mut());
        }

        let raw_rate = sink.sample_rate_hz();
        let host_rate = f64::from(if raw_rate == 0 {
            CANONICAL_SAMPLE_RATE_HZ
        } else {
            raw_rate.max(8_000)
        });
        self.resampler
            .set_rates(PSP_AUDIO_SAMPLE_RATE_HZ_EXACT, host_rate);
        self.resampler.update_drc(drc_fill_ratio);

        let mut counting = CountingAudioSink {
            inner: sink,
            frames_written: 0,
        };
        self.resampler
            .push_stereo_slice(&self.audio_mix_scratch[..needed_elems], &mut counting);
        counting.frames_written
    }

    // ---- Breakpoint Helpers (Tier 2 Debug Stepping Only) ----

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let pc = self.cpu.pc();
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled && bp.cpu_id == 0 && bp.kind == BreakpointKind::Execute && bp.addr == pc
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
                    && match bp.kind {
                        BreakpointKind::Read => !is_write,
                        BreakpointKind::Write => is_write,
                        BreakpointKind::ReadWrite => true,
                        BreakpointKind::Execute => false,
                    }
            })
            .map(|bp| bp.id)
    }

    /// Resolves a CWCheat or raw Main RAM cheat address into an offset within `bus.mem.main_ram`.
    #[inline]
    pub(crate) fn resolve_ram_cheat_offset(&self, region_id: u8, addr: u32) -> Option<usize> {
        let ram_len = self.bus.mem.main_ram.len();
        match region_id {
            0 => {
                if (addr as usize) < ram_len {
                    Some(addr as usize)
                } else {
                    let phys = addr & 0x1FFF_FFFF;
                    if phys >= MAIN_RAM_BASE {
                        let off = (phys - MAIN_RAM_BASE) as usize;
                        (off < ram_len).then_some(off)
                    } else {
                        None
                    }
                }
            }
            1 => {
                // Region 1 = USER_RAM (0x0880_0000..ram_end)
                let user_base_off = (USER_RAM_BASE - MAIN_RAM_BASE) as usize;
                let off = if addr >= USER_RAM_BASE {
                    ((addr & 0x1FFF_FFFF) - MAIN_RAM_BASE) as usize
                } else {
                    user_base_off.saturating_add(addr as usize)
                };
                (off < ram_len).then_some(off)
            }
            _ => None,
        }
    }
}

impl Machine for PspMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        &PSP_DESCRIPTOR
    }

    fn reset(&mut self, kind: ResetKind) {
        if kind == ResetKind::Hard {
            self.frame_number = 0;
            self.frame_us_rem = 0;
            self.audio_sample_rem = 0;
            self.resampler.reset();
        }
        self.last_gpu_cmd_count = 0;
        self.last_gpu_cmd_bytes = 0;
        let _ = self.boot_current_source();
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        let now_us = self.bus.hle.threads.system_time_us;
        self.bus
            .hle
            .ctrl
            .update_from_input(ctx.input, now_us as u32, &self.config);
        if self.bus.hle.poll_ctrl_read_waiters(&mut self.bus.mem) {
            self.bus.hle.threads.reschedule(self.cpu.state_mut());
        }
        self.bus.ge.begin_frame();
        self.bus.hle.display.drew_ge_this_frame = false;
        self.bus.hle.display.in_vblank = false;
        self.bus.hle.pending_hle_cycles = 0;
        self.bus.mem.edram_cpu_written = false;

        let frame_us = self.next_frame_duration_us();
        let frame_end_us = now_us.saturating_add(frame_us);
        let cpu_mhz = self.bus.hle.sys_net.cpu_freq_mhz.max(1);
        let max_frame_cycles = u64::from(cpu_mhz).saturating_mul(frame_us);

        let mut total_cycles = 0u64;
        let mut total_instrs = 0u64;

        // Cooperative + preemptive frame execution with O(1) idle/delay/VBlank skipping.
        while total_cycles < max_frame_cycles && !self.bus.hle.sysmem.exit_requested {
            self.flush_smc_invalidations();

            if !self.bus.hle.threads.has_runnable_thread() {
                if let Some(wake_us) = self.bus.hle.threads.earliest_wake_us() {
                    if wake_us <= frame_end_us {
                        if wake_us > self.bus.hle.threads.system_time_us {
                            self.bus.hle.threads.system_time_us = wake_us;
                        }
                        self.bus
                            .hle
                            .threads
                            .poll_wakeups(self.bus.hle.display.vcount);
                        self.bus.hle.threads.reschedule(self.cpu.state_mut());
                        continue;
                    }
                }
                // All threads are waiting past this frame boundary (e.g. WaitVblankStart):
                // fast-forward directly to VBlank in O(1) time!
                self.bus.hle.threads.system_time_us = frame_end_us;
                break;
            }

            if self.cpu.halted() {
                self.bus.hle.threads.reschedule(self.cpu.state_mut());
                if self.cpu.halted() {
                    self.bus.hle.threads.system_time_us = frame_end_us;
                    break;
                }
            }

            let rem_cycles =
                (max_frame_cycles - total_cycles).min(u64::from(CPU_QUANTUM_CYCLES)) as u32;
            self.bus.hle.should_yield = false;

            #[cfg(feature = "native-jit")]
            let ran = if self.use_native_jit {
                self.cpu
                    .step_with_executor(&mut self.native_jit, &mut self.bus, rem_cycles)
            } else if self.config.use_wasm_jit {
                self.cpu
                    .step_with_executor(&mut self.jit, &mut self.bus, rem_cycles)
            } else {
                self.cpu.step_block(&mut self.bus, rem_cycles)
            };
            #[cfg(not(feature = "native-jit"))]
            let ran = if self.config.use_wasm_jit {
                self.cpu
                    .step_with_executor(&mut self.jit, &mut self.bus, rem_cycles)
            } else {
                self.cpu.step_block(&mut self.bus, rem_cycles)
            };

            let ran_u64 = u64::from(ran.max(1));
            let hle_extra = core::mem::take(&mut self.bus.hle.pending_hle_cycles);
            total_cycles = total_cycles
                .saturating_add(ran_u64)
                .saturating_add(hle_extra);
            total_instrs = total_instrs.saturating_add(ran_u64);
            self.bus.hle.threads.advance_cycles(ran_u64, cpu_mhz);

            if self
                .bus
                .hle
                .threads
                .poll_wakeups(self.bus.hle.display.vcount)
            {
                self.bus.hle.threads.reschedule(self.cpu.state_mut());
            }

            if self.bus.hle.threads.system_time_us >= frame_end_us {
                break;
            }
        }

        // VBlank boundary: advance vcount and wake all VBlank-waiting threads cleanly.
        if self.bus.hle.threads.system_time_us < frame_end_us {
            self.bus.hle.threads.system_time_us = frame_end_us;
        }
        self.bus.hle.display.in_vblank = true;
        self.bus.hle.display.vcount = self.bus.hle.display.vcount.saturating_add(1);
        let vcount = self.bus.hle.display.vcount;
        let woke_any = self.bus.hle.threads.poll_wakeups(vcount);
        let has_runnable = self.bus.hle.threads.has_runnable_thread();
        if (woke_any && !has_runnable) || (self.cpu.halted() && has_runnable) {
            self.bus.hle.threads.reschedule(self.cpu.state_mut());
        }

        // Emit deterministic WGP1 `SHADER_PSP_GU` command stream only on presented frames so
        // fast-forward / skipped frames never advance `TextureCache` uploaded hashes while the
        // host renderer skips submitting the `UploadTexture` commands.
        if ctx.present_video {
            if let Some(gpu_buf) = ctx.gpu_commands.as_deref_mut() {
                self.bus.ge.emit_gpu_commands(gpu_buf);
                self.last_gpu_cmd_count = gpu_buf.command_count();
                self.last_gpu_cmd_bytes = if gpu_buf.is_empty() {
                    0
                } else {
                    gpu_buf.len() as u32
                };
            } else {
                self.last_gpu_cmd_count = 0;
                self.last_gpu_cmd_bytes = 0;
            }
        } else {
            self.last_gpu_cmd_count = 0;
            self.last_gpu_cmd_bytes = 0;
        }

        // Present 480x272 RGBA8888 surface (SW3D when enabled + GE drew, else EDRAM 2D decode).
        if ctx.present_video {
            self.bus.hle.display.present_frame(
                ctx.video,
                &self.bus.mem,
                &mut self.bus.ge,
                &self.config,
            );
        }

        // Mix 44.1 kHz audio -> 16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler.
        let audio_frames = self.flush_audio_frame(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        let gpu_command_bytes =
            ctx.gpu_commands
                .as_ref()
                .map_or(0, |b| if b.is_empty() { 0 } else { b.len() as u32 });

        Ok(FrameStats {
            cycles_executed: total_cycles,
            instructions_executed: total_instrs,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes,
            video_updated: ctx.present_video,
            persistent_dirty: self.bus.hle.io.ms0_dirty,
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        let now_us = self.bus.hle.threads.system_time_us;
        self.bus
            .hle
            .ctrl
            .update_from_input(ctx.input, now_us as u32, &self.config);

        let has_bp = self.breakpoints.iter().any(|bp| bp.enabled);
        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.mem.track_mem_access = has_mem_bp;

        let cpu_mhz = self.bus.hle.sys_net.cpu_freq_mhz.max(1);
        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut hit_bp = None;

        while cycles < max_cycles {
            self.flush_smc_invalidations();
            if self.cpu.halted() && self.bus.hle.threads.has_runnable_thread() {
                self.bus.hle.threads.reschedule(self.cpu.state_mut());
            }

            if !has_bp {
                let rem = (max_cycles - cycles).min(CPU_QUANTUM_CYCLES);
                self.bus.hle.should_yield = false;
                #[cfg(feature = "native-jit")]
                let ran = if self.use_native_jit {
                    self.cpu
                        .step_with_executor(&mut self.native_jit, &mut self.bus, rem)
                } else if self.config.use_wasm_jit {
                    self.cpu
                        .step_with_executor(&mut self.jit, &mut self.bus, rem)
                } else {
                    self.cpu.step_block(&mut self.bus, rem)
                };
                #[cfg(not(feature = "native-jit"))]
                let ran = if self.config.use_wasm_jit {
                    self.cpu
                        .step_with_executor(&mut self.jit, &mut self.bus, rem)
                } else {
                    self.cpu.step_block(&mut self.bus, rem)
                };
                let step = ran.max(1);
                cycles = cycles.saturating_add(step);
                instrs = instrs.saturating_add(step);
                self.bus
                    .hle
                    .threads
                    .advance_cycles(u64::from(step), cpu_mhz);
                if self.cpu.halted() {
                    break;
                }
            } else {
                self.bus.mem.last_mem_access = None;
                let ran = self.cpu.step(&mut self.bus).max(1);
                cycles = cycles.saturating_add(ran);
                instrs = instrs.saturating_add(1);
                self.bus.hle.threads.advance_cycles(u64::from(ran), cpu_mhz);
                if has_mem_bp {
                    if let Some((addr, _, is_w)) = self.bus.mem.last_mem_access {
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

        self.bus.mem.track_mem_access = false;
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
        let now_us = self.bus.hle.threads.system_time_us;
        self.bus
            .hle
            .ctrl
            .update_from_input(ctx.input, now_us as u32, &self.config);
        self.flush_smc_invalidations();

        if self.cpu.halted() && self.bus.hle.threads.has_runnable_thread() {
            self.bus.hle.threads.reschedule(self.cpu.state_mut());
        }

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
                flags: self.cpu.cp0().read(12, 0),
            };
            p.on_cpu_trace(&rec);
        }

        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.mem.track_mem_access = has_mem_bp;
        self.bus.mem.last_mem_access = None;

        let ran = self.cpu.step(&mut self.bus).max(1);
        let cpu_mhz = self.bus.hle.sys_net.cpu_freq_mhz.max(1);
        self.bus.hle.threads.advance_cycles(u64::from(ran), cpu_mhz);

        let mut hit_bp = if has_mem_bp {
            self.bus
                .mem
                .last_mem_access
                .and_then(|(addr, _, is_w)| self.check_mem_breakpoint(addr, is_w))
        } else {
            None
        };
        self.bus.mem.track_mem_access = false;

        if hit_bp.is_none() {
            hit_bp = self.check_exec_breakpoint();
        }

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
            media_slots::UMD_DISC => {
                if storage.len() < 4 {
                    return Err(CoreError::InvalidMedia(String::from(
                        "PSP media image is smaller than 4 bytes",
                    )));
                }
                let mut magic = [0u8; 4];
                storage.read_exact_at(0, &mut magic)?;

                if magic == ENCRYPTED_PSP_MAGIC {
                    return Err(CoreError::EncryptedMediaUnsupported(ENCRYPTED_PSP_NOTICE));
                }

                if magic == ELF_MAGIC {
                    let bytes = storage.read_all()?;
                    let fp = fingerprint_executable(&bytes);
                    self.bus.umd = None;
                    self.boot_source = BootSource::ExecutableBytes {
                        elf_bytes: bytes,
                        sfo: None,
                        fingerprint: fp,
                    };
                    self.boot_current_source()?;
                    self.frame_number = 0;
                    self.frame_us_rem = 0;
                    self.audio_sample_rem = 0;
                    self.resampler.reset();
                    return Ok(());
                }

                if magic == PBP_MAGIC {
                    let bytes = storage.read_all()?;
                    let pbp = parse_pbp(&bytes)?;
                    let fp = fingerprint_executable(&bytes);
                    self.bus.umd = None;
                    self.boot_source = BootSource::ExecutableBytes {
                        elf_bytes: pbp.data_psp,
                        sfo: pbp.sfo,
                        fingerprint: fp,
                    };
                    self.boot_current_source()?;
                    self.frame_number = 0;
                    self.frame_us_rem = 0;
                    self.audio_sample_rem = 0;
                    self.resampler.reset();
                    return Ok(());
                }

                // CSO v1 or ISO9660 UMD image — streamed on demand via 64 KiB LRU cache!
                let is_cso = magic == CSO_MAGIC;
                let is_iso = if !is_cso && storage.len() >= 17 * 2048 {
                    let mut pvd_sig = [0u8; 6];
                    storage.read_exact_at(16 * 2048, &mut pvd_sig).is_ok()
                        && pvd_sig[0] == 1
                        && &pvd_sig[1..6] == b"CD001"
                } else {
                    false
                };

                if is_cso || is_iso {
                    let mut disc = UmdDisc::open(storage)?;
                    // Verify unencrypted boot executable BEFORE replacing current state!
                    let _ = disc.extract_boot_executable()?;
                    self.bus.umd = Some(disc);
                    self.boot_source = BootSource::UmdMounted;
                    self.boot_current_source()?;
                    self.frame_number = 0;
                    self.frame_us_rem = 0;
                    self.audio_sample_rem = 0;
                    self.resampler.reset();
                    return Ok(());
                }

                Err(CoreError::UnsupportedFormat(String::from(
                    "unrecognized PSP media format (expected .iso, .cso, .pbp, .elf, or .prx)",
                )))
            }
            media_slots::MEMORY_STICK => {
                if let Ok(raw) = storage.read_all() {
                    if !raw.is_empty() {
                        let _ = self.bus.hle.io.import_ms0_container(&raw);
                    }
                }
                self.ms0_storage = Some(storage);
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::UMD_DISC => {
                self.flush_persistent_storage()?;
                self.bus.umd = None;
                self.boot_source = BootSource::SyntheticSmoke;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::MEMORY_STICK => {
                self.flush_persistent_storage()?;
                self.ms0_storage = None;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        if slot_id == firmware_ids::FONT {
            if data.is_empty() {
                return Err(CoreError::InvalidMedia(String::from(
                    "psp-font firmware buffer is empty",
                )));
            }
            self.bus.font_firmware = Some(data);
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown PSP firmware slot '{slot_id}'"
            )))
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // 1. CPU (pure AllegrexState: GPR/PC/HI/LO/CP0/FPU/VFPU; excludes IR/JIT caches)
        writer.write_section_serde("CPU", 1, self.cpu.state())?;

        // 2. MAIN_RAM (raw 32/64 MiB zero-serde memcpy; matched by RewindBuffer SparseDirtyXorLz4!)
        writer.write_section_bytes("MAIN_RAM", 1, &self.bus.mem.main_ram)?;

        // 3. EDRAM (raw 2 MiB zero-serde memcpy)
        writer.write_section_bytes("EDRAM", 1, &self.bus.mem.edram)?;

        // 4. SCRATCHPAD (raw 16 KiB zero-serde memcpy)
        writer.write_section_bytes("SCRATCHPAD", 1, &self.bus.mem.scratchpad)?;

        // 5. GE (guest GeState + DL + RTT tracker + scale; skips host texture/frame/SW3D caches)
        writer.write_section_serde("GE", 1, &self.bus.ge)?;

        // 6. AUDIO (PspAudioMixerSnapshot + SasCore)
        let audio_snap: (PspAudioMixerSnapshot, &SasCore) =
            (self.bus.audio.save_state(), &self.bus.sas);
        writer.write_section_serde("AUDIO", 1, &audio_snap)?;

        // 7. HLE (threads, sync, sysmem, ms0:/ VFS, display, ctrl, mpeg/atrac/mp3, utility, net)
        writer.write_section_serde("HLE", 1, &self.bus.hle)?;

        // 8. SCHEDULER (config, frame counters, resampler, media fingerprint)
        let sched = PspSchedulerState {
            config: self.config,
            frame_number: self.frame_number,
            frame_us_rem: self.frame_us_rem,
            audio_sample_rem: self.audio_sample_rem,
            media_fingerprint: self.media_fingerprint,
            resampler: self.resampler.snapshot(),
        };
        writer.write_section_serde("SCHEDULER", 1, &sched)?;

        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Psp, PSP_SCHEMA_VERSION)?;

        // Decode all sections first before mutating `self` (atomic on error).
        let cpu_state: AllegrexState = reader.read_section_exact_version("CPU", 1)?;

        let (mr_ver, mr_bytes) = reader.read_section_bytes("MAIN_RAM")?;
        if mr_ver != 1
            || (mr_bytes.len() != self.bus.mem.main_ram.len()
                && mr_bytes.len() != 32 * 1024 * 1024
                && mr_bytes.len() != MAX_MAIN_RAM_BYTES)
        {
            return Err(CoreError::InvalidState(format!(
                "invalid MAIN_RAM savestate section (ver={mr_ver}, len={})",
                mr_bytes.len()
            )));
        }

        let (ed_ver, ed_bytes) = reader.read_section_bytes("EDRAM")?;
        if ed_ver != 1 || ed_bytes.len() != EDRAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid EDRAM savestate section (ver={ed_ver}, len={})",
                ed_bytes.len()
            )));
        }

        let (sp_ver, sp_bytes) = reader.read_section_bytes("SCRATCHPAD")?;
        if sp_ver != 1 || sp_bytes.len() != SCRATCHPAD_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid SCRATCHPAD savestate section (ver={sp_ver}, len={})",
                sp_bytes.len()
            )));
        }

        let mut ge: PspGe = reader.read_section_exact_version("GE", 1)?;
        ge.post_load_restore();

        let (mixer_snap, sas): (PspAudioMixerSnapshot, SasCore) =
            reader.read_section_exact_version("AUDIO", 1)?;
        let hle: PspHleKernel = reader.read_section_exact_version("HLE", 1)?;
        let sched: PspSchedulerState = reader.read_section_exact_version("SCHEDULER", 1)?;

        // Commit restored state.
        if self.bus.mem.main_ram.len() != mr_bytes.len() {
            self.bus.mem = crate::bus::PspMemory::new(mr_bytes.len());
        }
        self.bus.mem.main_ram.copy_from_slice(mr_bytes);
        self.bus.mem.edram.copy_from_slice(ed_bytes);
        self.bus.mem.scratchpad.copy_from_slice(sp_bytes);

        self.cpu.load_state(cpu_state);
        self.jit.invalidate_all();
        #[cfg(feature = "native-jit")]
        self.native_jit.invalidate_all();

        self.bus.ge = ge;
        self.bus.audio.load_state(&mixer_snap);
        self.bus.sas = sas;
        self.bus.hle = hle;

        // Preserve host-side display/JIT toggles while restoring guest-relevant config & counters.
        self.config = sched.config;
        self.bus.config = sched.config;
        self.bus
            .ge
            .set_internal_scale(sched.config.clamped_3d_scale());
        self.frame_number = sched.frame_number;
        self.frame_us_rem = sched.frame_us_rem;
        self.audio_sample_rem = sched.audio_sample_rem;
        self.media_fingerprint = sched.media_fingerprint;
        self.resampler.restore(&sched.resampler);

        self.bus.mem.mark_all_dirty();
        self.bus.mem.full_icache_dirty = false;
        self.bus.mem.smc_any = false;
        self.bus.mem.smc_pages.fill(0);
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus
            .mem
            .fastmem
            .dirty_bitset_mut()
            .take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        // Apply active Raw RAM and CWCheat static RAM writes once per frame (zero hot-loop cost!).
        for entry in cheats.active_ram_cheats() {
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            {
                let Some(off) = self.resolve_ram_cheat_offset(region_id, addr) else {
                    continue;
                };
                let byte_len = width.byte_len();
                if off + byte_len > self.bus.mem.main_ram.len() {
                    continue;
                }
                if let Some(expected) = compare {
                    let mut cur_bytes = [0u8; 4];
                    cur_bytes[..byte_len]
                        .copy_from_slice(&self.bus.mem.main_ram[off..off + byte_len]);
                    let cur = u32::from_le_bytes(cur_bytes);
                    if cur != expected {
                        continue;
                    }
                }
                let val_bytes = value.to_le_bytes();
                self.bus.mem.main_ram[off..off + byte_len].copy_from_slice(&val_bytes[..byte_len]);
                let first_page = off >> PAGE_SHIFT;
                let last_page = (off + byte_len - 1) >> PAGE_SHIFT;
                for p in first_page..=last_page {
                    self.bus.mem.mark_main_ram_dirty(p);
                }
            }
        }
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if !self.bus.hle.io.ms0_dirty {
            return Ok(());
        }
        if let Some(store) = self.ms0_storage.as_mut() {
            if store.is_writable() {
                let blob = self.bus.hle.io.export_ms0_container();
                let _ = store.write_at(0, &blob)?;
                store.flush()?;
                self.bus.hle.io.ms0_dirty = false;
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
