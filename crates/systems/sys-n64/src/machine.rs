// SPDX-License-Identifier: MIT
//! Complete clean-room Nintendo 64 system engine ([`N64Machine`]) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`]:
//! - NEC VR4300i 64-bit MIPS III + COP0 TLB + COP1 FPU (`wasmulator-cpu-mips-vr4300i`) with
//!   Stage 1 (`DecodedBlockCache`), Stage 2A (`Vr4300WasmJitBackend` under `wasm-jit`), and
//!   Stage 2B (`Vr4300NativeJitBackend` Cranelift under `native-jit`).
//! - `4 MiB` standard / `8 MiB` Expansion Pak Big-Endian RDRAM with 4 KiB Dirty-Page tracking
//!   wired directly to `RewindBuffer`'s `SparseDirtyXorLz4` `"MAIN_RAM"` fast path and CPU SMC
//!   invalidation.
//! - Reality Coprocessor (`wasmulator-n64-rcp`): LLE RSP default + selectable HLE RSP fast path,
//!   LLE RDP software rasterizer into RDRAM, and deterministic dual-mode `WGP1`
//!   `ShaderPipelineId::N64Rdp` (`4`) stream emitting BOTH `"RDP1"` Compute LLE payloads AND
//!   HLE vertex/fragment draw batches.
//! - Full `MI`, `VI` (NTSC 59.94 Hz / PAL 50.00 Hz, `320×240`..`640×480`, AA/divot/gamma),
//!   `AI` (2-deep DMA FIFO -> 16-tap+ SIMD windowed-Sinc 48 kHz `DrcResampler`), `PI` (`.z64`/
//!   `.v64`/`.n64` streaming `BlockStorage`, SRAM `32 KiB`, FlashRAM `128 KiB`), `RI`, and
//!   `SI`/Clean-Room HLE PIF (`CIC-6101..6106`, 4P Joybus + octagonal stick + 4× `32 KiB`
//!   Controller Paks + 4P Rumble Pak + `4 Kbit`/`16 Kbit` EEPROM).
//! - 5-section guest-only `WMLT` SaveState (`<= 50 ms`, 100% deterministic) and Big-Endian
//!   GameShark / Raw RAM cheats.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    AudioSink, BlockStorage, Breakpoint, BreakpointKind, CheatTable, CheatWidth, CoreError,
    CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats, Machine,
    MemoryBlockStorage, ResetKind, SaveStateReader, SaveStateWriter, ShaderPipelineId, StepStats,
    SystemDescriptor, SystemId, CANONICAL_SAMPLE_RATE_HZ,
};
#[cfg(feature = "native-jit")]
use wasmulator_cpu_mips_vr4300i::Vr4300NativeJitBackend;
#[cfg(feature = "wasm-jit")]
use wasmulator_cpu_mips_vr4300i::{BlockExecutor, Vr4300WasmJitBackend};
use wasmulator_cpu_mips_vr4300i::{BusVr4300, Vr4300Cpu, Vr4300State};
use wasmulator_n64_rcp::{clamp_internal_scale, Rcp, RspMode};
use wasmulator_runtime::{
    CheatEngine, DrcConfig, DrcResampler, DrcResamplerSnapshot, PAGE_SHIFT,
};

use crate::bus::{mi_intr, N64Bus, N64PeripheralsSnapshot};
use crate::cart::CartridgeRom;
use crate::pif::apply_hle_pif_boot;
use crate::profile::{
    media_slots, N64Config, N64PakKind, N64RdpMode, N64Region, N64SaveType, N64VideoOptions,
    N64_DESCRIPTOR, N64_EEPROM_16K_BYTES, N64_EEPROM_4K_BYTES, N64_MEMPAK_SIZE_BYTES,
    N64_NTSC_4MB_DESCRIPTOR, N64_NTSC_CYCLES_PER_FRAME, N64_NTSC_SCANLINES, N64_PAL_4MB_DESCRIPTOR,
    N64_PAL_CYCLES_PER_FRAME, N64_PAL_DESCRIPTOR, N64_PAL_SCANLINES, N64_RDRAM_4MB, N64_RDRAM_8MB,
    N64_SRAM_SIZE_BYTES,
};
use crate::test_rom::build_synthetic_smoke_z64;

/// Current WMLT SaveState schema version for `SystemId::N64` (`15`).
pub const N64_SCHEMA_VERSION: u16 = 1;

/// Execution quantum per scheduler slice while RSP is running (VR4300i PClock cycles).
const CPU_QUANTUM_CYCLES: u32 = 2_048;

/// Short initial probe slice when RSP is halted to detect pure read-only spin-wait loops
/// (e.g. `VI_V_CURRENT` or VBlank flag polling) before fast-forwarding the scanline remainder.
const SPIN_PROBE_SLICE_CYCLES: u32 = 64;
/// Maximum loop length (in instructions) verified by exact fixed-point spin-loop probing.
const MAX_SPIN_LOOP_INSNS: u32 = 16;

/// Serializable scheduler, region, and resampler snapshot (`SCHED` SaveState section).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct N64SchedulerState {
    pub config: N64Config,
    pub detected_pal: bool,
    pub frame_number: u64,
    pub rsp_cycle_rem: u32,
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

/// Clean-room Nintendo 64 system engine implementing [`Machine`] and [`DebugInspector`].
pub struct N64Machine {
    pub(crate) config: N64Config,
    pub(crate) cpu: Vr4300Cpu,
    #[cfg(feature = "wasm-jit")]
    pub(crate) wasm_jit: Vr4300WasmJitBackend,
    #[cfg(feature = "native-jit")]
    pub(crate) native_jit: Vr4300NativeJitBackend,
    #[cfg(feature = "native-jit")]
    use_native_jit: bool,
    pub(crate) bus: N64Bus,
    resampler: DrcResampler,
    cheats: CheatEngine,
    save_storage: Option<Box<dyn BlockStorage>>,
    mempak_storage: [Option<Box<dyn BlockStorage>>; 4],
    pub(crate) detected_pal: bool,
    pub(crate) media_fingerprint: [u8; 32],
    pub(crate) frame_number: u64,
    rsp_cycle_rem: u32,
    audio_scratch: Vec<f32>,
    pub(crate) last_gpu_cmd_count: u32,
    pub(crate) last_gpu_cmd_bytes: u32,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
    has_user_cart: bool,
}

impl Default for N64Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl N64Machine {
    /// Creates a new Nintendo 64 machine for CLI/native/testing use, preloaded with the
    /// clean-room synthetic N64 smoke `.z64` ROM.
    pub fn new() -> Self {
        Self::with_config(N64Config::default())
    }

    /// Creates a new Nintendo 64 machine configured for browser Web Workers (`WasmulatorN64`).
    pub fn new_for_wasm() -> Self {
        Self::with_config(N64Config::for_wasm())
    }

    /// Creates a new Nintendo 64 machine with Stage 2B Cranelift native JIT enabled.
    #[cfg(feature = "native-jit")]
    pub fn new_with_native_jit() -> Self {
        let mut m = Self::with_config(N64Config::default());
        m.set_native_jit_enabled(true);
        m
    }

    /// Creates a new Nintendo 64 machine with explicit [`N64Config`].
    pub fn with_config(config: N64Config) -> Self {
        let bus = N64Bus::new(config);
        let mut machine = Self {
            config,
            cpu: Vr4300Cpu::new(),
            #[cfg(feature = "wasm-jit")]
            wasm_jit: Vr4300WasmJitBackend::default(),
            #[cfg(feature = "native-jit")]
            native_jit: Vr4300NativeJitBackend::new(),
            #[cfg(feature = "native-jit")]
            use_native_jit: false,
            bus,
            resampler: DrcResampler::new(DrcConfig::new(
                44_100.0,
                CANONICAL_SAMPLE_RATE_HZ as f64,
            )),
            cheats: CheatEngine::new(),
            save_storage: None,
            mempak_storage: [None, None, None, None],
            detected_pal: false,
            media_fingerprint: [0u8; 32],
            frame_number: 0,
            rsp_cycle_rem: 0,
            audio_scratch: Vec::with_capacity(2048 * 2),
            last_gpu_cmd_count: 0,
            last_gpu_cmd_bytes: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
            has_user_cart: false,
        };
        // Preload built-in clean-room synthetic smoke ROM so cold `run_frame` works immediately.
        let smoke = build_synthetic_smoke_z64();
        if let Ok(cart) = CartridgeRom::open(Box::new(MemoryBlockStorage::new_read_only(smoke))) {
            machine.detected_pal = cart.header.is_pal();
            machine.media_fingerprint = cart.fingerprint;
            machine.bus.cart = cart;
        }
        machine.reset(ResetKind::Hard);
        machine
    }

    #[inline]
    pub const fn config(&self) -> N64Config {
        self.config
    }

    #[inline]
    pub const fn cpu(&self) -> &Vr4300Cpu {
        &self.cpu
    }

    #[inline]
    pub fn cpu_mut(&mut self) -> &mut Vr4300Cpu {
        &mut self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &N64Bus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut N64Bus {
        &mut self.bus
    }

    #[inline]
    pub const fn frame_number(&self) -> u64 {
        self.frame_number
    }

    #[cfg(feature = "wasm-jit")]
    #[inline]
    pub const fn wasm_jit(&self) -> &Vr4300WasmJitBackend {
        &self.wasm_jit
    }

    #[cfg(feature = "native-jit")]
    #[inline]
    pub const fn native_jit(&self) -> &Vr4300NativeJitBackend {
        &self.native_jit
    }

    /// Enables or disables Stage 2A `Vr4300WasmJitBackend` (`false` = Stage 1 IR cache).
    #[inline]
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        self.config.use_wasm_jit = enabled;
        #[cfg(feature = "wasm-jit")]
        self.wasm_jit.invalidate_all();
    }

    /// Enables or disables Stage 2B Cranelift native JIT (`Vr4300NativeJitBackend`).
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

    /// Returns `true` when effective region timing is PAL (`50.00 Hz`).
    #[inline]
    pub const fn effective_is_pal(&self) -> bool {
        match self.config.region {
            N64Region::Pal => true,
            N64Region::Ntsc => false,
            N64Region::Auto => self.detected_pal,
        }
    }

    /// Updates region timing (`Auto` / `Ntsc` / `Pal`).
    pub fn set_region(&mut self, region: N64Region) {
        self.config.region = region;
    }

    /// Selects RSP execution mode (`RspMode::Lle` default vs `RspMode::Hle`).
    pub fn set_rsp_mode(&mut self, mode: RspMode) {
        self.config.rsp_mode = mode;
        self.bus.rcp.set_rsp_mode(mode);
    }

    /// Selects RDP presentation mode (`WebGpuLle` default vs `Hle`).
    pub fn set_rdp_mode(&mut self, mode: N64RdpMode) {
        self.config.video.rdp_mode = mode;
        self.sync_rcp_video_config();
    }

    /// Enables or disables the 8 MiB Expansion Pak (`false` = 4 MiB standard RDRAM), performing
    /// a deterministic clean hard reset if the installed RDRAM size changes.
    pub fn set_expansion_pak(&mut self, enabled: bool) {
        if self.config.expansion_pak != enabled {
            self.config.expansion_pak = enabled;
            self.bus.mem.resize(self.config.rdram_bytes());
            self.reset(ResetKind::Hard);
        }
    }

    /// Updates N64 video/VI options (`1×–4×`, VI AA/divot, VI gamma, 16:9 widescreen).
    pub fn set_video_options(&mut self, mut options: N64VideoOptions) {
        options.internal_scale = clamp_internal_scale(options.internal_scale);
        self.config.video = options;
        self.sync_rcp_video_config();
    }

    #[inline]
    pub const fn video_options(&self) -> N64VideoOptions {
        self.config.video
    }

    /// Enables or disables LLE RDP software rasterization into RDRAM.
    pub fn set_software_rdp_enabled(&mut self, enabled: bool) {
        self.config.software_rdp_enabled = enabled;
        self.bus.rcp.rdp.sw_raster_enabled = enabled;
    }

    /// Selects the inserted accessory pak (`None` / `Mempak` / `Rumble`) for controller `port` (`0..4`).
    pub fn set_controller_pak(&mut self, port: u8, pak: N64PakKind) {
        let idx = port as usize;
        if idx < 4 {
            self.config.controller_paks[idx] = pak;
            self.bus.pif.set_controller_pak(idx, pak);
        }
    }

    /// Convenience helper to mount a `.z64`/`.v64`/`.n64` ROM byte buffer directly into Slot 0.
    pub fn load_rom_bytes(&mut self, bytes: Vec<u8>) -> Result<(), CoreError> {
        self.mount_media(
            media_slots::CARTRIDGE,
            Box::new(MemoryBlockStorage::new_read_only(bytes)),
        )
    }

    /// Exports raw persistent save bytes for Slot 1 (EEPROM/SRAM/FlashRAM) or Slots 2..=5 (32 KiB
    /// Controller Paks) for host OPFS persistence.
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::SAVE => {
                if self.bus.cart_save.use_flash || self.bus.cart_save.save_type == N64SaveType::FlashRam128k {
                    self.bus.cart_save.flash.data.clone()
                } else if self.bus.cart_save.save_type == N64SaveType::Sram32k || self.bus.cart_save.sram_dirty {
                    self.bus.cart_save.sram.clone()
                } else if self.bus.pif.eeprom_enabled {
                    let sz = self.bus.pif.eeprom_size.min(self.bus.pif.eeprom.len());
                    self.bus.pif.eeprom[..sz].to_vec()
                } else {
                    Vec::new()
                }
            }
            media_slots::MEMPAK1..=media_slots::MEMPAK4 => {
                let idx = usize::from(slot_id - media_slots::MEMPAK1);
                self.bus.pif.mempaks[idx].clone()
            }
            _ => Vec::new(),
        }
    }

    #[inline]
    pub fn is_persistent_dirty(&self) -> bool {
        self.bus.pif.eeprom_dirty
            || self.bus.cart_save.is_dirty()
            || self.bus.pif.any_mempak_dirty()
    }

    fn sync_rcp_video_config(&mut self) {
        let (_, vh) = self.bus.vi.active_dimensions();
        self.bus
            .rcp
            .set_video_config(self.config.video.to_rcp_video_config(vh));
        self.bus.rcp.rdp.sw_raster_enabled = self.config.software_rdp_enabled;
        self.bus.rcp.set_rsp_mode(self.config.rsp_mode);
    }

    fn invalidate_all_cpu_caches(&mut self) {
        self.cpu.invalidate_all();
        #[cfg(feature = "wasm-jit")]
        self.wasm_jit.invalidate_all();
        #[cfg(feature = "native-jit")]
        self.native_jit.invalidate_all();
    }

    fn flush_smc_invalidations(&mut self) {
        if self.bus.mem.full_icache_dirty {
            self.invalidate_all_cpu_caches();
            self.bus.mem.full_icache_dirty = false;
            self.bus.mem.sp_dmem_icache_dirty = false;
            self.bus.mem.sp_imem_icache_dirty = false;
            self.bus.mem.smc_any = false;
            self.bus.mem.smc_pages.fill(0);
            return;
        }
        if self.bus.mem.sp_dmem_icache_dirty {
            self.bus.mem.sp_dmem_icache_dirty = false;
            self.cpu.invalidate_page(0x0400_0000);
            #[cfg(feature = "wasm-jit")]
            self.wasm_jit.invalidate_page(0x0400_0000);
            #[cfg(feature = "native-jit")]
            self.native_jit.invalidate_page(0x0400_0000);
        }
        if self.bus.mem.sp_imem_icache_dirty {
            self.bus.mem.sp_imem_icache_dirty = false;
            self.cpu.invalidate_page(0x0400_1000);
            #[cfg(feature = "wasm-jit")]
            self.wasm_jit.invalidate_page(0x0400_1000);
            #[cfg(feature = "native-jit")]
            self.native_jit.invalidate_page(0x0400_1000);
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
            let base = word_idx << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let phys = ((base + tz) << PAGE_SHIFT) as u32;
                self.cpu.invalidate_page(phys);
                #[cfg(feature = "wasm-jit")]
                self.wasm_jit.invalidate_page(phys);
                #[cfg(feature = "native-jit")]
                self.native_jit.invalidate_page(phys);
                w &= w - 1;
            }
        }
        self.bus.mem.smc_any = false;
    }

    /// Proves whether the VR4300i CPU is currently in a 100% deterministic read-only spin-wait
    /// loop (e.g. polling `VI_V_CURRENT` or a VBlank RDRAM flag) whose entire architectural state
    /// `(PC, GPR[0..32], HI, LO, LL, COP0 Status/Cause/EPC)` repeats identically after `period`
    /// (`<= MAX_SPIN_LOOP_INSNS`) cycles with ZERO stores, ZERO COP0/COP1/LL/SC ops, and ZERO
    /// time-varying MMIO reads. When proven, advances the exact maximum integer multiple of
    /// `period` strictly before the end of the scanline, next COP0 timer IRQ, or AI FIFO shift.
    ///
    /// Returns the total cycles advanced (`probe_cycles + skipped_cycles`), or `0` if ineligible.
    fn try_fast_forward_spin_loop(
        &mut self,
        remaining_in_line: u32,
        pending_ai_cycles: u32,
        is_pal: bool,
    ) -> u32 {
        if remaining_in_line < MAX_SPIN_LOOP_INSNS * 2
            || !self.bus.rcp.rsp.is_halted()
            || self.bus.mi_irq_pending()
            || !self.breakpoints.is_empty()
        {
            return 0;
        }
        let state = self.cpu.state();
        if state.in_delay_slot || state.halted {
            return 0;
        }
        let pc0 = state.pc;
        // Restrict to direct-mapped KSEG0/KSEG1 so no TLB fault/mutation can occur.
        if (pc0 & 0xFFFF_FFFF_C000_0000) != 0xFFFF_FFFF_8000_0000 || (pc0 & 3) != 0 {
            return 0;
        }

        // Bound skip strictly before next COP0 Compare timer IRQ or AI FIFO shift.
        let mut max_safe = remaining_in_line;
        if let Some(timer_cyc) = state.cop0.cycles_until_timer_irq() {
            max_safe = max_safe.min(timer_cyc.saturating_sub(1));
        }
        if let Some(ai_cyc) = self.bus.ai.cycles_until_fifo_event(is_pal) {
            max_safe = max_safe.min(ai_cyc.saturating_sub(pending_ai_cycles.saturating_add(1)));
        }
        if max_safe < MAX_SPIN_LOOP_INSNS * 2 {
            return 0;
        }

        let gpr0 = state.gpr;
        let hi0 = state.hi;
        let lo0 = state.lo;
        let ll0 = state.ll_bit;
        let status0 = state.cop0.status();
        let cause0 = state.cop0.cause();
        let epc0 = state.cop0.epc();

        self.flush_smc_invalidations();
        self.bus.yield_requested = false;
        self.bus.non_poll_activity = false;

        let mut probe_cycles = 0u32;
        for _ in 0..MAX_SPIN_LOOP_INSNS {
            let cur_pc = self.cpu.pc();
            if (cur_pc & 0xFFFF_FFFF_C000_0000) != 0xFFFF_FFFF_8000_0000 || (cur_pc & 3) != 0 {
                break;
            }
            let raw = self.bus.peek32((cur_pc as u32) & 0x1FFF_FFFF);
            let op = raw >> 26;
            // Disallow COP0 (e.g. `mfc0 Count`/`Random`, `eret`), COP1 FPU, and LL/SC ops.
            if op == 0x10 || op == 0x11 || op == 0x30 || op == 0x34 || op == 0x38 || op == 0x3C {
                break;
            }
            let ran = self.cpu.step(&mut self.bus).max(1);
            probe_cycles = probe_cycles.saturating_add(ran);
            if self.bus.non_poll_activity || self.bus.yield_requested || probe_cycles >= max_safe {
                break;
            }
            let st = self.cpu.state();
            if !st.in_delay_slot && st.pc == pc0 {
                if st.gpr == gpr0
                    && st.hi == hi0
                    && st.lo == lo0
                    && st.ll_bit == ll0
                    && st.cop0.status() == status0
                    && st.cop0.cause() == cause0
                    && st.cop0.epc() == epc0
                {
                    let rem_after = max_safe.saturating_sub(probe_cycles);
                    let skip = (rem_after / probe_cycles) * probe_cycles;
                    if skip > 0 {
                        self.cpu.state_mut().advance_cycles(skip);
                        return probe_cycles.saturating_add(skip);
                    }
                }
                break;
            }
        }
        probe_cycles
    }

    fn execute_cpu_quantum(&mut self, max_cycles: u32) -> u32 {
        self.flush_smc_invalidations();
        self.bus.yield_requested = false;

        #[cfg(feature = "native-jit")]
        if self.use_native_jit {
            return self
                .cpu
                .step_with_executor(&mut self.native_jit, &mut self.bus, max_cycles);
        }

        #[cfg(feature = "wasm-jit")]
        if self.config.use_wasm_jit {
            return self
                .cpu
                .step_with_executor(&mut self.wasm_jit, &mut self.bus, max_cycles);
        }

        self.cpu.step_block(&mut self.bus, max_cycles)
    }

    fn step_rcp_and_ai(&mut self, cpu_cycles: u32, is_pal: bool, record_audio: bool) {
        // RSP runs at 62.5 MHz = 2/3 of VR4300i 93.75 MHz PClock.
        if !self.bus.rcp.rsp.is_halted() {
            let num = cpu_cycles.saturating_mul(2).saturating_add(self.rsp_cycle_rem);
            let rsp_cycles = num / 3;
            self.rsp_cycle_rem = num % 3;
            if rsp_cycles > 0 {
                let _ = self.bus.rcp.step_rsp(&mut self.bus.mem, rsp_cycles);
                self.bus.sync_rcp_interrupts();
            }
        }

        if record_audio
            && self.bus.ai.step_cycles(
                cpu_cycles,
                is_pal,
                &self.bus.mem.rdram,
                &mut self.audio_scratch,
            )
        {
            self.bus.raise_mi_intr(mi_intr::AI);
        }
    }

    fn flush_audio_frame(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let is_pal = self.effective_is_pal();
        let in_rate = f64::from(self.bus.ai.sample_rate_hz(is_pal));
        let raw_out = sink.sample_rate_hz();
        let out_rate = f64::from(if raw_out == 0 {
            CANONICAL_SAMPLE_RATE_HZ
        } else {
            raw_out.max(8_000)
        });
        self.resampler.set_rates(in_rate, out_rate);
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

    /// Applies active N64 GameShark + Big-Endian Raw RAM cheats directly to RDRAM in a single
    /// Big-Endian pass preserving exact table order (zero per-frame allocation or LE corruption).
    fn apply_active_ram_cheats(&mut self) {
        if !self.cheats.table().has_active_cheats() {
            return;
        }
        self.cheats.apply_frame_ram_cheats(
            &mut self.bus.mem,
            |mem, region_id, addr, width| {
                if region_id != 0 {
                    return None;
                }
                let off = (addr & 0x007F_FFFF) as usize;
                let n = width.byte_len();
                if off + n > mem.rdram.len() {
                    return None;
                }
                Some(match width {
                    CheatWidth::U8 => u32::from(mem.read_rdram_u8(off)),
                    CheatWidth::U16 => u32::from(mem.read_rdram_u16_be(off)),
                    CheatWidth::U32 => mem.read_rdram_u32_be(off),
                })
            },
            |mem, region_id, addr, val, width| {
                if region_id != 0 {
                    return;
                }
                let off = (addr & 0x007F_FFFF) as usize;
                let n = width.byte_len();
                if off + n > mem.rdram.len() {
                    return;
                }
                match width {
                    CheatWidth::U8 => mem.write_rdram_u8_smc(off, val as u8),
                    CheatWidth::U16 => mem.write_rdram_u16_be_smc(off, val as u16),
                    CheatWidth::U32 => mem.write_rdram_u32_be_smc(off, val),
                }
            },
        );
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let pc32 = self.cpu.pc() as u32;
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled && bp.cpu_id == 0 && bp.kind == BreakpointKind::Execute && bp.addr == pc32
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

impl Machine for N64Machine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        match (self.effective_is_pal(), self.config.expansion_pak) {
            (false, true) => &N64_DESCRIPTOR,
            (false, false) => &N64_NTSC_4MB_DESCRIPTOR,
            (true, true) => &N64_PAL_DESCRIPTOR,
            (true, false) => &N64_PAL_4MB_DESCRIPTOR,
        }
    }

    fn reset(&mut self, kind: ResetKind) {
        if kind == ResetKind::Hard {
            self.frame_number = 0;
            self.rsp_cycle_rem = 0;
            self.resampler.reset();
            self.audio_scratch.clear();
            self.bus.mem.resize(self.config.rdram_bytes());
        }
        self.bus.reset();
        self.sync_rcp_video_config();

        // Execute Clean-Room HLE PIF Boot (zero proprietary PIF ROM or CIC keys!).
        let is_pal = self.effective_is_pal();
        apply_hle_pif_boot(
            self.cpu.state_mut(),
            &mut self.bus.mem.rdram,
            &mut self.bus.rcp.rsp.dmem,
            &self.bus.cart,
            is_pal,
            kind,
        );
        self.bus.mem.mark_all_dirty();
        self.invalidate_all_cpu_caches();
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        // Apply active N64 GameShark + Big-Endian Raw RAM cheats at frame boundary.
        self.apply_active_ram_cheats();

        // Update 4P Joybus inputs (buttons + octagonal-clamped analog stick).
        self.bus.pif.update_input(ctx.input);

        // Prepare RCP per-frame staging buffers.
        self.sync_rcp_video_config();
        self.bus.rcp.set_primary_fb_addr(self.bus.vi.origin);
        self.bus.rcp.begin_frame();
        self.audio_scratch.clear();

        let is_pal = self.effective_is_pal();
        let total_lines = if is_pal {
            N64_PAL_SCANLINES
        } else {
            N64_NTSC_SCANLINES
        };
        let frame_cycles = if is_pal {
            N64_PAL_CYCLES_PER_FRAME
        } else {
            N64_NTSC_CYCLES_PER_FRAME
        };
        let base_cycles_per_line = frame_cycles / u32::from(total_lines);
        let extra_cycles = frame_cycles % u32::from(total_lines);

        let mut total_cycles = 0u64;
        let mut total_instrs = 0u64;

        for line in 0..total_lines {
            if self.bus.vi.set_scanline(line, is_pal) {
                self.bus.raise_mi_intr(mi_intr::VI);
            }

            let line_budget = base_cycles_per_line + u32::from(line < extra_cycles as u16);
            let mut line_ran = 0u32;
            let mut probed_this_line = false;

            while line_ran < line_budget {
                let left = line_budget - line_ran;
                let rsp_halted = self.bus.rcp.rsp.is_halted();
                let ran = if rsp_halted && !probed_this_line && left >= SPIN_PROBE_SLICE_CYCLES * 2
                {
                    probed_this_line = true;
                    let first_cap = match self.bus.ai.cycles_until_fifo_event(is_pal) {
                        Some(ai_cyc) => ai_cyc.clamp(1, SPIN_PROBE_SLICE_CYCLES),
                        None => SPIN_PROBE_SLICE_CYCLES,
                    };
                    self.bus.non_poll_activity = false;
                    let first = self.execute_cpu_quantum(first_cap).max(1);
                    if !self.bus.non_poll_activity && !self.bus.yield_requested {
                        let ff = self.try_fast_forward_spin_loop(
                            left.saturating_sub(first),
                            first,
                            is_pal,
                        );
                        first.saturating_add(ff)
                    } else {
                        first
                    }
                } else {
                    let cap = if rsp_halted {
                        // When RSP is halted, run the full remaining scanline (clamped only to
                        // any imminent AI FIFO shift event so `MI_INTR_AI` fires on time).
                        match self.bus.ai.cycles_until_fifo_event(is_pal) {
                            Some(ai_cyc) => ai_cyc.clamp(1, left),
                            None => left,
                        }
                    } else {
                        CPU_QUANTUM_CYCLES
                    };
                    let rem = left.clamp(1, cap);
                    self.execute_cpu_quantum(rem).max(1)
                };
                self.step_rcp_and_ai(ran, is_pal, true);
                total_cycles = total_cycles.saturating_add(u64::from(ran));
                total_instrs = total_instrs.saturating_add(u64::from(ran));
                line_ran = line_ran.saturating_add(ran);
            }
        }

        self.bus.vi.end_frame();
        self.sync_rcp_video_config();
        self.bus.rcp.set_primary_fb_addr(self.bus.vi.origin);

        // Emit deterministic dual-mode WGP1 `ShaderPipelineId::N64Rdp` (`4`) stream on presented frames.
        let gpu_command_bytes = if ctx.present_video {
            if let Some(gpu_buf) = ctx.gpu_commands.as_deref_mut() {
                self.bus
                    .rcp
                    .emit_gpu_commands(gpu_buf, ShaderPipelineId::N64Rdp);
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

        // Present VI RGBA8888 2D display surface from RDRAM when requested.
        if ctx.present_video {
            self.bus
                .vi
                .present_frame(&self.bus.mem.rdram, ctx.video, &self.config.video);
        }

        // Resample stereo AI PCM through 16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler.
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
            rumble: self.bus.pif.rumble_state(),
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.pif.update_input(ctx.input);
        let is_pal = self.effective_is_pal();
        let has_bp = self.breakpoints.iter().any(|bp| bp.enabled);
        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.mem.track_mem_access = has_mem_bp;

        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut hit_bp = None;

        while cycles < max_cycles {
            if !has_bp {
                let rem = (max_cycles - cycles).clamp(1, CPU_QUANTUM_CYCLES);
                let ran = self.execute_cpu_quantum(rem).max(1);
                self.step_rcp_and_ai(ran, is_pal, false);
                cycles = cycles.saturating_add(ran);
                instrs = instrs.saturating_add(ran);
            } else {
                self.flush_smc_invalidations();
                self.bus.mem.last_mem_access = None;
                let ran = self.cpu.step(&mut self.bus).max(1);
                self.step_rcp_and_ai(ran, is_pal, false);
                cycles = cycles.saturating_add(ran);
                instrs = instrs.saturating_add(1);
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
        self.bus.pif.update_input(ctx.input);
        self.flush_smc_invalidations();

        if let Some(p) = probe {
            let snap = self.cpu.trace_snapshot(&self.bus);
            let mut regs16 = [0u32; 16];
            for (dst, &src) in regs16.iter_mut().zip(snap.gpr.iter().take(16)) {
                *dst = src as u32;
            }
            let rec = CpuTraceRecord {
                cpu_id: 0,
                cycle: snap.cycles,
                pc: snap.pc as u32,
                opcode: snap.opcode,
                regs: regs16,
                flags: self.cpu.cop0().status(),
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
        let is_pal = self.effective_is_pal();
        self.step_rcp_and_ai(ran, is_pal, false);

        self.bus.mem.track_mem_access = false;
        let hit_bp = if has_mem_bp {
            self.bus
                .mem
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
            media_slots::CARTRIDGE => {
                let mut cart = CartridgeRom::open(storage)?;
                cart.sync_rom_cheats(self.cheats.table().entries());
                self.detected_pal = cart.header.is_pal();
                self.media_fingerprint = cart.fingerprint;

                // Configure auto-detected save hardware from Advanced Homebrew Header if specified.
                let save_type = cart
                    .header
                    .homebrew_save_type
                    .unwrap_or(N64SaveType::Eeprom16k);
                self.bus.pif.configure_eeprom(save_type);
                self.bus.cart_save.set_save_type(save_type);
                self.bus.cart = cart;
                self.has_user_cart = true;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::SAVE => {
                if !storage.is_empty() {
                    let raw = storage.read_all()?;
                    match raw.len() {
                        n if n <= N64_EEPROM_4K_BYTES => {
                            self.bus.pif.load_eeprom_bytes(&raw);
                            self.bus.cart_save.set_save_type(N64SaveType::Eeprom4k);
                        }
                        n if n <= N64_EEPROM_16K_BYTES => {
                            self.bus.pif.load_eeprom_bytes(&raw);
                            self.bus.cart_save.set_save_type(N64SaveType::Eeprom16k);
                        }
                        n if n <= N64_SRAM_SIZE_BYTES => {
                            self.bus.cart_save.load_sram(&raw);
                            self.bus.pif.configure_eeprom(N64SaveType::Sram32k);
                        }
                        _ => {
                            self.bus.cart_save.load_flash(&raw);
                            self.bus.pif.configure_eeprom(N64SaveType::FlashRam128k);
                        }
                    }
                }
                self.save_storage = Some(storage);
                Ok(())
            }
            media_slots::MEMPAK1..=media_slots::MEMPAK4 => {
                let idx = usize::from(slot_id - media_slots::MEMPAK1);
                if !storage.is_empty() {
                    let raw = storage.read_all()?;
                    self.bus.pif.load_mempak_bytes(idx, &raw);
                }
                self.mempak_storage[idx] = Some(storage);
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CARTRIDGE => {
                let _ = self.flush_persistent_storage();
                self.has_user_cart = false;
                let smoke = build_synthetic_smoke_z64();
                let cart = CartridgeRom::open(Box::new(MemoryBlockStorage::new_read_only(smoke)))?;
                self.detected_pal = cart.header.is_pal();
                self.media_fingerprint = cart.fingerprint;
                self.bus.cart = cart;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::SAVE => {
                let _ = self.flush_persistent_storage();
                self.save_storage = None;
                Ok(())
            }
            media_slots::MEMPAK1..=media_slots::MEMPAK4 => {
                let _ = self.flush_persistent_storage();
                let idx = usize::from(slot_id - media_slots::MEMPAK1);
                self.mempak_storage[idx] = None;
                self.bus.pif.mempaks[idx].fill(0);
                self.bus.pif.mempak_dirty[idx] = false;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // 1. MAIN_RAM: raw 4/8 MiB RDRAM zero-serde memcpy (matched by RewindBuffer SparseDirtyXorLz4!)
        writer.write_section_bytes("MAIN_RAM", 1, &self.bus.mem.rdram)?;

        // 2. CPU: pure guest-only Vr4300State (GPR/COP0/TLB/COP1 FPU; excludes IR & JIT caches)
        writer.write_section_serde("CPU", 1, self.cpu.state())?;

        // 3. RCP: guest-only RSP (DMEM/IMEM/GPR/VU/ASP) + RDP (regs/TMEM/state) + N64VideoConfig
        writer.write_section_serde("RCP", 1, &self.bus.rcp)?;

        // 4. PERIPH: MI, RDRAM regs, RI, PI, VI, AI, SI/PIF/Joybus/EEPROM/Mempaks, SRAM/FlashRAM
        let periph = self.bus.peripherals_snapshot();
        writer.write_section_serde("PERIPH", 1, &periph)?;

        // 5. SCHED: config, region, frame_number, rsp remainder, media_fingerprint, resampler
        let sched = N64SchedulerState {
            config: self.config,
            detected_pal: self.detected_pal,
            frame_number: self.frame_number,
            rsp_cycle_rem: self.rsp_cycle_rem,
            media_fingerprint: self.media_fingerprint,
            resampler: self.resampler.snapshot(),
        };
        writer.write_section_serde("SCHED", 1, &sched)?;

        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::N64, N64_SCHEMA_VERSION)?;

        // Decode and validate all sections BEFORE mutating `self` (atomic on error).
        let (ram_ver, ram_bytes) = reader.read_section_bytes("MAIN_RAM")?;
        if ram_ver != 1 || (ram_bytes.len() != N64_RDRAM_4MB && ram_bytes.len() != N64_RDRAM_8MB) {
            return Err(CoreError::InvalidState(format!(
                "invalid MAIN_RAM savestate section (ver={ram_ver}, len={})",
                ram_bytes.len()
            )));
        }

        let cpu_state: Vr4300State = reader.read_section_exact_version("CPU", 1)?;
        let mut rcp: Rcp = reader.read_section_exact_version("RCP", 1)?;
        rcp.post_load_restore();

        let periph: N64PeripheralsSnapshot = reader.read_section_exact_version("PERIPH", 1)?;
        let sched: N64SchedulerState = reader.read_section_exact_version("SCHED", 1)?;

        // Commit validated snapshot atomically.
        self.bus.mem.resize(ram_bytes.len());
        self.bus.mem.rdram.copy_from_slice(ram_bytes);
        self.bus.mem.mark_all_dirty();

        self.cpu.load_state(cpu_state);
        self.invalidate_all_cpu_caches();

        self.bus.rcp = rcp;
        self.bus.restore_peripherals(periph);

        // Preserve host-only JIT execution toggles while restoring guest-relevant state.
        let keep_wasm_jit = self.config.use_wasm_jit;
        let keep_sw_rdp = self.config.software_rdp_enabled;
        self.config = sched.config;
        self.config.use_wasm_jit = keep_wasm_jit;
        self.config.software_rdp_enabled = keep_sw_rdp;
        self.config.expansion_pak = ram_bytes.len() == N64_RDRAM_8MB;
        self.sync_rcp_video_config();

        self.detected_pal = sched.detected_pal;
        self.frame_number = sched.frame_number;
        self.rsp_cycle_rem = sched.rsp_cycle_rem;
        self.media_fingerprint = sched.media_fingerprint;
        self.resampler.restore(&sched.resampler);
        self.audio_scratch.clear();
        self.bus.mem.full_icache_dirty = false;
        self.bus.mem.sp_dmem_icache_dirty = false;
        self.bus.mem.sp_imem_icache_dirty = false;
        self.bus.mem.smc_any = false;
        self.bus.mem.smc_pages.fill(0);

        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.mem.take_dirty_pages_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.cheats.replace_table(cheats.clone());
        self.bus.cart.sync_rom_cheats(cheats.entries());
        self.apply_active_ram_cheats();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if self.bus.pif.eeprom_dirty || self.bus.cart_save.is_dirty() {
            let blob = self.export_media_bytes(media_slots::SAVE);
            if let Some(store) = self.save_storage.as_mut() {
                if store.is_writable() && !blob.is_empty() {
                    let _ = store.write_at(0, &blob)?;
                    store.flush()?;
                }
            }
            self.bus.pif.eeprom_dirty = false;
            self.bus.cart_save.sram_dirty = false;
            self.bus.cart_save.flash.dirty = false;
        }

        for idx in 0..4usize {
            if self.bus.pif.mempak_dirty[idx] {
                if let Some(store) = self.mempak_storage[idx].as_mut() {
                    if store.is_writable() {
                        let data = &self.bus.pif.mempaks[idx];
                        let write_len = data.len().min(N64_MEMPAK_SIZE_BYTES);
                        let _ = store.write_at(0, &data[..write_len])?;
                        store.flush()?;
                    }
                }
                self.bus.pif.mempak_dirty[idx] = false;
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
