// SPDX-License-Identifier: MIT
//! Complete clean-room Sega 32X (MARS) Quad-CPU System Engine ([`Sega32xMachine`]) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`]:
//! - Motorola 68000 (`7.67 MHz` NTSC / `7.60 MHz` PAL) + Zilog Z80 (`3.58 MHz` / `3.55 MHz`)
//!   + Master & Slave Hitachi SH-2 (`23.01 MHz` / `22.80 MHz` = `3×` 68k clock).
//! - Supports all 3 SH-2 execution tiers with bit-exact parity:
//!   - Stage 1 IR Superblock Cache (`DecodedBlockCache`, default)
//!   - Stage 2A `wasm-jit` (`Sh2WasmJitBackend`)
//!   - Stage 2B Cranelift `native-jit` (`Sh2NativeJitBackend`)
//! - 32X SuperVDP composited scanline-by-scanline with `MdVdp::render_scanline_with_backdrop`.
//! - Dual-channel 12-bit 32X PWM audio mixed with YM2612 + SN76489 into `MdAudio`'s 48 kHz
//!   16-tap+ SIMD windowed-Sinc `DrcResampler`.
//! - Guest-only `WMLT` TLV SaveState (`SEGA32X_SCHEMA_VERSION = 1`) + Adaptive Dirty-Page
//!   XOR+`lz4` Rewind (`584 KiB` contiguous `"MAIN_RAM"` section) + `Sega32xActionReplayDecoder`
//!   & Mega Drive CoW ROM cheats.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatTable, CheatWidth, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, Machine, PixelFormat, ResetKind,
    SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_m68k::{CpuM68k, M68kSaveState};
#[cfg(any(feature = "wasm-jit", feature = "native-jit"))]
use wasmulator_cpu_sh2::BlockExecutor;
#[cfg(feature = "native-jit")]
use wasmulator_cpu_sh2::Sh2NativeJitBackend;
#[cfg(feature = "wasm-jit")]
use wasmulator_cpu_sh2::Sh2WasmJitBackend;
use wasmulator_cpu_sh2::{CpuSh2, Sh2Cpu, Sh2State, PAGE_SHIFT};
use wasmulator_cpu_z80::{CpuZ80, CPU_Z80_STATE_BYTES};
use wasmulator_md::{
    CartridgeSaveState, MdAudioSaveState, MdCartridge, MdInputSaveState, VdpSaveState,
    MD_MASTER_CYCLES_PER_FM_SAMPLE, MD_WRAM_BYTES, MD_Z80_RAM_BYTES,
};
use wasmulator_runtime::{CheatEngine, SEGA32X_CHEAT_REGION_M68K_WRAM, SEGA32X_CHEAT_REGION_SDRAM};

use crate::boot::MarsHeader;
use crate::bus::{
    dirty_page_base, Sega32xBus, Sega32xSh2BusView, Sega32xZ80BusView, BUS_WRITER_EXTERNAL,
    BUS_WRITER_MASTER, BUS_WRITER_SLAVE, SEGA32X_MAIN_RAM_TOTAL_BYTES,
};
use crate::mars::MarsRegs;
use crate::profile::{
    descriptor_for_region, media_slots, Sega32xConfig, Sega32xEffectiveRegion, Sega32xPadMode,
    Sega32xRegion, Sega32xVideoOptions, SEGA32X_ACTIVE_MASTER_CYCLES_PER_LINE,
    SEGA32X_DISPLAY_MAX_HEIGHT, SEGA32X_DISPLAY_MAX_WIDTH, SEGA32X_DRAM_BANK_BYTES,
    SEGA32X_HBLANK_MASTER_CYCLES_PER_LINE, SEGA32X_M68K_CLOCK_DIV, SEGA32X_SDRAM_BYTES,
    SEGA32X_SH2_MASTER_DEN, SEGA32X_SH2_MASTER_NUM, SEGA32X_Z80_CLOCK_DIV,
};
use crate::pwm::Sega32xPwmSaveState;
use crate::smoke_rom::build_synthetic_32x_smoke_rom;
use crate::vdp::Sega32xVdpSaveState;

/// Current `WMLT` SaveState schema version for `SystemId::Sega32x`.
pub const SEGA32X_SCHEMA_VERSION: u16 = 1;

/// SH-2 interleaving quantum inside a single FM-sample slice (`432` SH-2 cycles / 4 = `108` cycles).
const SH2_INTERLEAVE_QUANTUM: u32 = 108;

/// Serializable scheduler & Mega Drive bus metadata (`"META"` TLV section).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Sega32xMetaSaveState {
    frame_number: u64,
    config: Sega32xConfig,
    effective_region: Sega32xEffectiveRegion,
    m68k_master_accum: u32,
    z80_master_accum: u32,
    sh2_master_accum: u32,
    z80_busreq: bool,
    z80_reset: bool,
    z80_bank: u16,
    z80_int_lines: u8,
    tmss_latch: [u8; 4],
    pending_audio_master_cycles: u32,
    dma_stall_master_cycles: u32,
    current_scanline: u16,
    line_master_offset: u32,
    using_built_in_smoke: bool,
}

/// Complete Sega 32X (MARS) Quad-CPU system engine implementing [`Machine`] & [`DebugInspector`].
pub struct Sega32xMachine {
    pub(crate) config: Sega32xConfig,
    pub(crate) m68k: CpuM68k,
    pub(crate) z80: CpuZ80,
    pub(crate) master_sh2: Sh2Cpu,
    pub(crate) slave_sh2: Sh2Cpu,
    #[cfg(feature = "wasm-jit")]
    pub(crate) master_wasm_jit: Sh2WasmJitBackend,
    #[cfg(feature = "wasm-jit")]
    pub(crate) slave_wasm_jit: Sh2WasmJitBackend,
    #[cfg(feature = "native-jit")]
    pub(crate) master_native_jit: Sh2NativeJitBackend,
    #[cfg(feature = "native-jit")]
    pub(crate) slave_native_jit: Sh2NativeJitBackend,
    #[cfg(feature = "native-jit")]
    pub(crate) use_native_jit: bool,

    pub(crate) bus: Sega32xBus,
    pub(crate) frame_number: u64,
    m68k_master_accum: u32,
    z80_master_accum: u32,
    sh2_master_accum: u32,
    z80_int_lines: u8,
    current_scanline: u16,
    using_built_in_smoke: bool,

    cheats: CheatEngine,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for Sega32xMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl Sega32xMachine {
    /// Creates a new Sega 32X machine preloaded with the clean-room `BuiltInSmoke` `.32x` workload.
    pub fn new() -> Self {
        Self::with_config(Sega32xConfig::default())
    }

    /// Creates a new Sega 32X machine configured for browser Web Worker execution (`Wasmulator32x`).
    pub fn new_for_wasm() -> Self {
        Self::with_config(Sega32xConfig::for_wasm())
    }

    /// Creates a new Sega 32X machine with explicit [`Sega32xConfig`].
    pub fn with_config(config: Sega32xConfig) -> Self {
        let effective = match config.region {
            Sega32xRegion::Auto | Sega32xRegion::NtscU => Sega32xEffectiveRegion::NtscU,
            Sega32xRegion::NtscJ => Sega32xEffectiveRegion::NtscJ,
            Sega32xRegion::Pal => Sega32xEffectiveRegion::Pal,
        };
        let mut bus = Sega32xBus::new(effective, config.video_options.composite_blend);
        bus.md.input.pad_mode = config.pad_mode;

        let mut machine = Self {
            config,
            m68k: CpuM68k::new(),
            z80: CpuZ80::new(),
            master_sh2: CpuSh2::new_master(),
            slave_sh2: CpuSh2::new_slave(),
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
            bus,
            frame_number: 0,
            m68k_master_accum: 0,
            z80_master_accum: 0,
            sh2_master_accum: 0,
            z80_int_lines: 0,
            current_scanline: 0,
            using_built_in_smoke: true,
            cheats: CheatEngine::new(),
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };

        let smoke = build_synthetic_32x_smoke_rom();
        let _ = machine.load_cartridge_bytes_internal(&smoke, true);
        machine
    }

    // ---- Accessors & Runtime Configuration ----

    #[inline]
    pub const fn config(&self) -> Sega32xConfig {
        self.config
    }

    #[inline]
    pub const fn effective_region(&self) -> Sega32xEffectiveRegion {
        self.bus.md.effective_region
    }

    #[inline]
    pub const fn m68k(&self) -> &CpuM68k {
        &self.m68k
    }

    #[inline]
    pub fn m68k_mut(&mut self) -> &mut CpuM68k {
        &mut self.m68k
    }

    #[inline]
    pub const fn z80(&self) -> &CpuZ80 {
        &self.z80
    }

    #[inline]
    pub fn z80_mut(&mut self) -> &mut CpuZ80 {
        &mut self.z80
    }

    #[inline]
    pub const fn master_sh2(&self) -> &Sh2Cpu {
        &self.master_sh2
    }

    #[inline]
    pub fn master_sh2_mut(&mut self) -> &mut Sh2Cpu {
        &mut self.master_sh2
    }

    #[inline]
    pub const fn slave_sh2(&self) -> &Sh2Cpu {
        &self.slave_sh2
    }

    #[inline]
    pub fn slave_sh2_mut(&mut self) -> &mut Sh2Cpu {
        &mut self.slave_sh2
    }

    #[inline]
    pub const fn bus(&self) -> &Sega32xBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut Sega32xBus {
        &mut self.bus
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

    /// Enables or disables Stage 2A `Sh2WasmJitBackend` (`false` = Stage 1 `DecodedBlockCache`).
    pub fn set_use_wasm_jit(&mut self, enabled: bool) {
        self.config.use_wasm_jit = enabled;
    }

    #[inline]
    pub const fn use_wasm_jit(&self) -> bool {
        self.config.use_wasm_jit
    }

    /// Enables or disables Stage 2B Cranelift native JIT (`Sh2NativeJitBackend`).
    #[cfg(feature = "native-jit")]
    pub fn set_use_native_jit(&mut self, enabled: bool) {
        self.use_native_jit = enabled;
    }

    #[cfg(feature = "native-jit")]
    #[inline]
    pub const fn use_native_jit(&self) -> bool {
        self.use_native_jit
    }

    fn resolve_effective_region(&self) -> Sega32xEffectiveRegion {
        match self.config.region {
            Sega32xRegion::Auto => self
                .bus
                .md
                .cart
                .as_ref()
                .map_or(Sega32xEffectiveRegion::NtscU, |c| c.header.detected_region),
            Sega32xRegion::NtscU => Sega32xEffectiveRegion::NtscU,
            Sega32xRegion::NtscJ => Sega32xEffectiveRegion::NtscJ,
            Sega32xRegion::Pal => Sega32xEffectiveRegion::Pal,
        }
    }

    /// Sets user region preference (`Auto`, `NtscU`, `NtscJ`, `Pal`).
    /// Returns `true` if the resolved active region changed (so WASM bridge can clear rewind).
    pub fn set_region(&mut self, setting: Sega32xRegion) -> bool {
        self.config.region = setting;
        let next = self.resolve_effective_region();
        if next != self.bus.md.effective_region {
            let pal_changed = next.is_pal() != self.bus.md.effective_region.is_pal();
            self.bus.md.effective_region = next;
            self.bus.md.vdp.is_pal = next.is_pal();
            self.bus.vdp32x.is_pal = next.is_pal();
            if pal_changed {
                self.bus.md.audio.reconfigure_region(next);
            }
            return true;
        }
        false
    }

    /// Selects 3-button (`false`) or 6-button (`true`) pad protocol on Ports 1–4.
    pub fn set_pad_mode(&mut self, six_button: bool) {
        let mode = Sega32xPadMode::from_six_button(six_button);
        self.config.pad_mode = mode;
        self.bus.md.input.pad_mode = mode;
    }

    /// Updates Sega 32X video options (composite/dither blend toggle) immediately without reset.
    pub fn set_video_options(&mut self, options: Sega32xVideoOptions) {
        self.config.video_options = options;
        self.bus.vdp32x.composite_blend = options.composite_blend;
    }

    pub fn video_options_json(&self) -> String {
        self.config.video_options.to_json()
    }

    /// Exports raw bytes for a media slot (`0 = CARTRIDGE`, `1 = SAVE`).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        let Some(cart) = self.bus.md.cart.as_ref() else {
            return Vec::new();
        };
        match slot_id {
            media_slots::CARTRIDGE => cart.rom.clone(),
            media_slots::SAVE => cart.export_save_bytes(),
            _ => Vec::new(),
        }
    }

    /// Unmounts an optional local BYO boot ROM (`"32x-g"`, `"32x-m"`, `"32x-s"`), reverting to HLE.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        self.bus.boot_roms.clear(slot_id)?;
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Loads a `.32x` (or Mega Drive `.md`/`.gen`/`.bin`) cartridge ROM directly.
    pub fn load_cartridge_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        self.load_cartridge_bytes_internal(bytes, false)
    }

    fn load_cartridge_bytes_internal(
        &mut self,
        bytes: &[u8],
        is_smoke: bool,
    ) -> Result<(), CoreError> {
        let cart = MdCartridge::from_bytes(bytes)?;
        self.bus.mars_header = MarsHeader::parse(&cart.rom);
        self.bus.md.cart = Some(cart);
        self.using_built_in_smoke = is_smoke;

        let next_region = self.resolve_effective_region();
        let pal_changed = next_region.is_pal() != self.bus.md.effective_region.is_pal();
        self.bus.md.effective_region = next_region;
        self.bus.md.vdp.is_pal = next_region.is_pal();
        self.bus.vdp32x.is_pal = next_region.is_pal();
        if pal_changed {
            self.bus.md.audio.reconfigure_region(next_region);
        }

        self.reset(ResetKind::Hard);
        if let Some(cart) = self.bus.md.cart.as_mut() {
            cart.sync_rom_cheats(self.cheats.table().entries());
        }
        Ok(())
    }

    // ---- SH-2 Reset, SMC Cache Coherency & External DMAC Servicing ----

    fn invalidate_all_sh2_caches(&mut self) {
        self.master_sh2.invalidate_all();
        self.slave_sh2.invalidate_all();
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
        self.bus.clear_sdram_smc();
    }

    /// Invalidates a single 64-byte physical SDRAM sub-page on Master SH-2 across Stage 1 IR,
    /// Stage 2A `wasm-jit`, and Stage 2B Cranelift `native-jit`.
    #[inline]
    fn invalidate_master_sdram_subpage(&mut self, phys: u32) {
        let min = phys & !63;
        let max = min | 63;
        self.master_sh2.invalidate_range(min, max);
        #[cfg(feature = "wasm-jit")]
        self.master_wasm_jit.invalidate_range(min, max);
        #[cfg(feature = "native-jit")]
        self.master_native_jit.invalidate_range(min, max);
    }

    /// Invalidates a single 64-byte physical SDRAM sub-page on Slave SH-2 across Stage 1 IR,
    /// Stage 2A `wasm-jit`, and Stage 2B Cranelift `native-jit`.
    #[inline]
    fn invalidate_slave_sdram_subpage(&mut self, phys: u32) {
        let min = phys & !63;
        let max = min | 63;
        self.slave_sh2.invalidate_range(min, max);
        #[cfg(feature = "wasm-jit")]
        self.slave_wasm_jit.invalidate_range(min, max);
        #[cfg(feature = "native-jit")]
        self.slave_native_jit.invalidate_range(min, max);
    }

    /// Flushes dirty 64-byte SDRAM sub-pages written by non-Master sources to Master SH-2 caches.
    #[inline]
    fn flush_sdram_smc_for_master(&mut self) {
        let mut page_mask = self.bus.smc_master_pages;
        if page_mask == 0 {
            return;
        }
        self.bus.smc_master_pages = 0;
        while page_mask != 0 {
            let page = page_mask.trailing_zeros() as usize;
            let mut sub_mask = self.bus.smc_master_subpages[page];
            self.bus.smc_master_subpages[page] = 0;
            let page_phys = 0x0600_0000u32 | ((page as u32) << PAGE_SHIFT);
            while sub_mask != 0 {
                let sub = sub_mask.trailing_zeros();
                self.invalidate_master_sdram_subpage(page_phys | (sub << 6));
                sub_mask &= sub_mask - 1;
            }
            page_mask &= page_mask - 1;
        }
    }

    /// Flushes dirty 64-byte SDRAM sub-pages written by non-Slave sources to Slave SH-2 caches.
    #[inline]
    fn flush_sdram_smc_for_slave(&mut self) {
        let mut page_mask = self.bus.smc_slave_pages;
        if page_mask == 0 {
            return;
        }
        self.bus.smc_slave_pages = 0;
        while page_mask != 0 {
            let page = page_mask.trailing_zeros() as usize;
            let mut sub_mask = self.bus.smc_slave_subpages[page];
            self.bus.smc_slave_subpages[page] = 0;
            let page_phys = 0x0600_0000u32 | ((page as u32) << PAGE_SHIFT);
            while sub_mask != 0 {
                let sub = sub_mask.trailing_zeros();
                self.invalidate_slave_sdram_subpage(page_phys | (sub << 6));
                sub_mask &= sub_mask - 1;
            }
            page_mask &= page_mask - 1;
        }
    }

    /// Resets Master & Slave SH-2s using either mounted BYO boot ROMs (`32x-m`/`32x-s`) or
    /// clean-room HLE MARS bootstrap (including initial ROM -> SDRAM copy when `!byo_m`).
    fn reset_sh2_pair(&mut self) {
        if self.bus.mars_header.is_32x && !self.bus.boot_roms.has_byo_m() {
            let copied = self.bus.md.cart.as_ref().and_then(|cart| {
                self.bus
                    .mars_header
                    .copy_initial_sdram(&cart.rom, &mut self.bus.sdram)
            });
            if let Some((dst, len)) = copied {
                self.bus.active_writer = BUS_WRITER_EXTERNAL;
                self.bus.mark_sdram_range_dirty(dst, len);
            }
        }

        self.master_sh2.reset();
        self.slave_sh2.reset();
        self.master_sh2.set_slave(false);
        self.slave_sh2.set_slave(true);

        {
            let mut mbus = Sega32xSh2BusView {
                bus: &mut self.bus,
                is_slave: false,
            };
            self.master_sh2.power_on_reset(&mut mbus);
        }
        {
            let mut sbus = Sega32xSh2BusView {
                bus: &mut self.bus,
                is_slave: true,
            };
            self.slave_sh2.power_on_reset(&mut sbus);
        }
        self.invalidate_all_sh2_caches();
    }

    /// Services armed external-DREQ SH-2 DMAC channels (`DREQ0` 68k→SH-2 FIFO & `DREQ1` PWM RTP).
    pub fn service_sh2_dreq(&mut self) {
        self.bus.active_writer = BUS_WRITER_EXTERNAL;

        // DREQ0: 68k -> SH-2 DREQ Hardware FIFO
        if self.bus.mars.dreq0_asserted() {
            if self.master_sh2.state().dmac_channel_awaiting_dreq(0) {
                while self.bus.mars.dreq0_asserted()
                    && self.master_sh2.state().dmac_channel_awaiting_dreq(0)
                {
                    let mut mbus = Sega32xSh2BusView {
                        bus: &mut self.bus,
                        is_slave: false,
                    };
                    if !self.master_sh2.service_external_dma_unit(&mut mbus, 0) {
                        break;
                    }
                }
            }
            if self.bus.mars.dreq0_asserted()
                && self.slave_sh2.state().dmac_channel_awaiting_dreq(0)
            {
                while self.bus.mars.dreq0_asserted()
                    && self.slave_sh2.state().dmac_channel_awaiting_dreq(0)
                {
                    let mut sbus = Sega32xSh2BusView {
                        bus: &mut self.bus,
                        is_slave: true,
                    };
                    if !self.slave_sh2.service_external_dma_unit(&mut sbus, 0) {
                        break;
                    }
                }
            }
        }

        // DREQ1: PWM RTP FIFO request — pace 1 DMAC transfer unit per `TM` pulse (avoids both
        // multi-sample bursts and single-channel LMD/RMD runaway).
        if self.bus.pwm.dreq1_asserted() {
            let mut serviced = false;
            if self.master_sh2.state().dmac_channel_awaiting_dreq(1) {
                let mut mbus = Sega32xSh2BusView {
                    bus: &mut self.bus,
                    is_slave: false,
                };
                serviced = self.master_sh2.service_external_dma_unit(&mut mbus, 1);
            }
            if !serviced && self.slave_sh2.state().dmac_channel_awaiting_dreq(1) {
                let mut sbus = Sega32xSh2BusView {
                    bus: &mut self.bus,
                    is_slave: true,
                };
                serviced = self.slave_sh2.service_external_dma_unit(&mut sbus, 1);
            }
            if serviced {
                self.bus.pwm.ack_dreq1();
            }
        }
    }

    #[inline]
    fn step_master_sh2_quantum(&mut self, max_cycles: u32) -> u32 {
        self.flush_sdram_smc_for_master();
        self.bus.sync_event_flagged = false;
        self.bus.active_writer = BUS_WRITER_MASTER;
        let ran = {
            let mut mbus = Sega32xSh2BusView {
                bus: &mut self.bus,
                is_slave: false,
            };
            #[cfg(feature = "native-jit")]
            if self.use_native_jit {
                self.master_sh2.step_with_executor(
                    &mut self.master_native_jit,
                    &mut mbus,
                    max_cycles,
                )
            } else {
                #[cfg(feature = "wasm-jit")]
                if self.config.use_wasm_jit {
                    self.master_sh2.step_with_executor(
                        &mut self.master_wasm_jit,
                        &mut mbus,
                        max_cycles,
                    )
                } else {
                    self.master_sh2.step_block(&mut mbus, max_cycles)
                }
                #[cfg(not(feature = "wasm-jit"))]
                {
                    self.master_sh2.step_block(&mut mbus, max_cycles)
                }
            }
            #[cfg(all(not(feature = "native-jit"), feature = "wasm-jit"))]
            if self.config.use_wasm_jit {
                self.master_sh2.step_with_executor(
                    &mut self.master_wasm_jit,
                    &mut mbus,
                    max_cycles,
                )
            } else {
                self.master_sh2.step_block(&mut mbus, max_cycles)
            }
            #[cfg(all(not(feature = "native-jit"), not(feature = "wasm-jit")))]
            {
                self.master_sh2.step_block(&mut mbus, max_cycles)
            }
        };
        self.bus.active_writer = BUS_WRITER_EXTERNAL;
        ran
    }

    #[inline]
    fn step_slave_sh2_quantum(&mut self, max_cycles: u32) -> u32 {
        self.flush_sdram_smc_for_slave();
        self.bus.sync_event_flagged = false;
        self.bus.active_writer = BUS_WRITER_SLAVE;
        let ran = {
            let mut sbus = Sega32xSh2BusView {
                bus: &mut self.bus,
                is_slave: true,
            };
            #[cfg(feature = "native-jit")]
            if self.use_native_jit {
                self.slave_sh2.step_with_executor(
                    &mut self.slave_native_jit,
                    &mut sbus,
                    max_cycles,
                )
            } else {
                #[cfg(feature = "wasm-jit")]
                if self.config.use_wasm_jit {
                    self.slave_sh2.step_with_executor(
                        &mut self.slave_wasm_jit,
                        &mut sbus,
                        max_cycles,
                    )
                } else {
                    self.slave_sh2.step_block(&mut sbus, max_cycles)
                }
                #[cfg(not(feature = "wasm-jit"))]
                {
                    self.slave_sh2.step_block(&mut sbus, max_cycles)
                }
            }
            #[cfg(all(not(feature = "native-jit"), feature = "wasm-jit"))]
            if self.config.use_wasm_jit {
                self.slave_sh2.step_with_executor(
                    &mut self.slave_wasm_jit,
                    &mut sbus,
                    max_cycles,
                )
            } else {
                self.slave_sh2.step_block(&mut sbus, max_cycles)
            }
            #[cfg(all(not(feature = "native-jit"), not(feature = "wasm-jit")))]
            {
                self.slave_sh2.step_block(&mut sbus, max_cycles)
            }
        };
        self.bus.active_writer = BUS_WRITER_EXTERNAL;
        ran
    }

    // ---- Quad-CPU + PWM + YM2612 + PSG Lockstep Execution ----

    /// Advances all 4 CPUs (68000, Z80, Master SH-2, Slave SH-2), DREQ DMAC, SuperVDP Auto-Fill,
    /// 32X PWM audio, and Mega Drive YM2612 + SN76489 audio in fine FM-sample lockstep.
    fn run_master_slice(&mut self, total_master_cycles: u32) -> (u64, u64) {
        let mut remaining = total_master_cycles;
        let mut total_m68k_cycles = 0u64;
        let mut total_m68k_instrs = 0u64;

        while remaining > 0 {
            let chunk = remaining.min(MD_MASTER_CYCLES_PER_FM_SAMPLE);
            remaining -= chunk;
            let (c, i) = self.run_sub_slice(chunk);
            total_m68k_cycles += c;
            total_m68k_instrs += i;
        }
        (total_m68k_cycles, total_m68k_instrs)
    }

    #[inline]
    fn run_sub_slice(&mut self, master_cycles: u32) -> (u64, u64) {
        let mut m68k_cycles_ran = 0u64;
        let mut m68k_instrs_ran = 0u64;

        // 1. Motorola 68000 (or MD VDP DMA bus-freeze stall drain)
        let mut rem_68k_master = self.m68k_master_accum.saturating_add(master_cycles);
        while rem_68k_master >= SEGA32X_M68K_CLOCK_DIV {
            if self.bus.md.dma_stall_master_cycles > 0 {
                let consumed = rem_68k_master.min(self.bus.md.dma_stall_master_cycles);
                self.bus.md.dma_stall_master_cycles -= consumed;
                rem_68k_master -= consumed;
                self.bus.md.line_master_offset =
                    self.bus.md.line_master_offset.saturating_add(consumed);
                self.bus.md.vdp.line_master_pos = self.bus.md.line_master_offset.min(3419) as u16;
                continue;
            }
            let budget_68k = rem_68k_master / SEGA32X_M68K_CLOCK_DIV;
            let mut ran = 0u32;
            self.bus.dreq_fifo_pushed = false;
            self.bus.sync_event_flagged = false;
            while ran < budget_68k {
                if self.bus.md.dma_stall_master_cycles > 0 {
                    break;
                }
                let cyc = self.m68k.step(&mut self.bus);
                ran = ran.saturating_add(cyc);
                m68k_instrs_ran += 1;
                if self.bus.dreq_fifo_pushed {
                    self.bus.dreq_fifo_pushed = false;
                    if self.bus.mars.sh2_running() {
                        self.service_sh2_dreq();
                    }
                }
                if self.bus.mars.sh2_reset_strobe {
                    self.bus.mars.sh2_reset_strobe = false;
                    self.reset_sh2_pair();
                }
            }
            m68k_cycles_ran += u64::from(ran);
            let master_used = ran.saturating_mul(SEGA32X_M68K_CLOCK_DIV);
            rem_68k_master = rem_68k_master.saturating_sub(master_used);
            if ran == 0 {
                break;
            }
        }
        self.m68k_master_accum = rem_68k_master;

        // Apply Z80 reset strobe if triggered by 68k writing `$A11200`
        if self.bus.md.z80_reset_strobe {
            self.bus.md.z80_reset_strobe = false;
            self.z80.reset();
            self.z80.set_int_line(false);
            self.z80_int_lines = 0;
        }

        // Apply SH-2 reset strobe if triggered by 68k toggling `RES` (`0 -> 1`)
        if self.bus.mars.sh2_reset_strobe {
            self.bus.mars.sh2_reset_strobe = false;
            self.reset_sh2_pair();
        }

        // 2. Zilog Z80 Sound Sub-CPU (`master / 15`)
        let total_z80_master = self.z80_master_accum.saturating_add(master_cycles);
        let z80_budget = total_z80_master / SEGA32X_Z80_CLOCK_DIV;
        self.z80_master_accum = total_z80_master % SEGA32X_Z80_CLOCK_DIV;
        if z80_budget > 0 && self.bus.md.z80_can_run() {
            let mut zbus = Sega32xZ80BusView { bus: &mut self.bus };
            let ran = self.z80.run_cycles(&mut zbus, z80_budget);
            if ran > z80_budget {
                let over = (ran - z80_budget).saturating_mul(SEGA32X_Z80_CLOCK_DIV);
                self.z80_master_accum = self.z80_master_accum.saturating_sub(over);
            }
        }

        // 3. Dual Hitachi SH-2 (`Master` + `Slave` @ `master * 3 / 7` = `3×` 68k clock)
        let total_sh2_num = self
            .sh2_master_accum
            .saturating_add(master_cycles.saturating_mul(SEGA32X_SH2_MASTER_NUM));
        let sh2_budget = total_sh2_num / SEGA32X_SH2_MASTER_DEN;
        self.sh2_master_accum = total_sh2_num % SEGA32X_SH2_MASTER_DEN;

        if sh2_budget > 0 {
            if self.bus.mars.sh2_running() {
                let mut rem_sh2 = sh2_budget;
                while rem_sh2 > 0 {
                    let q = rem_sh2.min(SH2_INTERLEAVE_QUANTUM);
                    rem_sh2 -= q;

                    self.service_sh2_dreq();
                    let _ = self.step_master_sh2_quantum(q);
                    self.service_sh2_dreq();
                    let _ = self.step_slave_sh2_quantum(q);
                    self.service_sh2_dreq();

                    self.bus.vdp32x.tick_auto_fill(q);
                    if self.bus.pwm.tick(q) {
                        self.bus.mars.raise_pwm_irq();
                    }
                }
            } else {
                // SuperVDP Auto-Fill and PWM clocks continue advancing at 23 MHz even while
                // SH-2 CPUs are held in reset (`RES == 0`).
                self.bus.vdp32x.tick_auto_fill(sh2_budget);
                if self.bus.pwm.tick(sh2_budget) {
                    self.bus.mars.raise_pwm_irq();
                }
            }
        }

        // 4. Advance Mega Drive YM2612 + SN76489 mixed with 32X Dual-Channel PWM stereo output!
        let (pwm_l, pwm_r) = self.bus.pwm.current_stereo_f32();
        self.bus.md.audio.set_external_stereo_f32(pwm_l, pwm_r);
        self.bus.md.pending_audio_master_cycles = self
            .bus
            .md
            .pending_audio_master_cycles
            .saturating_add(master_cycles);
        self.bus.md.catch_up_audio();

        (m68k_cycles_ran, m68k_instrs_ran)
    }

    /// Presents the composited `MD VDP + 32X SuperVDP` RGBA8888 framebuffer (`320/256 × 224/240`).
    fn present_frame(&self, ctx: &mut FrameContext<'_>) {
        if !ctx.present_video {
            return;
        }
        let w = self
            .bus
            .vdp32x
            .frame_width
            .clamp(256, SEGA32X_DISPLAY_MAX_WIDTH);
        let h = self
            .bus
            .vdp32x
            .frame_height
            .clamp(224, SEGA32X_DISPLAY_MAX_HEIGHT);
        if let Some(mut surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            let src_stride = usize::from(SEGA32X_DISPLAY_MAX_WIDTH) * 4;
            let copy_row = usize::from(w) * 4;
            let src = &self.bus.vdp32x.framebuffer;
            if surface.stride_bytes as usize == src_stride
                && copy_row == src_stride
                && surface.pixels.len() >= usize::from(h) * src_stride
            {
                let total = usize::from(h) * src_stride;
                surface.pixels[..total].copy_from_slice(&src[..total]);
            } else {
                for y in 0..usize::from(h) {
                    if let Some(dst_row) = surface.row_mut(y as u16) {
                        let start = y * src_stride;
                        let n = dst_row.len().min(copy_row);
                        dst_row[..n].copy_from_slice(&src[start..start + n]);
                    }
                }
            }
        }
        ctx.video.present(
            0,
            w,
            h,
            PixelFormat::Rgba8888,
            wasmulator_core_api::InterlaceField::Progressive,
        );
    }

    /// Advances Z80, Master/Slave SH-2s, DREQ DMAC, SuperVDP Auto-Fill, PWM, and audio clocks in
    /// lockstep with `m68k_cycles` (shared by `step_cycles` and `step_instruction` so interactive
    /// GDB `s`/`c` never freezes `vdp32x.fen_busy_cycles`, PWM, Z80, or SH-2s).
    fn advance_sub_cpus_for_m68k_cycles(&mut self, m68k_cycles: u32) {
        if self.bus.md.z80_reset_strobe {
            self.bus.md.z80_reset_strobe = false;
            self.z80.reset();
            self.z80.set_int_line(false);
            self.z80_int_lines = 0;
        }
        if self.bus.mars.sh2_reset_strobe {
            self.bus.mars.sh2_reset_strobe = false;
            self.reset_sh2_pair();
        }
        if self.bus.dreq_fifo_pushed {
            self.bus.dreq_fifo_pushed = false;
            if self.bus.mars.sh2_running() {
                self.service_sh2_dreq();
            }
        }

        let master = m68k_cycles.saturating_mul(SEGA32X_M68K_CLOCK_DIV);

        let total_z80 = self.z80_master_accum.saturating_add(master);
        let z80_budget = total_z80 / SEGA32X_Z80_CLOCK_DIV;
        self.z80_master_accum = total_z80 % SEGA32X_Z80_CLOCK_DIV;
        if z80_budget > 0 && self.bus.md.z80_can_run() {
            let mut zbus = Sega32xZ80BusView { bus: &mut self.bus };
            let _ = self.z80.run_cycles(&mut zbus, z80_budget);
        }

        let total_sh2 = self
            .sh2_master_accum
            .saturating_add(master.saturating_mul(SEGA32X_SH2_MASTER_NUM));
        let sh2_budget = total_sh2 / SEGA32X_SH2_MASTER_DEN;
        self.sh2_master_accum = total_sh2 % SEGA32X_SH2_MASTER_DEN;
        if sh2_budget > 0 {
            if self.bus.mars.sh2_running() {
                self.service_sh2_dreq();
                self.flush_sdram_smc_for_master();
                self.bus.active_writer = BUS_WRITER_MASTER;
                {
                    let mut mbus = Sega32xSh2BusView {
                        bus: &mut self.bus,
                        is_slave: false,
                    };
                    let mut m_ran = 0u32;
                    while m_ran < sh2_budget {
                        m_ran = m_ran.saturating_add(self.master_sh2.step(&mut mbus));
                    }
                }
                self.bus.active_writer = BUS_WRITER_EXTERNAL;
                self.service_sh2_dreq();

                self.flush_sdram_smc_for_slave();
                self.bus.active_writer = BUS_WRITER_SLAVE;
                {
                    let mut sbus = Sega32xSh2BusView {
                        bus: &mut self.bus,
                        is_slave: true,
                    };
                    let mut s_ran = 0u32;
                    while s_ran < sh2_budget {
                        s_ran = s_ran.saturating_add(self.slave_sh2.step(&mut sbus));
                    }
                }
                self.bus.active_writer = BUS_WRITER_EXTERNAL;
                self.service_sh2_dreq();
            }
            self.bus.vdp32x.tick_auto_fill(sh2_budget);
            if self.bus.pwm.tick(sh2_budget) {
                self.bus.mars.raise_pwm_irq();
            }
        }

        self.bus.md.pending_audio_master_cycles = self
            .bus
            .md
            .pending_audio_master_cycles
            .saturating_add(master);
    }

    /// Applies active Sega 32X Big-Endian RAM cheats (`Sega32xActionReplayDecoder`, PAR, Raw RAM)
    /// to both 68k WRAM (`region_id = 0`) and 32X SH-2 SDRAM (`region_id = 1`), marking dirty + SMC
    /// pages cleanly.
    fn apply_active_ram_cheats(&mut self) {
        if !self.cheats.table().has_active_cheats() {
            return;
        }
        let mut wram_dirty: Vec<u32> = Vec::new();
        let mut sdram_dirty: Vec<usize> = Vec::new();

        {
            let mut banks = (
                self.bus.md.wram.as_mut_slice(),
                self.bus.sdram.as_mut_slice(),
            );
            let _ = self.cheats.apply_frame_ram_cheats(
                &mut banks,
                |(wram, sdram), region_id, addr, width| {
                    let buf: &[u8] = match region_id {
                        SEGA32X_CHEAT_REGION_M68K_WRAM => wram,
                        SEGA32X_CHEAT_REGION_SDRAM => sdram,
                        _ => return None,
                    };
                    let n = width.byte_len();
                    let off = (addr as usize) % buf.len();
                    if off + n > buf.len() {
                        return None;
                    }
                    Some(match width {
                        CheatWidth::U8 => u32::from(buf[off]),
                        CheatWidth::U16 => u32::from(u16::from_be_bytes([buf[off], buf[off + 1]])),
                        CheatWidth::U32 => {
                            u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
                        }
                    })
                },
                |(wram, sdram), region_id, addr, val, width| {
                    let (buf, is_sdram): (&mut [u8], bool) = match region_id {
                        SEGA32X_CHEAT_REGION_M68K_WRAM => (wram, false),
                        SEGA32X_CHEAT_REGION_SDRAM => (sdram, true),
                        _ => return,
                    };
                    let n = width.byte_len();
                    let off = (addr as usize) % buf.len();
                    if off + n > buf.len() {
                        return;
                    }
                    match width {
                        CheatWidth::U8 => buf[off] = val as u8,
                        CheatWidth::U16 => {
                            buf[off..off + 2].copy_from_slice(&(val as u16).to_be_bytes());
                        }
                        CheatWidth::U32 => {
                            buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
                        }
                    }
                    for i in 0..n {
                        if is_sdram {
                            sdram_dirty.push(off + i);
                        } else {
                            wram_dirty.push((off + i) as u32);
                        }
                    }
                },
            );
        }

        for off in wram_dirty {
            self.bus.md.dirty_pages.mark_addr_dirty(off);
        }
        for off in sdram_dirty {
            self.bus.mark_sdram_dirty(off);
        }
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let m68k_pc = self.m68k.pc & 0x00FF_FFFF;
        let z80_pc = u32::from(self.z80.pc);
        let msh2_pc = self.master_sh2.pc();
        let ssh2_pc = self.slave_sh2.pc();
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.kind == BreakpointKind::Execute
                    && match bp.cpu_id {
                        0 => (bp.addr & 0x00FF_FFFF) == m68k_pc,
                        1 => (bp.addr & 0xFFFF) == z80_pc,
                        2 => bp.addr == msh2_pc,
                        3 => bp.addr == ssh2_pc,
                        _ => false,
                    }
            })
            .map(|bp| bp.id)
    }

    fn check_mem_breakpoint(&self, cpu_id: u8, addr: u32, is_write: bool) -> Option<u32> {
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == cpu_id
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
}

impl Machine for Sega32xMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        descriptor_for_region(self.bus.md.effective_region)
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        self.m68k_master_accum = 0;
        self.z80_master_accum = 0;
        self.sh2_master_accum = 0;
        self.z80_int_lines = 0;
        self.current_scanline = 0;

        if hard {
            self.frame_number = 0;
            self.m68k = CpuM68k::new();
            self.z80.power_on();
        } else {
            self.z80.reset();
        }
        self.z80.set_int_line(false);
        self.z80.set_nmi_line(false);

        if self.bus.md.cart.is_some() {
            self.m68k.reset(&mut self.bus);
        } else {
            self.m68k.halted = true;
        }
        self.bus.md.z80_reset_strobe = false;

        self.reset_sh2_pair();
        if !hard {
            // Soft reset asserts VRES interrupt (IRL 14) on both SH-2s per MARS spec.
            self.bus.mars.raise_vres();
        }
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.md.input.latch_input(ctx.input);
        self.apply_active_ram_cheats();

        let total_lines = self.bus.md.effective_region.lines_per_frame();
        let mut total_m68k_cycles = 0u64;
        let mut total_m68k_instrs = 0u64;

        for line in 0..total_lines {
            self.current_scanline = line;
            self.bus.md.line_master_offset = 0;
            self.bus.md.vdp.begin_scanline(line);

            let act_h = self
                .bus
                .vdp32x
                .active_height()
                .max(self.bus.md.vdp.active_height());

            if line == 0 {
                self.bus.vdp32x.leave_vblank();
            }
            if line == act_h {
                // Start of VBlank:
                // - MD VDP VINT (68k IRQ 6) + Z80 /INT pulse
                // - 32X SuperVDP VBlank + commit pending FS framebuffer flip
                // - MARS SH-2 VINT (IRL 12 -> Vec 70)
                self.bus.md.vdp.enter_vblank();
                self.bus.vdp32x.enter_vblank();
                if self.bus.mars.aden {
                    self.bus.mars.raise_vint();
                }
                self.z80.set_int_line(true);
                self.z80_int_lines = 1;
            }
            self.bus.vdp32x.in_hblank = false;

            // Phase 1: Active display portion of scanline (`2560` master cycles)
            let (c1, i1) = self.run_master_slice(SEGA32X_ACTIVE_MASTER_CYCLES_PER_LINE);
            total_m68k_cycles += c1;
            total_m68k_instrs += i1;

            // Transition to HBlank: composite active MD + 32X scanline, step MD HINT & MARS HCOUNT!
            self.bus.md.vdp.in_hblank = true;
            self.bus.vdp32x.in_hblank = true;
            if line < act_h {
                self.bus.vdp32x.render_composited_scanline(
                    &mut self.bus.md.vdp,
                    line,
                    ctx.present_video,
                );
            }
            self.bus.md.vdp.step_hint_counter(line);
            if self.bus.mars.aden {
                self.bus.mars.step_hcount(self.bus.vdp32x.in_vblank);
            }

            // Phase 2: HBlank portion of scanline (`860` master cycles)
            let (c2, i2) = self.run_master_slice(SEGA32X_HBLANK_MASTER_CYCLES_PER_LINE);
            total_m68k_cycles += c2;
            total_m68k_instrs += i2;

            // End-of-scanline housekeeping
            self.bus.md.vdp.drain_fifo_scanline();
            self.bus.md.input.tick_scanline();
            if self.z80_int_lines > 0 {
                self.z80_int_lines -= 1;
                if self.z80_int_lines == 0 {
                    self.z80.set_int_line(false);
                }
            }
        }

        self.bus.md.vdp.end_frame();
        self.present_frame(ctx);
        let audio_frames = self.bus.md.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        let persistent_dirty = self
            .bus
            .md
            .cart
            .as_ref()
            .is_some_and(MdCartridge::is_save_dirty);

        Ok(FrameStats {
            cycles_executed: total_m68k_cycles,
            instructions_executed: total_m68k_instrs,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty,
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.md.input.latch_input(ctx.input);
        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.md.track_mem_access = has_mem_bp;

        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut hit_bp = None;

        while cycles < max_cycles {
            self.bus.md.step_mem_accesses.clear();
            let c = self.m68k.step(&mut self.bus);
            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);

            self.advance_sub_cpus_for_m68k_cycles(c);

            if has_mem_bp {
                for &(cpu_id, addr, _, is_write) in &self.bus.md.step_mem_accesses {
                    if let Some(id) = self.check_mem_breakpoint(cpu_id, addr, is_write) {
                        hit_bp = Some(id);
                        break;
                    }
                }
                if hit_bp.is_some() {
                    break;
                }
            }
            if let Some(id) = self.check_exec_breakpoint() {
                hit_bp = Some(id);
                break;
            }
        }

        self.bus.md.track_mem_access = false;
        self.bus.catch_up_audio();
        let _ = self.bus.md.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);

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
        mut probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        self.bus.md.input.latch_input(ctx.input);
        let pc_before = self.m68k.pc & 0x00FF_FFFF;
        let opcode = u32::from(self.m68k.ird);

        if let Some(p) = probe.as_deref_mut() {
            let mut regs = [0u32; 16];
            regs[0..8].copy_from_slice(&self.m68k.d);
            regs[8..16].copy_from_slice(&self.m68k.a);
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: self.m68k.total_cycles,
                pc: pc_before,
                opcode,
                regs,
                flags: u32::from(self.m68k.sr),
            });
        }

        let has_mem_bp = probe.is_some()
            || self
                .breakpoints
                .iter()
                .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.md.track_mem_access = has_mem_bp;
        self.bus.md.step_mem_accesses.clear();

        let cycles = self.m68k.step(&mut self.bus);
        self.advance_sub_cpus_for_m68k_cycles(cycles);
        self.bus.md.track_mem_access = false;

        if let Some(p) = probe {
            for &(cpu_id, addr, val, is_write) in &self.bus.md.step_mem_accesses {
                p.on_memory_access(cpu_id, addr, val, is_write);
            }
        }

        self.bus.catch_up_audio();
        let _ = self.bus.md.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);

        let hit_bp = self
            .bus
            .md
            .step_mem_accesses
            .iter()
            .find_map(|&(cpu_id, addr, _, is_write)| {
                self.check_mem_breakpoint(cpu_id, addr, is_write)
            })
            .or_else(|| self.check_exec_breakpoint());

        Ok(StepStats {
            cycles_executed: cycles,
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
                let bytes = storage.read_all()?;
                self.load_cartridge_bytes(&bytes)
            }
            media_slots::SAVE => {
                let Some(cart) = self.bus.md.cart.as_mut() else {
                    return Err(CoreError::InvalidState(String::from(
                        "mount a 32X cartridge in slot 0 before mounting battery save media in slot 1",
                    )));
                };
                cart.mount_save_storage(storage)
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CARTRIDGE => {
                if let Some(cart) = self.bus.md.cart.as_mut() {
                    let _ = cart.flush_save_storage();
                }
                let smoke = build_synthetic_32x_smoke_rom();
                self.load_cartridge_bytes_internal(&smoke, true)
            }
            media_slots::SAVE => {
                if let Some(cart) = self.bus.md.cart.as_mut() {
                    let _ = cart.flush_save_storage();
                    cart.save_storage = None;
                }
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        self.bus.boot_roms.mount(slot_id, data)?;
        self.reset(ResetKind::Hard);
        Ok(())
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.bus
            .md
            .cart
            .as_ref()
            .map_or([0u8; 32], |c| c.fingerprint)
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // Pure guest-only deterministic TLV sections (ZERO cartridge ROM bytes and ZERO ephemeral
        // host JIT flags, ensuring bit-exact SaveStates across Stage 1 IR / wasm-jit / native-jit!).
        let mut guest_config = self.config;
        guest_config.use_wasm_jit = false;
        let meta = Sega32xMetaSaveState {
            frame_number: self.frame_number,
            config: guest_config,
            effective_region: self.bus.md.effective_region,
            m68k_master_accum: self.m68k_master_accum,
            z80_master_accum: self.z80_master_accum,
            sh2_master_accum: self.sh2_master_accum,
            z80_busreq: self.bus.md.z80_busreq,
            z80_reset: self.bus.md.z80_reset,
            z80_bank: self.bus.md.z80_bank,
            z80_int_lines: self.z80_int_lines,
            tmss_latch: self.bus.md.tmss_latch,
            pending_audio_master_cycles: self.bus.md.pending_audio_master_cycles,
            dma_stall_master_cycles: self.bus.md.dma_stall_master_cycles,
            current_scanline: self.current_scanline,
            line_master_offset: self.bus.md.line_master_offset,
            using_built_in_smoke: self.using_built_in_smoke,
        };
        writer.write_section_serde("META", 1, &meta)?;
        writer.write_section_serde("CPU_M68K", 1, &self.m68k.save_state())?;
        writer.write_section_bytes("CPU_Z80", 1, &self.z80.to_bytes())?;
        writer.write_section_serde("CPU_SH2_M", 1, &self.master_sh2.save_state())?;
        writer.write_section_serde("CPU_SH2_S", 1, &self.slave_sh2.save_state())?;

        // Contiguous 584 KiB `"MAIN_RAM"` section tracked by `RewindBuffer`'s Dirty-Page XOR+lz4!
        let mut main_ram = Vec::with_capacity(SEGA32X_MAIN_RAM_TOTAL_BYTES);
        main_ram.extend_from_slice(self.bus.md.wram.as_slice());
        main_ram.extend_from_slice(self.bus.sdram.as_slice());
        main_ram.extend_from_slice(self.bus.vdp32x.dram[0].as_slice());
        main_ram.extend_from_slice(self.bus.vdp32x.dram[1].as_slice());
        main_ram.extend_from_slice(self.bus.md.z80_ram.as_slice());
        writer.write_section_bytes("MAIN_RAM", 1, &main_ram)?;

        writer.write_section_serde("MARS", 1, &self.bus.mars)?;
        writer.write_section_serde("VDP_32X", 1, &self.bus.vdp32x.save_state())?;
        writer.write_section_serde("PWM_32X", 1, &self.bus.pwm.save_state())?;
        writer.write_section_serde("VDP_MD", 1, &self.bus.md.vdp.save_state())?;
        writer.write_section_serde("AUDIO_MD", 1, &self.bus.md.audio.save_state())?;
        writer.write_section_serde("INPUT_MD", 1, &self.bus.md.input.save_state())?;
        let cart_st: Option<CartridgeSaveState> =
            self.bus.md.cart.as_ref().map(MdCartridge::save_state);
        writer.write_section_serde("CART", 1, &cart_st)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Sega32x, SEGA32X_SCHEMA_VERSION)?;

        let (_, meta): (u16, Sega32xMetaSaveState) = reader.read_section_serde("META")?;
        let (_, m68k_st): (u16, M68kSaveState) = reader.read_section_serde("CPU_M68K")?;
        let (_, z80_raw) = reader.read_section_bytes("CPU_Z80")?;
        if z80_raw.len() != CPU_Z80_STATE_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid Z80 CPU state length ({}, expected {})",
                z80_raw.len(),
                CPU_Z80_STATE_BYTES
            )));
        }
        let mut z80_arr = [0u8; CPU_Z80_STATE_BYTES];
        z80_arr.copy_from_slice(z80_raw);

        let (_, sh2_m_st): (u16, Sh2State) = reader.read_section_serde("CPU_SH2_M")?;
        let (_, sh2_s_st): (u16, Sh2State) = reader.read_section_serde("CPU_SH2_S")?;

        let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
        if main_ram.len() != SEGA32X_MAIN_RAM_TOTAL_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid 32X MAIN_RAM length ({}, expected {})",
                main_ram.len(),
                SEGA32X_MAIN_RAM_TOTAL_BYTES
            )));
        }

        let (_, mars_st): (u16, MarsRegs) = reader.read_section_serde("MARS")?;
        let (_, vdp32x_st): (u16, Sega32xVdpSaveState) = reader.read_section_serde("VDP_32X")?;
        let (_, pwm_st): (u16, Sega32xPwmSaveState) = reader.read_section_serde("PWM_32X")?;
        let (_, vdp_md_st): (u16, VdpSaveState) = reader.read_section_serde("VDP_MD")?;
        let (_, audio_md_st): (u16, MdAudioSaveState) = reader.read_section_serde("AUDIO_MD")?;
        let (_, input_md_st): (u16, MdInputSaveState) = reader.read_section_serde("INPUT_MD")?;
        let (_, cart_st): (u16, Option<CartridgeSaveState>) = reader.read_section_serde("CART")?;

        // Preserve host runtime JIT toggle across SaveState load (ephemeral host execution policy)
        let keep_wasm_jit = self.config.use_wasm_jit;

        self.frame_number = meta.frame_number;
        self.config = meta.config;
        self.config.use_wasm_jit = keep_wasm_jit;
        self.bus.md.effective_region = meta.effective_region;
        self.m68k_master_accum = meta.m68k_master_accum;
        self.z80_master_accum = meta.z80_master_accum;
        self.sh2_master_accum = meta.sh2_master_accum;
        self.bus.md.z80_busreq = meta.z80_busreq;
        self.bus.md.z80_reset = meta.z80_reset;
        self.bus.md.z80_reset_strobe = false;
        self.bus.md.z80_bank = meta.z80_bank;
        self.z80_int_lines = meta.z80_int_lines;
        self.bus.md.tmss_latch = meta.tmss_latch;
        self.bus.md.pending_audio_master_cycles = meta.pending_audio_master_cycles;
        self.bus.md.dma_stall_master_cycles = meta.dma_stall_master_cycles;
        self.current_scanline = meta.current_scanline;
        self.bus.md.line_master_offset = meta.line_master_offset;
        self.using_built_in_smoke = meta.using_built_in_smoke;

        self.m68k.load_state(&m68k_st);
        self.z80 = CpuZ80::from_bytes(&z80_arr);
        self.master_sh2.load_state(sh2_m_st);
        self.slave_sh2.load_state(sh2_s_st);
        self.invalidate_all_sh2_caches();

        // Unpack contiguous 584 KiB `"MAIN_RAM"`
        let mut cursor = 0usize;
        self.bus
            .md
            .wram
            .copy_from_slice(&main_ram[cursor..cursor + MD_WRAM_BYTES]);
        cursor += MD_WRAM_BYTES;
        self.bus
            .sdram
            .copy_from_slice(&main_ram[cursor..cursor + SEGA32X_SDRAM_BYTES]);
        cursor += SEGA32X_SDRAM_BYTES;
        self.bus.vdp32x.dram[0]
            .copy_from_slice(&main_ram[cursor..cursor + SEGA32X_DRAM_BANK_BYTES]);
        cursor += SEGA32X_DRAM_BANK_BYTES;
        self.bus.vdp32x.dram[1]
            .copy_from_slice(&main_ram[cursor..cursor + SEGA32X_DRAM_BANK_BYTES]);
        cursor += SEGA32X_DRAM_BANK_BYTES;
        self.bus
            .md
            .z80_ram
            .copy_from_slice(&main_ram[cursor..cursor + MD_Z80_RAM_BYTES]);

        self.bus.mars = mars_st;
        self.bus.vdp32x.load_state(&vdp32x_st);
        self.bus.pwm.load_state(&pwm_st);
        self.bus.md.vdp.load_state(&vdp_md_st);
        self.bus.md.audio.load_state(&audio_md_st);
        let (pl, pr) = self.bus.pwm.current_stereo_f32();
        self.bus.md.audio.set_external_stereo_f32(pl, pr);
        self.bus.md.input.load_state(&input_md_st);

        if let (Some(cart), Some(cst)) = (self.bus.md.cart.as_mut(), cart_st.as_ref()) {
            cart.load_state(cst);
            cart.sync_rom_cheats(self.cheats.table().entries());
        }

        self.bus.md.dirty_pages.clear();
        self.bus.sdram_dirty_pages = 0;
        self.bus.vdp32x.dram_dirty_pages = [0; 2];
        self.bus.z80_dirty_pages = 0;
        self.bus.dreq_fifo_pushed = false;
        self.bus.sync_event_flagged = false;
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        out_bitset.fill(0);
        let set_bit = |bits: &mut [u64], page: usize| {
            let word = page >> 6;
            if let Some(slot) = bits.get_mut(word) {
                *slot |= 1u64 << (page & 63);
            }
        };

        // 1. 68k WRAM (16 pages: 0..16)
        let mut wram_bits = [0u64; 1];
        self.bus.md.dirty_pages.take_into(&mut wram_bits);
        let mut w = wram_bits[0] & 0xFFFF;
        while w != 0 {
            let p = w.trailing_zeros() as usize;
            set_bit(out_bitset, dirty_page_base::WRAM_68K + p);
            w &= w - 1;
        }

        // 2. 32X SH-2 SDRAM (64 pages: 16..80)
        let mut sd = self.bus.sdram_dirty_pages;
        self.bus.sdram_dirty_pages = 0;
        while sd != 0 {
            let p = sd.trailing_zeros() as usize;
            set_bit(out_bitset, dirty_page_base::SDRAM_32X + p);
            sd &= sd - 1;
        }

        // 3. 32X SuperVDP DRAM Bank 0 (32 pages: 80..112) & Bank 1 (32 pages: 112..144)
        let mut fb0 = self.bus.vdp32x.dram_dirty_pages[0];
        let mut fb1 = self.bus.vdp32x.dram_dirty_pages[1];
        self.bus.vdp32x.dram_dirty_pages = [0; 2];
        while fb0 != 0 {
            let p = fb0.trailing_zeros() as usize;
            set_bit(out_bitset, dirty_page_base::DRAM_FB0 + p);
            fb0 &= fb0 - 1;
        }
        while fb1 != 0 {
            let p = fb1.trailing_zeros() as usize;
            set_bit(out_bitset, dirty_page_base::DRAM_FB1 + p);
            fb1 &= fb1 - 1;
        }

        // 4. Z80 Sound RAM (2 pages: 144..146)
        let mut z = self.bus.z80_dirty_pages & 0x03;
        self.bus.z80_dirty_pages = 0;
        while z != 0 {
            let p = z.trailing_zeros() as usize;
            set_bit(out_bitset, dirty_page_base::Z80_RAM + p);
            z &= z - 1;
        }
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.cheats.replace_table(cheats.clone());
        if let Some(cart) = self.bus.md.cart.as_mut() {
            cart.sync_rom_cheats(self.cheats.table().entries());
        }
        self.apply_active_ram_cheats();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if let Some(cart) = self.bus.md.cart.as_mut() {
            cart.flush_save_storage()?;
        }
        Ok(())
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }
}
