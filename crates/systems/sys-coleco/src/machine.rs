// SPDX-License-Identifier: MIT
//! Complete clean-room ColecoVision system engine ([`ColecoMachine`], `SystemId::Coleco = 27`)
//! implementing [`wasmulator_core_api::Machine`].
//!
//! - Reuses 100% existing Tier 1 silicon: `wasmulator-cpu-z80` (Z80A @ 3.579545 MHz NTSC /
//!   3.546893 MHz PAL), `wasmulator-sound-sn76489` (TI SN76489AN 15-bit LFSR), and
//!   `wasmulator-sound-psg` (optional Super Game Module AY-3-8910 on `$50`/`$51`/`$52`).
//! - Scanline / mid-line catch-up TMS9918A VDP (all 4 modes, 32 sprites, 4/line 5th-sprite flag +
//!   collision latch + optional no-sprite-limit toggle, VBlank -> Z80 NMI, `256×192` / `288×216`).
//! - MegaCart (`$FFC0..=$FFFF` up to 1 MiB), Activision PCB + I²C `24C08`/`24C256` serial EEPROM,
//!   8 KiB Cartridge SRAM, and `Slot 1 = SAVE` persistent flush.
//! - Clean-Room HLE OS7 BIOS default (`$1F61..=$1FFF` + permissive 8×8 font) + optional local BYO
//!   BIOS (`"coleco-bios"`, 8 KiB).
//! - Bit-exact deterministic `WMLT` SaveState (`COLECO_SCHEMA_VERSION = 1`), 1-frame Dirty-Page
//!   Rewind (`MAIN_RAM` 32 KiB), `ColecoCheatDecoder` RAM + CoW ROM cheats, and `DebugInspector`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatEntry, CheatKind, CheatTable, CheatWidth,
    CoreError, CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats,
    InterlaceField, Machine, PixelFormat, ResetKind, SaveStateReader, SaveStateWriter, StepStats,
    SystemDescriptor,
};
use wasmulator_cpu_z80::{CpuZ80, InterruptMode, CPU_Z80_STATE_BYTES};
use wasmulator_runtime::{sha256, COLECO_CHEAT_REGION_RAM};

use crate::audio::ColecoAudioState;
use crate::bus::{ColecoBus, ColecoBusState};
use crate::cartridge::{BatterySaveSlot, ColecoCartridge, ColecoCartridgeState};
use crate::hle_os7::{maybe_execute_hle_trap, HleOs7State};
use crate::profile::{
    firmware_ids, media_slots, ColecoBiosMode, ColecoConfig, ColecoControllerMode, ColecoRegion,
    COLECO_BIOS_BYTES, COLECO_SGM_RAM_BYTES, COLECO_Z80_CYCLES_PER_LINE,
};
use crate::smoke_rom::{build_smoke_rom, scenario_for_config, ColecoSmokeScenario};
use crate::vdp::{Tms9918aState, VDP_ACTIVE_PIXELS};

/// Current `WMLT` SaveState schema version for `SystemId::Coleco` (`27`).
pub const COLECO_SCHEMA_VERSION: u16 = 1;

/// Serializable scheduler & configuration section (`"SCHED"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ColecoSchedulerState {
    config: ColecoConfig,
    frame_number: u64,
    media_fingerprint: [u8; 32],
    user_cart_mounted: bool,
    synthetic_cart_mounted: bool,
    explicitly_ejected: bool,
}

/// Complete clean-room ColecoVision system engine implementing [`Machine`].
pub struct ColecoMachine {
    pub(crate) config: ColecoConfig,
    pub(crate) cpu: CpuZ80,
    pub(crate) bus: ColecoBus,
    override_scenario: Option<ColecoSmokeScenario>,
    user_cart_mounted: bool,
    synthetic_cart_mounted: bool,
    explicitly_ejected: bool,
    media_fingerprint: [u8; 32],
    active_cheats: Vec<CheatEntry>,
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for ColecoMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl ColecoMachine {
    /// Creates a new default NTSC ColecoVision machine (Clean-Room HLE OS7 BIOS, standard 2P pad).
    pub fn new() -> Self {
        Self::with_config(ColecoConfig::default())
    }

    /// Creates a new ColecoVision instance for Web Workers (`WasmulatorColeco`).
    pub fn new_for_wasm() -> Self {
        Self::with_config(ColecoConfig::default())
    }

    /// Creates a new ColecoVision machine with explicit [`ColecoConfig`].
    pub fn with_config(config: ColecoConfig) -> Self {
        let mut machine = Self {
            config,
            cpu: CpuZ80::new(),
            bus: ColecoBus::new(config),
            override_scenario: None,
            user_cart_mounted: false,
            synthetic_cart_mounted: false,
            explicitly_ejected: false,
            media_fingerprint: [0u8; 32],
            active_cheats: Vec::new(),
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    /// Creates a new ColecoVision preconfigured to run a specific built-in clean-room smoke scenario.
    pub fn with_smoke_scenario(config: ColecoConfig, scenario: ColecoSmokeScenario) -> Self {
        let mut machine = Self::with_config(config);
        machine.override_scenario = Some(scenario);
        machine.explicitly_ejected = false;
        machine.reset(ResetKind::Hard);
        machine
    }

    /// Returns the active [`ColecoConfig`].
    #[inline]
    pub const fn config(&self) -> ColecoConfig {
        self.config
    }

    /// Returns the locked JSON config & BYO BIOS status payload (`coleco_config_json()`).
    pub fn config_json(&self) -> String {
        self.config
            .to_json(self.bus.byo_bios.is_some(), self.bus.byo_bios_active())
    }

    /// Selects a built-in clean-room smoke scenario and hard-resets.
    pub fn set_smoke_scenario(&mut self, scenario: Option<ColecoSmokeScenario>) {
        self.override_scenario = scenario;
        self.explicitly_ejected = false;
        self.reset(ResetKind::Hard);
    }

    /// Atomically applies all 6 [`ColecoConfig`] fields.
    /// Returns `true` if a hardware reset occurred (requiring native Rewind history to clear).
    pub fn set_config(&mut self, cfg: ColecoConfig) -> bool {
        let prev_byo_active = self.bus.byo_bios_active();
        let need_reset = self.config.region != cfg.region
            || self.config.sgm != cfg.sgm
            || (!self.user_cart_mounted
                && self.override_scenario.is_none()
                && scenario_for_config(self.config) != scenario_for_config(cfg));

        self.config = cfg;
        self.bus.config = cfg;
        self.bus.vdp.sprite_limit = cfg.sprite_limit;
        self.bus.vdp.region = cfg.region;
        self.bus.audio.region = cfg.region;
        self.bus.audio.sgm_enabled = cfg.sgm;

        let next_byo_active = self.bus.byo_bios_active();
        let do_reset = need_reset || prev_byo_active != next_byo_active;
        if do_reset {
            self.reset(ResetKind::Hard);
        }
        do_reset
    }

    /// Switches NTSC (`59.9227 Hz`) vs PAL (`49.7015 Hz`); returns `true` if reset occurred.
    pub fn set_region(&mut self, region: ColecoRegion) -> bool {
        let mut cfg = self.config;
        cfg.region = region;
        self.set_config(cfg)
    }

    /// Enables or disables the Super Game Module (32 KiB RAM + AY-3-8910); returns `true` if reset occurred.
    pub fn set_sgm(&mut self, enabled: bool) -> bool {
        let mut cfg = self.config;
        cfg.sgm = enabled;
        self.set_config(cfg)
    }

    /// Updates live TMS9918A visual options (`sprite_limit`, `overscan_border`) without resetting.
    pub fn set_video_options(&mut self, sprite_limit: bool, overscan_border: bool) {
        self.config.sprite_limit = sprite_limit;
        self.config.overscan_border = overscan_border;
        self.bus.config.sprite_limit = sprite_limit;
        self.bus.config.overscan_border = overscan_border;
        self.bus.vdp.sprite_limit = sprite_limit;
    }

    /// Switches BIOS execution policy (`"auto" | "hle" | "bios"`); returns `true` if reset occurred.
    pub fn set_bios_mode(&mut self, bios_mode: ColecoBiosMode) -> bool {
        let mut cfg = self.config;
        cfg.bios_mode = bios_mode;
        self.set_config(cfg)
    }

    /// Switches attached controller profile (`"standard" | "super-action" | "roller"`) live.
    pub fn set_controller(&mut self, controller: ColecoControllerMode) -> bool {
        let mut cfg = self.config;
        cfg.controller = controller;
        self.set_config(cfg)
    }

    /// Loads raw `.col`/`.rom` cartridge bytes directly (CLI / unit test convenience).
    pub fn load_rom_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let mut cart = ColecoCartridge::from_bytes(bytes)?;
        if let Some(slot) = self.bus.battery_slot.as_mut() {
            slot.load_into_cart(&mut cart)?;
        }
        self.media_fingerprint = cart.fingerprint;
        self.bus.cart = Some(cart);
        self.user_cart_mounted = true;
        self.synthetic_cart_mounted = false;
        self.explicitly_ejected = false;
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Returns `true` when writable save slot `1 = SAVE` (EEPROM/SRAM) has unsaved writes.
    pub fn media_slot_dirty(&self, slot_id: u8) -> bool {
        match slot_id {
            media_slots::SAVE | media_slots::CARTRIDGE => self
                .bus
                .cart
                .as_ref()
                .is_some_and(ColecoCartridge::is_persistent_dirty),
            _ => false,
        }
    }

    /// Exports media bytes for `slot_id`:
    /// - `0 = CARTRIDGE`: mounted cartridge ROM bytes
    /// - `1 = SAVE`: live 24C08/24C256 EEPROM or 8 KiB Cartridge SRAM bytes
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::CARTRIDGE => self
                .bus
                .cart
                .as_ref()
                .map_or_else(Vec::new, |c| c.rom.clone()),
            media_slots::SAVE => self
                .bus
                .cart
                .as_ref()
                .map_or_else(Vec::new, ColecoCartridge::export_save_bytes),
            _ => Vec::new(),
        }
    }

    /// Unmounts an optional local BYO BIOS (`"coleco-bios"`), reverting seamlessly to Clean-Room HLE OS7.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        let key = slot_id.trim();
        if key.eq_ignore_ascii_case(firmware_ids::COLECO_BIOS) {
            self.bus.byo_bios = None;
            self.reset(ResetKind::Hard);
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown ColecoVision firmware slot '{slot_id}'"
            )))
        }
    }

    #[inline]
    pub const fn cpu(&self) -> &CpuZ80 {
        &self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &ColecoBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut ColecoBus {
        &mut self.bus
    }

    fn setup_builtin_smoke_if_needed(&mut self) {
        if self.user_cart_mounted || self.explicitly_ejected {
            return;
        }
        let scenario = self
            .override_scenario
            .unwrap_or_else(|| scenario_for_config(self.config));
        let rom = build_smoke_rom(scenario);
        if let Ok(mut cart) = ColecoCartridge::from_bytes(&rom) {
            if let Some(slot) = self.bus.battery_slot.as_mut() {
                let _ = slot.load_into_cart(&mut cart);
            }
            self.media_fingerprint = [0u8; 32];
            self.bus.cart = Some(cart);
            self.synthetic_cart_mounted = true;
        }
    }

    fn resolve_cheat_ram_offset(&self, addr: u32) -> Option<usize> {
        let a = addr as usize;
        if a >= COLECO_SGM_RAM_BYTES {
            return None;
        }
        if self.config.sgm && self.bus.sgm_ram_24k_enabled {
            Some(a)
        } else if (0x6000..=0x7FFF).contains(&a) || a < 0x0400 {
            Some(0x7000 | (a & 0x03FF))
        } else {
            Some(a)
        }
    }

    fn apply_ram_cheats(&mut self) {
        for idx in 0..self.active_cheats.len() {
            let entry = &self.active_cheats[idx];
            if !entry.enabled {
                continue;
            }
            let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            else {
                continue;
            };
            if region_id != COLECO_CHEAT_REGION_RAM || (addr as usize) >= COLECO_SGM_RAM_BYTES {
                continue;
            }
            let Some(base) = self.resolve_cheat_ram_offset(addr) else {
                continue;
            };
            let mask = COLECO_SGM_RAM_BYTES - 1;
            let cur = match width {
                CheatWidth::U8 => u32::from(self.bus.ram[base]),
                CheatWidth::U16 => u32::from(u16::from_le_bytes([
                    self.bus.ram[base],
                    self.bus.ram[(base + 1) & mask],
                ])),
                CheatWidth::U32 => u32::from_le_bytes([
                    self.bus.ram[base],
                    self.bus.ram[(base + 1) & mask],
                    self.bus.ram[(base + 2) & mask],
                    self.bus.ram[(base + 3) & mask],
                ]),
            };
            if let Some(cmp) = compare {
                if cur != cmp {
                    continue;
                }
            }
            match width {
                CheatWidth::U8 => {
                    self.bus.ram[base] = (value & 0xFF) as u8;
                    self.bus.mark_ram_dirty(base);
                }
                CheatWidth::U16 => {
                    for (i, &b) in (value as u16).to_le_bytes().iter().enumerate() {
                        let o = (base + i) & mask;
                        self.bus.ram[o] = b;
                        self.bus.mark_ram_dirty(o);
                    }
                }
                CheatWidth::U32 => {
                    for (i, &b) in value.to_le_bytes().iter().enumerate() {
                        let o = (base + i) & mask;
                        self.bus.ram[o] = b;
                        self.bus.mark_ram_dirty(o);
                    }
                }
            }
        }
    }

    #[inline]
    fn step_cpu_once(&mut self) -> u8 {
        if self.bus.hle_os7_active() {
            if let Some(cyc) = maybe_execute_hle_trap(&mut self.cpu, &mut self.bus) {
                self.cpu.cycles = self.cpu.cycles.wrapping_add(u64::from(cyc));
                self.cpu.set_nmi_line(self.bus.vdp.nmi_line());
                return cyc;
            }
        }
        let cyc = self.cpu.step(&mut self.bus);
        self.cpu.set_nmi_line(self.bus.vdp.nmi_line());
        if self.cpu.int_line() && !self.cpu.iff1 {
            // Spinner IRQ acknowledged; release level line until next quadrature edge.
            self.cpu.set_int_line(false);
        }
        cyc
    }

    fn present_video(&self, ctx: &mut FrameContext<'_>) {
        if !ctx.present_video {
            return;
        }
        let (w, h) = self.config.display_dimensions();
        if let Some(surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            let stride = surface.stride_bytes as usize;
            self.bus
                .vdp
                .copy_rgba_to(self.config.overscan_border, surface.pixels, stride);
        }
        ctx.video
            .present(0, w, h, PixelFormat::Rgba8888, InterlaceField::Progressive);
    }

    #[inline]
    fn check_exec_breakpoint(&self) -> Option<u32> {
        let pc = u32::from(self.cpu.pc);
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled && bp.cpu_id == 0 && bp.kind == BreakpointKind::Execute && bp.addr == pc
            })
            .map(|bp| bp.id)
    }

    #[inline]
    fn check_mem_breakpoint(&self, addr: u16, is_write: bool) -> Option<u32> {
        let a = u32::from(addr);
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
                    && bp.addr == a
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

impl Machine for ColecoMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        self.config.descriptor()
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        if hard {
            self.frame_number = 0;
        }
        if self.synthetic_cart_mounted {
            self.bus.cart = None;
            self.synthetic_cart_mounted = false;
        }
        self.bus.reset(hard);
        self.setup_builtin_smoke_if_needed();

        self.cpu.power_on();
        self.cpu.pc = 0x0000;
        self.cpu.sp = 0xFFFF;
        self.cpu.im = InterruptMode::Mode0;
        self.cpu.iff1 = false;
        self.cpu.iff2 = false;
        self.cpu.set_nmi_line(false);
        self.cpu.set_int_line(false);
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.apply_input_frame(ctx.input);
        self.apply_ram_cheats();
        self.bus.vdp.present_video = ctx.present_video;

        let mut cycles_executed = 0u64;
        let mut instructions_executed = 0u64;
        let total_lines = self.config.region.total_scanlines();
        let mut lines_done = 0u16;

        loop {
            if self.bus.tick_spinner_scanline(self.bus.vdp.scanline) {
                self.cpu.set_int_line(true);
            }

            while self.bus.vdp.line_cycle < COLECO_Z80_CYCLES_PER_LINE {
                let cyc = self.step_cpu_once();
                let c32 = u32::from(cyc);
                cycles_executed += u64::from(cyc);
                instructions_executed += 1;
                self.bus.pending_audio_cycles += c32;
                self.bus.vdp.line_cycle += c32;
            }

            self.bus.vdp.line_cycle -= COLECO_Z80_CYCLES_PER_LINE;
            let wrapped = self.bus.vdp.end_scanline();
            self.cpu.set_nmi_line(self.bus.vdp.nmi_line());
            self.bus.catch_up_audio();
            lines_done += 1;

            if wrapped || lines_done >= total_lines {
                break;
            }
        }

        self.apply_ram_cheats();
        let audio_frames_produced = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.present_video(ctx);
        self.frame_number = self.frame_number.wrapping_add(1);

        let persistent_dirty = self
            .bus
            .cart
            .as_ref()
            .is_some_and(ColecoCartridge::is_persistent_dirty);

        Ok(FrameStats {
            cycles_executed,
            instructions_executed,
            frame_number: self.frame_number,
            audio_frames_produced,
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
        if max_cycles == 0 {
            return Ok(StepStats::default());
        }
        self.bus.apply_input_frame(ctx.input);
        self.bus.vdp.present_video = ctx.present_video;
        let has_mem_bp = self.breakpoints.iter().any(|bp| {
            bp.enabled
                && bp.cpu_id == 0
                && matches!(
                    bp.kind,
                    BreakpointKind::Read | BreakpointKind::Write | BreakpointKind::ReadWrite
                )
        });
        self.bus.track_mem_access = has_mem_bp;

        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut frame_completed = false;
        let mut hit_bp = None;

        while cycles < max_cycles {
            if let Some(id) = self.check_exec_breakpoint() {
                hit_bp = Some(id);
                break;
            }
            self.bus.last_mem_access = None;
            let cyc = self.step_cpu_once();
            let c32 = u32::from(cyc);
            cycles = cycles.saturating_add(c32);
            instrs = instrs.saturating_add(1);
            self.bus.pending_audio_cycles += c32;
            self.bus.vdp.line_cycle += c32;

            while self.bus.vdp.line_cycle >= COLECO_Z80_CYCLES_PER_LINE {
                self.bus.vdp.line_cycle -= COLECO_Z80_CYCLES_PER_LINE;
                if self.bus.vdp.end_scanline() {
                    frame_completed = true;
                    self.frame_number = self.frame_number.wrapping_add(1);
                    self.present_video(ctx);
                }
                self.cpu.set_nmi_line(self.bus.vdp.nmi_line());
                self.bus.catch_up_audio();
                if self.bus.tick_spinner_scanline(self.bus.vdp.scanline) {
                    self.cpu.set_int_line(true);
                }
            }

            if has_mem_bp {
                if let Some((addr, _, is_write)) = self.bus.last_mem_access {
                    if let Some(id) = self.check_mem_breakpoint(addr, is_write) {
                        hit_bp = Some(id);
                        break;
                    }
                }
            }

            if frame_completed {
                break;
            }
        }
        self.bus.track_mem_access = false;
        self.bus.catch_up_audio();
        let _ = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);

        Ok(StepStats {
            cycles_executed: cycles,
            instructions_executed: instrs,
            frame_completed,
            hit_breakpoint: hit_bp,
        })
    }

    fn step_instruction(
        &mut self,
        ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        self.bus.apply_input_frame(ctx.input);
        self.bus.vdp.present_video = ctx.present_video;

        if let Some(p) = probe {
            let trace = self.cpu.trace_snapshot(&self.bus);
            let mut regs = [0u32; 16];
            regs[0] = u32::from(trace.af);
            regs[1] = u32::from(trace.bc);
            regs[2] = u32::from(trace.de);
            regs[3] = u32::from(trace.hl);
            regs[4] = u32::from(trace.ix);
            regs[5] = u32::from(trace.iy);
            regs[6] = u32::from(trace.sp);
            regs[7] = u32::from(trace.i);
            regs[8] = u32::from(trace.r);
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: trace.cycles,
                pc: u32::from(trace.pc),
                opcode: u32::from(trace.bytes[0]),
                regs,
                flags: u32::from(trace.af & 0xFF),
            });
        }

        let cyc = self.step_cpu_once();
        let c32 = u32::from(cyc);
        self.bus.pending_audio_cycles += c32;
        self.bus.vdp.line_cycle += c32;
        let mut frame_completed = false;
        while self.bus.vdp.line_cycle >= COLECO_Z80_CYCLES_PER_LINE {
            self.bus.vdp.line_cycle -= COLECO_Z80_CYCLES_PER_LINE;
            if self.bus.vdp.end_scanline() {
                frame_completed = true;
                self.frame_number = self.frame_number.wrapping_add(1);
                self.present_video(ctx);
            }
            self.cpu.set_nmi_line(self.bus.vdp.nmi_line());
            self.bus.catch_up_audio();
        }
        let hit_breakpoint = self.check_exec_breakpoint();

        Ok(StepStats {
            cycles_executed: c32,
            instructions_executed: 1,
            frame_completed,
            hit_breakpoint,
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
                let mut cart = ColecoCartridge::from_bytes(&bytes)?;
                if let Some(slot) = self.bus.battery_slot.as_mut() {
                    slot.load_into_cart(&mut cart)?;
                }
                self.media_fingerprint = sha256(&bytes);
                self.bus.cart = Some(cart);
                self.user_cart_mounted = true;
                self.synthetic_cart_mounted = false;
                self.explicitly_ejected = false;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::SAVE => {
                let mut slot = BatterySaveSlot::new(storage);
                if let Some(cart) = self.bus.cart.as_mut() {
                    slot.load_into_cart(cart)?;
                }
                self.bus.battery_slot = Some(slot);
                Ok(())
            }
            _ => Err(CoreError::InvalidSlot(slot_id)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CARTRIDGE => {
                self.bus.cart = None;
                self.user_cart_mounted = false;
                self.synthetic_cart_mounted = false;
                self.explicitly_ejected = true;
                self.media_fingerprint = [0u8; 32];
                Ok(())
            }
            media_slots::SAVE => {
                self.bus.battery_slot = None;
                Ok(())
            }
            _ => Err(CoreError::InvalidSlot(slot_id)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        let key = slot_id.trim();
        if !key.eq_ignore_ascii_case(firmware_ids::COLECO_BIOS) {
            return Err(CoreError::InvalidState(format!(
                "unknown ColecoVision firmware slot '{slot_id}'"
            )));
        }
        if data.len() != COLECO_BIOS_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "coleco-bios must be exactly {COLECO_BIOS_BYTES} bytes, got {}",
                data.len()
            )));
        }
        let mut bios = Box::new([0u8; COLECO_BIOS_BYTES]);
        bios.copy_from_slice(&data);
        self.bus.byo_bios = Some(bios);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        let sched = ColecoSchedulerState {
            config: self.config,
            frame_number: self.frame_number,
            media_fingerprint: self.media_fingerprint,
            user_cart_mounted: self.user_cart_mounted,
            synthetic_cart_mounted: self.synthetic_cart_mounted,
            explicitly_ejected: self.explicitly_ejected,
        };
        writer.write_section_serde("SCHED", 1, &sched)?;
        writer.write_section_bytes("CPU", 1, &self.cpu.to_bytes())?;
        // Dedicated 32 KiB raw `"MAIN_RAM"` section enables RewindBuffer's 4 KiB SparseDirtyXorLz4!
        writer.write_section_bytes("MAIN_RAM", 1, &self.bus.ram[..])?;
        writer.write_section_serde("BUS", 1, &self.bus.save_state())?;
        writer.write_section_serde("VDP", 1, &self.bus.vdp.save_state())?;
        writer.write_section_serde("AUDIO", 1, &self.bus.audio.save_state())?;
        writer.write_section_serde("HLE_OS7", 1, &self.bus.hle_os7)?;
        writer.write_section_bytes("FB", 1, &self.bus.vdp.fb_active)?;
        if let Some(cart) = self.bus.cart.as_ref() {
            writer.write_section_serde("CARTRIDGE", 1, &cart.save_state())?;
        }
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        let sched: ColecoSchedulerState = reader.read_section_exact_version("SCHED", 1)?;
        let (_, cpu_bytes) = reader.read_section_bytes("CPU")?;
        let cpu_arr: [u8; CPU_Z80_STATE_BYTES] = cpu_bytes.try_into().map_err(|_| {
            CoreError::InvalidState(String::from("invalid ColecoVision CPU SaveState length"))
        })?;
        let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
        if main_ram.len() != COLECO_SGM_RAM_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid ColecoVision MAIN_RAM SaveState length",
            )));
        }
        let bus_state: ColecoBusState = reader.read_section_exact_version("BUS", 1)?;
        let vdp_state: Tms9918aState = reader.read_section_exact_version("VDP", 1)?;
        let audio_state: ColecoAudioState = reader.read_section_exact_version("AUDIO", 1)?;
        let hle_state: HleOs7State = reader.read_section_exact_version("HLE_OS7", 1)?;

        // Preserve host-only visual preferences (`sprite_limit`, `overscan_border`) across load?
        // Wait: restore guest-affecting config while preserving host overscan preference cleanly.
        self.config = sched.config;
        self.bus.config = sched.config;
        self.bus.rebuild_hle_bios();
        self.frame_number = sched.frame_number;
        self.media_fingerprint = sched.media_fingerprint;
        self.user_cart_mounted = sched.user_cart_mounted;
        self.synthetic_cart_mounted = sched.synthetic_cart_mounted;
        self.explicitly_ejected = sched.explicitly_ejected;

        self.cpu = CpuZ80::from_bytes(&cpu_arr);
        self.bus.ram.copy_from_slice(main_ram);
        self.bus.load_state(&bus_state);
        self.bus.vdp.load_state(&vdp_state);
        self.bus.vdp.sprite_limit = self.config.sprite_limit;
        self.bus.audio.load_state(&audio_state);
        self.bus.hle_os7 = hle_state;

        if let Ok((_, fb_bytes)) = reader.read_section_bytes("FB") {
            if fb_bytes.len() == VDP_ACTIVE_PIXELS {
                self.bus.vdp.fb_active.copy_from_slice(fb_bytes);
            }
        }
        if let Ok(cart_state) = reader.read_section_exact_version::<ColecoCartridgeState>("CARTRIDGE", 1) {
            if let Some(cart) = self.bus.cart.as_mut() {
                cart.load_state(&cart_state);
            }
        }
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        for (i, slot) in out_bitset.iter_mut().enumerate() {
            if i < self.bus.dirty_pages.len() {
                *slot = self.bus.dirty_pages[i];
                self.bus.dirty_pages[i] = 0;
            } else {
                *slot = 0;
            }
        }
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.active_cheats = cheats
            .entries()
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    CheatKind::RamWrite {
                        region_id,
                        addr,
                        ..
                    } if region_id == COLECO_CHEAT_REGION_RAM && (addr as usize) < COLECO_SGM_RAM_BYTES
                )
            })
            .cloned()
            .collect();
        if let Some(cart) = self.bus.cart.as_mut() {
            cart.sync_rom_cheats(cheats);
        }
        self.apply_ram_cheats();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if let (Some(slot), Some(cart)) = (self.bus.battery_slot.as_mut(), self.bus.cart.as_mut())
        {
            if cart.is_persistent_dirty() {
                slot.flush_from_cart(cart)?;
                cart.clear_persistent_dirty();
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
