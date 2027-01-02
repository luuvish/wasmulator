// SPDX-License-Identifier: MIT
//! Complete clean-room Atari Lynx (I / II) engine ([`LynxMachine`], `SystemId::Lynx = 29`)
//! implementing [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`].
//!
//! - Reuses 100% Tier 1 `wasmulator-cpu-6502` (`Cpu6502::new_gte_65sc02`, `Bus6502::{on_cycle,
//!   halt_low, on_halt_cycle}`, `step_exact`).
//! - Suzy Hardware Sprite Engine (SCB linked-list blitter, all 8 sprite types, literal/RLE,
//!   1/2/3/4 bpp, 8.8 scaling/stretching/tilting, 4-bit collision buffer + depository) &
//!   Hardware Math Unit (16×16→32 multiply + accumulate, 32÷16→32 divide).
//! - Mikey 8× cascadable timers (`TIM0`–`TIM7`), `160×102` 12-bit RGB444 LCD (`TIM0` HBlank
//!   palette splits, dynamic Normal / Left-90 / Right-90 TATE rotation + D-Pad remapping,
//!   LCD calibration & dot-grid), ComLynx UART loopback stub, and 4-ch LFSR/PCM stereo audio
//!   (Lynx I Mono & Lynx II Stereo `MPAN`/`MSTEREO`) into 48 kHz 16-tap+ SIMD Sinc DRC.
//! - `.lnx`/`.o`/`.lyx` loader, `93C46`–`93C86` 8/16-bit serial EEPROM Slot 1 persistence,
//!   Clean-Room HLE Boot default + optional BYO `"lynx-boot"` (512 B), deterministic `WMLT`
//!   SaveState (`LYNX_SCHEMA_VERSION = 1`), 1-frame Dirty-Page Rewind, `LynxCheatDecoder`
//!   Region `0` 64 KiB RAM + `ROM:` cheats.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatEntry, CheatKind, CheatTable, CheatWidth,
    CoreError, CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats, Machine,
    ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_6502::{flags, Bus6502, Cpu6502};
use wasmulator_runtime::LYNX_CHEAT_REGION_RAM;

use crate::bus::{LynxBus, LynxBusState};
use crate::cart::LynxCartridge;
use crate::profile::{
    firmware_ids, media_slots, LynxBiosMode, LynxConfig, LynxEffectiveOrientation, LynxModel,
    LynxOrientation, LYNX_BOOT_ROM_BYTES, LYNX_DESCRIPTOR, LYNX_RAM_BYTES, LYNX_TATE_DESCRIPTOR,
};
use crate::smoke_rom::{build_smoke_lnx, scenario_for_config, LynxSmokeScenario};

/// Current `WMLT` SaveState schema version for `SystemId::Lynx` (`29`).
pub const LYNX_SCHEMA_VERSION: u16 = 1;

/// Serializable scheduler & metadata section (`"META"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct LynxMetaSaveState {
    frame_number: u64,
    config: LynxConfig,
    user_media_mounted: bool,
}

/// Complete Atari Lynx (I / II) engine implementing [`Machine`] & [`DebugInspector`].
pub struct LynxMachine {
    pub(crate) config: LynxConfig,
    pub(crate) cpu: Cpu6502,
    pub(crate) bus: LynxBus,
    override_scenario: Option<LynxSmokeScenario>,
    user_media_mounted: bool,
    active_cheats: Vec<CheatEntry>,
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for LynxMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl LynxMachine {
    /// Creates a new Atari Lynx II machine booted on the built-in clean-room 65SC02 smoke cartridge
    /// (immediately runnable offline without external assets).
    pub fn new() -> Self {
        Self::with_config(LynxConfig::default())
    }

    /// Creates a new Atari Lynx II instance for Web Workers (`WasmulatorLynx`).
    pub fn new_for_wasm() -> Self {
        Self::with_config(LynxConfig::default())
    }

    /// Creates a new Atari Lynx machine with explicit [`LynxConfig`].
    pub fn with_config(config: LynxConfig) -> Self {
        let scenario = scenario_for_config(config);
        let smoke = build_smoke_lnx(scenario);
        let cart = LynxCartridge::from_bytes(&smoke).unwrap_or_else(|_| unreachable!());
        let mut machine = Self {
            config,
            cpu: Cpu6502::new_gte_65sc02(),
            bus: LynxBus::new(config, cart),
            override_scenario: None,
            user_media_mounted: false,
            active_cheats: Vec::new(),
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    /// Creates a new Atari Lynx machine preconfigured for a specific clean-room smoke scenario.
    pub fn with_smoke_scenario(config: LynxConfig, scenario: LynxSmokeScenario) -> Self {
        let smoke = build_smoke_lnx(scenario);
        let cart = LynxCartridge::from_bytes(&smoke).unwrap_or_else(|_| unreachable!());
        let mut machine = Self {
            config,
            cpu: Cpu6502::new_gte_65sc02(),
            bus: LynxBus::new(config, cart),
            override_scenario: Some(scenario),
            user_media_mounted: false,
            active_cheats: Vec::new(),
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    // ---- Accessors & Runtime Configuration ----

    #[inline]
    pub const fn config(&self) -> LynxConfig {
        self.config
    }

    /// Resolves the active physical display orientation from `config.orientation` and the loaded
    /// `.lnx` cartridge rotation header.
    #[inline]
    pub const fn effective_orientation(&self) -> LynxEffectiveOrientation {
        self.config.orientation.resolve(self.bus.cart.header.rotation)
    }

    #[inline]
    pub const fn cpu(&self) -> &Cpu6502 {
        &self.cpu
    }

    #[inline]
    pub fn cpu_mut(&mut self) -> &mut Cpu6502 {
        &mut self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &LynxBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut LynxBus {
        &mut self.bus
    }

    /// Selects a built-in clean-room smoke scenario (when no user media is mounted) and resets.
    pub fn set_smoke_scenario(&mut self, scenario: Option<LynxSmokeScenario>) {
        self.override_scenario = scenario;
        if !self.user_media_mounted {
            let sc = scenario.unwrap_or_else(|| scenario_for_config(self.config));
            let smoke = build_smoke_lnx(sc);
            if let Ok(mut cart) = LynxCartridge::from_bytes(&smoke) {
                let _ = self.bus.cart.flush_eeprom_storage();
                if let Some(storage) = self.bus.cart.eeprom_storage.take() {
                    let _ = cart.mount_eeprom_storage(storage);
                }
                self.bus.cart = cart;
                self.bus.cart.sync_rom_cheats(&self.active_cheats);
            }
        }
        self.reset(ResetKind::Hard);
    }

    /// Applies complete 6-field [`LynxConfig`] atomically. Returns `true` if a hard reset was
    /// required (e.g. `bios_mode` toggled between BYO Boot ROM and HLE) and rewind history should
    /// be cleared.
    pub fn set_config(&mut self, next: LynxConfig) -> bool {
        self.bus.flush_peripherals();
        let prev_byo = self.bus.byo_boot_active();
        let prev_model = self.config.model;
        self.config = next;
        self.bus.config = next;
        self.bus.mikey.audio.set_model(next.model);

        let byo_changed = self.bus.byo_boot_active() != prev_byo;
        let model_changed = next.model != prev_model;
        if byo_changed {
            self.reset(ResetKind::Hard);
            true
        } else {
            model_changed
        }
    }

    /// Selects Atari Lynx I (`Mono`) or Atari Lynx II (`Stereo`). Returns `true` if model changed.
    pub fn set_model(&mut self, model: LynxModel) -> bool {
        let mut next = self.config;
        next.model = model;
        self.set_config(next)
    }

    /// Updates dynamic TATE display orientation (`Auto`/`Normal`/`Left90`/`Right90`) and automatic
    /// D-Pad axis remapping live with zero reset and zero rewind wipe.
    pub fn set_orientation(&mut self, orientation: LynxOrientation, auto_rotate_controls: bool) {
        self.config.orientation = orientation;
        self.config.auto_rotate_controls = auto_rotate_controls;
        self.bus.config.orientation = orientation;
        self.bus.config.auto_rotate_controls = auto_rotate_controls;
    }

    /// Updates Lynx backlit LCD color correction and subtle LCD dot-grid overlay live.
    pub fn set_video_options(&mut self, lcd_color_correction: bool, lcd_grid: bool) {
        self.config.lcd_color_correction = lcd_color_correction;
        self.config.lcd_grid = lcd_grid;
        self.bus.config.lcd_color_correction = lcd_color_correction;
        self.bus.config.lcd_grid = lcd_grid;
    }

    /// Updates boot firmware mode (`Auto`/`Hle`/`Bios`). Returns `true` if active boot mode
    /// switched and a hard reset occurred.
    pub fn set_bios_mode(&mut self, bios_mode: LynxBiosMode) -> bool {
        let mut next = self.config;
        next.bios_mode = bios_mode;
        self.set_config(next)
    }

    /// Returns JSON video/runtime options consumed by Web/CLI tooling, including live
    /// `"effective_orientation"` (`"normal"` | `"left-90"` | `"right-90"`).
    pub fn video_options_json(&self) -> String {
        self.config
            .video_options_json_with_effective(self.effective_orientation())
    }

    /// Loads raw `.lnx`, `.o`, or `.lyx` cartridge bytes (or reverts to built-in smoke cartridge
    /// if `bytes` is empty), flushing and preserving any already-mounted Slot 1 EEPROM storage.
    pub fn load_rom_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let mut cart = if bytes.is_empty() {
            self.user_media_mounted = false;
            let sc = self
                .override_scenario
                .unwrap_or_else(|| scenario_for_config(self.config));
            let smoke = build_smoke_lnx(sc);
            LynxCartridge::from_bytes(&smoke)?
        } else {
            self.user_media_mounted = true;
            LynxCartridge::from_bytes(bytes)?
        };
        let _ = self.bus.cart.flush_eeprom_storage();
        if let Some(storage) = self.bus.cart.eeprom_storage.take() {
            cart.mount_eeprom_storage(storage)?;
        }
        self.bus.cart = cart;
        self.bus.cart.sync_rom_cheats(&self.active_cheats);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Clears a previously mounted optional local BYO Boot ROM (`"lynx-boot"`), reverting cleanly
    /// to Clean-Room HLE Boot and hard-resetting.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id.trim().eq_ignore_ascii_case(firmware_ids::LYNX_BOOT) {
            self.bus.byo_boot_rom = None;
            self.reset(ResetKind::Hard);
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown Atari Lynx firmware slot '{slot_id}'"
            )))
        }
    }

    /// Returns `true` when writable media slot `slot_id` (`1 = EEPROM`) has unsaved changes.
    pub fn media_slot_dirty(&self, slot_id: u8) -> bool {
        match slot_id {
            media_slots::EEPROM => self.bus.cart.is_persistent_dirty(),
            _ => false,
        }
    }

    /// Exports persistent Slot 1 `93Cxx` EEPROM bytes.
    pub fn save_persistent_data(&self) -> Vec<u8> {
        self.bus.cart.export_eeprom_bytes()
    }

    /// Loads persistent Slot 1 `93Cxx` EEPROM bytes.
    pub fn load_persistent_data(&mut self, data: &[u8]) -> Result<(), CoreError> {
        self.bus.cart.load_eeprom_bytes(data);
        Ok(())
    }

    /// Exports raw bytes for a media slot (`0 = CART`, `1 = EEPROM`).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::CART => self.bus.cart.raw_bytes.clone(),
            media_slots::EEPROM => self.save_persistent_data(),
            _ => Vec::new(),
        }
    }

    // ---- Internal Cheats & Breakpoint Helpers ----

    fn apply_ram_cheats(&mut self) {
        if self.active_cheats.is_empty() {
            return;
        }
        for entry in &self.active_cheats {
            if !entry.enabled {
                continue;
            }
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            {
                if region_id != LYNX_CHEAT_REGION_RAM || addr > 0xFFFF {
                    continue;
                }
                let n = width.byte_len();
                let base = addr as u16;
                if let Some(cmp) = compare {
                    let mut raw = [0u8; 4];
                    for (i, slot) in raw.iter_mut().take(n).enumerate() {
                        *slot = self.bus.ram[usize::from(base.wrapping_add(i as u16))];
                    }
                    let mask = match width {
                        CheatWidth::U8 => 0xFF,
                        CheatWidth::U16 => 0xFFFF,
                        CheatWidth::U32 => u32::MAX,
                    };
                    if (u32::from_le_bytes(raw) & mask) != (cmp & mask) {
                        continue;
                    }
                }
                let bytes = value.to_le_bytes();
                for (i, &b) in bytes.iter().take(n).enumerate() {
                    self.bus.write_ram_byte(base.wrapping_add(i as u16), b);
                }
            }
        }
    }

    /// Steps one 65SC02 instruction or Suzy `CPUSLEEP` DMA halt slice (bounded by `max_halt`
    /// cycles) and coordinates Mikey IRQ-wakeup suspend/resume cleanly across ISRs.
    #[inline]
    fn step_cpu_one(&mut self, max_halt: u32) -> u32 {
        // When `CPUSLEEP` is holding the bus for Suzy DMA at an instruction boundary, run halted
        // cycles directly so any Mikey IRQ wakeup immediately enters the ISR without leaking the
        // instruction following `CPUSLEEP`.
        if self.bus.halt_low() {
            let mut halted = 0u32;
            let limit = max_halt.max(1);
            while halted < limit && self.bus.halt_low() {
                self.bus.on_cycle();
                self.cpu.cycles = self.cpu.cycles.wrapping_add(1);
                halted = halted.saturating_add(1);
                if self.bus.halt_low() {
                    self.bus.on_halt_cycle();
                }
                if self.bus.mikey.frame_complete {
                    break;
                }
            }
            return halted;
        }

        // If a Mikey IRQ woke `CPUSLEEP` (or was already asserted when `CPUSLEEP` was written),
        // enter the hardware IRQ vector immediately when `I == 0` so the post-`CPUSLEEP` opcode
        // does not execute prematurely before Suzy finishes.
        if self.bus.mikey.cpu_sleep_saved && self.bus.mikey.irq_wakeup_pending {
            if self.bus.mikey.irq_asserted() && !self.cpu.get_flag(flags::I) {
                self.bus.mikey.irq_wakeup_pending = false;
                self.bus.mikey.irq_wakeup_in_isr = true;
                self.bus.force_immediate_irq = true;
                self.cpu.set_irq_line(true);
                let c = self.cpu.step_exact(&mut self.bus);
                self.bus.force_immediate_irq = false;
                return c;
            }
            // IRQs masked (`I == 1`) or already cleared: stay awake.
            self.bus.mikey.irq_wakeup_pending = false;
            self.bus.mikey.cpu_sleep_saved = false;
        }

        let i_before = self.cpu.get_flag(flags::I);
        let c = self.cpu.step_exact(&mut self.bus);
        let i_after = self.cpu.get_flag(flags::I);

        if self.bus.mikey.cpu_sleep_saved
            && self.bus.mikey.irq_wakeup_in_isr
            && i_before
            && !i_after
        {
            // ISR returned (`RTI` / `CLI`, I: 1 -> 0): resume Suzy `CPUSLEEP` if work remains.
            self.bus.mikey.irq_wakeup_in_isr = false;
            self.bus.mikey.cpu_sleep_saved = false;
            if !self.bus.mikey.suzy_done && self.bus.suzy.wants_bus() {
                self.bus.mikey.cpu_sleep = true;
            }
        }
        c
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let pc = u32::from(self.cpu.pc);
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
                    && bp.kind == BreakpointKind::Execute
                    && (bp.addr & 0xFFFF) == pc
            })
            .map(|bp| bp.id)
    }

    fn check_mem_breakpoint(&self, addr: u16, is_write: bool) -> Option<u32> {
        let a = u32::from(addr);
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
                    && (bp.addr & 0xFFFF) == a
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

impl Machine for LynxMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        if self.effective_orientation().is_vertical() {
            &LYNX_TATE_DESCRIPTOR
        } else {
            &LYNX_DESCRIPTOR
        }
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        let hle_entry = self.bus.reset(hard);
        if hard {
            self.frame_number = 0;
        }
        if let Some(entry_pc) = hle_entry {
            // Clean-Room HLE Boot post-boot GTE/CMD 65SC02 register state.
            let prev_cycles = self.cpu.cycles;
            self.cpu = Cpu6502::new_gte_65sc02();
            if !hard {
                self.cpu.cycles = prev_cycles;
            }
            self.cpu.pc = entry_pc;
            self.cpu.sp = 0xFF;
            self.cpu.p = 0x24; // I=1, U=1, D=0
        } else if hard {
            // Hard reset in BYO Boot ROM mode runs power-on + 7-cycle RESET vector fetch.
            self.cpu.power_on(&mut self.bus);
        } else {
            // Soft reset in BYO Boot ROM mode preserves A/X/Y/cycles & runs hardware RESET.
            self.cpu.reset(&mut self.bus);
        }
        self.bus.flush_peripherals();
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        let eff_ori = self.effective_orientation();
        self.bus.present_video = ctx.present_video;
        self.bus.latch_input(ctx.input, eff_ori);
        self.apply_ram_cheats();

        let target_cycles = self.bus.mikey.estimated_cycles_per_frame();
        // Safety cap allows slight overshoot until TIM2 VBlank triggers cleanly.
        let max_cycles = target_cycles.saturating_add(4_096);
        self.bus.mikey.frame_complete = false;

        let mut cycles_executed = 0u64;
        let mut instructions_executed = 0u64;

        while cycles_executed < u64::from(max_cycles) {
            let rem = (u64::from(max_cycles) - cycles_executed).min(u64::from(u32::MAX)) as u32;
            let c = self.step_cpu_one(rem);
            cycles_executed = cycles_executed.saturating_add(u64::from(c));
            instructions_executed = instructions_executed.saturating_add(1);

            if self.bus.mikey.frame_complete {
                break;
            }
            if cycles_executed >= u64::from(target_cycles) && !self.bus.mikey.timers[0].count_enabled()
            {
                break;
            }
        }

        self.bus.flush_peripherals();

        if ctx.present_video {
            if !self.bus.mikey.frame_complete {
                // Fallback full-frame scan if guest disabled TIM0 HBlank timer.
                self.bus
                    .mikey
                    .render_full_frame_fallback(&self.bus.ram, self.config);
            }
            self.bus.mikey.present_to_sink(ctx.video, eff_ori);
        }
        self.bus.mikey.frame_complete = false;

        let audio_frames = self
            .bus
            .mikey
            .audio
            .flush_to_sink(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        Ok(FrameStats {
            cycles_executed,
            instructions_executed,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty: self.bus.cart.is_persistent_dirty(),
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        let eff_ori = self.effective_orientation();
        self.bus.present_video = ctx.present_video;
        self.bus.latch_input(ctx.input, eff_ori);

        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;

        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut frame_completed = false;
        let mut hit_bp = None;

        while cycles < max_cycles {
            self.bus.step_mem_accesses.clear();
            let rem = max_cycles - cycles;
            let c = self.step_cpu_one(rem);
            self.bus.flush_peripherals();

            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);

            if self.bus.mikey.frame_complete {
                self.bus.mikey.frame_complete = false;
                frame_completed = true;
                if ctx.present_video {
                    self.bus.mikey.present_to_sink(ctx.video, eff_ori);
                }
                self.frame_number = self.frame_number.wrapping_add(1);
            }

            if has_mem_bp {
                for &(addr, _, is_write) in &self.bus.step_mem_accesses {
                    if let Some(id) = self.check_mem_breakpoint(addr, is_write) {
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

        self.bus.track_mem_access = false;
        let _ = self
            .bus
            .mikey
            .audio
            .flush_to_sink(ctx.audio, ctx.drc_fill_ratio);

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
        mut probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        let eff_ori = self.effective_orientation();
        self.bus.present_video = ctx.present_video;
        self.bus.latch_input(ctx.input, eff_ori);

        if let Some(p) = probe.as_deref_mut() {
            let opcode = u32::from(self.bus.peek(self.cpu.pc));
            let mut regs = [0u32; 16];
            regs[0] = u32::from(self.cpu.a);
            regs[1] = u32::from(self.cpu.x);
            regs[2] = u32::from(self.cpu.y);
            regs[3] = u32::from(self.cpu.sp);
            regs[4] = u32::from(self.bus.mapctl);
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: self.cpu.cycles,
                pc: u32::from(self.cpu.pc),
                opcode,
                regs,
                flags: u32::from(self.cpu.p),
            });
        }

        let has_mem_bp = probe.is_some()
            || self
                .breakpoints
                .iter()
                .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;
        self.bus.step_mem_accesses.clear();

        let cycles = self.step_cpu_one(u32::MAX);
        self.bus.flush_peripherals();
        self.bus.track_mem_access = false;

        if let Some(p) = probe {
            for &(addr, val, is_write) in &self.bus.step_mem_accesses {
                p.on_memory_access(0, u32::from(addr), u32::from(val), is_write);
            }
        }

        let mut frame_completed = false;
        if self.bus.mikey.frame_complete {
            self.bus.mikey.frame_complete = false;
            frame_completed = true;
            if ctx.present_video {
                self.bus.mikey.present_to_sink(ctx.video, eff_ori);
            }
            self.frame_number = self.frame_number.wrapping_add(1);
        }

        let _ = self
            .bus
            .mikey
            .audio
            .flush_to_sink(ctx.audio, ctx.drc_fill_ratio);

        let hit_bp = self
            .bus
            .step_mem_accesses
            .iter()
            .find_map(|&(addr, _, is_write)| self.check_mem_breakpoint(addr, is_write))
            .or_else(|| self.check_exec_breakpoint());

        Ok(StepStats {
            cycles_executed: cycles,
            instructions_executed: 1,
            frame_completed,
            hit_breakpoint: hit_bp,
        })
    }

    fn mount_media(
        &mut self,
        slot_id: u8,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CART => {
                let bytes = storage.read_all()?;
                self.load_rom_bytes(&bytes)
            }
            media_slots::EEPROM => self.bus.cart.mount_eeprom_storage(storage),
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CART => {
                let _ = self.bus.cart.flush_eeprom_storage();
                self.load_rom_bytes(&[])
            }
            media_slots::EEPROM => {
                let _ = self.bus.cart.flush_eeprom_storage();
                self.bus.cart.eeprom_storage = None;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        if !slot_id.trim().eq_ignore_ascii_case(firmware_ids::LYNX_BOOT) {
            return Err(CoreError::InvalidState(format!(
                "unknown Atari Lynx firmware slot '{slot_id}'"
            )));
        }
        if data.len() != LYNX_BOOT_ROM_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "invalid Atari Lynx Boot ROM size ({} B, expected {LYNX_BOOT_ROM_BYTES} B)",
                data.len()
            )));
        }
        let mut rom = [0u8; LYNX_BOOT_ROM_BYTES];
        rom.copy_from_slice(&data);
        self.bus.byo_boot_rom = Some(rom);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.bus.cart.fingerprint
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // Pure guest-only deterministic TLV sections (ZERO ROM bytes & ZERO Boot ROM bytes!).
        let meta = LynxMetaSaveState {
            frame_number: self.frame_number,
            config: self.config,
            user_media_mounted: self.user_media_mounted,
        };
        writer.write_section_serde("META", 1, &meta)?;
        writer.write_section_bytes("CPU65C02", 1, &self.cpu.to_bytes())?;
        // `"MAIN_RAM"` (`64 KiB` = `16 × 4 KiB` pages) tracked by `RewindBuffer`'s dirty-page path.
        writer.write_section_bytes("MAIN_RAM", 1, self.bus.ram.as_slice())?;
        writer.write_section_serde("BUS", 1, &self.bus.save_state())?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Lynx, LYNX_SCHEMA_VERSION)?;

        let (_, meta): (u16, LynxMetaSaveState) = reader.read_section_serde("META")?;
        let (_, cpu_bytes) = reader.read_section_bytes("CPU65C02")?;
        let cpu_arr: &[u8; 20] = cpu_bytes.try_into().map_err(|_| {
            CoreError::InvalidState(format!(
                "invalid Atari Lynx CPU65C02 snapshot length ({}, expected 20)",
                cpu_bytes.len()
            ))
        })?;
        let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
        if main_ram.len() != LYNX_RAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid Atari Lynx MAIN_RAM length ({}, expected {LYNX_RAM_BYTES})",
                main_ram.len()
            )));
        }
        let (_, bus_st): (u16, LynxBusState) = reader.read_section_serde("BUS")?;

        self.frame_number = meta.frame_number;
        self.config = meta.config;
        self.bus.config = meta.config;
        self.bus.mikey.audio.set_model(meta.config.model);
        self.user_media_mounted = meta.user_media_mounted;

        self.cpu = Cpu6502::from_bytes(cpu_arr);
        self.bus.ram.copy_from_slice(main_ram);
        self.bus.load_state(&bus_st);
        self.bus.cart.sync_rom_cheats(&self.active_cheats);
        self.bus.dirty_pages[0] = 0;
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        if let Some(slot) = out_bitset.first_mut() {
            *slot = self.bus.dirty_pages[0];
        }
        for slot in out_bitset.iter_mut().skip(1) {
            *slot = 0;
        }
        self.bus.dirty_pages[0] = 0;
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.active_cheats = cheats.entries().to_vec();
        self.bus.cart.sync_rom_cheats(&self.active_cheats);
        self.apply_ram_cheats();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus.cart.flush_eeprom_storage()
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }
}
