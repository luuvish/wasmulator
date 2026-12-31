// SPDX-License-Identifier: MIT
//! Complete clean-room Bandai WonderSwan / WonderSwan Color / SwanCrystal engine ([`WsMachine`])
//! implementing [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`].
//!
//! - Reused `wasmulator-cpu-x86` NEC V30 (`CpuModel::NecV30` @ `3.072 MHz`) with Stage 1
//!   [`DecodedBlockCache`] (no `jit-wasm` -> compact WASM binary + >50× realtime native speed).
//! - Scanline PPU (`224×144` @ `75.4717 Hz` = `159` scanlines × `256` cycles) with dynamic
//!   Horizontal ↔ Vertical `90°` CCW TATE rotation (`144×224`) & simultaneous dual-D-pad rotation.
//! - 4-channel Wavetable + Ch2 Voice + Ch3 Sweep + Ch4 15-bit LFSR Noise + Color Hyper Voice
//!   Stereo SDMA -> `48 kHz` SIMD windowed-Sinc `DrcResampler`.
//! - Bandai 2001/2003 mappers, Cart SRAM, Internal/External 93LCx6 EEPROM, Seiko S-3511A RTC,
//!   Clean-Room Direct Boot + optional BYO `ws-boot`, compact guest-only `WMLT` SaveState,
//!   stride-1 4 KiB Dirty-Page Rewind, and `WsCheatDecoder` support.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatTable, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, Machine, ResetKind, SaveStateReader,
    SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_x86::{reg, seg, CpuModel, X86Bus, X86Cpu, X86Snapshot};

use crate::apu::{WsApuSaveState, WS_APU_CYCLES_PER_SAMPLE};
use crate::bus::{irq_bit, WsBus, WsSocSaveState};
use crate::cartridge::{WsCartSaveState, WsCartridge};
use crate::ppu::WsPpuSaveState;
use crate::profile::{
    firmware_ids, media_slots, WsConfig, WsEffectiveModel, WsModel, WsMonoPalette, WsOrientation,
    WS_ACTIVE_LINES, WS_BOOT_COLOR_BYTES, WS_BOOT_MONO_BYTES, WS_COLOR_IRAM_BYTES,
    WS_CYCLES_PER_LINE, WS_DESCRIPTOR, WS_TATE_DESCRIPTOR,
};
use crate::smoke_rom::build_synthetic_smoke_rom;

/// Current `WMLT` SaveState schema version for `SystemId::Ws = 20`.
pub const WS_SCHEMA_VERSION: u16 = 1;

/// Active display cycles per scanline (`192` active + `64` HBlank = `256` cycles/scanline).
const WS_ACTIVE_CYCLES_PER_LINE: u32 = 192;
const WS_HBLANK_CYCLES_PER_LINE: u32 = WS_CYCLES_PER_LINE - WS_ACTIVE_CYCLES_PER_LINE;

/// Serializable scheduler & configuration metadata section (`"META"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct WsMetaSaveState {
    frame_number: u64,
    config: WsConfig,
    effective_model: WsEffectiveModel,
    cpu_cycle_debt: u32,
    current_scanline: u16,
    line_cycle_accum: u32,
    line_rendered: bool,
    line_started: bool,
}

/// Complete Bandai WonderSwan / Color / SwanCrystal engine implementing [`Machine`] & [`DebugInspector`].
pub struct WsMachine {
    pub(crate) config: WsConfig,
    pub(crate) cpu: X86Cpu,
    pub(crate) bus: WsBus,
    pub(crate) frame_number: u64,
    cpu_cycle_debt: u32,
    pub(crate) current_scanline: u16,
    pub(crate) line_cycle_accum: u32,
    line_rendered: bool,
    line_started: bool,
    active_cheats: CheatTable,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for WsMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl WsMachine {
    /// Creates a new WonderSwan / Color machine booted on the built-in clean-room synthetic V30MZ
    /// smoke ROM (immediately runnable offline without external assets).
    pub fn new() -> Self {
        Self::with_config(WsConfig::default())
    }

    /// Creates a new WonderSwan / Color machine with explicit [`WsConfig`].
    pub fn with_config(config: WsConfig) -> Self {
        let smoke = build_synthetic_smoke_rom();
        let cart = WsCartridge::from_bytes(&smoke).unwrap_or_else(|_| unreachable!());
        let effective = config.model.resolve(cart.header.color_supported);
        let bus = WsBus::new(effective, cart);
        let mut machine = Self {
            config,
            cpu: X86Cpu::new(CpuModel::NecV30Mz),
            bus,
            frame_number: 0,
            cpu_cycle_debt: 0,
            current_scanline: 0,
            line_cycle_accum: 0,
            line_rendered: false,
            line_started: false,
            active_cheats: CheatTable::new(),
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    // ---- Accessors & Runtime Configuration ----

    #[inline]
    pub const fn config(&self) -> WsConfig {
        self.config
    }

    #[inline]
    pub const fn effective_model(&self) -> WsEffectiveModel {
        self.bus.model
    }

    /// Returns `true` when the display & dual-D-pad controls are effectively in Vertical TATE
    /// (`144×224`, `90°` CCW) mode.
    #[inline]
    pub const fn effective_vertical(&self) -> bool {
        self.config
            .orientation
            .resolve_vertical(self.bus.cart.header.is_vertical)
    }

    #[inline]
    pub const fn cpu(&self) -> &X86Cpu {
        &self.cpu
    }

    #[inline]
    pub fn cpu_mut(&mut self) -> &mut X86Cpu {
        &mut self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &WsBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut WsBus {
        &mut self.bus
    }

    /// Updates complete [`WsConfig`] atomically. Returns `true` if the resolved silicon model
    /// changed (triggering a clean hard reset and rewind history clear).
    pub fn set_config(&mut self, next: WsConfig) -> bool {
        let prev_model = self.bus.model;
        self.config = next;
        let resolved = next.model.resolve(self.bus.cart.header.color_supported);
        let model_changed = resolved != prev_model;
        if model_changed {
            self.bus.reconfigure_model(resolved);
            self.reset(ResetKind::Hard);
        }
        model_changed
    }

    /// Updates the WonderSwan hardware model setting (`Auto`/`Mono`/`Color`/`SwanCrystal`).
    /// Returns `true` if the effective silicon model changed (triggers clean hard reset).
    pub fn set_model(&mut self, model: WsModel) -> bool {
        self.config.model = model;
        let resolved = model.resolve(self.bus.cart.header.color_supported);
        if resolved != self.bus.model {
            self.bus.reconfigure_model(resolved);
            self.reset(ResetKind::Hard);
            true
        } else {
            false
        }
    }

    /// Updates dynamic display orientation (`Auto`/`Horizontal`/`Vertical`) and simultaneous
    /// dual-D-pad input rotation immediately (supports mid-session hybrid TATE games with zero reset!).
    pub fn set_orientation(&mut self, orientation: WsOrientation, auto_rotate_controls: bool) {
        self.config.orientation = orientation;
        self.config.auto_rotate_controls = auto_rotate_controls;
    }

    /// Updates Color/SwanCrystal reflective LCD color correction and Mono 1-frame LCD persistence.
    pub fn set_video_options(&mut self, lcd_color_correction: bool, lcd_persistence: bool) {
        self.config.lcd_color_correction = lcd_color_correction;
        self.config.lcd_persistence = lcd_persistence;
    }

    /// Updates the active Mono 8-shade LCD palette (`Classic`/`Grayscale`/`Amber`).
    pub fn set_mono_palette(&mut self, mono_palette: WsMonoPalette) {
        self.config.mono_palette = mono_palette;
    }

    /// Returns JSON video/runtime options consumed by Web/CLI tooling.
    pub fn video_options_json(&self) -> String {
        self.config.video_options_json()
    }

    /// Loads raw `.ws` / `.wsc` cartridge bytes (or reverts to built-in synthetic smoke ROM if empty).
    pub fn load_rom_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let cart = if bytes.is_empty() {
            let smoke = build_synthetic_smoke_rom();
            WsCartridge::from_bytes(&smoke)?
        } else {
            WsCartridge::from_bytes(bytes)?
        };
        let resolved = self.config.model.resolve(cart.header.color_supported);
        self.bus.cart = cart;
        self.bus.reconfigure_model(resolved);
        self.bus.cart.sync_rom_cheats(self.active_cheats.entries());
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Clears a previously mounted optional BYO boot ROM (`"ws-boot"`), reverting to Clean-Room
    /// Direct Boot on the next reset (performs clean hard reset immediately).
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::WS_BOOT) {
            self.bus.boot_rom = None;
            self.reset(ResetKind::Hard);
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown WonderSwan firmware slot '{slot_id}'"
            )))
        }
    }

    /// Exports persistent Slot 1 save bytes (Cart SRAM / External EEPROM + optional Seiko RTC tail).
    pub fn save_persistent_data(&self) -> Vec<u8> {
        self.bus.cart.export_persistent_bytes()
    }

    /// Loads persistent Slot 1 save bytes (Cart SRAM / External EEPROM + optional Seiko RTC tail).
    pub fn load_persistent_data(&mut self, data: &[u8]) -> Result<(), CoreError> {
        self.bus.cart.load_persistent_bytes(data);
        Ok(())
    }

    /// Exports raw bytes for a media slot (`0 = CART`, `1 = SRAM/EEPROM/RTC`).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::CART => self.bus.cart.raw_rom.clone(),
            media_slots::SRAM => self.save_persistent_data(),
            _ => Vec::new(),
        }
    }

    /// Returns bytes written to the serial loopback port (`$B1`) since last hard reset.
    pub fn serial_output(&self) -> &[u8] {
        &self.bus.serial_log
    }

    // ---- Internal CPU & Scanline Execution ----

    #[inline]
    fn total_scanlines(&self) -> u16 {
        u16::from(self.bus.ppu.lcd_vtotal) + 1
    }

    #[inline]
    fn flush_bus_side_effects(&mut self) -> u32 {
        if self.bus.pending_smc_invalidate {
            self.bus.pending_smc_invalidate = false;
            self.cpu.invalidate_all();
        }
        let gdma = self.bus.pending_gdma_cycles;
        self.bus.pending_gdma_cycles = 0;
        gdma
    }

    #[inline]
    fn run_cpu_slice(&mut self, target_cycles: u32) -> (u64, u64) {
        if self.cpu_cycle_debt >= target_cycles {
            self.cpu_cycle_debt -= target_cycles;
            return (0, 0);
        }
        let budget = target_cycles - self.cpu_cycle_debt;
        let mut ran = 0u32;
        let mut instrs = 0u64;

        while ran < budget {
            let rem = budget - ran;
            let c = self.cpu.step_block(&mut self.bus, rem);
            let gdma = self.flush_bus_side_effects();
            let step_total = c.saturating_add(gdma);
            ran = ran.saturating_add(step_total.max(1));
            instrs = instrs.saturating_add(1);
        }
        self.cpu_cycle_debt = ran.saturating_sub(budget);
        (u64::from(ran), instrs)
    }

    #[inline]
    fn begin_scanline(&mut self, line: u16) {
        self.bus.ppu.line_cur = line as u8;
        if self.bus.ppu.line_cur == self.bus.ppu.line_cmp {
            self.bus.raise_irq(irq_bit::LINE_CMP);
        }
        // Real WonderSwan hardware latches the Sprite Attribute Table (OAM) internally at scanline 142.
        if line == 142 {
            self.bus
                .ppu
                .latch_oam(&self.bus.iram, self.bus.sys_ctrl2, self.bus.model);
        }
        if line == WS_ACTIVE_LINES {
            self.bus.raise_irq(irq_bit::VBLANK);
            self.bus.tick_vblank_timer();
        }
    }

    fn advance_scanline_progress(&mut self, cycles: u32, ctx: &mut FrameContext<'_>) -> bool {
        let mut frame_completed = false;
        if !self.line_started {
            self.begin_scanline(self.current_scanline);
            self.line_started = true;
        }

        self.line_cycle_accum = self.line_cycle_accum.saturating_add(cycles);

        loop {
            if !self.line_rendered && self.line_cycle_accum >= WS_ACTIVE_CYCLES_PER_LINE {
                if self.current_scanline < WS_ACTIVE_LINES
                    && (ctx.present_video || self.config.lcd_persistence)
                {
                    self.bus.ppu.render_scanline(
                        self.current_scanline,
                        &self.bus.iram,
                        self.bus.sys_ctrl2,
                        self.bus.model,
                        self.config,
                    );
                }
                // HBlank Timer ticks at HBlank start (cycle 192) while `LINE_CUR == line`.
                self.bus.tick_hblank_timer();
                self.line_rendered = true;
            }

            if self.line_cycle_accum < WS_CYCLES_PER_LINE {
                break;
            }

            self.line_cycle_accum -= WS_CYCLES_PER_LINE;
            self.line_rendered = false;
            self.current_scanline = self.current_scanline.wrapping_add(1);
            if self.current_scanline >= self.total_scanlines() {
                self.current_scanline = 0;
                frame_completed = true;
                if ctx.present_video {
                    self.bus
                        .ppu
                        .present_to_sink(ctx.video, self.effective_vertical());
                }
                self.frame_number = self.frame_number.wrapping_add(1);
            }
            self.begin_scanline(self.current_scanline);
            self.line_started = true;
        }

        frame_completed
    }

    fn apply_active_ram_cheats(&mut self) {
        if !self.active_cheats.has_active_cheats() {
            return;
        }
        for entry in self.active_cheats.active_ram_cheats() {
            self.bus.apply_ram_cheat_entry(entry);
        }
    }

    fn current_linear_pc(&self) -> u32 {
        let s = self.cpu.state();
        (s.segs[seg::CS].base.wrapping_add(s.eip & 0xFFFF)) & 0x000F_FFFF
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let lin_pc = self.current_linear_pc();
        let ip = self.cpu.state().eip & 0xFFFF;
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
                    && bp.kind == BreakpointKind::Execute
                    && ((bp.addr & 0x000F_FFFF) == lin_pc || bp.addr == ip)
            })
            .map(|bp| bp.id)
    }

    fn check_mem_breakpoint(&self, cpu_id: u8, addr: u32, is_write: bool) -> Option<u32> {
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == cpu_id
                    && (bp.addr & 0x000F_FFFF) == (addr & 0x000F_FFFF)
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

impl Machine for WsMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        if self.effective_vertical() {
            &WS_TATE_DESCRIPTOR
        } else {
            &WS_DESCRIPTOR
        }
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        self.cpu_cycle_debt = 0;
        self.current_scanline = 0;
        self.line_cycle_accum = 0;
        self.line_rendered = false;
        self.line_started = false;
        if hard {
            self.frame_number = 0;
        }
        self.cpu.reset();
        // Clean-Room Direct Boot initializes post-boot V30MZ stack pointer (`SS:SP = 0000:2000`)
        // matching hardware handoff when no BYO `ws-boot` ROM is mounted.
        if !self.bus.boot_rom_active() {
            self.cpu.state_mut().set_reg16(reg::SP, 0x2000);
        }
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        let eff_vert = self.effective_vertical();
        self.bus.latch_input(ctx.input, eff_vert, self.config);
        self.apply_active_ram_cheats();

        let mut total_cycles = 0u64;
        let mut total_blocks = 0u64;

        let mut line = 0u16;
        while line < self.total_scanlines() {
            self.current_scanline = line;
            self.begin_scanline(line);

            // Phase 1: Active display portion of scanline (`192` cycles = `3 × 64`-cycle APU/SDMA slices)
            // Ticking audio/LFSR/SDMA every 64 master cycles keeps `$92/$93` and `$4A..$52` live for CPU polling.
            for _ in 0..(WS_ACTIVE_CYCLES_PER_LINE / WS_APU_CYCLES_PER_SAMPLE) {
                let (c, i) = self.run_cpu_slice(WS_APU_CYCLES_PER_SAMPLE);
                total_cycles += c;
                total_blocks += i;
                self.bus.tick_audio_and_rtc(WS_APU_CYCLES_PER_SAMPLE);
            }

            // Render visible scanlines (`0..144`) right at end of active scanline
            if line < WS_ACTIVE_LINES && (ctx.present_video || self.config.lcd_persistence) {
                self.bus.ppu.render_scanline(
                    line,
                    &self.bus.iram,
                    self.bus.sys_ctrl2,
                    self.bus.model,
                    self.config,
                );
            }

            // HBlank Timer ticks at HBlank start (cycle 192) so ISRs execute during line `y` HBlank
            // and observe `LINE_CUR == y`.
            self.bus.tick_hblank_timer();

            // Phase 2: HBlank portion of scanline (`64` cycles = `1` APU/SDMA sample)
            let (c2, i2) = self.run_cpu_slice(WS_HBLANK_CYCLES_PER_LINE);
            total_cycles += c2;
            total_blocks += i2;
            self.bus.tick_audio_and_rtc(WS_HBLANK_CYCLES_PER_LINE);

            line += 1;
        }

        self.current_scanline = 0;
        self.line_cycle_accum = 0;
        self.line_rendered = false;
        self.line_started = false;

        if ctx.present_video {
            self.bus.ppu.present_to_sink(ctx.video, eff_vert);
        }
        let audio_frames = self.bus.apu.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        Ok(FrameStats {
            cycles_executed: total_cycles,
            instructions_executed: total_blocks,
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
        let eff_vert = self.effective_vertical();
        self.bus.latch_input(ctx.input, eff_vert, self.config);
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
            let rem = max_cycles.saturating_sub(cycles).max(1);
            let res = self.cpu.step_budgeted(&mut self.bus, rem);
            let gdma = self.flush_bus_side_effects();
            let c = res.cycles.saturating_add(gdma).max(1);
            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);

            self.bus.tick_audio_and_rtc(c);
            if self.advance_scanline_progress(c, ctx) {
                frame_completed = true;
            }

            if has_mem_bp {
                for &(cpu_id, addr, _, is_write) in &self.bus.step_mem_accesses {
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

        self.bus.track_mem_access = false;
        let _ = self.bus.apu.flush_audio(ctx.audio, ctx.drc_fill_ratio);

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
        let eff_vert = self.effective_vertical();
        self.bus.latch_input(ctx.input, eff_vert, self.config);
        let lin_pc = self.current_linear_pc();
        let opcode = u32::from(self.bus.peek8(lin_pc));

        if let Some(p) = probe.as_deref_mut() {
            let s = self.cpu.state();
            let mut regs = [0u32; 16];
            for (i, slot) in regs.iter_mut().take(8).enumerate() {
                *slot = u32::from(s.reg16(i));
            }
            regs[8] = u32::from(s.segs[seg::CS].selector);
            regs[9] = u32::from(s.segs[seg::DS].selector);
            regs[10] = u32::from(s.segs[seg::ES].selector);
            regs[11] = u32::from(s.segs[seg::SS].selector);
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: s.cycles,
                pc: lin_pc,
                opcode,
                regs,
                flags: s.eflags,
            });
        }

        let has_mem_bp = probe.is_some()
            || self
                .breakpoints
                .iter()
                .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;
        self.bus.step_mem_accesses.clear();

        let res = self.cpu.step(&mut self.bus);
        let gdma = self.flush_bus_side_effects();
        self.bus.track_mem_access = false;

        if let Some(p) = probe {
            for &(cpu_id, addr, val, is_write) in &self.bus.step_mem_accesses {
                p.on_memory_access(cpu_id, addr, val, is_write);
            }
        }

        let cycles = res.cycles.saturating_add(gdma).max(1);
        self.bus.tick_audio_and_rtc(cycles);
        let frame_completed = self.advance_scanline_progress(cycles, ctx);
        let _ = self.bus.apu.flush_audio(ctx.audio, ctx.drc_fill_ratio);

        let hit_bp = self
            .bus
            .step_mem_accesses
            .iter()
            .find_map(|&(cpu_id, addr, _, is_write)| {
                self.check_mem_breakpoint(cpu_id, addr, is_write)
            })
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
            media_slots::SRAM => self.bus.cart.mount_storage(storage),
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CART => {
                let _ = self.bus.cart.flush_storage();
                self.load_rom_bytes(&[])
            }
            media_slots::SRAM => {
                let _ = self.bus.cart.flush_storage();
                self.bus.cart.storage = None;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        if !slot_id.eq_ignore_ascii_case(firmware_ids::WS_BOOT) {
            return Err(CoreError::InvalidState(format!(
                "unknown WonderSwan firmware slot '{slot_id}'"
            )));
        }
        if data.len() != WS_BOOT_MONO_BYTES && data.len() != WS_BOOT_COLOR_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "invalid WonderSwan Boot ROM size ({} B, expected {WS_BOOT_MONO_BYTES} B Mono or {WS_BOOT_COLOR_BYTES} B Color)",
                data.len()
            )));
        }
        self.bus.boot_rom = Some(data);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.bus.cart.fingerprint
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // Pure guest-only deterministic TLV sections (ZERO ROM bytes & ZERO Boot ROM bytes!).
        let meta = WsMetaSaveState {
            frame_number: self.frame_number,
            config: self.config,
            effective_model: self.bus.model,
            cpu_cycle_debt: self.cpu_cycle_debt,
            current_scanline: self.current_scanline,
            line_cycle_accum: self.line_cycle_accum,
            line_rendered: self.line_rendered,
            line_started: self.line_started,
        };
        writer.write_section_serde("META", 1, &meta)?;
        writer.write_section_serde("CPU_V30", 1, &self.cpu.snapshot())?;
        // `"MAIN_RAM"` (`64 KiB` = `16` × `4 KiB` pages) tracked by `RewindBuffer`'s sparse dirty-page path!
        writer.write_section_bytes("MAIN_RAM", 1, self.bus.iram.as_slice())?;
        writer.write_section_serde("SOC", 1, &self.bus.save_soc_state())?;
        writer.write_section_serde(
            "PPU",
            1,
            &self.bus.ppu.save_state(self.config.lcd_persistence),
        )?;
        writer.write_section_serde("APU", 1, &self.bus.apu.save_state())?;
        writer.write_section_serde("CART", 1, &self.bus.cart.save_state())?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Ws, WS_SCHEMA_VERSION)?;

        let (_, meta): (u16, WsMetaSaveState) = reader.read_section_serde("META")?;
        let (_, cpu_snap): (u16, X86Snapshot) = reader.read_section_serde("CPU_V30")?;
        let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
        if main_ram.len() != WS_COLOR_IRAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid WonderSwan MAIN_RAM length ({}, expected {WS_COLOR_IRAM_BYTES})",
                main_ram.len()
            )));
        }
        let (_, soc_st): (u16, WsSocSaveState) = reader.read_section_serde("SOC")?;
        let (_, ppu_st): (u16, WsPpuSaveState) = reader.read_section_serde("PPU")?;
        let (_, apu_st): (u16, WsApuSaveState) = reader.read_section_serde("APU")?;
        let (_, cart_st): (u16, WsCartSaveState) = reader.read_section_serde("CART")?;

        self.frame_number = meta.frame_number;
        self.config = meta.config;
        self.bus.reconfigure_model(meta.effective_model);
        self.cpu_cycle_debt = meta.cpu_cycle_debt;
        self.current_scanline = meta.current_scanline;
        self.line_cycle_accum = meta.line_cycle_accum;
        self.line_rendered = meta.line_rendered;
        self.line_started = meta.line_started;

        self.cpu.restore(&cpu_snap);
        self.bus.iram.copy_from_slice(main_ram);
        self.bus.load_soc_state(&soc_st);
        self.bus.ppu.load_state(&ppu_st);
        self.bus.apu.load_state(&apu_st);
        self.bus.cart.load_state(&cart_st);
        self.bus.cart.sync_rom_cheats(self.active_cheats.entries());
        self.bus.dirty_pages.clear();
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.dirty_pages.take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.active_cheats = cheats.clone();
        self.bus.cart.sync_rom_cheats(self.active_cheats.entries());
        self.apply_active_ram_cheats();
        self.cpu.invalidate_all();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus.cart.flush_storage()
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }
}
