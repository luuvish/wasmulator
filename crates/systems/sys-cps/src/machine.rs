// SPDX-License-Identifier: MIT
//! Complete clean-room Capcom CPS-1 / CPS-2 system engine ([`CpsMachine`]) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`].
//!
//! - Dual-CPU scanline-accurate execution:
//!   - Motorola 68000 @ `10.0 MHz` (`Cps1`) / `12.0 MHz` (`Cps1Qsound`) / `16.0 MHz` (`Cps2`)
//!   - Zilog Z80A @ `3.579545 MHz` (`Cps1`) / `8.0 MHz` (`Cps1Qsound` & `Cps2`)
//! - CPS-A / CPS-B & CPS-2 PPU (`384×224` @ `59.6374 Hz` + optional `90°`/`270°` TATE rotation)
//! - CPS-1 YM2151 OPM + OKI MSM6295 (`OkiPin7::High` = `/132`), or clean-room HLE QSound DSP
//! - 93C46 Serial EEPROM (`128` bytes) + `8 KiB` Board NVRAM persistence
//! - Compact guest-only `WMLT` SaveState (zero ROM bytes!), Dirty-Page Rewind, and `CpsCheatDecoder`.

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
use wasmulator_cpu_m68k::{CpuM68k, M68kSaveState};
use wasmulator_cpu_z80::{CpuZ80, CPU_Z80_STATE_BYTES};

use crate::audio::CpsAudioSaveState;
use crate::bus::{
    CpsBus, Z80BusView, CPS_MAIN_RAM_TRACKED_BYTES, CPS_QSOUND_RAM_BYTES, CPS_WRAM_BYTES,
    CPS_Z80_RAM_BYTES,
};
use crate::eeprom::CpsEepromSaveState;
use crate::input::CpsInputSaveState;
use crate::media::CpsRomSet;
use crate::ppu::{CpsPpuSaveState, CPS2_OBJ_BANK_BYTES, CPS_GFX_RAM_BYTES};
use crate::profile::{
    media_slots, CpsBoardProfile, CpsConfig, CpsEffectiveBoard, CpsRegion, CpsRotation,
    CPS_DESCRIPTOR, CPS_FIRST_ACTIVE_LINE, CPS_LINES_PER_FRAME, CPS_TATE_DESCRIPTOR,
    CPS_VBLANK_LINE,
};

/// Current `WMLT` SaveState schema version for `SystemId::Cps = 19`.
pub const CPS_SCHEMA_VERSION: u16 = 1;

/// Exact `250.0 Hz` QSound timer IRQ interval in Z80 T-states (`8_000_000 Hz / 250 Hz = 32_000`).
const QSOUND_IRQ_Z80_CYCLES: u32 = 32_000;

/// Serializable scheduler & latch metadata section (`"META"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct CpsMetaSaveState {
    frame_number: u64,
    config: CpsConfig,
    effective_board: CpsEffectiveBoard,
    m68k_cycle_debt: u32,
    z80_cycle_debt: u32,
    z80_clock_accum: u64,
    current_scanline: u16,
    line_cycle_accum: u32,
    line_rendered: bool,
    line_started: bool,
    qsound_irq_cycle_accum: u32,
    qsound_irq_pending: bool,
    sound_cmd: u8,
    sound_fade: u8,
    z80_rom_bank: u8,
    z80_reset_held: bool,
}

/// Complete Capcom CPS-1 / CPS-2 arcade engine implementing [`Machine`] & [`DebugInspector`].
pub struct CpsMachine {
    pub(crate) config: CpsConfig,
    pub(crate) m68k: CpuM68k,
    pub(crate) z80: CpuZ80,
    pub(crate) bus: CpsBus,
    pub(crate) frame_number: u64,
    m68k_cycle_debt: u32,
    z80_cycle_debt: u32,
    z80_clock_accum: u64,
    pub(crate) current_scanline: u16,
    line_cycle_accum: u32,
    line_rendered: bool,
    line_started: bool,
    qsound_irq_cycle_accum: u32,
    qsound_irq_pending: bool,
    active_cheats: CheatTable,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for CpsMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl CpsMachine {
    /// Creates a new Capcom CPS-1 / CPS-2 machine booted on the built-in clean-room synthetic
    /// smoke ROM (ready to execute immediately even before external ROM media is mounted).
    pub fn new() -> Self {
        Self::with_config(CpsConfig::default())
    }

    /// Creates a new CPS machine with explicit [`CpsConfig`].
    pub fn with_config(mut config: CpsConfig) -> Self {
        config.players = CpsConfig::normalize_players(config.players);
        let rom = CpsRomSet::synthetic_smoke();
        let effective = Self::resolve_board(config.board, rom.meta.detected_board);
        let bus = CpsBus::new(effective, config, rom);
        let mut machine = Self {
            config,
            m68k: CpuM68k::new(),
            z80: CpuZ80::new(),
            bus,
            frame_number: 0,
            m68k_cycle_debt: 0,
            z80_cycle_debt: 0,
            z80_clock_accum: 0,
            current_scanline: 0,
            line_cycle_accum: 0,
            line_rendered: false,
            line_started: false,
            qsound_irq_cycle_accum: 0,
            qsound_irq_pending: false,
            active_cheats: CheatTable::new(),
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    #[inline]
    const fn resolve_board(
        setting: CpsBoardProfile,
        detected: CpsEffectiveBoard,
    ) -> CpsEffectiveBoard {
        match setting {
            CpsBoardProfile::Auto => detected,
            CpsBoardProfile::Cps1 => CpsEffectiveBoard::Cps1,
            CpsBoardProfile::Cps1Qsound => CpsEffectiveBoard::Cps1Qsound,
            CpsBoardProfile::Cps2 => CpsEffectiveBoard::Cps2,
        }
    }

    // ---- Accessors & Runtime Configuration ----

    #[inline]
    pub const fn config(&self) -> CpsConfig {
        self.config
    }

    #[inline]
    pub const fn effective_board(&self) -> CpsEffectiveBoard {
        self.bus.board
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
    pub const fn bus(&self) -> &CpsBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut CpsBus {
        &mut self.bus
    }

    /// Updates complete [`CpsConfig`] atomically. Returns `true` if rewind history should clear.
    pub fn set_config(&mut self, mut next: CpsConfig) -> bool {
        next.players = CpsConfig::normalize_players(next.players);
        let prev_board = self.bus.board;
        let prev_players = self.config.players;
        let prev_region = self.config.region;

        self.config = next;
        self.bus.input.sync_config(next);
        self.bus.audio.set_qsound_echo(next.qsound_echo);

        let eff = Self::resolve_board(next.board, self.bus.rom.meta.detected_board);
        let board_changed = eff != prev_board;
        if board_changed {
            self.bus.reconfigure_board(eff);
            self.reset(ResetKind::Hard);
        }
        board_changed || prev_players != next.players || prev_region != next.region
    }

    /// Updates active CPS board profile (`Auto`/`Cps1`/`Cps1Qsound`/`Cps2`).
    /// Returns `true` if the resolved hardware board changed (triggers clean hard reset).
    pub fn set_board(&mut self, board: CpsBoardProfile) -> bool {
        self.config.board = board;
        let eff = Self::resolve_board(board, self.bus.rom.meta.detected_board);
        if eff != self.bus.board {
            self.bus.reconfigure_board(eff);
            self.reset(ResetKind::Hard);
            true
        } else {
            false
        }
    }

    /// Updates TATE display rotation (`Normal`/`TateCw`/`TateCcw`) and D-pad control rotation.
    pub fn set_rotation(&mut self, rotation: CpsRotation, tate_rotate_controls: bool) {
        self.config.rotation = rotation;
        self.config.tate_rotate_controls = tate_rotate_controls;
    }

    /// Selects 2-player or 4-player arcade cabinet input routing. Returns `true` if changed.
    pub fn set_players(&mut self, players: u8) -> bool {
        let norm = CpsConfig::normalize_players(players);
        let changed = self.config.players != norm;
        self.config.players = norm;
        self.bus.input.players = norm;
        changed
    }

    /// Selects arcade hardware region (`Us`/`Jp`/`Eu`). Returns `true` if changed.
    pub fn set_region(&mut self, region: CpsRegion) -> bool {
        let changed = self.config.region != region;
        self.config.region = region;
        self.bus.input.region = region;
        changed
    }

    /// Toggles clean-room HLE QSound echo/reverb feedback delay line immediately.
    pub fn set_qsound_echo(&mut self, enabled: bool) {
        self.config.qsound_echo = enabled;
        self.bus.audio.set_qsound_echo(enabled);
    }

    /// Updates CPS-1 DIP switches A, B, and C (`0x00..=0xFF`, active-LOW).
    pub fn set_dips(&mut self, dip_a: u8, dip_b: u8, dip_c: u8) {
        self.config.dip_a = dip_a;
        self.config.dip_b = dip_b;
        self.config.dip_c = dip_c;
        self.bus.input.dip_a = dip_a;
        self.bus.input.dip_b = dip_b;
        self.bus.input.dip_c = dip_c;
    }

    /// Returns JSON video/audio options consumed by `apps/web/src/abi/wasm-loader.ts`.
    pub fn video_options_json(&self) -> String {
        self.config.video_options_json()
    }

    /// Loads an unencrypted CPS container, PKZIP STORE bundle, raw 68k ROM, or empty (smoke ROM).
    pub fn load_rom_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let rom = CpsRomSet::from_bytes(bytes)?;
        let eff = Self::resolve_board(self.config.board, rom.meta.detected_board);
        self.bus.rom = rom;
        if let Some(init_eep) = self.bus.rom.initial_eeprom.clone() {
            self.bus.eeprom.load_persistent_bytes(&init_eep);
        }
        self.bus.reconfigure_board(eff);
        self.bus.rom.sync_rom_cheats(self.active_cheats.entries());
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Exports persistent 93C46 Serial EEPROM (`128` bytes) / Board NVRAM (`8320` bytes if used).
    pub fn save_persistent_data(&self) -> Vec<u8> {
        self.bus.eeprom.export_persistent_bytes()
    }

    /// Loads persistent 93C46 Serial EEPROM / Board NVRAM bytes.
    pub fn load_persistent_data(&mut self, data: &[u8]) -> Result<(), CoreError> {
        self.bus.eeprom.load_persistent_bytes(data);
        Ok(())
    }

    /// Exports raw bytes for a media slot (`0 = ROMSET`, `1 = EEPROM`).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::ROMSET => self.bus.rom.raw_container.clone(),
            media_slots::EEPROM => self.save_persistent_data(),
            _ => Vec::new(),
        }
    }

    // ---- Dual-CPU + Audio Slice Execution ----

    #[inline]
    fn run_m68k_slice(&mut self, target_cycles: u32) -> (u64, u64) {
        if self.m68k_cycle_debt >= target_cycles {
            self.m68k_cycle_debt -= target_cycles;
            return (0, 0);
        }
        let budget = target_cycles - self.m68k_cycle_debt;
        let mut ran = 0u32;
        let mut instrs = 0u64;
        while ran < budget {
            let cyc = self.m68k.step(&mut self.bus);
            ran = ran.saturating_add(cyc);
            instrs += 1;
        }
        self.m68k_cycle_debt = ran.saturating_sub(budget);
        (u64::from(ran), instrs)
    }

    /// Steps Z80 for `budget` T-states with dynamic per-instruction YM2151 IRQ line checks
    /// (preventing same-scanline ISR double-firing) and exact `250 Hz` (`32_000`-cycle)
    /// edge-acknowledged QSound timer IRQs cleared immediately upon Z80 IACK.
    #[inline]
    fn run_z80_budget(&mut self, budget: u32) -> u32 {
        let uses_qsound = self.bus.board.uses_qsound();
        let mut ran = 0u32;
        while ran < budget {
            if uses_qsound {
                self.z80.set_int_line(self.qsound_irq_pending);
            } else {
                self.z80.set_int_line(self.bus.audio.opm_irq_active());
            }

            let mut zbus = Z80BusView { bus: &mut self.bus };
            let cyc = u32::from(self.z80.step(&mut zbus));
            ran = ran.saturating_add(cyc);

            if uses_qsound {
                if self.bus.z80_irq_acked {
                    self.bus.z80_irq_acked = false;
                    self.qsound_irq_pending = false;
                    self.z80.set_int_line(false);
                }
                self.qsound_irq_cycle_accum = self.qsound_irq_cycle_accum.saturating_add(cyc);
                if self.qsound_irq_cycle_accum >= QSOUND_IRQ_Z80_CYCLES {
                    self.qsound_irq_cycle_accum -= QSOUND_IRQ_Z80_CYCLES;
                    self.qsound_irq_pending = true;
                    self.z80.set_int_line(true);
                }
            }
        }
        if !uses_qsound {
            self.z80.set_int_line(self.bus.audio.opm_irq_active());
        }
        ran
    }

    #[inline]
    fn run_z80_and_audio_slice(&mut self, m68k_cycles: u32) {
        if self.bus.z80_reset_strobe {
            self.bus.z80_reset_strobe = false;
            self.z80.reset();
            self.z80.set_int_line(false);
            self.z80_cycle_debt = 0;
            self.qsound_irq_pending = false;
            self.bus.z80_irq_acked = false;
        }

        // Advance active audio chips (YM2151 + OKI6295 on CPS-1, or HLE QSound on CPS-1Q/CPS-2)
        self.bus
            .audio
            .advance_m68k_cycles(m68k_cycles, &self.bus.rom.sample_rom);

        // Run Z80 proportionally via exact integer ratio `z80_hz / m68k_hz`, carrying overshoot
        // cycles in `z80_cycle_debt` so Z80 stays locked to hardware clock with zero fast drift.
        let m68k_hz = u64::from(self.bus.board.m68k_clock_hz());
        let z80_hz = u64::from(self.bus.board.z80_clock_hz());
        self.z80_clock_accum = self
            .z80_clock_accum
            .saturating_add(u64::from(m68k_cycles) * z80_hz);
        let raw_budget = (self.z80_clock_accum / m68k_hz) as u32;
        self.z80_clock_accum %= m68k_hz;

        if raw_budget > 0 && !self.bus.z80_reset_held {
            if self.z80_cycle_debt >= raw_budget {
                self.z80_cycle_debt -= raw_budget;
            } else {
                let budget = raw_budget - self.z80_cycle_debt;
                let ran = self.run_z80_budget(budget);
                self.z80_cycle_debt = ran.saturating_sub(budget);
            }
        }
    }

    /// Advances PPU scanline state, rendering, CPS-2 raster IRQs, and VBlank during single-step
    /// (`step_cycles` / `step_instruction`) execution. Returns `true` when a frame finishes.
    fn advance_scanline_progress(&mut self, m68k_cycles: u32, ctx: &mut FrameContext<'_>) -> bool {
        let line_cycles = self.bus.board.m68k_cycles_per_line();
        let active_cycles = (line_cycles * 3) / 4;
        let mut frame_completed = false;

        if !self.line_started {
            self.bus.ppu.begin_scanline(self.current_scanline);
            self.line_started = true;
        }

        self.line_cycle_accum = self.line_cycle_accum.saturating_add(m68k_cycles);

        if !self.line_rendered && self.line_cycle_accum >= active_cycles {
            if (CPS_FIRST_ACTIVE_LINE..CPS_VBLANK_LINE).contains(&self.current_scanline) {
                self.bus.ppu.render_scanline(
                    self.current_scanline - CPS_FIRST_ACTIVE_LINE,
                    &self.bus.rom.gfx_rom,
                    ctx.present_video,
                );
            }
            self.line_rendered = true;
        }

        while self.line_cycle_accum >= line_cycles {
            self.line_cycle_accum -= line_cycles;
            self.line_rendered = false;
            self.current_scanline = self.current_scanline.wrapping_add(1);
            if self.current_scanline >= CPS_LINES_PER_FRAME {
                self.current_scanline = 0;
                frame_completed = true;
                if ctx.present_video {
                    self.bus
                        .ppu
                        .present_to_sink(ctx.video, self.config.rotation);
                }
                self.frame_number = self.frame_number.wrapping_add(1);
            }
            self.bus.ppu.begin_scanline(self.current_scanline);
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

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let m68k_pc = self.m68k.pc & 0x00FF_FFFF;
        let z80_pc = u32::from(self.z80.pc);
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.kind == BreakpointKind::Execute
                    && ((bp.cpu_id == 0 && (bp.addr & 0x00FF_FFFF) == m68k_pc)
                        || (bp.cpu_id == 1 && (bp.addr & 0xFFFF) == z80_pc))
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

impl Machine for CpsMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        if self.config.rotation.is_vertical() {
            &CPS_TATE_DESCRIPTOR
        } else {
            &CPS_DESCRIPTOR
        }
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        self.m68k_cycle_debt = 0;
        self.z80_cycle_debt = 0;
        self.z80_clock_accum = 0;
        self.current_scanline = 0;
        self.line_cycle_accum = 0;
        self.line_rendered = false;
        self.line_started = false;
        self.qsound_irq_cycle_accum = 0;
        self.qsound_irq_pending = false;

        if hard {
            self.frame_number = 0;
            self.m68k = CpuM68k::new();
            self.z80.power_on();
        } else {
            self.z80.reset();
        }
        self.z80.set_int_line(false);
        self.z80.set_nmi_line(false);
        self.m68k.reset(&mut self.bus);
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.input.latch_input(ctx.input, self.config);
        self.apply_active_ram_cheats();

        let line_cycles = self.bus.board.m68k_cycles_per_line();
        let active_cycles = (line_cycles * 3) / 4;
        let hblank_cycles = line_cycles - active_cycles;

        let mut total_m68k_cycles = 0u64;
        let mut total_m68k_instrs = 0u64;

        for hw_line in 0..CPS_LINES_PER_FRAME {
            self.current_scanline = hw_line;
            self.bus.ppu.begin_scanline(hw_line);

            // Phase 1: Active display portion of scanline
            let (c1, i1) = self.run_m68k_slice(active_cycles);
            total_m68k_cycles += c1;
            total_m68k_instrs += i1;

            // Render visible scanlines (`hw_line = 16..240` -> visible `y = 0..224`) right before HBlank.
            if (CPS_FIRST_ACTIVE_LINE..CPS_VBLANK_LINE).contains(&hw_line) {
                self.bus.ppu.render_scanline(
                    hw_line - CPS_FIRST_ACTIVE_LINE,
                    &self.bus.rom.gfx_rom,
                    ctx.present_video,
                );
            }

            // Phase 2: HBlank portion of scanline
            let (c2, i2) = self.run_m68k_slice(hblank_cycles);
            total_m68k_cycles += c2;
            total_m68k_instrs += i2;

            // Advance Z80 Sound CPU + Audio chips in lockstep with this scanline
            self.run_z80_and_audio_slice(line_cycles);
        }

        self.current_scanline = 0;
        self.line_cycle_accum = 0;
        self.line_rendered = false;
        self.line_started = false;

        if ctx.present_video {
            self.bus
                .ppu
                .present_to_sink(ctx.video, self.config.rotation);
        }
        let audio_frames = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        Ok(FrameStats {
            cycles_executed: total_m68k_cycles,
            instructions_executed: total_m68k_instrs,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty: self.bus.eeprom.dirty,
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.input.latch_input(ctx.input, self.config);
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
            let c = self.m68k.step(&mut self.bus);
            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);

            self.run_z80_and_audio_slice(c);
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
        mut probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        self.bus.input.latch_input(ctx.input, self.config);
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
        self.bus.track_mem_access = has_mem_bp;
        self.bus.step_mem_accesses.clear();

        let cycles = self.m68k.step(&mut self.bus);
        self.bus.track_mem_access = false;

        if let Some(p) = probe {
            for &(cpu_id, addr, val, is_write) in &self.bus.step_mem_accesses {
                p.on_memory_access(cpu_id, addr, val, is_write);
            }
        }

        self.run_z80_and_audio_slice(cycles);
        let frame_completed = self.advance_scanline_progress(cycles, ctx);
        let _ = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);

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
            media_slots::ROMSET => {
                let bytes = storage.read_all()?;
                self.load_rom_bytes(&bytes)
            }
            media_slots::EEPROM => self.bus.eeprom.mount_storage(storage),
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::ROMSET => {
                let _ = self.bus.eeprom.flush_storage();
                // Revert cleanly to built-in clean-room synthetic smoke ROM.
                self.load_rom_bytes(&[])
            }
            media_slots::EEPROM => {
                let _ = self.bus.eeprom.flush_storage();
                self.bus.eeprom.storage = None;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.bus.rom.fingerprint
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // Pure guest-only deterministic TLV sections (ZERO ROM bytes!).
        let meta = CpsMetaSaveState {
            frame_number: self.frame_number,
            config: self.config,
            effective_board: self.bus.board,
            m68k_cycle_debt: self.m68k_cycle_debt,
            z80_cycle_debt: self.z80_cycle_debt,
            z80_clock_accum: self.z80_clock_accum,
            current_scanline: self.current_scanline,
            line_cycle_accum: self.line_cycle_accum,
            line_rendered: self.line_rendered,
            line_started: self.line_started,
            qsound_irq_cycle_accum: self.qsound_irq_cycle_accum,
            qsound_irq_pending: self.qsound_irq_pending,
            sound_cmd: self.bus.sound_cmd,
            sound_fade: self.bus.sound_fade,
            z80_rom_bank: self.bus.z80_rom_bank,
            z80_reset_held: self.bus.z80_reset_held,
        };
        writer.write_section_serde("META", 1, &meta)?;
        writer.write_section_serde("CPU_M68K", 1, &self.m68k.save_state())?;
        writer.write_section_bytes("CPU_Z80", 1, &self.z80.to_bytes())?;
        // `"MAIN_RAM"` (`272 KiB` = `68` 4 KiB pages) is tracked by `RewindBuffer`'s sparse dirty-page XOR+lz4 path!
        writer.write_section_slices(
            "MAIN_RAM",
            1,
            &[
                self.bus.wram.as_slice(),
                self.bus.ppu.gfx_ram.as_slice(),
                &self.bus.ppu.cps2_obj_ram[0],
                &self.bus.ppu.cps2_obj_ram[1],
            ],
        )?;
        writer.write_section_slices(
            "Z80_RAM",
            1,
            &[self.bus.z80_ram.as_slice(), self.bus.qsound_ram.as_slice()],
        )?;
        writer.write_section_serde("PPU", 1, &self.bus.ppu.save_state())?;
        writer.write_section_serde("AUDIO", 1, &self.bus.audio.save_state())?;
        writer.write_section_serde("INPUT", 1, &self.bus.input.save_state())?;
        writer.write_section_serde("EEPROM", 1, &self.bus.eeprom.save_state())?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Cps, CPS_SCHEMA_VERSION)?;

        let (_, meta): (u16, CpsMetaSaveState) = reader.read_section_serde("META")?;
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

        let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
        if main_ram.len() != CPS_MAIN_RAM_TRACKED_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid CPS MAIN_RAM length ({}, expected {})",
                main_ram.len(),
                CPS_MAIN_RAM_TRACKED_BYTES
            )));
        }
        let (_, z80_combined) = reader.read_section_bytes("Z80_RAM")?;
        if z80_combined.len() != CPS_Z80_RAM_BYTES + CPS_QSOUND_RAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid CPS Z80_RAM length ({}, expected {})",
                z80_combined.len(),
                CPS_Z80_RAM_BYTES + CPS_QSOUND_RAM_BYTES
            )));
        }

        let (_, ppu_st): (u16, CpsPpuSaveState) = reader.read_section_serde("PPU")?;
        let (_, audio_st): (u16, CpsAudioSaveState) = reader.read_section_serde("AUDIO")?;
        let (_, input_st): (u16, CpsInputSaveState) = reader.read_section_serde("INPUT")?;
        let (_, eep_st): (u16, CpsEepromSaveState) = reader.read_section_serde("EEPROM")?;

        self.frame_number = meta.frame_number;
        self.config = meta.config;
        self.bus.board = meta.effective_board;
        self.m68k_cycle_debt = meta.m68k_cycle_debt;
        self.z80_cycle_debt = meta.z80_cycle_debt;
        self.z80_clock_accum = meta.z80_clock_accum;
        self.current_scanline = meta.current_scanline;
        self.line_cycle_accum = meta.line_cycle_accum;
        self.line_rendered = meta.line_rendered;
        self.line_started = meta.line_started;
        self.qsound_irq_cycle_accum = meta.qsound_irq_cycle_accum;
        self.qsound_irq_pending = meta.qsound_irq_pending;
        self.bus.sound_cmd = meta.sound_cmd;
        self.bus.sound_fade = meta.sound_fade;
        self.bus.z80_rom_bank = meta.z80_rom_bank;
        self.bus.z80_reset_held = meta.z80_reset_held;
        self.bus.z80_reset_strobe = false;
        self.bus.z80_irq_acked = false;

        self.m68k.load_state(&m68k_st);
        self.z80 = CpuZ80::from_bytes(&z80_arr);

        let mut off = 0usize;
        self.bus
            .wram
            .copy_from_slice(&main_ram[off..off + CPS_WRAM_BYTES]);
        off += CPS_WRAM_BYTES;
        self.bus
            .ppu
            .gfx_ram
            .copy_from_slice(&main_ram[off..off + CPS_GFX_RAM_BYTES]);
        off += CPS_GFX_RAM_BYTES;
        self.bus.ppu.cps2_obj_ram[0].copy_from_slice(&main_ram[off..off + CPS2_OBJ_BANK_BYTES]);
        off += CPS2_OBJ_BANK_BYTES;
        self.bus.ppu.cps2_obj_ram[1].copy_from_slice(&main_ram[off..off + CPS2_OBJ_BANK_BYTES]);

        self.bus
            .z80_ram
            .copy_from_slice(&z80_combined[..CPS_Z80_RAM_BYTES]);
        self.bus
            .qsound_ram
            .copy_from_slice(&z80_combined[CPS_Z80_RAM_BYTES..]);

        self.bus.ppu.load_state(&ppu_st);
        self.bus.audio.load_state(&audio_st);
        self.bus.input.load_state(&input_st);
        self.bus.eeprom.load_state(&eep_st);
        self.bus.rom.sync_rom_cheats(self.active_cheats.entries());
        self.bus.dirty_pages.clear();
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.dirty_pages.take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.active_cheats = cheats.clone();
        self.bus.rom.sync_rom_cheats(self.active_cheats.entries());
        self.apply_active_ram_cheats();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus.eeprom.flush_storage()
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }
}
