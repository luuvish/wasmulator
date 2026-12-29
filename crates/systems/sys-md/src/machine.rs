// SPDX-License-Identifier: MIT
//! Complete Sega Mega Drive / Genesis system engine ([`MdMachine`]) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`].
//!
//! - Dual-CPU scanline-accurate synchronization: Motorola 68000 @ `7.670454 MHz` (NTSC) /
//!   `7.600489 MHz` (PAL) + Zilog Z80 @ `3.579545 MHz` (NTSC) / `3.546894 MHz` (PAL) +
//!   optional clean-room SVP (Samsung SSP1601 DSP).
//! - Event-accurate YM7101 VDP (`HINT` / `VINT` / `DMA` / `Shadow & Highlight` / `Interlace 2`).
//! - YM2612 + SN76489 mixed into 48 kHz SIMD windowed-Sinc `DrcResampler`.
//! - Guest-only `WMLT` TLV SaveState (`MD_SCHEMA_VERSION = 1`), stride-1 Dirty-Page Rewind,
//!   and Mega Drive Game Genie + Pro Action Replay cheat wiring.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatTable, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, Machine, PixelFormat, ResetKind,
    SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_m68k::{BusM68k, CpuM68k, M68kSaveState};
use wasmulator_cpu_z80::{CpuZ80, CPU_Z80_STATE_BYTES};

use crate::audio::MdAudioSaveState;
use crate::bus::{MdBus, Z80BusView, MD_WRAM_BYTES, MD_Z80_RAM_BYTES};
use crate::cartridge::{CartridgeSaveState, MdCartridge};
use crate::input::MdInputSaveState;
use crate::profile::{
    media_slots, MdConfig, MdEffectiveRegion, MdPadMode, MdRegionSetting, MdVideoOptions,
    MD_ACTIVE_MASTER_CYCLES_PER_LINE, MD_DISPLAY_MAX_WIDTH, MD_HBLANK_MASTER_CYCLES_PER_LINE,
    MD_M68K_CLOCK_DIV, MD_Z80_CLOCK_DIV,
};
use crate::vdp::VdpSaveState;

/// Current `WMLT` SaveState schema version for `SystemId::Md`.
pub const MD_SCHEMA_VERSION: u16 = 1;

/// Master-clock divisor for optional SVP (SSP1601 DSP @ ~23 MHz -> `master / 2.33 ≈ 3 / 7`).
const SVP_MASTER_NUM: u32 = 3;
const SVP_MASTER_DEN: u32 = 7;

/// Serializable scheduler & bus metadata section (`"META"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct MdMetaSaveState {
    frame_number: u64,
    config: MdConfig,
    effective_region: MdEffectiveRegion,
    m68k_master_accum: u32,
    z80_master_accum: u32,
    svp_master_accum: u32,
    z80_busreq: bool,
    z80_reset: bool,
    z80_bank: u16,
    z80_int_lines: u8,
    tmss_latch: [u8; 4],
    pending_audio_master_cycles: u32,
    dma_stall_master_cycles: u32,
    current_scanline: u16,
    line_master_offset: u32,
}

/// Complete Sega Mega Drive / Genesis system engine implementing [`Machine`].
pub struct MdMachine {
    pub(crate) config: MdConfig,
    pub(crate) m68k: CpuM68k,
    pub(crate) z80: CpuZ80,
    pub(crate) bus: MdBus,
    pub(crate) frame_number: u64,
    m68k_master_accum: u32,
    z80_master_accum: u32,
    svp_master_accum: u32,
    z80_int_lines: u8,
    current_scanline: u16,
    active_cheats: CheatTable,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for MdMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl MdMachine {
    /// Creates a new Mega Drive / Genesis machine with default Auto region, 6-button pad,
    /// and standard video/audio options.
    pub fn new() -> Self {
        Self::with_config(MdConfig::default())
    }

    /// Creates a new Mega Drive / Genesis machine with explicit [`MdConfig`].
    pub fn with_config(config: MdConfig) -> Self {
        let effective = match config.region {
            MdRegionSetting::Auto | MdRegionSetting::NtscU => MdEffectiveRegion::NtscU,
            MdRegionSetting::NtscJ => MdEffectiveRegion::NtscJ,
            MdRegionSetting::Pal => MdEffectiveRegion::Pal,
        };
        let mut bus = MdBus::new(effective, config.video_options);
        bus.input.pad_mode = config.pad_mode;
        let mut machine = Self {
            config,
            m68k: CpuM68k::new(),
            z80: CpuZ80::new(),
            bus,
            frame_number: 0,
            m68k_master_accum: 0,
            z80_master_accum: 0,
            svp_master_accum: 0,
            z80_int_lines: 0,
            current_scanline: 0,
            active_cheats: CheatTable::new(),
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    // ---- Accessors & Runtime Configuration ----

    #[inline]
    pub const fn config(&self) -> MdConfig {
        self.config
    }

    #[inline]
    pub const fn effective_region(&self) -> MdEffectiveRegion {
        self.bus.effective_region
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
    pub const fn bus(&self) -> &MdBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut MdBus {
        &mut self.bus
    }

    /// Resolves effective hardware region from `self.config.region` and mounted cartridge header.
    fn resolve_effective_region(&self) -> MdEffectiveRegion {
        match self.config.region {
            MdRegionSetting::Auto => self
                .bus
                .cart
                .as_ref()
                .map_or(MdEffectiveRegion::NtscU, |c| c.header.detected_region),
            MdRegionSetting::NtscU => MdEffectiveRegion::NtscU,
            MdRegionSetting::NtscJ => MdEffectiveRegion::NtscJ,
            MdRegionSetting::Pal => MdEffectiveRegion::Pal,
        }
    }

    /// Sets user region override (`0=auto`, `1=ntsc-u`, `2=ntsc-j`, `3=pal`).
    /// Returns `true` if the resolved active region changed (so WASM bridge can clear rewind).
    pub fn set_region(&mut self, setting: MdRegionSetting) -> bool {
        self.config.region = setting;
        let next = self.resolve_effective_region();
        if next != self.bus.effective_region {
            let pal_changed = next.is_pal() != self.bus.effective_region.is_pal();
            self.bus.effective_region = next;
            self.bus.vdp.is_pal = next.is_pal();
            if pal_changed {
                self.bus.audio.reconfigure_region(next);
            }
            return true;
        }
        false
    }

    /// Sets active controller pad mode (`false` = 3-button, `true` = 6-button).
    pub fn set_pad_mode(&mut self, six_button: bool) {
        let mode = MdPadMode::from_six_button(six_button);
        self.config.pad_mode = mode;
        self.bus.input.pad_mode = mode;
    }

    /// Updates Mega Drive video & YM2612 DAC options immediately without resetting guest state.
    pub fn set_video_options(&mut self, options: MdVideoOptions) {
        self.config.video_options = options;
        self.bus.vdp.options = options;
        self.bus.audio.set_ym2612_ladder(options.ym2612_ladder);
    }

    /// Returns the locked `#105` JSON string for current video/audio options.
    pub fn video_options_json(&self) -> String {
        self.config.video_options.to_json()
    }

    /// Exports raw bytes for a media slot (`0 = CARTRIDGE`, `1 = SAVE`).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        let Some(cart) = self.bus.cart.as_ref() else {
            return Vec::new();
        };
        match slot_id {
            media_slots::CARTRIDGE => cart.rom.clone(),
            media_slots::SAVE => cart.export_save_bytes(),
            _ => Vec::new(),
        }
    }

    /// Loads a raw or `.smd` cartridge directly (ergonomic helper for CLI/tests).
    pub fn load_cartridge_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let cart = MdCartridge::from_bytes(bytes)?;
        self.bus.cart = Some(cart);
        let next_region = self.resolve_effective_region();
        let pal_changed = next_region.is_pal() != self.bus.effective_region.is_pal();
        self.bus.effective_region = next_region;
        self.bus.vdp.is_pal = next_region.is_pal();
        if pal_changed {
            self.bus.audio.reconfigure_region(next_region);
        }
        self.reset(ResetKind::Hard);
        if let Some(cart) = self.bus.cart.as_mut() {
            cart.sync_rom_cheats(self.active_cheats.entries());
        }
        Ok(())
    }

    // ---- Dual-CPU + SVP + Audio Slice Execution ----

    /// Advances 68000, Z80, optional SVP DSP, and audio catch-up by `master_cycles`.
    #[inline]
    fn run_master_slice(&mut self, master_cycles: u32) -> (u64, u64) {
        let mut m68k_cycles_ran = 0u64;
        let mut m68k_instrs_ran = 0u64;

        // 1. Motorola 68000 (or DMA bus-freeze stall drain)
        let mut remaining_m68k_master = self.m68k_master_accum.saturating_add(master_cycles);
        while remaining_m68k_master >= MD_M68K_CLOCK_DIV {
            if self.bus.dma_stall_master_cycles > 0 {
                let consumed = remaining_m68k_master.min(self.bus.dma_stall_master_cycles);
                self.bus.dma_stall_master_cycles -= consumed;
                remaining_m68k_master -= consumed;
                self.bus.line_master_offset = self.bus.line_master_offset.saturating_add(consumed);
                self.bus.vdp.line_master_pos = self.bus.line_master_offset.min(3419) as u16;
                continue;
            }
            let budget_68k = remaining_m68k_master / MD_M68K_CLOCK_DIV;
            let mut ran = 0u32;
            while ran < budget_68k {
                if self.bus.should_yield() {
                    break;
                }
                let cyc = self.m68k.step(&mut self.bus);
                ran = ran.saturating_add(cyc);
                m68k_instrs_ran += 1;
            }
            m68k_cycles_ran += u64::from(ran);
            let master_used = ran.saturating_mul(MD_M68K_CLOCK_DIV);
            remaining_m68k_master = remaining_m68k_master.saturating_sub(master_used);
            if ran == 0 {
                break;
            }
        }
        self.m68k_master_accum = remaining_m68k_master;

        // Apply Z80 reset strobe triggered by 68k writing `$A11200`
        if self.bus.z80_reset_strobe {
            self.bus.z80_reset_strobe = false;
            self.z80.reset();
            self.z80.set_int_line(false);
            self.z80_int_lines = 0;
        }

        // 2. Zilog Z80 Sound Sub-CPU (`master / 15` = 3.579545 MHz NTSC)
        let total_z80_master = self.z80_master_accum.saturating_add(master_cycles);
        let z80_budget = total_z80_master / MD_Z80_CLOCK_DIV;
        self.z80_master_accum = total_z80_master % MD_Z80_CLOCK_DIV;
        if z80_budget > 0 && self.bus.z80_can_run() {
            let mut zbus = Z80BusView { bus: &mut self.bus };
            let ran = self.z80.run_cycles(&mut zbus, z80_budget);
            // Carry over any instruction overshoot cleanly so long-term Z80 clock has zero drift.
            if ran > z80_budget {
                let over_master = (ran - z80_budget).saturating_mul(MD_Z80_CLOCK_DIV);
                self.z80_master_accum = self.z80_master_accum.saturating_sub(over_master);
            }
        }

        // 3. Optional SVP (Samsung SSP1601 DSP) — zero cost when absent
        if let Some(cart) = self.bus.cart.as_mut() {
            if cart.svp.is_some() {
                let total_svp = self
                    .svp_master_accum
                    .saturating_add(master_cycles.saturating_mul(SVP_MASTER_NUM));
                let svp_budget = total_svp / SVP_MASTER_DEN;
                self.svp_master_accum = total_svp % SVP_MASTER_DEN;
                if svp_budget > 0 {
                    if let Some(svp) = cart.svp.as_mut() {
                        svp.run_cycles(&cart.rom, svp_budget);
                    }
                }
            }
        }

        // 4. Advance audio accumulator and catch up YM2612 + SN76489
        self.bus.pending_audio_master_cycles = self
            .bus
            .pending_audio_master_cycles
            .saturating_add(master_cycles);
        self.bus.catch_up_audio();

        (m68k_cycles_ran, m68k_instrs_ran)
    }

    /// Presents the rendered Mega Drive framebuffer (`256/320 × 224/240/448/480` RGBA8888).
    fn present_frame(&self, ctx: &mut FrameContext<'_>) {
        if !ctx.present_video {
            return;
        }
        let w = self.bus.vdp.frame_width.clamp(256, 320);
        let h = self.bus.vdp.frame_height.clamp(224, 480);
        let field = self.bus.vdp.present_field();
        if let Some(mut surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            let src_stride = usize::from(MD_DISPLAY_MAX_WIDTH) * 4;
            let copy_row = usize::from(w) * 4;
            let src = &self.bus.vdp.framebuffer;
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
        ctx.video.present(0, w, h, PixelFormat::Rgba8888, field);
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

impl Machine for MdMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        self.bus.effective_region.descriptor()
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        self.m68k_master_accum = 0;
        self.z80_master_accum = 0;
        self.svp_master_accum = 0;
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

        if self.bus.cart.is_some() {
            self.m68k.reset(&mut self.bus);
        } else {
            // Safe idle state when no cartridge is mounted yet
            self.m68k.halted = true;
        }
        self.bus.z80_reset_strobe = false;
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.input.latch_input(ctx.input);
        self.apply_active_ram_cheats();

        let total_lines = self.bus.effective_region.lines_per_frame();
        let mut total_m68k_cycles = 0u64;
        let mut total_m68k_instrs = 0u64;

        for line in 0..total_lines {
            self.current_scanline = line;
            self.bus.line_master_offset = 0;
            self.bus.vdp.begin_scanline(line);

            let act_h = self.bus.vdp.active_height();
            if line == act_h {
                // Start of VBlank: assert VDP VINT (68k IRQ 6) and pulse Z80 /INT for 1 line.
                self.bus.vdp.enter_vblank();
                self.z80.set_int_line(true);
                self.z80_int_lines = 1;
            }

            // Phase 1: Active display portion of scanline (`2560` master cycles)
            let (c1, i1) = self.run_master_slice(MD_ACTIVE_MASTER_CYCLES_PER_LINE);
            total_m68k_cycles += c1;
            total_m68k_instrs += i1;

            // Transition to HBlank: render active scanline & update HINT counter
            self.bus.vdp.in_hblank = true;
            if line < act_h {
                self.bus.vdp.render_scanline(line, ctx.present_video);
            }
            self.bus.vdp.step_hint_counter(line);

            // Phase 2: HBlank portion of scanline (`860` master cycles)
            let (c2, i2) = self.run_master_slice(MD_HBLANK_MASTER_CYCLES_PER_LINE);
            total_m68k_cycles += c2;
            total_m68k_instrs += i2;

            // End-of-scanline housekeeping
            self.bus.vdp.drain_fifo_scanline();
            self.bus.input.tick_scanline();
            if self.z80_int_lines > 0 {
                self.z80_int_lines -= 1;
                if self.z80_int_lines == 0 {
                    self.z80.set_int_line(false);
                }
            }
        }

        self.bus.vdp.end_frame();
        self.present_frame(ctx);
        let audio_frames = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        let persistent_dirty = self
            .bus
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
        self.bus.input.latch_input(ctx.input);
        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;

        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut hit_bp = None;

        while cycles < max_cycles {
            self.bus.step_mem_accesses.clear();
            let c = self.m68k.step(&mut self.bus);
            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);

            let master = c.saturating_mul(MD_M68K_CLOCK_DIV);
            // Step Z80 proportionally
            let total_z80 = self.z80_master_accum.saturating_add(master);
            let z80_budget = total_z80 / MD_Z80_CLOCK_DIV;
            self.z80_master_accum = total_z80 % MD_Z80_CLOCK_DIV;
            if z80_budget > 0 && self.bus.z80_can_run() {
                let mut zbus = Z80BusView { bus: &mut self.bus };
                let _ = self.z80.run_cycles(&mut zbus, z80_budget);
            }
            self.bus.pending_audio_master_cycles =
                self.bus.pending_audio_master_cycles.saturating_add(master);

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
        self.bus.catch_up_audio();
        let _ = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);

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
        self.bus.input.latch_input(ctx.input);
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

        let master = cycles.saturating_mul(MD_M68K_CLOCK_DIV);
        self.bus.pending_audio_master_cycles =
            self.bus.pending_audio_master_cycles.saturating_add(master);
        self.bus.catch_up_audio();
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
                let Some(cart) = self.bus.cart.as_mut() else {
                    return Err(CoreError::InvalidState(String::from(
                        "mount a cartridge in slot 0 before mounting battery save media in slot 1",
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
                if let Some(cart) = self.bus.cart.as_mut() {
                    let _ = cart.flush_save_storage();
                }
                self.bus.cart = None;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::SAVE => {
                if let Some(cart) = self.bus.cart.as_mut() {
                    let _ = cart.flush_save_storage();
                    cart.save_storage = None;
                }
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.bus.cart.as_ref().map_or([0u8; 32], |c| c.fingerprint)
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // Pure guest-only deterministic TLV sections (ZERO cartridge ROM bytes!).
        let meta = MdMetaSaveState {
            frame_number: self.frame_number,
            config: self.config,
            effective_region: self.bus.effective_region,
            m68k_master_accum: self.m68k_master_accum,
            z80_master_accum: self.z80_master_accum,
            svp_master_accum: self.svp_master_accum,
            z80_busreq: self.bus.z80_busreq,
            z80_reset: self.bus.z80_reset,
            z80_bank: self.bus.z80_bank,
            z80_int_lines: self.z80_int_lines,
            tmss_latch: self.bus.tmss_latch,
            pending_audio_master_cycles: self.bus.pending_audio_master_cycles,
            dma_stall_master_cycles: self.bus.dma_stall_master_cycles,
            current_scanline: self.current_scanline,
            line_master_offset: self.bus.line_master_offset,
        };
        writer.write_section_serde("META", 1, &meta)?;
        writer.write_section_serde("CPU_M68K", 1, &self.m68k.save_state())?;
        writer.write_section_bytes("CPU_Z80", 1, &self.z80.to_bytes())?;
        // `"MAIN_RAM"` is tracked by `RewindBuffer`'s dirty-page XOR+lz4 fast path!
        writer.write_section_bytes("MAIN_RAM", 1, self.bus.wram.as_slice())?;
        writer.write_section_bytes("Z80_RAM", 1, self.bus.z80_ram.as_slice())?;
        writer.write_section_serde("VDP", 1, &self.bus.vdp.save_state())?;
        writer.write_section_serde("AUDIO", 1, &self.bus.audio.save_state())?;
        writer.write_section_serde("INPUT", 1, &self.bus.input.save_state())?;
        let cart_st: Option<CartridgeSaveState> =
            self.bus.cart.as_ref().map(MdCartridge::save_state);
        writer.write_section_serde("CART", 1, &cart_st)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Md, MD_SCHEMA_VERSION)?;

        let (_, meta): (u16, MdMetaSaveState) = reader.read_section_serde("META")?;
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
        if main_ram.len() != MD_WRAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid 68k WRAM length ({}, expected {})",
                main_ram.len(),
                MD_WRAM_BYTES
            )));
        }
        let (_, z80_ram) = reader.read_section_bytes("Z80_RAM")?;
        if z80_ram.len() != MD_Z80_RAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid Z80 RAM length ({}, expected {})",
                z80_ram.len(),
                MD_Z80_RAM_BYTES
            )));
        }

        let (_, vdp_st): (u16, VdpSaveState) = reader.read_section_serde("VDP")?;
        let (_, audio_st): (u16, MdAudioSaveState) = reader.read_section_serde("AUDIO")?;
        let (_, input_st): (u16, MdInputSaveState) = reader.read_section_serde("INPUT")?;
        let (_, cart_st): (u16, Option<CartridgeSaveState>) = reader.read_section_serde("CART")?;

        self.frame_number = meta.frame_number;
        self.config = meta.config;
        self.bus.effective_region = meta.effective_region;
        self.m68k_master_accum = meta.m68k_master_accum;
        self.z80_master_accum = meta.z80_master_accum;
        self.svp_master_accum = meta.svp_master_accum;
        self.bus.z80_busreq = meta.z80_busreq;
        self.bus.z80_reset = meta.z80_reset;
        self.bus.z80_reset_strobe = false;
        self.bus.z80_bank = meta.z80_bank;
        self.z80_int_lines = meta.z80_int_lines;
        self.bus.tmss_latch = meta.tmss_latch;
        self.bus.pending_audio_master_cycles = meta.pending_audio_master_cycles;
        self.bus.dma_stall_master_cycles = meta.dma_stall_master_cycles;
        self.current_scanline = meta.current_scanline;
        self.bus.line_master_offset = meta.line_master_offset;

        self.m68k.load_state(&m68k_st);
        self.z80 = CpuZ80::from_bytes(&z80_arr);
        self.bus.wram.copy_from_slice(main_ram);
        self.bus.z80_ram.copy_from_slice(z80_ram);
        self.bus.vdp.load_state(&vdp_st);
        self.bus.audio.load_state(&audio_st);
        self.bus.input.load_state(&input_st);
        if let (Some(cart), Some(cst)) = (self.bus.cart.as_mut(), cart_st.as_ref()) {
            cart.load_state(cst);
            cart.sync_rom_cheats(self.active_cheats.entries());
        }
        self.bus.dirty_pages.clear();
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.dirty_pages.take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.active_cheats = cheats.clone();
        // Refresh CoW ROM patches (Game Genie + 68k PAR ROM)
        if let Some(cart) = self.bus.cart.as_mut() {
            cart.sync_rom_cheats(self.active_cheats.entries());
        }
        // Apply 68k big-endian RAM cheats (PAR RAM + Raw RAM) immediately so both
        // WasmMachineBridge (which runs `apply_frame_to_inspector` LE first) and direct CLI calls
        // observe exact 68000 big-endian words in 64 KiB Work RAM.
        self.apply_active_ram_cheats();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if let Some(cart) = self.bus.cart.as_mut() {
            cart.flush_save_storage()?;
        }
        Ok(())
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }
}
