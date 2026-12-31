// SPDX-License-Identifier: MIT
//! Complete clean-room Nintendo Virtual Boy system engine ([`VbMachine`]) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`]:
//! - NEC V810 (NVC) @ `20.0 MHz` (`397_840` cycles/frame = `50.2715 Hz`) via Stage 1 `V810Cpu`
//! - VIP Dual-Eye `384×224` 32-World Stereoscopic Renderer (all 5 `VbStereoMode`s incl. `768×224` SBS)
//! - VSU 6-Channel Stereo Audio -> 48 kHz `DrcResampler`
//! - Programmable 16-bit Timer (`20 µs` / `100 µs`), Dual-D-Pad Serial Controller, Battery SRAM
//! - Compact guest-only `WMLT` SaveState (zero ROM bytes!), stride-1 Dirty-Page Rewind,
//!   and `VbCheatDecoder` integration via `sync_cheats`.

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
use wasmulator_cpu_v810::{V810Bus, V810Cpu, V810Snapshot};

use crate::bus::{VbBus, DIRTY_PAGE_VIP_DRAM_BASE, VB_BUS_ADDR_MASK, VB_MAIN_RAM_TRACKED_BYTES};
use crate::input::VbGamepad;
use crate::media::VbCartridge;
use crate::profile::{
    media_slots, VbConfig, VbEyeSelect, VbStereoMode, VB_CYCLES_PER_FRAME, VB_DESCRIPTOR,
};
use crate::sram::VbSramSaveState;
use crate::timer::{VbMiscHwRegs, VbTimer};
use crate::vip::VbVipSaveState;
use crate::vsu::VbVsuSaveState;

/// Current `WMLT` SaveState schema version for `SystemId::Vb = 22`.
pub const VB_SCHEMA_VERSION: u16 = 1;

/// Maximum single CPU block budget inside the event-driven frame scheduler.
const MAX_SLICE_CYCLES: u32 = 2_000;

/// Serializable scheduler & Region 2 hardware control metadata section (`"META"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct VbMetaSaveState {
    frame_number: u64,
    config: VbConfig,
    frame_cycle: u32,
    gamepad: VbGamepad,
    timer: VbTimer,
    misc_hw: VbMiscHwRegs,
}

/// Complete Nintendo Virtual Boy engine implementing [`Machine`] & [`DebugInspector`].
pub struct VbMachine {
    pub(crate) config: VbConfig,
    pub(crate) cpu: V810Cpu,
    pub(crate) bus: VbBus,
    pub(crate) frame_number: u64,
    pub(crate) frame_cycle: u32,
    active_cheats: CheatTable,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for VbMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl VbMachine {
    /// Creates a new Virtual Boy machine booted on the built-in clean-room synthetic V810 smoke ROM.
    pub fn new() -> Self {
        Self::with_config(VbConfig::default())
    }

    /// Creates a new Virtual Boy machine with explicit [`VbConfig`].
    pub fn with_config(config: VbConfig) -> Self {
        let cart = VbCartridge::synthetic_smoke();
        let mut machine = Self {
            config: config.normalized(),
            cpu: V810Cpu::new(),
            bus: VbBus::new(cart),
            frame_number: 0,
            frame_cycle: 0,
            active_cheats: CheatTable::new(),
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    // ---- Accessors & Runtime Configuration (Public Rust API for Wave 2B) ----

    #[inline]
    pub const fn config(&self) -> VbConfig {
        self.config
    }

    #[inline]
    pub const fn cpu(&self) -> &V810Cpu {
        &self.cpu
    }

    #[inline]
    pub fn cpu_mut(&mut self) -> &mut V810Cpu {
        &mut self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &VbBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut VbBus {
        &mut self.bus
    }

    /// Updates complete [`VbConfig`] atomically (clamping `anaglyph_ghosting` `0..=100`
    /// and `parallax_scale` `0..=200`).
    pub fn set_config(&mut self, config: VbConfig) {
        self.config = config.normalized();
    }

    /// Sets the active stereoscopic presentation mode (`anaglyph-red-cyan`, `2d-red`,
    /// `2d-grayscale`, `sbs-3d`, `anaglyph-red-blue`).
    pub fn set_stereo_mode(&mut self, stereo_mode: VbStereoMode) {
        self.config.stereo_mode = stereo_mode;
    }

    /// Sets single-eye selection (`left` or `right`) for 2D modes.
    pub fn set_eye_select(&mut self, eye_select: VbEyeSelect) {
        self.config.eye_select = eye_select;
    }

    /// Sets anaglyph cross-eye anti-ghosting balance (`0..=100`).
    pub fn set_anaglyph_ghosting(&mut self, ghosting: u8) {
        self.config.anaglyph_ghosting = VbConfig::normalize_anaglyph_ghosting(ghosting);
    }

    /// Sets stereoscopic hardware parallax scale percentage (`0..=200`, default `100`).
    pub fn set_parallax_scale(&mut self, scale: u16) {
        self.config.parallax_scale = VbConfig::normalize_parallax_scale(scale);
    }

    /// Returns JSON video/stereo options consumed by `apps/web/src/abi/wasm-loader.ts`.
    pub fn video_options_json(&self) -> String {
        self.config.video_options_json()
    }

    /// Loads a `.vb` / `.vboy` / `.bin` cartridge image (empty slice loads built-in smoke ROM).
    pub fn load_rom_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let cart = VbCartridge::from_bytes(bytes)?;
        self.bus.cart = cart;
        self.bus.cart.sync_rom_cheats(self.active_cheats.entries());
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Exports persistent Cartridge Battery SRAM bytes (`8 KiB` – `64 KiB`).
    pub fn save_persistent_data(&self) -> Vec<u8> {
        self.bus.sram.export_persistent_bytes()
    }

    /// Loads persistent Cartridge Battery SRAM bytes (`8 KiB` – `64 KiB`).
    pub fn load_persistent_data(&mut self, data: &[u8]) -> Result<(), CoreError> {
        self.bus.sram.load_persistent_bytes(data);
        Ok(())
    }

    /// Exports raw bytes for a media slot (`0 = CART`, `1 = SRAM`).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::CART => self.bus.cart.raw_bytes.clone(),
            media_slots::SRAM => self.save_persistent_data(),
            _ => Vec::new(),
        }
    }

    // ---- Internal Event-Driven Hardware Advancement ----

    #[inline]
    fn advance_peripherals(&mut self, cycles: u32) {
        if cycles == 0 {
            return;
        }
        self.bus.timer.tick(cycles);
        self.bus.gamepad.tick(cycles);
        self.bus.misc_hw.tick(cycles);
        self.bus.catch_up_vsu(self.cpu.cycles());
    }

    /// Computes exact CPU cycles until the next scheduled VIP, Timer, Link, or Gamepad hardware event,
    /// capped to `frame_end - self.frame_cycle`.
    #[inline]
    fn cycles_to_next_event(&self, frame_end: u32) -> u32 {
        let vip_next = self
            .bus
            .vip
            .next_event_frame_cycle(self.frame_cycle, frame_end);
        let mut delta = vip_next.saturating_sub(self.frame_cycle);
        let timer_next = self.bus.timer.cycles_to_next_zero();
        if timer_next < delta {
            delta = timer_next;
        }
        let pad_next = self.bus.gamepad.cycles_to_next_event();
        if pad_next < delta {
            delta = pad_next;
        }
        let link_next = self.bus.misc_hw.cycles_to_next_link_event();
        if link_next < delta {
            delta = link_next;
        }
        delta.max(1)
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
        let pc = self.cpu.pc() & VB_BUS_ADDR_MASK;
        let full_pc = self.cpu.pc();
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
                    && bp.kind == BreakpointKind::Execute
                    && (bp.addr == full_pc || (bp.addr & VB_BUS_ADDR_MASK) == pc)
            })
            .map(|bp| bp.id)
    }

    fn check_mem_breakpoint(&self, cpu_id: u8, addr: u32, is_write: bool) -> Option<u32> {
        let masked = addr & VB_BUS_ADDR_MASK;
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == cpu_id
                    && (bp.addr & VB_BUS_ADDR_MASK) == masked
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

impl Machine for VbMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        &VB_DESCRIPTOR
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        self.cpu.reset();
        self.frame_cycle = 0;
        if hard {
            self.frame_number = 0;
        }
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.gamepad.latch_input(ctx.input);
        self.apply_active_ram_cheats();

        let parallax_scale = self.config.parallax_scale;
        let mut total_cycles = 0u64;
        let mut total_slices_instrs = 0u64;

        // Start of hardware display frame (`!frame_started` -> FRAMESTART / GAMESTART).
        if !self.bus.vip.frame_started {
            self.bus.vip.begin_frame();
        }

        while self.frame_cycle < VB_CYCLES_PER_FRAME {
            self.bus.yield_requested = false;
            let to_event = self.cycles_to_next_event(VB_CYCLES_PER_FRAME);

            let ran = if self.cpu.halted() && !self.cpu.state().has_deliverable_interrupt(&self.bus)
            {
                // O(1) bit-exact HALT fast-forward directly to the next IRQ/VIP/Timer boundary!
                let skip = to_event.min(VB_CYCLES_PER_FRAME - self.frame_cycle);
                self.cpu
                    .set_cycles(self.cpu.cycles().wrapping_add(u64::from(skip)));
                self.bus.idle_cycles(skip);
                skip
            } else {
                let budget = to_event.min(MAX_SLICE_CYCLES);
                let cyc = self.cpu.step_block(&mut self.bus, budget);
                total_slices_instrs = total_slices_instrs.saturating_add(1);
                cyc
            };

            self.frame_cycle = self.frame_cycle.saturating_add(ran);
            total_cycles = total_cycles.saturating_add(u64::from(ran));
            self.advance_peripherals(ran);
            self.bus.vip.sync_to_frame_cycle(
                self.frame_cycle,
                parallax_scale,
                &mut self.bus.dirty_pages,
                DIRTY_PAGE_VIP_DRAM_BASE,
            );
        }

        // Preserve any tiny sub-instruction cycle overshoot cleanly into the next frame.
        self.frame_cycle -= VB_CYCLES_PER_FRAME;
        self.bus.vip.frame_started = false;

        if ctx.present_video {
            self.bus.vip.present_to_sink(ctx.video, self.config);
        }
        let audio_frames = self.bus.vsu.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        Ok(FrameStats {
            cycles_executed: total_cycles,
            instructions_executed: total_slices_instrs,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty: self.bus.sram.dirty,
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.gamepad.latch_input(ctx.input);
        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;

        let parallax_scale = self.config.parallax_scale;
        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut frame_completed = false;
        let mut hit_bp = None;

        while cycles < max_cycles {
            if !self.bus.vip.frame_started {
                self.bus.vip.begin_frame();
            }

            self.bus.step_mem_accesses.clear();
            let c = self.cpu.step(&mut self.bus);
            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);

            self.frame_cycle = self.frame_cycle.saturating_add(c);
            self.advance_peripherals(c);
            self.bus.vip.sync_to_frame_cycle(
                self.frame_cycle,
                parallax_scale,
                &mut self.bus.dirty_pages,
                DIRTY_PAGE_VIP_DRAM_BASE,
            );

            if self.frame_cycle >= VB_CYCLES_PER_FRAME {
                self.frame_cycle -= VB_CYCLES_PER_FRAME;
                self.bus.vip.frame_started = false;
                frame_completed = true;
                if ctx.present_video {
                    self.bus.vip.present_to_sink(ctx.video, self.config);
                }
                self.frame_number = self.frame_number.wrapping_add(1);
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
        let _ = self.bus.vsu.flush_audio(ctx.audio, ctx.drc_fill_ratio);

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
        self.bus.gamepad.latch_input(ctx.input);
        if !self.bus.vip.frame_started {
            self.bus.vip.begin_frame();
        }

        if let Some(p) = probe.as_deref_mut() {
            let trace = self.cpu.trace_snapshot(&self.bus);
            let mut regs = [0u32; 16];
            regs.copy_from_slice(&trace.gpr[0..16]);
            let opcode = u32::from(trace.hw0) | (u32::from(trace.hw1) << 16);
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: trace.cycles,
                pc: trace.pc,
                opcode,
                regs,
                flags: trace.psw,
            });
        }

        let has_mem_bp = probe.is_some()
            || self
                .breakpoints
                .iter()
                .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;
        self.bus.step_mem_accesses.clear();

        let cycles = self.cpu.step(&mut self.bus);
        self.bus.track_mem_access = false;

        if let Some(p) = probe {
            for &(cpu_id, addr, val, is_write) in &self.bus.step_mem_accesses {
                p.on_memory_access(cpu_id, addr, val, is_write);
            }
        }

        self.frame_cycle = self.frame_cycle.saturating_add(cycles);
        self.advance_peripherals(cycles);
        self.bus.vip.sync_to_frame_cycle(
            self.frame_cycle,
            self.config.parallax_scale,
            &mut self.bus.dirty_pages,
            DIRTY_PAGE_VIP_DRAM_BASE,
        );

        let mut frame_completed = false;
        if self.frame_cycle >= VB_CYCLES_PER_FRAME {
            self.frame_cycle -= VB_CYCLES_PER_FRAME;
            self.bus.vip.frame_started = false;
            frame_completed = true;
            if ctx.present_video {
                self.bus.vip.present_to_sink(ctx.video, self.config);
            }
            self.frame_number = self.frame_number.wrapping_add(1);
        }
        let _ = self.bus.vsu.flush_audio(ctx.audio, ctx.drc_fill_ratio);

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
            media_slots::SRAM => self.bus.sram.mount_storage(storage),
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CART => {
                let _ = self.bus.sram.flush_storage();
                self.load_rom_bytes(&[])
            }
            media_slots::SRAM => {
                let _ = self.bus.sram.flush_storage();
                self.bus.sram.storage = None;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.bus.cart.fingerprint
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // Pure guest-only deterministic TLV sections (ZERO ROM bytes!).
        let meta = VbMetaSaveState {
            frame_number: self.frame_number,
            config: self.config,
            frame_cycle: self.frame_cycle,
            gamepad: self.bus.gamepad.clone(),
            timer: self.bus.timer.clone(),
            misc_hw: self.bus.misc_hw.clone(),
        };
        writer.write_section_serde("META", 1, &meta)?;
        writer.write_section_serde("CPU_V810", 1, &self.cpu.snapshot())?;
        // `"MAIN_RAM"` (`320 KiB` = `80` 4 KiB pages) powers stride-1 Dirty-Page XOR+lz4 Rewind!
        writer.write_section_slices("MAIN_RAM", 1, &self.bus.main_ram_slices())?;
        writer.write_section_serde("SRAM", 1, &self.bus.sram.save_state())?;
        writer.write_section_serde("VIP", 1, &self.bus.vip.save_state())?;
        writer.write_section_serde("VSU", 1, &self.bus.vsu.save_state())?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Vb, VB_SCHEMA_VERSION)?;

        let (_, meta): (u16, VbMetaSaveState) = reader.read_section_serde("META")?;
        let (_, cpu_snap): (u16, V810Snapshot) = reader.read_section_serde("CPU_V810")?;
        let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
        if main_ram.len() != VB_MAIN_RAM_TRACKED_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid VB MAIN_RAM length ({}, expected {})",
                main_ram.len(),
                VB_MAIN_RAM_TRACKED_BYTES
            )));
        }
        let (_, sram_st): (u16, VbSramSaveState) = reader.read_section_serde("SRAM")?;
        let (_, vip_st): (u16, VbVipSaveState) = reader.read_section_serde("VIP")?;
        let (_, vsu_st): (u16, VbVsuSaveState) = reader.read_section_serde("VSU")?;

        self.frame_number = meta.frame_number;
        self.config = meta.config.normalized();
        self.frame_cycle = meta.frame_cycle;
        self.bus.gamepad = meta.gamepad;
        self.bus.timer = meta.timer;
        self.bus.misc_hw = meta.misc_hw;

        self.cpu.restore_snapshot(cpu_snap);
        let restored_cycles = self.cpu.cycles();
        self.bus.vsu_last_sync_cycles = restored_cycles;
        self.bus.cpu_cycle_cursor = restored_cycles;
        self.bus.restore_main_ram_bytes(main_ram);
        self.bus.sram.load_state(&sram_st);
        self.bus.vip.load_state(&vip_st);
        self.bus.vsu.load_state(&vsu_st);
        self.bus.cart.sync_rom_cheats(self.active_cheats.entries());
        self.bus.yield_requested = false;
        self.bus.dirty_pages.clear();
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.dirty_pages.take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.active_cheats = cheats.clone();
        self.bus.cart.sync_rom_cheats(self.active_cheats.entries());
        self.cpu.invalidate_all();
        self.apply_active_ram_cheats();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus.sram.flush_storage()
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }
}
