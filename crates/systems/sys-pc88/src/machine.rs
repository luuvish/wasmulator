// SPDX-License-Identifier: MIT
//! Complete NEC PC-8801mkII SR / PC-8801MA system engine (`Pc88Machine`) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`].
//!
//! - Dual `CpuZ80` execution: Main CPU (`4 MHz` on `Mk2Sr`, `8 MHz` on `Ma`) + Sub CPU (`4 MHz` FDD)
//!   tightly synchronized on `i8255` PPI `$FC..=$FF` access.
//! - Clean-room HLE N88-BASIC / Disk IPL / Sub-CPU Disk BIOS + embedded `wasmulator-jis-font`,
//!   with seamless BYO ROM overrides (`pc88-n88`, `pc88-n88-0..3`, `pc88-disk`, `pc88-kanji`).
//! - Guest-only `WMLT` SaveState (`<= 10 ms`), 1-frame Dirty-Page Rewind, and Raw RAM cheats.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatKind, CheatTable, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, InterlaceField, Machine, PixelFormat,
    ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_z80::{BusZ80, CpuZ80, CPU_Z80_STATE_BYTES};
use wasmulator_runtime_common::sha256;

use crate::audio::Pc88AudioState;
use crate::bus::{Pc88Bus, Pc88BusState, EXRAM_BANK_SIZE, MAIN_RAM_SIZE};
use crate::cassette::CassetteSaveState;
use crate::hle::{dispatch_hle_trap, hle_rom_version_byte, hle_traps};
use crate::profile::{
    firmware_ids, media_slots, Pc88BootMode, Pc88Config, Pc88Profile, PC88_DISPLAY_HEIGHT,
    PC88_DISPLAY_WIDTH,
};
use crate::sub_cpu::{Pc88FdcState, SUB_RAM_SIZE};
use crate::video::{Pc88VideoState, GVRAM_TOTAL_SIZE, TVRAM_SIZE};

/// Current `WMLT` SaveState schema version for `SystemId::Pc88`.
pub const PC88_SCHEMA_VERSION: u16 = 1;

/// Serializable scheduler / machine metadata SaveState section (`"SCHEDULER"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Pc88SchedulerState {
    config: Pc88Config,
    frame_number: u64,
}

/// Complete NEC PC-8801mkII SR / PC-8801MA system engine implementing [`Machine`].
pub struct Pc88Machine {
    pub(crate) config: Pc88Config,
    pub(crate) main_cpu: CpuZ80,
    pub(crate) sub_cpu: CpuZ80,
    pub(crate) bus: Pc88Bus,
    media_fingerprints: [[u8; 32]; 3],
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for Pc88Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl Pc88Machine {
    /// Creates a new `PC-8801mkII SR` (V2 mode, 24 kHz, 512 KiB ExRAM) machine.
    pub fn new() -> Self {
        Self::with_config(Pc88Config::default())
    }

    /// Creates a new PC-8801 machine with explicit profile, boot mode, scanlines, and ExRAM size.
    pub fn with_config(config: Pc88Config) -> Self {
        let mut machine = Self {
            config,
            main_cpu: CpuZ80::new(),
            sub_cpu: CpuZ80::new(),
            bus: Pc88Bus::new(config),
            media_fingerprints: [[0u8; 32]; 3],
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    #[inline]
    pub const fn config(&self) -> Pc88Config {
        self.config
    }

    #[inline]
    pub const fn main_cpu(&self) -> &CpuZ80 {
        &self.main_cpu
    }

    #[inline]
    pub fn main_cpu_mut(&mut self) -> &mut CpuZ80 {
        &mut self.main_cpu
    }

    #[inline]
    pub const fn sub_cpu(&self) -> &CpuZ80 {
        &self.sub_cpu
    }

    #[inline]
    pub fn sub_cpu_mut(&mut self) -> &mut CpuZ80 {
        &mut self.sub_cpu
    }

    #[inline]
    pub const fn bus(&self) -> &Pc88Bus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut Pc88Bus {
        &mut self.bus
    }

    /// Reconfigures active PC-8801 profile (`Mk2Sr` / `Ma`), boot mode (`V2` / `V1H` / `V1S` / `N`),
    /// and 200-line scanlines toggle while preserving all mounted disks, cassette, and BYO firmware.
    pub fn set_pc88_profile(
        &mut self,
        profile: Pc88Profile,
        mode: Pc88BootMode,
        scanlines_200: bool,
    ) {
        let profile_changed = self.config.profile != profile;
        let mode_changed = self.config.mode != mode;

        self.config.profile = profile;
        self.config.mode = mode;
        self.config.scanlines_200 = scanlines_200;
        self.bus.config = self.config;
        self.bus.video.scanlines_200 = scanlines_200;
        self.bus.video.mode_15khz = mode.is_15khz();

        if profile_changed {
            self.bus.audio.reconfigure(profile);
            self.bus.hle_n88_rom[0x79D7] = hle_rom_version_byte(profile);
        }
        if profile_changed || mode_changed {
            self.reset(ResetKind::Hard);
        }
    }

    /// Clears a previously mounted BYO firmware slot (`pc88-n88`, `pc88-n88-0..3`, `pc88-n80`,
    /// `pc88-disk`, `pc88-kanji`, `pc88-kanji2`), restoring clean-room HLE / embedded `jis-font`.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        match slot_id {
            firmware_ids::N88 => {
                self.bus.byo_n88_rom = None;
                Ok(())
            }
            firmware_ids::N88_0 => {
                self.bus.byo_n88_ext[0] = None;
                Ok(())
            }
            firmware_ids::N88_1 => {
                self.bus.byo_n88_ext[1] = None;
                Ok(())
            }
            firmware_ids::N88_2 => {
                self.bus.byo_n88_ext[2] = None;
                Ok(())
            }
            firmware_ids::N88_3 => {
                self.bus.byo_n88_ext[3] = None;
                Ok(())
            }
            firmware_ids::N80 => {
                self.bus.byo_n80_rom = None;
                Ok(())
            }
            firmware_ids::DISK => {
                self.bus.sub.clear_byo_disk_rom();
                Ok(())
            }
            firmware_ids::KANJI => {
                self.bus.byo_kanji = None;
                Ok(())
            }
            firmware_ids::KANJI2 => {
                self.bus.byo_kanji2 = None;
                Ok(())
            }
            other => Err(CoreError::InvalidState(format!(
                "unknown PC-88 firmware slot '{other}'"
            ))),
        }
    }

    // ---- Multi-Disk `.d88` Archive & Per-Slot Dirty Controls ----

    /// Returns the number of sub-disks in floppy `slot_id` (`0` = Drive 1, `1` = Drive 2).
    pub fn disk_count(&self, slot_id: u8) -> u32 {
        match slot_id {
            media_slots::DRIVE_1 | media_slots::DRIVE_2 => {
                self.bus.sub.disk_count(usize::from(slot_id)) as u32
            }
            _ => 0,
        }
    }

    /// Returns the currently selected sub-disk index in floppy `slot_id` (`0` = Drive 1, `1` = Drive 2).
    pub fn current_disk(&self, slot_id: u8) -> u32 {
        match slot_id {
            media_slots::DRIVE_1 | media_slots::DRIVE_2 => {
                self.bus.sub.current_disk(usize::from(slot_id)) as u32
            }
            _ => 0,
        }
    }

    /// Selects active sub-disk `disk_index` inside a multi-disk `.d88` mounted on `slot_id`.
    pub fn select_disk(&mut self, slot_id: u8, disk_index: usize) -> Result<(), CoreError> {
        match slot_id {
            media_slots::DRIVE_1 | media_slots::DRIVE_2 => self
                .bus
                .sub
                .select_disk(usize::from(slot_id), disk_index)
                .map_err(|e| CoreError::InvalidMedia(e.to_string())),
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    /// Returns a JSON array of trimmed disk titles for floppy `slot_id`
    /// (falling back to `"Disk 1"`, `"Disk 2"`, ... when untitled).
    pub fn disk_names_json(&self, slot_id: u8) -> String {
        match slot_id {
            media_slots::DRIVE_1 | media_slots::DRIVE_2 => {
                let names = self.bus.sub.disk_names(usize::from(slot_id));
                let mut out = String::from("[");
                for (i, name) in names.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    for ch in name.chars() {
                        match ch {
                            '"' => out.push_str("\\\""),
                            '\\' => out.push_str("\\\\"),
                            '\n' => out.push_str("\\n"),
                            '\r' => out.push_str("\\r"),
                            '\t' => out.push_str("\\t"),
                            c if (c as u32) < 0x20 => {
                                let _ =
                                    core::fmt::write(&mut out, format_args!("\\u{:04x}", c as u32));
                            }
                            c => out.push(c),
                        }
                    }
                    out.push('"');
                }
                out.push(']');
                out
            }
            _ => String::from("[]"),
        }
    }

    /// Returns `true` when floppy `slot_id` (`0` = Drive 1, `1` = Drive 2) has unflushed writes.
    pub fn media_slot_dirty(&self, slot_id: u8) -> bool {
        match slot_id {
            media_slots::DRIVE_1 | media_slots::DRIVE_2 => {
                self.bus.sub.fdc.is_drive_dirty(usize::from(slot_id))
            }
            _ => false,
        }
    }

    // ---- Cassette Transport Controls (shared by Web WASM & CLI) ----

    pub fn cassette_rewind(&mut self) {
        self.bus.cassette.rewind();
    }

    pub fn cassette_fast_forward(&mut self) {
        self.bus.cassette.fast_forward();
    }

    pub fn cassette_seek(&mut self, block_index: usize) -> bool {
        self.bus.cassette.seek_block(block_index)
    }

    pub fn cassette_status_json(&self) -> String {
        self.bus.cassette.status_json()
    }

    /// Exports raw bytes for writable floppy media slots (`0` = Drive 1, `1` = Drive 2).
    pub fn export_media_bytes(&mut self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::DRIVE_1 => self.bus.sub.export_drive_bytes(0),
            media_slots::DRIVE_2 => self.bus.sub.export_drive_bytes(1),
            _ => Vec::new(),
        }
    }

    // ---- Dual-Z80 Lockstep Execution ----

    /// Configures the real `sub_cpu: CpuZ80` for a `0x0D` Execute Sub-CPU RAM handoff.
    #[inline]
    fn start_custom_sub_exec(&mut self, start_addr: u16) {
        self.bus.sub.fdc.set_motors(0x03);
        crate::sub_cpu::HleSubDiskBios::fdc_ensure_non_dma(&mut self.bus.sub.fdc);
        self.sub_cpu.pc = start_addr;
        self.sub_cpu.sp = 0x7FEE;
        self.sub_cpu.im = wasmulator_cpu_z80::InterruptMode::Mode1;
        self.sub_cpu.halted = false;
        self.sub_cpu.iff1 = false;
        self.sub_cpu.iff2 = false;
        self.bus.sub.ram[0x3FEE] = 0x00;
        self.bus.sub.ram[0x3FEF] = 0x00;
        self.bus.sub.dirty_ram_pages |= 0x08;
    }

    /// Catches up the 4 MHz Sub-CPU Z80 & `Upd765` FDC to match elapsed Main CPU cycles.
    #[inline]
    fn catch_up_sub_cpu(&mut self) {
        if let Some(start_addr) = self.bus.sub.hle_disk.take_exec_start_addr() {
            self.start_custom_sub_exec(start_addr);
        }

        let mut budget = self.bus.pending_sub_cycles;
        if budget == 0 {
            if self.bus.ppi_touched {
                self.bus.ppi_touched = false;
                self.bus.sub.service_hle_ppi();
                if let Some(start_addr) = self.bus.sub.hle_disk.take_exec_start_addr() {
                    self.start_custom_sub_exec(start_addr);
                }
            }
            return;
        }
        self.bus.pending_sub_cycles = 0;
        self.bus.ppi_touched = false;

        if self.bus.sub.is_hle_active() {
            // HLE Sub-CPU Disk BIOS active: advance uPD765A once and step idle Sub-CPU counters.
            self.bus.sub.fdc.step_cycles(budget);
            self.bus.sub.service_hle_ppi();
            if let Some(start_addr) = self.bus.sub.hle_disk.take_exec_start_addr() {
                self.start_custom_sub_exec(start_addr);
            } else {
                let mut ran = 0u32;
                while ran < budget {
                    let st = u32::from(self.sub_cpu.step(&mut self.bus.sub));
                    ran = ran.saturating_add(st.max(1));
                }
                return;
            }
        }

        // BYO `pc88-disk` ROM OR custom `0x0D` Sub-CPU code: step real Z80 + uPD765A FDC at 1x
        // speed with authentic `fdc.irq_pending()` wired to Sub-CPU `/INT`.
        let custom_hle_exec =
            self.bus.sub.using_hle_disk_bios() && self.bus.sub.hle_disk.custom_sub_exec;
        while budget > 0 {
            if custom_hle_exec && (self.sub_cpu.pc == 0x0000 || self.sub_cpu.pc == 0x00C1) {
                // Custom 0x0D routine returned to Sub-ROM command loop: cleanly resume HLE!
                self.bus
                    .sub
                    .hle_disk
                    .reenter_hle_from_custom_exec(&mut self.bus.sub.ppi);
                self.bus.sub.fdc.step_cycles(budget);
                self.bus.sub.service_hle_ppi();
                break;
            }
            self.sub_cpu.set_int_line(self.bus.sub.fdc.irq_pending());
            let st = u32::from(self.sub_cpu.step(&mut self.bus.sub));
            self.bus.sub.fdc.step_cycles(st);
            budget = budget.saturating_sub(st.max(1));
        }
        self.sub_cpu.set_int_line(self.bus.sub.fdc.irq_pending());
    }

    /// Executes one Main Z80 instruction (or clean-room HLE BIOS trap) and advances subsystems.
    #[inline(always)]
    fn step_one_main_instruction(&mut self) -> u32 {
        let t = if self.bus.using_hle_main_rom()
            && self.bus.is_main_rom_mapped()
            && matches!(
                self.main_cpu.pc,
                hle_traps::BOOT_IPL
                    | hle_traps::BASIC_TICK
                    | hle_traps::CON_PUTC
                    | hle_traps::N88_PUTC
                    | hle_traps::KEY_POLL
                    | hle_traps::DISK_READ
                    | hle_traps::DISK_WRITE
                    | hle_traps::KANJI_FETCH
                    | hle_traps::TAPE_READ
            ) {
            if dispatch_hle_trap(&mut self.main_cpu, &mut self.bus) {
                self.main_cpu.cycles = self.main_cpu.cycles.wrapping_add(10);
                10u32
            } else {
                u32::from(self.main_cpu.step(&mut self.bus))
            }
        } else {
            u32::from(self.main_cpu.step(&mut self.bus))
        };

        self.bus.advance_after_main_instruction(t);

        // Sync Sub-CPU immediately on PPI port access or periodically on scanline intervals
        if self.bus.ppi_touched || self.bus.pending_sub_cycles >= 256 {
            self.catch_up_sub_cpu();
        }
        self.main_cpu.set_int_line(self.bus.irq.irq_line());
        t
    }

    /// Renders and presents the 640x400 RGBA8888 CRT framebuffer with zero heap allocations.
    fn present_frame(&mut self, ctx: &mut FrameContext<'_>) {
        if !ctx.present_video {
            return;
        }
        self.bus.video.render_frame(&self.bus.main_ram);
        let w = PC88_DISPLAY_WIDTH;
        let h = PC88_DISPLAY_HEIGHT;
        if let Some(mut surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            let src = &self.bus.video.framebuffer;
            let row_bytes = usize::from(w) * 4;
            if surface.stride_bytes as usize == row_bytes && surface.pixels.len() >= src.len() {
                surface.pixels[..src.len()].copy_from_slice(src);
            } else {
                for y in 0..usize::from(h) {
                    if let Some(dst_row) = surface.row_mut(y as u16) {
                        let start = y * row_bytes;
                        let copy_len = dst_row.len().min(row_bytes);
                        dst_row[..copy_len].copy_from_slice(&src[start..start + copy_len]);
                    }
                }
            }
        }
        ctx.video
            .present(0, w, h, PixelFormat::Rgba8888, InterlaceField::Progressive);
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let main_pc = u32::from(self.main_cpu.pc);
        let sub_pc = u32::from(self.sub_cpu.pc);
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.kind == BreakpointKind::Execute
                    && ((bp.cpu_id == 0 && bp.addr == main_pc)
                        || (bp.cpu_id == 1 && bp.addr == sub_pc))
            })
            .map(|bp| bp.id)
    }

    fn check_mem_breakpoint(&self, cpu_id: u8, addr: u16, is_write: bool) -> Option<u32> {
        let a = u32::from(addr);
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == cpu_id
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

impl Machine for Pc88Machine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        self.config.descriptor()
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        if hard {
            self.frame_number = 0;
            self.main_cpu.power_on();
            self.sub_cpu.power_on();
        } else {
            self.main_cpu.reset();
            self.sub_cpu.reset();
        }
        self.main_cpu.set_int_line(false);
        self.main_cpu.set_nmi_line(false);
        self.sub_cpu.set_int_line(false);
        self.sub_cpu.set_nmi_line(false);
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.set_input_frame(ctx.input);
        self.bus.video.frame_complete = false;

        let mut cycles_executed = 0u64;
        let mut instructions_executed = 0u64;
        let cycle_guard = u64::from(self.config.profile.cycles_per_frame(self.config.mode)) * 2;

        while !self.bus.video.frame_complete && cycles_executed < cycle_guard {
            let t = self.step_one_main_instruction();
            cycles_executed += u64::from(t);
            instructions_executed += 1;
        }

        // Catch up trailing cycles across Video, Audio, and Sub-CPU at exact frame boundary
        self.bus.catch_up_main_peripherals();
        self.catch_up_sub_cpu();
        self.main_cpu.set_int_line(self.bus.irq.irq_line());

        // Present 640x400 CRT frame & flush 48 kHz stereo audio via SIMD Sinc DrcResampler
        self.present_frame(ctx);
        let audio_frames = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        Ok(FrameStats {
            cycles_executed,
            instructions_executed,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty: self.bus.sub.fdc.is_dirty(),
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.set_input_frame(ctx.input);
        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;
        self.bus.sub.track_mem_access = has_mem_bp;

        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut hit_bp = None;
        let mut frame_completed = false;

        while cycles < max_cycles {
            self.bus.last_mem_access = None;
            self.bus.sub.last_mem_access = None;
            let t = self.step_one_main_instruction();
            cycles = cycles.saturating_add(t);
            instrs = instrs.saturating_add(1);

            if self.bus.video.frame_complete {
                self.bus.video.frame_complete = false;
                self.bus.catch_up_main_peripherals();
                self.catch_up_sub_cpu();
                self.present_frame(ctx);
                let _ = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
                self.frame_number = self.frame_number.wrapping_add(1);
                frame_completed = true;
            }

            if has_mem_bp {
                if let Some((addr, _, is_write)) = self.bus.last_mem_access {
                    if let Some(id) = self.check_mem_breakpoint(0, addr, is_write) {
                        hit_bp = Some(id);
                        break;
                    }
                }
                if let Some((addr, _, is_write)) = self.bus.sub.last_mem_access {
                    if let Some(id) = self.check_mem_breakpoint(1, addr, is_write) {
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

        self.bus.track_mem_access = false;
        self.bus.sub.track_mem_access = false;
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
        self.bus.set_input_frame(ctx.input);

        if let Some(p) = probe {
            let snap = self.main_cpu.trace_snapshot(&self.bus);
            let mut regs = [0u32; 16];
            regs[0] = u32::from(snap.af);
            regs[1] = u32::from(snap.bc);
            regs[2] = u32::from(snap.de);
            regs[3] = u32::from(snap.hl);
            regs[4] = u32::from(snap.ix);
            regs[5] = u32::from(snap.iy);
            regs[6] = u32::from(snap.sp);
            regs[7] = u32::from(self.main_cpu.af_);
            regs[8] = u32::from(self.main_cpu.bc_);
            regs[9] = u32::from(self.main_cpu.de_);
            regs[10] = u32::from(self.main_cpu.hl_);
            regs[11] = u32::from(snap.i);
            regs[12] = u32::from(snap.r);
            regs[13] = u32::from(snap.wz);
            regs[14] = u32::from(snap.im.as_u8());
            regs[15] =
                u32::from(snap.iff1) | (u32::from(snap.iff2) << 1) | (u32::from(snap.halted) << 2);
            let rec = CpuTraceRecord {
                cpu_id: 0,
                cycle: snap.cycles,
                pc: u32::from(snap.pc),
                opcode: u32::from(snap.bytes[0]),
                regs,
                flags: u32::from(self.main_cpu.f),
            };
            p.on_cpu_trace(&rec);
        }

        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;
        self.bus.sub.track_mem_access = has_mem_bp;
        self.bus.last_mem_access = None;
        self.bus.sub.last_mem_access = None;

        let cycles = self.step_one_main_instruction();
        self.bus.track_mem_access = false;
        self.bus.sub.track_mem_access = false;

        let mut frame_completed = false;
        if self.bus.video.frame_complete {
            self.bus.video.frame_complete = false;
            self.bus.catch_up_main_peripherals();
            self.catch_up_sub_cpu();
            self.present_frame(ctx);
            let _ = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
            self.frame_number = self.frame_number.wrapping_add(1);
            frame_completed = true;
        }

        let hit_bp = self
            .bus
            .last_mem_access
            .and_then(|(a, _, w)| self.check_mem_breakpoint(0, a, w))
            .or_else(|| {
                self.bus
                    .sub
                    .last_mem_access
                    .and_then(|(a, _, w)| self.check_mem_breakpoint(1, a, w))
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
            media_slots::DRIVE_1 | media_slots::DRIVE_2 => {
                let drive = usize::from(slot_id);
                let mut sample = [0u8; 4096];
                let n = storage.read_at(0, &mut sample)?;
                let fp = sha256(&sample[..n]);
                self.bus
                    .sub
                    .mount_disk(drive, storage)
                    .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
                self.media_fingerprints[drive] = fp;
                Ok(())
            }
            media_slots::CASSETTE => {
                let bytes = storage.read_all()?;
                self.bus.cassette.load_bytes(bytes)?;
                self.media_fingerprints[2] = self.bus.cassette.fingerprint();
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::DRIVE_1 | media_slots::DRIVE_2 => {
                let drive = usize::from(slot_id);
                let _ = self.bus.sub.eject_disk(drive);
                self.media_fingerprints[drive] = [0u8; 32];
                Ok(())
            }
            media_slots::CASSETTE => {
                self.bus.cassette.eject();
                self.media_fingerprints[2] = [0u8; 32];
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        let len = data.len();
        if len == 0 {
            return Err(CoreError::InvalidMedia(format!(
                "firmware image for '{slot_id}' is empty"
            )));
        }
        match slot_id {
            firmware_ids::N88 => {
                if len != 32_768 {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected 32768 bytes)"
                    )));
                }
                self.bus.byo_n88_rom = Some(data);
                Ok(())
            }
            firmware_ids::N88_0 => {
                if len != 8_192 {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected 8192 bytes)"
                    )));
                }
                self.bus.byo_n88_ext[0] = Some(data);
                Ok(())
            }
            firmware_ids::N88_1 => {
                if len != 8_192 {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected 8192 bytes)"
                    )));
                }
                self.bus.byo_n88_ext[1] = Some(data);
                Ok(())
            }
            firmware_ids::N88_2 => {
                if len != 8_192 {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected 8192 bytes)"
                    )));
                }
                self.bus.byo_n88_ext[2] = Some(data);
                Ok(())
            }
            firmware_ids::N88_3 => {
                if len != 8_192 {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected 8192 bytes)"
                    )));
                }
                self.bus.byo_n88_ext[3] = Some(data);
                Ok(())
            }
            firmware_ids::N80 => {
                if len != 32_768 {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected 32768 bytes)"
                    )));
                }
                self.bus.byo_n80_rom = Some(data);
                Ok(())
            }
            firmware_ids::DISK => {
                if len != 2_048 && len != 8_192 {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected 2048 or 8192 bytes)"
                    )));
                }
                self.bus.sub.mount_byo_disk_rom(data);
                Ok(())
            }
            firmware_ids::KANJI => {
                if len != 131_072 && len != 262_144 {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected 131072 or 262144 bytes)"
                    )));
                }
                self.bus.byo_kanji = Some(data);
                Ok(())
            }
            firmware_ids::KANJI2 => {
                if len != 131_072 {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected 131072 bytes)"
                    )));
                }
                self.bus.byo_kanji2 = Some(data);
                Ok(())
            }
            other => Err(CoreError::InvalidState(format!(
                "unknown PC-88 firmware slot '{other}'"
            ))),
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // Pure guest-only deterministic TLV sections (ZERO ROM / disk / tape image bytes!)
        let main_cpu_bytes = self.main_cpu.to_bytes();
        writer.write_section_bytes("CPU_MAIN", 1, &main_cpu_bytes)?;

        let sub_cpu_bytes = self.sub_cpu.to_bytes();
        writer.write_section_bytes("CPU_SUB", 1, &sub_cpu_bytes)?;

        writer.write_section_bytes("MAIN_RAM", 1, &self.bus.main_ram)?;

        // Compact ExRAM section: write only 32 KiB banks marked in `exram_touched_mask`
        let touched = self.bus.exram_touched_mask;
        let bank_count = touched.count_ones() as usize;
        if bank_count == 0 {
            writer.write_section_bytes("EX_RAM", 1, &[])?;
        } else {
            let mut ex_packed = Vec::with_capacity(bank_count * EXRAM_BANK_SIZE);
            for bank in 0..16usize {
                if (touched & (1u16 << bank)) != 0 {
                    let start = bank * EXRAM_BANK_SIZE;
                    if start + EXRAM_BANK_SIZE <= self.bus.exram.len() {
                        ex_packed
                            .extend_from_slice(&self.bus.exram[start..start + EXRAM_BANK_SIZE]);
                    }
                }
            }
            writer.write_section_bytes("EX_RAM", 1, &ex_packed)?;
        }

        writer.write_section_bytes("GVRAM", 1, &self.bus.video.gvram)?;
        writer.write_section_bytes("TVRAM", 1, &self.bus.video.tvram)?;
        writer.write_section_bytes("SUB_RAM", 1, &self.bus.sub.ram)?;

        let video_sec = self.bus.video.save_state();
        writer.write_section_serde("VIDEO", 1, &video_sec)?;

        let audio_sec = self.bus.audio.save_state();
        writer.write_section_serde("AUDIO", 1, &audio_sec)?;

        let fdc_sec = self.bus.sub.save_fdc_state();
        writer.write_section_serde("FDC", 1, &fdc_sec)?;

        let bus_sec = self.bus.save_bus_state();
        writer.write_section_serde("BUS", 1, &bus_sec)?;

        let cas_sec = self.bus.cassette.save_state();
        writer.write_section_serde("CASSETTE", 1, &cas_sec)?;

        let sched_sec = Pc88SchedulerState {
            config: self.config,
            frame_number: self.frame_number,
        };
        writer.write_section_serde("SCHEDULER", 1, &sched_sec)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Pc88, PC88_SCHEMA_VERSION)?;

        let (v_main, b_main) = reader.read_section_bytes("CPU_MAIN")?;
        if v_main != 1 || b_main.len() != CPU_Z80_STATE_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid CPU_MAIN savestate section",
            )));
        }
        let main_arr: [u8; CPU_Z80_STATE_BYTES] = b_main.try_into().unwrap();
        self.main_cpu = CpuZ80::from_bytes(&main_arr);

        let (v_sub, b_sub) = reader.read_section_bytes("CPU_SUB")?;
        if v_sub != 1 || b_sub.len() != CPU_Z80_STATE_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid CPU_SUB savestate section",
            )));
        }
        let sub_arr: [u8; CPU_Z80_STATE_BYTES] = b_sub.try_into().unwrap();
        self.sub_cpu = CpuZ80::from_bytes(&sub_arr);

        let (v_ram, b_ram) = reader.read_section_bytes("MAIN_RAM")?;
        if v_ram != 1 || b_ram.len() != MAIN_RAM_SIZE {
            return Err(CoreError::InvalidState(String::from(
                "invalid MAIN_RAM savestate section",
            )));
        }
        self.bus.main_ram.copy_from_slice(b_ram);

        let (v_ex, b_ex) = reader.read_section_bytes("EX_RAM")?;
        if v_ex != 1 {
            return Err(CoreError::InvalidState(String::from(
                "invalid EX_RAM savestate section version",
            )));
        }

        let (v_gv, b_gv) = reader.read_section_bytes("GVRAM")?;
        if v_gv != 1 || b_gv.len() != GVRAM_TOTAL_SIZE {
            return Err(CoreError::InvalidState(String::from(
                "invalid GVRAM savestate section",
            )));
        }
        self.bus.video.gvram.copy_from_slice(b_gv);

        let (v_tv, b_tv) = reader.read_section_bytes("TVRAM")?;
        if v_tv != 1 || b_tv.len() != TVRAM_SIZE {
            return Err(CoreError::InvalidState(String::from(
                "invalid TVRAM savestate section",
            )));
        }
        self.bus.video.tvram.copy_from_slice(b_tv);

        let (v_sr, b_sr) = reader.read_section_bytes("SUB_RAM")?;
        if v_sr != 1 || b_sr.len() != SUB_RAM_SIZE {
            return Err(CoreError::InvalidState(String::from(
                "invalid SUB_RAM savestate section",
            )));
        }
        self.bus.sub.ram.copy_from_slice(b_sr);

        let video_sec: Pc88VideoState = reader.read_section_exact_version("VIDEO", 1)?;
        self.bus.video.load_state(&video_sec);

        let audio_sec: Pc88AudioState = reader.read_section_exact_version("AUDIO", 1)?;
        self.bus.audio.load_state(&audio_sec);

        let fdc_sec: Pc88FdcState = reader.read_section_exact_version("FDC", 1)?;
        self.bus.sub.load_fdc_state(&fdc_sec)?;

        let bus_sec: Pc88BusState = reader.read_section_exact_version("BUS", 1)?;
        self.bus.load_bus_state(&bus_sec);

        // Unpack touched ExRAM banks using `bus_sec.exram_touched_mask`
        self.bus.exram.fill(0);
        let mut cursor = 0usize;
        for bank in 0..16usize {
            if (bus_sec.exram_touched_mask & (1u16 << bank)) != 0 {
                let start = bank * EXRAM_BANK_SIZE;
                if cursor + EXRAM_BANK_SIZE <= b_ex.len()
                    && start + EXRAM_BANK_SIZE <= self.bus.exram.len()
                {
                    self.bus.exram[start..start + EXRAM_BANK_SIZE]
                        .copy_from_slice(&b_ex[cursor..cursor + EXRAM_BANK_SIZE]);
                }
                cursor += EXRAM_BANK_SIZE;
            }
        }

        let cas_sec: CassetteSaveState = reader.read_section_exact_version("CASSETTE", 1)?;
        self.bus.cassette.load_state(&cas_sec);

        let sched_sec: Pc88SchedulerState = reader.read_section_exact_version("SCHEDULER", 1)?;
        self.config = sched_sec.config;
        self.bus.config = sched_sec.config;
        self.bus.hle_n88_rom[0x79D7] = hle_rom_version_byte(sched_sec.config.profile);
        self.frame_number = sched_sec.frame_number;
        self.bus.dirty_pages = [u64::MAX; 3];
        // Immediately refresh the 640x400 video buffer to match restored VRAM/palette/CRTC state.
        self.bus.video.render_frame(&self.bus.main_ram);
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.take_dirty_pages(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        for entry in cheats.active_ram_cheats() {
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            {
                let byte_len = width.byte_len();
                let val_bytes = value.to_le_bytes();
                let cmp_bytes = compare.map(u32::to_le_bytes);

                for i in 0..byte_len {
                    let target = addr.wrapping_add(i as u32) as usize;
                    match region_id {
                        0 if target < self.bus.main_ram.len() => {
                            if let Some(cb) = cmp_bytes {
                                if self.bus.main_ram[target] != cb[i] {
                                    continue;
                                }
                            }
                            self.bus.main_ram[target] = val_bytes[i];
                            self.bus.mark_main_ram_dirty(target);
                        }
                        1 if target < 0x10000 => {
                            let a16 = target as u16;
                            if let Some(cb) = cmp_bytes {
                                if self.bus.peek_mem(a16) != cb[i] {
                                    continue;
                                }
                            }
                            self.bus.write_mem(a16, val_bytes[i]);
                        }
                        2 if target < self.bus.video.gvram.len() => {
                            if let Some(cb) = cmp_bytes {
                                if self.bus.video.gvram[target] != cb[i] {
                                    continue;
                                }
                            }
                            self.bus.video.gvram[target] = val_bytes[i];
                            self.bus.mark_gvram_dirty(target);
                        }
                        3 if target < self.bus.video.tvram.len() => {
                            if let Some(cb) = cmp_bytes {
                                if self.bus.video.tvram[target] != cb[i] {
                                    continue;
                                }
                            }
                            self.bus.video.tvram[target] = val_bytes[i];
                            self.bus.mark_tvram_dirty();
                        }
                        4 if target < self.bus.exram.len() => {
                            if let Some(cb) = cmp_bytes {
                                if self.bus.exram[target] != cb[i] {
                                    continue;
                                }
                            }
                            self.bus.exram[target] = val_bytes[i];
                            let bank = target / EXRAM_BANK_SIZE;
                            if bank < 16 {
                                self.bus.exram_touched_mask |= 1u16 << bank;
                            }
                            self.bus.mark_exram_dirty(target);
                        }
                        5 if target < self.bus.sub.ram.len() => {
                            if let Some(cb) = cmp_bytes {
                                if self.bus.sub.ram[target] != cb[i] {
                                    continue;
                                }
                            }
                            self.bus.sub.ram[target] = val_bytes[i];
                            self.bus.sub.dirty_ram_pages |= 1u8 << ((target >> 12) & 3);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if self.bus.sub.fdc.is_dirty() {
            self.bus
                .sub
                .fdc
                .flush()
                .map_err(|e| CoreError::InvalidState(e.to_string()))?;
        }
        Ok(())
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        if self.media_fingerprints[0] != [0u8; 32] {
            return self.media_fingerprints[0];
        }
        if self.media_fingerprints[1] != [0u8; 32] {
            return self.media_fingerprints[1];
        }
        if self.media_fingerprints[2] != [0u8; 32] {
            return self.media_fingerprints[2];
        }
        [0u8; 32]
    }
}
