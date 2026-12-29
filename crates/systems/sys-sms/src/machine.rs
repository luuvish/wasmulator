// SPDX-License-Identifier: MIT
//! Complete [`SmsMachine`] implementing [`wasmulator_core_api::Machine`] for Sega Master System,
//! Game Gear, and SG-1000 (`SystemId::Sms = 12`).
//!
//! Features:
//! - Independent hardware profiles (`Auto`, `SmsNtsc`, `SmsPal`, `SmsJapanFm`, `GameGear`, `Sg1000`)
//! - Optional BYO BIOS boot (`"sms-bios"`, `"gg-bios"`) + clean-room instant cartridge boot
//! - Scanline-accurate Mode 4 + TMS9918A VDP, SN76489 PSG + YM2413 FM Sound Unit 48 kHz DRC audio
//! - Deterministic `WMLT` SaveState (`SMS_SCHEMA_VERSION = 1`), stride-1 Dirty-Page Rewind,
//!   Game Genie & Pro Action Replay cheats, and battery SRAM / 93C46 EEPROM persistence

use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatTable, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, InterlaceField, Machine, PixelFormat,
    ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_z80::{CpuZ80, InterruptMode, CPU_Z80_STATE_BYTES};

use crate::audio::SmsAudioSaveState;
use crate::bus::{SmsBus, SmsBusSaveState};
use crate::cartridge::{BatterySaveSlot, Cartridge, CartridgeSaveState};
use crate::profile::{
    firmware_ids, media_slots, SmsConfig, SmsEffectiveProfile, SmsFmMode, SmsProfile,
    SmsVideoOptions, SMS_DESCRIPTOR, SMS_WRAM_BYTES, SMS_Z80_CYCLES_PER_LINE,
};
use crate::vdp::VdpSaveState;

/// Current `WMLT` SaveState schema version for `SystemId::Sms`.
pub const SMS_SCHEMA_VERSION: u16 = 1;

/// Minimum and maximum validated BYO SMS / GG BIOS image sizes (`1 KiB..=512 KiB`, 1 KiB-aligned).
const MIN_BIOS_BYTES: usize = 1024;
const MAX_BIOS_BYTES: usize = 512 * 1024;

/// Complete Sega Master System / Game Gear / SG-1000 system engine.
pub struct SmsMachine {
    pub(crate) cpu: CpuZ80,
    pub(crate) bus: SmsBus,
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for SmsMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl SmsMachine {
    /// Creates a new SMS / Game Gear / SG-1000 machine with default `Auto` profile and options.
    pub fn new() -> Self {
        Self::with_config(SmsConfig::default())
    }

    /// Creates a new machine with an explicit [`SmsConfig`].
    pub fn with_config(config: SmsConfig) -> Self {
        let mut m = Self {
            cpu: CpuZ80::new(),
            bus: SmsBus::new(config),
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        m.reset(ResetKind::Hard);
        m
    }

    #[inline]
    pub fn config(&self) -> SmsConfig {
        self.bus.config
    }

    #[inline]
    pub fn profile(&self) -> SmsProfile {
        self.bus.config.profile
    }

    #[inline]
    pub fn effective_profile(&self) -> SmsEffectiveProfile {
        self.bus.effective_profile
    }

    #[inline]
    pub fn video_options(&self) -> SmsVideoOptions {
        self.bus.config.video_options
    }

    /// Returns locked `#105` video options JSON string:
    /// `{"fm_mode":0|1|2,"sprite_limit":bool,"gg_lcd_cc":bool}`.
    pub fn video_options_json(&self) -> String {
        self.bus.config.video_options.to_json()
    }

    #[inline]
    pub fn cpu(&self) -> &CpuZ80 {
        &self.cpu
    }

    #[inline]
    pub fn bus(&self) -> &SmsBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut SmsBus {
        &mut self.bus
    }

    /// Sets the hardware profile (`Auto`, `SmsNtsc`, `SmsPal`, `SmsJapanFm`, `GameGear`, `Sg1000`)
    /// and hard-resets when the resolved effective profile changes.
    pub fn set_profile(&mut self, profile: SmsProfile) {
        self.bus.config.profile = profile;
        let next = self.bus.resolve_profile();
        if next != self.bus.effective_profile {
            self.reset(ResetKind::Hard);
        }
    }

    /// Updates live FM / VDP visual options (`fm_mode`, `sprite_limit`, `gg_lcd_cc`).
    pub fn set_video_options(&mut self, fm_mode: SmsFmMode, sprite_limit: bool, gg_lcd_cc: bool) {
        self.bus.apply_video_options(SmsVideoOptions {
            fm_mode,
            sprite_limit,
            gg_lcd_cc,
        });
    }

    /// Loads raw `.sms`/`.gg`/`.sg` ROM bytes directly (CLI / tests convenience).
    pub fn load_rom_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let mut cart = Cartridge::from_bytes(bytes)?;
        if let Some(slot) = self.bus.battery_slot.as_mut() {
            slot.load_into_cart(&mut cart)?;
        }
        self.bus.cart = Some(cart);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Clears a previously mounted optional BYO BIOS (`"sms-bios"` or `"gg-bios"`).
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::SMS_BIOS) {
            self.bus.sms_bios = None;
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::GG_BIOS) {
            self.bus.gg_bios = None;
        } else {
            return Err(CoreError::InvalidState(format!(
                "unknown SMS firmware slot '{slot_id}'"
            )));
        }
        if self.frame_number == 0 {
            self.reset(ResetKind::Hard);
        }
        Ok(())
    }

    /// Exports media bytes for `slot_id`:
    /// - `0 = CARTRIDGE`: raw loaded ROM bytes
    /// - `1 = SAVE`: battery SRAM (8 KiB / 32 KiB) or 93C46 EEPROM (128 B) bytes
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
                .map_or_else(Vec::new, Cartridge::export_save_bytes),
            _ => Vec::new(),
        }
    }

    /// Presents the active VDP framebuffer (`256×192/224/240` SMS/SG-1000 or `160×144` Game Gear).
    fn present_frame(&self, ctx: &mut FrameContext<'_>) {
        if !ctx.present_video {
            return;
        }
        let (w, h) = self.bus.vdp.output_dimensions();
        if let Some(surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            let stride = surface.stride_bytes as usize;
            self.bus.vdp.copy_output_frame(surface.pixels, stride);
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

    /// Steps one Z80 instruction and advances VDP scanline boundary / audio bookkeeping.
    /// Returns `(tstates, frame_wrapped)`.
    #[inline]
    fn step_one_instruction(&mut self) -> (u8, bool) {
        let cyc = self.cpu.step(&mut self.bus);
        let c32 = u32::from(cyc);
        self.bus.pending_audio_cycles += c32;
        self.bus.vdp.line_cycle += c32;

        let mut frame_wrapped = false;
        while self.bus.vdp.line_cycle >= SMS_Z80_CYCLES_PER_LINE {
            self.bus.vdp.line_cycle -= SMS_Z80_CYCLES_PER_LINE;
            if self.bus.vdp.end_scanline() {
                frame_wrapped = true;
            }
            self.bus.catch_up_audio();
        }
        self.cpu.set_int_line(self.bus.vdp.irq_pending());
        (cyc, frame_wrapped)
    }
}

impl Machine for SmsMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        &SMS_DESCRIPTOR
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        let use_bios = self.bus.reset(hard);
        if hard {
            self.frame_number = 0;
        }
        self.cpu.power_on();
        self.cpu.pc = 0x0000;
        self.cpu.iff1 = false;
        self.cpu.iff2 = false;
        if use_bios {
            self.cpu.sp = 0xFFFF;
            self.cpu.im = InterruptMode::Mode0;
        } else {
            // Clean-room direct cartridge boot matching SMS/GG post-BIOS register state.
            self.cpu.sp = if self.bus.effective_profile.is_sg1000() {
                0xC3F0
            } else {
                0xDFF0
            };
            self.cpu.im = InterruptMode::Mode1;
            self.cpu.set_af(0x0000);
        }
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        let pause_nmi = self.bus.apply_input_frame(ctx.input);
        self.cpu.set_nmi_line(pause_nmi);
        self.bus.vdp.present_video = ctx.present_video;

        let mut cycles_executed = 0u64;
        let mut instructions_executed = 0u64;

        // Run scanline-by-scanline until VDP completes one full NTSC (262) or PAL (313) frame.
        let total_lines = self.bus.effective_profile.total_scanlines();
        let mut lines_done = 0u16;
        loop {
            while self.bus.vdp.line_cycle < SMS_Z80_CYCLES_PER_LINE {
                let cyc = self.cpu.step(&mut self.bus);
                let c32 = u32::from(cyc);
                cycles_executed += u64::from(cyc);
                instructions_executed += 1;
                self.bus.pending_audio_cycles += c32;
                self.bus.vdp.line_cycle += c32;
                self.cpu.set_int_line(self.bus.vdp.irq_pending());
            }

            self.bus.vdp.line_cycle -= SMS_Z80_CYCLES_PER_LINE;
            let wrapped = self.bus.vdp.end_scanline();
            self.cpu.set_int_line(self.bus.vdp.irq_pending());
            self.bus.catch_up_audio();
            lines_done += 1;

            if wrapped || lines_done >= total_lines {
                break;
            }
        }

        self.present_frame(ctx);
        let audio_frames = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        let persistent_dirty = self
            .bus
            .cart
            .as_ref()
            .is_some_and(Cartridge::is_persistent_dirty);

        Ok(FrameStats {
            cycles_executed,
            instructions_executed,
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
        let pause_nmi = self.bus.apply_input_frame(ctx.input);
        self.cpu.set_nmi_line(pause_nmi);
        self.bus.vdp.present_video = ctx.present_video;

        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;

        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut hit_bp = None;
        let mut frame_completed = false;

        while cycles < max_cycles {
            self.bus.last_mem_access = None;
            let (c, wrapped) = self.step_one_instruction();
            cycles = cycles.saturating_add(u32::from(c));
            instrs = instrs.saturating_add(1);

            if wrapped {
                self.present_frame(ctx);
                let _ = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
                self.frame_number = self.frame_number.wrapping_add(1);
                frame_completed = true;
            }

            if has_mem_bp {
                if let Some((addr, _, is_write)) = self.bus.last_mem_access {
                    if let Some(id) = self.check_mem_breakpoint(addr, is_write) {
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
        let pause_nmi = self.bus.apply_input_frame(ctx.input);
        self.cpu.set_nmi_line(pause_nmi);
        self.bus.vdp.present_video = ctx.present_video;

        if let Some(p) = probe {
            let snap = self.cpu.trace_snapshot(&self.bus);
            let mut regs = [0u32; 16];
            regs[0] = u32::from(snap.af);
            regs[1] = u32::from(snap.bc);
            regs[2] = u32::from(snap.de);
            regs[3] = u32::from(snap.hl);
            regs[4] = u32::from(snap.ix);
            regs[5] = u32::from(snap.iy);
            regs[6] = u32::from(snap.sp);
            regs[7] = u32::from(snap.i);
            regs[8] = u32::from(snap.r);
            let rec = CpuTraceRecord {
                cpu_id: 0,
                cycle: snap.cycles,
                pc: u32::from(snap.pc),
                opcode: u32::from(snap.bytes[0]),
                regs,
                flags: u32::from(self.cpu.f),
            };
            p.on_cpu_trace(&rec);
        }

        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;
        self.bus.last_mem_access = None;

        let (cyc, wrapped) = self.step_one_instruction();
        self.bus.track_mem_access = false;

        if wrapped {
            self.present_frame(ctx);
            let _ = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
            self.frame_number = self.frame_number.wrapping_add(1);
        }

        let hit_bp = if let Some((addr, _, is_write)) = self.bus.last_mem_access {
            self.check_mem_breakpoint(addr, is_write)
                .or_else(|| self.check_exec_breakpoint())
        } else {
            self.check_exec_breakpoint()
        };

        Ok(StepStats {
            cycles_executed: u32::from(cyc),
            instructions_executed: 1,
            frame_completed: wrapped,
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
                let mut cart = Cartridge::from_storage(&mut *storage)?;
                if let Some(save_slot) = self.bus.battery_slot.as_mut() {
                    save_slot.load_into_cart(&mut cart)?;
                }
                self.bus.cart = Some(cart);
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
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CARTRIDGE => {
                self.flush_persistent_storage()?;
                self.bus.cart = None;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::SAVE => {
                self.flush_persistent_storage()?;
                self.bus.battery_slot = None;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        let trimmed = if data.len() > 512 && (data.len() % 1024) == 512 {
            data[512..].to_vec()
        } else {
            data
        };

        if trimmed.len() < MIN_BIOS_BYTES
            || trimmed.len() > MAX_BIOS_BYTES
            || (trimmed.len() % 1024) != 0
        {
            return Err(CoreError::InvalidMedia(format!(
                "invalid '{slot_id}' BIOS ROM size ({} B; expected 1 KiB..=512 KiB aligned)",
                trimmed.len()
            )));
        }

        if slot_id.eq_ignore_ascii_case(firmware_ids::SMS_BIOS) {
            self.bus.sms_bios = Some(trimmed);
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::GG_BIOS) {
            self.bus.gg_bios = Some(trimmed);
        } else {
            return Err(CoreError::InvalidState(format!(
                "unknown SMS firmware slot '{slot_id}'"
            )));
        }

        if self.frame_number == 0 {
            self.reset(ResetKind::Hard);
        }
        Ok(())
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        let cpu_bytes = self.cpu.to_bytes();
        writer.write_section_bytes("CPU_Z80", 1, &cpu_bytes)?;
        writer.write_section_bytes("MAIN_RAM", 1, &self.bus.wram)?;
        let vdp_state = self.bus.vdp.save_state();
        writer.write_section_serde("VDP", 1, &vdp_state)?;
        let audio_state = self.bus.audio.save_state();
        writer.write_section_serde("AUDIO", 1, &audio_state)?;
        let bus_state = self.bus.save_state();
        writer.write_section_serde("BUS", 1, &(bus_state, self.frame_number))?;
        if let Some(cart) = self.bus.cart.as_ref() {
            let cs = cart.save_state();
            writer.write_section_serde("CARTRIDGE", 1, &cs)?;
        } else {
            writer.write_section_bytes("CARTRIDGE", 1, &[])?;
        }
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Sms, SMS_SCHEMA_VERSION)?;

        let (cpu_ver, cpu_bytes) = reader.read_section_bytes("CPU_Z80")?;
        if cpu_ver != 1 || cpu_bytes.len() != CPU_Z80_STATE_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid CPU_Z80 savestate section",
            )));
        }
        let cpu_arr: [u8; CPU_Z80_STATE_BYTES] = cpu_bytes.try_into().unwrap();
        self.cpu = CpuZ80::from_bytes(&cpu_arr);

        let (ram_ver, ram_bytes) = reader.read_section_bytes("MAIN_RAM")?;
        if ram_ver != 1 || ram_bytes.len() != SMS_WRAM_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid MAIN_RAM savestate section",
            )));
        }
        self.bus.wram.copy_from_slice(ram_bytes);

        let vdp_state: VdpSaveState = reader.read_section_exact_version("VDP", 1)?;
        self.bus.vdp.load_state(vdp_state);

        let audio_state: SmsAudioSaveState = reader.read_section_exact_version("AUDIO", 1)?;
        self.bus.audio.load_state(audio_state);

        let (bus_state, frame_number): (SmsBusSaveState, u64) =
            reader.read_section_exact_version("BUS", 1)?;
        self.bus.load_state(bus_state);
        self.frame_number = frame_number;

        if let Some(cart) = self.bus.cart.as_mut() {
            let cs: CartridgeSaveState = reader.read_section_exact_version("CARTRIDGE", 1)?;
            cart.load_state(cs)?;
        }

        // Preserve host video preferences while restoring guest state cleanly.
        self.bus.vdp.sprite_limit = self.bus.config.video_options.sprite_limit;
        self.bus
            .vdp
            .set_gg_lcd_cc(self.bus.config.video_options.gg_lcd_cc);
        self.bus.dirty_pages.mark_all_dirty();
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.dirty_pages.take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.bus.sync_cheats(cheats);
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if let (Some(cart), Some(slot)) = (self.bus.cart.as_mut(), self.bus.battery_slot.as_mut()) {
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
        self.bus.cart.as_ref().map_or([0u8; 32], |c| c.fingerprint)
    }
}
