// SPDX-License-Identifier: MIT
//! Complete [`GbMachine`] implementing [`wasmulator_core_api::Machine`] with Clean-Room Instant
//! Fast-Boot + optional BYO boot ROMs (`gb-boot`/`gbc-boot`), bit-exact `WMLT` SaveState,
//! Dirty-Page tracking for 1-frame Rewind, CheatEngine integration, MBC5 Rumble telemetry,
//! and 48 kHz Sinc DRC audio output.

use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatTable, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, InterlaceField, Machine, PixelFormat,
    ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_sm83::{CpuSm83, CPU_SM83_STATE_BYTES};
use wasmulator_runtime_common::DrcResamplerSnapshot;

use crate::apu::Apu;
use crate::bus::{GbBus, GbBusSaveState, WRAM_BYTES};
use crate::cartridge::{BatterySaveSlot, Cartridge, CartridgeSaveState, MBC3_RTC_BYTES};
use crate::ppu::Ppu;
use crate::profile::{
    firmware_ids, media_slots, GbConfig, GbDmgPalettePreset, GbEffectiveMode, GbHardwareProfile,
    GB_BOOT_ROM_BYTES, GB_DESCRIPTOR, GB_DISPLAY_HEIGHT, GB_DISPLAY_WIDTH, GB_DOTS_PER_FRAME,
    GBC_BOOT_ROM_BYTES,
};
use crate::timer::Timer;

/// Current `WMLT` SaveState schema version for `SystemId::Gb`.
pub const GB_SCHEMA_VERSION: u16 = 1;

/// Complete Game Boy / Game Boy Color system engine.
pub struct GbMachine {
    pub(crate) cpu: CpuSm83,
    pub(crate) bus: GbBus,
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for GbMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl GbMachine {
    /// Creates a new GB / GBC machine with default configuration (`Auto`, Classic Olive, CGB LCD color correction on).
    pub fn new() -> Self {
        Self::with_config(GbConfig::default())
    }

    /// Creates a new GB / GBC machine with explicit configuration.
    pub fn with_config(config: GbConfig) -> Self {
        let mut m = Self {
            cpu: CpuSm83::post_boot(config.profile.resolve(0x00).cpu_model()),
            bus: GbBus::new(config),
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        m.reset(ResetKind::Hard);
        m
    }

    #[inline]
    pub fn config(&self) -> GbConfig {
        self.bus.config
    }

    #[inline]
    pub fn effective_mode(&self) -> GbEffectiveMode {
        self.bus.mode
    }

    #[inline]
    pub fn cpu(&self) -> &CpuSm83 {
        &self.cpu
    }

    #[inline]
    pub fn bus(&self) -> &GbBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut GbBus {
        &mut self.bus
    }

    /// Selects the hardware profile (`Auto`, `Dmg`, `Cgb`) and hard-resets if the resolved mode changes.
    pub fn set_profile(&mut self, profile: GbHardwareProfile) {
        self.bus.config.profile = profile;
        let next_mode = self.bus.resolve_mode();
        if next_mode != self.bus.mode {
            self.reset(ResetKind::Hard);
        }
    }

    /// Sets the 4-shade DMG palette from 12 contiguous RGB bytes (`[r0,g0,b0, ..., r3,g3,b3]`).
    pub fn set_dmg_palette_rgb12(&mut self, rgb12: &[u8]) {
        self.bus.config.set_dmg_palette_rgb12(rgb12);
        self.bus.apply_display_config();
    }

    /// Sets a built-in DMG 4-shade palette preset (`ClassicOlive`, `PocketGray`, `Grayscale`).
    pub fn set_dmg_palette_preset(&mut self, preset: GbDmgPalettePreset) {
        self.bus.config.set_dmg_palette_preset(preset);
        self.bus.apply_display_config();
    }

    /// Toggles authentic reflective CGB TFT LCD color correction.
    pub fn set_color_correction(&mut self, enabled: bool) {
        self.bus.config.color_correction = enabled;
        self.bus.apply_display_config();
    }

    /// Convenience helper for loading raw `.gb`/`.gbc` cartridge bytes directly (native tests & CLI).
    pub fn load_rom_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let mut cart = Cartridge::from_bytes(bytes)?;
        if let Some(slot) = self.bus.battery_slot.as_mut() {
            slot.load_into_cart(&mut cart)?;
        }
        self.bus.cart = Some(cart);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Clears a previously mounted optional BYO boot ROM (`"gb-boot"` or `"gbc-boot"`),
    /// reverting cleanly to Clean-Room Instant Fast-Boot.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::GB_BOOT) {
            self.bus.dmg_boot_rom = None;
            Ok(())
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::GBC_BOOT) {
            self.bus.cgb_boot_rom = None;
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown GB firmware slot '{slot_id}'"
            )))
        }
    }

    /// Exports persistent media bytes for `slot_id` (`Slot 1` = battery SRAM + optional 48-byte RTC).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        if slot_id == media_slots::SAVE_RAM {
            self.bus
                .cart
                .as_ref()
                .map_or_else(Vec::new, Cartridge::export_save_bytes)
        } else {
            Vec::new()
        }
    }

    /// Returns all bytes transmitted over the serial port (`SB`/`SC`) since last reset.
    pub fn serial_output(&self) -> &[u8] {
        &self.bus.serial_log
    }

    /// Clears captured serial output buffer.
    pub fn clear_serial_output(&mut self) {
        self.bus.serial_log.clear();
    }

    /// Copies the `160 × 144` RGBA8888 PPU framebuffer to `ctx.video`.
    fn present_frame(&self, ctx: &mut FrameContext<'_>) {
        if !ctx.present_video {
            return;
        }
        let w = GB_DISPLAY_WIDTH as u16;
        let h = GB_DISPLAY_HEIGHT as u16;
        let row_bytes = GB_DISPLAY_WIDTH * 4;
        if let Some(mut surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            let src = self.bus.ppu.framebuffer();
            if surface.stride_bytes as usize == row_bytes {
                surface.pixels[..src.len()].copy_from_slice(src);
            } else {
                for y in 0..GB_DISPLAY_HEIGHT {
                    if let Some(dst_row) = surface.row_mut(y as u16) {
                        let s = y * row_bytes;
                        dst_row.copy_from_slice(&src[s..s + row_bytes]);
                    }
                }
            }
        }
        ctx.video.present(
            0,
            w,
            h,
            PixelFormat::Rgba8888,
            InterlaceField::Progressive,
        );
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let pc = u32::from(self.cpu.pc);
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled && bp.cpu_id == 0 && bp.kind == BreakpointKind::Execute && bp.addr == pc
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

impl Machine for GbMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        &GB_DESCRIPTOR
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        let use_boot_rom = self.bus.reset(hard);
        if hard {
            self.frame_number = 0;
        }
        if use_boot_rom {
            self.cpu = CpuSm83::new();
        } else {
            let model = self.bus.mode.cpu_model();
            let header_chk = self
                .bus
                .cart
                .as_ref()
                .map_or(0x01, |c| c.header.header_checksum);
            self.cpu = CpuSm83::post_boot_dmg_with_checksum(model, header_chk);
        }
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.set_input_frame(ctx.input);
        self.bus.ppu.present_video = ctx.present_video;
        self.bus.ppu.frame_complete = false;
        self.bus.frame_dots = 0;

        let mut cycles_executed = 0u64;
        let mut instructions_executed = 0u64;

        // Run until VBlank frame completion (when LCD is on) or exactly 70,224 dots (when LCD is off).
        // Hard guard at 2× frame dots prevents runaway even if LCD toggles repeatedly mid-frame.
        while !self.bus.ppu.frame_complete
            && (!self.bus.ppu.lcd_enabled() && self.bus.frame_dots < GB_DOTS_PER_FRAME
                || self.bus.ppu.lcd_enabled() && self.bus.frame_dots < GB_DOTS_PER_FRAME * 2)
        {
            let t = u64::from(self.cpu.step(&mut self.bus));
            cycles_executed += t;
            instructions_executed += 1;
        }

        if !self.bus.ppu.lcd_enabled() && ctx.present_video {
            self.bus.ppu.clear_framebuffer_white();
        }
        self.present_frame(ctx);
        let audio_frames = self.bus.apu.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        let persistent_dirty = self
            .bus
            .cart
            .as_ref()
            .is_some_and(|c| (c.header.has_battery || c.header.has_rtc) && c.ram_dirty);

        let mut rumble = [[0u8; 2]; 4];
        if let Some(cart) = self.bus.cart.as_mut() {
            rumble[0] = cart.take_frame_rumble();
        }

        Ok(FrameStats {
            cycles_executed,
            instructions_executed,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty,
            rumble,
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.set_input_frame(ctx.input);
        self.bus.ppu.present_video = ctx.present_video;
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
            let c = u32::from(self.cpu.step(&mut self.bus));
            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);

            if self.bus.ppu.frame_complete
                || (!self.bus.ppu.lcd_enabled() && self.bus.frame_dots >= GB_DOTS_PER_FRAME)
            {
                self.bus.ppu.frame_complete = false;
                self.bus.frame_dots = 0;
                self.present_frame(ctx);
                let _ = self.bus.apu.flush_audio(ctx.audio, ctx.drc_fill_ratio);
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
        self.bus.set_input_frame(ctx.input);
        self.bus.ppu.present_video = ctx.present_video;

        if let Some(p) = probe {
            let snap = self.cpu.trace_snapshot(&self.bus);
            let mut regs = [0u32; 16];
            regs[0] = u32::from(snap.af);
            regs[1] = u32::from(snap.bc);
            regs[2] = u32::from(snap.de);
            regs[3] = u32::from(snap.hl);
            regs[4] = u32::from(snap.sp);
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

        let cycles = u32::from(self.cpu.step(&mut self.bus));
        self.bus.track_mem_access = false;

        let mut frame_completed = false;
        if self.bus.ppu.frame_complete
            || (!self.bus.ppu.lcd_enabled() && self.bus.frame_dots >= GB_DOTS_PER_FRAME)
        {
            self.bus.ppu.frame_complete = false;
            self.bus.frame_dots = 0;
            self.present_frame(ctx);
            let _ = self.bus.apu.flush_audio(ctx.audio, ctx.drc_fill_ratio);
            self.frame_number = self.frame_number.wrapping_add(1);
            frame_completed = true;
        }

        let hit_bp = if let Some((addr, _, is_write)) = self.bus.last_mem_access {
            self.check_mem_breakpoint(addr, is_write)
                .or_else(|| self.check_exec_breakpoint())
        } else {
            self.check_exec_breakpoint()
        };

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
            media_slots::CARTRIDGE => {
                let mut cart = Cartridge::from_storage(&mut *storage)?;
                if let Some(save_slot) = self.bus.battery_slot.as_mut() {
                    save_slot.load_into_cart(&mut cart)?;
                }
                self.bus.cart = Some(cart);
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::SAVE_RAM => {
                // Standalone 48-byte `.rtc` import onto an MBC3+RAM cartridge: update RTC
                // without clobbering existing battery SRAM or an already-mounted `.sav` slot.
                let is_standalone_rtc = storage.len() == MBC3_RTC_BYTES as u64
                    && self
                        .bus
                        .cart
                        .as_ref()
                        .is_some_and(|c| c.header.has_rtc && !c.ram.is_empty());
                if is_standalone_rtc {
                    let raw = storage.read_all()?;
                    if let Some(cart) = self.bus.cart.as_mut() {
                        cart.import_save_bytes(&raw);
                        if self.bus.battery_slot.is_some() {
                            cart.ram_dirty = true;
                        }
                    }
                    return Ok(());
                }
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
                self.bus.refresh_rom_fastmem();
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::SAVE_RAM => {
                self.flush_persistent_storage()?;
                self.bus.battery_slot = None;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::GB_BOOT) {
            if data.len() != GB_BOOT_ROM_BYTES {
                return Err(CoreError::InvalidMedia(format!(
                    "invalid DMG boot ROM size ({} B, expected {GB_BOOT_ROM_BYTES} B)",
                    data.len()
                )));
            }
            let arr: [u8; GB_BOOT_ROM_BYTES] = data.try_into().unwrap();
            self.bus.dmg_boot_rom = Some(arr);
            Ok(())
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::GBC_BOOT) {
            if data.len() != GBC_BOOT_ROM_BYTES {
                return Err(CoreError::InvalidMedia(format!(
                    "invalid CGB boot ROM size ({} B, expected {GBC_BOOT_ROM_BYTES} B)",
                    data.len()
                )));
            }
            let arr: Box<[u8; GBC_BOOT_ROM_BYTES]> =
                data.into_boxed_slice().try_into().unwrap();
            self.bus.cgb_boot_rom = Some(arr);
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown GB firmware slot '{slot_id}'"
            )))
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        let cpu_bytes = self.cpu.to_bytes();
        writer.write_section_bytes("CPU_SM83", 1, &cpu_bytes)?;
        writer.write_section_bytes("MAIN_RAM", 1, &self.bus.wram)?;
        writer.write_section_serde("PPU", 1, &self.bus.ppu)?;
        let apu_snap = self.bus.apu.resampler_snapshot();
        writer.write_section_serde("APU", 1, &(&self.bus.apu, apu_snap))?;
        writer.write_section_serde("TIMER", 1, &self.bus.timer)?;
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
        reader.expect_system(SystemId::Gb, GB_SCHEMA_VERSION)?;

        let (cpu_ver, cpu_bytes) = reader.read_section_bytes("CPU_SM83")?;
        if cpu_ver != 1 || cpu_bytes.len() != CPU_SM83_STATE_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid CPU_SM83 savestate section",
            )));
        }
        let cpu_arr: [u8; CPU_SM83_STATE_BYTES] = cpu_bytes.try_into().unwrap();
        self.cpu = CpuSm83::from_bytes(&cpu_arr);

        let (wram_ver, wram_bytes) = reader.read_section_bytes("MAIN_RAM")?;
        if wram_ver != 1 || wram_bytes.len() != WRAM_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid MAIN_RAM savestate section",
            )));
        }
        self.bus.wram.copy_from_slice(wram_bytes);

        let mut ppu: Ppu = reader.read_section_exact_version("PPU", 1)?;
        ppu.post_load_init(self.bus.config.dmg_palette, self.bus.config.color_correction);
        self.bus.ppu = ppu;

        let (mut apu, drc_snap): (Apu, DrcResamplerSnapshot) =
            reader.read_section_exact_version("APU", 1)?;
        apu.post_load_init(&drc_snap);
        self.bus.apu = apu;

        let timer: Timer = reader.read_section_exact_version("TIMER", 1)?;
        self.bus.timer = timer;

        let (bus_state, frame_number): (GbBusSaveState, u64) =
            reader.read_section_exact_version("BUS", 1)?;
        self.bus.load_state(bus_state);
        self.frame_number = frame_number;

        if let Some(cart) = self.bus.cart.as_mut() {
            let cs: CartridgeSaveState = reader.read_section_exact_version("CARTRIDGE", 1)?;
            cart.load_state(cs)?;
        }

        self.bus.refresh_rom_fastmem();
        self.bus.fastmem.dirty_bitset_mut().mark_all_dirty();
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.fastmem.dirty_bitset_mut().take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.bus.sync_cheats(cheats);
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if let (Some(cart), Some(slot)) = (self.bus.cart.as_mut(), self.bus.battery_slot.as_mut())
        {
            if (cart.header.has_battery || cart.header.has_rtc) && cart.ram_dirty {
                slot.flush_from_cart(cart)?;
                cart.ram_dirty = false;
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
