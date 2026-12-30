// SPDX-License-Identifier: MIT
//! Complete NEC PC-9801 / PC-9821 system engine (`Pc98Machine`) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`].
//!
//! - Supports `Pc9801Vm` (V30 @ 10 MHz), `Pc9801Vx` (80286 @ 10 MHz), and `Pc9821`
//!   (80386DX @ 33 MHz + 80387 x87 FPU + Stage 2 `wasmulator-runtime-jit`).
//! - Full clean-room HLE BIOS + embedded `wasmulator-jis-font`, seamlessly overridden by
//!   optional BYO ROMs (`pc98-bios`, `pc98-font`, `pc98-sound`, `pc98-itf`).
//! - Compact deterministic `WMLT` SaveState (`<= 50 ms`) with sparse 64 KiB Extended RAM
//!   chunks, adaptive Dirty-Page Rewind (`stride = 4`), immediate `load_state()` framebuffer
//!   re-render, Raw RAM cheats, and sparse `WCOV` CoW HDD overlay import/export.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatKind, CheatTable, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, InterlaceField, Machine, PixelFormat,
    ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_x86::{seg, CpuX86, WasmJitExecutor, X86Bus, X86Snapshot};
use wasmulator_runtime_common::sha256;

use crate::audio::Pc98AudioState;
use crate::bus::{Pc98Bus, Pc98BusState, DIRTY_PAGE_WORDS, EXT_RAM_CHUNK_BYTES};
use crate::chipset::irq;
use crate::hle_bios::init_hle_bios_and_boot;
use crate::profile::{
    firmware_ids, firmware_sizes, media_slots, Pc98Config, Pc98Profile, Pc98SoundBoard,
    PC98_CONV_RAM_BYTES, PC98_DESCRIPTOR, PC98_DESCRIPTOR_31K, PC98_MAX_WIDTH,
};
use crate::storage::Pc98StorageState;
use crate::video::{
    Pc98VideoState, AVRAM_BYTES, CGRAM_BYTES, GVRAM_TOTAL_BYTES, PEGC_VRAM_BYTES, TVRAM_BYTES,
};

/// Current `WMLT` SaveState schema version for `SystemId::Pc98`.
pub const PC98_SCHEMA_VERSION: u16 = 1;

/// Serializable scheduler & configuration SaveState section (`"SCHEDULER"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Pc98SchedulerState {
    config: Pc98Config,
    frame_number: u64,
    jit_enabled: bool,
}

/// Complete NEC PC-9801 / PC-9821 system engine implementing [`Machine`].
pub struct Pc98Machine {
    pub(crate) config: Pc98Config,
    pub(crate) cpu: CpuX86<WasmJitExecutor>,
    pub(crate) bus: Pc98Bus,
    media_fingerprints: [[u8; 32]; 4],
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for Pc98Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl Pc98Machine {
    /// Creates a new PC-9821 machine (default profile: 80386DX + x87 + PEGC + OPNA-86 + CS4231 + Stage 2 JIT).
    pub fn new() -> Self {
        Self::with_config(Pc98Config::default())
    }

    /// Creates a new PC-98 machine with explicit [`Pc98Config`].
    pub fn with_config(config: Pc98Config) -> Self {
        let mut cpu = CpuX86::<WasmJitExecutor>::new(config.profile.cpu_model());
        cpu.executor_mut()
            .set_enabled(config.profile.default_jit_enabled());
        let mut machine = Self {
            config,
            cpu,
            bus: Pc98Bus::new(config),
            media_fingerprints: [[0u8; 32]; 4],
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    #[inline]
    pub const fn config(&self) -> Pc98Config {
        self.config
    }

    #[inline]
    pub const fn cpu(&self) -> &CpuX86<WasmJitExecutor> {
        &self.cpu
    }

    #[inline]
    pub fn cpu_mut(&mut self) -> &mut CpuX86<WasmJitExecutor> {
        &mut self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &Pc98Bus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut Pc98Bus {
        &mut self.bus
    }

    /// Reconfigures active PC-98 profile, sound board override, and 24 kHz scanlines toggle
    /// while preserving mounted disks, HDD, CD-ROM, and optional BYO firmware.
    pub fn set_pc98_profile(
        &mut self,
        profile: Pc98Profile,
        sound_board: Pc98SoundBoard,
        scanlines_24k: bool,
    ) {
        let profile_changed = self.config.profile != profile;
        let sound_changed = self.config.resolved_sound_board() != sound_board.resolve(profile);
        let scanlines_changed = self.config.scanlines_24k != scanlines_24k;

        self.config = Pc98Config {
            profile,
            sound_board,
            scanlines_24k,
        };
        self.bus.reconfigure(self.config);
        self.cpu
            .executor_mut()
            .set_enabled(profile.default_jit_enabled());

        if profile_changed {
            self.cpu = CpuX86::<WasmJitExecutor>::new(profile.cpu_model());
            self.cpu
                .executor_mut()
                .set_enabled(profile.default_jit_enabled());
            self.reset(ResetKind::Hard);
        } else if sound_changed || scanlines_changed {
            self.bus.video.render_frame();
        }
    }

    /// Explicitly enables or disables Stage 2 `runtime-jit` dynamic WASM-JIT execution.
    pub fn set_jit_enabled(&mut self, enabled: bool) {
        self.cpu.executor_mut().set_enabled(enabled);
    }

    /// Toggles debug video layer visibility (`text`, `graphics` 4-plane, `pegc` 256-color).
    pub fn set_layer_visibility(&mut self, text: bool, graphics: bool, pegc: bool) {
        self.bus.video.show_text = text;
        self.bus.video.show_graphics = graphics;
        self.bus.video.show_pegc = pegc;
    }

    /// Unmounts an optional BYO firmware slot (`pc98-bios`, `pc98-font`, `pc98-sound`, `pc98-itf`),
    /// restoring clean-room HLE BIOS / embedded `jis-font`.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        match slot_id {
            firmware_ids::BIOS => {
                self.bus.byo_bios = None;
                Ok(())
            }
            firmware_ids::FONT => {
                self.bus.video.byo_font = None;
                Ok(())
            }
            firmware_ids::SOUND => {
                self.bus.byo_sound_rom = None;
                Ok(())
            }
            firmware_ids::ITF => {
                self.bus.byo_itf_rom = None;
                self.bus.chipset.itf_active = false;
                Ok(())
            }
            other => Err(CoreError::InvalidState(format!(
                "unknown PC-98 firmware slot '{other}'"
            ))),
        }
    }

    // ---- Multi-Disk FDD, CoW HDD Overlay & Telemetry Controls ----

    pub fn disk_count(&self, slot_id: u8) -> u32 {
        match slot_id {
            media_slots::FDD0 | media_slots::FDD1 => {
                self.bus.storage.fdd_disk_count(usize::from(slot_id))
            }
            _ => 0,
        }
    }

    pub fn current_disk(&self, slot_id: u8) -> u32 {
        match slot_id {
            media_slots::FDD0 | media_slots::FDD1 => {
                self.bus.storage.fdd_current_disk(usize::from(slot_id))
            }
            _ => 0,
        }
    }

    pub fn select_disk(&mut self, slot_id: u8, disk_index: usize) -> Result<(), CoreError> {
        match slot_id {
            media_slots::FDD0 | media_slots::FDD1 => self
                .bus
                .storage
                .fdd_select_disk(usize::from(slot_id), disk_index),
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    pub fn disk_names_json(&self, slot_id: u8) -> String {
        match slot_id {
            media_slots::FDD0 | media_slots::FDD1 => {
                let names = self.bus.storage.fdd_disk_names(usize::from(slot_id));
                serde_json::to_string(&names).unwrap_or_else(|_| String::from("[]"))
            }
            _ => String::from("[]"),
        }
    }

    pub fn media_slot_dirty(&self, slot_id: u8) -> bool {
        self.bus.storage.is_slot_dirty(slot_id)
    }

    /// Exports FDD0/FDD1 raw disk bytes, or HDD0 sparse `WCOV` overlay bytes.
    pub fn export_media_bytes(&mut self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::FDD0 | media_slots::FDD1 => {
                self.bus.storage.export_fdd_bytes(usize::from(slot_id))
            }
            media_slots::HDD0 => self.bus.storage.export_hdd_overlay(),
            _ => Vec::new(),
        }
    }

    /// Imports sparse `WCOV` Copy-on-Write overlay bytes onto HDD slot `2` (empty slice resets clean).
    pub fn import_cow_overlay(
        &mut self,
        slot_id: u8,
        overlay_bytes: &[u8],
    ) -> Result<(), CoreError> {
        if slot_id != media_slots::HDD0 {
            return Err(CoreError::InvalidSlot(slot_id));
        }
        self.bus
            .storage
            .import_hdd_overlay(overlay_bytes)
            .map_err(CoreError::Storage)
    }

    /// Exports sparse `WCOV` Copy-on-Write overlay bytes for HDD slot `2`.
    pub fn export_cow_overlay(&self, slot_id: u8) -> Vec<u8> {
        if slot_id == media_slots::HDD0 {
            self.bus.storage.export_hdd_overlay()
        } else {
            Vec::new()
        }
    }

    /// Returns JSON CoW HDD telemetry matching Web UI contract:
    /// `{"mounted":bool,"dirtyBlocks":u32,"totalOverlayBytes":u32,"baseSizeBytes":u64}`.
    pub fn cow_stats_json(&self) -> String {
        self.bus.storage.hdd_cow_stats().to_json_string()
    }

    /// Returns JSON Stage 2 `runtime-jit` telemetry matching Web UI contract:
    /// `{"enabled":bool,"blocksCompiled":u64,"blocksExecuted":u64,"smcInvalidations":u64,"bailouts":u64}`.
    pub fn jit_stats_json(&self) -> String {
        let exec = self.cpu.executor();
        let st = exec.jit_stats();
        format!(
            "{{\"enabled\":{},\"blocksCompiled\":{},\"blocksExecuted\":{},\"smcInvalidations\":{},\"bailouts\":{}}}",
            exec.enabled(),
            st.blocks_compiled,
            st.blocks_executed,
            st.smc_invalidations,
            st.bailouts
        )
    }

    /// Computes a fast deterministic 32-byte fingerprint for mounted storage (without reading >64 MiB HDD/CD in full).
    fn fingerprint_storage(storage: &mut dyn BlockStorage) -> [u8; 32] {
        let total = storage.len();
        if total <= 2 * 1024 * 1024 {
            if let Ok(all) = storage.read_all() {
                return sha256(&all);
            }
        }
        let mut sample = Vec::with_capacity(8 + 65_536);
        sample.extend_from_slice(&total.to_le_bytes());
        let head = (total.min(32_768)) as usize;
        let mut buf = vec![0u8; head];
        if storage.read_exact_at(0, &mut buf).is_ok() {
            sample.extend_from_slice(&buf);
        }
        if total > 65_536 {
            let mut tail = vec![0u8; 32_768];
            if storage.read_exact_at(total - 32_768, &mut tail).is_ok() {
                sample.extend_from_slice(&tail);
            }
        }
        sha256(&sample)
    }

    fn handle_soft_reset_if_pending(&mut self) {
        if !self.bus.chipset.soft_reset_requested {
            return;
        }
        self.bus.chipset.soft_reset_requested = false;
        self.cpu.reset();
        if self.bus.byo_bios.is_none() {
            init_hle_bios_and_boot(self.cpu.state_mut(), &mut self.bus);
        }
    }

    fn present_current_framebuffer(&self, ctx: &mut FrameContext<'_>) {
        let width = PC98_MAX_WIDTH;
        let height = self.bus.video.active_height();
        let active_bytes = (width as usize) * (height as usize) * 4;
        if let Some(surf) = ctx
            .video
            .surface_mut(0, width, height, PixelFormat::Rgba8888)
        {
            let copy_len = active_bytes.min(surf.pixels.len());
            surf.pixels[..copy_len].copy_from_slice(&self.bus.video.framebuffer[..copy_len]);
        }
        ctx.video.present(
            0,
            width,
            height,
            PixelFormat::Rgba8888,
            InterlaceField::Progressive,
        );
    }
}

impl Machine for Pc98Machine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        if self.bus.video.mode_31k && self.config.profile.has_pegc() {
            &PC98_DESCRIPTOR_31K
        } else {
            &PC98_DESCRIPTOR
        }
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = matches!(kind, ResetKind::Hard);
        self.cpu.reset();
        self.bus.reset(hard);
        self.frame_number = 0;

        if self.bus.byo_bios.is_none() {
            init_hle_bios_and_boot(self.cpu.state_mut(), &mut self.bus);
        }
        self.bus.video.render_frame();
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        // 1. Apply 128-byte InputFrame (Keyboard 16×8, Bus Mouse relative, 2P OPN Joypads)
        if self.bus.chipset.kbd.apply_matrix(ctx.input.keyboard_matrix) {
            self.bus.chipset.pic.raise_irq(irq::KEYBOARD);
        }
        self.bus.chipset.mouse.apply_input(ctx.input);
        if self.bus.chipset.mouse.irq_enabled()
            && (ctx.input.pointer_x != 0 || ctx.input.pointer_y != 0)
        {
            self.bus.chipset.pic.raise_irq(irq::MOUSE);
        }
        self.bus.audio.joypad_io.pads[0] = ctx.input.pad_buttons[0] | ctx.input.pad_buttons[2];
        self.bus.audio.joypad_io.pads[1] = ctx.input.pad_buttons[1] | ctx.input.pad_buttons[3];

        // 2. Execute 1 video frame divided into 4 raster slices (3 active + 1 VBlank)
        let mode_31k = self.bus.video.mode_31k && self.config.profile.has_pegc();
        let total_budget = self.config.profile.cycles_per_frame(mode_31k);
        let slice_budget = (total_budget / 4).max(1);
        let mut total_cycles = 0u64;

        for slice in 0..4u8 {
            let in_vsync = slice == 3;
            self.bus.video.master_gdc.vsync_active = in_vsync;
            self.bus.video.slave_gdc.vsync_active = in_vsync;
            if in_vsync {
                self.bus.chipset.pic.raise_irq(irq::VSYNC);
            }

            let target = if slice == 3 {
                total_budget.saturating_sub(slice_budget * 3)
            } else {
                slice_budget
            };
            let executed = self.cpu.step_block(&mut self.bus, target);
            self.bus.step_devices(executed);
            self.handle_soft_reset_if_pending();
            total_cycles = total_cycles.wrapping_add(u64::from(executed));
        }

        // Advance frame counters & deterministic RTC
        self.frame_number = self.frame_number.wrapping_add(1);
        self.bus.video.blink_counter = self.bus.video.blink_counter.wrapping_add(1);
        self.bus
            .chipset
            .rtc
            .tick_frame(if mode_31k { 60 } else { 56 });

        // 3. Render & present video
        if ctx.present_video {
            self.bus.video.render_frame();
            self.present_current_framebuffer(ctx);
        }

        // 4. Flush 48 kHz DRC-resampled audio
        let audio_frames = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);

        Ok(FrameStats {
            cycles_executed: total_cycles,
            instructions_executed: total_cycles / 4,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty: self.bus.storage.any_dirty(),
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        if cycles == 0 {
            if ctx.present_video {
                self.present_current_framebuffer(ctx);
            }
            return Ok(StepStats {
                cycles_executed: 0,
                instructions_executed: 0,
                frame_completed: false,
                hit_breakpoint: None,
            });
        }
        let executed = self.cpu.step_block(&mut self.bus, cycles);
        self.bus.step_devices(executed);
        self.handle_soft_reset_if_pending();
        Ok(StepStats {
            cycles_executed: executed,
            instructions_executed: (executed / 4).max(1),
            frame_completed: false,
            hit_breakpoint: None,
        })
    }

    fn step_instruction(
        &mut self,
        _ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        let pc_before = self.cpu.state().effective_eip();
        let lin_pc = self.cpu.state().segs[seg::CS].base.wrapping_add(pc_before);
        let opcode = self.bus.peek8(lin_pc);
        let res = self.cpu.step(&mut self.bus);
        self.bus.step_devices(res.cycles);
        self.handle_soft_reset_if_pending();

        if let Some(p) = probe {
            let s = self.cpu.state();
            let mut regs = [0u32; 16];
            regs[..8].copy_from_slice(&s.gpr);
            regs[8] = u32::from(s.segs[seg::CS].selector);
            regs[9] = u32::from(s.segs[seg::DS].selector);
            regs[10] = u32::from(s.segs[seg::ES].selector);
            regs[11] = u32::from(s.segs[seg::SS].selector);
            regs[12] = s.cr0;
            regs[13] = s.cr3;
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: s.cycles,
                pc: pc_before,
                opcode: u32::from(opcode),
                regs,
                flags: s.eflags,
            });
        }

        let cur_eip = self.cpu.state().effective_eip();
        let hit_bp = self
            .breakpoints
            .iter()
            .find(|bp| bp.enabled && bp.kind == BreakpointKind::Execute && bp.addr == cur_eip)
            .map(|bp| bp.id);

        Ok(StepStats {
            cycles_executed: res.cycles,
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
        let fp = Self::fingerprint_storage(storage.as_mut());
        match slot_id {
            media_slots::FDD0 | media_slots::FDD1 => {
                let drive = usize::from(slot_id);
                self.bus.storage.mount_fdd(drive, storage)?;
                self.media_fingerprints[drive] = fp;
                Ok(())
            }
            media_slots::HDD0 => {
                self.bus.storage.mount_hdd(storage)?;
                self.media_fingerprints[2] = fp;
                Ok(())
            }
            media_slots::CDROM => {
                self.bus.storage.mount_cdrom(storage)?;
                self.media_fingerprints[3] = fp;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::FDD0 | media_slots::FDD1 => {
                let drive = usize::from(slot_id);
                self.bus.storage.eject_fdd(drive);
                self.media_fingerprints[drive] = [0u8; 32];
                Ok(())
            }
            media_slots::HDD0 => {
                self.bus.storage.eject_hdd();
                self.media_fingerprints[2] = [0u8; 32];
                Ok(())
            }
            media_slots::CDROM => {
                self.bus.storage.eject_cdrom();
                self.media_fingerprints[3] = [0u8; 32];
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
            firmware_ids::BIOS => {
                if len != firmware_sizes::BIOS_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected {} bytes)",
                        firmware_sizes::BIOS_BYTES
                    )));
                }
                self.bus.byo_bios = Some(data);
                self.cpu.invalidate_all();
                Ok(())
            }
            firmware_ids::FONT => {
                if len != firmware_sizes::FONT_BYTES_STD && len != firmware_sizes::FONT_BYTES_ALT {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected {} or {} bytes)",
                        firmware_sizes::FONT_BYTES_ALT,
                        firmware_sizes::FONT_BYTES_STD
                    )));
                }
                self.bus.video.byo_font = Some(data);
                Ok(())
            }
            firmware_ids::SOUND => {
                if len != firmware_sizes::SOUND_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected {} bytes)",
                        firmware_sizes::SOUND_BYTES
                    )));
                }
                self.bus.byo_sound_rom = Some(data);
                Ok(())
            }
            firmware_ids::ITF => {
                if len != firmware_sizes::ITF_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid '{slot_id}' size {len} bytes (expected {} bytes)",
                        firmware_sizes::ITF_BYTES
                    )));
                }
                self.bus.byo_itf_rom = Some(data);
                self.cpu.invalidate_all();
                Ok(())
            }
            other => Err(CoreError::InvalidState(format!(
                "unknown PC-98 firmware slot '{other}'"
            ))),
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        let cpu_snap = self.cpu.snapshot();
        writer.write_section_serde("CPU_X86", 1, &cpu_snap)?;

        writer.write_section_bytes("CONV_RAM", 1, &self.bus.conv_ram)?;

        // Sparse Extended RAM: serialize only touched 64 KiB chunks (`<= 50 ms` budget!)
        let mut touched_count = 0usize;
        for &w in &self.bus.ext_ram_touched {
            touched_count += w.count_ones() as usize;
        }
        if touched_count == 0 || self.bus.ext_ram.is_empty() {
            writer.write_section_bytes("EXT_RAM", 1, &[])?;
        } else {
            let max_chunks = self.bus.ext_ram.len() / EXT_RAM_CHUNK_BYTES;
            let mut packed = Vec::with_capacity(touched_count * EXT_RAM_CHUNK_BYTES);
            for chunk in 0..max_chunks {
                let word = chunk >> 6;
                if word < self.bus.ext_ram_touched.len()
                    && (self.bus.ext_ram_touched[word] & (1u64 << (chunk & 63))) != 0
                {
                    let start = chunk * EXT_RAM_CHUNK_BYTES;
                    packed.extend_from_slice(&self.bus.ext_ram[start..start + EXT_RAM_CHUNK_BYTES]);
                }
            }
            writer.write_section_bytes("EXT_RAM", 1, &packed)?;
        }

        writer.write_section_bytes("TVRAM", 1, &self.bus.video.tvram)?;
        writer.write_section_bytes("AVRAM", 1, &self.bus.video.avram)?;
        writer.write_section_bytes("CGRAM", 1, &self.bus.video.cgram)?;
        writer.write_section_bytes("GVRAM", 1, &self.bus.video.gvram)?;
        if self.bus.video.pegc_touched {
            writer.write_section_bytes("PEGC_VRAM", 1, &self.bus.video.pegc_vram)?;
        } else {
            writer.write_section_bytes("PEGC_VRAM", 1, &[])?;
        }

        writer.write_section_serde("VIDEO", 1, &self.bus.video.save_state())?;
        writer.write_section_serde("AUDIO", 1, &self.bus.audio.save_state())?;
        writer.write_section_serde("STORAGE", 1, &self.bus.storage.save_state())?;
        writer.write_section_serde("BUS", 1, &self.bus.save_bus_state())?;

        let sched = Pc98SchedulerState {
            config: self.config,
            frame_number: self.frame_number,
            jit_enabled: self.cpu.executor().enabled(),
        };
        writer.write_section_serde("SCHEDULER", 1, &sched)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Pc98, PC98_SCHEMA_VERSION)?;

        let cpu_snap: X86Snapshot = reader.read_section_exact_version("CPU_X86", 1)?;

        let (v_conv, b_conv) = reader.read_section_bytes("CONV_RAM")?;
        if v_conv != 1 || b_conv.len() != PC98_CONV_RAM_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid CONV_RAM savestate section",
            )));
        }

        let (v_ext, b_ext) = reader.read_section_bytes("EXT_RAM")?;
        if v_ext != 1 {
            return Err(CoreError::InvalidState(String::from(
                "invalid EXT_RAM savestate section version",
            )));
        }

        let (v_tv, b_tv) = reader.read_section_bytes("TVRAM")?;
        let (v_av, b_av) = reader.read_section_bytes("AVRAM")?;
        let (v_cg, b_cg) = reader.read_section_bytes("CGRAM")?;
        let (v_gv, b_gv) = reader.read_section_bytes("GVRAM")?;
        let (v_pg, b_pg) = reader.read_section_bytes("PEGC_VRAM")?;
        if v_tv != 1
            || b_tv.len() != TVRAM_BYTES
            || v_av != 1
            || b_av.len() != AVRAM_BYTES
            || v_cg != 1
            || b_cg.len() != CGRAM_BYTES
            || v_gv != 1
            || b_gv.len() != GVRAM_TOTAL_BYTES
            || v_pg != 1
            || (!b_pg.is_empty() && b_pg.len() != PEGC_VRAM_BYTES)
        {
            return Err(CoreError::InvalidState(String::from(
                "invalid PC-98 VRAM savestate section",
            )));
        }

        let video_sec: Pc98VideoState = reader.read_section_exact_version("VIDEO", 1)?;
        let audio_sec: Pc98AudioState = reader.read_section_exact_version("AUDIO", 1)?;
        let storage_sec: Pc98StorageState = reader.read_section_exact_version("STORAGE", 1)?;
        let bus_sec: Pc98BusState = reader.read_section_exact_version("BUS", 1)?;
        let sched_sec: Pc98SchedulerState = reader.read_section_exact_version("SCHEDULER", 1)?;

        // Commit restored state atomically
        self.config = sched_sec.config;
        self.bus.reconfigure(sched_sec.config);
        self.cpu.restore(&cpu_snap);
        self.cpu.executor_mut().set_enabled(sched_sec.jit_enabled);
        self.frame_number = sched_sec.frame_number;

        self.bus.conv_ram.copy_from_slice(b_conv);
        self.bus.load_bus_state(&bus_sec);

        self.bus.ext_ram.fill(0);
        let max_chunks = self.bus.ext_ram.len() / EXT_RAM_CHUNK_BYTES;
        let mut cursor = 0usize;
        for chunk in 0..max_chunks {
            let word = chunk >> 6;
            if word < self.bus.ext_ram_touched.len()
                && (self.bus.ext_ram_touched[word] & (1u64 << (chunk & 63))) != 0
            {
                let start = chunk * EXT_RAM_CHUNK_BYTES;
                if cursor + EXT_RAM_CHUNK_BYTES <= b_ext.len() {
                    self.bus.ext_ram[start..start + EXT_RAM_CHUNK_BYTES]
                        .copy_from_slice(&b_ext[cursor..cursor + EXT_RAM_CHUNK_BYTES]);
                }
                cursor += EXT_RAM_CHUNK_BYTES;
            }
        }

        self.bus.video.tvram.copy_from_slice(b_tv);
        self.bus.video.avram.copy_from_slice(b_av);
        self.bus.video.cgram.copy_from_slice(b_cg);
        self.bus.video.gvram.copy_from_slice(b_gv);
        if b_pg.is_empty() {
            self.bus.video.pegc_vram.fill(0);
        } else {
            self.bus.video.pegc_vram.copy_from_slice(b_pg);
        }
        self.bus.video.load_state(&video_sec);
        self.bus.audio.load_state(&audio_sec);
        self.bus.storage.load_state(&storage_sec)?;
        self.bus.dirty_pages = [u64::MAX; DIRTY_PAGE_WORDS];

        // Immediately re-render framebuffer so stride-1 / stride-4 rewind never shows stale frames!
        self.bus.video.render_frame();
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.take_dirty_pages(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        let mut modified = false;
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
                        0 if target < self.bus.conv_ram.len() => {
                            if let Some(cb) = cmp_bytes {
                                if self.bus.conv_ram[target] != cb[i] {
                                    continue;
                                }
                            }
                            self.bus.conv_ram[target] = val_bytes[i];
                            self.bus.mark_phys_page_dirty(target as u32);
                            modified = true;
                        }
                        5 if target < self.bus.ext_ram.len() => {
                            if let Some(cb) = cmp_bytes {
                                if self.bus.ext_ram[target] != cb[i] {
                                    continue;
                                }
                            }
                            self.bus.ext_ram[target] = val_bytes[i];
                            self.bus.mark_phys_page_dirty((0x10_0000 + target) as u32);
                            modified = true;
                        }
                        6 => {
                            let paddr = target as u32;
                            if let Some(cb) = cmp_bytes {
                                if self.bus.peek8(paddr) != cb[i] {
                                    continue;
                                }
                            }
                            self.bus.write8(paddr, val_bytes[i]);
                            modified = true;
                        }
                        _ => {}
                    }
                }
            }
        }
        if modified {
            self.cpu.invalidate_all();
        }
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus.storage.flush_all()
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        for fp in &self.media_fingerprints {
            if *fp != [0u8; 32] {
                return *fp;
            }
        }
        [0u8; 32]
    }
}
