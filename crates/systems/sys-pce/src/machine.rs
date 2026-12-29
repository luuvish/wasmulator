// SPDX-License-Identifier: MIT
//! Complete [`PceMachine`] implementing [`wasmulator_core_api::Machine`]:
//! - Exact NTSC PC Engine / TurboGrafx-16 / SuperGrafx / CD-ROM² / Super CD-ROM² / Arcade Card
//!   execution loop (`21,477,272 / 358,770 ≈ 59.8636 Hz`, `1365` master clocks/scanline)
//! - Dynamic `256` / `341` / `512` × `224–242` px VCE/VDC/VPC raster presentation
//! - Unified 6-ch PSG + OKI MSM5205 ADPCM + Red Book CD-DA → 16-tap+ SIMD Sinc 48 kHz DRC audio
//! - Clean-room HLE System Card CD boot stub + optional local BYO `pce-syscard` firmware handoff
//! - Deterministic `WMLT` SaveState (`<= 15 ms`), O(dirty) Fastmem Rewind (stride 1 HuCard/SGX,
//!   adaptive stride 4 Arcade Card), Raw RAM/ROM cheats, and 2 KiB `HUBM` BRAM persistence.

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::CdImage;
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatTable, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, InterlaceField, Machine, PixelFormat,
    ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_huc6280::{CpuHuC6280, CPU_HUC6280_STATE_BYTES};

use crate::audio::{PceAudioMixer, PceAudioSaveState};
use crate::bus::{normalize_syscard_bytes, PceBus, PceBusMetaSaveState, SGX_WRAM_BYTES};
use crate::cdrom::{CdRomSaveState, ARCADE_DRAM_BYTES};
use crate::hle_bios::{boot_cd_ipl, handle_hle_trap, is_hle_trap_pc};
use crate::hucard::{HuCard, HuCardSaveState};
use crate::input::JoypadSaveState;
use crate::profile::{
    firmware_ids, media_slots, PceColorSpace, PceConfig, PceEffectiveMode, PceHardwareProfile,
    PcePadConfig, PcePadMode, PceVideoOptions, PCE_DESCRIPTOR, PCE_DISPLAY_MAX_HEIGHT,
    PCE_DISPLAY_MAX_WIDTH, PCE_MASTER_CYCLES_PER_LINE,
};
use crate::psg::PsgSaveState;
use crate::vce::VceSaveState;
use crate::vdc::VdcSaveState;
use crate::vpc::VpcSaveState;

/// Current `WMLT` SaveState schema version for `SystemId::Pce` (`9`).
pub const PCE_SCHEMA_VERSION: u16 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct PceMetaSaveState {
    frame_number: u64,
    active_width: u16,
    active_height: u16,
    line_cycle_carry: u32,
    config: PceConfig,
    bus_meta: PceBusMetaSaveState,
}

/// Complete PC Engine / TurboGrafx-16, SuperGrafx & CD-ROM² system engine.
pub struct PceMachine {
    pub(crate) cpu: CpuHuC6280,
    pub(crate) bus: PceBus,
    pub(crate) audio: PceAudioMixer,
    pub(crate) frame_number: u64,
    pub(crate) active_width: u16,
    pub(crate) active_height: u16,
    pub(crate) line_cycle_carry: u32,
    pub(crate) active_cheats: CheatTable,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
    /// Pre-allocated per-scanline RGBA8888 staging buffer (`242 × 512 × 4` bytes, zero hot alloc).
    scanline_rgba: Vec<u8>,
    /// Recorded width per active scanline (`256`, `341`, or `512`) for dynamic dot-clock scaling.
    scanline_widths: [u16; PCE_DISPLAY_MAX_HEIGHT],
    /// Output framebuffer compacted to `active_width × active_height × 4` RGBA8888.
    framebuffer: Vec<u8>,
}

impl Default for PceMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl PceMachine {
    /// Creates a new PCE / SuperGrafx / CD-ROM² machine with default `Auto` configuration.
    pub fn new() -> Self {
        Self::with_config(PceConfig::default())
    }

    /// Creates a new PCE machine with explicit initial configuration.
    pub fn with_config(config: PceConfig) -> Self {
        let mut m = Self {
            cpu: CpuHuC6280::new(),
            bus: PceBus::new(config),
            audio: PceAudioMixer::new(),
            frame_number: 0,
            active_width: 256,
            active_height: 224,
            line_cycle_carry: 0,
            active_cheats: CheatTable::new(),
            breakpoints: Vec::new(),
            next_bp_id: 1,
            scanline_rgba: vec![0u8; PCE_DISPLAY_MAX_WIDTH * PCE_DISPLAY_MAX_HEIGHT * 4],
            scanline_widths: [256u16; PCE_DISPLAY_MAX_HEIGHT],
            framebuffer: vec![0u8; PCE_DISPLAY_MAX_WIDTH * PCE_DISPLAY_MAX_HEIGHT * 4],
        };
        m.reset(ResetKind::Hard);
        m
    }

    #[inline]
    pub fn config(&self) -> PceConfig {
        self.bus.config
    }

    #[inline]
    pub fn effective_mode(&self) -> PceEffectiveMode {
        self.bus.mode
    }

    #[inline]
    pub fn cpu(&self) -> &CpuHuC6280 {
        &self.cpu
    }

    #[inline]
    pub fn bus(&self) -> &PceBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut PceBus {
        &mut self.bus
    }

    #[inline]
    pub fn active_width(&self) -> u16 {
        self.active_width
    }

    #[inline]
    pub fn active_height(&self) -> u16 {
        self.active_height
    }

    /// Returns the latest compacted RGBA8888 framebuffer (`active_width × active_height × 4`).
    #[inline]
    pub fn framebuffer(&self) -> &[u8] {
        let len = usize::from(self.active_width) * usize::from(self.active_height) * 4;
        &self.framebuffer[..len.min(self.framebuffer.len())]
    }

    /// Selects the hardware profile (`Auto`, `Pce`, `SuperGrafx`, `CdRom2`, `SuperCdRom2`, `ArcadeCard`).
    /// Performs a hard reset when the resolved effective hardware mode changes.
    pub fn set_profile(&mut self, profile: PceHardwareProfile) {
        self.bus.config.profile = profile;
        let next_mode = self.bus.resolve_mode();
        if next_mode != self.bus.mode {
            self.reset(ResetKind::Hard);
        }
    }

    /// Updates VCE color space (`Rgb`/`Composite`) and 16-sprite/scanline hardware limit toggle.
    pub fn set_video_options(&mut self, options: PceVideoOptions) {
        self.bus.config.video = options;
        self.bus.apply_options();
    }

    /// Updates controller mode (`2-button`/`6-button`) and Turbo I / II switches.
    pub fn set_pad_config(&mut self, config: PcePadConfig) {
        self.bus.config.pad = config;
        self.bus.apply_options();
    }

    /// Convenience helper for loading a HuCard `.pce`/`.sgx` ROM image directly from bytes.
    pub fn load_hucard_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let card = HuCard::from_bytes(bytes)?;
        self.bus.hucard = Some(card);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Convenience helper for mounting a `.cue` sheet + track `BlockStorage` files directly.
    pub fn mount_cue_disc(
        &mut self,
        cue_text: &str,
        files: Vec<Box<dyn BlockStorage>>,
    ) -> Result<(), CoreError> {
        self.bus.cdrom.mount_cue_disc(cue_text, files)?;
        if self.bus.hucard.is_none() {
            self.reset(ResetKind::Hard);
        }
        Ok(())
    }

    /// Convenience helper for mounting a pre-opened [`CdImage`] directly.
    pub fn mount_cd_image(&mut self, disc: Box<dyn CdImage>) {
        self.bus.cdrom.mount_cd_image(disc);
        if self.bus.hucard.is_none() {
            self.reset(ResetKind::Hard);
        }
    }

    /// Clears a previously mounted optional BYO System Card (`"pce-syscard"`), reverting cleanly
    /// to the Clean-Room HLE CD boot stub when running CD-ROM² discs.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::PCE_SYSCARD) {
            self.bus.syscard_rom = None;
            if self.bus.hucard.is_none() {
                self.reset(ResetKind::Hard);
            }
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown PCE firmware slot '{slot_id}'"
            )))
        }
    }

    /// Exports persistent media bytes for `slot_id` (`Slot 2` = 2 KiB `HUBM` BRAM).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        if slot_id == media_slots::BRAM {
            self.bus.cdrom.bram.to_vec()
        } else {
            Vec::new()
        }
    }

    /// Executes a single CPU step (intercepting clean-room HLE System Card traps when active),
    /// returning `(cpu_cycles, master_cycles)`.
    #[inline]
    fn step_cpu_once(&mut self) -> (u32, u32) {
        self.bus.pending_dma_master_cycles = 0;
        let (cpu_cyc, master_cyc) = if is_hle_trap_pc(&self.cpu, &self.bus) {
            let cyc = handle_hle_trap(&mut self.cpu, &mut self.bus);
            let mult = u32::from(self.cpu.master_cycles_per_cpu_cycle());
            let m = cyc.saturating_mul(mult);
            self.cpu.cycles = self.cpu.cycles.wrapping_add(u64::from(cyc));
            self.cpu.master_cycles = self.cpu.master_cycles.wrapping_add(u64::from(m));
            // Advance internal HuC6280 timer during HLE calls as well.
            let hs = cyc.saturating_mul(u32::from(self.cpu.high_speed_cycles_per_cpu_cycle()));
            let _ = self.cpu.timer.tick(hs);
            (cyc, m)
        } else {
            let before_cpu = self.cpu.cycles;
            let before_m = self.cpu.master_cycles;
            let _ = self.cpu.step(&mut self.bus);
            let c = self.cpu.cycles.wrapping_sub(before_cpu) as u32;
            let m = self.cpu.master_cycles.wrapping_sub(before_m) as u32;
            (c, m)
        };

        // Advance active VDC VRAM/SATB DMAs cleanly.
        self.bus.vdc1.tick_dma(master_cyc);
        if self.bus.mode.is_supergrafx() {
            self.bus.vdc2.tick_dma(master_cyc);
        }
        (cpu_cyc, master_cyc)
    }

    /// Renders active scanline `active_y` into `self.scanline_rgba`, compositing single-VDC
    /// or SuperGrafx dual-VDC + HuC6202 VPC through the HuC6260 VCE palette LUT.
    fn render_active_scanline(&mut self, active_y: u16) {
        let y = usize::from(active_y);
        if y >= PCE_DISPLAY_MAX_HEIGHT {
            return;
        }
        let width =
            usize::from(self.bus.vce.dot_clock().nominal_width()).clamp(256, PCE_DISPLAY_MAX_WIDTH);
        self.scanline_widths[y] = width as u16;
        let row_base = y * PCE_DISPLAY_MAX_WIDTH * 4;

        let is_sgx = self.bus.mode.is_supergrafx();
        if is_sgx {
            let line1 = self.bus.vdc1.render_scanline(active_y, width);
            // Copy VDC1 pixels into a stack array so we can mutably render VDC2 with zero heap alloc.
            let mut p1_buf = [crate::vdc::VdcPixel::default(); PCE_DISPLAY_MAX_WIDTH];
            p1_buf[..width].copy_from_slice(line1);
            let line2 = self.bus.vdc2.render_scanline(active_y, width);

            for x in 0..width {
                let pal_idx = self.bus.vpc.composite_pixel(x as u16, p1_buf[x], line2[x]);
                let rgba = self.bus.vce.lookup_rgba(pal_idx);
                let dst = row_base + x * 4;
                self.scanline_rgba[dst..dst + 4].copy_from_slice(&rgba);
            }
        } else {
            let line1 = self.bus.vdc1.render_scanline(active_y, width);
            for (x, px) in line1.iter().enumerate() {
                let pal_idx = if px.opaque { px.palette_index } else { 0 };
                let rgba = self.bus.vce.lookup_rgba(pal_idx);
                let dst = row_base + x * 4;
                self.scanline_rgba[dst..dst + 4].copy_from_slice(&rgba);
            }
        }
    }

    /// Compacts staged scanlines into `self.framebuffer` (`active_width × active_height × 4`)
    /// and presents to `ctx.video`.
    fn finalize_and_present_video(
        &mut self,
        ctx: &mut FrameContext<'_>,
        rendered_lines: u16,
        max_line_width: u16,
    ) {
        let h = rendered_lines.clamp(224, PCE_DISPLAY_MAX_HEIGHT as u16);
        let w = if max_line_width == 0 {
            self.bus.vce.dot_clock().nominal_width()
        } else {
            max_line_width
        }
        .clamp(256, PCE_DISPLAY_MAX_WIDTH as u16);

        self.active_width = w;
        self.active_height = h;
        let w_usize = usize::from(w);
        let h_usize = usize::from(h);
        let row_bytes = w_usize * 4;

        // Compact staged scanlines into contiguous `w × h` RGBA8888 (scaling any narrower line
        // horizontally if a game switched VCE dot clock mid-frame).
        let backdrop = self.bus.vce.lookup_rgba(0);
        for y in 0..h_usize {
            let dst_off = y * row_bytes;
            if y < usize::from(rendered_lines) {
                let src_w = usize::from(self.scanline_widths[y]).max(1);
                let src_off = y * PCE_DISPLAY_MAX_WIDTH * 4;
                if src_w == w_usize {
                    self.framebuffer[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&self.scanline_rgba[src_off..src_off + row_bytes]);
                } else {
                    for x in 0..w_usize {
                        let sx = (x * src_w) / w_usize;
                        let s = src_off + sx * 4;
                        let d = dst_off + x * 4;
                        self.framebuffer[d..d + 4].copy_from_slice(&self.scanline_rgba[s..s + 4]);
                    }
                }
            } else {
                for x in 0..w_usize {
                    let d = dst_off + x * 4;
                    self.framebuffer[d..d + 4].copy_from_slice(&backdrop);
                }
            }
        }

        if !ctx.present_video {
            return;
        }
        if let Some(mut surf) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            let total_bytes = row_bytes * h_usize;
            if surf.stride_bytes as usize == row_bytes {
                surf.pixels[..total_bytes].copy_from_slice(&self.framebuffer[..total_bytes]);
            } else {
                for y in 0..h_usize {
                    if let Some(dst_row) = surf.row_mut(y as u16) {
                        let s = y * row_bytes;
                        dst_row.copy_from_slice(&self.framebuffer[s..s + row_bytes]);
                    }
                }
            }
        }
        ctx.video
            .present(0, w, h, PixelFormat::Rgba8888, InterlaceField::Progressive);
    }

    fn apply_active_ram_cheats(&mut self) {
        if self.active_cheats.entries().is_empty() {
            return;
        }
        for entry in self.active_cheats.entries() {
            if entry.enabled {
                self.bus.apply_ram_cheat_entry(entry);
            }
        }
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
}

impl Machine for PceMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        &PCE_DESCRIPTOR
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        self.audio.reset();
        self.line_cycle_carry = 0;
        if hard {
            self.frame_number = 0;
            self.scanline_rgba.fill(0);
            self.framebuffer.fill(0);
            self.cpu.power_on(&mut self.bus);
        } else {
            self.cpu.reset(&mut self.bus);
        }
        // Sync initial MPR slots to bus Fastmem table.
        for slot in 0..8u8 {
            self.bus.mpr_banks[usize::from(slot)] = self.cpu.mpr[usize::from(slot)];
        }
        self.bus.rebuild_mmu_table();

        // If running clean-room HLE System Card with a mounted CD disc, execute IPL boot right away!
        if self.bus.hle_bios_active() {
            boot_cd_ipl(&mut self.cpu, &mut self.bus);
        }

        // Re-apply CoW ROM cheats after reset.
        self.bus.sync_rom_cheats(&self.active_cheats);
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.joypad.latch_input(ctx.input, self.frame_number);
        self.audio
            .begin_frame(ctx.audio.sample_rate_hz(), ctx.drc_fill_ratio);
        self.apply_active_ram_cheats();

        let total_lines = self.bus.vce.scanlines_per_frame();
        let cdrom_active = self.bus.cdrom_attached();
        let is_sgx = self.bus.mode.is_supergrafx();

        let mut total_cpu_cycles = 0u32;
        let mut total_instructions = 0u32;
        let mut rendered_lines = 0u16;
        let mut max_line_width = 0u16;
        let mut audio_frames_produced = 0u32;

        for scanline in 0..total_lines {
            let active_y = self.bus.vdc1.begin_scanline(scanline);
            if is_sgx {
                let _ = self.bus.vdc2.begin_scanline(scanline);
            }

            let mut elapsed_m = self.line_cycle_carry;
            while elapsed_m < PCE_MASTER_CYCLES_PER_LINE {
                let (c, m) = self.step_cpu_once();
                total_cpu_cycles = total_cpu_cycles.saturating_add(c);
                total_instructions = total_instructions.saturating_add(1);
                elapsed_m = elapsed_m.saturating_add(m);

                audio_frames_produced = audio_frames_produced.saturating_add(self.audio.advance(
                    m,
                    &mut self.bus.psg,
                    &mut self.bus.cdrom,
                    cdrom_active,
                    ctx.audio,
                ));
            }
            self.line_cycle_carry = elapsed_m - PCE_MASTER_CYCLES_PER_LINE;

            if let Some(ay) = active_y {
                if usize::from(ay) < PCE_DISPLAY_MAX_HEIGHT {
                    if ctx.present_video {
                        self.render_active_scanline(ay);
                    }
                    let lw = self.bus.vce.dot_clock().nominal_width();
                    if lw > max_line_width {
                        max_line_width = lw;
                    }
                    let next_count = ay.saturating_add(1);
                    if next_count > rendered_lines {
                        rendered_lines = next_count;
                    }
                }
            }
        }

        audio_frames_produced = audio_frames_produced.saturating_add(self.audio.flush(ctx.audio));

        if rendered_lines == 0 {
            rendered_lines = self.bus.vdc1.display_height_px();
        }
        self.finalize_and_present_video(ctx, rendered_lines, max_line_width);

        self.frame_number = self.frame_number.saturating_add(1);

        Ok(FrameStats {
            cycles_executed: u64::from(total_cpu_cycles),
            instructions_executed: u64::from(total_instructions),
            frame_number: self.frame_number,
            audio_frames_produced,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty: self.bus.cdrom.bram_dirty,
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.joypad.latch_input(ctx.input, self.frame_number);
        self.audio
            .begin_frame(ctx.audio.sample_rate_hz(), ctx.drc_fill_ratio);
        let cdrom_active = self.bus.cdrom_attached();
        let mut ran_cpu = 0u32;
        let mut instrs = 0u32;

        while ran_cpu < cycles {
            let (c, m) = self.step_cpu_once();
            ran_cpu = ran_cpu.saturating_add(c);
            instrs = instrs.saturating_add(1);
            self.audio.advance(
                m,
                &mut self.bus.psg,
                &mut self.bus.cdrom,
                cdrom_active,
                ctx.audio,
            );
            if let Some(bp_id) = self.check_exec_breakpoint() {
                let _ = self.audio.flush(ctx.audio);
                return Ok(StepStats {
                    cycles_executed: ran_cpu,
                    instructions_executed: instrs,
                    frame_completed: false,
                    hit_breakpoint: Some(bp_id),
                });
            }
        }

        let _ = self.audio.flush(ctx.audio);
        Ok(StepStats {
            cycles_executed: ran_cpu,
            instructions_executed: instrs,
            frame_completed: false,
            hit_breakpoint: None,
        })
    }

    fn step_instruction(
        &mut self,
        ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        self.bus.joypad.latch_input(ctx.input, self.frame_number);
        self.audio
            .begin_frame(ctx.audio.sample_rate_hz(), ctx.drc_fill_ratio);
        let pc_before = self.cpu.pc;
        let trace = self.cpu.trace_snapshot(&self.bus);
        let (c, m) = self.step_cpu_once();
        let cdrom_active = self.bus.cdrom_attached();
        let _ = self.audio.advance(
            m,
            &mut self.bus.psg,
            &mut self.bus.cdrom,
            cdrom_active,
            ctx.audio,
        );
        let _ = self.audio.flush(ctx.audio);

        if let Some(p) = probe {
            let mut regs = [0u32; 16];
            regs[0] = u32::from(trace.a);
            regs[1] = u32::from(trace.x);
            regs[2] = u32::from(trace.y);
            regs[3] = u32::from(trace.sp);
            for i in 0..8 {
                regs[4 + i] = u32::from(trace.mpr[i]);
            }
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: trace.cycles,
                pc: u32::from(pc_before),
                opcode: u32::from(trace.opcode),
                regs,
                flags: u32::from(trace.p),
            });
        }

        Ok(StepStats {
            cycles_executed: c,
            instructions_executed: 1,
            frame_completed: false,
            hit_breakpoint: self.check_exec_breakpoint(),
        })
    }

    fn mount_media(
        &mut self,
        slot_id: u8,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        match slot_id {
            media_slots::HUCARD => {
                let bytes = storage.read_all()?;
                let card = HuCard::from_bytes(&bytes)?;
                self.bus.hucard = Some(card);
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::CDROM_DISC => {
                // Mount optical disc over synchronous BlockStorage directly (supports >64 MiB streaming!).
                self.bus.cdrom.mount_disc_storage(storage)?;
                if self.bus.hucard.is_none() {
                    self.reset(ResetKind::Hard);
                }
                Ok(())
            }
            media_slots::BRAM => self.bus.cdrom.mount_bram_storage(storage),
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::HUCARD => {
                self.bus.hucard = None;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::CDROM_DISC => {
                self.bus.cdrom.eject_disc();
                Ok(())
            }
            media_slots::BRAM => {
                let _ = self.bus.cdrom.flush_bram();
                self.bus.cdrom.bram_storage = None;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, bytes: Vec<u8>) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::PCE_SYSCARD) {
            let normalized = normalize_syscard_bytes(&bytes)?;
            self.bus.syscard_rom = Some(normalized);
            if self.bus.hucard.is_none() {
                self.reset(ResetKind::Hard);
            } else {
                self.bus.rebuild_mmu_table();
            }
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown PCE firmware slot '{slot_id}' (expected 'pce-syscard')"
            )))
        }
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        if let Some(hc) = self.bus.hucard.as_ref() {
            hc.fingerprint
        } else {
            self.bus.cdrom.disc_fingerprint().unwrap_or_default()
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        let meta = PceMetaSaveState {
            frame_number: self.frame_number,
            active_width: self.active_width,
            active_height: self.active_height,
            line_cycle_carry: self.line_cycle_carry,
            config: self.bus.config,
            bus_meta: self.bus.save_meta(),
        };
        writer.write_section_serde("META", 1, &meta)?;
        writer.write_section_bytes("CPU", 1, &self.cpu.to_bytes())?;

        // `MAIN_RAM` is the dirty-page-tracked region for `RewindBuffer::SparseDirtyXorLz4`:
        // - Arcade Card mode: 2 MiB Arcade Card DRAM (512 × 4 KiB pages)
        // - Non-Arcade mode:  32 KiB Work RAM (8 × 4 KiB pages)
        if self.bus.mode.has_arcade_card() && self.bus.cdrom.arcade_dram.len() == ARCADE_DRAM_BYTES
        {
            writer.write_section_bytes("MAIN_RAM", 1, &self.bus.cdrom.arcade_dram)?;
            writer.write_section_bytes("WRAM_AUX", 1, &self.bus.wram)?;
        } else {
            writer.write_section_bytes("MAIN_RAM", 1, &self.bus.wram)?;
            writer.write_section_bytes("WRAM_AUX", 1, &[])?;
        }

        let hucard_st: Option<HuCardSaveState> = self.bus.hucard.as_ref().map(HuCard::save_state);
        writer.write_section_serde("HUCARD", 1, &hucard_st)?;
        writer.write_section_serde("VDC1", 1, &self.bus.vdc1.save_state())?;
        let vdc2_st: Option<VdcSaveState> = if self.bus.mode.is_supergrafx() {
            Some(self.bus.vdc2.save_state())
        } else {
            None
        };
        writer.write_section_serde("VDC2", 1, &vdc2_st)?;
        writer.write_section_serde("VPC", 1, &self.bus.vpc.save_state())?;
        writer.write_section_serde("VCE", 1, &self.bus.vce.save_state())?;
        writer.write_section_serde("PSG", 1, &self.bus.psg.save_state())?;
        writer.write_section_serde("JOYPAD", 1, &self.bus.joypad.save_state())?;
        writer.write_section_serde("CDROM", 1, &self.bus.cdrom.save_state())?;
        writer.write_section_serde("AUDIO", 1, &self.audio.save_state())?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Pce, PCE_SCHEMA_VERSION)?;

        let (_, meta): (u16, PceMetaSaveState) = reader.read_section_serde("META")?;
        let (_, cpu_raw) = reader.read_section_bytes("CPU")?;
        if cpu_raw.len() != CPU_HUC6280_STATE_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid HuC6280 CPU state length ({}, expected {})",
                cpu_raw.len(),
                CPU_HUC6280_STATE_BYTES
            )));
        }
        let mut cpu_arr = [0u8; CPU_HUC6280_STATE_BYTES];
        cpu_arr.copy_from_slice(cpu_raw);
        let restored_cpu = CpuHuC6280::from_bytes(&cpu_arr);

        let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
        let (_, wram_aux) = reader.read_section_bytes("WRAM_AUX")?;

        let (_, hucard_st): (u16, Option<HuCardSaveState>) = reader.read_section_serde("HUCARD")?;
        let (_, vdc1_st): (u16, VdcSaveState) = reader.read_section_serde("VDC1")?;
        let (_, vdc2_st): (u16, Option<VdcSaveState>) = reader.read_section_serde("VDC2")?;
        let (_, vpc_st): (u16, VpcSaveState) = reader.read_section_serde("VPC")?;
        let (_, vce_st): (u16, VceSaveState) = reader.read_section_serde("VCE")?;
        let (_, psg_st): (u16, PsgSaveState) = reader.read_section_serde("PSG")?;
        let (_, joy_st): (u16, JoypadSaveState) = reader.read_section_serde("JOYPAD")?;
        let (_, cd_st): (u16, CdRomSaveState) = reader.read_section_serde("CDROM")?;
        let (_, audio_st): (u16, PceAudioSaveState) = reader.read_section_serde("AUDIO")?;

        self.frame_number = meta.frame_number;
        self.active_width = meta.active_width.clamp(256, PCE_DISPLAY_MAX_WIDTH as u16);
        self.active_height = meta.active_height.clamp(224, PCE_DISPLAY_MAX_HEIGHT as u16);
        self.line_cycle_carry = meta.line_cycle_carry;
        self.bus.config = meta.config;
        self.bus.load_meta(&meta.bus_meta);
        self.cpu = restored_cpu;

        if self.bus.mode.has_arcade_card() && main_ram.len() == ARCADE_DRAM_BYTES {
            self.bus.cdrom.set_arcade_card_enabled(true);
            self.bus.cdrom.arcade_dram.copy_from_slice(main_ram);
            if wram_aux.len() == SGX_WRAM_BYTES {
                self.bus.wram.copy_from_slice(wram_aux);
            }
            self.bus.dirty_pages =
                wasmulator_runtime_common::DirtyPageBitset::for_byte_len(ARCADE_DRAM_BYTES);
        } else if main_ram.len() == SGX_WRAM_BYTES {
            self.bus.wram.copy_from_slice(main_ram);
            self.bus.dirty_pages =
                wasmulator_runtime_common::DirtyPageBitset::for_byte_len(SGX_WRAM_BYTES);
        }

        if let (Some(hc), Some(st)) = (self.bus.hucard.as_mut(), hucard_st.as_ref()) {
            hc.load_state(st);
        }
        self.bus.vdc1.load_state(&vdc1_st);
        if let Some(st2) = vdc2_st.as_ref() {
            self.bus.vdc2.load_state(st2);
        } else {
            self.bus.vdc2.reset();
        }
        self.bus.vpc.load_state(&vpc_st);
        self.bus.vce.load_state(&vce_st);
        self.bus.psg.load_state(&psg_st);
        self.bus.joypad.load_state(&joy_st);
        self.bus.cdrom.load_state(&cd_st);
        self.audio.load_state(&audio_st);
        self.bus.apply_options();
        self.bus.rebuild_mmu_table();
        self.bus.sync_rom_cheats(&self.active_cheats);
        self.bus.dirty_pages.clear();
        Ok(())
    }

    fn take_dirty_pages(&mut self, out: &mut [u64]) {
        self.bus.dirty_pages.take_into(out);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.active_cheats = cheats.clone();
        self.bus.sync_rom_cheats(&self.active_cheats);
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus.cdrom.flush_bram()
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }
}

/// Helper parsing slugs directly for `WasmulatorPce`.
pub fn parse_pce_video_options(color_space: &str, sprite_limit: bool) -> PceVideoOptions {
    PceVideoOptions {
        color_space: PceColorSpace::from_slug(color_space),
        sprite_limit,
    }
}

/// Helper parsing pad configuration directly for `WasmulatorPce`.
pub fn parse_pce_pad_config(mode: &str, turbo_i: bool, turbo_ii: bool) -> PcePadConfig {
    PcePadConfig {
        mode: PcePadMode::from_slug(mode),
        turbo_i,
        turbo_ii,
    }
}
