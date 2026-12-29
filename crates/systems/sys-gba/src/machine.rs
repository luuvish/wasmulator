// SPDX-License-Identifier: MIT
//! Complete clean-room GBA system engine (`GbaMachine`) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`]:
//! - Reuses `wasmulator-cpu-arm` (`Arm7Tdmi` = `CpuArm<ArmV4T, DecodedBlockCache>`) at `16.777216 MHz`
//!   with O(1) 4 KiB SMC invalidation & O(1) halted idle-event skipping.
//! - Scanline 2D PPU (`240 × 160` Modes 0–5, 128 OAM sprites, windows, mosaic, 5-bit color math,
//!   reflective GBA LCD color-correction LUT).
//! - DMG PSG + Direct Sound FIFO A/B (`32,768 Hz`) -> 16-tap+ SIMD Sinc 48 kHz `DrcResampler`.
//! - Clean-room HLE BIOS default + optional BYO `gba-bios` (16 KiB) override.
//! - Deterministic 8-section guest-only `WMLT` SaveState (`CPU`, `RAM`, `PPU_MEM`, `PPU_REGS`,
//!   `AUDIO`, `BUS`, `CART_SAVE`, `SCHEDULER`), Dirty-Page Rewind (stride 1), Raw + GBA
//!   GameShark/AR cheats, and SRAM/EEPROM/Flash64K/Flash128K + Seiko S-3511A RTC persistence.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    AudioSink, BlockStorage, Breakpoint, BreakpointKind, CheatKind, CheatTable, CoreError,
    CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats, Machine,
    MemoryBlockStorage, ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor,
    SystemId, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_arm::{Arm7Tdmi, Mode};
use wasmulator_runtime_common::{DrcConfig, DrcResampler, DrcResamplerSnapshot, PAGE_SHIFT};

use crate::audio::GbaAudio;
use crate::bus::{irq_bits, GbaBus, GbaBusStateSnapshot, GbaPeekBus, EWRAM_BYTES, IWRAM_BYTES};
use crate::cartridge::{CartridgeState, GbaCartridge};
use crate::hle_bios::{BIOS_LATCH_POST_BOOT, GBA_BIOS_BYTES};
use crate::ppu::{GbaPpuRegs, OAM_BYTES, PALETTE_RAM_BYTES, VRAM_BYTES};
use crate::profile::{
    firmware_ids, media_slots, GbaConfig, GbaVideoOptions, GBA_AUDIO_SAMPLE_RATE_HZ,
    GBA_CYCLES_PER_SCANLINE, GBA_DESCRIPTOR, GBA_HBLANK_START_CYCLE, GBA_HDRAW_CYCLES,
    GBA_SCANLINES_PER_FRAME, GBA_VISIBLE_SCANLINES,
};

/// Current WMLT SaveState schema version for `SystemId::Gba`.
pub const GBA_SCHEMA_VERSION: u16 = 1;

/// Execution quantum in CPU cycles (capped dynamically by next timer overflow & scanline phase).
const QUANTUM_CYCLES: u32 = 64;

/// Exact raw byte length of `RAM` SaveState section (`256 KiB` EWRAM + `32 KiB` IWRAM).
const RAM_SECTION_BYTES: usize = EWRAM_BYTES + IWRAM_BYTES;
/// Exact raw byte length of `PPU_MEM` SaveState section (`1 KiB` PAL + `96 KiB` VRAM + `1 KiB` OAM).
const PPU_MEM_SECTION_BYTES: usize = PALETTE_RAM_BYTES + VRAM_BYTES + OAM_BYTES;

/// Serializable scheduler, timing, input latch, and resampler snapshot (`SCHEDULER` section).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GbaSchedulerState {
    pub config: GbaConfig,
    pub frame_number: u64,
    pub scanline: u16,
    pub line_cycle: u32,
    pub in_hblank: bool,
    pub scanline_rendered: bool,
    pub frame_complete: bool,
    pub total_cycles: u64,
    pub cpu_cycle_overshoot: u32,
    pub keyinput: u16,
    pub resampler: DrcResamplerSnapshot,
    pub pending_audio_samples: Vec<f32>,
}

/// Zero-allocation wrapper counting stereo output frames written by `DrcResampler`.
struct CountingAudioSink<'a> {
    inner: &'a mut dyn AudioSink,
    frames_written: u32,
}

impl AudioSink for CountingAudioSink<'_> {
    #[inline]
    fn sample_rate_hz(&self) -> u32 {
        self.inner.sample_rate_hz()
    }

    #[inline]
    fn push_stereo_f32(&mut self, interleaved: &[f32]) {
        self.frames_written = self
            .frames_written
            .saturating_add((interleaved.len() / 2) as u32);
        self.inner.push_stereo_f32(interleaved);
    }

    #[inline]
    fn buffer_fill_ratio(&self) -> f32 {
        self.inner.buffer_fill_ratio()
    }
}

/// Complete clean-room GBA system engine implementing [`Machine`] and [`DebugInspector`].
pub struct GbaMachine {
    pub(crate) config: GbaConfig,
    pub(crate) cpu: Arm7Tdmi,
    pub(crate) bus: GbaBus,
    resampler: DrcResampler,
    save_storage: Option<Box<dyn BlockStorage>>,
    pub(crate) frame_number: u64,
    cpu_cycle_overshoot: u32,
    scanline_rendered: bool,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for GbaMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl GbaMachine {
    /// Creates a new GBA machine with default configuration (clean-room HLE BIOS).
    pub fn new() -> Self {
        Self::with_config(GbaConfig::default())
    }

    /// Creates a new GBA machine with explicit [`GbaConfig`].
    pub fn with_config(config: GbaConfig) -> Self {
        let mut machine = Self {
            config,
            cpu: Arm7Tdmi::new(),
            bus: GbaBus::new(),
            resampler: DrcResampler::new(DrcConfig::new(
                f64::from(GBA_AUDIO_SAMPLE_RATE_HZ),
                f64::from(CANONICAL_SAMPLE_RATE_HZ),
            )),
            save_storage: None,
            frame_number: 0,
            cpu_cycle_overshoot: 0,
            scanline_rendered: false,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    #[inline]
    pub const fn config(&self) -> GbaConfig {
        self.config
    }

    #[inline]
    pub const fn video_options(&self) -> GbaVideoOptions {
        self.config.video
    }

    /// Updates runtime GBA video options (e.g. reflective LCD color correction LUT).
    #[inline]
    pub fn set_video_options(&mut self, options: GbaVideoOptions) {
        self.config.video = options;
    }

    /// Convenience toggle for reflective GBA LCD color/gamma correction.
    #[inline]
    pub fn set_lcd_color_correction(&mut self, enabled: bool) {
        self.config.video.lcd_color_correction = enabled;
    }

    /// Sets debug visible layer mask (`layer_mask::BG0..OBJ`).
    #[inline]
    pub fn set_ppu_layer_mask(&mut self, mask: u8) {
        self.bus.ppu.set_debug_layer_mask(mask);
    }

    #[inline]
    pub const fn cpu(&self) -> &Arm7Tdmi {
        &self.cpu
    }

    #[inline]
    pub fn cpu_mut(&mut self) -> &mut Arm7Tdmi {
        &mut self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &GbaBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut GbaBus {
        &mut self.bus
    }

    /// Convenience helper to mount raw `.gba` ROM bytes into Slot 0.
    pub fn load_rom_bytes(&mut self, bytes: Vec<u8>) -> Result<(), CoreError> {
        self.mount_media(
            media_slots::CARTRIDGE,
            Box::new(MemoryBlockStorage::new_read_only(bytes)),
        )
    }

    /// Exports raw bytes for a writable media slot (Slot 1 = Save Backup `.sav`).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        if slot_id != media_slots::SAVE {
            return Vec::new();
        }
        self.bus
            .cart
            .as_ref()
            .map_or_else(Vec::new, GbaCartridge::export_save)
    }

    /// Unmounts and clears the optional BYO `gba-bios` slot, reverting cleanly back to HLE BIOS.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id != firmware_ids::BIOS {
            return Err(CoreError::InvalidState(format!(
                "unknown GBA firmware slot '{slot_id}'"
            )));
        }
        self.bus.byo_bios = None;
        self.cpu.invalidate_all();
        Ok(())
    }

    // ---- Direct-Boot CPU Initialization & SoftReset ----

    fn init_direct_boot_cpu(&mut self) {
        self.cpu.reset();
        if self.bus.cart.is_none() {
            self.cpu.set_halted(true);
            return;
        }
        self.cpu.set_cpsr(Mode::System.bits());
        self.cpu
            .set_banked_sp_lr(Mode::Supervisor, [0x0300_7FE0, 0]);
        self.cpu.set_banked_sp_lr(Mode::Irq, [0x0300_7FA0, 0]);
        self.cpu.set_banked_sp_lr(Mode::System, [0x0300_7F00, 0]);
        for r in 0..13 {
            self.cpu.set_reg(r, 0);
        }
        self.cpu.set_pc(0x0800_0000);
        self.cpu.set_halted(false);
        self.bus.pc_shadow = 0x0800_0000;
        self.bus.thumb_shadow = false;
        self.bus.bios_read_latch = BIOS_LATCH_POST_BOOT;
        self.bus.postflg = 1;
        self.cpu.invalidate_all();
    }

    fn handle_soft_reset_request(&mut self) {
        if !self.bus.soft_reset_req {
            return;
        }
        self.bus.soft_reset_req = false;
        let reset_flag = self.bus.iwram[0x7FFA];
        self.bus.iwram[0x7E00..0x8000].fill(0);
        self.bus.mark_iwram_dirty(7);
        self.cpu.set_cpsr(Mode::System.bits());
        self.cpu
            .set_banked_sp_lr(Mode::Supervisor, [0x0300_7FE0, 0]);
        self.cpu.set_banked_sp_lr(Mode::Irq, [0x0300_7FA0, 0]);
        self.cpu.set_banked_sp_lr(Mode::System, [0x0300_7F00, 0]);
        for r in 0..13 {
            self.cpu.set_reg(r, 0);
        }
        let target = if reset_flag != 0 {
            0x0200_0000
        } else {
            0x0800_0000
        };
        self.cpu.set_pc(target);
        self.cpu.set_halted(false);
        self.bus.pc_shadow = target;
        self.bus.thumb_shadow = false;
        self.bus.intr_wait_mask = 0;
        self.bus.halt_req = false;
        self.cpu.invalidate_all();
    }

    // ---- O(1) SMC Invalidation, IntrWait & IRQ Sync ----

    #[inline(always)]
    fn flush_smc_invalidations(&mut self) {
        if self.bus.smc_full_flush {
            self.cpu.invalidate_all();
            self.bus.smc_full_flush = false;
            self.bus.smc_ewram_mask = 0;
            self.bus.smc_iwram_mask = 0;
            return;
        }
        let mut em = self.bus.smc_ewram_mask;
        if em != 0 {
            self.bus.smc_ewram_mask = 0;
            while em != 0 {
                let tz = em.trailing_zeros();
                em &= em - 1;
                self.cpu.invalidate_page(0x0200_0000 | (tz << PAGE_SHIFT));
            }
        }
        let mut im = self.bus.smc_iwram_mask;
        if im != 0 {
            self.bus.smc_iwram_mask = 0;
            while im != 0 {
                let tz = im.trailing_zeros();
                im &= im - 1;
                self.cpu.invalidate_page(0x0300_0000 | (tz << PAGE_SHIFT));
            }
        }
    }

    #[inline(always)]
    fn sync_interrupts_and_halt(&mut self) {
        if self.bus.halt_req {
            self.bus.halt_req = false;
            self.cpu.set_halted(true);
        }

        // Resolve direct HLE IntrWait (only active when no user IRQ handler was installed).
        if self.bus.intr_wait_mask != 0 && self.cpu.mode() != Mode::Irq {
            let mask = self.bus.intr_wait_mask;
            let intr_check = self.bus.read_bios_intr_check();
            if (intr_check & mask) != 0 {
                self.bus.write_bios_intr_check(intr_check & !mask);
                self.bus.intr_wait_mask = 0;
                self.cpu.set_halted(false);
            } else if (self.bus.if_reg & mask) != 0 {
                self.bus.if_reg &= !mask;
                self.bus.intr_wait_mask = 0;
                self.cpu.set_halted(false);
            } else {
                self.cpu.set_halted(true);
            }
        }

        // Real GBA hardware wakes from HALTCNT Halt whenever `(IE & IF) != 0` even if `IME == 0`.
        if self.bus.intr_wait_mask == 0 && self.bus.irq_pending() {
            self.cpu.set_halted(false);
        }

        let irq = self.bus.irq_asserted();
        self.bus.irq_line_shadow = irq;
        self.cpu.set_irq_line(irq);
    }

    // ---- Quantum Execution Loop & Scanline Events ----

    /// Advances CPU, DMA stalls, timers, and audio across `budget` CPU cycles.
    fn run_cpu_slice(&mut self, budget: u32) -> (u64, u64) {
        let mut remaining = budget;
        let mut executed = 0u64;
        let mut approx_ops = 0u64;

        while remaining > 0 {
            self.flush_smc_invalidations();
            self.sync_interrupts_and_halt();

            // Account for any pending DMA stall cycles before running more CPU instructions.
            if self.bus.pending_dma_cycles > 0 {
                let stall = self.bus.pending_dma_cycles.min(remaining);
                self.bus.pending_dma_cycles -= stall;
                self.cpu
                    .set_cycles(self.cpu.cycles().wrapping_add(u64::from(stall)));
                self.bus.tick_timers_and_audio(stall);
                self.bus.total_cycles = self.bus.total_cycles.wrapping_add(u64::from(stall));
                self.bus.line_cycle = self.bus.line_cycle.saturating_add(stall);
                executed += u64::from(stall);
                remaining -= stall;
                continue;
            }

            // O(1) Idle/Halt Event Skipping when CPU is halted!
            if self.cpu.halted() {
                let skip = self.bus.next_timer_event_cycles(remaining);
                self.cpu
                    .set_cycles(self.cpu.cycles().wrapping_add(u64::from(skip)));
                self.bus.tick_timers_and_audio(skip);
                self.bus.total_cycles = self.bus.total_cycles.wrapping_add(u64::from(skip));
                self.bus.line_cycle = self.bus.line_cycle.saturating_add(skip);
                executed += u64::from(skip);
                remaining -= skip;
                continue;
            }

            let slice = self
                .bus
                .next_timer_event_cycles(remaining.min(QUANTUM_CYCLES));

            if self.cpu_cycle_overshoot >= slice {
                self.cpu_cycle_overshoot -= slice;
                self.bus.tick_timers_and_audio(slice);
                self.bus.total_cycles = self.bus.total_cycles.wrapping_add(u64::from(slice));
                self.bus.line_cycle = self.bus.line_cycle.saturating_add(slice);
                executed += u64::from(slice);
                remaining -= slice;
                continue;
            }

            let prev_ov = self.cpu_cycle_overshoot;
            let run_budget = slice - prev_ov;
            let ran = self.cpu.step_block(&mut self.bus, run_budget);
            self.handle_soft_reset_request();

            let committed = if self.bus.halt_req
                || self.bus.pending_dma_cycles > 0
                || self.bus.irq_asserted() != self.bus.irq_line_shadow
            {
                // Break cleanly right after HALTCNT, DMA trigger, or IRQ line change
                let used = prev_ov.saturating_add(ran);
                if used <= slice {
                    self.cpu_cycle_overshoot = 0;
                    used.max(1)
                } else {
                    self.cpu_cycle_overshoot = used - slice;
                    slice
                }
            } else {
                let total = prev_ov.saturating_add(ran);
                self.cpu_cycle_overshoot = total.saturating_sub(slice);
                slice
            };

            self.bus.tick_timers_and_audio(committed);
            self.bus.total_cycles = self.bus.total_cycles.wrapping_add(u64::from(committed));
            self.bus.line_cycle = self.bus.line_cycle.saturating_add(committed);
            executed += u64::from(committed);
            approx_ops += u64::from((ran >> 1).max(1));
            remaining = remaining.saturating_sub(committed);
        }

        (executed, approx_ops)
    }

    fn on_hdraw_end(&mut self, present_video: bool) {
        if self.scanline_rendered {
            return;
        }
        self.scanline_rendered = true;
        let y = self.bus.scanline;
        if y < GBA_VISIBLE_SCANLINES {
            self.bus
                .ppu
                .render_scanline(y, present_video, self.config.video.lcd_color_correction);
        }
    }

    fn on_hblank_start(&mut self) {
        if self.bus.in_hblank {
            return;
        }
        self.bus.in_hblank = true;
        let y = self.bus.scanline;
        if (self.bus.ppu.regs.dispstat & (1 << 4)) != 0 {
            self.bus.if_reg |= irq_bits::HBLANK;
        }
        if y < GBA_VISIBLE_SCANLINES {
            self.bus.trigger_dma_timing(2); // HBlank DMA
        }
    }

    fn on_scanline_end(&mut self) {
        self.bus.in_hblank = false;
        self.scanline_rendered = false;
        self.bus.line_cycle = 0;

        self.bus.scanline += 1;
        if self.bus.scanline >= GBA_SCANLINES_PER_FRAME {
            self.bus.scanline = 0;
            self.bus.frame_complete = true;
        }

        let y = self.bus.scanline;

        // VCount match IRQ check (`DISPSTAT` bit 5 + LYC in bits 8..15)
        let lyc = (self.bus.ppu.regs.dispstat >> 8) & 0xFF;
        if y == lyc && (self.bus.ppu.regs.dispstat & (1 << 5)) != 0 {
            self.bus.if_reg |= irq_bits::VCOUNT;
        }

        // VBlank start at scanline 160
        if y == GBA_VISIBLE_SCANLINES {
            self.bus.ppu.reload_affine_refs();
            if (self.bus.ppu.regs.dispstat & (1 << 3)) != 0 {
                self.bus.if_reg |= irq_bits::VBLANK;
            }
            self.bus.trigger_dma_timing(1); // VBlank DMA
        }

        // DMA3 Video Capture timing (scanlines 2..=161)
        if (2..162).contains(&y) {
            self.bus.trigger_dma_timing(3);
        }
    }

    fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let raw_rate = sink.sample_rate_hz();
        let host_rate = f64::from(if raw_rate == 0 {
            CANONICAL_SAMPLE_RATE_HZ
        } else {
            raw_rate.max(8000)
        });
        self.resampler
            .set_rates(f64::from(GBA_AUDIO_SAMPLE_RATE_HZ), host_rate);
        self.resampler.update_drc(drc_fill_ratio);

        let mut counting = CountingAudioSink {
            inner: sink,
            frames_written: 0,
        };
        self.resampler
            .push_stereo_slice(&self.bus.audio_samples, &mut counting);
        self.bus.audio_samples.clear();
        counting.frames_written
    }

    fn finalize_frame(&mut self, ctx: &mut FrameContext<'_>) -> u32 {
        if ctx.present_video {
            self.bus.ppu.present(ctx.video);
        }
        if let Some(cart) = self.bus.cart.as_mut() {
            cart.tick_rtc_frame();
        }
        let audio_frames = self.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);
        self.bus.frame_complete = false;
        audio_frames
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let pc = self.cpu.pc();
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled && bp.cpu_id == 0 && bp.kind == BreakpointKind::Execute && bp.addr == pc
            })
            .map(|bp| bp.id)
    }

    fn check_mem_breakpoint(&self, addr: u32, is_write: bool) -> Option<u32> {
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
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

    fn has_dirty_save(&self) -> bool {
        self.bus
            .cart
            .as_ref()
            .is_some_and(GbaCartridge::is_persistent_dirty)
    }
}

impl Machine for GbaMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        &GBA_DESCRIPTOR
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        if hard {
            self.frame_number = 0;
            self.resampler.reset();
        }
        self.cpu_cycle_overshoot = 0;
        self.scanline_rendered = false;
        self.init_direct_boot_cpu();
        self.sync_interrupts_and_halt();
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.update_input(ctx.input);
        self.bus.frame_complete = false;

        let mut total_cycles = 0u64;
        let mut total_instrs = 0u64;

        while !self.bus.frame_complete {
            // Phase 1: HDraw (`0 -> 960` cycles)
            if self.bus.line_cycle < GBA_HDRAW_CYCLES {
                let rem = GBA_HDRAW_CYCLES - self.bus.line_cycle;
                let (cyc, ins) = self.run_cpu_slice(rem);
                total_cycles += cyc;
                total_instrs += ins;
                self.on_hdraw_end(ctx.present_video);
            }

            // Phase 2: Post-HDraw latch delay (`960 -> 1006` cycles)
            if self.bus.line_cycle < GBA_HBLANK_START_CYCLE {
                let rem = GBA_HBLANK_START_CYCLE - self.bus.line_cycle;
                let (cyc, ins) = self.run_cpu_slice(rem);
                total_cycles += cyc;
                total_instrs += ins;
                self.on_hblank_start();
            }

            // Phase 3: HBlank (`1006 -> 1232` cycles)
            if self.bus.line_cycle < GBA_CYCLES_PER_SCANLINE {
                let rem = GBA_CYCLES_PER_SCANLINE - self.bus.line_cycle;
                let (cyc, ins) = self.run_cpu_slice(rem);
                total_cycles += cyc;
                total_instrs += ins;
            }

            self.on_scanline_end();
        }

        let audio_frames = self.finalize_frame(ctx);

        Ok(FrameStats {
            cycles_executed: total_cycles,
            instructions_executed: total_instrs,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty: self.has_dirty_save(),
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.update_input(ctx.input);
        let has_bp = self.breakpoints.iter().any(|bp| bp.enabled);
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
            if !has_bp {
                let next_phase = if self.bus.line_cycle < GBA_HDRAW_CYCLES {
                    GBA_HDRAW_CYCLES
                } else if self.bus.line_cycle < GBA_HBLANK_START_CYCLE {
                    GBA_HBLANK_START_CYCLE
                } else {
                    GBA_CYCLES_PER_SCANLINE
                };
                let step = (max_cycles - cycles).min(next_phase - self.bus.line_cycle);
                let (cyc, ins) = self.run_cpu_slice(step);
                cycles = cycles.saturating_add(cyc as u32);
                instrs = instrs.saturating_add(ins as u32);
            } else {
                self.flush_smc_invalidations();
                self.sync_interrupts_and_halt();
                self.bus.last_mem_access = None;
                let c = self.cpu.step(&mut self.bus);
                self.handle_soft_reset_request();
                let dma_c = core::mem::take(&mut self.bus.pending_dma_cycles);
                let step_c = c.saturating_add(dma_c).max(1);
                if dma_c > 0 {
                    self.cpu
                        .set_cycles(self.cpu.cycles().wrapping_add(u64::from(dma_c)));
                }
                self.bus.tick_timers_and_audio(step_c);
                self.bus.total_cycles = self.bus.total_cycles.wrapping_add(u64::from(step_c));
                self.bus.line_cycle = self.bus.line_cycle.saturating_add(step_c);
                cycles = cycles.saturating_add(step_c);
                instrs = instrs.saturating_add(1);

                if has_mem_bp {
                    if let Some((addr, _, is_w)) = self.bus.last_mem_access {
                        if let Some(id) = self.check_mem_breakpoint(addr, is_w) {
                            hit_bp = Some(id);
                        }
                    }
                }
            }

            if !self.scanline_rendered && self.bus.line_cycle >= GBA_HDRAW_CYCLES {
                self.on_hdraw_end(ctx.present_video);
            }
            if !self.bus.in_hblank && self.bus.line_cycle >= GBA_HBLANK_START_CYCLE {
                self.on_hblank_start();
            }
            if self.bus.line_cycle >= GBA_CYCLES_PER_SCANLINE {
                self.on_scanline_end();
                if self.bus.frame_complete {
                    let _ = self.finalize_frame(ctx);
                    frame_completed = true;
                }
            }

            if hit_bp.is_none() && has_bp {
                hit_bp = self.check_exec_breakpoint();
            }
            if hit_bp.is_some() {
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
        self.bus.update_input(ctx.input);
        self.flush_smc_invalidations();
        self.sync_interrupts_and_halt();

        if let Some(p) = probe {
            let snap = {
                let view = GbaPeekBus { bus: &self.bus };
                self.cpu.trace_snapshot(&view)
            };
            let rec = CpuTraceRecord {
                cpu_id: 0,
                cycle: snap.cycles,
                pc: snap.pc,
                opcode: snap.opcode,
                regs: snap.regs,
                flags: snap.cpsr,
            };
            p.on_cpu_trace(&rec);
        }

        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;
        self.bus.last_mem_access = None;

        let cyc = self.cpu.step(&mut self.bus);
        self.handle_soft_reset_request();
        let mut hit_bp = if has_mem_bp {
            self.bus
                .last_mem_access
                .and_then(|(addr, _, is_w)| self.check_mem_breakpoint(addr, is_w))
        } else {
            None
        };
        self.bus.track_mem_access = false;

        let dma_c = core::mem::take(&mut self.bus.pending_dma_cycles);
        let step_c = cyc.saturating_add(dma_c).max(1);
        if dma_c > 0 {
            self.cpu
                .set_cycles(self.cpu.cycles().wrapping_add(u64::from(dma_c)));
        }
        self.bus.tick_timers_and_audio(step_c);
        self.bus.total_cycles = self.bus.total_cycles.wrapping_add(u64::from(step_c));
        self.bus.line_cycle = self.bus.line_cycle.saturating_add(step_c);

        let mut frame_completed = false;
        if !self.scanline_rendered && self.bus.line_cycle >= GBA_HDRAW_CYCLES {
            self.on_hdraw_end(ctx.present_video);
        }
        if !self.bus.in_hblank && self.bus.line_cycle >= GBA_HBLANK_START_CYCLE {
            self.on_hblank_start();
        }
        if self.bus.line_cycle >= GBA_CYCLES_PER_SCANLINE {
            self.on_scanline_end();
            if self.bus.frame_complete {
                let _ = self.finalize_frame(ctx);
                frame_completed = true;
            }
        }

        if hit_bp.is_none() {
            hit_bp = self.check_exec_breakpoint();
        }

        Ok(StepStats {
            cycles_executed: step_c,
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
                let mut cart = GbaCartridge::from_storage(&mut *storage)?;
                if let Some(save_store) = self.save_storage.as_mut() {
                    if let Ok(existing) = save_store.read_all() {
                        if !existing.is_empty() {
                            cart.load_save(&existing);
                        }
                    }
                }
                self.bus.cart = Some(cart);
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::SAVE => {
                let existing = storage.read_all()?;
                if !existing.is_empty() {
                    if let Some(cart) = self.bus.cart.as_mut() {
                        cart.load_save(&existing);
                    }
                }
                self.save_storage = Some(storage);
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
                self.save_storage = None;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        if slot_id != firmware_ids::BIOS {
            return Err(CoreError::InvalidState(format!(
                "unknown GBA firmware slot '{slot_id}'"
            )));
        }
        if data.len() != GBA_BIOS_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "invalid gba-bios size: {} bytes (expected {GBA_BIOS_BYTES})",
                data.len()
            )));
        }
        self.bus.byo_bios = Some(data);
        self.cpu.invalidate_all();
        Ok(())
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // 8 pure guest-only deterministic WMLT sections (excludes DecodedBlockCache & ROM bytes):
        // 1. CPU
        writer.write_section_serde("CPU", 1, &self.cpu)?;

        // 2. RAM (raw 288 KiB: EWRAM + IWRAM)
        let mut ram = Vec::with_capacity(RAM_SECTION_BYTES);
        ram.extend_from_slice(&self.bus.ewram);
        ram.extend_from_slice(&self.bus.iwram);
        writer.write_section_bytes("RAM", 1, &ram)?;

        // 3. PPU_MEM (raw 98 KiB: PAL + VRAM + OAM)
        let mut ppu_mem = Vec::with_capacity(PPU_MEM_SECTION_BYTES);
        ppu_mem.extend_from_slice(&self.bus.ppu.palette);
        ppu_mem.extend_from_slice(&self.bus.ppu.vram);
        ppu_mem.extend_from_slice(&self.bus.ppu.oam);
        writer.write_section_bytes("PPU_MEM", 1, &ppu_mem)?;

        // 4. PPU_REGS
        writer.write_section_serde("PPU_REGS", 1, &self.bus.ppu.regs)?;

        // 5. AUDIO
        writer.write_section_serde("AUDIO", 1, &self.bus.audio)?;

        // 6. BUS
        let bus_snap = self.bus.snapshot_state();
        writer.write_section_serde("BUS", 1, &bus_snap)?;

        // 7. CART_SAVE (ROM stays external; only save RAM + Flash/EEPROM/RTC state persisted)
        let cart_snap: Option<CartridgeState> = self.bus.cart.as_ref().map(GbaCartridge::snapshot);
        writer.write_section_serde("CART_SAVE", 1, &cart_snap)?;

        // 8. SCHEDULER
        let sched = GbaSchedulerState {
            config: self.config,
            frame_number: self.frame_number,
            scanline: self.bus.scanline,
            line_cycle: self.bus.line_cycle,
            in_hblank: self.bus.in_hblank,
            scanline_rendered: self.scanline_rendered,
            frame_complete: self.bus.frame_complete,
            total_cycles: self.bus.total_cycles,
            cpu_cycle_overshoot: self.cpu_cycle_overshoot,
            keyinput: self.bus.keyinput,
            resampler: self.resampler.snapshot(),
            pending_audio_samples: self.bus.audio_samples.clone(),
        };
        writer.write_section_serde("SCHEDULER", 1, &sched)?;

        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Gba, GBA_SCHEMA_VERSION)?;

        // Decode all sections atomically before mutating `self`.
        let cpu: Arm7Tdmi = reader.read_section_exact_version("CPU", 1)?;

        let (ram_ver, ram_bytes) = reader.read_section_bytes("RAM")?;
        if ram_ver != 1 || ram_bytes.len() != RAM_SECTION_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid RAM savestate section (ver={ram_ver}, len={})",
                ram_bytes.len()
            )));
        }

        let (pm_ver, pm_bytes) = reader.read_section_bytes("PPU_MEM")?;
        if pm_ver != 1 || pm_bytes.len() != PPU_MEM_SECTION_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid PPU_MEM savestate section (ver={pm_ver}, len={})",
                pm_bytes.len()
            )));
        }

        let ppu_regs: GbaPpuRegs = reader.read_section_exact_version("PPU_REGS", 1)?;
        let audio: GbaAudio = reader.read_section_exact_version("AUDIO", 1)?;
        let bus_snap: GbaBusStateSnapshot = reader.read_section_exact_version("BUS", 1)?;
        let cart_snap: Option<CartridgeState> =
            reader.read_section_exact_version("CART_SAVE", 1)?;
        let sched: GbaSchedulerState = reader.read_section_exact_version("SCHEDULER", 1)?;

        // Commit state
        self.cpu = cpu;
        self.bus.ewram.copy_from_slice(&ram_bytes[..EWRAM_BYTES]);
        self.bus
            .iwram
            .copy_from_slice(&ram_bytes[EWRAM_BYTES..RAM_SECTION_BYTES]);

        let p_end = PALETTE_RAM_BYTES;
        let v_end = p_end + VRAM_BYTES;
        self.bus.ppu.palette.copy_from_slice(&pm_bytes[..p_end]);
        self.bus.ppu.vram.copy_from_slice(&pm_bytes[p_end..v_end]);
        self.bus
            .ppu
            .oam
            .copy_from_slice(&pm_bytes[v_end..PPU_MEM_SECTION_BYTES]);
        self.bus.ppu.regs = ppu_regs;
        self.bus.audio = audio;
        self.bus.restore_state(bus_snap);

        if let (Some(cart), Some(snap)) = (self.bus.cart.as_mut(), cart_snap) {
            cart.restore(snap);
        }

        self.config = sched.config;
        self.frame_number = sched.frame_number;
        self.bus.scanline = sched.scanline;
        self.bus.line_cycle = sched.line_cycle;
        self.bus.in_hblank = sched.in_hblank;
        self.scanline_rendered = sched.scanline_rendered;
        self.bus.frame_complete = sched.frame_complete;
        self.bus.total_cycles = sched.total_cycles;
        self.cpu_cycle_overshoot = sched.cpu_cycle_overshoot;
        self.bus.keyinput = sched.keyinput;
        self.resampler.restore(&sched.resampler);
        self.bus.audio_samples.clear();
        self.bus
            .audio_samples
            .extend_from_slice(&sched.pending_audio_samples);

        self.cpu.invalidate_all();
        self.bus.fastmem.dirty_bitset_mut().mark_all_dirty();
        self.bus.smc_ewram_mask = 0;
        self.bus.smc_iwram_mask = 0;
        self.bus.smc_full_flush = false;
        self.sync_interrupts_and_halt();

        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.fastmem.dirty_bitset_mut().take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        // 1. Sync CoW ROM compare-replace patches (zero hot-loop cost)
        self.bus.apply_rom_cheats(cheats.entries());

        // 2. Apply active RAM cheats once per frame (Raw & GBA GameShark/AR)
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
                if let Some(expected) = compare {
                    let mut cur = [0u8; 4];
                    if self.read_memory(region_id, addr, &mut cur[..byte_len]) != byte_len
                        || u32::from_le_bytes(cur) != expected
                    {
                        continue;
                    }
                }
                let _ = self.write_memory(region_id, addr, &val_bytes[..byte_len]);
            }
        }
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        let Some(cart) = self.bus.cart.as_mut() else {
            return Ok(());
        };
        if !cart.is_persistent_dirty() {
            return Ok(());
        }
        let bytes = cart.export_save();
        if let Some(store) = self.save_storage.as_mut() {
            if !bytes.is_empty() {
                let mut written = 0usize;
                while written < bytes.len() {
                    let n = store.write_at(written as u64, &bytes[written..])?;
                    if n == 0 {
                        break;
                    }
                    written += n;
                }
                store.flush()?;
            }
        }
        cart.clear_persistent_dirty();
        Ok(())
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.bus
            .cart
            .as_ref()
            .map_or([0u8; 32], GbaCartridge::fingerprint)
    }
}
