// SPDX-License-Identifier: MIT
//! Complete clean-room SNES system engine (`SnesMachine`) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`].
//!
//! - Unifies `Cpu65816`, `SnesBus` (24-bit Fastmem + CoW ROM cheats + Dirty-Page bitset),
//!   scanline `Ppu`, catch-up `SnesApu` (SPC700 + S-DSP + 64 KiB ARAM) -> 16-tap+ SIMD windowed-
//!   Sinc 48 kHz `DrcResampler`, 8-ch DMA/HDMA, 2P Gamepad + SNES Mouse, and all 9 v1 coprocessors.
//! - Implements all 13 mandatory WMLT SaveState sections (`CPU_65816`, `PPU`, `VRAM`, `CGRAM`,
//!   `OAM`, `WRAM`, `DMA_HDMA`, `SPC700`, `SDSP`, `ARAM`, `COPROCESSOR`, `CART_SRAM`, `SCHEDULER`).

use wasmulator_core_api::{
    AudioSink, BlockStorage, Breakpoint, BreakpointKind, CheatKind, CheatTable, CoreError,
    CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats, Machine, ResetKind,
    SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
    CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_65816::{Cpu65816, CPU_65816_STATE_BYTES};
use wasmulator_cpu_spc700::{SDsp, Spc700SectionSnapshot, SDSP_SAMPLE_RATE_HZ};
use wasmulator_runtime_common::{DrcConfig, DrcResampler};
use wasmulator_snes_coproc::{Dsp1Variant, Upd77c25};

use crate::bus::{ActiveCoprocessor, SnesBus, SnesSchedulerState, WRAM_BYTES, WRAM_PAGES};
use crate::cartridge::Cartridge;
use crate::dma::DmaController;
use crate::profile::{
    firmware_ids, media_slots, SnesConfig, SnesRegion, SnesVideoOptions, SNES_DESCRIPTOR,
};

/// Current WMLT SaveState schema version for `SystemId::Snes`.
pub const SNES_SCHEMA_VERSION: u16 = 1;

/// Alias accepted by `mount_firmware` / `clear_firmware` targeting whichever DSP-1..4 chip is active.
pub const FIRMWARE_ALIAS_DSP_LLE: &str = "snes-dsp-lle";

/// Cached optional BYO 8 KiB uPD77C25 firmware images so firmware survives cartridge hot-swaps.
#[derive(Clone, Debug, Default)]
struct DspFirmwareBank {
    dsp1: Option<Vec<u8>>,
    dsp1b: Option<Vec<u8>>,
    dsp2: Option<Vec<u8>>,
    dsp3: Option<Vec<u8>>,
    dsp4: Option<Vec<u8>>,
    generic_lle: Option<Vec<u8>>,
}

/// Zero-allocation wrapper counting stereo output frames emitted by `DrcResampler`.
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

/// Complete SNES system engine implementing [`Machine`] and [`DebugInspector`].
pub struct SnesMachine {
    pub(crate) config: SnesConfig,
    pub(crate) cpu: Cpu65816,
    pub(crate) bus: SnesBus,
    resampler: DrcResampler,
    firmware: DspFirmwareBank,
    sram_storage: Option<Box<dyn BlockStorage>>,
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for SnesMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl SnesMachine {
    /// Creates a new NTSC SNES machine with default configuration.
    pub fn new() -> Self {
        Self::with_config(SnesConfig::default())
    }

    /// Creates a new SNES machine with explicit region, video, and mouse configuration.
    pub fn with_config(config: SnesConfig) -> Self {
        let mut machine = Self {
            config,
            cpu: Cpu65816::new(),
            bus: SnesBus::new(config),
            resampler: DrcResampler::new(DrcConfig::new(
                SDSP_SAMPLE_RATE_HZ as f64,
                CANONICAL_SAMPLE_RATE_HZ as f64,
            )),
            firmware: DspFirmwareBank::default(),
            sram_storage: None,
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    /// Returns the active SNES configuration.
    #[inline]
    pub const fn config(&self) -> SnesConfig {
        self.config
    }

    /// Direct immutable access to the 5A22 65C816 CPU.
    #[inline]
    pub const fn cpu(&self) -> &Cpu65816 {
        &self.cpu
    }

    /// Direct mutable access to the 5A22 65C816 CPU.
    #[inline]
    pub fn cpu_mut(&mut self) -> &mut Cpu65816 {
        &mut self.cpu
    }

    /// Direct immutable access to the 24-bit SNES system bus.
    #[inline]
    pub const fn bus(&self) -> &SnesBus {
        &self.bus
    }

    /// Direct mutable access to the 24-bit SNES system bus.
    #[inline]
    pub fn bus_mut(&mut self) -> &mut SnesBus {
        &mut self.bus
    }

    /// Sets video timing region (`Ntsc` or `Pal`) immediately (disables header auto-override).
    pub fn set_region(&mut self, region: SnesRegion) {
        self.config.region = region;
        self.config.auto_region = false;
        self.bus.set_region(region);
    }

    /// Updates SNES display presentation options (Pseudo-HiRes blending, Bob/Weave deinterlacing).
    pub fn set_video_options(&mut self, options: SnesVideoOptions) {
        self.config.video = options;
        self.bus.video_options = options;
    }

    /// Configures SNES Mouse controller port (`Some(0)` = Port 1, `Some(1)` = Port 2, `None` = auto).
    pub fn set_mouse_port(&mut self, port: Option<u8>) {
        let clamped = port.filter(|&p| p < 2);
        self.config.mouse_port = clamped;
        self.bus.input.set_mouse_port(clamped);
    }

    /// Sets the PPU debug layer visibility mask (`layer_mask::BG1..OBJ`).
    #[inline]
    pub fn set_ppu_layer_mask(&mut self, mask: u8) {
        self.bus.ppu.set_debug_layer_mask(mask);
    }

    /// Returns the active PPU debug layer visibility mask.
    #[inline]
    pub const fn ppu_layer_mask(&self) -> u8 {
        self.bus.ppu.debug_layer_mask()
    }

    /// Convenience helper to load raw `.sfc`/`.smc`/`.fig`/`.swc` cartridge ROM bytes directly.
    pub fn load_rom_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let cart = Cartridge::from_bytes(bytes)?;
        let coproc = ActiveCoprocessor::from_cartridge(&cart)?;
        if self.config.auto_region {
            self.config.region = cart.header.region;
            self.bus.set_region(cart.header.region);
        }
        self.bus.cart = Some(cart);
        self.bus.coproc = coproc;
        self.sync_dsp_firmware();
        self.reset(ResetKind::Hard);

        // Load any pre-mounted battery SRAM storage into the newly mounted cartridge/coprocessor.
        if let Some(store) = self.sram_storage.as_mut() {
            if let Ok(existing) = store.read_all() {
                if !existing.is_empty() {
                    self.load_battery_sram_bytes(&existing);
                }
            }
        }
        Ok(())
    }

    /// Clears a previously mounted optional BYO uPD77C25 DSP firmware slot, reverting the active
    /// DSP-1..4 coprocessor cleanly back to clean-room HLE.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        match slot_id {
            firmware_ids::DSP1 => self.firmware.dsp1 = None,
            firmware_ids::DSP1B => self.firmware.dsp1b = None,
            firmware_ids::DSP2 => self.firmware.dsp2 = None,
            firmware_ids::DSP3 => self.firmware.dsp3 = None,
            firmware_ids::DSP4 => self.firmware.dsp4 = None,
            FIRMWARE_ALIAS_DSP_LLE => self.firmware.generic_lle = None,
            other => {
                return Err(CoreError::InvalidState(format!(
                    "unknown SNES firmware slot '{other}'"
                )));
            }
        }
        self.sync_dsp_firmware();
        Ok(())
    }

    /// Exports raw bytes for a writable media slot (Slot 1 = Battery SRAM / BW-RAM / SuperFX / OBC1).
    pub fn export_media_bytes(&mut self, slot_id: u8) -> Vec<u8> {
        if slot_id != media_slots::BATTERY_SRAM {
            return Vec::new();
        }
        self.read_battery_sram_bytes()
    }

    // ---- Internal Firmware & Battery SRAM Sync ----

    fn sync_dsp_firmware(&mut self) {
        let generic = self.firmware.generic_lle.as_deref();
        match &mut self.bus.coproc {
            ActiveCoprocessor::Dsp1(dsp) => {
                let blob = match dsp.variant() {
                    Dsp1Variant::Dsp1 => self.firmware.dsp1.as_deref().or(generic),
                    Dsp1Variant::Dsp1B => self.firmware.dsp1b.as_deref().or(generic),
                };
                if let Some(rom) = blob {
                    let _ = dsp.attach_firmware(rom);
                } else {
                    dsp.detach_firmware();
                }
            }
            ActiveCoprocessor::Dsp2(dsp) => {
                if let Some(rom) = self.firmware.dsp2.as_deref().or(generic) {
                    let _ = dsp.attach_firmware(rom);
                } else {
                    dsp.detach_firmware();
                }
            }
            ActiveCoprocessor::Dsp3(dsp) => {
                if let Some(rom) = self.firmware.dsp3.as_deref().or(generic) {
                    let _ = dsp.attach_firmware(rom);
                } else {
                    dsp.detach_firmware();
                }
            }
            ActiveCoprocessor::Dsp4(dsp) => {
                if let Some(rom) = self.firmware.dsp4.as_deref().or(generic) {
                    let _ = dsp.attach_firmware(rom);
                } else {
                    dsp.detach_firmware();
                }
            }
            _ => {}
        }
    }

    pub(crate) fn read_battery_sram_bytes(&self) -> Vec<u8> {
        match &self.bus.coproc {
            ActiveCoprocessor::Sa1(sa1) => sa1.bwram().to_vec(),
            ActiveCoprocessor::SuperFx(sfx) => sfx.ram().to_vec(),
            ActiveCoprocessor::Obc1(obc1) => obc1.sram().to_vec(),
            _ => self
                .bus
                .cart
                .as_ref()
                .map_or_else(Vec::new, Cartridge::export_sram),
        }
    }

    pub(crate) fn load_battery_sram_bytes(&mut self, data: &[u8]) {
        match &mut self.bus.coproc {
            ActiveCoprocessor::Sa1(sa1) => sa1.load_bwram(data),
            ActiveCoprocessor::SuperFx(sfx) => {
                let ram = sfx.ram_mut();
                ram.fill(0);
                let n = data.len().min(ram.len());
                ram[..n].copy_from_slice(&data[..n]);
                self.bus.coproc_sram_dirty = false;
            }
            ActiveCoprocessor::Obc1(obc1) => {
                let sram = obc1.sram_mut();
                sram.fill(0);
                let n = data.len().min(sram.len());
                sram[..n].copy_from_slice(&data[..n]);
                self.bus.coproc_sram_dirty = false;
            }
            _ => {
                if let Some(cart) = self.bus.cart.as_mut() {
                    cart.load_sram(data);
                }
            }
        }
        self.bus.fastmem.dirty_bitset_mut().mark_all_dirty();
    }

    fn has_dirty_persistent_storage(&self) -> bool {
        let cart_dirty = self
            .bus
            .cart
            .as_ref()
            .is_some_and(|c| c.header.has_battery && c.sram_dirty());
        let sa1_dirty = matches!(&self.bus.coproc, ActiveCoprocessor::Sa1(s) if s.bwram_dirty());
        let coproc_dirty = self.bus.coproc_sram_dirty
            && self.bus.cart.as_ref().is_some_and(|c| c.header.has_battery);
        cart_dirty || sa1_dirty || coproc_dirty
    }

    fn clear_persistent_dirty_flags(&mut self) {
        if let Some(cart) = self.bus.cart.as_mut() {
            cart.clear_sram_dirty();
        }
        if let ActiveCoprocessor::Sa1(sa1) = &mut self.bus.coproc {
            sa1.clear_bwram_dirty();
        }
        self.bus.coproc_sram_dirty = false;
    }

    // ---- Internal Hot-Loop Execution & Audio/Video Flush ----

    /// Steps one 5A22 65C816 instruction (bus cycles advance master timing inline inside
    /// `SnesBus`) and latches any resulting VBlank NMI / IRQ lines on the instruction boundary.
    #[inline(always)]
    fn step_one_cpu_instruction(&mut self) -> u32 {
        self.bus.step_master_cycles = 0;
        let _cpu_cyc = self.cpu.step(&mut self.bus);
        let dt = if self.bus.step_master_cycles == 0 {
            self.bus.advance_master_cycles(6);
            6
        } else {
            self.bus.step_master_cycles
        };
        if self.bus.take_pending_nmi() {
            self.cpu.nmi();
        }
        self.cpu.set_irq_line(self.bus.irq_asserted());
        dt
    }

    /// Flushes buffered 32 kHz stereo S-DSP samples through the 16-tap+ SIMD Sinc `DrcResampler`.
    fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        self.bus.catch_up_apu();
        let host_rate = f64::from(sink.sample_rate_hz().max(8000));
        self.resampler
            .set_rates(f64::from(SDSP_SAMPLE_RATE_HZ), host_rate);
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

    /// Presents the finished PPU frame, advances frame boundary, and flushes resampled 48 kHz audio.
    fn finalize_completed_frame(&mut self, ctx: &mut FrameContext<'_>) -> u32 {
        self.bus.catch_up_all();
        if ctx.present_video {
            self.bus.ppu.present_to_sink(ctx.video, self.config.video);
        }
        self.bus.finish_frame_boundary();
        let audio_frames = self.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);
        audio_frames
    }

    // ---- Breakpoint Helpers (only active in Tier 2 debug stepping) ----

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let pc24 = self.cpu.pc24();
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
                    && bp.kind == BreakpointKind::Execute
                    && bp.addr == pc24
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
}

impl Machine for SnesMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        &SNES_DESCRIPTOR
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        if hard {
            self.frame_number = 0;
            self.resampler.reset();
            self.cpu.power_on(&mut self.bus);
        } else {
            self.cpu.reset(&mut self.bus);
        }
        // Reset scheduler/clock accumulators advanced by the reset vector fetch itself so
        // frame-0 reset and SaveState determinism invariants remain clean.
        self.bus.master_cycles = 0;
        self.bus.line_cycle = 0;
        self.bus.hdma_init_done = false;
        self.bus.apu_cycle_accum = 0;
        self.bus.coproc_cycle_accum = 0;
        self.bus.step_master_cycles = 0;
        self.cpu.set_irq_line(false);
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.input.update_from_input_frame(ctx.input);
        self.bus.frame_complete = false;

        let mut cycles_executed = 0u64;
        let mut instructions_executed = 0u64;
        let max_frame_cycles = u64::from(self.bus.total_scanlines)
            * u64::from(crate::profile::SNES_MASTER_CYCLES_PER_SCANLINE)
            * 2;

        while !self.bus.frame_complete && cycles_executed < max_frame_cycles {
            let dt = self.step_one_cpu_instruction();
            cycles_executed = cycles_executed.wrapping_add(u64::from(dt));
            instructions_executed = instructions_executed.wrapping_add(1);
        }

        let audio_frames = self.finalize_completed_frame(ctx);

        Ok(FrameStats {
            cycles_executed,
            instructions_executed,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty: self.has_dirty_persistent_storage(),
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.input.update_from_input_frame(ctx.input);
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
            let dt = self.step_one_cpu_instruction();
            cycles = cycles.saturating_add(dt);
            instrs = instrs.saturating_add(1);

            if self.bus.frame_complete {
                let _ = self.finalize_completed_frame(ctx);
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
        self.bus.input.update_from_input_frame(ctx.input);

        if let Some(p) = probe {
            let snap = self.cpu.trace_snapshot(&self.bus);
            let mut regs = [0u32; 16];
            regs[0] = u32::from(snap.a);
            regs[1] = u32::from(snap.x);
            regs[2] = u32::from(snap.y);
            regs[3] = u32::from(snap.s);
            regs[4] = u32::from(snap.d);
            regs[5] = u32::from(snap.pbr);
            regs[6] = u32::from(snap.dbr);
            regs[7] = u32::from(snap.p);
            regs[8] = u32::from(snap.emulation);
            regs[9] = u32::from(snap.waiting);
            regs[10] = u32::from(snap.stopped);
            let rec = CpuTraceRecord {
                cpu_id: 0,
                cycle: self.bus.master_cycles,
                pc: ((u32::from(snap.pbr)) << 16) | u32::from(snap.pc),
                opcode: u32::from(snap.opcode),
                regs,
                flags: u32::from(snap.p),
            };
            p.on_cpu_trace(&rec);
        }

        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;
        self.bus.last_mem_access = None;

        let dt = self.step_one_cpu_instruction();
        self.bus.track_mem_access = false;

        let mut frame_completed = false;
        if self.bus.frame_complete {
            let _ = self.finalize_completed_frame(ctx);
            frame_completed = true;
        }

        let hit_bp = if let Some((addr, _, is_write)) = self.bus.last_mem_access {
            self.check_mem_breakpoint(addr, is_write)
                .or_else(|| self.check_exec_breakpoint())
        } else {
            self.check_exec_breakpoint()
        };

        Ok(StepStats {
            cycles_executed: dt,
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
                let bytes = storage.read_all()?;
                self.load_rom_bytes(&bytes)
            }
            media_slots::BATTERY_SRAM => {
                let bytes = storage.read_all()?;
                if !bytes.is_empty() {
                    self.load_battery_sram_bytes(&bytes);
                }
                self.sram_storage = Some(storage);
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
                self.bus.coproc = ActiveCoprocessor::None;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::BATTERY_SRAM => {
                self.flush_persistent_storage()?;
                self.sram_storage = None;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        let valid_slot = matches!(
            slot_id,
            firmware_ids::DSP1
                | firmware_ids::DSP1B
                | firmware_ids::DSP2
                | firmware_ids::DSP3
                | firmware_ids::DSP4
                | FIRMWARE_ALIAS_DSP_LLE
        );
        if !valid_slot {
            return Err(CoreError::InvalidState(format!(
                "unknown SNES firmware slot '{slot_id}'"
            )));
        }

        // Validate exact 8 KiB uPD77C25 firmware format immediately before storing.
        Upd77c25::from_firmware_bytes(&data).map_err(|e| {
            CoreError::InvalidMedia(format!(
                "invalid uPD77C25 DSP firmware for '{slot_id}': {e:?}"
            ))
        })?;

        match slot_id {
            firmware_ids::DSP1 => self.firmware.dsp1 = Some(data),
            firmware_ids::DSP1B => self.firmware.dsp1b = Some(data),
            firmware_ids::DSP2 => self.firmware.dsp2 = Some(data),
            firmware_ids::DSP3 => self.firmware.dsp3 = Some(data),
            firmware_ids::DSP4 => self.firmware.dsp4 = Some(data),
            FIRMWARE_ALIAS_DSP_LLE => self.firmware.generic_lle = Some(data),
            _ => unreachable!(),
        }
        self.sync_dsp_firmware();
        Ok(())
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // All 13 mandatory WMLT SaveState sections per docs/systems/snes.md:
        // 1. CPU_65816
        let cpu_bytes = self.cpu.to_bytes();
        writer.write_section_bytes("CPU_65816", 1, &cpu_bytes)?;

        // 2..=5. PPU, VRAM, CGRAM, OAM
        self.bus.ppu.save_sections(writer)?;

        // 6. WRAM
        writer.write_section_bytes("WRAM", 1, &self.bus.wram)?;

        // 7. DMA_HDMA
        writer.write_section_serde("DMA_HDMA", 1, &self.bus.dma)?;

        // 8. SPC700
        let spc_snap = self.bus.apu.spc700_snapshot();
        writer.write_section_serde("SPC700", 1, &spc_snap)?;

        // 9. SDSP
        let sdsp_snap = self.bus.apu.sdsp_snapshot();
        writer.write_section_serde("SDSP", 1, &sdsp_snap)?;

        // 10. ARAM
        writer.write_section_bytes("ARAM", 1, self.bus.apu.aram())?;

        // 11. COPROCESSOR
        writer.write_section_serde("COPROCESSOR", 1, &self.bus.coproc)?;

        // 12. CART_SRAM
        let sram_slice = self.bus.cart.as_ref().map_or(&[][..], Cartridge::sram);
        writer.write_section_bytes("CART_SRAM", 1, sram_slice)?;

        // 13. SCHEDULER
        let sched = SnesSchedulerState {
            config: self.config,
            frame_number: self.frame_number,
            master_cycles: self.bus.master_cycles,
            scanline: self.bus.scanline,
            line_cycle: self.bus.line_cycle,
            total_scanlines: self.bus.total_scanlines,
            odd_frame: self.bus.odd_frame,
            dram_refreshed: self.bus.dram_refreshed,
            hdma_init_done: self.bus.hdma_init_done,
            line_rendered: self.bus.line_rendered,
            hdma_step_done: self.bus.hdma_step_done,
            frame_complete: self.bus.frame_complete,
            apu_cycle_accum: self.bus.apu_cycle_accum,
            coproc_cycle_accum: self.bus.coproc_cycle_accum,
            open_bus: self.bus.open_bus,
            wmadd: self.bus.wmadd,
            nmitimen: self.bus.nmitimen,
            wrio: self.bus.wrio,
            wrmpya: self.bus.wrmpya,
            wrdiv: self.bus.wrdiv,
            rddiv: self.bus.rddiv,
            rdmpy: self.bus.rdmpy,
            htime: self.bus.htime,
            vtime: self.bus.vtime,
            memsel: self.bus.memsel,
            rdnmi: self.bus.rdnmi,
            timeup: self.bus.timeup,
            auto_joy_busy_cycles: self.bus.auto_joy_busy_cycles,
            pending_nmi: self.bus.pending_nmi,
            input: self.bus.input,
            resampler: self.resampler.snapshot(),
            pending_audio_samples: self.bus.audio_samples.clone(),
        };
        writer.write_section_serde("SCHEDULER", 1, &sched)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Snes, SNES_SCHEMA_VERSION)?;

        // 1. CPU_65816
        let (cpu_ver, cpu_bytes) = reader.read_section_bytes("CPU_65816")?;
        if cpu_ver != 1 || cpu_bytes.len() != CPU_65816_STATE_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid CPU_65816 savestate section",
            )));
        }
        let cpu_arr: [u8; CPU_65816_STATE_BYTES] = cpu_bytes.try_into().unwrap();
        self.cpu = Cpu65816::from_bytes(&cpu_arr);

        // 2..=5. PPU, VRAM, CGRAM, OAM
        self.bus.ppu.load_sections(reader)?;

        // 6. WRAM
        let (wram_ver, wram_bytes) = reader.read_section_bytes("WRAM")?;
        if wram_ver != 1 || wram_bytes.len() != WRAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid WRAM savestate section (ver={wram_ver}, len={})",
                wram_bytes.len()
            )));
        }
        self.bus.wram.copy_from_slice(wram_bytes);

        // 7. DMA_HDMA
        let dma: DmaController = reader.read_section_exact_version("DMA_HDMA", 1)?;
        self.bus.dma = dma;

        // 8. SPC700
        let spc_snap: Spc700SectionSnapshot = reader.read_section_exact_version("SPC700", 1)?;
        self.bus.apu.restore_spc700_snapshot(spc_snap);

        // 9. SDSP
        let sdsp: SDsp = reader.read_section_exact_version("SDSP", 1)?;
        self.bus.apu.restore_sdsp_snapshot(sdsp);

        // 10. ARAM
        let (aram_ver, aram_bytes) = reader.read_section_bytes("ARAM")?;
        if aram_ver != 1 || aram_bytes.len() != 65_536 {
            return Err(CoreError::InvalidState(format!(
                "invalid ARAM savestate section (ver={aram_ver}, len={})",
                aram_bytes.len()
            )));
        }
        self.bus.apu.aram_mut().copy_from_slice(aram_bytes);

        // 11. COPROCESSOR
        let coproc: ActiveCoprocessor = reader.read_section_exact_version("COPROCESSOR", 1)?;
        self.bus.coproc = coproc;

        // 12. CART_SRAM
        let (sram_ver, sram_bytes) = reader.read_section_bytes("CART_SRAM")?;
        if sram_ver != 1 {
            return Err(CoreError::InvalidState(format!(
                "invalid CART_SRAM savestate section version {sram_ver}"
            )));
        }
        if let Some(cart) = self.bus.cart.as_mut() {
            if !sram_bytes.is_empty() && !cart.sram().is_empty() {
                cart.load_sram(sram_bytes);
            }
        }

        // 13. SCHEDULER
        let sched: SnesSchedulerState = reader.read_section_exact_version("SCHEDULER", 1)?;
        self.config = sched.config;
        self.frame_number = sched.frame_number;
        self.bus.region = sched.config.region;
        self.bus.video_options = sched.config.video;
        self.bus.master_cycles = sched.master_cycles;
        self.bus.scanline = sched.scanline;
        self.bus.line_cycle = sched.line_cycle;
        self.bus.total_scanlines = sched.total_scanlines;
        self.bus.odd_frame = sched.odd_frame;
        self.bus.dram_refreshed = sched.dram_refreshed;
        self.bus.hdma_init_done = sched.hdma_init_done;
        self.bus.line_rendered = sched.line_rendered;
        self.bus.hdma_step_done = sched.hdma_step_done;
        self.bus.frame_complete = sched.frame_complete;
        self.bus.apu_cycle_accum = sched.apu_cycle_accum;
        self.bus.coproc_cycle_accum = sched.coproc_cycle_accum;
        self.bus.open_bus = sched.open_bus;
        self.bus.wmadd = sched.wmadd;
        self.bus.nmitimen = sched.nmitimen;
        self.bus.wrio = sched.wrio;
        self.bus.wrmpya = sched.wrmpya;
        self.bus.wrdiv = sched.wrdiv;
        self.bus.rddiv = sched.rddiv;
        self.bus.rdmpy = sched.rdmpy;
        self.bus.htime = sched.htime;
        self.bus.vtime = sched.vtime;
        self.bus.memsel = sched.memsel;
        self.bus.rdnmi = sched.rdnmi;
        self.bus.timeup = sched.timeup;
        self.bus.auto_joy_busy_cycles = sched.auto_joy_busy_cycles;
        self.bus.pending_nmi = sched.pending_nmi;
        self.bus.input = sched.input;
        self.resampler.restore(&sched.resampler);
        self.bus.audio_samples.clear();
        let copy_len = sched
            .pending_audio_samples
            .len()
            .min(self.bus.audio_samples.capacity());
        self.bus
            .audio_samples
            .extend_from_slice(&sched.pending_audio_samples[..copy_len]);

        self.bus.rebuild_fastmem();
        self.bus.fastmem.dirty_bitset_mut().mark_all_dirty();
        self.cpu.set_irq_line(self.bus.irq_asserted());
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.fastmem.dirty_bitset_mut().take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        // 1. Copy-on-Write ROM cheat pages (SNES Game Genie) — O(1) no-op unless table changed.
        self.bus.sync_rom_cheats(cheats);

        // 2. Per-frame RAM freeze & Pro Action Replay writes.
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
                    let target = addr.wrapping_add(i as u32);
                    match region_id {
                        0 => {
                            // WRAM (Raw offset 0..0x1FFFF OR 24-bit PAR $7E..$7F / low mirror $00..$3F:$0000..$1FFF)
                            let wram_off = if (0x7E_0000..=0x7F_FFFF).contains(&target) {
                                Some((target - 0x7E_0000) as usize)
                            } else if target < WRAM_BYTES as u32 {
                                Some(target as usize)
                            } else if ((target >> 16) & 0x7F) <= 0x3F && (target & 0xFFFF) < 0x2000
                            {
                                Some((target & 0x1FFF) as usize)
                            } else {
                                None
                            };
                            if let Some(off) = wram_off {
                                if let Some(cb) = cmp_bytes {
                                    if self.bus.wram[off] != cb[i] {
                                        continue;
                                    }
                                }
                                self.bus.wram[off] = val_bytes[i];
                                self.bus.fastmem.dirty_bitset_mut().mark_dirty(off >> 12);
                            } else {
                                // PAR targeting SRAM ($70..$7D) or SA-1 BW-RAM ($40..$43)
                                let bank = ((target >> 16) & 0xFF) as u8;
                                if (0x70..=0x7D).contains(&bank) || (0x40..=0x43).contains(&bank) {
                                    if let Some(cb) = cmp_bytes {
                                        if self.bus.peek_24(target) != cb[i] {
                                            continue;
                                        }
                                    }
                                    self.bus.write_bus_ram_no_clock(target, val_bytes[i]);
                                }
                            }
                        }
                        1..=6 => {
                            if let Some(cb) = cmp_bytes {
                                let mut cur = [0u8; 1];
                                if self.read_memory(region_id, target, &mut cur) != 1
                                    || cur[0] != cb[i]
                                {
                                    continue;
                                }
                            }
                            let _ = self.write_memory(region_id, target, &[val_bytes[i]]);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if !self.has_dirty_persistent_storage() {
            return Ok(());
        }
        let bytes = self.read_battery_sram_bytes();
        if let Some(store) = self.sram_storage.as_mut() {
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
        self.clear_persistent_dirty_flags();
        // Ensure dirty SRAM bits clear only via take_dirty_pages (leave dirty bitset intact for Rewind).
        let _ = WRAM_PAGES;
        Ok(())
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.bus
            .cart
            .as_ref()
            .map_or([0u8; 32], Cartridge::fingerprint)
    }
}
