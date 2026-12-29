// SPDX-License-Identifier: MIT
//! Clean-room NES (Ricoh 2A03 CPU/APU + 2C02 PPU + 20+ mappers) system engine for wasmulator.
//!
//! Exposes [`NesMachine`] implementing [`wasmulator_core_api::Machine`] and
//! [`wasmulator_core_api::DebugInspector`], plus [`WasmulatorNes`] generated via
//! [`wasmulator_wasm_bridge::export_wasm_machine!`] for `wasm32-unknown-unknown + simd128`.

pub mod apu;
pub mod bus;
pub mod cartridge;
pub mod debug;
pub mod mappers;
pub mod palette;
pub mod ppu;

use wasmulator_core_api::{
    button_bits, BlockStorage, Breakpoint, BreakpointKind, ButtonDescriptor, CheatTable, CoreError,
    CpuTraceRecord, DebugInspector, DebugProbe, DisplayDescriptor, FrameContext, FrameStats,
    InputDeviceKind, InputPortDescriptor, InterlaceField, Machine, MediaSlotDescriptor,
    PixelFormat, ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor,
    SystemId,
};
use wasmulator_cpu_6502::{Bus6502, Cpu6502, Cpu6502Config};

use crate::apu::Apu;
use crate::bus::{InputLatchState, NesBus, NesSchedulerState};
use crate::cartridge::{BatterySaveSlot, CartridgeData};
use crate::mappers::{Cartridge, CartridgeSaveState};
use crate::palette::NesPalette;
use crate::ppu::{Ppu, NES_HEIGHT, NES_WIDTH};

/// Current SaveState schema version for `SystemId::Nes`.
pub const NES_SCHEMA_VERSION: u16 = 1;

static NES_BUTTONS: &[ButtonDescriptor] = &[
    ButtonDescriptor {
        bit: button_bits::UP.trailing_zeros() as u8,
        id: "up",
        label: "D-Pad Up",
    },
    ButtonDescriptor {
        bit: button_bits::DOWN.trailing_zeros() as u8,
        id: "down",
        label: "D-Pad Down",
    },
    ButtonDescriptor {
        bit: button_bits::LEFT.trailing_zeros() as u8,
        id: "left",
        label: "D-Pad Left",
    },
    ButtonDescriptor {
        bit: button_bits::RIGHT.trailing_zeros() as u8,
        id: "right",
        label: "D-Pad Right",
    },
    ButtonDescriptor {
        bit: button_bits::A.trailing_zeros() as u8,
        id: "a",
        label: "A",
    },
    ButtonDescriptor {
        bit: button_bits::B.trailing_zeros() as u8,
        id: "b",
        label: "B",
    },
    ButtonDescriptor {
        bit: button_bits::SELECT.trailing_zeros() as u8,
        id: "select",
        label: "Select",
    },
    ButtonDescriptor {
        bit: button_bits::START.trailing_zeros() as u8,
        id: "start",
        label: "Start",
    },
];

static NES_DISPLAYS: &[DisplayDescriptor] = &[DisplayDescriptor {
    id: 0,
    label: "Main",
    max_width: 256,
    max_height: 240,
    par_num: 8,
    par_den: 7,
    aspect_num: 4,
    aspect_den: 3,
    touch_capable: false,
}];

static NES_INPUT_PORTS: &[InputPortDescriptor] = &[
    InputPortDescriptor {
        port_id: 0,
        label: "Controller 1",
        kind: InputDeviceKind::Gamepad {
            buttons: NES_BUTTONS,
            axes: &[],
        },
        required: true,
    },
    InputPortDescriptor {
        port_id: 1,
        label: "Controller 2",
        kind: InputDeviceKind::Gamepad {
            buttons: NES_BUTTONS,
            axes: &[],
        },
        required: false,
    },
];

static NES_MEDIA_SLOTS: &[MediaSlotDescriptor] = &[
    MediaSlotDescriptor {
        slot_id: 0,
        name: "Cartridge",
        extensions: &["nes"],
        writable: false,
        required: true,
        hot_swappable: true,
    },
    MediaSlotDescriptor {
        slot_id: 1,
        name: "Battery Save",
        extensions: &["sav", "srm"],
        writable: true,
        required: false,
        hot_swappable: false,
    },
];

pub static NES_DESCRIPTOR: SystemDescriptor = SystemDescriptor {
    id: SystemId::Nes,
    display_name: "NES",
    native_fps_num: 39_375_000,
    native_fps_den: 655_171,
    displays: NES_DISPLAYS,
    input_ports: NES_INPUT_PORTS,
    media_slots: NES_MEDIA_SLOTS,
    firmware_slots: &[],
    supports_gpu_3d: false,
    supports_save_state: true,
    default_rewind_stride: 1,
};

/// Hardware region timing selection (`NTSC` 60.0988 Hz or `PAL` 50.0070 Hz).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum NesRegion {
    #[default]
    Ntsc,
    Pal,
}

/// Configuration for constructing a [`NesMachine`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NesConfig {
    pub region: NesRegion,
    /// When `true`, crops top 8 and bottom 8 overscan lines (`256 × 224` output).
    pub overscan_crop: bool,
}

impl Default for NesConfig {
    fn default() -> Self {
        Self {
            region: NesRegion::Ntsc,
            overscan_crop: false,
        }
    }
}

/// Complete NES system engine implementing [`Machine`] and [`DebugInspector`].
pub struct NesMachine {
    pub(crate) config: NesConfig,
    pub(crate) cpu: Cpu6502,
    pub(crate) bus: NesBus,
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for NesMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl NesMachine {
    /// Creates a new NTSC NES machine.
    pub fn new() -> Self {
        Self::with_config(NesConfig::default())
    }

    /// Creates a new NES machine with explicit region / overscan configuration.
    pub fn with_config(config: NesConfig) -> Self {
        Self {
            config,
            cpu: Cpu6502::new(Cpu6502Config::ricoh_2a03()),
            bus: NesBus::new(config.region),
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        }
    }

    #[inline]
    pub fn config(&self) -> NesConfig {
        self.config
    }

    /// Toggles 8px top/bottom overscan crop (`256×224` vs `256×240`).
    #[inline]
    pub fn set_overscan_crop(&mut self, crop: bool) {
        self.config.overscan_crop = crop;
    }

    /// Loads a custom 192-byte or 1536-byte `.pal` palette at runtime, or resets to the built-in
    /// mathematical NTSC YIQ palette if `bytes` is `None`.
    pub fn load_palette(&mut self, bytes: Option<&[u8]>) -> Result<(), CoreError> {
        match bytes {
            None => {
                self.bus.palette = NesPalette::ntsc_mathematical();
                Ok(())
            }
            Some(raw) => {
                let pal = NesPalette::from_pal_bytes(raw).ok_or_else(|| {
                    CoreError::InvalidMedia(String::from(
                        "invalid .pal file size (expected 192 or 1536 bytes)",
                    ))
                })?;
                self.bus.palette = pal;
                Ok(())
            }
        }
    }

    /// Directly mounts a raw `.nes` byte slice (convenience helper for native tests & CLI).
    pub fn load_rom_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let data = CartridgeData::from_ines_bytes(bytes)?;
        let mut cart = Cartridge::from_data(data)?;
        if let Some(slot) = self.bus.battery_slot.as_mut() {
            slot.load_into(&mut cart.prg_ram)?;
        }
        self.bus.cart = Some(cart);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Executes one CPU instruction + any triggered DMA stalls and updates CPU interrupt lines
    /// using exact penultimate-cycle (and 3-cycle branch) polling semantics.
    #[inline(always)]
    fn step_one_cpu_instruction(&mut self) -> u32 {
        let old_nmi_pending = self.cpu.nmi_pending();
        let old_i = self.cpu.get_flag(wasmulator_cpu_6502::flags::I);
        let opcode = self.bus.peek(self.cpu.pc);
        let instr_cycles = u32::from(self.cpu.step(&mut self.bus));

        // Sample 6502 penultimate-cycle interrupt lines from the instruction that just finished
        // BEFORE any OAM/DMC DMA stall (`RDY` halts T0 of the *next* instruction after `STA $4014`
        // has already completed its T2 interrupt poll!).
        let (nmi_sampled, irq_sampled) = if instr_cycles == 3 && (opcode & 0x1F) == 0x10 {
            (self.bus.prev2_nmi_pending, self.bus.prev2_irq_line)
        } else {
            (self.bus.prev_nmi_pending, self.bus.prev_irq_line)
        };

        // Service any OAM DMA ($4014) or APU DMC DMA stalls triggered during this instruction.
        let dma_cycles = self.bus.service_pending_dma();
        if dma_cycles > 0 {
            self.cpu.cycles = self.cpu.cycles.wrapping_add(u64::from(dma_cycles));
        }

        // Real 6502 hardware never polls NMI/IRQ during the T5/T6 vector fetch of BRK/IRQ/NMI;
        // any NMI edge arriving during T4..T6 stays latched in `nmi_edge_latched` so the first
        // instruction of the interrupt handler executes before NMI is serviced.
        let serviced_irq = !old_nmi_pending
            && !old_i
            && self.cpu.get_flag(wasmulator_cpu_6502::flags::I)
            && instr_cycles == 7
            && opcode != 0x00;
        let is_interrupt_seq = old_nmi_pending || serviced_irq || opcode == 0x00;
        if is_interrupt_seq && dma_cycles == 0 {
            self.cpu.set_irq_line(false);
            return instr_cycles;
        }

        if nmi_sampled {
            self.cpu.trigger_nmi();
            self.bus.nmi_edge_latched = false;
            self.bus.prev_nmi_pending = false;
            self.bus.prev2_nmi_pending = false;
        }
        self.cpu.set_irq_line(irq_sampled);

        instr_cycles + dma_cycles
    }

    /// Copies the active PPU framebuffer (full `256×240` or overscan-cropped `256×224`) to `ctx.video`.
    fn present_frame(&self, ctx: &mut FrameContext<'_>) {
        if !ctx.present_video {
            return;
        }
        let (y_start, out_h): (usize, u16) = if self.config.overscan_crop {
            (8, 224)
        } else {
            (0, NES_HEIGHT as u16)
        };
        let w = NES_WIDTH as u16;
        if let Some(mut surface) = ctx.video.surface_mut(0, w, out_h, PixelFormat::Rgba8888) {
            let src = self.bus.ppu.framebuffer();
            let row_bytes = NES_WIDTH * 4;
            if surface.stride_bytes as usize == row_bytes {
                let start = y_start * row_bytes;
                let len = usize::from(out_h) * row_bytes;
                surface.pixels[..len].copy_from_slice(&src[start..start + len]);
            } else {
                for y in 0..usize::from(out_h) {
                    if let Some(dst_row) = surface.row_mut(y as u16) {
                        let s = (y_start + y) * row_bytes;
                        dst_row.copy_from_slice(&src[s..s + row_bytes]);
                    }
                }
            }
        }
        ctx.video.present(
            0,
            w,
            out_h,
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

impl Machine for NesMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        &NES_DESCRIPTOR
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        if hard {
            self.frame_number = 0;
            self.cpu.power_on(&mut self.bus);
        } else {
            self.cpu.reset(&mut self.bus);
        }
        // Catch up any PPU dots elapsed during the 7-cycle reset sequence (21 dots on NTSC -> PPU 0,21!).
        self.bus.catch_up_ppu();
        self.bus.curr_nmi_line = self.bus.ppu.nmi_line;
        self.bus.nmi_edge_latched = false;
        self.bus.prev_nmi_pending = false;
        self.bus.prev2_nmi_pending = false;
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.set_input_frame(ctx.input);
        self.bus.present_video = ctx.present_video;
        self.bus.ppu.frame_complete = false;

        let mut cycles_executed = 0u64;
        let mut instructions_executed = 0u64;
        // Safety cap (~2 frames of CPU cycles) prevents infinite loop if jammed or unmounted.
        let cycle_guard = match self.config.region {
            NesRegion::Ntsc => 60_000u64,
            NesRegion::Pal => 70_000u64,
        };

        while !self.bus.ppu.frame_complete && cycles_executed < cycle_guard {
            let cyc = u64::from(self.step_one_cpu_instruction());
            cycles_executed += cyc;
            instructions_executed += 1;
        }

        // Catch up any trailing PPU dots at frame boundary and present video + resampled 48 kHz audio.
        self.bus.catch_up_ppu();
        self.present_frame(ctx);
        let audio_frames = self.bus.apu.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        let persistent_dirty = self
            .bus
            .cart
            .as_ref()
            .is_some_and(|c| c.header.has_battery && c.prg_ram_dirty);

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
        self.bus.set_input_frame(ctx.input);
        self.bus.present_video = ctx.present_video;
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
            let c = self.step_one_cpu_instruction();
            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);

            if self.bus.ppu.frame_complete {
                self.bus.ppu.frame_complete = false;
                self.bus.catch_up_ppu();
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
        self.bus.present_video = ctx.present_video;

        // Capture pre-execution CPU trace snapshot matching `nestest.log` and `DebugProbe`.
        if let Some(p) = probe {
            let snap = self.cpu.trace_snapshot(&self.bus);
            let mut regs = [0u32; 16];
            regs[0] = u32::from(snap.a);
            regs[1] = u32::from(snap.x);
            regs[2] = u32::from(snap.y);
            regs[3] = u32::from(snap.sp);
            let rec = CpuTraceRecord {
                cpu_id: 0,
                cycle: snap.cycles,
                pc: u32::from(snap.pc),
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

        let cycles = self.step_one_cpu_instruction();
        self.bus.track_mem_access = false;

        let mut frame_completed = false;
        if self.bus.ppu.frame_complete {
            self.bus.ppu.frame_complete = false;
            self.bus.catch_up_ppu();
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
            0 => {
                let data = CartridgeData::from_storage(&mut *storage)?;
                let mut cart = Cartridge::from_data(data)?;
                if let Some(save_slot) = self.bus.battery_slot.as_mut() {
                    save_slot.load_into(&mut cart.prg_ram)?;
                }
                self.bus.cart = Some(cart);
                self.reset(ResetKind::Hard);
                Ok(())
            }
            1 => {
                let mut slot = BatterySaveSlot::new(storage);
                if let Some(cart) = self.bus.cart.as_mut() {
                    slot.load_into(&mut cart.prg_ram)?;
                }
                self.bus.battery_slot = Some(slot);
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            0 => {
                self.flush_persistent_storage()?;
                self.bus.cart = None;
                self.bus.refresh_prg_fastmem();
                self.reset(ResetKind::Hard);
                Ok(())
            }
            1 => {
                self.flush_persistent_storage()?;
                self.bus.battery_slot = None;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // Required sections per docs/systems/nes.md:
        // CPU_6502, PPU, APU, WRAM, MAPPER, SCHEDULER, INPUT_LATCH
        let cpu_bytes = self.cpu.to_bytes();
        writer.write_section_bytes("CPU_6502", 1, &cpu_bytes)?;
        writer.write_section_serde("PPU", 1, &self.bus.ppu)?;
        writer.write_section_serde("APU", 1, &(&self.bus.apu, self.bus.apu.save_snapshot().1))?;
        writer.write_section_bytes("WRAM", 1, &self.bus.wram)?;
        if let Some(cart) = self.bus.cart.as_ref() {
            let cs = cart.save_state();
            writer.write_section_serde("MAPPER", 1, &cs)?;
        } else {
            writer.write_section_bytes("MAPPER", 1, &[])?;
        }
        let sched_state = self.bus.scheduler_state();
        writer.write_section_serde("SCHEDULER", 1, &sched_state)?;
        writer.write_section_serde("INPUT_LATCH", 1, &(self.bus.input, self.frame_number))?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Nes, NES_SCHEMA_VERSION)?;

        let (cpu_ver, cpu_bytes) = reader.read_section_bytes("CPU_6502")?;
        if cpu_ver != 1 || cpu_bytes.len() != 20 {
            return Err(CoreError::InvalidState(String::from(
                "invalid CPU_6502 savestate section",
            )));
        }
        let cpu_arr: [u8; 20] = cpu_bytes.try_into().unwrap();
        self.cpu = Cpu6502::from_bytes(&cpu_arr);

        let ppu: Ppu = reader.read_section_exact_version("PPU", 1)?;
        self.bus.ppu = ppu;

        let (mut apu, resampler_snap): (Apu, wasmulator_runtime_common::DrcResamplerSnapshot) =
            reader.read_section_exact_version("APU", 1)?;
        apu.post_load_init(&resampler_snap);
        self.bus.apu = apu;

        let (wram_ver, wram_bytes) = reader.read_section_bytes("WRAM")?;
        if wram_ver != 1 || wram_bytes.len() != 2048 {
            return Err(CoreError::InvalidState(String::from(
                "invalid WRAM savestate section",
            )));
        }
        self.bus.wram.copy_from_slice(wram_bytes);

        if let Some(cart) = self.bus.cart.as_mut() {
            let cs: CartridgeSaveState = reader.read_section_exact_version("MAPPER", 1)?;
            cart.load_state(cs)?;
        }

        let sched_state: NesSchedulerState = reader.read_section_exact_version("SCHEDULER", 1)?;
        self.bus.restore_scheduler_state(&sched_state);

        let (input_latch, frame_number): (InputLatchState, u64) =
            reader.read_section_exact_version("INPUT_LATCH", 1)?;
        self.bus.input = input_latch;
        self.frame_number = frame_number;

        // Refresh Fastmem mappings + CoW cheat pages + mark dirty pages for Rewind.
        self.bus.refresh_prg_fastmem();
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
        if let (Some(cart), Some(slot)) = (self.bus.cart.as_mut(), self.bus.battery_slot.as_mut()) {
            if cart.header.has_battery && cart.prg_ram_dirty {
                slot.flush_from(&cart.prg_ram)?;
                cart.prg_ram_dirty = false;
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

wasmulator_wasm_bridge::export_wasm_machine!(
    pub struct WasmulatorNes => NesMachine,
    new: NesMachine::new,
    schema_version: NES_SCHEMA_VERSION
);
