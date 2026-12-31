// SPDX-License-Identifier: MIT
//! Complete SNK Neo Geo Pocket / Color system engine ([`NgpMachine`]) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`]:
//! - Dual-CPU exact scanline scheduling: Toshiba TLCS-900/H (`6.144 MHz`) + Zilog Z80A (`3.072 MHz`)
//! - Exact K1GE/K2GE `199 × 515 = 102_485` master clocks/frame (`≈ 59.9502 Hz`), HBlank `TI0`
//!   MicroDMA (`cpu.pulse_hblank(&mut bus)`), VBlank `INT4` at scanline `152`
//! - Toshiba T6W28 stereo PSG + Dual 8-bit PCM DACs (`$A2`/`$A3`) into 48 kHz `DrcResampler`
//! - Clean-Room HLE BIOS + optional local BYO `ngp-bios` (`64 KiB`)
//! - Compact guest-only `WMLT` TLV SaveState (`NGP_SCHEMA_VERSION = 1`, zero ROM bytes!),
//!   stride-1 4 KiB Dirty-Page Rewind, `NgpCheatDecoder` RAM + ROM cheats, and sparse Flash saves.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatKind, CheatTable, CheatWidth, CoreError,
    CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats, InterlaceField, Machine,
    PixelFormat, ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor,
    SystemId,
};
use wasmulator_cpu_tlcs900h::{CpuTlcs900h, IrqSource, Tlcs900hBus, Tlcs900hSnapshot, ADDR_MASK};
use wasmulator_cpu_z80::{CpuZ80, CPU_Z80_STATE_BYTES};
use wasmulator_runtime::{NGP_CHEAT_REGION_MAIN_RAM, NGP_CHEAT_REGION_Z80_RAM};

use crate::audio::NgpAudioSaveState;
use crate::bus::{NgpBus, Z80BusView, COM_LOOPBACK_CAPACITY};
use crate::flash::{NgpCartridge, NgpFlashSaveState};
use crate::hle_bios::{bios_ram, boot_hle_bios, handle_hle_trap};
use crate::ppu::NgpPpuSaveState;
use crate::profile::{
    firmware_ids, media_slots, ngp_button_bits, NgpBiosMode, NgpConfig, NgpEffectiveModel,
    NgpLanguage, NgpModel, NgpMonoPalette, NGP_ACTIVE_CLOCKS_PER_LINE, NGP_ACTIVE_LINES,
    NGP_BIOS_BYTES, NGP_CLOCKS_PER_FRAME, NGP_CLOCKS_PER_LINE, NGP_DESCRIPTOR, NGP_DISPLAY_HEIGHT,
    NGP_DISPLAY_WIDTH, NGP_LINES_PER_FRAME, NGP_MAIN_RAM_BYTES, NGP_Z80_RAM_BYTES,
};
use crate::rtc::NgpRtc;
use crate::smoke_rom::build_synthetic_smoke_rom;

/// Current `WMLT` SaveState schema version for `SystemId::Ngp` (`21`).
pub const NGP_SCHEMA_VERSION: u16 = 1;

/// Guest-only scheduler & bus latch metadata section (`"META"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct NgpMetaSaveState {
    frame_number: u64,
    config: NgpConfig,
    current_line: u16,
    line_clocks: u32,
    hblank_done_for_line: bool,
    tlcs_cycle_debt: i32,
    z80_clock_accum: u32,
    input_bits: u8,
    io_regs: Vec<u8>,
    sound_enable_latch: u8,
    z80_enable_latch: u8,
    z80_enabled: bool,
    z80_reset_pending: bool,
    z80_nmi_pending: bool,
    z80_irq_to_tlcs: bool,
    comm_byte: u8,
    hle_trap_pending: u8,
    shutdown_requested: bool,
    clock_gear_speedup: u8,
    com_buf: Vec<u8>,
    com_head: u16,
    com_len: u16,
}

/// Complete SNK Neo Geo Pocket / Color system engine implementing [`Machine`] & [`DebugInspector`].
pub struct NgpMachine {
    pub(crate) cpu: CpuTlcs900h,
    pub(crate) z80: CpuZ80,
    pub(crate) bus: NgpBus,
    pub(crate) frame_number: u64,
    pub(crate) current_line: u16,
    pub(crate) line_clocks: u32,
    hblank_done_for_line: bool,
    /// Signed TLCS-900/H master-clock overshoot carry across scanline/HBlank slices.
    pub(crate) tlcs_cycle_debt: i32,
    /// Sub-cycle accumulator for Z80A (`1` Z80 clock per `2` master clocks).
    pub(crate) z80_clock_accum: u32,
    active_cheats: CheatTable,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for NgpMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl NgpMachine {
    /// Constructs a new SNK Neo Geo Pocket / Color machine pre-loaded with the built-in
    /// clean-room synthetic TLCS-900/H + Z80A smoke ROM until user media is mounted in slot 0.
    pub fn new() -> Self {
        Self::with_config(NgpConfig::default())
    }

    /// Constructs a new machine with explicit [`NgpConfig`] pre-loaded with the synthetic smoke ROM.
    pub fn with_config(config: NgpConfig) -> Self {
        let mut machine = Self::new_empty(config);
        let _ = machine.load_cartridge_bytes(build_synthetic_smoke_rom());
        machine
    }

    /// Constructs a new machine with no cartridge mounted yet.
    pub fn new_empty(config: NgpConfig) -> Self {
        let mut machine = Self {
            cpu: CpuTlcs900h::new(),
            z80: CpuZ80::new(),
            bus: NgpBus::new(config),
            frame_number: 0,
            current_line: 0,
            line_clocks: 0,
            hblank_done_for_line: false,
            tlcs_cycle_debt: 0,
            z80_clock_accum: 0,
            active_cheats: CheatTable::new(),
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    // ---- Accessors & Runtime Configuration ----

    #[inline]
    pub const fn config(&self) -> NgpConfig {
        self.bus.config
    }

    #[inline]
    pub const fn effective_model(&self) -> NgpEffectiveModel {
        self.bus.effective_model()
    }

    #[inline]
    pub const fn hle_active(&self) -> bool {
        self.bus.hle_active()
    }

    #[inline]
    pub const fn cpu(&self) -> &CpuTlcs900h {
        &self.cpu
    }

    #[inline]
    pub fn cpu_mut(&mut self) -> &mut CpuTlcs900h {
        &mut self.cpu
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
    pub const fn bus(&self) -> &NgpBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut NgpBus {
        &mut self.bus
    }

    /// Invokes a Clean-Room HLE BIOS system vector (`0..=22`) directly against `self.cpu` and `self.bus`.
    pub fn dispatch_hle_vector(&mut self, vec_num: u8) {
        crate::hle_bios::dispatch_vector(&mut self.cpu, &mut self.bus, vec_num);
    }

    /// Selects hardware model (`Auto`/`Mono`/`Color`). Returns `true` if effective hardware changed.
    pub fn set_model(&mut self, model: NgpModel) -> bool {
        if self.bus.config.model == model {
            return false;
        }
        self.bus.config.model = model;
        self.reset(ResetKind::Hard);
        true
    }

    /// Selects BIOS language (`En`/`Jp`). Returns `true` if changed.
    pub fn set_language(&mut self, language: NgpLanguage) -> bool {
        if self.bus.config.language == language {
            return false;
        }
        self.bus.config.language = language;
        self.reset(ResetKind::Hard);
        true
    }

    /// Updates reflective TFT LCD color correction and K1GE monochrome palette preset (live, no reset).
    pub fn set_video_options(&mut self, lcd_color_correction: bool, mono_palette: NgpMonoPalette) {
        self.bus.config.lcd_color_correction = lcd_color_correction;
        self.bus.config.mono_palette = mono_palette;
        self.bus.ppu.lcd_color_correction = lcd_color_correction;
        self.bus.ppu.mono_palette = mono_palette;
    }

    /// Returns JSON video/runtime options consumed by Web/CLI tooling.
    pub fn video_options_json(&self) -> String {
        self.bus.config.video_options_json()
    }

    /// Selects BIOS execution mode (`Auto`/`Hle`/`Bios`). Returns `true` if changed.
    pub fn set_bios_mode(&mut self, bios_mode: NgpBiosMode) -> bool {
        if self.bus.config.bios_mode == bios_mode {
            return false;
        }
        self.bus.config.bios_mode = bios_mode;
        self.reset(ResetKind::Hard);
        true
    }

    /// Applies an entire [`NgpConfig`] atomically. Returns `true` if hardware-resetting fields
    /// (`model`, `language`, or `bios_mode`) changed.
    pub fn set_config(&mut self, next: NgpConfig) -> bool {
        let prev = self.bus.config;
        let hw_changed = prev.model != next.model
            || prev.language != next.language
            || prev.bios_mode != next.bios_mode;
        self.bus.config = next;
        self.bus.ppu.lcd_color_correction = next.lcd_color_correction;
        self.bus.ppu.mono_palette = next.mono_palette;
        if hw_changed {
            self.reset(ResetKind::Hard);
        }
        hw_changed
    }

    /// Unmounts optional local BYO `"ngp-bios"` and reverts seamlessly to Clean-Room HLE BIOS.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id != firmware_ids::NGP_BIOS {
            return Err(CoreError::InvalidState(format!(
                "unknown NGP firmware slot '{slot_id}'"
            )));
        }
        self.bus.byo_bios = None;
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Exports sparse modified Flash bytes (`NGF1` container) for writable Slot 1 (`FLASH`).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::FLASH => self.bus.cart.export_sparse_flash(),
            _ => Vec::new(),
        }
    }

    /// Ergonomic helper to load `.ngp`/`.ngc`/`.npc` cartridge bytes directly into Slot 0.
    pub fn load_cartridge_bytes(&mut self, bytes: Vec<u8>) -> Result<(), CoreError> {
        let cart = NgpCartridge::from_bytes(bytes)?;
        self.bus.cart = cart;
        self.bus.cart.sync_rom_cheats(self.active_cheats.entries());
        self.reset(ResetKind::Hard);
        Ok(())
    }

    // ---- Dual-CPU + Peripheral Synchronization ----

    #[inline]
    fn service_pending_bus_signals(&mut self) {
        if self.bus.hle_trap_pending != 0 {
            let swi_num = self.bus.hle_trap_pending;
            self.bus.hle_trap_pending = 0;
            handle_hle_trap(&mut self.cpu, &mut self.bus, swi_num);
        }
        if self.bus.z80_reset_pending {
            self.bus.z80_reset_pending = false;
            self.z80.reset();
            self.z80.set_int_line(false);
            self.z80.set_nmi_line(false);
        }
        if self.bus.z80_nmi_pending {
            self.bus.z80_nmi_pending = false;
            if self.bus.z80_enabled {
                self.z80.trigger_nmi();
            }
        }
        if self.bus.z80_irq_to_tlcs {
            self.bus.z80_irq_to_tlcs = false;
            self.cpu.request_irq(IrqSource::Int5);
        }
        if self.bus.watchdog_reset_pending {
            self.bus.watchdog_reset_pending = false;
            self.reset(ResetKind::Soft);
        }
    }

    #[inline]
    const fn has_pending_bus_signals(&self) -> bool {
        self.bus.hle_trap_pending != 0
            || self.bus.z80_reset_pending
            || self.bus.z80_nmi_pending
            || self.bus.z80_irq_to_tlcs
            || self.bus.watchdog_reset_pending
    }

    /// Advances Z80A (`3.072 MHz`), T6W28 + Dual PCM DACs (`96 kHz`), and RTC for `master_clocks`.
    #[inline]
    fn advance_peripherals(&mut self, master_clocks: u32) {
        if master_clocks == 0 {
            return;
        }
        // Advance RTC (`6.144 MHz`) and raise `INT0` on alarm match
        if self.bus.rtc.tick(master_clocks) {
            self.cpu.request_irq(IrqSource::Int0);
        }

        // Advance Z80A @ `3.072 MHz` (`master_clocks / 2`) when enabled via `$B9 == 0x55`
        if self.bus.z80_enabled {
            let total = self.z80_clock_accum.saturating_add(master_clocks);
            let z_clocks = total >> 1;
            self.z80_clock_accum = total & 1;
            if z_clocks > 0 {
                if self.z80.is_halted()
                    && !self.z80.nmi_pending()
                    && !self.z80.int_line()
                    && !self.bus.track_mem_access
                {
                    // Bit-exact O(1) fast-forward of halted Z80A NOP refresh cycles (`4` T-states each):
                    // `Z80BusView` has 0 M1 wait states and side-effect-free memory reads.
                    let steps = z_clocks.div_ceil(4);
                    self.z80.ei_delay = false;
                    self.z80.q = 0;
                    self.z80.q_modified = false;
                    self.z80.p_flag = false;
                    self.z80.r = (self.z80.r & 0x80)
                        | (self.z80.r.wrapping_add((steps & 0x7F) as u8) & 0x7F);
                    self.z80.cycles = self.z80.cycles.wrapping_add(u64::from(steps) * 4);
                } else {
                    let mut zbus = Z80BusView { bus: &mut self.bus };
                    let _ = self.z80.run_cycles(&mut zbus, z_clocks);
                    if self.bus.z80_irq_to_tlcs {
                        self.bus.z80_irq_to_tlcs = false;
                        self.cpu.request_irq(IrqSource::Int5);
                    }
                }
            }
        } else {
            self.z80_clock_accum = 0;
        }

        // Advance T6W28 stereo PSG + Dual 8-bit PCM DACs
        self.bus.audio.tick(master_clocks);
    }

    /// Runs the TLCS-900/H + Z80A + Audio + RTC for `budget` master clocks in the hot frame loop.
    #[inline]
    fn run_master_slice(&mut self, budget: u32, instructions: &mut u64) {
        let mut remaining = (budget as i32) - self.tlcs_cycle_debt;
        while remaining > 0 {
            if self.cpu.halted && !self.has_pending_bus_signals() {
                let (fast_clocks, fast_steps) = self
                    .cpu
                    .fast_forward_halted(&mut self.bus, remaining as u32);
                if fast_clocks > 0 {
                    *instructions = instructions.saturating_add(u64::from(fast_steps));
                    if self.bus.watchdog_reset_pending {
                        self.service_pending_bus_signals();
                    }
                    remaining -= fast_clocks as i32;
                    continue;
                }
            }
            let c = self.cpu.step(&mut self.bus);
            *instructions = instructions.saturating_add(1);
            if self.has_pending_bus_signals() {
                self.service_pending_bus_signals();
            }
            remaining -= c as i32;
        }
        self.tlcs_cycle_debt = -remaining;
        self.advance_peripherals(budget);
    }

    /// Mirrors active-HIGH 1P button state (`$B0`) into BIOS RAM `$6F82` (`CONTROLLER_STATUS`)
    /// when Clean-Room HLE BIOS is active, marking the containing 4 KiB page dirty only on change.
    #[inline]
    fn sync_hle_controller_mirror(&mut self) {
        if self.bus.hle_active() {
            let off = (bios_ram::CONTROLLER_STATUS - 0x0000_4000) as usize;
            let bits = self.bus.input_bits & 0x7F;
            if self.bus.main_ram[off] != bits {
                self.bus.main_ram[off] = bits;
                self.bus.dirty_pages.mark_dirty(off >> 12);
            }
        }
    }

    /// Advances scanline/frame state machine by `clocks` (used by Tier 2 debug stepping).
    fn advance_debug_clocks(&mut self, clocks: u32, ctx: &mut FrameContext<'_>) -> bool {
        let mut completed_frame = false;
        self.advance_peripherals(clocks);
        let mut rem = clocks;
        while rem > 0 {
            if self.current_line < NGP_ACTIVE_LINES && !self.hblank_done_for_line {
                let to_hblank = NGP_ACTIVE_CLOCKS_PER_LINE.saturating_sub(self.line_clocks);
                if rem >= to_hblank {
                    rem -= to_hblank;
                    self.line_clocks = NGP_ACTIVE_CLOCKS_PER_LINE;
                    self.bus.ppu.set_line_clocks(self.line_clocks);
                    if ctx.present_video {
                        self.bus.ppu.render_scanline(self.current_line);
                    }
                    self.hblank_done_for_line = true;
                    if self.bus.ppu.hblank_irq_enabled() {
                        let dma_clocks = self.cpu.pulse_hblank(&mut self.bus);
                        self.tlcs_cycle_debt += dma_clocks as i32;
                    }
                    continue;
                } else {
                    self.line_clocks += rem;
                    self.bus.ppu.set_line_clocks(self.line_clocks);
                    break;
                }
            }

            let to_eol = NGP_CLOCKS_PER_LINE.saturating_sub(self.line_clocks);
            if rem >= to_eol {
                rem -= to_eol;
                self.line_clocks = 0;
                self.hblank_done_for_line = false;
                self.current_line += 1;
                if self.current_line == NGP_ACTIVE_LINES {
                    self.bus.ppu.enter_vblank();
                    if self.bus.ppu.vblank_irq_enabled() {
                        self.cpu.request_irq(IrqSource::Int4);
                    }
                } else if self.current_line >= NGP_LINES_PER_FRAME {
                    self.current_line = 0;
                    self.frame_number = self.frame_number.saturating_add(1);
                    self.bus.ppu.begin_frame();
                    completed_frame = true;
                    if ctx.present_video {
                        self.present_framebuffer(ctx);
                    }
                } else {
                    self.bus.ppu.set_scanline(self.current_line);
                }
            } else {
                self.line_clocks += rem;
                self.bus.ppu.set_line_clocks(self.line_clocks);
                break;
            }
        }
        completed_frame
    }

    fn present_framebuffer(&self, ctx: &mut FrameContext<'_>) {
        if let Some(mut surf) = ctx.video.surface_mut(
            0,
            NGP_DISPLAY_WIDTH,
            NGP_DISPLAY_HEIGHT,
            PixelFormat::Rgba8888,
        ) {
            let row_bytes = (NGP_DISPLAY_WIDTH as usize) * 4;
            for y in 0..NGP_DISPLAY_HEIGHT {
                if let Some(dst) = surf.row_mut(y) {
                    let src_off = (y as usize) * row_bytes;
                    dst.copy_from_slice(&self.bus.ppu.framebuffer[src_off..src_off + row_bytes]);
                }
            }
        }
        ctx.video.present(
            0,
            NGP_DISPLAY_WIDTH,
            NGP_DISPLAY_HEIGHT,
            PixelFormat::Rgba8888,
            InterlaceField::Progressive,
        );
    }

    fn apply_active_ram_cheats(&mut self) {
        for entry in self.active_cheats.entries() {
            if !entry.enabled {
                continue;
            }
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            {
                let (slice, is_main): (&mut [u8], bool) = match region_id {
                    NGP_CHEAT_REGION_MAIN_RAM => (&mut self.bus.main_ram, true),
                    NGP_CHEAT_REGION_Z80_RAM => (&mut self.bus.z80_ram, false),
                    _ => continue,
                };
                let off = addr as usize;
                let byte_len = match width {
                    CheatWidth::U8 => 1,
                    CheatWidth::U16 => 2,
                    CheatWidth::U32 => 4,
                };
                if off + byte_len > slice.len() {
                    continue;
                }
                if let Some(cmp) = compare {
                    let cur = match width {
                        CheatWidth::U8 => u32::from(slice[off]),
                        CheatWidth::U16 => {
                            u32::from(u16::from_le_bytes([slice[off], slice[off + 1]]))
                        }
                        CheatWidth::U32 => u32::from_le_bytes([
                            slice[off],
                            slice[off + 1],
                            slice[off + 2],
                            slice[off + 3],
                        ]),
                    };
                    if cur != cmp {
                        continue;
                    }
                }
                match width {
                    CheatWidth::U8 => slice[off] = value as u8,
                    CheatWidth::U16 => {
                        slice[off..off + 2].copy_from_slice(&(value as u16).to_le_bytes())
                    }
                    CheatWidth::U32 => slice[off..off + 4].copy_from_slice(&value.to_le_bytes()),
                }
                if is_main {
                    self.bus.dirty_pages.mark_dirty(off >> 12);
                    if (off + byte_len - 1) >> 12 != off >> 12 {
                        self.bus.dirty_pages.mark_dirty((off + byte_len - 1) >> 12);
                    }
                }
            }
        }
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let tlcs_pc = self.cpu.pc() & ADDR_MASK;
        let z80_pc = u32::from(self.z80.pc);
        for bp in &self.breakpoints {
            if !bp.enabled || bp.kind != BreakpointKind::Execute {
                continue;
            }
            if bp.cpu_id == 0 && bp.addr == tlcs_pc {
                return Some(bp.id);
            }
            if bp.cpu_id == 1 && self.bus.z80_enabled && bp.addr == z80_pc {
                return Some(bp.id);
            }
        }
        None
    }

    fn check_mem_breakpoint(&self, cpu_id: u8, addr: u32, is_write: bool) -> Option<u32> {
        for bp in &self.breakpoints {
            if !bp.enabled || bp.cpu_id != cpu_id || bp.addr != addr {
                continue;
            }
            let matched = match bp.kind {
                BreakpointKind::Read => !is_write,
                BreakpointKind::Write => is_write,
                BreakpointKind::ReadWrite => true,
                BreakpointKind::Execute => false,
            };
            if matched {
                return Some(bp.id);
            }
        }
        None
    }
}

impl Machine for NgpMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        &NGP_DESCRIPTOR
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset_hardware(hard);
        self.z80.power_on();
        self.frame_number = 0;
        self.current_line = 0;
        self.line_clocks = 0;
        self.hblank_done_for_line = false;
        self.tlcs_cycle_debt = 0;
        self.z80_clock_accum = 0;

        if self.bus.hle_active() {
            boot_hle_bios(&mut self.cpu, &mut self.bus);
        } else {
            self.cpu.reset(&mut self.bus);
            self.cpu.set_internal_sfr_decode(true);
        }
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.input_bits = (ctx.input.pad_buttons[0] & ngp_button_bits::MASK) as u8;
        self.sync_hle_controller_mirror();
        self.apply_active_ram_cheats();

        let mut instructions = 0u64;
        let mut total_clocks = 0u64;

        // If mid-frame from debug stepping, finish remaining lines cleanly; otherwise full 199 lines.
        let start_line = self.current_line;
        for line in start_line..NGP_LINES_PER_FRAME {
            self.current_line = line;
            if line == 0 && self.line_clocks == 0 {
                self.bus.ppu.begin_frame();
            } else if line == NGP_ACTIVE_LINES && self.line_clocks == 0 {
                self.bus.ppu.enter_vblank();
                self.sync_hle_controller_mirror();
                if self.bus.ppu.vblank_irq_enabled() {
                    self.cpu.request_irq(IrqSource::Int4);
                }
            } else {
                self.bus.ppu.set_scanline(line);
            }

            if line < NGP_ACTIVE_LINES {
                if !self.hblank_done_for_line {
                    let active_budget = NGP_ACTIVE_CLOCKS_PER_LINE.saturating_sub(self.line_clocks);
                    self.bus.ppu.set_line_clocks(self.line_clocks);
                    self.run_master_slice(active_budget, &mut instructions);
                    total_clocks += u64::from(active_budget);
                    self.line_clocks = NGP_ACTIVE_CLOCKS_PER_LINE;
                    self.bus.ppu.set_line_clocks(self.line_clocks);

                    if ctx.present_video {
                        self.bus.ppu.render_scanline(line);
                    }
                    self.hblank_done_for_line = true;

                    // Pulse HBlank TI0 and immediately execute any bound MicroDMA transfers!
                    if self.bus.ppu.hblank_irq_enabled() {
                        let dma_clocks = self.cpu.pulse_hblank(&mut self.bus);
                        self.tlcs_cycle_debt += dma_clocks as i32;
                    }
                }
                let hblank_budget = NGP_CLOCKS_PER_LINE.saturating_sub(self.line_clocks);
                self.run_master_slice(hblank_budget, &mut instructions);
                total_clocks += u64::from(hblank_budget);
            } else {
                let vblank_budget = NGP_CLOCKS_PER_LINE.saturating_sub(self.line_clocks);
                self.bus.ppu.set_line_clocks(self.line_clocks);
                self.run_master_slice(vblank_budget, &mut instructions);
                total_clocks += u64::from(vblank_budget);
            }

            self.line_clocks = 0;
            self.hblank_done_for_line = false;
        }

        self.current_line = 0;
        self.line_clocks = 0;
        self.hblank_done_for_line = false;
        self.frame_number = self.frame_number.saturating_add(1);

        let audio_frames_produced = self.bus.audio.flush_to_sink(ctx.audio, ctx.drc_fill_ratio);

        if ctx.present_video {
            self.present_framebuffer(ctx);
        }

        Ok(FrameStats {
            cycles_executed: if start_line == 0 {
                u64::from(NGP_CLOCKS_PER_FRAME)
            } else {
                total_clocks
            },
            instructions_executed: instructions,
            frame_number: self.frame_number,
            audio_frames_produced,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty: self.bus.persistent_dirty(),
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.input_bits = (ctx.input.pad_buttons[0] & ngp_button_bits::MASK) as u8;
        self.sync_hle_controller_mirror();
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
            self.bus.step_mem_accesses.clear();
            let c = self.cpu.step(&mut self.bus);
            self.service_pending_bus_signals();
            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);

            if self.advance_debug_clocks(c, ctx) {
                frame_completed = true;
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
        let _ = self.bus.audio.flush_to_sink(ctx.audio, ctx.drc_fill_ratio);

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
        self.bus.input_bits = (ctx.input.pad_buttons[0] & ngp_button_bits::MASK) as u8;
        self.sync_hle_controller_mirror();
        let pc_before = self.cpu.pc() & ADDR_MASK;
        let opcode = u32::from(self.bus.peek8(pc_before));

        if let Some(p) = probe.as_deref_mut() {
            let mut regs = [0u32; 16];
            regs[0] = self.cpu.xwa();
            regs[1] = self.cpu.xbc();
            regs[2] = self.cpu.xde();
            regs[3] = self.cpu.xhl();
            regs[4] = self.cpu.xix();
            regs[5] = self.cpu.xiy();
            regs[6] = self.cpu.xiz();
            regs[7] = self.cpu.xsp();
            regs[8..12].copy_from_slice(&self.cpu.regs.banks[3]);
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: self.cpu.total_cycles,
                pc: pc_before,
                opcode,
                regs,
                flags: u32::from(self.cpu.sr()),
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
        self.service_pending_bus_signals();
        let frame_completed = self.advance_debug_clocks(cycles, ctx);
        self.bus.track_mem_access = false;

        if let Some(p) = probe {
            for &(cpu_id, addr, val, is_write) in &self.bus.step_mem_accesses {
                p.on_memory_access(cpu_id, addr, val, is_write);
            }
        }

        let _ = self.bus.audio.flush_to_sink(ctx.audio, ctx.drc_fill_ratio);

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
                if storage.is_empty() {
                    return self.load_cartridge_bytes(build_synthetic_smoke_rom());
                }
                let bytes = storage.read_all()?;
                self.load_cartridge_bytes(bytes)
            }
            media_slots::FLASH => self.bus.mount_flash_storage(storage),
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CART => {
                let _ = self.bus.flush_persistent_storage();
                self.bus.cart = NgpCartridge::empty();
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::FLASH => {
                let _ = self.bus.flush_persistent_storage();
                self.bus.flash_storage = None;
                self.bus.cart.cs0.modified_blocks.clear();
                self.bus.cart.cs1.modified_blocks.clear();
                self.bus.cart.cs0.protected_blocks = 0;
                self.bus.cart.cs1.protected_blocks = 0;
                self.bus.cart.clear_dirty();
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        if slot_id != firmware_ids::NGP_BIOS {
            return Err(CoreError::InvalidState(format!(
                "unsupported NGP firmware slot '{slot_id}'"
            )));
        }
        if data.len() != NGP_BIOS_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "invalid NGP BIOS size ({} bytes, expected exactly {NGP_BIOS_BYTES} bytes)",
                data.len()
            )));
        }
        self.bus.byo_bios = Some(data);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.bus.cart.fingerprint
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // Pure guest-only deterministic TLV sections — ZERO Cartridge ROM or BIOS ROM bytes!
        let meta = NgpMetaSaveState {
            frame_number: self.frame_number,
            config: self.bus.config,
            current_line: self.current_line,
            line_clocks: self.line_clocks,
            hblank_done_for_line: self.hblank_done_for_line,
            tlcs_cycle_debt: self.tlcs_cycle_debt,
            z80_clock_accum: self.z80_clock_accum,
            input_bits: self.bus.input_bits,
            io_regs: self.bus.io_regs.to_vec(),
            sound_enable_latch: self.bus.sound_enable_latch,
            z80_enable_latch: self.bus.z80_enable_latch,
            z80_enabled: self.bus.z80_enabled,
            z80_reset_pending: self.bus.z80_reset_pending,
            z80_nmi_pending: self.bus.z80_nmi_pending,
            z80_irq_to_tlcs: self.bus.z80_irq_to_tlcs,
            comm_byte: self.bus.comm_byte,
            hle_trap_pending: self.bus.hle_trap_pending,
            shutdown_requested: self.bus.shutdown_requested,
            clock_gear_speedup: self.bus.clock_gear_speedup,
            com_buf: self.bus.com_buf.to_vec(),
            com_head: self.bus.com_head,
            com_len: self.bus.com_len,
        };
        writer.write_section_serde("META", 1, &meta)?;
        writer.write_section_serde("CPU_TLCS", 1, &self.cpu.snapshot())?;
        writer.write_section_bytes("CPU_Z80", 1, &self.z80.to_bytes())?;
        // `"MAIN_RAM"` is tracked by `RewindBuffer`'s 4 KiB dirty-page XOR+lz4 fast path!
        writer.write_section_bytes("MAIN_RAM", 1, &self.bus.main_ram)?;
        writer.write_section_bytes("Z80_RAM", 1, &self.bus.z80_ram)?;
        writer.write_section_serde("PPU", 1, &self.bus.ppu.save_state())?;
        writer.write_section_serde("AUDIO", 1, &self.bus.audio.save_state())?;
        writer.write_section_serde("RTC", 1, &self.bus.rtc)?;
        writer.write_section_serde("FLASH", 1, &self.bus.cart.save_state())?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Ngp, NGP_SCHEMA_VERSION)?;

        let (_, meta): (u16, NgpMetaSaveState) = reader.read_section_serde("META")?;
        let (_, tlcs_snap): (u16, Tlcs900hSnapshot) = reader.read_section_serde("CPU_TLCS")?;
        let (_, z80_raw) = reader.read_section_bytes("CPU_Z80")?;
        if z80_raw.len() != CPU_Z80_STATE_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid Z80 CPU state length ({}, expected {CPU_Z80_STATE_BYTES})",
                z80_raw.len()
            )));
        }
        let mut z80_arr = [0u8; CPU_Z80_STATE_BYTES];
        z80_arr.copy_from_slice(z80_raw);

        let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
        if main_ram.len() != NGP_MAIN_RAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid NGP Main RAM length ({}, expected {NGP_MAIN_RAM_BYTES})",
                main_ram.len()
            )));
        }
        let (_, z80_ram) = reader.read_section_bytes("Z80_RAM")?;
        if z80_ram.len() != NGP_Z80_RAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid NGP Z80 RAM length ({}, expected {NGP_Z80_RAM_BYTES})",
                z80_ram.len()
            )));
        }

        let (_, ppu_st): (u16, NgpPpuSaveState) = reader.read_section_serde("PPU")?;
        let (_, audio_st): (u16, NgpAudioSaveState) = reader.read_section_serde("AUDIO")?;
        let (_, rtc_st): (u16, NgpRtc) = reader.read_section_serde("RTC")?;
        let (_, flash_st): (u16, NgpFlashSaveState) = reader.read_section_serde("FLASH")?;

        self.frame_number = meta.frame_number;
        self.bus.config = meta.config;
        self.current_line = meta.current_line.min(NGP_LINES_PER_FRAME - 1);
        self.line_clocks = meta.line_clocks.min(NGP_CLOCKS_PER_LINE);
        self.hblank_done_for_line = meta.hblank_done_for_line;
        self.tlcs_cycle_debt = meta.tlcs_cycle_debt;
        self.z80_clock_accum = meta.z80_clock_accum & 1;
        self.bus.input_bits = meta.input_bits & 0x7F;
        self.bus.io_regs.fill(0);
        let io_n = meta.io_regs.len().min(256);
        self.bus.io_regs[..io_n].copy_from_slice(&meta.io_regs[..io_n]);
        self.bus.sound_enable_latch = meta.sound_enable_latch;
        self.bus.z80_enable_latch = meta.z80_enable_latch;
        self.bus.z80_enabled = meta.z80_enabled;
        self.bus.z80_reset_pending = meta.z80_reset_pending;
        self.bus.z80_nmi_pending = meta.z80_nmi_pending;
        self.bus.z80_irq_to_tlcs = meta.z80_irq_to_tlcs;
        self.bus.comm_byte = meta.comm_byte;
        self.bus.hle_trap_pending = meta.hle_trap_pending;
        self.bus.shutdown_requested = meta.shutdown_requested;
        self.bus.clock_gear_speedup = meta.clock_gear_speedup;
        self.bus.com_buf.fill(0);
        let com_n = meta.com_buf.len().min(COM_LOOPBACK_CAPACITY);
        self.bus.com_buf[..com_n].copy_from_slice(&meta.com_buf[..com_n]);
        self.bus.com_head = meta.com_head % (COM_LOOPBACK_CAPACITY as u16);
        self.bus.com_len = meta.com_len.min(COM_LOOPBACK_CAPACITY as u16);
        self.bus.watchdog_reset_pending = false;

        self.cpu.restore(&tlcs_snap);
        self.z80 = CpuZ80::from_bytes(&z80_arr);
        self.bus.main_ram.copy_from_slice(main_ram);
        self.bus.z80_ram.copy_from_slice(z80_ram);
        self.bus.ppu.load_state(&ppu_st);
        self.bus.ppu.lcd_color_correction = self.bus.config.lcd_color_correction;
        self.bus.ppu.mono_palette = self.bus.config.mono_palette;
        self.bus.audio.load_state(&audio_st);
        self.bus.rtc = rtc_st;
        self.bus.cart.load_state(&flash_st);
        self.bus.dirty_pages.clear();
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.dirty_pages.take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.active_cheats = cheats.clone();
        self.bus.cart.sync_rom_cheats(self.active_cheats.entries());
        self.apply_active_ram_cheats();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus.flush_persistent_storage()
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }
}
