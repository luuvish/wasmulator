// SPDX-License-Identifier: MIT
//! Complete clean-room Sharp X68000 / X68030 System Engine ([`X68kMachine`]) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`].
//!
//! - Multi-profile CPU core (`CpuM68kCore`): `X68000Ace` (`10 MHz` MC68000, 2 MiB),
//!   `X68000Xvi` (`16 MHz` MC68000, 4–12 MiB), and `X68030` (`25 MHz` MC68030 + on-chip PMMU +
//!   MC68881/68882 FPU, 4–12 MiB Main RAM + 4 MiB 32-bit High Memory).
//! - Scanline-accurate CRTC (`R09` raster IRQ, H-Disp/H-Blank, V-Disp/V-Blank, dynamic
//!   `256×256` / `512×512` / `768×512` / `1024×512`), 4-plane TVRAM, GVRAM, Cynthia 128 sprites &
//!   dual BG0/BG1, and Vicon compositing.
//! - YM2151 OPM + OKI MSM6258 ADPCM (HD63450 DMAC Ch3) -> 16-tap+ SIMD windowed-Sinc 48 kHz DRC.
//! - Dual writable `.xdf`/`.dim` FDD (`Upd765`) + SASI/SCSI HDD (`CowBlockStorage` `WCOV` v1).
//! - Full Clean-Room HLE IPL/IOCS + embedded `jis-font` CGROM + optional BYO `x68k-ipl` /
//!   `x68k-cgrom` / `x68k-scsi`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatKind, CheatTable, CheatWidth, CoreError,
    CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats, Machine, PixelFormat,
    ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_m68k::{BusM68k, CpuM68kCore, M68kSaveState};

use crate::audio::X68kAudioState;
use crate::bus::X68kBus;
use crate::dmac::Hd63450Dmac;
use crate::hle_ipl::{
    build_hle_ipl_rom, dispatch_hle_trap15, handle_hle_boot, handle_hle_iocs_stub, HleIocsState,
    HLE_BOOT_ENTRY_PC, HLE_IOCS_ENTRY_PC, HLE_IOCS_STUB_BASE, HLE_IOCS_STUB_END,
};
use crate::mfp::Mc68901Mfp;
use crate::peripherals::{I8255Ppi, IoInterruptController, Rp5c15Rtc, SystemPort, Z8530Scc};
use crate::profile::{
    clamp_ram_mb, firmware_ids, media_slots, X68kConfig, X68kProfile, X68kVideoOptions,
    X68030_HIGH_RAM_BASE, X68K_CGROM_BYTES, X68K_IPL_ROM_BYTES, X68K_SCSI_ROM_BYTES,
    X68K_SRAM_BYTES,
};
use crate::storage::{X68kFdcSaveState, X68kHddSaveState};
use crate::video::{X68kVideoRegState, CYNTHIA_RAM_BYTES, GVRAM_BYTES, TVRAM_BYTES};

/// Current `WMLT` SaveState schema version for `SystemId::X68k = 13`.
pub const X68K_SCHEMA_VERSION: u16 = 1;

/// Horizontal scan frequencies on Sharp X68000 (31.5 kHz vs 15.98 kHz).
const HSYNC_31KHZ_HZ: u32 = 31_500;
const HSYNC_15KHZ_HZ: u32 = 15_980;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct X68kMetaSaveState {
    frame_number: u64,
    config: X68kConfig,
    rom_overlay: bool,
    area_set: u8,
    printer_data: u8,
    periph_clk_num: u64,
    nmi_asserted: bool,
    current_scanline: u16,
    last_mmu_epoch: u64,
    mmu_invalidations: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct X68kPeriphSaveState {
    mfp: Mc68901Mfp,
    dmac: Hd63450Dmac,
    rtc: Rp5c15Rtc,
    ppi: I8255Ppi,
    scc: Z8530Scc,
    io_int: IoInterruptController,
    sys_port: SystemPort,
}

/// Complete Sharp X68000 / X68030 system engine implementing [`Machine`] & [`DebugInspector`].
pub struct X68kMachine {
    pub(crate) config: X68kConfig,
    pub(crate) cpu: CpuM68kCore,
    pub(crate) bus: X68kBus,
    pub(crate) frame_number: u64,
    current_scanline: u16,
    active_cheats: CheatTable,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for X68kMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl X68kMachine {
    /// Creates a new Sharp X68000 XVI (`16 MHz`, 4 MiB RAM) machine with clean-room HLE IPL/IOCS
    /// and embedded `jis-font` CGROM.
    pub fn new() -> Self {
        Self::with_config(X68kConfig::default())
    }

    /// Creates a new machine with an explicit [`X68kProfile`] and its default RAM size.
    pub fn for_profile(profile: X68kProfile) -> Self {
        Self::with_config(X68kConfig::for_profile(profile))
    }

    /// Creates a new machine with explicit [`X68kConfig`].
    pub fn with_config(mut config: X68kConfig) -> Self {
        config.ram_mb = clamp_ram_mb(config.ram_mb);
        let cpu = CpuM68kCore::new(config.profile.cpu_model());
        let bus = X68kBus::new(config);
        let mut machine = Self {
            config,
            cpu,
            bus,
            frame_number: 0,
            current_scanline: 0,
            active_cheats: CheatTable::new(),
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    // =========================================================================
    // Accessors & Runtime Configuration
    // =========================================================================

    #[inline]
    pub const fn config(&self) -> X68kConfig {
        self.config
    }

    #[inline]
    pub const fn profile(&self) -> X68kProfile {
        self.config.profile
    }

    #[inline]
    pub const fn ram_mb(&self) -> u8 {
        self.config.ram_mb
    }

    #[inline]
    pub const fn cpu(&self) -> &CpuM68kCore {
        &self.cpu
    }

    #[inline]
    pub fn cpu_mut(&mut self) -> &mut CpuM68kCore {
        &mut self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &X68kBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut X68kBus {
        &mut self.bus
    }

    #[inline]
    pub const fn current_scanline(&self) -> u16 {
        self.current_scanline
    }

    /// Switches the active hardware profile (`X68000Ace`, `X68000Xvi`, `X68030`).
    /// Reconfigures CPU model, clock, High RAM, and hard-resets when hardware changed.
    /// Returns `true` if the profile changed (callers in WASM bridge must clear native rewind).
    pub fn set_profile(&mut self, profile: X68kProfile) -> bool {
        if self.config.profile == profile {
            return false;
        }
        self.config.profile = profile;
        self.cpu = CpuM68kCore::new(profile.cpu_model());
        self.bus.reconfigure_hardware(self.config);
        self.reset(ResetKind::Hard);
        true
    }

    /// Configures Main RAM capacity in MiB (`2..=12`, clamped).
    /// Returns `true` if RAM size changed (callers in WASM bridge must clear native rewind).
    pub fn set_ram_mb(&mut self, ram_mb: u8) -> bool {
        let clamped = clamp_ram_mb(ram_mb);
        if self.config.ram_mb == clamped {
            return false;
        }
        self.config.ram_mb = clamped;
        self.bus.reconfigure_hardware(self.config);
        self.reset(ResetKind::Hard);
        true
    }

    /// Updates live video layer toggles and extended sprite limit immediately without reset.
    pub fn set_video_options(&mut self, options: X68kVideoOptions) {
        self.config.video_options = options;
        self.bus.config.video_options = options;
        self.bus.video.options = options;
    }

    #[inline]
    pub const fn video_options(&self) -> X68kVideoOptions {
        self.config.video_options
    }

    /// Unmounts an optional BYO firmware slot (`x68k-ipl`, `x68k-cgrom`, `x68k-scsi`),
    /// seamlessly restoring clean-room HLE IPL / embedded `jis-font` CGROM.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        match slot_id {
            firmware_ids::IPL => {
                self.bus.using_byo_ipl = false;
                self.bus.ipl_rom = build_hle_ipl_rom(self.config.profile);
                self.bus.sync_rom_cheats(self.active_cheats.entries());
                self.reset(ResetKind::Hard);
                Ok(())
            }
            firmware_ids::CGROM => {
                self.bus.cgrom.clear_byo();
                Ok(())
            }
            firmware_ids::SCSI => {
                self.bus.hdd.clear_byo_scsi_rom();
                Ok(())
            }
            other => Err(CoreError::InvalidMedia(format!(
                "unknown X68k firmware slot '{other}'"
            ))),
        }
    }

    /// Exports persistent bytes for writable media slot (`0 = FDD0`, `1 = FDD1`, `2 = HDD0 WCOV`).
    pub fn export_media_bytes(&mut self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::FDD0 => self.bus.fdc.export_drive_bytes(0),
            media_slots::FDD1 => self.bus.fdc.export_drive_bytes(1),
            media_slots::HDD0 => self.bus.hdd.export_cow_overlay(),
            _ => Vec::new(),
        }
    }

    /// Returns JSON Copy-on-Write HDD overlay telemetry matching `apps/web/src/abi/wasm-loader.ts`.
    pub fn cow_stats_json(&self) -> String {
        self.bus.hdd.cow_stats_json()
    }

    /// Exports the sparse 32-byte-header `WCOV` v1 CoW overlay for `HDD0` and clears dirty flag.
    pub fn export_cow_overlay(&mut self) -> Vec<u8> {
        self.bus.hdd.export_cow_overlay()
    }

    /// Imports a `WCOV` v1 CoW overlay onto `HDD0`.
    pub fn import_cow_overlay(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        self.bus.hdd.import_cow_overlay(bytes)
    }

    /// Resets `HDD0` CoW overlay back to its clean immutable base image.
    pub fn reset_cow_overlay(&mut self) {
        self.bus.hdd.reset_cow_overlay();
    }

    // =========================================================================
    // CPU Stepping, HLE Traps & Cheats
    // =========================================================================

    #[inline]
    fn step_one_cpu_instruction(&mut self) -> u32 {
        // Clean-room HLE IPL / IOCS hooks run strictly when no BYO IPL ROM is mounted.
        if !self.bus.using_byo_ipl {
            let pc = self.cpu.pc();
            if pc >= 0x00FF_0000 {
                if pc == HLE_BOOT_ENTRY_PC {
                    handle_hle_boot(&mut self.cpu, &mut self.bus);
                    self.bus.advance_peripherals(16);
                    return 16;
                } else if pc == HLE_IOCS_ENTRY_PC {
                    if dispatch_hle_trap15(&mut self.cpu, &mut self.bus) {
                        self.bus.advance_peripherals(16);
                        return 16;
                    }
                    // Unhooked HLE IOCS: fall through to execute `RTE` at `$00FF0200` cleanly!
                } else if (HLE_IOCS_STUB_BASE..HLE_IOCS_STUB_END).contains(&pc) {
                    let call_num = ((pc - HLE_IOCS_STUB_BASE) >> 2) as u8;
                    handle_hle_iocs_stub(call_num, &mut self.cpu, &mut self.bus);
                    // Fall through to execute `RTS` at `$00FF0400 + call_num * 4` cleanly!
                }
            }
        }
        let cycles = self.cpu.step(&mut self.bus);
        self.bus.check_mmu_epoch(self.cpu.mmu_epoch());
        cycles
    }

    fn run_cpu_budget(&mut self, budget: u32) -> (u64, u64) {
        let mut ran_cycles = 0u64;
        let mut ran_instrs = 0u64;
        let target = u64::from(budget);
        while ran_cycles < target {
            let c = self.step_one_cpu_instruction();
            ran_cycles += u64::from(c.max(4));
            ran_instrs += 1;
        }
        (ran_cycles, ran_instrs)
    }

    #[inline]
    fn cycles_per_scanline(&self) -> u32 {
        let h_hz = if (self.bus.video.crtc_regs[20] & 0x0010) != 0 {
            HSYNC_31KHZ_HZ
        } else {
            HSYNC_15KHZ_HZ
        };
        (self.config.profile.cpu_clock_hz() / h_hz).max(64)
    }

    fn apply_frame_ram_cheats(&mut self) {
        let len = self.active_cheats.entries().len();
        for idx in 0..len {
            let entry = &self.active_cheats.entries()[idx];
            if !entry.enabled {
                continue;
            }
            let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            else {
                continue;
            };
            let Some(cur_val) = self.read_cheat_ram(region_id, addr, width) else {
                continue;
            };
            if let Some(cmp) = compare {
                if cur_val != cmp {
                    continue;
                }
            }
            self.write_cheat_ram(region_id, addr, width, value);
        }
    }

    fn read_cheat_ram(&self, region_id: u8, addr: u32, width: CheatWidth) -> Option<u32> {
        let n = width.byte_len();
        let slice = match region_id {
            0 => {
                let off = addr as usize;
                self.bus.main_ram.get(off..off.checked_add(n)?)?
            }
            1 => {
                let off = addr.checked_sub(X68030_HIGH_RAM_BASE)? as usize;
                self.bus.high_ram.get(off..off.checked_add(n)?)?
            }
            _ => return None,
        };
        Some(match width {
            CheatWidth::U8 => u32::from(slice[0]),
            CheatWidth::U16 => u32::from(u16::from_be_bytes([slice[0], slice[1]])),
            CheatWidth::U32 => u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]),
        })
    }

    fn write_cheat_ram(&mut self, region_id: u8, addr: u32, width: CheatWidth, val: u32) {
        let n = width.byte_len();
        match region_id {
            0 => {
                let off = addr as usize;
                let Some(dst) = self.bus.main_ram.get_mut(off..off + n) else {
                    return;
                };
                match width {
                    CheatWidth::U8 => dst[0] = val as u8,
                    CheatWidth::U16 => dst.copy_from_slice(&(val as u16).to_be_bytes()),
                    CheatWidth::U32 => dst.copy_from_slice(&val.to_be_bytes()),
                }
                self.bus.fastmem.dirty_bitset_mut().mark_addr_dirty(addr);
                if n > 1 {
                    self.bus
                        .fastmem
                        .dirty_bitset_mut()
                        .mark_addr_dirty(addr.wrapping_add((n - 1) as u32));
                }
            }
            1 => {
                let Some(off) = addr.checked_sub(X68030_HIGH_RAM_BASE).map(|v| v as usize) else {
                    return;
                };
                let Some(dst) = self.bus.high_ram.get_mut(off..off + n) else {
                    return;
                };
                match width {
                    CheatWidth::U8 => dst[0] = val as u8,
                    CheatWidth::U16 => dst.copy_from_slice(&(val as u16).to_be_bytes()),
                    CheatWidth::U32 => dst.copy_from_slice(&val.to_be_bytes()),
                }
            }
            _ => {}
        }
    }
}

impl Machine for X68kMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        self.config.profile.descriptor()
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = matches!(kind, ResetKind::Hard);
        self.bus.reset_hardware(hard);
        if hard {
            self.frame_number = 0;
        }
        self.current_scanline = 0;
        self.cpu.reset(&mut self.bus);
        self.bus.last_mmu_epoch = self.cpu.mmu_epoch();
        self.bus.sync_rom_cheats(self.active_cheats.entries());
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        // 1) Latch host inputs (2P Joypads via PPI, Keyboard matrix via MFP USART, Bus Mouse via SCC)
        self.bus.ppi.update_from_input_frame(ctx.input);
        self.bus
            .mfp
            .update_keyboard_matrix(&ctx.input.keyboard_matrix);
        self.bus.scc.update_from_input_frame(ctx.input);
        // Mirror keyboard matrix into IOCS work area ($000800..$00080F) & advance _ONTIME in HLE mode
        if !self.bus.using_byo_ipl && self.bus.hle_iocs.booted {
            self.bus.main_ram[0x0800..0x0810].copy_from_slice(&ctx.input.keyboard_matrix);
            self.bus.hle_iocs.ontime_ticks = self.bus.hle_iocs.ontime_ticks.wrapping_add(2);
        }

        // 2) Apply active frame RAM cheats before CPU execution
        if !self.active_cheats.entries().is_empty() {
            self.apply_frame_ram_cheats();
        }

        // 3) Scanline-accurate raster execution
        let total_lines = self.bus.video.total_scanlines();
        let v_start = self.bus.video.vdisp_start();
        let scan_doubled = self.bus.video.is_vertical_scan_doubled();
        let v_end = v_start.saturating_add(self.bus.video.vdisp_raster_lines());
        let cpl = self.cycles_per_scanline();
        let hdisp_cycles = (cpl * 3) / 4;
        let hblank_cycles = cpl.saturating_sub(hdisp_cycles).max(16);

        let mut total_cycles = 0u64;
        let mut total_instrs = 0u64;

        for line in 0..total_lines {
            self.current_scanline = line;
            let in_vdisp = line >= v_start && line < v_end;
            self.bus.mfp.set_vdisp(in_vdisp);

            // Fire CRTC R09 Raster Compare IRQ on exact scanline match!
            let r09 = self.bus.video.raster_compare_line();
            if r09 != 0 && line == r09 {
                self.bus.mfp.trigger_crtc_raster_irq();
            }

            // H-Disp portion (`HSYNC = 1`)
            self.bus.mfp.set_hsync(true);
            let (c1, i1) = self.run_cpu_budget(hdisp_cycles);
            total_cycles += c1;
            total_instrs += i1;

            // Render visible scanline with live mid-frame register state (CRTC R09 raster splits!)
            if ctx.present_video && in_vdisp {
                let rel = line - v_start;
                if !scan_doubled || (rel & 1) == 0 {
                    let y = if scan_doubled { rel >> 1 } else { rel };
                    let contrast = self.bus.sys_port.contrast;
                    self.bus.video.render_scanline(y, contrast);
                }
            }

            // H-Blank portion (`HSYNC = 0`)
            self.bus.mfp.set_hsync(false);
            let (c2, i2) = self.run_cpu_budget(hblank_cycles);
            total_cycles += c2;
            total_instrs += i2;
        }

        // Toggle interlace field on interlaced modes
        if self.bus.video.interlaced {
            self.bus.video.interlace_odd = !self.bus.video.interlace_odd;
        } else {
            self.bus.video.interlace_odd = false;
        }

        // 4) Present RGBA8888 framebuffer to VideoSink
        let active_w = self.bus.video.active_width;
        let active_h = self.bus.video.active_height;
        if ctx.present_video {
            let field = self.bus.video.interlace_field();
            if let Some(surface) =
                ctx.video
                    .surface_mut(0, active_w, active_h, PixelFormat::Rgba8888)
            {
                let src = self.bus.video.active_framebuffer_slice();
                let copy_len = surface.pixels.len().min(src.len());
                surface.pixels[..copy_len].copy_from_slice(&src[..copy_len]);
            }
            ctx.video
                .present(0, active_w, active_h, PixelFormat::Rgba8888, field);
        }

        // 5) Flush resampled 48 kHz SIMD windowed-Sinc DRC audio to AudioSink
        let audio_frames = self.bus.audio.flush_to_sink(ctx.audio);

        self.frame_number = self.frame_number.wrapping_add(1);
        let persistent_dirty = self.bus.fdc.is_dirty() || self.bus.hdd.is_dirty();

        Ok(FrameStats {
            cycles_executed: total_cycles,
            instructions_executed: total_instrs,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            video_updated: ctx.present_video,
            persistent_dirty,
            ..FrameStats::default()
        })
    }

    fn step_cycles(
        &mut self,
        cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.ppi.update_from_input_frame(ctx.input);
        self.bus
            .mfp
            .update_keyboard_matrix(&ctx.input.keyboard_matrix);
        self.bus.scc.update_from_input_frame(ctx.input);
        let (ran_cycles, ran_instrs) = self.run_cpu_budget(cycles);
        let _ = self.bus.audio.flush_to_sink(ctx.audio);
        Ok(StepStats {
            cycles_executed: ran_cycles.min(u64::from(u32::MAX)) as u32,
            instructions_executed: ran_instrs.min(u64::from(u32::MAX)) as u32,
            frame_completed: false,
            hit_breakpoint: None,
        })
    }

    fn step_instruction(
        &mut self,
        ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        self.bus.ppi.update_from_input_frame(ctx.input);
        self.bus
            .mfp
            .update_keyboard_matrix(&ctx.input.keyboard_matrix);
        self.bus.scc.update_from_input_frame(ctx.input);

        let pc_before = self.cpu.pc();
        let op_before = self.bus.peek16(pc_before);
        let cycles = self.step_one_cpu_instruction();

        if let Some(p) = probe {
            let mut regs = [0u32; 16];
            regs[0..8].copy_from_slice(self.cpu.d());
            regs[8..16].copy_from_slice(self.cpu.a());
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: self.cpu.total_cycles(),
                pc: pc_before,
                opcode: u32::from(op_before),
                regs,
                flags: u32::from(self.cpu.sr()),
            });
        }

        let next_pc = self.cpu.pc();
        let hit_breakpoint = self
            .breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
                    && bp.kind == BreakpointKind::Execute
                    && bp.addr == next_pc
            })
            .map(|bp| bp.id);

        Ok(StepStats {
            cycles_executed: cycles,
            instructions_executed: 1,
            frame_completed: false,
            hit_breakpoint,
        })
    }

    fn mount_media(
        &mut self,
        slot_id: u8,
        storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        match slot_id {
            media_slots::FDD0 => {
                let was_booted = self.bus.hle_iocs.booted && !self.bus.using_byo_ipl;
                let was_idle = self.cpu.pc() == crate::hle_ipl::HLE_IDLE_LOOP_PC;
                self.bus.fdc.mount_disk(0, storage)?;
                // If HLE IPL was parked at the "insert disk" standby screen, reboot immediately!
                if !was_booted || was_idle {
                    self.reset(ResetKind::Hard);
                }
                Ok(())
            }
            media_slots::FDD1 => {
                self.bus.fdc.mount_disk(1, storage)?;
                Ok(())
            }
            media_slots::HDD0 => {
                self.bus.hdd.mount_hdd(storage)?;
                self.bus.sram[0x5A] = 1; // Mark 1 SASI HDD unit (`Hd-max`) in SRAM
                self.reset(ResetKind::Hard);
                Ok(())
            }
            _ => Err(CoreError::InvalidSlot(slot_id)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::FDD0 => {
                let _ = self.bus.fdc.eject_disk(0);
                Ok(())
            }
            media_slots::FDD1 => {
                let _ = self.bus.fdc.eject_disk(1);
                Ok(())
            }
            media_slots::HDD0 => {
                let _ = self.bus.hdd.eject_hdd();
                self.bus.sram[0x5A] = 0;
                Ok(())
            }
            _ => Err(CoreError::InvalidSlot(slot_id)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        match slot_id {
            firmware_ids::IPL => {
                if data.len() != X68K_IPL_ROM_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid {} size: expected {} bytes, got {}",
                        firmware_ids::IPL,
                        X68K_IPL_ROM_BYTES,
                        data.len()
                    )));
                }
                self.bus.ipl_rom = data;
                self.bus.using_byo_ipl = true;
                self.bus.sync_rom_cheats(self.active_cheats.entries());
                self.reset(ResetKind::Hard);
                Ok(())
            }
            firmware_ids::CGROM => {
                if data.len() != X68K_CGROM_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid {} size: expected {} bytes, got {}",
                        firmware_ids::CGROM,
                        X68K_CGROM_BYTES,
                        data.len()
                    )));
                }
                self.bus.cgrom.mount_byo(data);
                Ok(())
            }
            firmware_ids::SCSI => {
                if data.len() != X68K_SCSI_ROM_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid {} size: expected {} bytes, got {}",
                        firmware_ids::SCSI,
                        X68K_SCSI_ROM_BYTES,
                        data.len()
                    )));
                }
                self.bus.hdd.mount_byo_scsi_rom(data);
                Ok(())
            }
            other => Err(CoreError::InvalidMedia(format!(
                "unknown X68k firmware slot '{other}'"
            ))),
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        let meta = X68kMetaSaveState {
            frame_number: self.frame_number,
            config: self.config,
            rom_overlay: self.bus.rom_overlay,
            area_set: self.bus.area_set,
            printer_data: self.bus.printer_data,
            periph_clk_num: self.bus.periph_clk_num,
            nmi_asserted: self.bus.nmi_asserted,
            current_scanline: self.current_scanline,
            last_mmu_epoch: self.bus.last_mmu_epoch,
            mmu_invalidations: self.bus.mmu_invalidations,
        };
        let cpu_snap = self.cpu.save_state();
        let video_reg = self.bus.video.save_reg_state();
        let audio_snap = self.bus.audio.save_state();
        let periph = X68kPeriphSaveState {
            mfp: self.bus.mfp.clone(),
            dmac: self.bus.dmac.clone(),
            rtc: self.bus.rtc.clone(),
            ppi: self.bus.ppi.clone(),
            scc: self.bus.scc.clone(),
            io_int: self.bus.io_int,
            sys_port: self.bus.sys_port,
        };
        let fdc_snap = self.bus.fdc.save_state();
        let hdd_snap = self.bus.hdd.save_state();

        let encode = |b: Result<Vec<u8>, postcard::Error>| {
            b.map_err(|e| CoreError::InvalidState(format!("X68k savestate encode error: {e}")))
        };

        writer.write_section_bytes("META", 1, &encode(postcard::to_allocvec(&meta))?)?;
        writer.write_section_bytes("CPU", 1, &encode(postcard::to_allocvec(&cpu_snap))?)?;
        writer.write_section_bytes("VIDEO_REG", 1, &encode(postcard::to_allocvec(&video_reg))?)?;
        writer.write_section_bytes("GVRAM", 1, &self.bus.video.gvram_to_bytes())?;
        writer.write_section_bytes("TVRAM", 1, &self.bus.video.tvram)?;
        writer.write_section_bytes("CYNTHIA", 1, &self.bus.video.cynthia_ram)?;
        writer.write_section_bytes("SRAM", 1, &self.bus.sram)?;
        writer.write_section_bytes("AUDIO", 1, &encode(postcard::to_allocvec(&audio_snap))?)?;
        writer.write_section_bytes("PERIPH", 1, &encode(postcard::to_allocvec(&periph))?)?;
        writer.write_section_bytes("FDC", 1, &encode(postcard::to_allocvec(&fdc_snap))?)?;
        writer.write_section_bytes("HDD", 1, &encode(postcard::to_allocvec(&hdd_snap))?)?;
        writer.write_section_bytes(
            "HLE",
            1,
            &encode(postcard::to_allocvec(&self.bus.hle_iocs))?,
        )?;
        writer.write_section_bytes("HIGH_RAM", 1, &self.bus.high_ram)?;
        // Dedicated "MAIN_RAM" section enables RewindBuffer's O(dirty) SparseDirtyXorLz4 fast path!
        writer.write_section_bytes("MAIN_RAM", 1, &self.bus.main_ram)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::X68k, X68K_SCHEMA_VERSION)?;

        let (_, meta_bytes) = reader.read_section_bytes("META")?;
        let meta: X68kMetaSaveState = postcard::from_bytes(meta_bytes)
            .map_err(|e| CoreError::InvalidState(format!("X68k META decode: {e}")))?;

        let (_, cpu_bytes) = reader.read_section_bytes("CPU")?;
        let cpu_snap: M68kSaveState = postcard::from_bytes(cpu_bytes)
            .map_err(|e| CoreError::InvalidState(format!("X68k CPU decode: {e}")))?;

        let (_, vreg_bytes) = reader.read_section_bytes("VIDEO_REG")?;
        let video_reg: X68kVideoRegState = postcard::from_bytes(vreg_bytes)
            .map_err(|e| CoreError::InvalidState(format!("X68k VIDEO_REG decode: {e}")))?;

        let (_, gvram_bytes) = reader.read_section_bytes("GVRAM")?;
        let (_, tvram_bytes) = reader.read_section_bytes("TVRAM")?;
        let (_, cynthia_bytes) = reader.read_section_bytes("CYNTHIA")?;
        let (_, sram_bytes) = reader.read_section_bytes("SRAM")?;

        let (_, audio_bytes) = reader.read_section_bytes("AUDIO")?;
        let audio_snap: X68kAudioState = postcard::from_bytes(audio_bytes)
            .map_err(|e| CoreError::InvalidState(format!("X68k AUDIO decode: {e}")))?;

        let (_, periph_bytes) = reader.read_section_bytes("PERIPH")?;
        let periph: X68kPeriphSaveState = postcard::from_bytes(periph_bytes)
            .map_err(|e| CoreError::InvalidState(format!("X68k PERIPH decode: {e}")))?;

        let (_, fdc_bytes) = reader.read_section_bytes("FDC")?;
        let fdc_snap: X68kFdcSaveState = postcard::from_bytes(fdc_bytes)
            .map_err(|e| CoreError::InvalidState(format!("X68k FDC decode: {e}")))?;

        let (_, hdd_bytes) = reader.read_section_bytes("HDD")?;
        let hdd_snap: X68kHddSaveState = postcard::from_bytes(hdd_bytes)
            .map_err(|e| CoreError::InvalidState(format!("X68k HDD decode: {e}")))?;

        let (_, hle_bytes) = reader.read_section_bytes("HLE")?;
        let hle_snap: HleIocsState = postcard::from_bytes(hle_bytes)
            .map_err(|e| CoreError::InvalidState(format!("X68k HLE decode: {e}")))?;

        let (_, high_ram_bytes) = reader.read_section_bytes("HIGH_RAM")?;
        let (_, main_ram_bytes) = reader.read_section_bytes("MAIN_RAM")?;

        if gvram_bytes.len() != GVRAM_BYTES
            || tvram_bytes.len() != TVRAM_BYTES
            || cynthia_bytes.len() != CYNTHIA_RAM_BYTES
            || sram_bytes.len() != X68K_SRAM_BYTES
        {
            return Err(CoreError::InvalidState(String::from(
                "X68k savestate VRAM/SRAM length mismatch",
            )));
        }

        // Preserve host video layer visibility options while restoring guest machine profile/RAM!
        let host_video_opts = self.config.video_options;
        let mut restored_cfg = meta.config;
        restored_cfg.video_options = host_video_opts;
        if self.config.profile != restored_cfg.profile
            || self.bus.main_ram.len() != main_ram_bytes.len()
        {
            self.cpu = CpuM68kCore::new(restored_cfg.profile.cpu_model());
            self.bus.reconfigure_hardware(restored_cfg);
        }
        self.config = restored_cfg;
        self.bus.config = restored_cfg;

        if self.bus.main_ram.len() != main_ram_bytes.len() {
            self.bus.main_ram.resize(main_ram_bytes.len(), 0);
        }
        self.bus.main_ram.copy_from_slice(main_ram_bytes);
        self.bus.high_ram = high_ram_bytes.to_vec();

        self.frame_number = meta.frame_number;
        self.current_scanline = meta.current_scanline;
        self.bus.rom_overlay = meta.rom_overlay;
        self.bus.area_set = meta.area_set;
        self.bus.printer_data = meta.printer_data;
        self.bus.periph_clk_num = meta.periph_clk_num;
        self.bus.nmi_asserted = meta.nmi_asserted;
        self.bus.last_mmu_epoch = meta.last_mmu_epoch;
        self.bus.mmu_invalidations = meta.mmu_invalidations;

        self.cpu.load_state(&cpu_snap);
        self.bus.video.load_reg_state(&video_reg);
        self.bus.video.options = host_video_opts;
        self.bus.video.gvram_from_bytes(gvram_bytes);
        self.bus.video.tvram.copy_from_slice(tvram_bytes);
        self.bus.video.cynthia_ram.copy_from_slice(cynthia_bytes);
        self.bus.sram.copy_from_slice(sram_bytes);
        self.bus.audio.load_state(&audio_snap);
        self.bus.mfp = periph.mfp;
        self.bus.dmac = periph.dmac;
        self.bus.rtc = periph.rtc;
        self.bus.ppi = periph.ppi;
        self.bus.scc = periph.scc;
        self.bus.io_int = periph.io_int;
        self.bus.sys_port = periph.sys_port;
        self.bus.fdc.load_state(&fdc_snap)?;
        self.bus.hdd.load_state(&hdd_snap);
        self.bus.hle_iocs = hle_snap;

        self.bus.rebuild_fastmem();
        self.bus.sync_rom_cheats(self.active_cheats.entries());
        self.bus.fastmem.dirty_bitset_mut().clear();
        Ok(())
    }

    fn take_dirty_pages(&mut self, out: &mut [u64]) {
        self.bus.fastmem.dirty_bitset_mut().take_into(out);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.active_cheats = cheats.clone();
        self.bus.sync_rom_cheats(self.active_cheats.entries());
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus
            .fdc
            .flush()
            .map_err(|e| CoreError::InvalidMedia(format!("X68k FDC flush failed: {e}")))?;
        self.bus.hdd.flush().map_err(CoreError::Storage)?;
        Ok(())
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }
}
