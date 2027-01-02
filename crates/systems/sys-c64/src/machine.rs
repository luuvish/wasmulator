// SPDX-License-Identifier: MIT
//! Complete clean-room Commodore 64 system engine ([`C64Machine`], `SystemId::C64 = 25`)
//! implementing [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`].
//!
//! - Reuses `wasmulator-cpu-6502` (`Cpu6502::new_6510`, `Bus6502::{on_cycle, rdy_low}`,
//!   `step_exact`) and `wasmulator-sound-sid` (`Sid`, `SidModel::{Mos6581, Mos8580}`).
//! - Full PAL (`6569`, `50.1245 Hz`) & NTSC (`6567R8`, `59.8261 Hz`), Dual CIA 6526, VIC-II
//!   badlines/sprites/border-opening/FLI, 48 kHz Sinc DRC audio, `.crt`/EasyFlash/`.d64`/`.g64`/
//!   1541/`.t64`/`.tap`/`.prg`, clean-room HLE Kernal/BASIC + PETSCII font + optional BYO ROMs.
//! - Deterministic `WMLT` SaveState (`C64_SCHEMA_VERSION = 1`), 1-frame Dirty-Page Rewind,
//!   `C64CheatDecoder` Region `0` 64 KiB Main RAM cheats, and `DebugInspector` override.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatEntry, CheatKind, CheatTable, CheatWidth,
    CoreError, CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats,
    InterlaceField, Machine, PixelFormat, ResetKind, SaveStateReader, SaveStateWriter, StepStats,
    SystemDescriptor,
};
use wasmulator_cpu_6502::Cpu6502;
use wasmulator_runtime::{sha256, C64_CHEAT_REGION_RAM};
use wasmulator_sound_sid::SidModel;

use crate::bus::{C64Bus, C64BusState, C64_RAM_BYTES};
use crate::cart::CRT_MAGIC;
use crate::hle_kernal::{build_hle_basic_rom, build_hle_kernal_rom, hle_trap};
use crate::petscii_font::build_clean_room_chargen;
use crate::profile::{firmware_ids, firmware_sizes, media_slots, C64Config, C64Region};
use crate::smoke_rom::{
    build_smoke_prg, build_synthetic_d64, build_synthetic_easyflash_crt, scenario_for_config,
    C64SmokeScenario, SMOKE_ENTRY_PC,
};
use crate::storage::{DiskImage, PrgImage};

/// Current `WMLT` SaveState schema version for `SystemId::C64` (`25`).
pub const C64_SCHEMA_VERSION: u16 = 1;

/// Serializable scheduler & configuration section (`"SCHED"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct C64SchedulerState {
    config: C64Config,
    frame_number: u64,
    media_fingerprints: [[u8; 32]; 5],
    user_media_mounted: bool,
    synthetic_disk_mounted: bool,
    synthetic_cart_mounted: bool,
}

/// Complete clean-room Commodore 64 system engine implementing [`Machine`].
pub struct C64Machine {
    pub(crate) config: C64Config,
    pub(crate) cpu: Cpu6502,
    pub(crate) bus: C64Bus,
    override_scenario: Option<C64SmokeScenario>,
    user_media_mounted: bool,
    synthetic_disk_mounted: bool,
    synthetic_cart_mounted: bool,
    media_fingerprints: [[u8; 32]; 5],
    active_cheats: Vec<CheatEntry>,
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for C64Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl C64Machine {
    /// Creates a new default Commodore 64 (`PAL 6569`, `MOS 6581`, borders enabled).
    pub fn new() -> Self {
        Self::with_config(C64Config::default())
    }

    /// Creates a new Commodore 64 instance for Web Workers (`WasmulatorC64`).
    pub fn new_for_wasm() -> Self {
        Self::with_config(C64Config::default())
    }

    /// Creates a new Commodore 64 with explicit [`C64Config`].
    pub fn with_config(config: C64Config) -> Self {
        let mut machine = Self {
            config,
            cpu: Cpu6502::new_6510(),
            bus: C64Bus::new(config),
            override_scenario: None,
            user_media_mounted: false,
            synthetic_disk_mounted: false,
            synthetic_cart_mounted: false,
            media_fingerprints: [[0u8; 32]; 5],
            active_cheats: Vec::new(),
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    /// Creates a new Commodore 64 preconfigured to run a specific built-in smoke scenario.
    pub fn with_smoke_scenario(config: C64Config, scenario: C64SmokeScenario) -> Self {
        let mut m = Self::with_config(config);
        m.override_scenario = Some(scenario);
        m.reset(ResetKind::Hard);
        m
    }

    /// Returns the active [`C64Config`].
    #[inline]
    pub const fn config(&self) -> C64Config {
        self.config
    }

    /// Selects a built-in clean-room smoke scenario and performs a hard reset.
    pub fn set_smoke_scenario(&mut self, scenario: Option<C64SmokeScenario>) {
        self.override_scenario = scenario;
        self.reset(ResetKind::Hard);
    }

    /// Applies the full 7-field [`C64Config`]; returns `true` if a hard reset was triggered
    /// (requiring native Rewind history to be cleared).
    pub fn set_config(&mut self, cfg: C64Config) -> bool {
        self.bus.flush_all();
        let need_reset =
            self.config.region != cfg.region || self.config.true_drive_1541 != cfg.true_drive_1541;
        self.config = cfg;
        self.bus.config = cfg;
        self.bus.vic.set_region(cfg.region);
        self.bus.audio.set_region(cfg.region);
        self.bus.audio.set_sid_config(cfg.sid_model, cfg.digi_boost);
        self.bus.drive1541.enabled = cfg.true_drive_1541;
        if need_reset {
            self.reset(ResetKind::Hard);
        } else {
            self.bus.rearm_cia_limit();
        }
        need_reset
    }

    /// Changes video standard (`Pal` / `Ntsc`); returns `true` if region changed and reset occurred.
    pub fn set_region(&mut self, region: C64Region) -> bool {
        let mut cfg = self.config;
        cfg.region = region;
        self.set_config(cfg)
    }

    /// Switches SID silicon model (`6581` / `8580`) and optional 8580 `digi_boost` live.
    pub fn set_sid(&mut self, model: SidModel, digi_boost: bool) {
        self.bus.flush_sid();
        self.config.sid_model = model;
        self.config.digi_boost = digi_boost;
        self.bus.config.sid_model = model;
        self.bus.config.digi_boost = digi_boost;
        self.bus.audio.set_sid_config(model, digi_boost);
    }

    /// Enables or disables visible overscan borders (`384×272`/`384×242` vs `320×200`) live.
    pub fn set_video_options(&mut self, show_borders: bool) {
        self.config.show_borders = show_borders;
        self.bus.config.show_borders = show_borders;
    }

    /// Toggles Port 1 / Port 2 joystick swap live.
    pub fn set_joy_swap(&mut self, joy_swap: bool) {
        self.config.joy_swap = joy_swap;
        self.bus.config.joy_swap = joy_swap;
    }

    /// Enables or disables Commodore 1351 proportional mouse mode live.
    pub fn set_mouse_1351(&mut self, enabled: bool) {
        self.config.mouse_1351 = enabled;
        self.bus.config.mouse_1351 = enabled;
    }

    /// Enables or disables cycle-synced 1541 floppy drive emulation; returns `true` if reset occurred.
    pub fn set_true_drive_1541(&mut self, enabled: bool) -> bool {
        let mut cfg = self.config;
        cfg.true_drive_1541 = enabled;
        self.set_config(cfg)
    }

    /// Returns `true` when writable media slot `slot_id` (`1=DISK8`, `4=EASYFLASH`) has unsaved writes.
    pub fn media_slot_dirty(&self, slot_id: u8) -> bool {
        match slot_id {
            media_slots::DISK8 => self.bus.disk.dirty,
            media_slots::EASYFLASH | media_slots::CARTRIDGE => {
                self.bus.cart.is_easyflash() && self.bus.cart.dirty
            }
            _ => false,
        }
    }

    /// Exports live persistent bytes for writable media slots (`1=DISK8`, `4=EASYFLASH`).
    pub fn export_media_bytes(&mut self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::DISK8 => {
                self.bus.drive1541.flush_gcr_writes(&mut self.bus.disk);
                self.bus.disk.export_bytes()
            }
            media_slots::EASYFLASH | media_slots::CARTRIDGE => self.bus.cart.export_easyflash_crt(),
            _ => Vec::new(),
        }
    }

    // ---- Datasette Cassette Transport Controls (shared by Web WASM `WasmulatorC64` & CLI) ----

    /// Rewinds the mounted `.tap`/`.t64` datasette tape to the start.
    pub fn cassette_rewind(&mut self) {
        self.bus.tape.rewind();
    }

    /// Fast-forwards the mounted `.tap`/`.t64` datasette tape to the next block/entry.
    pub fn cassette_fast_forward(&mut self) {
        self.bus.tape.fast_forward();
    }

    /// Seeks the mounted `.tap`/`.t64` datasette tape to `offset` (block index or byte offset).
    pub fn cassette_seek(&mut self, offset: u32) {
        self.bus.tape.seek(offset);
    }

    /// Returns JSON datasette deck status matching `apps/web/src/abi/wasm-loader.ts`'s `CassetteStatus`.
    pub fn cassette_status_json(&self) -> String {
        let motor_on = (self.bus.effective_cpu_port() & 0x20) == 0;
        self.bus.tape.status_json(motor_on)
    }

    /// Synchronizes enabled CPU #1 (1541) execute breakpoints onto [`C64Bus`].
    pub(crate) fn sync_drive1541_breakpoints(&mut self) {
        self.bus.drive1541_bp_pcs.clear();
        for bp in &self.breakpoints {
            if bp.enabled && bp.cpu_id == 1 && matches!(bp.kind, BreakpointKind::Execute) {
                self.bus.drive1541_bp_pcs.push((bp.id, bp.addr as u16));
            }
        }
    }

    /// Clears an optional local BYO firmware slot (`"c64-kernal"`, `"c64-basic"`, `"c64-chargen"`,
    /// `"c64-1541"`), restoring clean-room HLE / embedded PETSCII font and hard-resetting.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        let key = slot_id.trim();
        if key.eq_ignore_ascii_case(firmware_ids::KERNAL) {
            *self.bus.kernal_rom = build_hle_kernal_rom();
            self.bus.has_byo_kernal = false;
        } else if key.eq_ignore_ascii_case(firmware_ids::BASIC) {
            *self.bus.basic_rom = build_hle_basic_rom();
            self.bus.has_byo_basic = false;
        } else if key.eq_ignore_ascii_case(firmware_ids::CHARGEN) {
            *self.bus.chargen_rom = build_clean_room_chargen();
            self.bus.has_byo_chargen = false;
        } else if key.eq_ignore_ascii_case(firmware_ids::DRIVE_1541) {
            self.bus.drive1541.set_byo_rom(None, &mut self.bus.disk);
        } else {
            return Err(CoreError::InvalidState(format!(
                "unknown C64 firmware slot '{slot_id}'"
            )));
        }
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Borrows the underlying MOS 6510 CPU for tests and inspection.
    #[inline]
    pub const fn cpu(&self) -> &Cpu6502 {
        &self.cpu
    }

    /// Borrows the underlying C64 system bus for tests and inspection.
    #[inline]
    pub const fn bus(&self) -> &C64Bus {
        &self.bus
    }

    /// Mutably borrows the underlying C64 system bus.
    #[inline]
    pub fn bus_mut(&mut self) -> &mut C64Bus {
        &mut self.bus
    }

    fn apply_ram_cheats(&mut self) {
        for entry in &self.active_cheats {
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
            if region_id != C64_CHEAT_REGION_RAM || (addr as usize) >= C64_RAM_BYTES {
                continue;
            }
            let addr = (addr & 0xFFFF) as usize;
            let cur = match width {
                CheatWidth::U8 => u32::from(self.bus.ram[addr]),
                CheatWidth::U16 => u32::from(u16::from_le_bytes([
                    self.bus.ram[addr],
                    self.bus.ram[(addr + 1) & 0xFFFF],
                ])),
                CheatWidth::U32 => u32::from_le_bytes([
                    self.bus.ram[addr],
                    self.bus.ram[(addr + 1) & 0xFFFF],
                    self.bus.ram[(addr + 2) & 0xFFFF],
                    self.bus.ram[(addr + 3) & 0xFFFF],
                ]),
            };
            if let Some(cmp) = compare {
                if cur != cmp {
                    continue;
                }
            }
            match width {
                CheatWidth::U8 => {
                    self.bus.ram[addr] = (value & 0xFF) as u8;
                    self.bus.dirty_pages[0] |= 1u64 << (addr >> 12);
                }
                CheatWidth::U16 => {
                    let bytes = (value as u16).to_le_bytes();
                    for (i, &b) in bytes.iter().enumerate() {
                        let a = (addr + i) & 0xFFFF;
                        self.bus.ram[a] = b;
                        self.bus.dirty_pages[0] |= 1u64 << (a >> 12);
                    }
                }
                CheatWidth::U32 => {
                    let bytes = value.to_le_bytes();
                    for (i, &b) in bytes.iter().enumerate() {
                        let a = (addr + i) & 0xFFFF;
                        self.bus.ram[a] = b;
                        self.bus.dirty_pages[0] |= 1u64 << (a >> 12);
                    }
                }
            }
        }
    }

    /// Injects mounted `.prg` or `.t64` media once a BYO Kernal + BASIC finishes cold boot
    /// and enters the `READY` / keyboard input loop (`$A483`/`$E5CD`, or `$A474`/`$F060` with HLE BASIC).
    #[cold]
    #[inline(never)]
    fn maybe_inject_byo_prg(&mut self) -> bool {
        let at_ready = self.cpu.pc == 0xA483
            || self.cpu.pc == 0xE5CD
            || (!self.bus.has_byo_basic
                && (self.cpu.pc == 0xA474 || self.cpu.pc == hle_trap::READY_IDLE));
        if !at_ready {
            return false;
        }
        self.bus.pending_byo_prg_inject = false;
        let prg_opt = self.bus.prg.clone().or_else(|| {
            self.bus
                .tape
                .t64_entries
                .get(self.bus.tape.t64_index)
                .or_else(|| self.bus.tape.t64_entries.first())
                .cloned()
                .map(|e| PrgImage {
                    load_addr: e.start_addr,
                    payload: e.data,
                })
        });
        let Some(prg) = prg_opt else {
            return false;
        };
        let entry = self.bus.inject_prg_into_ram(&prg);
        if prg.detect_basic_sys_entry().is_some() || prg.load_addr != 0x0801 {
            self.cpu.pc = entry;
            return true;
        }
        // Pure BASIC program at `$0801` under BYO Kernal/BASIC: queue `RUN\r` in Kernal key buffer (`$0277`, len `$C6`)
        for (i, &ch) in b"RUN\r".iter().enumerate() {
            self.bus.ram[0x0277 + i] = ch;
        }
        self.bus.ram[0x00C6] = 4;
        self.bus.dirty_pages[0] |= 1u64 << 0;
        false
    }

    /// Executes one MOS 6510 instruction (checking HLE Kernal traps and BYO `.prg`/`.t64` boot;
    /// IRQ/NMI/AEC lines are sampled cycle-exactly by `Cpu6502` via `Bus6502::poll_{irq,nmi}_line`).
    #[inline]
    fn step_cpu_instruction(&mut self) -> u32 {
        if !self.bus.has_byo_kernal
            && (0xF000..=0xF05F).contains(&self.cpu.pc)
            && self.bus.maybe_handle_hle_trap(&mut self.cpu)
        {
            return 1;
        }
        if self.bus.pending_byo_prg_inject && self.maybe_inject_byo_prg() {
            return 1;
        }
        self.cpu.step_exact(&mut self.bus)
    }

    fn setup_builtin_smoke_if_needed(&mut self) {
        if self.user_media_mounted || self.bus.has_byo_kernal {
            return;
        }
        let scenario = self
            .override_scenario
            .unwrap_or_else(|| scenario_for_config(self.config));

        match scenario {
            C64SmokeScenario::CrtEasyFlashPrg => {
                let ef_bytes = build_synthetic_easyflash_crt();
                let _ = self.bus.cart.load_crt(&ef_bytes, None);
                self.synthetic_cart_mounted = true;
            }
            C64SmokeScenario::D64IecCiaTimers => {
                let d64_bytes = build_synthetic_d64();
                if let Ok(disk) = DiskImage::load(d64_bytes, None, false) {
                    self.bus.disk = disk;
                    self.synthetic_disk_mounted = true;
                }
                let prg_bytes = build_smoke_prg(scenario);
                if let Ok(prg) = PrgImage::parse(&prg_bytes) {
                    let entry = self.bus.inject_prg_into_ram(&prg);
                    self.bus.pending_auto_boot_pc = Some(entry);
                }
            }
            other => {
                let prg_bytes = build_smoke_prg(other);
                if let Ok(prg) = PrgImage::parse(&prg_bytes) {
                    let entry = self.bus.inject_prg_into_ram(&prg);
                    self.bus.pending_auto_boot_pc = Some(entry);
                } else {
                    self.bus.pending_auto_boot_pc = Some(SMOKE_ENTRY_PC);
                }
            }
        }
    }

    fn recompute_user_media_mounted(&mut self) {
        let user_cart = self.bus.cart.mounted && !self.synthetic_cart_mounted;
        let user_disk = self.bus.disk.is_mounted() && !self.synthetic_disk_mounted;
        self.user_media_mounted =
            user_cart || user_disk || self.bus.tape.is_mounted() || self.bus.prg.is_some();
    }

    fn clear_synthetic_media_for_user_mount(&mut self) {
        if self.synthetic_cart_mounted {
            self.bus.cart.eject();
            self.synthetic_cart_mounted = false;
        }
        if self.synthetic_disk_mounted {
            self.bus.disk = DiskImage::empty();
            self.synthetic_disk_mounted = false;
        }
    }

    fn present_video(&self, ctx: &mut FrameContext<'_>) {
        let (w, h) = self
            .config
            .region
            .display_dimensions(self.config.show_borders);
        if let Some(surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            let stride = surface.stride_bytes as usize;
            self.bus
                .vic
                .copy_rgba_to(self.config.show_borders, surface.pixels, stride);
        }
        ctx.video
            .present(0, w, h, PixelFormat::Rgba8888, InterlaceField::Progressive);
    }
}

impl Machine for C64Machine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        self.config.descriptor()
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = matches!(kind, ResetKind::Hard);
        if hard {
            self.frame_number = 0;
        }
        if self.synthetic_cart_mounted {
            self.bus.cart.eject();
            self.synthetic_cart_mounted = false;
        }
        if self.synthetic_disk_mounted {
            self.bus.disk = DiskImage::empty();
            self.synthetic_disk_mounted = false;
        }
        self.bus.reset(hard);
        self.setup_builtin_smoke_if_needed();

        if hard {
            self.cpu.power_on(&mut self.bus);
        } else {
            self.cpu.reset(&mut self.bus);
        }
        self.bus.flush_all();
        // Reset frame_complete triggered during reset dummy reads
        self.bus.vic.frame_complete = false;
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.apply_input(ctx.input);
        self.apply_ram_cheats();

        let target_cycles = self.config.region.cycles_per_frame();
        let mut cycles_executed = 0u64;
        let mut instructions_executed = 0u64;
        self.bus.vic.frame_complete = false;

        // Run until VIC-II wraps raster (or exact frame cycle budget reached)
        let safety_limit = u64::from(target_cycles) + 256;
        while !self.bus.vic.frame_complete && cycles_executed < safety_limit {
            let cyc = self.step_cpu_instruction();
            cycles_executed += u64::from(cyc);
            instructions_executed += 1;
        }
        self.bus.vic.frame_complete = false;
        self.bus.flush_all();

        // Re-apply cheats after frame execution so frozen RAM bytes hold steady
        self.apply_ram_cheats();

        let audio_frames_produced = self.bus.audio.flush_to_sink(ctx.audio, ctx.drc_fill_ratio);

        if ctx.present_video {
            self.present_video(ctx);
        }

        self.frame_number = self.frame_number.wrapping_add(1);
        let persistent_dirty =
            self.bus.disk.dirty || (self.bus.cart.is_easyflash() && self.bus.cart.dirty);

        Ok(FrameStats {
            cycles_executed,
            instructions_executed,
            frame_number: self.frame_number,
            audio_frames_produced,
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
        if max_cycles == 0 {
            return Ok(StepStats::default());
        }
        self.bus.apply_input(ctx.input);
        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut frame_completed = false;
        let mut hit_bp = None;
        self.bus.drive1541_hit_bp = None;
        self.bus.check_drive1541_breakpoints =
            self.config.true_drive_1541 && !self.bus.drive1541_bp_pcs.is_empty();

        while cycles < max_cycles {
            let pc = u32::from(self.cpu.pc);
            if let Some(bp) = self.breakpoints.iter().find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
                    && matches!(bp.kind, BreakpointKind::Execute)
                    && bp.addr == pc
            }) {
                hit_bp = Some(bp.id);
                break;
            }
            if self.bus.check_drive1541_breakpoints {
                let dpc = self.bus.drive1541.cpu.pc;
                if let Some(&(bp_id, _)) = self
                    .bus
                    .drive1541_bp_pcs
                    .iter()
                    .find(|&&(_, addr)| addr == dpc)
                {
                    hit_bp = Some(bp_id);
                    break;
                }
            }
            let c = self.step_cpu_instruction();
            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);
            if let Some(bp_id) = self.bus.drive1541_hit_bp.take() {
                hit_bp = Some(bp_id);
                break;
            }
            if self.bus.vic.frame_complete {
                self.bus.vic.frame_complete = false;
                frame_completed = true;
                self.frame_number = self.frame_number.wrapping_add(1);
                if ctx.present_video {
                    self.present_video(ctx);
                }
                break;
            }
        }
        self.bus.check_drive1541_breakpoints = false;
        self.bus.flush_all();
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
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        self.bus.apply_input(ctx.input);
        let pc = u32::from(self.cpu.pc);
        if let Some(p) = probe {
            self.bus.flush_all();
            let trace = self.cpu.trace_snapshot(&self.bus);
            let mut regs = [0u32; 16];
            regs[0] = u32::from(trace.a);
            regs[1] = u32::from(trace.x);
            regs[2] = u32::from(trace.y);
            regs[3] = u32::from(trace.sp);
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: trace.cycles,
                pc,
                opcode: u32::from(trace.opcode),
                regs,
                flags: u32::from(trace.p),
            });
        }
        self.bus.drive1541_hit_bp = None;
        self.bus.check_drive1541_breakpoints =
            self.config.true_drive_1541 && !self.bus.drive1541_bp_pcs.is_empty();
        let c = self.step_cpu_instruction();
        self.bus.check_drive1541_breakpoints = false;
        self.bus.flush_all();
        let frame_completed = if self.bus.vic.frame_complete {
            self.bus.vic.frame_complete = false;
            self.frame_number = self.frame_number.wrapping_add(1);
            if ctx.present_video {
                self.present_video(ctx);
            }
            true
        } else {
            false
        };
        let hit_breakpoint = self
            .bus
            .drive1541_hit_bp
            .take()
            .or_else(|| {
                self.breakpoints
                    .iter()
                    .find(|bp| {
                        bp.enabled
                            && bp.cpu_id == 0
                            && matches!(bp.kind, BreakpointKind::Execute)
                            && bp.addr == u32::from(self.cpu.pc)
                    })
                    .map(|bp| bp.id)
            })
            .or_else(|| {
                if self.config.true_drive_1541 {
                    let dpc = self.bus.drive1541.cpu.pc;
                    self.bus
                        .drive1541_bp_pcs
                        .iter()
                        .find(|&&(_, addr)| addr == dpc)
                        .map(|&(id, _)| id)
                } else {
                    None
                }
            });

        Ok(StepStats {
            cycles_executed: c,
            instructions_executed: 1,
            frame_completed,
            hit_breakpoint,
        })
    }

    fn mount_media(
        &mut self,
        slot_id: u8,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        let bytes = storage.read_all()?;
        let hash = sha256(&bytes);

        match slot_id {
            media_slots::CARTRIDGE => {
                self.clear_synthetic_media_for_user_mount();
                let backing = if storage.is_writable() {
                    Some(storage)
                } else {
                    None
                };
                self.bus.cart.load_crt(&bytes, backing)?;
                self.media_fingerprints[usize::from(slot_id)] = hash;
                self.recompute_user_media_mounted();
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::EASYFLASH => {
                self.clear_synthetic_media_for_user_mount();
                if bytes.len() >= 64 && &bytes[0..16] == CRT_MAGIC {
                    self.bus.cart.load_crt(&bytes, Some(storage))?;
                } else {
                    return Err(CoreError::InvalidMedia(String::from(
                        "EasyFlash slot 4 expects a valid EasyFlash .crt image",
                    )));
                }
                self.media_fingerprints[usize::from(slot_id)] = hash;
                self.recompute_user_media_mounted();
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::DISK8 => {
                let was_user = self.user_media_mounted;
                if self.synthetic_disk_mounted {
                    self.synthetic_disk_mounted = false;
                }
                let wp = !storage.is_writable();
                self.bus.disk = DiskImage::load(bytes, Some(storage), wp)?;
                self.bus.drive1541.gcr_track.clear();
                self.media_fingerprints[usize::from(slot_id)] = hash;
                self.recompute_user_media_mounted();
                if !was_user {
                    // Initial disk mount from empty/smoke state resets cleanly to HLE Kernal
                    self.clear_synthetic_media_for_user_mount();
                    self.reset(ResetKind::Hard);
                }
                Ok(())
            }
            media_slots::TAPE => {
                self.clear_synthetic_media_for_user_mount();
                self.bus.tape.load(&bytes)?;
                self.media_fingerprints[usize::from(slot_id)] = hash;
                self.recompute_user_media_mounted();
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::PRG => {
                self.clear_synthetic_media_for_user_mount();
                let prg = PrgImage::parse(&bytes)?;
                self.bus.prg = Some(prg);
                self.media_fingerprints[usize::from(slot_id)] = hash;
                self.recompute_user_media_mounted();
                self.reset(ResetKind::Hard);
                Ok(())
            }
            _ => Err(CoreError::InvalidSlot(slot_id)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CARTRIDGE | media_slots::EASYFLASH => {
                self.bus.cart.eject();
                self.synthetic_cart_mounted = false;
                self.media_fingerprints[usize::from(slot_id)] = [0u8; 32];
            }
            media_slots::DISK8 => {
                self.bus.disk = DiskImage::empty();
                self.synthetic_disk_mounted = false;
                self.bus.drive1541.gcr_track.clear();
                self.media_fingerprints[usize::from(slot_id)] = [0u8; 32];
            }
            media_slots::TAPE => {
                self.bus.tape.eject();
                self.media_fingerprints[usize::from(slot_id)] = [0u8; 32];
            }
            media_slots::PRG => {
                self.bus.prg = None;
                self.media_fingerprints[usize::from(slot_id)] = [0u8; 32];
            }
            _ => return Err(CoreError::InvalidSlot(slot_id)),
        }
        self.recompute_user_media_mounted();
        Ok(())
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        let key = slot_id.trim();
        if key.eq_ignore_ascii_case(firmware_ids::KERNAL) {
            if data.len() != firmware_sizes::KERNAL {
                return Err(CoreError::InvalidMedia(format!(
                    "c64-kernal must be exactly {} bytes, got {}",
                    firmware_sizes::KERNAL,
                    data.len()
                )));
            }
            self.bus.kernal_rom.copy_from_slice(&data);
            self.bus.has_byo_kernal = true;
        } else if key.eq_ignore_ascii_case(firmware_ids::BASIC) {
            if data.len() != firmware_sizes::BASIC {
                return Err(CoreError::InvalidMedia(format!(
                    "c64-basic must be exactly {} bytes, got {}",
                    firmware_sizes::BASIC,
                    data.len()
                )));
            }
            self.bus.basic_rom.copy_from_slice(&data);
            self.bus.has_byo_basic = true;
        } else if key.eq_ignore_ascii_case(firmware_ids::CHARGEN) {
            if data.len() != firmware_sizes::CHARGEN {
                return Err(CoreError::InvalidMedia(format!(
                    "c64-chargen must be exactly {} bytes, got {}",
                    firmware_sizes::CHARGEN,
                    data.len()
                )));
            }
            self.bus.chargen_rom.copy_from_slice(&data);
            self.bus.has_byo_chargen = true;
        } else if key.eq_ignore_ascii_case(firmware_ids::DRIVE_1541) {
            if data.len() != firmware_sizes::DRIVE_1541 {
                return Err(CoreError::InvalidMedia(format!(
                    "c64-1541 must be exactly {} bytes, got {}",
                    firmware_sizes::DRIVE_1541,
                    data.len()
                )));
            }
            self.bus
                .drive1541
                .set_byo_rom(Some(data), &mut self.bus.disk);
        } else {
            return Err(CoreError::InvalidState(format!(
                "unknown C64 firmware slot '{slot_id}'"
            )));
        }
        self.reset(ResetKind::Hard);
        Ok(())
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        let sched = C64SchedulerState {
            config: self.config,
            frame_number: self.frame_number,
            media_fingerprints: self.media_fingerprints,
            user_media_mounted: self.user_media_mounted,
            synthetic_disk_mounted: self.synthetic_disk_mounted,
            synthetic_cart_mounted: self.synthetic_cart_mounted,
        };
        writer.write_section_serde("SCHED", 1, &sched)?;
        writer.write_section_bytes("CPU", 1, &self.cpu.to_bytes())?;
        // Dedicated 64 KiB raw `"MAIN_RAM"` section enables RewindBuffer's 4 KiB SparseDirtyXorLz4!
        writer.write_section_bytes("MAIN_RAM", 1, &self.bus.ram[..])?;
        let bus_state = self.bus.save_state();
        writer.write_section_serde("BUS", 1, &bus_state)?;
        // Persist live framebuffer indices so an immediate load+present is bit-exact too
        writer.write_section_bytes("FB", 1, &self.bus.vic.fb_indices[..])?;
        if self.bus.disk.dirty || self.bus.disk.mutated_since_mount {
            writer.write_section_bytes("DISK", 1, &self.bus.disk.data)?;
        }
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        let sched: C64SchedulerState = reader.read_section_exact_version("SCHED", 1)?;
        let (_, cpu_bytes) = reader.read_section_bytes("CPU")?;
        let cpu_arr: [u8; 20] = cpu_bytes.try_into().map_err(|_| {
            CoreError::InvalidState(String::from("invalid C64 CPU SaveState length"))
        })?;
        let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
        if main_ram.len() != C64_RAM_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid C64 MAIN_RAM SaveState length",
            )));
        }
        let bus_state: C64BusState = reader.read_section_exact_version("BUS", 1)?;

        self.config = sched.config;
        self.bus.config = sched.config;
        self.frame_number = sched.frame_number;
        self.media_fingerprints = sched.media_fingerprints;
        self.user_media_mounted = sched.user_media_mounted;
        self.synthetic_disk_mounted = sched.synthetic_disk_mounted;
        self.synthetic_cart_mounted = sched.synthetic_cart_mounted;
        self.cpu = Cpu6502::from_bytes(&cpu_arr);
        self.bus.ram.copy_from_slice(main_ram);
        self.bus.load_state(&bus_state)?;

        if let Ok((_, fb_bytes)) = reader.read_section_bytes("FB") {
            if fb_bytes.len() == self.bus.vic.fb_indices.len() {
                self.bus.vic.fb_indices.copy_from_slice(fb_bytes);
            }
        }
        if let Ok((_, disk_bytes)) = reader.read_section_bytes("DISK") {
            if disk_bytes.len() == self.bus.disk.data.len() {
                self.bus.disk.data.copy_from_slice(disk_bytes);
                self.bus.disk.dirty = true;
                self.bus.disk.sync_from_data();
                self.bus.drive1541.gcr_track.clear();
            }
        } else if self.bus.disk.dirty || self.bus.disk.mutated_since_mount {
            // Rewinding across a `.d64`/`.g64` write to a clean snapshot reverts the disk image!
            self.bus.disk.restore_original();
            self.bus.drive1541.gcr_track.clear();
        }
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        for (i, slot) in out_bitset.iter_mut().enumerate() {
            if i < self.bus.dirty_pages.len() {
                *slot = self.bus.dirty_pages[i];
                self.bus.dirty_pages[i] = 0;
            } else {
                *slot = 0;
            }
        }
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.active_cheats = cheats
            .entries()
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    CheatKind::RamWrite {
                        region_id,
                        addr,
                        ..
                    } if region_id == C64_CHEAT_REGION_RAM && (addr as usize) < C64_RAM_BYTES
                )
            })
            .cloned()
            .collect();
        self.apply_ram_cheats();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus.drive1541.flush_gcr_writes(&mut self.bus.disk);
        self.bus.disk.flush_persistent_storage()?;
        self.bus.cart.flush_persistent_storage()?;
        Ok(())
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        for slot in [
            media_slots::PRG,
            media_slots::CARTRIDGE,
            media_slots::EASYFLASH,
            media_slots::DISK8,
            media_slots::TAPE,
        ] {
            let fp = self.media_fingerprints[usize::from(slot)];
            if fp != [0u8; 32] {
                return fp;
            }
        }
        [0u8; 32]
    }
}
