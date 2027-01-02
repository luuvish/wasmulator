// SPDX-License-Identifier: MIT
//! Complete clean-room Atari 2600 (VCS) & Atari 7800 (ProSystem) system engine
//! ([`AtariMachine`], `SystemId::Atari = 28`) implementing [`wasmulator_core_api::Machine`]
//! and [`wasmulator_core_api::DebugInspector`].

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatEntry, CheatKind, CheatTable, CheatWidth,
    CoreError, CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats,
    InterlaceField, Machine, PixelFormat, ResetKind, SaveStateReader, SaveStateWriter, StepStats,
    SystemDescriptor,
};
use wasmulator_cpu_6502::Cpu6502;
use wasmulator_runtime::{
    sha256, ATARI_CHEAT_REGION_CART_RAM, ATARI_CHEAT_REGION_RAM, ATARI_RIOT_RAM_BASE,
    ATARI_RIOT_RAM_END,
};

use crate::bus::{AtariBus, AtariBusState, A7800_WORK_RAM_BYTES, ATARI_MAIN_RAM_SECTION_BYTES};
use crate::cart::RomCheatPatch;
use crate::profile::{
    firmware_ids, firmware_sizes, media_slots, ActiveAtariHardware, AtariConfig, AtariController,
    AtariModel, AtariPokeyMode, AtariRegion, A2600_CYCLES_PER_LINE, ATARI_HSC_NVRAM_BYTES,
    ATARI_SAVEKEY_EEPROM_BYTES, MARIA_CLOCKS_PER_LINE,
};
use crate::smoke_rom::{build_smoke_rom, scenario_for_config, AtariSmokeScenario};

/// Current `WMLT` SaveState schema version for `SystemId::Atari` (`28`).
pub const ATARI_SCHEMA_VERSION: u16 = 1;

/// Serializable scheduler & configuration section (`"SCHED"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct AtariSchedulerState {
    config: AtariConfig,
    active_hw: ActiveAtariHardware,
    frame_number: u64,
    media_fingerprints: [[u8; 32]; 3],
    user_cart_mounted: bool,
    synthetic_cart_mounted: bool,
}

/// Complete clean-room Atari 2600 / Atari 7800 system engine implementing [`Machine`].
pub struct AtariMachine {
    pub(crate) config: AtariConfig,
    pub(crate) active_hw: ActiveAtariHardware,
    pub(crate) cpu: Cpu6502,
    pub(crate) bus: AtariBus,
    override_scenario: Option<AtariSmokeScenario>,
    user_cart_mounted: bool,
    synthetic_cart_mounted: bool,
    media_fingerprints: [[u8; 32]; 3],
    active_ram_cheats: Vec<CheatEntry>,
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for AtariMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl AtariMachine {
    /// Creates a new default Atari engine (`Auto` -> Atari 2600 NTSC until a `.a78` is mounted).
    pub fn new() -> Self {
        Self::with_config(AtariConfig::default())
    }

    /// Creates a new Atari engine for Web Workers (`WasmulatorAtari`).
    pub fn new_for_wasm() -> Self {
        Self::with_config(AtariConfig::default())
    }

    /// Creates a new Atari engine with explicit [`AtariConfig`].
    pub fn with_config(config: AtariConfig) -> Self {
        let active_hw = Self::resolve_hw(config.model, None);
        let cpu = Self::cpu_for_hw(active_hw);
        let mut machine = Self {
            config,
            active_hw,
            cpu,
            bus: AtariBus::new(config, active_hw),
            override_scenario: None,
            user_cart_mounted: false,
            synthetic_cart_mounted: false,
            media_fingerprints: [[0u8; 32]; 3],
            active_ram_cheats: Vec::new(),
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    /// Creates an Atari engine preconfigured for a specific built-in clean-room smoke scenario.
    pub fn with_smoke_scenario(config: AtariConfig, scenario: AtariSmokeScenario) -> Self {
        let mut m = Self::with_config(config);
        m.override_scenario = Some(scenario);
        m.reset(ResetKind::Hard);
        m
    }

    #[inline]
    fn resolve_hw(model: AtariModel, cart_hw: Option<ActiveAtariHardware>) -> ActiveAtariHardware {
        match model {
            AtariModel::Atari2600 => ActiveAtariHardware::Atari2600,
            AtariModel::Atari7800 => ActiveAtariHardware::Atari7800,
            AtariModel::Auto => cart_hw.unwrap_or(ActiveAtariHardware::Atari2600),
        }
    }

    #[inline]
    fn cpu_for_hw(hw: ActiveAtariHardware) -> Cpu6502 {
        match hw {
            ActiveAtariHardware::Atari2600 => Cpu6502::new_6507(),
            ActiveAtariHardware::Atari7800 => Cpu6502::new_sally(),
        }
    }

    #[inline]
    pub const fn config(&self) -> AtariConfig {
        self.config
    }

    #[inline]
    pub const fn active_hardware(&self) -> ActiveAtariHardware {
        self.active_hw
    }

    #[inline]
    pub const fn cpu(&self) -> &Cpu6502 {
        &self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &AtariBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut AtariBus {
        &mut self.bus
    }

    pub fn set_smoke_scenario(&mut self, scenario: Option<AtariSmokeScenario>) {
        self.override_scenario = scenario;
        self.reset(ResetKind::Hard);
    }

    /// Applies the full 7-field [`AtariConfig`]; returns `true` when a hard reset occurred
    /// (requiring native Rewind history to be cleared).
    pub fn set_config(&mut self, cfg: AtariConfig) -> bool {
        self.bus.flush_audio();
        let prev_hw = self.active_hw;
        let prev_pokey = self.bus.effective_pokey_mode();
        let prev_hsc = self.bus.hsc_active();
        let prev_region = self.config.region;

        self.config = cfg;
        self.bus.config = cfg;
        self.bus.set_region(cfg.region);

        let cart_hw = if self.user_cart_mounted {
            Some(self.bus.cart.hardware)
        } else {
            None
        };
        let new_hw = Self::resolve_hw(cfg.model, cart_hw);
        let new_pokey = self.bus.effective_pokey_mode();
        let new_hsc = self.bus.hsc_active();

        let need_reset = prev_hw != new_hw
            || prev_region != cfg.region
            || prev_pokey != new_pokey
            || prev_hsc != new_hsc;
        if need_reset {
            self.active_hw = new_hw;
            self.reset(ResetKind::Hard);
        }
        need_reset
    }

    pub fn set_model(&mut self, model: AtariModel) -> bool {
        let mut cfg = self.config;
        cfg.model = model;
        self.set_config(cfg)
    }

    pub fn set_region(&mut self, region: AtariRegion) -> bool {
        let mut cfg = self.config;
        cfg.region = region;
        self.set_config(cfg)
    }

    pub fn set_video_options(&mut self, phosphor_blend: bool, artifact_colors: bool) {
        self.config.phosphor_blend = phosphor_blend;
        self.config.artifact_colors = artifact_colors;
        self.bus.config.phosphor_blend = phosphor_blend;
        self.bus.config.artifact_colors = artifact_colors;
    }

    pub fn set_controller(&mut self, controller: AtariController) {
        self.config.controller = controller;
        self.bus.config.controller = controller;
    }

    pub fn set_pokey(&mut self, pokey: AtariPokeyMode) -> bool {
        let mut cfg = self.config;
        cfg.pokey = pokey;
        self.set_config(cfg)
    }

    pub fn set_hsc_enabled(&mut self, enabled: bool) -> bool {
        let mut cfg = self.config;
        cfg.hsc_enabled = enabled;
        self.set_config(cfg)
    }

    /// Returns `true` when writable slot `slot_id` (`1=HSC_NVRAM`, `2=SAVEKEY_EEPROM`) has unsaved writes.
    pub fn media_slot_dirty(&self, slot_id: u8) -> bool {
        match slot_id {
            media_slots::HSC_NVRAM => self.bus.hsc.dirty,
            media_slots::SAVEKEY_EEPROM => self.bus.savekey.dirty,
            _ => false,
        }
    }

    /// Exports persistent bytes for writable slots (`1=HSC_NVRAM`, `2=SAVEKEY_EEPROM`).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::HSC_NVRAM => self.bus.hsc.nvram.to_vec(),
            media_slots::SAVEKEY_EEPROM => self.bus.savekey.data.to_vec(),
            _ => Vec::new(),
        }
    }

    /// Clears the optional local BYO Atari 7800 BIOS slot (`"a7800-bios"`), reverting to direct
    /// clean-room cartridge boot.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id.trim().eq_ignore_ascii_case(firmware_ids::A7800_BIOS) {
            self.bus.byo_bios = None;
            self.reset(ResetKind::Hard);
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown Atari firmware slot '{slot_id}'"
            )))
        }
    }

    /// Serializes active configuration & runtime telemetry as JSON for Web UI synchronization.
    pub fn config_json(&self) -> String {
        let pokey_addr = match self.bus.effective_pokey_mode() {
            AtariPokeyMode::Addr4000 => "4000",
            AtariPokeyMode::Addr0450 => "0450",
            AtariPokeyMode::Auto | AtariPokeyMode::Off => "off",
        };
        format!(
            "{{\"model\":\"{}\",\"active_model\":\"{}\",\"region\":\"{}\",\"phosphor_blend\":{},\"artifact_colors\":{},\"controller\":\"{}\",\"pokey\":\"{}\",\"hsc_enabled\":{},\"byo_bios_loaded\":{},\"pokey_addr\":\"{}\"}}",
            self.config.model.slug(),
            self.active_hw.slug(),
            self.config.region.slug(),
            self.config.phosphor_blend,
            self.config.artifact_colors,
            self.config.controller.slug(),
            self.config.pokey.slug(),
            self.config.hsc_enabled,
            self.bus.byo_bios.is_some(),
            pokey_addr,
        )
    }

    fn setup_builtin_smoke_if_needed(&mut self) {
        if self.user_cart_mounted {
            return;
        }
        let scenario = self
            .override_scenario
            .unwrap_or_else(|| scenario_for_config(self.config));
        let bytes = build_smoke_rom(scenario);
        if self.bus.cart.load(&bytes).is_ok() {
            self.synthetic_cart_mounted = true;
            self.active_hw = Self::resolve_hw(self.config.model, Some(self.bus.cart.hardware));
        }
    }

    fn apply_ram_cheats(&mut self) {
        for entry in &self.active_ram_cheats {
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

            let (byte_count, cmp_mask) = match width {
                CheatWidth::U8 => (1usize, 0x0000_00FFu32),
                CheatWidth::U16 => (2usize, 0x0000_FFFFu32),
                CheatWidth::U32 => (4usize, 0xFFFF_FFFFu32),
            };
            let val_bytes = value.to_le_bytes();

            match region_id {
                ATARI_CHEAT_REGION_RAM => {
                    let read_b = |bus: &AtariBus, a: u32| -> Option<u8> {
                        if !bus.in_maria_mode() {
                            if (ATARI_RIOT_RAM_BASE..=ATARI_RIOT_RAM_END).contains(&a)
                                || (0x0180..=0x01FF).contains(&a)
                            {
                                Some(bus.riot.ram[(a & 0x7F) as usize])
                            } else {
                                None
                            }
                        } else if (0x1800..=0x27FF).contains(&a) {
                            Some(bus.work_ram[(a - 0x1800) as usize])
                        } else if (0x2800..=0x2FFF).contains(&a) {
                            Some(bus.work_ram[0x0800 + (a & 0x07FF) as usize])
                        } else if (0x0040..=0x00FF).contains(&a) || (0x0140..=0x01FF).contains(&a) {
                            Some(bus.work_ram[0x0800 + a as usize])
                        } else if (0x0480..=0x04FF).contains(&a) || (0x0580..=0x05FF).contains(&a) {
                            Some(bus.riot.ram[(a & 0x7F) as usize])
                        } else {
                            None
                        }
                    };

                    if let Some(cmp) = compare {
                        let mut cur = [0u8; 4];
                        let mut ok = true;
                        for (i, slot) in cur.iter_mut().take(byte_count).enumerate() {
                            match read_b(&self.bus, addr.wrapping_add(i as u32)) {
                                Some(b) => *slot = b,
                                None => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if !ok || u32::from_le_bytes(cur) != (cmp & cmp_mask) {
                            continue;
                        }
                    }

                    for (i, &b) in val_bytes.iter().take(byte_count).enumerate() {
                        let a = addr.wrapping_add(i as u32);
                        if !self.bus.in_maria_mode() {
                            if (ATARI_RIOT_RAM_BASE..=ATARI_RIOT_RAM_END).contains(&a)
                                || (0x0180..=0x01FF).contains(&a)
                            {
                                self.bus.riot.ram[(a & 0x7F) as usize] = b;
                                self.bus.dirty_pages[0] |= 1u64 << 1;
                            }
                        } else if (0x1800..=0x27FF).contains(&a) {
                            self.bus.work_ram[(a - 0x1800) as usize] = b;
                            self.bus.dirty_pages[0] |= 1u64 << 0;
                        } else if (0x2800..=0x2FFF).contains(&a) {
                            self.bus.work_ram[0x0800 + (a & 0x07FF) as usize] = b;
                            self.bus.dirty_pages[0] |= 1u64 << 0;
                        } else if (0x0040..=0x00FF).contains(&a) || (0x0140..=0x01FF).contains(&a) {
                            self.bus.work_ram[0x0800 + a as usize] = b;
                            self.bus.dirty_pages[0] |= 1u64 << 0;
                        } else if (0x0480..=0x04FF).contains(&a) || (0x0580..=0x05FF).contains(&a) {
                            self.bus.riot.ram[(a & 0x7F) as usize] = b;
                            self.bus.dirty_pages[0] |= 1u64 << 1;
                        }
                    }
                }
                ATARI_CHEAT_REGION_CART_RAM => {
                    let use_ram_2600 = !self.bus.in_maria_mode()
                        && !matches!(self.bus.cart.mapper_2600, crate::cart::Mapper2600::DpcPlus);
                    if use_ram_2600 {
                        let off = addr as usize;
                        if off + byte_count > self.bus.cart.ram_2600.len() {
                            continue;
                        }
                        if let Some(cmp) = compare {
                            let mut cur = [0u8; 4];
                            cur[..byte_count]
                                .copy_from_slice(&self.bus.cart.ram_2600[off..off + byte_count]);
                            if u32::from_le_bytes(cur) != (cmp & cmp_mask) {
                                continue;
                            }
                        }
                        for (i, &b) in val_bytes.iter().take(byte_count).enumerate() {
                            self.bus.cart.ram_2600[off + i] = b;
                        }
                        self.bus.dirty_pages[0] |= 1u64 << 1;
                    } else {
                        let max_len = if !self.bus.in_maria_mode() {
                            4096 // DPC+ 4 KiB display RAM
                        } else {
                            self.bus.cart.exram.len()
                        };
                        let off = addr as usize;
                        if off + byte_count > max_len {
                            continue;
                        }
                        if let Some(cmp) = compare {
                            let mut cur = [0u8; 4];
                            cur[..byte_count]
                                .copy_from_slice(&self.bus.cart.exram[off..off + byte_count]);
                            if u32::from_le_bytes(cur) != (cmp & cmp_mask) {
                                continue;
                            }
                        }
                        for (i, &b) in val_bytes.iter().take(byte_count).enumerate() {
                            let idx = off + i;
                            self.bus.cart.exram[idx] = b;
                            self.bus.dirty_pages[0] |= 1u64 << (2 + (idx >> 12));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    #[inline]
    fn step_cpu_instruction(&mut self) -> u32 {
        // MARIA DLI NMI is sampled cycle-accurately via `Bus6502::poll_nmi_line()` inside `Cpu6502`.
        self.cpu.step_exact(&mut self.bus)
    }

    #[inline]
    fn frame_completed(&self) -> bool {
        if self.bus.in_maria_mode() {
            self.bus.maria.frame_complete
        } else {
            self.bus.tia.frame_complete
        }
    }

    #[inline]
    fn clear_frame_completed(&mut self) {
        self.bus.tia.frame_complete = false;
        self.bus.maria.frame_complete = false;
    }

    fn present_video(&mut self, ctx: &mut FrameContext<'_>) {
        if self.bus.in_maria_mode() {
            let (w, h) = self.bus.maria.active_dimensions();
            if let Some(surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
                let stride = surface.stride_bytes as usize;
                let _ = self.bus.maria.render_rgba_to(
                    &self.bus.palettes,
                    self.config.artifact_colors,
                    surface.pixels,
                    stride,
                );
            }
            ctx.video
                .present(0, w, h, PixelFormat::Rgba8888, InterlaceField::Progressive);
        } else {
            let w = crate::profile::A2600_WIDTH;
            let h = self
                .bus
                .tia
                .presented_height
                .min(crate::profile::A2600_PAL_HEIGHT);
            if let Some(surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
                let stride = surface.stride_bytes as usize;
                let _ = self.bus.tia.render_rgba_to(
                    &self.bus.palettes,
                    self.config.phosphor_blend,
                    surface.pixels,
                    stride,
                );
            }
            ctx.video
                .present(0, w, h, PixelFormat::Rgba8888, InterlaceField::Progressive);
        }
    }
}

impl Machine for AtariMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        AtariConfig::descriptor_for(self.active_hw, self.config.region)
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = matches!(kind, ResetKind::Hard);
        if hard {
            self.frame_number = 0;
        }
        if self.synthetic_cart_mounted && !self.user_cart_mounted {
            self.bus.cart.eject();
            self.synthetic_cart_mounted = false;
        }
        self.setup_builtin_smoke_if_needed();
        if self.user_cart_mounted {
            self.active_hw = Self::resolve_hw(self.config.model, Some(self.bus.cart.hardware));
        } else if !self.synthetic_cart_mounted {
            self.active_hw = Self::resolve_hw(self.config.model, None);
        }
        self.bus.reset(hard, self.active_hw);
        self.cpu = Self::cpu_for_hw(self.active_hw);
        if hard {
            self.cpu.power_on(&mut self.bus);
        } else {
            self.cpu.reset(&mut self.bus);
        }
        self.bus.flush_audio();
        self.clear_frame_completed();
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.apply_input(ctx.input);
        self.apply_ram_cheats();

        let lines = u64::from(self.config.region.lines_per_frame());
        let safety_cycles = if self.bus.in_maria_mode() {
            lines * u64::from(MARIA_CLOCKS_PER_LINE / 4 + 2) + 512
        } else {
            (lines + 40) * u64::from(A2600_CYCLES_PER_LINE) + 512
        };

        let mut cycles_executed = 0u64;
        let mut instructions_executed = 0u64;
        self.clear_frame_completed();

        while !self.frame_completed() && cycles_executed < safety_cycles {
            let cyc = self.step_cpu_instruction();
            cycles_executed += u64::from(cyc);
            instructions_executed += 1;
        }
        self.clear_frame_completed();
        self.bus.flush_audio();

        // Hold frozen RAM cheats steady after frame execution
        self.apply_ram_cheats();

        let audio_frames_produced = self.bus.audio.flush_to_sink(ctx.audio, ctx.drc_fill_ratio);
        if ctx.present_video {
            self.present_video(ctx);
        }

        self.frame_number = self.frame_number.wrapping_add(1);
        let persistent_dirty = self.bus.hsc.dirty || self.bus.savekey.dirty;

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

        let addr_mask = u32::from(self.cpu.address_mask());
        while cycles < max_cycles {
            let pc = u32::from(self.cpu.pc) & addr_mask;
            if let Some(bp) = self.breakpoints.iter().find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
                    && matches!(bp.kind, BreakpointKind::Execute)
                    && (bp.addr & addr_mask) == pc
            }) {
                hit_bp = Some(bp.id);
                break;
            }
            let c = self.step_cpu_instruction();
            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);
            if self.frame_completed() {
                self.clear_frame_completed();
                frame_completed = true;
                self.frame_number = self.frame_number.wrapping_add(1);
                if ctx.present_video {
                    self.present_video(ctx);
                }
                break;
            }
        }
        self.bus.flush_audio();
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
        let c = self.step_cpu_instruction();
        self.bus.flush_audio();
        let _ = self.bus.audio.flush_to_sink(ctx.audio, ctx.drc_fill_ratio);
        let frame_completed = if self.frame_completed() {
            self.clear_frame_completed();
            self.frame_number = self.frame_number.wrapping_add(1);
            if ctx.present_video {
                self.present_video(ctx);
            }
            true
        } else {
            false
        };
        let addr_mask = u32::from(self.cpu.address_mask());
        let hit_breakpoint = self
            .breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
                    && matches!(bp.kind, BreakpointKind::Execute)
                    && (bp.addr & addr_mask) == (u32::from(self.cpu.pc) & addr_mask)
            })
            .map(|bp| bp.id);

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
                self.bus.cart.load(&bytes)?;
                self.user_cart_mounted = true;
                self.synthetic_cart_mounted = false;
                self.media_fingerprints[usize::from(slot_id)] = hash;

                // Apply `.a78` auto-detected hardware profile / region / controller / artifact mode in Auto mode
                self.active_hw = Self::resolve_hw(self.config.model, Some(self.bus.cart.hardware));
                if self.config.model == AtariModel::Auto {
                    if let Some(det_reg) = self.bus.cart.detected_region {
                        self.config.region = det_reg;
                        self.bus.config.region = det_reg;
                    }
                    if let Some(det_ctrl) = self.bus.cart.detected_controller {
                        self.config.controller = det_ctrl;
                        self.bus.config.controller = det_ctrl;
                    }
                    if self.bus.cart.a78_header.is_some() {
                        self.config.artifact_colors = self.bus.cart.detected_artifact;
                        self.bus.config.artifact_colors = self.bus.cart.detected_artifact;
                        if self.bus.cart.detected_hsc {
                            self.config.hsc_enabled = true;
                            self.bus.config.hsc_enabled = true;
                        }
                    }
                }
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::HSC_NVRAM => {
                if bytes.len() > ATARI_HSC_NVRAM_BYTES * 2 {
                    return Err(CoreError::InvalidMedia(format!(
                        "High Score Cart NVRAM expects up to {ATARI_HSC_NVRAM_BYTES} bytes, got {}",
                        bytes.len()
                    )));
                }
                let backing = if storage.is_writable() {
                    Some(storage)
                } else {
                    None
                };
                self.bus.hsc.load_storage(&bytes, backing);
                self.media_fingerprints[usize::from(slot_id)] = hash;
                self.bus.dirty_pages[0] |= 1u64 << 10;
                Ok(())
            }
            media_slots::SAVEKEY_EEPROM => {
                if bytes.len() > ATARI_SAVEKEY_EEPROM_BYTES * 2 {
                    return Err(CoreError::InvalidMedia(format!(
                        "SaveKey EEPROM expects up to {ATARI_SAVEKEY_EEPROM_BYTES} bytes, got {}",
                        bytes.len()
                    )));
                }
                let backing = if storage.is_writable() {
                    Some(storage)
                } else {
                    None
                };
                self.bus.savekey.load_storage(&bytes, backing);
                self.media_fingerprints[usize::from(slot_id)] = hash;
                Ok(())
            }
            _ => Err(CoreError::InvalidSlot(slot_id)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CARTRIDGE => {
                self.bus.cart.eject();
                self.user_cart_mounted = false;
                self.synthetic_cart_mounted = false;
                self.media_fingerprints[usize::from(slot_id)] = [0u8; 32];
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::HSC_NVRAM => {
                self.bus.hsc.eject();
                self.media_fingerprints[usize::from(slot_id)] = [0u8; 32];
                Ok(())
            }
            media_slots::SAVEKEY_EEPROM => {
                self.bus.savekey.eject();
                self.media_fingerprints[usize::from(slot_id)] = [0u8; 32];
                Ok(())
            }
            _ => Err(CoreError::InvalidSlot(slot_id)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        if !slot_id.trim().eq_ignore_ascii_case(firmware_ids::A7800_BIOS) {
            return Err(CoreError::InvalidState(format!(
                "unknown Atari firmware slot '{slot_id}'"
            )));
        }
        if data.len() != firmware_sizes::A7800_NTSC_BIOS
            && data.len() != firmware_sizes::A7800_PAL_BIOS
        {
            return Err(CoreError::InvalidMedia(format!(
                "a7800-bios must be {} bytes (NTSC) or {} bytes (PAL), got {}",
                firmware_sizes::A7800_NTSC_BIOS,
                firmware_sizes::A7800_PAL_BIOS,
                data.len()
            )));
        }
        self.bus.byo_bios = Some(data);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        let sched = AtariSchedulerState {
            config: self.config,
            active_hw: self.active_hw,
            frame_number: self.frame_number,
            media_fingerprints: self.media_fingerprints,
            user_cart_mounted: self.user_cart_mounted,
            synthetic_cart_mounted: self.synthetic_cart_mounted,
        };
        writer.write_section_serde("SCHED", 1, &sched)?;
        writer.write_section_bytes("CPU", 1, &self.cpu.to_bytes())?;
        // Dedicated 28 KiB raw `"MAIN_RAM"` section enables RewindBuffer 4 KiB SparseDirtyXorLz4!
        let main_ram = self.bus.pack_main_ram();
        writer.write_section_bytes("MAIN_RAM", 1, &main_ram)?;
        let bus_state = self.bus.save_state();
        writer.write_section_serde("BUS", 1, &bus_state)?;
        // Persist live framebuffer indices & phosphor history so load+present is bit-exact
        if self.bus.in_maria_mode() {
            writer.write_section_bytes("FB_MARIA", 1, &self.bus.maria.fb_indices[..])?;
            let line_flags: Vec<u8> = self.bus.maria.line_is_320.iter().map(|&b| u8::from(b)).collect();
            writer.write_section_bytes("MARIA320", 1, &line_flags)?;
        } else {
            writer.write_section_bytes("FB_TIA", 1, &self.bus.tia.fb_indices[..])?;
            if self.config.phosphor_blend {
                let mut prev_bytes = Vec::with_capacity(self.bus.tia.prev_rgba.len() * 4);
                for &px in self.bus.tia.prev_rgba.iter() {
                    prev_bytes.extend_from_slice(&px.to_le_bytes());
                }
                writer.write_section_bytes("PHOSPHOR", 1, &prev_bytes)?;
            }
        }
        // Always save non-erased SaveKey EEPROM contents (independent of `dirty` flag so
        // saves survive `flush_persistent_storage()` and clean states roll back on rewind).
        if self.bus.savekey.data.iter().any(|&b| b != 0xFF) {
            writer.write_section_bytes("SAVEKEY", 1, &self.bus.savekey.data[..])?;
        }
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        let sched: AtariSchedulerState = reader.read_section_exact_version("SCHED", 1)?;
        let (_, cpu_bytes) = reader.read_section_bytes("CPU")?;
        let cpu_arr: [u8; 20] = cpu_bytes.try_into().map_err(|_| {
            CoreError::InvalidState(String::from("invalid Atari CPU SaveState length"))
        })?;
        let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
        if main_ram.len() != ATARI_MAIN_RAM_SECTION_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid Atari MAIN_RAM SaveState length",
            )));
        }
        let bus_state: AtariBusState = reader.read_section_exact_version("BUS", 1)?;

        self.config = sched.config;
        self.bus.config = sched.config;
        self.active_hw = sched.active_hw;
        self.frame_number = sched.frame_number;
        self.media_fingerprints = sched.media_fingerprints;
        self.user_cart_mounted = sched.user_cart_mounted;
        self.synthetic_cart_mounted = sched.synthetic_cart_mounted;

        self.cpu = Cpu6502::from_bytes(&cpu_arr);
        let _ = self.bus.unpack_main_ram(main_ram);
        self.bus.load_state(&bus_state);

        if let Ok((_, fb)) = reader.read_section_bytes("FB_MARIA") {
            if fb.len() == self.bus.maria.fb_indices.len() {
                self.bus.maria.fb_indices.copy_from_slice(fb);
            }
        }
        if let Ok((_, flags)) = reader.read_section_bytes("MARIA320") {
            if flags.len() == self.bus.maria.line_is_320.len() {
                for (dst, &b) in self.bus.maria.line_is_320.iter_mut().zip(flags.iter()) {
                    *dst = b != 0;
                }
            }
        }
        if let Ok((_, fb)) = reader.read_section_bytes("FB_TIA") {
            if fb.len() == self.bus.tia.fb_indices.len() {
                self.bus.tia.fb_indices.copy_from_slice(fb);
            }
        }
        if let Ok((_, prev)) = reader.read_section_bytes("PHOSPHOR") {
            if prev.len() == self.bus.tia.prev_rgba.len() * 4 {
                for (i, chunk) in prev.chunks_exact(4).enumerate() {
                    self.bus.tia.prev_rgba[i] =
                        u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
        }
        if let Ok((_, sk)) = reader.read_section_bytes("SAVEKEY") {
            if sk.len() == self.bus.savekey.data.len() && self.bus.savekey.data[..] != *sk {
                self.bus.savekey.data.copy_from_slice(sk);
                self.bus.savekey.dirty = true;
            }
        } else if self.bus.savekey.data.iter().any(|&b| b != 0xFF) {
            // Absent SAVEKEY section means SaveKey was completely erased (0xFF) in the snapshot;
            // roll back any subsequent writes!
            self.bus.savekey.data.fill(0xFF);
            self.bus.savekey.dirty = true;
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
        self.active_ram_cheats.clear();
        let mut rom_patches = Vec::new();
        for e in cheats.entries() {
            if !e.enabled {
                continue;
            }
            match e.kind {
                CheatKind::RamWrite {
                    region_id, addr, ..
                } if (region_id == ATARI_CHEAT_REGION_RAM && addr <= 0x2FFF)
                    || (region_id == ATARI_CHEAT_REGION_CART_RAM && addr <= 0x7FFF) =>
                {
                    self.active_ram_cheats.push(e.clone());
                }
                CheatKind::RomCompareReplace {
                    addr,
                    value,
                    compare,
                } => {
                    rom_patches.push(RomCheatPatch {
                        addr,
                        value,
                        compare,
                    });
                }
                _ => {}
            }
        }
        self.bus.cart.apply_rom_patches(&rom_patches);
        self.apply_ram_cheats();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus.hsc.flush()?;
        self.bus.savekey.flush()?;
        Ok(())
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
        let _ = A7800_WORK_RAM_BYTES;
        [0u8; 32]
    }
}
