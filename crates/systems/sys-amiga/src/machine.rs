// SPDX-License-Identifier: MIT
//! Complete clean-room Commodore Amiga 500 (OCS/ECS MC68000) & Amiga 1200 (AGA MC68020)
//! system engine ([`AmigaMachine`]) implementing [`wasmulator_core_api::Machine`] and
//! [`wasmulator_core_api::DebugInspector`].

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatKind, CheatTable, CheatWidth, CoreError,
    CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats, Machine,
    MemoryBlockStorage, PixelFormat, ResetKind, SaveStateReader, SaveStateWriter, StepStats,
    SystemDescriptor, SystemId,
};
use wasmulator_cpu_m68k::{BusM68k, CpuM68k020Core, M68kSaveState};
use wasmulator_runtime::{
    sha256, AMIGA_CHEAT_REGION_CHIP_RAM, AMIGA_CHEAT_REGION_FAST_RAM, AMIGA_CHEAT_REGION_SLOW_RAM,
};

use crate::audio::PaulaAudioSaveState;
use crate::blitter::AmigaBlitter;
use crate::bus::{int_bits, AmigaBus, CustomControlSaveState};
use crate::cia::{AmigaKeyboard, Cia8520};
use crate::copper::AmigaCopper;
use crate::hle_kickstart::{
    build_hle_kickstart_rom, try_dispatch_hle_hypercall, HleKickstartState,
};
use crate::input::AmigaInputState;
use crate::profile::{
    firmware_ids, media_slots, AmigaAudioFilterMode, AmigaConfig, AmigaDeinterlaceMode, AmigaModel,
    AmigaRegion, AMIGA_CCK_PER_LINE, AMIGA_KICKSTART_256K, AMIGA_KICKSTART_512K,
};
use crate::smoke_rom::{build_data_adf, build_smoke_adf, build_smoke_hdf, AmigaSmokeScenario};
use crate::storage::{AutoconfigController, GayleIdeSaveState, PaulaFloppySaveState};
use crate::video::AmigaVideoSaveState;

/// Canonical `WMLT` SaveState schema version for `SystemId::Amiga = 26`.
pub const AMIGA_SCHEMA_VERSION: u16 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct AmigaMetaSaveState {
    frame_number: u64,
    config: AmigaConfig,
    current_scanline: u16,
    using_byo_kickstart: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct AmigaCiaSaveState {
    ciaa: Cia8520,
    ciab: Cia8520,
    keyboard: AmigaKeyboard,
    autoconfig: AutoconfigController,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct AmigaStorageSaveState {
    floppy: PaulaFloppySaveState,
    ide: GayleIdeSaveState,
}

/// Complete Commodore Amiga 500 / 1200 system engine implementing [`Machine`] & [`DebugInspector`].
pub struct AmigaMachine {
    pub(crate) config: AmigaConfig,
    pub(crate) cpu: CpuM68k020Core,
    pub(crate) bus: AmigaBus,
    pub(crate) frame_number: u64,
    current_scanline: u16,
    step_cycle_rem: u32,
    active_cheats: CheatTable,
    media_fingerprint: [u8; 32],
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for AmigaMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl AmigaMachine {
    /// Creates a new Commodore Amiga 500 PAL (512K Chip / 512K Slow / 0M Fast) with
    /// clean-room HLE Kickstart boot stub.
    pub fn new() -> Self {
        Self::with_config(AmigaConfig::default())
    }

    /// Constructor used by `WasmulatorAmiga` (`export_wasm_machine!`).
    pub fn new_for_wasm() -> Self {
        Self::new()
    }

    /// Creates a new Amiga machine for `model` (`Amiga500` or `Amiga1200`) using canonical defaults.
    pub fn for_model(model: AmigaModel) -> Self {
        Self::with_config(AmigaConfig::for_model(model))
    }

    /// Creates a new Amiga machine with explicit [`AmigaConfig`].
    pub fn with_config(config: AmigaConfig) -> Self {
        let norm = config.normalized();
        let cpu = Self::make_cpu(norm.model);
        let bus = AmigaBus::new(norm);
        let mut machine = Self {
            config: norm,
            cpu,
            bus,
            frame_number: 0,
            current_scanline: 0,
            step_cycle_rem: 0,
            active_cheats: CheatTable::new(),
            media_fingerprint: [0u8; 32],
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    #[inline]
    fn make_cpu(model: AmigaModel) -> CpuM68k020Core {
        match model {
            AmigaModel::Amiga500 => CpuM68k020Core::new_68000(),
            AmigaModel::Amiga1200 => CpuM68k020Core::new_68020(),
        }
    }

    // =========================================================================
    // Accessors & Runtime Configuration
    // =========================================================================

    #[inline]
    pub const fn config(&self) -> AmigaConfig {
        self.config
    }

    #[inline]
    pub const fn model(&self) -> AmigaModel {
        self.config.model
    }

    #[inline]
    pub const fn region(&self) -> AmigaRegion {
        self.config.region
    }

    #[inline]
    pub const fn cpu(&self) -> &CpuM68k020Core {
        &self.cpu
    }

    #[inline]
    pub fn cpu_mut(&mut self) -> &mut CpuM68k020Core {
        &mut self.cpu
    }

    #[inline]
    pub const fn bus(&self) -> &AmigaBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut AmigaBus {
        &mut self.bus
    }

    #[inline]
    pub const fn current_scanline(&self) -> u16 {
        self.current_scanline
    }

    /// Atomically applies full [`AmigaConfig`].
    /// Returns `true` when hardware topology (model/region/RAM) changed and a hard reset occurred
    /// (callers in WASM bridge must call `clear_rewind()`).
    pub fn set_config(&mut self, config: AmigaConfig) -> bool {
        let next = config.normalized();
        let hw_changed = self.config.hardware_differs(next);
        let model_changed = self.config.model != next.model;
        self.config = next;
        if hw_changed {
            if model_changed {
                self.cpu = Self::make_cpu(next.model);
            }
            self.bus.reconfigure_hardware(next);
            self.reset(ResetKind::Hard);
            true
        } else {
            self.bus.apply_live_options(next);
            false
        }
    }

    /// Configures hardware model & RAM sizes (`chip_ram_kb`, `slow_ram_kb`, `fast_ram_mb`).
    /// Returns `true` if hardware changed & reset occurred.
    pub fn set_model(
        &mut self,
        model: AmigaModel,
        chip_ram_kb: u16,
        slow_ram_kb: u16,
        fast_ram_mb: u8,
    ) -> bool {
        let mut next = self.config;
        next.model = model;
        next.chip_ram_kb = chip_ram_kb;
        next.slow_ram_kb = slow_ram_kb;
        next.fast_ram_mb = fast_ram_mb;
        self.set_config(next)
    }

    /// Switches PAL (`50.00 Hz`) / NTSC (`59.94 Hz`). Returns `true` if region changed.
    pub fn set_region(&mut self, region: AmigaRegion) -> bool {
        let mut next = self.config;
        next.region = region;
        self.set_config(next)
    }

    /// Updates Bob/Weave deinterlacing mode live without resetting guest RAM or rewind.
    pub fn set_deinterlace(&mut self, mode: AmigaDeinterlaceMode) {
        self.config.deinterlace = mode;
        self.bus.apply_live_options(self.config);
    }

    /// Updates A500 audio filter mode (`auto`/`on`/`off`) & stereo separation (`0..=100`) live.
    pub fn set_audio_options(&mut self, filter: AmigaAudioFilterMode, stereo_separation: u8) {
        self.config.audio_filter = filter;
        self.config.stereo_separation = stereo_separation.min(100);
        self.bus.apply_live_options(self.config);
    }

    /// Toggles floppy turbo-seek speed live without resetting.
    pub fn set_floppy_turbo(&mut self, enabled: bool) {
        self.config.floppy_turbo = enabled;
        self.bus.apply_live_options(self.config);
    }

    /// Toggles CD32 7-button serial pad protocol on Port 1 live without resetting.
    pub fn set_cd32_pad(&mut self, enabled: bool) {
        self.config.cd32_pad = enabled;
        self.bus.apply_live_options(self.config);
    }

    /// Returns whether media slot `slot_id` (`0..=3 = DF0..DF3`, `4 = HDF0`) has unsaved writes.
    pub fn media_slot_dirty(&self, slot_id: u8) -> bool {
        match slot_id {
            media_slots::DF0..=media_slots::DF3 => {
                self.bus.floppy.drives[usize::from(slot_id)].dirty
            }
            media_slots::HDF0 => self.bus.ide.is_dirty(),
            _ => false,
        }
    }

    /// Returns JSON Copy-on-Write HDD telemetry matching `#87` & `apps/web`:
    /// `{"mounted":bool,"dirty_blocks":u32,"total_overlay_bytes":u64,"base_size_bytes":u64}`.
    pub fn cow_stats_json(&self) -> String {
        self.bus.ide.cow_stats_json()
    }

    /// Imports sparse `WCOV` v1 CoW overlay bytes onto `HDF0` (`slot_id == 4`).
    /// Empty slice resets the overlay to 0 dirty blocks.
    pub fn import_cow_overlay(&mut self, slot_id: u8, bytes: &[u8]) -> Result<(), CoreError> {
        if slot_id != media_slots::HDF0 {
            return Err(CoreError::InvalidSlot(slot_id));
        }
        self.bus.ide.import_cow_overlay(bytes)?;
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Exports sparse `WCOV` v1 CoW overlay bytes for `HDF0` (`slot_id == 4`).
    pub fn export_cow_overlay(&self, slot_id: u8) -> Vec<u8> {
        if slot_id == media_slots::HDF0 {
            self.bus.ide.export_cow_overlay()
        } else {
            Vec::new()
        }
    }

    /// Exports persistent bytes for writable media slot (`0..=3 = DF0..DF3 .adf`, `4 = HDF0 WCOV`).
    pub fn export_media_bytes(&mut self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::DF0..=media_slots::DF3 => {
                self.bus.floppy.drives[usize::from(slot_id)].export_bytes()
            }
            media_slots::HDF0 => self.bus.ide.export_cow_overlay(),
            _ => Vec::new(),
        }
    }

    /// Unmounts an optional BYO Kickstart ROM (`"amiga-kickstart"`), cleanly restoring the
    /// built-in HLE Kickstart boot stub and hard-resetting.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id != firmware_ids::KICKSTART {
            return Err(CoreError::InvalidMedia(format!(
                "unknown Amiga firmware slot '{slot_id}'"
            )));
        }
        self.bus.using_byo_kickstart = false;
        self.bus.kickstart_rom = build_hle_kickstart_rom(self.config);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Configures and loads one of the 5 built-in clean-room `tests/suites/amiga.toml` smoke cases!
    pub fn load_smoke_scenario(&mut self, scenario: AmigaSmokeScenario) -> Result<(), CoreError> {
        self.set_config(scenario.config());
        let df0 = build_smoke_adf(scenario);
        self.mount_media(
            media_slots::DF0,
            Box::new(MemoryBlockStorage::new_writable(df0)),
        )?;
        if matches!(scenario, AmigaSmokeScenario::AdfMultidriveCowHdf) {
            let df1 = build_data_adf("WASMULATOR-DF1-DATA");
            self.mount_media(
                media_slots::DF1,
                Box::new(MemoryBlockStorage::new_writable(df1)),
            )?;
            let hdf = build_smoke_hdf(256);
            self.mount_media(
                media_slots::HDF0,
                Box::new(MemoryBlockStorage::new_read_only(hdf)),
            )?;
        }
        self.reset(ResetKind::Hard);
        Ok(())
    }

    // =========================================================================
    // Internal CPU / Scanline Execution & Cheats
    // =========================================================================

    fn step_one_cpu_instruction(&mut self) -> u32 {
        if let Some(cyc) = try_dispatch_hle_hypercall(&mut self.cpu, &mut self.bus) {
            return cyc;
        }
        self.cpu.step(&mut self.bus)
    }

    /// Executes a scanline horizontal segment (`seg_cck` color clocks starting at `h_start`),
    /// updating live `beam_hpos` dynamically across `0..=226` for `VHPOSR` polling loops, and
    /// sub-stepping chipset pacing cleanly during active Blitter / `BLTPRI` contention so no
    /// remaining segment CPU cycles are discarded when Blitter finishes mid-segment.
    fn run_scanline_segment(&mut self, h_start: u16, seg_cck: u32, cpu_shift: u32) -> (u64, u64) {
        let mut ran_cycles = 0u64;
        let mut ran_instrs = 0u64;
        let mut cck_done = 0u32;

        // Fast path when Blitter is idle: run full segment CPU budget with live `beam_hpos`
        // tracking, then step chipset once (dropping into sub-stepping immediately if CPU starts
        // a blit mid-segment!).
        while cck_done < seg_cck {
            if self.bus.should_yield() {
                // BLTPRI (Blitter Nasty): advance chipset in 4-CCK slices while Blitter holds
                // the Chip bus, immediately resuming CPU for any remaining segment CCK once done!
                let slice = (seg_cck - cck_done).min(4);
                self.bus.beam_hpos = h_start.saturating_add(cck_done as u16).min(226);
                self.bus.step_chipset_cck(slice);
                cck_done += slice;
                continue;
            }

            // Use 8-CCK sub-slices while a Blitter operation is active for responsive BBUSY/CIA
            // updates, or the full remaining segment when Blitter is idle (zero hot-loop overhead!).
            let slice_cck = if self.bus.blitter.busy {
                (seg_cck - cck_done).min(8)
            } else {
                seg_cck - cck_done
            };
            let slice_budget = u64::from(slice_cck << cpu_shift);
            let mut slice_ran = 0u64;
            let slice_h0 = h_start.saturating_add(cck_done as u16);

            // Bit-exact O(1) fast-path when CPU is sitting in `STOP` with no unmasked IRQ pending:
            // `CpuM68k::step` does nothing except add 4 cycles per step until chipset raises an IRQ.
            let irq_lvl = self.bus.irq_level();
            let stopped_idle = match &self.cpu {
                CpuM68k020Core::Mc68000(c) => {
                    (c.stopped || c.halted)
                        && (irq_lvl == 0 || (irq_lvl != 7 && irq_lvl <= ((c.sr >> 8) & 7) as u8))
                }
                CpuM68k020Core::Mc68020(c) => {
                    (c.stopped || c.halted)
                        && (irq_lvl == 0 || (irq_lvl != 7 && irq_lvl <= ((c.sr >> 8) & 7) as u8))
                }
            };
            if stopped_idle {
                let n_steps = slice_budget.div_ceil(4);
                let add_cyc = n_steps * 4;
                match &mut self.cpu {
                    CpuM68k020Core::Mc68000(c) => {
                        c.total_cycles = c.total_cycles.wrapping_add(add_cyc);
                    }
                    CpuM68k020Core::Mc68020(c) => {
                        c.total_cycles = c.total_cycles.wrapping_add(add_cyc);
                    }
                }
                ran_cycles += add_cyc;
                ran_instrs += n_steps;
                self.bus.step_chipset_cck(slice_cck);
                cck_done += slice_cck;
                continue;
            }

            while slice_ran < slice_budget {
                self.bus.beam_hpos = slice_h0
                    .saturating_add((slice_ran >> cpu_shift) as u16)
                    .min(226);
                if self.bus.should_yield() {
                    break;
                }
                let c = self.step_one_cpu_instruction();
                let step_c = u64::from(c.max(1));
                slice_ran += step_c;
                ran_cycles += step_c;
                ran_instrs += 1;
                if self.bus.blitter.busy && slice_cck > 8 && slice_ran < slice_budget {
                    // CPU just started a blit mid-segment -> break to step chipset promptly!
                    break;
                }
            }

            let cck_elapsed = if slice_ran >= slice_budget {
                slice_cck
            } else {
                ((slice_ran >> cpu_shift) as u32).clamp(1, slice_cck)
            };
            self.bus.step_chipset_cck(cck_elapsed);
            cck_done += cck_elapsed;
        }

        self.bus.beam_hpos = h_start
            .saturating_add(seg_cck.saturating_sub(1) as u16)
            .min(226);
        (ran_cycles, ran_instrs)
    }

    /// Checks whether `pc` matches any enabled execute breakpoint on CPU #0.
    #[inline]
    fn match_execute_breakpoint(&self, pc: u32) -> Option<u32> {
        if self.breakpoints.is_empty() {
            return None;
        }
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled && bp.cpu_id == 0 && bp.kind == BreakpointKind::Execute && bp.addr == pc
            })
            .map(|bp| bp.id)
    }

    /// Advances beam, Copper, chipset, floppy DMA, scanline rendering, and VBlank on line wrap
    /// for GDB single-step (`step_instruction`) and cycle-stepping (`step_cycles`)!
    /// Returns `true` if a frame boundary (VBlank) completed.
    fn advance_beam_for_debug_step(&mut self, cpu_cycles: u32, ctx: &mut FrameContext<'_>) -> bool {
        let cpu_per_cck = self.config.model.cpu_cycles_per_cck().max(1);
        let total_cpu = self.step_cycle_rem.saturating_add(cpu_cycles);
        let mut rem_cck = total_cpu / cpu_per_cck;
        self.step_cycle_rem = total_cpu % cpu_per_cck;
        if rem_cck == 0 {
            return false;
        }

        let mut frame_completed = false;
        let line_len = AMIGA_CCK_PER_LINE as u16;

        while rem_cck > 0 {
            let cur_h = self.bus.beam_hpos;
            let to_eol = u32::from(line_len.saturating_sub(cur_h).max(1));
            let chunk = rem_cck.min(to_eol);
            let next_h = cur_h.saturating_add(chunk as u16);

            self.bus.step_chipset_cck(chunk);
            self.bus.beam_hpos = next_h.min(226);
            self.bus.step_copper_in_span(cur_h, next_h.min(226), 64);

            if next_h >= line_len {
                // Render completed scanline & advance to next line (or VBlank wrap).
                let line = self.current_scanline;
                let dmacon = self.bus.dmacon;
                self.bus
                    .video
                    .render_scanline(line, dmacon, &self.bus.chip_ram, ctx.present_video);

                let next_line = line.saturating_add(1);
                let total_lines = self.bus.lines_per_frame();
                if next_line >= total_lines {
                    self.bus.video.end_frame(ctx.present_video);
                    if ctx.present_video {
                        let w = self.bus.video.active_width;
                        let h = self.bus.video.active_height;
                        let field = self.bus.video.interlace_field();
                        if let Some(surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888)
                        {
                            let src = self.bus.video.active_framebuffer_slice();
                            let copy_len = surface.pixels.len().min(src.len());
                            surface.pixels[..copy_len].copy_from_slice(&src[..copy_len]);
                        }
                        ctx.video.present(0, w, h, PixelFormat::Rgba8888, field);
                    }
                    let _ = self.bus.audio.flush_to_sink(ctx.drc_fill_ratio, ctx.audio);
                    self.frame_number = self.frame_number.wrapping_add(1);
                    self.bus.frame_counter_rtc = self.bus.frame_counter_rtc.wrapping_add(1);

                    // Start-of-frame VBlank events (line 0)
                    let chip_mask = self.bus.chip_ram_mask() & !1;
                    self.bus.copper.moves_this_frame = 0;
                    if (self.bus.dmacon & 0x0280) == 0x0280 {
                        self.bus.copper.on_vblank_start(chip_mask);
                    }
                    self.bus.video.begin_frame();
                    self.bus.ciaa.tick_tod();
                    self.bus.intreq |= int_bits::VERTB;
                    self.bus.sync_cia_irqs();

                    self.current_scanline = 0;
                    self.bus.beam_vpos = 0;
                    frame_completed = true;
                } else {
                    self.current_scanline = next_line;
                    self.bus.beam_vpos = next_line;
                }

                self.bus.beam_hpos = 0;
                self.bus.copper_line_hpos = 0;

                // HSync events for the new scanline
                self.bus.ciab.tick_tod();
                self.bus.keyboard.tick_scanline(&mut self.bus.ciaa);
                self.bus.step_floppy_scanline();
                self.bus.step_copper_in_span(0, 0, 64);
            }

            rem_cck -= chunk;
        }

        frame_completed
    }

    /// Applies active [`AmigaCheatDecoder`] RAM cheats (Region `0` Chip, `1` Fast, `2` Slow; Big-Endian).
    fn apply_frame_ram_cheats(&mut self) {
        for entry in self.active_cheats.entries() {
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
            let off = addr as usize;
            let nbytes = match width {
                CheatWidth::U8 => 1usize,
                CheatWidth::U16 => 2usize,
                CheatWidth::U32 => 4usize,
            };
            let ram: &mut Vec<u8> = match region_id {
                AMIGA_CHEAT_REGION_CHIP_RAM => &mut self.bus.chip_ram,
                AMIGA_CHEAT_REGION_FAST_RAM => &mut self.bus.fast_ram,
                AMIGA_CHEAT_REGION_SLOW_RAM => &mut self.bus.slow_ram,
                _ => continue,
            };
            if off + nbytes > ram.len() {
                continue;
            }
            if let Some(cmp) = compare {
                let cur = match width {
                    CheatWidth::U8 => u32::from(ram[off]),
                    CheatWidth::U16 => u32::from(u16::from_be_bytes([ram[off], ram[off + 1]])),
                    CheatWidth::U32 => {
                        u32::from_be_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]])
                    }
                };
                if cur != cmp {
                    continue;
                }
            }
            match width {
                CheatWidth::U8 => ram[off] = (value & 0xFF) as u8,
                CheatWidth::U16 => {
                    let b = (value as u16).to_be_bytes();
                    ram[off] = b[0];
                    ram[off + 1] = b[1];
                }
                CheatWidth::U32 => {
                    let b = value.to_be_bytes();
                    ram[off..off + 4].copy_from_slice(&b);
                }
            }
            match region_id {
                AMIGA_CHEAT_REGION_CHIP_RAM => self.bus.mark_chip_range_dirty(addr, nbytes),
                AMIGA_CHEAT_REGION_FAST_RAM => self.bus.mark_fast_range_dirty(addr, nbytes),
                AMIGA_CHEAT_REGION_SLOW_RAM => self.bus.mark_slow_range_dirty(addr, nbytes),
                _ => {}
            }
        }
    }

    fn update_media_fingerprint(&mut self, bytes: &[u8]) {
        self.media_fingerprint = sha256(bytes);
    }
}

impl Machine for AmigaMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        self.config.descriptor()
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = matches!(kind, ResetKind::Hard);
        self.bus.reset(hard);
        self.cpu.reset(&mut self.bus);
        self.frame_number = 0;
        self.current_scanline = 0;
        self.step_cycle_rem = 0;
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.step_cycle_rem = 0;
        // 1) Latch host 128B InputFrame (CIAA serial keyboard + Bus Mouse + 2P Joysticks / CD32 Pad).
        self.bus.input.update_from_input_frame(ctx.input);
        self.bus
            .keyboard
            .update_from_matrix(&ctx.input.keyboard_matrix, &mut self.bus.ciaa);
        self.bus.sync_cia_irqs();

        // 2) Apply active frame RAM cheats (Chip / Fast / Slow RAM, Big-Endian).
        if !self.active_cheats.entries().is_empty() {
            self.apply_frame_ram_cheats();
        }

        // 3) Start-of-frame events (VBlank line 0: Copper reload when COPEN&DMAEN, CIAA TOD, VERTB IRQ).
        let total_lines = self.bus.lines_per_frame();
        let chip_mask = self.bus.chip_ram_mask() & !1;
        self.bus.copper.moves_this_frame = 0;
        if (self.bus.dmacon & 0x0280) == 0x0280 {
            self.bus.copper.on_vblank_start(chip_mask);
        }
        self.bus.video.begin_frame();
        self.bus.ciaa.tick_tod();
        self.bus.intreq |= int_bits::VERTB;
        self.bus.sync_cia_irqs();

        let cpu_shift: u32 = if self.config.model.is_aga() { 2 } else { 1 };
        let mut total_cycles = 0u64;
        let mut total_instrs = 0u64;

        // Divide 227 color clocks per scanline into 8 segments spanning full 0..=226 (0x00..=0xE2):
        // - Segs 0..=1 (0..64 CCK): HBlank + left-edge Copper (`H=$07`, `$3E`, `$40`) BEFORE pixel 0
        // - Segs 2..=6 (64..224 CCK): Visible display window (`DIWSTRT=$81..DIWSTOP=$1C1`) with exact
        //   mid-scanline horizontal Copper/CPU splits + `WAIT $FFDF,$FFFE` (`HP=$DE=222`) at end of seg 6
        // - Seg 7 (224..227 CCK): End-of-line HBlank (`H=$E0..$E2`)
        const SEG_START: [u16; 8] = [0, 32, 64, 96, 128, 160, 192, 224];
        const SEG_CCK: [u32; 8] = [32, 32, 32, 32, 32, 32, 32, AMIGA_CCK_PER_LINE - 224];
        const SEG_COP_LIMIT: [u16; 8] = [31, 64, 95, 127, 159, 191, 223, 226];

        for line in 0..total_lines {
            self.current_scanline = line;
            self.bus.beam_vpos = line;
            self.bus.beam_hpos = 0;
            self.bus.copper_line_hpos = 0;

            // HSync events: CIAB HSync TOD, keyboard handshake watchdog, Paula MFM Disk DMA.
            self.bus.ciab.tick_tod();
            self.bus.keyboard.tick_scanline(&mut self.bus.ciaa);
            self.bus.step_floppy_scanline();

            for seg in 0..8usize {
                self.bus.beam_hpos = SEG_START[seg];
                self.bus
                    .step_copper_in_span(SEG_START[seg], SEG_COP_LIMIT[seg], 64);

                let (c, i) = self.run_scanline_segment(SEG_START[seg], SEG_CCK[seg], cpu_shift);
                total_cycles += c;
                total_instrs += i;

                // Right at H=64 ($40, start of visible display): run Sprite DMA & Bitplane DMA fetch
                // and enable mid-scanline visual register split recording for segs 2..=6!
                if seg == 1 {
                    let dmacon = self.bus.dmacon;
                    self.bus
                        .video
                        .prepare_scanline(line, dmacon, &self.bus.chip_ram);
                } else if seg == 6 {
                    // Right at H=224 ($E0, end of visible display): render pixels replaying any
                    // mid-scanline Copper/CPU palette/mode splits!
                    let dmacon = self.bus.dmacon;
                    self.bus.video.render_scanline_pixels(
                        line,
                        dmacon,
                        ctx.present_video,
                        chip_mask,
                    );
                }
            }
        }

        // 4) Finalize interlaced deinterlacing (Weave / Bob) and present RGBA8888 framebuffer.
        self.bus.video.end_frame(ctx.present_video);
        if ctx.present_video {
            let w = self.bus.video.active_width;
            let h = self.bus.video.active_height;
            let field = self.bus.video.interlace_field();
            if let Some(surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
                let src = self.bus.video.active_framebuffer_slice();
                let copy_len = surface.pixels.len().min(src.len());
                surface.pixels[..copy_len].copy_from_slice(&src[..copy_len]);
            }
            ctx.video.present(0, w, h, PixelFormat::Rgba8888, field);
        }

        // 5) Flush resampled 48 kHz SIMD windowed-Sinc DRC audio to AudioSink.
        let audio_frames = self.bus.audio.flush_to_sink(ctx.drc_fill_ratio, ctx.audio);

        self.frame_number = self.frame_number.wrapping_add(1);
        self.bus.frame_counter_rtc = self.bus.frame_counter_rtc.wrapping_add(1);

        let persistent_dirty = self.bus.floppy.any_dirty() || self.bus.ide.is_dirty();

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
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.input.update_from_input_frame(ctx.input);
        self.bus
            .keyboard
            .update_from_matrix(&ctx.input.keyboard_matrix, &mut self.bus.ciaa);
        self.bus.sync_cia_irqs();

        let cpu_per_cck = self.config.model.cpu_cycles_per_cck().max(1);
        let budget = u64::from(max_cycles);
        let mut ran_cycles = 0u64;
        let mut ran_instrs = 0u64;
        let mut frame_completed = false;
        let mut hit_breakpoint = None;

        while ran_cycles < budget {
            if self.bus.should_yield() {
                let yield_cycles = 4 * cpu_per_cck;
                ran_cycles += u64::from(yield_cycles);
                if self.advance_beam_for_debug_step(yield_cycles, ctx) {
                    frame_completed = true;
                }
                continue;
            }
            let c = self.step_one_cpu_instruction().max(1);
            ran_cycles += u64::from(c);
            ran_instrs += 1;
            if self.advance_beam_for_debug_step(c, ctx) {
                frame_completed = true;
            }
            if let Some(bp_id) = self.match_execute_breakpoint(self.cpu.pc()) {
                hit_breakpoint = Some(bp_id);
                break;
            }
        }

        let _ = self.bus.audio.flush_to_sink(ctx.drc_fill_ratio, ctx.audio);
        Ok(StepStats {
            cycles_executed: ran_cycles.min(u64::from(u32::MAX)) as u32,
            instructions_executed: ran_instrs.min(u64::from(u32::MAX)) as u32,
            frame_completed,
            hit_breakpoint,
        })
    }

    fn step_instruction(
        &mut self,
        ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        self.bus.input.update_from_input_frame(ctx.input);
        self.bus
            .keyboard
            .update_from_matrix(&ctx.input.keyboard_matrix, &mut self.bus.ciaa);
        self.bus.sync_cia_irqs();

        let pc_before = self.cpu.pc();
        let op_before = self.bus.peek16(pc_before);
        let cycles = self.step_one_cpu_instruction().max(1);
        let frame_completed = self.advance_beam_for_debug_step(cycles, ctx);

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

        let hit_breakpoint = self.match_execute_breakpoint(self.cpu.pc());

        Ok(StepStats {
            cycles_executed: cycles,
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
        match slot_id {
            media_slots::DF0..=media_slots::DF3 => {
                let idx = usize::from(slot_id);
                if idx == 0 {
                    // Hash bootblock + header slice for fast deterministic fingerprint
                    let mut sample = [0u8; 2048];
                    let n = storage.read_at(0, &mut sample).unwrap_or(0);
                    self.update_media_fingerprint(&sample[..n]);
                }
                let was_standby = self.bus.hle.standby_mode && !self.bus.using_byo_kickstart;
                let hot_swap = self.frame_number > 0 && !(idx == 0 && was_standby);
                self.bus.floppy.drives[idx].mount_with_hotswap(storage, hot_swap)?;
                // Hot-swapping DF0: while sitting on HLE standby screen boots the disk immediately;
                // hot-swapping DF0..DF3 during active software preserves guest RAM & asserts /CHNG!
                if idx == 0 && (was_standby || self.frame_number == 0) {
                    self.reset(ResetKind::Hard);
                }
                Ok(())
            }
            media_slots::HDF0 => {
                let mut sample = [0u8; 2048];
                let n = storage.read_at(0, &mut sample).unwrap_or(0);
                if self.media_fingerprint == [0u8; 32] {
                    self.update_media_fingerprint(&sample[..n]);
                }
                self.bus.ide.mount_hdf(storage)?;
                Ok(())
            }
            _ => Err(CoreError::InvalidSlot(slot_id)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::DF0..=media_slots::DF3 => {
                self.bus.floppy.drives[usize::from(slot_id)].eject();
                Ok(())
            }
            media_slots::HDF0 => {
                self.bus.ide.eject_hdf();
                Ok(())
            }
            _ => Err(CoreError::InvalidSlot(slot_id)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        if slot_id != firmware_ids::KICKSTART {
            return Err(CoreError::InvalidMedia(format!(
                "unknown Amiga firmware slot '{slot_id}'"
            )));
        }
        if data.len() == AMIGA_KICKSTART_256K {
            // Mirror 256 KiB Kickstart 1.x across both 256 KiB halves ($F80000 and $FC0000)
            let mut full = Vec::with_capacity(AMIGA_KICKSTART_512K);
            full.extend_from_slice(&data);
            full.extend_from_slice(&data);
            self.bus.kickstart_rom = full;
        } else if data.len() == AMIGA_KICKSTART_512K {
            self.bus.kickstart_rom = data;
        } else {
            return Err(CoreError::InvalidMedia(format!(
                "amiga-kickstart expects 262144 (256 KiB) or 524288 (512 KiB) bytes, got {}",
                data.len()
            )));
        }
        self.bus.using_byo_kickstart = true;
        self.reset(ResetKind::Hard);
        Ok(())
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        let meta = AmigaMetaSaveState {
            frame_number: self.frame_number,
            config: self.config,
            current_scanline: self.current_scanline,
            using_byo_kickstart: self.bus.using_byo_kickstart,
        };
        writer.write_section_serde("META", 1, &meta)?;
        writer.write_section_serde("CPU ", 1, &self.cpu.save_state())?;
        writer.write_section_bytes("CHIP", 1, &self.bus.chip_ram)?;
        writer.write_section_bytes("SLOW", 1, &self.bus.slow_ram)?;
        writer.write_section_bytes("FAST", 1, &self.bus.fast_ram)?;
        writer.write_section_serde("CTRL", 1, &self.bus.save_control_state())?;
        writer.write_section_serde("COPP", 1, &self.bus.copper)?;
        writer.write_section_serde("BLIT", 1, &self.bus.blitter)?;
        writer.write_section_serde("VID ", 1, &self.bus.video.save_state())?;
        writer.write_section_serde("AUD ", 1, &self.bus.audio.save_state())?;
        let cia_state = AmigaCiaSaveState {
            ciaa: self.bus.ciaa.clone(),
            ciab: self.bus.ciab.clone(),
            keyboard: self.bus.keyboard.clone(),
            autoconfig: self.bus.autoconfig.clone(),
        };
        writer.write_section_serde("CIA ", 1, &cia_state)?;
        writer.write_section_serde("INP ", 1, &self.bus.input)?;
        let stor_state = AmigaStorageSaveState {
            floppy: self.bus.floppy.save_state(),
            ide: self.bus.ide.save_state(),
        };
        writer.write_section_serde("STOR", 1, &stor_state)?;
        writer.write_section_serde("HLE ", 1, &self.bus.hle)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        if reader.system_id() != SystemId::Amiga {
            return Err(CoreError::InvalidState(format!(
                "expected SystemId::Amiga, got {:?}",
                reader.system_id()
            )));
        }
        let meta: AmigaMetaSaveState = reader.read_section_exact_version("META", 1)?;
        if meta.using_byo_kickstart != self.bus.using_byo_kickstart {
            return Err(CoreError::InvalidState(format!(
                "Kickstart ROM mode mismatch: state saved with {} Kickstart, machine has {} Kickstart",
                if meta.using_byo_kickstart {
                    "BYO"
                } else {
                    "HLE"
                },
                if self.bus.using_byo_kickstart {
                    "BYO"
                } else {
                    "HLE"
                },
            )));
        }
        let norm_cfg = meta.config.normalized();
        if self.config.hardware_differs(norm_cfg) {
            if self.config.model != norm_cfg.model {
                self.cpu = Self::make_cpu(norm_cfg.model);
            }
            self.config = norm_cfg;
            self.bus.reconfigure_hardware(norm_cfg);
        } else {
            self.config = norm_cfg;
            self.bus.apply_live_options(norm_cfg);
        }

        let cpu_state: M68kSaveState = reader.read_section_exact_version("CPU ", 1)?;
        self.cpu.load_state(&cpu_state);

        let (_, chip) = reader.read_section_bytes("CHIP")?;
        let (_, slow) = reader.read_section_bytes("SLOW")?;
        let (_, fast) = reader.read_section_bytes("FAST")?;
        self.bus.chip_ram.resize(norm_cfg.chip_ram_bytes(), 0);
        let nc = chip.len().min(self.bus.chip_ram.len());
        self.bus.chip_ram[..nc].copy_from_slice(&chip[..nc]);
        self.bus.slow_ram.resize(norm_cfg.slow_ram_bytes(), 0);
        let ns = slow.len().min(self.bus.slow_ram.len());
        self.bus.slow_ram[..ns].copy_from_slice(&slow[..ns]);
        self.bus.fast_ram.resize(norm_cfg.fast_ram_bytes(), 0);
        let nf = fast.len().min(self.bus.fast_ram.len());
        self.bus.fast_ram[..nf].copy_from_slice(&fast[..nf]);

        let ctrl: CustomControlSaveState = reader.read_section_exact_version("CTRL", 1)?;
        self.bus.load_control_state(&ctrl);
        let copper: AmigaCopper = reader.read_section_exact_version("COPP", 1)?;
        self.bus.copper = copper;
        let blitter: AmigaBlitter = reader.read_section_exact_version("BLIT", 1)?;
        self.bus.blitter = blitter;
        let vid: AmigaVideoSaveState = reader.read_section_exact_version("VID ", 1)?;
        self.bus.video.load_state(&vid);
        let aud: PaulaAudioSaveState = reader.read_section_exact_version("AUD ", 1)?;
        self.bus.audio.load_state(&aud);
        let cia: AmigaCiaSaveState = reader.read_section_exact_version("CIA ", 1)?;
        self.bus.ciaa = cia.ciaa;
        self.bus.ciab = cia.ciab;
        self.bus.keyboard = cia.keyboard;
        self.bus.autoconfig = cia.autoconfig;
        let inp: AmigaInputState = reader.read_section_exact_version("INP ", 1)?;
        self.bus.input = inp;
        let stor: AmigaStorageSaveState = reader.read_section_exact_version("STOR", 1)?;
        self.bus.floppy.load_state(&stor.floppy);
        self.bus.ide.load_state(&stor.ide);
        let hle: HleKickstartState = reader.read_section_exact_version("HLE ", 1)?;
        self.bus.hle = hle;

        self.frame_number = meta.frame_number;
        self.current_scanline = meta.current_scanline;
        self.bus.mark_all_pages_dirty();
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.take_dirty_pages(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.active_cheats = cheats.clone();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.bus.floppy.flush_all()?;
        self.bus.ide.flush()?;
        Ok(())
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.media_fingerprint
    }
}
