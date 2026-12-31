// SPDX-License-Identifier: MIT
//! Complete SNK Neo Geo (AES / MVS) system engine ([`NeoGeoMachine`]) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`]:
//! - Dual-CPU scanline & sub-line raster-timer synchronization:
//!   Motorola 68000 @ `12.0 MHz` + Zilog Z80A @ `4.0 MHz` + Yamaha YM2610 @ `8.0 MHz`
//! - Exact LSPC2 `264`-scanline rendering (`320×224` native / `304×224` overscan crop),
//!   32-bit reloadable pixel timer (`IPL2`), VBlank (`IPL1`), auto-animation, sticky-chained
//!   sprites with X/Y shrink & `96`/line limit toggle, and Fix layer
//! - Zero-copy `> 64 MiB` `BlockStorage` + 64 KiB Rust LRU streaming for C-ROM & V-ROM
//! - Clean-room HLE BIOS + optional local BYO `neogeo-bios` (`128 KiB`)
//! - Compact guest-only `WMLT` TLV SaveState (`NEOGEO_SCHEMA_VERSION = 1`, zero ROM bytes!),
//!   stride-1 Dirty-Page Rewind, `NeoGeoCheatDecoder` support, and AES Memory Card + MVS NVRAM.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatTable, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, InterlaceField, Machine, PixelFormat,
    ResetKind, SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_m68k::{CpuM68k, M68kSaveState};
use wasmulator_cpu_z80::{CpuZ80, CPU_Z80_STATE_BYTES};

use crate::audio::NeoGeoAudioSaveState;
use crate::bus::{NeoGeoBus, Z80BusView, DEFAULT_Z80_BANKS};
use crate::input::NeoGeoInput;
use crate::lspc2::{Lspc2, Lspc2SaveState};
use crate::profile::{
    firmware_ids, media_slots, NeoGeoBiosMode, NeoGeoConfig, NeoGeoMachineMode, NeoGeoRegion,
    NEOGEO_ACTIVE_PIXELS_PER_LINE, NEOGEO_BIOS_BYTES, NEOGEO_DISPLAY_HEIGHT, NEOGEO_DISPLAY_WIDTH,
    NEOGEO_HBLANK_PIXELS_PER_LINE, NEOGEO_LINES_PER_FRAME, NEOGEO_MEMCARD_BYTES,
    NEOGEO_NVRAM_BYTES, NEOGEO_PIXELS_PER_LINE, NEOGEO_TIMER_VBLANK_RELOAD_LINE,
    NEOGEO_VBLANK_IRQ_LINE, NEOGEO_WRAM_BYTES, NEOGEO_Z80_RAM_BYTES,
};
use crate::rtc::Upd4990aRtc;
use crate::smoke_rom::build_synthetic_smoke_rom;
use crate::storage::NeoGeoCartridge;

/// Current `WMLT` SaveState schema version for `SystemId::NeoGeo`.
pub const NEOGEO_SCHEMA_VERSION: u16 = 1;

/// Guest-only scheduler & hardware control latch metadata section (`"META"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct NeoGeoMetaSaveState {
    frame_number: u64,
    config: NeoGeoConfig,
    m68k_cycle_debt: i32,
    z80_pixel_accum: u32,
    ym_pixel_accum: u32,
    use_bios_vectors: bool,
    p_bank: u8,
    memcard_unlock1: bool,
    memcard_unlock2: bool,
    memcard_reg_select: bool,
    memcard_bank: u8,
    sram_write_enable: bool,
    sound_cmd: u8,
    sound_reply: u8,
    z80_nmi_enable: bool,
    z80_nmi_pending: bool,
    z80_banks: [u8; 4],
    watchdog_cycles: u32,
    watchdog_kicks: u64,
    watchdog_resets: u32,
}

/// Complete SNK Neo Geo (AES / MVS) system engine implementing [`Machine`].
pub struct NeoGeoMachine {
    pub(crate) m68k: CpuM68k,
    pub(crate) z80: CpuZ80,
    pub(crate) bus: NeoGeoBus,
    pub(crate) frame_number: u64,
    /// Signed 68000 cycle carry across sub-line slices (zero long-term clock drift).
    m68k_cycle_debt: i32,
    /// Fractional pixel accumulator for Z80 (`2/3` Z80 cycles per pixel).
    z80_pixel_accum: u32,
    /// Fractional pixel accumulator for YM2610 (`4/3` YM2610 cycles per pixel).
    ym_pixel_accum: u32,
    active_cheats: CheatTable,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for NeoGeoMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl NeoGeoMachine {
    /// Creates a new SNK Neo Geo machine in AES US mode pre-loaded with the built-in clean-room
    /// synthetic smoke ROM so out-of-the-box execution renders live sprites, Fix layer, raster
    /// split, and YM2610 FM/SSG/ADPCM audio until user media is mounted in slot 0.
    pub fn new() -> Self {
        Self::with_config(NeoGeoConfig::default())
    }

    /// Creates a new SNK Neo Geo machine with explicit [`NeoGeoConfig`], pre-loaded with the
    /// built-in clean-room synthetic smoke ROM.
    pub fn with_config(config: NeoGeoConfig) -> Self {
        let mut machine = Self::new_empty(config);
        let _ = machine.load_cartridge_bytes(build_synthetic_smoke_rom());
        machine
    }

    /// Creates a new SNK Neo Geo machine with no cartridge mounted yet.
    pub fn new_empty(config: NeoGeoConfig) -> Self {
        let mut machine = Self {
            m68k: CpuM68k::new(),
            z80: CpuZ80::new(),
            bus: NeoGeoBus::new(config),
            frame_number: 0,
            m68k_cycle_debt: 0,
            z80_pixel_accum: 0,
            ym_pixel_accum: 0,
            active_cheats: CheatTable::new(),
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    // ---- Accessors & Runtime Configuration ----

    #[inline]
    pub const fn config(&self) -> NeoGeoConfig {
        self.bus.config
    }

    #[inline]
    pub const fn m68k(&self) -> &CpuM68k {
        &self.m68k
    }

    #[inline]
    pub fn m68k_mut(&mut self) -> &mut CpuM68k {
        &mut self.m68k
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
    pub const fn bus(&self) -> &NeoGeoBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut NeoGeoBus {
        &mut self.bus
    }

    /// Sets AES (`59.5995 Hz`) vs MVS (`59.1856 Hz`) hardware mode. Returns `true` if changed.
    pub fn set_machine_mode(&mut self, mode: NeoGeoMachineMode) -> bool {
        if self.bus.config.machine_mode == mode {
            return false;
        }
        self.bus.config.machine_mode = mode;
        self.bus.rebuild_hle_bios();
        self.bus.audio.reconfigure_mode(mode);
        self.reset(ResetKind::Hard);
        true
    }

    /// Sets BIOS territory (`Us`/`Jp`/`Eu`). Returns `true` if changed.
    pub fn set_region(&mut self, region: NeoGeoRegion) -> bool {
        if self.bus.config.region == region {
            return false;
        }
        self.bus.config.region = region;
        self.bus.rebuild_hle_bios();
        self.reset(ResetKind::Hard);
        true
    }

    /// Updates `crop_overscan` (`304×224` vs `320×224`) and `sprite_limit` (`96`/line vs `380`).
    pub fn set_video_options(&mut self, crop_overscan: bool, sprite_limit: bool) {
        self.bus.config.crop_overscan = crop_overscan;
        self.bus.config.sprite_limit = sprite_limit;
        self.bus.lspc2.sprite_limit = sprite_limit;
    }

    /// Sets BIOS mode (`Auto`/`Hle`/`Bios`). Returns `true` if changed.
    pub fn set_bios_mode(&mut self, bios_mode: NeoGeoBiosMode) -> bool {
        if self.bus.config.bios_mode == bios_mode {
            return false;
        }
        self.bus.config.bios_mode = bios_mode;
        self.reset(ResetKind::Hard);
        true
    }

    /// Sets MVS 8-bit hardware DIP switches (`$300001` active-LOW).
    pub fn set_dip_switches(&mut self, dip_switches: u8) {
        self.bus.config.dip_switches = dip_switches;
    }

    /// Applies an entire [`NeoGeoConfig`] atomically. Returns `true` if machine/region/BIOS
    /// changed (signaling the WASM bridge to clear rewind history).
    pub fn set_config(&mut self, next: NeoGeoConfig) -> bool {
        let prev = self.bus.config;
        let hw_changed = prev.machine_mode != next.machine_mode
            || prev.region != next.region
            || prev.bios_mode != next.bios_mode;
        let mode_changed = prev.machine_mode != next.machine_mode;
        self.bus.config = next;
        self.bus.lspc2.sprite_limit = next.sprite_limit;
        if hw_changed {
            self.bus.rebuild_hle_bios();
            if mode_changed {
                self.bus.audio.reconfigure_mode(next.machine_mode);
            }
            self.reset(ResetKind::Hard);
        }
        hw_changed
    }

    pub fn video_options_json(&self) -> String {
        self.bus.config.video_options_json()
    }

    /// Unmounts optional local BYO `neogeo-bios`, reverting seamlessly to Clean-Room HLE BIOS.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id != firmware_ids::NEOGEO_BIOS {
            return Err(CoreError::InvalidState(format!(
                "unknown Neo Geo firmware slot '{slot_id}'"
            )));
        }
        self.bus.byo_bios = None;
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Exports persistent save bytes for slot `1` (2 KiB Memory Card) or slot `2` (64 KiB NVRAM).
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::MEMCARD => self.bus.memcard.clone(),
            media_slots::NVRAM => self.bus.nvram.clone(),
            _ => Vec::new(),
        }
    }

    /// Ergonomic helper to load cartridge bytes (`.neo`, uncompressed `.zip`, or raw P-ROM).
    pub fn load_cartridge_bytes(&mut self, bytes: Vec<u8>) -> Result<(), CoreError> {
        let cart = NeoGeoCartridge::from_bytes(bytes)?;
        self.bus.cart = cart;
        self.bus.cart_mounted = true;
        self.bus.cart.sync_rom_cheats(self.active_cheats.entries());
        self.reset(ResetKind::Hard);
        Ok(())
    }

    // ---- Dual-CPU + YM2610 + LSPC2 Pixel-Slice Execution ----

    /// Performs a full warm reset when the hardware watchdog times out, preserving `watchdog_resets`.
    #[inline]
    fn service_watchdog_reset(&mut self) {
        if self.bus.watchdog_reset_pending {
            self.bus.watchdog_reset_pending = false;
            let resets = self.bus.watchdog_resets.saturating_add(1);
            self.reset(ResetKind::Soft);
            self.bus.watchdog_resets = resets;
        }
    }

    /// Steps Z80A for `z_budget` cycles, handling `REG_CRTFIX` ROM-switch reset and prompt NMI
    /// delivery whenever `OUT ($08)` enables NMI while a 68k command is pending.
    #[inline]
    fn step_z80_cycles(&mut self, z_budget: u32) {
        if self.bus.z80_reset_pending {
            self.bus.z80_reset_pending = false;
            self.z80.reset();
            self.z80.set_int_line(false);
            self.z80.set_nmi_line(false);
            self.bus.z80_banks = DEFAULT_Z80_BANKS;
            self.bus.z80_nmi_enable = false;
        }

        if self.bus.z80_nmi_pending && self.bus.z80_nmi_enable {
            self.bus.z80_nmi_pending = false;
            self.z80.trigger_nmi();
        }
        self.z80.set_int_line(self.bus.audio.irq_pending());

        if z_budget == 0 {
            return;
        }

        if self.bus.z80_nmi_pending {
            // Step instruction-by-instruction while an NMI is waiting on NMI enable (`OUT ($08)`)
            // so the NMI triggers immediately on the next cycle instead of end-of-slice.
            let mut spent = 0u32;
            while spent < z_budget {
                let c = {
                    let mut zbus = Z80BusView { bus: &mut self.bus };
                    self.z80.step(&mut zbus)
                };
                spent = spent.saturating_add(u32::from(c));
                if self.bus.z80_nmi_sync_requested
                    || (self.bus.z80_nmi_pending && self.bus.z80_nmi_enable)
                {
                    self.bus.z80_nmi_sync_requested = false;
                    if self.bus.z80_nmi_pending && self.bus.z80_nmi_enable {
                        self.bus.z80_nmi_pending = false;
                        self.z80.trigger_nmi();
                    }
                }
            }
        } else {
            let mut zbus = Z80BusView { bus: &mut self.bus };
            let _ = self.z80.run_cycles(&mut zbus, z_budget);
            if self.bus.z80_nmi_pending && self.bus.z80_nmi_enable {
                self.bus.z80_nmi_pending = false;
                self.z80.trigger_nmi();
            }
        }
    }

    /// Advances Z80A, YM2610, LSPC2 pixel timer, RTC, and watchdog for `pixels` (`6.0 MHz` ticks).
    #[inline]
    fn advance_peripherals_for_pixels(&mut self, pixels: u32) {
        if pixels == 0 {
            return;
        }
        // Hardware watchdog & μPD4990A RTC (clocked by 68k cycles = 2 * pixels)
        self.bus.tick_m68k_peripherals(pixels * 2);
        self.service_watchdog_reset();

        if self.bus.z80_handshake_pixels > 0 {
            self.bus.z80_handshake_pixels = self
                .bus
                .z80_handshake_pixels
                .saturating_sub(pixels.min(u32::from(u16::MAX)) as u16);
        }

        // Zilog Z80A @ 4.0 MHz (`2 / 3` cycles per 6 MHz pixel; SM1 runs when m_rom is empty)
        let z_num = self
            .z80_pixel_accum
            .saturating_add(pixels.saturating_mul(2));
        let z_budget = z_num / 3;
        self.z80_pixel_accum = z_num % 3;
        self.step_z80_cycles(z_budget);

        // Yamaha YM2610 @ 8.0 MHz (`4 / 3` cycles per 6 MHz pixel) with zero-`dyn` V-ROM LRU
        let ym_num = self.ym_pixel_accum.saturating_add(pixels.saturating_mul(4));
        let ym_cycles = ym_num / 3;
        self.ym_pixel_accum = ym_num % 3;
        if ym_cycles > 0 {
            self.bus.step_audio(ym_cycles);
            self.z80.set_int_line(self.bus.audio.irq_pending());
        }

        // LSPC2 32-bit reloadable pixel timer (`IPL2` Raster IRQ)
        self.bus.lspc2.step_timer_pixels(pixels);
    }

    /// Executes `span_pixels`, splitting cleanly at any mid-line LSPC2 timer IRQ event,
    /// mid-slice timer arming (`REG_LSPCMODE`/`REG_TIMERLOW`), or 68k↔Z80 `$320000` handshake.
    #[inline]
    fn run_scanline_span(&mut self, mut span_pixels: u32) -> (u64, u64) {
        let mut cyc = 0u64;
        let mut ins = 0u64;
        while span_pixels > 0 {
            let mut max_step = self.bus.lspc2.pixels_until_timer_event(span_pixels).max(1);
            if self.bus.z80_handshake_pixels > 0 {
                max_step = max_step.min(16);
            }

            // 1. Motorola 68000 @ 12.0 MHz (`2` cycles per 6 MHz pixel)
            let target_68k = (max_step * 2) as i32 - self.m68k_cycle_debt;
            let mut ran_68k = 0u32;
            let mut instrs_68k = 0u64;
            let mut broke_early = false;
            self.bus.m68k_slice_break = false;
            if target_68k > 0 {
                let budget = target_68k as u32;
                while ran_68k < budget {
                    let c = self.m68k.step(&mut self.bus);
                    ran_68k = ran_68k.saturating_add(c);
                    instrs_68k += 1;
                    if self.bus.m68k_slice_break {
                        broke_early = true;
                        break;
                    }
                }
            }

            let step = if broke_early {
                self.bus.m68k_slice_break = false;
                let total_ahead = self.m68k_cycle_debt + (ran_68k as i32);
                let elapsed = ((total_ahead / 2).max(1) as u32).min(max_step);
                self.m68k_cycle_debt = total_ahead - (elapsed as i32) * 2;
                elapsed
            } else {
                self.m68k_cycle_debt = if target_68k > 0 {
                    (ran_68k as i32) - target_68k
                } else {
                    -target_68k
                };
                max_step
            };

            self.advance_peripherals_for_pixels(step);
            self.bus.lspc2.line_pixel = self.bus.lspc2.line_pixel.saturating_add(step as u16);
            cyc += u64::from(ran_68k);
            ins += instrs_68k;
            span_pixels -= step;
        }
        (cyc, ins)
    }

    /// Advances peripherals & LSPC2 scanline/VBlank beam during debugger `step_cycles` /
    /// `step_instruction` calls. Returns `true` when a full frame boundary is crossed.
    fn advance_debug_step(&mut self, m68k_cycles: u32, ctx: &mut FrameContext<'_>) -> bool {
        let pixels = (m68k_cycles / 2).max(1);
        self.bus.tick_m68k_peripherals(m68k_cycles);
        self.service_watchdog_reset();

        if self.bus.z80_handshake_pixels > 0 {
            self.bus.z80_handshake_pixels = self
                .bus
                .z80_handshake_pixels
                .saturating_sub(pixels.min(u32::from(u16::MAX)) as u16);
        }

        let z_num = self
            .z80_pixel_accum
            .saturating_add(pixels.saturating_mul(2));
        let z_budget = z_num / 3;
        self.z80_pixel_accum = z_num % 3;
        self.step_z80_cycles(z_budget);

        let ym_num = self.ym_pixel_accum.saturating_add(pixels.saturating_mul(4));
        let ym_cycles = ym_num / 3;
        self.ym_pixel_accum = ym_num % 3;
        if ym_cycles > 0 {
            self.bus.step_audio(ym_cycles);
            self.z80.set_int_line(self.bus.audio.irq_pending());
        }

        self.bus.lspc2.step_timer_pixels(pixels);

        let mut frame_completed = false;
        let mut rem = pixels;
        while rem > 0 {
            let line_rem =
                NEOGEO_PIXELS_PER_LINE.saturating_sub(u32::from(self.bus.lspc2.line_pixel));
            if rem < line_rem {
                self.bus.lspc2.line_pixel = self.bus.lspc2.line_pixel.saturating_add(rem as u16);
                break;
            }
            rem -= line_rem;
            self.bus.lspc2.line_pixel = 0;
            let next_line = self.bus.lspc2.current_line.wrapping_add(1);
            if next_line >= NEOGEO_LINES_PER_FRAME {
                self.present_frame(ctx);
                self.frame_number = self.frame_number.wrapping_add(1);
                self.bus.lspc2.begin_frame();
                frame_completed = true;
            } else {
                self.bus.lspc2.current_line = next_line;
            }
            let cur_line = self.bus.lspc2.current_line;
            if cur_line == NEOGEO_TIMER_VBLANK_RELOAD_LINE {
                self.bus.lspc2.on_vblank_end_timer_reload();
            }
            if cur_line == NEOGEO_VBLANK_IRQ_LINE {
                self.bus.lspc2.on_vblank_start();
            }
            if let Some(screen_y) = Lspc2::visible_y_for_line(cur_line) {
                self.bus.lspc2.render_scanline(
                    screen_y,
                    &mut self.bus.cart,
                    &self.bus.bios_sfix,
                    ctx.present_video,
                );
            }
        }
        frame_completed
    }

    /// Presents the rendered Neo Geo framebuffer (`320×224` full or `304×224` overscan crop).
    fn present_frame(&self, ctx: &mut FrameContext<'_>) {
        if !ctx.present_video {
            return;
        }
        let crop = self.bus.config.crop_overscan;
        let w = self.bus.config.output_width();
        let h = NEOGEO_DISPLAY_HEIGHT;
        let x_offset_bytes = if crop { 8 * 4 } else { 0 };
        let src_stride = usize::from(NEOGEO_DISPLAY_WIDTH) * 4;
        let copy_bytes = usize::from(w) * 4;
        let src = &self.bus.lspc2.framebuffer;

        if let Some(mut surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            if !crop
                && surface.stride_bytes as usize == src_stride
                && surface.pixels.len() >= src.len()
            {
                surface.pixels[..src.len()].copy_from_slice(src);
            } else {
                for y in 0..usize::from(h) {
                    if let Some(dst_row) = surface.row_mut(y as u16) {
                        let start = y * src_stride + x_offset_bytes;
                        let n = dst_row.len().min(copy_bytes);
                        dst_row[..n].copy_from_slice(&src[start..start + n]);
                    }
                }
            }
        }
        ctx.video
            .present(0, w, h, PixelFormat::Rgba8888, InterlaceField::Progressive);
    }

    fn apply_active_ram_cheats(&mut self) {
        if !self.active_cheats.has_active_cheats() {
            return;
        }
        for entry in self.active_cheats.active_ram_cheats() {
            self.bus.apply_ram_cheat_entry(entry);
        }
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let m68k_pc = self.m68k.pc & 0x00FF_FFFF;
        let z80_pc = u32::from(self.z80.pc);
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.kind == BreakpointKind::Execute
                    && ((bp.cpu_id == 0 && (bp.addr & 0x00FF_FFFF) == m68k_pc)
                        || (bp.cpu_id == 1 && (bp.addr & 0xFFFF) == z80_pc))
            })
            .map(|bp| bp.id)
    }

    fn check_mem_breakpoint(&self, cpu_id: u8, addr: u32, is_write: bool) -> Option<u32> {
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == cpu_id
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

impl Machine for NeoGeoMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        self.bus.config.machine_mode.descriptor()
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        self.m68k_cycle_debt = 0;
        self.z80_pixel_accum = 0;
        self.ym_pixel_accum = 0;
        if hard {
            self.frame_number = 0;
            self.m68k = CpuM68k::new();
            self.z80.power_on();
        } else {
            self.z80.reset();
        }
        self.z80.set_int_line(false);
        self.z80.set_nmi_line(false);
        // Boot 68000 from active BIOS vector table (`$000000`/`$000004` via `$3A0003` default).
        self.m68k.reset(&mut self.bus);
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.input.latch_input(ctx.input);
        self.apply_active_ram_cheats();

        let mut total_m68k_cycles = 0u64;
        let mut total_m68k_instrs = 0u64;

        self.bus.lspc2.begin_frame();

        for line in 0..NEOGEO_LINES_PER_FRAME {
            self.bus.lspc2.current_line = line;
            self.bus.lspc2.line_pixel = 0;

            if line == NEOGEO_TIMER_VBLANK_RELOAD_LINE {
                self.bus.lspc2.on_vblank_end_timer_reload();
            }
            if line == NEOGEO_VBLANK_IRQ_LINE {
                self.bus.lspc2.on_vblank_start();
            }

            // Render visible scanline (`y = 0..224`) at dot 0 (immediately after previous line's
            // HBlank completes) so mid-line palette writes during dots `0..320` cannot
            // retroactively alter the already-scanned line `screen_y`.
            if let Some(screen_y) = Lspc2::visible_y_for_line(line) {
                self.bus.lspc2.render_scanline(
                    screen_y,
                    &mut self.bus.cart,
                    &self.bus.bios_sfix,
                    ctx.present_video,
                );
            }

            // Phase 1: Active display portion (`320` pixels @ `6 MHz`)
            let (c1, i1) = self.run_scanline_span(NEOGEO_ACTIVE_PIXELS_PER_LINE);
            total_m68k_cycles += c1;
            total_m68k_instrs += i1;

            // Phase 2: HBlank portion (`64` pixels @ `6 MHz`)
            let (c2, i2) = self.run_scanline_span(NEOGEO_HBLANK_PIXELS_PER_LINE);
            total_m68k_cycles += c2;
            total_m68k_instrs += i2;
        }

        self.present_frame(ctx);
        let audio_frames = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        Ok(FrameStats {
            cycles_executed: total_m68k_cycles,
            instructions_executed: total_m68k_instrs,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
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
        self.bus.input.latch_input(ctx.input);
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
            self.bus.step_mem_accesses.clear();
            let c = self.m68k.step(&mut self.bus);
            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);

            if self.advance_debug_step(c, ctx) {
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
        let _ = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);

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
        self.bus.input.latch_input(ctx.input);
        let pc_before = self.m68k.pc & 0x00FF_FFFF;
        let opcode = u32::from(self.m68k.ird);

        if let Some(p) = probe.as_deref_mut() {
            let mut regs = [0u32; 16];
            regs[0..8].copy_from_slice(&self.m68k.d);
            regs[8..16].copy_from_slice(&self.m68k.a);
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: self.m68k.total_cycles,
                pc: pc_before,
                opcode,
                regs,
                flags: u32::from(self.m68k.sr),
            });
        }

        let has_mem_bp = probe.is_some()
            || self
                .breakpoints
                .iter()
                .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;
        self.bus.step_mem_accesses.clear();

        let cycles = self.m68k.step(&mut self.bus);
        let frame_completed = self.advance_debug_step(cycles, ctx);
        self.bus.track_mem_access = false;

        if let Some(p) = probe {
            for &(cpu_id, addr, val, is_write) in &self.bus.step_mem_accesses {
                p.on_memory_access(cpu_id, addr, val, is_write);
            }
        }

        let _ = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);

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
        storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CART => {
                if storage.is_empty() {
                    return self.load_cartridge_bytes(build_synthetic_smoke_rom());
                }
                let cart = NeoGeoCartridge::from_storage(storage)?;
                self.bus.cart = cart;
                self.bus.cart_mounted = true;
                self.bus.cart.sync_rom_cheats(self.active_cheats.entries());
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::MEMCARD => self.bus.mount_memcard_storage(storage),
            media_slots::NVRAM => self.bus.mount_nvram_storage(storage),
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CART => {
                let _ = self.bus.flush_persistent_storage();
                self.bus.cart = NeoGeoCartridge::empty();
                self.bus.cart_mounted = false;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::MEMCARD => {
                let _ = self.bus.flush_persistent_storage();
                self.bus.memcard_storage = None;
                self.bus.memcard.fill(0);
                self.bus.memcard_dirty = false;
                self.bus.memcard_inserted = false;
                Ok(())
            }
            media_slots::NVRAM => {
                let _ = self.bus.flush_persistent_storage();
                self.bus.nvram_storage = None;
                self.bus.nvram.fill(0);
                self.bus.nvram_dirty = false;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, mut data: Vec<u8>) -> Result<(), CoreError> {
        if slot_id != firmware_ids::NEOGEO_BIOS {
            return Err(CoreError::InvalidState(format!(
                "unsupported Neo Geo firmware slot '{slot_id}'"
            )));
        }
        if data.len() != NEOGEO_BIOS_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "invalid Neo Geo BIOS size ({} bytes, expected exactly {NEOGEO_BIOS_BYTES} bytes)",
                data.len()
            )));
        }
        // Standard MAME 128 KiB Neo Geo BIOS dumps are stored 16-bit byte-swapped
        // (`ROM_LOAD16_WORD_SWAP`, e.g. SSP `$0010F300` as `[0x10, 0x00, 0x00, 0xF3]`,
        // reset PC `$00C0xxxx` as `[0xC0, 0x00, ...]`, or `$C00402` `JMP` as `[0xF9, 0x4E]`).
        // Normalize little-endian BYO BIOS images into native 68000 big-endian byte order.
        let already_be = (data[0] == 0x00 && data[1] == 0x10)
            || (data[4] == 0x00 && (data[5] == 0xC0 || data[5] == 0xC1))
            || (data[0x0402] == 0x4E && data[0x0403] == 0xF9);
        let is_byte_swapped = !already_be
            && ((data[0] == 0x10 && data[1] == 0x00)
                || ((data[4] == 0xC0 || data[4] == 0xC1) && data[5] == 0x00)
                || (data[0x0402] == 0xF9 && data[0x0403] == 0x4E));
        if is_byte_swapped {
            for pair in data.chunks_exact_mut(2) {
                pair.swap(0, 1);
            }
        }
        self.bus.byo_bios = Some(data);
        self.reset(ResetKind::Hard);
        Ok(())
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.bus.cart.fingerprint
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // Pure guest-only deterministic TLV sections — ZERO P/S/M/C/V/BIOS ROM bytes!
        let meta = NeoGeoMetaSaveState {
            frame_number: self.frame_number,
            config: self.bus.config,
            m68k_cycle_debt: self.m68k_cycle_debt,
            z80_pixel_accum: self.z80_pixel_accum,
            ym_pixel_accum: self.ym_pixel_accum,
            use_bios_vectors: self.bus.use_bios_vectors,
            p_bank: self.bus.p_bank,
            memcard_unlock1: self.bus.memcard_unlock1,
            memcard_unlock2: self.bus.memcard_unlock2,
            memcard_reg_select: self.bus.memcard_reg_select,
            memcard_bank: self.bus.memcard_bank,
            sram_write_enable: self.bus.sram_write_enable,
            sound_cmd: self.bus.sound_cmd,
            sound_reply: self.bus.sound_reply,
            z80_nmi_enable: self.bus.z80_nmi_enable,
            z80_nmi_pending: self.bus.z80_nmi_pending,
            z80_banks: self.bus.z80_banks,
            watchdog_cycles: self.bus.watchdog_cycles,
            watchdog_kicks: self.bus.watchdog_kicks,
            watchdog_resets: self.bus.watchdog_resets,
        };
        writer.write_section_serde("META", 1, &meta)?;
        writer.write_section_serde("CPU_M68K", 1, &self.m68k.save_state())?;
        writer.write_section_bytes("CPU_Z80", 1, &self.z80.to_bytes())?;
        // `"MAIN_RAM"` is tracked by `RewindBuffer`'s 4 KiB dirty-page XOR+lz4 fast path!
        writer.write_section_bytes("MAIN_RAM", 1, &self.bus.wram)?;
        writer.write_section_bytes("Z80_RAM", 1, &self.bus.z80_ram)?;
        writer.write_section_serde("LSPC2", 1, &self.bus.lspc2.save_state())?;
        writer.write_section_serde("AUDIO", 1, &self.bus.audio.save_state())?;
        writer.write_section_serde("INPUT", 1, &self.bus.input)?;
        writer.write_section_serde("RTC", 1, &self.bus.rtc)?;
        writer.write_section_bytes("MEMCARD", 1, &self.bus.memcard)?;
        writer.write_section_bytes("NVRAM", 1, &self.bus.nvram)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::NeoGeo, NEOGEO_SCHEMA_VERSION)?;

        let (_, meta): (u16, NeoGeoMetaSaveState) = reader.read_section_serde("META")?;
        let (_, m68k_st): (u16, M68kSaveState) = reader.read_section_serde("CPU_M68K")?;
        let (_, z80_raw) = reader.read_section_bytes("CPU_Z80")?;
        if z80_raw.len() != CPU_Z80_STATE_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid Z80 CPU state length ({}, expected {})",
                z80_raw.len(),
                CPU_Z80_STATE_BYTES
            )));
        }
        let mut z80_arr = [0u8; CPU_Z80_STATE_BYTES];
        z80_arr.copy_from_slice(z80_raw);

        let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
        if main_ram.len() != NEOGEO_WRAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid 68k WRAM length ({}, expected {})",
                main_ram.len(),
                NEOGEO_WRAM_BYTES
            )));
        }
        let (_, z80_ram) = reader.read_section_bytes("Z80_RAM")?;
        if z80_ram.len() != NEOGEO_Z80_RAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid Z80 RAM length ({}, expected {})",
                z80_ram.len(),
                NEOGEO_Z80_RAM_BYTES
            )));
        }

        let (_, lspc_st): (u16, Lspc2SaveState) = reader.read_section_serde("LSPC2")?;
        let (_, audio_st): (u16, NeoGeoAudioSaveState) = reader.read_section_serde("AUDIO")?;
        let (_, input_st): (u16, NeoGeoInput) = reader.read_section_serde("INPUT")?;
        let (_, rtc_st): (u16, Upd4990aRtc) = reader.read_section_serde("RTC")?;
        let (_, memcard) = reader.read_section_bytes("MEMCARD")?;
        let (_, nvram) = reader.read_section_bytes("NVRAM")?;

        if memcard.len() != NEOGEO_MEMCARD_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid Memory Card length ({}, expected {NEOGEO_MEMCARD_BYTES})",
                memcard.len()
            )));
        }
        if nvram.len() != NEOGEO_NVRAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid MVS NVRAM length ({}, expected {NEOGEO_NVRAM_BYTES})",
                nvram.len()
            )));
        }

        let bios_changed = self.bus.config.machine_mode != meta.config.machine_mode
            || self.bus.config.region != meta.config.region;
        self.frame_number = meta.frame_number;
        self.bus.config = meta.config;
        if bios_changed {
            self.bus.rebuild_hle_bios();
        }
        self.m68k_cycle_debt = meta.m68k_cycle_debt;
        self.z80_pixel_accum = meta.z80_pixel_accum;
        self.ym_pixel_accum = meta.ym_pixel_accum;
        self.bus.use_bios_vectors = meta.use_bios_vectors;
        self.bus.p_bank = meta.p_bank;
        self.bus.memcard_unlock1 = meta.memcard_unlock1;
        self.bus.memcard_unlock2 = meta.memcard_unlock2;
        self.bus.memcard_reg_select = meta.memcard_reg_select;
        self.bus.memcard_bank = meta.memcard_bank;
        self.bus.sram_write_enable = meta.sram_write_enable;
        self.bus.sound_cmd = meta.sound_cmd;
        self.bus.sound_reply = meta.sound_reply;
        self.bus.z80_nmi_enable = meta.z80_nmi_enable;
        self.bus.z80_nmi_pending = meta.z80_nmi_pending;
        self.bus.z80_banks = meta.z80_banks;
        self.bus.watchdog_cycles = meta.watchdog_cycles;
        self.bus.watchdog_kicks = meta.watchdog_kicks;
        self.bus.watchdog_resets = meta.watchdog_resets;
        self.bus.watchdog_reset_pending = false;

        self.m68k.load_state(&m68k_st);
        self.z80 = CpuZ80::from_bytes(&z80_arr);
        self.bus.wram.copy_from_slice(main_ram);
        self.bus.z80_ram.copy_from_slice(z80_ram);
        self.bus.lspc2.load_state(&lspc_st);
        self.bus.audio.load_state(&audio_st);
        self.bus.input = input_st;
        self.bus.rtc = rtc_st;
        self.bus.memcard.copy_from_slice(memcard);
        self.bus.nvram.copy_from_slice(nvram);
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
