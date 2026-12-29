// SPDX-License-Identifier: MIT
//! Complete MSX / MSX2 / MSX2+ system bus (`MsxBus` implementing `BusZ80`).
//!
//! Wires together:
//! - `SlotManager` (4×4 expanded slots, Memory Mapper `$FC..=$FF`, Kanji `$D8..=$DB`, Hangul, 4 KiB Fastmem)
//! - `Vdp` (`$98..=$9B`, TMS9918A / V9938 / V9958, scanline catch-up, VBlank & Line IRQs)
//! - `Ppi8255` (`$A8..=$AB`, primary slots, 11×8 keyboard matrix, cassette motor/CASOUT, key-click)
//! - `RtcRp5c01` (`$B4/$B5`, deterministic Ricoh RP5C01 RTC)
//! - `MsxAudioMixer` (PSG `$A0..=$A2`, OPLL `$7C/$7D`, Y8950 `$C0/$C1`, OPL4 `$C4..=$C7` & `$7E/$7F`)
//! - `MsxJoystickPorts` (2P Gamepad Port A/B + authentic MSX Mouse 4-nibble strobe protocol + CASIN)
//! - `FdcController` (WD2793 `$7FF8..=$7FFF` or TC8566AF `$7FF2..=$7FF5` in Disk ROM Slot 3-2)
//! - `CassetteDeck` (`.cas` realtime FSK pulse streaming + BIOS fast-load support)
//! - Stack-allocated `EventScheduler<MsxEvent, 16>` with zero heap allocations in hot loops.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, pointer_flags, InputFrame};
use wasmulator_cpu_z80::BusZ80;
use wasmulator_fdc_disk::{
    FdcController, FdcSnapshot, Tc8566BusLayout, Wd2793BusLayout, MAX_SECTOR_SIZE,
};
use wasmulator_runtime_common::{EventScheduler, SchedulerSnapshot};
use wasmulator_sound_psg::PsgIoPorts;

use crate::audio::MsxAudioMixer;
use crate::cassette::CassetteDeck;
use crate::ppi::Ppi8255;
use crate::profile::{MsxConfig, MsxFdcKind, MSX_Z80_CYCLES_PER_LINE};
use crate::rtc::RtcRp5c01;
use crate::slots::SlotManager;
use crate::vdp::Vdp;

/// Default Disk ROM / FDC expansion slot (`Primary 3, Subslot 2`).
pub const DEFAULT_FDC_SLOT: (usize, usize) = (3, 2);

/// MSX Mouse inter-nibble timeout in Z80 cycles (~1.5 ms at 3.579545 MHz).
const MOUSE_TIMEOUT_CYCLES: u32 = 5_400;

/// Hardware events managed by the stack-allocated [`EventScheduler`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MsxEvent {
    ScanlineEnd,
    FrameComplete,
}

/// Authentic MSX 2P Gamepad + MSX Mouse (4-nibble Pin 8 strobe protocol) wired to PSG R14/R15.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MsxJoystickPorts {
    /// Active-low packed joystick button state for Port A (`0`) and Port B (`1`).
    /// Bits: `0=Up, 1=Down, 2=Left, 3=Right, 4=TriggerA, 5=TriggerB` (`0` = pressed).
    pub pad_low: [u8; 2],
    /// Last value written to PSG R15 (Port B output latch).
    pub port_b_latch: u8,
    /// Explicit MSX Mouse port assignment (`Some(0)` = Port A, `Some(1)` = Port B, `None` = auto on Port A when pointer active).
    pub explicit_mouse_port: Option<u8>,
    /// Whether the current host `InputFrame` reports an active pointer / pointer-lock mouse.
    pub pointer_active: bool,
    /// Accumulated relative X movement (`+` = right, `-` = left) awaiting mouse latch.
    pub mouse_accum_x: i32,
    /// Accumulated relative Y movement (`+` = down, `-` = up) awaiting mouse latch.
    pub mouse_accum_y: i32,
    /// Host mouse button mask (bit 0 = Left, bit 1 = Right).
    pub mouse_buttons: u8,
    /// Latched 8-bit two's complement X offset (MSX convention: `-dx`, so left=+ / right=-).
    pub mouse_latched_x: u8,
    /// Latched 8-bit two's complement Y offset (MSX convention: `-dy`, so up=+ / down=-).
    pub mouse_latched_y: u8,
    /// Current 4-nibble strobe phase (`0` = idle/ready for rising edge, `1..=3` = mid-packet).
    pub mouse_phase: u8,
    /// Current 4-bit nibble output on R14 bits `0..=3`.
    pub mouse_nibble: u8,
    /// Previous Pin 8 strobe level for the active mouse port.
    pub mouse_prev_strobe: bool,
    /// Countdown cycles until an incomplete mouse packet resets cleanly to phase 0.
    pub mouse_timeout: u32,
    /// Active KANA / Hangul LED state from PSG R15 bit 7 (active-low: `0` = ON).
    pub kana_led_on: bool,
}

impl MsxJoystickPorts {
    pub const fn new() -> Self {
        Self {
            pad_low: [0x3F, 0x3F],
            port_b_latch: 0x8F,
            explicit_mouse_port: None,
            pointer_active: false,
            mouse_accum_x: 0,
            mouse_accum_y: 0,
            mouse_buttons: 0,
            mouse_latched_x: 0,
            mouse_latched_y: 0,
            mouse_phase: 0,
            mouse_nibble: 0x0F,
            mouse_prev_strobe: false,
            mouse_timeout: 0,
            kana_led_on: false,
        }
    }

    pub fn reset(&mut self) {
        let explicit = self.explicit_mouse_port;
        *self = Self::new();
        self.explicit_mouse_port = explicit;
    }

    /// Returns which joystick port (`Some(0)` or `Some(1)`) currently acts as an MSX Mouse.
    #[inline]
    pub const fn active_mouse_port(&self) -> Option<u8> {
        match self.explicit_mouse_port {
            Some(p) if p < 2 => Some(p),
            _ if self.pointer_active => Some(0),
            _ => None,
        }
    }

    /// Updates live 2P gamepad and relative MSX Mouse state from a host [`InputFrame`].
    #[inline]
    pub fn update_from_input_frame(&mut self, frame: &InputFrame) {
        self.pad_low[0] = pack_msx_pad_active_low(frame.pad_buttons[0]);
        self.pad_low[1] = pack_msx_pad_active_low(frame.pad_buttons[1]);

        let active = (frame.pointer_flags & pointer_flags::ACTIVE) != 0;
        self.pointer_active = active;
        if active || self.explicit_mouse_port.is_some() {
            if frame.pointer_x != 0 {
                self.mouse_accum_x = self
                    .mouse_accum_x
                    .saturating_add(i32::from(frame.pointer_x))
                    .clamp(-4096, 4096);
            }
            if frame.pointer_y != 0 {
                self.mouse_accum_y = self
                    .mouse_accum_y
                    .saturating_add(i32::from(frame.pointer_y))
                    .clamp(-4096, 4096);
            }
            self.mouse_buttons = frame.pointer_buttons & 0x03;
        } else {
            self.mouse_buttons = 0;
        }
    }

    /// Advances the MSX Mouse inter-nibble timeout counter by `z80_cycles`.
    #[inline]
    pub fn step_cycles(&mut self, z80_cycles: u32) {
        if self.mouse_timeout > 0 {
            if z80_cycles >= self.mouse_timeout {
                self.mouse_timeout = 0;
                self.mouse_phase = 0;
                self.mouse_nibble = 0x0F;
            } else {
                self.mouse_timeout -= z80_cycles;
            }
        }
    }

    /// Handles a PSG R15 (Port B) output write: updates joystick select, KANA LED, and mouse Pin 8 strobe.
    pub fn on_write_port_b(&mut self, val: u8) {
        self.port_b_latch = val;
        self.kana_led_on = (val & 0x80) == 0;

        if let Some(mport) = self.active_mouse_port() {
            let strobe_bit = if mport == 0 { 0x10 } else { 0x20 };
            let strobe = (val & strobe_bit) != 0;
            if strobe != self.mouse_prev_strobe {
                self.mouse_prev_strobe = strobe;
                self.on_mouse_strobe_edge(strobe);
            }
        }
    }

    /// Authentic 4-nibble MSX Mouse strobe edge handler:
    /// - Rising edge (`0 -> 1`) at phase 0: latch `(-dx, -dy)` into 8-bit two's complement and present X high nibble.
    /// - Falling edge (`1 -> 0`) at phase 1: present X low nibble.
    /// - Rising edge (`0 -> 1`) at phase 2: present Y high nibble.
    /// - Falling edge (`1 -> 0`) at phase 3: present Y low nibble and arm phase 0 for next packet.
    fn on_mouse_strobe_edge(&mut self, rising: bool) {
        self.mouse_timeout = MOUSE_TIMEOUT_CYCLES;
        if rising {
            match self.mouse_phase {
                0 => {
                    let dx = self.mouse_accum_x.clamp(-127, 127);
                    let dy = self.mouse_accum_y.clamp(-127, 127);
                    self.mouse_accum_x -= dx;
                    self.mouse_accum_y -= dy;
                    // Hardware MSX mouse transmits negated two's complement delta (-dx, -dy).
                    self.mouse_latched_x = (-(dx as i8)) as u8;
                    self.mouse_latched_y = (-(dy as i8)) as u8;
                    self.mouse_nibble = (self.mouse_latched_x >> 4) & 0x0F;
                    self.mouse_phase = 1;
                }
                2 => {
                    self.mouse_nibble = (self.mouse_latched_y >> 4) & 0x0F;
                    self.mouse_phase = 3;
                }
                _ => {}
            }
        } else {
            match self.mouse_phase {
                1 => {
                    self.mouse_nibble = self.mouse_latched_x & 0x0F;
                    self.mouse_phase = 2;
                }
                3 => {
                    self.mouse_nibble = self.mouse_latched_y & 0x0F;
                    self.mouse_phase = 0;
                }
                _ => {}
            }
        }
    }

    /// Computes PSG R14 (Port A) input byte combining selected joystick/mouse port + CASIN bit 7.
    #[inline]
    pub fn read_port_a(&self, cas_in: bool) -> u8 {
        let selected_port = u8::from((self.port_b_latch & 0x40) != 0);
        let low6 = if self.active_mouse_port() == Some(selected_port) {
            let mut bits = self.mouse_nibble & 0x0F;
            // Bits 4 (Left) and 5 (Right) are active-low (`0` = pressed, `1` = released).
            if (self.mouse_buttons & 0x01) == 0 {
                bits |= 0x10;
            }
            if (self.mouse_buttons & 0x02) == 0 {
                bits |= 0x20;
            }
            bits
        } else {
            self.pad_low[selected_port as usize] & 0x3F
        };
        let cas_bit = if cas_in { 0x80 } else { 0x00 };
        cas_bit | 0x40 | low6
    }
}

/// Ephemeral zero-cost adapter implementing [`PsgIoPorts`] over [`MsxJoystickPorts`] + `cas_in`.
struct PsgPortBridge<'a> {
    joysticks: &'a mut MsxJoystickPorts,
    cas_in: bool,
}

impl PsgIoPorts for PsgPortBridge<'_> {
    #[inline]
    fn read_port_a(&mut self) -> u8 {
        self.joysticks.read_port_a(self.cas_in)
    }

    #[inline]
    fn read_port_b(&mut self) -> u8 {
        self.joysticks.port_b_latch
    }

    #[inline]
    fn write_port_b(&mut self, val: u8) {
        self.joysticks.on_write_port_b(val);
    }
}

/// Packs canonical `core-api::button_bits` into MSX 6-bit active-low joystick bits:
/// `0=Up, 1=Down, 2=Left, 3=Right, 4=TriggerA, 5=TriggerB` (`0` = pressed, `1` = released).
#[inline]
pub const fn pack_msx_pad_active_low(buttons: u32) -> u8 {
    let mut out = 0x3Fu8;
    if (buttons & button_bits::UP) != 0 {
        out &= !(1 << 0);
    }
    if (buttons & button_bits::DOWN) != 0 {
        out &= !(1 << 1);
    }
    if (buttons & button_bits::LEFT) != 0 {
        out &= !(1 << 2);
    }
    if (buttons & button_bits::RIGHT) != 0 {
        out &= !(1 << 3);
    }
    if (buttons & button_bits::A) != 0 {
        out &= !(1 << 4);
    }
    if (buttons & button_bits::B) != 0 {
        out &= !(1 << 5);
    }
    out
}

/// Serializable FDC section snapshot (`"FDC"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FdcSectionState {
    pub enabled: bool,
    pub fdc_kind: MsxFdcKind,
    pub slot_primary: u8,
    pub slot_subslot: u8,
    pub snapshot: FdcSnapshot,
}

/// Serializable scheduler, timing catch-up, joystick/mouse, and system control state (`"SCHEDULER"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MsxSchedulerState {
    pub config: MsxConfig,
    pub frame_number: u64,
    pub total_cycles: u64,
    pub pending_vdp_cycles: u32,
    pub pending_audio_cycles: u32,
    pub pending_fdc_cycles: u32,
    pub pending_cas_cycles: u32,
    pub system_control: u8,
    pub joysticks: MsxJoystickPorts,
    pub scheduler: SchedulerSnapshot<MsxEvent>,
}

/// Complete MSX / MSX2 / MSX2+ system bus implementing [`BusZ80`].
pub struct MsxBus {
    pub config: MsxConfig,
    pub slots: SlotManager,
    pub vdp: Vdp,
    pub ppi: Ppi8255,
    pub rtc: RtcRp5c01,
    pub audio: MsxAudioMixer,
    pub fdc: FdcController,
    pub fdc_enabled: bool,
    pub fdc_kind: MsxFdcKind,
    pub fdc_slot: (usize, usize),
    pub cassette: CassetteDeck,
    pub joysticks: MsxJoystickPorts,
    pub scheduler: EventScheduler<MsxEvent, 16>,

    // Scanline-accurate catch-up timing state
    pub total_cycles: u64,
    pub pending_vdp_cycles: u32,
    pub pending_audio_cycles: u32,
    pub pending_fdc_cycles: u32,
    pub pending_cas_cycles: u32,
    /// When `true`, BIOS `TAPION`/`TAPIN` fast-load owns the cassette cursor, suppressing realtime FSK `tick()`.
    pub cassette_fast_load_active: bool,
    pub cycles_to_next_scanline: u32,
    pub irq_cached: bool,
    /// MSX2/MSX2+ System Control latch written via port `$F5`.
    pub system_control: u8,

    // Debug memory-access hook (disabled during run_frame -> zero overhead)
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u16, u8, bool)>,
}

impl MsxBus {
    /// Constructs a new MSX bus initialized from `config`.
    pub fn new(config: MsxConfig) -> Self {
        let fdc = match config.fdc_kind {
            MsxFdcKind::Wd2793 => FdcController::new_wd2793(),
            MsxFdcKind::Tc8566 => FdcController::new_tc8566(),
        };
        let mut bus = Self {
            slots: SlotManager::for_profile(config.profile, config.ram_kib),
            vdp: Vdp::new(config.profile.vdp_chip(), config.region),
            ppi: Ppi8255::new(config.keyboard_layout),
            rtc: RtcRp5c01::new(),
            audio: MsxAudioMixer::new(config),
            fdc,
            fdc_enabled: config.enable_fdc,
            fdc_kind: config.fdc_kind,
            fdc_slot: DEFAULT_FDC_SLOT,
            cassette: CassetteDeck::new(),
            joysticks: MsxJoystickPorts::new(),
            scheduler: EventScheduler::new(),
            config,
            total_cycles: 0,
            pending_vdp_cycles: 0,
            pending_audio_cycles: 0,
            pending_fdc_cycles: 0,
            pending_cas_cycles: 0,
            cassette_fast_load_active: false,
            cycles_to_next_scanline: MSX_Z80_CYCLES_PER_LINE,
            irq_cached: false,
            system_control: 0,
            track_mem_access: false,
            last_mem_access: None,
        };
        bus.reschedule_events();
        bus
    }

    /// Resets all MSX subsystems deterministically (preserving mounted media/BIOS/wavebank).
    pub fn reset(&mut self, hard: bool) {
        self.slots.reset(hard);
        self.vdp.reset(hard);
        self.ppi.reset();
        self.rtc.reset(hard);
        self.audio.reset();
        self.audio.set_opll_enabled(self.config.enable_fmpac);
        self.fdc.reset();
        self.cassette.set_motor(false);
        if hard {
            self.cassette.rewind();
            self.total_cycles = 0;
        }
        self.joysticks.reset();
        self.pending_vdp_cycles = 0;
        self.pending_audio_cycles = 0;
        self.pending_fdc_cycles = 0;
        self.pending_cas_cycles = 0;
        self.cassette_fast_load_active = false;
        self.cycles_to_next_scanline = self.vdp.cycles_until_next_event().max(1);
        self.irq_cached = false;
        self.system_control = 0;
        self.last_mem_access = None;
        self.scheduler.reset();
        self.reschedule_events();
    }

    /// Switches FDC silicon variant (`WD2793` or `TC8566AF`), preserving any mounted floppy drives!
    pub fn set_fdc_kind(&mut self, kind: MsxFdcKind) {
        if self.fdc_kind == kind {
            return;
        }
        let next = match kind {
            MsxFdcKind::Wd2793 => FdcController::new_wd2793(),
            MsxFdcKind::Tc8566 => FdcController::new_tc8566(),
        };
        self.replace_fdc_controller(kind, next);
    }

    /// Switches FDC controller to an explicit WD2793 bus layout (`Standard7FF8`, `National7FB8`,
    /// or `MicrosolIoD0`) while preserving any mounted floppy drives.
    pub fn set_wd2793_layout(&mut self, layout: Wd2793BusLayout) {
        if let FdcController::Wd2793(wd) = &self.fdc {
            if wd.bus_layout() == layout {
                self.fdc_kind = MsxFdcKind::Wd2793;
                self.config.fdc_kind = MsxFdcKind::Wd2793;
                return;
            }
        }
        self.replace_fdc_controller(
            MsxFdcKind::Wd2793,
            FdcController::new_wd2793_with_layout(layout),
        );
    }

    /// Switches FDC controller to an explicit TC8566AF bus layout (`Msx7FF2` or `Msx7FF8`) while
    /// preserving any mounted floppy drives.
    pub fn set_tc8566_layout(&mut self, layout: Tc8566BusLayout) {
        if let FdcController::Tc8566(tc) = &self.fdc {
            if tc.bus_layout() == layout {
                self.fdc_kind = MsxFdcKind::Tc8566;
                self.config.fdc_kind = MsxFdcKind::Tc8566;
                return;
            }
        }
        self.replace_fdc_controller(
            MsxFdcKind::Tc8566,
            FdcController::new_tc8566_with_layout(layout),
        );
    }

    fn replace_fdc_controller(&mut self, kind: MsxFdcKind, mut next: FdcController) {
        let d0 = self.fdc.eject_disk(0);
        let d1 = self.fdc.eject_disk(1);
        if let Some(s) = d0 {
            let _ = next.mount_disk(0, s);
        }
        if let Some(s) = d1 {
            let _ = next.mount_disk(1, s);
        }
        self.fdc = next;
        self.fdc_kind = kind;
        self.config.fdc_kind = kind;
    }

    /// Updates PPI keyboard matrix, 2P gamepads, and relative MSX Mouse from a host [`InputFrame`].
    #[inline]
    pub fn set_input_frame(&mut self, frame: &InputFrame) {
        self.ppi.update_from_input_frame(frame);
        self.joysticks.update_from_input_frame(frame);
    }

    /// Recomputes and caches the composite Z80 `/INT` line (`VDP || Y8950 || OPL4`).
    #[inline(always)]
    pub fn refresh_irq_line(&mut self) -> bool {
        self.irq_cached = self.vdp.irq_line() || self.audio.irq_pending();
        self.irq_cached
    }

    /// Schedules the next scanline / frame completion milestone on the stack-allocated `EventScheduler`.
    fn reschedule_events(&mut self) {
        let now = self.total_cycles;
        self.scheduler.advance_to(now);
        let to_line = u64::from(self.vdp.cycles_until_next_event().max(1));
        let lines_left = u64::from(
            self.config
                .region
                .lines_per_frame()
                .saturating_sub(self.vdp.scanline()),
        );
        let kind = if lines_left <= 1 {
            MsxEvent::FrameComplete
        } else {
            MsxEvent::ScanlineEnd
        };
        let _ = self
            .scheduler
            .schedule_unique_at(now.saturating_add(to_line), kind);
    }

    /// Advances subsystem catch-up counters after executing a Z80 instruction of `z80_cycles` T-states.
    ///
    /// Runs at full speed with zero heap allocation: flushes VDP/audio/FDC/cassette lazily on
    /// scanline boundaries (`228` Z80 cycles) or immediately on hardware I/O accesses.
    #[inline(always)]
    pub fn advance_after_instruction(&mut self, z80_cycles: u32) {
        self.total_cycles = self.total_cycles.wrapping_add(u64::from(z80_cycles));
        self.pending_vdp_cycles += z80_cycles;
        self.pending_audio_cycles += z80_cycles;
        if self.fdc_enabled {
            self.pending_fdc_cycles += z80_cycles;
        }
        if self.cassette.motor_on() && !self.cassette_fast_load_active {
            self.pending_cas_cycles += z80_cycles;
        }
        if self.joysticks.mouse_timeout > 0 {
            self.joysticks.step_cycles(z80_cycles);
        }

        if self.pending_vdp_cycles >= self.cycles_to_next_scanline {
            self.flush_scanline_subsystems();
        }
    }

    #[inline(never)]
    fn flush_scanline_subsystems(&mut self) {
        self.catch_up_vdp();
        self.catch_up_audio();
        if self.fdc_enabled {
            self.catch_up_fdc();
        }
        if self.cassette.motor_on() && !self.cassette_fast_load_active {
            self.catch_up_cassette();
        }
        self.refresh_irq_line();
    }

    /// Catches up the VDP to the exact current Z80 cycle.
    #[inline]
    pub fn catch_up_vdp(&mut self) {
        let pending = self.pending_vdp_cycles;
        if pending > 0 {
            self.pending_vdp_cycles = 0;
            self.vdp.step_cycles(pending);
            self.cycles_to_next_scanline = self.vdp.cycles_until_next_event().max(1);
            self.scheduler.advance_to(self.total_cycles);
            while self.scheduler.pop_due().is_some() {}
            if self.scheduler.is_empty() {
                self.reschedule_events();
            }
        }
    }

    /// Catches up all active sound chips (PSG, SCC/SCC+, OPLL, Y8950, OPL4) to the current Z80 cycle.
    #[inline]
    pub fn catch_up_audio(&mut self) {
        let pending = self.pending_audio_cycles;
        if pending > 0 {
            self.pending_audio_cycles = 0;
            let click = self.ppi.key_click_sample();
            self.audio.advance_cycles(pending, &mut self.slots, click);
        }
    }

    /// Catches up FDC motor/seek/transfer timers to the current Z80 cycle.
    #[inline]
    pub fn catch_up_fdc(&mut self) {
        let pending = self.pending_fdc_cycles;
        if pending > 0 {
            self.pending_fdc_cycles = 0;
            self.fdc.step_cycles(pending);
        }
    }

    /// Catches up realtime `.cas` cassette FSK pulse streaming to the current Z80 cycle.
    #[inline]
    pub fn catch_up_cassette(&mut self) {
        let pending = self.pending_cas_cycles;
        if pending > 0 {
            self.pending_cas_cycles = 0;
            self.cassette.tick(pending);
        }
    }

    /// Catches up every subsystem (called at frame boundaries and before SaveState capture).
    pub fn catch_up_all(&mut self) {
        self.catch_up_vdp();
        self.catch_up_audio();
        if self.fdc_enabled {
            self.catch_up_fdc();
        }
        self.catch_up_cassette();
        self.refresh_irq_line();
    }

    /// Returns `true` if `addr` lies in the active FDC controller's memory-mapped register window
    /// AND the active MSX slot for that page matches `self.fdc_slot` (typically Slot `3-2`).
    #[inline]
    fn is_fdc_mmio_addr(&self, addr: u16) -> bool {
        if !self.fdc_enabled {
            return false;
        }
        let page = (addr >> 14) as usize;
        if (page != 1 && page != 2) || self.slots.active_slot_for_page(page) != self.fdc_slot {
            return false;
        }
        let page_off = addr & 0x3FFF;
        match &self.fdc {
            FdcController::Wd2793(wd) => match wd.bus_layout() {
                Wd2793BusLayout::Standard7FF8 => (0x3FF8..=0x3FFF).contains(&page_off),
                Wd2793BusLayout::National7FB8 => (0x3FB8..=0x3FBF).contains(&page_off),
                Wd2793BusLayout::MicrosolIoD0 => false,
            },
            FdcController::Tc8566(tc) => match tc.bus_layout() {
                Tc8566BusLayout::Msx7FF2 => (0x3FF2..=0x3FF5).contains(&page_off),
                Tc8566BusLayout::Msx7FF8 => (0x3FF8..=0x3FFB).contains(&page_off),
            },
        }
    }

    /// Exports the complete raw `.dsk` byte image of Drive A (`0`) or Drive B (`1`) after flushing
    /// (used by Web OPFS writable floppy persistence via `WasmulatorMsx::export_media`).
    pub fn export_floppy_image(&mut self, drive: usize) -> Option<Vec<u8>> {
        self.catch_up_fdc();
        let _ = self.fdc.flush_drive(drive);
        let geom = self.fdc.disk_geometry(drive)?;
        let total = usize::try_from(geom.byte_len()).ok()?;
        let sec_size = usize::from(geom.sector_size);
        let mut image = vec![0u8; total];
        let mut sec_buf = [0u8; MAX_SECTOR_SIZE];

        let drives = match &mut self.fdc {
            FdcController::Wd2793(wd) => wd.drives_mut(),
            FdcController::Tc8566(tc) => tc.drives_mut(),
        };
        let drv = drives.get_mut(drive)?;

        let mut offset = 0usize;
        for track in 0..geom.tracks {
            for side in 0..geom.sides {
                for sector in 1..=geom.sectors_per_track {
                    if let Some(n) = drv.read_sector(track, side, sector, &mut sec_buf) {
                        let copy_len = n.min(sec_size).min(total - offset);
                        image[offset..offset + copy_len].copy_from_slice(&sec_buf[..copy_len]);
                    }
                    offset += sec_size;
                }
            }
        }
        Some(image)
    }

    /// Captures the `"FDC"` SaveState section.
    pub fn save_fdc_section(&self) -> FdcSectionState {
        FdcSectionState {
            enabled: self.fdc_enabled,
            fdc_kind: self.fdc_kind,
            slot_primary: self.fdc_slot.0 as u8,
            slot_subslot: self.fdc_slot.1 as u8,
            snapshot: self.fdc.save_snapshot(),
        }
    }

    /// Restores the `"FDC"` SaveState section (switching controller variant if needed).
    pub fn load_fdc_section(
        &mut self,
        state: FdcSectionState,
    ) -> Result<(), wasmulator_core_api::CoreError> {
        self.fdc_enabled = state.enabled;
        self.fdc_slot = (
            usize::from(state.slot_primary & 3),
            usize::from(state.slot_subslot & 3),
        );
        self.set_fdc_kind(state.fdc_kind);
        self.fdc
            .load_snapshot(&state.snapshot)
            .map_err(|e| wasmulator_core_api::CoreError::InvalidState(e.to_string()))
    }

    /// Captures the `"SCHEDULER"` SaveState section.
    pub fn save_scheduler_section(&self, frame_number: u64) -> MsxSchedulerState {
        MsxSchedulerState {
            config: self.config,
            frame_number,
            total_cycles: self.total_cycles,
            pending_vdp_cycles: self.pending_vdp_cycles,
            pending_audio_cycles: self.pending_audio_cycles,
            pending_fdc_cycles: self.pending_fdc_cycles,
            pending_cas_cycles: self.pending_cas_cycles,
            system_control: self.system_control,
            joysticks: self.joysticks,
            scheduler: self.scheduler.snapshot(),
        }
    }

    /// Restores the `"SCHEDULER"` SaveState section.
    pub fn restore_scheduler_section(&mut self, state: &MsxSchedulerState) {
        self.config = state.config;
        self.total_cycles = state.total_cycles;
        self.pending_vdp_cycles = state.pending_vdp_cycles;
        self.pending_audio_cycles = state.pending_audio_cycles;
        self.pending_fdc_cycles = state.pending_fdc_cycles;
        self.pending_cas_cycles = state.pending_cas_cycles;
        self.system_control = state.system_control;
        self.joysticks = state.joysticks;
        let _ = self.scheduler.restore(&state.scheduler);
        self.cycles_to_next_scanline = self.vdp.cycles_until_next_event().max(1);
        self.refresh_irq_line();
    }
}

impl BusZ80 for MsxBus {
    #[inline(always)]
    fn read_mem(&mut self, addr: u16) -> u8 {
        // Hot fast path: 4 KiB Fastmem RAM hit.
        let val = if let Some(byte) = self.slots.read_fastmem(addr) {
            byte
        } else if self.is_fdc_mmio_addr(addr) {
            self.catch_up_fdc();
            self.fdc.read_mem(addr)
        } else {
            self.slots.read_non_fastmem(addr)
        };
        if self.track_mem_access {
            self.last_mem_access = Some((addr, val, false));
        }
        val
    }

    #[inline(always)]
    fn write_mem(&mut self, addr: u16, val: u8) {
        // Hot fast path: 4 KiB Fastmem RAM hit (excluding $0000 so Super Lode Runner snooping works).
        if addr != 0x0000 && self.slots.write_fastmem(addr, val) {
            if self.track_mem_access {
                self.last_mem_access = Some((addr, val, true));
            }
            return;
        }

        if self.is_fdc_mmio_addr(addr) {
            self.catch_up_fdc();
            self.fdc.write_mem(addr, val);
        } else {
            // Catch up audio before cartridge SCC/SCC+ or FM-PAC OPLL MMIO ($7FF4/$7FF5/$7FF6) writes!
            if (0x9800..=0x9FFF).contains(&addr) || (0xB800..=0xBFFF).contains(&addr) {
                let page = (addr >> 14) as usize;
                let (pri, _) = self.slots.active_slot_for_page(page);
                if (pri == 1 || pri == 2) && self.slots.has_scc_cartridge() {
                    self.catch_up_audio();
                }
            } else if matches!(addr, 0x7FF4..=0x7FF6)
                && self.slots.is_active_fmpac_cartridge_page1()
            {
                self.catch_up_audio();
                if addr == 0x7FF4 {
                    self.audio.set_opll_enabled(true);
                    self.audio.write_opll_addr(val);
                } else if addr == 0x7FF5 {
                    self.audio.set_opll_enabled(true);
                    self.audio.write_opll_data(val);
                }
                self.slots.write(addr, val);
                if addr == 0x7FF6 && (val & 0x01) != 0 {
                    self.audio.set_opll_enabled(true);
                }
                if self.track_mem_access {
                    self.last_mem_access = Some((addr, val, true));
                }
                return;
            }
            self.slots.write(addr, val);
        }

        if self.track_mem_access {
            self.last_mem_access = Some((addr, val, true));
        }
    }

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        self.slots.peek(addr)
    }

    #[inline]
    fn read_io(&mut self, port: u16) -> u8 {
        let p = port as u8;
        match p {
            // OPL4 Wave data/status ($7E/$7F)
            0x7E => {
                if self.audio.opl4_enabled() {
                    self.catch_up_audio();
                    self.audio.read_opl4_status()
                } else {
                    0xFF
                }
            }
            0x7F => {
                if self.audio.opl4_enabled() {
                    self.catch_up_audio();
                    self.audio.read_opl4_wave_data()
                } else {
                    0xFF
                }
            }

            // VDP ($98 = data, $99 = status S#0..S#9)
            0x98..=0x9B => {
                self.catch_up_vdp();
                let v = self.vdp.read_port(p - 0x98);
                self.refresh_irq_line();
                v
            }

            // PSG data read ($A2)
            0xA2 => {
                self.catch_up_audio();
                if self.cassette.motor_on() {
                    self.catch_up_cassette();
                }
                let mut bridge = PsgPortBridge {
                    joysticks: &mut self.joysticks,
                    cas_in: self.cassette.signal_level(),
                };
                self.audio.read_psg_data(&mut bridge)
            }

            // Intel 8255A PPI ($A8..=$AB)
            0xA8..=0xAB => self.ppi.read_port(p - 0xA8),

            // Ricoh RP5C01 RTC data read ($B5)
            0xB5 => {
                if self.config.profile.has_rtc() {
                    self.rtc.read_data() & 0x0F
                } else {
                    0xFF
                }
            }

            // Y8950 MSX-AUDIO status ($C0) / data ($C1)
            0xC0 => {
                if self.audio.y8950_enabled() {
                    self.catch_up_audio();
                    self.audio.read_y8950_status()
                } else {
                    0xFF
                }
            }
            0xC1 => {
                if self.audio.y8950_enabled() {
                    self.catch_up_audio();
                    let v = self.audio.read_y8950_data();
                    self.refresh_irq_line();
                    v
                } else {
                    0xFF
                }
            }

            // OPL4 MoonSound FM status ($C4)
            0xC4 => {
                if self.audio.opl4_enabled() {
                    self.catch_up_audio();
                    self.audio.read_opl4_status()
                } else {
                    0xFF
                }
            }

            // Microsol CDX-2 / Gradiente / DDX-30 I/O-mapped WD2793 FDC ($D0..=$D4)
            0xD0..=0xD4 if self.fdc_enabled && self.fdc.uses_microsol_io() => {
                self.catch_up_fdc();
                self.fdc.read_mem(u16::from(p))
            }

            // JIS Kanji ROM ($D8..=$DB)
            0xD8..=0xDB => {
                if self.config.profile.has_kanji_rom() {
                    self.slots.read_kanji(p)
                } else {
                    0xFF
                }
            }

            // Memory Mapper segment read ($FC..=$FF)
            0xFC..=0xFF if self.config.profile.has_memory_mapper() => self.slots.read_mapper(p),

            _ => 0xFF,
        }
    }

    #[inline]
    fn write_io(&mut self, port: u16, val: u8) {
        let p = port as u8;
        match p {
            // OPLL YM2413 MSX-MUSIC / FM-PAC ($7C = addr, $7D = data)
            0x7C => {
                if self.config.enable_fmpac || self.slots.has_fmpac_cartridge_io_enabled() {
                    self.catch_up_audio();
                    self.audio.set_opll_enabled(true);
                    self.audio.write_opll_addr(val);
                }
            }
            0x7D => {
                if self.config.enable_fmpac || self.slots.has_fmpac_cartridge_io_enabled() {
                    self.catch_up_audio();
                    self.audio.set_opll_enabled(true);
                    self.audio.write_opll_data(val);
                }
            }

            // OPL4 MoonSound Wave ($7E = addr, $7F = data)
            0x7E => {
                if self.audio.opl4_enabled() {
                    self.catch_up_audio();
                    self.audio.write_opl4_wave_addr(val);
                }
            }
            0x7F => {
                if self.audio.opl4_enabled() {
                    self.catch_up_audio();
                    self.audio.write_opl4_wave_data(val);
                }
            }

            // VDP ($98 = data, $99 = control, $9A = palette, $9B = indirect reg)
            0x98..=0x9B => {
                self.catch_up_vdp();
                self.vdp.write_port(p - 0x98, val);
                self.cycles_to_next_scanline = self.vdp.cycles_until_next_event().max(1);
                self.refresh_irq_line();
            }

            // PSG ($A0 = addr, $A1 = data)
            0xA0 => {
                self.catch_up_audio();
                self.audio.write_psg_addr(val);
            }
            0xA1 => {
                self.catch_up_audio();
                let mut bridge = PsgPortBridge {
                    joysticks: &mut self.joysticks,
                    cas_in: self.cassette.signal_level(),
                };
                self.audio.write_psg_data(val, &mut bridge);
            }

            // Intel 8255A PPI ($A8..=$AB)
            0xA8..=0xAB => {
                let port_idx = p - 0xA8;
                let prev_click = self.ppi.key_click_bit();
                let prev_motor = self.ppi.cassette_motor_on();
                if port_idx == 2 || port_idx == 3 {
                    // Catch up audio & cassette before Port C / BSR changes key-click or motor state.
                    self.catch_up_audio();
                    if prev_motor {
                        self.catch_up_cassette();
                    }
                }
                let slot_changed = self.ppi.write_port(port_idx, val);
                if slot_changed {
                    self.slots.write_primary_slot(self.ppi.primary_slot_reg());
                }
                if port_idx == 2 || port_idx == 3 {
                    let motor = self.ppi.cassette_motor_on();
                    if motor != prev_motor {
                        self.cassette_fast_load_active = false;
                        self.cassette.set_motor(motor);
                    }
                    self.cassette.set_cas_out(self.ppi.cassette_out());
                    let _ = prev_click;
                }
            }

            // Ricoh RP5C01 RTC ($B4 = addr, $B5 = data)
            0xB4 => {
                if self.config.profile.has_rtc() {
                    self.rtc.write_address(val);
                }
            }
            0xB5 => {
                if self.config.profile.has_rtc() {
                    self.rtc.write_data(val);
                }
            }

            // Y8950 MSX-AUDIO ($C0 = addr, $C1 = data)
            0xC0 => {
                if self.audio.y8950_enabled() {
                    self.catch_up_audio();
                    self.audio.write_y8950_addr(val);
                }
            }
            0xC1 => {
                if self.audio.y8950_enabled() {
                    self.catch_up_audio();
                    self.audio.write_y8950_data(val);
                    self.refresh_irq_line();
                }
            }

            // OPL4 MoonSound FM1 ($C4/$C5) & FM2 ($C6/$C7)
            0xC4 => {
                if self.audio.opl4_enabled() {
                    self.catch_up_audio();
                    self.audio.write_opl4_fm1_addr(val);
                }
            }
            0xC5 => {
                if self.audio.opl4_enabled() {
                    self.catch_up_audio();
                    self.audio.write_opl4_fm1_data(val);
                    self.refresh_irq_line();
                }
            }
            0xC6 => {
                if self.audio.opl4_enabled() {
                    self.catch_up_audio();
                    self.audio.write_opl4_fm2_addr(val);
                }
            }
            0xC7 => {
                if self.audio.opl4_enabled() {
                    self.catch_up_audio();
                    self.audio.write_opl4_fm2_data(val);
                    self.refresh_irq_line();
                }
            }

            // Microsol CDX-2 / Gradiente / DDX-30 I/O-mapped WD2793 FDC ($D0..=$D4)
            0xD0..=0xD4 if self.fdc_enabled && self.fdc.uses_microsol_io() => {
                self.catch_up_fdc();
                self.fdc.write_mem(u16::from(p), val);
            }

            // JIS Kanji ROM ($D8..=$DB)
            0xD8..=0xDB => {
                if self.config.profile.has_kanji_rom() {
                    self.slots.write_kanji(p, val);
                }
            }

            // MSX2/MSX2+ System Control register ($F5)
            0xF5 => {
                self.system_control = val;
            }

            // Memory Mapper segment write ($FC..=$FF)
            0xFC..=0xFF if self.config.profile.has_memory_mapper() => {
                self.slots.write_mapper(p, val);
            }

            _ => {}
        }
    }

    /// Standard MSX hardware inserts 1 wait T-state on every Z80 M1 opcode fetch cycle.
    #[inline(always)]
    fn m1_wait_states(&mut self, _addr: u16) -> u8 {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::MsxProfile;

    #[test]
    fn msx_mouse_4nibble_strobe_protocol_and_buttons() {
        let mut bus = MsxBus::new(MsxConfig::for_profile(MsxProfile::Msx2Plus));
        bus.joysticks.explicit_mouse_port = Some(0);

        let mut frame = InputFrame::neutral();
        frame.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
        frame.pointer_x = 12; // right +12 -> MSX mouse sends -12 = 0xF4
        frame.pointer_y = -20; // up -20 -> MSX mouse sends +20 = 0x14
        frame.pointer_buttons = 0x01; // Left button pressed
        bus.set_input_frame(&frame);

        // Configure PSG R7: Port A input (bit 6 = 0), Port B output (bit 7 = 1)
        bus.write_io(0xA0, 7);
        bus.write_io(0xA1, 0xBF);

        let read_r14 = |b: &mut MsxBus| -> u8 {
            b.write_io(0xA0, 14);
            b.read_io(0xA2)
        };
        let set_pin8 = |b: &mut MsxBus, high: bool| {
            b.write_io(0xA0, 15);
            b.write_io(0xA1, if high { 0x10 } else { 0x00 });
        };

        // Nibble 0: X high (0xF)
        set_pin8(&mut bus, true);
        let n0 = read_r14(&mut bus);
        assert_eq!(n0 & 0x0F, 0x0F);
        assert_eq!(n0 & 0x10, 0x00, "Left button active-low");
        assert_eq!(n0 & 0x20, 0x20, "Right button released");

        // Nibble 1: X low (0x4)
        set_pin8(&mut bus, false);
        let n1 = read_r14(&mut bus);
        assert_eq!(n1 & 0x0F, 0x04);

        // Nibble 2: Y high (0x1)
        set_pin8(&mut bus, true);
        let n2 = read_r14(&mut bus);
        assert_eq!(n2 & 0x0F, 0x01);

        // Nibble 3: Y low (0x4)
        set_pin8(&mut bus, false);
        let n3 = read_r14(&mut bus);
        assert_eq!(n3 & 0x0F, 0x04);

        let dx = ((n0 & 0x0F) << 4) | (n1 & 0x0F);
        let dy = ((n2 & 0x0F) << 4) | (n3 & 0x0F);
        assert_eq!(dx as i8, -12);
        assert_eq!(dy as i8, 20);
    }
}
