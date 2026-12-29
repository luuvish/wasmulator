// SPDX-License-Identifier: MIT
//! NEC PC-8801mkII SR / PC-8801MA Main CPU bus (`Pc88Bus` implementing `BusZ80`):
//! - `64 KiB` Main RAM + `512 KiB` Expanded RAM (`$E2`/`$E3`)
//! - Banked N88-BASIC Main ROM (`$0000..=$7FFF`), 4x8 KiB Ext ROMs (`$71`/`$32`), Text Window (`$70`/`$78`)
//! - Planar GVRAM (`$5C..=$5F`) + Hardware ALU (`$32`/`$34`/`$35`) + TVRAM (`$F000..=$FFFF`)
//! - Vectored IM 2 Interrupt Controller (`$E4`/`$E6`/`$AA`: RXRDY, VRTC, 600 Hz Timer, OPN/OPNA FM IRQ)
//! - Kanji ROM Level 1 (`$E8..=$EB`) & Level 2 (`$EC..=$EF`) backed by `wasmulator-jis-font`
//!   with seamless BYO `pc88-kanji` override
//! - `12x8` (+ SR extended `$0C..=$0E`) active-low keyboard matrix, 2-button OPN Joypad & Bus Mouse
//! - Cross-linked Main <-> Sub `i8255` PPI (`$FC..=$FF`) + μPD8251A Cassette USART (`$20`/`$21`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, pointer_flags, InputFrame};
use wasmulator_cpu_z80::BusZ80;
use wasmulator_jis_font::pc88_kanji_rom_read;
use wasmulator_sound_psg::PsgIoPorts;

use crate::audio::Pc88Audio;
use crate::cassette::Pc88Cassette;
use crate::hle::{build_hle_main_rom, HleBasicState};
use crate::profile::{Pc88BootMode, Pc88Config};
use crate::sub_cpu::SubCpuBus;
use crate::video::{Pc88Video, GVRAM_PLANE_SIZE};

/// Main RAM size (`64 KiB`).
pub const MAIN_RAM_SIZE: usize = 65_536;
/// Expanded RAM maximum size (`512 KiB` = 16 banks x 32 KiB).
pub const EXRAM_MAX_SIZE: usize = 512 * 1024;
/// Expanded RAM bank window size (`32 KiB`, `$0000..=$7FFF`).
pub const EXRAM_BANK_SIZE: usize = 32_768;

/// Bus Mouse inter-nibble timeout in Main CPU cycles (~2 ms at 4 MHz).
const MOUSE_TIMEOUT_CYCLES: u32 = 8_000;

/// PC-8801 Input Subsystem: 12x8 (+ SR extended) Keyboard Matrix, 2-button OPN Joypad, and Bus Mouse.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc88InputPorts {
    /// Active-high (`1 = pressed`) keyboard matrix copied from `InputFrame.keyboard_matrix[0..16]`.
    pub keyboard_matrix: [u8; 16],
    /// Active-low OPN Joypad Port A bits (`0=Up, 1=Down, 2=Left, 3=Right`; bits 4..7 = 1).
    pub joy_port_a_low: u8,
    /// Active-low OPN Joypad Port B bits (`0=TriggerA, 1=TriggerB`; bits 2..7 = 1).
    pub joy_port_b_low: u8,
    /// Relative Bus Mouse state (4-nibble strobe protocol via `$40` bit 6 `JOP1`).
    pub pointer_active: bool,
    pub mouse_accum_x: i32,
    pub mouse_accum_y: i32,
    pub mouse_buttons: u8,
    pub mouse_latched_x: u8,
    pub mouse_latched_y: u8,
    pub mouse_phase: u8,
    pub mouse_nibble: u8,
    pub mouse_prev_strobe: bool,
    pub mouse_timeout: u32,
}

impl Default for Pc88InputPorts {
    fn default() -> Self {
        Self::new()
    }
}

impl Pc88InputPorts {
    pub const fn new() -> Self {
        Self {
            keyboard_matrix: [0; 16],
            joy_port_a_low: 0xFF,
            joy_port_b_low: 0xFF,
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
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Updates keyboard matrix, OPN joypad, and relative Bus Mouse from host [`InputFrame`].
    #[inline]
    pub fn update_from_input_frame(&mut self, frame: &InputFrame) {
        self.keyboard_matrix = frame.keyboard_matrix;

        let p0 = frame.pad_buttons[0];
        let mut pa = 0xFFu8;
        if (p0 & button_bits::UP) != 0 {
            pa &= !(1 << 0);
        }
        if (p0 & button_bits::DOWN) != 0 {
            pa &= !(1 << 1);
        }
        if (p0 & button_bits::LEFT) != 0 {
            pa &= !(1 << 2);
        }
        if (p0 & button_bits::RIGHT) != 0 {
            pa &= !(1 << 3);
        }
        self.joy_port_a_low = pa;

        let mut pb = 0xFFu8;
        if (p0 & button_bits::A) != 0 {
            pb &= !(1 << 0);
        }
        if (p0 & button_bits::B) != 0 {
            pb &= !(1 << 1);
        }
        self.joy_port_b_low = pb;

        let active = (frame.pointer_flags & pointer_flags::ACTIVE) != 0;
        self.pointer_active = active;
        if active {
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

    /// Reads active-low PC-8801 keyboard port `$00..=$0E` (`0 = pressed`, `1 = released`).
    #[inline]
    pub const fn read_keyboard_port(&self, port: u8) -> u8 {
        if port < 15 {
            !self.keyboard_matrix[port as usize]
        } else {
            0xFF
        }
    }

    /// Handles PC-8801 Bus Mouse strobe (`$40` bit 6 `JOP1`).
    pub fn on_mouse_strobe(&mut self, strobe: bool) {
        if !self.pointer_active {
            self.mouse_prev_strobe = strobe;
            return;
        }
        if strobe == self.mouse_prev_strobe {
            return;
        }
        self.mouse_prev_strobe = strobe;
        self.mouse_timeout = MOUSE_TIMEOUT_CYCLES;

        if strobe {
            match self.mouse_phase {
                0 => {
                    let dx = self.mouse_accum_x.clamp(-127, 127);
                    let dy = self.mouse_accum_y.clamp(-127, 127);
                    self.mouse_accum_x -= dx;
                    self.mouse_accum_y -= dy;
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

    #[inline]
    pub fn step_cycles(&mut self, cycles: u32) {
        if self.mouse_timeout > 0 {
            if cycles >= self.mouse_timeout {
                self.mouse_timeout = 0;
                self.mouse_phase = 0;
                self.mouse_nibble = 0x0F;
            } else {
                self.mouse_timeout -= cycles;
            }
        }
    }

    /// Reads OPN SSG I/O Port A (`$0E`): 4-bit Bus Mouse nibble when pointer active, else Joypad D-Pad.
    #[inline]
    pub const fn read_opn_port_a(&self) -> u8 {
        if self.pointer_active {
            0xF0 | (self.mouse_nibble & 0x0F)
        } else {
            self.joy_port_a_low
        }
    }

    /// Reads OPN SSG I/O Port B (`$0F`): active-low Mouse L/R buttons when pointer active, else Joypad A/B.
    #[inline]
    pub const fn read_opn_port_b(&self) -> u8 {
        if self.pointer_active {
            let mut pb = 0xFFu8;
            if (self.mouse_buttons & 0x01) != 0 {
                pb &= !(1 << 0);
            }
            if (self.mouse_buttons & 0x02) != 0 {
                pb &= !(1 << 1);
            }
            pb
        } else {
            self.joy_port_b_low
        }
    }
}

/// Zero-cost adapter wiring [`Pc88InputPorts`] into `wasmulator-sound-opn` / `sound-psg`.
struct OpnIoBridge<'a> {
    inputs: &'a Pc88InputPorts,
}

impl PsgIoPorts for OpnIoBridge<'_> {
    #[inline]
    fn read_port_a(&mut self) -> u8 {
        self.inputs.read_opn_port_a()
    }

    #[inline]
    fn read_port_b(&mut self) -> u8 {
        self.inputs.read_opn_port_b()
    }
}

/// NEC PC-8801 8-level priority vectored IM 2 Interrupt Controller (`$E4`, `$E6`, `$32` bit 7).
///
/// Vectors:
/// - Level 0 (`0x00`): RXRDY (USART cassette / RS-232C)
/// - Level 1 (`0x02`): VRTC (Vertical Retrace start)
/// - Level 2 (`0x04`): 600 Hz Timer (`CLOCK`)
/// - Level 4 (`0x08`): OPN / OPNA FM Timer / ADPCM IRQ (unmasked when `$32` bit 7 == `0`)
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc88IrqController {
    /// Port `$E4`: priority level (`bits 2..0`) + priority enable (`bit 3`: `1` = mask >= level).
    pub level_reg: u8,
    /// Port `$E6`: interrupt enable mask (`bit 0 = RXRDY, bit 1 = VRTC, bit 2 = 600 Hz`).
    pub mask_reg: u8,
    /// Port `$32` bit 7: primary OPN/OPNA sound interrupt mask (`0` = enabled, `1` = masked).
    pub sound_mask_32: u8,
    /// Pending latched interrupt flags (`bit 0 = RXRDY, bit 1 = VRTC, bit 2 = 600 Hz, bit 4 = OPN`).
    pub pending: u8,
    /// 600 Hz Timer cycle accumulator.
    pub timer_600hz_accum: u32,
}

impl Default for Pc88IrqController {
    fn default() -> Self {
        Self::new()
    }
}

impl Pc88IrqController {
    pub const fn new() -> Self {
        Self {
            level_reg: 0x08, // Masked until guest configures $E4
            mask_reg: 0x00,
            sound_mask_32: 0x80, // Sound IRQ masked at power-on ($32 bit 7 = 1)
            pending: 0x00,
            timer_600hz_accum: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub fn write_level(&mut self, val: u8) {
        self.level_reg = val & 0x0F;
    }

    #[inline]
    pub fn write_mask(&mut self, val: u8) {
        self.mask_reg = val & 0x07;
        // Disabling an IRQ bit also clears its latched pending flag (hardware behavior).
        self.pending &= (val & 0x07) | !0x07;
    }

    #[inline]
    pub fn write_sound_mask(&mut self, val: u8) {
        self.sound_mask_32 = val & 0x80;
        if (val & 0x80) != 0 {
            self.pending &= !(1 << 4);
        }
    }

    #[inline]
    pub fn raise_rxrdy(&mut self) {
        if (self.mask_reg & 0x01) != 0 {
            self.pending |= 0x01;
        }
    }

    #[inline]
    pub fn raise_vrtc(&mut self) {
        if (self.mask_reg & 0x02) != 0 {
            self.pending |= 0x02;
        }
    }

    #[inline]
    pub fn raise_timer_600hz(&mut self) {
        if (self.mask_reg & 0x04) != 0 {
            self.pending |= 0x04;
        }
    }

    #[inline]
    pub fn sync_opn_irq(&mut self, opn_irq_line: bool) {
        if opn_irq_line && (self.sound_mask_32 & 0x80) == 0 {
            self.pending |= 1 << 4;
        } else {
            self.pending &= !(1 << 4);
        }
    }

    /// Advances the 600 Hz system timer by `cycles` Main CPU T-states.
    #[inline]
    pub fn step_600hz(&mut self, cycles: u32, main_clock_hz: u32) {
        let period = (main_clock_hz / 600).max(1);
        self.timer_600hz_accum = self.timer_600hz_accum.saturating_add(cycles);
        while self.timer_600hz_accum >= period {
            self.timer_600hz_accum -= period;
            self.raise_timer_600hz();
        }
    }

    /// Returns the highest-priority enabled pending interrupt level (`0..=7`), if any.
    #[inline]
    pub const fn active_level(&self) -> Option<u8> {
        let max_level = if (self.level_reg & 0x08) != 0 {
            self.level_reg & 0x07
        } else {
            8
        };
        if max_level == 0 {
            return None;
        }
        let mut lvl = 0u8;
        while lvl < max_level {
            if (self.pending & (1u8 << lvl)) != 0 {
                return Some(lvl);
            }
            lvl += 1;
        }
        None
    }

    /// Returns `true` when the Main Z80 `/INT` line should be asserted.
    #[inline]
    pub const fn irq_line(&self) -> bool {
        self.active_level().is_some()
    }

    /// Acknowledges the highest-priority pending interrupt and returns its IM 2 vector (`level * 2`).
    #[inline]
    pub fn acknowledge_vector(&mut self) -> u8 {
        if let Some(lvl) = self.active_level() {
            // Edge-latched interrupts (0, 1, 2) clear upon acknowledge; level-driven OPN (4)
            // stays cleared until OPN status is reset or next sync.
            self.pending &= !(1u8 << lvl);
            lvl * 2
        } else {
            0xFF
        }
    }
}

/// Serializable SaveState snapshot of Main Bus registers, banking, Kanji latches, IRQ, inputs & HLE.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc88BusState {
    pub text_window_70: u8,
    pub ext_rom_71: u8,
    pub exram_ctrl_e2: u8,
    pub exram_bank_e3: u8,
    pub exram_touched_mask: u16,
    pub port_40_out: u8,
    pub kanji_l1_addr: u16,
    pub kanji_l1_latch: [u8; 2],
    pub kanji_l2_addr: u16,
    pub kanji_l2_latch: [u8; 2],
    pub irq: Pc88IrqController,
    pub inputs: Pc88InputPorts,
    pub hle: HleBasicState,
    pub ppi: crate::sub_cpu::PpiLink,
    pub total_cycles: u64,
    pub pending_video_cycles: u32,
    pub pending_audio_cycles: u32,
    pub pending_sub_cycles: u32,
    pub sub_cycle_rem: u8,
}

/// Complete NEC PC-8801mkII SR / PC-8801MA system bus implementing [`BusZ80`] for the Main Z80.
pub struct Pc88Bus {
    pub config: Pc88Config,

    // Memories
    pub main_ram: Vec<u8>,
    pub exram: Vec<u8>,
    /// Bitmask of 32 KiB Expanded RAM banks (`0..16`) written since power-on (keeps SaveState tiny!).
    pub exram_touched_mask: u16,

    // Firmware ROMs (immutable BYO overrides + built-in clean-room HLE Main ROM)
    pub hle_n88_rom: Vec<u8>,
    pub byo_n88_rom: Option<Vec<u8>>,
    pub byo_n88_ext: [Option<Vec<u8>>; 4],
    pub byo_n80_rom: Option<Vec<u8>>,
    pub byo_kanji: Option<Vec<u8>>,
    pub byo_kanji2: Option<Vec<u8>>,

    // Subsystems
    pub video: Pc88Video,
    pub audio: Pc88Audio,
    pub cassette: Pc88Cassette,
    pub sub: SubCpuBus,
    pub irq: Pc88IrqController,
    pub inputs: Pc88InputPorts,
    pub hle: HleBasicState,

    // Memory banking & system control latches
    pub text_window_70: u8,
    pub ext_rom_71: u8,
    pub exram_ctrl_e2: u8,
    pub exram_bank_e3: u8,
    pub port_40_out: u8,

    // Kanji ROM Level 1 ($E8..=$EB) & Level 2 ($EC..=$EF) address & read latches
    pub kanji_l1_addr: u16,
    pub kanji_l1_latch: [u8; 2],
    pub kanji_l2_addr: u16,
    pub kanji_l2_latch: [u8; 2],

    // Catch-up timing counters
    pub total_cycles: u64,
    pub pending_video_cycles: u32,
    pub pending_audio_cycles: u32,
    pub pending_sub_cycles: u32,
    pub sub_cycle_rem: u8,
    pub ppi_touched: bool,

    // 4 KiB dirty-page bitset (0..16 = Main RAM, 16..28 = GVRAM, 28 = TVRAM, 29..33 = Sub-RAM, 33..161 = ExRAM)
    pub dirty_pages: [u64; 3],

    // Optional debug memory-access hook (disabled during run_frame -> zero overhead)
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u16, u8, bool)>,
}

impl Pc88Bus {
    pub fn new(config: Pc88Config) -> Self {
        let exram_bytes = config.exram_banks() * EXRAM_BANK_SIZE;
        Self {
            config,
            main_ram: vec![0u8; MAIN_RAM_SIZE],
            exram: vec![0u8; exram_bytes.max(EXRAM_BANK_SIZE)],
            exram_touched_mask: 0,
            hle_n88_rom: build_hle_main_rom(config.profile),
            byo_n88_rom: None,
            byo_n88_ext: [None, None, None, None],
            byo_n80_rom: None,
            byo_kanji: None,
            byo_kanji2: None,
            video: Pc88Video::new(config.scanlines_200, config.mode.is_15khz()),
            audio: Pc88Audio::new(config.profile),
            cassette: Pc88Cassette::new(),
            sub: SubCpuBus::new(),
            irq: Pc88IrqController::new(),
            inputs: Pc88InputPorts::new(),
            hle: HleBasicState::new(),
            text_window_70: 0x00,
            ext_rom_71: 0xFF,
            exram_ctrl_e2: 0x00,
            exram_bank_e3: 0x00,
            port_40_out: 0x00,
            kanji_l1_addr: 0,
            kanji_l1_latch: [0, 0],
            kanji_l2_addr: 0,
            kanji_l2_latch: [0, 0],
            total_cycles: 0,
            pending_video_cycles: 0,
            pending_audio_cycles: 0,
            pending_sub_cycles: 0,
            sub_cycle_rem: 0,
            ppi_touched: false,
            dirty_pages: [u64::MAX; 3],
            track_mem_access: false,
            last_mem_access: None,
        }
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.main_ram.fill(0);
            if self.exram_touched_mask != 0 {
                self.exram.fill(0);
                self.exram_touched_mask = 0;
            }
            self.total_cycles = 0;
            self.dirty_pages = [u64::MAX; 3];
        }
        self.video.reset(hard, self.config.mode.is_15khz());
        self.video.scanlines_200 = self.config.scanlines_200;
        if self.config.mode == Pc88BootMode::N {
            // Select N-BASIC ROM (`$31` bit 2 = 1) in N-mode
            self.video.port_31 |= 0x04;
        }
        self.audio.reset();
        self.cassette.reset(hard);
        self.sub.reset(hard);
        self.irq.reset();
        self.inputs.reset();
        self.hle.reset();

        self.text_window_70 = 0x00;
        self.ext_rom_71 = 0xFF;
        self.exram_ctrl_e2 = 0x00;
        self.exram_bank_e3 = 0x00;
        self.port_40_out = 0x00;
        self.kanji_l1_addr = 0;
        self.kanji_l1_latch = [0, 0];
        self.kanji_l2_addr = 0;
        self.kanji_l2_latch = [0, 0];
        self.pending_video_cycles = 0;
        self.pending_audio_cycles = 0;
        self.pending_sub_cycles = 0;
        self.sub_cycle_rem = 0;
        self.ppi_touched = false;
        self.last_mem_access = None;
    }

    /// Returns `true` when using the built-in clean-room HLE N88-BASIC Main ROM.
    #[inline]
    pub const fn using_hle_main_rom(&self) -> bool {
        if (self.video.port_31 & 0x04) != 0 && self.byo_n80_rom.is_some() {
            return false;
        }
        self.byo_n88_rom.is_none()
    }

    /// Returns `true` when Main ROM (`$0000..=$7FFF`) is currently mapped for reads.
    #[inline]
    pub const fn is_main_rom_mapped(&self) -> bool {
        (self.video.port_31 & 0x02) == 0 && (self.exram_ctrl_e2 & 0x01) == 0
    }

    // ---- Dirty Page Helpers (for 1-frame Rewind) ----

    #[inline]
    pub fn mark_page_dirty(&mut self, page: usize) {
        let word = page >> 6;
        if word < self.dirty_pages.len() {
            self.dirty_pages[word] |= 1u64 << (page & 63);
        }
    }

    #[inline]
    pub fn mark_main_ram_dirty(&mut self, addr: usize) {
        self.mark_page_dirty((addr >> 12) & 0x0F);
    }

    #[inline]
    pub fn mark_gvram_dirty(&mut self, gvram_off: usize) {
        self.mark_page_dirty(16 + (gvram_off >> 12).min(11));
    }

    #[inline]
    pub fn mark_all_gvram_dirty(&mut self) {
        for p in 16..28 {
            self.mark_page_dirty(p);
        }
    }

    #[inline]
    pub fn mark_tvram_dirty(&mut self) {
        self.mark_page_dirty(28);
    }

    #[inline]
    pub fn mark_exram_dirty(&mut self, exram_off: usize) {
        self.mark_page_dirty(33 + (exram_off >> 12).min(127));
    }

    pub fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        // Fold any dirty Sub-RAM pages into pages 29..33
        let sub_mask = self.sub.dirty_ram_pages;
        if sub_mask != 0 {
            for p in 0..4usize {
                if (sub_mask & (1u8 << p)) != 0 {
                    self.mark_page_dirty(29 + p);
                }
            }
            self.sub.dirty_ram_pages = 0;
        }
        for (i, dst) in out_bitset.iter_mut().enumerate() {
            *dst = if i < self.dirty_pages.len() {
                let v = self.dirty_pages[i];
                self.dirty_pages[i] = 0;
                v
            } else {
                0
            };
        }
    }

    // ---- Kanji ROM Level 1 ($E8..=$EB) & Level 2 ($EC..=$EF) ----

    /// Looks up `(left, right)` byte pair from BYO `pc88-kanji` / `pc88-kanji2` if mounted,
    /// else falls back to embedded `wasmulator-jis-font`.
    #[inline]
    pub fn fetch_kanji_pair(&self, level2: bool, word_addr: u16) -> (u8, u8) {
        let word_off = usize::from(word_addr) * 2;
        if level2 {
            if let Some(byo2) = self.byo_kanji2.as_ref() {
                if word_off + 1 < byo2.len() {
                    return (byo2[word_off], byo2[word_off + 1]);
                }
            }
            if let Some(byo) = self.byo_kanji.as_ref() {
                let off = 131_072usize + word_off;
                if off + 1 < byo.len() {
                    return (byo[off], byo[off + 1]);
                }
            }
        } else if let Some(byo) = self.byo_kanji.as_ref() {
            if word_off + 1 < byo.len() {
                return (byo[word_off], byo[word_off + 1]);
            }
        }
        pc88_kanji_rom_read(level2, u32::from(word_addr))
    }

    #[inline]
    pub fn write_kanji_port(&mut self, port: u8, val: u8) {
        match port {
            0xE8 => {
                self.kanji_l1_addr = (self.kanji_l1_addr & 0xFF00) | u16::from(val);
            }
            0xE9 => {
                self.kanji_l1_addr = (self.kanji_l1_addr & 0x00FF) | (u16::from(val) << 8);
            }
            0xEA => {
                let (left, right) = self.fetch_kanji_pair(false, self.kanji_l1_addr);
                self.kanji_l1_latch = [left, right];
            }
            0xEB => {}
            0xEC => {
                self.kanji_l2_addr = (self.kanji_l2_addr & 0xFF00) | u16::from(val);
            }
            0xED => {
                self.kanji_l2_addr = (self.kanji_l2_addr & 0x00FF) | (u16::from(val) << 8);
            }
            0xEE => {
                let (left, right) = self.fetch_kanji_pair(true, self.kanji_l2_addr);
                self.kanji_l2_latch = [left, right];
            }
            0xEF => {}
            _ => {}
        }
    }

    #[inline]
    pub fn read_kanji_port(&mut self, port: u8) -> u8 {
        match port {
            0xE8 => {
                let (left, right) = self.fetch_kanji_pair(false, self.kanji_l1_addr);
                self.kanji_l1_latch = [left, right];
                right
            }
            0xE9 => {
                let (left, right) = self.fetch_kanji_pair(false, self.kanji_l1_addr);
                self.kanji_l1_latch = [left, right];
                left
            }
            0xEC => {
                let (left, right) = self.fetch_kanji_pair(true, self.kanji_l2_addr);
                self.kanji_l2_latch = [left, right];
                right
            }
            0xED => {
                let (left, right) = self.fetch_kanji_pair(true, self.kanji_l2_addr);
                self.kanji_l2_latch = [left, right];
                left
            }
            _ => 0xFF,
        }
    }

    // ---- Subsystem Catch-Up ----

    #[inline]
    pub fn set_input_frame(&mut self, frame: &InputFrame) {
        self.inputs.update_from_input_frame(frame);
    }

    #[inline]
    pub fn catch_up_video(&mut self) {
        let pending = self.pending_video_cycles;
        if pending > 0 {
            self.pending_video_cycles = 0;
            let cpl = self.config.profile.cycles_per_line(self.config.mode);
            let total = self.config.mode.total_lines();
            let vis = self.config.mode.visible_lines();
            if self.video.step_cycles(pending, cpl, total, vis) {
                self.irq.raise_vrtc();
            }
        }
    }

    #[inline]
    pub fn catch_up_audio(&mut self) {
        let pending = self.pending_audio_cycles;
        if pending > 0 {
            self.pending_audio_cycles = 0;
            let mut io = OpnIoBridge {
                inputs: &self.inputs,
            };
            self.audio.advance_cycles(pending, &mut io);
            self.irq.sync_opn_irq(self.audio.irq_pending());
        }
    }

    /// Advances counters after one Main Z80 instruction (`t` T-states).
    #[inline(always)]
    pub fn advance_after_main_instruction(&mut self, t: u32) {
        self.total_cycles = self.total_cycles.wrapping_add(u64::from(t));
        self.pending_video_cycles += t;
        self.pending_audio_cycles += t;

        // Sub-CPU runs at 4 MHz (1:1 at 4 MHz, 1:2 at 8 MHz with exact odd-cycle carry)
        let sub_t = if self.config.profile.is_8mhz() {
            let sum = u32::from(self.sub_cycle_rem) + t;
            self.sub_cycle_rem = (sum & 1) as u8;
            sum >> 1
        } else {
            t
        };
        self.pending_sub_cycles += sub_t;

        // 600 Hz system timer
        self.irq.step_600hz(t, self.config.profile.main_clock_hz());

        // Cassette USART byte timing
        if self.cassette.motor_on() && self.cassette.is_loaded() {
            self.cassette.step_cycles(t);
            if self.cassette.rx_irq_pending() {
                self.irq.raise_rxrdy();
            }
        }

        // Bus Mouse timeout
        if self.inputs.mouse_timeout > 0 {
            self.inputs.step_cycles(t);
        }

        // Flush video & audio cleanly every scanline
        let cpl = self.config.profile.cycles_per_line(self.config.mode);
        if self.pending_video_cycles >= cpl {
            self.catch_up_video();
            self.catch_up_audio();
        }
    }

    /// Catches up video & audio to exact current Main CPU cycle.
    pub fn catch_up_main_peripherals(&mut self) {
        self.catch_up_video();
        self.catch_up_audio();
    }

    /// Reads the active Main ROM byte at `$0000..=$7FFF` (honoring N-BASIC `$31` bit 2,
    /// Ext ROM bank `$71`/`$32`, open-socket `0xFF`, and BYO overrides).
    #[inline]
    fn read_main_rom(&self, addr: u16) -> u8 {
        if (self.video.port_31 & 0x04) != 0 {
            if let Some(n80) = self.byo_n80_rom.as_ref() {
                if !n80.is_empty() {
                    return n80[usize::from(addr) % n80.len()];
                }
            }
        }
        if addr >= 0x6000 && (self.ext_rom_71 & 0x01) == 0 {
            let ext_idx = usize::from(self.video.port_32 & 0x03);
            if let Some(ext) = self.byo_n88_ext[ext_idx].as_ref() {
                if !ext.is_empty() {
                    return ext[usize::from(addr - 0x6000) % ext.len()];
                }
            }
            // Unpopulated 4th ROM socket reads open-bus 0xFF (never falls through to N88 Main ROM).
            return 0xFF;
        }
        if let Some(byo) = self.byo_n88_rom.as_ref() {
            if !byo.is_empty() {
                return byo[usize::from(addr) % byo.len()];
            }
        }
        self.hle_n88_rom[usize::from(addr) % self.hle_n88_rom.len()]
    }

    #[inline]
    fn exram_offset(&self, addr: u16) -> Option<usize> {
        let banks = self.config.exram_banks();
        if banks == 0 {
            return None;
        }
        let bank = usize::from(self.exram_bank_e3 & 0x0F);
        if bank >= banks {
            return None;
        }
        let off = bank * EXRAM_BANK_SIZE + usize::from(addr);
        if off < self.exram.len() {
            Some(off)
        } else {
            None
        }
    }

    /// Computes authentic active-low DIP switch byte returned on `$31` read:
    /// - Bit 0 = `0` (BASIC mode; `1` = Terminal mode)
    /// - Bit 1 = `0` in N88-BASIC (`V2`/`V1H`/`V1S`), `1` in N-BASIC (`N`)
    /// - Bits 3..2 = `11` (default RS-232C DIP SW2-3/SW2-4 OFF)
    /// - Bit 5 = `0` when Drive 1 mounted (Disk Boot), `1` when diskless (ROM BASIC)
    /// - Bit 6 = `1` High-Speed (`V2`, `V1H`), `0` Standard-Speed (`V1S`, `N`)
    /// - Bit 7 = `0` V2 mode, `1` V1 / N mode
    #[inline]
    fn dip_switch_31(&self) -> u8 {
        let mut v = 0x0Cu8; // Bit 0 = 0 (BASIC mode), SW2-3/4 default OFF
        match self.config.mode {
            Pc88BootMode::V2 => {
                // V2: bit 7 = 0 (V2), bit 6 = 1 (High-speed)
                v |= 0x40;
            }
            Pc88BootMode::V1H => {
                // V1H: bit 7 = 1 (V1), bit 6 = 1 (High-speed)
                v |= 0xC0;
            }
            Pc88BootMode::V1S => {
                // V1S: bit 7 = 1 (V1), bit 6 = 0 (Standard-speed)
                v |= 0x80;
            }
            Pc88BootMode::N => {
                // N-BASIC: bit 7 = 1, bit 1 = 1 (N-BASIC)
                v |= 0x82;
            }
        }
        if !self.sub.fdc.is_disk_mounted(0) {
            v |= 0x20;
        }
        v
    }

    /// Side-effect-free peek of Main CPU I/O ports (`$00..=$FF`) for `DebugInspector`.
    pub fn peek_io_port(&self, port: u8) -> u8 {
        match port {
            0x00..=0x0E => self.inputs.read_keyboard_port(port),
            0x21 => self.cassette.usart_read_status(),
            0x30 => 0x33, // Active-low DIP SW1: bit0=1 (BASIC), bit1=1 (N88), bit2=0 (80-col), bit3=0 (25-line)
            0x31 => self.dip_switch_31(),
            0x32 => self.video.port_32,
            0x40 => {
                let mut st = 0x00u8;
                if self.config.mode.is_15khz() {
                    st |= 0x02;
                }
                if self.video.vrtc {
                    st |= 0x20;
                }
                st
            }
            0x44 => self.audio.read_port0_status(),
            0x46 => self.audio.read_port1_status(),
            0x51 => self.video.crtc.read_status(),
            0x5C => match self.video.gvram_bank {
                0 => 0xF9,
                1 => 0xFA,
                2 => 0xFC,
                _ => 0xF8,
            },
            0x6E => {
                if self.config.profile.is_8mhz() {
                    0x00
                } else {
                    0x80
                }
            }
            0x70 => self.text_window_70,
            0x71 => self.ext_rom_71,
            0xE2 => self.exram_ctrl_e2,
            0xE3 => self.exram_bank_e3,
            0xE4 => self.irq.level_reg,
            0xE6 => self.irq.mask_reg,
            0xE8 => self.kanji_l1_latch[1],
            0xE9 => self.kanji_l1_latch[0],
            0xEC => self.kanji_l2_latch[1],
            0xED => self.kanji_l2_latch[0],
            0xFC..=0xFF => self.sub.ppi.main_read(port - 0xFC),
            _ => 0xFF,
        }
    }

    pub fn save_bus_state(&self) -> Pc88BusState {
        Pc88BusState {
            text_window_70: self.text_window_70,
            ext_rom_71: self.ext_rom_71,
            exram_ctrl_e2: self.exram_ctrl_e2,
            exram_bank_e3: self.exram_bank_e3,
            exram_touched_mask: self.exram_touched_mask,
            port_40_out: self.port_40_out,
            kanji_l1_addr: self.kanji_l1_addr,
            kanji_l1_latch: self.kanji_l1_latch,
            kanji_l2_addr: self.kanji_l2_addr,
            kanji_l2_latch: self.kanji_l2_latch,
            irq: self.irq,
            inputs: self.inputs,
            hle: self.hle.clone(),
            ppi: self.sub.ppi,
            total_cycles: self.total_cycles,
            pending_video_cycles: self.pending_video_cycles,
            pending_audio_cycles: self.pending_audio_cycles,
            pending_sub_cycles: self.pending_sub_cycles,
            sub_cycle_rem: self.sub_cycle_rem,
        }
    }

    pub fn load_bus_state(&mut self, state: &Pc88BusState) {
        self.text_window_70 = state.text_window_70;
        self.ext_rom_71 = state.ext_rom_71;
        self.exram_ctrl_e2 = state.exram_ctrl_e2;
        self.exram_bank_e3 = state.exram_bank_e3;
        self.exram_touched_mask = state.exram_touched_mask;
        self.port_40_out = state.port_40_out;
        self.kanji_l1_addr = state.kanji_l1_addr;
        self.kanji_l1_latch = state.kanji_l1_latch;
        self.kanji_l2_addr = state.kanji_l2_addr;
        self.kanji_l2_latch = state.kanji_l2_latch;
        self.irq = state.irq;
        self.inputs = state.inputs;
        self.hle = state.hle.clone();
        self.sub.ppi = state.ppi;
        self.total_cycles = state.total_cycles;
        self.pending_video_cycles = state.pending_video_cycles;
        self.pending_audio_cycles = state.pending_audio_cycles;
        self.pending_sub_cycles = state.pending_sub_cycles;
        self.sub_cycle_rem = state.sub_cycle_rem & 1;
    }
}

impl BusZ80 for Pc88Bus {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        let val = match addr {
            0x0000..=0x7FFF => {
                if (self.exram_ctrl_e2 & 0x01) != 0 {
                    if let Some(off) = self.exram_offset(addr) {
                        self.exram[off]
                    } else {
                        0xFF
                    }
                } else if (self.video.port_31 & 0x02) != 0 {
                    self.main_ram[usize::from(addr)]
                } else {
                    self.read_main_rom(addr)
                }
            }
            0x8000..=0x83FF => {
                if (self.video.port_31 & 0x02) == 0 {
                    let mapped = (u16::from(self.text_window_70) << 8).wrapping_add(addr - 0x8000);
                    self.main_ram[usize::from(mapped)]
                } else {
                    self.main_ram[usize::from(addr)]
                }
            }
            0x8400..=0xBFFF => self.main_ram[usize::from(addr)],
            0xC000..=0xFFFF => {
                if self.video.is_alu_gvram_mapped()
                    || (!self.video.alu_mode && self.video.gvram_bank < 3)
                {
                    self.video.read_gvram(usize::from(addr - 0xC000))
                } else if addr >= 0xF000 && (self.video.port_32 & 0x10) == 0 {
                    self.video.tvram[usize::from(addr - 0xF000)]
                } else {
                    self.main_ram[usize::from(addr)]
                }
            }
        };

        if self.track_mem_access {
            self.last_mem_access = Some((addr, val, false));
        }
        val
    }

    #[inline]
    fn write_mem(&mut self, addr: u16, val: u8) {
        match addr {
            0x0000..=0x7FFF => {
                if (self.exram_ctrl_e2 & 0x10) != 0 {
                    if let Some(off) = self.exram_offset(addr) {
                        self.exram[off] = val;
                        let bank = usize::from(self.exram_bank_e3 & 0x0F);
                        self.exram_touched_mask |= 1u16 << bank;
                        self.mark_exram_dirty(off);
                    }
                } else {
                    // On PC-8801, writes to $0000..=$7FFF always write through to Main RAM!
                    let a = usize::from(addr);
                    self.main_ram[a] = val;
                    self.mark_main_ram_dirty(a);
                }
            }
            0x8000..=0x83FF => {
                let mapped = if (self.video.port_31 & 0x02) == 0 {
                    (u16::from(self.text_window_70) << 8).wrapping_add(addr - 0x8000)
                } else {
                    addr
                };
                let a = usize::from(mapped);
                self.main_ram[a] = val;
                self.mark_main_ram_dirty(a);
            }
            0x8400..=0xBFFF => {
                let a = usize::from(addr);
                self.main_ram[a] = val;
                self.mark_main_ram_dirty(a);
            }
            0xC000..=0xFFFF => {
                if self.video.is_alu_gvram_mapped() {
                    let off = usize::from(addr - 0xC000);
                    self.video.write_gvram(off, val);
                    self.mark_gvram_dirty(off);
                    self.mark_gvram_dirty(GVRAM_PLANE_SIZE + off);
                    self.mark_gvram_dirty(GVRAM_PLANE_SIZE * 2 + off);
                } else if !self.video.alu_mode && self.video.gvram_bank < 3 {
                    let off = usize::from(addr - 0xC000);
                    let plane = usize::from(self.video.gvram_bank);
                    self.video.write_gvram(off, val);
                    self.mark_gvram_dirty(plane * GVRAM_PLANE_SIZE + off);
                } else if addr >= 0xF000 && (self.video.port_32 & 0x10) == 0 {
                    self.video.tvram[usize::from(addr - 0xF000)] = val;
                    self.mark_tvram_dirty();
                } else {
                    let a = usize::from(addr);
                    self.main_ram[a] = val;
                    self.mark_main_ram_dirty(a);
                }
            }
        }

        if self.track_mem_access {
            self.last_mem_access = Some((addr, val, true));
        }
    }

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x7FFF => {
                if (self.exram_ctrl_e2 & 0x01) != 0 {
                    self.exram_offset(addr).map_or(0xFF, |off| self.exram[off])
                } else if (self.video.port_31 & 0x02) != 0 {
                    self.main_ram[usize::from(addr)]
                } else {
                    self.read_main_rom(addr)
                }
            }
            0x8000..=0x83FF => {
                if (self.video.port_31 & 0x02) == 0 {
                    let mapped = (u16::from(self.text_window_70) << 8).wrapping_add(addr - 0x8000);
                    self.main_ram[usize::from(mapped)]
                } else {
                    self.main_ram[usize::from(addr)]
                }
            }
            0x8400..=0xBFFF => self.main_ram[usize::from(addr)],
            0xC000..=0xFFFF => {
                if self.video.is_alu_gvram_mapped()
                    || (!self.video.alu_mode && self.video.gvram_bank < 3)
                {
                    self.video.peek_gvram(usize::from(addr - 0xC000))
                } else if addr >= 0xF000 && (self.video.port_32 & 0x10) == 0 {
                    self.video.tvram[usize::from(addr - 0xF000)]
                } else {
                    self.main_ram[usize::from(addr)]
                }
            }
        }
    }

    #[inline]
    fn read_io(&mut self, port: u16) -> u8 {
        let p = port as u8;
        match p {
            // 12x8 + SR extended Keyboard Matrix (active-low: 0 = pressed)
            0x00..=0x0E => self.inputs.read_keyboard_port(p),
            // μPD8251A Cassette USART ($20 Data, $21 Status)
            0x20 => self.cassette.usart_read_data(),
            0x21 => self.cassette.usart_read_status(),
            // DIP switches & System Control readback
            0x30 => 0x33, // Active-low DIP SW1: bit0=1 (BASIC), bit1=1 (N88), bit2=0 (80-col), bit3=0 (25-line)
            0x31 => self.dip_switch_31(),
            0x32 => self.video.port_32,
            // System Status / VRTC / CRT 15/24 kHz
            0x40 => {
                self.catch_up_video();
                let mut st = 0x00u8;
                if self.config.mode.is_15khz() {
                    st |= 0x02; // 1 = 15 kHz, 0 = 24 kHz
                }
                if self.video.vrtc {
                    st |= 0x20; // VRTC
                }
                st
            }
            // Yamaha OPN (YM2203) / OPNA (YM2608) Ports $44..=$47
            0x44 => {
                self.catch_up_audio();
                self.audio.read_port0_status()
            }
            0x45 => {
                self.catch_up_audio();
                let mut io = OpnIoBridge {
                    inputs: &self.inputs,
                };
                self.audio.read_port0_data(&mut io)
            }
            0x46 => {
                self.catch_up_audio();
                self.audio.read_port1_status()
            }
            0x47 => {
                self.catch_up_audio();
                self.audio.read_port1_data()
            }
            // μPD3301 CRTC ($50 Data, $51 Status)
            0x50 => self.video.crtc.read_data(),
            0x51 => {
                self.catch_up_video();
                self.video.crtc.read_status()
            }
            // Active GVRAM bank status ($5C)
            0x5C => match self.video.gvram_bank {
                0 => 0xF9,
                1 => 0xFA,
                2 => 0xFC,
                _ => 0xF8,
            },
            // μPD8257 DMAC ($60..=$68)
            0x60..=0x68 => self.video.dmac.read_port(p - 0x60),
            // CPU Clock Mode ($6E: bit 7 = 0 for 8 MHz MA, 1 for 4 MHz mkIISR)
            0x6E => {
                if self.config.profile.is_8mhz() {
                    0x00
                } else {
                    0x80
                }
            }
            // Text Window ($70) & Ext ROM Bank ($71)
            0x70 => self.text_window_70,
            0x71 => self.ext_rom_71,
            // Expanded RAM Control ($E2/$E3)
            0xE2 => self.exram_ctrl_e2,
            0xE3 => self.exram_bank_e3,
            // Kanji ROM Level 1 ($E8/$E9) & Level 2 ($EC/$ED)
            0xE8 | 0xE9 | 0xEC | 0xED => self.read_kanji_port(p),
            // Main <-> Sub i8255 PPI ($FC..=$FF)
            0xFC..=0xFF => {
                self.sub.service_hle_ppi();
                self.ppi_touched = true;
                self.sub.ppi.main_read(p - 0xFC)
            }
            _ => 0xFF,
        }
    }

    #[inline]
    fn write_io(&mut self, port: u16, val: u8) {
        let p = port as u8;
        match p {
            // μPD8251A Cassette USART
            0x20 => self.cassette.usart_write_data(val),
            0x21 => self.cassette.usart_write_ctrl(val),
            // System Control 1 ($30: cols, text color, cassette motor bit 2)
            0x30 => {
                self.video.port_30 = val;
                self.cassette.set_motor((val & 0x04) != 0);
            }
            // System Control 2 ($31: 200/400 line, RAM/ROM mode, N/N88, GRPH, COLOR)
            0x31 => {
                self.video.port_31 = val;
            }
            // System Control 3 ($32: Ext ROM sel 1..0, TVRAM bit 4, Analog Palette bit 5,
            // ALU bit 6, Primary OPN/OPNA INT4 Sound IRQ Mask bit 7 [0=enabled, 1=masked])
            0x32 => {
                self.catch_up_audio();
                self.video.port_32 = val;
                self.video.analog_palette = (val & 0x20) != 0;
                self.video.alu_mode = (val & 0x40) != 0;
                self.irq.write_sound_mask(val);
                self.irq.sync_opn_irq(self.audio.irq_pending());
            }
            // Hardware ALU Registers ($34 ALU1, $35 ALU2)
            0x34 => {
                self.video.alu.alu1 = val;
            }
            0x35 => {
                self.video.alu.alu2 = val;
            }
            // System Strobe / Beeper / Bus Mouse Strobe ($40)
            0x40 => {
                self.catch_up_audio();
                self.port_40_out = val;
                self.audio.set_beeper((val & 0x20) != 0, (val & 0x80) != 0);
                self.inputs.on_mouse_strobe((val & 0x40) != 0);
            }
            // Yamaha OPN / OPNA Ports $44..=$47
            0x44 => {
                self.catch_up_audio();
                self.audio.write_port0_addr(val);
            }
            0x45 => {
                self.catch_up_audio();
                let mut io = OpnIoBridge {
                    inputs: &self.inputs,
                };
                self.audio.write_port0_data(val, &mut io);
                self.irq.sync_opn_irq(self.audio.irq_pending());
            }
            0x46 => {
                self.catch_up_audio();
                self.audio.write_port1_addr(val);
            }
            0x47 => {
                self.catch_up_audio();
                let mut io = OpnIoBridge {
                    inputs: &self.inputs,
                };
                self.audio.write_port1_data(val, &mut io);
                self.irq.sync_opn_irq(self.audio.irq_pending());
            }
            // μPD3301 CRTC ($50 Param, $51 Command)
            0x50 => self.video.crtc.write_param(val),
            0x51 => self.video.crtc.write_command(val),
            // Background color ($52) & Plane Display Mask ($53)
            0x52 => self.video.write_bg_color(val),
            0x53 => self.video.port_53 = val,
            // 8-Entry Palette ($54..=$5B)
            0x54..=0x5B => self.video.write_palette(usize::from(p - 0x54), val),
            // GVRAM Bank Select ($5C=Blue, $5D=Red, $5E=Green, $5F=Main RAM)
            0x5C => self.video.gvram_bank = 0,
            0x5D => self.video.gvram_bank = 1,
            0x5E => self.video.gvram_bank = 2,
            0x5F => {
                self.video.gvram_bank = 3;
                // Ensure OUT ($5F) always returns Main RAM cleanly at $C000..=$FFFF.
                self.video.alu.alu2 &= !0x80;
            }
            // μPD8257 DMAC ($60..=$68)
            0x60..=0x68 => self.video.dmac.write_port(p - 0x60, val),
            // Text Window Offset ($70), Ext ROM Bank ($71), Text Window Increment ($78)
            0x70 => self.text_window_70 = val,
            0x71 => self.ext_rom_71 = val,
            0x78 => self.text_window_70 = self.text_window_70.wrapping_add(1),
            // Secondary Sound Board II Mask ($AA — primary OPN/OPNA INT4 is masked by $32 bit 7)
            0xAA => {}
            // Expanded RAM Control ($E2) & Bank Select ($E3)
            0xE2 => self.exram_ctrl_e2 = val,
            0xE3 => self.exram_bank_e3 = val & 0x0F,
            // Interrupt Controller ($E4 Priority Level, $E6 Mask)
            0xE4 => self.irq.write_level(val),
            0xE6 => self.irq.write_mask(val),
            // Kanji ROM Level 1 ($E8..=$EB) & Level 2 ($EC..=$EF)
            0xE8..=0xEF => self.write_kanji_port(p, val),
            // Main <-> Sub i8255 PPI ($FC..=$FF)
            0xFC..=0xFF => {
                self.sub.ppi.main_write(p - 0xFC, val);
                self.sub.service_hle_ppi();
                self.ppi_touched = true;
            }
            _ => {}
        }
    }

    #[inline]
    fn read_irq_data(&mut self) -> u8 {
        self.irq.acknowledge_vector()
    }
}
