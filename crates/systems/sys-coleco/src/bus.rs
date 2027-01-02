// SPDX-License-Identifier: MIT
//! Zero-allocation static-dispatch ColecoVision Z80 System Bus ([`ColecoBus`]).
//!
//! Implements [`wasmulator_cpu_z80::BusZ80`] and [`crate::hle_os7::HleOs7Host`]:
//! - `$0000..=$1FFF`: Clean-Room HLE OS7 BIOS or optional BYO `"coleco-bios"` (8 KiB), OR SGM
//!   8 KiB RAM overlay when `config.sgm && !sgm_bios_enabled` (port `$7F` bit 1 = `0`).
//! - `$2000..=$5FFF`: Open bus (`0xFF`) in base mode, OR SGM 24 KiB linear RAM when
//!   `config.sgm && sgm_ram_24k_enabled` (port `$53` bit 0 = `1`).
//! - `$6000..=$7FFF`: 1 KiB Base Work RAM mirrored 8× into canonical `ram[0x7000..0x7400]` when
//!   SGM 24 KiB RAM is disabled, OR linear `ram[0x6000..0x8000]` when SGM 24 KiB RAM is enabled.
//! - `$8000..=$FFFF`: Cartridge ROM / MegaCart / Activision I²C EEPROM / Cartridge SRAM.
//! - I/O ports:
//!   - SGM (`config.sgm == true`): `$50` AY addr, `$51` AY data write, `$52` AY data read,
//!     `$53` SGM 24 KiB RAM enable, `$7F` SGM BIOS/RAM overlay switch.
//!   - Base ColecoVision (`$80..=$FF`): `$80..=$9F` Keypad select, `$A0..=$BF` TMS9918A VDP,
//!     `$C0..=$DF` Joystick select, `$E0..=$FF` write SN76489AN / read Controller Ports 1 & 2.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{pointer_flags, InputFrame};
use wasmulator_cpu_z80::BusZ80;

use crate::audio::ColecoAudio;
use crate::cartridge::{BatterySaveSlot, ColecoCartridge};
use crate::hle_os7::{build_hle_os7_rom, HleOs7Host, HleOs7State};
use crate::profile::{
    coleco_buttons, ColecoBiosMode, ColecoConfig, ColecoControllerMode, ColecoRegion,
    COLECO_BASE_RAM_BYTES, COLECO_BIOS_BYTES, COLECO_SGM_RAM_BYTES,
};
use crate::vdp::Tms9918a;

/// Number of 4 KiB dirty pages covering the 32 KiB unified `"MAIN_RAM"` section (`8` pages).
pub const COLECO_DIRTY_PAGE_COUNT: usize = COLECO_SGM_RAM_BYTES / 4096;

/// Guest-only mutable bus state serialized inside the `"BUS"` SaveState section
/// (excludes immutable cartridge ROM, BYO BIOS bytes, and the dedicated `"MAIN_RAM"` section).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColecoBusState {
    pub sgm_bios_enabled: bool,
    pub sgm_ram_24k_enabled: bool,
    /// Inactive 1 KiB `$7000..=$73FF` bank separating motherboard 1 KiB RAM from SGM 32 KiB RAM.
    pub sgm_alt_7000: Vec<u8>,
    pub controller_keypad_mode: bool,
    pub p1_joy_byte: u8,
    pub p2_joy_byte: u8,
    pub p1_key_byte: u8,
    pub p2_key_byte: u8,
    pub spinner_pulses: [i16; 2],
    pub spinner_irq_pending: bool,
    pub spinner_pulse_active: [bool; 2],
    pub spinner_dir_neg: [bool; 2],
    pub spinner_pulse_ttl: u8,
    pub spinner_line_ticked: bool,
    pub pending_audio_cycles: u32,
}

/// Complete ColecoVision + optional Super Game Module Z80 system bus.
pub struct ColecoBus {
    pub config: ColecoConfig,

    /// Active 32 KiB RAM view (`0x0000..=0x7FFF`):
    /// - When `sgm_ram_24k_enabled == false`, `ram[0x7000..0x7400]` holds the motherboard's
    ///   1 KiB Base Work RAM (mirrored across `$6000..=$7FFF`), while `sgm_alt_7000` holds the
    ///   physically separate SGM `$7000..=$73FF` slice.
    /// - When `sgm_ram_24k_enabled == true`, `ram[0x2000..0x8000]` holds SGM 24 KiB linear RAM,
    ///   while `sgm_alt_7000` preserves the isolated motherboard 1 KiB Base Work RAM.
    /// - SGM 8 KiB BIOS-overlay RAM maps `$0000..=$1FFF` directly.
    pub ram: Box<[u8; COLECO_SGM_RAM_BYTES]>,
    /// Separate 1 KiB backing slice swapped with `ram[0x7000..0x7400]` on SGM port `$53` toggles.
    pub sgm_alt_7000: [u8; COLECO_BASE_RAM_BYTES],
    /// 4 KiB dirty-page bitset for `"MAIN_RAM"` (bits `0..8` for 32 KiB).
    pub dirty_pages: [u64; 1],

    /// Clean-room 8 KiB HLE OS7 BIOS ROM (`$0000..=$1FFF`, zero proprietary bytes).
    pub hle_bios: Box<[u8; COLECO_BIOS_BYTES]>,
    /// Optional user-supplied local BYO BIOS (`"coleco-bios"`, 8 KiB).
    pub byo_bios: Option<Box<[u8; COLECO_BIOS_BYTES]>>,
    /// Clean-room HLE OS7 runtime state (timers, sound table player, RNG, VRAM table pointers).
    pub hle_os7: HleOs7State,

    /// SGM Port `$7F` bit 1 (`true` = BIOS mapped at `$0000..=$1FFF`, `false` = 8 KiB SGM RAM).
    pub sgm_bios_enabled: bool,
    /// SGM Port `$53` bit 0 (`true` = 24 KiB SGM RAM mapped at `$2000..=$7FFF`).
    pub sgm_ram_24k_enabled: bool,

    /// Controller multiplexer mode (`false` = Joystick/Left Fire `$C0`, `true` = Keypad/Right Fire `$80`).
    pub controller_keypad_mode: bool,
    /// Active-low hardware port bytes for P1 & P2 in Joystick mode (bits 0..3 = U/R/D/L, bit 6 = L-Fire).
    pub p1_joy_byte: u8,
    pub p2_joy_byte: u8,
    /// Active-low hardware port bytes for P1 & P2 in Keypad mode (bits 0..3 = diode nibble, bit 6 = R-Fire).
    pub p1_key_byte: u8,
    pub p2_key_byte: u8,

    /// Pending Roller / Spinner quadrature pulses remaining this frame (`[P1_X, P2_Y]`).
    pub spinner_pulses: [i16; 2],
    /// True while a spinner quadrature pulse asserts the Z80 maskable `/INT` line (`$0038` -> `$801E`).
    pub spinner_irq_pending: bool,
    /// True while port `i` (`0=P1 $FC`, `1=P2 $FF`) is driving an active quadrature pulse (`bit 4 = 0`).
    pub spinner_pulse_active: [bool; 2],
    /// Live spinner direction during an active pulse (`false` = `+1` (`bit 5 = 1`), `true` = `-1` (`bit 5 = 0`)).
    pub spinner_dir_neg: [bool; 2],
    /// Remaining scanlines in the active spinner pulse hold window (`0` = idle `0x30` on both ports).
    pub spinner_pulse_ttl: u8,
    /// True once `tick_spinner_scanline` has executed for the current VDP scanline.
    pub spinner_line_ticked: bool,

    pub vdp: Tms9918a,
    pub audio: ColecoAudio,
    pub cart: Option<ColecoCartridge>,
    pub battery_slot: Option<BatterySaveSlot>,

    /// Deferred Z80 cycles awaiting lazy catch-up into [`ColecoAudio`].
    pub pending_audio_cycles: u32,

    /// Debug memory-breakpoint access tracking (disabled during normal `run_frame`).
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u16, u8, bool)>,
}

impl ColecoBus {
    /// Creates a new ColecoVision bus with `config`.
    pub fn new(config: ColecoConfig) -> Self {
        Self {
            config,
            ram: Box::new([0u8; COLECO_SGM_RAM_BYTES]),
            sgm_alt_7000: [0u8; COLECO_BASE_RAM_BYTES],
            dirty_pages: [0xFFu64],
            hle_bios: Box::new(build_hle_os7_rom(config.region)),
            byo_bios: None,
            hle_os7: HleOs7State::default(),
            sgm_bios_enabled: true,
            sgm_ram_24k_enabled: false,
            controller_keypad_mode: false,
            p1_joy_byte: 0xFF,
            p2_joy_byte: 0xFF,
            p1_key_byte: 0xFF,
            p2_key_byte: 0xFF,
            spinner_pulses: [0; 2],
            spinner_irq_pending: false,
            spinner_pulse_active: [false; 2],
            spinner_dir_neg: [false; 2],
            spinner_pulse_ttl: 0,
            spinner_line_ticked: false,
            vdp: Tms9918a::new(config.region, config.sprite_limit),
            audio: ColecoAudio::new(config.region, config.sgm),
            cart: None,
            battery_slot: None,
            pending_audio_cycles: 0,
            track_mem_access: false,
            last_mem_access: None,
        }
    }

    /// Returns `true` when an optional local BYO `"coleco-bios"` ROM is mounted AND selected by `bios_mode`.
    #[inline]
    pub const fn byo_bios_active(&self) -> bool {
        self.byo_bios.is_some()
            && matches!(
                self.config.bios_mode,
                ColecoBiosMode::Auto | ColecoBiosMode::Bios
            )
    }

    /// Returns `true` when Clean-Room HLE OS7 BIOS traps are currently active at `$0000..=$1FFF`.
    #[inline]
    pub const fn hle_os7_active(&self) -> bool {
        let bios_mapped = !self.config.sgm || self.sgm_bios_enabled;
        bios_mapped && !self.byo_bios_active()
    }

    /// Rebuilds the clean-room HLE BIOS ROM image (updating `$0069` NTSC/PAL FPS byte).
    pub fn rebuild_hle_bios(&mut self) {
        *self.hle_bios = build_hle_os7_rom(self.config.region);
    }

    /// Switches SGM Port `$53` bit 0 (`24 KiB` RAM enable), cleanly isolating motherboard 1 KiB
    /// Work RAM (`$7000..=$73FF`) from SGM's physically separate 32 KiB SRAM chip.
    #[inline]
    pub fn set_sgm_ram_24k_enabled(&mut self, enabled: bool) {
        if enabled != self.sgm_ram_24k_enabled {
            self.sgm_ram_24k_enabled = enabled;
            self.ram[0x7000..0x7400].swap_with_slice(&mut self.sgm_alt_7000[..]);
            self.mark_ram_dirty(0x7000);
        }
    }

    /// Resets RAM, SGM registers, VDP, audio, controller latches, and cartridge banking.
    pub fn reset(&mut self, hard: bool) {
        self.rebuild_hle_bios();
        if hard {
            self.ram.fill(0);
            self.sgm_alt_7000.fill(0);
            self.sgm_ram_24k_enabled = false;
        } else {
            self.set_sgm_ram_24k_enabled(false);
        }
        self.hle_os7.reset();
        self.sgm_bios_enabled = true;
        self.controller_keypad_mode = false;
        self.p1_joy_byte = 0xFF;
        self.p2_joy_byte = 0xFF;
        self.p1_key_byte = 0xFF;
        self.p2_key_byte = 0xFF;
        self.spinner_pulses = [0; 2];
        self.spinner_irq_pending = false;
        self.spinner_pulse_active = [false; 2];
        self.spinner_dir_neg = [false; 2];
        self.spinner_pulse_ttl = 0;
        self.spinner_line_ticked = false;
        self.pending_audio_cycles = 0;

        self.vdp.reset(self.config.region, hard);
        self.vdp.sprite_limit = self.config.sprite_limit;
        self.audio.reset(self.config.region, self.config.sgm);
        if let Some(cart) = self.cart.as_mut() {
            cart.reset();
        }
        self.dirty_pages[0] = (1u64 << COLECO_DIRTY_PAGE_COUNT) - 1;
    }

    /// Maps a Z80 RAM address (`0x0000..=0x7FFF`) into its canonical index inside `self.ram`.
    #[inline(always)]
    pub const fn ram_index(&self, addr: u16) -> Option<usize> {
        if addr < 0x2000 {
            if self.config.sgm && !self.sgm_bios_enabled {
                Some(addr as usize)
            } else {
                None
            }
        } else if addr < 0x6000 {
            if self.config.sgm && self.sgm_ram_24k_enabled {
                Some(addr as usize)
            } else {
                None
            }
        } else if addr < 0x8000 {
            if self.config.sgm && self.sgm_ram_24k_enabled {
                Some(addr as usize)
            } else {
                // Standard 1 KiB Base Work RAM mirrored 8× across `$6000..=$7FFF` into canonical `$7000..=$73FF`.
                Some(0x7000 | ((addr & 0x03FF) as usize))
            }
        } else {
            None
        }
    }

    /// Marks the 4 KiB page containing `ram_offset` (`0..32768`) dirty for Rewind.
    #[inline(always)]
    pub fn mark_ram_dirty(&mut self, ram_offset: usize) {
        let page = ram_offset >> 12;
        if page < COLECO_DIRTY_PAGE_COUNT {
            self.dirty_pages[0] |= 1u64 << page;
        }
    }

    /// Encodes a locked 20-bit ColecoVision controller bitmask into `(joy_byte, keypad_byte)`
    /// (active-low: `0` = pressed, `1` = released).
    #[inline]
    pub fn encode_controller_bits(bits: u32, extra_fire_l: bool, extra_fire_r: bool) -> (u8, u8) {
        // Joystick mode (`$C0`): bit 0 = UP, bit 1 = RIGHT, bit 2 = DOWN, bit 3 = LEFT, bit 6 = L-Fire.
        let mut joy = 0xFFu8;
        if (bits & coleco_buttons::UP) != 0 {
            joy &= !0x01;
        }
        if (bits & coleco_buttons::RIGHT) != 0 {
            joy &= !0x02;
        }
        if (bits & coleco_buttons::DOWN) != 0 {
            joy &= !0x04;
        }
        if (bits & coleco_buttons::LEFT) != 0 {
            joy &= !0x08;
        }
        if (bits & coleco_buttons::FIRE_L) != 0 || extra_fire_l {
            joy &= !0x40;
        }

        // Keypad mode (`$80`): bits 0..3 = hardware diode nibble (`0x0F` = none), bit 6 = R-Fire.
        let nibble: u8 = if (bits & coleco_buttons::KEY_1) != 0 {
            0x0D
        } else if (bits & coleco_buttons::KEY_2) != 0 {
            0x07
        } else if (bits & coleco_buttons::KEY_3) != 0 {
            0x0C
        } else if (bits & coleco_buttons::KEY_4) != 0 {
            0x02
        } else if (bits & coleco_buttons::KEY_5) != 0 {
            0x03
        } else if (bits & coleco_buttons::KEY_6) != 0 {
            0x0E
        } else if (bits & coleco_buttons::KEY_7) != 0 {
            0x05
        } else if (bits & coleco_buttons::KEY_8) != 0 {
            0x01
        } else if (bits & coleco_buttons::KEY_9) != 0 {
            0x0B
        } else if (bits & coleco_buttons::KEY_0) != 0 {
            0x0A
        } else if (bits & coleco_buttons::KEY_STAR) != 0 {
            0x09
        } else if (bits & coleco_buttons::KEY_HASH) != 0 {
            0x06
        } else if (bits & coleco_buttons::FIRE_PURPLE) != 0 {
            0x04
        } else if (bits & coleco_buttons::FIRE_BLUE) != 0 {
            0x08
        } else {
            0x0F
        };

        let mut key = 0xF0u8 | (nibble & 0x0F);
        if (bits & coleco_buttons::FIRE_R) != 0 || extra_fire_r {
            key &= !0x40;
        }
        (joy, key)
    }

    /// Applies the canonical 128-byte [`InputFrame`] into ColecoVision 2P controllers & Roller/Spinner.
    pub fn apply_input_frame(&mut self, input: &InputFrame) {
        let pointer_active = (input.pointer_flags & pointer_flags::ACTIVE) != 0;
        let use_roller_buttons = pointer_active
            && matches!(
                self.config.controller,
                ColecoControllerMode::Roller | ColecoControllerMode::SuperAction
            );
        let extra_l = use_roller_buttons && (input.pointer_buttons & 0x01) != 0;
        let extra_r = use_roller_buttons && (input.pointer_buttons & 0x02) != 0;

        // In Standard mode, mask out Super Action extra fire buttons (bits 6..7) cleanly;
        // in SuperAction / Roller modes, keep all 20 bits active.
        let mask = if self.config.controller == ColecoControllerMode::Standard {
            coleco_buttons::ALL_MASK & !(coleco_buttons::FIRE_PURPLE | coleco_buttons::FIRE_BLUE)
        } else {
            coleco_buttons::ALL_MASK
        };

        let (j1, k1) =
            Self::encode_controller_bits(input.pad_buttons[0] & mask, extra_l, extra_r);
        let (j2, k2) = Self::encode_controller_bits(input.pad_buttons[1] & mask, false, false);
        self.p1_joy_byte = j1;
        self.p1_key_byte = k1;
        self.p2_joy_byte = j2;
        self.p2_key_byte = k2;

        // Capture relative Roller / Spinner deltas when pointer is active (or non-zero).
        let use_spinner = pointer_active
            && matches!(
                self.config.controller,
                ColecoControllerMode::Roller | ColecoControllerMode::SuperAction
            );
        if use_spinner {
            let dx = input.pointer_x.clamp(-64, 64);
            let dy = input.pointer_y.clamp(-64, 64);
            self.spinner_pulses[0] = self.spinner_pulses[0].saturating_add(dx).clamp(-127, 127);
            self.spinner_pulses[1] = self.spinner_pulses[1].saturating_add(dy).clamp(-127, 127);
        } else {
            self.spinner_pulses = [0; 2];
            self.spinner_irq_pending = false;
            self.spinner_pulse_active = [false; 2];
            self.spinner_dir_neg = [false; 2];
            self.spinner_pulse_ttl = 0;
        }
    }

    /// Called when the Z80 accepts a maskable Roller/Spinner `INT` (`$0038` -> `$801E`).
    /// Releases the `/INT` level immediately while keeping the active port's quadrature bits
    /// latched across at least one full scanline boundary so an ISR entering near scanline end
    /// still reads exact `$FC`/`$FF` quadrature bits before returning to idle `0x30`.
    #[inline]
    pub fn on_spinner_int_ack(&mut self) {
        self.spinner_irq_pending = false;
        self.spinner_pulse_ttl = 2;
    }

    /// Advances Roller/Spinner quadrature pulse generation once per scanline, returning `true`
    /// while the Z80 maskable `/INT` line is asserted.
    ///
    /// Hardware quadrature semantics on `$FC` (P1) / `$FF` (P2):
    /// - Idle: `bit 4 = 1`, `bit 5 = 1` (`raw & 0x30 == 0x30`)
    /// - Active `+1` pulse on port `i`: `bit 4 = 0`, `bit 5 = 1` (`0x20`)
    /// - Active `-1` pulse on port `i`: `bit 4 = 0`, `bit 5 = 0` (`0x00`)
    ///
    /// Pulses hold `/INT` across a 4-scanline window (surviving `DI`/VBlank NMI) until INTACK or
    /// expiry, then reset both ports cleanly to idle `0x30` before emitting the next pulse.
    #[inline]
    pub fn tick_spinner_scanline(&mut self, _scanline: u16) -> bool {
        if self.spinner_pulse_ttl > 0 {
            self.spinner_pulse_ttl -= 1;
            if self.spinner_pulse_ttl == 0 {
                self.spinner_irq_pending = false;
                self.spinner_pulse_active = [false; 2];
                self.spinner_dir_neg = [false; 2];
                return false;
            }
            return self.spinner_irq_pending;
        }

        let mut fired = false;
        for axis in 0..2usize {
            let p = self.spinner_pulses[axis];
            if p > 0 {
                self.spinner_pulses[axis] = p - 1;
                self.spinner_pulse_active[axis] = true;
                self.spinner_dir_neg[axis] = false;
                fired = true;
            } else if p < 0 {
                self.spinner_pulses[axis] = p + 1;
                self.spinner_pulse_active[axis] = true;
                self.spinner_dir_neg[axis] = true;
                fired = true;
            } else {
                self.spinner_pulse_active[axis] = false;
                self.spinner_dir_neg[axis] = false;
            }
        }
        if fired {
            self.spinner_pulse_ttl = 4;
            self.spinner_irq_pending = true;
            true
        } else {
            self.spinner_irq_pending = false;
            false
        }
    }

    /// Reads the live active BIOS ROM byte (`$0000..=$1FFF`).
    #[inline(always)]
    pub fn read_bios_byte(&self, addr: u16) -> u8 {
        let idx = usize::from(addr & 0x1FFF);
        if self.byo_bios_active() {
            if let Some(byo) = self.byo_bios.as_deref() {
                return byo[idx];
            }
        }
        self.hle_bios[idx]
    }

    /// Flushes deferred Z80 cycles into [`ColecoAudio`] (called on PSG/AY writes and scanline ends).
    #[inline]
    pub fn catch_up_audio(&mut self) {
        let cyc = self.pending_audio_cycles;
        if cyc > 0 {
            self.pending_audio_cycles = 0;
            self.audio.advance_cycles(cyc);
        }
    }

    /// Reads controller port `port_idx` (`0 = P1`, `1 = P2`) merging live Roller/Spinner bits `4..5`.
    #[inline]
    fn read_controller_port(&self, port_idx: usize) -> u8 {
        let mut base = if self.controller_keypad_mode {
            if port_idx == 0 {
                self.p1_key_byte
            } else {
                self.p2_key_byte
            }
        } else if port_idx == 0 {
            self.p1_joy_byte
        } else {
            self.p2_joy_byte
        };

        // Bits 4..5 reflect Roller/Spinner quadrature state:
        // Idle: bit 4 = 1, bit 5 = 1 (`0x30`).
        // Active pulse on `port_idx`: bit 4 = 0 (IRQ/clock), bit 5 = 1 (`+1`) or 0 (`-1`).
        if self.spinner_pulse_active[port_idx] {
            base &= !0x10;
            if self.spinner_dir_neg[port_idx] {
                base &= !0x20;
            }
        }
        base | 0x80
    }

    pub fn save_state(&self) -> ColecoBusState {
        ColecoBusState {
            sgm_bios_enabled: self.sgm_bios_enabled,
            sgm_ram_24k_enabled: self.sgm_ram_24k_enabled,
            sgm_alt_7000: self.sgm_alt_7000.to_vec(),
            controller_keypad_mode: self.controller_keypad_mode,
            p1_joy_byte: self.p1_joy_byte,
            p2_joy_byte: self.p2_joy_byte,
            p1_key_byte: self.p1_key_byte,
            p2_key_byte: self.p2_key_byte,
            spinner_pulses: self.spinner_pulses,
            spinner_irq_pending: self.spinner_irq_pending,
            spinner_pulse_active: self.spinner_pulse_active,
            spinner_dir_neg: self.spinner_dir_neg,
            spinner_pulse_ttl: self.spinner_pulse_ttl,
            spinner_line_ticked: self.spinner_line_ticked,
            pending_audio_cycles: self.pending_audio_cycles,
        }
    }

    pub fn load_state(&mut self, state: &ColecoBusState) {
        self.sgm_bios_enabled = state.sgm_bios_enabled;
        self.sgm_ram_24k_enabled = state.sgm_ram_24k_enabled;
        if state.sgm_alt_7000.len() == COLECO_BASE_RAM_BYTES {
            self.sgm_alt_7000.copy_from_slice(&state.sgm_alt_7000);
        } else {
            self.sgm_alt_7000.fill(0);
        }
        self.controller_keypad_mode = state.controller_keypad_mode;
        self.p1_joy_byte = state.p1_joy_byte;
        self.p2_joy_byte = state.p2_joy_byte;
        self.p1_key_byte = state.p1_key_byte;
        self.p2_key_byte = state.p2_key_byte;
        self.spinner_pulses = state.spinner_pulses;
        self.spinner_irq_pending = state.spinner_irq_pending;
        self.spinner_pulse_active = state.spinner_pulse_active;
        self.spinner_dir_neg = state.spinner_dir_neg;
        self.spinner_pulse_ttl = state.spinner_pulse_ttl;
        self.spinner_line_ticked = state.spinner_line_ticked;
        self.pending_audio_cycles = state.pending_audio_cycles;
    }
}

impl BusZ80 for ColecoBus {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        let val = if addr < 0x8000 {
            if let Some(idx) = self.ram_index(addr) {
                self.ram[idx]
            } else if addr < 0x2000 {
                self.read_bios_byte(addr)
            } else {
                0xFF
            }
        } else if let Some(cart) = self.cart.as_mut() {
            cart.read(addr)
        } else {
            0xFF
        };
        if self.track_mem_access {
            self.last_mem_access = Some((addr, val, false));
        }
        val
    }

    #[inline]
    fn write_mem(&mut self, addr: u16, val: u8) {
        if self.track_mem_access {
            self.last_mem_access = Some((addr, val, true));
        }
        if addr < 0x8000 {
            if let Some(idx) = self.ram_index(addr) {
                if self.ram[idx] != val {
                    self.ram[idx] = val;
                    self.mark_ram_dirty(idx);
                }
            }
        } else if let Some(cart) = self.cart.as_mut() {
            cart.write(addr, val);
        }
    }

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        if addr < 0x8000 {
            if let Some(idx) = self.ram_index(addr) {
                self.ram[idx]
            } else if addr < 0x2000 {
                self.read_bios_byte(addr)
            } else {
                0xFF
            }
        } else if let Some(cart) = self.cart.as_ref() {
            cart.peek(addr)
        } else {
            0xFF
        }
    }

    #[inline]
    fn read_io(&mut self, port: u16) -> u8 {
        let p = (port & 0xFF) as u8;
        if self.config.sgm && p == 0x52 {
            return self.audio.read_ay_data();
        }
        // Standard ColecoVision partial decoding on A7..A5 (`$80..=$FF`).
        match p & 0xE0 {
            0xA0 => {
                // TMS9918A VDP (`$A0..=$BF`): A0=0 Data (`$BE`), A0=1 Status (`$BF`).
                if (p & 0x01) == 0 {
                    self.vdp.read_data()
                } else {
                    self.vdp.read_status()
                }
            }
            0xE0 => {
                // Controller Input Ports (`$E0..=$FF`): A1=0 -> P1 (`$FC`), A1=1 -> P2 (`$FF`).
                let port_idx = usize::from((p >> 1) & 0x01);
                self.read_controller_port(port_idx)
            }
            _ => 0xFF,
        }
    }

    #[inline]
    fn write_io(&mut self, port: u16, val: u8) {
        let p = (port & 0xFF) as u8;
        if self.config.sgm {
            match p {
                0x50 => {
                    self.audio.write_ay_addr(val);
                    return;
                }
                0x51 => {
                    self.catch_up_audio();
                    self.audio.write_ay_data(val);
                    return;
                }
                0x53 => {
                    self.set_sgm_ram_24k_enabled((val & 0x01) != 0);
                    return;
                }
                0x7F => {
                    self.sgm_bios_enabled = (val & 0x02) != 0;
                    return;
                }
                _ => {}
            }
        }
        // Standard ColecoVision partial decoding on A7..A5 (`$80..=$FF`).
        match p & 0xE0 {
            0x80 => {
                // `$80..=$9F`: Select Controller Keypad / Right Fire mode.
                self.controller_keypad_mode = true;
            }
            0xA0 => {
                // `$A0..=$BF`: TMS9918A VDP Data (even) / Control (odd).
                if (p & 0x01) == 0 {
                    self.vdp.write_data(val);
                } else {
                    self.vdp.write_control(val);
                }
            }
            0xC0 => {
                // `$C0..=$DF`: Select Controller Joystick / Left Fire mode.
                self.controller_keypad_mode = false;
            }
            0xE0 => {
                // `$E0..=$FF`: TI SN76489AN PSG write port.
                self.catch_up_audio();
                self.audio.write_sn76489(val);
            }
            _ => {}
        }
    }

    #[inline]
    fn m1_wait_states(&mut self, _addr: u16) -> u8 {
        // Real ColecoVision motherboard inserts 1 wait T-state on every Z80 M1 opcode fetch.
        1
    }

    #[inline]
    fn io_wait_states(&mut self, port: u16, write: bool) -> u8 {
        // Real ColecoVision wires SN76489AN pin 4 (/READY) into Z80 /WAIT, stalling every
        // `$E0..=$FF` sound write for 32 T-states.
        if write && ((port & 0xE0) == 0xE0) {
            32
        } else {
            0
        }
    }
}

impl HleOs7Host for ColecoBus {
    #[inline]
    fn hle_state_mut(&mut self) -> &mut HleOs7State {
        &mut self.hle_os7
    }

    #[inline]
    fn vdp_write_reg(&mut self, reg: u8, val: u8) {
        self.vdp.write_register_direct(reg, val);
    }

    #[inline]
    fn vdp_read_status(&mut self) -> u8 {
        self.vdp.read_status()
    }

    #[inline]
    fn vdp_write_vram(&mut self, addr: u16, val: u8) {
        self.vdp.write_vram_byte(addr, val);
    }

    #[inline]
    fn vdp_read_vram(&self, addr: u16) -> u8 {
        self.vdp.read_vram_byte(addr)
    }

    #[inline]
    fn audio_write_sn76489(&mut self, val: u8) {
        self.catch_up_audio();
        self.audio.write_sn76489(val);
    }

    #[inline]
    fn audio_silence_sn76489(&mut self) {
        self.catch_up_audio();
        self.audio.silence_sn76489();
    }

    #[inline]
    fn region(&self) -> ColecoRegion {
        self.config.region
    }
}
