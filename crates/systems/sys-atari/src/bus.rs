// SPDX-License-Identifier: MIT
//! Unified Atari 2600 (13-bit MOS 6507) & Atari 7800 (16-bit 6502C SALLY) system bus
//! implementing [`wasmulator_cpu_6502::Bus6502`] statically with zero dynamic dispatch and
//! zero hot-loop heap allocations.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, pointer_flags, InputFrame};
use wasmulator_cpu_6502::Bus6502;

use crate::audio::{AtariAudio, AtariAudioState};
use crate::cart::{
    AtariCartridge, CartridgeState, HighScoreCart, SaveKeyEeprom, SaveKeyI2cState,
};
use crate::maria::{Maria, MariaState};
use crate::palette::AtariPalettes;
use crate::pokey::{Pokey, PokeyState};
use crate::profile::{
    system_flags, ActiveAtariHardware, AtariConfig, AtariController, AtariPokeyMode, AtariRegion,
    ATARI_HSC_NVRAM_BYTES, MARIA_CLOCKS_PER_LINE,
};
use crate::riot::{Riot6532, RiotState, RIOT_RAM_BYTES};
use crate::tia::{Tia, TiaState};

/// Atari 7800 internal static Work RAM (`4 KiB`, mapped at `$1800..=$27FF`).
pub const A7800_WORK_RAM_BYTES: usize = 4096;

/// Contiguous `"MAIN_RAM"` SaveState & Dirty-Page Rewind region size (`28 KiB` = `7 × 4 KiB` pages):
/// - Page 0 (`0x0000..0x1000`): Atari 7800 4 KiB Work RAM (`$1800..=$27FF`)
/// - Page 1 (`0x1000..0x2000`): RIOT 128B RAM (`0..128`) + 2600 Cart RAM (`128..2176`) + pad
/// - Pages 2..6 (`0x2000..0x6000`): 16 KiB Cartridge Expansion RAM (`EXRAM` / `DPC+` display RAM)
/// - Page 6 (`0x6000..0x7000`): 4 KiB High Score Cart NVRAM.
pub const ATARI_MAIN_RAM_SECTION_BYTES: usize = 7 * 4096;

/// Serializable SaveState snapshot of [`AtariBus`] (excluding `MAIN_RAM` and framebuffers saved
/// in dedicated raw TLV sections for Dirty-Page Rewind).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AtariBusState {
    pub active_hw: ActiveAtariHardware,
    pub inptctrl: u8,
    pub last_bus_val: u8,
    pub maria_line_clocks: u16,
    pub maria_halt_cycles: u16,
    pub riot_clock_accum: u8,
    pub pending_slow_cycle: bool,
    pub pending_dli_nmi: bool,
    pub audio_accum_cycles: u32,
    pub pokey_pending_cycles: u32,
    pub paddle_accum_x: i32,
    pub paddle_accum_y: i32,
    pub tia: TiaState,
    pub riot: RiotState,
    pub maria: MariaState,
    pub pokey: PokeyState,
    pub cart: CartridgeState,
    pub audio: AtariAudioState,
    pub savekey_i2c: SaveKeyI2cState,
}

/// Complete Atari 2600 / Atari 7800 system bus implementing [`Bus6502`].
pub struct AtariBus {
    pub config: AtariConfig,
    pub active_hw: ActiveAtariHardware,
    /// Atari 7800 `INPTCTRL` (`$0001`) hardware compatibility & BIOS lock register.
    pub inptctrl: u8,
    /// Last data value driven on the CPU bus (for floating TIA read bits `0..5`).
    pub last_bus_val: u8,
    /// Atari 7800 4 KiB Work RAM (`$1800..=$27FF`, zero-page/stack mirrored at `$0040/$0140`).
    pub work_ram: Box<[u8; A7800_WORK_RAM_BYTES]>,
    /// Optional user-supplied BYO Atari 7800 BIOS (`4 KiB` NTSC or `16 KiB` PAL).
    pub byo_bios: Option<Vec<u8>>,

    pub tia: Tia,
    pub riot: Riot6532,
    pub maria: Maria,
    pub pokey: Pokey,
    pub cart: AtariCartridge,
    pub hsc: HighScoreCart,
    pub savekey: SaveKeyEeprom,
    pub audio: AtariAudio,
    pub palettes: AtariPalettes,

    /// MARIA scanline master-clock counter (`0..454`).
    pub maria_line_clocks: u16,
    /// Remaining SALLY DMA stall cycles yielded via `halt_low()` / `on_halt_cycle()`.
    pub maria_halt_cycles: u16,
    /// Master-clock remainder dividing `7.16 MHz` by `6` to drive `1.19 MHz` RIOT & TIA audio on 7800.
    pub riot_clock_accum: u8,
    /// Set when the current 7800 bus access targets slow TIA/RIOT (`6` MARIA clocks instead of `4`).
    pub pending_slow_cycle: bool,
    /// Latched MARIA Display List Interrupt (DLI -> SALLY NMI edge).
    pub pending_dli_nmi: bool,
    /// Batched CPU cycles awaiting audio mix flush (keeps `on_cycle()` integer-only).
    pub audio_accum_cycles: u32,
    /// Batched SALLY cycles awaiting lazy POKEY step.
    pub pokey_pending_cycles: u32,

    /// Accumulated relative pointer position for analog paddles 0 & 1 (`-32768..=32767`).
    pub paddle_accum_x: i32,
    pub paddle_accum_y: i32,

    /// Dirty 4 KiB page bitset covering [`ATARI_MAIN_RAM_SECTION_BYTES`] (bits `0..7`).
    pub dirty_pages: [u64; 1],
}

impl AtariBus {
    pub fn new(config: AtariConfig, active_hw: ActiveAtariHardware) -> Self {
        let clock_hz = if active_hw.is_7800() {
            config.region.cpu_clock_7800_hz()
        } else {
            config.region.cpu_clock_2600_hz()
        };
        Self {
            config,
            active_hw,
            inptctrl: 0x07,
            last_bus_val: 0,
            work_ram: Box::new([0u8; A7800_WORK_RAM_BYTES]),
            byo_bios: None,
            tia: Tia::new(config.region),
            riot: Riot6532::new(),
            maria: Maria::new(config.region),
            pokey: Pokey::new(),
            cart: AtariCartridge::empty(),
            hsc: HighScoreCart::new(),
            savekey: SaveKeyEeprom::new(),
            audio: AtariAudio::new(clock_hz),
            palettes: AtariPalettes::new(),
            maria_line_clocks: 0,
            maria_halt_cycles: 0,
            riot_clock_accum: 0,
            pending_slow_cycle: false,
            pending_dli_nmi: false,
            audio_accum_cycles: 0,
            pokey_pending_cycles: 0,
            paddle_accum_x: 0,
            paddle_accum_y: 0,
            dirty_pages: [0; 1],
        }
    }

    /// True when the bus is currently operating in Atari 7800 mode (BIOS unlocked OR MARIA
    /// enabled; returns `false` on 2600 or once 7800 `INPTCTRL` locks into 2600 compatibility).
    #[inline]
    pub const fn in_maria_mode(&self) -> bool {
        self.active_hw.is_7800() && (self.inptctrl & 0x03) != 0x01
    }

    /// Resolves effective cartridge POKEY address mapping on Atari 7800.
    #[inline]
    pub const fn effective_pokey_mode(&self) -> AtariPokeyMode {
        if !self.active_hw.is_7800() {
            return AtariPokeyMode::Off;
        }
        match self.config.pokey {
            AtariPokeyMode::Auto => self.cart.detected_pokey,
            other => other,
        }
    }

    /// Returns the numeric POKEY base address (`0x4000`, `0x0450`, or `0` when disabled).
    #[inline]
    pub const fn effective_pokey_addr(&self) -> u16 {
        match self.effective_pokey_mode() {
            AtariPokeyMode::Addr4000 => 0x4000,
            AtariPokeyMode::Addr0450 => 0x0450,
            AtariPokeyMode::Auto | AtariPokeyMode::Off => 0,
        }
    }

    /// True when Atari 7800 High Score Cart is mapped (`$1000..=$17FF` / `$3000..=$3FFF`).
    #[inline]
    pub const fn hsc_active(&self) -> bool {
        self.active_hw.is_7800() && self.in_maria_mode() && self.config.hsc_enabled
    }

    /// Resets all bus peripherals deterministically.
    pub fn reset(&mut self, hard: bool, active_hw: ActiveAtariHardware) {
        self.active_hw = active_hw;
        if hard {
            self.work_ram.fill(0);
            self.paddle_accum_x = 0;
            self.paddle_accum_y = 0;
        }
        // Clean-room direct cartridge boot when no BYO 7800 BIOS is mounted; map BYO BIOS when present.
        self.inptctrl = if active_hw.is_7800() {
            if self.byo_bios.is_some() {
                0x00 // Unlocked, BIOS active at top of ROM space until BIOS writes INPTCTRL
            } else {
                0x07 // Locked, MARIA active, Cartridge ROM active directly
            }
        } else {
            0x01 // 2600 mode
        };
        self.last_bus_val = 0;
        self.maria_line_clocks = 0;
        self.maria_halt_cycles = 0;
        self.riot_clock_accum = 0;
        self.pending_slow_cycle = false;
        self.pending_dli_nmi = false;
        self.audio_accum_cycles = 0;
        self.pokey_pending_cycles = 0;
        self.dirty_pages = [!0u64; 1];

        self.tia.reset(self.config.region);
        self.riot.reset(hard);
        self.maria.reset(self.config.region);
        self.pokey.reset();
        self.cart.reset_state(hard);
        self.savekey.reset_bus();

        let clock_hz = if active_hw.is_7800() {
            self.config.region.cpu_clock_7800_hz()
        } else {
            self.config.region.cpu_clock_2600_hz()
        };
        self.audio.reset(clock_hz);
    }

    /// Updates hardware clock rates cleanly when region changes.
    pub fn set_region(&mut self, region: AtariRegion) {
        self.config.region = region;
        self.tia.region = region;
        self.maria.region = region;
        let clock_hz = if self.active_hw.is_7800() {
            region.cpu_clock_7800_hz()
        } else {
            region.cpu_clock_2600_hz()
        };
        self.audio.set_source_clock_hz(clock_hz);
    }

    /// Flushes any batched POKEY cycles and mixed TIA+POKEY audio samples into `self.audio`.
    #[inline]
    pub fn flush_audio(&mut self) {
        if self.pokey_pending_cycles > 0 {
            if !matches!(self.effective_pokey_mode(), AtariPokeyMode::Off | AtariPokeyMode::Auto) {
                self.pokey.step_cycles(self.pokey_pending_cycles);
            }
            self.pokey_pending_cycles = 0;
        }
        if self.audio_accum_cycles > 0 {
            let ticks = self.audio_accum_cycles;
            self.audio_accum_cycles = 0;
            let tia_s = self.tia.audio_sample_f32();
            let mixed = if matches!(
                self.effective_pokey_mode(),
                AtariPokeyMode::Addr4000 | AtariPokeyMode::Addr0450
            ) {
                (tia_s * 0.55 + self.pokey.sample_f32() * 0.75).clamp(-1.0, 1.0)
            } else {
                tia_s
            };
            self.audio.push_ticks(ticks, mixed);
        }
    }

    /// Consumes a pending MARIA Display List Interrupt (NMI) trigger.
    #[inline]
    pub fn take_dli_nmi(&mut self) -> bool {
        let pending = self.pending_dli_nmi;
        self.pending_dli_nmi = false;
        pending
    }

    /// Maps a 128-byte [`InputFrame`] onto RIOT (`SWCHA`/`SWCHB`), TIA (`INPT0..5`), analog RC
    /// paddles, and SaveKey I²C lines.
    pub fn apply_input(&mut self, input: &InputFrame) {
        let p0 = input.pad_buttons[0];
        let p1 = input.pad_buttons[1];
        let flags = input.system_flags;
        let is_7800 = self.active_hw.is_7800();

        // 1. Console hardware switches (`SWCHB`)
        let reset_pressed =
            (flags & system_flags::RESET) != 0 || (!is_7800 && (p0 & button_bits::START) != 0);
        let select_pressed =
            (flags & system_flags::SELECT) != 0 || (p0 & button_bits::SELECT) != 0;
        let bw_mode = (flags & system_flags::BW_MODE) != 0;
        let pause_7800 = (flags & system_flags::PAUSE_7800) != 0
            || (is_7800 && (p0 & button_bits::START) != 0);
        let left_diff_a = (flags & system_flags::LEFT_DIFF_A) != 0;
        let right_diff_a = (flags & system_flags::RIGHT_DIFF_A) != 0;

        let mut swchb = 0x3Fu8; // bits 0,1,2,3,4,5 high (released/Color), bits 6,7 low (Novice B)
        if reset_pressed {
            swchb &= !0x01;
        }
        if select_pressed {
            swchb &= !0x02;
        }
        if is_7800 {
            if pause_7800 {
                swchb &= !0x08;
            }
        } else if bw_mode {
            swchb &= !0x08;
        }
        if left_diff_a {
            swchb |= 0x40;
        }
        if right_diff_a {
            swchb |= 0x80;
        }
        self.tia.bw_mode = bw_mode;
        self.riot.set_swchb_input(swchb);

        // 2. Analog paddle positions (from axes + optional relative/absolute pointer)
        let ptr_active = (input.pointer_flags & pointer_flags::ACTIVE) != 0;
        let ptr_relative = (input.pointer_flags & pointer_flags::RELATIVE) != 0;
        if ptr_active {
            if ptr_relative {
                self.paddle_accum_x =
                    (self.paddle_accum_x + i32::from(input.pointer_x) * 256).clamp(-32768, 32767);
                self.paddle_accum_y =
                    (self.paddle_accum_y + i32::from(input.pointer_y) * 256).clamp(-32768, 32767);
            } else {
                // Absolute coordinate mapped across [0..320] -> [-32768..32767]
                let norm = ((i32::from(input.pointer_x).clamp(0, 320) * 65535) / 320) - 32768;
                self.paddle_accum_x = norm.clamp(-32768, 32767);
            }
        }

        let axes = [
            if ptr_active && input.pad_axes[0][0] == 0 {
                self.paddle_accum_x as i16
            } else {
                input.pad_axes[0][0]
            },
            if ptr_active && input.pad_axes[0][1] == 0 {
                self.paddle_accum_y as i16
            } else {
                input.pad_axes[0][1]
            },
            input.pad_axes[1][0],
            input.pad_axes[1][1],
        ];
        for (i, &ax) in axes.iter().enumerate() {
            // Map signed i16 (-32768..=32767) -> RC capacitor charge cycles [250..=14500]
            let norm = (i32::from(ax) + 32768) as u32; // 0..=65535
            let cycles = 250 + ((norm * 14_250) >> 16);
            self.tia.paddle_pos[i] = cycles as u16;
        }

        // 3. Controller ports (`SWCHA` + TIA `INPT0..5`)
        let effective_ctrl = if is_7800 && self.config.controller == AtariController::Joystick {
            // On 7800 default Joystick seamlessly supports ProLine 2-button when SWBCNT requests it
            AtariController::ProLine
        } else {
            self.config.controller
        };

        let mut swcha = 0xFFu8;
        match effective_ctrl {
            AtariController::Paddle => {
                // Paddle fire buttons sit on SWCHA bits 7,6 (Port 1) and bits 3,2 (Port 2)
                if (p0 & button_bits::A) != 0 || (ptr_active && (input.pointer_buttons & 0x01) != 0)
                {
                    swcha &= !0x80;
                }
                if (p0 & button_bits::B) != 0 || (ptr_active && (input.pointer_buttons & 0x02) != 0)
                {
                    swcha &= !0x40;
                }
                if (p1 & button_bits::A) != 0 {
                    swcha &= !0x08;
                }
                if (p1 & button_bits::B) != 0 {
                    swcha &= !0x04;
                }
                self.tia.proline_two_btn = false;
                self.tia.set_fire_buttons(false, false);
            }
            AtariController::Joystick | AtariController::ProLine => {
                // Port 1 Joystick: SWCHA bits 4=Up, 5=Down, 6=Left, 7=Right (active low)
                if (p0 & button_bits::UP) != 0 {
                    swcha &= !0x10;
                }
                if (p0 & button_bits::DOWN) != 0 {
                    swcha &= !0x20;
                }
                if (p0 & button_bits::LEFT) != 0 {
                    swcha &= !0x40;
                }
                if (p0 & button_bits::RIGHT) != 0 {
                    swcha &= !0x80;
                }
                // Port 2 Joystick: SWCHA bits 0=Up, 1=Down, 2=Left, 3=Right (active low)
                if (p1 & button_bits::UP) != 0 {
                    swcha &= !0x01;
                }
                if (p1 & button_bits::DOWN) != 0 {
                    swcha &= !0x02;
                }
                if (p1 & button_bits::LEFT) != 0 {
                    swcha &= !0x04;
                }
                if (p1 & button_bits::RIGHT) != 0 {
                    swcha &= !0x08;
                }

                let p0_a = (p0 & button_bits::A) != 0;
                let p0_b = (p0 & button_bits::B) != 0;
                let p1_a = (p1 & button_bits::A) != 0;
                let p1_b = (p1 & button_bits::B) != 0;

                // Atari 7800 ProLine 2-button mode is enabled when SWBCNT bits 2&4 are outputs
                // driven low (`SWBCNT & 0x14 == 0x14 && SWCHB_OUT & 0x14 == 0`), OR when ProLine
                // controller is explicitly configured on 7800.
                let hw_two_btn = is_7800
                    && ((self.riot.swbcnt & 0x14) != 0 && (self.riot.swchb_out & 0x14) == 0);
                self.tia.proline_two_btn =
                    is_7800 && (hw_two_btn || effective_ctrl == AtariController::ProLine);
                // Real 7800 ProLine wiring: INPT0 = P1 Right(B), INPT1 = P1 Left(A),
                // INPT2 = P2 Right(B), INPT3 = P2 Left(A).
                self.tia.proline_inpt = [p0_b, p0_a, p1_b, p1_a];
                self.tia.set_fire_buttons(p0_a || p0_b, p1_a || p1_b);
            }
        }

        // Apply SaveKey / AtariVox open-drain SDA response on Port B bit 2 (`SWCHA` bit 2)
        if !self.savekey.state.sda_out {
            swcha &= !0x04;
        }
        self.riot.set_swcha_input(swcha);
    }

    /// Updates SaveKey I²C lines whenever `SWCHA` or `SWACNT` changes.
    #[inline]
    fn sync_savekey_i2c(&mut self) {
        let driven = self.riot.port_a_driven();
        let sda = (driven & 0x04) != 0;
        let scl = (driven & 0x08) != 0;
        let sda_out = self.savekey.update_lines(sda, scl);
        if sda_out {
            self.riot.swcha_in |= 0x04;
        } else {
            self.riot.swcha_in &= !0x04;
        }
    }

    /// Reads optional BYO Atari 7800 BIOS when mapped (`INPTCTRL` bit 2 == 0).
    #[inline]
    fn read_byo_bios(&self, addr: u16) -> Option<u8> {
        if (self.inptctrl & 0x04) != 0 {
            return None;
        }
        let bios = self.byo_bios.as_deref()?;
        let base = 0x1_0000usize.saturating_sub(bios.len());
        let a = usize::from(addr);
        if a >= base {
            Some(bios[a - base])
        } else {
            None
        }
    }

    fn read_2600_bus(&mut self, addr: u16) -> u8 {
        let a = addr & 0x1FFF;
        let val = if (a & 0x1000) != 0 {
            self.cart.read_2600(a)
        } else if (a & 0x0080) == 0 {
            // TIA read (`$0000..=$007F` mirrored, A12=0, A7=0)
            self.tia.read((a & 0x0F) as u8, self.last_bus_val)
        } else if (a & 0x0200) == 0 {
            // RIOT 128B RAM (`$0080..=$00FF`, `$0180..=$01FF`)
            self.riot.ram[usize::from(a & 0x7F)]
        } else {
            // RIOT I/O & Timer (`$0280..=$02FF` mirrored)
            self.riot.read_reg(a)
        };
        if (a & 0x1000) == 0 {
            self.cart.snoop_2600_low(a, val, false);
        }
        self.last_bus_val = val;
        val
    }

    fn write_2600_bus(&mut self, addr: u16, val: u8) {
        let a = addr & 0x1FFF;
        self.last_bus_val = val;
        if (a & 0x1000) != 0 {
            if self.cart.write_2600(a, val) {
                self.dirty_pages[0] |= 1u64 << 1;
                if matches!(self.cart.mapper_2600, crate::cart::Mapper2600::DpcPlus) {
                    self.dirty_pages[0] |= 1u64 << 2;
                }
            }
            return;
        }
        self.cart.snoop_2600_low(a, val, true);
        if (a & 0x0080) == 0 {
            // Flush audio before TIA audio register mutations for crisp frequency transitions
            let r = (a & 0x3F) as u8;
            if (crate::tia::wreg::AUDC0..=crate::tia::wreg::AUDV1).contains(&r) {
                self.flush_audio();
            }
            self.tia.write(r, val);
        } else if (a & 0x0200) == 0 {
            self.riot.ram[usize::from(a & 0x7F)] = val;
            self.dirty_pages[0] |= 1u64 << 1;
        } else {
            self.riot.write_reg(a, val);
            if (a & 0x07) <= 1 {
                self.sync_savekey_i2c();
            }
        }
    }

    fn peek_2600_bus(&self, addr: u16) -> u8 {
        let a = addr & 0x1FFF;
        if (a & 0x1000) != 0 {
            self.cart.peek_2600(a)
        } else if (a & 0x0080) == 0 {
            self.tia.read((a & 0x0F) as u8, self.last_bus_val)
        } else if (a & 0x0200) == 0 {
            self.riot.ram[usize::from(a & 0x7F)]
        } else {
            self.riot.peek_reg(a)
        }
    }

    fn read_7800_bus(&mut self, addr: u16) -> u8 {
        let val = match addr {
            // TIA registers (`$0000..=$001F` + mirrors `$0100/$0200/$0300`) — 1.19 MHz slowdown!
            0x0000..=0x001F | 0x0100..=0x011F | 0x0200..=0x021F | 0x0300..=0x031F => {
                self.pending_slow_cycle = true;
                self.tia.read((addr & 0x0F) as u8, self.last_bus_val)
            }
            // MARIA registers (`$0020..=$003F` + mirrors `$0120/$0220/$0320`)
            0x0020..=0x003F | 0x0120..=0x013F | 0x0220..=0x023F | 0x0320..=0x033F => {
                self.maria.read((addr & 0x1F) as u8)
            }
            // Zero-page & Stack mirrors of 7800 Work RAM (`$2040..=$21FF`)
            0x0040..=0x00FF | 0x0140..=0x01FF => self.work_ram[0x0800 + usize::from(addr)],
            // RIOT I/O & Timer (`$0280..=$02FF` + `$0480`? No, `$0280..=$02FF` is I/O, `$0480/$0580` is RIOT RAM)
            0x0280..=0x02FF => {
                self.pending_slow_cycle = true;
                self.riot.read_reg(addr)
            }
            0x0450..=0x045F if self.effective_pokey_mode() == AtariPokeyMode::Addr0450 => {
                self.flush_audio();
                self.pokey.read((addr & 0x0F) as u8)
            }
            0x0480..=0x04FF | 0x0580..=0x05FF => {
                self.pending_slow_cycle = true;
                self.riot.ram[usize::from(addr & 0x7F)]
            }
            0x1000..=0x17FF if self.hsc_active() => self.hsc.read(addr),
            0x1800..=0x27FF => self.work_ram[usize::from(addr - 0x1800)],
            0x2800..=0x2FFF => self.work_ram[0x0800 + usize::from(addr & 0x07FF)],
            0x3000..=0x3FFF if self.hsc_active() => self.hsc.read(addr),
            0x4000..=0x7FFF => {
                if self.effective_pokey_mode() == AtariPokeyMode::Addr4000 && addr <= 0x400F {
                    self.flush_audio();
                    self.pokey.read((addr & 0x0F) as u8)
                } else {
                    self.cart.read_7800(addr, false)
                }
            }
            0x8000..=0xFFFF => {
                if let Some(b) = self.read_byo_bios(addr) {
                    b
                } else {
                    self.cart.read_7800(addr, false)
                }
            }
            _ => self.last_bus_val,
        };
        self.last_bus_val = val;
        val
    }

    fn write_7800_bus(&mut self, addr: u16, val: u8) {
        self.last_bus_val = val;
        match addr {
            // INPTCTRL (`$0001`..`$001F` while unlocked!)
            0x0001..=0x001F if (self.inptctrl & 0x01) == 0 && (addr & 0x01) == 1 && addr == 0x0001 =>
            {
                self.inptctrl = val;
            }
            0x0000..=0x001F | 0x0100..=0x011F | 0x0200..=0x021F | 0x0300..=0x031F => {
                self.pending_slow_cycle = true;
                let r = (addr & 0x3F) as u8;
                if (crate::tia::wreg::AUDC0..=crate::tia::wreg::AUDV1).contains(&r) {
                    self.flush_audio();
                }
                self.tia.write(r, val);
            }
            0x0020..=0x003F | 0x0120..=0x013F | 0x0220..=0x023F | 0x0320..=0x033F => {
                self.maria.write((addr & 0x1F) as u8, val);
            }
            0x0040..=0x00FF | 0x0140..=0x01FF => {
                self.work_ram[0x0800 + usize::from(addr)] = val;
                self.dirty_pages[0] |= 1u64 << 0;
            }
            0x0280..=0x02FF => {
                self.pending_slow_cycle = true;
                self.riot.write_reg(addr, val);
                if (addr & 0x07) <= 1 {
                    self.sync_savekey_i2c();
                }
            }
            0x0450..=0x045F if self.effective_pokey_mode() == AtariPokeyMode::Addr0450 => {
                self.flush_audio();
                self.pokey.write((addr & 0x0F) as u8, val);
            }
            0x0480..=0x04FF | 0x0580..=0x05FF => {
                self.pending_slow_cycle = true;
                self.riot.ram[usize::from(addr & 0x7F)] = val;
                self.dirty_pages[0] |= 1u64 << 1;
            }
            0x1000..=0x17FF if self.hsc_active() => {
                if self.hsc.write(addr, val) {
                    self.dirty_pages[0] |= 1u64 << 6;
                }
            }
            0x1800..=0x27FF => {
                self.work_ram[usize::from(addr - 0x1800)] = val;
                self.dirty_pages[0] |= 1u64 << 0;
            }
            0x2800..=0x2FFF => {
                self.work_ram[0x0800 + usize::from(addr & 0x07FF)] = val;
                self.dirty_pages[0] |= 1u64 << 0;
            }
            0x3000..=0x37FF if self.hsc_active() => {
                if self.hsc.write(addr, val) {
                    self.dirty_pages[0] |= 1u64 << 6;
                }
            }
            0x4000..=0x7FFF => {
                if self.effective_pokey_mode() == AtariPokeyMode::Addr4000 && addr <= 0x400F {
                    self.flush_audio();
                    self.pokey.write((addr & 0x0F) as u8, val);
                } else if let Some(ex_off) = self.cart.write_7800(addr, val) {
                    self.dirty_pages[0] |= 1u64 << (2 + (ex_off >> 12));
                }
            }
            0x8000..=0xFFFF => {
                let _ = self.cart.write_7800(addr, val);
            }
            _ => {}
        }
    }

    fn peek_7800_bus(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x001F | 0x0100..=0x011F | 0x0200..=0x021F | 0x0300..=0x031F => {
                self.tia.read((addr & 0x0F) as u8, self.last_bus_val)
            }
            0x0020..=0x003F | 0x0120..=0x013F | 0x0220..=0x023F | 0x0320..=0x033F => {
                self.maria.read((addr & 0x1F) as u8)
            }
            0x0040..=0x00FF | 0x0140..=0x01FF => self.work_ram[0x0800 + usize::from(addr)],
            0x0280..=0x02FF => self.riot.peek_reg(addr),
            0x0450..=0x045F if self.effective_pokey_mode() == AtariPokeyMode::Addr0450 => {
                self.pokey.read((addr & 0x0F) as u8)
            }
            0x0480..=0x04FF | 0x0580..=0x05FF => self.riot.ram[usize::from(addr & 0x7F)],
            0x1000..=0x17FF if self.hsc_active() => self.hsc.read(addr),
            0x1800..=0x27FF => self.work_ram[usize::from(addr - 0x1800)],
            0x2800..=0x2FFF => self.work_ram[0x0800 + usize::from(addr & 0x07FF)],
            0x3000..=0x3FFF if self.hsc_active() => self.hsc.read(addr),
            0x4000..=0x7FFF => {
                if self.effective_pokey_mode() == AtariPokeyMode::Addr4000 && addr <= 0x400F {
                    self.pokey.read((addr & 0x0F) as u8)
                } else {
                    self.cart.read_7800(addr, false)
                }
            }
            0x8000..=0xFFFF => {
                if let Some(b) = self.read_byo_bios(addr) {
                    b
                } else {
                    self.cart.read_7800(addr, false)
                }
            }
            _ => 0x00,
        }
    }

    /// Packs the 28 KiB (`7 × 4 KiB` pages) `"MAIN_RAM"` buffer for Dirty-Page Rewind & SaveState.
    pub fn pack_main_ram(&self) -> Vec<u8> {
        let mut out = vec![0u8; ATARI_MAIN_RAM_SECTION_BYTES];
        // Page 0: 7800 4 KiB Work RAM
        out[0x0000..0x1000].copy_from_slice(&self.work_ram[..]);
        // Page 1: RIOT 128B RAM + 2600 Cart RAM (2 KiB)
        out[0x1000..0x1000 + RIOT_RAM_BYTES].copy_from_slice(&self.riot.ram[..]);
        out[0x1080..0x1880].copy_from_slice(&self.cart.ram_2600[..]);
        // Pages 2..6: 16 KiB Cart EXRAM / DPC+ Display RAM
        out[0x2000..0x6000].copy_from_slice(&self.cart.exram[..]);
        // Page 6: 4 KiB High Score Cart NVRAM
        out[0x6000..0x6000 + ATARI_HSC_NVRAM_BYTES].copy_from_slice(&self.hsc.nvram[..]);
        out
    }

    /// Restores the 28 KiB `"MAIN_RAM"` buffer from a SaveState / Rewind snapshot.
    pub fn unpack_main_ram(&mut self, bytes: &[u8]) -> bool {
        if bytes.len() != ATARI_MAIN_RAM_SECTION_BYTES {
            return false;
        }
        self.work_ram.copy_from_slice(&bytes[0x0000..0x1000]);
        self.riot
            .ram
            .copy_from_slice(&bytes[0x1000..0x1000 + RIOT_RAM_BYTES]);
        self.cart.ram_2600.copy_from_slice(&bytes[0x1080..0x1880]);
        self.cart.exram.copy_from_slice(&bytes[0x2000..0x6000]);
        self.hsc
            .nvram
            .copy_from_slice(&bytes[0x6000..0x6000 + ATARI_HSC_NVRAM_BYTES]);
        true
    }

    pub fn save_state(&self) -> AtariBusState {
        AtariBusState {
            active_hw: self.active_hw,
            inptctrl: self.inptctrl,
            last_bus_val: self.last_bus_val,
            maria_line_clocks: self.maria_line_clocks,
            maria_halt_cycles: self.maria_halt_cycles,
            riot_clock_accum: self.riot_clock_accum,
            pending_slow_cycle: self.pending_slow_cycle,
            pending_dli_nmi: self.pending_dli_nmi,
            audio_accum_cycles: self.audio_accum_cycles,
            pokey_pending_cycles: self.pokey_pending_cycles,
            paddle_accum_x: self.paddle_accum_x,
            paddle_accum_y: self.paddle_accum_y,
            tia: self.tia.save_state(),
            riot: self.riot.save_state(),
            maria: self.maria.save_state(),
            pokey: self.pokey.save_state(),
            cart: self.cart.save_state(),
            audio: self.audio.save_state(),
            savekey_i2c: self.savekey.state.clone(),
        }
    }

    pub fn load_state(&mut self, s: &AtariBusState) {
        self.active_hw = s.active_hw;
        self.inptctrl = s.inptctrl;
        self.last_bus_val = s.last_bus_val;
        self.maria_line_clocks = s.maria_line_clocks % MARIA_CLOCKS_PER_LINE;
        self.maria_halt_cycles = s.maria_halt_cycles;
        self.riot_clock_accum = s.riot_clock_accum % 6;
        self.pending_slow_cycle = s.pending_slow_cycle;
        self.pending_dli_nmi = s.pending_dli_nmi;
        self.audio_accum_cycles = s.audio_accum_cycles;
        self.pokey_pending_cycles = s.pokey_pending_cycles;
        self.paddle_accum_x = s.paddle_accum_x;
        self.paddle_accum_y = s.paddle_accum_y;
        self.tia.load_state(&s.tia);
        self.riot.load_state(&s.riot);
        self.maria.load_state(&s.maria);
        self.pokey.load_state(&s.pokey);
        self.cart.load_state(&s.cart);
        self.audio.load_state(&s.audio);
        self.savekey.state = s.savekey_i2c.clone();
    }
}

impl Bus6502 for AtariBus {
    #[inline]
    fn read(&mut self, addr: u16) -> u8 {
        if self.in_maria_mode() {
            self.read_7800_bus(addr)
        } else {
            self.read_2600_bus(addr)
        }
    }

    #[inline]
    fn write(&mut self, addr: u16, val: u8) {
        if self.in_maria_mode() {
            self.write_7800_bus(addr, val);
        } else {
            self.write_2600_bus(addr, val);
        }
    }

    #[inline]
    fn peek(&self, addr: u16) -> u8 {
        if self.in_maria_mode() {
            self.peek_7800_bus(addr)
        } else {
            self.peek_2600_bus(addr)
        }
    }

    #[inline]
    fn on_cycle(&mut self) {
        if !self.in_maria_mode() {
            // Atari 2600 (1.193/1.182 MHz): 1 CPU cycle = 1 RIOT tick = 3 TIA color clocks
            self.riot.tick();
            self.tia.step_cpu_cycle();
            self.cart.tick_2600_cycle();
            self.audio_accum_cycles += 1;
            if self.audio_accum_cycles >= 12 {
                self.flush_audio();
            }
            return;
        }

        // Atari 7800 MARIA mode (SALLY @ 1.79 MHz = 4 MARIA clocks/cycle, or 6 on slow TIA/RIOT)
        let maria_step: u16 = if self.pending_slow_cycle {
            self.pending_slow_cycle = false;
            6
        } else {
            4
        };

        // Divide 7.16 MHz MARIA clock by 6 -> 1.193 MHz RIOT & TIA audio clock
        self.riot_clock_accum += maria_step as u8;
        while self.riot_clock_accum >= 6 {
            self.riot_clock_accum -= 6;
            self.riot.tick();
            self.tia.step_audio_only(3);
        }

        // Track POKEY & audio sample accumulation in 16-cycle batches (~112 kHz > 96 kHz)
        self.pokey_pending_cycles += 1;
        self.audio_accum_cycles += 1;
        if self.audio_accum_cycles >= 16 {
            self.flush_audio();
        }

        self.maria_line_clocks += maria_step;
        if self.maria_line_clocks >= MARIA_CLOCKS_PER_LINE {
            self.maria_line_clocks -= MARIA_CLOCKS_PER_LINE;
            let work_ram = &self.work_ram;
            let cart = &self.cart;
            let hsc = &self.hsc;
            let byo_bios = self.byo_bios.as_deref();
            let bios_mapped = (self.inptctrl & 0x04) == 0;
            let hsc_on = self.hsc_active();

            let (halt_cycles, dli) = self.maria.process_scanline(|addr| match addr {
                0x0040..=0x00FF | 0x0140..=0x01FF => work_ram[0x0800 + usize::from(addr)],
                0x1000..=0x17FF if hsc_on => hsc.read(addr),
                0x1800..=0x27FF => work_ram[usize::from(addr - 0x1800)],
                0x2800..=0x2FFF => work_ram[0x0800 + usize::from(addr & 0x07FF)],
                0x3000..=0x3FFF if hsc_on => hsc.read(addr),
                0x4000..=0xFFFF => {
                    if bios_mapped {
                        if let Some(bios) = byo_bios {
                            let base = 0x1_0000usize.saturating_sub(bios.len());
                            let a = usize::from(addr);
                            if a >= base {
                                return bios[a - base];
                            }
                        }
                    }
                    cart.read_7800(addr, true)
                }
                _ => 0x00,
            });

            self.maria_halt_cycles = self.maria_halt_cycles.saturating_add(halt_cycles);
            if dli {
                self.pending_dli_nmi = true;
            }
        }
    }

    #[inline]
    fn rdy_low(&self) -> bool {
        if self.in_maria_mode() {
            self.maria.wsync_halt
        } else {
            self.tia.wsync_halt
        }
    }

    #[inline]
    fn halt_low(&self) -> bool {
        self.in_maria_mode() && self.maria_halt_cycles > 0
    }

    #[inline]
    fn on_halt_cycle(&mut self) {
        self.maria_halt_cycles = self.maria_halt_cycles.saturating_sub(1);
    }
}
