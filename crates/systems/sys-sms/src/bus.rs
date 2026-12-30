// SPDX-License-Identifier: MIT
//! Sega Master System / Game Gear / SG-1000 Z80 System Bus (`BusZ80`).
//!
//! Coordinates:
//! - Work RAM (8 KiB SMS/GG at `$C000..$DFFF` mirrored to `$E000..$FFFF`; 1 KiB SG-1000 mirrored)
//! - Optional BYO BIOS ROM (`"sms-bios"`, `"gg-bios"`) with `$3E` memory control paging & handoff
//! - Cartridge mappers & battery SRAM / 93C46 EEPROM (`$0000..$BFFF` + `$FFFC..$FFFF` mirrors)
//! - Full SMS / Game Gear / SG-1000 I/O port decoding (`$00..$06`, `$3E`, `$3F`, `$7E/$7F`,
//!   `$BE/$BF`, `$DC/$DD`, `$F0/$F1/$F2`) including Export vs Japan `$3F` TH nationalization
//! - Lazy catch-up audio timing for cycle-exact PSG/FM writes with minimal hot-loop overhead
//! - Dirty-page bitset (WRAM + VRAM + Cart SRAM) for stride-1 Rewind and Game Genie/PAR cheats

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, CheatKind, CheatTable, InputFrame};
use wasmulator_cpu_z80::BusZ80;
use wasmulator_runtime_common::DirtyPageBitset;

use crate::audio::SmsAudio;
use crate::cartridge::{BatterySaveSlot, Cartridge, SEGA_SRAM_BYTES};
use crate::profile::{SmsConfig, SmsEffectiveProfile, SmsVideoOptions, SMS_WRAM_BYTES};
use crate::vdp::{Vdp, VRAM_BYTES};

/// Dirty-page offsets inside [`SmsBus::dirty_pages`] (4 KiB pages):
/// - Pages `0..2`: Work RAM (8 KiB)
/// - Pages `2..6`: VDP VRAM (16 KiB)
/// - Pages `6..14`: Cartridge SRAM (32 KiB)
pub const DIRTY_PAGE_WRAM_BASE: usize = 0;
pub const DIRTY_PAGE_VRAM_BASE: usize = 2;
pub const DIRTY_PAGE_SRAM_BASE: usize = 6;
pub const TOTAL_DIRTY_PAGES: usize =
    (SMS_WRAM_BYTES / 4096) + (VRAM_BYTES / 4096) + (SEGA_SRAM_BYTES / 4096);

/// Guest-only mutable bus state serialized inside the `"BUS"` SaveState section
/// (excludes immutable cartridge ROM and optional BYO BIOS ROM bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmsBusSaveState {
    pub effective_profile: SmsEffectiveProfile,
    pub mem_ctrl: u8,
    pub io_ctrl: u8,
    pub prev_th_a: bool,
    pub prev_th_b: bool,
    pub bios_banks: [u8; 3],
    pub gg_ext: [u8; 5],
    pub p1_buttons: u8,
    pub p2_buttons: u8,
    pub gg_start_pressed: bool,
    pub pending_audio_cycles: u32,
}

/// Complete SMS / Game Gear / SG-1000 system bus implementing static-dispatch [`BusZ80`].
pub struct SmsBus {
    pub config: SmsConfig,
    pub effective_profile: SmsEffectiveProfile,

    /// 8 KiB Work RAM (SG-1000 masks addresses to lower 1 KiB).
    pub wram: [u8; SMS_WRAM_BYTES],
    /// Port `$3E`: Memory Control Register (active-low enables for I/O, BIOS, RAM, Card, Cart, Exp).
    pub mem_ctrl: u8,
    /// Port `$3F`: I/O Port Control / Nationalization Register (TR/TH directions & output levels).
    pub io_ctrl: u8,
    prev_th_a: bool,
    prev_th_b: bool,

    /// Optional BYO BIOS ROMs (never committed to Git; loaded at runtime via firmware slots).
    pub sms_bios: Option<Vec<u8>>,
    pub gg_bios: Option<Vec<u8>>,
    /// Internal Sega mapper banks used while an SMS BYO BIOS (>48 KiB) is executing.
    pub bios_banks: [u8; 3],

    /// Game Gear Ext / Serial registers (`$01..=$05`).
    pub gg_ext: [u8; 5],

    /// Latched active-low controller state (`bit = 0` pressed, `bit = 1` released):
    /// - `p1_buttons`: bits 0..5 = Up, Down, Left, Right, Btn1, Btn2
    /// - `p2_buttons`: bits 0..5 = Up, Down, Left, Right, Btn1, Btn2
    pub p1_buttons: u8,
    pub p2_buttons: u8,
    /// Live Game Gear Start button (`true` = pressed -> `$00` bit 7 reads `0`).
    pub gg_start_pressed: bool,

    pub vdp: Vdp,
    pub audio: SmsAudio,
    pub cart: Option<Cartridge>,
    pub battery_slot: Option<BatterySaveSlot>,

    /// Deferred Z80 cycles awaiting lazy catch-up into [`SmsAudio`].
    pub pending_audio_cycles: u32,
    /// Dirty 4 KiB page tracker for stride-1 Rewind XOR deltas.
    pub dirty_pages: DirtyPageBitset,

    /// Cached ROM Game Genie patches `(addr, replace_val, optional_compare)`.
    rom_cheats: Vec<(u16, u8, Option<u8>)>,
    last_cheat_revision: u64,

    /// Debug breakpoint memory access tracking (false during normal `run_frame`).
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u16, u8, bool)>,
}

impl SmsBus {
    /// Creates a new SMS / Game Gear / SG-1000 bus with `config`.
    pub fn new(config: SmsConfig) -> Self {
        let effective = config.profile.resolve(SmsEffectiveProfile::SmsNtsc);
        let mut bus = Self {
            config,
            effective_profile: effective,
            wram: [0u8; SMS_WRAM_BYTES],
            mem_ctrl: 0xAB,
            io_ctrl: 0xFF,
            prev_th_a: true,
            prev_th_b: true,
            sms_bios: None,
            gg_bios: None,
            bios_banks: [0, 1, 2],
            gg_ext: [0x7F, 0xFF, 0x00, 0xFF, 0x00],
            p1_buttons: 0x3F,
            p2_buttons: 0x3F,
            gg_start_pressed: false,
            vdp: Vdp::new(effective),
            audio: SmsAudio::new(effective, config.video_options.fm_mode),
            cart: None,
            battery_slot: None,
            pending_audio_cycles: 0,
            dirty_pages: DirtyPageBitset::new(TOTAL_DIRTY_PAGES),
            rom_cheats: Vec::new(),
            last_cheat_revision: u64::MAX,
            track_mem_access: false,
            last_mem_access: None,
        };
        bus.apply_video_options(config.video_options);
        bus
    }

    /// Resolves the active concrete hardware profile from `config.profile` and mounted cartridge.
    pub fn resolve_profile(&self) -> SmsEffectiveProfile {
        let detected = self
            .cart
            .as_ref()
            .map_or(SmsEffectiveProfile::SmsNtsc, |c| c.header.detected_profile);
        self.config.profile.resolve(detected)
    }

    /// Returns `true` if a matching optional BYO BIOS is mounted for `profile`.
    #[inline]
    pub fn has_bios_for(&self, profile: SmsEffectiveProfile) -> bool {
        if profile.is_game_gear() {
            self.gg_bios.is_some()
        } else if profile.supports_fm_unit() {
            self.sms_bios.is_some()
        } else {
            false
        }
    }

    /// Applies live audio/video options (`fm_mode`, `sprite_limit`, `gg_lcd_cc`) without reset.
    pub fn apply_video_options(&mut self, opts: SmsVideoOptions) {
        self.config.video_options = opts;
        self.audio.set_fm_mode(opts.fm_mode);
        self.vdp.sprite_limit = opts.sprite_limit;
        self.vdp.set_gg_lcd_cc(opts.gg_lcd_cc);
    }

    /// Resets all bus peripherals and returns `true` if booting from a mounted BYO BIOS.
    pub fn reset(&mut self, hard: bool) -> bool {
        self.effective_profile = self.resolve_profile();
        let use_bios = self.has_bios_for(self.effective_profile);

        if hard {
            self.wram.fill(0);
        }
        self.bios_banks = [0, 1, 2];
        self.io_ctrl = 0xFF;
        self.prev_th_a = true;
        self.prev_th_b = true;
        self.gg_ext = [0x7F, 0xFF, 0x00, 0xFF, 0x00];
        self.pending_audio_cycles = 0;

        if use_bios {
            // BIOS enabled (bit 3 = 0), Work RAM enabled (bit 4 = 0), I/O enabled (bit 2 = 0),
            // Cartridge disabled initially on SMS (bit 6 = 1) until BIOS hands off via OUT ($3E).
            self.mem_ctrl = 0xE3;
        } else {
            // Direct cartridge boot: BIOS disabled (bit 3 = 1), Card/Exp disabled, Cart/RAM/IO on.
            self.mem_ctrl = 0xAB;
            if hard && !self.effective_profile.is_sg1000() {
                // Real SMS BIOS stores the active $3E value at $C000 before jumping to cartridge.
                self.wram[0] = 0xAB;
            }
        }

        self.vdp.reset(self.effective_profile, !use_bios);
        self.vdp.sprite_limit = self.config.video_options.sprite_limit;
        self.vdp.set_gg_lcd_cc(self.config.video_options.gg_lcd_cc);
        self.audio.reset(self.effective_profile);
        self.audio.set_fm_mode(self.config.video_options.fm_mode);

        if let Some(cart) = self.cart.as_mut() {
            cart.reset();
        }
        self.dirty_pages.mark_all_dirty();
        use_bios
    }

    /// Decodes a canonical 128-byte [`InputFrame`] into SMS/GG controller state.
    /// Returns whether the SMS Pause button (P1 `START`) is currently pressed (for NMI edge logic).
    pub fn apply_input_frame(&mut self, input: &InputFrame) -> bool {
        let p0 = input.pad_buttons[0];
        let p1 = input.pad_buttons[1];

        let encode_pad = |bits: u32| -> u8 {
            let mut v = 0x3Fu8; // Active low: 1 = released, 0 = pressed
            if (bits & button_bits::UP) != 0 {
                v &= !(1 << 0);
            }
            if (bits & button_bits::DOWN) != 0 {
                v &= !(1 << 1);
            }
            if (bits & button_bits::LEFT) != 0 {
                v &= !(1 << 2);
            }
            if (bits & button_bits::RIGHT) != 0 {
                v &= !(1 << 3);
            }
            if (bits & button_bits::A) != 0 {
                v &= !(1 << 4); // SMS / GG Button 1
            }
            if (bits & button_bits::B) != 0 {
                v &= !(1 << 5); // SMS / GG Button 2
            }
            v
        };

        self.p1_buttons = encode_pad(p0);
        self.p2_buttons = encode_pad(p1);

        let start_pressed = (p0 & button_bits::START) != 0;
        if self.effective_profile.is_game_gear() {
            self.gg_start_pressed = start_pressed;
            false // Game Gear Start button NEVER triggers Z80 NMI!
        } else {
            self.gg_start_pressed = false;
            start_pressed // SMS / SG-1000 Pause button triggers rising-edge Z80 NMI
        }
    }

    /// Flushes deferred Z80 cycles into [`SmsAudio`] (called on PSG/FM writes and scanline ends).
    #[inline]
    pub fn catch_up_audio(&mut self) {
        let cyc = self.pending_audio_cycles;
        if cyc > 0 {
            self.pending_audio_cycles = 0;
            self.audio.advance_cycles(cyc);
        }
    }

    /// Synchronizes RAM cheats (PAR / Raw) and ROM cheats (Game Genie) from [`CheatTable`].
    pub fn sync_cheats(&mut self, cheats: &CheatTable) {
        let wram_mask = usize::from(self.effective_profile.wram_mask());

        for entry in cheats.active_ram_cheats() {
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
            let byte_len = width.byte_len();
            let val_bytes = value.to_le_bytes();
            let cmp_bytes = compare.map(u32::to_le_bytes);

            for i in 0..byte_len {
                let target = addr.wrapping_add(i as u32);
                let cur = self.read_cheat_ram_byte(region_id, target, wram_mask);
                if let Some(cb) = cmp_bytes {
                    if cur != cb[i] {
                        continue;
                    }
                }
                self.write_cheat_ram_byte(region_id, target, val_bytes[i], wram_mask);
            }
        }

        if cheats.revision() != self.last_cheat_revision {
            self.last_cheat_revision = cheats.revision();
            self.rom_cheats.clear();
            for entry in cheats.active_rom_cheats() {
                if let CheatKind::RomCompareReplace {
                    addr,
                    value,
                    compare,
                } = entry.kind
                {
                    if addr <= 0xBFFF {
                        self.rom_cheats.push((addr as u16, value, compare));
                    }
                }
            }
        }
    }

    fn read_cheat_ram_byte(&self, region_id: u8, addr: u32, wram_mask: usize) -> u8 {
        match region_id {
            0 => self.wram[(addr as usize) & wram_mask],
            1 => self
                .cart
                .as_ref()
                .map_or(0xFF, |c| c.sram[(addr as usize) % c.sram.len()]),
            2 => self.peek_mem((addr & 0xFFFF) as u16),
            _ => self.wram[(addr as usize) & wram_mask],
        }
    }

    fn write_cheat_ram_byte(&mut self, region_id: u8, addr: u32, val: u8, wram_mask: usize) {
        match region_id {
            0 => {
                let off = (addr as usize) & wram_mask;
                self.wram[off] = val;
                self.dirty_pages
                    .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> 12));
            }
            1 => {
                if let Some(cart) = self.cart.as_mut() {
                    let off = (addr as usize) % cart.sram.len();
                    cart.sram[off] = val;
                    cart.sram_used = true;
                    cart.ram_dirty = true;
                    self.dirty_pages
                        .mark_dirty(DIRTY_PAGE_SRAM_BASE + (off >> 12));
                }
            }
            2 => {
                let a16 = (addr & 0xFFFF) as u16;
                if a16 >= 0xC000 {
                    let off = usize::from(a16) & wram_mask;
                    self.wram[off] = val;
                    self.dirty_pages
                        .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> 12));
                }
            }
            _ => {
                let off = (addr as usize) & wram_mask;
                self.wram[off] = val;
                self.dirty_pages
                    .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> 12));
            }
        }
    }

    // ========================================================================
    // Internal Memory & Port Helpers
    // ========================================================================

    #[inline]
    fn bios_enabled(&self) -> bool {
        if self.effective_profile.is_sg1000() || (self.mem_ctrl & 0x08) != 0 {
            return false;
        }
        self.has_bios_for(self.effective_profile)
    }

    #[inline]
    fn read_bios(&self, addr: u16) -> Option<u8> {
        let bios = if self.effective_profile.is_game_gear() {
            self.gg_bios.as_deref()?
        } else if self.effective_profile.supports_fm_unit() {
            self.sms_bios.as_deref()?
        } else {
            return None;
        };
        if bios.is_empty() {
            return None;
        }
        let a = usize::from(addr);
        // On Game Gear, 1 KiB BIOS overlays only $0000..=$03FF while $0400..=$BFFF reads cart.
        if self.effective_profile.is_game_gear() && bios.len() <= 0x0400 {
            if a < bios.len() {
                return Some(bios[a]);
            }
            return None;
        }
        if a < 0x0400 {
            return Some(bios[a % bios.len()]);
        }
        let num_16k = bios.len().div_ceil(16 * 1024).max(1);
        let slot = (a >> 14).min(2);
        let bank = usize::from(self.bios_banks[slot]) % num_16k;
        let idx = (bank << 14) | (a & 0x3FFF);
        Some(bios[idx % bios.len()])
    }

    #[inline]
    fn apply_rom_cheats(&self, addr: u16, byte: u8) -> u8 {
        if self.rom_cheats.is_empty() {
            return byte;
        }
        for &(c_addr, c_val, c_cmp) in &self.rom_cheats {
            if c_addr == addr && c_cmp.is_none_or(|cmp| cmp == byte) {
                return c_val;
            }
        }
        byte
    }

    /// Computes effective `(th_a, th_b)` line levels considering Export vs Japan nationalization.
    #[inline]
    const fn compute_th_lines(&self) -> (bool, bool) {
        if self.effective_profile.is_japan()
            || self.effective_profile.is_game_gear()
            || self.effective_profile.is_sg1000()
        {
            // Japanese SMS / Mark III / GG / SG-1000 do not reflect $3F TH outputs back into $DD.
            (true, true)
        } else {
            let th_a = if (self.io_ctrl & 0x02) == 0 {
                (self.io_ctrl & 0x20) != 0
            } else {
                true
            };
            let th_b = if (self.io_ctrl & 0x08) == 0 {
                (self.io_ctrl & 0x80) != 0
            } else {
                true
            };
            (th_a, th_b)
        }
    }

    /// Reads Joypad Port A/B (`$DC` / even `$C0..$FF`).
    pub fn read_port_dc(&self) -> u8 {
        if !self.effective_profile.is_game_gear()
            && !self.effective_profile.is_sg1000()
            && (self.mem_ctrl & 0x04) != 0
        {
            return 0xFF;
        }
        let mut p1 = self.p1_buttons; // bits 0..5 active low
                                      // On Export SMS, $3F bit 0 == 0 drives Port A TR (bit 5) from $3F bit 4.
        if !self.effective_profile.is_japan()
            && !self.effective_profile.is_game_gear()
            && !self.effective_profile.is_sg1000()
            && (self.io_ctrl & 0x01) == 0
        {
            if (self.io_ctrl & 0x10) != 0 {
                p1 |= 0x20;
            } else {
                p1 &= !0x20;
            }
        }
        let p2_up_down = if self.effective_profile.is_game_gear() {
            0xC0 // GG has no Port 2
        } else {
            (self.p2_buttons & 0x03) << 6
        };
        (p1 & 0x3F) | p2_up_down
    }

    /// Reads Joypad Port B / Misc / Nationalization (`$DD` / odd `$C0..$FF`).
    pub fn read_port_dd(&self) -> u8 {
        if !self.effective_profile.is_game_gear()
            && !self.effective_profile.is_sg1000()
            && (self.mem_ctrl & 0x04) != 0
        {
            return 0xFF;
        }
        let mut low = if self.effective_profile.is_game_gear() {
            0x0F
        } else {
            (self.p2_buttons >> 2) & 0x0F
        };

        // Export SMS Port B TR (bit 3) driven by $3F bit 6 when $3F bit 2 == 0.
        if !self.effective_profile.is_japan()
            && !self.effective_profile.is_game_gear()
            && !self.effective_profile.is_sg1000()
            && (self.io_ctrl & 0x04) == 0
        {
            if (self.io_ctrl & 0x40) != 0 {
                low |= 0x08;
            } else {
                low &= !0x08;
            }
        }

        let (th_a, th_b) = self.compute_th_lines();
        let mut out = low | 0x30; // bit 4 = Reset (1 = released), bit 5 = unused (1)
        if th_a {
            out |= 0x40;
        }
        if th_b {
            out |= 0x80;
        }
        out
    }

    /// Reads Game Gear exclusive system port `$00` (Start button bit 7 active-low, region, NTSC/PAL).
    #[inline]
    pub const fn read_gg_port_00(&self) -> u8 {
        let mut val = 0x40u8; // Bit 6 = Export/Overseas (1), Bit 5 = NTSC (0)
        if !self.gg_start_pressed {
            val |= 0x80; // Bit 7 = Start button (active low: 1 = released, 0 = pressed)
        }
        val
    }

    /// Captures guest-only SaveState snapshot.
    pub fn save_state(&self) -> SmsBusSaveState {
        SmsBusSaveState {
            effective_profile: self.effective_profile,
            mem_ctrl: self.mem_ctrl,
            io_ctrl: self.io_ctrl,
            prev_th_a: self.prev_th_a,
            prev_th_b: self.prev_th_b,
            bios_banks: self.bios_banks,
            gg_ext: self.gg_ext,
            p1_buttons: self.p1_buttons,
            p2_buttons: self.p2_buttons,
            gg_start_pressed: self.gg_start_pressed,
            pending_audio_cycles: self.pending_audio_cycles,
        }
    }

    /// Restores guest-only SaveState snapshot.
    pub fn load_state(&mut self, state: SmsBusSaveState) {
        self.effective_profile = state.effective_profile;
        self.mem_ctrl = state.mem_ctrl;
        self.io_ctrl = state.io_ctrl;
        self.prev_th_a = state.prev_th_a;
        self.prev_th_b = state.prev_th_b;
        self.bios_banks = state.bios_banks;
        self.gg_ext = state.gg_ext;
        self.p1_buttons = state.p1_buttons;
        self.p2_buttons = state.p2_buttons;
        self.gg_start_pressed = state.gg_start_pressed;
        self.pending_audio_cycles = state.pending_audio_cycles;
    }

    /// Side-effect-free memory peek helper for debugger & disassembly.
    pub fn peek_mem_raw(&self, addr: u16) -> u8 {
        if addr < 0xC000 {
            if self.bios_enabled() {
                if let Some(b) = self.read_bios(addr) {
                    return b;
                }
            }
            let cart_enabled = self.effective_profile.is_sg1000()
                || self.effective_profile.is_game_gear()
                || (self.mem_ctrl & 0x40) == 0;
            if cart_enabled {
                if let Some(cart) = self.cart.as_ref() {
                    return self.apply_rom_cheats(addr, cart.read(addr));
                }
            }
            0xFF
        } else {
            if let Some(cart) = self.cart.as_ref() {
                if cart.overrides_system_ram() {
                    return cart.read_system_ram_override(addr);
                }
            }
            if !self.effective_profile.is_sg1000()
                && !self.effective_profile.is_game_gear()
                && (self.mem_ctrl & 0x10) != 0
            {
                return 0xFF;
            }
            let mask = self.effective_profile.wram_mask();
            self.wram[usize::from(addr & mask)]
        }
    }

    /// Side-effect-free I/O port snapshot for `DebugInspector`.
    pub fn peek_io_port(&self, port: u8) -> u8 {
        if self.effective_profile.is_game_gear() && port <= 0x06 {
            return match port {
                0x00 => self.read_gg_port_00(),
                0x01..=0x05 => self.gg_ext[usize::from(port - 1)],
                _ => 0xFF,
            };
        }
        match port {
            0x3E => self.mem_ctrl,
            0x3F => self.io_ctrl,
            0x7E => self.vdp.read_v_counter(),
            0x7F => self.vdp.read_h_counter(),
            0xBE => self.vdp.read_buffer,
            0xBF => self.vdp.peek_status(),
            0xF2 if self.audio.fm_hardware_present() => self.audio.read_fm_ctrl(),
            p if (p & 0xC0) == 0xC0 => {
                if (p & 1) == 0 {
                    self.read_port_dc()
                } else {
                    self.read_port_dd()
                }
            }
            _ => 0xFF,
        }
    }
}

impl BusZ80 for SmsBus {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        let val = self.peek_mem_raw(addr);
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
        if addr < 0xC000 {
            let cart_enabled = self.effective_profile.is_sg1000()
                || self.effective_profile.is_game_gear()
                || (self.mem_ctrl & 0x40) == 0;
            if cart_enabled {
                if let Some(cart) = self.cart.as_mut() {
                    if let Some(sram_off) = cart.write(addr, val) {
                        self.dirty_pages
                            .mark_dirty(DIRTY_PAGE_SRAM_BASE + (sram_off >> 12));
                    }
                }
            }
            return;
        }

        // $C000..=$FFFF: Work RAM (and/or Cart RAM override + $FFFC..=$FFFF mapper regs).
        if addr >= 0xFFFC {
            if self.bios_enabled() && addr >= 0xFFFD {
                self.bios_banks[usize::from(addr - 0xFFFD)] = val;
            }
            let is_gg = self.effective_profile.is_game_gear();
            if let Some(cart) = self.cart.as_mut() {
                cart.write_mapper_high(addr, val, is_gg);
            }
        }

        if let Some(cart) = self.cart.as_mut() {
            if cart.overrides_system_ram() {
                cart.write_system_ram_override(addr, val);
                let off = usize::from(addr & 0x1FFF);
                self.dirty_pages
                    .mark_dirty(DIRTY_PAGE_SRAM_BASE + (off >> 12));
                return;
            }
        }

        if !self.effective_profile.is_sg1000()
            && !self.effective_profile.is_game_gear()
            && (self.mem_ctrl & 0x10) != 0
        {
            return;
        }
        let mask = self.effective_profile.wram_mask();
        let off = usize::from(addr & mask);
        self.wram[off] = val;
        self.dirty_pages
            .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> 12));
    }

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        self.peek_mem_raw(addr)
    }

    #[inline]
    fn read_io(&mut self, port: u16) -> u8 {
        let p = (port & 0xFF) as u8;

        // 1. Game Gear exclusive system / ext / serial ports ($00..=$06).
        if self.effective_profile.is_game_gear() && p <= 0x06 {
            return match p {
                0x00 => self.read_gg_port_00(),
                0x01..=0x05 => self.gg_ext[usize::from(p - 1)],
                _ => 0xFF,
            };
        }

        // 2. Japanese SMS / active YM2413 FM Sound Unit audio control detect port ($F2).
        // When FM hardware is absent/disabled, $F2 falls through to the standard SMS $DC mirror.
        if p == 0xF2 && self.audio.fm_hardware_present() {
            return self.audio.read_fm_ctrl();
        }

        // 3. Standard SMS / GG / SG-1000 incomplete 2-bit high + 1-bit low port decoding.
        match p & 0xC1 {
            0x00 | 0x01 => 0xFF,               // $00..=$3F reads return open bus
            0x40 => self.vdp.read_v_counter(), // $7E (even $40..=$7E)
            0x41 => self.vdp.read_h_counter(), // $7F (odd $41..=$7F)
            0x80 => self.vdp.read_data(),      // $BE (even $80..=$BE)
            0x81 => self.vdp.read_status(),    // $BF (odd $81..=$BF)
            0xC0 => self.read_port_dc(),       // $DC (even $C0..=$FE)
            _ => self.read_port_dd(),          // $DD (odd $C1..=$FF)
        }
    }

    #[inline]
    fn write_io(&mut self, port: u16, val: u8) {
        let p = (port & 0xFF) as u8;

        // 1. Game Gear exclusive ports ($00..=$06).
        if self.effective_profile.is_game_gear() && p <= 0x06 {
            match p {
                0x01..=0x05 => self.gg_ext[usize::from(p - 1)] = val,
                0x06 => {
                    self.catch_up_audio();
                    self.audio.write_gg_stereo(val);
                }
                _ => {}
            }
            return;
        }

        // 2. Japanese SMS YM2413 FM Sound Unit ports ($F0/$F1/$F2).
        if self.effective_profile.supports_fm_unit() && matches!(p, 0xF0..=0xF2) {
            self.catch_up_audio();
            match p {
                0xF0 => self.audio.write_fm_addr(val),
                0xF1 => self.audio.write_fm_data(val),
                0xF2 => self.audio.write_fm_ctrl(val),
                _ => {}
            }
            return;
        }

        // 3. Standard SMS / GG / SG-1000 partially decoded I/O ports.
        match p & 0xC1 {
            0x00 => {
                // $3E: Memory Control Register (ignored on SG-1000).
                if !self.effective_profile.is_sg1000() {
                    self.mem_ctrl = val;
                }
            }
            0x01 => {
                // $3F: I/O Port Control / Nationalization + TH rising-edge (0->1) H-Counter latch.
                if !self.effective_profile.is_sg1000() {
                    self.io_ctrl = val;
                    let (new_a, new_b) = self.compute_th_lines();
                    if (!self.prev_th_a && new_a) || (!self.prev_th_b && new_b) {
                        self.vdp.latch_h_counter();
                    }
                    self.prev_th_a = new_a;
                    self.prev_th_b = new_b;
                }
            }
            0x40 | 0x41 => {
                // $7E / $7F: SN76489 PSG write.
                self.catch_up_audio();
                self.audio.write_psg(val);
            }
            0x80 => {
                // $BE: VDP Data Write.
                if let Some(vram_addr) = self.vdp.write_data(val) {
                    self.dirty_pages
                        .mark_dirty(DIRTY_PAGE_VRAM_BASE + (vram_addr >> 12));
                }
            }
            0x81 => {
                // $BF: VDP Control / Register Write.
                self.vdp.write_control(val);
            }
            _ => {}
        }
    }
}
