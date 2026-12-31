// SPDX-License-Identifier: MIT
//! Bandai WonderSwan / WonderSwan Color / SwanCrystal 20-bit NEC V30MZ Memory & I/O Bus
//! (`wasmulator_cpu_x86::X86Bus`) integrating:
//! - `16 KiB` (Mono) / `64 KiB` (Color/SwanCrystal) Internal RAM (`$00000..$0FFFF`) with 4 KiB
//!   [`DirtyPageBitset`] write-watch tracking (`16` pages)
//! - Cart SRAM (`$10000..$1FFFF`), ROM Bank 0 (`$20000..$2FFFF`), ROM Bank 1 (`$30000..$3FFFF`),
//!   Linear ROM (`$40000..$FFFFF`), and optional BYO `ws-boot` overlay (`$FE000/$FF000..$FFFFF`)
//! - Color **GDMA** (`$40..$48`) & **SDMA** (`$4A..$52`)
//! - Programmable HBlank & VBlank countdown timers (`$A2..$AB`)
//! - 8-source prioritized IRQ controller (`$B0/$B2/$B4/$B6`, priority 7 down to 0)
//! - Keypad matrix (`$B5`) with dynamic `90°` CCW TATE dual-D-pad rotation
//! - Internal Serial EEPROM (`$BA..$BE`: `128 B` Mono / `2 KiB` Color) & Serial loopback (`$B1/$B3`)

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{CheatEntry, CheatKind, CheatWidth, InputFrame};
use wasmulator_cpu_x86::X86Bus;
use wasmulator_runtime::{
    DirtyPageBitset, PAGE_SHIFT, PAGE_SIZE, WS_CHEAT_REGION_RAM, WS_CHEAT_REGION_SRAM,
};

use crate::apu::{WsApu, WS_APU_CYCLES_PER_SAMPLE};
use crate::cartridge::WsCartridge;
use crate::eeprom::{WsEepromController, WsEepromSaveState};
use crate::ppu::WsPpu;
use crate::profile::{
    rotate_ws_input_bits, ws_button_bits, WsConfig, WsEffectiveModel, WS_COLOR_IRAM_BYTES,
};

/// Number of 4 KiB pages in the dirty-tracked `MAIN_RAM` IRAM section (`64 KiB / 4 KiB = 16`).
pub const WS_IRAM_PAGES: usize = WS_COLOR_IRAM_BYTES / PAGE_SIZE;

/// 8-source WonderSwan IRQ bit definitions (`$B2` enable, `$B4` status, `$B6` ack).
pub mod irq_bit {
    pub const SERIAL_TX: u8 = 1 << 0;
    pub const KEY_PRESS: u8 = 1 << 1;
    pub const CART_RTC: u8 = 1 << 2;
    pub const SERIAL_RX: u8 = 1 << 3;
    pub const LINE_CMP: u8 = 1 << 4;
    pub const VBL_TIMER: u8 = 1 << 5;
    pub const VBLANK: u8 = 1 << 6;
    pub const HBL_TIMER: u8 = 1 << 7;
    /// Level-triggered IRQ sources (`SERIAL_TX`, `CART_RTC`, `SERIAL_RX`), derived live and not cleared by `$B6`.
    pub const LEVEL_MASK: u8 = SERIAL_TX | CART_RTC | SERIAL_RX;
    /// Edge-triggered IRQ sources latched into `$B4` only when enabled in `$B2`, and cleared by `$B6`.
    pub const EDGE_MASK: u8 = !LEVEL_MASK;
}

/// Guest-only deterministic SaveState snapshot of SoC DMA, Timers, IRQs, Serial, Keypad & Internal EEPROM.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsSocSaveState {
    pub sys_ctrl2: u8,
    pub hw_flags: u8,
    // GDMA (`$40..$48`)
    pub gdma_src: u32,
    pub gdma_dst: u16,
    pub gdma_len: u16,
    pub gdma_ctrl: u8,
    // SDMA (`$4A..$52`)
    pub sdma_src: u32,
    pub sdma_len: u32,
    pub sdma_reload_src: u32,
    pub sdma_reload_len: u32,
    pub sdma_ctrl: u8,
    pub sdma_div_cnt: u8,
    // Timers (`$A2..$AB`)
    pub timer_ctrl: u8,
    pub hbl_timer_freq: u16,
    pub vbl_timer_freq: u16,
    pub hbl_timer_cnt: u16,
    pub vbl_timer_cnt: u16,
    // IRQ controller (`$B0/$B2/$B4/$B7`)
    pub int_base: u8,
    pub int_enable: u8,
    pub int_status: u8,
    pub int_nmi_ctrl: u8,
    pub nmi_pending_latch: bool,
    // Serial loopback (`$B1/$B3`)
    pub ser_data: u8,
    pub ser_status: u8,
    // Keypad (`$B5`)
    pub keypad_sel: u8,
    pub buttons_eff: u32,
    // Audio 64-cycle accumulator
    pub audio_cycle_accum: u32,
    // Internal EEPROM (`$BA..$BE`)
    pub ieeprom: WsEepromSaveState,
}

/// Complete WonderSwan / Color / SwanCrystal memory & SoC bus implementing [`X86Bus`].
pub struct WsBus {
    pub model: WsEffectiveModel,
    pub iram: Box<[u8; WS_COLOR_IRAM_BYTES]>,
    pub dirty_pages: DirtyPageBitset,
    pub cart: WsCartridge,
    pub boot_rom: Option<Vec<u8>>,
    pub ppu: WsPpu,
    pub apu: WsApu,
    pub ieeprom: WsEepromController,

    /// Color display / RAM unlock control (`$60`: bit 7 = Color + 64 KiB IRAM, bit 6 = 4bpp, bit 5 = packed).
    pub sys_ctrl2: u8,
    /// System hardware flags (`$A0`: bit 0 = boot ROM lockout, bit 1 = Color hw, bits 3..2 = cart bus).
    pub hw_flags: u8,

    // General DMA (`$40..$48`, Color only)
    pub gdma_src: u32,
    pub gdma_dst: u16,
    pub gdma_len: u16,
    pub gdma_ctrl: u8,
    /// Non-serialized per-step GDMA cycle stall and block-cache invalidation hints for `WsMachine`.
    pub pending_gdma_cycles: u32,
    pub pending_smc_invalidate: bool,

    // Sound DMA (`$4A..$52`, Color only)
    pub sdma_src: u32,
    pub sdma_len: u32,
    pub sdma_reload_src: u32,
    pub sdma_reload_len: u32,
    pub sdma_ctrl: u8,
    pub sdma_div_cnt: u8,

    // Programmable HBlank & VBlank countdown timers (`$A2..$AB`)
    pub timer_ctrl: u8,
    pub hbl_timer_freq: u16,
    pub vbl_timer_freq: u16,
    pub hbl_timer_cnt: u16,
    pub vbl_timer_cnt: u16,

    // 8-source prioritized IRQ controller (`$B0/$B2/$B4/$B6/$B7`)
    pub int_base: u8,
    pub int_enable: u8,
    pub int_status: u8,
    pub int_nmi_ctrl: u8,
    pub nmi_pending_latch: bool,

    // Serial loopback (`$B1/$B3`)
    pub ser_data: u8,
    pub ser_status: u8,
    pub serial_log: Vec<u8>,

    // Keypad matrix (`$B5`)
    pub keypad_sel: u8,
    /// Effective 11-bit button mask (`0x07FF`) AFTER dynamic TATE rotation.
    pub buttons_eff: u32,

    // Exact 64-cycle audio sample accumulator
    pub audio_cycle_accum: u32,

    // Optional debugger memory watch log (zero cost when `false`)
    pub track_mem_access: bool,
    pub step_mem_accesses: Vec<(u8, u32, u32, bool)>,
}

impl WsBus {
    pub fn new(model: WsEffectiveModel, cart: WsCartridge) -> Self {
        let ieeprom = WsEepromController::new(model.ieeprom_bytes(), true);
        let mut bus = Self {
            model,
            iram: vec![0u8; WS_COLOR_IRAM_BYTES]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            dirty_pages: DirtyPageBitset::new(WS_IRAM_PAGES),
            cart,
            boot_rom: None,
            ppu: WsPpu::new(),
            apu: WsApu::new(),
            ieeprom,
            sys_ctrl2: 0,
            hw_flags: 0x81,
            gdma_src: 0,
            gdma_dst: 0,
            gdma_len: 0,
            gdma_ctrl: 0,
            pending_gdma_cycles: 0,
            pending_smc_invalidate: false,
            sdma_src: 0,
            sdma_len: 0,
            sdma_reload_src: 0,
            sdma_reload_len: 0,
            sdma_ctrl: 0,
            sdma_div_cnt: 0,
            timer_ctrl: 0,
            hbl_timer_freq: 0,
            vbl_timer_freq: 0,
            hbl_timer_cnt: 0,
            vbl_timer_cnt: 0,
            int_base: 0,
            int_enable: 0,
            int_status: 0,
            int_nmi_ctrl: 0,
            nmi_pending_latch: false,
            ser_data: 0,
            ser_status: 0x04,
            serial_log: Vec::new(),
            keypad_sel: 0,
            buttons_eff: 0,
            audio_cycle_accum: 0,
            track_mem_access: false,
            step_mem_accesses: Vec::new(),
        };
        bus.reset(true);
        bus
    }

    /// Reconfigures active silicon model (`Mono` / `Color` / `SwanCrystal`) and resizes Internal EEPROM.
    pub fn reconfigure_model(&mut self, model: WsEffectiveModel) {
        self.model = model;
        let target_ieep = model.ieeprom_bytes();
        if self.ieeprom.data.len() != target_ieep {
            self.ieeprom = WsEepromController::new(target_ieep, true);
        }
    }

    /// Returns `true` when optional BYO Boot ROM (`ws-boot`) is currently mapped over the top of
    /// `$F0000..$FFFFF` (before `$A0 bit 0` lockout is written).
    #[inline(always)]
    pub fn boot_rom_active(&self) -> bool {
        self.boot_rom.is_some() && (self.hw_flags & 0x01) == 0
    }

    /// Returns `true` when full 64 KiB IRAM (`$0000..$FFFF`) is unlocked on Color/SwanCrystal.
    #[inline(always)]
    pub fn iram_64k_unlocked(&self) -> bool {
        self.model.is_color() && (self.sys_ctrl2 & 0x80) != 0
    }

    /// Resets volatile SoC state, PPU, APU, cartridge mappers, and IRAM.
    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.iram.fill(0);
            self.dirty_pages.mark_all_dirty();
            self.serial_log.clear();
        }
        self.cart.reset();
        let direct_boot = self.boot_rom.is_none();
        self.ppu.reset(direct_boot);
        self.apu.reset();
        self.ieeprom.reset_interface();
        if direct_boot {
            // Direct Boot mimics post-boot-ROM state where internal EEPROM owner profile is locked (`$BE bit 7`).
            self.ieeprom.write_protected = true;
        }

        self.sys_ctrl2 = 0x00;
        // Bit 0: 1 = direct boot (boot ROM locked out), 0 = BYO ws-boot mapped at reset.
        // Bit 1: 1 = Color/SwanCrystal silicon, 0 = Mono.
        // Bits 3..2: Cartridge bus flags from footer in Direct Boot, cold-reset 0 (8-bit/3-cycle) under BYO boot ROM.
        // Bit 7: Built-in self-test OK.
        let lock_bit = if direct_boot { 0x01 } else { 0x00 };
        let color_bit = if self.model.is_color() { 0x02 } else { 0x00 };
        let bus_bits = if direct_boot {
            self.cart.header.hw_bus_flags()
        } else {
            0x00
        };
        self.hw_flags = 0x80 | lock_bit | color_bit | bus_bits;

        self.gdma_src = 0;
        self.gdma_dst = 0;
        self.gdma_len = 0;
        self.gdma_ctrl = 0;
        self.pending_gdma_cycles = 0;
        self.pending_smc_invalidate = false;

        self.sdma_src = 0;
        self.sdma_len = 0;
        self.sdma_reload_src = 0;
        self.sdma_reload_len = 0;
        self.sdma_ctrl = 0;
        self.sdma_div_cnt = 0;

        self.timer_ctrl = 0;
        self.hbl_timer_freq = 0;
        self.vbl_timer_freq = 0;
        self.hbl_timer_cnt = 0;
        self.vbl_timer_cnt = 0;

        self.int_base = 0;
        self.int_enable = 0;
        self.int_status = 0;
        self.int_nmi_ctrl = 0;
        self.nmi_pending_latch = false;

        self.ser_data = 0;
        self.ser_status = 0x04; // TX empty ready
        self.keypad_sel = 0;
        self.buttons_eff = 0;
        self.audio_cycle_accum = 0;
        self.step_mem_accesses.clear();
    }

    /// Latches the host `InputFrame` for this frame, applying dynamic `90°` CCW TATE dual-D-pad
    /// rotation when `effective_vertical && config.auto_rotate_controls`, and raises `KEY_PRESS`
    /// IRQ on rising button edges in the rows currently selected by `$B5` (`keypad_sel & 0x70`).
    pub fn latch_input(&mut self, input: &InputFrame, effective_vertical: bool, config: WsConfig) {
        let raw = input.pad_buttons[0] & ws_button_bits::ALL_MASK;
        let next = rotate_ws_input_bits(raw, effective_vertical, config.auto_rotate_controls)
            & ws_button_bits::ALL_MASK;
        let rising = next & !self.buttons_eff;
        self.buttons_eff = next;
        if rising != 0 {
            let sel = self.keypad_sel & 0x70;
            let mut selected_mask = 0u32;
            if (sel & 0x10) != 0 {
                selected_mask |= ws_button_bits::Y1
                    | ws_button_bits::Y2
                    | ws_button_bits::Y3
                    | ws_button_bits::Y4;
            }
            if (sel & 0x20) != 0 {
                selected_mask |= ws_button_bits::X1
                    | ws_button_bits::X2
                    | ws_button_bits::X3
                    | ws_button_bits::X4;
            }
            if (sel & 0x40) != 0 {
                selected_mask |= ws_button_bits::A | ws_button_bits::B | ws_button_bits::START;
            }
            if (rising & selected_mask) != 0 {
                self.raise_irq(irq_bit::KEY_PRESS);
            }
        }
    }

    /// Raises one or more edge-triggered IRQ source bits in `INT_STATUS` (`$B4`).
    /// Real WonderSwan silicon only latches edge-triggered IRQs when enabled in `$B2` (`int_enable`).
    #[inline]
    pub fn raise_irq(&mut self, mask: u8) {
        self.int_status |= mask & irq_bit::EDGE_MASK & self.int_enable;
    }

    /// Computes live level-triggered IRQ status bits (`bit 0 SERIAL_TX`, `bit 2 CART_RTC`, `bit 3 SERIAL_RX`).
    #[inline]
    pub fn level_irq_status(&self) -> u8 {
        let mut lvl = 0u8;
        if (self.ser_status & 0x80) != 0 {
            if (self.ser_status & 0x04) != 0 {
                lvl |= irq_bit::SERIAL_TX;
            }
            if (self.ser_status & 0x01) != 0 {
                lvl |= irq_bit::SERIAL_RX;
            }
        }
        if self.cart.rtc.present && self.cart.rtc.alarm_irq_pending {
            lvl |= irq_bit::CART_RTC;
        }
        lvl
    }

    /// Returns effective `$B4` (`INT_STATUS`) combining latched edge bits with live level lines.
    #[inline]
    pub fn effective_int_status(&self) -> u8 {
        (self.int_status & irq_bit::EDGE_MASK) | self.level_irq_status()
    }

    /// Asserts the hardware low-battery NMI signal (delivered via V30MZ NMI when `$B7 bit 4 == 1`).
    #[inline]
    pub fn trigger_low_battery_nmi(&mut self) {
        self.nmi_pending_latch = true;
    }

    /// Reads the keypad matrix (`$B5`) using the currently selected row mask (`$10`/`$20`/`$40`).
    #[inline]
    pub fn read_keypad(&self) -> u8 {
        let sel = self.keypad_sel & 0x70;
        let mut out = sel;
        let b = self.buttons_eff;
        if (sel & 0x10) != 0 {
            // Y1..Y4 (bits 4..7 of `ws_button_bits`) -> bits 0..3
            out |= ((b >> 4) & 0x0F) as u8;
        }
        if (sel & 0x20) != 0 {
            // X1..X4 (bits 0..3 of `ws_button_bits`) -> bits 0..3
            out |= (b & 0x0F) as u8;
        }
        if (sel & 0x40) != 0 {
            // Bit 1 = START (bit 10), Bit 2 = A (bit 8), Bit 3 = B (bit 9)
            if (b & ws_button_bits::START) != 0 {
                out |= 0x02;
            }
            if (b & ws_button_bits::A) != 0 {
                out |= 0x04;
            }
            if (b & ws_button_bits::B) != 0 {
                out |= 0x08;
            }
        }
        out
    }

    /// Steps HBlank Timer at the end of each scanline (`159` times/frame).
    pub fn tick_hblank_timer(&mut self) {
        if (self.timer_ctrl & 0x01) != 0 && self.hbl_timer_cnt > 0 {
            self.hbl_timer_cnt -= 1;
            if self.hbl_timer_cnt == 0 {
                self.raise_irq(irq_bit::HBL_TIMER);
                if (self.timer_ctrl & 0x02) != 0 {
                    self.hbl_timer_cnt = self.hbl_timer_freq;
                }
            }
        }
    }

    /// Steps VBlank Timer at scanline `144` (once per frame).
    pub fn tick_vblank_timer(&mut self) {
        if (self.timer_ctrl & 0x04) != 0 && self.vbl_timer_cnt > 0 {
            self.vbl_timer_cnt -= 1;
            if self.vbl_timer_cnt == 0 {
                self.raise_irq(irq_bit::VBL_TIMER);
                if (self.timer_ctrl & 0x08) != 0 {
                    self.vbl_timer_cnt = self.vbl_timer_freq;
                }
            }
        }
    }

    /// Advances Audio (`48 kHz` = every `64` master cycles), Sound DMA (SDMA), and Cartridge
    /// Seiko S-3511A RTC deterministically by `master_cycles`.
    pub fn tick_audio_and_rtc(&mut self, master_cycles: u32) {
        // Level-triggered `CART_RTC` is derived dynamically from `self.cart.rtc.alarm_irq_pending`.
        let _ = self.cart.rtc.tick_cycles(master_cycles);

        let color_mode = self.model.is_color() && (self.sys_ctrl2 & 0x80) != 0;
        let is_color_hw = self.model.is_color();
        self.audio_cycle_accum = self.audio_cycle_accum.saturating_add(master_cycles);
        while self.audio_cycle_accum >= WS_APU_CYCLES_PER_SAMPLE {
            self.audio_cycle_accum -= WS_APU_CYCLES_PER_SAMPLE;
            if is_color_hw && (self.sdma_ctrl & 0x80) != 0 {
                self.tick_sdma_64_cycles();
            }
            self.apu.step_64_cycles(&self.iram, color_mode, is_color_hw);
        }
    }

    /// Steps Sound DMA (`$4A..$52`) on every `64`-cycle (`48 kHz`) tick.
    /// Rate dividers in `64`-cycle units: `0 -> 4 kHz (12)`, `1 -> 6 kHz (8)`, `2 -> 12 kHz (4)`, `3 -> 24 kHz (2)`.
    #[inline]
    fn tick_sdma_64_cycles(&mut self) {
        const SDMA_DIVS: [u8; 4] = [12, 8, 4, 2];
        let reload = SDMA_DIVS[usize::from(self.sdma_ctrl & 0x03)];
        if self.sdma_div_cnt > 1 {
            self.sdma_div_cnt -= 1;
            return;
        }
        self.sdma_div_cnt = reload;

        let to_hyper = (self.sdma_ctrl & 0x10) != 0;
        if (self.sdma_ctrl & 0x04) != 0 {
            // Hold mode: mute Hyper Voice cleanly to 0 (no unsigned-mode -32768 DC spike),
            // or output 0 to Ch2 Voice without advancing address/length.
            if to_hyper {
                self.apu.mute_hyper_voice();
            } else {
                self.apu.write_ch2_voice_sample(0);
            }
            return;
        }

        if self.sdma_len == 0 {
            if (self.sdma_ctrl & 0x08) != 0 && self.sdma_reload_len > 0 {
                self.sdma_src = self.sdma_reload_src;
                self.sdma_len = self.sdma_reload_len;
            } else {
                self.sdma_ctrl &= !0x80;
                return;
            }
        }

        // Real WSC Sound DMA cannot read 8-bit Cart SRAM (`$10000..$1FFFF`).
        let src = self.sdma_src & 0x000F_FFFF;
        let byte = if (src >> 16) == 0x01 {
            0x00
        } else {
            self.peek8(src)
        };
        if to_hyper {
            self.apu.push_hyper_voice_byte(byte);
        } else {
            self.apu.write_ch2_voice_sample(byte);
        }

        if (self.sdma_ctrl & 0x40) != 0 {
            self.sdma_src = self.sdma_src.wrapping_sub(1) & 0x000F_FFFF;
        } else {
            self.sdma_src = self.sdma_src.wrapping_add(1) & 0x000F_FFFF;
        }
        self.sdma_len = self.sdma_len.saturating_sub(1);

        if self.sdma_len == 0 {
            if (self.sdma_ctrl & 0x08) != 0 && self.sdma_reload_len > 0 {
                self.sdma_src = self.sdma_reload_src;
                self.sdma_len = self.sdma_reload_len;
            } else {
                self.sdma_ctrl &= !0x80;
            }
        }
    }

    /// Executes Color General DMA (`$40..$48`) transferring `gdma_len` bytes (word-aligned) into IRAM.
    fn execute_gdma(&mut self) {
        if !self.model.is_color() {
            self.gdma_ctrl &= !0x80;
            return;
        }
        let len = self.gdma_len & !1;
        if len == 0 {
            self.gdma_ctrl &= !0x80;
            return;
        }
        // Real WSC GDMA immediately aborts if source lies in 8-bit Cart SRAM (`$10000..$1FFFF`).
        let initial_seg = (self.gdma_src >> 16) & 0x0F;
        if initial_seg == 0x01 {
            self.gdma_ctrl &= !0x80;
            return;
        }
        let dec = (self.gdma_ctrl & 0x40) != 0;
        let iram_limit = if self.iram_64k_unlocked() {
            0x10000usize
        } else {
            0x4000usize
        };
        let words = usize::from(len >> 1);
        let mut transferred_words = 0usize;
        for _ in 0..words {
            let src = self.gdma_src & 0x000F_FFFE;
            if ((src >> 16) & 0x0F) == 0x01 {
                break;
            }
            let dst = usize::from(self.gdma_dst & 0xFFFE);
            let lo = self.peek8(src);
            let hi = self.peek8((src + 1) & 0x000F_FFFF);
            if dst + 1 < iram_limit {
                self.iram[dst] = lo;
                self.iram[dst + 1] = hi;
                self.dirty_pages.mark_dirty(dst >> PAGE_SHIFT);
            }
            if dec {
                self.gdma_src = self.gdma_src.wrapping_sub(2) & 0x000F_FFFE;
                self.gdma_dst = self.gdma_dst.wrapping_sub(2) & 0xFFFE;
            } else {
                self.gdma_src = self.gdma_src.wrapping_add(2) & 0x000F_FFFE;
                self.gdma_dst = self.gdma_dst.wrapping_add(2) & 0xFFFE;
            }
            transferred_words += 1;
        }
        let transferred_bytes = (transferred_words * 2) as u16;
        self.gdma_len = len.saturating_sub(transferred_bytes);
        self.gdma_ctrl &= !0x80;
        if transferred_bytes > 0 {
            // Real WSC GDMA stalls `5 + 2 * words` (`5 + bytes`) on IRAM / 1-cycle ROM,
            // and `5 + 4 * words` (`5 + 2 * bytes`) on 3-cycle ROM (`$A0 bit 3 == 0`).
            let src_is_rom = initial_seg >= 2;
            let stall = if src_is_rom && (self.hw_flags & 0x08) == 0 {
                5u32.saturating_add(u32::from(transferred_bytes).saturating_mul(2))
            } else {
                5u32.saturating_add(u32::from(transferred_bytes))
            };
            self.pending_gdma_cycles = self.pending_gdma_cycles.saturating_add(stall);
            self.pending_smc_invalidate = true;
        }
    }

    /// Writes a byte directly into Internal RAM (marking its 4 KiB dirty page).
    #[inline(always)]
    pub fn write_iram_raw(&mut self, offset: usize, val: u8) {
        if offset < WS_COLOR_IRAM_BYTES {
            self.iram[offset] = val;
            self.dirty_pages.mark_dirty(offset >> PAGE_SHIFT);
        }
    }

    /// Applies one active RAM cheat entry (`WS_CHEAT_REGION_RAM = 0` or `WS_CHEAT_REGION_SRAM = 1`).
    pub fn apply_ram_cheat_entry(&mut self, entry: &CheatEntry) {
        let CheatKind::RamWrite {
            region_id,
            addr,
            value,
            width,
            compare,
        } = entry.kind
        else {
            return;
        };
        let nbytes: usize = match width {
            CheatWidth::U8 => 1,
            CheatWidth::U16 => 2,
            CheatWidth::U32 => 4,
        };
        let off = addr as usize;

        match region_id {
            WS_CHEAT_REGION_RAM => {
                let max_len = self.model.iram_bytes();
                if off + nbytes > max_len {
                    return;
                }
                if let Some(cmp) = compare {
                    let cur = match width {
                        CheatWidth::U8 => u32::from(self.iram[off]),
                        CheatWidth::U16 => {
                            u32::from(u16::from_le_bytes([self.iram[off], self.iram[off + 1]]))
                        }
                        CheatWidth::U32 => u32::from_le_bytes([
                            self.iram[off],
                            self.iram[off + 1],
                            self.iram[off + 2],
                            self.iram[off + 3],
                        ]),
                    };
                    if cur != cmp {
                        return;
                    }
                }
                let bytes = value.to_le_bytes();
                for (i, &b) in bytes.iter().take(nbytes).enumerate() {
                    self.write_iram_raw(off + i, b);
                }
            }
            WS_CHEAT_REGION_SRAM => {
                if off + nbytes > self.cart.sram.len() {
                    return;
                }
                if let Some(cmp) = compare {
                    let cur = match width {
                        CheatWidth::U8 => u32::from(self.cart.sram[off]),
                        CheatWidth::U16 => u32::from(u16::from_le_bytes([
                            self.cart.sram[off],
                            self.cart.sram[off + 1],
                        ])),
                        CheatWidth::U32 => u32::from_le_bytes([
                            self.cart.sram[off],
                            self.cart.sram[off + 1],
                            self.cart.sram[off + 2],
                            self.cart.sram[off + 3],
                        ]),
                    };
                    if cur != cmp {
                        return;
                    }
                }
                let bytes = value.to_le_bytes();
                for (i, &b) in bytes.iter().take(nbytes).enumerate() {
                    self.cart.write_sram_direct(off + i, b);
                }
            }
            _ => {}
        }
    }

    pub fn save_soc_state(&self) -> WsSocSaveState {
        WsSocSaveState {
            sys_ctrl2: self.sys_ctrl2,
            hw_flags: self.hw_flags,
            gdma_src: self.gdma_src,
            gdma_dst: self.gdma_dst,
            gdma_len: self.gdma_len,
            gdma_ctrl: self.gdma_ctrl,
            sdma_src: self.sdma_src,
            sdma_len: self.sdma_len,
            sdma_reload_src: self.sdma_reload_src,
            sdma_reload_len: self.sdma_reload_len,
            sdma_ctrl: self.sdma_ctrl,
            sdma_div_cnt: self.sdma_div_cnt,
            timer_ctrl: self.timer_ctrl,
            hbl_timer_freq: self.hbl_timer_freq,
            vbl_timer_freq: self.vbl_timer_freq,
            hbl_timer_cnt: self.hbl_timer_cnt,
            vbl_timer_cnt: self.vbl_timer_cnt,
            int_base: self.int_base,
            int_enable: self.int_enable,
            int_status: self.int_status,
            int_nmi_ctrl: self.int_nmi_ctrl,
            nmi_pending_latch: self.nmi_pending_latch,
            ser_data: self.ser_data,
            ser_status: self.ser_status,
            keypad_sel: self.keypad_sel,
            buttons_eff: self.buttons_eff,
            audio_cycle_accum: self.audio_cycle_accum,
            ieeprom: self.ieeprom.save_state(),
        }
    }

    pub fn load_soc_state(&mut self, st: &WsSocSaveState) {
        self.sys_ctrl2 = st.sys_ctrl2;
        self.hw_flags = st.hw_flags;
        self.gdma_src = st.gdma_src;
        self.gdma_dst = st.gdma_dst;
        self.gdma_len = st.gdma_len;
        self.gdma_ctrl = st.gdma_ctrl;
        self.pending_gdma_cycles = 0;
        self.pending_smc_invalidate = false;
        self.sdma_src = st.sdma_src;
        self.sdma_len = st.sdma_len;
        self.sdma_reload_src = st.sdma_reload_src;
        self.sdma_reload_len = st.sdma_reload_len;
        self.sdma_ctrl = st.sdma_ctrl;
        self.sdma_div_cnt = st.sdma_div_cnt;
        self.timer_ctrl = st.timer_ctrl;
        self.hbl_timer_freq = st.hbl_timer_freq;
        self.vbl_timer_freq = st.vbl_timer_freq;
        self.hbl_timer_cnt = st.hbl_timer_cnt;
        self.vbl_timer_cnt = st.vbl_timer_cnt;
        self.int_base = st.int_base;
        self.int_enable = st.int_enable;
        self.int_status = st.int_status;
        self.int_nmi_ctrl = st.int_nmi_ctrl;
        self.nmi_pending_latch = st.nmi_pending_latch;
        self.ser_data = st.ser_data;
        self.ser_status = st.ser_status;
        self.keypad_sel = st.keypad_sel;
        self.buttons_eff = st.buttons_eff;
        self.audio_cycle_accum = st.audio_cycle_accum;
        self.ieeprom.load_state(&st.ieeprom);
    }
}

impl X86Bus for WsBus {
    #[inline]
    fn peek8(&self, phys_addr: u32) -> u8 {
        let addr = phys_addr & 0x000F_FFFF;
        let seg_nibble = (addr >> 16) as u8;
        match seg_nibble {
            0x0 => {
                let off = (addr & 0xFFFF) as usize;
                if off < 0x4000 || self.iram_64k_unlocked() {
                    self.iram[off]
                } else {
                    0x90
                }
            }
            0x1 => self.cart.read_sram(addr as u16),
            0x2 => self.cart.read_rom_bank0(addr as u16),
            0x3 => self.cart.read_rom_bank1(addr as u16),
            _ => {
                // Mirror active BYO Boot ROM across all of segment 0xF (`$F0000..$FFFFF`).
                if seg_nibble == 0x0F && self.boot_rom_active() {
                    if let Some(boot) = self.boot_rom.as_deref() {
                        if !boot.is_empty() {
                            return boot[(addr as usize) & (boot.len() - 1)];
                        }
                    }
                }
                self.cart.read_rom_linear(addr)
            }
        }
    }

    #[inline]
    fn read8(&mut self, phys_addr: u32) -> u8 {
        let val = self.peek8(phys_addr);
        if self.track_mem_access {
            self.step_mem_accesses
                .push((0, phys_addr & 0x000F_FFFF, u32::from(val), false));
        }
        val
    }

    #[inline]
    fn write8(&mut self, phys_addr: u32, val: u8) {
        let addr = phys_addr & 0x000F_FFFF;
        if self.track_mem_access {
            self.step_mem_accesses.push((0, addr, u32::from(val), true));
        }
        match (addr >> 16) as u8 {
            0x0 => {
                let off = (addr & 0xFFFF) as usize;
                if off < 0x4000 || self.iram_64k_unlocked() {
                    self.iram[off] = val;
                    self.dirty_pages.mark_dirty(off >> PAGE_SHIFT);
                }
            }
            0x1 => self.cart.write_sram(addr as u16, val),
            _ => {} // ROM space is read-only
        }
    }

    fn io_read8(&mut self, port: u16) -> u8 {
        let p = (port & 0xFF) as u8;
        let is_color = self.model.is_color();
        match p {
            0x00..=0x3F => self.ppu.io_read8(p, is_color),
            0x40 if is_color => self.gdma_src as u8,
            0x41 if is_color => (self.gdma_src >> 8) as u8,
            0x42 if is_color => ((self.gdma_src >> 16) & 0x0F) as u8,
            0x43 if is_color => 0x00,
            0x44 if is_color => self.gdma_dst as u8,
            0x45 if is_color => (self.gdma_dst >> 8) as u8,
            0x46 if is_color => self.gdma_len as u8,
            0x47 if is_color => (self.gdma_len >> 8) as u8,
            0x48 if is_color => self.gdma_ctrl,
            0x4A if is_color => self.sdma_src as u8,
            0x4B if is_color => (self.sdma_src >> 8) as u8,
            0x4C if is_color => ((self.sdma_src >> 16) & 0x0F) as u8,
            0x4D if is_color => 0x00,
            0x4E if is_color => self.sdma_len as u8,
            0x4F if is_color => (self.sdma_len >> 8) as u8,
            0x50 if is_color => ((self.sdma_len >> 16) & 0x0F) as u8,
            0x51 if is_color => 0x00,
            0x52 if is_color => self.sdma_ctrl,
            0x60 => {
                if is_color {
                    self.sys_ctrl2
                } else {
                    0x00
                }
            }
            0x64..=0x6B if is_color => self.apu.io_read8(p, true),
            0x80..=0x95 => self.apu.io_read8(p, is_color),
            0xA0 => self.hw_flags,
            0xA2 => self.timer_ctrl,
            0xA4 => self.hbl_timer_freq as u8,
            0xA5 => (self.hbl_timer_freq >> 8) as u8,
            0xA6 => self.vbl_timer_freq as u8,
            0xA7 => (self.vbl_timer_freq >> 8) as u8,
            0xA8 => self.hbl_timer_cnt as u8,
            0xA9 => (self.hbl_timer_cnt >> 8) as u8,
            0xAA => self.vbl_timer_cnt as u8,
            0xAB => (self.vbl_timer_cnt >> 8) as u8,
            0xB0 => self.int_base,
            0xB1 => {
                // Reading RX data clears RX ready bit (de-asserting level-triggered SERIAL_RX).
                self.ser_status &= !0x01;
                self.ser_data
            }
            0xB2 => self.int_enable,
            0xB3 => self.ser_status,
            0xB4 => self.effective_int_status(),
            0xB5 => self.read_keypad(),
            0xB6 => 0x00,
            0xB7 => self.int_nmi_ctrl,
            0xBA => self.ieeprom.read_data_lo(),
            0xBB => self.ieeprom.read_data_hi(),
            0xBC => self.ieeprom.read_cmd_lo(),
            0xBD => self.ieeprom.read_cmd_hi(),
            0xBE => self.ieeprom.read_status(),
            0xBF => 0x00,
            0xC0..=0xD5 => self.cart.io_read8(p),
            _ => 0x90,
        }
    }

    fn io_write8(&mut self, port: u16, val: u8) {
        let p = (port & 0xFF) as u8;
        let is_color = self.model.is_color();
        match p {
            0x00..=0x3F => self.ppu.io_write8(p, val, is_color),
            0x40 if is_color => {
                self.gdma_src = (self.gdma_src & 0x000F_FF00) | u32::from(val & 0xFE);
            }
            0x41 if is_color => {
                self.gdma_src = (self.gdma_src & 0x000F_00FE) | (u32::from(val) << 8);
            }
            0x42 if is_color => {
                self.gdma_src = (self.gdma_src & 0x0000_FFFE) | (u32::from(val & 0x0F) << 16);
            }
            0x43 if is_color => {}
            0x44 if is_color => {
                self.gdma_dst = (self.gdma_dst & 0xFF00) | u16::from(val & 0xFE);
            }
            0x45 if is_color => {
                self.gdma_dst = (self.gdma_dst & 0x00FE) | (u16::from(val) << 8);
            }
            0x46 if is_color => {
                self.gdma_len = (self.gdma_len & 0xFF00) | u16::from(val & 0xFE);
            }
            0x47 if is_color => {
                self.gdma_len = (self.gdma_len & 0x00FE) | (u16::from(val) << 8);
            }
            0x48 if is_color => {
                self.gdma_ctrl = val & 0xC0;
                if (val & 0x80) != 0 {
                    self.execute_gdma();
                }
            }
            0x4A if is_color => {
                self.sdma_src = (self.sdma_src & 0x000F_FF00) | u32::from(val);
                self.sdma_reload_src = self.sdma_src;
            }
            0x4B if is_color => {
                self.sdma_src = (self.sdma_src & 0x000F_00FF) | (u32::from(val) << 8);
                self.sdma_reload_src = self.sdma_src;
            }
            0x4C if is_color => {
                self.sdma_src = (self.sdma_src & 0x0000_FFFF) | (u32::from(val & 0x0F) << 16);
                self.sdma_reload_src = self.sdma_src;
            }
            0x4D if is_color => {}
            0x4E if is_color => {
                self.sdma_len = (self.sdma_len & 0x000F_FF00) | u32::from(val);
                self.sdma_reload_len = self.sdma_len;
            }
            0x4F if is_color => {
                self.sdma_len = (self.sdma_len & 0x000F_00FF) | (u32::from(val) << 8);
                self.sdma_reload_len = self.sdma_len;
            }
            0x50 if is_color => {
                self.sdma_len = (self.sdma_len & 0x0000_FFFF) | (u32::from(val & 0x0F) << 16);
                self.sdma_reload_len = self.sdma_len;
            }
            0x51 if is_color => {}
            0x52 if is_color => {
                let was_en = (self.sdma_ctrl & 0x80) != 0;
                self.sdma_ctrl = val & 0xDF;
                if !was_en && (val & 0x80) != 0 {
                    self.sdma_div_cnt = 1;
                }
            }
            0x60 if is_color => {
                self.sys_ctrl2 = val & 0xE0;
            }
            0x64..=0x6B if is_color => self.apu.io_write8(p, val, true),
            0x80..=0x95 => self.apu.io_write8(p, val, is_color),
            0xA0 => {
                // Bit 0 (boot ROM lockout) is write-once `0 -> 1` (sticky until reset).
                // Bit 1 (Color silicon) and Bit 7 (self-test) are read-only hardware flags.
                let was_boot = self.boot_rom_active();
                let locked = (self.hw_flags & 0x01) | (val & 0x01);
                let ro_bits = self.hw_flags & 0x82;
                self.hw_flags = ro_bits | locked | (val & 0x0C);
                if was_boot && !self.boot_rom_active() {
                    // Boot ROM just locked out -> cartridge now visible at `$FE000..$FFFFF`.
                    self.pending_smc_invalidate = true;
                }
            }
            0xA2 => {
                let prev = self.timer_ctrl;
                self.timer_ctrl = val & 0x0F;
                if (prev & 0x01) == 0 && (val & 0x01) != 0 && self.hbl_timer_cnt == 0 {
                    self.hbl_timer_cnt = self.hbl_timer_freq;
                }
                if (prev & 0x04) == 0 && (val & 0x04) != 0 && self.vbl_timer_cnt == 0 {
                    self.vbl_timer_cnt = self.vbl_timer_freq;
                }
            }
            0xA4 => {
                self.hbl_timer_freq = (self.hbl_timer_freq & 0xFF00) | u16::from(val);
                self.hbl_timer_cnt = self.hbl_timer_freq;
            }
            0xA5 => {
                self.hbl_timer_freq = (self.hbl_timer_freq & 0x00FF) | (u16::from(val) << 8);
                self.hbl_timer_cnt = self.hbl_timer_freq;
            }
            0xA6 => {
                self.vbl_timer_freq = (self.vbl_timer_freq & 0xFF00) | u16::from(val);
                self.vbl_timer_cnt = self.vbl_timer_freq;
            }
            0xA7 => {
                self.vbl_timer_freq = (self.vbl_timer_freq & 0x00FF) | (u16::from(val) << 8);
                self.vbl_timer_cnt = self.vbl_timer_freq;
            }
            0xB0 => self.int_base = val & 0xF8,
            0xB1 => {
                self.ser_data = val;
                if self.serial_log.len() < 4096 {
                    self.serial_log.push(val);
                }
                if (self.ser_status & 0x80) != 0 {
                    // Loopback stub: marks RX ready & TX empty (level-triggered IRQs derive live).
                    self.ser_status |= 0x05;
                }
            }
            0xB2 => self.int_enable = val,
            0xB3 => {
                // Preserve TX-empty bit 2 (`0x04`) and RX-ready bit 0 unless cleared via overrun bit 5
                let rx_ready = if (val & 0x20) != 0 {
                    0
                } else {
                    self.ser_status & 0x01
                };
                self.ser_status = (val & 0xC0) | 0x04 | rx_ready;
            }
            0xB5 => self.keypad_sel = val & 0x70,
            // `$B6` only acknowledges edge-triggered IRQ bits (`0xF2`), never level-triggered sources (`0x0D`).
            0xB6 => self.int_status &= !(val & irq_bit::EDGE_MASK),
            0xB7 => self.int_nmi_ctrl = val & 0x10,
            0xBA => self.ieeprom.write_data_lo(val),
            0xBB => self.ieeprom.write_data_hi(val),
            0xBC => self.ieeprom.write_cmd_lo(val),
            0xBD => self.ieeprom.write_cmd_hi(val),
            0xBE => self.ieeprom.write_ctrl(val),
            0xBF => {}
            0xC0..=0xD5 => {
                let prev_banks = (
                    self.cart.rom_bank_linear,
                    self.cart.sram_bank,
                    self.cart.rom_bank0,
                    self.cart.rom_bank1,
                    self.cart.flash_ctrl,
                );
                self.cart.io_write8(p, val);
                if (
                    self.cart.rom_bank_linear,
                    self.cart.sram_bank,
                    self.cart.rom_bank0,
                    self.cart.rom_bank1,
                    self.cart.flash_ctrl,
                ) != prev_banks
                {
                    // Bank or self-flash switch may remap executable code pages in `$10000..$FFFFF`.
                    self.pending_smc_invalidate = true;
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn irq_ack(&mut self) -> Option<u8> {
        let active = self.effective_int_status() & self.int_enable;
        if active == 0 {
            return None;
        }
        // Highest bit index (7 = HBL Timer .. 0 = Serial TX) has highest priority.
        let irq = 7u8 - (active.leading_zeros() as u8);
        Some((self.int_base & 0xF8) | irq)
    }

    #[inline]
    fn nmi_pending(&mut self) -> bool {
        if self.nmi_pending_latch && (self.int_nmi_ctrl & 0x10) != 0 {
            self.nmi_pending_latch = false;
            true
        } else {
            false
        }
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.pending_smc_invalidate || self.pending_gdma_cycles > 0
    }
}
