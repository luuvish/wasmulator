// SPDX-License-Identifier: MIT
//! Complete clean-room GBA System Bus (`GbaBus`) implementing [`wasmulator_cpu_arm::BusArm`]:
//! - `16 KiB` BIOS (clean-room HLE vector image or optional BYO `gba-bios`, with exact
//!   protected read-latch behavior when `PC >= 0x4000`)
//! - `256 KiB` EWRAM (16-bit bus) + `32 KiB` IWRAM (32-bit zero-wait) with `4 KiB` Fastmem
//!   [`FastmemPageTable`] + [`DirtyPageBitset`] (72 RAM pages + CoW ROM cheats + O(1) SMC)
//! - Exact `WAITCNT` sequential/non-sequential waitstates, Game Pak prefetch buffer, and
//!   prefetch open-bus latch
//! - 4 DMA channels (`DMA0`–`DMA3`: Immediate, VBlank, HBlank, Direct Sound FIFO & Video Capture
//!   special triggers, plus EEPROM DMA3 routing)
//! - 4 cascading 16-bit Timers (`TM0`–`TM3`) with prescalers (`1/64/256/1024`) and Direct Sound
//!   FIFO overflow clocking
//! - Keypad (`KEYINPUT` / `KEYCNT` OR/AND IRQ), `IE`/`IF`/`IME`/`HALTCNT`/`POSTFLG`, and SIO stub.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, CheatEntry, InputFrame};
use wasmulator_cpu_arm::{cpsr, BusArm};
use wasmulator_runtime_common::{FastmemPageTable, PAGE_SHIFT, PAGE_SIZE};

use crate::audio::GbaAudio;
use crate::cartridge::GbaCartridge;
use crate::hle_bios::{
    execute_gba_hle_swi, hle_bios_word, GbaHleMemory, GbaSwiOutcome, BIOS_LATCH_POST_BOOT,
    BIOS_LATCH_POST_SWI, GBA_BIOS_BYTES,
};
use crate::ppu::GbaPpu;
use crate::profile::GBA_CYCLES_PER_DOT;

/// EWRAM size (`256 KiB`, `0x0200_0000..0x0203_FFFF`).
pub const EWRAM_BYTES: usize = 256 * 1024;
/// IWRAM size (`32 KiB`, `0x0300_0000..0x0300_7FFF`).
pub const IWRAM_BYTES: usize = 32 * 1024;
/// Number of 4 KiB pages covering EWRAM (`64`).
pub const EWRAM_PAGES: usize = EWRAM_BYTES >> PAGE_SHIFT;
/// Number of 4 KiB pages covering IWRAM (`8`).
pub const IWRAM_PAGES: usize = IWRAM_BYTES >> PAGE_SHIFT;
/// Total tracked RAM dirty pages (`64 + 8 = 72` pages -> 2 `u64` words).
pub const TOTAL_RAM_PAGES: usize = EWRAM_PAGES + IWRAM_PAGES;
/// Virtual ROM 4 KiB pages (`32 MiB / 4 KiB = 8192`) for CoW ROM cheats.
const ROM_VIRTUAL_PAGES: usize = (32 * 1024 * 1024) >> PAGE_SHIFT;

/// GBA hardware interrupt flag bit masks (`IE` `0x0400_0200` / `IF` `0x0400_0202`).
pub mod irq_bits {
    pub const VBLANK: u16 = 1 << 0;
    pub const HBLANK: u16 = 1 << 1;
    pub const VCOUNT: u16 = 1 << 2;
    pub const TIMER0: u16 = 1 << 3;
    pub const TIMER1: u16 = 1 << 4;
    pub const TIMER2: u16 = 1 << 5;
    pub const TIMER3: u16 = 1 << 6;
    pub const SERIAL: u16 = 1 << 7;
    pub const DMA0: u16 = 1 << 8;
    pub const DMA1: u16 = 1 << 9;
    pub const DMA2: u16 = 1 << 10;
    pub const DMA3: u16 = 1 << 11;
    pub const KEYPAD: u16 = 1 << 12;
    pub const GAMEPAK: u16 = 1 << 13;
}

/// Hardware state for one GBA DMA channel (`DMA0`..`DMA3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GbaDmaChannel {
    pub sad: u32,
    pub dad: u32,
    pub count: u16,
    pub cnt: u16,
    pub cur_src: u32,
    pub cur_dst: u32,
    pub cur_len: u32,
}

impl GbaDmaChannel {
    #[inline]
    pub const fn enabled(&self) -> bool {
        (self.cnt & (1 << 15)) != 0
    }

    #[inline]
    pub const fn irq_enabled(&self) -> bool {
        (self.cnt & (1 << 14)) != 0
    }

    /// Start timing (`0`=Immediate, `1`=VBlank, `2`=HBlank, `3`=Special).
    #[inline]
    pub const fn timing(&self) -> u8 {
        ((self.cnt >> 12) & 3) as u8
    }

    #[inline]
    pub const fn word32(&self) -> bool {
        (self.cnt & (1 << 10)) != 0
    }

    #[inline]
    pub const fn repeat(&self) -> bool {
        (self.cnt & (1 << 9)) != 0
    }

    #[inline]
    pub const fn src_ctrl(&self) -> u8 {
        ((self.cnt >> 7) & 3) as u8
    }

    #[inline]
    pub const fn dst_ctrl(&self) -> u8 {
        ((self.cnt >> 5) & 3) as u8
    }
}

/// Hardware state for one GBA 16-bit cascading timer (`TM0`..`TM3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GbaTimer {
    pub reload: u16,
    pub counter: u16,
    pub cnt: u16,
    pub sub_cycles: u32,
}

impl GbaTimer {
    #[inline]
    pub const fn enabled(&self) -> bool {
        (self.cnt & (1 << 7)) != 0
    }

    #[inline]
    pub const fn irq_enabled(&self) -> bool {
        (self.cnt & (1 << 6)) != 0
    }

    #[inline]
    pub const fn cascade(&self) -> bool {
        (self.cnt & (1 << 2)) != 0
    }

    #[inline]
    pub const fn prescaler_shift(&self) -> u32 {
        match self.cnt & 3 {
            0 => 0,  // /1
            1 => 6,  // /64
            2 => 8,  // /256
            _ => 10, // /1024
        }
    }

    #[inline]
    pub fn write_cnt(&mut self, val: u16, ch: usize) {
        let was_on = self.enabled();
        let mask = if ch == 0 { 0x00C3 } else { 0x00C7 };
        self.cnt = val & mask;
        if !was_on && self.enabled() {
            self.counter = self.reload;
            self.sub_cycles = 0;
        }
    }

    /// Exact CPU cycles until next overflow if enabled and non-cascading.
    #[inline]
    pub fn cycles_until_overflow(&self) -> Option<u32> {
        if !self.enabled() || self.cascade() {
            return None;
        }
        let shift = self.prescaler_shift();
        let period = 1u32 << shift;
        let ticks_left = 0x1_0000u32 - u32::from(self.counter);
        let total = ticks_left
            .saturating_mul(period)
            .saturating_sub(self.sub_cycles);
        Some(total.max(1))
    }

    #[inline]
    fn apply_ticks(&mut self, mut ticks: u32) -> u32 {
        if ticks == 0 {
            return 0;
        }
        let mut overflows = 0u32;
        let first_to_ovf = 0x1_0000u32 - u32::from(self.counter);
        if ticks < first_to_ovf {
            self.counter = self.counter.wrapping_add(ticks as u16);
            return 0;
        }
        ticks -= first_to_ovf;
        overflows += 1;
        let period = (0x1_0000u32 - u32::from(self.reload)).max(1);
        let extra = ticks / period;
        overflows += extra;
        let rem = ticks % period;
        self.counter = self.reload.wrapping_add(rem as u16);
        overflows
    }
}

/// Clean-room GBA SIO / Multiplayer / JOY Bus stub (`0x0400_0120..=0x0400_015A`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GbaSioStub {
    pub siodata32: u32,
    pub siomulti: [u16; 4],
    pub siocnt: u16,
    pub siomlt_send: u16,
    pub rcnt: u16,
    pub joycnt: u16,
    pub joy_recv: u32,
    pub joy_trans: u32,
    pub joystat: u16,
}

impl Default for GbaSioStub {
    fn default() -> Self {
        Self {
            siodata32: 0xFFFF_FFFF,
            siomulti: [0xFFFF; 4],
            siocnt: 0,
            siomlt_send: 0,
            rcnt: 0x8000,
            joycnt: 0,
            joy_recv: 0,
            joy_trans: 0,
            joystat: 0,
        }
    }
}

/// Serializable bus controller & register snapshot for deterministic `WMLT` SaveStates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GbaBusStateSnapshot {
    pub dmas: [GbaDmaChannel; 4],
    pub dma_latch: u32,
    pub timers: [GbaTimer; 4],
    pub sio: GbaSioStub,
    pub keycnt: u16,
    pub key_irq_prev_cond: bool,
    pub ie: u16,
    pub if_reg: u16,
    pub ime: u16,
    pub waitcnt: u16,
    pub postflg: u8,
    pub haltcnt: u8,
    pub memcnt_800: u32,
    pub bios_read_latch: u32,
    pub pc_shadow: u32,
    pub thumb_shadow: bool,
    pub last_rom_addr: u32,
    pub prefetch_head: u32,
    pub prefetch_count: u8,
    pub intr_wait_mask: u16,
    pub halt_req: bool,
    pub soft_reset_req: bool,
    pub pending_dma_cycles: u32,
}

/// Complete GBA System Bus owning EWRAM, IWRAM, PPU, Audio, Cartridge, BIOS, DMAs, Timers,
/// Interrupt Controller, Keypad, SIO, Waitstates, Prefetch, Fastmem & Dirty-Page bitset.
pub struct GbaBus {
    pub ewram: Vec<u8>,
    pub iwram: Vec<u8>,
    pub ppu: GbaPpu,
    pub audio: GbaAudio,
    pub cart: Option<GbaCartridge>,
    pub byo_bios: Option<Vec<u8>>,
    pub fastmem: FastmemPageTable,

    pub dmas: [GbaDmaChannel; 4],
    pub dma_latch: u32,
    pub timers: [GbaTimer; 4],
    pub sio: GbaSioStub,

    pub keyinput: u16,
    pub keycnt: u16,
    pub key_irq_prev_cond: bool,

    pub ie: u16,
    pub if_reg: u16,
    pub ime: u16,
    pub waitcnt: u16,
    pub postflg: u8,
    pub haltcnt: u8,
    pub memcnt_800: u32,

    // Precomputed `WAITCNT` lookup tables
    rom_n16: [u32; 3],
    rom_s16: [u32; 3],
    sram_wait: u32,
    prefetch_enabled: bool,
    last_rom_addr: u32,
    prefetch_head: u32,
    prefetch_count: u8,

    // Protected BIOS read latch & CPU shadow PC for open-bus + BIOS protection
    pub bios_read_latch: u32,
    pub pc_shadow: u32,
    pub thumb_shadow: bool,

    // Scanline timing state (synchronized by `GbaMachine`)
    pub scanline: u16,
    pub line_cycle: u32,
    pub in_hblank: bool,
    pub frame_complete: bool,
    pub total_cycles: u64,

    // HLE / Scheduler flags
    pub intr_wait_mask: u16,
    pub halt_req: bool,
    pub soft_reset_req: bool,
    pub pending_dma_cycles: u32,
    /// Runtime shadow of the `irq_line` last pushed into `Arm7Tdmi` (not serialized in
    /// SaveState; synced in `sync_interrupts_and_halt()` and reset in `reset()`/`restore_state()`).
    /// Enables `should_yield()` to exit `step_block` immediately whenever `IME`/`IE`/`IF` writes
    /// flip `irq_asserted()`, preventing stale-IRQ re-entry inside nested-IRQ handlers.
    pub irq_line_shadow: bool,

    // O(1) SMC invalidation bitsets (`64` EWRAM pages + `8` IWRAM pages)
    pub smc_ewram_mask: u64,
    pub smc_iwram_mask: u8,
    pub smc_full_flush: bool,

    // Accumulated native `32,768 Hz` stereo audio samples drained at frame end
    pub audio_samples: Vec<f32>,

    // Tier-2 debug memory watchpoint hook (zero overhead when `false`)
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u32, u8, bool)>,
}

impl Default for GbaBus {
    fn default() -> Self {
        Self::new()
    }
}

impl GbaBus {
    /// Constructs a fresh GBA bus in deterministic reset state.
    pub fn new() -> Self {
        let mut bus = Self {
            ewram: vec![0u8; EWRAM_BYTES],
            iwram: vec![0u8; IWRAM_BYTES],
            ppu: GbaPpu::new(),
            audio: GbaAudio::new(),
            cart: None,
            byo_bios: None,
            fastmem: FastmemPageTable::new(ROM_VIRTUAL_PAGES, TOTAL_RAM_PAGES),
            dmas: [GbaDmaChannel::default(); 4],
            dma_latch: 0,
            timers: [GbaTimer::default(); 4],
            sio: GbaSioStub::default(),
            keyinput: 0x03FF,
            keycnt: 0,
            key_irq_prev_cond: false,
            ie: 0,
            if_reg: 0,
            ime: 0,
            waitcnt: 0,
            postflg: 1,
            haltcnt: 0,
            memcnt_800: 0x0D00_0020,
            rom_n16: [5, 5, 5],
            rom_s16: [3, 5, 9],
            sram_wait: 5,
            prefetch_enabled: false,
            last_rom_addr: u32::MAX,
            prefetch_head: u32::MAX,
            prefetch_count: 0,
            bios_read_latch: BIOS_LATCH_POST_BOOT,
            pc_shadow: 0x0800_0000,
            thumb_shadow: false,
            scanline: 0,
            line_cycle: 0,
            in_hblank: false,
            frame_complete: false,
            total_cycles: 0,
            intr_wait_mask: 0,
            halt_req: false,
            soft_reset_req: false,
            pending_dma_cycles: 0,
            irq_line_shadow: false,
            smc_ewram_mask: 0,
            smc_iwram_mask: 0,
            smc_full_flush: false,
            audio_samples: Vec::with_capacity(2048),
            track_mem_access: false,
            last_mem_access: None,
        };
        bus.rebuild_waitstate_tables();
        bus
    }

    /// Hard or soft resets bus state (retaining mounted cartridge and optional BYO BIOS).
    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.ewram.fill(0);
            self.iwram.fill(0);
            self.total_cycles = 0;
        }
        self.ppu.reset(hard);
        self.audio.reset();
        self.dmas = [GbaDmaChannel::default(); 4];
        self.dma_latch = 0;
        self.timers = [GbaTimer::default(); 4];
        self.sio = GbaSioStub::default();
        self.keyinput = 0x03FF;
        self.keycnt = 0;
        self.key_irq_prev_cond = false;
        self.ie = 0;
        self.if_reg = 0;
        self.ime = 0;
        self.waitcnt = 0;
        self.postflg = 1;
        self.haltcnt = 0;
        self.memcnt_800 = 0x0D00_0020;
        self.rebuild_waitstate_tables();
        self.last_rom_addr = u32::MAX;
        self.prefetch_head = u32::MAX;
        self.prefetch_count = 0;
        self.bios_read_latch = BIOS_LATCH_POST_BOOT;
        self.pc_shadow = 0x0800_0000;
        self.thumb_shadow = false;
        self.scanline = 0;
        self.line_cycle = 0;
        self.in_hblank = false;
        self.frame_complete = false;
        self.intr_wait_mask = 0;
        self.halt_req = false;
        self.soft_reset_req = false;
        self.pending_dma_cycles = 0;
        self.irq_line_shadow = false;
        self.smc_ewram_mask = 0;
        self.smc_iwram_mask = 0;
        self.smc_full_flush = true;
        self.audio_samples.clear();
        self.refresh_rom_fastmem();
        self.fastmem.dirty_bitset_mut().mark_all_dirty();
    }

    /// Rebuilds the 4 KiB ROM Fastmem page table (used for zero-hot-loop-cost CoW ROM cheats).
    pub fn refresh_rom_fastmem(&mut self) {
        self.fastmem.clear_rom_cheats();
        let rom_len = self.cart.as_ref().map_or(0, |c| c.rom().len());
        let mapped_pages = rom_len.div_ceil(PAGE_SIZE).min(ROM_VIRTUAL_PAGES);
        for p in 0..mapped_pages {
            self.fastmem.map_rom_page(p, p * PAGE_SIZE);
        }
        for p in mapped_pages..ROM_VIRTUAL_PAGES {
            self.fastmem.unmap_page(p);
        }
    }

    /// Applies Copy-on-Write ROM compare-replace cheats without mutating cartridge ROM bytes.
    pub fn apply_rom_cheats(&mut self, entries: &[CheatEntry]) {
        let Some(cart) = self.cart.as_ref() else {
            self.fastmem.clear_rom_cheats();
            return;
        };
        let normalized: Vec<CheatEntry> = entries
            .iter()
            .filter_map(|e| match e.kind {
                wasmulator_core_api::CheatKind::RomCompareReplace {
                    addr,
                    value,
                    compare,
                } if e.enabled => {
                    let rom_off = addr & 0x01FF_FFFF;
                    Some(CheatEntry {
                        id: e.id,
                        name: e.name.clone(),
                        raw_code: e.raw_code.clone(),
                        enabled: true,
                        kind: wasmulator_core_api::CheatKind::RomCompareReplace {
                            addr: rom_off,
                            value,
                            compare,
                        },
                    })
                }
                _ => None,
            })
            .collect();
        self.fastmem.apply_rom_cheats(cart.rom(), &normalized);
        self.smc_full_flush = true;
    }

    /// Updates `KEYINPUT` from the host 128-byte [`InputFrame`] and checks `KEYCNT` keypad IRQ.
    pub fn update_input(&mut self, input: &InputFrame) {
        let mut mask: u16 = 0x03FF; // Active-low (`0` = pressed)
        if input.button_pressed(0, button_bits::A) {
            mask &= !(1 << 0);
        }
        if input.button_pressed(0, button_bits::B) {
            mask &= !(1 << 1);
        }
        if input.button_pressed(0, button_bits::SELECT) {
            mask &= !(1 << 2);
        }
        if input.button_pressed(0, button_bits::START) {
            mask &= !(1 << 3);
        }
        if input.button_pressed(0, button_bits::RIGHT) {
            mask &= !(1 << 4);
        }
        if input.button_pressed(0, button_bits::LEFT) {
            mask &= !(1 << 5);
        }
        if input.button_pressed(0, button_bits::UP) {
            mask &= !(1 << 6);
        }
        if input.button_pressed(0, button_bits::DOWN) {
            mask &= !(1 << 7);
        }
        if input.button_pressed(0, button_bits::R) {
            mask &= !(1 << 8);
        }
        if input.button_pressed(0, button_bits::L) {
            mask &= !(1 << 9);
        }
        self.keyinput = mask;
        self.check_keypad_irq();
    }

    #[inline]
    fn check_keypad_irq(&mut self) {
        let enabled = (self.keycnt & (1 << 14)) != 0;
        let selected = self.keycnt & 0x03FF;
        let pressed = (!self.keyinput) & 0x03FF;
        let cond = if !enabled || selected == 0 {
            false
        } else if (self.keycnt & (1 << 15)) != 0 {
            // Logical AND: all selected keys pressed
            (pressed & selected) == selected
        } else {
            // Logical OR: any selected key pressed
            (pressed & selected) != 0
        };
        if cond && !self.key_irq_prev_cond {
            self.if_reg |= irq_bits::KEYPAD;
        }
        self.key_irq_prev_cond = cond;
    }

    /// True whenever any enabled interrupt is pending (`(IE & IF) != 0`) — wakes CPU from Halt!
    #[inline(always)]
    pub const fn irq_pending(&self) -> bool {
        (self.ie & self.if_reg) != 0
    }

    /// True whenever hardware IRQ line is asserted to ARM7TDMI (`IME.0 && (IE & IF) != 0`).
    #[inline(always)]
    pub const fn irq_asserted(&self) -> bool {
        (self.ime & 1) != 0 && (self.ie & self.if_reg) != 0
    }

    /// Current horizontal dot (`0..308`).
    #[inline]
    pub const fn current_dot(&self) -> u16 {
        (self.line_cycle / GBA_CYCLES_PER_DOT) as u16
    }

    #[inline(always)]
    pub fn mark_ewram_dirty(&mut self, page_idx: usize) {
        let p = page_idx & (EWRAM_PAGES - 1);
        self.fastmem.dirty_bitset_mut().mark_dirty(p);
        self.smc_ewram_mask |= 1u64 << p;
    }

    #[inline(always)]
    pub fn mark_iwram_dirty(&mut self, page_idx: usize) {
        let p = page_idx & (IWRAM_PAGES - 1);
        self.fastmem.dirty_bitset_mut().mark_dirty(EWRAM_PAGES + p);
        self.smc_iwram_mask |= 1u8 << p;
    }

    /// Reads 16-bit `BIOS_INTR_CHECK` at `0x0300_7FF8`.
    #[inline]
    pub fn read_bios_intr_check(&self) -> u16 {
        u16::from_le_bytes([self.iwram[0x7FF8], self.iwram[0x7FF9]])
    }

    /// Writes 16-bit `BIOS_INTR_CHECK` at `0x0300_7FF8`.
    #[inline]
    pub fn write_bios_intr_check(&mut self, val: u16) {
        let le = val.to_le_bytes();
        self.iwram[0x7FF8] = le[0];
        self.iwram[0x7FF9] = le[1];
        self.mark_iwram_dirty(0x7FF8 >> PAGE_SHIFT);
    }

    /// Reads 32-bit user IRQ handler pointer at `0x0300_7FFC`.
    #[inline]
    pub fn read_user_irq_handler(&self) -> u32 {
        u32::from_le_bytes([
            self.iwram[0x7FFC],
            self.iwram[0x7FFD],
            self.iwram[0x7FFE],
            self.iwram[0x7FFF],
        ])
    }

    /// Recomputes `WAITCNT` lookup tables cleanly on register write.
    pub fn rebuild_waitstate_tables(&mut self) {
        const N_TABLE: [u32; 4] = [5, 4, 3, 9];
        let w = self.waitcnt;
        self.sram_wait = N_TABLE[(w & 3) as usize];
        self.rom_n16[0] = N_TABLE[((w >> 2) & 3) as usize];
        self.rom_s16[0] = if (w & (1 << 4)) != 0 { 2 } else { 3 };
        self.rom_n16[1] = N_TABLE[((w >> 5) & 3) as usize];
        self.rom_s16[1] = if (w & (1 << 7)) != 0 { 2 } else { 5 };
        self.rom_n16[2] = N_TABLE[((w >> 8) & 3) as usize];
        self.rom_s16[2] = if (w & (1 << 10)) != 0 { 2 } else { 9 };
        self.prefetch_enabled = (w & (1 << 14)) != 0;
        if !self.prefetch_enabled {
            self.prefetch_count = 0;
            self.prefetch_head = u32::MAX;
        }
    }

    /// Computes Game Pak ROM access cycles (`16`-bit or `32`-bit) with `WAITCNT` N/S & prefetch.
    #[inline]
    fn rom_access_cycles(&mut self, addr: u32, is_32bit: bool, is_fetch: bool) -> u32 {
        let ws = (((addr >> 25) & 3) as usize).min(2);
        let aligned = addr & if is_32bit { !3 } else { !1 };
        let crosses_128k = (aligned & 0x1_FFFF) == 0;
        let sequential = !crosses_128k && aligned == self.last_rom_addr;

        if is_fetch && self.prefetch_enabled {
            if aligned == self.prefetch_head && self.prefetch_count > 0 {
                let halfwords = if is_32bit { 2 } else { 1 };
                self.prefetch_head = aligned.wrapping_add(if is_32bit { 4 } else { 2 });
                self.last_rom_addr = self.prefetch_head;
                if self.prefetch_count >= halfwords {
                    self.prefetch_count -= halfwords;
                    return u32::from(halfwords);
                }
                let rem = halfwords - self.prefetch_count;
                self.prefetch_count = 0;
                return u32::from(halfwords - rem) + u32::from(rem) * self.rom_s16[ws];
            }
            // Start prefetch stream from this instruction fetch
            let first = if sequential {
                self.rom_s16[ws]
            } else {
                self.rom_n16[ws]
            };
            let total = if is_32bit {
                first + self.rom_s16[ws]
            } else {
                first
            };
            self.prefetch_head = aligned.wrapping_add(if is_32bit { 4 } else { 2 });
            self.last_rom_addr = self.prefetch_head;
            self.prefetch_count = 4; // Buffer refills ahead during ALU/internal cycles
            return total;
        }

        // Data ROM access cancels active prefetch queue
        if !is_fetch {
            self.prefetch_count = 0;
            self.prefetch_head = u32::MAX;
        }

        let first = if sequential {
            self.rom_s16[ws]
        } else {
            self.rom_n16[ws]
        };
        let total = if is_32bit {
            first + self.rom_s16[ws]
        } else {
            first
        };
        self.last_rom_addr = aligned.wrapping_add(if is_32bit { 4 } else { 2 });
        total
    }

    /// Reads raw 32-bit BIOS word (bypassing read-latch protection).
    #[inline]
    fn read_bios_raw32(&self, addr: u32) -> u32 {
        let aligned = (addr & 0x3FFC) as usize;
        if let Some(bios) = self.byo_bios.as_ref() {
            if aligned + 4 <= bios.len() {
                return u32::from_le_bytes([
                    bios[aligned],
                    bios[aligned + 1],
                    bios[aligned + 2],
                    bios[aligned + 3],
                ]);
            }
        }
        hle_bios_word(aligned as u32)
    }

    /// Computes exact open-bus 32-bit word lazily from prefetched opcode at `pc_shadow`.
    #[inline]
    fn open_bus_word(&self) -> u32 {
        if self.thumb_shadow {
            let hw = u32::from(self.peek16_raw(self.pc_shadow.wrapping_add(4)));
            hw | (hw << 16)
        } else {
            self.peek32_raw(self.pc_shadow.wrapping_add(8))
        }
    }

    /// Reads a ROM byte honoring active CoW ROM cheats when present (zero overhead when none).
    #[inline]
    fn read_rom_u8_with_cheats(&self, addr: u32) -> u8 {
        if self.fastmem.cow_page_count() != 0 {
            if let Some(cart) = self.cart.as_ref() {
                if let Some(b) = self.fastmem.read_u8(addr & 0x01FF_FFFF, &[], cart.rom()) {
                    return b;
                }
            }
        }
        self.cart.as_ref().map_or_else(
            || {
                let half = ((addr >> 1) & 0xFFFF) as u16;
                if (addr & 1) != 0 {
                    (half >> 8) as u8
                } else {
                    half as u8
                }
            },
            |c| c.read_rom_u8(addr),
        )
    }

    #[inline]
    fn read_rom_u16_with_cheats(&self, addr: u32) -> u16 {
        if self.fastmem.cow_page_count() != 0 {
            let a = addr & !1;
            return u16::from(self.read_rom_u8_with_cheats(a))
                | (u16::from(self.read_rom_u8_with_cheats(a.wrapping_add(1))) << 8);
        }
        self.cart
            .as_ref()
            .map_or_else(|| ((addr >> 1) & 0xFFFF) as u16, |c| c.read_rom_u16(addr))
    }

    #[inline]
    fn read_rom_u32_with_cheats(&self, addr: u32) -> u32 {
        if self.fastmem.cow_page_count() != 0 {
            let a = addr & !3;
            return u32::from(self.read_rom_u16_with_cheats(a))
                | (u32::from(self.read_rom_u16_with_cheats(a.wrapping_add(2))) << 16);
        }
        self.cart.as_ref().map_or_else(
            || {
                let a = addr & !3;
                u32::from(((a >> 1) & 0xFFFF) as u16)
                    | (u32::from((((a >> 1) + 1) & 0xFFFF) as u16) << 16)
            },
            |c| c.read_rom_u32(addr),
        )
    }

    // ---- Timers, Audio & DMA Stepping ----

    /// Computes exact cycles until the next active timer overflow (capped by `max_cycles`) so
    /// halted O(1) idle skipping never misses a timer IRQ or Direct Sound FIFO sample pop!
    pub fn next_timer_event_cycles(&self, max_cycles: u32) -> u32 {
        let mut best = max_cycles;
        for t in &self.timers {
            if let Some(rem) = t.cycles_until_overflow() {
                if rem < best {
                    best = rem;
                }
            }
        }
        best.max(1)
    }

    /// Advances all 4 timers and GBA audio by `cycles`, delivering timer IRQs and Direct Sound
    /// FIFO DMA1/DMA2 refill requests on exact overflows.
    pub fn tick_timers_and_audio(&mut self, cycles: u32) {
        if cycles == 0 {
            return;
        }
        let mut prev_overflows = 0u32;
        let mut t0_ovf = 0u32;
        let mut t1_ovf = 0u32;

        for ch in 0..4usize {
            if !self.timers[ch].enabled() {
                prev_overflows = 0;
                continue;
            }
            let overflows = if ch > 0 && self.timers[ch].cascade() {
                self.timers[ch].apply_ticks(prev_overflows)
            } else {
                let shift = self.timers[ch].prescaler_shift();
                let total_sub = self.timers[ch].sub_cycles.saturating_add(cycles);
                let ticks = total_sub >> shift;
                self.timers[ch].sub_cycles = total_sub & ((1u32 << shift) - 1);
                self.timers[ch].apply_ticks(ticks)
            };
            if overflows > 0 && self.timers[ch].irq_enabled() {
                self.if_reg |= irq_bits::TIMER0 << ch;
            }
            if ch == 0 {
                t0_ovf = overflows;
            } else if ch == 1 {
                t1_ovf = overflows;
            }
            prev_overflows = overflows;
        }

        // Clock Direct Sound FIFOs on Timer 0 / Timer 1 overflows & trigger FIFO DMA1/DMA2 refill.
        for _ in 0..t0_ovf.min(64) {
            let (req_a, req_b) = self.audio.on_timer_overflow(0);
            if req_a {
                self.trigger_fifo_dma(0x0400_00A0);
            }
            if req_b {
                self.trigger_fifo_dma(0x0400_00A4);
            }
        }
        for _ in 0..t1_ovf.min(64) {
            let (req_a, req_b) = self.audio.on_timer_overflow(1);
            if req_a {
                self.trigger_fifo_dma(0x0400_00A0);
            }
            if req_b {
                self.trigger_fifo_dma(0x0400_00A4);
            }
        }

        self.audio.step(cycles, &mut self.audio_samples);
    }

    /// Triggers any enabled DMA channels matching `timing` (`1`=VBlank, `2`=HBlank, `3`=VideoCap).
    pub fn trigger_dma_timing(&mut self, timing: u8) {
        for ch in 0..4usize {
            if self.dmas[ch].enabled() && self.dmas[ch].timing() == timing {
                // Timing 3 on DMA1/DMA2 is Direct Sound FIFO (triggered by timers, not scanlines).
                if timing == 3 && ch != 3 {
                    continue;
                }
                self.execute_dma(ch, false);
            }
        }
    }

    /// Triggers Direct Sound FIFO Special DMA1/DMA2 targeting `fifo_addr` (`0x0400_00A0`/`0xA4`).
    fn trigger_fifo_dma(&mut self, fifo_addr: u32) {
        for ch in 1..=2usize {
            if self.dmas[ch].enabled()
                && self.dmas[ch].timing() == 3
                && self.dmas[ch].cur_dst == fifo_addr
            {
                self.execute_dma(ch, true);
            }
        }
    }

    fn write_dma_cnt_h(&mut self, ch: usize, val: u16) {
        let was_enabled = self.dmas[ch].enabled();
        let mask: u16 = if ch == 3 { 0xFFE0 } else { 0xF7E0 };
        self.dmas[ch].cnt = val & mask;

        if !was_enabled && self.dmas[ch].enabled() {
            const SRC_MASKS: [u32; 4] = [0x07FF_FFFF, 0x0FFF_FFFF, 0x0FFF_FFFF, 0x0FFF_FFFF];
            const DST_MASKS: [u32; 4] = [0x07FF_FFFF, 0x07FF_FFFF, 0x07FF_FFFF, 0x0FFF_FFFF];
            self.dmas[ch].cur_src = self.dmas[ch].sad & SRC_MASKS[ch];
            self.dmas[ch].cur_dst = self.dmas[ch].dad & DST_MASKS[ch];
            let raw_len = u32::from(self.dmas[ch].count);
            self.dmas[ch].cur_len = if ch == 3 {
                if raw_len == 0 {
                    0x1_0000
                } else {
                    raw_len
                }
            } else {
                let masked = raw_len & 0x3FFF;
                if masked == 0 {
                    0x4000
                } else {
                    masked
                }
            };
            if self.dmas[ch].timing() == 0 {
                self.execute_dma(ch, false);
            }
        }
    }

    fn execute_dma(&mut self, ch: usize, is_fifo: bool) {
        let dma = self.dmas[ch];
        let word32 = is_fifo || dma.word32();
        let len = if is_fifo { 4 } else { dma.cur_len };
        let step: u32 = if word32 { 4 } else { 2 };

        let mut src = dma.cur_src & if word32 { !3 } else { !1 };
        let mut dst = dma.cur_dst & if word32 { !3 } else { !1 };

        // ROM sources (`>= 0x0800_0000`) always force increment on GBA hardware!
        let src_ctrl = if src >= 0x0800_0000 {
            0
        } else {
            dma.src_ctrl()
        };
        let dst_ctrl = if is_fifo { 2 } else { dma.dst_ctrl() };

        // Intercept DMA3 EEPROM serial transfers (`0x0D00_0000..0x0DFF_FFFF`)
        if ch == 3 && !is_fifo {
            let eep_dst = self.cart.as_ref().is_some_and(|c| c.is_eeprom_addr(dst));
            let eep_src = self.cart.as_ref().is_some_and(|c| c.is_eeprom_addr(src));
            if eep_dst {
                if let Some(cart) = self.cart.as_mut() {
                    cart.eeprom_begin_dma_write(len);
                }
                for _ in 0..len {
                    let v = self.dma_read16(src);
                    if let Some(cart) = self.cart.as_mut() {
                        cart.eeprom_write_bit(v);
                    }
                    src = step_dma_addr(src, src_ctrl, 2);
                }
                if let Some(cart) = self.cart.as_mut() {
                    cart.eeprom_end_dma_write();
                }
                self.finish_dma(ch, src, dst, is_fifo, len * 2);
                return;
            } else if eep_src {
                for _ in 0..len {
                    let v = self.cart.as_mut().map_or(1, GbaCartridge::eeprom_read_u16);
                    self.dma_latch = u32::from(v) | (u32::from(v) << 16);
                    self.write16_internal(dst, v);
                    dst = step_dma_addr(dst, dst_ctrl, 2);
                }
                self.finish_dma(ch, src, dst, is_fifo, len * 2);
                return;
            }
        }

        let mut total_cyc = 2u32; // DMA startup overhead
        if word32 {
            for _ in 0..len {
                let val = self.dma_read32(src);
                self.write32_internal(dst, val);
                src = step_dma_addr(src, src_ctrl, step);
                dst = step_dma_addr(dst, dst_ctrl, step);
                total_cyc = total_cyc.saturating_add(2);
            }
        } else {
            for _ in 0..len {
                let val = self.dma_read16(src);
                self.write16_internal(dst, val);
                src = step_dma_addr(src, src_ctrl, step);
                dst = step_dma_addr(dst, dst_ctrl, step);
                total_cyc = total_cyc.saturating_add(2);
            }
        }

        self.finish_dma(ch, src, dst, is_fifo, total_cyc);
    }

    fn finish_dma(&mut self, ch: usize, src: u32, dst: u32, is_fifo: bool, cycles: u32) {
        self.pending_dma_cycles = self.pending_dma_cycles.saturating_add(cycles);
        if self.dmas[ch].irq_enabled() {
            self.if_reg |= irq_bits::DMA0 << ch;
        }
        self.dmas[ch].cur_src = src;
        if is_fifo || (self.dmas[ch].repeat() && self.dmas[ch].timing() != 0) {
            if !is_fifo {
                if self.dmas[ch].dst_ctrl() == 3 {
                    const DST_MASKS: [u32; 4] =
                        [0x07FF_FFFF, 0x07FF_FFFF, 0x07FF_FFFF, 0x0FFF_FFFF];
                    self.dmas[ch].cur_dst = self.dmas[ch].dad & DST_MASKS[ch];
                } else {
                    self.dmas[ch].cur_dst = dst;
                }
                let raw_len = u32::from(self.dmas[ch].count);
                self.dmas[ch].cur_len = if ch == 3 {
                    if raw_len == 0 {
                        0x1_0000
                    } else {
                        raw_len
                    }
                } else {
                    let masked = raw_len & 0x3FFF;
                    if masked == 0 {
                        0x4000
                    } else {
                        masked
                    }
                };
            }
        } else {
            self.dmas[ch].cur_dst = dst;
            self.dmas[ch].cnt &= !(1 << 15);
        }
    }

    #[inline]
    fn dma_read16(&mut self, addr: u32) -> u16 {
        if !(0x0200_0000..0x1000_0000).contains(&addr) {
            return if (addr & 2) != 0 {
                (self.dma_latch >> 16) as u16
            } else {
                self.dma_latch as u16
            };
        }
        let val = self.read16_internal(addr);
        self.dma_latch = u32::from(val) | (u32::from(val) << 16);
        val
    }

    #[inline]
    fn dma_read32(&mut self, addr: u32) -> u32 {
        if !(0x0200_0000..0x1000_0000).contains(&addr) {
            return self.dma_latch;
        }
        let val = self.read32_internal(addr);
        self.dma_latch = val;
        val
    }

    // ---- I/O Register Read/Write (`0x0400_0000..0x0400_03FF` + `0x0400_0800`) ----

    fn read_io16(&self, addr: u32) -> Option<u16> {
        let low = addr & 0xFFFF;
        if low == 0x0800 {
            return Some((self.memcnt_800 & 0xFFFF) as u16);
        }
        if low == 0x0802 {
            return Some((self.memcnt_800 >> 16) as u16);
        }
        if addr >= 0x0400_0400 {
            return None;
        }
        let off = addr & 0x3FE;
        match off {
            0x00..=0x56 => self.ppu.read_io16(off, self.scanline, self.in_hblank),
            0x60..=0x9E => Some(self.audio.read_io16(off)),
            0xBA => Some(self.dmas[0].cnt),
            0xC6 => Some(self.dmas[1].cnt),
            0xD2 => Some(self.dmas[2].cnt),
            0xDE => Some(self.dmas[3].cnt),
            0xB0..=0xDC => Some(0), // Write-only DMA SAD/DAD/CNT_L read as 0 on GBA
            0x100 => Some(self.timers[0].counter),
            0x102 => Some(self.timers[0].cnt),
            0x104 => Some(self.timers[1].counter),
            0x106 => Some(self.timers[1].cnt),
            0x108 => Some(self.timers[2].counter),
            0x10A => Some(self.timers[2].cnt),
            0x10C => Some(self.timers[3].counter),
            0x10E => Some(self.timers[3].cnt),
            0x120 => Some(self.sio.siomulti[0]),
            0x122 => Some(self.sio.siomulti[1]),
            0x124 => Some(self.sio.siomulti[2]),
            0x126 => Some(self.sio.siomulti[3]),
            0x128 => Some(self.sio.siocnt),
            0x12A => Some(self.sio.siomlt_send),
            0x130 => Some(self.keyinput),
            0x132 => Some(self.keycnt),
            0x134 => Some(self.sio.rcnt),
            0x140 => Some(self.sio.joycnt),
            0x150 => Some((self.sio.joy_recv & 0xFFFF) as u16),
            0x152 => Some((self.sio.joy_recv >> 16) as u16),
            0x154 => Some((self.sio.joy_trans & 0xFFFF) as u16),
            0x156 => Some((self.sio.joy_trans >> 16) as u16),
            0x158 => Some(self.sio.joystat),
            0x200 => Some(self.ie),
            0x202 => Some(self.if_reg),
            0x204 => Some(self.waitcnt),
            0x208 => Some(self.ime & 1),
            0x300 => Some(u16::from(self.postflg)),
            _ => None,
        }
    }

    fn write_io8(&mut self, addr: u32, val: u8) {
        let low = addr & 0xFFFF;
        if (0x0800..=0x0803).contains(&low) {
            let shift = (low & 3) * 8;
            self.memcnt_800 = (self.memcnt_800 & !(0xFF << shift)) | (u32::from(val) << shift);
            return;
        }
        if addr >= 0x0400_0400 {
            return;
        }
        let off = addr & 0x3FF;
        match off {
            0x60..=0xA7 => self.audio.write_io8(off, val),
            // Timers: low 16-bit register is `reload` (reads return `counter`, not `reload`!)
            0x100 | 0x104 | 0x108 | 0x10C => {
                let ch = ((off - 0x100) >> 2) as usize;
                self.timers[ch].reload = (self.timers[ch].reload & 0xFF00) | u16::from(val);
            }
            0x101 | 0x105 | 0x109 | 0x10D => {
                let ch = ((off - 0x100) >> 2) as usize;
                self.timers[ch].reload = (self.timers[ch].reload & 0x00FF) | (u16::from(val) << 8);
            }
            // Write-1-to-clear `IF` must ONLY clear bits written in the targeted byte!
            0x202 => self.if_reg &= !u16::from(val),
            0x203 => self.if_reg &= !(u16::from(val) << 8),
            0x300 => self.postflg = val & 1,
            0x301 => {
                self.haltcnt = val;
                self.halt_req = true;
            }
            _ => {
                let aligned = off & !1;
                let cur = self.read_io16(0x0400_0000 | aligned).unwrap_or(0);
                let next = if (off & 1) != 0 {
                    (cur & 0x00FF) | (u16::from(val) << 8)
                } else {
                    (cur & 0xFF00) | u16::from(val)
                };
                self.write_io16(0x0400_0000 | aligned, next);
            }
        }
    }

    fn write_io16(&mut self, addr: u32, val: u16) {
        let low = addr & 0xFFFE;
        if low == 0x0800 {
            self.memcnt_800 = (self.memcnt_800 & 0xFFFF_0000) | u32::from(val);
            return;
        }
        if low == 0x0802 {
            self.memcnt_800 = (self.memcnt_800 & 0x0000_FFFF) | (u32::from(val) << 16);
            return;
        }
        if addr >= 0x0400_0400 {
            return;
        }
        let off = addr & 0x3FE;
        match off {
            0x00..=0x56 => self.ppu.write_io16(off, val),
            0x60..=0xA6 => self.audio.write_io16(off, val),
            0xB0 => self.dmas[0].sad = (self.dmas[0].sad & 0xFFFF_0000) | u32::from(val),
            0xB2 => self.dmas[0].sad = (self.dmas[0].sad & 0x0000_FFFF) | (u32::from(val) << 16),
            0xB4 => self.dmas[0].dad = (self.dmas[0].dad & 0xFFFF_0000) | u32::from(val),
            0xB6 => self.dmas[0].dad = (self.dmas[0].dad & 0x0000_FFFF) | (u32::from(val) << 16),
            0xB8 => self.dmas[0].count = val,
            0xBA => self.write_dma_cnt_h(0, val),
            0xBC => self.dmas[1].sad = (self.dmas[1].sad & 0xFFFF_0000) | u32::from(val),
            0xBE => self.dmas[1].sad = (self.dmas[1].sad & 0x0000_FFFF) | (u32::from(val) << 16),
            0xC0 => self.dmas[1].dad = (self.dmas[1].dad & 0xFFFF_0000) | u32::from(val),
            0xC2 => self.dmas[1].dad = (self.dmas[1].dad & 0x0000_FFFF) | (u32::from(val) << 16),
            0xC4 => self.dmas[1].count = val,
            0xC6 => self.write_dma_cnt_h(1, val),
            0xC8 => self.dmas[2].sad = (self.dmas[2].sad & 0xFFFF_0000) | u32::from(val),
            0xCA => self.dmas[2].sad = (self.dmas[2].sad & 0x0000_FFFF) | (u32::from(val) << 16),
            0xCC => self.dmas[2].dad = (self.dmas[2].dad & 0xFFFF_0000) | u32::from(val),
            0xCE => self.dmas[2].dad = (self.dmas[2].dad & 0x0000_FFFF) | (u32::from(val) << 16),
            0xD0 => self.dmas[2].count = val,
            0xD2 => self.write_dma_cnt_h(2, val),
            0xD4 => self.dmas[3].sad = (self.dmas[3].sad & 0xFFFF_0000) | u32::from(val),
            0xD6 => self.dmas[3].sad = (self.dmas[3].sad & 0x0000_FFFF) | (u32::from(val) << 16),
            0xD8 => self.dmas[3].dad = (self.dmas[3].dad & 0xFFFF_0000) | u32::from(val),
            0xDA => self.dmas[3].dad = (self.dmas[3].dad & 0x0000_FFFF) | (u32::from(val) << 16),
            0xDC => self.dmas[3].count = val,
            0xDE => self.write_dma_cnt_h(3, val),
            0x100 => self.timers[0].reload = val,
            0x102 => self.timers[0].write_cnt(val, 0),
            0x104 => self.timers[1].reload = val,
            0x106 => self.timers[1].write_cnt(val, 1),
            0x108 => self.timers[2].reload = val,
            0x10A => self.timers[2].write_cnt(val, 2),
            0x10C => self.timers[3].reload = val,
            0x10E => self.timers[3].write_cnt(val, 3),
            0x120 => self.sio.siomulti[0] = val,
            0x122 => self.sio.siomulti[1] = val,
            0x124 => self.sio.siomulti[2] = val,
            0x126 => self.sio.siomulti[3] = val,
            0x128 => {
                self.sio.siocnt = val & !0x0080;
                if (val & 0x4080) == 0x4080 {
                    self.if_reg |= irq_bits::SERIAL;
                }
            }
            0x12A => self.sio.siomlt_send = val,
            0x132 => {
                self.keycnt = val & 0xC3FF;
                self.check_keypad_irq();
            }
            0x134 => self.sio.rcnt = val,
            0x140 => self.sio.joycnt = val,
            0x150 => self.sio.joy_recv = (self.sio.joy_recv & 0xFFFF_0000) | u32::from(val),
            0x152 => {
                self.sio.joy_recv = (self.sio.joy_recv & 0x0000_FFFF) | (u32::from(val) << 16);
            }
            0x154 => self.sio.joy_trans = (self.sio.joy_trans & 0xFFFF_0000) | u32::from(val),
            0x156 => {
                self.sio.joy_trans = (self.sio.joy_trans & 0x0000_FFFF) | (u32::from(val) << 16);
            }
            0x158 => self.sio.joystat = val,
            0x200 => self.ie = val & 0x3FFF,
            0x202 => self.if_reg &= !val, // Write-1-to-clear
            0x204 => {
                self.waitcnt = val & 0x5FFF;
                self.rebuild_waitstate_tables();
            }
            0x208 => self.ime = val & 1,
            0x300 => {
                self.postflg = (val & 1) as u8;
                self.haltcnt = (val >> 8) as u8;
                self.halt_req = true;
            }
            _ => {}
        }
    }

    fn write_io32(&mut self, addr: u32, val: u32) {
        let low = addr & 0xFFFC;
        if low == 0x0800 {
            self.memcnt_800 = val;
            return;
        }
        if addr >= 0x0400_0400 {
            return;
        }
        let off = addr & 0x3FC;
        match off {
            0x00..=0x54 => self.ppu.write_io32(off, val),
            0xA0 | 0xA4 => self.audio.write_io32(off, val),
            0xB0 => self.dmas[0].sad = val,
            0xB4 => self.dmas[0].dad = val,
            0xBC => self.dmas[1].sad = val,
            0xC0 => self.dmas[1].dad = val,
            0xC8 => self.dmas[2].sad = val,
            0xCC => self.dmas[2].dad = val,
            0xD4 => self.dmas[3].sad = val,
            0xD8 => self.dmas[3].dad = val,
            _ => {
                self.write_io16(0x0400_0000 | off, (val & 0xFFFF) as u16);
                self.write_io16(0x0400_0000 | (off + 2), ((val >> 16) & 0xFFFF) as u16);
            }
        }
    }

    // ---- Internal Side-Effect & Peek Memory Helpers ----

    #[inline]
    pub fn peek8(&self, addr: u32) -> u8 {
        match addr >> 24 {
            0x00 if addr < GBA_BIOS_BYTES as u32 => {
                let w = if self.pc_shadow < GBA_BIOS_BYTES as u32 {
                    self.read_bios_raw32(addr)
                } else {
                    self.bios_read_latch
                };
                (w >> ((addr & 3) * 8)) as u8
            }
            0x02 => self.ewram[(addr as usize) & (EWRAM_BYTES - 1)],
            0x03 => self.iwram[(addr as usize) & (IWRAM_BYTES - 1)],
            0x04 => self.read_io16(addr & !1).map_or(0, |h| {
                if (addr & 1) != 0 {
                    (h >> 8) as u8
                } else {
                    h as u8
                }
            }),
            0x05 => self.ppu.read_palette_u8(addr),
            0x06 => self.ppu.read_vram_u8(addr),
            0x07 => self.ppu.read_oam_u8(addr),
            0x08..=0x0D => self.read_rom_u8_with_cheats(addr),
            0x0E | 0x0F => self.cart.as_ref().map_or(0xFF, |c| c.read_save_u8(addr)),
            _ => 0,
        }
    }

    /// Raw side-effect-free peek used by disassembler, `DecodedBlockCache`, and open-bus latch.
    #[inline]
    pub fn peek16_raw(&self, addr: u32) -> u16 {
        let a = addr & !1;
        match a >> 24 {
            0x00 if a < GBA_BIOS_BYTES as u32 => {
                let w = self.read_bios_raw32(a);
                if (a & 2) != 0 {
                    (w >> 16) as u16
                } else {
                    w as u16
                }
            }
            0x02 => {
                let off = (a as usize) & (EWRAM_BYTES - 2);
                u16::from_le_bytes([self.ewram[off], self.ewram[off + 1]])
            }
            0x03 => {
                let off = (a as usize) & (IWRAM_BYTES - 2);
                u16::from_le_bytes([self.iwram[off], self.iwram[off + 1]])
            }
            0x04 => self.read_io16(a).unwrap_or(0),
            0x05 => self.ppu.read_palette_u16(a),
            0x06 => self.ppu.read_vram_u16(a),
            0x07 => self.ppu.read_oam_u16(a),
            0x08..=0x0D => self.read_rom_u16_with_cheats(a),
            0x0E | 0x0F => {
                let b = self.cart.as_ref().map_or(0xFF, |c| c.read_save_u8(a));
                u16::from(b) * 0x0101
            }
            _ => 0,
        }
    }

    #[inline]
    pub fn peek32_raw(&self, addr: u32) -> u32 {
        let a = addr & !3;
        match a >> 24 {
            0x00 if a < GBA_BIOS_BYTES as u32 => self.read_bios_raw32(a),
            0x02 => {
                let off = (a as usize) & (EWRAM_BYTES - 4);
                u32::from_le_bytes([
                    self.ewram[off],
                    self.ewram[off + 1],
                    self.ewram[off + 2],
                    self.ewram[off + 3],
                ])
            }
            0x03 => {
                let off = (a as usize) & (IWRAM_BYTES - 4);
                u32::from_le_bytes([
                    self.iwram[off],
                    self.iwram[off + 1],
                    self.iwram[off + 2],
                    self.iwram[off + 3],
                ])
            }
            0x04 => {
                let lo = u32::from(self.read_io16(a).unwrap_or(0));
                let hi = u32::from(self.read_io16(a + 2).unwrap_or(0));
                lo | (hi << 16)
            }
            0x05 => self.ppu.read_palette_u32(a),
            0x06 => self.ppu.read_vram_u32(a),
            0x07 => self.ppu.read_oam_u32(a),
            0x08..=0x0D => self.read_rom_u32_with_cheats(a),
            0x0E | 0x0F => {
                let b = self.cart.as_ref().map_or(0xFF, |c| c.read_save_u8(a));
                u32::from(b) * 0x0101_0101
            }
            _ => 0,
        }
    }

    fn read8_internal(&mut self, addr: u32) -> u8 {
        match addr >> 24 {
            0x00 if addr < GBA_BIOS_BYTES as u32 => {
                let w = if self.pc_shadow < GBA_BIOS_BYTES as u32 {
                    let v = self.read_bios_raw32(addr);
                    self.bios_read_latch = v;
                    v
                } else {
                    self.bios_read_latch
                };
                (w >> ((addr & 3) * 8)) as u8
            }
            0x02 => self.ewram[(addr as usize) & (EWRAM_BYTES - 1)],
            0x03 => self.iwram[(addr as usize) & (IWRAM_BYTES - 1)],
            0x04 => match self.read_io16(addr & !1) {
                Some(h) => {
                    if (addr & 1) != 0 {
                        (h >> 8) as u8
                    } else {
                        h as u8
                    }
                }
                None => (self.open_bus_word() >> ((addr & 3) * 8)) as u8,
            },
            0x05 => self.ppu.read_palette_u8(addr),
            0x06 => self.ppu.read_vram_u8(addr),
            0x07 => self.ppu.read_oam_u8(addr),
            0x08..=0x0D => self.read_rom_u8_with_cheats(addr),
            0x0E | 0x0F => self.cart.as_ref().map_or(0xFF, |c| c.read_save_u8(addr)),
            _ => (self.open_bus_word() >> ((addr & 3) * 8)) as u8,
        }
    }

    fn read16_internal(&mut self, addr: u32) -> u16 {
        let a = addr & !1;
        match a >> 24 {
            0x00 if a < GBA_BIOS_BYTES as u32 => {
                let w = if self.pc_shadow < GBA_BIOS_BYTES as u32 {
                    let v = self.read_bios_raw32(a);
                    self.bios_read_latch = v;
                    v
                } else {
                    self.bios_read_latch
                };
                if (a & 2) != 0 {
                    (w >> 16) as u16
                } else {
                    w as u16
                }
            }
            0x02 => {
                let off = (a as usize) & (EWRAM_BYTES - 2);
                u16::from_le_bytes([self.ewram[off], self.ewram[off + 1]])
            }
            0x03 => {
                let off = (a as usize) & (IWRAM_BYTES - 2);
                u16::from_le_bytes([self.iwram[off], self.iwram[off + 1]])
            }
            0x04 => match self.read_io16(a) {
                Some(h) => h,
                None => {
                    let ob = self.open_bus_word();
                    if (a & 2) != 0 {
                        (ob >> 16) as u16
                    } else {
                        ob as u16
                    }
                }
            },
            0x05 => self.ppu.read_palette_u16(a),
            0x06 => self.ppu.read_vram_u16(a),
            0x07 => self.ppu.read_oam_u16(a),
            0x08..=0x0C => self.read_rom_u16_with_cheats(a),
            0x0D => {
                if let Some(cart) = self.cart.as_mut() {
                    if cart.is_eeprom_addr(a) {
                        return cart.eeprom_read_u16();
                    }
                }
                self.read_rom_u16_with_cheats(a)
            }
            0x0E | 0x0F => {
                let b = self.cart.as_ref().map_or(0xFF, |c| c.read_save_u8(addr));
                u16::from(b) * 0x0101
            }
            _ => {
                let ob = self.open_bus_word();
                if (a & 2) != 0 {
                    (ob >> 16) as u16
                } else {
                    ob as u16
                }
            }
        }
    }

    fn read32_internal(&mut self, addr: u32) -> u32 {
        let a = addr & !3;
        match a >> 24 {
            0x00 if a < GBA_BIOS_BYTES as u32 => {
                if self.pc_shadow < GBA_BIOS_BYTES as u32 {
                    let v = self.read_bios_raw32(a);
                    self.bios_read_latch = v;
                    v
                } else {
                    self.bios_read_latch
                }
            }
            0x02 => {
                let off = (a as usize) & (EWRAM_BYTES - 4);
                u32::from_le_bytes([
                    self.ewram[off],
                    self.ewram[off + 1],
                    self.ewram[off + 2],
                    self.ewram[off + 3],
                ])
            }
            0x03 => {
                let off = (a as usize) & (IWRAM_BYTES - 4);
                u32::from_le_bytes([
                    self.iwram[off],
                    self.iwram[off + 1],
                    self.iwram[off + 2],
                    self.iwram[off + 3],
                ])
            }
            0x04 => {
                let lo = self.read_io16(a);
                let hi = self.read_io16(a + 2);
                match (lo, hi) {
                    (Some(l), Some(h)) => u32::from(l) | (u32::from(h) << 16),
                    (Some(l), None) => u32::from(l),
                    (None, Some(h)) => u32::from(h) << 16,
                    (None, None) => self.open_bus_word(),
                }
            }
            0x05 => self.ppu.read_palette_u32(a),
            0x06 => self.ppu.read_vram_u32(a),
            0x07 => self.ppu.read_oam_u32(a),
            0x08..=0x0D => self.read_rom_u32_with_cheats(a),
            0x0E | 0x0F => {
                let b = self.cart.as_ref().map_or(0xFF, |c| c.read_save_u8(addr));
                u32::from(b) * 0x0101_0101
            }
            _ => self.open_bus_word(),
        }
    }

    pub(crate) fn write8_internal(&mut self, addr: u32, val: u8) {
        match addr >> 24 {
            0x02 => {
                let off = (addr as usize) & (EWRAM_BYTES - 1);
                self.ewram[off] = val;
                self.mark_ewram_dirty(off >> PAGE_SHIFT);
            }
            0x03 => {
                let off = (addr as usize) & (IWRAM_BYTES - 1);
                self.iwram[off] = val;
                self.mark_iwram_dirty(off >> PAGE_SHIFT);
            }
            0x04 => self.write_io8(addr, val),
            0x05 => self.ppu.write_palette_u8(addr, val),
            0x06 => self.ppu.write_vram_u8(addr, val),
            0x07 => self.ppu.write_oam_u8(addr, val),
            0x0E | 0x0F => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_save_u8(addr, val);
                }
            }
            _ => {}
        }
    }

    pub(crate) fn write16_internal(&mut self, addr: u32, val: u16) {
        let a = addr & !1;
        match a >> 24 {
            0x02 => {
                let off = (a as usize) & (EWRAM_BYTES - 2);
                let le = val.to_le_bytes();
                self.ewram[off] = le[0];
                self.ewram[off + 1] = le[1];
                self.mark_ewram_dirty(off >> PAGE_SHIFT);
            }
            0x03 => {
                let off = (a as usize) & (IWRAM_BYTES - 2);
                let le = val.to_le_bytes();
                self.iwram[off] = le[0];
                self.iwram[off + 1] = le[1];
                self.mark_iwram_dirty(off >> PAGE_SHIFT);
            }
            0x04 => self.write_io16(a, val),
            0x05 => self.ppu.write_palette_u16(a, val),
            0x06 => self.ppu.write_vram_u16(a, val),
            0x07 => self.ppu.write_oam_u16(a, val),
            0x08 => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_rom_u16(a, val);
                }
            }
            0x0E | 0x0F => {
                let byte = if (addr & 1) != 0 {
                    (val >> 8) as u8
                } else {
                    (val & 0xFF) as u8
                };
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_save_u8(addr, byte);
                }
            }
            _ => {}
        }
    }

    pub(crate) fn write32_internal(&mut self, addr: u32, val: u32) {
        let a = addr & !3;
        match a >> 24 {
            0x02 => {
                let off = (a as usize) & (EWRAM_BYTES - 4);
                self.ewram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                self.mark_ewram_dirty(off >> PAGE_SHIFT);
            }
            0x03 => {
                let off = (a as usize) & (IWRAM_BYTES - 4);
                self.iwram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                self.mark_iwram_dirty(off >> PAGE_SHIFT);
            }
            0x04 => self.write_io32(a, val),
            0x05 => self.ppu.write_palette_u32(a, val),
            0x06 => self.ppu.write_vram_u32(a, val),
            0x07 => self.ppu.write_oam_u32(a, val),
            0x08 => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_rom_u16(a, (val & 0xFFFF) as u16);
                    cart.write_rom_u16(a + 2, ((val >> 16) & 0xFFFF) as u16);
                }
            }
            0x0E | 0x0F => {
                let byte = (val >> ((addr & 3) * 8)) as u8;
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_save_u8(addr, byte);
                }
            }
            _ => {}
        }
    }

    /// Executes `SWI 0x01 RegisterRamReset(flags)`.
    pub fn apply_register_ram_reset(&mut self, flags: u8) {
        if (flags & 0x01) != 0 {
            self.ewram.fill(0);
            self.smc_ewram_mask = u64::MAX;
            for p in 0..EWRAM_PAGES {
                self.fastmem.dirty_bitset_mut().mark_dirty(p);
            }
        }
        if (flags & 0x02) != 0 {
            // Preserve top `0x200` bytes (`0x0300_7E00..0x0300_7FFF` BIOS/stack area)
            self.iwram[..0x7E00].fill(0);
            self.smc_iwram_mask = 0xFF;
            for p in 0..IWRAM_PAGES {
                self.fastmem.dirty_bitset_mut().mark_dirty(EWRAM_PAGES + p);
            }
        }
        if (flags & 0x04) != 0 {
            self.ppu.palette.fill(0);
        }
        if (flags & 0x08) != 0 {
            self.ppu.vram.fill(0);
        }
        if (flags & 0x10) != 0 {
            self.ppu.oam.fill(0);
        }
        if (flags & 0x20) != 0 {
            self.sio = GbaSioStub::default();
        }
        if (flags & 0x40) != 0 {
            self.audio.reset();
        }
        if (flags & 0x80) != 0 {
            self.ppu.regs = crate::ppu::GbaPpuRegs::default();
            self.dmas = [GbaDmaChannel::default(); 4];
            self.timers = [GbaTimer::default(); 4];
            self.ie = 0;
            self.if_reg = 0;
            self.ime = 0;
            self.keycnt = 0;
        }
    }

    /// Captures bus controller registers for SaveStates.
    pub fn snapshot_state(&self) -> GbaBusStateSnapshot {
        GbaBusStateSnapshot {
            dmas: self.dmas,
            dma_latch: self.dma_latch,
            timers: self.timers,
            sio: self.sio.clone(),
            keycnt: self.keycnt,
            key_irq_prev_cond: self.key_irq_prev_cond,
            ie: self.ie,
            if_reg: self.if_reg,
            ime: self.ime,
            waitcnt: self.waitcnt,
            postflg: self.postflg,
            haltcnt: self.haltcnt,
            memcnt_800: self.memcnt_800,
            bios_read_latch: self.bios_read_latch,
            pc_shadow: self.pc_shadow,
            thumb_shadow: self.thumb_shadow,
            last_rom_addr: self.last_rom_addr,
            prefetch_head: self.prefetch_head,
            prefetch_count: self.prefetch_count,
            intr_wait_mask: self.intr_wait_mask,
            halt_req: self.halt_req,
            soft_reset_req: self.soft_reset_req,
            pending_dma_cycles: self.pending_dma_cycles,
        }
    }

    /// Restores bus controller registers from SaveStates.
    pub fn restore_state(&mut self, s: GbaBusStateSnapshot) {
        self.dmas = s.dmas;
        self.dma_latch = s.dma_latch;
        self.timers = s.timers;
        self.sio = s.sio;
        self.keycnt = s.keycnt;
        self.key_irq_prev_cond = s.key_irq_prev_cond;
        self.ie = s.ie;
        self.if_reg = s.if_reg;
        self.ime = s.ime;
        self.waitcnt = s.waitcnt;
        self.postflg = s.postflg;
        self.haltcnt = s.haltcnt;
        self.memcnt_800 = s.memcnt_800;
        self.bios_read_latch = s.bios_read_latch;
        self.pc_shadow = s.pc_shadow;
        self.thumb_shadow = s.thumb_shadow;
        self.last_rom_addr = s.last_rom_addr;
        self.prefetch_head = s.prefetch_head;
        self.prefetch_count = s.prefetch_count;
        self.intr_wait_mask = s.intr_wait_mask;
        self.halt_req = s.halt_req;
        self.soft_reset_req = s.soft_reset_req;
        self.pending_dma_cycles = s.pending_dma_cycles;
        self.irq_line_shadow = false;
        self.rebuild_waitstate_tables();
    }
}

#[inline]
fn step_dma_addr(addr: u32, ctrl: u8, step: u32) -> u32 {
    match ctrl {
        0 | 3 => addr.wrapping_add(step),
        1 => addr.wrapping_sub(step),
        _ => addr,
    }
}

/// Zero-cost adapter exposing [`GbaBus`] to [`execute_gba_hle_swi`].
struct BusHleMem<'a> {
    bus: &'a mut GbaBus,
}

impl GbaHleMemory for BusHleMem<'_> {
    #[inline]
    fn read_u8(&self, addr: u32) -> u8 {
        self.bus.peek8(addr)
    }
    #[inline]
    fn read_u16(&self, addr: u32) -> u16 {
        self.bus.peek16_raw(addr)
    }
    #[inline]
    fn read_u32(&self, addr: u32) -> u32 {
        self.bus.peek32_raw(addr)
    }
    #[inline]
    fn write_u8(&mut self, addr: u32, val: u8) {
        self.bus.write8_internal(addr, val);
    }
    #[inline]
    fn write_u16(&mut self, addr: u32, val: u16) {
        self.bus.write16_internal(addr, val);
    }
    #[inline]
    fn write_u32(&mut self, addr: u32, val: u32) {
        self.bus.write32_internal(addr, val);
    }
    fn register_ram_reset(&mut self, flags: u8) {
        self.bus.apply_register_ram_reset(flags);
    }
    fn set_sound_bias_level(&mut self, high: bool) {
        let level: u16 = if high { 0x0200 } else { 0x0000 };
        self.bus.audio.soundbias = (self.bus.audio.soundbias & !0x03FE) | level;
    }
}

impl BusArm for GbaBus {
    #[inline]
    fn read8(&mut self, addr: u32) -> (u8, u32) {
        let val = self.read8_internal(addr);
        if self.track_mem_access {
            self.last_mem_access = Some((addr, 1, false));
        }
        let cyc = match addr >> 24 {
            0x02 => 3,
            0x08..=0x0D => self.rom_access_cycles(addr, false, false),
            0x0E | 0x0F => self.sram_wait,
            _ => 1,
        };
        (val, cyc)
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> (u16, u32) {
        let val = self.read16_internal(addr);
        if self.track_mem_access {
            self.last_mem_access = Some((addr & !1, 2, false));
        }
        let cyc = match addr >> 24 {
            0x02 => 3,
            0x08..=0x0D => self.rom_access_cycles(addr, false, false),
            0x0E | 0x0F => self.sram_wait,
            _ => 1,
        };
        (val, cyc)
    }

    #[inline]
    fn read32(&mut self, addr: u32) -> (u32, u32) {
        let val = self.read32_internal(addr);
        if self.track_mem_access {
            self.last_mem_access = Some((addr & !3, 4, false));
        }
        let cyc = match addr >> 24 {
            0x02 => 6,
            0x05 | 0x06 => 2,
            0x08..=0x0D => self.rom_access_cycles(addr, true, false),
            0x0E | 0x0F => self.sram_wait,
            _ => 1,
        };
        (val, cyc)
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) -> u32 {
        self.write8_internal(addr, val);
        if self.track_mem_access {
            self.last_mem_access = Some((addr, 1, true));
        }
        match addr >> 24 {
            0x02 => 3,
            0x0E | 0x0F => self.sram_wait,
            _ => 1,
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) -> u32 {
        self.write16_internal(addr, val);
        if self.track_mem_access {
            self.last_mem_access = Some((addr & !1, 2, true));
        }
        match addr >> 24 {
            0x02 => 3,
            0x0E | 0x0F => self.sram_wait,
            _ => 1,
        }
    }

    #[inline]
    fn write32(&mut self, addr: u32, val: u32) -> u32 {
        self.write32_internal(addr, val);
        if self.track_mem_access {
            self.last_mem_access = Some((addr & !3, 4, true));
        }
        match addr >> 24 {
            0x02 => 6,
            0x05 | 0x06 => 2,
            0x0E | 0x0F => self.sram_wait,
            _ => 1,
        }
    }

    #[inline]
    fn peek32(&self, addr: u32) -> u32 {
        self.peek32_raw(addr)
    }

    #[inline]
    fn peek16(&self, addr: u32) -> u16 {
        self.peek16_raw(addr)
    }

    #[inline]
    fn peek8(&self, addr: u32) -> u8 {
        GbaBus::peek8(self, addr)
    }

    #[inline]
    fn fetch32(&mut self, addr: u32) -> (u32, u32) {
        let a = addr & !3;
        self.pc_shadow = a;
        self.thumb_shadow = false;
        let cyc = self.fetch_cycles(a, false);
        let val = self.peek32_raw(a);
        (val, cyc)
    }

    #[inline]
    fn fetch16(&mut self, addr: u32) -> (u16, u32) {
        let a = addr & !1;
        self.pc_shadow = a;
        self.thumb_shadow = true;
        let cyc = self.fetch_cycles(a, true);
        let val = self.peek16_raw(a);
        (val, cyc)
    }

    #[inline]
    fn fetch_cycles(&mut self, addr: u32, thumb: bool) -> u32 {
        self.pc_shadow = addr;
        self.thumb_shadow = thumb;
        let region = addr >> 24;
        if region == 0x00 && addr < GBA_BIOS_BYTES as u32 {
            self.bios_read_latch = self.read_bios_raw32(addr);
            return 1;
        }
        match region {
            0x02 => {
                if thumb {
                    3
                } else {
                    6
                }
            }
            0x05 | 0x06 => {
                if thumb {
                    1
                } else {
                    2
                }
            }
            0x08..=0x0D => self.rom_access_cycles(addr, !thumb, true),
            0x0E | 0x0F => self.sram_wait,
            _ => 1,
        }
    }

    #[inline]
    fn on_swi_with_state(
        &mut self,
        comment: u32,
        regs: &mut [u32; 16],
        cpsr_val: &mut u32,
        halted: &mut bool,
    ) -> bool {
        // When an optional local BYO `gba-bios` is mounted, execute the hardware SWI vector!
        if self.byo_bios.is_some() {
            return false;
        }

        let swi_num = if (*cpsr_val & cpsr::T) != 0 {
            (comment & 0xFF) as u8
        } else {
            ((comment >> 16) & 0xFF) as u8
        };

        // `IntrWait` (0x04) & `VBlankIntrWait` (0x05): if a user IRQ handler is installed at
        // `0x0300_7FFC`, defer cleanly into our HLE BIOS SVC-mode wait stub (`0x0000_0008 -> 0x60`)
        // so real IRQ handlers execute and update `BIOS_INTR_CHECK` (`0x0300_7FF8`).
        if matches!(swi_num, 0x04 | 0x05) && self.read_user_irq_handler() != 0 {
            if swi_num == 0x05 {
                regs[0] = 1;
                regs[1] = 1;
            }
            return false;
        }

        let outcome = {
            let mut mem = BusHleMem { bus: self };
            execute_gba_hle_swi(swi_num, regs, &mut mem)
        };
        self.bios_read_latch = BIOS_LATCH_POST_SWI;

        match outcome {
            GbaSwiOutcome::Completed | GbaSwiOutcome::Unhandled(_) => true,
            GbaSwiOutcome::SoftReset => {
                self.soft_reset_req = true;
                true
            }
            GbaSwiOutcome::Halt | GbaSwiOutcome::Stop => {
                *halted = true;
                true
            }
            GbaSwiOutcome::IntrWait { discard_old, mask } => {
                self.ime = 1;
                if discard_old {
                    let cur = self.read_bios_intr_check();
                    self.write_bios_intr_check(cur & !mask);
                    self.if_reg &= !mask;
                }
                let already =
                    (self.read_bios_intr_check() & mask) != 0 || (self.if_reg & mask) != 0;
                if already {
                    let cur = self.read_bios_intr_check();
                    self.write_bios_intr_check(cur & !mask);
                    self.if_reg &= !mask;
                } else {
                    self.intr_wait_mask = mask;
                    *halted = true;
                }
                true
            }
        }
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.halt_req
            || self.soft_reset_req
            || self.pending_dma_cycles > 0
            || self.irq_asserted() != self.irq_line_shadow
    }
}

/// Read-only peek wrapper implementing [`BusArm`] for `DebugInspector` disassembly & traces.
pub struct GbaPeekBus<'a> {
    pub bus: &'a GbaBus,
}

impl BusArm for GbaPeekBus<'_> {
    fn read8(&mut self, addr: u32) -> (u8, u32) {
        (self.bus.peek8(addr), 1)
    }
    fn read16(&mut self, addr: u32) -> (u16, u32) {
        (self.bus.peek16_raw(addr), 1)
    }
    fn read32(&mut self, addr: u32) -> (u32, u32) {
        (self.bus.peek32_raw(addr), 1)
    }
    fn write8(&mut self, _addr: u32, _val: u8) -> u32 {
        1
    }
    fn write16(&mut self, _addr: u32, _val: u16) -> u32 {
        1
    }
    fn write32(&mut self, _addr: u32, _val: u32) -> u32 {
        1
    }
    fn peek32(&self, addr: u32) -> u32 {
        self.bus.peek32_raw(addr)
    }
    fn peek16(&self, addr: u32) -> u16 {
        self.bus.peek16_raw(addr)
    }
    fn peek8(&self, addr: u32) -> u8 {
        self.bus.peek8(addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bios_read_latch_protection_enforced_when_pc_outside_bios() {
        let mut bus = GbaBus::new();
        // Outside BIOS (`PC >= 0x4000`), reading `0x0000_0000` returns the protected latch, not vector!
        bus.pc_shadow = 0x0800_0000;
        let (outside_val, _) = bus.read32(0x0000_0008);
        assert_eq!(outside_val, BIOS_LATCH_POST_BOOT);

        // Inside BIOS (`PC < 0x4000`), reading `0x0000_0008` returns actual BIOS word & updates latch!
        bus.pc_shadow = 0x0000_0010;
        let (inside_val, _) = bus.read32(0x0000_0008);
        assert_eq!(inside_val, hle_bios_word(0x0000_0008));
        assert_eq!(bus.bios_read_latch, inside_val);

        // Return outside BIOS -> latch persists!
        bus.pc_shadow = 0x0800_0004;
        let (latched, _) = bus.read32(0x0000_0000);
        assert_eq!(latched, inside_val);
    }

    #[test]
    fn waitcnt_waitstates_and_cascading_timers() {
        let mut bus = GbaBus::new();
        // Default WAITCNT = 0: WS0 N=5, S=3; SRAM=5
        assert_eq!(bus.read16(0x0800_0000).1, 5);
        assert_eq!(bus.read16(0x0800_0002).1, 3);
        assert_eq!(bus.read8(0x0E00_0000).1, 5);

        // Configure fast WS0 (N=3, S=2, prefetch ON) and SRAM=3
        bus.write16(0x0400_0204, 0x401A); // bits 0..1=2(SRAM 3), 2..3=2(WS0 N=3), 4=1(WS0 S=2), 14=1(prefetch)
        assert_eq!(bus.read8(0x0E00_0000).1, 3);
        assert_eq!(bus.fetch16(0x0800_0000).1, 3);
        // Prefetch hit on sequential instruction fetch = 1 cycle!
        assert_eq!(bus.fetch16(0x0800_0002).1, 1);

        // Cascading timers: TM0 reload=0xFFF0 (/1, start), TM1 reload=0xFFFE (cascade+IRQ+start)
        bus.write16(0x0400_0100, 0xFFF0);
        bus.write16(0x0400_0102, 0x0080);
        bus.write16(0x0400_0104, 0xFFFE);
        bus.write16(0x0400_0106, 0x00C4);
        bus.tick_timers_and_audio(32); // 2 TM0 overflows -> 1 TM1 overflow + TIMER1 IRQ!
        assert_ne!(bus.if_reg & irq_bits::TIMER1, 0);
    }
}
