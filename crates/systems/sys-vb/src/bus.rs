// SPDX-License-Identifier: MIT
//! Hardware 27-bit mirrored Virtual Boy system bus ([`VbBus`]) implementing
//! [`wasmulator_cpu_v810::V810Bus`] with zero dynamic dispatch (`dyn`) in hot paths:
//! - Region `0` (`$0000_0000..$00FF_FFFF`): VIP (`256 KiB` DRAM/VRAM + Control Regs `$5F800..$5F87E`)
//! - Region `1` (`$0100_0000..$01FF_FFFF`): VSU (`$0000..$05FF` Wave/Mod RAM + 6-ch regs + `$580` SSTOP)
//! - Region `2` (`$0200_0000..$02FF_FFFF`): Hardware Control Regs (Link, Gamepad `SDLR/SDHR/SCR`,
//!   16-bit Timer `TLR/THR/TCR`, Wait Control `WCR`)
//! - Region `5` (`$0500_0000..$05FF_FFFF`): `64 KiB` Work RAM (mirrored, 4 KiB dirty-page tracked)
//! - Region `6` (`$0600_0000..$06FF_FFFF`): Cartridge Battery SRAM (`8 KiB` – `64 KiB`)
//! - Region `7` (`$0700_0000..$07FF_FFFF`): Cartridge ROM (up to `16 MiB`, mirrored for `$FFFF_FFF0`)
//! - Hardware Interrupt Priority: Gamepad (0) < Timer (1) < Exp (2) < Link (3) < VIP (4).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use wasmulator_core_api::{CheatEntry, CheatKind, CheatWidth};
use wasmulator_cpu_v810::{irq_vector, AccessWidth, V810Bus, PAGE_MASK};
use wasmulator_runtime::{
    DirtyPageBitset, VB_CHEAT_REGION_SRAM, VB_CHEAT_REGION_WRAM, VB_SRAM_MASK, VB_WRAM_MASK,
};

use crate::input::VbGamepad;
use crate::media::VbCartridge;
use crate::sram::VbSram;
use crate::timer::{VbMiscHwRegs, VbTimer};
use crate::vip::{VbVip, VIP_DRAM_BYTES, VIP_TOTAL_RAM_BYTES, VIP_VRAM_BYTES};
use crate::vsu::VbVsu;

/// Nintendo Virtual Boy Work RAM size (`64 KiB` = `16` 4 KiB pages).
pub const VB_WRAM_BYTES: usize = 64 * 1024;

/// Total dirty-page tracked guest RAM bytes in `"MAIN_RAM"` (`64 KiB WRAM + 256 KiB VIP = 320 KiB`).
pub const VB_MAIN_RAM_TRACKED_BYTES: usize = VB_WRAM_BYTES + VIP_TOTAL_RAM_BYTES;

/// Total 4 KiB pages tracked by [`DirtyPageBitset`] (`80` pages).
pub const VB_MAIN_RAM_PAGES: usize = VB_MAIN_RAM_TRACKED_BYTES / 4096;

/// Dirty-page base index for WRAM (`pages 0..16`).
pub const DIRTY_PAGE_WRAM_BASE: usize = 0;

/// Dirty-page base index for VIP DRAM (`pages 16..48`: `L0/L1/R0/R1` + Character RAM).
pub const DIRTY_PAGE_VIP_DRAM_BASE: usize = 16;

/// Dirty-page base index for VIP VRAM (`pages 48..80`: BGMaps/Param/Worlds/ColTable/OAM).
pub const DIRTY_PAGE_VIP_VRAM_BASE: usize = 48;

/// Hardware 27-bit Virtual Boy address mask (`A26..A0`).
pub const VB_BUS_ADDR_MASK: u32 = 0x07FF_FFFF;

/// Concrete static-dispatch Nintendo Virtual Boy bus implementing [`V810Bus`].
pub struct VbBus {
    /// `64 KiB` Work RAM (`$0500_0000..$05FF_FFFF` mirrored).
    pub wram: Box<[u8; VB_WRAM_BYTES]>,
    /// VIP (Virtual Image Processor, Region 0).
    pub vip: VbVip,
    /// VSU (Virtual Sound Unit, Region 1).
    pub vsu: VbVsu,
    /// Gamepad Serial Controller (`SDLR`/`SDHR`/`SCR`, Region 2).
    pub gamepad: VbGamepad,
    /// Hardware 16-bit Programmable Timer (`TLR`/`THR`/`TCR`, Region 2).
    pub timer: VbTimer,
    /// Link Port stub + Wait Control Register (`CCR..CDRR`, `WCR`, Region 2).
    pub misc_hw: VbMiscHwRegs,
    /// Cartridge Battery SRAM (`8 KiB` – `64 KiB`, Region 6).
    pub sram: VbSram,
    /// Mounted Cartridge ROM (up to `16 MiB`, Region 7).
    pub cart: VbCartridge,
    /// 4 KiB write-watch bitset covering `WRAM + VIP DRAM + VIP VRAM` (`80` pages).
    pub dirty_pages: DirtyPageBitset,
    /// Requests early yield out of `V810BlockCache::execute_block` when IRQ/timer state changes.
    pub yield_requested: bool,
    /// Last CPU cycle timestamp synced into the VSU (enables exact cycle-accurate mid-slice writes).
    pub vsu_last_sync_cycles: u64,
    /// Latest CPU cycle timestamp observed before a bus store instruction.
    pub cpu_cycle_cursor: u64,
    /// Optional memory breakpoint / debug probe trace flag (off during normal `run_frame`).
    pub track_mem_access: bool,
    /// Recorded memory accesses `(cpu_id, addr, value, is_write)` for debug stepping.
    pub step_mem_accesses: Vec<(u8, u32, u32, bool)>,
}

impl VbBus {
    /// Constructs a new Virtual Boy system bus mounted with `cart`.
    pub fn new(cart: VbCartridge) -> Self {
        Self {
            wram: vec![0u8; VB_WRAM_BYTES]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            vip: VbVip::new(),
            vsu: VbVsu::new(),
            gamepad: VbGamepad::new(),
            timer: VbTimer::new(),
            misc_hw: VbMiscHwRegs::new(),
            sram: VbSram::new(),
            cart,
            dirty_pages: DirtyPageBitset::new(VB_MAIN_RAM_PAGES),
            yield_requested: false,
            vsu_last_sync_cycles: 0,
            cpu_cycle_cursor: 0,
            track_mem_access: false,
            step_mem_accesses: Vec::new(),
        }
    }

    /// Resets volatile bus memory and peripherals (preserves mounted cartridge ROM & battery SRAM).
    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.wram.fill(0);
        }
        self.vip.reset();
        self.vsu.reset();
        self.gamepad.reset();
        self.timer.reset();
        self.misc_hw.reset();
        self.yield_requested = false;
        self.vsu_last_sync_cycles = 0;
        self.cpu_cycle_cursor = 0;
        self.step_mem_accesses.clear();
        self.dirty_pages.mark_all_dirty();
    }

    /// Lazily advances the VSU up to `target_cycles` before mutating VSU registers or at slice end.
    #[inline]
    pub fn catch_up_vsu(&mut self, target_cycles: u64) {
        let delta = target_cycles.saturating_sub(self.vsu_last_sync_cycles);
        if delta > 0 {
            self.vsu_last_sync_cycles = target_cycles;
            self.vsu
                .advance_cycles(delta.min(u64::from(u32::MAX)) as u32);
        }
    }

    /// Reads 1 byte from Region 2 Hardware Control Registers (`$0200_0000..$02FF_FFFF`).
    #[inline]
    fn read_hw_reg8(&self, addr: u32) -> u8 {
        match addr & 0x3F {
            0x00 => self.misc_hw.read_ccr(),
            0x04 => self.misc_hw.ccsr,
            0x08 => self.misc_hw.cdtr,
            0x0C => self.misc_hw.cdrr,
            0x10 => self.gamepad.read_sdlr(),
            0x14 => self.gamepad.read_sdhr(),
            0x18 => self.timer.read_tlr(),
            0x1C => self.timer.read_thr(),
            0x20 => self.timer.read_tcr(),
            0x24 => self.misc_hw.read_wcr(),
            0x28 => self.gamepad.read_scr(),
            _ => 0xFF,
        }
    }

    /// Writes 1 byte to Region 2 Hardware Control Registers (`$0200_0000..$02FF_FFFF`).
    #[inline]
    fn write_hw_reg8(&mut self, addr: u32, val: u8) {
        match addr & 0x3F {
            0x00 => {
                self.yield_requested |= self.misc_hw.write_ccr(val);
            }
            0x04 => self.misc_hw.ccsr = val,
            0x08 => self.misc_hw.cdtr = val,
            0x18 => {
                self.timer.write_tlr(val);
                if self.timer.enabled() {
                    self.yield_requested = true;
                }
            }
            0x1C => {
                self.timer.write_thr(val);
                if self.timer.enabled() {
                    self.yield_requested = true;
                }
            }
            0x20 => {
                self.yield_requested |= self.timer.write_tcr(val);
            }
            0x24 => self.misc_hw.write_wcr(val),
            0x28 => {
                self.yield_requested |= self.gamepad.write_scr(val);
            }
            _ => {}
        }
    }

    /// Side-effect-free 8-bit bus peek (used by disassembler, `DebugInspector`, and trace probes).
    pub fn peek8(&self, addr: u32) -> u8 {
        let masked = addr & VB_BUS_ADDR_MASK;
        match masked >> 24 {
            0 => self.vip.read8(masked),
            1 => self.vsu.read8(masked),
            2 => self.read_hw_reg8(masked),
            5 => self.wram[(masked as usize) & (VB_WRAM_BYTES - 1)],
            6 => self.sram.read8(masked as usize),
            7 => self.cart.read8(masked),
            _ => 0,
        }
    }

    /// Side-effect-free 16-bit bus peek (halfword-aligned).
    #[inline]
    pub fn peek16_bus(&self, addr: u32) -> u16 {
        let masked = (addr & !1) & VB_BUS_ADDR_MASK;
        match masked >> 24 {
            0 => self.vip.read16(masked),
            1 => u16::from(self.vsu.read8(masked)),
            2 => u16::from(self.read_hw_reg8(masked)),
            5 => {
                let off = (masked as usize) & (VB_WRAM_BYTES - 2);
                u16::from_le_bytes([self.wram[off], self.wram[off + 1]])
            }
            6 => self.sram.read16(masked as usize),
            7 => self.cart.read16(masked),
            _ => 0,
        }
    }

    /// Side-effect-free 32-bit bus peek (word-aligned).
    #[inline]
    pub fn peek32_bus(&self, addr: u32) -> u32 {
        let masked = (addr & !3) & VB_BUS_ADDR_MASK;
        match masked >> 24 {
            0 => self.vip.read32(masked),
            1 => u32::from(self.vsu.read8(masked)),
            2 => u32::from(self.read_hw_reg8(masked)),
            5 => {
                let off = (masked as usize) & (VB_WRAM_BYTES - 4);
                u32::from_le_bytes([
                    self.wram[off],
                    self.wram[off + 1],
                    self.wram[off + 2],
                    self.wram[off + 3],
                ])
            }
            6 => self.sram.read32(masked as usize),
            7 => self.cart.read32(masked),
            _ => 0,
        }
    }

    /// Applies one decoded `VbCheatDecoder` `CheatKind::RamWrite` entry to WRAM or Battery SRAM.
    pub fn apply_ram_cheat_entry(&mut self, entry: &CheatEntry) {
        if !entry.enabled {
            return;
        }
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

        match region_id {
            VB_CHEAT_REGION_WRAM => {
                let off = (addr & VB_WRAM_MASK) as usize;
                match width {
                    CheatWidth::U8 => {
                        if let Some(cmp) = compare {
                            if u32::from(self.wram[off]) != (cmp & 0xFF) {
                                return;
                            }
                        }
                        self.wram[off] = (value & 0xFF) as u8;
                        self.dirty_pages
                            .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> 12));
                    }
                    CheatWidth::U16 => {
                        let a = off & !1;
                        let cur = u16::from_le_bytes([self.wram[a], self.wram[a + 1]]);
                        if let Some(cmp) = compare {
                            if u32::from(cur) != (cmp & 0xFFFF) {
                                return;
                            }
                        }
                        let b = ((value & 0xFFFF) as u16).to_le_bytes();
                        self.wram[a] = b[0];
                        self.wram[a + 1] = b[1];
                        self.dirty_pages
                            .mark_dirty(DIRTY_PAGE_WRAM_BASE + (a >> 12));
                    }
                    CheatWidth::U32 => {
                        let a = off & !3;
                        let cur = u32::from_le_bytes([
                            self.wram[a],
                            self.wram[a + 1],
                            self.wram[a + 2],
                            self.wram[a + 3],
                        ]);
                        if let Some(cmp) = compare {
                            if cur != cmp {
                                return;
                            }
                        }
                        let b = value.to_le_bytes();
                        self.wram[a..a + 4].copy_from_slice(&b);
                        self.dirty_pages
                            .mark_dirty(DIRTY_PAGE_WRAM_BASE + (a >> 12));
                    }
                }
            }
            VB_CHEAT_REGION_SRAM => {
                let off = (addr & VB_SRAM_MASK) as usize;
                match width {
                    CheatWidth::U8 => {
                        if let Some(cmp) = compare {
                            if u32::from(self.sram.read8(off)) != (cmp & 0xFF) {
                                return;
                            }
                        }
                        self.sram.write8(off, (value & 0xFF) as u8);
                    }
                    CheatWidth::U16 => {
                        let a = off & !1;
                        if let Some(cmp) = compare {
                            if u32::from(self.sram.read16(a)) != (cmp & 0xFFFF) {
                                return;
                            }
                        }
                        self.sram.write16(a, (value & 0xFFFF) as u16);
                    }
                    CheatWidth::U32 => {
                        let a = off & !3;
                        if let Some(cmp) = compare {
                            if self.sram.read32(a) != cmp {
                                return;
                            }
                        }
                        self.sram.write32(a, value);
                    }
                }
            }
            _ => {}
        }
    }

    #[inline(always)]
    fn record_access(&mut self, addr: u32, val: u32, is_write: bool) {
        if self.track_mem_access {
            self.step_mem_accesses
                .push((0, addr & VB_BUS_ADDR_MASK, val, is_write));
        }
    }

    /// Slices concatenated into `"MAIN_RAM"` (`WRAM 64 KiB + VIP DRAM 128 KiB + VIP VRAM 128 KiB`).
    #[inline]
    pub fn main_ram_slices(&self) -> [&[u8]; 3] {
        [
            self.wram.as_slice(),
            self.vip.dram.as_slice(),
            self.vip.vram.as_slice(),
        ]
    }

    /// Restores `"MAIN_RAM"` bytes (`320 KiB`) cleanly.
    pub fn restore_main_ram_bytes(&mut self, bytes: &[u8]) {
        debug_assert_eq!(bytes.len(), VB_MAIN_RAM_TRACKED_BYTES);
        let mut off = 0usize;
        self.wram.copy_from_slice(&bytes[off..off + VB_WRAM_BYTES]);
        off += VB_WRAM_BYTES;
        self.vip
            .dram
            .copy_from_slice(&bytes[off..off + VIP_DRAM_BYTES]);
        off += VIP_DRAM_BYTES;
        self.vip
            .vram
            .copy_from_slice(&bytes[off..off + VIP_VRAM_BYTES]);
    }
}

impl V810Bus for VbBus {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        let masked = addr & VB_BUS_ADDR_MASK;
        let val = match masked >> 24 {
            0 => self.vip.read8(masked),
            // Real VSU hardware (Region 1) is write-only; CPU reads return 0 (`peek8` retains inspection).
            1 => 0,
            2 => self.read_hw_reg8(masked),
            5 => self.wram[(masked as usize) & (VB_WRAM_BYTES - 1)],
            6 => self.sram.read8(masked as usize),
            7 => self.cart.read8(masked),
            _ => 0,
        };
        self.record_access(masked, u32::from(val), false);
        val
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        let masked = (addr & !1) & VB_BUS_ADDR_MASK;
        let val = match masked >> 24 {
            0 => self.vip.read16(masked),
            1 => 0,
            2 => u16::from(self.read_hw_reg8(masked)),
            5 => {
                let off = (masked as usize) & (VB_WRAM_BYTES - 2);
                u16::from_le_bytes([self.wram[off], self.wram[off + 1]])
            }
            6 => self.sram.read16(masked as usize),
            7 => self.cart.read16(masked),
            _ => 0,
        };
        self.record_access(masked, u32::from(val), false);
        val
    }

    #[inline]
    fn read32(&mut self, addr: u32) -> u32 {
        let masked = (addr & !3) & VB_BUS_ADDR_MASK;
        let val = match masked >> 24 {
            0 => self.vip.read32(masked),
            1 => 0,
            2 => u32::from(self.read_hw_reg8(masked)),
            5 => {
                let off = (masked as usize) & (VB_WRAM_BYTES - 4);
                u32::from_le_bytes([
                    self.wram[off],
                    self.wram[off + 1],
                    self.wram[off + 2],
                    self.wram[off + 3],
                ])
            }
            6 => self.sram.read32(masked as usize),
            7 => self.cart.read32(masked),
            _ => 0,
        };
        self.record_access(masked, val, false);
        val
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        let masked = addr & VB_BUS_ADDR_MASK;
        self.record_access(masked, u32::from(val), true);
        match masked >> 24 {
            0 => {
                if self.vip.write8(
                    masked,
                    val,
                    &mut self.dirty_pages,
                    DIRTY_PAGE_VIP_DRAM_BASE,
                    DIRTY_PAGE_VIP_VRAM_BASE,
                ) {
                    self.yield_requested = true;
                }
            }
            1 => {
                self.catch_up_vsu(self.cpu_cycle_cursor);
                self.vsu.write8(masked, val);
            }
            2 => self.write_hw_reg8(masked, val),
            5 => {
                let off = (masked as usize) & (VB_WRAM_BYTES - 1);
                self.wram[off] = val;
                self.dirty_pages
                    .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> 12));
            }
            6 => self.sram.write8(masked as usize, val),
            _ => {}
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        let masked = (addr & !1) & VB_BUS_ADDR_MASK;
        self.record_access(masked, u32::from(val), true);
        match masked >> 24 {
            0 => {
                if self.vip.write16(
                    masked,
                    val,
                    &mut self.dirty_pages,
                    DIRTY_PAGE_VIP_DRAM_BASE,
                    DIRTY_PAGE_VIP_VRAM_BASE,
                ) {
                    self.yield_requested = true;
                }
            }
            1 => {
                self.catch_up_vsu(self.cpu_cycle_cursor);
                self.vsu.write8(masked, (val & 0xFF) as u8);
            }
            2 => self.write_hw_reg8(masked, (val & 0xFF) as u8),
            5 => {
                let off = (masked as usize) & (VB_WRAM_BYTES - 2);
                let bytes = val.to_le_bytes();
                self.wram[off] = bytes[0];
                self.wram[off + 1] = bytes[1];
                self.dirty_pages
                    .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> 12));
            }
            6 => self.sram.write16(masked as usize, val),
            _ => {}
        }
    }

    #[inline]
    fn write32(&mut self, addr: u32, val: u32) {
        let masked = (addr & !3) & VB_BUS_ADDR_MASK;
        self.record_access(masked, val, true);
        match masked >> 24 {
            0 => {
                if self.vip.write32(
                    masked,
                    val,
                    &mut self.dirty_pages,
                    DIRTY_PAGE_VIP_DRAM_BASE,
                    DIRTY_PAGE_VIP_VRAM_BASE,
                ) {
                    self.yield_requested = true;
                }
            }
            1 => {
                self.catch_up_vsu(self.cpu_cycle_cursor);
                self.vsu.write8(masked, (val & 0xFF) as u8);
            }
            2 => self.write_hw_reg8(masked, (val & 0xFF) as u8),
            5 => {
                let off = (masked as usize) & (VB_WRAM_BYTES - 4);
                self.wram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                self.dirty_pages
                    .mark_dirty(DIRTY_PAGE_WRAM_BASE + (off >> 12));
            }
            6 => self.sram.write32(masked as usize, val),
            _ => {}
        }
    }

    #[inline(always)]
    fn peek16(&self, addr: u32) -> u16 {
        self.peek16_bus(addr)
    }

    #[inline(always)]
    fn peek32(&self, addr: u32) -> u32 {
        self.peek32_bus(addr)
    }

    #[inline]
    fn wait_cycles(&self, addr: u32, width: AccessWidth, _is_write: bool) -> u32 {
        let region = (addr & VB_BUS_ADDR_MASK) >> 24;
        match region {
            // Region 0 (VIP 16-bit bus): ~4 wait cycles (byte/halfword), ~5 (word).
            0 => match width {
                AccessWidth::Word => 5,
                AccessWidth::Byte | AccessWidth::Halfword => 4,
            },
            4 => self.misc_hw.exp_wait_cycles(),
            // Region 6 (Cartridge Battery SRAM): 1 wait cycle (byte/halfword), 2 (word).
            6 => match width {
                AccessWidth::Word => 2,
                AccessWidth::Byte | AccessWidth::Halfword => 1,
            },
            7 => self.misc_hw.rom_wait_cycles(),
            _ => 0,
        }
    }

    #[inline]
    fn fetch_wait_cycles(&self, addr: u32) -> u32 {
        let region = (addr & VB_BUS_ADDR_MASK) >> 24;
        match region {
            0 => 4,
            4 => self.misc_hw.exp_wait_cycles(),
            6 => 1,
            7 => self.misc_hw.rom_wait_cycles(),
            _ => 0,
        }
    }

    /// Hardware Virtual Boy Interrupt Priority:
    /// VIP (Level 4) > Link (Level 3) > Exp (Level 2) > Timer (Level 1) > Gamepad (Level 0).
    #[inline]
    fn pending_irq(&self) -> Option<(u8, u32)> {
        if self.vip.irq_active() {
            Some((4, irq_vector(4)))
        } else if self.misc_hw.link_irq_active() {
            Some((3, irq_vector(3)))
        } else if self.timer.irq_active() {
            Some((1, irq_vector(1)))
        } else if self.gamepad.irq_active() {
            Some((0, irq_vector(0)))
        } else {
            None
        }
    }

    #[inline(always)]
    fn should_yield(&self) -> bool {
        self.yield_requested
    }

    #[inline(always)]
    fn canonical_smc_page(&self, addr: u32) -> u32 {
        let masked = addr & VB_BUS_ADDR_MASK;
        match masked >> 24 {
            // 64 KiB WRAM mirrored across `$0500_0000..$05FF_FFFF`.
            5 => 0x0500_0000 | (masked & 0x0000_F000),
            // Up to 64 KiB SRAM mirrored across `$0600_0000..$06FF_FFFF`.
            6 => 0x0600_0000 | (masked & 0x0000_F000),
            // 512 KiB VIP address space mirrored across `$0000_0000..$00FF_FFFF`.
            0 => masked & 0x0007_F000,
            _ => masked & PAGE_MASK,
        }
    }

    #[inline(always)]
    fn on_store_cycles(&mut self, cycles: u64) {
        self.cpu_cycle_cursor = cycles;
    }
}
