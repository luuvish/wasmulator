// SPDX-License-Identifier: MIT
//! Complete Nintendo 64 physical memory map & static-dispatch bus (`N64Bus`):
//! - `4 MiB` standard / `8 MiB` Expansion Pak Big-Endian RDRAM (`RdramMemory` implementing
//!   [`RcpMemory`] with 4 KiB [`DirtyPageBitset`] write-watch for O(dirty) Rewind AND CPU SMC
//!   page invalidation).
//! - **RDRAM Regs** (`0x03F0_0000`) & **RI** (`0x0470_0000`)
//! - **SP / DP Bridge** (`0x0400_0000..=0x041F_FFFF`) wrapping `wasmulator-n64-rcp::Rcp`
//! - **MI** (`0x0430_0000`: `MI_MODE`, `MI_VERSION = 0x0202_0102`, `MI_INTR`, `MI_INTR_MASK`)
//!   routing SP/SI/AI/VI/PI/DP interrupts to VR4300i `Cause.IP2`
//! - **VI** (`0x0440_0000`), **AI** (`0x0450_0000`), **PI** (`0x0460_0000`), **SI / PIF**
//!   (`0x0480_0000` + `0x1FC0_0000..=0x1FC0_07FF`)
//! - **Cartridge Domain 2** (`0x0800_0000`: SRAM `32 KiB` / FlashRAM `128 KiB`) and **Domain 1**
//!   (`0x1000_0000`: normalized big-endian `.z64`/`.v64`/`.n64` ROM via [`CartridgeRom`]).

use serde::{Deserialize, Serialize};
use wasmulator_cpu_mips_vr4300i::BusVr4300;
use wasmulator_n64_rcp::{sp_mmio, sp_status_write, Rcp, RcpMemory, RDRAM_ADDR_MASK};
use wasmulator_runtime::{DirtyPageBitset, PAGE_SHIFT, PAGE_SIZE};

use crate::ai::AudioInterface;
use crate::cart::{CartSave, CartridgeRom};
use crate::pif::{PifController, PIF_RAM_BYTES};
use crate::profile::{N64Config, N64_RDRAM_4MB, N64_RDRAM_8MB};
use crate::vi::VideoInterface;

/// Canonical N64 RCP 2.0 `MI_VERSION` hardware identifier (`0x0202_0102`).
pub const MI_VERSION_VALUE: u32 = 0x0202_0102;

/// `MI_INTR` / `MI_INTR_MASK` bit definitions (`0x0430_0008` / `0x0430_000C`).
pub mod mi_intr {
    pub const SP: u32 = 1 << 0;
    pub const SI: u32 = 1 << 1;
    pub const AI: u32 = 1 << 2;
    pub const VI: u32 = 1 << 3;
    pub const PI: u32 = 1 << 4;
    pub const DP: u32 = 1 << 5;
    pub const ALL: u32 = SP | SI | AI | VI | PI | DP;
}

/// Peripheral Interface (`PI`, `0x0460_0000..=0x0460_0030`) register state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PiRegs {
    pub dram_addr: u32,
    pub cart_addr: u32,
    pub rd_len: u32,
    pub wr_len: u32,
    pub bsd_dom1_lat: u32,
    pub bsd_dom1_pwd: u32,
    pub bsd_dom1_pgs: u32,
    pub bsd_dom1_rls: u32,
    pub bsd_dom2_lat: u32,
    pub bsd_dom2_pwd: u32,
    pub bsd_dom2_pgs: u32,
    pub bsd_dom2_rls: u32,
}

impl Default for PiRegs {
    fn default() -> Self {
        Self {
            dram_addr: 0,
            cart_addr: 0,
            rd_len: 0,
            wr_len: 0,
            bsd_dom1_lat: 0x40,
            bsd_dom1_pwd: 0x12,
            bsd_dom1_pgs: 0x07,
            bsd_dom1_rls: 0x03,
            bsd_dom2_lat: 0x05,
            bsd_dom2_pwd: 0x0C,
            bsd_dom2_pgs: 0x0D,
            bsd_dom2_rls: 0x02,
        }
    }
}

/// RDRAM Interface (`RI`, `0x0470_0000..=0x0470_001C`) register state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiRegs {
    pub mode: u32,
    pub config: u32,
    pub current_load: u32,
    pub select: u32,
    pub refresh: u32,
    pub latency: u32,
    pub rerror: u32,
    pub werror: u32,
}

impl Default for RiRegs {
    fn default() -> Self {
        Self {
            mode: 0x0000_000E,
            config: 0x0000_0040,
            current_load: 0,
            select: 0x0000_0014,
            refresh: 0x0006_3634,
            latency: 0,
            rerror: 0,
            werror: 0,
        }
    }
}

/// Serializable peripheral & MMIO snapshot stored in the `"PERIPH"` SaveState TLV section.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct N64PeripheralsSnapshot {
    pub mi_mode: u32,
    pub mi_intr: u32,
    pub mi_intr_mask: u32,
    pub rdram_regs: [u32; 10],
    pub ri: RiRegs,
    pub pi: PiRegs,
    pub vi: VideoInterface,
    pub ai: AudioInterface,
    pub pif: PifController,
    pub cart_save: CartSave,
}

/// Fastmem RDRAM backing store (`4 MiB` or `8 MiB`) with integrated 4 KiB [`DirtyPageBitset`]
/// write-watching and CPU self-modifying-code (`smc_pages`) tracking.
///
/// Implements [`RcpMemory`] directly for zero-`dyn` RSP/RDP DMA and software rasterization.
#[derive(Clone, Debug)]
pub struct RdramMemory {
    pub rdram: Vec<u8>,
    /// 4 KiB dirty-page write-watch bitset consumed by `Machine::take_dirty_pages` / Rewind.
    pub dirty_pages: DirtyPageBitset,
    /// Last 4 KiB page index marked dirty since the last `take_dirty_pages` / clear (fast-path
    /// elides redundant bitset stores during sequential framebuffer/stack fills).
    pub last_dirty_page: usize,
    /// 4 KiB SMC invalidation bitset flushed into CPU Stage 1 / Stage 2A / Stage 2B caches.
    pub smc_pages: Vec<u64>,
    pub smc_any: bool,
    pub sp_dmem_icache_dirty: bool,
    pub sp_imem_icache_dirty: bool,
    pub full_icache_dirty: bool,
    /// Optional memory access tracker enabled only during active read/write breakpoint debugging.
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u32, u32, bool)>,
}

impl RdramMemory {
    pub fn new(byte_len: usize) -> Self {
        let len = if byte_len <= N64_RDRAM_4MB {
            N64_RDRAM_4MB
        } else {
            N64_RDRAM_8MB
        };
        let pages = len.div_ceil(PAGE_SIZE);
        let words = pages.div_ceil(64);
        Self {
            rdram: vec![0u8; len],
            dirty_pages: DirtyPageBitset::new(pages),
            last_dirty_page: usize::MAX,
            smc_pages: vec![0u64; words],
            smc_any: false,
            sp_dmem_icache_dirty: false,
            sp_imem_icache_dirty: false,
            full_icache_dirty: true,
            track_mem_access: false,
            last_mem_access: None,
        }
    }

    pub fn resize(&mut self, byte_len: usize) {
        let target = if byte_len <= N64_RDRAM_4MB {
            N64_RDRAM_4MB
        } else {
            N64_RDRAM_8MB
        };
        if self.rdram.len() != target {
            *self = Self::new(target);
        }
    }

    pub fn clear(&mut self) {
        self.rdram.fill(0);
        self.mark_all_dirty();
    }

    /// Marks a 4 KiB RDRAM page dirty for Rewind XOR-delta tracking ONLY (used by CPU stores
    /// and RDP rasterization, since CPU executors already invalidate their own stored pages).
    #[inline(always)]
    pub fn mark_rewind_page_dirty(&mut self, page_idx: usize) {
        if page_idx != self.last_dirty_page {
            self.last_dirty_page = page_idx;
            self.dirty_pages.mark_dirty(page_idx);
        }
    }

    /// Marks a 4 KiB RDRAM page dirty for BOTH Rewind tracking AND CPU SMC cache invalidation
    /// (used by external DMA writers, cheats, and debugger writes).
    #[inline(always)]
    pub fn mark_page_dirty(&mut self, page_idx: usize) {
        self.last_dirty_page = page_idx;
        self.dirty_pages.mark_dirty(page_idx);
        let w = page_idx >> 6;
        if let Some(slot) = self.smc_pages.get_mut(w) {
            *slot |= 1u64 << (page_idx & 63);
            self.smc_any = true;
        }
    }

    #[inline(always)]
    pub fn mark_range_dirty(&mut self, start: usize, len: usize) {
        if len == 0 || start >= self.rdram.len() {
            return;
        }
        let end = start.saturating_add(len).min(self.rdram.len());
        let p0 = start >> PAGE_SHIFT;
        let p1 = (end - 1) >> PAGE_SHIFT;
        for p in p0..=p1 {
            self.mark_page_dirty(p);
        }
    }

    pub fn mark_all_dirty(&mut self) {
        self.dirty_pages.mark_all_dirty();
        self.last_dirty_page = usize::MAX;
        self.full_icache_dirty = true;
        self.smc_any = false;
        self.sp_dmem_icache_dirty = false;
        self.sp_imem_icache_dirty = false;
        self.smc_pages.fill(0);
    }

    #[inline(always)]
    pub fn take_dirty_pages_into(&mut self, out_bitset: &mut [u64]) {
        self.dirty_pages.take_into(out_bitset);
        self.last_dirty_page = usize::MAX;
    }

    #[inline(always)]
    pub fn read_rdram_u8(&self, offset: usize) -> u8 {
        self.rdram.get(offset).copied().unwrap_or(0)
    }

    #[inline(always)]
    pub fn read_rdram_u16_be(&self, offset: usize) -> u16 {
        if let Some(bytes) = self.rdram.get(offset..offset + 2) {
            u16::from_be_bytes([bytes[0], bytes[1]])
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn read_rdram_u32_be(&self, offset: usize) -> u32 {
        if let Some(bytes) = self.rdram.get(offset..offset + 4) {
            u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn write_rdram_u8(&mut self, offset: usize, val: u8) {
        if let Some(slot) = self.rdram.get_mut(offset) {
            *slot = val;
            self.mark_rewind_page_dirty(offset >> PAGE_SHIFT);
        }
    }

    #[inline(always)]
    pub fn write_rdram_u16_be(&mut self, offset: usize, val: u16) {
        if let Some(dst) = self.rdram.get_mut(offset..offset + 2) {
            dst.copy_from_slice(&val.to_be_bytes());
            let p0 = offset >> PAGE_SHIFT;
            self.mark_rewind_page_dirty(p0);
            let p1 = (offset + 1) >> PAGE_SHIFT;
            if p1 != p0 {
                self.mark_rewind_page_dirty(p1);
            }
        }
    }

    /// Fast-path for 2-byte-aligned RDRAM halfword stores (cannot cross a 4 KiB page boundary).
    #[inline(always)]
    pub fn write_rdram_u16_be_aligned(&mut self, offset: usize, val: u16) {
        if let Some(dst) = self.rdram.get_mut(offset..offset + 2) {
            dst.copy_from_slice(&val.to_be_bytes());
            self.mark_rewind_page_dirty(offset >> PAGE_SHIFT);
        }
    }

    #[inline(always)]
    pub fn write_rdram_u32_be(&mut self, offset: usize, val: u32) {
        if let Some(dst) = self.rdram.get_mut(offset..offset + 4) {
            dst.copy_from_slice(&val.to_be_bytes());
            let p0 = offset >> PAGE_SHIFT;
            self.mark_rewind_page_dirty(p0);
            let p1 = (offset + 3) >> PAGE_SHIFT;
            if p1 != p0 {
                self.mark_rewind_page_dirty(p1);
            }
        }
    }

    /// Fast-path for 4-byte-aligned RDRAM word stores (cannot cross a 4 KiB page boundary).
    #[inline(always)]
    pub fn write_rdram_u32_be_aligned(&mut self, offset: usize, val: u32) {
        if let Some(dst) = self.rdram.get_mut(offset..offset + 4) {
            dst.copy_from_slice(&val.to_be_bytes());
            self.mark_rewind_page_dirty(offset >> PAGE_SHIFT);
        }
    }

    /// Writes a big-endian byte/halfword/word and marks BOTH Rewind and CPU SMC dirty bits
    /// (used by cheats and external code patches).
    #[inline(always)]
    pub fn write_rdram_u8_smc(&mut self, offset: usize, val: u8) {
        if let Some(slot) = self.rdram.get_mut(offset) {
            *slot = val;
            self.mark_page_dirty(offset >> PAGE_SHIFT);
        }
    }

    #[inline(always)]
    pub fn write_rdram_u16_be_smc(&mut self, offset: usize, val: u16) {
        if offset + 1 < self.rdram.len() {
            let b = val.to_be_bytes();
            self.rdram[offset] = b[0];
            self.rdram[offset + 1] = b[1];
            let p0 = offset >> PAGE_SHIFT;
            self.mark_page_dirty(p0);
            let p1 = (offset + 1) >> PAGE_SHIFT;
            if p1 != p0 {
                self.mark_page_dirty(p1);
            }
        }
    }

    #[inline(always)]
    pub fn write_rdram_u32_be_smc(&mut self, offset: usize, val: u32) {
        if offset + 3 < self.rdram.len() {
            let b = val.to_be_bytes();
            self.rdram[offset..offset + 4].copy_from_slice(&b);
            let p0 = offset >> PAGE_SHIFT;
            self.mark_page_dirty(p0);
            let p1 = (offset + 3) >> PAGE_SHIFT;
            if p1 != p0 {
                self.mark_page_dirty(p1);
            }
        }
    }

    pub fn write_rdram_block(&mut self, offset: usize, src: &[u8]) {
        if offset >= self.rdram.len() || src.is_empty() {
            return;
        }
        let avail = (self.rdram.len() - offset).min(src.len());
        self.rdram[offset..offset + avail].copy_from_slice(&src[..avail]);
        self.mark_range_dirty(offset, avail);
    }
}

impl RcpMemory for RdramMemory {
    #[inline(always)]
    fn rdram_len(&self) -> usize {
        self.rdram.len()
    }

    #[inline(always)]
    fn read_u8(&self, addr: u32) -> u8 {
        self.read_rdram_u8((addr & RDRAM_ADDR_MASK) as usize)
    }

    #[inline(always)]
    fn write_u8(&mut self, addr: u32, val: u8) {
        self.write_rdram_u8((addr & RDRAM_ADDR_MASK) as usize, val);
    }

    #[inline(always)]
    fn read_u16_be(&self, addr: u32) -> u16 {
        self.read_rdram_u16_be((addr & RDRAM_ADDR_MASK) as usize)
    }

    #[inline(always)]
    fn write_u16_be(&mut self, addr: u32, val: u16) {
        self.write_rdram_u16_be((addr & RDRAM_ADDR_MASK) as usize, val);
    }

    #[inline(always)]
    fn read_u32_be(&self, addr: u32) -> u32 {
        self.read_rdram_u32_be((addr & RDRAM_ADDR_MASK) as usize)
    }

    #[inline(always)]
    fn write_u32_be(&mut self, addr: u32, val: u32) {
        self.write_rdram_u32_be((addr & RDRAM_ADDR_MASK) as usize, val);
    }

    fn read_slice(&self, addr: u32, dst: &mut [u8]) {
        let base = (addr & RDRAM_ADDR_MASK) as usize;
        if base < self.rdram.len() {
            let avail = (self.rdram.len() - base).min(dst.len());
            dst[..avail].copy_from_slice(&self.rdram[base..base + avail]);
            if avail < dst.len() {
                dst[avail..].fill(0);
            }
        } else {
            dst.fill(0);
        }
    }

    fn write_slice(&mut self, addr: u32, src: &[u8]) {
        let base = (addr & RDRAM_ADDR_MASK) as usize;
        self.write_rdram_block(base, src);
    }
}

/// Complete Nintendo 64 system bus wiring VR4300i CPU, RDRAM, RCP (`RSP` + `RDP`), `MI`, `VI`,
/// `AI`, `PI`, `RI`, `SI`/PIF, Cartridge ROM, and SRAM/FlashRAM.
pub struct N64Bus {
    pub mem: RdramMemory,
    pub rcp: Rcp,
    pub mi_mode: u32,
    pub mi_intr: u32,
    pub mi_intr_mask: u32,
    pub rdram_regs: [u32; 10],
    pub ri: RiRegs,
    pub pi: PiRegs,
    pub vi: VideoInterface,
    pub ai: AudioInterface,
    pub pif: PifController,
    pub cart: CartridgeRom,
    pub cart_save: CartSave,
    /// Signals [`BusVr4300::should_yield`] so block execution yields immediately on IRQ or RSP start.
    pub yield_requested: bool,
    /// Set by any memory write or side-effecting / time-varying MMIO read so the scheduler can
    /// safely detect pure read-only spin-wait loops (e.g. `VI_V_CURRENT` or VBlank flag polling).
    pub non_poll_activity: bool,
    /// Reusable DMA bounce buffer (avoids per-DMA heap allocation).
    dma_scratch: Vec<u8>,
}

impl N64Bus {
    pub fn new(config: N64Config) -> Self {
        let mut rcp = Rcp::new();
        rcp.set_rsp_mode(config.rsp_mode);
        rcp.rdp.sw_raster_enabled = config.software_rdp_enabled;
        rcp.set_video_config(config.video.to_rcp_video_config(240));

        Self {
            mem: RdramMemory::new(config.rdram_bytes()),
            rcp,
            mi_mode: 0x0000_0080,
            mi_intr: 0,
            mi_intr_mask: 0,
            rdram_regs: [0; 10],
            ri: RiRegs::default(),
            pi: PiRegs::default(),
            vi: VideoInterface::new(),
            ai: AudioInterface::new(),
            pif: PifController::new(config.controller_paks, crate::profile::N64SaveType::Eeprom16k),
            cart: CartridgeRom::empty(),
            cart_save: CartSave::default(),
            yield_requested: false,
            non_poll_activity: true,
            dma_scratch: Vec::with_capacity(64 * 1024),
        }
    }

    pub fn reset(&mut self) {
        self.mem.clear();
        self.rcp.reset();
        self.mi_mode = 0x0000_0080;
        self.mi_intr = 0;
        self.mi_intr_mask = 0;
        self.rdram_regs = [0; 10];
        self.ri = RiRegs::default();
        self.pi = PiRegs::default();
        self.vi.reset();
        self.ai.reset();
        self.pif.reset();
        self.yield_requested = false;
        self.non_poll_activity = true;

        // Populate PI Domain 1 timing registers from mounted cartridge header word 0.
        let cfg = self.cart.header.pi_bsd_dom1_config;
        self.pi.bsd_dom1_lat = cfg & 0xFF;
        self.pi.bsd_dom1_pwd = (cfg >> 8) & 0xFF;
        self.pi.bsd_dom1_pgs = (cfg >> 16) & 0x0F;
        self.pi.bsd_dom1_rls = (cfg >> 20) & 0x03;
    }

    /// Synchronizes pending RSP (`SP`) and RDP (`DP`) interrupt latches into `MI_INTR`.
    #[inline]
    pub fn sync_rcp_interrupts(&mut self) {
        let prev = self.mi_irq_pending();
        let (sp, dp) = self.rcp.take_interrupts();
        if sp {
            self.mi_intr |= mi_intr::SP;
        }
        if dp {
            self.mi_intr |= mi_intr::DP;
        }
        if !prev && self.mi_irq_pending() {
            self.yield_requested = true;
        }
    }

    /// Raises one or more `MI_INTR` bits and requests an immediate CPU block yield if unmasked.
    #[inline]
    pub fn raise_mi_intr(&mut self, bits: u32) {
        let prev = self.mi_irq_pending();
        self.mi_intr |= bits & mi_intr::ALL;
        if !prev && self.mi_irq_pending() {
            self.yield_requested = true;
        }
    }

    /// Captures all peripheral & MMIO state for SaveStates.
    pub fn peripherals_snapshot(&self) -> N64PeripheralsSnapshot {
        N64PeripheralsSnapshot {
            mi_mode: self.mi_mode,
            mi_intr: self.mi_intr,
            mi_intr_mask: self.mi_intr_mask,
            rdram_regs: self.rdram_regs,
            ri: self.ri.clone(),
            pi: self.pi.clone(),
            vi: self.vi.clone(),
            ai: self.ai.clone(),
            pif: self.pif.clone(),
            cart_save: self.cart_save.clone(),
        }
    }

    /// Restores peripheral & MMIO state from a SaveState snapshot.
    pub fn restore_peripherals(&mut self, snap: N64PeripheralsSnapshot) {
        self.mi_mode = snap.mi_mode;
        self.mi_intr = snap.mi_intr;
        self.mi_intr_mask = snap.mi_intr_mask;
        self.rdram_regs = snap.rdram_regs;
        self.ri = snap.ri;
        self.pi = snap.pi;
        self.vi = snap.vi;
        self.ai = snap.ai;
        self.pif = snap.pif;
        self.cart_save = snap.cart_save;
        self.rcp.set_primary_fb_addr(self.vi.origin);
        self.yield_requested = false;
    }

    #[inline]
    fn read_mi(&self, paddr: u32) -> u32 {
        match paddr & 0x0C {
            0x00 => self.mi_mode,
            0x04 => MI_VERSION_VALUE,
            0x08 => self.mi_intr & mi_intr::ALL,
            0x0C => self.mi_intr_mask & mi_intr::ALL,
            _ => 0,
        }
    }

    fn write_mi(&mut self, paddr: u32, val: u32) {
        let prev = self.mi_irq_pending();
        match paddr & 0x0C {
            0x00 => {
                self.mi_mode = (self.mi_mode & !0x7F) | (val & 0x7F);
                if (val & (1 << 7)) != 0 {
                    self.mi_mode &= !(1 << 7);
                }
                if (val & (1 << 8)) != 0 {
                    self.mi_mode |= 1 << 7;
                }
                if (val & (1 << 9)) != 0 {
                    self.mi_mode &= !(1 << 8);
                }
                if (val & (1 << 10)) != 0 {
                    self.mi_mode |= 1 << 8;
                }
                if (val & (1 << 11)) != 0 {
                    self.mi_intr &= !mi_intr::DP;
                    self.rcp.rdp.dp_irq_pending = false;
                }
                if (val & (1 << 12)) != 0 {
                    self.mi_mode &= !(1 << 9);
                }
                if (val & (1 << 13)) != 0 {
                    self.mi_mode |= 1 << 9;
                }
            }
            0x0C => {
                const PAIRS: [(u32, u32, u32); 6] = [
                    (1 << 0, 1 << 1, mi_intr::SP),
                    (1 << 2, 1 << 3, mi_intr::SI),
                    (1 << 4, 1 << 5, mi_intr::AI),
                    (1 << 6, 1 << 7, mi_intr::VI),
                    (1 << 8, 1 << 9, mi_intr::PI),
                    (1 << 10, 1 << 11, mi_intr::DP),
                ];
                for &(clr, set, bit) in &PAIRS {
                    if (val & clr) != 0 {
                        self.mi_intr_mask &= !bit;
                    }
                    if (val & set) != 0 {
                        self.mi_intr_mask |= bit;
                    }
                }
            }
            _ => {}
        }
        if !prev && self.mi_irq_pending() {
            self.yield_requested = true;
        }
    }

    #[inline]
    fn read_pi(&self, paddr: u32) -> u32 {
        match paddr & 0x3C {
            0x00 => self.pi.dram_addr,
            0x04 => self.pi.cart_addr,
            0x08 => self.pi.rd_len,
            0x0C => self.pi.wr_len,
            0x10 => {
                if (self.mi_intr & mi_intr::PI) != 0 {
                    1 << 3
                } else {
                    0
                }
            }
            0x14 => self.pi.bsd_dom1_lat,
            0x18 => self.pi.bsd_dom1_pwd,
            0x1C => self.pi.bsd_dom1_pgs,
            0x20 => self.pi.bsd_dom1_rls,
            0x24 => self.pi.bsd_dom2_lat,
            0x28 => self.pi.bsd_dom2_pwd,
            0x2C => self.pi.bsd_dom2_pgs,
            0x30 => self.pi.bsd_dom2_rls,
            _ => 0,
        }
    }

    fn write_pi(&mut self, paddr: u32, val: u32) {
        match paddr & 0x3C {
            0x00 => self.pi.dram_addr = val & 0x00FF_FFFE,
            0x04 => self.pi.cart_addr = val & 0xFFFF_FFFE,
            // PI_RD_LEN: DMA from RDRAM -> Cartridge Domain 2 (SRAM / FlashRAM)
            0x08 => {
                self.pi.rd_len = val & 0x00FF_FFFF;
                let len = ((val & 0x00FF_FFFF) + 1) as usize;
                let dram = (self.pi.dram_addr & 0x00FF_FFFE) as usize;
                let cart = self.pi.cart_addr;

                self.dma_scratch.resize(len, 0);
                for (i, slot) in self.dma_scratch.iter_mut().enumerate() {
                    *slot = self.mem.read_rdram_u8(dram.wrapping_add(i));
                }
                if (0x0800_0000..0x1000_0000).contains(&cart) {
                    self.cart_save.dma_write(cart - 0x0800_0000, &self.dma_scratch);
                }
                self.pi.dram_addr = (dram.wrapping_add(len) as u32) & 0x00FF_FFFE;
                self.pi.cart_addr = cart.wrapping_add(len as u32) & 0xFFFF_FFFE;
                self.raise_mi_intr(mi_intr::PI);
            }
            // PI_WR_LEN: DMA from Cartridge (ROM / SRAM / FlashRAM) -> RDRAM
            0x0C => {
                self.pi.wr_len = val & 0x00FF_FFFF;
                let len = ((val & 0x00FF_FFFF) + 1) as usize;
                let dram = (self.pi.dram_addr & 0x00FF_FFFE) as usize;
                let cart = self.pi.cart_addr;

                self.dma_scratch.resize(len, 0);
                if (0x1000_0000..0x1FC0_0000).contains(&cart) {
                    self.cart.read_bytes_be(cart - 0x1000_0000, &mut self.dma_scratch);
                } else if (0x0800_0000..0x1000_0000).contains(&cart) {
                    self.cart_save.dma_read(cart - 0x0800_0000, &mut self.dma_scratch);
                } else {
                    self.dma_scratch.fill(0);
                }

                self.mem.write_rdram_block(dram, &self.dma_scratch);
                self.pi.dram_addr = (dram.wrapping_add(len) as u32) & 0x00FF_FFFE;
                self.pi.cart_addr = cart.wrapping_add(len as u32) & 0xFFFF_FFFE;
                // Yield so newly DMA'd RDRAM code pages invalidate CPU caches before execution.
                self.yield_requested = true;
                self.raise_mi_intr(mi_intr::PI);
            }
            0x10 => {
                if (val & 0x02) != 0 {
                    self.mi_intr &= !mi_intr::PI;
                }
            }
            0x14 => self.pi.bsd_dom1_lat = val & 0xFF,
            0x18 => self.pi.bsd_dom1_pwd = val & 0xFF,
            0x1C => self.pi.bsd_dom1_pgs = val & 0x0F,
            0x20 => self.pi.bsd_dom1_rls = val & 0x03,
            0x24 => self.pi.bsd_dom2_lat = val & 0xFF,
            0x28 => self.pi.bsd_dom2_pwd = val & 0xFF,
            0x2C => self.pi.bsd_dom2_pgs = val & 0x0F,
            0x30 => self.pi.bsd_dom2_rls = val & 0x03,
            _ => {}
        }
    }

    #[inline]
    fn read_ri(&self, paddr: u32) -> u32 {
        match paddr & 0x1C {
            0x00 => self.ri.mode,
            0x04 => self.ri.config,
            0x08 => self.ri.current_load,
            0x0C => self.ri.select,
            0x10 => self.ri.refresh,
            0x14 => self.ri.latency,
            0x18 => self.ri.rerror,
            0x1C => self.ri.werror,
            _ => 0,
        }
    }

    fn write_ri(&mut self, paddr: u32, val: u32) {
        match paddr & 0x1C {
            0x00 => self.ri.mode = val & 0x0F,
            0x04 => self.ri.config = val & 0x7F,
            0x08 => self.ri.current_load = val,
            0x0C => self.ri.select = val & 0xFF,
            0x10 => self.ri.refresh = val & 0x0007_FFFF,
            0x14 => self.ri.latency = val & 0x0F,
            0x18 => self.ri.rerror = 0,
            0x1C => self.ri.werror = 0,
            _ => {}
        }
    }

    fn write_si(&mut self, paddr: u32, val: u32) {
        match paddr & 0x1C {
            0x00 => self.pif.si_dram_addr = val & 0x00FF_FFF8,
            // SI_PIF_ADDR_RD64B: DMA 64 bytes PIF RAM -> RDRAM
            0x04 => {
                self.pif.process_pif_control();
                let dram = (self.pif.si_dram_addr & 0x00FF_FFF8) as usize;
                let mut tmp = [0u8; PIF_RAM_BYTES];
                let n = self.pif.pif_ram.len().min(PIF_RAM_BYTES);
                tmp[..n].copy_from_slice(&self.pif.pif_ram[..n]);
                self.mem.write_rdram_block(dram, &tmp);
                self.pif.si_irq_pending = true;
                self.raise_mi_intr(mi_intr::SI);
            }
            // SI_PIF_ADDR_WR64B: DMA 64 bytes RDRAM -> PIF RAM + execute PIF control / Joybus
            0x10 => {
                let dram = (self.pif.si_dram_addr & 0x00FF_FFF8) as usize;
                if self.pif.pif_ram.len() < PIF_RAM_BYTES {
                    self.pif.pif_ram.resize(PIF_RAM_BYTES, 0);
                }
                for i in 0..PIF_RAM_BYTES {
                    self.pif.pif_ram[i] = self.mem.read_rdram_u8(dram.wrapping_add(i));
                }
                self.pif.process_pif_control();
                self.pif.si_irq_pending = true;
                self.raise_mi_intr(mi_intr::SI);
            }
            // SI_STATUS: any write clears MI_INTR_SI
            0x18 => {
                self.pif.si_irq_pending = false;
                self.mi_intr &= !mi_intr::SI;
            }
            _ => {}
        }
    }

    #[inline]
    fn read_mmio_u32(&mut self, paddr: u32) -> u32 {
        // Hot-path fast exit for `VI_V_CURRENT` (`0x0440_0010`), the most frequently polled
        // MMIO register in N64 games and homebrew wait-for-VBlank loops.
        if paddr == 0x0440_0010 {
            return self.vi.v_current;
        }
        // Only constant-within-scanline status registers are poll-safe; all other MMIO reads
        // (such as `SP_SEMAPHORE` test-and-set or time-varying `AI_LEN`) mark non-poll activity.
        match paddr {
            0x03F0_0000..=0x03FF_FFFF => {
                self.non_poll_activity = true;
                let idx = ((paddr >> 2) & 0x0F) as usize;
                self.rdram_regs.get(idx).copied().unwrap_or(0)
            }
            0x0400_0000..=0x041F_FFFF => {
                let reg_addr = paddr & 0x0FFF_FFFC;
                if reg_addr != sp_mmio::SP_STATUS && reg_addr != 0x0410_000C {
                    self.non_poll_activity = true;
                }
                self.rcp.mmio_read_u32(paddr)
            }
            0x0420_0000..=0x042F_FFFF => {
                self.non_poll_activity = true;
                0
            }
            0x0430_0000..=0x043F_FFFF => {
                if (paddr & 0x0C) != 0x08 {
                    self.non_poll_activity = true;
                }
                self.read_mi(paddr)
            }
            0x0440_0000..=0x044F_FFFF => {
                if (paddr & 0x3C) != 0x10 {
                    self.non_poll_activity = true;
                }
                self.vi.mmio_read(paddr)
            }
            0x0450_0000..=0x045F_FFFF => {
                if (paddr & 0x1C) != 0x0C {
                    self.non_poll_activity = true;
                }
                self.ai.mmio_read(paddr)
            }
            0x0460_0000..=0x046F_FFFF => {
                if (paddr & 0x3C) != 0x10 {
                    self.non_poll_activity = true;
                }
                self.read_pi(paddr)
            }
            0x0470_0000..=0x047F_FFFF => {
                self.non_poll_activity = true;
                self.read_ri(paddr)
            }
            0x0480_0000..=0x048F_FFFF => {
                if (paddr & 0x1C) != 0x18 {
                    self.non_poll_activity = true;
                }
                self.pif.mmio_read(paddr)
            }
            0x0800_0000..=0x0FFF_FFFF => {
                self.non_poll_activity = true;
                self.cart_save.cpu_read_u32(paddr - 0x0800_0000)
            }
            0x1000_0000..=0x1FBF_FFFF => self.cart.read_u32_be(paddr - 0x1000_0000),
            0x1FC0_0000..=0x1FC0_07FF => {
                self.non_poll_activity = true;
                let off = paddr - 0x1FC0_0000;
                u32::from_be_bytes([
                    self.pif.read_pif_u8(off),
                    self.pif.read_pif_u8(off + 1),
                    self.pif.read_pif_u8(off + 2),
                    self.pif.read_pif_u8(off + 3),
                ])
            }
            _ => {
                self.non_poll_activity = true;
                0
            }
        }
    }

    fn write_mmio_u32(&mut self, paddr: u32, val: u32) {
        match paddr {
            0x03F0_0000..=0x03FF_FFFF => {
                let idx = ((paddr >> 2) & 0x0F) as usize;
                if let Some(slot) = self.rdram_regs.get_mut(idx) {
                    *slot = val;
                }
            }
            0x0400_0000..=0x041F_FFFF => {
                let reg_addr = paddr & 0x0FFF_FFFC;
                let is_sp_status = reg_addr == sp_mmio::SP_STATUS;
                if is_sp_status && (val & sp_status_write::CLR_INTR) != 0 && (val & sp_status_write::SET_INTR) == 0 {
                    self.mi_intr &= !mi_intr::SP;
                }
                let was_halted = self.rcp.rsp.is_halted();
                self.rcp.mmio_write_u32(paddr, val, &mut self.mem);
                self.sync_rcp_interrupts();
                // Track SP DMEM/IMEM and SP DMA writes so VR4300i block/JIT caches never run stale code.
                if paddr < 0x0400_1000 {
                    self.mem.sp_dmem_icache_dirty = true;
                    self.yield_requested = true;
                } else if paddr < 0x0400_2000 {
                    self.mem.sp_imem_icache_dirty = true;
                    self.yield_requested = true;
                } else if reg_addr == sp_mmio::SP_RD_LEN {
                    self.mem.sp_dmem_icache_dirty = true;
                    self.mem.sp_imem_icache_dirty = true;
                    self.yield_requested = true;
                } else if reg_addr == sp_mmio::SP_WR_LEN {
                    self.yield_requested = true;
                }
                // Yield CPU block immediately when RSP is unhalted so LLE RSP steps promptly!
                if was_halted && !self.rcp.rsp.is_halted() {
                    self.yield_requested = true;
                }
            }
            0x0420_0000..=0x042F_FFFF => {}
            0x0430_0000..=0x043F_FFFF => self.write_mi(paddr, val),
            0x0440_0000..=0x044F_FFFF => {
                self.vi.mmio_write(paddr, val);
                match paddr & 0x3C {
                    0x04 => self.rcp.set_primary_fb_addr(self.vi.origin),
                    0x10 => self.mi_intr &= !mi_intr::VI,
                    _ => {}
                }
            }
            0x0450_0000..=0x045F_FFFF => {
                let prev_irq = self.ai.ai_irq_pending;
                self.ai.mmio_write(paddr, val);
                if (paddr & 0x1C) == 0x0C {
                    self.mi_intr &= !mi_intr::AI;
                } else if !prev_irq && self.ai.ai_irq_pending {
                    self.raise_mi_intr(mi_intr::AI);
                }
            }
            0x0460_0000..=0x046F_FFFF => self.write_pi(paddr, val),
            0x0470_0000..=0x047F_FFFF => self.write_ri(paddr, val),
            0x0480_0000..=0x048F_FFFF => self.write_si(paddr, val),
            0x0800_0000..=0x0FFF_FFFF => self.cart_save.cpu_write_u32(paddr - 0x0800_0000, val),
            0x1FC0_0000..=0x1FC0_07FF => {
                let off = paddr - 0x1FC0_0000;
                let b = val.to_be_bytes();
                for (i, &byte) in b.iter().enumerate() {
                    self.pif.write_pif_u8(off + i as u32, byte);
                }
            }
            _ => {}
        }
    }
}

impl BusVr4300 for N64Bus {
    #[inline(always)]
    fn read8(&mut self, paddr: u32) -> u8 {
        if paddr < 0x03F0_0000 {
            let v = self.mem.read_rdram_u8(paddr as usize);
            if self.mem.track_mem_access {
                self.mem.last_mem_access = Some((paddr, u32::from(v), false));
            }
            return v;
        }
        let v = match paddr {
            0x0400_0000..=0x0400_0FFF => self.rcp.rsp.dmem[(paddr & 0xFFF) as usize],
            0x0400_1000..=0x0400_1FFF => self.rcp.rsp.imem[(paddr & 0xFFF) as usize],
            0x1000_0000..=0x1FBF_FFFF => self.cart.read_u8_be(paddr - 0x1000_0000),
            0x1FC0_0000..=0x1FC0_07FF => {
                self.non_poll_activity = true;
                self.pif.read_pif_u8(paddr - 0x1FC0_0000)
            }
            _ => {
                let word = self.read_mmio_u32(paddr & !3);
                let shift = (3 - (paddr & 3)) * 8;
                ((word >> shift) & 0xFF) as u8
            }
        };
        if self.mem.track_mem_access {
            self.mem.last_mem_access = Some((paddr, u32::from(v), false));
        }
        v
    }

    #[inline(always)]
    fn read16(&mut self, paddr: u32) -> u16 {
        let addr = paddr & !1;
        if addr < 0x03F0_0000 {
            let v = self.mem.read_rdram_u16_be(addr as usize);
            if self.mem.track_mem_access {
                self.mem.last_mem_access = Some((addr, u32::from(v), false));
            }
            return v;
        }
        let v = match addr {
            0x0400_0000..=0x0400_0FFF => self.rcp.rsp.read_dmem_u16((addr & 0xFFF) as usize),
            0x0400_1000..=0x0400_1FFF => {
                let off = (addr & 0xFFF) as usize;
                u16::from_be_bytes([
                    self.rcp.rsp.imem[off],
                    self.rcp.rsp.imem[(off + 1) & 0xFFF],
                ])
            }
            0x1000_0000..=0x1FBF_FFFF => {
                let off = addr - 0x1000_0000;
                u16::from_be_bytes([self.cart.read_u8_be(off), self.cart.read_u8_be(off + 1)])
            }
            _ => {
                let word = self.read_mmio_u32(addr & !3);
                if (addr & 2) == 0 {
                    (word >> 16) as u16
                } else {
                    word as u16
                }
            }
        };
        if self.mem.track_mem_access {
            self.mem.last_mem_access = Some((addr, u32::from(v), false));
        }
        v
    }

    #[inline(always)]
    fn read32(&mut self, paddr: u32) -> u32 {
        let addr = paddr & !3;
        if addr < 0x03F0_0000 {
            let v = self.mem.read_rdram_u32_be(addr as usize);
            if self.mem.track_mem_access {
                self.mem.last_mem_access = Some((addr, v, false));
            }
            return v;
        }
        let v = self.read_mmio_u32(addr);
        if self.mem.track_mem_access {
            self.mem.last_mem_access = Some((addr, v, false));
        }
        v
    }

    #[inline(always)]
    fn write8(&mut self, paddr: u32, val: u8) {
        self.non_poll_activity = true;
        if self.mem.track_mem_access {
            self.mem.last_mem_access = Some((paddr, u32::from(val), true));
        }
        if paddr < 0x03F0_0000 {
            self.mem.write_rdram_u8(paddr as usize, val);
            return;
        }
        match paddr {
            0x0400_0000..=0x0400_0FFF => {
                self.rcp.rsp.dmem[(paddr & 0xFFF) as usize] = val;
                self.mem.sp_dmem_icache_dirty = true;
                self.yield_requested = true;
            }
            0x0400_1000..=0x0400_1FFF => {
                self.rcp.rsp.imem[(paddr & 0xFFF) as usize] = val;
                self.mem.sp_imem_icache_dirty = true;
                self.yield_requested = true;
            }
            0x1FC0_0000..=0x1FC0_07FF => {
                self.pif.write_pif_u8(paddr - 0x1FC0_0000, val);
            }
            _ => {
                let shift = (3 - (paddr & 3)) * 8;
                let aligned = paddr & !3;
                let cur = self.read_mmio_u32(aligned);
                let next = (cur & !(0xFF << shift)) | (u32::from(val) << shift);
                self.write_mmio_u32(aligned, next);
            }
        }
    }

    #[inline(always)]
    fn write16(&mut self, paddr: u32, val: u16) {
        self.non_poll_activity = true;
        let addr = paddr & !1;
        if self.mem.track_mem_access {
            self.mem.last_mem_access = Some((addr, u32::from(val), true));
        }
        if addr < 0x03F0_0000 {
            self.mem.write_rdram_u16_be_aligned(addr as usize, val);
            return;
        }
        match addr {
            0x0400_0000..=0x0400_0FFF => {
                self.rcp.rsp.write_dmem_u16((addr & 0xFFF) as usize, val);
                self.mem.sp_dmem_icache_dirty = true;
                self.yield_requested = true;
            }
            0x0400_1000..=0x0400_1FFF => {
                let off = (addr & 0xFFF) as usize;
                let b = val.to_be_bytes();
                self.rcp.rsp.imem[off] = b[0];
                self.rcp.rsp.imem[(off + 1) & 0xFFF] = b[1];
                self.mem.sp_imem_icache_dirty = true;
                self.yield_requested = true;
            }
            0x1FC0_0000..=0x1FC0_07FF => {
                let off = addr - 0x1FC0_0000;
                let b = val.to_be_bytes();
                self.pif.write_pif_u8(off, b[0]);
                self.pif.write_pif_u8(off + 1, b[1]);
            }
            _ => {
                let aligned = addr & !3;
                let cur = self.read_mmio_u32(aligned);
                let next = if (addr & 2) == 0 {
                    (cur & 0x0000_FFFF) | (u32::from(val) << 16)
                } else {
                    (cur & 0xFFFF_0000) | u32::from(val)
                };
                self.write_mmio_u32(aligned, next);
            }
        }
    }

    #[inline(always)]
    fn write32(&mut self, paddr: u32, val: u32) {
        self.non_poll_activity = true;
        let addr = paddr & !3;
        if self.mem.track_mem_access {
            self.mem.last_mem_access = Some((addr, val, true));
        }
        if addr < 0x03F0_0000 {
            self.mem.write_rdram_u32_be_aligned(addr as usize, val);
            return;
        }
        self.write_mmio_u32(addr, val);
    }

    #[inline]
    fn peek32(&self, paddr: u32) -> u32 {
        let addr = paddr & !3;
        if addr < 0x03F0_0000 {
            return self.mem.read_rdram_u32_be(addr as usize);
        }
        match addr {
            0x0400_0000..=0x0400_0FFF => self.rcp.rsp.read_dmem_u32((addr & 0xFFF) as usize),
            0x0400_1000..=0x0400_1FFF => self.rcp.rsp.read_imem_u32((addr & 0xFFF) as usize),
            0x0430_0000..=0x043F_FFFF => self.read_mi(addr),
            0x0440_0000..=0x044F_FFFF => self.vi.mmio_read(addr),
            0x0450_0000..=0x045F_FFFF => self.ai.mmio_read(addr),
            0x0460_0000..=0x046F_FFFF => self.read_pi(addr),
            0x0470_0000..=0x047F_FFFF => self.read_ri(addr),
            0x0480_0000..=0x048F_FFFF => self.pif.mmio_read(addr),
            0x0800_0000..=0x0FFF_FFFF => self.cart_save.cpu_read_u32(addr - 0x0800_0000),
            0x1000_0000..=0x1FBF_FFFF => self.cart.read_u32_be(addr - 0x1000_0000),
            0x1FC0_0000..=0x1FC0_07FF => {
                let off = addr - 0x1FC0_0000;
                u32::from_be_bytes([
                    self.pif.read_pif_u8(off),
                    self.pif.read_pif_u8(off + 1),
                    self.pif.read_pif_u8(off + 2),
                    self.pif.read_pif_u8(off + 3),
                ])
            }
            _ => 0,
        }
    }

    #[inline]
    fn mi_irq_pending(&self) -> bool {
        (self.mi_intr & self.mi_intr_mask & mi_intr::ALL) != 0
    }

    #[inline]
    fn on_tlb_change(&mut self, _tlb_epoch: u64) {
        self.mem.full_icache_dirty = true;
    }

    #[inline]
    fn on_cache_op(&mut self, op: u8, _vaddr: u64, _paddr: u32) {
        // I-cache invalidation operations (target bits 1..0 == 0) invalidate decoded blocks.
        if (op & 3) == 0 {
            self.mem.full_icache_dirty = true;
        }
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.yield_requested
    }
}
