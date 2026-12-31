// SPDX-License-Identifier: MIT
//! Unified Sega Saturn System Bus ([`SaturnBus`]) with zero-`dyn` static-dispatch views:
//! - [`MasterBusView`] and [`SlaveBusView`] implementing [`wasmulator_cpu_sh2::Sh2Bus`]
//!   with exact `MINIT` (`0x0100_0000` -> Slave `FTI`) / `SINIT` (`0x0180_0000` -> Master `FTI`)
//!   synchronization, cache-through (`0x2000_0000`) coherency, and Main-RAM-only exact 4 KiB
//!   Dirty-Page + Dual-SH-2 SMC invalidation!
//! - [`ScspM68kBus`] implementing [`wasmulator_cpu_m68k::BusM68k`] over `512 KiB` SCSP Sound
//!   RAM & `0x100000..=0x100FFF` SCSP registers with priority-encoded `m68k_ipl()`.
//! - Complete Sega Saturn 29-bit physical memory map:
//!   - `0x0000_0000..=0x000F_FFFF`: `512 KiB` BIOS ROM (Clean-Room HLE or Optional BYO `saturn-bios`)
//!   - `0x0010_0000..=0x0017_FFFF`: SMPC (`IREG`/`OREG`/`COMREG`/`SR`/`SF`/`PDR1`/`PDR2`)
//!   - `0x0018_0000..=0x001F_FFFF`: `32 KiB` Internal Backup RAM (odd-byte interleaved)
//!   - `0x0020_0000..=0x003F_FFFF`: `1 MiB` Work RAM Low (`WRAM-L`, Dirty-Page + SMC tracked)
//!   - `0x0100_0000..=0x017F_FFFF`: `MINIT` (Slave SH-2 FRT `FTI` pulse)
//!   - `0x0180_0000..=0x01FF_FFFF`: `SINIT` (Master SH-2 FRT `FTI` pulse)
//!   - `0x0200_0000..=0x03FF_FFFF`: A-Bus CS0 (`1 MiB` / `4 MiB` Extended RAM Cart / ROM Cart)
//!   - `0x0400_0000..=0x04FF_FFFF`: A-Bus CS1 (`512 KiB` / `4 MiB` Backup Cart + Cart ID `0x04FF_FFFF`)
//!   - `0x0580_0000..=0x058F_FFFF`: A-Bus CS2 (CD-ROM Block `DTR`/`HIRQ`/`HIRQMASK`/`CR1..CR4`)
//!   - `0x05A0_0000..=0x05BF_FFFF`: B-Bus SCSP (`512 KiB` Sound RAM + SCSP Regs)
//!   - `0x05C0_0000..=0x05D7_FFFF`: B-Bus VDP1 (`512 KiB` VRAM + `256 KiB` FB + VDP1 Regs)
//!   - `0x05E0_0000..=0x05FB_FFFF`: B-Bus VDP2 (`512 KiB` VRAM + `4 KiB` CRAM + VDP2 Regs)
//!   - `0x05FE_0000..=0x05FE_FFFF`: SCU (`D0..D2` DMA, `14.3 MHz` SCU DSP, Timers 0/1, INTC)
//!   - `0x0600_0000..=0x07FF_FFFF`: `1 MiB` Work RAM High (`WRAM-H`, Dirty-Page + SMC tracked)

use serde::{Deserialize, Serialize};
use wasmulator_cpu_m68k::BusM68k;
use wasmulator_cpu_sh2::Sh2Bus;
use wasmulator_runtime::{DirtyPageBitset, PAGE_SHIFT};
use wasmulator_saturn_vdp::{SaturnVdp, VDP1_FB_BYTES, VDP1_VRAM_BYTES, VDP2_VRAM_BYTES};
use wasmulator_sound_scsp::{Scsp, SCSP_RAM_BYTES};

use crate::backup_cart::BackupAndCart;
use crate::cdblock::{CdBlock, CdBlockSnapshot};
use crate::hle_bios::{
    build_clean_room_hle_bios_rom, HleBiosState, HLE_SCU_HANDLER_TABLE_BASE,
    HLE_SCU_HANDLER_TABLE_END, HLE_SYSCALL_MMIO_BASE, HLE_SYSCALL_MMIO_END,
};
use crate::profile::{
    SaturnCartSlot, SaturnPadMode, SaturnRegion, SATURN_BIOS_BYTES, SATURN_CART_RAM_4M_BYTES,
    SATURN_WRAM_H_BYTES, SATURN_WRAM_L_BYTES,
};
use crate::scu::{dma_factor, scu_irq, Scu, ScuDmaBus};
use crate::smpc::Smpc;

/// 4 KiB page counts for raw zero-serde `MAIN_RAM` SaveState & Dirty-Page Rewind layout:
/// `[WRAM-H (1 MiB) | WRAM-L (1 MiB) | VDP1 VRAM (512 KiB) | VDP1 FB0 (256 KiB) |
///   VDP1 FB1 (256 KiB) | VDP2 VRAM (512 KiB) | SCSP RAM (512 KiB) | Ext Cart RAM (0/1/4 MiB)]`
pub const WRAM_H_PAGES: usize = SATURN_WRAM_H_BYTES >> PAGE_SHIFT; // 256
pub const WRAM_L_PAGES: usize = SATURN_WRAM_L_BYTES >> PAGE_SHIFT; // 256
pub const VDP1_VRAM_PAGES: usize = VDP1_VRAM_BYTES >> PAGE_SHIFT; // 128
pub const VDP1_FB_PAGES: usize = (VDP1_FB_BYTES * 2) >> PAGE_SHIFT; // 128
pub const VDP2_VRAM_PAGES: usize = VDP2_VRAM_BYTES >> PAGE_SHIFT; // 128
pub const SCSP_RAM_PAGES: usize = SCSP_RAM_BYTES >> PAGE_SHIFT; // 128
pub const BASE_RAM_PAGES: usize =
    WRAM_H_PAGES + WRAM_L_PAGES + VDP1_VRAM_PAGES + VDP1_FB_PAGES + VDP2_VRAM_PAGES + SCSP_RAM_PAGES; // 1024 (4 MiB)
pub const MAX_CART_RAM_PAGES: usize = SATURN_CART_RAM_4M_BYTES >> PAGE_SHIFT; // 1024 (4 MiB)

/// Exact total base RAM bytes (`4 MiB` before optional `1 MiB`/`4 MiB` Extended RAM Cart).
pub const SATURN_BASE_DIRTY_RAM_BYTES: usize = SATURN_WRAM_H_BYTES
    + SATURN_WRAM_L_BYTES
    + VDP1_VRAM_BYTES
    + VDP1_FB_BYTES * 2
    + VDP2_VRAM_BYTES
    + SCSP_RAM_BYTES;

/// Number of `u64` words covering WRAM-H (`256` pages = 4 words) and WRAM-L (`256` pages = 4 words).
pub const WRAM_SMC_WORDS: usize = WRAM_H_PAGES / 64;

/// Active bus writer tag used to avoid redundant coarse 4 KiB page flushes on the writing SH-2
/// (whose own executor already performs byte-exact 64-byte sub-page SMC invalidation).
pub const BUS_WRITER_EXTERNAL: u8 = 0;
pub const BUS_WRITER_MASTER: u8 = 1;
pub const BUS_WRITER_SLAVE: u8 = 2;

/// Serializable guest-only Saturn peripheral snapshot (excludes raw `MAIN_RAM` bulk buffers).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SaturnPeripheralsSnapshot {
    pub scu: Scu,
    pub smpc: Smpc,
    pub cdblock: CdBlockSnapshot,
    pub internal_bup: Vec<u8>,
    pub internal_bup_dirty: bool,
    pub configured_cart: SaturnCartSlot,
    pub active_cart: SaturnCartSlot,
    pub cart_bup: Vec<u8>,
    pub cart_bup_dirty: bool,
    pub cart_bup_mounted: bool,
    pub disc_cart_hint: Option<SaturnCartSlot>,
    pub hle_bios: HleBiosState,
    pub hle_bios_active: bool,
    pub pending_master_fti: bool,
    pub pending_slave_fti: bool,
    pub minit_pulses: u64,
    pub sinit_pulses: u64,
}

/// Unified Sega Saturn hardware bus shared by Master SH-2, Slave SH-2, SCU DMA/DSP, and 68EC000.
pub struct SaturnBus {
    /// `1 MiB` Work RAM High (`0x0600_0000..=0x060F_FFFF`, big-endian).
    pub wram_h: Vec<u8>,
    /// `1 MiB` Work RAM Low (`0x0020_0000..=0x002F_FFFF`, big-endian).
    pub wram_l: Vec<u8>,
    /// `512 KiB` System BIOS ROM (`0x0000_0000..=0x0007_FFFF`: Clean-Room HLE or BYO `saturn-bios`).
    pub bios_rom: Vec<u8>,
    /// Optional mounted local BYO `saturn-bios` (`512 KiB`).
    pub byo_bios_rom: Option<Vec<u8>>,
    /// `true` when Clean-Room HLE BIOS is active (`false` when BYO `saturn-bios` overrides it).
    pub hle_bios_active: bool,
    pub hle_bios: HleBiosState,

    pub scu: Scu,
    pub smpc: Smpc,
    pub vdp: SaturnVdp,
    pub scsp: Scsp,
    pub cdblock: CdBlock,
    pub backup_cart: BackupAndCart,

    /// Pending `MINIT` -> Slave SH-2 FRT `FTI` pulse flag.
    pub pending_slave_fti: bool,
    /// Pending `SINIT` -> Master SH-2 FRT `FTI` pulse flag.
    pub pending_master_fti: bool,
    /// Counters for Master↔Slave `MINIT`/`SINIT` sync telemetry & tests.
    pub minit_pulses: u64,
    pub sinit_pulses: u64,

    /// Pending SCU immediate DMA or DSP single-step servicing flag.
    pub pending_scu_service: bool,
    /// Pending clean-room HLE BIOS syscall ID (consumed immediately by `SaturnMachine`).
    pub pending_hle_syscall: Option<u32>,
    /// Cooperative quantum yield flag set on `MINIT`/`SINIT`, SMPC commands, or HLE syscalls.
    pub yield_requested: bool,

    /// Exact 4 KiB dirty-page bitsets for `RewindBuffer`'s `SparseDirtyXorLz4` fast path.
    pub dirty_wram_h: DirtyPageBitset,
    pub dirty_wram_l: DirtyPageBitset,
    pub dirty_vdp1_vram: DirtyPageBitset,
    pub dirty_vdp1_fb: DirtyPageBitset,
    pub dirty_vdp2_vram: DirtyPageBitset,
    pub dirty_scsp_ram: DirtyPageBitset,
    pub dirty_cart_ram: DirtyPageBitset,

    /// Main-RAM-only exact 4 KiB cross-CPU / DMA SMC invalidation bitsets (`WRAM-H` & `WRAM-L`):
    /// - `smc_master_*`: pages written by Slave SH-2, SCU DMA, HLE BIOS, or cheats -> flush on Master.
    /// - `smc_slave_*`: pages written by Master SH-2, SCU DMA, HLE BIOS, or cheats -> flush on Slave.
    pub smc_master_wram_h: [u64; WRAM_SMC_WORDS],
    pub smc_master_wram_l: [u64; WRAM_SMC_WORDS],
    pub smc_master_any: bool,
    pub smc_slave_wram_h: [u64; WRAM_SMC_WORDS],
    pub smc_slave_wram_l: [u64; WRAM_SMC_WORDS],
    pub smc_slave_any: bool,
    /// Current writer tag (`BUS_WRITER_EXTERNAL` / `BUS_WRITER_MASTER` / `BUS_WRITER_SLAVE`).
    pub active_writer: u8,

    /// Memory-watchpoint hooks for `DebugInspector` read/write breakpoints.
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u32, u8, bool)>,
}

impl SaturnBus {
    pub fn new(
        region: SaturnRegion,
        detected_region: Option<SaturnRegion>,
        cart_slot: SaturnCartSlot,
        pad_mode: SaturnPadMode,
    ) -> Self {
        let mut bus = Self {
            wram_h: vec![0u8; SATURN_WRAM_H_BYTES],
            wram_l: vec![0u8; SATURN_WRAM_L_BYTES],
            bios_rom: build_clean_room_hle_bios_rom(),
            byo_bios_rom: None,
            hle_bios_active: true,
            hle_bios: HleBiosState::default(),
            scu: Scu::new(),
            smpc: Smpc::new(region, detected_region, pad_mode),
            vdp: SaturnVdp::new(),
            scsp: Scsp::new(),
            cdblock: CdBlock::new(),
            backup_cart: BackupAndCart::new(cart_slot),
            pending_slave_fti: false,
            pending_master_fti: false,
            minit_pulses: 0,
            sinit_pulses: 0,
            pending_scu_service: false,
            pending_hle_syscall: None,
            yield_requested: false,
            dirty_wram_h: DirtyPageBitset::new(WRAM_H_PAGES),
            dirty_wram_l: DirtyPageBitset::new(WRAM_L_PAGES),
            dirty_vdp1_vram: DirtyPageBitset::new(VDP1_VRAM_PAGES),
            dirty_vdp1_fb: DirtyPageBitset::new(VDP1_FB_PAGES),
            dirty_vdp2_vram: DirtyPageBitset::new(VDP2_VRAM_PAGES),
            dirty_scsp_ram: DirtyPageBitset::new(SCSP_RAM_PAGES),
            dirty_cart_ram: DirtyPageBitset::new(MAX_CART_RAM_PAGES),
            smc_master_wram_h: [0; WRAM_SMC_WORDS],
            smc_master_wram_l: [0; WRAM_SMC_WORDS],
            smc_master_any: false,
            smc_slave_wram_h: [0; WRAM_SMC_WORDS],
            smc_slave_wram_l: [0; WRAM_SMC_WORDS],
            smc_slave_any: false,
            active_writer: BUS_WRITER_EXTERNAL,
            track_mem_access: false,
            last_mem_access: None,
        };
        bus.mark_all_dirty();
        bus
    }

    pub fn reset(
        &mut self,
        region: SaturnRegion,
        detected_region: Option<SaturnRegion>,
        hard: bool,
    ) {
        if hard {
            self.wram_h.fill(0);
            self.wram_l.fill(0);
            self.backup_cart.reset_volatile();
        }
        self.scu.reset();
        self.smpc.reset(region, detected_region);
        self.vdp.reset();
        self.vdp.set_pal(region.is_pal(detected_region));
        self.scsp.reset();
        self.cdblock.reset();
        self.hle_bios.reset();
        self.pending_slave_fti = false;
        self.pending_master_fti = false;
        self.minit_pulses = 0;
        self.sinit_pulses = 0;
        self.pending_scu_service = false;
        self.pending_hle_syscall = None;
        self.yield_requested = false;
        self.mark_all_dirty();
    }

    pub fn mount_byo_bios(&mut self, bytes: Vec<u8>) {
        debug_assert_eq!(bytes.len(), SATURN_BIOS_BYTES);
        self.bios_rom = bytes.clone();
        self.byo_bios_rom = Some(bytes);
        self.hle_bios_active = false;
    }

    pub fn clear_byo_bios(&mut self) {
        self.byo_bios_rom = None;
        self.bios_rom = build_clean_room_hle_bios_rom();
        self.hle_bios_active = true;
    }

    // ---- Dirty-Page & Exact Main-RAM SMC Tracking ----

    #[inline]
    pub fn mark_wram_h_page(&mut self, off: usize) {
        let page = (off >> PAGE_SHIFT) & (WRAM_H_PAGES - 1);
        self.dirty_wram_h.mark_dirty(page);
        let word = page >> 6;
        let bit = 1u64 << (page & 63);
        if self.active_writer != BUS_WRITER_MASTER {
            self.smc_master_wram_h[word] |= bit;
            self.smc_master_any = true;
        }
        if self.active_writer != BUS_WRITER_SLAVE {
            self.smc_slave_wram_h[word] |= bit;
            self.smc_slave_any = true;
        }
    }

    #[inline]
    pub fn mark_wram_l_page(&mut self, off: usize) {
        let page = (off >> PAGE_SHIFT) & (WRAM_L_PAGES - 1);
        self.dirty_wram_l.mark_dirty(page);
        let word = page >> 6;
        let bit = 1u64 << (page & 63);
        if self.active_writer != BUS_WRITER_MASTER {
            self.smc_master_wram_l[word] |= bit;
            self.smc_master_any = true;
        }
        if self.active_writer != BUS_WRITER_SLAVE {
            self.smc_slave_wram_l[word] |= bit;
            self.smc_slave_any = true;
        }
    }

    #[inline]
    pub fn mark_wram_h_range(&mut self, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        let first = (start >> PAGE_SHIFT).min(WRAM_H_PAGES - 1);
        let last = ((start + len - 1) >> PAGE_SHIFT).min(WRAM_H_PAGES - 1);
        let to_master = self.active_writer != BUS_WRITER_MASTER;
        let to_slave = self.active_writer != BUS_WRITER_SLAVE;
        for p in first..=last {
            self.dirty_wram_h.mark_dirty(p);
            let word = p >> 6;
            let bit = 1u64 << (p & 63);
            if to_master {
                self.smc_master_wram_h[word] |= bit;
            }
            if to_slave {
                self.smc_slave_wram_h[word] |= bit;
            }
        }
        if to_master {
            self.smc_master_any = true;
        }
        if to_slave {
            self.smc_slave_any = true;
        }
    }

    #[inline]
    pub fn mark_wram_l_range(&mut self, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        let first = (start >> PAGE_SHIFT).min(WRAM_L_PAGES - 1);
        let last = ((start + len - 1) >> PAGE_SHIFT).min(WRAM_L_PAGES - 1);
        let to_master = self.active_writer != BUS_WRITER_MASTER;
        let to_slave = self.active_writer != BUS_WRITER_SLAVE;
        for p in first..=last {
            self.dirty_wram_l.mark_dirty(p);
            let word = p >> 6;
            let bit = 1u64 << (p & 63);
            if to_master {
                self.smc_master_wram_l[word] |= bit;
            }
            if to_slave {
                self.smc_slave_wram_l[word] |= bit;
            }
        }
        if to_master {
            self.smc_master_any = true;
        }
        if to_slave {
            self.smc_slave_any = true;
        }
    }

    #[inline]
    pub fn mark_vdp1_vram_page(&mut self, off: usize) {
        self.dirty_vdp1_vram
            .mark_dirty((off >> PAGE_SHIFT) & (VDP1_VRAM_PAGES - 1));
    }

    #[inline]
    pub fn mark_vdp1_fb_page(&mut self, bank: usize, off: usize) {
        let bank_base = (bank & 1) * (VDP1_FB_BYTES >> PAGE_SHIFT);
        let page = bank_base + ((off >> PAGE_SHIFT) & ((VDP1_FB_BYTES >> PAGE_SHIFT) - 1));
        self.dirty_vdp1_fb.mark_dirty(page);
    }

    #[inline]
    pub fn mark_vdp2_vram_page(&mut self, off: usize) {
        self.dirty_vdp2_vram
            .mark_dirty((off >> PAGE_SHIFT) & (VDP2_VRAM_PAGES - 1));
    }

    #[inline]
    pub fn mark_scsp_ram_page(&mut self, off: usize) {
        self.dirty_scsp_ram
            .mark_dirty((off >> PAGE_SHIFT) & (SCSP_RAM_PAGES - 1));
    }

    #[inline]
    pub fn mark_cart_ram_page(&mut self, off: usize) {
        let page = off >> PAGE_SHIFT;
        if page < MAX_CART_RAM_PAGES {
            self.dirty_cart_ram.mark_dirty(page);
        }
    }

    pub fn mark_all_dirty(&mut self) {
        self.dirty_wram_h.mark_all_dirty();
        self.dirty_wram_l.mark_all_dirty();
        self.dirty_vdp1_vram.mark_all_dirty();
        self.dirty_vdp1_fb.mark_all_dirty();
        self.dirty_vdp2_vram.mark_all_dirty();
        self.dirty_scsp_ram.mark_all_dirty();
        self.dirty_cart_ram.mark_all_dirty();
    }

    /// Exports and clears the combined 4 KiB dirty-page bitset matching `MAIN_RAM` SaveState layout:
    /// `[WRAM-H | WRAM-L | VDP1 VRAM | VDP1 FB0/FB1 | VDP2 VRAM | SCSP RAM | Ext Cart RAM]`.
    pub fn take_combined_dirty_pages(&mut self, out: &mut [u64]) {
        out.fill(0);
        let mut bit_off = 0usize;
        let regions: [(&mut DirtyPageBitset, usize); 7] = [
            (&mut self.dirty_wram_h, WRAM_H_PAGES),
            (&mut self.dirty_wram_l, WRAM_L_PAGES),
            (&mut self.dirty_vdp1_vram, VDP1_VRAM_PAGES),
            (&mut self.dirty_vdp1_fb, VDP1_FB_PAGES),
            (&mut self.dirty_vdp2_vram, VDP2_VRAM_PAGES),
            (&mut self.dirty_scsp_ram, SCSP_RAM_PAGES),
            (
                &mut self.dirty_cart_ram,
                self.backup_cart.ext_ram.len() >> PAGE_SHIFT,
            ),
        ];
        for (bs, pages) in regions {
            let word_off = bit_off / 64;
            let word_count = pages.div_ceil(64);
            if word_off < out.len() && word_count > 0 {
                let avail = (out.len() - word_off).min(word_count);
                bs.take_into(&mut out[word_off..word_off + avail]);
            } else {
                bs.clear();
            }
            bit_off += pages;
        }
    }

    // ---- Side-Effect-Free Instruction Fetch & Peek Helpers ----

    #[inline]
    pub fn peek_u8_phys(&self, paddr: u32) -> u8 {
        let a = paddr & 0x1FFF_FFFF;
        match a {
            0x0000_0000..=0x000F_FFFF => self.bios_rom[(a as usize) & (SATURN_BIOS_BYTES - 1)],
            0x0010_0000..=0x0017_FFFF => self.smpc.read_u8(a),
            0x0018_0000..=0x001F_FFFF => self.backup_cart.read_internal_bup_u8(a),
            0x0020_0000..=0x003F_FFFF => self.wram_l[(a as usize) & (SATURN_WRAM_L_BYTES - 1)],
            0x0200_0000..=0x03FF_FFFF => self.backup_cart.read_cs0_u8(a),
            0x0400_0000..=0x04FF_FFFF => self.backup_cart.read_cs1_u8(a),
            0x05A0_0000..=0x05BF_FFFF => self.scsp.peek_u8(a - 0x05A0_0000),
            0x05C0_0000..=0x05C7_FFFF => self.vdp.vdp1.vram_read_u8(a),
            0x05C8_0000..=0x05CF_FFFF => {
                self.vdp.vdp1.draw_fb()[(a as usize) & (VDP1_FB_BYTES - 1)]
            }
            0x05E0_0000..=0x05EF_FFFF => self.vdp.vdp2.vram_read_u8(a),
            0x05F0_0000..=0x05F7_FFFF => {
                let w = self.vdp.vdp2.cram_read_u16(a);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x0600_0000..=0x07FF_FFFF => self.wram_h[(a as usize) & (SATURN_WRAM_H_BYTES - 1)],
            _ => 0xFF,
        }
    }

    #[inline]
    pub fn peek_code16_phys(&self, paddr: u32) -> u16 {
        let a = paddr & 0x1FFF_FFFE;
        match a {
            0x0600_0000..=0x07FF_FFFF => {
                let idx = (a as usize) & (SATURN_WRAM_H_BYTES - 1);
                u16::from_be_bytes([self.wram_h[idx], self.wram_h[idx + 1]])
            }
            0x0020_0000..=0x003F_FFFF => {
                let idx = (a as usize) & (SATURN_WRAM_L_BYTES - 1);
                u16::from_be_bytes([self.wram_l[idx], self.wram_l[idx + 1]])
            }
            0x0000_0000..=0x000F_FFFF => {
                let idx = (a as usize) & (SATURN_BIOS_BYTES - 1);
                u16::from_be_bytes([self.bios_rom[idx], self.bios_rom[idx + 1]])
            }
            _ => {
                let hi = self.peek_u8_phys(a);
                let lo = self.peek_u8_phys(a.wrapping_add(1));
                u16::from_be_bytes([hi, lo])
            }
        }
    }

    // ---- Physical 29-Bit Big-Endian Bus Accessors ----

    #[inline]
    pub fn read_u8_phys(&mut self, paddr: u32) -> u8 {
        let a = paddr & 0x1FFF_FFFF;
        if self.track_mem_access {
            self.last_mem_access = Some((a, 1, false));
        }
        match a {
            0x0600_0000..=0x07FF_FFFF => self.wram_h[(a as usize) & (SATURN_WRAM_H_BYTES - 1)],
            0x0020_0000..=0x003F_FFFF => self.wram_l[(a as usize) & (SATURN_WRAM_L_BYTES - 1)],
            0x0000_0000..=0x000F_FFFF => self.bios_rom[(a as usize) & (SATURN_BIOS_BYTES - 1)],
            0x0010_0000..=0x0017_FFFF => self.smpc.read_u8(a),
            0x0018_0000..=0x001F_FFFF => self.backup_cart.read_internal_bup_u8(a),
            0x0200_0000..=0x03FF_FFFF => self.backup_cart.read_cs0_u8(a),
            0x0400_0000..=0x04FF_FFFF => self.backup_cart.read_cs1_u8(a),
            0x0580_0000..=0x058F_FFFF => {
                let w = self.cdblock.read_u16(a);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x05A0_0000..=0x05BF_FFFF => self.scsp.read_u8(a - 0x05A0_0000),
            0x05C0_0000..=0x05C7_FFFF => self.vdp.vdp1.vram_read_u8(a),
            0x05C8_0000..=0x05CF_FFFF => self.vdp.vdp1.fb_read_u8(a),
            0x05D0_0000..=0x05D7_FFFF => {
                let w = self.vdp.vdp1_reg_read_u16(a);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x05E0_0000..=0x05EF_FFFF => self.vdp.vdp2.vram_read_u8(a),
            0x05F0_0000..=0x05F7_FFFF => {
                let w = self.vdp.vdp2.cram_read_u16(a);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x05F8_0000..=0x05FB_FFFF => {
                let w = self.vdp.vdp2.reg_read_u16(a);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x05FE_0000..=0x05FE_FFFF => {
                let v = self.scu.read_u32(a);
                let shift = (3 - (a & 3)) * 8;
                (v >> shift) as u8
            }
            _ => 0xFF,
        }
    }

    #[inline]
    pub fn read_u16_phys(&mut self, paddr: u32) -> u16 {
        let a = paddr & 0x1FFF_FFFE;
        if self.track_mem_access {
            self.last_mem_access = Some((a, 2, false));
        }
        match a {
            0x0600_0000..=0x07FF_FFFF => {
                let idx = (a as usize) & (SATURN_WRAM_H_BYTES - 1);
                u16::from_be_bytes([self.wram_h[idx], self.wram_h[idx + 1]])
            }
            0x0020_0000..=0x003F_FFFF => {
                let idx = (a as usize) & (SATURN_WRAM_L_BYTES - 1);
                u16::from_be_bytes([self.wram_l[idx], self.wram_l[idx + 1]])
            }
            0x0000_0000..=0x000F_FFFF => {
                let idx = (a as usize) & (SATURN_BIOS_BYTES - 1);
                u16::from_be_bytes([self.bios_rom[idx], self.bios_rom[idx + 1]])
            }
            0x0010_0000..=0x0017_FFFF => {
                let hi = self.smpc.read_u8(a);
                let lo = self.smpc.read_u8(a + 1);
                u16::from_be_bytes([hi, lo])
            }
            0x0018_0000..=0x001F_FFFF => {
                let hi = self.backup_cart.read_internal_bup_u8(a);
                let lo = self.backup_cart.read_internal_bup_u8(a + 1);
                u16::from_be_bytes([hi, lo])
            }
            0x0200_0000..=0x03FF_FFFF => {
                let hi = self.backup_cart.read_cs0_u8(a);
                let lo = self.backup_cart.read_cs0_u8(a + 1);
                u16::from_be_bytes([hi, lo])
            }
            0x0400_0000..=0x04FF_FFFF => {
                let hi = self.backup_cart.read_cs1_u8(a);
                let lo = self.backup_cart.read_cs1_u8(a + 1);
                u16::from_be_bytes([hi, lo])
            }
            0x0580_0000..=0x058F_FFFF => self.cdblock.read_u16(a),
            0x05A0_0000..=0x05BF_FFFF => self.scsp.read_u16(a - 0x05A0_0000),
            0x05C0_0000..=0x05C7_FFFF => self.vdp.vdp1.vram_read_u16(a),
            0x05C8_0000..=0x05CF_FFFF => self.vdp.vdp1.fb_read_u16(a),
            0x05D0_0000..=0x05D7_FFFF => self.vdp.vdp1_reg_read_u16(a),
            0x05E0_0000..=0x05EF_FFFF => self.vdp.vdp2.vram_read_u16(a),
            0x05F0_0000..=0x05F7_FFFF => self.vdp.vdp2.cram_read_u16(a),
            0x05F8_0000..=0x05FB_FFFF => self.vdp.vdp2.reg_read_u16(a),
            0x05FE_0000..=0x05FE_FFFF => {
                let v = self.scu.read_u32(a);
                if (a & 2) == 0 {
                    (v >> 16) as u16
                } else {
                    v as u16
                }
            }
            _ => 0xFFFF,
        }
    }

    #[inline]
    pub fn read_u32_phys(&mut self, paddr: u32) -> u32 {
        let a = paddr & 0x1FFF_FFFC;
        if self.track_mem_access {
            self.last_mem_access = Some((a, 4, false));
        }
        match a {
            0x0600_0000..=0x07FF_FFFF => {
                let idx = (a as usize) & (SATURN_WRAM_H_BYTES - 1);
                u32::from_be_bytes([
                    self.wram_h[idx],
                    self.wram_h[idx + 1],
                    self.wram_h[idx + 2],
                    self.wram_h[idx + 3],
                ])
            }
            0x0020_0000..=0x003F_FFFF => {
                let idx = (a as usize) & (SATURN_WRAM_L_BYTES - 1);
                u32::from_be_bytes([
                    self.wram_l[idx],
                    self.wram_l[idx + 1],
                    self.wram_l[idx + 2],
                    self.wram_l[idx + 3],
                ])
            }
            0x0000_0000..=0x000F_FFFF => {
                if self.hle_bios_active
                    && (HLE_SCU_HANDLER_TABLE_BASE..=HLE_SCU_HANDLER_TABLE_END).contains(&a)
                {
                    let idx = ((a - HLE_SCU_HANDLER_TABLE_BASE) >> 2) as usize;
                    return self.hle_bios.scu_int_handlers[idx];
                }
                let idx = (a as usize) & (SATURN_BIOS_BYTES - 1);
                u32::from_be_bytes([
                    self.bios_rom[idx],
                    self.bios_rom[idx + 1],
                    self.bios_rom[idx + 2],
                    self.bios_rom[idx + 3],
                ])
            }
            0x0580_0000..=0x058F_FFFF => self.cdblock.read_u32(a),
            0x05A0_0000..=0x05BF_FFFF => self.scsp.read_u32(a - 0x05A0_0000),
            0x05C0_0000..=0x05C7_FFFF => self.vdp.vdp1.vram_read_u32(a),
            0x05C8_0000..=0x05CF_FFFF => self.vdp.vdp1.fb_read_u32(a),
            0x05D0_0000..=0x05D7_FFFF => {
                let hi = u32::from(self.vdp.vdp1_reg_read_u16(a));
                let lo = u32::from(self.vdp.vdp1_reg_read_u16(a + 2));
                (hi << 16) | lo
            }
            0x05E0_0000..=0x05EF_FFFF => self.vdp.vdp2.vram_read_u32(a),
            0x05F0_0000..=0x05F7_FFFF => self.vdp.vdp2.cram_read_u32(a),
            0x05F8_0000..=0x05FB_FFFF => self.vdp.vdp2.reg_read_u32(a),
            0x05FE_0000..=0x05FE_FFFF => self.scu.read_u32(a),
            _ => {
                let hi = u32::from(self.read_u16_phys(a));
                let lo = u32::from(self.read_u16_phys(a + 2));
                (hi << 16) | lo
            }
        }
    }

    #[inline]
    pub fn write_u8_phys(&mut self, paddr: u32, val: u8) {
        let a = paddr & 0x1FFF_FFFF;
        if self.track_mem_access {
            self.last_mem_access = Some((a, 1, true));
        }
        match a {
            0x0600_0000..=0x07FF_FFFF => {
                let idx = (a as usize) & (SATURN_WRAM_H_BYTES - 1);
                self.wram_h[idx] = val;
                self.mark_wram_h_page(idx);
            }
            0x0020_0000..=0x003F_FFFF => {
                let idx = (a as usize) & (SATURN_WRAM_L_BYTES - 1);
                self.wram_l[idx] = val;
                self.mark_wram_l_page(idx);
            }
            0x0010_0000..=0x0017_FFFF => {
                self.smpc.write_u8(a, val);
                if !self.smpc.pending_events.is_empty() {
                    self.yield_requested = true;
                }
            }
            0x0018_0000..=0x001F_FFFF => self.backup_cart.write_internal_bup_u8(a, val),
            0x0100_0000..=0x017F_FFFF => {
                self.pending_slave_fti = true;
                self.minit_pulses = self.minit_pulses.wrapping_add(1);
                self.yield_requested = true;
            }
            0x0180_0000..=0x01FF_FFFF => {
                self.pending_master_fti = true;
                self.sinit_pulses = self.sinit_pulses.wrapping_add(1);
                self.yield_requested = true;
            }
            0x0200_0000..=0x03FF_FFFF => {
                if let Some(off) = self.backup_cart.write_cs0_u8(a, val) {
                    self.mark_cart_ram_page(off);
                }
            }
            0x0400_0000..=0x04FF_FFFF => self.backup_cart.write_cs1_u8(a, val),
            0x0580_0000..=0x058F_FFFF => {
                self.cdblock.write_u16(a, u16::from(val));
            }
            0x05A0_0000..=0x05BF_FFFF => {
                let local = a - 0x05A0_0000;
                self.scsp.write_u8(local, val);
                if local < 0x10_0000 {
                    self.mark_scsp_ram_page(local as usize);
                }
            }
            0x05C0_0000..=0x05C7_FFFF => {
                self.vdp.vdp1.vram_write_u8(a, val);
                self.mark_vdp1_vram_page(a as usize);
            }
            0x05C8_0000..=0x05CF_FFFF => {
                let bank = self.vdp.vdp1.draw_fb_idx;
                self.vdp.vdp1.fb_write_u8(a, val);
                self.mark_vdp1_fb_page(bank, a as usize);
            }
            0x05E0_0000..=0x05EF_FFFF => {
                self.vdp.vdp2.vram_write_u8(a, val);
                self.mark_vdp2_vram_page(a as usize);
            }
            _ => {}
        }
    }

    #[inline]
    pub fn write_u16_phys(&mut self, paddr: u32, val: u16) {
        let a = paddr & 0x1FFF_FFFE;
        if self.track_mem_access {
            self.last_mem_access = Some((a, 2, true));
        }
        match a {
            0x0600_0000..=0x07FF_FFFF => {
                let idx = (a as usize) & (SATURN_WRAM_H_BYTES - 1);
                let b = val.to_be_bytes();
                self.wram_h[idx] = b[0];
                self.wram_h[idx + 1] = b[1];
                self.mark_wram_h_page(idx);
            }
            0x0020_0000..=0x003F_FFFF => {
                let idx = (a as usize) & (SATURN_WRAM_L_BYTES - 1);
                let b = val.to_be_bytes();
                self.wram_l[idx] = b[0];
                self.wram_l[idx + 1] = b[1];
                self.mark_wram_l_page(idx);
            }
            0x0010_0000..=0x0017_FFFF => {
                self.smpc.write_u8(a + 1, val as u8);
                if !self.smpc.pending_events.is_empty() {
                    self.yield_requested = true;
                }
            }
            0x0018_0000..=0x001F_FFFF => {
                self.backup_cart.write_internal_bup_u8(a + 1, val as u8);
            }
            0x0100_0000..=0x017F_FFFF => {
                self.pending_slave_fti = true;
                self.minit_pulses = self.minit_pulses.wrapping_add(1);
                self.yield_requested = true;
            }
            0x0180_0000..=0x01FF_FFFF => {
                self.pending_master_fti = true;
                self.sinit_pulses = self.sinit_pulses.wrapping_add(1);
                self.yield_requested = true;
            }
            0x0200_0000..=0x03FF_FFFF => {
                let b = val.to_be_bytes();
                if let Some(off) = self.backup_cart.write_cs0_u8(a, b[0]) {
                    self.mark_cart_ram_page(off);
                }
                if let Some(off) = self.backup_cart.write_cs0_u8(a + 1, b[1]) {
                    self.mark_cart_ram_page(off);
                }
            }
            0x0400_0000..=0x04FF_FFFF => {
                self.backup_cart.write_cs1_u8(a + 1, val as u8);
            }
            0x0580_0000..=0x058F_FFFF => self.cdblock.write_u16(a, val),
            0x05A0_0000..=0x05BF_FFFF => {
                let local = a - 0x05A0_0000;
                self.scsp.write_u16(local, val);
                if local < 0x10_0000 {
                    self.mark_scsp_ram_page(local as usize);
                }
            }
            0x05C0_0000..=0x05C7_FFFF => {
                self.vdp.vdp1.vram_write_u16(a, val);
                self.mark_vdp1_vram_page(a as usize);
            }
            0x05C8_0000..=0x05CF_FFFF => {
                let bank = self.vdp.vdp1.draw_fb_idx;
                self.vdp.vdp1.fb_write_u16(a, val);
                self.mark_vdp1_fb_page(bank, a as usize);
            }
            0x05D0_0000..=0x05D7_FFFF => {
                self.vdp.vdp1_reg_write_u16(a, val);
                if self.vdp.vdp1.take_draw_end_irq() {
                    self.scu.raise_irq(scu_irq::SPRITE_DRAW_END);
                    self.dirty_vdp1_fb.mark_all_dirty();
                    self.pending_scu_service = true;
                }
            }
            0x05E0_0000..=0x05EF_FFFF => {
                self.vdp.vdp2.vram_write_u16(a, val);
                self.mark_vdp2_vram_page(a as usize);
            }
            0x05F0_0000..=0x05F7_FFFF => self.vdp.vdp2.cram_write_u16(a, val),
            0x05F8_0000..=0x05FB_FFFF => self.vdp.vdp2.reg_write_u16(a, val),
            0x05FE_0000..=0x05FE_FFFF => {
                let need = self.scu.write_u32(a, u32::from(val));
                if need {
                    self.pending_scu_service = true;
                    self.yield_requested = true;
                }
            }
            _ => {}
        }
    }

    #[inline]
    pub fn write_u32_phys(&mut self, paddr: u32, val: u32) {
        let a = paddr & 0x1FFF_FFFC;
        if self.track_mem_access {
            self.last_mem_access = Some((a, 4, true));
        }
        if self.hle_bios_active && (HLE_SYSCALL_MMIO_BASE..=HLE_SYSCALL_MMIO_END).contains(&a) {
            self.pending_hle_syscall = Some(val);
            self.yield_requested = true;
            return;
        }
        match a {
            0x0600_0000..=0x07FF_FFFF => {
                let idx = (a as usize) & (SATURN_WRAM_H_BYTES - 1);
                let b = val.to_be_bytes();
                self.wram_h[idx..idx + 4].copy_from_slice(&b);
                self.mark_wram_h_page(idx);
            }
            0x0020_0000..=0x003F_FFFF => {
                let idx = (a as usize) & (SATURN_WRAM_L_BYTES - 1);
                let b = val.to_be_bytes();
                self.wram_l[idx..idx + 4].copy_from_slice(&b);
                self.mark_wram_l_page(idx);
            }
            0x0100_0000..=0x017F_FFFF => {
                self.pending_slave_fti = true;
                self.minit_pulses = self.minit_pulses.wrapping_add(1);
                self.yield_requested = true;
            }
            0x0180_0000..=0x01FF_FFFF => {
                self.pending_master_fti = true;
                self.sinit_pulses = self.sinit_pulses.wrapping_add(1);
                self.yield_requested = true;
            }
            0x0200_0000..=0x03FF_FFFF => {
                let b = val.to_be_bytes();
                for (i, &byte) in b.iter().enumerate() {
                    if let Some(off) = self.backup_cart.write_cs0_u8(a + i as u32, byte) {
                        self.mark_cart_ram_page(off);
                    }
                }
            }
            0x0580_0000..=0x058F_FFFF => self.cdblock.write_u32(a, val),
            0x05A0_0000..=0x05BF_FFFF => {
                let local = a - 0x05A0_0000;
                self.scsp.write_u32(local, val);
                if local < 0x10_0000 {
                    self.mark_scsp_ram_page(local as usize);
                }
            }
            0x05C0_0000..=0x05C7_FFFF => {
                self.vdp.vdp1.vram_write_u32(a, val);
                self.mark_vdp1_vram_page(a as usize);
            }
            0x05C8_0000..=0x05CF_FFFF => {
                let bank = self.vdp.vdp1.draw_fb_idx;
                self.vdp.vdp1.fb_write_u32(a, val);
                self.mark_vdp1_fb_page(bank, a as usize);
            }
            0x05D0_0000..=0x05D7_FFFF => {
                self.vdp.vdp1_reg_write_u16(a, (val >> 16) as u16);
                self.vdp.vdp1_reg_write_u16(a + 2, val as u16);
                if self.vdp.vdp1.take_draw_end_irq() {
                    self.scu.raise_irq(scu_irq::SPRITE_DRAW_END);
                    self.dirty_vdp1_fb.mark_all_dirty();
                    self.pending_scu_service = true;
                }
            }
            0x05E0_0000..=0x05EF_FFFF => {
                self.vdp.vdp2.vram_write_u32(a, val);
                self.mark_vdp2_vram_page(a as usize);
            }
            0x05F0_0000..=0x05F7_FFFF => self.vdp.vdp2.cram_write_u32(a, val),
            0x05F8_0000..=0x05FB_FFFF => self.vdp.vdp2.reg_write_u32(a, val),
            0x05FE_0000..=0x05FE_FFFF => {
                if self.scu.write_u32(a, val) {
                    self.pending_scu_service = true;
                    self.yield_requested = true;
                }
            }
            _ => {
                self.write_u16_phys(a, (val >> 16) as u16);
                self.write_u16_phys(a + 2, val as u16);
            }
        }
    }

    /// Runs pending SCU immediate DMAs and SCU DSP execution/single-step cleanly against the bus.
    pub fn service_scu(&mut self, dsp_steps: u32) {
        // Temporarily move Scu out via `core::mem::take` so SCU DMA/DSP can access `self` cleanly
        // with zero unsafe code and zero heap allocations!
        let mut scu = core::mem::take(&mut self.scu);

        // 1. Immediate SCU Direct/Indirect DMA (`D0`/`D1`/`D2`)
        scu.service_dma(dma_factor::IMMEDIATE, self);

        // 2. SCU DSP single-step (`PPAF.ES`) or active cycle budget (`PPAF.EX`)
        if scu.dsp_step_pending {
            scu.dsp_step_pending = false;
            if scu.dsp.step_one(self) {
                scu.raise_irq(scu_irq::DSP_END);
            }
        }
        if dsp_steps > 0 && scu.dsp.ex && !scu.dsp.ep && scu.dsp.run_steps(self, dsp_steps) {
            scu.raise_irq(scu_irq::DSP_END);
        }

        self.scu = scu;
        self.pending_scu_service = false;
    }

    /// Triggers SCU DMA channels armed for hardware event `factor` (`VBlank-In`, `HBlank-In`,
    /// `Timer 0/1`, `Sound Request`, `Sprite Draw End`, etc.).
    pub fn trigger_scu_dma_factor(&mut self, factor: u8) {
        let any_armed = self
            .scu
            .dma
            .iter()
            .any(|c| c.enable && c.factor() == factor);
        if !any_armed {
            return;
        }
        let mut scu = core::mem::take(&mut self.scu);
        scu.service_dma(factor, self);
        self.scu = scu;
    }

    pub fn peripherals_snapshot(&self) -> SaturnPeripheralsSnapshot {
        SaturnPeripheralsSnapshot {
            scu: self.scu.clone(),
            smpc: self.smpc.clone(),
            cdblock: self.cdblock.snapshot(),
            internal_bup: self.backup_cart.internal_bup.clone(),
            internal_bup_dirty: self.backup_cart.internal_dirty,
            configured_cart: self.backup_cart.configured_slot,
            active_cart: self.backup_cart.active_cart,
            cart_bup: self.backup_cart.cart_bup.clone(),
            cart_bup_dirty: self.backup_cart.cart_bup_dirty,
            cart_bup_mounted: self.backup_cart.cart_bup_mounted,
            disc_cart_hint: self.backup_cart.disc_cart_hint,
            hle_bios: self.hle_bios.clone(),
            hle_bios_active: self.hle_bios_active,
            pending_master_fti: self.pending_master_fti,
            pending_slave_fti: self.pending_slave_fti,
            minit_pulses: self.minit_pulses,
            sinit_pulses: self.sinit_pulses,
        }
    }

    pub fn restore_peripherals(&mut self, snap: SaturnPeripheralsSnapshot) {
        self.scu = snap.scu;
        self.scu.post_load_restore();
        self.smpc = snap.smpc;
        self.cdblock.restore_snapshot(snap.cdblock);
        self.backup_cart.internal_bup = snap.internal_bup;
        self.backup_cart.internal_dirty = snap.internal_bup_dirty;
        self.backup_cart.configured_slot = snap.configured_cart;
        self.backup_cart.active_cart = snap.active_cart;
        self.backup_cart.cart_bup = snap.cart_bup;
        self.backup_cart.cart_bup_dirty = snap.cart_bup_dirty;
        self.backup_cart.cart_bup_mounted = snap.cart_bup_mounted;
        self.backup_cart.disc_cart_hint = snap.disc_cart_hint;
        self.backup_cart.post_load_restore();
        self.hle_bios = snap.hle_bios;
        self.hle_bios_active = snap.hle_bios_active;
        self.pending_master_fti = snap.pending_master_fti;
        self.pending_slave_fti = snap.pending_slave_fti;
        self.minit_pulses = snap.minit_pulses;
        self.sinit_pulses = snap.sinit_pulses;
    }
}

impl ScuDmaBus for SaturnBus {
    #[inline]
    fn dma_read_u8(&mut self, addr: u32) -> u8 {
        self.read_u8_phys(addr)
    }

    #[inline]
    fn dma_read_u16(&mut self, addr: u32) -> u16 {
        self.read_u16_phys(addr)
    }

    #[inline]
    fn dma_read_u32(&mut self, addr: u32) -> u32 {
        self.read_u32_phys(addr)
    }

    #[inline]
    fn dma_write_u8(&mut self, addr: u32, val: u8) {
        self.write_u8_phys(addr, val);
    }

    #[inline]
    fn dma_write_u16(&mut self, addr: u32, val: u16) {
        self.write_u16_phys(addr, val);
    }

    #[inline]
    fn dma_write_u32(&mut self, addr: u32, val: u32) {
        self.write_u32_phys(addr, val);
    }
}

/// Zero-overhead Master SH-2 view over [`SaturnBus`] (connects SCU external IRL & SMPC NMI).
pub struct MasterBusView<'a>(pub &'a mut SaturnBus);

impl Sh2Bus for MasterBusView<'_> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        self.0.read_u8_phys(addr)
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        self.0.read_u16_phys(addr)
    }

    #[inline]
    fn read32(&mut self, addr: u32) -> u32 {
        self.0.read_u32_phys(addr)
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        self.0.write_u8_phys(addr, val);
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        self.0.write_u16_phys(addr, val);
    }

    #[inline]
    fn write32(&mut self, addr: u32, val: u32) {
        self.0.write_u32_phys(addr, val);
    }

    #[inline]
    fn read_code16(&self, addr: u32) -> u16 {
        self.0.peek_code16_phys(addr)
    }

    #[inline]
    fn external_irq(&self) -> Option<(u8, Option<u8>)> {
        self.0.scu.highest_pending_irq()
    }

    #[inline]
    fn acknowledge_irq(&mut self, _level: u8, vector: u8) {
        self.0.scu.acknowledge_irq(vector);
    }

    #[inline]
    fn nmi_pending(&self) -> bool {
        self.0.smpc.nmi_pending
    }

    #[inline]
    fn acknowledge_nmi(&mut self) {
        self.0.smpc.nmi_pending = false;
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.0.yield_requested
    }
}

/// Zero-overhead Slave SH-2 view over [`SaturnBus`] (receives on-chip FRT/FTI/WDT/DIVU/DMAC IRQs).
pub struct SlaveBusView<'a>(pub &'a mut SaturnBus);

impl Sh2Bus for SlaveBusView<'_> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        self.0.read_u8_phys(addr)
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        self.0.read_u16_phys(addr)
    }

    #[inline]
    fn read32(&mut self, addr: u32) -> u32 {
        self.0.read_u32_phys(addr)
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        self.0.write_u8_phys(addr, val);
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        self.0.write_u16_phys(addr, val);
    }

    #[inline]
    fn write32(&mut self, addr: u32, val: u32) {
        self.0.write_u32_phys(addr, val);
    }

    #[inline]
    fn read_code16(&self, addr: u32) -> u16 {
        self.0.peek_code16_phys(addr)
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.0.yield_requested
    }
}

/// Zero-overhead Motorola 68EC000 sound CPU bus adapter over [`Scsp`] (`512 KiB` Sound RAM +
/// `0x100000..=0x100FFF` SCSP registers + priority-encoded `m68k_ipl()`).
pub struct ScspM68kBus<'a> {
    pub scsp: &'a mut Scsp,
    pub dirty_scsp_ram: &'a mut DirtyPageBitset,
}

impl BusM68k for ScspM68kBus<'_> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        self.scsp.read_u8(addr & 0x1F_FFFF)
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        self.scsp.read_u16(addr & 0x1F_FFFE)
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        let a = addr & 0x1F_FFFF;
        self.scsp.write_u8(a, val);
        if a < 0x10_0000 {
            self.dirty_scsp_ram
                .mark_dirty(((a as usize) >> PAGE_SHIFT) & (SCSP_RAM_PAGES - 1));
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        let a = addr & 0x1F_FFFE;
        self.scsp.write_u16(a, val);
        if a < 0x10_0000 {
            self.dirty_scsp_ram
                .mark_dirty(((a as usize) >> PAGE_SHIFT) & (SCSP_RAM_PAGES - 1));
        }
    }

    #[inline]
    fn peek8(&self, addr: u32) -> u8 {
        self.scsp.peek_u8(addr & 0x1F_FFFF)
    }

    #[inline]
    fn peek16(&self, addr: u32) -> u16 {
        self.scsp.peek_u16(addr & 0x1F_FFFE)
    }

    #[inline]
    fn irq_level(&self) -> u8 {
        self.scsp.m68k_ipl()
    }
}

/// Read-only `BusM68k` adapter for side-effect-free `DebugInspector` 68EC000 disassembly.
pub struct ScspM68kPeekBus<'a>(pub &'a Scsp);

impl BusM68k for ScspM68kPeekBus<'_> {
    fn read8(&mut self, addr: u32) -> u8 {
        self.0.peek_u8(addr & 0x1F_FFFF)
    }

    fn read16(&mut self, addr: u32) -> u16 {
        self.0.peek_u16(addr & 0x1F_FFFE)
    }

    fn write8(&mut self, _addr: u32, _val: u8) {}

    fn write16(&mut self, _addr: u32, _val: u16) {}

    fn peek8(&self, addr: u32) -> u8 {
        self.0.peek_u8(addr & 0x1F_FFFF)
    }

    fn peek16(&self, addr: u32) -> u16 {
        self.0.peek_u16(addr & 0x1F_FFFE)
    }
}
