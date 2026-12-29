// SPDX-License-Identifier: MIT
//! Static-dispatch PS1 MIPS I R3000A Memory Bus ([`PsxBus`]) implementing
//! [`wasmulator_cpu_mips_r3000a::BusR3000a`] with zero `dyn` in hot paths:
//! - `2 MiB` Main RAM (`0x0000_0000..=0x007F_FFFF` mirrored) with 4 KiB [`DirtyPageBitset`]
//!   write-watch & DMA I-Cache invalidation bitset
//! - `1 KiB` Scratchpad SRAM (`0x1F80_0000..=0x1F80_03FF`)
//! - `I_STAT` (`0x1F80_1070`) & `I_MASK` (`0x1F80_1074`) interrupt controller (`IRQ0..IRQ10`)
//! - `MEM_CTRL` (`0x1F80_1000..=0x1F80_1023`), `RAM_SIZE` (`0x1F80_1060`), `CACHE_CTRL` (`0xFFFE_0130`)
//! - Direct MMIO routing to `SIO0`, `DMA`, `Timers`, `CD-ROM`, `GPU`, `MDEC`, `SPU`
//! - Clean-Room HLE BIOS PC/SYSCALL hooks seamlessly bypassed when optional `512 KiB` BYO BIOS is mounted.

use wasmulator_cpu_mips_r3000a::{virtual_to_physical, BusR3000a, R3000aState};
use wasmulator_runtime_common::{DirtyPageBitset, PAGE_SHIFT};
use wasmulator_sound_psx_spu::PsxSpu;

use crate::cdrom::PsxCdrom;
use crate::dma::PsxDma;
use crate::gpu::PsxGpu;
use crate::hle_bios::{
    build_virtual_bios_rom, handle_a0, handle_b0, handle_c0, handle_hle_exception_vector,
    handle_hle_return_from_exception, handle_hle_syscall, PsxHleBios, VECTOR_A0, VECTOR_B0,
    VECTOR_C0, VECTOR_EXC, VECTOR_EXC_RET,
};
use crate::mdec::PsxMdec;
use crate::profile::{PsxConfig, PSX_BIOS_BYTES, PSX_MAIN_RAM_BYTES, PSX_SCRATCHPAD_BYTES};
use crate::sio::PsxSio;
use crate::timers::PsxTimers;

/// Number of 4 KiB pages in `2 MiB` Main RAM (`512` pages = `8` `u64` words).
pub const MAIN_RAM_PAGES: usize = PSX_MAIN_RAM_BYTES >> PAGE_SHIFT;

/// PS1 Interrupt bit for SPU `IRQ9`.
pub const IRQ_SPU: u32 = 1 << 9;

/// Complete static-dispatch PS1 System Bus (`BusR3000a`).
pub struct PsxBus {
    /// `2 MiB` Main RAM (`0x0000_0000..=0x001F_FFFF`).
    pub ram: Vec<u8>,
    /// 4 KiB Dirty-Page write-watch bitset for O(dirty) Adaptive Rewind (`512` pages).
    pub dirty_pages: DirtyPageBitset,
    /// Bitset of Main RAM 4 KiB pages written by DMA/HLE needing CPU `DecodedBlockCache` invalidation.
    pub dma_invalidated_pages: [u64; 8],
    /// Fast summary flag indicating whether any bit in `dma_invalidated_pages` is set.
    pub dma_invalidated_any: bool,
    /// `1 KiB` Scratchpad fast SRAM (`0x1F80_0000..=0x1F80_03FF`).
    pub scratchpad: [u8; PSX_SCRATCHPAD_BYTES],
    /// Optional user-supplied `512 KiB` BYO BIOS (`None` -> Clean-Room HLE BIOS active).
    pub byo_bios: Option<Vec<u8>>,
    /// Compact virtual BIOS ROM stub used when `byo_bios.is_none()`.
    pub hle_rom_stub: Vec<u8>,
    /// Interrupt Status (`0x1F80_1070`, write AND-clears bits).
    pub i_stat: u32,
    /// Interrupt Mask (`0x1F80_1074`).
    pub i_mask: u32,
    /// Memory Control registers (`0x1F80_1000..=0x1F80_1023`).
    pub mem_ctrl: [u32; 9],
    /// RAM Size register (`0x1F80_1060`).
    pub ram_size_reg: u32,
    /// Cache Control register (`0xFFFE_0130`).
    pub cache_ctrl: u32,
    /// Pending cache-control update for `CpuR3000a::set_cache_control`.
    pub cache_ctrl_dirty: bool,
    /// Subsystems.
    pub gpu: PsxGpu,
    pub mdec: PsxMdec,
    pub cdrom: PsxCdrom,
    pub sio: PsxSio,
    pub dma: PsxDma,
    pub timers: PsxTimers,
    pub spu: PsxSpu,
    pub hle: PsxHleBios,
    /// Yield signal forcing `CpuR3000a::step_block` to break cleanly for DMA / PGXP / I-Cache sync.
    pub yield_requested: bool,
}

impl PsxBus {
    pub fn new(config: PsxConfig) -> Self {
        Self {
            ram: vec![0u8; PSX_MAIN_RAM_BYTES],
            dirty_pages: DirtyPageBitset::new(MAIN_RAM_PAGES),
            dma_invalidated_pages: [0u64; 8],
            dma_invalidated_any: false,
            scratchpad: [0u8; PSX_SCRATCHPAD_BYTES],
            byo_bios: None,
            hle_rom_stub: build_virtual_bios_rom(),
            i_stat: 0,
            i_mask: 0,
            mem_ctrl: [
                0x1F00_0000,
                0x1F80_2000,
                0x0013_243F,
                0x0000_3022,
                0x0013_243F,
                0x2009_31E1,
                0x0007_0777,
                0x0003_1125,
                0x0000_0B88,
            ],
            ram_size_reg: 0x0000_0B88,
            cache_ctrl: 0x0001_E988,
            cache_ctrl_dirty: false,
            gpu: PsxGpu::new(config.video, config.software_3d_enabled),
            mdec: PsxMdec::new(),
            cdrom: PsxCdrom::new(),
            sio: PsxSio::new(config.controller_mode),
            dma: PsxDma::new(),
            timers: PsxTimers::new(),
            spu: PsxSpu::new(),
            hle: PsxHleBios::new(),
            yield_requested: false,
        }
    }

    pub fn reset(&mut self) {
        self.ram.fill(0);
        self.dirty_pages.mark_all_dirty();
        self.dma_invalidated_pages = [u64::MAX; 8];
        self.dma_invalidated_any = true;
        self.scratchpad.fill(0);
        self.i_stat = 0;
        self.i_mask = 0;
        self.ram_size_reg = 0x0000_0B88;
        self.cache_ctrl = 0x0001_E988;
        self.cache_ctrl_dirty = true;
        self.gpu.reset();
        self.mdec.reset();
        self.cdrom.reset();
        self.sio.reset();
        self.dma.reset();
        self.timers.reset();
        self.spu.reset();
        self.hle.reset();
        self.yield_requested = false;
    }

    /// Returns `true` when Clean-Room HLE BIOS is active (no BYO `512 KiB` BIOS mounted).
    #[inline]
    pub const fn is_hle_bios_active(&self) -> bool {
        self.byo_bios.is_none()
    }

    #[inline]
    fn mark_ram_dirty(&mut self, offset: usize) {
        let page = (offset & (PSX_MAIN_RAM_BYTES - 1)) >> PAGE_SHIFT;
        self.dirty_pages.mark_dirty(page);
    }

    #[inline]
    fn mark_dma_ram_dirty(&mut self, offset: usize) {
        let page = (offset & (PSX_MAIN_RAM_BYTES - 1)) >> PAGE_SHIFT;
        self.dirty_pages.mark_dirty(page);
        let word = page >> 6;
        let bit = page & 63;
        if word < self.dma_invalidated_pages.len() {
            self.dma_invalidated_pages[word] |= 1u64 << bit;
            self.dma_invalidated_any = true;
        }
    }

    /// Writes a contiguous block into Main RAM, updating dirty-page & DMA I-Cache bitsets.
    pub fn write_ram_block(&mut self, offset: usize, data: &[u8]) {
        if data.is_empty() || offset >= PSX_MAIN_RAM_BYTES {
            return;
        }
        let end = (offset + data.len()).min(PSX_MAIN_RAM_BYTES);
        self.ram[offset..end].copy_from_slice(&data[..end - offset]);
        let start_page = offset >> PAGE_SHIFT;
        let end_page = (end - 1) >> PAGE_SHIFT;
        for p in start_page..=end_page {
            self.dirty_pages.mark_dirty(p);
            self.dma_invalidated_pages[p >> 6] |= 1u64 << (p & 63);
        }
        self.dma_invalidated_any = true;
        if offset < 0x90 && end > 0x80 {
            self.hle.custom_exception_handler = true;
        }
    }

    /// Zero-fills a contiguous block in Main RAM, updating dirty-page & DMA I-Cache bitsets.
    pub fn zero_ram_block(&mut self, offset: usize, len: usize) {
        if len == 0 || offset >= PSX_MAIN_RAM_BYTES {
            return;
        }
        let end = (offset + len).min(PSX_MAIN_RAM_BYTES);
        self.ram[offset..end].fill(0);
        let start_page = offset >> PAGE_SHIFT;
        let end_page = (end - 1) >> PAGE_SHIFT;
        for p in start_page..=end_page {
            self.dirty_pages.mark_dirty(p);
            self.dma_invalidated_pages[p >> 6] |= 1u64 << (p & 63);
        }
        self.dma_invalidated_any = true;
    }

    /// Reads a 32-bit little-endian word directly from Main RAM (wrapped to 2 MiB).
    #[inline]
    pub fn peek_ram_u32(&self, addr: u32) -> u32 {
        let off = (addr & 0x001F_FFFC) as usize;
        u32::from_le_bytes([
            self.ram[off],
            self.ram[off + 1],
            self.ram[off + 2],
            self.ram[off + 3],
        ])
    }

    /// Writes a 32-bit little-endian word into Main RAM from DMA, marking dirty & I-Cache pages.
    #[inline]
    fn dma_write_ram_u32(&mut self, addr: u32, val: u32) {
        let off = (addr & 0x001F_FFFC) as usize;
        self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
        self.mark_dma_ram_dirty(off);
        if (0x80..0x90).contains(&off) {
            self.hle.custom_exception_handler = true;
        }
    }

    /// Executes any triggered DMA channels (`0..7`), updating `I_STAT` (`IRQ3`) and DMA page flags.
    pub fn service_pending_dma(&mut self) {
        while self.dma.pending_channels != 0 {
            let pending = self.dma.pending_channels;
            for ch in 0..7usize {
                if (pending & (1 << ch)) != 0 {
                    self.execute_dma_channel(ch);
                }
            }
        }
    }

    fn execute_dma_channel(&mut self, ch: usize) {
        if !self.dma.channel_master_enabled(ch) || !self.dma.channels[ch].is_active_for_channel(ch)
        {
            self.dma.pending_channels &= !(1 << ch);
            return;
        }

        match ch {
            // Channel 0: MDECin (Main RAM -> MDEC Command/Data)
            0 => {
                let mut addr = self.dma.channels[0].madr & 0x001F_FFFC;
                let step = self.dma.channels[0].step_bytes();
                let words = self.dma.channels[0].transfer_words();
                if self.dma.channels[0].from_ram() {
                    for _ in 0..words {
                        let w = self.peek_ram_u32(addr);
                        self.mdec.write_command(w);
                        addr = (addr.wrapping_add(step as u32)) & 0x001F_FFFC;
                    }
                    self.dma.channels[0].madr = addr;
                }
            }
            // Channel 1: MDECout (MDEC Data-Out -> Main RAM)
            1 => {
                let mut addr = self.dma.channels[1].madr & 0x001F_FFFC;
                let step = self.dma.channels[1].step_bytes();
                let mut words = self.dma.channels[1].transfer_words();
                // If SyncMode 1 was started with block_count == 0 (e.g., 4-bit/8-bit single
                // 8x8 block smaller than one 32-word block), drain all ready MDEC output words.
                if words == 0 && self.dma.channels[1].sync_mode() == 1 {
                    words = self.mdec.out_fifo_len() as u32;
                }
                if !self.dma.channels[1].from_ram() {
                    for _ in 0..words {
                        let w = self.mdec.read_data();
                        self.dma_write_ram_u32(addr, w);
                        addr = (addr.wrapping_add(step as u32)) & 0x001F_FFFC;
                    }
                    self.dma.channels[1].madr = addr;
                }
            }
            // Channel 2: GPU (Block CPU<->VRAM or Linked-List Ordering Table)
            2 => {
                let sync = self.dma.channels[2].sync_mode();
                let from_ram = self.dma.channels[2].from_ram();
                if sync == 2 {
                    let start_addr = self.dma.channels[2].madr & 0x001F_FFFC;
                    self.execute_gpu_linked_list(start_addr);
                    self.dma.channels[2].madr = 0x00FF_FFFF;
                } else {
                    let mut addr = self.dma.channels[2].madr & 0x001F_FFFC;
                    let step = self.dma.channels[2].step_bytes();
                    let words = self.dma.channels[2].transfer_words();
                    if from_ram {
                        for _ in 0..words {
                            let w = self.peek_ram_u32(addr);
                            let irq = self.gpu.write_gp0(w);
                            self.i_stat |= irq;
                            addr = (addr.wrapping_add(step as u32)) & 0x001F_FFFC;
                        }
                    } else {
                        for _ in 0..words {
                            let w = self.gpu.read_gpuread();
                            self.dma_write_ram_u32(addr, w);
                            addr = (addr.wrapping_add(step as u32)) & 0x001F_FFFC;
                        }
                    }
                    self.dma.channels[2].madr = addr;
                }
            }
            // Channel 3: CD-ROM (CD-ROM Data FIFO -> Main RAM)
            3 => {
                let mut addr = self.dma.channels[3].madr & 0x001F_FFFC;
                let step = self.dma.channels[3].step_bytes();
                let words = self.dma.channels[3].transfer_words();
                for _ in 0..words {
                    let w = self.cdrom.dma_read_u32();
                    self.dma_write_ram_u32(addr, w);
                    addr = (addr.wrapping_add(step as u32)) & 0x001F_FFFC;
                }
                self.dma.channels[3].madr = addr;
            }
            // Channel 4: SPU (Main RAM <-> SPU 512 KiB Sound RAM)
            4 => {
                let words = self.dma.channels[4].transfer_words();
                self.perform_dma4_data_transfer();
                // SyncMode 1 (Block) keeps CHCR.bit24 busy over realistic SPU DMA latency
                // (~16 cycles/word) so CPU code can interleave and measure transfer timing.
                if self.dma.channels[4].sync_mode() == 1 && words > 0 {
                    self.dma.pending_channels &= !(1 << 4);
                    self.dma.dma4_busy_cycles = words.saturating_mul(16).max(32);
                    return;
                }
                let irq = self.dma.mark_channel_complete(4);
                self.i_stat |= irq;
                return;
            }
            // Channel 5: PIO Expansion Port (no-op completion)
            5 => {}
            // Channel 6: OTC (Ordering Table Clear reverse linked-list builder)
            6 => {
                let mut addr = self.dma.channels[6].madr & 0x001F_FFFC;
                let count = self.dma.channels[6].transfer_words();
                for i in 0..count {
                    let next_ptr = if i + 1 == count {
                        0x00FF_FFFF
                    } else {
                        addr.wrapping_sub(4) & 0x001F_FFFC
                    };
                    self.dma_write_ram_u32(addr, next_ptr);
                    addr = next_ptr;
                }
            }
            _ => {}
        }

        let irq = self.dma.mark_channel_complete(ch);
        self.i_stat |= irq;
    }

    /// Advances an in-flight timed SPU DMA4 transfer by `cycles`, completing it cleanly on expiry.
    pub fn tick_dma4(&mut self, cycles: u32) {
        if self.dma.dma4_busy_cycles == 0 {
            return;
        }
        if cycles >= self.dma.dma4_busy_cycles {
            self.dma.dma4_busy_cycles = 0;
            let irq = self.dma.mark_channel_complete(4);
            self.i_stat |= irq;
        } else {
            self.dma.dma4_busy_cycles -= cycles;
        }
    }

    fn perform_dma4_data_transfer(&mut self) {
        let mut addr = self.dma.channels[4].madr & 0x001F_FFFC;
        let step = self.dma.channels[4].step_bytes();
        let words = self.dma.channels[4].transfer_words();
        if self.dma.channels[4].from_ram() {
            for _ in 0..words {
                let w = self.peek_ram_u32(addr);
                self.spu.dma_write_u32(w);
                addr = (addr.wrapping_add(step as u32)) & 0x001F_FFFC;
            }
        } else {
            for _ in 0..words {
                let w = self.spu.dma_read_u32();
                self.dma_write_ram_u32(addr, w);
                addr = (addr.wrapping_add(step as u32)) & 0x001F_FFFC;
            }
        }
        if self.spu.irq_pending() {
            self.i_stat |= IRQ_SPU;
        }
        self.dma.channels[4].madr = addr;
    }

    /// Walks a GPU Linked-List Ordering Table starting at `start_addr` and submits packets to `GP0`.
    pub fn execute_gpu_linked_list(&mut self, start_addr: u32) {
        let mut addr = start_addr & 0x001F_FFFC;
        for _ in 0..PsxDma::max_ot_nodes() {
            let header = self.peek_ram_u32(addr);
            let words = header >> 24;
            for i in 1..=words {
                let w = self.peek_ram_u32(addr.wrapping_add(i * 4));
                let irq = self.gpu.write_gp0(w);
                self.i_stat |= irq;
            }
            if (header & 0x0080_0000) != 0 || (header & 0x00FF_FFFF) == 0x00FF_FFFF {
                break;
            }
            addr = header & 0x001F_FFFC;
        }
    }

    #[inline]
    fn read_bios_byte(&self, off: usize) -> u8 {
        if let Some(ref bios) = self.byo_bios {
            bios.get(off % PSX_BIOS_BYTES).copied().unwrap_or(0)
        } else {
            self.hle_rom_stub
                .get(off % self.hle_rom_stub.len())
                .copied()
                .unwrap_or(0)
        }
    }

    #[inline]
    fn read_bios_u32(&self, off: usize) -> u32 {
        let b0 = self.read_bios_byte(off);
        let b1 = self.read_bios_byte(off + 1);
        let b2 = self.read_bios_byte(off + 2);
        let b3 = self.read_bios_byte(off + 3);
        u32::from_le_bytes([b0, b1, b2, b3])
    }

    #[inline(always)]
    fn read_io_u32(&mut self, phys: u32) -> u32 {
        // Fast path for the two most frequently polled PS1 MMIO status registers.
        if phys == 0x1F80_1070 {
            return self.i_stat;
        }
        if phys == 0x1F80_1814 {
            return self.gpu.read_gpustat();
        }
        self.read_io_u32_slow(phys)
    }

    #[inline(never)]
    fn read_io_u32_slow(&mut self, phys: u32) -> u32 {
        match phys {
            // Memory Control 1
            0x1F80_1000..=0x1F80_1023 => {
                let idx = ((phys - 0x1F80_1000) >> 2) as usize;
                self.mem_ctrl.get(idx).copied().unwrap_or(0)
            }
            // SIO0 Controller & Memory Card
            0x1F80_1040..=0x1F80_104F => self.sio.read_reg(phys),
            // SIO1 (stubbed ready)
            0x1F80_1050..=0x1F80_105F => 0x0000_0005,
            // Memory Control 2 (RAM_SIZE)
            0x1F80_1060 => self.ram_size_reg,
            // Interrupt Control
            0x1F80_1070 => self.i_stat,
            0x1F80_1074 => self.i_mask,
            // DMA Controller
            0x1F80_1080..=0x1F80_10FF => self.dma.read32(phys),
            // Root Timers
            0x1F80_1100..=0x1F80_112F => {
                self.timers.fine_sync_cycles = 32_768;
                self.yield_requested = true;
                self.timers.read_reg(phys)
            }
            // CD-ROM Controller
            0x1F80_1800..=0x1F80_1803 => u32::from(self.cdrom.read8(phys)),
            // GPU
            0x1F80_1810 => self.gpu.read_gpuread(),
            0x1F80_1814 => self.gpu.read_gpustat(),
            // MDEC
            0x1F80_1820 => self.mdec.read_data(),
            0x1F80_1824 => self.mdec.read_status(),
            // SPU
            0x1F80_1C00..=0x1F80_1FFF => self.spu.read_u32(phys),
            // Expansion 2 / BIOS post (open bus on retail PS1)
            0x1F80_2000..=0x1F80_2080 => 0xFFFF_FFFF,
            _ => 0,
        }
    }

    fn peek_io_u32(&self, phys: u32) -> u32 {
        match phys {
            0x1F80_1000..=0x1F80_1023 => {
                let idx = ((phys - 0x1F80_1000) >> 2) as usize;
                self.mem_ctrl.get(idx).copied().unwrap_or(0)
            }
            0x1F80_1040..=0x1F80_104F => self.sio.peek_reg(phys),
            0x1F80_1060 => self.ram_size_reg,
            0x1F80_1070 => self.i_stat,
            0x1F80_1074 => self.i_mask,
            0x1F80_1080..=0x1F80_10FF => self.dma.read32(phys),
            0x1F80_1100..=0x1F80_112F => self.timers.peek_reg(phys),
            0x1F80_1800..=0x1F80_1803 => u32::from(self.cdrom.peek8(phys)),
            0x1F80_1810 => self.gpu.peek_gpuread(),
            0x1F80_1814 => self.gpu.read_gpustat(),
            0x1F80_1820 => 0,
            0x1F80_1824 => self.mdec.read_status(),
            0x1F80_1C00..=0x1F80_1FFF => self.spu.read_u32(phys),
            _ => 0,
        }
    }

    fn write_io_u32(&mut self, phys: u32, val: u32, width: u8) {
        match phys {
            0x1F80_1000..=0x1F80_1023 => {
                let idx = ((phys - 0x1F80_1000) >> 2) as usize;
                if let Some(slot) = self.mem_ctrl.get_mut(idx) {
                    *slot = val;
                }
            }
            0x1F80_1040..=0x1F80_104F => {
                let irq = self.sio.write_reg(phys, val);
                self.i_stat |= irq;
            }
            0x1F80_1060 => {
                self.ram_size_reg = val;
            }
            0x1F80_1070 => {
                // Writing 0 clears pending bits; writing 1 leaves them unchanged.
                self.i_stat &= val & 0x07FF;
            }
            0x1F80_1074 => {
                self.i_mask = val & 0x07FF;
            }
            0x1F80_1080..=0x1F80_10FF => {
                let (triggered, irq) = self.dma.write32(phys, val);
                self.i_stat |= irq;
                if triggered.is_some() {
                    // Yield so `PsxMachine` syncs GTE PGXP vertices and executes DMA cleanly!
                    self.yield_requested = true;
                }
            }
            0x1F80_1100..=0x1F80_112F => {
                self.timers.write_reg(phys, val);
                self.timers.fine_sync_cycles = 32_768;
                self.yield_requested = true;
            }
            0x1F80_1800..=0x1F80_1803 => {
                let irq = self.cdrom.write8(phys, (val & 0xFF) as u8);
                self.i_stat |= irq;
            }
            0x1F80_1810 => {
                let irq = self.gpu.write_gp0(val);
                self.i_stat |= irq;
                if self.gpu.pgxp_sync_requested {
                    self.gpu.pgxp_sync_requested = false;
                    self.yield_requested = true;
                }
            }
            0x1F80_1814 => {
                self.gpu.write_gp1(val);
            }
            0x1F80_1820 => {
                self.mdec.write_command(val);
            }
            0x1F80_1824 => {
                self.mdec.write_control(val);
            }
            0x1F80_1C00..=0x1F80_1FFF => {
                if width == 2 {
                    self.spu.write_u16(phys, (val & 0xFFFF) as u16);
                } else {
                    self.spu.write_u32(phys, val);
                }
                if self.spu.irq_pending() {
                    self.i_stat |= IRQ_SPU;
                }
            }
            _ => {}
        }
    }
}

impl BusR3000a for PsxBus {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        if addr == 0xFFFE_0130 {
            return (self.cache_ctrl & 0xFF) as u8;
        }
        let phys = virtual_to_physical(addr);
        if phys < 0x0080_0000 {
            return self.ram[(phys & 0x001F_FFFF) as usize];
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            return self.scratchpad[(phys & 0x3FF) as usize];
        }
        if (0x1FC0_0000..0x1FC8_0000).contains(&phys) {
            return self.read_bios_byte((phys - 0x1FC0_0000) as usize);
        }
        if (0x1F80_1800..=0x1F80_1803).contains(&phys) {
            return self.cdrom.read8(phys);
        }
        if (0x1F80_1000..0x1F80_3000).contains(&phys) {
            let word = self.read_io_u32(phys & !3);
            let shift = (phys & 3) * 8;
            return ((word >> shift) & 0xFF) as u8;
        }
        0xFF
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        let phys = virtual_to_physical(addr);
        if phys < 0x0080_0000 {
            let off = (phys & 0x001F_FFFE) as usize;
            return u16::from_le_bytes([self.ram[off], self.ram[off + 1]]);
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            let off = (phys & 0x3FE) as usize;
            return u16::from_le_bytes([self.scratchpad[off], self.scratchpad[off + 1]]);
        }
        if (0x1FC0_0000..0x1FC8_0000).contains(&phys) {
            let off = (phys - 0x1FC0_0000) as usize;
            return u16::from_le_bytes([self.read_bios_byte(off), self.read_bios_byte(off + 1)]);
        }
        if (0x1F80_1C00..=0x1F80_1FFF).contains(&phys) {
            return self.spu.read_u16(phys);
        }
        if (0x1F80_1040..=0x1F80_104F).contains(&phys) {
            return (self.sio.read_reg(phys) & 0xFFFF) as u16;
        }
        if (0x1F80_1100..=0x1F80_112F).contains(&phys) {
            self.timers.fine_sync_cycles = 32_768;
            self.yield_requested = true;
            return (self.timers.read_reg(phys) & 0xFFFF) as u16;
        }
        if (0x1F80_1000..0x1F80_3000).contains(&phys) {
            let word = self.read_io_u32(phys & !3);
            let shift = (phys & 2) * 8;
            return ((word >> shift) & 0xFFFF) as u16;
        }
        0xFFFF
    }

    #[inline(always)]
    fn read32(&mut self, addr: u32) -> u32 {
        let phys = virtual_to_physical(addr);
        if phys < 0x0080_0000 {
            let off = (phys & 0x001F_FFFC) as usize;
            return u32::from_le_bytes([
                self.ram[off],
                self.ram[off + 1],
                self.ram[off + 2],
                self.ram[off + 3],
            ]);
        }
        if (0x1F80_1000..0x1F80_3000).contains(&phys) {
            return self.read_io_u32(phys);
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            let off = (phys & 0x3FC) as usize;
            return u32::from_le_bytes([
                self.scratchpad[off],
                self.scratchpad[off + 1],
                self.scratchpad[off + 2],
                self.scratchpad[off + 3],
            ]);
        }
        if (0x1FC0_0000..0x1FC8_0000).contains(&phys) {
            return self.read_bios_u32((phys - 0x1FC0_0000) as usize);
        }
        if addr == 0xFFFE_0130 {
            return self.cache_ctrl;
        }
        0xFFFF_FFFF
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        let phys = virtual_to_physical(addr);
        if phys < 0x0080_0000 {
            let off = (phys & 0x001F_FFFF) as usize;
            self.ram[off] = val;
            self.mark_ram_dirty(off);
            if (0x80..0x90).contains(&off) {
                self.hle.custom_exception_handler = true;
            }
            return;
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            self.scratchpad[(phys & 0x3FF) as usize] = val;
            return;
        }
        if (0x1F80_1000..0x1F80_3000).contains(&phys) {
            self.write_io_u32(phys, u32::from(val), 1);
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        let phys = virtual_to_physical(addr);
        if phys < 0x0080_0000 {
            let off = (phys & 0x001F_FFFE) as usize;
            let bytes = val.to_le_bytes();
            self.ram[off] = bytes[0];
            self.ram[off + 1] = bytes[1];
            self.mark_ram_dirty(off);
            if (0x80..0x90).contains(&off) {
                self.hle.custom_exception_handler = true;
            }
            return;
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            let off = (phys & 0x3FE) as usize;
            let bytes = val.to_le_bytes();
            self.scratchpad[off] = bytes[0];
            self.scratchpad[off + 1] = bytes[1];
            return;
        }
        if (0x1F80_1000..0x1F80_3000).contains(&phys) {
            self.write_io_u32(phys, u32::from(val), 2);
        }
    }

    #[inline]
    fn write32(&mut self, addr: u32, val: u32) {
        if addr == 0xFFFE_0130 {
            self.cache_ctrl = val;
            self.cache_ctrl_dirty = true;
            self.yield_requested = true;
            return;
        }
        let phys = virtual_to_physical(addr);
        if phys < 0x0080_0000 {
            let off = (phys & 0x001F_FFFC) as usize;
            self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
            self.mark_ram_dirty(off);
            if (0x80..0x90).contains(&off) {
                self.hle.custom_exception_handler = true;
            }
            return;
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            let off = (phys & 0x3FC) as usize;
            self.scratchpad[off..off + 4].copy_from_slice(&val.to_le_bytes());
            return;
        }
        if (0x1F80_1000..0x1F80_3000).contains(&phys) {
            self.write_io_u32(phys, val, 4);
        }
    }

    #[inline]
    fn peek32(&self, addr: u32) -> u32 {
        if addr == 0xFFFE_0130 {
            return self.cache_ctrl;
        }
        let phys = virtual_to_physical(addr);
        if phys < 0x0080_0000 {
            return self.peek_ram_u32(phys);
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            let off = (phys & 0x3FC) as usize;
            return u32::from_le_bytes([
                self.scratchpad[off],
                self.scratchpad[off + 1],
                self.scratchpad[off + 2],
                self.scratchpad[off + 3],
            ]);
        }
        if (0x1FC0_0000..0x1FC8_0000).contains(&phys) {
            return self.read_bios_u32((phys - 0x1FC0_0000) as usize);
        }
        if (0x1F80_1000..0x1F80_3000).contains(&phys) {
            return self.peek_io_u32(phys);
        }
        0xFFFF_FFFF
    }

    #[inline]
    fn irq_pending(&self) -> bool {
        (self.i_stat & self.i_mask) != 0
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.yield_requested
    }

    #[inline(always)]
    fn has_pc_hook_in_page(&self, page_vaddr: u32) -> bool {
        self.byo_bios.is_none() && (page_vaddr & 0x1FFF_F000) == 0
    }

    #[inline]
    fn on_pc_hook_with_state(&mut self, pc: u32, state: &mut R3000aState) -> Option<bool> {
        if self.byo_bios.is_some() {
            return None;
        }
        let phys = pc & 0x1FFF_FFFF;
        match phys {
            VECTOR_A0 => Some(handle_a0(self, state)),
            VECTOR_B0 => Some(handle_b0(self, state)),
            VECTOR_C0 => Some(handle_c0(self, state)),
            VECTOR_EXC if !self.hle.custom_exception_handler => {
                if handle_hle_exception_vector(self, state) {
                    Some(false)
                } else {
                    None
                }
            }
            VECTOR_EXC_RET => {
                handle_hle_return_from_exception(self, state);
                Some(false)
            }
            _ => None,
        }
    }

    #[inline]
    fn on_syscall(&mut self, _code: u32, state: &mut R3000aState) -> bool {
        if self.byo_bios.is_some() {
            return false;
        }
        handle_hle_syscall(self, state)
    }
}
