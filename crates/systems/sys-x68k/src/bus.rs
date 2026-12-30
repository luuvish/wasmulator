// SPDX-License-Identifier: MIT
//! Sharp X68000 / X68030 System Bus (`X68kBus` implementing `BusM68k`):
//! - 24-bit (`MC68000`) / 32-bit (`MC68030`) address decoding
//! - 4 KiB [`FastmemPageTable`] covering the 16 MiB low physical space (`4,096` pages) with
//!   integrated [`DirtyPageBitset`] write-watch for Main RAM (`2..=12 MiB`) and CoW ROM cheat pages
//! - Invalidates Fastmem cleanly on MC68030 PMMU `on_mmu_invalidate()` / `mmu_epoch()` updates
//! - 32-bit High Memory (`4 MiB` at `$0200_0000`) enabled on `X68030`
//! - Full Sharp X68000 peripheral & memory map (`$000000..$FFFFFF`) + HD63450 DMA engine hooks
//! - 7-level interrupt priority encoder (Level 7 NMI > Level 6 MFP > Level 5 SCC > Level 3 DMAC > Level 1 I/O).

use wasmulator_core_api::CheatEntry;
use wasmulator_cpu_m68k::BusM68k;
use wasmulator_runtime_common::{FastmemPageTable, PageKind, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE};

use crate::audio::X68kAudio;
use crate::cgrom::X68kCgrom;
use crate::dmac::Hd63450Dmac;
use crate::hle_ipl::{build_hle_ipl_rom, HleIocsState};
use crate::mfp::Mc68901Mfp;
use crate::peripherals::{
    init_default_sram, sync_sram_ram_size, I8255Ppi, IoInterruptController, Rp5c15Rtc, SystemPort,
    Z8530Scc,
};
use crate::profile::{
    X68kConfig, X68kProfile, X68030_HIGH_RAM_BASE, X68030_HIGH_RAM_BYTES, X68K_IPL_ROM_BYTES,
    X68K_PERIPH_CLOCK_HZ,
};
use crate::storage::{X68kFdc, X68kHddController};
use crate::video::X68kVideo;

/// Number of 4 KiB pages in the 24-bit Sharp X68000 physical address space (`16 MiB / 4 KiB`).
pub const FASTMEM_24BIT_PAGES: usize = 4096;

/// MMIO handler IDs stored in `FastmemPageTable` for non-RAM/ROM pages.
mod mmio_id {
    pub const GVRAM: u16 = 1;
    pub const TVRAM: u16 = 2;
    pub const IO_REG: u16 = 3;
    pub const CYNTHIA: u16 = 4;
    pub const SRAM: u16 = 5;
    pub const CGROM: u16 = 6;
}

/// Complete Sharp X68000 / X68030 hardware bus implementing [`BusM68k`].
pub struct X68kBus {
    pub config: X68kConfig,
    /// Main RAM (`2 MiB..=12 MiB` mapped at `$000000..main_ram.len()`).
    pub main_ram: Vec<u8>,
    /// 32-bit MC68030 High Memory (`4 MiB` at `$0200_0000`, active on `X68030`).
    pub high_ram: Vec<u8>,
    /// 16 KiB battery-backed SRAM (`$ED0000..$ED3FFF`).
    pub sram: Vec<u8>,
    /// Active 128 KiB IPL ROM (`$FE0000..$FFFFFF`: HLE IPL or BYO `x68k-ipl`).
    pub ipl_rom: Vec<u8>,
    /// True when BYO `x68k-ipl` is mounted (disables clean-room HLE boot/IOCS trap interception).
    pub using_byo_ipl: bool,
    /// True right after hardware reset until Area Set / first low-RAM write clears reset vector overlay.
    pub rom_overlay: bool,
    /// Supervisor RAM Area Set register (`$E86001`).
    pub area_set: u8,
    /// Printer data latch (`$E8C001`).
    pub printer_data: u8,

    /// 4 KiB Fastmem page table + Dirty-Page write-watch bitset for Main RAM & CoW IPL cheats.
    pub fastmem: FastmemPageTable,
    /// Active normalized IPL ROM compare-and-replace cheats re-applied on every Fastmem rebuild.
    pub active_rom_cheats: Vec<CheatEntry>,
    /// Count of MC68030 PMMU Fastmem invalidations triggered via `on_mmu_invalidate()` / `mmu_epoch()`.
    pub mmu_invalidations: u64,
    /// Last observed `cpu.mmu_epoch()` so the machine can detect PMMU changes seamlessly.
    pub last_mmu_epoch: u64,
    /// Guard avoiding double-counting when `on_mmu_invalidate()` already handled the step's epoch bump.
    mmu_invalidated_in_step: bool,

    // Hardware subsystems
    pub video: X68kVideo,
    pub audio: X68kAudio,
    pub mfp: Mc68901Mfp,
    pub dmac: Hd63450Dmac,
    pub rtc: Rp5c15Rtc,
    pub ppi: I8255Ppi,
    pub scc: Z8530Scc,
    pub io_int: IoInterruptController,
    pub sys_port: SystemPort,
    pub fdc: X68kFdc,
    pub hdd: X68kHddController,
    pub cgrom: X68kCgrom,
    pub hle_iocs: HleIocsState,

    /// Fractional accumulator converting CPU clock cycles (`10/16/25 MHz`) into `4.000 MHz` peripheral ticks.
    pub periph_clk_num: u64,
    /// Pending software/hardware NMI edge (Level 7).
    pub nmi_asserted: bool,
    /// Latched hardware `/BERR` (Bus Error) signal for unmapped memory / unpopulated expansion I/O.
    pub bus_error_latched: bool,
}

impl X68kBus {
    pub fn new(config: X68kConfig) -> Self {
        let ram_bytes = config.main_ram_bytes();
        let high_ram = if matches!(config.profile, X68kProfile::X68030) {
            vec![0u8; X68030_HIGH_RAM_BYTES]
        } else {
            Vec::new()
        };
        let main_ram_pages = ram_bytes.div_ceil(PAGE_SIZE);
        let mut bus = Self {
            config,
            main_ram: vec![0u8; ram_bytes],
            high_ram,
            sram: init_default_sram(ram_bytes),
            ipl_rom: build_hle_ipl_rom(config.profile),
            using_byo_ipl: false,
            rom_overlay: true,
            area_set: 0,
            printer_data: 0,
            fastmem: FastmemPageTable::new(FASTMEM_24BIT_PAGES, main_ram_pages),
            active_rom_cheats: Vec::new(),
            mmu_invalidations: 0,
            last_mmu_epoch: 0,
            mmu_invalidated_in_step: false,
            video: X68kVideo::new(),
            audio: X68kAudio::new(),
            mfp: Mc68901Mfp::new(),
            dmac: Hd63450Dmac::new(),
            rtc: Rp5c15Rtc::new(),
            ppi: I8255Ppi::new(),
            scc: Z8530Scc::new(),
            io_int: IoInterruptController::new(),
            sys_port: SystemPort::new(),
            fdc: X68kFdc::new(),
            hdd: X68kHddController::new(),
            cgrom: X68kCgrom::new(),
            hle_iocs: HleIocsState::new(),
            periph_clk_num: 0,
            nmi_asserted: false,
            bus_error_latched: false,
        };
        bus.video.options = config.video_options;
        bus.ppi.joypad_mode = config.joypad_mode;
        bus.rebuild_fastmem();
        bus
    }

    /// Rebuilds the 4 KiB Fastmem page table from current RAM size, ROM overlay, and MMIO map.
    pub fn rebuild_fastmem(&mut self) {
        let main_pages = self.main_ram.len() / PAGE_SIZE;
        if self.fastmem.dirty_bitset().num_pages() != main_pages {
            self.fastmem = FastmemPageTable::new(FASTMEM_24BIT_PAGES, main_pages);
        } else {
            self.fastmem.clear_rom_cheats();
        }

        for p in 0..FASTMEM_24BIT_PAGES {
            let addr = (p as u32) << PAGE_SHIFT;
            if addr < self.main_ram.len() as u32 {
                if self.rom_overlay && addr < 0x0001_0000 {
                    // Reset overlay mirrors $FF0000..$FFFFFF (IPL offset 0x10000..) onto $000000..$00FFFF
                    self.fastmem.map_rom_page(p, 0x10000 + (addr as usize));
                } else {
                    self.fastmem.map_ram_page(p, addr as usize, p);
                }
            } else if (0x00C0_0000..0x00E0_0000).contains(&addr) {
                self.fastmem.map_mmio_page(p, mmio_id::GVRAM);
            } else if (0x00E0_0000..0x00E8_0000).contains(&addr) {
                self.fastmem.map_mmio_page(p, mmio_id::TVRAM);
            } else if (0x00E8_0000..0x00EB_0000).contains(&addr) {
                self.fastmem.map_mmio_page(p, mmio_id::IO_REG);
            } else if (0x00EB_0000..0x00EC_0000).contains(&addr) {
                self.fastmem.map_mmio_page(p, mmio_id::CYNTHIA);
            } else if (0x00ED_0000..0x00EE_0000).contains(&addr) {
                self.fastmem.map_mmio_page(p, mmio_id::SRAM);
            } else if (0x00F0_0000..0x00FC_0000).contains(&addr) {
                self.fastmem.map_mmio_page(p, mmio_id::CGROM);
            } else if addr >= 0x00FE_0000 {
                self.fastmem.map_rom_page(p, (addr - 0x00FE_0000) as usize);
            } else {
                self.fastmem.unmap_page(p);
            }
        }
        if !self.active_rom_cheats.is_empty() {
            let _ = self
                .fastmem
                .apply_rom_cheats(&self.ipl_rom, &self.active_rom_cheats);
        }
    }

    /// Disables the post-reset `$000000..$00FFFF -> $FF0000` ROM vector overlay and restores
    /// normal writable Main RAM Fastmem mappings for pages `0..16`.
    pub fn disable_rom_overlay(&mut self) {
        if !self.rom_overlay {
            return;
        }
        self.rom_overlay = false;
        let overlay_pages = 16usize.min(self.main_ram.len() / PAGE_SIZE);
        for p in 0..overlay_pages {
            self.fastmem.map_ram_page(p, p * PAGE_SIZE, p);
        }
    }

    /// Resizes Main RAM (`2..=12 MiB`) and X68030 High RAM, syncing SRAM size & Fastmem.
    pub fn reconfigure_hardware(&mut self, next_config: X68kConfig) {
        self.config = next_config;
        let target_ram = next_config.main_ram_bytes();
        if self.main_ram.len() != target_ram {
            self.main_ram = vec![0u8; target_ram];
        }
        if matches!(next_config.profile, X68kProfile::X68030) {
            if self.high_ram.len() != X68030_HIGH_RAM_BYTES {
                self.high_ram = vec![0u8; X68030_HIGH_RAM_BYTES];
            }
        } else {
            self.high_ram.clear();
        }
        sync_sram_ram_size(&mut self.sram, target_ram);
        if !self.using_byo_ipl {
            self.ipl_rom = build_hle_ipl_rom(next_config.profile);
        }
        self.video.options = next_config.video_options;
        self.ppi.joypad_mode = next_config.joypad_mode;
        self.rebuild_fastmem();
        self.fastmem.dirty_bitset_mut().mark_all_dirty();
    }

    /// Resets hardware peripherals and optionally clears RAM (`hard == true`).
    pub fn reset_hardware(&mut self, hard: bool) {
        if hard {
            self.main_ram.fill(0);
            self.high_ram.fill(0);
            self.sram = init_default_sram(self.main_ram.len());
            self.sram[0x5A] = u8::from(self.hdd.is_mounted());
            self.fastmem.dirty_bitset_mut().mark_all_dirty();
        }
        self.rom_overlay = true;
        self.mmu_invalidated_in_step = false;
        self.area_set = 0;
        self.printer_data = 0;
        self.periph_clk_num = 0;
        self.nmi_asserted = false;
        self.bus_error_latched = false;
        self.video.reset();
        self.video.options = self.config.video_options;
        self.audio.reset();
        self.mfp.reset();
        self.dmac.reset();
        self.rtc.reset();
        self.ppi.reset();
        self.scc.reset();
        self.io_int.reset();
        self.sys_port.reset();
        self.fdc.reset();
        self.hdd.reset();
        self.hle_iocs.reset();
        self.rebuild_fastmem();
    }

    /// Applies active ROM compare-and-replace cheats onto CoW IPL ROM pages without mutating `self.ipl_rom`.
    pub fn sync_rom_cheats(&mut self, entries: &[CheatEntry]) {
        self.active_rom_cheats = entries
            .iter()
            .filter_map(|entry| {
                if !entry.enabled {
                    return None;
                }
                if let wasmulator_core_api::CheatKind::RomCompareReplace {
                    addr,
                    value,
                    compare,
                } = entry.kind
                {
                    let ipl_off = if (0x00FE_0000..0x0100_0000).contains(&addr) {
                        (addr - 0x00FE_0000) as usize
                    } else if (addr as usize) < X68K_IPL_ROM_BYTES {
                        addr as usize
                    } else {
                        return None;
                    };
                    if ipl_off < self.ipl_rom.len() {
                        let mut cloned = entry.clone();
                        cloned.kind = wasmulator_core_api::CheatKind::RomCompareReplace {
                            addr: 0x00FE_0000u32 + (ipl_off as u32),
                            value,
                            compare,
                        };
                        return Some(cloned);
                    }
                }
                None
            })
            .collect();
        self.rebuild_fastmem();
    }

    /// Invalidates Fastmem cache when MC68030 PMMU epoch advances outside `on_mmu_invalidate()`.
    #[inline]
    pub fn check_mmu_epoch(&mut self, current_epoch: u64) {
        if self.mmu_invalidated_in_step {
            self.mmu_invalidated_in_step = false;
            self.last_mmu_epoch = current_epoch;
            return;
        }
        if current_epoch != self.last_mmu_epoch {
            self.last_mmu_epoch = current_epoch;
            self.mmu_invalidations = self.mmu_invalidations.wrapping_add(1);
            // Refresh Fastmem mappings cleanly while preserving active CoW IPL ROM cheats.
            self.rebuild_fastmem();
        }
    }

    /// Advances 4.000 MHz peripheral timers (MFP, OPM, MSM6258 + DMAC Ch3, RTC, FDC) from
    /// elapsed CPU cycles (`10 MHz`, `16 MHz`, or `25 MHz`).
    pub fn advance_peripherals(&mut self, cpu_cycles: u32) {
        if cpu_cycles == 0 {
            return;
        }
        let cpu_hz = u64::from(self.config.profile.cpu_clock_hz());
        self.periph_clk_num = self
            .periph_clk_num
            .saturating_add(u64::from(cpu_cycles) * u64::from(X68K_PERIPH_CLOCK_HZ));
        let periph_ticks = (self.periph_clk_num / cpu_hz) as u32;
        self.periph_clk_num %= cpu_hz;

        if periph_ticks == 0 {
            return;
        }

        // Advance MFP timers & RTC oscillator
        self.mfp.step_cycles(periph_ticks);
        self.rtc.step_cycles(periph_ticks);
        self.fdc.step_cycles(periph_ticks);

        // Advance YM2151 OPM + OKI MSM6258 ADPCM, feeding HD63450 DMAC Channel 3 on demand
        let dmac = &mut self.dmac;
        let main_ram = &self.main_ram;
        let high_ram = &self.high_ram;
        let ipl_rom = &self.ipl_rom;
        let is_030 = matches!(self.config.profile, X68kProfile::X68030);
        self.audio.advance_periph_cycles(periph_ticks, || {
            step_dmac_ch3_adpcm_byte(dmac, main_ram, high_ram, ipl_rom, is_030)
        });

        // Service FDC (Ch0) & SASI (Ch1) external DMA transfers if active
        self.service_fdc_dma();
        self.service_sasi_dma();

        // Sync peripheral IRQ lines into MFP & I/O Interrupt Controller
        self.mfp.set_opm_irq(self.audio.opm_irq_active());
        self.io_int
            .set_source(IoInterruptController::SRC_FDC, self.fdc.irq_pending());
        self.io_int
            .set_source(IoInterruptController::SRC_HDD, self.hdd.sasi_irq);
    }

    fn service_fdc_dma(&mut self) {
        let mut guard = 0usize;
        while self.dmac.channels[0].is_active() && self.fdc.drq_pending() && guard < 2048 {
            guard += 1;
            let ch = &mut self.dmac.channels[0];
            if ch.mtc == 0 {
                if !self.dmac.load_next_chain_block(0, |a| {
                    read_dma_u16_static(
                        a,
                        &self.main_ram,
                        &self.high_ram,
                        &self.ipl_rom,
                        matches!(self.config.profile, X68kProfile::X68030),
                    )
                }) {
                    self.dmac.channels[0].complete_normal();
                    self.fdc.fdc.terminal_count();
                    break;
                }
                if self.dmac.channels[0].mtc == 0 {
                    self.dmac.channels[0].complete_normal();
                    self.fdc.fdc.terminal_count();
                    break;
                }
            }
            let dev_to_mem = self.dmac.channels[0].is_dev_to_mem();
            let mar = self.dmac.channels[0].mar;
            if dev_to_mem {
                let Some(byte) = self.fdc.fdc.dma_read_byte() else {
                    break;
                };
                self.write_dma_byte(mar, byte);
            } else {
                let byte = self.read_dma_byte(mar);
                if !self.fdc.fdc.dma_write_byte(byte) {
                    break;
                }
            }
            let ch = &mut self.dmac.channels[0];
            ch.advance_mar(1);
            ch.mtc = ch.mtc.wrapping_sub(1);
            if ch.mtc == 0 {
                let has_next = self.dmac.load_next_chain_block(0, |a| {
                    read_dma_u16_static(
                        a,
                        &self.main_ram,
                        &self.high_ram,
                        &self.ipl_rom,
                        matches!(self.config.profile, X68kProfile::X68030),
                    )
                });
                if !has_next {
                    self.dmac.channels[0].complete_normal();
                    self.fdc.fdc.terminal_count();
                    break;
                }
            }
        }
    }

    fn service_sasi_dma(&mut self) {
        let mut guard = 0usize;
        while self.dmac.channels[1].is_active() && self.hdd.sasi_dma_request() && guard < 2048 {
            guard += 1;
            if self.dmac.channels[1].mtc == 0 {
                let has_next = self.dmac.load_next_chain_block(1, |a| {
                    read_dma_u16_static(
                        a,
                        &self.main_ram,
                        &self.high_ram,
                        &self.ipl_rom,
                        matches!(self.config.profile, X68kProfile::X68030),
                    )
                });
                if !has_next || self.dmac.channels[1].mtc == 0 {
                    self.dmac.channels[1].complete_normal();
                    break;
                }
            }
            let dev_to_mem = self.dmac.channels[1].is_dev_to_mem();
            let mar = self.dmac.channels[1].mar;
            if dev_to_mem {
                let byte = self.hdd.sasi_read_data();
                self.write_dma_byte(mar, byte);
            } else {
                let byte = self.read_dma_byte(mar);
                self.hdd.sasi_write_data(byte);
            }
            let ch = &mut self.dmac.channels[1];
            ch.advance_mar(1);
            ch.mtc = ch.mtc.wrapping_sub(1);
            if ch.mtc == 0 {
                let has_next = self.dmac.load_next_chain_block(1, |a| {
                    read_dma_u16_static(
                        a,
                        &self.main_ram,
                        &self.high_ram,
                        &self.ipl_rom,
                        matches!(self.config.profile, X68kProfile::X68030),
                    )
                });
                if !has_next {
                    self.dmac.channels[1].complete_normal();
                    break;
                }
            }
        }
    }

    /// Executes an HD63450 auto-request memory-to-memory DMA channel immediately upon `CCR.STR`.
    fn run_dmac_auto_channel(&mut self, ch_idx: usize) {
        let mut guard = 0usize;
        while self.dmac.channels[ch_idx].is_active()
            && self.dmac.channels[ch_idx].is_auto_request()
            && guard < 65_536
        {
            if self.dmac.channels[ch_idx].mtc == 0 {
                let has_next = self.dmac.load_next_chain_block(ch_idx, |a| {
                    read_dma_u16_static(
                        a,
                        &self.main_ram,
                        &self.high_ram,
                        &self.ipl_rom,
                        matches!(self.config.profile, X68kProfile::X68030),
                    )
                });
                if !has_next || self.dmac.channels[ch_idx].mtc == 0 {
                    self.dmac.channels[ch_idx].complete_normal();
                    break;
                }
            }
            let size = self.dmac.channels[ch_idx].operand_bytes();
            let dev_to_mem = self.dmac.channels[ch_idx].is_dev_to_mem();
            let mar = self.dmac.channels[ch_idx].mar;
            let dar = self.dmac.channels[ch_idx].dar;
            let (src, dst) = if dev_to_mem { (dar, mar) } else { (mar, dar) };

            match size {
                1 => {
                    let b = self.read8(src);
                    self.write8(dst, b);
                }
                2 => {
                    let w = self.read16(src & !1);
                    self.write16(dst & !1, w);
                }
                _ => {
                    let hi = self.read16(src & !1);
                    let lo = self.read16(src.wrapping_add(2) & !1);
                    self.write16(dst & !1, hi);
                    self.write16(dst.wrapping_add(2) & !1, lo);
                }
            }

            let ch = &mut self.dmac.channels[ch_idx];
            ch.advance_mar(size);
            ch.advance_dar(size);
            ch.mtc = ch.mtc.wrapping_sub(1);
            guard += 1;

            if ch.mtc == 0 {
                let has_next = self.dmac.load_next_chain_block(ch_idx, |a| {
                    read_dma_u16_static(
                        a,
                        &self.main_ram,
                        &self.high_ram,
                        &self.ipl_rom,
                        matches!(self.config.profile, X68kProfile::X68030),
                    )
                });
                if !has_next {
                    self.dmac.channels[ch_idx].complete_normal();
                    break;
                }
            }
        }
    }

    #[inline]
    fn read_dma_byte(&self, addr: u32) -> u8 {
        read_dma_byte_static(
            addr,
            &self.main_ram,
            &self.high_ram,
            &self.ipl_rom,
            matches!(self.config.profile, X68kProfile::X68030),
        )
    }

    #[inline]
    fn write_dma_byte(&mut self, addr: u32, val: u8) {
        let a = if matches!(self.config.profile, X68kProfile::X68030) {
            addr
        } else {
            addr & 0x00FF_FFFF
        };
        if (a as usize) < self.main_ram.len() {
            if self.rom_overlay && a < 0x0001_0000 {
                self.disable_rom_overlay();
            }
            self.main_ram[a as usize] = val;
            self.fastmem.dirty_bitset_mut().mark_addr_dirty(a);
        } else if !self.high_ram.is_empty()
            && a >= X68030_HIGH_RAM_BASE
            && ((a - X68030_HIGH_RAM_BASE) as usize) < self.high_ram.len()
        {
            self.high_ram[(a - X68030_HIGH_RAM_BASE) as usize] = val;
        }
    }

    // =========================================================================
    // Memory-Mapped I/O Dispatch (`$E80000..$EAFFFF`)
    // =========================================================================

    fn read_io8(&mut self, addr: u32) -> u8 {
        match addr {
            0x00E8_0000..=0x00E8_1FFF => self.video.read_crtc8((addr - 0x00E8_0000) as usize),
            0x00E8_2000..=0x00E8_3FFF => self.video.read_vicon8((addr - 0x00E8_2000) as usize),
            0x00E8_4000..=0x00E8_5FFF => self.dmac.read8((addr & 0xFF) as u8),
            0x00E8_6000..=0x00E8_7FFF => self.area_set,
            0x00E8_8000..=0x00E8_9FFF => {
                if (addr & 1) == 1 {
                    self.mfp.read_reg(((addr >> 1) & 0x1F) as u8)
                } else {
                    0xFF
                }
            }
            0x00E8_A000..=0x00E8_BFFF => {
                if (addr & 1) == 1 {
                    self.rtc.read_reg(((addr >> 1) & 0x0F) as u8)
                } else {
                    0xFF
                }
            }
            0x00E8_C000..=0x00E8_DFFF => {
                if (addr & 3) == 1 {
                    self.printer_data
                } else {
                    0xFF // Ready / not busy
                }
            }
            0x00E8_E000..=0x00E8_FFFF => self
                .sys_port
                .read8((addr & 0x0F) as u8, self.config.profile),
            0x00E9_0000..=0x00E9_1FFF => {
                if (addr & 3) == 3 {
                    self.audio.read_opm_status()
                } else {
                    0xFF
                }
            }
            0x00E9_2000..=0x00E9_3FFF => match addr & 3 {
                1 => self.audio.adpcm.read_status(),
                3 => self.audio.adpcm.read_data(),
                _ => 0xFF,
            },
            0x00E9_4000..=0x00E9_5FFF => {
                let v = self.fdc.read8((addr & 0x07) as u8);
                self.io_int
                    .set_source(IoInterruptController::SRC_FDC, self.fdc.irq_pending());
                v
            }
            0x00E9_6000..=0x00E9_7FFF => {
                if (addr & 0x3F) >= 0x20 {
                    // Internal Sharp X68000 Super/XVI/030 MB89352 SCSI SPC ($E96020..$E9603F)
                    self.hdd.scsi_read8(((addr & 0x3F) - 0x20) as usize)
                } else {
                    let v = self.hdd.sasi_read8((addr & 0x07) as u8);
                    self.io_int
                        .set_source(IoInterruptController::SRC_HDD, self.hdd.sasi_irq);
                    v
                }
            }
            0x00E9_8000..=0x00E9_9FFF => {
                if (addr & 1) == 1 {
                    self.scc.read_reg(((addr >> 1) & 0x03) as u8)
                } else {
                    0xFF
                }
            }
            0x00E9_A000..=0x00E9_BFFF => {
                if (addr & 1) == 1 {
                    self.ppi.read_reg(((addr >> 1) & 0x03) as u8)
                } else {
                    0xFF
                }
            }
            0x00E9_C000..=0x00E9_DFFF => match addr & 3 {
                1 => self.io_int.read_status(),
                3 => self.io_int.vector_base,
                _ => 0xFF,
            },
            0x00E9_E000..=0x00E9_FFFF => {
                // Optional 68881 FPU expansion slot: unpopulated on standard 68000 -> Bus Error.
                self.bus_error_latched = true;
                0xFF
            }
            0x00EA_0000..=0x00EA_FFFF => {
                if addr < 0x00EA_2000 && self.hdd.has_byo_scsi_rom() {
                    self.hdd.scsi_read8((addr - 0x00EA_0000) as usize)
                } else {
                    // Unpopulated external expansion slot (SCSI / MIDI $EAFA00 / FAX / etc.)
                    self.bus_error_latched = true;
                    0xFF
                }
            }
            _ => {
                self.bus_error_latched = true;
                0xFF
            }
        }
    }

    fn write_io8(&mut self, addr: u32, val: u8) {
        match addr {
            0x00E8_0000..=0x00E8_1FFF => self.video.write_crtc8((addr - 0x00E8_0000) as usize, val),
            0x00E8_2000..=0x00E8_3FFF => {
                self.video.write_vicon8((addr - 0x00E8_2000) as usize, val)
            }
            0x00E8_4000..=0x00E8_5FFF => {
                if let Some(started_ch) = self.dmac.write8((addr & 0xFF) as u8, val) {
                    if self.dmac.channels[started_ch].is_auto_request() {
                        self.run_dmac_auto_channel(started_ch);
                    } else if started_ch == 0 {
                        self.service_fdc_dma();
                    } else if started_ch == 1 {
                        self.service_sasi_dma();
                    }
                }
            }
            0x00E8_6000..=0x00E8_7FFF => {
                self.area_set = val;
                self.disable_rom_overlay();
            }
            0x00E8_8000..=0x00E8_9FFF => {
                if (addr & 1) == 1 {
                    self.mfp.write_reg(((addr >> 1) & 0x1F) as u8, val);
                }
            }
            0x00E8_A000..=0x00E8_BFFF => {
                if (addr & 1) == 1 {
                    self.rtc.write_reg(((addr >> 1) & 0x0F) as u8, val);
                }
            }
            0x00E8_C000..=0x00E8_DFFF => {
                if (addr & 3) == 1 {
                    self.printer_data = val;
                }
            }
            0x00E8_E000..=0x00E8_FFFF => self.sys_port.write8((addr & 0x0F) as u8, val),
            0x00E9_0000..=0x00E9_1FFF => match addr & 3 {
                1 => self.audio.write_opm_addr(val),
                3 => {
                    self.audio.write_opm_data(val);
                    self.mfp.set_opm_irq(self.audio.opm_irq_active());
                }
                _ => {}
            },
            0x00E9_2000..=0x00E9_3FFF => match addr & 3 {
                1 => self.audio.adpcm.write_command(val),
                3 => {
                    let _ = self.audio.adpcm.write_data(val);
                }
                _ => {}
            },
            0x00E9_4000..=0x00E9_5FFF => {
                self.fdc.write8((addr & 0x07) as u8, val);
                self.service_fdc_dma();
                self.io_int
                    .set_source(IoInterruptController::SRC_FDC, self.fdc.irq_pending());
            }
            0x00E9_6000..=0x00E9_7FFF => {
                if (addr & 0x3F) >= 0x20 {
                    // Internal Sharp X68000 Super/XVI/030 MB89352 SCSI SPC ($E96020..$E9603F)
                    self.hdd.scsi_write8(((addr & 0x3F) - 0x20) as usize, val);
                } else {
                    self.hdd.sasi_write8((addr & 0x07) as u8, val);
                    self.service_sasi_dma();
                    self.io_int
                        .set_source(IoInterruptController::SRC_HDD, self.hdd.sasi_irq);
                }
            }
            0x00E9_8000..=0x00E9_9FFF => {
                if (addr & 1) == 1 {
                    self.scc.write_reg(((addr >> 1) & 0x03) as u8, val);
                }
            }
            0x00E9_A000..=0x00E9_BFFF => {
                if (addr & 1) == 1 {
                    if let Some(port_c) = self.ppi.write_reg(((addr >> 1) & 0x03) as u8, val) {
                        self.audio.adpcm.set_x68k_ppi_port_c(port_c);
                    }
                }
            }
            0x00E9_C000..=0x00E9_DFFF => match addr & 3 {
                1 => self.io_int.write_enable(val),
                3 => self.io_int.vector_base = val & 0xFC,
                _ => {}
            },
            0x00EA_0000..=0x00EA_1FFF if self.hdd.has_byo_scsi_rom() => {
                self.hdd.scsi_write8((addr - 0x00EA_0000) as usize, val);
            }
            _ => {
                self.bus_error_latched = true;
            }
        }
    }

    fn read_io16(&mut self, addr: u32) -> u16 {
        match addr {
            0x00E8_0000..=0x00E8_1FFF => self.video.read_crtc16((addr - 0x00E8_0000) as usize),
            0x00E8_2000..=0x00E8_3FFF => self.video.read_vicon16((addr - 0x00E8_2000) as usize),
            _ => {
                let hi = self.read_io8(addr);
                let lo = self.read_io8(addr.wrapping_add(1));
                u16::from_be_bytes([hi, lo])
            }
        }
    }

    fn write_io16(&mut self, addr: u32, val: u16) {
        match addr {
            0x00E8_0000..=0x00E8_1FFF => {
                self.video.write_crtc16((addr - 0x00E8_0000) as usize, val)
            }
            0x00E8_2000..=0x00E8_3FFF => {
                self.video.write_vicon16((addr - 0x00E8_2000) as usize, val)
            }
            _ => {
                let [hi, lo] = val.to_be_bytes();
                self.write_io8(addr, hi);
                self.write_io8(addr.wrapping_add(1), lo);
            }
        }
    }

    /// Side-effect-free 8-bit bus peek for disassemblers and debuggers.
    pub fn peek_bus8(&self, addr: u32) -> u8 {
        if matches!(self.config.profile, X68kProfile::X68030) && addr >= 0x0100_0000 {
            if addr >= X68030_HIGH_RAM_BASE {
                let off = (addr - X68030_HIGH_RAM_BASE) as usize;
                if off < self.high_ram.len() {
                    return self.high_ram[off];
                }
            }
            return 0xFF;
        }
        let a = addr & 0x00FF_FFFF;
        let page = (a as usize) >> PAGE_SHIFT;
        let off = (a as usize) & PAGE_MASK;
        match self.fastmem.entry(page).kind {
            PageKind::Ram { backing_offset, .. } => self.main_ram[backing_offset + off],
            PageKind::Rom { backing_offset } => self.ipl_rom[backing_offset + off],
            PageKind::CowRom { .. } => self
                .fastmem
                .read_u8(a, &self.main_ram, &self.ipl_rom)
                .unwrap_or(0xFF),
            PageKind::Mmio { handler_id } => match handler_id {
                mmio_id::GVRAM => self.video.read_gvram8((a - 0x00C0_0000) as usize),
                mmio_id::TVRAM => self.video.read_tvram8((a - 0x00E0_0000) as usize),
                mmio_id::CYNTHIA => self.video.read_cynthia8((a - 0x00EB_0000) as usize),
                mmio_id::SRAM => {
                    let s_off = (a - 0x00ED_0000) as usize;
                    if s_off < self.sram.len() {
                        self.sram[s_off]
                    } else {
                        0xFF
                    }
                }
                mmio_id::CGROM => self.cgrom.read8((a - 0x00F0_0000) as usize),
                mmio_id::IO_REG => match a {
                    0x00E8_0000..=0x00E8_1FFF => self.video.read_crtc8((a - 0x00E8_0000) as usize),
                    0x00E8_2000..=0x00E8_3FFF => self.video.read_vicon8((a - 0x00E8_2000) as usize),
                    0x00E8_4000..=0x00E8_5FFF => self.dmac.read8((a & 0xFF) as u8),
                    0x00E8_8000..=0x00E8_9FFF if (a & 1) == 1 => {
                        self.mfp.peek_reg(((a >> 1) & 0x1F) as u8)
                    }
                    0x00E8_A000..=0x00E8_BFFF if (a & 1) == 1 => {
                        self.rtc.read_reg(((a >> 1) & 0x0F) as u8)
                    }
                    0x00E8_E000..=0x00E8_FFFF => {
                        self.sys_port.read8((a & 0x0F) as u8, self.config.profile)
                    }
                    _ => 0xFF,
                },
                _ => 0xFF,
            },
            PageKind::Unmapped => 0xFF,
        }
    }
}

/// Static DMA memory reader avoiding double-mutable borrow of `X68kBus` during audio step.
#[inline]
fn read_dma_byte_static(
    addr: u32,
    main_ram: &[u8],
    high_ram: &[u8],
    ipl_rom: &[u8],
    is_030: bool,
) -> u8 {
    let a = if is_030 { addr } else { addr & 0x00FF_FFFF };
    if (a as usize) < main_ram.len() {
        main_ram[a as usize]
    } else if is_030
        && a >= X68030_HIGH_RAM_BASE
        && ((a - X68030_HIGH_RAM_BASE) as usize) < high_ram.len()
    {
        high_ram[(a - X68030_HIGH_RAM_BASE) as usize]
    } else if (0x00FE_0000..0x0100_0000).contains(&a) {
        ipl_rom[(a - 0x00FE_0000) as usize]
    } else {
        0xFF
    }
}

#[inline]
fn read_dma_u16_static(
    addr: u32,
    main_ram: &[u8],
    high_ram: &[u8],
    ipl_rom: &[u8],
    is_030: bool,
) -> u16 {
    let hi = read_dma_byte_static(addr, main_ram, high_ram, ipl_rom, is_030);
    let lo = read_dma_byte_static(addr.wrapping_add(1), main_ram, high_ram, ipl_rom, is_030);
    u16::from_be_bytes([hi, lo])
}

/// Pulls one ADPCM byte from HD63450 DMAC Channel 3 (`MAR -> MSM6258`) with full chain support.
fn step_dmac_ch3_adpcm_byte(
    dmac: &mut Hd63450Dmac,
    main_ram: &[u8],
    high_ram: &[u8],
    ipl_rom: &[u8],
    is_030: bool,
) -> Option<u8> {
    if !dmac.channels[3].is_active() || dmac.channels[3].is_dev_to_mem() {
        return None;
    }
    if dmac.channels[3].mtc == 0 {
        let has_next = dmac.load_next_chain_block(3, |a| {
            read_dma_u16_static(a, main_ram, high_ram, ipl_rom, is_030)
        });
        if !has_next || dmac.channels[3].mtc == 0 {
            dmac.channels[3].complete_normal();
            return None;
        }
    }
    let mar = dmac.channels[3].mar;
    let byte = read_dma_byte_static(mar, main_ram, high_ram, ipl_rom, is_030);
    let ch = &mut dmac.channels[3];
    ch.advance_mar(1);
    ch.mtc = ch.mtc.wrapping_sub(1);
    if ch.mtc == 0 {
        let has_next = dmac.load_next_chain_block(3, |a| {
            read_dma_u16_static(a, main_ram, high_ram, ipl_rom, is_030)
        });
        if !has_next {
            dmac.channels[3].complete_normal();
        }
    }
    Some(byte)
}

impl BusM68k for X68kBus {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        if addr >= 0x0100_0000 {
            if addr >= X68030_HIGH_RAM_BASE {
                let off = (addr - X68030_HIGH_RAM_BASE) as usize;
                if off < self.high_ram.len() {
                    return self.high_ram[off];
                }
            }
            return 0xFF;
        }
        let a = addr & 0x00FF_FFFF;
        let page = (a as usize) >> PAGE_SHIFT;
        let off = (a as usize) & PAGE_MASK;
        match self.fastmem.entry(page).kind {
            PageKind::Ram { backing_offset, .. } => self.main_ram[backing_offset + off],
            PageKind::Rom { backing_offset } => self.ipl_rom[backing_offset + off],
            PageKind::CowRom { .. } => self
                .fastmem
                .read_u8(a, &self.main_ram, &self.ipl_rom)
                .unwrap_or(0xFF),
            PageKind::Mmio { handler_id } => match handler_id {
                mmio_id::GVRAM => self.video.read_gvram8((a - 0x00C0_0000) as usize),
                mmio_id::TVRAM => self.video.read_tvram8((a - 0x00E0_0000) as usize),
                mmio_id::IO_REG => self.read_io8(a),
                mmio_id::CYNTHIA => self.video.read_cynthia8((a - 0x00EB_0000) as usize),
                mmio_id::SRAM => {
                    let s_off = (a - 0x00ED_0000) as usize;
                    if s_off < self.sram.len() {
                        self.sram[s_off]
                    } else {
                        0xFF
                    }
                }
                mmio_id::CGROM => self.cgrom.read8((a - 0x00F0_0000) as usize),
                _ => 0xFF,
            },
            PageKind::Unmapped => {
                self.bus_error_latched = true;
                0xFF
            }
        }
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        if addr >= 0x0100_0000 {
            if addr >= X68030_HIGH_RAM_BASE {
                let off = (addr - X68030_HIGH_RAM_BASE) as usize;
                if off + 1 < self.high_ram.len() {
                    return u16::from_be_bytes([self.high_ram[off], self.high_ram[off + 1]]);
                }
            }
            return 0xFFFF;
        }
        let a = addr & 0x00FF_FFFF;
        let page = (a as usize) >> PAGE_SHIFT;
        let off = (a as usize) & PAGE_MASK;
        if off < PAGE_SIZE - 1 {
            match self.fastmem.entry(page).kind {
                PageKind::Ram { backing_offset, .. } => {
                    let base = backing_offset + off;
                    return u16::from_be_bytes([self.main_ram[base], self.main_ram[base + 1]]);
                }
                PageKind::Rom { backing_offset } => {
                    let base = backing_offset + off;
                    return u16::from_be_bytes([self.ipl_rom[base], self.ipl_rom[base + 1]]);
                }
                PageKind::CowRom { .. } => {
                    let hi = self
                        .fastmem
                        .read_u8(a, &self.main_ram, &self.ipl_rom)
                        .unwrap_or(0xFF);
                    let lo = self
                        .fastmem
                        .read_u8(a.wrapping_add(1), &self.main_ram, &self.ipl_rom)
                        .unwrap_or(0xFF);
                    return u16::from_be_bytes([hi, lo]);
                }
                PageKind::Mmio { handler_id } => match handler_id {
                    mmio_id::GVRAM => return self.video.read_gvram16((a - 0x00C0_0000) as usize),
                    mmio_id::TVRAM => return self.video.read_tvram16((a - 0x00E0_0000) as usize),
                    mmio_id::IO_REG => return self.read_io16(a),
                    mmio_id::CYNTHIA => {
                        return self.video.read_cynthia16((a - 0x00EB_0000) as usize)
                    }
                    mmio_id::SRAM => {
                        let s_off = (a - 0x00ED_0000) as usize;
                        if s_off + 1 < self.sram.len() {
                            return u16::from_be_bytes([self.sram[s_off], self.sram[s_off + 1]]);
                        }
                        return 0xFFFF;
                    }
                    mmio_id::CGROM => return self.cgrom.read16((a - 0x00F0_0000) as usize),
                    _ => return 0xFFFF,
                },
                PageKind::Unmapped => {
                    self.bus_error_latched = true;
                    return 0xFFFF;
                }
            }
        }
        let hi = self.read8(addr);
        let lo = self.read8(addr.wrapping_add(1));
        u16::from_be_bytes([hi, lo])
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        if addr >= 0x0100_0000 {
            if addr >= X68030_HIGH_RAM_BASE {
                let off = (addr - X68030_HIGH_RAM_BASE) as usize;
                if off < self.high_ram.len() {
                    self.high_ram[off] = val;
                }
            }
            return;
        }
        let a = addr & 0x00FF_FFFF;
        if self.rom_overlay && a < 0x0001_0000 {
            self.disable_rom_overlay();
        }
        let page = (a as usize) >> PAGE_SHIFT;
        let off = (a as usize) & PAGE_MASK;
        match self.fastmem.entry(page).kind {
            PageKind::Ram {
                backing_offset,
                dirty_page_index,
            } => {
                self.main_ram[backing_offset + off] = val;
                self.fastmem.dirty_bitset_mut().mark_dirty(dirty_page_index);
            }
            PageKind::Mmio { handler_id } => match handler_id {
                mmio_id::GVRAM => self.video.write_gvram8((a - 0x00C0_0000) as usize, val),
                mmio_id::TVRAM => self.video.write_tvram8((a - 0x00E0_0000) as usize, val),
                mmio_id::IO_REG => self.write_io8(a, val),
                mmio_id::CYNTHIA => self.video.write_cynthia8((a - 0x00EB_0000) as usize, val),
                mmio_id::SRAM if self.sys_port.sram_writable() => {
                    let s_off = (a - 0x00ED_0000) as usize;
                    if s_off < self.sram.len() {
                        self.sram[s_off] = val;
                    }
                }
                _ => {}
            },
            PageKind::Rom { .. } | PageKind::CowRom { .. } => {}
            PageKind::Unmapped => {
                self.bus_error_latched = true;
            }
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        if addr >= 0x0100_0000 {
            if addr >= X68030_HIGH_RAM_BASE {
                let off = (addr - X68030_HIGH_RAM_BASE) as usize;
                if off + 1 < self.high_ram.len() {
                    let [hi, lo] = val.to_be_bytes();
                    self.high_ram[off] = hi;
                    self.high_ram[off + 1] = lo;
                }
            }
            return;
        }
        let a = addr & 0x00FF_FFFF;
        if self.rom_overlay && a < 0x0001_0000 {
            self.disable_rom_overlay();
        }
        let page = (a as usize) >> PAGE_SHIFT;
        let off = (a as usize) & PAGE_MASK;
        if off < PAGE_SIZE - 1 {
            match self.fastmem.entry(page).kind {
                PageKind::Ram {
                    backing_offset,
                    dirty_page_index,
                } => {
                    let base = backing_offset + off;
                    let [hi, lo] = val.to_be_bytes();
                    self.main_ram[base] = hi;
                    self.main_ram[base + 1] = lo;
                    self.fastmem.dirty_bitset_mut().mark_dirty(dirty_page_index);
                    return;
                }
                PageKind::Mmio { handler_id } => match handler_id {
                    mmio_id::GVRAM => {
                        self.video.write_gvram16((a - 0x00C0_0000) as usize, val);
                        return;
                    }
                    mmio_id::TVRAM => {
                        self.video.write_tvram16((a - 0x00E0_0000) as usize, val);
                        return;
                    }
                    mmio_id::IO_REG => {
                        self.write_io16(a, val);
                        return;
                    }
                    mmio_id::CYNTHIA => {
                        self.video.write_cynthia16((a - 0x00EB_0000) as usize, val);
                        return;
                    }
                    mmio_id::SRAM => {
                        if self.sys_port.sram_writable() {
                            let s_off = (a - 0x00ED_0000) as usize;
                            if s_off + 1 < self.sram.len() {
                                let [hi, lo] = val.to_be_bytes();
                                self.sram[s_off] = hi;
                                self.sram[s_off + 1] = lo;
                            }
                        }
                        return;
                    }
                    _ => return,
                },
                PageKind::Rom { .. } | PageKind::CowRom { .. } => return,
                PageKind::Unmapped => {
                    self.bus_error_latched = true;
                    return;
                }
            }
        }
        let [hi, lo] = val.to_be_bytes();
        self.write8(addr, hi);
        self.write8(addr.wrapping_add(1), lo);
    }

    #[inline]
    fn peek8(&self, addr: u32) -> u8 {
        self.peek_bus8(addr)
    }

    #[inline]
    fn irq_level(&self) -> u8 {
        if self.nmi_asserted {
            7
        } else if self.mfp.irq_active() {
            6
        } else if self.scc.irq_active() {
            5
        } else if self.dmac.irq_active() {
            3
        } else if self.io_int.irq_active() {
            1
        } else {
            0
        }
    }

    fn ack_irq(&mut self, level: u8) -> Option<u8> {
        match level {
            7 => {
                self.nmi_asserted = false;
                None // Autovector 31
            }
            6 => self.mfp.acknowledge_irq(),
            5 => self.scc.acknowledge_irq(),
            3 => self.dmac.acknowledge_irq(),
            1 => self.io_int.acknowledge_irq(),
            _ => None,
        }
    }

    fn on_reset(&mut self) {
        // Privileged RESET instruction resets external I/O without erasing Main RAM or CPU regs.
        self.dmac.reset();
        self.mfp.reset();
        self.scc.reset();
        self.io_int.reset();
        self.fdc.reset();
        self.hdd.reset();
    }

    #[inline]
    fn on_cycles(&mut self, cycles: u32) {
        self.advance_peripherals(cycles);
    }

    #[inline]
    fn on_mmu_invalidate(&mut self) {
        self.mmu_invalidated_in_step = true;
        self.mmu_invalidations = self.mmu_invalidations.wrapping_add(1);
        self.rebuild_fastmem();
    }

    #[inline]
    fn take_bus_error(&mut self) -> bool {
        let had = self.bus_error_latched;
        self.bus_error_latched = false;
        had
    }
}
