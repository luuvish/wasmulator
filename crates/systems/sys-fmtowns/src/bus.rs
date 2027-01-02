// SPDX-License-Identifier: MIT
//! Complete static-dispatch 32-bit Fujitsu FM Towns physical bus (`FmTownsBus`)
//! implementing [`wasmulator_cpu_x86::X86Bus`].
//!
//! Physical 32-bit address map:
//! - `0x0000_0000..ram_bytes`: Contiguous `2..=32 MiB` Main + Extended RAM (Region `0` for
//!   `FmTownsCheatDecoder`), with optional `$0404` low-1MiB FMR VRAM/CVRAM/Kanji/Dict/CMOS/Wave
//!   compatibility window (`0x000C_0000..=0x000D_FFFF`, active when `$0404 bit 7 == 0`) and
//!   independent `$0480 bit 0 == 0` Boot ROM mirror (`0x000F_8000..=0x000F_FFFF`)
//! - `0x8000_0000..=0x8007_FFFF`: `512 KiB` Dual-Layer VRAM (Bank 0 + Bank 1 linear)
//! - `0x8010_0000..=0x8017_FFFF`: `512 KiB` Single-Layer VRAM (32-bit dword interleaved across Bank 0/1)
//! - `0x8100_0000..=0x8101_FFFF`: `128 KiB` 1024-Sprite RAM
//! - `0xC200_0000..=0xC207_FFFF`: `512 KiB` Towns OS ROM (`fmtowns-dos` BYO or HLE stub)
//! - `0xC208_0000..=0xC20F_FFFF`: `512 KiB` Dictionary ROM (`FMT_DIC.ROM`)
//! - `0xC210_0000..=0xC213_FFFF`: `256 KiB` 16-dot Kanji Font ROM (`fmtowns-fnt` BYO or embedded `jis-font`)
//! - `0xC214_0000..=0xC214_1FFF`: `8 KiB` Battery-Backed CMOS RAM
//! - `0xC218_0000..=0xC21F_FFFF`: `512 KiB` 20-dot Font ROM (`fmtowns-f20` BYO or embedded `jis-font`)
//! - `0xC220_0000..=0xC220_0FFF`: Ricoh RF5C68 `4 KiB` Banked Wave RAM Window
//! - `0xC220_1000..=0xC220_1FFF`: Ricoh RF5C68 Control Registers (`$00..=$1F`)
//! - `0xFFFC_0000..=0xFFFF_FFFF`: `256 KiB` System BIOS ROM (`fmtowns-sys` BYO or clean-room HLE IPL)

use serde::{Deserialize, Serialize};
use wasmulator_cpu_x86::{X86Bus, X86State};

use crate::audio::FmTownsAudio;
use crate::chipset::{irq, FmTownsChipset};
use crate::hle_bios::{build_hle_bios_rom, handle_hle_int, handle_hle_trap, HLE_SYS_ROM_BYTES};
use crate::profile::FmTownsConfig;
use crate::storage::FmTownsStorage;
use crate::video::{FmTownsVideo, CVRAM_BYTES, VRAM_BYTES};

/// Sparse SaveState chunk granularity for Main+Extended RAM (`64 KiB` -> max 512 chunks = 32 MiB).
pub const RAM_CHUNK_BYTES: usize = 64 * 1024;
/// Number of 64-bit words in the sparse Main RAM chunk bitset (`8 × 64 = 512` chunks = `32 MiB`).
pub const RAM_TOUCHED_WORDS: usize = 8;
/// Number of 64-bit words in the 4 KiB Fastmem dirty-page bitset (`128 × 64 = 8192` pages = `32 MiB`).
pub const DIRTY_PAGE_WORDS: usize = 128;

/// Serializable control/chipset bus snapshot (bulk Main RAM, VRAM, Sprite RAM saved in raw sections).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FmTownsBusState {
    pub chipset: FmTownsChipset,
    pub ram_touched: Vec<u64>,
    pub vram_touched: bool,
    pub sprite_ram_touched: bool,
}

/// Complete 32-bit Fujitsu FM Towns system bus implementing [`X86Bus`].
pub struct FmTownsBus {
    pub config: FmTownsConfig,
    /// Contiguous `2..=32 MiB` Main + Extended RAM (`0x0000_0000..ram.len()`).
    pub ram: Vec<u8>,
    /// Bitset of modified 64 KiB Main RAM chunks (keeps `WMLT` SaveState well under 50 ms).
    pub ram_touched: [u64; RAM_TOUCHED_WORDS],
    /// Fastmem 4 KiB dirty-page bitset for adaptive Dirty-Page XOR+LZ4 Rewind.
    pub dirty_pages: [u64; DIRTY_PAGE_WORDS],
    /// Tracks whether DMA, HLE BIOS, or a memory bank switch invalidated cached x86 blocks.
    pub dma_smc_dirty: bool,
    /// When `true`, forces full block-cache invalidation on next sync (e.g., `$0404`/`$0480` remap).
    pub smc_dirty_all: bool,
    /// Coalesced physical byte range `(start, end_exclusive)` dirtied by DMA/HLE writes.
    pub smc_dirty_range: Option<(u32, u32)>,
    /// Requests immediate intra-scanline yield after reading a time-sensitive port (`$0026/$0027`,
    /// PIT counters, `$044C` HSYNC/VSYNC) so tight polling loops catch up on demand (`FMT-04`).
    pub time_sync_yield: bool,
    pub vram_touched: bool,
    pub sprite_ram_touched: bool,

    /// Built-in clean-room 256 KiB HLE Towns System BIOS ROM (`$FFFC_0000..=$FFFF_FFFF`).
    pub hle_sys_rom: Vec<u8>,
    /// Optional local BYO `fmtowns-sys` (`256 KiB`).
    pub byo_sys: Option<Vec<u8>>,
    /// Optional local BYO `fmtowns-dos` (`512 KiB` at `$C200_0000..=$C207_FFFF`).
    pub byo_dos: Option<Vec<u8>>,

    pub video: FmTownsVideo,
    pub audio: FmTownsAudio,
    pub chipset: FmTownsChipset,
    pub storage: FmTownsStorage,
}

impl FmTownsBus {
    pub fn new(config: FmTownsConfig) -> Self {
        let cfg = config.normalized();
        Self {
            config: cfg,
            ram: vec![0u8; cfg.ram_bytes()],
            ram_touched: [0u64; RAM_TOUCHED_WORDS],
            dirty_pages: [u64::MAX; DIRTY_PAGE_WORDS],
            dma_smc_dirty: true,
            smc_dirty_all: true,
            smc_dirty_range: None,
            time_sync_yield: false,
            vram_touched: true,
            sprite_ram_touched: true,
            hle_sys_rom: build_hle_bios_rom(),
            byo_sys: None,
            byo_dos: None,
            video: FmTownsVideo::new(cfg.scanline_mode),
            audio: FmTownsAudio::new(),
            chipset: FmTownsChipset::new(cfg.profile),
            storage: FmTownsStorage::new(),
        }
    }

    /// Reconfigures RAM size, chipset profile, and scanline mode while preserving mounted media/firmware.
    pub fn reconfigure(&mut self, config: FmTownsConfig) {
        let cfg = config.normalized();
        let target_ram = cfg.ram_bytes();
        self.config = cfg;
        self.chipset.profile = cfg.profile;
        self.video.scanline_mode = cfg.scanline_mode;
        if self.ram.len() != target_ram {
            self.ram = vec![0u8; target_ram];
            self.ram_touched = [0u64; RAM_TOUCHED_WORDS];
            self.dirty_pages = [u64::MAX; DIRTY_PAGE_WORDS];
            self.dma_smc_dirty = true;
            self.smc_dirty_all = true;
            self.smc_dirty_range = None;
        }
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.ram.fill(0);
            self.ram_touched = [0u64; RAM_TOUCHED_WORDS];
        }
        self.video.reset();
        self.audio.reset();
        self.chipset.reset(self.config.profile);
        self.storage.reset();
        self.dirty_pages = [u64::MAX; DIRTY_PAGE_WORDS];
        self.dma_smc_dirty = true;
        self.smc_dirty_all = true;
        self.smc_dirty_range = None;
        self.time_sync_yield = false;
        self.vram_touched = true;
        self.sprite_ram_touched = true;
    }

    /// Records a physical range `[addr, addr + len)` written by DMA or HLE BIOS for exact
    /// Stage 1 / Stage 2A / Stage 2B SMC invalidation on yield (`FMT-02`).
    #[inline]
    pub fn record_smc_range(&mut self, addr: u32, len: u32) {
        if len == 0 {
            return;
        }
        self.dma_smc_dirty = true;
        if self.smc_dirty_all {
            return;
        }
        let end = addr.saturating_add(len);
        match self.smc_dirty_range {
            None => self.smc_dirty_range = Some((addr, end)),
            Some((cur_start, cur_end)) => {
                let ns = cur_start.min(addr);
                let ne = cur_end.max(end);
                if ne.saturating_sub(ns) > 64 * 1024 {
                    self.smc_dirty_all = true;
                    self.smc_dirty_range = None;
                } else {
                    self.smc_dirty_range = Some((ns, ne));
                }
            }
        }
    }

    /// Marks the entire x86 block cache for invalidation on next yield (e.g. `$0404`/`$0480` switch).
    #[inline]
    pub fn record_smc_all(&mut self) {
        self.dma_smc_dirty = true;
        self.smc_dirty_all = true;
        self.smc_dirty_range = None;
    }

    #[inline]
    pub fn mark_phys_page_dirty(&mut self, phys_addr: u32) {
        let page = (phys_addr >> 12) as usize;
        let word = page >> 6;
        if word < DIRTY_PAGE_WORDS {
            self.dirty_pages[word] |= 1u64 << (page & 63);
        }
    }

    #[inline]
    fn mark_ram_chunk_touched(&mut self, offset: usize) {
        let chunk = offset / RAM_CHUNK_BYTES;
        let word = chunk >> 6;
        if word < RAM_TOUCHED_WORDS {
            self.ram_touched[word] |= 1u64 << (chunk & 63);
        }
    }

    pub fn take_dirty_pages(&mut self, out: &mut [u64]) {
        let n = out.len().min(DIRTY_PAGE_WORDS);
        for (i, dst) in out[..n].iter_mut().enumerate() {
            *dst = self.dirty_pages[i];
            self.dirty_pages[i] = 0;
        }
        for dst in &mut out[n..] {
            *dst = 0;
        }
    }

    /// Direct physical RAM write helper (used by HLE BIOS, IPL loader, and DMA).
    #[inline]
    pub fn write_ram_byte(&mut self, addr: u32, val: u8) {
        let a = addr as usize;
        if a < self.ram.len() {
            self.ram[a] = val;
            self.mark_ram_chunk_touched(a);
            self.mark_phys_page_dirty(addr);
            self.record_smc_range(addr, 1);
        }
    }

    /// Direct physical RAM slice write helper.
    pub fn write_ram_slice(&mut self, addr: u32, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        for (i, &b) in data.iter().enumerate() {
            let paddr = addr.wrapping_add(i as u32);
            let a = paddr as usize;
            if a < self.ram.len() {
                self.ram[a] = b;
                self.mark_ram_chunk_touched(a);
                self.mark_phys_page_dirty(paddr);
            }
        }
        self.record_smc_range(addr, data.len() as u32);
    }

    /// Direct physical RAM read helper.
    #[inline]
    pub fn read_ram_byte(&self, addr: u32) -> u8 {
        self.ram.get(addr as usize).copied().unwrap_or(0xFF)
    }

    #[inline]
    pub fn write_ram_u16(&mut self, addr: u32, val: u16) {
        let [lo, hi] = val.to_le_bytes();
        self.write_ram_byte(addr, lo);
        self.write_ram_byte(addr.wrapping_add(1), hi);
    }

    #[inline]
    pub fn write_ram_u32(&mut self, addr: u32, val: u32) {
        let b = val.to_le_bytes();
        self.write_ram_slice(addr, &b);
    }

    #[inline]
    pub fn read_ram_u16(&self, addr: u32) -> u16 {
        u16::from_le_bytes([
            self.read_ram_byte(addr),
            self.read_ram_byte(addr.wrapping_add(1)),
        ])
    }

    #[inline]
    pub fn read_ram_u32(&self, addr: u32) -> u32 {
        u32::from_le_bytes([
            self.read_ram_byte(addr),
            self.read_ram_byte(addr.wrapping_add(1)),
            self.read_ram_byte(addr.wrapping_add(2)),
            self.read_ram_byte(addr.wrapping_add(3)),
        ])
    }

    #[inline]
    fn sys_rom_byte(&self, off: usize) -> u8 {
        let idx = off & (HLE_SYS_ROM_BYTES - 1);
        if let Some(byo) = self.byo_sys.as_ref() {
            byo.get(idx).copied().unwrap_or(0xFF)
        } else {
            self.hle_sys_rom.get(idx).copied().unwrap_or(0xFF)
        }
    }

    #[inline]
    fn dos_rom_byte(&self, off: usize) -> u8 {
        let idx = off & 0x7_FFFF;
        if let Some(byo) = self.byo_dos.as_ref() {
            byo.get(idx).copied().unwrap_or(0xFF)
        } else if idx < 16 {
            b"FMTOWNS-HLE-DOS\0"[idx]
        } else {
            0x00
        }
    }

    /// Computes live peripheral DRQ flags for uPD71071 Status `$00AB` bits `7..4` (`FMT-18`).
    #[inline]
    pub fn live_dma_drq_nibble(&self) -> u8 {
        let mut drq = 0u8;
        if self.storage.fdc.drq() {
            drq |= 0x01; // Ch0 FDD (MB8877A)
        }
        if self.storage.scsi.drq_in_pending() || self.storage.scsi.drq_out_pending() {
            drq |= 0x02; // Ch1 SCSI
        }
        if (self.chipset.dma.request & 0x04) != 0 {
            drq |= 0x04; // Ch2 Expansion / SW request
        }
        if self.storage.cdc.drq_pending() {
            drq |= 0x08; // Ch3 CD-ROM CDC
        }
        drq
    }

    /// Services uPD71071 DMAC Channel 0 (MB8877A FDD) in both 8-bit byte mode and 16-bit word mode (`FMT-07`, `FMT-18`).
    pub fn service_dma_ch0(&mut self) {
        if !self.chipset.dma.is_channel_enabled(0) || !self.storage.fdc.drq() {
            return;
        }
        let ch = self.chipset.dma.ch[0];
        let to_mem = ch.is_io_to_mem();
        let from_mem = ch.is_mem_to_io();
        if !to_mem && !from_mem {
            return;
        }
        let word = ch.is_word_mode();
        let dec = ch.decrement();
        let mut rem = ch.remaining_units();
        let mut addr = ch.cur_addr;
        let mut transferred = false;

        while rem > 0 && self.storage.fdc.drq() {
            if !word {
                if to_mem {
                    let b = self.storage.fdc.read_data();
                    self.write8(addr, b);
                    self.record_smc_range(addr, 1);
                } else {
                    let b = self.peek8(addr);
                    self.storage.fdc.write_data(b);
                }
                addr = if dec {
                    addr.wrapping_sub(1)
                } else {
                    addr.wrapping_add(1)
                };
                rem -= 1;
                transferred = true;
            } else {
                // 16-bit word mode on 8-bit MB8877A: pair 2 DRQ bytes per DMA unit
                if !self.storage.fdc_dma_word_phase {
                    if to_mem {
                        let b0 = self.storage.fdc.read_data();
                        self.write8(addr, b0);
                        self.record_smc_range(addr, 1);
                    } else {
                        let b0 = self.peek8(addr);
                        self.storage.fdc.write_data(b0);
                    }
                    self.storage.fdc_dma_word_phase = true;
                    transferred = true;
                } else {
                    let hi_addr = addr.wrapping_add(1);
                    if to_mem {
                        let b1 = self.storage.fdc.read_data();
                        self.write8(hi_addr, b1);
                        self.record_smc_range(hi_addr, 1);
                    } else {
                        let b1 = self.peek8(hi_addr);
                        self.storage.fdc.write_data(b1);
                    }
                    self.storage.fdc_dma_word_phase = false;
                    addr = if dec {
                        addr.wrapping_sub(2)
                    } else {
                        addr.wrapping_add(2)
                    };
                    rem -= 1;
                    transferred = true;
                }
            }
        }

        if transferred {
            self.chipset.dma.ch[0].cur_addr = addr;
            if rem == 0 {
                self.chipset.dma.set_tc(0);
                self.storage.fdc_dma_word_phase = false;
            } else {
                self.chipset.dma.ch[0].cur_count = (rem - 1) as u16;
            }
        }
    }

    /// Services active uPD71071 DMAC channels (Mem-to-Mem, Ch0 FDD, Ch1 SCSI, Ch3 CD-ROM CDC).
    pub fn service_dma(&mut self) {
        // Mem-to-Mem transfer (`device_ctrl bit 0 == 1`, Ch0 -> Ch1 via software request bit 0)
        if (self.chipset.dma.device_ctrl & 0x0001) != 0
            && (self.chipset.dma.device_ctrl & 0x0004) == 0
            && (self.chipset.dma.request & 0x01) != 0
        {
            let ch0 = self.chipset.dma.ch[0];
            let ch1 = self.chipset.dma.ch[1];
            let word = ch0.is_word_mode() || ch1.is_word_mode();
            let src_hold = (self.chipset.dma.device_ctrl & 0x0002) != 0;
            let src_dec = ch0.decrement();
            let dst_dec = ch1.decrement();
            let step: u32 = if word { 2 } else { 1 };
            let mut rem = ch1.remaining_units();
            let mut src = ch0.cur_addr;
            let mut dst = ch1.cur_addr;
            let dst_min_start = dst;
            while rem > 0 {
                let b0 = self.peek8(src);
                self.write8(dst, b0);
                if word {
                    let b1 = self.peek8(src.wrapping_add(1));
                    self.write8(dst.wrapping_add(1), b1);
                }
                if !src_hold {
                    src = if src_dec {
                        src.wrapping_sub(step)
                    } else {
                        src.wrapping_add(step)
                    };
                }
                dst = if dst_dec {
                    dst.wrapping_sub(step)
                } else {
                    dst.wrapping_add(step)
                };
                rem -= 1;
            }
            self.chipset.dma.ch[0].cur_addr = src;
            self.chipset.dma.ch[1].cur_addr = dst;
            self.chipset.dma.set_tc(0);
            self.chipset.dma.set_tc(1);
            self.chipset.dma.request &= !0x01;
            let total_bytes = ch1.remaining_units().saturating_mul(step);
            let smc_start = if dst_dec {
                dst.wrapping_add(step)
            } else {
                dst_min_start
            };
            self.record_smc_range(smc_start, total_bytes);
        }

        // Channel 0: MB8877A (WD2793) FDC
        self.service_dma_ch0();

        // Channel 1: SCSI HDD
        if self.chipset.dma.is_channel_enabled(1)
            && (self.storage.scsi.drq_in_pending() || self.storage.scsi.drq_out_pending())
        {
            let ch = self.chipset.dma.ch[1];
            let word = ch.is_word_mode();
            let dec = ch.decrement();
            let to_mem = ch.is_io_to_mem() && self.storage.scsi.drq_in_pending();
            let from_mem = ch.is_mem_to_io() && self.storage.scsi.drq_out_pending();
            if to_mem || from_mem {
                let mut rem = ch.remaining_units();
                let mut addr = ch.cur_addr;
                let step: u32 = if word { 2 } else { 1 };
                while rem > 0 {
                    if to_mem {
                        let Some(b0) = self.storage.scsi.dma_read_byte() else {
                            break;
                        };
                        self.write8(addr, b0);
                        self.record_smc_range(addr, 1);
                        if word {
                            let b1 = self.storage.scsi.dma_read_byte().unwrap_or(0);
                            self.write8(addr.wrapping_add(1), b1);
                            self.record_smc_range(addr.wrapping_add(1), 1);
                        }
                    } else {
                        let b0 = self.peek8(addr);
                        if !self.storage.scsi.dma_write_byte(b0) {
                            break;
                        }
                        if word {
                            let b1 = self.peek8(addr.wrapping_add(1));
                            let _ = self.storage.scsi.dma_write_byte(b1);
                        }
                    }
                    addr = if dec {
                        addr.wrapping_sub(step)
                    } else {
                        addr.wrapping_add(step)
                    };
                    rem -= 1;
                }
                self.chipset.dma.ch[1].cur_addr = addr;
                if rem == 0 {
                    self.chipset.dma.set_tc(1);
                } else {
                    self.chipset.dma.ch[1].cur_count = (rem - 1) as u16;
                }
            }
        }

        // Channel 3: CD-ROM CDC
        if self.chipset.dma.is_channel_enabled(3) && self.storage.cdc.drq_pending() {
            let ch = self.chipset.dma.ch[3];
            if ch.is_io_to_mem() {
                let word = ch.is_word_mode();
                let dec = ch.decrement();
                let step: u32 = if word { 2 } else { 1 };
                let mut rem = ch.remaining_units();
                let mut addr = ch.cur_addr;
                while rem > 0 && self.storage.cdc.drq_pending() {
                    let Some(b0) = self.storage.cdc.dma_read_byte() else {
                        break;
                    };
                    self.write8(addr, b0);
                    self.record_smc_range(addr, 1);
                    if word {
                        let b1 = self.storage.cdc.dma_read_byte().unwrap_or(0);
                        self.write8(addr.wrapping_add(1), b1);
                        self.record_smc_range(addr.wrapping_add(1), 1);
                    }
                    addr = if dec {
                        addr.wrapping_sub(step)
                    } else {
                        addr.wrapping_add(step)
                    };
                    rem -= 1;
                }
                self.chipset.dma.ch[3].cur_addr = addr;
                if rem == 0 {
                    self.chipset.dma.set_tc(3);
                    // Only raise dei_flag if no unread bytes remain in CDC transfer (`FMT-18`)
                    if !self.storage.cdc.has_unread_data() {
                        self.storage.cdc.dei_flag = true;
                    }
                    if self.storage.cdc.irq_pending() {
                        self.chipset.pic.raise_irq(irq::CDC);
                    }
                } else {
                    self.chipset.dma.ch[3].cur_count = (rem - 1) as u16;
                }
            }
        }
    }

    #[inline]
    fn sync_fdc_irq(&mut self) {
        let fdc_now = self.storage.fdc_irq_active();
        if fdc_now && !self.storage.fdc_irq_prev {
            self.chipset.pic.raise_irq(irq::FDC);
        } else if !fdc_now && self.storage.fdc_irq_prev {
            self.chipset.pic.lower_irq(irq::FDC);
        }
        self.storage.fdc_irq_prev = fdc_now;
    }

    #[inline]
    fn sync_scsi_irq(&mut self) {
        if self.storage.scsi.irq_output() {
            self.chipset.pic.raise_irq(irq::SCSI);
        } else {
            self.chipset.pic.lower_irq(irq::SCSI);
        }
    }

    #[inline]
    fn sync_sound_irq(&mut self) {
        if self.audio.irq_pending() {
            self.chipset.pic.raise_irq(irq::SOUND);
        } else {
            self.chipset.pic.lower_irq(irq::SOUND);
        }
    }

    #[inline]
    fn sync_kbd_irq(&mut self) {
        if self.chipset.kbd.irq_pending && self.chipset.kbd.irq_enabled {
            self.chipset.pic.raise_irq(irq::KEYBOARD);
        } else {
            self.chipset.pic.lower_irq(irq::KEYBOARD);
        }
    }

    /// Advances all peripheral clocks (Video HSYNC/sprite busy, PIT, MB8877A FDC, Audio
    /// YM2612+RF5C68+CD-DA, DMA, IRQs).
    pub fn step_devices(&mut self, cpu_cycles: u32) {
        if cpu_cycles == 0 {
            return;
        }
        let clock_hz = self.config.profile.cpu_clock_hz();

        // 0. Intra-scanline HSYNC & Sprite Busy progression (`FMT-04`)
        self.video.advance_cycles(cpu_cycles);

        // 1. PIT #0/#1 & 1 µs free-running timer
        self.chipset.step_cycles(cpu_cycles);

        // 2. MB8877A (`Wd2793`) FDC clock + DMA Ch0 servicing (chunked when active to prevent LOST_DATA)
        let fdc_cycles = ((u64::from(cpu_cycles) * 8_000_000) / u64::from(clock_hz.max(1))) as u32;
        if self.storage.fdc.is_busy() && self.chipset.dma.is_channel_enabled(0) {
            let mut rem = fdc_cycles.max(1);
            while rem > 0 {
                let chunk = rem.min(64);
                rem -= chunk;
                self.storage.fdc.step_cycles(chunk);
                if self.storage.fdc.drq() {
                    self.service_dma_ch0();
                }
            }
        } else {
            self.storage.fdc.step_cycles(fdc_cycles.max(1));
        }
        self.service_dma();
        self.sync_fdc_irq();

        // 3. SCSI IRQ8 & CDC IRQ9
        self.sync_scsi_irq();
        if self.storage.cdc.irq_pending() {
            self.chipset.pic.raise_irq(irq::CDC);
        } else {
            self.chipset.pic.lower_irq(irq::CDC);
        }

        // 4. Audio (YM2612 + RF5C68 + Red Book CD-DA + PIT Ch2 Beeper) -> IRQ13
        let beeper_hz = self.chipset.active_beeper_hz();
        let cdc = &mut self.storage.cdc;
        let sound_irq = self
            .audio
            .step_cycles(cpu_cycles, clock_hz, beeper_hz, || cdc.next_cdda_sample());
        if sound_irq {
            self.chipset.pic.raise_irq(irq::SOUND);
        } else {
            self.chipset.pic.lower_irq(irq::SOUND);
        }
    }

    pub fn save_bus_state(&self) -> FmTownsBusState {
        FmTownsBusState {
            chipset: self.chipset.clone(),
            ram_touched: self.ram_touched.to_vec(),
            vram_touched: self.vram_touched,
            sprite_ram_touched: self.sprite_ram_touched,
        }
    }

    pub fn load_bus_state(&mut self, st: &FmTownsBusState) {
        self.chipset = st.chipset.clone();
        self.ram_touched = [0u64; RAM_TOUCHED_WORDS];
        let n = st.ram_touched.len().min(RAM_TOUCHED_WORDS);
        self.ram_touched[..n].copy_from_slice(&st.ram_touched[..n]);
        self.vram_touched = st.vram_touched;
        self.sprite_ram_touched = st.sprite_ram_touched;
    }

    /// Authentic FM Towns `$0404` bit 7 polarity:
    /// `0` = low-1MiB FMR VRAM/CVRAM/Kanji/Dict/CMOS/Wave window active (`$000C_0000..=$000D_FFFF`);
    /// `1` = Main RAM exposed at `$000C_0000..=$000D_FFFF` (`FMT-01`).
    #[inline]
    pub fn low_mem_window_active(&self) -> bool {
        (self.chipset.sys_mem_ctrl_404 & 0x80) == 0
    }
}

impl X86Bus for FmTownsBus {
    fn read8(&mut self, phys_addr: u32) -> u8 {
        self.peek8(phys_addr)
    }

    fn write8(&mut self, phys_addr: u32, val: u8) {
        // 1. 32-bit High Physical Windows (`$8000_0000+`)
        if phys_addr >= 0x8000_0000 {
            if phys_addr < 0x8008_0000 {
                // 512 KiB Dual-Layer VRAM (Bank 0 + Bank 1 linear)
                let off = (phys_addr - 0x8000_0000) as usize;
                self.video.vram[off] = val;
                self.vram_touched = true;
                return;
            }
            if (0x8010_0000..0x8018_0000).contains(&phys_addr) {
                // 512 KiB Single-Layer VRAM (32-bit dword interleaved across Bank 0 & Bank 1, `FMT-09`)
                let off = (phys_addr - 0x8010_0000) as usize;
                self.video.write_vram_1layer(off, val);
                self.vram_touched = true;
                return;
            }
            if (0x8100_0000..0x8102_0000).contains(&phys_addr) {
                // 128 KiB Sprite RAM
                let off = (phys_addr - 0x8100_0000) as usize;
                self.video.sprite_ram[off] = val;
                self.sprite_ram_touched = true;
                return;
            }
            if (0xC214_0000..0xC214_2000).contains(&phys_addr) {
                // 8 KiB CMOS RAM
                self.chipset
                    .write_cmos((phys_addr - 0xC214_0000) as usize, val);
                return;
            }
            if (0xC220_0000..0xC220_1000).contains(&phys_addr) {
                // Ricoh RF5C68 4 KiB banked Wave RAM window
                self.audio
                    .rf5c68
                    .write_wave_window((phys_addr & 0x0FFF) as u16, val);
                return;
            }
            if (0xC220_1000..0xC220_2000).contains(&phys_addr) {
                // Ricoh RF5C68 control registers (`$00..=$08`)
                let reg = (phys_addr & 0xFF) as u8;
                self.audio.rf5c68.write_reg(reg, val);
                return;
            }
            // ROM regions (`$C200_0000..`, `$FFFC_0000..`) ignore writes
            return;
        }

        // 2. Unconditional Boot ROM mirror (`$000F_8000..=$000F_FFFF`, `$0480 bit 0 == 0`),
        //    independent of `$0404` (`FMT-01`).
        if (0x000F_8000..=0x000F_FFFF).contains(&phys_addr)
            && (self.chipset.rom_vram_ctrl_480 & 0x01) == 0
        {
            return;
        }

        // 3. Low 1 MiB FMR VRAM / CVRAM / Kanji / Dict / CMOS / Wave window (`$000C_0000..=$000D_FFFF`)
        if self.low_mem_window_active() && (0x000C_0000..=0x000D_FFFF).contains(&phys_addr) {
            if phys_addr < 0x000C_8000 {
                let bank = usize::from(self.video.vram_bank_reg & 0x0F);
                let off = ((bank << 15) | ((phys_addr as usize) & 0x7FFF)) & (VRAM_BYTES - 1);
                self.video.vram[off] = val;
                self.vram_touched = true;
                return;
            }
            if phys_addr < 0x000C_9000 {
                // 4 KiB FMR Character VRAM (`FMT-10`)
                let off = ((phys_addr - 0x000C_8000) as usize) & (CVRAM_BYTES - 1);
                self.video.cvram[off] = val;
                return;
            }
            if phys_addr < 0x000D_8000 {
                // `$C9000..$CFFFF` (incl. Kanji ROM `$CA000..$CA01F`) & `$D0000..$D7FFF` Dict ROM are read-only
                return;
            }
            if (0x000D_8000..0x000D_A000).contains(&phys_addr) {
                self.chipset
                    .write_cmos((phys_addr - 0x000D_8000) as usize, val);
                return;
            }
            if (0x000D_F000..0x000E_0000).contains(&phys_addr) {
                self.audio
                    .rf5c68
                    .write_wave_window((phys_addr & 0x0FFF) as u16, val);
                return;
            }
            return;
        }

        // 4. Contiguous 2..=32 MiB Main + Extended RAM (`0x0000_0000..ram.len()`)
        let idx = phys_addr as usize;
        if idx < self.ram.len() {
            self.ram[idx] = val;
            self.mark_ram_chunk_touched(idx);
            self.mark_phys_page_dirty(phys_addr);
        }
    }

    fn peek8(&self, phys_addr: u32) -> u8 {
        // 1. 32-bit High Physical Windows (`$8000_0000+`)
        if phys_addr >= 0x8000_0000 {
            if phys_addr < 0x8008_0000 {
                return self.video.vram[(phys_addr - 0x8000_0000) as usize];
            }
            if (0x8010_0000..0x8018_0000).contains(&phys_addr) {
                // 1-Layer 32-bit dword interleaved VRAM (`FMT-09`)
                return self
                    .video
                    .read_vram_1layer((phys_addr - 0x8010_0000) as usize);
            }
            if (0x8100_0000..0x8102_0000).contains(&phys_addr) {
                return self.video.sprite_ram[(phys_addr - 0x8100_0000) as usize];
            }
            if (0xC200_0000..0xC208_0000).contains(&phys_addr) {
                return self.dos_rom_byte((phys_addr - 0xC200_0000) as usize);
            }
            if (0xC208_0000..0xC210_0000).contains(&phys_addr) {
                // Dictionary ROM (`FMT_DIC.ROM`, unmounted -> 0xFF)
                return 0xFF;
            }
            if (0xC210_0000..0xC214_0000).contains(&phys_addr) {
                return self
                    .video
                    .read_font16_rom((phys_addr - 0xC210_0000) as usize);
            }
            if (0xC214_0000..0xC214_2000).contains(&phys_addr) {
                return self.chipset.read_cmos((phys_addr - 0xC214_0000) as usize);
            }
            if (0xC218_0000..0xC220_0000).contains(&phys_addr) {
                // Authentic FM Towns `FMT_F20.ROM` 20-dot Font ROM (`$C218_0000..=$C21F_FFFF`, `FMT-10`)
                return self
                    .video
                    .read_font20_rom((phys_addr - 0xC218_0000) as usize);
            }
            if (0xC220_0000..0xC220_1000).contains(&phys_addr) {
                return self
                    .audio
                    .rf5c68
                    .read_wave_window((phys_addr & 0x0FFF) as u16);
            }
            if (0xC220_1000..0xC220_2000).contains(&phys_addr) {
                return self.audio.rf5c68.read_reg((phys_addr & 0xFF) as u8);
            }
            if phys_addr >= 0xFFFC_0000 {
                return self.sys_rom_byte((phys_addr - 0xFFFC_0000) as usize);
            }
            return 0xFF;
        }

        // 2. Unconditional Boot ROM mirror (`$000F_8000..=$000F_FFFF`, `$0480 bit 0 == 0`),
        //    independent of `$0404` (`FMT-01`).
        if (0x000F_8000..=0x000F_FFFF).contains(&phys_addr)
            && (self.chipset.rom_vram_ctrl_480 & 0x01) == 0
        {
            let rom_off = (HLE_SYS_ROM_BYTES - 0x8000) + ((phys_addr - 0x000F_8000) as usize);
            return self.sys_rom_byte(rom_off);
        }

        // 3. Low 1 MiB FMR compatibility windows (`$000C_0000..=$000D_FFFF`, `$0404 bit 7 == 0`)
        if self.low_mem_window_active() && (0x000C_0000..=0x000D_FFFF).contains(&phys_addr) {
            if phys_addr < 0x000C_8000 {
                let bank = usize::from(self.video.vram_bank_reg & 0x0F);
                let off = ((bank << 15) | ((phys_addr as usize) & 0x7FFF)) & (VRAM_BYTES - 1);
                return self.video.vram[off];
            }
            if phys_addr < 0x000C_9000 {
                // 4 KiB FMR Character VRAM (`FMT-10`)
                let off = ((phys_addr - 0x000C_8000) as usize) & (CVRAM_BYTES - 1);
                return self.video.cvram[off];
            }
            if (0x000C_A000..0x000C_A020).contains(&phys_addr) {
                // 32-byte Kanji ROM glyph window (`$CA000..=$CA01F`, `FMT-10`)
                let off = (phys_addr - 0x000C_A000) as usize;
                let row = (off >> 1) as u8;
                let right = (off & 1) != 0;
                return self.video.read_kanji_port_byte(
                    self.chipset.kanji_jis_hi,
                    self.chipset.kanji_jis_lo,
                    row,
                    right,
                );
            }
            if phys_addr < 0x000D_0000 {
                return 0xFF;
            }
            if phys_addr < 0x000D_8000 {
                // 32 KiB Dictionary ROM bank (`dict_bank * 0x8000`, `FMT-03`)
                let _bank_off = (usize::from(self.chipset.dict_bank & 0x0F) << 15)
                    | ((phys_addr - 0x000D_0000) as usize);
                return 0xFF;
            }
            if (0x000D_8000..0x000D_A000).contains(&phys_addr) {
                return self.chipset.read_cmos((phys_addr - 0x000D_8000) as usize);
            }
            if (0x000D_F000..0x000E_0000).contains(&phys_addr) {
                return self
                    .audio
                    .rf5c68
                    .read_wave_window((phys_addr & 0x0FFF) as u16);
            }
            return 0xFF;
        }

        // 4. Main + Extended RAM
        let idx = phys_addr as usize;
        if idx < self.ram.len() {
            self.ram[idx]
        } else {
            0xFF
        }
    }

    fn io_read8(&mut self, port: u16) -> u8 {
        match port {
            // Dual i8259A PIC
            0x0000 => self.chipset.pic.master.read_cmd(),
            0x0002 => self.chipset.pic.master.read_data(),
            0x0010 => self.chipset.pic.slave.read_cmd(),
            0x0012 => self.chipset.pic.slave.read_data(),

            // System Control, 1 µs Timer, Machine ID
            0x0020 => 0x00,
            0x0026 => {
                self.time_sync_yield = true;
                (self.chipset.free_run_us & 0xFF) as u8
            }
            0x0027 => {
                self.time_sync_yield = true;
                (self.chipset.free_run_us >> 8) as u8
            }
            0x0028 => self.chipset.nmi_mask,
            0x0030 => (self.config.profile.machine_id_word() & 0xFF) as u8,
            0x0031 => (self.config.profile.machine_id_word() >> 8) as u8,
            0x0032 => 0xFF,

            // Dual i8253 PIT (yield on read so tight polling loops advance counters on demand)
            0x0040 => {
                self.time_sync_yield = true;
                self.chipset.pit0.read_ch(0)
            }
            0x0042 => {
                self.time_sync_yield = true;
                self.chipset.pit0.read_ch(1)
            }
            0x0044 => {
                self.time_sync_yield = true;
                self.chipset.pit0.read_ch(2)
            }
            0x0050 => {
                self.time_sync_yield = true;
                self.chipset.pit1.read_ch(0)
            }
            0x0052 => {
                self.time_sync_yield = true;
                self.chipset.pit1.read_ch(1)
            }
            0x0054 => {
                self.time_sync_yield = true;
                self.chipset.pit1.read_ch(2)
            }
            0x0060 => {
                self.time_sync_yield = true;
                self.chipset.read_timer_ctrl_60()
            }
            0x006C => 0x00,

            // OKI MSM58321 RTC
            0x0070 => self.chipset.rtc.read_data_port(),

            // uPD71071 4-ch 16-bit DMAC (reflects live DRQ in `$00AB` bits `7..4`, `FMT-18`)
            0x00A0..=0x00AF => {
                let drq = self.live_dma_drq_nibble();
                self.chipset.dma.read_port_with_drq(port, drq)
            }

            // Fujitsu MB8877A FDD (`$0200..=$020E`, `FMT-07`)
            0x0200..=0x020E => {
                let v = self.storage.read_fdd_io(port);
                if port == 0x0200 {
                    self.sync_fdc_irq();
                }
                v
            }

            // Low-Memory / Boot ROM / Dictionary ROM bank control (`FMT-01`, `FMT-03`)
            0x0404 => self.chipset.sys_mem_ctrl_404,
            0x0480 => self.chipset.rom_vram_ctrl_480,
            0x0484 => self.chipset.dict_bank & 0x0F,

            // CRTC / VideoOut / Sprite / VRAM Bank / 24-bit Palette
            0x0440..=0x045A | 0xFD90..=0xFD96 => {
                if port == 0x044C
                    || ((port == 0x0442 || port == 0x0443) && self.video.crtc_index == 30)
                    || (port == 0x0452 && self.video.sprite_index == 6)
                {
                    self.time_sync_yield = true;
                }
                self.video.read_io(port)
            }

            // CD-ROM CDC
            0x04C0..=0x04CE => self.storage.cdc.read_io(port),

            // 2P Towns Pad & Bus Mouse Gameport
            0x04D0 => self.chipset.gameport.read_port1(),
            0x04D2 => self.chipset.gameport.read_port2(),
            0x04D6 => self.chipset.gameport.com_out & 0x3F,

            // YM2612 FM, Electronic Volume, Sound IRQ & RF5C68 direct I/O
            0x04D8..=0x04FF => self.audio.read_io(port),

            // Keyboard Serial Controller (`FMT-16`: sync IRQ1 immediately on `$0600` read)
            0x0600 => {
                let b = self.chipset.kbd.read_data();
                self.sync_kbd_irq();
                b
            }
            0x0602 => self.chipset.kbd.read_status(),
            0x0604 => self.chipset.kbd.read_irq_ctrl(),

            // SCSI HDD Controller (`FMT-08`)
            0x0C30..=0x0C34 => {
                let v = self.storage.scsi.read_io(port);
                self.sync_scsi_irq();
                v
            }

            // 8 KiB CMOS RAM I/O mirror (`$3000..=$6FFE`, authentic FM Towns even-port stride 2, `FMT-19`)
            0x3000..=0x6FFF if (port & 1) == 0 => {
                self.chipset.read_cmos(((port - 0x3000) >> 1) as usize)
            }

            // Kanji Font ROM I/O port readback (`$FF94..=$FF97`)
            0xFF94 => self.chipset.kanji_jis_hi,
            0xFF95 => self.chipset.kanji_jis_lo,
            0xFF96 => self.video.read_kanji_port_byte(
                self.chipset.kanji_jis_hi,
                self.chipset.kanji_jis_lo,
                self.chipset.kanji_row_cursor,
                false,
            ),
            0xFF97 => {
                let b = self.video.read_kanji_port_byte(
                    self.chipset.kanji_jis_hi,
                    self.chipset.kanji_jis_lo,
                    self.chipset.kanji_row_cursor,
                    true,
                );
                self.chipset.kanji_row_cursor = (self.chipset.kanji_row_cursor + 1) & 15;
                b
            }

            _ => 0xFF,
        }
    }

    fn io_write8(&mut self, port: u16, val: u8) {
        match port {
            // Dual i8259A PIC
            0x0000 => self.chipset.pic.master.write_cmd(val),
            0x0002 => self.chipset.pic.master.write_data(val),
            0x0010 => self.chipset.pic.slave.write_cmd(val),
            0x0012 => self.chipset.pic.slave.write_data(val),

            // System Control & Reset
            0x0020 => {
                if (val & 0x01) != 0 {
                    self.chipset.soft_reset_requested = true;
                }
            }
            0x0028 => self.chipset.nmi_mask = val,

            // Dual i8253 PIT
            0x0040 => self.chipset.pit0.write_ch(0, val),
            0x0042 => self.chipset.pit0.write_ch(1, val),
            0x0044 => self.chipset.pit0.write_ch(2, val),
            0x0046 => self.chipset.pit0.write_ctrl(val),
            0x0050 => self.chipset.pit1.write_ch(0, val),
            0x0052 => self.chipset.pit1.write_ch(1, val),
            0x0054 => self.chipset.pit1.write_ch(2, val),
            0x0056 => self.chipset.pit1.write_ctrl(val),
            0x0060 => self.chipset.write_timer_ctrl_60(val),

            // OKI MSM58321 RTC
            0x0070 => self.chipset.rtc.write_data_port(val),
            0x0080 => self.chipset.rtc.write_ctrl_port(val),

            // uPD71071 4-ch 16-bit DMAC
            0x00A0..=0x00AF => {
                self.chipset.dma.write_port(port, val);
                self.service_dma();
            }

            // Fujitsu MB8877A FDD (`$0200..=$020E`, `FMT-07`)
            0x0200..=0x020E => {
                self.storage.write_fdd_io(port, val);
                self.service_dma_ch0();
                self.sync_fdc_irq();
            }

            // Low-Memory / Boot ROM / Dictionary ROM bank control (`FMT-01`, `FMT-03`)
            0x0404 => {
                self.chipset.sys_mem_ctrl_404 = val;
                self.record_smc_all();
            }
            0x0480 => {
                self.chipset.rom_vram_ctrl_480 = val;
                self.record_smc_all();
            }
            0x0484 => {
                self.chipset.dict_bank = val & 0x0F;
                self.record_smc_range(0x000D_0000, 0x8000);
            }

            // CRTC / VideoOut / Sprite / VRAM Bank / 24-bit Palette
            0x0440..=0x045A | 0xFD90..=0xFD96 => {
                self.video.write_io(port, val);
                if (port == 0x044C
                    || ((port == 0x0442 || port == 0x0443) && self.video.crtc_index == 30))
                    && !self.video.vsync_irq_flag
                    && !self.video.hsync_irq_flag
                {
                    self.chipset.pic.lower_irq(irq::VSYNC);
                }
            }

            // CD-ROM CDC
            0x04C0..=0x04CE => {
                self.storage.cdc.write_io(port, val);
                self.service_dma();
                if self.storage.cdc.irq_pending() {
                    self.chipset.pic.raise_irq(irq::CDC);
                } else {
                    self.chipset.pic.lower_irq(irq::CDC);
                }
            }

            // 2P Towns Pad & Bus Mouse Gameport
            0x04D6 => self.chipset.gameport.write_com(val),

            // YM2612 FM, Electronic Volume, Sound IRQ & RF5C68 direct I/O (`FMT-12`: immediate PIC sync!)
            0x04D8..=0x04FF => {
                self.audio.write_io(port, val);
                self.sync_sound_irq();
            }

            // Keyboard Serial Controller (`FMT-16`: immediate PIC sync!)
            0x0602 => {
                self.chipset.kbd.write_cmd(val);
                self.sync_kbd_irq();
            }
            0x0604 => {
                self.chipset.kbd.write_irq_ctrl(val);
                self.sync_kbd_irq();
            }

            // SCSI HDD Controller (`FMT-08`)
            0x0C30..=0x0C34 => {
                self.storage.scsi.write_io(port, val);
                self.service_dma();
                self.sync_scsi_irq();
            }

            // 8 KiB CMOS RAM I/O mirror (`$3000..=$6FFE`, authentic FM Towns even-port stride 2, `FMT-19`)
            0x3000..=0x6FFF if (port & 1) == 0 => {
                self.chipset
                    .write_cmos(((port - 0x3000) >> 1) as usize, val);
            }

            // Kanji Font ROM I/O port address latches (`$FF94/$FF95`)
            0xFF94 => {
                self.chipset.kanji_jis_hi = val;
                self.chipset.kanji_row_cursor = 0;
            }
            0xFF95 => {
                self.chipset.kanji_jis_lo = val;
                self.chipset.kanji_row_cursor = 0;
            }
            0xFF99 => {
                self.chipset.kanji_row_cursor = val & 15;
            }

            _ => {}
        }
    }

    fn io_read16(&mut self, port: u16) -> u16 {
        if port == 0x0442 {
            if self.video.crtc_index == 30 {
                self.time_sync_yield = true;
            }
            return self.video.read_crtc_data16();
        }
        let lo = self.io_read8(port);
        let hi = self.io_read8(port.wrapping_add(1));
        u16::from_le_bytes([lo, hi])
    }

    fn io_write16(&mut self, port: u16, val: u16) {
        if port == 0x0442 {
            self.video.write_crtc_data16(val);
            if self.video.crtc_index == 30
                && !self.video.vsync_irq_flag
                && !self.video.hsync_irq_flag
            {
                self.chipset.pic.lower_irq(irq::VSYNC);
            }
            return;
        }
        let [lo, hi] = val.to_le_bytes();
        self.io_write8(port, lo);
        self.io_write8(port.wrapping_add(1), hi);
    }

    #[inline]
    fn irq_ack(&mut self) -> Option<u8> {
        self.chipset.pic.ack_irq()
    }

    #[inline]
    fn a20_enabled(&self) -> bool {
        // FM Towns 386DX has no A20 gate on `$0484`; A20 is always open (`FMT-03`).
        true
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.dma_smc_dirty || self.chipset.soft_reset_requested || self.time_sync_yield
    }

    #[inline]
    fn on_soft_reset(&mut self) {
        self.chipset.soft_reset_requested = true;
    }

    fn on_bios_int(&mut self, vector: u8, cpu: &mut X86State) -> bool {
        if self.byo_sys.is_some() {
            return false;
        }
        handle_hle_int(vector, cpu, self)
    }

    fn on_bios_trap(&mut self, cs: u16, ip: u32, cpu: &mut X86State) -> bool {
        if self.byo_sys.is_some() {
            return false;
        }
        handle_hle_trap(cs, ip, cpu, self)
    }

    fn on_pm_int(&mut self, vector: u8, cpu: &mut X86State) -> bool {
        if self.byo_sys.is_some() {
            return false;
        }
        handle_hle_int(vector, cpu, self)
    }

    fn on_pm_trap(&mut self, cs: u16, eip: u32, cpu: &mut X86State) -> bool {
        if self.byo_sys.is_some() {
            return false;
        }
        handle_hle_trap(cs, eip, cpu, self)
    }
}
