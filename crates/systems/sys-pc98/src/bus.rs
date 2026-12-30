// SPDX-License-Identifier: MIT
//! Complete static-dispatch NEC PC-9801 / PC-9821 physical bus (`Pc98Bus`)
//! implementing [`wasmulator_cpu_x86::X86Bus`].
//!
//! Routes physical memory (`640 KiB` Conv RAM, TVRAM/AVRAM/CGRAM, 4-plane GVRAM
//! with GRCG/EGC, PC-9821 PEGC banked/linear/MMIO, optional BYO ROMs, and up to
//! `15 MiB` Extended RAM) and all PC-98 I/O ports with Fastmem 4 KiB dirty-page
//! tracking and sparse 64 KiB Extended RAM SaveState chunk tracking.

use serde::{Deserialize, Serialize};
use wasmulator_cpu_x86::{X86Bus, X86State};

use crate::audio::Pc98Audio;
use crate::chipset::{irq, Pc98Chipset};
use crate::hle_bios::{build_hle_bios_rom, handle_bios_trap};
use crate::profile::{Pc98Config, PC98_CONV_RAM_BYTES};
use crate::storage::Pc98Storage;
use crate::video::{Pc98Video, GVRAM_PLANE_BYTES, PEGC_VRAM_BYTES};

/// Granularity of sparse Extended RAM SaveState tracking (`64 KiB` chunks; max `240` chunks = `15 MiB`).
pub const EXT_RAM_CHUNK_BYTES: usize = 64 * 1024;
/// Number of 64-bit words in the 4 KiB Fastmem dirty-page bitset (`64 × 64 = 4096` pages = `16 MiB`).
pub const DIRTY_PAGE_WORDS: usize = 64;

/// Serializable SaveState snapshot for [`Pc98Bus`] control/chipset state (RAM/VRAM saved separately).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc98BusState {
    pub chipset: Pc98Chipset,
    pub ext_ram_touched: Vec<u64>,
}

/// Complete NEC PC-9801 / PC-9821 hardware bus implementing [`X86Bus`].
pub struct Pc98Bus {
    pub config: Pc98Config,
    /// Conventional RAM (`640 KiB`, `$00000..=$9FFFF`).
    pub conv_ram: Vec<u8>,
    /// Extended RAM above `1 MiB` (`0` VM, `2 MiB` VX, `15 MiB` PC-9821).
    pub ext_ram: Vec<u8>,
    /// Bitset of modified 64 KiB Extended RAM chunks (keeps SaveState <= 5 ms!).
    pub ext_ram_touched: [u64; 4],
    /// Fastmem 4 KiB dirty-page bitset for adaptive Dirty-Page Rewind.
    pub dirty_pages: [u64; DIRTY_PAGE_WORDS],

    /// Built-in clean-room 96 KiB HLE BIOS ROM (`$E8000..=$FFFFF`).
    pub hle_bios_rom: Vec<u8>,
    /// Optional BYO `pc98-bios` (`98_304` B at `$E8000..=$FFFFF`).
    pub byo_bios: Option<Vec<u8>>,
    /// Optional BYO `pc98-sound` (`16_384` B at `$CC000..=$CFFFF`).
    pub byo_sound_rom: Option<Vec<u8>>,
    /// Optional BYO `pc98-itf` (`32_768` B overlaid at `$F8000..=$FFFFF` while `itf_active`).
    pub byo_itf_rom: Option<Vec<u8>>,

    pub video: Pc98Video,
    pub audio: Pc98Audio,
    pub chipset: Pc98Chipset,
    pub storage: Pc98Storage,
}

impl Pc98Bus {
    pub fn new(config: Pc98Config) -> Self {
        let ext_len = config.profile.ext_ram_bytes();
        Self {
            config,
            conv_ram: vec![0u8; PC98_CONV_RAM_BYTES],
            ext_ram: vec![0u8; ext_len],
            ext_ram_touched: [0u64; 4],
            dirty_pages: [u64::MAX; DIRTY_PAGE_WORDS],
            hle_bios_rom: build_hle_bios_rom(),
            byo_bios: None,
            byo_sound_rom: None,
            byo_itf_rom: None,
            video: Pc98Video::new(config.profile, config.scanlines_24k),
            audio: Pc98Audio::new(config.resolved_sound_board()),
            chipset: Pc98Chipset::new(),
            storage: Pc98Storage::new(),
        }
    }

    /// Resizes Extended RAM and reconfigures video/audio when switching hardware profiles.
    pub fn reconfigure(&mut self, config: Pc98Config) {
        let prev_sound = self.config.resolved_sound_board();
        let next_sound = config.resolved_sound_board();
        let target_ext = config.profile.ext_ram_bytes();

        self.config = config;
        if self.ext_ram.len() != target_ext {
            self.ext_ram = vec![0u8; target_ext];
            self.ext_ram_touched = [0u64; 4];
        }
        self.video.reconfigure(config.profile, config.scanlines_24k);
        if prev_sound != next_sound {
            self.audio.reconfigure(next_sound);
        }
        self.dirty_pages = [u64::MAX; DIRTY_PAGE_WORDS];
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.conv_ram.fill(0);
            self.ext_ram.fill(0);
            self.ext_ram_touched = [0u64; 4];
        }
        self.video.reset();
        self.audio.reset();
        self.chipset.reset(self.byo_itf_rom.is_some());
        self.storage.reset();
        self.dirty_pages = [u64::MAX; DIRTY_PAGE_WORDS];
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
    pub fn mark_tvram_dirty(&mut self) {
        self.mark_phys_page_dirty(0xA0000);
        self.mark_phys_page_dirty(0xA1000);
        self.mark_phys_page_dirty(0xA2000);
        self.mark_phys_page_dirty(0xA3000);
    }

    #[inline]
    fn mark_ext_chunk_touched(&mut self, ext_off: usize) {
        let chunk = ext_off / EXT_RAM_CHUNK_BYTES;
        let word = chunk >> 6;
        if word < self.ext_ram_touched.len() {
            self.ext_ram_touched[word] |= 1u64 << (chunk & 63);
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

    // ---- Fast Conventional RAM & DMA Helpers ----

    #[inline]
    pub fn peek_conv_ram8(&self, addr: u32) -> u8 {
        self.conv_ram.get(addr as usize).copied().unwrap_or(0xFF)
    }

    #[inline]
    pub fn peek_conv_ram16(&self, addr: u32) -> u16 {
        let lo = self.peek_conv_ram8(addr);
        let hi = self.peek_conv_ram8(addr.wrapping_add(1));
        u16::from_le_bytes([lo, hi])
    }

    #[inline]
    pub fn write_conv_ram8(&mut self, addr: u32, val: u8) {
        let a = addr as usize;
        if a < self.conv_ram.len() {
            self.conv_ram[a] = val;
            self.mark_phys_page_dirty(addr);
        }
    }

    #[inline]
    pub fn write_conv_ram16(&mut self, addr: u32, val: u16) {
        let [lo, hi] = val.to_le_bytes();
        self.write_conv_ram8(addr, lo);
        self.write_conv_ram8(addr.wrapping_add(1), hi);
    }

    /// Physical memory read bypassing CPU paging/segmentation (for HLE BIOS/DMA).
    pub fn read_phys_dma(&self, phys_addr: u32) -> u8 {
        self.peek8(phys_addr)
    }

    /// Physical memory write bypassing CPU paging/segmentation (for HLE BIOS/DMA).
    pub fn write_phys_dma(&mut self, phys_addr: u32, val: u8) {
        self.write8(phys_addr, val);
    }

    /// Services i8237A DMA Channel 2 transfers between guest RAM and uPD765A FDC.
    pub fn service_fdc_dma(&mut self) {
        if self.chipset.dma.ch[2].masked || !self.storage.fdc.drq_pending() {
            return;
        }
        let is_write_to_mem = self.chipset.dma.ch[2].is_write_to_mem();
        let is_read_from_mem = self.chipset.dma.ch[2].is_read_from_mem();
        if !is_write_to_mem && !is_read_from_mem {
            return;
        }

        let mut remaining = self.chipset.dma.ch[2].transfer_bytes();
        let mut cur_addr = self.chipset.dma.ch[2].cur_addr;
        let bank = self.chipset.dma.ch[2].bank;

        while remaining > 0 && self.storage.fdc.drq_pending() {
            let phys = (u32::from(bank) << 16) | u32::from(cur_addr);
            if is_write_to_mem {
                let Some(b) = self.storage.fdc.dma_read_byte() else {
                    break;
                };
                self.write_phys_dma(phys, b);
            } else {
                let b = self.read_phys_dma(phys);
                if !self.storage.fdc.dma_write_byte(b) {
                    break;
                }
            }
            cur_addr = cur_addr.wrapping_add(1);
            remaining -= 1;
        }

        self.chipset.dma.ch[2].cur_addr = cur_addr;
        if remaining == 0 {
            self.chipset.dma.ch[2].cur_count = 0xFFFF;
            self.chipset.dma.status |= 0x04; // TC Ch2
            self.storage.fdc.terminal_count();
            let fdd_irq = if (self.storage.fdd_mode_be & 1) != 0 {
                irq::FDD_1M
            } else {
                irq::FDD_640K
            };
            self.chipset.pic.raise_irq(fdd_irq);
            self.storage.fdc_irq_prev = self.storage.fdc.irq_pending();
        } else {
            self.chipset.dma.ch[2].cur_count = (remaining - 1) as u16;
        }
    }

    /// Synchronizes edge-triggered uPD765A FDC interrupt state to PIC IRQ11 (1 MB 2HD)
    /// or IRQ10 (640 KB 2DD).
    #[inline]
    fn sync_fdc_irq(&mut self) {
        let now = self.storage.fdc.irq_pending();
        if now && !self.storage.fdc_irq_prev {
            let fdd_irq = if (self.storage.fdd_mode_be & 1) != 0 {
                irq::FDD_1M
            } else {
                irq::FDD_640K
            };
            self.chipset.pic.raise_irq(fdd_irq);
        } else if !now && self.storage.fdc_irq_prev {
            self.chipset.pic.lower_irq(irq::FDD_1M);
            self.chipset.pic.lower_irq(irq::FDD_640K);
        }
        self.storage.fdc_irq_prev = now;
    }

    /// Steps PIT, Sound (OPN/86/CS4231 + Beeper), and FDC by `cpu_cycles` and syncs PIC IRQ lines.
    pub fn step_devices(&mut self, cpu_cycles: u32) {
        let cpu_hz = self.config.profile.cpu_clock_hz();
        let pit_hz = self.config.profile.pit_clock_hz();

        // 1. i8253 PIT Ch0 -> IRQ0 & Ch1 -> beeper frequency
        if self
            .chipset
            .pit
            .advance_cpu_cycles(cpu_cycles, cpu_hz, pit_hz)
        {
            self.chipset.pic.raise_irq(irq::PIT);
        }
        self.audio.beep_on = self.chipset.buzzer_enabled();
        self.audio.beep_freq_hz = self.chipset.pit.beeper_freq_hz(pit_hz);

        // 2. Audio (YM2203/YM2608 + PC-9801-86 PCM FIFO + CS4231 + Beeper) -> IRQ12
        self.audio.advance_cpu_cycles(cpu_cycles, cpu_hz);
        if self.audio.irq_pending() {
            self.chipset.pic.raise_irq(irq::SOUND);
        } else {
            self.chipset.pic.lower_irq(irq::SOUND);
        }

        // 3. FDC uPD765A & DMA Ch2 + edge-triggered FDC IRQ11/IRQ10
        let fdc_us = (u64::from(cpu_cycles) * 1_000_000 / u64::from(cpu_hz.max(1))) as u32;
        if fdc_us > 0 {
            self.storage.fdc.step_us(fdc_us);
        }
        if self.storage.fdc.drq_pending() {
            self.service_fdc_dma();
        }
        self.sync_fdc_irq();

        // 4. IDE HDD IRQ9
        if self.storage.ide.irq_pending {
            self.chipset.pic.raise_irq(irq::HDD_IDE);
        } else {
            self.chipset.pic.lower_irq(irq::HDD_IDE);
        }
    }

    pub fn save_bus_state(&self) -> Pc98BusState {
        Pc98BusState {
            chipset: self.chipset.clone(),
            ext_ram_touched: self.ext_ram_touched.to_vec(),
        }
    }

    pub fn load_bus_state(&mut self, state: &Pc98BusState) {
        self.chipset = state.chipset.clone();
        self.ext_ram_touched = [0u64; 4];
        for (dst, &src) in self
            .ext_ram_touched
            .iter_mut()
            .zip(state.ext_ram_touched.iter())
        {
            *dst = src;
        }
    }

    #[inline]
    fn read_bios_byte(&self, off_from_e8000: usize) -> u8 {
        if self.chipset.itf_active && off_from_e8000 >= 0x10000 {
            if let Some(itf) = self.byo_itf_rom.as_deref() {
                let itf_off = off_from_e8000 - 0x10000;
                if itf_off < itf.len() {
                    return itf[itf_off];
                }
            }
        }
        if let Some(bios) = self.byo_bios.as_deref() {
            if off_from_e8000 < bios.len() {
                return bios[off_from_e8000];
            }
        }
        self.hle_bios_rom
            .get(off_from_e8000)
            .copied()
            .unwrap_or(0xFF)
    }
}

impl X86Bus for Pc98Bus {
    fn read8(&mut self, phys_addr: u32) -> u8 {
        let addr = phys_addr;
        // 0x00000..=0x9FFFF: Conventional RAM (640 KiB)
        if addr < 0xA0000 {
            return self.conv_ram[addr as usize];
        }
        // 0xA0000..=0xFFFFF: Upper Memory Area (VRAM / Option ROM / System BIOS)
        if addr < 0x10_0000 {
            return match addr {
                0xA0000..=0xA1FFF => self.video.tvram[(addr - 0xA0000) as usize],
                0xA2000..=0xA3FFF => self.video.avram[(addr - 0xA2000) as usize],
                0xA4000..=0xA4FFF => self.video.cgram[(addr - 0xA4000) as usize],
                0xA8000..=0xAFFFF => {
                    let off = (addr - 0xA8000) as usize;
                    if self.video.is_pegc_256_active() {
                        self.video.read_pegc_banked8(0, off)
                    } else {
                        self.video.read_gvram8(0, off)
                    }
                }
                0xB0000..=0xB7FFF => {
                    let off = (addr - 0xB0000) as usize;
                    if self.video.is_pegc_256_active() {
                        self.video.read_pegc_banked8(1, off)
                    } else {
                        self.video.read_gvram8(1, off)
                    }
                }
                0xB8000..=0xBFFFF => self.video.read_gvram8(2, (addr - 0xB8000) as usize),
                0xCC000..=0xCFFFF => {
                    if let Some(srom) = self.byo_sound_rom.as_deref() {
                        srom.get((addr - 0xCC000) as usize).copied().unwrap_or(0xFF)
                    } else {
                        0xFF
                    }
                }
                0xE0000..=0xE7FFF => {
                    let off = addr - 0xE0000;
                    if self.video.pegc_enable && off < 0x200 {
                        self.video.read_pegc_mmio8(off)
                    } else if self.video.analog_16_mode && !self.video.is_pegc_256_active() {
                        self.video.read_gvram8(3, off as usize)
                    } else {
                        0xFF
                    }
                }
                0xE8000..=0xFFFFF => self.read_bios_byte((addr - 0xE8000) as usize),
                _ => 0xFF,
            };
        }
        // PC-9821 PEGC Linear 512 KiB Framebuffer (`$00F0_0000..=$00F7_FFFF`)
        if self.video.has_pegc
            && self.video.pegc_enable
            && self.video.pegc_linear_enable
            && (0x00F0_0000..0x00F0_0000 + PEGC_VRAM_BYTES as u32).contains(&addr)
        {
            return self.video.read_pegc_linear8((addr - 0x00F0_0000) as usize);
        }
        // Extended RAM (`0x10_0000..`)
        let ext_off = (addr - 0x10_0000) as usize;
        if ext_off < self.ext_ram.len() {
            return self.ext_ram[ext_off];
        }
        // High BIOS mirror at top of 24-bit/32-bit address space (`0xFE8000..0xFFFFFF`, `0xFFFE8000..0xFFFFFFFF`)
        if (0x00FE_8000..=0x00FF_FFFF).contains(&addr) {
            return self.read_bios_byte((addr - 0x00FE_8000) as usize);
        }
        if addr >= 0xFFFE_8000 {
            return self.read_bios_byte((addr - 0xFFFE_8000) as usize);
        }
        0xFF
    }

    fn read16(&mut self, phys_addr: u32) -> u16 {
        if self.video.is_egc_active() {
            if (0xA8000..0xB0000).contains(&phys_addr) {
                return self.video.read_gvram16(0, (phys_addr - 0xA8000) as usize);
            }
            if (0xB0000..0xB8000).contains(&phys_addr) {
                return self.video.read_gvram16(1, (phys_addr - 0xB0000) as usize);
            }
            if (0xB8000..0xC0000).contains(&phys_addr) {
                return self.video.read_gvram16(2, (phys_addr - 0xB8000) as usize);
            }
            if (0xE0000..0xE8000).contains(&phys_addr)
                && !(self.video.pegc_enable && phys_addr < 0xE0200)
            {
                return self.video.read_gvram16(3, (phys_addr - 0xE0000) as usize);
            }
        }
        let lo = self.read8(phys_addr);
        let hi = self.read8(phys_addr.wrapping_add(1));
        u16::from_le_bytes([lo, hi])
    }

    fn write8(&mut self, phys_addr: u32, val: u8) {
        let addr = phys_addr;
        if addr < 0xA0000 {
            self.conv_ram[addr as usize] = val;
            self.mark_phys_page_dirty(addr);
            return;
        }
        if addr < 0x10_0000 {
            match addr {
                0xA0000..=0xA1FFF => {
                    self.video.tvram[(addr - 0xA0000) as usize] = val;
                    self.mark_phys_page_dirty(addr);
                }
                0xA2000..=0xA3FFF => {
                    self.video.avram[(addr - 0xA2000) as usize] = val;
                    self.mark_phys_page_dirty(addr);
                }
                0xA4000..=0xA4FFF => {
                    self.video.cgram[(addr - 0xA4000) as usize] = val;
                    self.mark_phys_page_dirty(addr);
                }
                0xA8000..=0xAFFFF => {
                    let off = (addr - 0xA8000) as usize;
                    if self.video.is_pegc_256_active() {
                        self.video.write_pegc_banked8(0, off, val);
                    } else {
                        self.video.write_gvram8(0, off, val);
                    }
                    self.mark_phys_page_dirty(addr);
                }
                0xB0000..=0xB7FFF => {
                    let off = (addr - 0xB0000) as usize;
                    if self.video.is_pegc_256_active() {
                        self.video.write_pegc_banked8(1, off, val);
                    } else {
                        self.video.write_gvram8(1, off, val);
                    }
                    self.mark_phys_page_dirty(addr);
                }
                0xB8000..=0xBFFFF => {
                    self.video.write_gvram8(2, (addr - 0xB8000) as usize, val);
                    self.mark_phys_page_dirty(addr);
                }
                0xE0000..=0xE7FFF => {
                    let off = addr - 0xE0000;
                    if self.video.pegc_enable && off < 0x200 {
                        self.video.write_pegc_mmio8(off, val);
                    } else if self.video.analog_16_mode && !self.video.is_pegc_256_active() {
                        self.video.write_gvram8(3, off as usize, val);
                        self.mark_phys_page_dirty(addr);
                    }
                }
                _ => {}
            }
            return;
        }
        // PC-9821 PEGC Linear 512 KiB Framebuffer (`$00F0_0000..=$00F7_FFFF`)
        if self.video.has_pegc
            && self.video.pegc_enable
            && self.video.pegc_linear_enable
            && (0x00F0_0000..0x00F0_0000 + PEGC_VRAM_BYTES as u32).contains(&addr)
        {
            self.video
                .write_pegc_linear8((addr - 0x00F0_0000) as usize, val);
            self.mark_phys_page_dirty(addr);
            return;
        }
        let ext_off = (addr - 0x10_0000) as usize;
        if ext_off < self.ext_ram.len() {
            self.ext_ram[ext_off] = val;
            self.mark_ext_chunk_touched(ext_off);
            self.mark_phys_page_dirty(addr);
        }
    }

    fn write16(&mut self, phys_addr: u32, val: u16) {
        if self.video.is_egc_active() {
            if (0xA8000..0xB0000).contains(&phys_addr) {
                self.video
                    .write_gvram16(0, (phys_addr - 0xA8000) as usize, val);
                self.mark_phys_page_dirty(phys_addr);
                return;
            }
            if (0xB0000..0xB8000).contains(&phys_addr) {
                self.video
                    .write_gvram16(1, (phys_addr - 0xB0000) as usize, val);
                self.mark_phys_page_dirty(phys_addr);
                return;
            }
            if (0xB8000..0xC0000).contains(&phys_addr) {
                self.video
                    .write_gvram16(2, (phys_addr - 0xB8000) as usize, val);
                self.mark_phys_page_dirty(phys_addr);
                return;
            }
            if (0xE0000..0xE8000).contains(&phys_addr)
                && !(self.video.pegc_enable && phys_addr < 0xE0200)
            {
                self.video
                    .write_gvram16(3, (phys_addr - 0xE0000) as usize, val);
                self.mark_phys_page_dirty(phys_addr);
                return;
            }
        }
        let [lo, hi] = val.to_le_bytes();
        self.write8(phys_addr, lo);
        self.write8(phys_addr.wrapping_add(1), hi);
    }

    fn peek8(&self, phys_addr: u32) -> u8 {
        if phys_addr < 0xA0000 {
            return self.conv_ram[phys_addr as usize];
        }
        if phys_addr < 0x10_0000 {
            return match phys_addr {
                0xA0000..=0xA1FFF => self.video.tvram[(phys_addr - 0xA0000) as usize],
                0xA2000..=0xA3FFF => self.video.avram[(phys_addr - 0xA2000) as usize],
                0xA4000..=0xA4FFF => self.video.cgram[(phys_addr - 0xA4000) as usize],
                0xA8000..=0xAFFFF => {
                    let off = (phys_addr - 0xA8000) as usize;
                    if self.video.is_pegc_256_active() {
                        self.video.read_pegc_banked8(0, off)
                    } else {
                        let page = usize::from(self.video.draw_page & 1);
                        self.video.gvram[page * 4 * GVRAM_PLANE_BYTES + off]
                    }
                }
                0xB0000..=0xB7FFF => {
                    let off = (phys_addr - 0xB0000) as usize;
                    if self.video.is_pegc_256_active() {
                        self.video.read_pegc_banked8(1, off)
                    } else {
                        let page = usize::from(self.video.draw_page & 1);
                        self.video.gvram[(page * 4 + 1) * GVRAM_PLANE_BYTES + off]
                    }
                }
                0xB8000..=0xBFFFF => {
                    let page = usize::from(self.video.draw_page & 1);
                    self.video.gvram
                        [(page * 4 + 2) * GVRAM_PLANE_BYTES + (phys_addr - 0xB8000) as usize]
                }
                0xCC000..=0xCFFFF => self
                    .byo_sound_rom
                    .as_deref()
                    .and_then(|r| r.get((phys_addr - 0xCC000) as usize).copied())
                    .unwrap_or(0xFF),
                0xE0000..=0xE7FFF => {
                    let off = phys_addr - 0xE0000;
                    if self.video.pegc_enable && off < 0x200 {
                        self.video.read_pegc_mmio8(off)
                    } else {
                        let page = usize::from(self.video.draw_page & 1);
                        self.video.gvram[(page * 4 + 3) * GVRAM_PLANE_BYTES + off as usize]
                    }
                }
                0xE8000..=0xFFFFF => self.read_bios_byte((phys_addr - 0xE8000) as usize),
                _ => 0xFF,
            };
        }
        if self.video.has_pegc
            && self.video.pegc_enable
            && self.video.pegc_linear_enable
            && (0x00F0_0000..0x00F0_0000 + PEGC_VRAM_BYTES as u32).contains(&phys_addr)
        {
            return self
                .video
                .read_pegc_linear8((phys_addr - 0x00F0_0000) as usize);
        }
        let ext_off = (phys_addr - 0x10_0000) as usize;
        if ext_off < self.ext_ram.len() {
            return self.ext_ram[ext_off];
        }
        if (0x00FE_8000..=0x00FF_FFFF).contains(&phys_addr) {
            return self.read_bios_byte((phys_addr - 0x00FE_8000) as usize);
        }
        if phys_addr >= 0xFFFE_8000 {
            return self.read_bios_byte((phys_addr - 0xFFFE_8000) as usize);
        }
        0xFF
    }

    fn io_read8(&mut self, port: u16) -> u8 {
        match port {
            // Dual i8259A PIC
            0x00 => self.chipset.pic.master.read_cmd(),
            0x02 => self.chipset.pic.master.read_data(),
            0x08 => self.chipset.pic.slave.read_cmd(),
            0x0A => self.chipset.pic.slave.read_data(),
            // i8237A DMA + 24-bit banks
            0x01 | 0x03 | 0x05 | 0x07 | 0x09 | 0x0B | 0x0D | 0x0F | 0x11 | 0x21 | 0x23 | 0x25
            | 0x27 => self.chipset.dma.read_port(port),
            // RS-232C i8251 USART
            0x30 => 0x00,
            0x32 => 0x85,
            // i8255 System PPI
            0x31 => self.chipset.ppi_dipsw2,
            0x33 => self.chipset.read_ppi_port_b(),
            0x35 => self.chipset.ppi_port_c,
            // Keyboard i8251 USART
            0x41 => self.chipset.kbd.read_data(),
            0x43 => self.chipset.kbd.read_status(),
            // Master uPD7220 Text GDC
            0x60 => self.video.master_gdc.read_status(),
            0x62 => self.video.master_gdc.read_data(),
            // i8253 PIT
            0x71 | 0x3FD9 => self.chipset.pit.ch[0].read_data(),
            0x73 | 0x3FDB => self.chipset.pit.ch[1].read_data(),
            0x75 | 0x3FDD => self.chipset.pit.ch[2].read_data(),
            // FDD uPD765A (1 MB & 640 KB)
            0x90 | 0x92 | 0x94 | 0xBE | 0xC8 | 0xCA | 0xCC => {
                let v = self.storage.read_fdd_port(port);
                self.sync_fdc_irq();
                v
            }
            // Slave uPD7220 Graphics GDC & CG-ROM
            0xA0 => self.video.slave_gdc.read_status(),
            0xA2 => self.video.slave_gdc.read_data(),
            0xA4 => self.video.disp_page,
            0xA6 => self.video.draw_page,
            0xA8 | 0xAA | 0xAC | 0xAE => self.video.read_palette(port),
            0xA9 => self.video.read_cg_port_a9(),
            // A20 Gate (`$F2`: bit 0 = 0 when A20 enabled, 1 when masked)
            0xF2 => u8::from(!self.chipset.a20_enabled),
            0xF6 => u8::from(!self.chipset.a20_enabled),
            // Sound OPN/OPNA (`$188..$18E`), PC-9801-86 (`$A460..$A46C`), CS4231 (`$F40..$F47`)
            0x188
            | 0x18A
            | 0x18C
            | 0x18E
            | 0xA460
            | 0xA466
            | 0xA468
            | 0xA46A
            | 0xF40
            | 0xF44..=0xF47 => self.audio.read_port(port),
            // Extended DMA/Memory control
            0x439 => self.chipset.port_439,
            // IDE/ATA controller (`$430/$432`, `$640..$64E`, `$74C`)
            0x430 | 0x432 | 0x640 | 0x642 | 0x644 | 0x646 | 0x648 | 0x64A | 0x64C | 0x64E
            | 0x74C => self.storage.read_ide_port8(port),
            // PC-9821 31.4 kHz sync switch
            0x9A8 => self.video.read_sync_9a8(),
            // Bus Mouse i8255 (`$7FD9..$7FDF`)
            0x7FD9 => self.chipset.mouse.read_port_a(),
            0x7FDB => 0x00,
            0x7FDD => self.chipset.mouse.port_c,
            0xBFDB => self.chipset.mouse.irq_rate_reg,
            // PCI config stub
            0xCF8..=0xCFB => ((self.chipset.pci_cfg_addr >> ((port & 3) * 8)) & 0xFF) as u8,
            0xCFC..=0xCFF => 0xFF,
            _ => 0xFF,
        }
    }

    fn io_read16(&mut self, port: u16) -> u16 {
        if port == 0x640 {
            return self.storage.read_ide_port16(port);
        }
        let lo = self.io_read8(port);
        let hi = self.io_read8(port.wrapping_add(1));
        u16::from_le_bytes([lo, hi])
    }

    fn io_write8(&mut self, port: u16, val: u8) {
        match port {
            // Dual i8259A PIC
            0x00 => self.chipset.pic.write_master_cmd(val),
            0x02 => self.chipset.pic.write_master_data(val),
            0x08 => self.chipset.pic.write_slave_cmd(val),
            0x0A => self.chipset.pic.write_slave_data(val),
            // i8237A DMA + 24-bit banks
            0x01 | 0x03 | 0x05 | 0x07 | 0x09 | 0x0B | 0x0D | 0x0F | 0x11 | 0x15 | 0x17 | 0x19
            | 0x1B | 0x1D | 0x1F | 0x21 | 0x23 | 0x25 | 0x27 => {
                self.chipset.dma.write_port(port, val);
                if self.storage.fdc.drq_pending() {
                    self.service_fdc_dma();
                }
            }
            // uPD4990A RTC
            0x20 => self.chipset.rtc.write_port20(val),
            // RS-232C i8251
            0x30 => self.chipset.serial_tx_last = val,
            0x32 => self.chipset.serial_cmd = val,
            // i8255 System PPI
            0x35 => self.chipset.ppi_port_c = val,
            0x37 => self.chipset.write_ppi_ctrl(val),
            // Keyboard i8251
            0x41 => {}
            0x43 => self.chipset.kbd.usart_cmd = val,
            // Master uPD7220 Text GDC
            0x60 => self.video.master_gdc.write_param(val),
            0x62 => self.video.master_gdc.write_cmd(val),
            // VSync IRQ2 clear/re-arm (`$64`)
            0x64 => self.chipset.pic.lower_irq(irq::VSYNC),
            // Mode F/F1 (`$68`) & Mode F/F2 (`$6A`)
            0x68 => self.video.write_mode_ff1(val),
            0x6A => self.video.write_mode_ff2(val),
            // CRTC text timing registers (`$70/$72/$74/$76/$78/$7A`)
            0x70 | 0x72 | 0x74 | 0x76 | 0x78 | 0x7A => {
                let idx = usize::from((port - 0x70) >> 1);
                self.video.crtc_regs[idx] = val;
            }
            // i8253 PIT (`$71/$73/$75/$77` + mirrors)
            0x71 | 0x3FD9 => self.chipset.pit.ch[0].write_data(val),
            0x73 | 0x3FDB => self.chipset.pit.ch[1].write_data(val),
            0x75 | 0x3FDD => self.chipset.pit.ch[2].write_data(val),
            0x77 | 0x3FDF => self.chipset.pit.write_ctrl(val),
            // GRCG (`$7C` mode, `$7E` tile)
            0x7C => self.video.write_grcg_mode(val),
            0x7E => self.video.write_grcg_tile(val),
            // FDD uPD765A (`$90..$94`, `$BE`, `$C8..$CC`)
            0x92 | 0x94 | 0xBE | 0xCA | 0xCC => {
                self.storage.write_fdd_port(port, val);
                if self.storage.fdc.drq_pending() {
                    self.service_fdc_dma();
                }
                self.sync_fdc_irq();
            }
            // Slave uPD7220 Graphics GDC & CG ports
            // Authentic PC-98 CG ports: `$A1` = JIS low byte (`0x00` for ANK), `$A3` = JIS high byte - 0x20 (or ANK code).
            0xA0 => self.video.slave_gdc.write_param(val),
            0xA1 => self.video.cg_code_lo = val,
            0xA2 => self.video.slave_gdc.write_cmd(val),
            0xA3 => self.video.cg_code_hi = val,
            0xA4 => self.video.disp_page = val & 1,
            0xA5 => self.video.cg_line = val,
            0xA6 => self.video.draw_page = val & 1,
            0xA8 | 0xAA | 0xAC | 0xAE => self.video.write_palette(port, val),
            0xA9 => self.video.write_cg_port_a9(val),
            // CPU Soft Reset (`$F0`) & A20 Gate (`$F2`/`$F6`)
            0xF0 => self.chipset.soft_reset_requested = true,
            0xF2 => self.chipset.a20_enabled = true,
            0xF6 => {
                if val == 0x02 {
                    self.chipset.a20_enabled = true;
                } else if val == 0x03 {
                    self.chipset.a20_enabled = false;
                }
            }
            // Sound OPN/OPNA/86/CS4231
            0x188
            | 0x18A
            | 0x18C
            | 0x18E
            | 0xA460
            | 0xA466
            | 0xA468
            | 0xA46A
            | 0xA46C
            | 0xF44..=0xF47 => self.audio.write_port(port, val),
            // Extended DMA/memory & ITF bank switch
            0x439 => self.chipset.port_439 = val,
            0x53D => {
                if (val & 0x10) != 0 {
                    self.chipset.itf_active = false;
                }
            }
            // EGC 8-bit register writes (`$4A0..=$4AF`)
            0x4A0..=0x4AF => {
                if self.video.has_egc {
                    self.video.egc.write_reg8(port, val);
                }
            }
            // IDE/ATA controller (`$430/$432`, `$640..$64E`)
            0x430 | 0x432 | 0x640 | 0x642 | 0x644 | 0x646 | 0x648 | 0x64A | 0x64C | 0x64E => {
                self.storage.write_ide_port8(port, val);
            }
            // PC-9821 31.4 kHz sync switch
            0x9A8 => self.video.write_sync_9a8(val),
            // Bus Mouse i8255
            0x7FDD => self.chipset.mouse.write_port_c(val),
            0x7FDF => self.chipset.mouse.write_ctrl(val),
            0xBFDB => self.chipset.mouse.irq_rate_reg = val,
            // PCI config stub
            0xCF8..=0xCFB => {
                let shift = (port & 3) * 8;
                self.chipset.pci_cfg_addr =
                    (self.chipset.pci_cfg_addr & !(0xFFu32 << shift)) | (u32::from(val) << shift);
            }
            _ => {}
        }
    }

    fn io_write16(&mut self, port: u16, val: u16) {
        if (0x4A0..=0x4AE).contains(&port) && (port & 1) == 0 {
            if self.video.has_egc {
                self.video.egc.write_reg16(port, val);
            }
            return;
        }
        if port == 0x640 {
            self.storage.write_ide_port16(port, val);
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
        self.chipset.a20_enabled
    }

    fn on_soft_reset(&mut self) {
        self.chipset.soft_reset_requested = true;
    }

    fn on_bios_int(&mut self, _vector: u8, _cpu: &mut X86State) -> bool {
        // Dispatch all `INT n` through the architectural IVT so OS/DOS hooks
        // (DOS `IO.SYS`, custom disk loaders, etc.) execute and chain cleanly
        // to the dedicated `0xF800` HLE ROM trap stubs handled by `on_bios_trap`.
        false
    }

    fn on_bios_trap(&mut self, cs: u16, ip: u32, cpu: &mut X86State) -> bool {
        handle_bios_trap(self, cs, ip, cpu)
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.chipset.soft_reset_requested
    }
}
