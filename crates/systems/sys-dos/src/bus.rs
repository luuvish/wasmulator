// SPDX-License-Identifier: MIT
//! Static-dispatch IBM PC / MS-DOS physical bus (`DosBus`) implementing
//! [`wasmulator_cpu_x86::X86Bus`] (`#![forbid(unsafe_code)]`, zero `dyn` in hot loops).
//!
//! Physical Address Map:
//! - `0x0000_0000..=0x0009_FFFF`: Conventional RAM (`640 KiB`)
//! - `0x000A_0000..=0x000B_FFFF`: CGA / EGA / VGA VRAM aperture & VBE banked window
//! - `0x000C_0000..=0x000C_FFFF`: VGA BIOS Option ROM (optional BYO `dos-vgabios` or HLE)
//! - `0x000D_0000..=0x000D_FFFF`: EMS 4.0 `64 KiB` Page Frame (`4 × 16 KiB` -> Extended RAM)
//! - `0x000E_0000..=0x000E_FFFF`: DPMI GDT/IDT/LDT scratch RAM (or lower 64 KiB of 128 KiB BYO BIOS)
//! - `0x000F_0000..=0x000F_FFFF`: System BIOS ROM (optional BYO `dos-bios` or 64 KiB HLE BIOS)
//! - `0x0010_0000..0x0400_0000`: Extended RAM (up to `63 MiB`, sparse 64 KiB chunk SaveState)
//! - `0xE000_0000..=0xE03F_FFFF`: SVGA VESA VBE 2.0 `4 MiB` Linear Framebuffer (LFB).

use serde::{Deserialize, Serialize};
use wasmulator_cpu_x86::{X86Bus, X86State};

use crate::audio::DosAudio;
use crate::chipset::{irq, DosChipset};
use crate::hle_bios::{
    build_hle_bios_rom, build_hle_vgabios_rom, handle_bios_trap, HLE_BIOS_ROM_BYTES,
};
use crate::hle_dos::{handle_pm_int, handle_pm_trap, DosKernelState};
use crate::profile::{DosConfig, DOS_CONV_RAM_BYTES};
use crate::storage::DosStorage;
use crate::video::{DosVideo, DOS_VRAM_BYTES, VBE_LFB_PHYS_BASE};

/// Granularity of sparse Extended RAM SaveState chunk tracking (`64 KiB`; max `1008` chunks = `63 MiB`).
pub const EXT_RAM_CHUNK_BYTES: usize = 64 * 1024;
/// Number of `u64` words tracking sparse Extended RAM chunks (`16 × 64 = 1024` chunks = `64 MiB`).
pub const EXT_RAM_TOUCHED_WORDS: usize = 16;
/// Number of `u64` words in the 4 KiB Fastmem dirty-page bitset (`256 × 64 = 16,384` pages = `64 MiB`).
pub const DIRTY_PAGE_WORDS: usize = 256;
/// Size of DPMI / upper-memory descriptor table scratch (`64 KiB` at `0x000E_0000..=0x000E_FFFF`).
pub const DPMI_SCRATCH_BYTES: usize = 64 * 1024;

/// Serializable SaveState snapshot for [`DosBus`] chipset, kernel, and chunk metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DosBusState {
    pub chipset: DosChipset,
    pub dos: DosKernelState,
    pub ext_ram_touched: Vec<u64>,
    pub dpmi_scratch_touched: bool,
}

/// Complete IBM PC / MS-DOS physical bus implementing [`X86Bus`].
pub struct DosBus {
    pub config: DosConfig,
    /// Conventional RAM (`640 KiB`, `0x0000_0000..=0x0009_FFFF`).
    pub conv_ram: Vec<u8>,
    /// Extended RAM above `1 MiB` (`0..=63 MiB`).
    pub ext_ram: Vec<u8>,
    /// Sparse 64 KiB modified Extended RAM chunk bitset (keeps SaveState <= 5 ms!).
    pub ext_ram_touched: [u64; EXT_RAM_TOUCHED_WORDS],
    /// Fastmem 4 KiB dirty-page bitset for adaptive Dirty-Page Rewind (covers full 64 MiB).
    pub dirty_pages: [u64; DIRTY_PAGE_WORDS],
    /// Reserved `$E0000..=$EFFFF` scratch RAM (hosts DPMI GDT/IDT/LDT when HLE active).
    pub dpmi_scratch: Vec<u8>,
    pub dpmi_scratch_touched: bool,

    /// Clean-room 64 KiB HLE System BIOS ROM (`$F0000..=$FFFFF`).
    pub hle_bios_rom: Vec<u8>,
    /// Clean-room 32 KiB HLE VGA BIOS Option ROM (`$C0000..=$C7FFF`).
    pub hle_vgabios_rom: Vec<u8>,
    /// Optional local BYO System BIOS (`64 KiB` at `$F0000` or `128 KiB` at `$E0000..=$FFFFF`).
    pub byo_bios: Option<Vec<u8>>,
    /// Optional local BYO VGA Option ROM (`32 KiB` or `64 KiB` at `$C0000`).
    pub byo_vgabios: Option<Vec<u8>>,

    pub video: DosVideo,
    pub audio: DosAudio,
    pub chipset: DosChipset,
    pub storage: DosStorage,
    pub dos: DosKernelState,
}

impl DosBus {
    pub fn new(config: DosConfig) -> Self {
        let cfg = config.normalized();
        let ext_len = cfg.ext_ram_bytes();
        Self {
            config: cfg,
            conv_ram: vec![0u8; DOS_CONV_RAM_BYTES],
            ext_ram: vec![0u8; ext_len],
            ext_ram_touched: [0u64; EXT_RAM_TOUCHED_WORDS],
            dirty_pages: [u64::MAX; DIRTY_PAGE_WORDS],
            dpmi_scratch: vec![0u8; DPMI_SCRATCH_BYTES],
            dpmi_scratch_touched: false,
            hle_bios_rom: build_hle_bios_rom(),
            hle_vgabios_rom: build_hle_vgabios_rom(),
            byo_bios: None,
            byo_vgabios: None,
            video: DosVideo::new(cfg.cga_composite),
            audio: DosAudio::new(),
            chipset: DosChipset::new(cfg.profile, cfg.ram_mb),
            storage: DosStorage::new(),
            dos: DosKernelState::new(),
        }
    }

    /// Reconfigures Extended RAM, CMOS, A20, and CGA composite options cleanly.
    pub fn reconfigure(&mut self, config: DosConfig) {
        let cfg = config.normalized();
        let target_ext = cfg.ext_ram_bytes();
        self.config = cfg;
        if self.ext_ram.len() != target_ext {
            self.ext_ram = vec![0u8; target_ext];
            self.ext_ram_touched = [0u64; EXT_RAM_TOUCHED_WORDS];
        }
        self.video.cga_composite = cfg.cga_composite;
        self.chipset
            .cmos
            .update_memory_sizes(cfg.profile, cfg.ram_mb);
        if !cfg.profile.has_a20_gate() {
            self.chipset.a20_enabled = false;
        }
        self.dirty_pages = [u64::MAX; DIRTY_PAGE_WORDS];
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.conv_ram.fill(0);
            self.ext_ram.fill(0);
            self.ext_ram_touched = [0u64; EXT_RAM_TOUCHED_WORDS];
            self.dpmi_scratch.fill(0);
            self.dpmi_scratch_touched = false;
        }
        self.video.reset();
        self.video.cga_composite = self.config.cga_composite;
        self.audio.reset();
        self.chipset.reset(self.config.profile, self.config.ram_mb);
        self.storage.reset();
        self.dos.reset_for_boot(self.ext_ram.len());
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
    pub fn mark_ext_chunk_touched(&mut self, ext_off: usize) {
        let chunk = ext_off / EXT_RAM_CHUNK_BYTES;
        let word = chunk >> 6;
        if word < EXT_RAM_TOUCHED_WORDS {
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

    // ---- Fast Conventional & Raw Physical Memory Helpers ----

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

    /// Physical memory read bypassing A20/segmentation (for HLE XMS, INT 15h 87h, DPMI, DMA).
    #[inline]
    pub fn peek_phys_raw8(&self, phys_addr: u32) -> u8 {
        self.peek8(phys_addr)
    }

    /// Physical memory write bypassing ROM protection on `$E0000` scratch (for HLE XMS/DPMI/DMA).
    pub fn write_phys_raw8(&mut self, phys_addr: u32, val: u8) {
        if (0x000E_0000..0x000F_0000).contains(&phys_addr) && self.byo_bios.is_none() {
            let off = (phys_addr - 0x000E_0000) as usize;
            self.dpmi_scratch[off] = val;
            self.dpmi_scratch_touched = true;
            return;
        }
        self.write8(phys_addr, val);
    }

    // ---- Device Stepping & DMA Servicing ----

    /// Advances PIT, Gameport, uPD765A FDC (+ DMA Ch 2), OPL3 + SB16 (+ DMA Ch 1/5) + CD-DA,
    /// and synchronizes hardware IRQ lines to the Dual i8259A PIC.
    pub fn step_devices(&mut self, cpu_cycles: u32) {
        if cpu_cycles == 0 {
            return;
        }
        let cpu_hz = self.config.profile.cpu_clock_hz();

        // 1. PIT (Ch0 IRQ 0 + Ch2 PC Speaker frequency)
        if self.chipset.pit.step_cpu_cycles(cpu_cycles, cpu_hz) {
            self.chipset.pic.raise_irq(irq::PIT);
        }
        self.audio.speaker_freq_hz = self.chipset.pit.ch[2].frequency_hz();
        self.audio.speaker_gate = (self.chipset.kbd.ppi_port_b & 0x01) != 0;
        self.audio.speaker_data = (self.chipset.kbd.ppi_port_b & 0x02) != 0;

        // 2. Gameport RC axis discharge timers
        self.chipset.gameport.step_cycles(cpu_cycles);

        // 3. uPD765A FDC + DMA1 Channel 2
        self.storage.fdc.step_cycles(cpu_cycles);
        self.service_fdc_dma();
        let fdc_irq = self.storage.fdc.irq_pending();
        if fdc_irq && !self.storage.fdc_irq_prev && (self.storage.fdc_dor & 0x08) != 0 {
            self.chipset.pic.raise_irq(irq::FDC);
        }
        self.storage.fdc_irq_prev = fdc_irq;

        // 4. Primary & Secondary IDE IRQs
        if self.storage.ide.irq_pending {
            self.storage.ide.irq_pending = false;
            self.chipset.pic.raise_irq(irq::IDE_PRIMARY);
        }
        if self.storage.atapi.irq_pending {
            self.storage.atapi.irq_pending = false;
            self.chipset.pic.raise_irq(irq::IDE_SECONDARY);
        }

        // 5. Audio: OPL2/OPL3 FM + SB16 DMA PCM (Ch 1 / Ch 5) + PC Speaker + Red Book CD-DA
        let conv_ram = &self.conv_ram;
        let ext_ram = &self.ext_ram;
        let dma = &mut self.chipset.dma;
        let storage = &mut self.storage;
        let prev_sb_irq = self.audio.sb16.irq_pending();

        self.audio.step_cpu_cycles(
            cpu_cycles,
            cpu_hz,
            |is_16bit| -> Option<u16> {
                if !is_16bit {
                    // 8-bit Sound Blaster DMA on DMA1 Channel 1
                    let ch = &mut dma.dma1.ch[1];
                    if ch.masked || !ch.is_read_from_mem() {
                        return None;
                    }
                    let phys = ch.phys_addr_8bit();
                    let b = read_ram_only(conv_ram, ext_ram, phys);
                    if ch.advance_one() {
                        dma.dma1.status |= 0x02;
                    }
                    Some(u16::from(b))
                } else {
                    // 16-bit Sound Blaster DMA on DMA2 Channel 5 (`dma2.ch[1]`)
                    let ch = &mut dma.dma2.ch[1];
                    if ch.masked || !ch.is_read_from_mem() {
                        return None;
                    }
                    let phys = ch.phys_addr_16bit();
                    let lo = read_ram_only(conv_ram, ext_ram, phys);
                    let hi = read_ram_only(conv_ram, ext_ram, phys.wrapping_add(1));
                    if ch.advance_one() {
                        dma.dma2.status |= 0x02;
                    }
                    Some(u16::from_le_bytes([lo, hi]))
                }
            },
            || storage.next_cdda_sample(),
        );

        let now_sb_irq = self.audio.sb16.irq_pending();
        if now_sb_irq && !prev_sb_irq {
            let line = self.audio.sb16.configured_irq_line();
            self.chipset.pic.raise_irq(line);
        }
    }

    fn service_fdc_dma(&mut self) {
        if self.chipset.dma.dma1.ch[2].masked || !self.storage.fdc.drq_pending() {
            return;
        }
        let is_write_to_mem = self.chipset.dma.dma1.ch[2].is_write_to_mem();
        let is_read_from_mem = self.chipset.dma.dma1.ch[2].is_read_from_mem();
        if !is_write_to_mem && !is_read_from_mem {
            return;
        }

        let mut steps = 0usize;
        while self.storage.fdc.drq_pending() && steps < 16_384 {
            steps += 1;
            let phys = self.chipset.dma.dma1.ch[2].phys_addr_8bit();
            if is_write_to_mem {
                let Some(b) = self.storage.fdc.dma_read_byte() else {
                    break;
                };
                self.write8(phys, b);
            } else {
                let b = self.peek8(phys);
                if !self.storage.fdc.dma_write_byte(b) {
                    break;
                }
            }
            if self.chipset.dma.dma1.ch[2].advance_one() {
                self.chipset.dma.dma1.status |= 0x04;
                self.storage.fdc.terminal_count();
                if (self.storage.fdc_dor & 0x08) != 0 {
                    self.chipset.pic.raise_irq(irq::FDC);
                }
                break;
            }
        }
    }

    pub fn save_bus_state(&self) -> DosBusState {
        DosBusState {
            chipset: self.chipset.clone(),
            dos: self.dos.clone(),
            ext_ram_touched: self.ext_ram_touched.to_vec(),
            dpmi_scratch_touched: self.dpmi_scratch_touched,
        }
    }

    pub fn load_bus_state(&mut self, st: &DosBusState) {
        self.chipset = st.chipset.clone();
        self.dos = st.dos.clone();
        self.ext_ram_touched = [0u64; EXT_RAM_TOUCHED_WORDS];
        let n = st.ext_ram_touched.len().min(EXT_RAM_TOUCHED_WORDS);
        self.ext_ram_touched[..n].copy_from_slice(&st.ext_ram_touched[..n]);
        self.dpmi_scratch_touched = st.dpmi_scratch_touched;
    }
}

#[inline]
fn read_ram_only(conv_ram: &[u8], ext_ram: &[u8], phys: u32) -> u8 {
    let a = phys as usize;
    if a < conv_ram.len() {
        conv_ram[a]
    } else if phys >= 0x0010_0000 {
        let ext_off = (phys - 0x0010_0000) as usize;
        ext_ram.get(ext_off).copied().unwrap_or(0x80)
    } else {
        0x80
    }
}

impl X86Bus for DosBus {
    #[inline]
    fn read8(&mut self, phys_addr: u32) -> u8 {
        if phys_addr < DOS_CONV_RAM_BYTES as u32 {
            return self.conv_ram[phys_addr as usize];
        }
        if (0x000A_0000..0x000C_0000).contains(&phys_addr) {
            return self.video.read_vram8(phys_addr);
        }
        if (0x000C_0000..0x000D_0000).contains(&phys_addr) {
            let off = (phys_addr - 0x000C_0000) as usize;
            if let Some(rom) = &self.byo_vgabios {
                return rom.get(off).copied().unwrap_or(0xFF);
            }
            return self.hle_vgabios_rom.get(off).copied().unwrap_or(0xFF);
        }
        if (0x000D_0000..0x000E_0000).contains(&phys_addr) {
            let frame_off = (phys_addr - 0x000D_0000) as usize;
            if let Some(ext_off) = self.dos.resolve_ems_offset(frame_off) {
                return self.ext_ram.get(ext_off).copied().unwrap_or(0xFF);
            }
            return 0xFF;
        }
        if (0x000E_0000..0x0010_0000).contains(&phys_addr) {
            if let Some(bios) = &self.byo_bios {
                if bios.len() == 128 * 1024 {
                    return bios[(phys_addr - 0x000E_0000) as usize];
                } else if phys_addr >= 0x000F_0000 {
                    return bios[(phys_addr - 0x000F_0000) as usize];
                }
            }
            if phys_addr >= 0x000F_0000 {
                return self.hle_bios_rom[(phys_addr - 0x000F_0000) as usize];
            }
            return self.dpmi_scratch[(phys_addr - 0x000E_0000) as usize];
        }
        if phys_addr >= VBE_LFB_PHYS_BASE && phys_addr < VBE_LFB_PHYS_BASE + (DOS_VRAM_BYTES as u32)
        {
            return self
                .video
                .read_lfb8((phys_addr - VBE_LFB_PHYS_BASE) as usize);
        }
        if phys_addr >= 0x0010_0000 {
            let ext_off = (phys_addr - 0x0010_0000) as usize;
            if ext_off < self.ext_ram.len() {
                return self.ext_ram[ext_off];
            }
        }
        // Mirror top 64 KiB BIOS ROM at 0xFFFF_0000..=0xFFFF_FFFF for 386 cold reset
        if phys_addr >= 0xFFFF_0000 {
            let off = (phys_addr - 0xFFFF_0000) as usize;
            if let Some(bios) = &self.byo_bios {
                let start = bios.len().saturating_sub(HLE_BIOS_ROM_BYTES);
                return bios.get(start + off).copied().unwrap_or(0xFF);
            }
            return self.hle_bios_rom[off];
        }
        0xFF
    }

    #[inline]
    fn write8(&mut self, phys_addr: u32, val: u8) {
        if phys_addr < DOS_CONV_RAM_BYTES as u32 {
            self.conv_ram[phys_addr as usize] = val;
            self.mark_phys_page_dirty(phys_addr);
            return;
        }
        if (0x000A_0000..0x000C_0000).contains(&phys_addr) {
            self.video.write_vram8(phys_addr, val);
            return;
        }
        if (0x000D_0000..0x000E_0000).contains(&phys_addr) {
            let frame_off = (phys_addr - 0x000D_0000) as usize;
            if let Some(ext_off) = self.dos.resolve_ems_offset(frame_off) {
                if ext_off < self.ext_ram.len() {
                    self.ext_ram[ext_off] = val;
                    self.mark_ext_chunk_touched(ext_off);
                    self.mark_phys_page_dirty(0x0010_0000 + ext_off as u32);
                }
            }
            return;
        }
        if phys_addr >= VBE_LFB_PHYS_BASE && phys_addr < VBE_LFB_PHYS_BASE + (DOS_VRAM_BYTES as u32)
        {
            self.video
                .write_lfb8((phys_addr - VBE_LFB_PHYS_BASE) as usize, val);
            return;
        }
        if phys_addr >= 0x0010_0000 {
            let ext_off = (phys_addr - 0x0010_0000) as usize;
            if ext_off < self.ext_ram.len() {
                self.ext_ram[ext_off] = val;
                self.mark_ext_chunk_touched(ext_off);
                self.mark_phys_page_dirty(phys_addr);
            }
        }
    }

    fn peek8(&self, phys_addr: u32) -> u8 {
        if phys_addr < DOS_CONV_RAM_BYTES as u32 {
            return self.conv_ram[phys_addr as usize];
        }
        if (0x000A_0000..0x000C_0000).contains(&phys_addr) {
            return self.video.peek_vram8(phys_addr);
        }
        if (0x000C_0000..0x000D_0000).contains(&phys_addr) {
            let off = (phys_addr - 0x000C_0000) as usize;
            if let Some(rom) = &self.byo_vgabios {
                return rom.get(off).copied().unwrap_or(0xFF);
            }
            return self.hle_vgabios_rom.get(off).copied().unwrap_or(0xFF);
        }
        if (0x000D_0000..0x000E_0000).contains(&phys_addr) {
            let frame_off = (phys_addr - 0x000D_0000) as usize;
            if let Some(ext_off) = self.dos.resolve_ems_offset(frame_off) {
                return self.ext_ram.get(ext_off).copied().unwrap_or(0xFF);
            }
            return 0xFF;
        }
        if (0x000E_0000..0x0010_0000).contains(&phys_addr) {
            if let Some(bios) = &self.byo_bios {
                if bios.len() == 128 * 1024 {
                    return bios[(phys_addr - 0x000E_0000) as usize];
                } else if phys_addr >= 0x000F_0000 {
                    return bios[(phys_addr - 0x000F_0000) as usize];
                }
            }
            if phys_addr >= 0x000F_0000 {
                return self.hle_bios_rom[(phys_addr - 0x000F_0000) as usize];
            }
            return self.dpmi_scratch[(phys_addr - 0x000E_0000) as usize];
        }
        if phys_addr >= VBE_LFB_PHYS_BASE && phys_addr < VBE_LFB_PHYS_BASE + (DOS_VRAM_BYTES as u32)
        {
            return self
                .video
                .read_lfb8((phys_addr - VBE_LFB_PHYS_BASE) as usize);
        }
        if phys_addr >= 0x0010_0000 {
            let ext_off = (phys_addr - 0x0010_0000) as usize;
            if ext_off < self.ext_ram.len() {
                return self.ext_ram[ext_off];
            }
        }
        if phys_addr >= 0xFFFF_0000 {
            let off = (phys_addr - 0xFFFF_0000) as usize;
            if let Some(bios) = &self.byo_bios {
                let start = bios.len().saturating_sub(HLE_BIOS_ROM_BYTES);
                return bios.get(start + off).copied().unwrap_or(0xFF);
            }
            return self.hle_bios_rom[off];
        }
        0xFF
    }

    fn io_read8(&mut self, port: u16) -> u8 {
        match port {
            0x00..=0x0F => self.chipset.dma.dma1.read_reg(port as u8),
            0x20 => self.chipset.pic.master.read_cmd(),
            0x21 => self.chipset.pic.master.read_data(),
            0x40..=0x43 => self.chipset.pit.read_port(port),
            0x60 => self.chipset.kbd.read_data(),
            0x61 => self.chipset.kbd.read_ppi_port_b(&self.chipset.pit),
            0x64 => self.chipset.kbd.read_status(),
            0x71 => self.chipset.cmos.read_data(),
            0x80..=0x8F => self.chipset.dma.read_page(port),
            0x92 => self.chipset.read_port_92(),
            0xA0 => self.chipset.pic.slave.read_cmd(),
            0xA1 => self.chipset.pic.slave.read_data(),
            0xC0..=0xDF => self.chipset.dma.dma2.read_reg(((port - 0xC0) >> 1) as u8),
            0x170..=0x177 | 0x376 => self.storage.read_atapi_port8(port),
            0x1CE | 0x1CF => self.video.read_vbe_port16(port) as u8,
            0x1F0..=0x1F7 | 0x3F6 => self.storage.read_ide_port8(port),
            0x201 => self.chipset.gameport.read(),
            0x220..=0x22F | 0x330..=0x331 | 0x388..=0x38B => self.audio.read_port(port),
            0x2F8..=0x2FF => self.chipset.com2.read_reg((port - 0x2F8) as u8),
            0x3B0..=0x3DF => self.video.read_port(port),
            0x3F0..=0x3F5 | 0x3F7 => self.storage.read_fdc_port(port),
            0x3F8..=0x3FF => self.chipset.com1.read_reg((port - 0x3F8) as u8),
            _ => 0xFF,
        }
    }

    fn io_read16(&mut self, port: u16) -> u16 {
        match port {
            0x170 => self.storage.read_atapi_port16(port),
            0x1CE | 0x1CF => self.video.read_vbe_port16(port),
            0x1F0 => self.storage.read_ide_port16(port),
            _ => {
                let lo = self.io_read8(port);
                let hi = self.io_read8(port.wrapping_add(1));
                u16::from_le_bytes([lo, hi])
            }
        }
    }

    fn io_write8(&mut self, port: u16, val: u8) {
        match port {
            0x00..=0x0F => self.chipset.dma.dma1.write_reg(port as u8, val),
            0x20 => self.chipset.pic.write_master_cmd(val),
            0x21 => self.chipset.pic.write_master_data(val),
            0x40..=0x43 => self.chipset.pit.write_port(port, val),
            0x60 => {
                let mut a20 = self.chipset.a20_enabled;
                let mut rst = self.chipset.soft_reset_requested;
                self.chipset.kbd.write_data(val, &mut a20, &mut rst);
                if self.config.profile.has_a20_gate() {
                    self.chipset.a20_enabled = a20;
                }
                self.chipset.soft_reset_requested = rst;
            }
            0x61 => {
                self.chipset.kbd.ppi_port_b = val;
                self.chipset.pit.ch[2].gate = (val & 0x01) != 0;
            }
            0x64 => {
                let mut a20 = self.chipset.a20_enabled;
                let mut rst = self.chipset.soft_reset_requested;
                self.chipset.kbd.write_cmd(val, &mut a20, &mut rst);
                if self.config.profile.has_a20_gate() {
                    self.chipset.a20_enabled = a20;
                }
                self.chipset.soft_reset_requested = rst;
            }
            0x70 => self.chipset.cmos.write_index(val),
            0x71 => self.chipset.cmos.write_data(val),
            0x80..=0x8F => self.chipset.dma.write_page(port, val),
            0x92 => self
                .chipset
                .write_port_92(val, self.config.profile.has_a20_gate()),
            0xA0 => self.chipset.pic.write_slave_cmd(val),
            0xA1 => self.chipset.pic.write_slave_data(val),
            0xC0..=0xDF => self
                .chipset
                .dma
                .dma2
                .write_reg(((port - 0xC0) >> 1) as u8, val),
            0x170..=0x177 | 0x376 => self.storage.write_atapi_port8(port, val),
            0x1CE | 0x1CF => self.video.write_vbe_port16(port, u16::from(val)),
            0x1F0..=0x1F7 | 0x3F6 => self.storage.write_ide_port8(port, val),
            0x201 => self
                .chipset
                .gameport
                .trigger(self.config.profile.cpu_clock_hz()),
            0x220..=0x22F | 0x330..=0x331 | 0x388..=0x38B => self.audio.write_port(port, val),
            0x2F8..=0x2FF => {
                if self.chipset.com2.write_reg((port - 0x2F8) as u8, val) {
                    self.chipset.pic.raise_irq(irq::COM2);
                }
            }
            0x3B0..=0x3DF => self.video.write_port(port, val),
            0x3F0..=0x3F5 | 0x3F7 => self.storage.write_fdc_port(port, val),
            0x3F8..=0x3FF if self.chipset.com1.write_reg((port - 0x3F8) as u8, val) => {
                self.chipset.pic.raise_irq(irq::COM1);
            }
            _ => {}
        }
    }

    fn io_write16(&mut self, port: u16, val: u16) {
        match port {
            0x170 => self.storage.write_atapi_port16(port, val),
            0x1CE | 0x1CF => self.video.write_vbe_port16(port, val),
            0x1F0 => self.storage.write_ide_port16(port, val),
            _ => {
                let [lo, hi] = val.to_le_bytes();
                self.io_write8(port, lo);
                self.io_write8(port.wrapping_add(1), hi);
            }
        }
    }

    #[inline]
    fn irq_ack(&mut self) -> Option<u8> {
        self.chipset.pic.ack_irq()
    }

    #[inline]
    fn a20_enabled(&self) -> bool {
        self.chipset.a20_enabled
    }

    #[inline]
    fn on_soft_reset(&mut self) {
        self.chipset.soft_reset_requested = true;
    }

    #[inline]
    fn on_bios_trap(&mut self, cs: u16, ip: u32, cpu: &mut X86State) -> bool {
        handle_bios_trap(cs, ip, cpu, self)
    }

    #[inline]
    fn on_pm_int(&mut self, vector: u8, cpu: &mut X86State) -> bool {
        handle_pm_int(vector, cpu, self)
    }

    #[inline]
    fn on_pm_trap(&mut self, cs: u16, eip: u32, cpu: &mut X86State) -> bool {
        handle_pm_trap(cs, eip, cpu, self)
    }
}
