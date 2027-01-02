// SPDX-License-Identifier: MIT
//! Complete static-dispatch 32-bit Fujitsu FM Towns physical bus (`FmTownsBus`)
//! implementing [`wasmulator_cpu_x86::X86Bus`].
//!
//! Physical 32-bit address map:
//! - `0x0000_0000..ram_bytes`: Contiguous `2..=32 MiB` Main + Extended RAM (Region `0` for
//!   `FmTownsCheatDecoder`), with optional `$0404`/`$0480` low-1MiB VRAM/Sprite/CMOS/Wave/BIOS
//!   compatibility windows (`0x000C_0000..=0x000F_FFFF`)
//! - `0x8000_0000..=0x8007_FFFF`: `512 KiB` Dual-Layer VRAM (`$8010_0000..$8017_FFFF` alias)
//! - `0x8100_0000..=0x8101_FFFF`: `128 KiB` 1024-Sprite RAM
//! - `0xC200_0000..=0xC207_FFFF`: `512 KiB` Towns OS ROM (`fmtowns-dos` BYO or HLE stub)
//! - `0xC208_0000..=0xC20F_FFFF`: `512 KiB` 20-dot Font ROM (`fmtowns-f20` BYO or embedded `jis-font`)
//! - `0xC210_0000..=0xC213_FFFF`: `256 KiB` 16-dot Kanji Font ROM (`fmtowns-fnt` BYO or embedded `jis-font`)
//! - `0xC214_0000..=0xC214_1FFF`: `8 KiB` Battery-Backed CMOS RAM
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
use crate::video::{FmTownsVideo, SPRITE_RAM_BYTES, VRAM_BYTES};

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
    /// Tracks whether DMA or HLE BIOS wrote to guest RAM since last CPU block execution.
    pub dma_smc_dirty: bool,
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
        self.vram_touched = true;
        self.sprite_ram_touched = true;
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
            self.dma_smc_dirty = true;
        }
    }

    /// Direct physical RAM slice write helper.
    pub fn write_ram_slice(&mut self, addr: u32, data: &[u8]) {
        for (i, &b) in data.iter().enumerate() {
            self.write_ram_byte(addr.wrapping_add(i as u32), b);
        }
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

    /// Services active uPD71071 DMAC channels (Ch0 FDD, Ch1 SCSI, Ch3 CD-ROM CDC).
    pub fn service_dma(&mut self) {
        // Channel 0: uPD765A FDC
        if self.chipset.dma.is_channel_enabled(0) && self.storage.fdc.drq_pending() {
            let ch = self.chipset.dma.ch[0];
            let to_mem = ch.is_io_to_mem();
            let from_mem = ch.is_mem_to_io();
            if to_mem || from_mem {
                let mut rem = ch.remaining_units();
                let mut addr = ch.cur_addr;
                let dec = ch.decrement();
                while rem > 0 && self.storage.fdc.drq_pending() {
                    if to_mem {
                        let Some(b) = self.storage.fdc.dma_read_byte() else {
                            break;
                        };
                        self.write8(addr, b);
                    } else {
                        let b = self.peek8(addr);
                        if !self.storage.fdc.dma_write_byte(b) {
                            break;
                        }
                    }
                    addr = if dec {
                        addr.wrapping_sub(1)
                    } else {
                        addr.wrapping_add(1)
                    };
                    rem -= 1;
                }
                self.chipset.dma.ch[0].cur_addr = addr;
                if rem == 0 {
                    self.chipset.dma.set_tc(0);
                    self.storage.fdc.terminal_count();
                    self.chipset.pic.raise_irq(irq::FDC);
                } else {
                    self.chipset.dma.ch[0].cur_count = (rem - 1) as u16;
                }
                self.dma_smc_dirty = true;
            }
        }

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
                while rem > 0 {
                    if to_mem {
                        let Some(b0) = self.storage.scsi.dma_read_byte() else {
                            break;
                        };
                        self.write8(addr, b0);
                        if word {
                            let b1 = self.storage.scsi.dma_read_byte().unwrap_or(0);
                            self.write8(addr.wrapping_add(1), b1);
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
                    let step = if word { 2 } else { 1 };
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
                self.dma_smc_dirty = true;
            }
        }

        // Channel 3: CD-ROM CDC
        if self.chipset.dma.is_channel_enabled(3) && self.storage.cdc.drq_pending() {
            let ch = self.chipset.dma.ch[3];
            if ch.is_io_to_mem() {
                let word = ch.is_word_mode();
                let dec = ch.decrement();
                let mut rem = ch.remaining_units();
                let mut addr = ch.cur_addr;
                while rem > 0 && self.storage.cdc.drq_pending() {
                    let Some(b0) = self.storage.cdc.dma_read_byte() else {
                        break;
                    };
                    self.write8(addr, b0);
                    if word {
                        let b1 = self.storage.cdc.dma_read_byte().unwrap_or(0);
                        self.write8(addr.wrapping_add(1), b1);
                    }
                    let step = if word { 2 } else { 1 };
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
                    self.storage.cdc.dei_flag = true;
                    if self.storage.cdc.irq_pending() {
                        self.chipset.pic.raise_irq(irq::CDC);
                    }
                } else {
                    self.chipset.dma.ch[3].cur_count = (rem - 1) as u16;
                }
                self.dma_smc_dirty = true;
            }
        }
    }

    /// Advances all peripheral clocks (PIT, FDC, Audio YM2612+RF5C68+CD-DA, DMA, IRQs).
    pub fn step_devices(&mut self, cpu_cycles: u32) {
        if cpu_cycles == 0 {
            return;
        }
        let clock_hz = self.config.profile.cpu_clock_hz();

        // 1. PIT #0/#1 & 1 µs free-running timer
        self.chipset.step_cycles(cpu_cycles);

        // 2. uPD765A FDC clock + DMA + IRQ6 edge sync
        let fdc_cycles = (u64::from(cpu_cycles) * 8_000_000 / u64::from(clock_hz.max(1))) as u32;
        self.storage.fdc.step_cycles(fdc_cycles.max(1));
        self.service_dma();

        let fdc_now = self.storage.fdc.irq_pending();
        if fdc_now && !self.storage.fdc_irq_prev {
            self.chipset.pic.raise_irq(irq::FDC);
        } else if !fdc_now && self.storage.fdc_irq_prev {
            self.chipset.pic.lower_irq(irq::FDC);
        }
        self.storage.fdc_irq_prev = fdc_now;

        // 3. SCSI IRQ8 & CDC IRQ9
        if self.storage.scsi.irq_pending {
            self.chipset.pic.raise_irq(irq::SCSI);
        } else {
            self.chipset.pic.lower_irq(irq::SCSI);
        }
        if self.storage.cdc.irq_pending() {
            self.chipset.pic.raise_irq(irq::CDC);
        } else {
            self.chipset.pic.lower_irq(irq::CDC);
        }

        // 4. Audio (YM2612 + RF5C68 + Red Book CD-DA + PIT Ch1 Beeper) -> IRQ13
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

    #[inline]
    fn low_mem_window_active(&self) -> bool {
        (self.chipset.sys_mem_ctrl_404 & 0x80) != 0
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
                // 512 KiB Dual-Layer VRAM
                let off = (phys_addr - 0x8000_0000) as usize;
                self.video.vram[off] = val;
                self.vram_touched = true;
                return;
            }
            if (0x8010_0000..0x8018_0000).contains(&phys_addr) {
                let off = (phys_addr - 0x8010_0000) as usize;
                self.video.vram[off] = val;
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

        // 2. Low 1 MiB FM Towns compatibility windows (`0x000C_0000..=0x000F_FFFF`)
        if self.low_mem_window_active() && (0x000C_0000..=0x000F_FFFF).contains(&phys_addr) {
            if phys_addr < 0x000C_8000 {
                let bank = usize::from(self.video.vram_bank_reg & 0x0F);
                let off = ((bank << 15) | ((phys_addr as usize) & 0x7FFF)) & (VRAM_BYTES - 1);
                self.video.vram[off] = val;
                self.vram_touched = true;
                return;
            }
            if phys_addr < 0x000D_0000 {
                let off = ((phys_addr - 0x000C_8000) as usize) & (SPRITE_RAM_BYTES - 1);
                self.video.sprite_ram[off] = val;
                self.sprite_ram_touched = true;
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
            if phys_addr >= 0x000F_8000 && (self.chipset.rom_vram_ctrl_480 & 0x01) == 0 {
                // Boot ROM mirror is read-only when active
                return;
            }
        }

        // 3. Contiguous 2..=32 MiB Main + Extended RAM (`0x0000_0000..ram.len()`)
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
                return self.video.vram[(phys_addr - 0x8010_0000) as usize];
            }
            if (0x8100_0000..0x8102_0000).contains(&phys_addr) {
                return self.video.sprite_ram[(phys_addr - 0x8100_0000) as usize];
            }
            if (0xC200_0000..0xC208_0000).contains(&phys_addr) {
                return self.dos_rom_byte((phys_addr - 0xC200_0000) as usize);
            }
            if (0xC208_0000..0xC210_0000).contains(&phys_addr) {
                return self
                    .video
                    .read_font20_rom((phys_addr - 0xC208_0000) as usize);
            }
            if (0xC210_0000..0xC214_0000).contains(&phys_addr) {
                return self
                    .video
                    .read_font16_rom((phys_addr - 0xC210_0000) as usize);
            }
            if (0xC214_0000..0xC214_2000).contains(&phys_addr) {
                return self.chipset.read_cmos((phys_addr - 0xC214_0000) as usize);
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

        // 2. Low 1 MiB FM Towns compatibility windows (`0x000C_0000..=0x000F_FFFF`)
        if self.low_mem_window_active() && (0x000C_0000..=0x000F_FFFF).contains(&phys_addr) {
            if phys_addr < 0x000C_8000 {
                let bank = usize::from(self.video.vram_bank_reg & 0x0F);
                let off = ((bank << 15) | ((phys_addr as usize) & 0x7FFF)) & (VRAM_BYTES - 1);
                return self.video.vram[off];
            }
            if phys_addr < 0x000D_0000 {
                let off = ((phys_addr - 0x000C_8000) as usize) & (SPRITE_RAM_BYTES - 1);
                return self.video.sprite_ram[off];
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
            if phys_addr >= 0x000F_8000 && (self.chipset.rom_vram_ctrl_480 & 0x01) == 0 {
                // Mirror top 32 KiB of System BIOS (`$FFFF_8000..=$FFFF_FFFF`)
                let rom_off = (HLE_SYS_ROM_BYTES - 0x8000) + ((phys_addr - 0x000F_8000) as usize);
                return self.sys_rom_byte(rom_off);
            }
        }

        // 3. Main + Extended RAM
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
            0x0026 => (self.chipset.free_run_us & 0xFF) as u8,
            0x0027 => (self.chipset.free_run_us >> 8) as u8,
            0x0028 => self.chipset.nmi_mask,
            0x0030 => (self.config.profile.machine_id_word() & 0xFF) as u8,
            0x0031 => (self.config.profile.machine_id_word() >> 8) as u8,
            0x0032 => 0xFF,

            // Dual i8253 PIT
            0x0040 => self.chipset.pit0.read_ch(0),
            0x0042 => self.chipset.pit0.read_ch(1),
            0x0044 => self.chipset.pit0.read_ch(2),
            0x0050 => self.chipset.pit1.read_ch(0),
            0x0052 => self.chipset.pit1.read_ch(1),
            0x0054 => self.chipset.pit1.read_ch(2),
            0x0060 => self.chipset.timer_ctrl_60,
            0x006C => 0x00,

            // Ricoh RF5C01 RTC
            0x0070 => self.chipset.rtc.read_data_port(),

            // uPD71071 4-ch 16-bit DMAC
            0x00A0..=0x00AF => self.chipset.dma.read_port(port),

            // uPD765A FDD
            0x0200..=0x0208 => self.storage.read_fdd_io(port),

            // Low-Memory / Boot ROM map control
            0x0404 => self.chipset.sys_mem_ctrl_404,
            0x0480 => self.chipset.rom_vram_ctrl_480,
            0x0484 => u8::from(self.chipset.a20_enabled),

            // CRTC / VideoOut / Sprite / VRAM Bank / 24-bit Palette
            0x0440..=0x045A | 0xFD90..=0xFD96 => self.video.read_io(port),

            // CD-ROM CDC
            0x04C0..=0x04CE => self.storage.cdc.read_io(port),

            // 2P Towns Pad & Bus Mouse Gameport
            0x04D0 => self.chipset.gameport.read_port1(),
            0x04D2 => self.chipset.gameport.read_port2(),
            0x04D6 => self.chipset.gameport.com_out,

            // YM2612 FM, Electronic Volume, Sound IRQ & RF5C68 direct I/O
            0x04D8..=0x04FF => self.audio.read_io(port),

            // Keyboard Serial Controller
            0x0600 => self.chipset.kbd.read_data(),
            0x0602 => self.chipset.kbd.read_status(),
            0x0604 => self.chipset.kbd.read_irq_ctrl(),

            // SCSI HDD Controller
            0x0C30..=0x0C34 => self.storage.scsi.read_io(port),

            // 8 KiB CMOS RAM I/O mirror (`$3000..=$4FFF`, 1 byte per port)
            0x3000..=0x4FFF => self.chipset.read_cmos((port - 0x3000) as usize),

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
            0x0060 => {
                if (val & 0x80) != 0 {
                    // Acknowledge/clear latched Timer0 IRQ0 flag
                    self.chipset.timer_ctrl_60 &= !0x01;
                    self.chipset.pic.lower_irq(irq::TIMER);
                }
                self.chipset.timer_ctrl_60 = (self.chipset.timer_ctrl_60 & 0x01) | (val & 0xFE);
            }

            // Ricoh RF5C01 RTC
            0x0070 => self.chipset.rtc.write_data_port(val),
            0x0080 => self.chipset.rtc.write_ctrl_port(val),

            // uPD71071 4-ch 16-bit DMAC
            0x00A0..=0x00AF => {
                self.chipset.dma.write_port(port, val);
                self.service_dma();
            }

            // uPD765A FDD
            0x0200..=0x0208 => {
                self.storage.write_fdd_io(port, val);
                self.service_dma();
            }

            // Low-Memory / Boot ROM map control
            0x0404 => {
                self.chipset.sys_mem_ctrl_404 = val;
                self.dma_smc_dirty = true;
            }
            0x0480 => {
                self.chipset.rom_vram_ctrl_480 = val;
                self.dma_smc_dirty = true;
            }
            0x0484 => {
                self.chipset.a20_enabled = (val & 0x01) != 0;
            }

            // CRTC / VideoOut / Sprite / VRAM Bank / 24-bit Palette
            0x0440..=0x045A | 0xFD90..=0xFD96 => self.video.write_io(port, val),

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

            // YM2612 FM, Electronic Volume, Sound IRQ & RF5C68 direct I/O
            0x04D8..=0x04FF => self.audio.write_io(port, val),

            // Keyboard Serial Controller
            0x0602 => self.chipset.kbd.write_cmd(val),
            0x0604 => self.chipset.kbd.write_irq_ctrl(val),

            // SCSI HDD Controller
            0x0C30..=0x0C34 => {
                self.storage.scsi.write_io(port, val);
                self.service_dma();
            }

            // 8 KiB CMOS RAM I/O mirror (`$3000..=$4FFF`)
            0x3000..=0x4FFF => self.chipset.write_cmos((port - 0x3000) as usize, val),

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
            return self.video.read_crtc_data16();
        }
        let lo = self.io_read8(port);
        let hi = self.io_read8(port.wrapping_add(1));
        u16::from_le_bytes([lo, hi])
    }

    fn io_write16(&mut self, port: u16, val: u16) {
        if port == 0x0442 {
            self.video.write_crtc_data16(val);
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
