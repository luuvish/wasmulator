// SPDX-License-Identifier: MIT
//! Unified Sega 32X Quad-CPU System Bus (`Sega32xBus`):
//! - Composes `wasmulator_md::MdBus` (68k WRAM, Z80 RAM, `MdCartridge`, YM7101 `MdVdp`,
//!   YM2612 + SN76489 `MdAudio`, and 2P/4P 3/6-button `MdIoController`) with zero code duplication.
//! - Implements `BusM68k` directly on `Sega32xBus` (intercepting `0x000000..=0x3FFFFF` RV/boot,
//!   `0x840000..=0x87FFFF` 32X DRAM/overwrite, `0x880000..=0x8FFFFF` 512 KiB fixed ROM,
//!   `0x900000..=0x9FFFFF` 1 MiB banked ROM, `0xA130EC..=0xA130EF` `"MARS"` ID,
//!   `0xA15100..=0xA153FF` MARS/PWM/VDP/CRAM, and deferred MD VDP 68k DMA!).
//! - Implements `BusZ80` on [`Sega32xZ80BusView`] + [`Sega32xZ80PeekBus`].
//! - Implements `Sh2Bus` on [`Sega32xSh2BusView`] (Master & Slave) + [`Sega32xSh2PeekBus`] with
//!   `256 KiB` shared SDRAM, 4 KiB Rewind dirty-page tracking, and 64-bit SDRAM SMC page tracking.

use wasmulator_cpu_m68k::BusM68k;
use wasmulator_cpu_sh2::Sh2Bus;
use wasmulator_cpu_z80::BusZ80;
use wasmulator_md::{
    MdBus, MdCartridge, MdEffectiveRegion, MdVideoOptions, MD_M68K_CLOCK_DIV, MD_WRAM_BYTES,
    MD_Z80_RAM_BYTES,
};

use crate::boot::{BootRomSet, MarsHeader};
use crate::mars::MarsRegs;
use crate::profile::{SEGA32X_DRAM_BANK_BYTES, SEGA32X_SDRAM_BYTES};
use crate::pwm::Sega32xPwm;
use crate::vdp::Sega32xVdp;

/// Total size of the contiguous `"MAIN_RAM"` Rewind dirty-tracked region:
/// `64 KiB (68k WRAM) + 256 KiB (32X SDRAM) + 128 KiB (FB0) + 128 KiB (FB1) + 8 KiB (Z80 RAM) = 584 KiB`.
pub const SEGA32X_MAIN_RAM_TOTAL_BYTES: usize =
    MD_WRAM_BYTES + SEGA32X_SDRAM_BYTES + SEGA32X_DRAM_BANK_BYTES * 2 + MD_Z80_RAM_BYTES;

/// Total 4 KiB pages covered by `"MAIN_RAM"` (`584 KiB / 4 KiB = 146` pages).
pub const SEGA32X_MAIN_RAM_PAGES: usize = SEGA32X_MAIN_RAM_TOTAL_BYTES / 4096;

/// Page index offsets inside `"MAIN_RAM"` for `take_dirty_pages`.
pub mod dirty_page_base {
    pub const WRAM_68K: usize = 0; // 16 pages (0..16)
    pub const SDRAM_32X: usize = 16; // 64 pages (16..80)
    pub const DRAM_FB0: usize = 80; // 32 pages (80..112)
    pub const DRAM_FB1: usize = 112; // 32 pages (112..144)
    pub const Z80_RAM: usize = 144; // 2 pages (144..146)
}

/// Complete Sega 32X Quad-CPU system bus composing `MdBus` + MARS + SuperVDP + PWM + 256 KiB SDRAM.
pub struct Sega32xBus {
    /// Reused Mega Drive bus (`68k WRAM`, `Z80 RAM`, `MdCartridge`, `MdVdp`, `MdAudio`, `MdIoController`).
    pub md: MdBus,
    /// Shared `256 KiB` SH-2 SDRAM (`0x0600_0000..=0x0603_FFFF` / `0x2600_0000..=0x2603_FFFF`).
    pub sdram: Box<[u8; SEGA32X_SDRAM_BYTES]>,
    /// MARS System Control, Interrupts, `COMM0..7`, and Dual-Bank `4 × 16-bit` DREQ FIFO.
    pub mars: MarsRegs,
    /// 32X SuperVDP (`2 × 128 KiB` framebuffers, `256`-entry RGB555 CRAM, compositor).
    pub vdp32x: Sega32xVdp,
    /// Dual-channel 12-bit 32X PWM audio generator.
    pub pwm: Sega32xPwm,
    /// Optional local BYO Boot ROMs (`32x-g`, `32x-m`, `32x-s`) + clean-room HLE SH-2 stubs.
    pub boot_roms: BootRomSet,
    /// Parsed MARS cartridge header (`0x3C0..0x3FF`) of the currently mounted ROM.
    pub mars_header: MarsHeader,

    /// 64-bit dirty-page bitmask for `256 KiB` SDRAM (`64` × `4 KiB` pages) for Rewind.
    pub sdram_dirty_pages: u64,
    /// 64-bit SMC-invalidation bitmask for `256 KiB` SDRAM (flushed to Master & Slave SH-2 caches!).
    pub sdram_smc_pages: u64,
    /// 2-bit dirty-page bitmask for `8 KiB` Z80 RAM (`2` × `4 KiB` pages) for Rewind.
    pub z80_dirty_pages: u8,
    /// Flag raised whenever 68k writes to DREQ FIFO (`0xA15112`) so scheduler pumps DMAC promptly.
    pub dreq_fifo_pushed: bool,
    /// Flag raised when 68k or SH-2 writes to `COMM0..7` or `INTM`/`INTS` to allow tight sync.
    pub sync_event_flagged: bool,
    /// True when SH-2 execution should yield early (e.g., debug breakpoint/step).
    pub sh2_yield_requested: bool,
}

impl Sega32xBus {
    pub fn new(region: MdEffectiveRegion, composite_blend: bool) -> Self {
        let md_opts = MdVideoOptions {
            composite_blend: false,
            ..MdVideoOptions::default()
        };
        Self {
            md: MdBus::new(region, md_opts),
            sdram: Box::new([0u8; SEGA32X_SDRAM_BYTES]),
            mars: MarsRegs::new(),
            vdp32x: Sega32xVdp::new(region.is_pal(), composite_blend),
            pwm: Sega32xPwm::new(),
            boot_roms: BootRomSet::new(),
            mars_header: MarsHeader::default(),
            sdram_dirty_pages: u64::MAX,
            sdram_smc_pages: u64::MAX,
            z80_dirty_pages: 0x03,
            dreq_fifo_pushed: false,
            sync_event_flagged: false,
            sh2_yield_requested: false,
        }
    }

    pub fn reset(&mut self, hard: bool) {
        self.md.reset(hard);
        if hard {
            self.sdram.fill(0);
            self.sdram_dirty_pages = u64::MAX;
            self.sdram_smc_pages = u64::MAX;
            self.z80_dirty_pages = 0x03;
        }
        self.vdp32x.reset(self.md.effective_region.is_pal());
        self.pwm.reset();
        // In clean-room HLE mode (no BYO 32x-g), start with ADEN=1 for .32x cartridges so
        // 68k + Master/Slave SH-2 cold-boot directly into cartridge code; with BYO 32x-g,
        // 32x-g itself enables ADEN during its boot sequence.
        let hle_32x_active = self.mars_header.is_32x && !self.boot_roms.has_byo_g();
        self.mars.reset(hle_32x_active);
        if let Some(cart) = self.md.cartridge() {
            // Initialize MARS 68k HINT vector from cartridge's 0x70 vector slot.
            self.mars.m68k_hint_vector = cart.read_rom32(0x70);
            self.mars.m68k_hint_vector_written = false;
            self.boot_roms.rebuild_hle_from_header(&self.mars_header);
            // If neither BYO 32x-m nor 32x-g handles SDRAM copying, perform clean-room HLE copy!
            if self.mars_header.is_32x && !self.boot_roms.has_byo_m() {
                if let Some((dst, len)) = self
                    .mars_header
                    .copy_initial_sdram(&cart.rom, &mut self.sdram)
                {
                    self.mark_sdram_range_dirty(dst, len);
                }
            }
        }
        self.dreq_fifo_pushed = false;
        self.sync_event_flagged = false;
        self.sh2_yield_requested = false;
    }

    #[inline]
    pub fn mark_sdram_dirty(&mut self, byte_off: usize) {
        let page = (byte_off & (SEGA32X_SDRAM_BYTES - 1)) >> 12;
        let bit = 1u64 << page;
        self.sdram_dirty_pages |= bit;
        self.sdram_smc_pages |= bit;
    }

    pub fn mark_sdram_range_dirty(&mut self, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        let first_page = (start & (SEGA32X_SDRAM_BYTES - 1)) >> 12;
        let end = (start + len - 1).min(SEGA32X_SDRAM_BYTES - 1);
        let last_page = end >> 12;
        for p in first_page..=last_page {
            let bit = 1u64 << p;
            self.sdram_dirty_pages |= bit;
            self.sdram_smc_pages |= bit;
        }
    }

    /// Catches up YM2612 + SN76489 audio with the current latched 32X PWM stereo output.
    #[inline]
    pub fn catch_up_audio(&mut self) {
        let (pl, pr) = self.pwm.current_stereo_f32();
        self.md.audio.set_external_stereo_f32(pl, pr);
        self.md.catch_up_audio();
    }

    // ---- 68000 Address Decoding Helpers ----

    #[inline]
    fn read_m68k_low_rom8(&self, a: u32) -> u8 {
        if !self.mars.rv && a < 0x100 {
            if (0x70..=0x73).contains(&a) && self.mars.m68k_hint_vector_written {
                let shift = (3 - (a & 3)) * 8;
                return (self.mars.m68k_hint_vector >> shift) as u8;
            }
            if let Some(g) = self.boot_roms.byo_g.as_deref() {
                return g[a as usize];
            }
        }
        if self.mars.rv {
            self.md.cartridge().map_or(0xFF, |c| c.read_rom8(a))
        } else {
            self.md.cartridge().map_or(0xFF, |c| c.read8(a))
        }
    }

    #[inline]
    fn read_m68k_low_rom16(&self, a: u32) -> u16 {
        let a = a & !1;
        if !self.mars.rv && a < 0x100 {
            if a == 0x70 && self.mars.m68k_hint_vector_written {
                return (self.mars.m68k_hint_vector >> 16) as u16;
            }
            if a == 0x72 && self.mars.m68k_hint_vector_written {
                return (self.mars.m68k_hint_vector & 0xFFFF) as u16;
            }
            if let Some(g) = self.boot_roms.byo_g.as_deref() {
                let off = a as usize;
                return u16::from_be_bytes([g[off], g[off + 1]]);
            }
        }
        if self.mars.rv {
            self.md.cartridge().map_or(0xFFFF, |c| c.read_rom16(a))
        } else {
            self.md.cartridge().map_or(0xFFFF, |c| c.read16(a))
        }
    }

    #[inline]
    fn banked_rom_offset(&self, a: u32) -> u32 {
        (u32::from(self.mars.rom_bank & 0x03) << 20) | (a & 0x000F_FFFF)
    }

    /// 16-bit side-effect-safe source read for 68k → MD VDP DMA, covering `0x000000..=0x3FFFFF`
    /// (`RV` remapped or cart), `0x840000..=0x87FFFF` (32X DRAM), `0x880000..=0x8FFFFF` (512 KiB
    /// fixed ROM), `0x900000..=0x9FFFFF` (1 MiB banked ROM), and `0xE00000..=0xFFFFFF` (68k WRAM).
    #[inline]
    pub fn read_md_vdp_dma_src16(&self, addr: u32) -> u16 {
        let a = addr & 0x00FF_FFFE;
        match a {
            0x00_0000..=0x3F_FFFF => self.read_m68k_low_rom16(a),
            0x84_0000..=0x87_FFFF => {
                if !self.mars.fm {
                    self.vdp32x.read_dram16(a & 0x0001_FFFE)
                } else {
                    0xFFFF
                }
            }
            0x88_0000..=0x8F_FFFF => self
                .md
                .cartridge()
                .map_or(0xFFFF, |c| c.read_rom16(a - 0x88_0000)),
            0x90_0000..=0x9F_FFFF => {
                let off = self.banked_rom_offset(a);
                self.md.cartridge().map_or(0xFFFF, |c| c.read_rom16(off))
            }
            0xE0_0000..=0xFF_FFFF => {
                let off = (a as usize) & (MD_WRAM_BYTES - 2);
                u16::from_be_bytes([self.md.wram[off], self.md.wram[off + 1]])
            }
            0xA0_0000..=0xA0_3FFF => {
                let b = self.md.z80_ram[(a as usize) & (MD_Z80_RAM_BYTES - 1)];
                u16::from_be_bytes([b, b])
            }
            _ => 0xFFFF,
        }
    }

    fn pump_pending_md_vdp_dma(&mut self) {
        if self.md.vdp.pending_68k_dma.is_none() {
            return;
        }
        // Snapshot the small metadata needed for `read_md_vdp_dma_src16` without aliasing `&mut self.md`.
        let rv = self.mars.rv;
        let fm = self.mars.fm;
        let rom_bank = self.mars.rom_bank;
        let hint_written = self.mars.m68k_hint_vector_written;
        let hint_vec = self.mars.m68k_hint_vector;
        let byo_g = self.boot_roms.byo_g.as_deref();
        let vdp32x = &self.vdp32x;

        let Some(dma) = self.md.vdp.pending_68k_dma.take() else {
            return;
        };
        let src_hi = dma.src_addr & 0x00FE_0000;
        let mut src_lo = dma.src_addr & 0x0001_FFFE;

        for _ in 0..dma.length_words {
            let a = (src_hi | src_lo) & 0x00FF_FFFE;
            let word = match a {
                0x00_0000..=0x3F_FFFF => {
                    if !rv && a < 0x100 {
                        if a == 0x70 && hint_written {
                            (hint_vec >> 16) as u16
                        } else if a == 0x72 && hint_written {
                            (hint_vec & 0xFFFF) as u16
                        } else if let Some(g) = byo_g {
                            let off = a as usize;
                            u16::from_be_bytes([g[off], g[off + 1]])
                        } else {
                            self.md.cart.as_ref().map_or(0xFFFF, |c| c.read16(a))
                        }
                    } else if rv {
                        self.md.cart.as_ref().map_or(0xFFFF, |c| c.read_rom16(a))
                    } else {
                        self.md.cart.as_ref().map_or(0xFFFF, |c| c.read16(a))
                    }
                }
                0x84_0000..=0x87_FFFF => {
                    if !fm {
                        vdp32x.read_dram16(a & 0x0001_FFFE)
                    } else {
                        0xFFFF
                    }
                }
                0x88_0000..=0x8F_FFFF => self
                    .md
                    .cart
                    .as_ref()
                    .map_or(0xFFFF, |c| c.read_rom16(a - 0x88_0000)),
                0x90_0000..=0x9F_FFFF => {
                    let off = (u32::from(rom_bank & 0x03) << 20) | (a & 0x000F_FFFF);
                    self.md.cart.as_ref().map_or(0xFFFF, |c| c.read_rom16(off))
                }
                0xE0_0000..=0xFF_FFFF => {
                    let off = (a as usize) & (MD_WRAM_BYTES - 2);
                    u16::from_be_bytes([self.md.wram[off], self.md.wram[off + 1]])
                }
                0xA0_0000..=0xA0_3FFF => {
                    let b = self.md.z80_ram[(a as usize) & (MD_Z80_RAM_BYTES - 1)];
                    u16::from_be_bytes([b, b])
                }
                _ => 0xFFFF,
            };
            self.md.vdp.commit_data_word(word);
            src_lo = src_lo.wrapping_add(2) & 0x0001_FFFE;
        }
        self.md.vdp.finish_68k_dma(src_hi | src_lo);

        let per_word = if self.md.vdp.in_vblank || !self.md.vdp.display_enabled() {
            18u32
        } else {
            180u32
        };
        let stall = dma.length_words.saturating_mul(per_word).min(450_000);
        self.md.dma_stall_master_cycles = self.md.dma_stall_master_cycles.saturating_add(stall);
    }

    fn read_m68k_mars16(&self, a: u32) -> u16 {
        match a {
            0xA1_30EC => u16::from_be_bytes(*b"MA"),
            0xA1_30EE => u16::from_be_bytes(*b"RS"),
            0xA1_5100..=0xA1_512F => self.mars.read_m68k16(a - 0xA1_5100),
            0xA1_5130..=0xA1_513F => self.pwm.read_reg16(a - 0xA1_5130),
            0xA1_5180..=0xA1_518F => self.vdp32x.read_reg16(a - 0xA1_5180),
            0xA1_5200..=0xA1_53FF if !self.mars.fm => self.vdp32x.read_cram16(a - 0xA1_5200),
            _ => 0xFFFF,
        }
    }

    fn write_m68k_mars16(&mut self, a: u32, val: u16) {
        match a {
            0xA1_5100..=0xA1_512F => {
                let off = a - 0xA1_5100;
                self.mars.write_m68k16(off, val);
                if (off & 0x3E) == 0x12 {
                    self.dreq_fifo_pushed = true;
                } else if matches!(off & 0x3E, 0x02 | 0x20..=0x2E) {
                    self.sync_event_flagged = true;
                }
            }
            0xA1_5130..=0xA1_513F => {
                self.catch_up_audio();
                self.pwm.write_reg16(a - 0xA1_5130, val);
            }
            0xA1_5180..=0xA1_518F => {
                if !self.mars.fm {
                    self.vdp32x.write_reg16(a - 0xA1_5180, val);
                }
            }
            0xA1_5200..=0xA1_53FF if !self.mars.fm => {
                self.vdp32x.write_cram16(a - 0xA1_5200, val);
            }
            _ => {}
        }
    }

    fn write_m68k_mars8(&mut self, a: u32, val: u8) {
        match a {
            0xA1_5100..=0xA1_512F => {
                let off = a - 0xA1_5100;
                self.mars.write_m68k8(off, val);
                if (off & 0x3E) == 0x12 {
                    self.dreq_fifo_pushed = true;
                } else if matches!(off & 0x3E, 0x02 | 0x20..=0x2E) {
                    self.sync_event_flagged = true;
                }
            }
            0xA1_5130..=0xA1_513F => {
                self.catch_up_audio();
                let aligned = (a - 0xA1_5130) & 0x0E;
                let cur = self.pwm.read_reg16(aligned);
                let next = if (a & 1) == 0 {
                    (u16::from(val) << 8) | (cur & 0x00FF)
                } else {
                    (cur & 0xFF00) | u16::from(val)
                };
                self.pwm.write_reg16(aligned, next);
            }
            0xA1_5180..=0xA1_518F => {
                if !self.mars.fm {
                    self.vdp32x.write_reg8(a - 0xA1_5180, val);
                }
            }
            0xA1_5200..=0xA1_53FF if !self.mars.fm => {
                self.vdp32x.write_cram8(a - 0xA1_5200, val);
            }
            _ => {}
        }
    }

    // ---- SH-2 Physical Bus Helpers (`0x0000_0000..=0x1FFF_FFFF`) ----

    #[inline]
    pub fn sh2_read8(&mut self, phys: u32, is_slave: bool) -> u8 {
        let p = phys & 0x1FFF_FFFF;
        let has_cart = self.md.cartridge().is_some();
        let val = match p {
            0x0000_0000..=0x0000_3FFF => self.boot_roms.read_sh2_rom8(is_slave, p),
            0x0000_4000..=0x0000_402F => {
                let w = self.mars.read_sh2_16(p - 0x4000, is_slave, has_cart);
                if (p & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x0000_4030..=0x0000_403F => {
                let w = self.pwm.read_reg16(p - 0x4030);
                if (p & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x0000_4100..=0x0000_410F => self.vdp32x.read_reg8(p - 0x4100),
            0x0000_4200..=0x0000_43FF => {
                if self.mars.fm {
                    self.vdp32x.read_cram8(p - 0x4200)
                } else {
                    0xFF
                }
            }
            0x0200_0000..=0x023F_FFFF => self
                .md
                .cartridge()
                .map_or(0xFF, |c| c.read_rom8(p & 0x003F_FFFF)),
            0x0400_0000..=0x0403_FFFF => {
                if self.mars.fm {
                    self.vdp32x.read_dram8(p & 0x0001_FFFF)
                } else {
                    0xFF
                }
            }
            0x0600_0000..=0x07FF_FFFF => self.sdram[(p as usize) & (SEGA32X_SDRAM_BYTES - 1)],
            _ => 0xFF,
        };
        if self.md.track_mem_access {
            let cpu_id = if is_slave { 3 } else { 2 };
            self.md
                .step_mem_accesses
                .push((cpu_id, p, u32::from(val), false));
        }
        val
    }

    #[inline]
    pub fn sh2_read16(&mut self, phys: u32, is_slave: bool) -> u16 {
        let p = phys & 0x1FFF_FFFE;
        let has_cart = self.md.cartridge().is_some();
        let val = match p {
            0x0000_0000..=0x0000_3FFF => self.boot_roms.read_sh2_rom16(is_slave, p),
            0x0000_4000..=0x0000_402F => self.mars.read_sh2_16(p - 0x4000, is_slave, has_cart),
            0x0000_4030..=0x0000_403F => self.pwm.read_reg16(p - 0x4030),
            0x0000_4100..=0x0000_410F => self.vdp32x.read_reg16(p - 0x4100),
            0x0000_4200..=0x0000_43FF => {
                if self.mars.fm {
                    self.vdp32x.read_cram16(p - 0x4200)
                } else {
                    0xFFFF
                }
            }
            0x0200_0000..=0x023F_FFFF => self
                .md
                .cartridge()
                .map_or(0xFFFF, |c| c.read_rom16(p & 0x003F_FFFF)),
            0x0400_0000..=0x0403_FFFF => {
                if self.mars.fm {
                    self.vdp32x.read_dram16(p & 0x0001_FFFE)
                } else {
                    0xFFFF
                }
            }
            0x0600_0000..=0x07FF_FFFF => {
                let off = (p as usize) & (SEGA32X_SDRAM_BYTES - 2);
                u16::from_be_bytes([self.sdram[off], self.sdram[off + 1]])
            }
            _ => 0xFFFF,
        };
        if self.md.track_mem_access {
            let cpu_id = if is_slave { 3 } else { 2 };
            self.md
                .step_mem_accesses
                .push((cpu_id, p, u32::from(val), false));
        }
        val
    }

    #[inline]
    pub fn sh2_read32(&mut self, phys: u32, is_slave: bool) -> u32 {
        let p = phys & 0x1FFF_FFFC;
        let val = match p {
            0x0000_0000..=0x0000_3FFF => self.boot_roms.read_sh2_rom32(is_slave, p),
            0x0200_0000..=0x023F_FFFF => self
                .md
                .cartridge()
                .map_or(0xFFFF_FFFF, |c| c.read_rom32(p & 0x003F_FFFF)),
            0x0400_0000..=0x0403_FFFF => {
                if self.mars.fm {
                    self.vdp32x.read_dram32(p & 0x0001_FFFC)
                } else {
                    0xFFFF_FFFF
                }
            }
            0x0600_0000..=0x07FF_FFFF => {
                let off = (p as usize) & (SEGA32X_SDRAM_BYTES - 4);
                u32::from_be_bytes([
                    self.sdram[off],
                    self.sdram[off + 1],
                    self.sdram[off + 2],
                    self.sdram[off + 3],
                ])
            }
            _ => {
                let hi = u32::from(self.sh2_read16(p, is_slave));
                let lo = u32::from(self.sh2_read16(p.wrapping_add(2), is_slave));
                return (hi << 16) | lo;
            }
        };
        if self.md.track_mem_access {
            let cpu_id = if is_slave { 3 } else { 2 };
            self.md.step_mem_accesses.push((cpu_id, p, val, false));
        }
        val
    }

    #[inline]
    pub fn sh2_write8(&mut self, phys: u32, val: u8, is_slave: bool) {
        let p = phys & 0x1FFF_FFFF;
        if self.md.track_mem_access {
            let cpu_id = if is_slave { 3 } else { 2 };
            self.md
                .step_mem_accesses
                .push((cpu_id, p, u32::from(val), true));
        }
        match p {
            0x0000_4000..=0x0000_402F => {
                let off = p - 0x4000;
                self.mars.write_sh2_8(off, val, is_slave);
                if matches!(off & 0x3E, 0x20..=0x2E) {
                    self.sync_event_flagged = true;
                }
            }
            0x0000_4030..=0x0000_403F => {
                self.catch_up_audio();
                let aligned = (p - 0x4030) & 0x0E;
                let cur = self.pwm.read_reg16(aligned);
                let next = if (p & 1) == 0 {
                    (u16::from(val) << 8) | (cur & 0x00FF)
                } else {
                    (cur & 0xFF00) | u16::from(val)
                };
                self.pwm.write_reg16(aligned, next);
            }
            0x0000_4100..=0x0000_410F => {
                if self.mars.fm {
                    self.vdp32x.write_reg8(p - 0x4100, val);
                }
            }
            0x0000_4200..=0x0000_43FF => {
                if self.mars.fm {
                    self.vdp32x.write_cram8(p - 0x4200, val);
                }
            }
            0x0400_0000..=0x0401_FFFF => {
                if self.mars.fm {
                    self.vdp32x.write_dram8(p & 0x0001_FFFF, val);
                }
            }
            0x0402_0000..=0x0403_FFFF => {
                if self.mars.fm {
                    self.vdp32x.write_overwrite8(p & 0x0001_FFFF, val);
                }
            }
            0x0600_0000..=0x07FF_FFFF => {
                let off = (p as usize) & (SEGA32X_SDRAM_BYTES - 1);
                self.sdram[off] = val;
                self.mark_sdram_dirty(off);
            }
            _ => {}
        }
    }

    #[inline]
    pub fn sh2_write16(&mut self, phys: u32, val: u16, is_slave: bool) {
        let p = phys & 0x1FFF_FFFE;
        if self.md.track_mem_access {
            let cpu_id = if is_slave { 3 } else { 2 };
            self.md
                .step_mem_accesses
                .push((cpu_id, p, u32::from(val), true));
        }
        match p {
            0x0000_4000..=0x0000_402F => {
                let off = p - 0x4000;
                self.mars.write_sh2_16(off, val, is_slave);
                if matches!(off & 0x3E, 0x20..=0x2E) {
                    self.sync_event_flagged = true;
                }
            }
            0x0000_4030..=0x0000_403F => {
                self.catch_up_audio();
                self.pwm.write_reg16(p - 0x4030, val);
            }
            0x0000_4100..=0x0000_410F => {
                if self.mars.fm {
                    self.vdp32x.write_reg16(p - 0x4100, val);
                }
            }
            0x0000_4200..=0x0000_43FF => {
                if self.mars.fm {
                    self.vdp32x.write_cram16(p - 0x4200, val);
                }
            }
            0x0400_0000..=0x0401_FFFF => {
                if self.mars.fm {
                    self.vdp32x.write_dram16(p & 0x0001_FFFE, val);
                }
            }
            0x0402_0000..=0x0403_FFFF => {
                if self.mars.fm {
                    self.vdp32x.write_overwrite16(p & 0x0001_FFFE, val);
                }
            }
            0x0600_0000..=0x07FF_FFFF => {
                let off = (p as usize) & (SEGA32X_SDRAM_BYTES - 2);
                let [hi, lo] = val.to_be_bytes();
                self.sdram[off] = hi;
                self.sdram[off + 1] = lo;
                self.mark_sdram_dirty(off);
            }
            _ => {}
        }
    }

    #[inline]
    pub fn sh2_write32(&mut self, phys: u32, val: u32, is_slave: bool) {
        let p = phys & 0x1FFF_FFFC;
        if self.md.track_mem_access {
            let cpu_id = if is_slave { 3 } else { 2 };
            self.md.step_mem_accesses.push((cpu_id, p, val, true));
        }
        match p {
            0x0400_0000..=0x0401_FFFF => {
                if self.mars.fm {
                    self.vdp32x.write_dram32(p & 0x0001_FFFC, val);
                }
            }
            0x0402_0000..=0x0403_FFFF => {
                if self.mars.fm {
                    self.vdp32x.write_overwrite32(p & 0x0001_FFFC, val);
                }
            }
            0x0600_0000..=0x07FF_FFFF => {
                let off = (p as usize) & (SEGA32X_SDRAM_BYTES - 4);
                self.sdram[off..off + 4].copy_from_slice(&val.to_be_bytes());
                self.mark_sdram_dirty(off);
            }
            _ => {
                self.sh2_write16(p, (val >> 16) as u16, is_slave);
                self.sh2_write16(p.wrapping_add(2), val as u16, is_slave);
            }
        }
    }

    /// Side-effect-free 8-bit SH-2 physical peek for debugger memory inspection.
    pub fn sh2_peek8(&self, phys: u32, is_slave: bool) -> u8 {
        let p = phys & 0x1FFF_FFFF;
        let has_cart = self.md.cartridge().is_some();
        match p {
            0x0000_0000..=0x0000_3FFF => self.boot_roms.read_sh2_rom8(is_slave, p),
            0x0000_4000..=0x0000_402F => {
                let w = self.mars.peek_sh2_16(p - 0x4000, is_slave, has_cart);
                if (p & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x0000_4030..=0x0000_403F => {
                let w = self.pwm.read_reg16(p - 0x4030);
                if (p & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x0000_4100..=0x0000_410F => self.vdp32x.read_reg8(p - 0x4100),
            0x0000_4200..=0x0000_43FF => self.vdp32x.read_cram8(p - 0x4200),
            0x0200_0000..=0x023F_FFFF => self
                .md
                .cartridge()
                .map_or(0xFF, |c| c.read_rom8(p & 0x003F_FFFF)),
            0x0400_0000..=0x0403_FFFF => self.vdp32x.read_dram8(p & 0x0001_FFFF),
            0x0600_0000..=0x07FF_FFFF => self.sdram[(p as usize) & (SEGA32X_SDRAM_BYTES - 1)],
            _ => 0xFF,
        }
    }

    /// Side-effect-free 16-bit Big-Endian SH-2 instruction fetch.
    #[inline]
    pub fn sh2_read_code16(&self, phys: u32, is_slave: bool) -> u16 {
        let p = phys & 0x1FFF_FFFE;
        match p {
            0x0000_0000..=0x0000_3FFF => self.boot_roms.read_sh2_rom16(is_slave, p),
            0x0200_0000..=0x023F_FFFF => self
                .md
                .cartridge()
                .map_or(0x0009, |c| c.read_rom16(p & 0x003F_FFFF)),
            0x0600_0000..=0x07FF_FFFF => {
                let off = (p as usize) & (SEGA32X_SDRAM_BYTES - 2);
                u16::from_be_bytes([self.sdram[off], self.sdram[off + 1]])
            }
            0x0400_0000..=0x0403_FFFF => self.vdp32x.read_dram16(p & 0x0001_FFFE),
            _ => 0x0009,
        }
    }

    /// Returns a reference to the mounted cartridge (if any).
    #[inline]
    pub const fn cartridge(&self) -> Option<&MdCartridge> {
        self.md.cartridge()
    }
}

// ============================================================================
// Motorola 68000 Bus Implementation (`BusM68k` directly on `Sega32xBus`)
// ============================================================================

impl BusM68k for Sega32xBus {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let val = match a {
            0x00_0000..=0x3F_FFFF => self.read_m68k_low_rom8(a),
            0x84_0000..=0x87_FFFF => {
                if !self.mars.fm {
                    self.vdp32x.read_dram8(a & 0x0001_FFFF)
                } else {
                    0xFF
                }
            }
            0x88_0000..=0x8F_FFFF => self
                .md
                .cartridge()
                .map_or(0xFF, |c| c.read_rom8(a - 0x88_0000)),
            0x90_0000..=0x9F_FFFF => {
                let off = self.banked_rom_offset(a);
                self.md.cartridge().map_or(0xFF, |c| c.read_rom8(off))
            }
            0xA1_30EC..=0xA1_30EF => b"MARS"[(a - 0xA1_30EC) as usize],
            0xA1_5100..=0xA1_53FF => {
                let w = self.read_m68k_mars16(a & !1);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            _ => return self.md.read_m68k_8(a),
        };
        if self.md.track_mem_access {
            self.md
                .step_mem_accesses
                .push((0, a, u32::from(val), false));
        }
        val
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & 0x00FF_FFFE;
        let val = match a {
            0x00_0000..=0x3F_FFFF => self.read_m68k_low_rom16(a),
            0x84_0000..=0x87_FFFF => {
                if !self.mars.fm {
                    self.vdp32x.read_dram16(a & 0x0001_FFFE)
                } else {
                    0xFFFF
                }
            }
            0x88_0000..=0x8F_FFFF => self
                .md
                .cartridge()
                .map_or(0xFFFF, |c| c.read_rom16(a - 0x88_0000)),
            0x90_0000..=0x9F_FFFF => {
                let off = self.banked_rom_offset(a);
                self.md.cartridge().map_or(0xFFFF, |c| c.read_rom16(off))
            }
            0xA1_30EC..=0xA1_30EF => self.read_m68k_mars16(a),
            0xA1_5100..=0xA1_53FF => self.read_m68k_mars16(a),
            _ => return self.md.read_m68k_16(a),
        };
        if self.md.track_mem_access {
            self.md
                .step_mem_accesses
                .push((0, a, u32::from(val), false));
        }
        val
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        match a {
            0x00_0070..=0x00_0073 if !self.mars.rv => {
                if self.md.track_mem_access {
                    self.md.step_mem_accesses.push((0, a, u32::from(val), true));
                }
                let shift = (3 - (a & 3)) * 8;
                self.mars.m68k_hint_vector =
                    (self.mars.m68k_hint_vector & !(0xFF << shift)) | (u32::from(val) << shift);
                self.mars.m68k_hint_vector_written = true;
            }
            0x84_0000..=0x85_FFFF => {
                if self.md.track_mem_access {
                    self.md.step_mem_accesses.push((0, a, u32::from(val), true));
                }
                if !self.mars.fm {
                    self.vdp32x.write_dram8(a & 0x0001_FFFF, val);
                }
            }
            0x86_0000..=0x87_FFFF => {
                if self.md.track_mem_access {
                    self.md.step_mem_accesses.push((0, a, u32::from(val), true));
                }
                if !self.mars.fm {
                    self.vdp32x.write_overwrite8(a & 0x0001_FFFF, val);
                }
            }
            0xA0_0000..=0xA0_3FFF => {
                self.z80_dirty_pages |= 1u8 << (((a as usize) & (MD_Z80_RAM_BYTES - 1)) >> 12);
                self.md.write_m68k_8(a, val);
            }
            0xA1_5100..=0xA1_53FF => {
                if self.md.track_mem_access {
                    self.md.step_mem_accesses.push((0, a, u32::from(val), true));
                }
                self.write_m68k_mars8(a, val);
            }
            _ if MdBus::is_vdp_addr(a) => {
                if self.md.track_mem_access {
                    self.md.step_mem_accesses.push((0, a, u32::from(val), true));
                }
                let (pl, pr) = self.pwm.current_stereo_f32();
                self.md.audio.set_external_stereo_f32(pl, pr);
                self.md.write_vdp8_deferred_dma(a, val);
                self.pump_pending_md_vdp_dma();
            }
            _ => {
                let (pl, pr) = self.pwm.current_stereo_f32();
                self.md.audio.set_external_stereo_f32(pl, pr);
                self.md.write_m68k_8(a, val);
            }
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        let a = addr & 0x00FF_FFFE;
        match a {
            0x00_0070 if !self.mars.rv => {
                if self.md.track_mem_access {
                    self.md.step_mem_accesses.push((0, a, u32::from(val), true));
                }
                self.mars.m68k_hint_vector =
                    (self.mars.m68k_hint_vector & 0x0000_FFFF) | (u32::from(val) << 16);
                self.mars.m68k_hint_vector_written = true;
            }
            0x00_0072 if !self.mars.rv => {
                if self.md.track_mem_access {
                    self.md.step_mem_accesses.push((0, a, u32::from(val), true));
                }
                self.mars.m68k_hint_vector =
                    (self.mars.m68k_hint_vector & 0xFFFF_0000) | u32::from(val);
                self.mars.m68k_hint_vector_written = true;
            }
            0x84_0000..=0x85_FFFF => {
                if self.md.track_mem_access {
                    self.md.step_mem_accesses.push((0, a, u32::from(val), true));
                }
                if !self.mars.fm {
                    self.vdp32x.write_dram16(a & 0x0001_FFFE, val);
                }
            }
            0x86_0000..=0x87_FFFF => {
                if self.md.track_mem_access {
                    self.md.step_mem_accesses.push((0, a, u32::from(val), true));
                }
                if !self.mars.fm {
                    self.vdp32x.write_overwrite16(a & 0x0001_FFFE, val);
                }
            }
            0xA0_0000..=0xA0_3FFF => {
                self.z80_dirty_pages |= 1u8 << (((a as usize) & (MD_Z80_RAM_BYTES - 1)) >> 12);
                self.md.write_m68k_16(a, val);
            }
            0xA1_5100..=0xA1_53FF => {
                if self.md.track_mem_access {
                    self.md.step_mem_accesses.push((0, a, u32::from(val), true));
                }
                self.write_m68k_mars16(a, val);
            }
            _ if MdBus::is_vdp_addr(a) => {
                if self.md.track_mem_access {
                    self.md.step_mem_accesses.push((0, a, u32::from(val), true));
                }
                let (pl, pr) = self.pwm.current_stereo_f32();
                self.md.audio.set_external_stereo_f32(pl, pr);
                self.md.write_vdp16_deferred_dma(a, val);
                self.pump_pending_md_vdp_dma();
            }
            _ => {
                let (pl, pr) = self.pwm.current_stereo_f32();
                self.md.audio.set_external_stereo_f32(pl, pr);
                self.md.write_m68k_16(a, val);
            }
        }
    }

    fn peek8(&self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        match a {
            0x00_0000..=0x3F_FFFF => self.read_m68k_low_rom8(a),
            0x84_0000..=0x87_FFFF => self.vdp32x.read_dram8(a & 0x0001_FFFF),
            0x88_0000..=0x8F_FFFF => self
                .md
                .cartridge()
                .map_or(0xFF, |c| c.read_rom8(a - 0x88_0000)),
            0x90_0000..=0x9F_FFFF => {
                let off = self.banked_rom_offset(a);
                self.md.cartridge().map_or(0xFF, |c| c.read_rom8(off))
            }
            0xA1_30EC..=0xA1_30EF => b"MARS"[(a - 0xA1_30EC) as usize],
            0xA1_5100..=0xA1_53FF => {
                let w = self.read_m68k_mars16(a & !1);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            _ => self.md.peek_m68k_8(a),
        }
    }

    #[inline]
    fn irq_level(&self) -> u8 {
        self.md.irq_level()
    }

    #[inline]
    fn ack_irq(&mut self, level: u8) -> Option<u8> {
        self.md.ack_irq(level)
    }

    /// Mega Drive / 32X hardware `TAS` quirk: bus-lock write-back suppressed for 68k memory `TAS`.
    #[inline]
    fn tas_allows_write(&self) -> bool {
        false
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.md.dma_stall_master_cycles > 0 || self.dreq_fifo_pushed || self.sync_event_flagged
    }

    #[inline]
    fn on_cycles(&mut self, cycles: u32) {
        let master = cycles.saturating_mul(MD_M68K_CLOCK_DIV);
        self.md.line_master_offset = self.md.line_master_offset.saturating_add(master);
        self.md.vdp.line_master_pos = self.md.line_master_offset.min(3419) as u16;
    }
}

// ============================================================================
// Zilog Z80 Bus Views (`Sega32xZ80BusView` + `Sega32xZ80PeekBus`)
// ============================================================================

/// Zero-cost mutable borrow view adapting [`Sega32xBus`] to [`BusZ80`].
pub struct Sega32xZ80BusView<'a> {
    pub bus: &'a mut Sega32xBus,
}

impl BusZ80 for Sega32xZ80BusView<'_> {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        let (pl, pr) = self.bus.pwm.current_stereo_f32();
        self.bus.md.audio.set_external_stereo_f32(pl, pr);
        let val = if let Some(local) = self.bus.md.read_z80_local(addr) {
            local
        } else {
            let m68k_addr = self.bus.md.z80_banked_68k_addr(addr);
            if (0xA0_0000..=0xA0_FFFF).contains(&m68k_addr) {
                0xFF
            } else {
                <Sega32xBus as BusM68k>::read8(self.bus, m68k_addr)
            }
        };
        if self.bus.md.track_mem_access {
            self.bus
                .md
                .step_mem_accesses
                .push((1, u32::from(addr), u32::from(val), false));
        }
        val
    }

    #[inline]
    fn write_mem(&mut self, addr: u16, val: u8) {
        if self.bus.md.track_mem_access {
            self.bus
                .md
                .step_mem_accesses
                .push((1, u32::from(addr), u32::from(val), true));
        }
        if addr <= 0x3FFF {
            self.bus.z80_dirty_pages |= 1u8 << ((usize::from(addr) & (MD_Z80_RAM_BYTES - 1)) >> 12);
        }
        let (pl, pr) = self.bus.pwm.current_stereo_f32();
        self.bus.md.audio.set_external_stereo_f32(pl, pr);
        if !self.bus.md.write_z80_local(addr, val) {
            let m68k_addr = self.bus.md.z80_banked_68k_addr(addr);
            if !(0xA0_0000..=0xA0_FFFF).contains(&m68k_addr) {
                <Sega32xBus as BusM68k>::write8(self.bus, m68k_addr, val);
            }
        }
    }

    fn peek_mem(&self, addr: u16) -> u8 {
        if let Some(local) = self.bus.md.peek_z80_local(addr) {
            local
        } else {
            let m68k_addr = self.bus.md.z80_banked_68k_addr(addr);
            if (0xA0_0000..=0xA0_FFFF).contains(&m68k_addr) {
                0xFF
            } else {
                <Sega32xBus as BusM68k>::peek8(self.bus, m68k_addr)
            }
        }
    }

    #[inline]
    fn read_io(&mut self, _port: u16) -> u8 {
        0xFF
    }

    #[inline]
    fn write_io(&mut self, _port: u16, _val: u8) {}
}

/// Side-effect-free immutable borrow view for Z80 disassembly in [`crate::debug`].
pub struct Sega32xZ80PeekBus<'a> {
    pub bus: &'a Sega32xBus,
}

impl BusZ80 for Sega32xZ80PeekBus<'_> {
    fn read_mem(&mut self, addr: u16) -> u8 {
        self.peek_mem(addr)
    }

    fn write_mem(&mut self, _addr: u16, _val: u8) {}

    fn peek_mem(&self, addr: u16) -> u8 {
        if let Some(local) = self.bus.md.peek_z80_local(addr) {
            local
        } else {
            let m68k_addr = self.bus.md.z80_banked_68k_addr(addr);
            if (0xA0_0000..=0xA0_FFFF).contains(&m68k_addr) {
                0xFF
            } else {
                <Sega32xBus as BusM68k>::peek8(self.bus, m68k_addr)
            }
        }
    }

    fn read_io(&mut self, _port: u16) -> u8 {
        0xFF
    }

    fn write_io(&mut self, _port: u16, _val: u8) {}
}

// ============================================================================
// Dual Hitachi SH-2 Bus Views (`Sega32xSh2BusView` + `Sega32xSh2PeekBus`)
// ============================================================================

/// Zero-cost mutable borrow view adapting [`Sega32xBus`] to [`Sh2Bus`] for Master (`is_slave = false`)
/// or Slave (`is_slave = true`) SH-2.
pub struct Sega32xSh2BusView<'a> {
    pub bus: &'a mut Sega32xBus,
    pub is_slave: bool,
}

impl Sh2Bus for Sega32xSh2BusView<'_> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        self.bus.sh2_read8(addr, self.is_slave)
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        self.bus.sh2_read16(addr, self.is_slave)
    }

    #[inline]
    fn read32(&mut self, addr: u32) -> u32 {
        self.bus.sh2_read32(addr, self.is_slave)
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        self.bus.sh2_write8(addr, val, self.is_slave);
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        self.bus.sh2_write16(addr, val, self.is_slave);
    }

    #[inline]
    fn write32(&mut self, addr: u32, val: u32) {
        self.bus.sh2_write32(addr, val, self.is_slave);
    }

    #[inline]
    fn read_code16(&self, addr: u32) -> u16 {
        self.bus.sh2_read_code16(addr, self.is_slave)
    }

    #[inline]
    fn external_irq(&self) -> Option<(u8, Option<u8>)> {
        self.bus.mars.sh2_external_irq(self.is_slave)
    }

    #[inline]
    fn dreq_asserted(&self, ch: u8) -> bool {
        match ch {
            0 => self.bus.mars.dreq0_asserted(),
            1 => self.bus.pwm.dreq1_asserted(),
            _ => false,
        }
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.bus.sh2_yield_requested || self.bus.sync_event_flagged
    }
}

/// Side-effect-free immutable borrow view for Master/Slave SH-2 disassembly in [`crate::debug`].
pub struct Sega32xSh2PeekBus<'a> {
    pub bus: &'a Sega32xBus,
    pub is_slave: bool,
}

impl Sh2Bus for Sega32xSh2PeekBus<'_> {
    fn read8(&mut self, addr: u32) -> u8 {
        self.bus.sh2_peek8(addr, self.is_slave)
    }

    fn read16(&mut self, addr: u32) -> u16 {
        self.bus.sh2_read_code16(addr, self.is_slave)
    }

    fn read32(&mut self, addr: u32) -> u32 {
        let hi = u32::from(self.bus.sh2_read_code16(addr, self.is_slave));
        let lo = u32::from(
            self.bus
                .sh2_read_code16(addr.wrapping_add(2), self.is_slave),
        );
        (hi << 16) | lo
    }

    fn write8(&mut self, _addr: u32, _val: u8) {}
    fn write16(&mut self, _addr: u32, _val: u16) {}
    fn write32(&mut self, _addr: u32, _val: u32) {}

    fn read_code16(&self, addr: u32) -> u16 {
        self.bus.sh2_read_code16(addr, self.is_slave)
    }
}
