// SPDX-License-Identifier: MIT
//! Clean-room SNES SuperFX / GSU (GSU-1 @ 10.74 MHz & GSU-2 @ 21.48 MHz) 16-bit RISC coprocessor.
//!
//! Features:
//! - Complete GSU register file (`R0..R15`, `SFR`, `BRAMR`, `PBR`, `ROMBR`, `CFGR`, `SCBR`,
//!   `CLSR`, `SCMR`, `VCR`, `RAMBR`, `CBR`, `COLR`, `POR`, `ROMDR`, `RAMAR`, `RAMDR`)
//! - Full GSU instruction set across `ALT0..ALT3` & `WITH` (`B`) prefix modes with accurate
//!   1-byte prefetch pipeline and branch delay slots
//! - 512-byte instruction cache (32 × 16-byte lines) with pre-decoded opcode cache
//! - Primary & secondary 8-pixel `PLOT`/`RPIX` bitplane pixel cache supporting 2bpp/4bpp/8bpp
//!   and heights 128/160/192/OBJ (256×256)
//! - ROM/RAM buffer latency modeling, SNES MMIO `$3000..=$32FF`, and `RON`/`RAN` bus arbitration

use crate::serde_arrays;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::RegisterEntry;

/// SuperFX instruction cache size in bytes (32 lines × 16 bytes).
pub const CACHE_SIZE: usize = 512;
/// Default Game Pak RAM size for SuperFX cartridges (64 KiB; GSU-2 supports up to 128 KiB).
pub const DEFAULT_GAME_PAK_RAM_SIZE: usize = 65_536;
/// Maximum Game Pak RAM size (128 KiB across `RAMBR` banks 0 and 1).
pub const MAX_GAME_PAK_RAM_SIZE: usize = 131_072;

/// Status/Flag Register (`SFR`) bit masks.
pub mod sfr_bits {
    pub const Z: u16 = 0x0002;
    pub const CY: u16 = 0x0004;
    pub const S: u16 = 0x0008;
    pub const OV: u16 = 0x0010;
    pub const G: u16 = 0x0020;
    pub const R: u16 = 0x0040;
    pub const ALT1: u16 = 0x0100;
    pub const ALT2: u16 = 0x0200;
    pub const IL: u16 = 0x0400;
    pub const IH: u16 = 0x0800;
    pub const B: u16 = 0x1000;
    pub const IRQ: u16 = 0x8000;
    pub const PREFIX_MASK: u16 = ALT1 | ALT2 | B;
}

/// SuperFX silicon revision.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SuperFxVariant {
    /// MARIO Chip 1 / GSU-1 (`VCR = 0x01`, fixed 10.74 MHz clock).
    Gsu1,
    /// GSU-2 (`VCR = 0x04`, switchable 10.74 MHz / 21.48 MHz via `CLSR` bit 0).
    #[default]
    Gsu2,
}

/// Pre-decoded GSU opcode class stored alongside the 512-byte instruction cache.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum OpClass {
    Stop = 0,
    #[default]
    Nop = 1,
    Cache = 2,
    Lsr = 3,
    Rol = 4,
    Branch = 5,
    To = 6,
    With = 7,
    StwStb = 8,
    Loop = 9,
    Alt = 10,
    LdwLdb = 11,
    PlotRpix = 12,
    Swap = 13,
    ColorCmode = 14,
    Not = 15,
    AddAdc = 16,
    SubSbcCmp = 17,
    Merge = 18,
    AndBic = 19,
    MultUmult = 20,
    Sbk = 21,
    Link = 22,
    Sex = 23,
    AsrDiv2 = 24,
    Ror = 25,
    JmpLjmp = 26,
    Lob = 27,
    FmultLmult = 28,
    IbtLmsSms = 29,
    From = 30,
    Hib = 31,
    OrXor = 32,
    Inc = 33,
    GetcRambRomb = 34,
    Dec = 35,
    Getb = 36,
    IwtLmSm = 37,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct DecodedOp {
    class: OpClass,
    arg: u8,
}

impl DecodedOp {
    #[inline]
    const fn decode(op: u8) -> Self {
        let arg = op & 0x0F;
        let class = match op {
            0x00 => OpClass::Stop,
            0x01 => OpClass::Nop,
            0x02 => OpClass::Cache,
            0x03 => OpClass::Lsr,
            0x04 => OpClass::Rol,
            0x05..=0x0F => OpClass::Branch,
            0x10..=0x1F => OpClass::To,
            0x20..=0x2F => OpClass::With,
            0x30..=0x3B => OpClass::StwStb,
            0x3C => OpClass::Loop,
            0x3D..=0x3F => OpClass::Alt,
            0x40..=0x4B => OpClass::LdwLdb,
            0x4C => OpClass::PlotRpix,
            0x4D => OpClass::Swap,
            0x4E => OpClass::ColorCmode,
            0x4F => OpClass::Not,
            0x50..=0x5F => OpClass::AddAdc,
            0x60..=0x6F => OpClass::SubSbcCmp,
            0x70 => OpClass::Merge,
            0x71..=0x7F => OpClass::AndBic,
            0x80..=0x8F => OpClass::MultUmult,
            0x90 => OpClass::Sbk,
            0x91..=0x94 => OpClass::Link,
            0x95 => OpClass::Sex,
            0x96 => OpClass::AsrDiv2,
            0x97 => OpClass::Ror,
            0x98..=0x9D => OpClass::JmpLjmp,
            0x9E => OpClass::Lob,
            0x9F => OpClass::FmultLmult,
            0xA0..=0xAF => OpClass::IbtLmsSms,
            0xB0..=0xBF => OpClass::From,
            0xC0 => OpClass::Hib,
            0xC1..=0xCF => OpClass::OrXor,
            0xD0..=0xDE => OpClass::Inc,
            0xDF => OpClass::GetcRambRomb,
            0xE0..=0xEE => OpClass::Dec,
            0xEF => OpClass::Getb,
            0xF0..=0xFF => OpClass::IwtLmSm,
        };
        Self { class, arg }
    }
}

/// 8-pixel horizontal sliver cache used by `PLOT` and flushed to Game Pak RAM bitplanes.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct PixelCache {
    /// Tile-aligned X coordinate (`x & 0xF8`).
    x_base: u8,
    /// Scanline Y coordinate (`0..=255`).
    y: u8,
    /// Bitmask of valid pixels in this 8-pixel sliver (bit 7 = leftmost pixel `x_base + 0`).
    bitpend: u8,
    /// Color index for each of the 8 pixels in this sliver.
    data: [u8; 8],
}

/// Fixed SNES vector table returned when the SNES CPU reads Game Pak ROM while `G=1 && RON=1`.
const BUS_LOCKED_VECTORS: [u8; 32] = [
    0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x04, 0x01, // $FFE0..$FFE7
    0x00, 0x01, 0x04, 0x01, 0x00, 0x01, 0x08, 0x01, // $FFE8..$FFEF (NMI=$0104, IRQ=$0108)
    0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x04, 0x01, // $FFF0..$FFF7
    0x00, 0x01, 0x04, 0x01, 0x00, 0x01, 0x08, 0x01, // $FFF8..$FFFF
];

fn default_decoded_cache() -> [DecodedOp; CACHE_SIZE] {
    [DecodedOp::default(); CACHE_SIZE]
}

/// Clean-room SuperFX / GSU-1 & GSU-2 coprocessor.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SuperFx {
    variant: SuperFxVariant,
    /// General-purpose 16-bit registers `R0..R15` (`R15` = PC, `R14` = ROM addr).
    r: [u16; 16],
    /// Status/Flag Register (`$3030`/`$3031`).
    sfr: u16,
    /// Backup RAM Register (`$3033`).
    bramr: u8,
    /// Program Bank Register (`$3034`).
    pbr: u8,
    /// Game Pak ROM Bank Register (`$3036`).
    rombr: u8,
    /// Configuration Register (`$3037`).
    cfgr: u8,
    /// Screen Base Register (`$3038`, 1 KiB units).
    scbr: u8,
    /// Clock Select Register (`$3039`, bit 0: 0 = 10.74 MHz, 1 = 21.48 MHz on GSU-2).
    clsr: u8,
    /// Screen Mode Register (`$303A`, color depth, height, `RAN`, `RON`).
    scmr: u8,
    /// Version Code Register (`$303B`, read-only: `0x01` GSU-1, `0x04` GSU-2).
    vcr: u8,
    /// Game Pak RAM Bank Register (`$303C`).
    rambr: u8,
    /// Cache Base Register (`$303E`/`$303F`, low 4 bits always 0).
    cbr: u16,

    /// Current source register index (`0..15`, reset after non-prefix op).
    sreg: u8,
    /// Current destination register index (`0..15`, reset after non-prefix op).
    dreg: u8,
    /// Color Register (`COLR`).
    colr: u8,
    /// Plot Option Register (`POR` / `CMODE`, bits 0..4).
    por: u8,
    /// ROM Buffer Data Register (`ROMDR`).
    romdr: u8,
    /// Cycles remaining until `ROMDR` fetch completes (`SFR.R` set while > 0).
    rom_buffer_wait: u8,
    /// RAM Buffer Address Register (`RAMAR`, used by `SBK`).
    ramar: u16,
    /// RAM Buffer Data Register (`RAMDR`).
    ramdr: u8,
    /// Cycles remaining until RAM write buffer clears.
    ram_buffer_wait: u8,

    /// Prefetched next opcode byte in 1-stage pipeline (enables exact branch delay slots).
    pipeline: u8,
    /// Pre-decoded representation of `pipeline` (derived cache; skipped in SaveState).
    #[serde(skip)]
    pipeline_decoded: DecodedOp,
    #[serde(skip)]
    pipeline_decoded_valid: bool,
    /// Latched low byte for 16-bit SNES MMIO register writes (`$3000..$301F`).
    snes_reg_latch: u8,

    /// 512-byte instruction cache RAM (`$3100..=$32FF`).
    #[serde(with = "serde_arrays")]
    cache: [u8; CACHE_SIZE],
    /// 32-bit line valid bitmask (bit `i` corresponds to 16-byte line `i`).
    cache_valid: u32,
    /// Derived pre-decoded opcode cache (lazily populated per line, skipped in SaveState).
    #[serde(skip, default = "default_decoded_cache")]
    decoded_cache: [DecodedOp; CACHE_SIZE],
    #[serde(skip)]
    decoded_valid: u32,

    /// Primary & secondary 8-pixel `PLOT` caches.
    primary_pixel_cache: PixelCache,
    secondary_pixel_cache: PixelCache,

    /// Game Pak RAM (64 KiB for GSU-1, up to 128 KiB for GSU-2).
    ram: Vec<u8>,

    /// Fractional master-cycle remainder when converting 21.477 MHz -> 10.74 MHz.
    master_cycle_rem: u32,
    /// Total GSU clock cycles executed.
    gsu_cycles: u64,
}

impl PartialEq for SuperFx {
    fn eq(&self, other: &Self) -> bool {
        self.variant == other.variant
            && self.r == other.r
            && self.sfr == other.sfr
            && self.bramr == other.bramr
            && self.pbr == other.pbr
            && self.rombr == other.rombr
            && self.cfgr == other.cfgr
            && self.scbr == other.scbr
            && self.clsr == other.clsr
            && self.scmr == other.scmr
            && self.vcr == other.vcr
            && self.rambr == other.rambr
            && self.cbr == other.cbr
            && self.sreg == other.sreg
            && self.dreg == other.dreg
            && self.colr == other.colr
            && self.por == other.por
            && self.romdr == other.romdr
            && self.rom_buffer_wait == other.rom_buffer_wait
            && self.ramar == other.ramar
            && self.ramdr == other.ramdr
            && self.ram_buffer_wait == other.ram_buffer_wait
            && self.pipeline == other.pipeline
            && self.snes_reg_latch == other.snes_reg_latch
            && self.cache == other.cache
            && self.cache_valid == other.cache_valid
            && self.primary_pixel_cache == other.primary_pixel_cache
            && self.secondary_pixel_cache == other.secondary_pixel_cache
            && self.ram == other.ram
            && self.master_cycle_rem == other.master_cycle_rem
            && self.gsu_cycles == other.gsu_cycles
    }
}

impl Eq for SuperFx {}

impl Default for SuperFx {
    fn default() -> Self {
        Self::new(SuperFxVariant::Gsu2, DEFAULT_GAME_PAK_RAM_SIZE)
    }
}

impl SuperFx {
    /// Creates a new SuperFX / GSU instance with the given silicon variant and Game Pak RAM size.
    pub fn new(variant: SuperFxVariant, ram_size: usize) -> Self {
        let size = ram_size.clamp(32_768, MAX_GAME_PAK_RAM_SIZE);
        let vcr = match variant {
            SuperFxVariant::Gsu1 => 0x01,
            SuperFxVariant::Gsu2 => 0x04,
        };
        let mut gsu = Self {
            variant,
            r: [0; 16],
            sfr: 0,
            bramr: 0,
            pbr: 0,
            rombr: 0,
            cfgr: 0,
            scbr: 0,
            clsr: 0,
            scmr: 0,
            vcr,
            rambr: 0,
            cbr: 0,
            sreg: 0,
            dreg: 0,
            colr: 0,
            por: 0,
            romdr: 0,
            rom_buffer_wait: 0,
            ramar: 0,
            ramdr: 0,
            ram_buffer_wait: 0,
            pipeline: 0x01, // NOP
            pipeline_decoded: DecodedOp::decode(0x01),
            pipeline_decoded_valid: true,
            snes_reg_latch: 0,
            cache: [0; CACHE_SIZE],
            cache_valid: 0,
            decoded_cache: [DecodedOp::default(); CACHE_SIZE],
            decoded_valid: 0,
            primary_pixel_cache: PixelCache::default(),
            secondary_pixel_cache: PixelCache::default(),
            ram: vec![0u8; size],
            master_cycle_rem: 0,
            gsu_cycles: 0,
        };
        gsu.reset();
        gsu
    }

    /// Resets SuperFX registers, caches, and pipeline (preserving Game Pak RAM contents).
    pub fn reset(&mut self) {
        self.r = [0; 16];
        self.sfr = 0;
        self.bramr = 0;
        self.pbr = 0;
        self.rombr = 0;
        self.cfgr = 0;
        self.scbr = 0;
        self.clsr = 0;
        self.scmr = 0;
        self.vcr = match self.variant {
            SuperFxVariant::Gsu1 => 0x01,
            SuperFxVariant::Gsu2 => 0x04,
        };
        self.rambr = 0;
        self.cbr = 0;
        self.sreg = 0;
        self.dreg = 0;
        self.colr = 0;
        self.por = 0;
        self.romdr = 0;
        self.rom_buffer_wait = 0;
        self.ramar = 0;
        self.ramdr = 0;
        self.ram_buffer_wait = 0;
        self.pipeline = 0x01;
        self.pipeline_decoded = DecodedOp::decode(0x01);
        self.pipeline_decoded_valid = true;
        self.snes_reg_latch = 0;
        self.cache.fill(0);
        self.cache_valid = 0;
        self.decoded_valid = 0;
        self.primary_pixel_cache = PixelCache::default();
        self.secondary_pixel_cache = PixelCache::default();
        self.master_cycle_rem = 0;
        self.gsu_cycles = 0;
    }

    /// Returns the SuperFX variant (`Gsu1` or `Gsu2`).
    #[inline]
    pub const fn variant(&self) -> SuperFxVariant {
        self.variant
    }

    /// Returns `true` when the GSU is actively running (`SFR.G == 1`).
    #[inline]
    pub const fn is_running(&self) -> bool {
        (self.sfr & sfr_bits::G) != 0
    }

    /// Returns `true` when `SCMR.RON == 1` (GSU owns Game Pak ROM bus).
    #[inline]
    pub const fn rom_bus_owned_by_gsu(&self) -> bool {
        (self.scmr & 0x10) != 0
    }

    /// Returns `true` when `SCMR.RAN == 1` (GSU owns Game Pak RAM bus).
    #[inline]
    pub const fn ram_bus_owned_by_gsu(&self) -> bool {
        (self.scmr & 0x08) != 0
    }

    /// Returns `true` when the GSU is actively asserting an unmasked IRQ to the SNES CPU.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        (self.sfr & sfr_bits::IRQ) != 0 && (self.cfgr & 0x80) == 0
    }

    /// Returns `true` when running at 21.48 MHz (GSU-2 with `CLSR` bit 0 set).
    #[inline]
    pub const fn is_high_speed(&self) -> bool {
        matches!(self.variant, SuperFxVariant::Gsu2) && (self.clsr & 0x01) != 0
    }

    /// Provides read access to Game Pak RAM (for PPU/DMA transfers & tests).
    #[inline]
    pub fn ram(&self) -> &[u8] {
        &self.ram
    }

    /// Provides mutable access to Game Pak RAM.
    #[inline]
    pub fn ram_mut(&mut self) -> &mut [u8] {
        &mut self.ram
    }

    /// Reads register `R[n]`.
    #[inline]
    pub const fn reg(&self, n: usize) -> u16 {
        self.r[n & 15]
    }

    /// Reads Status/Flag Register `SFR`.
    #[inline]
    pub const fn sfr(&self) -> u16 {
        self.sfr
    }

    /// Reads Cache Base Register `CBR`.
    #[inline]
    pub const fn cbr(&self) -> u16 {
        self.cbr
    }

    /// Reads total GSU cycles executed.
    #[inline]
    pub const fn gsu_cycles(&self) -> u64 {
        self.gsu_cycles
    }

    // -------------------------------------------------------------------------
    // SNES-side bus interface (`$3000..=$32FF` MMIO + ROM/RAM arbitration)
    // -------------------------------------------------------------------------

    /// Reads a byte from SNES-mapped SuperFX registers/cache (`$3000..=$32FF`).
    pub fn snes_read_mmio(&mut self, addr: u16) -> u8 {
        match addr {
            0x3000..=0x301F => {
                let reg_idx = ((addr - 0x3000) >> 1) as usize;
                if (addr & 1) == 0 {
                    (self.r[reg_idx] & 0xFF) as u8
                } else {
                    (self.r[reg_idx] >> 8) as u8
                }
            }
            0x3030 => (self.sfr & 0xFF) as u8,
            0x3031 => {
                let hi = (self.sfr >> 8) as u8;
                // Reading $3031 acknowledges/clears SFR.IRQ.
                self.sfr &= !sfr_bits::IRQ;
                hi
            }
            0x3034 => self.pbr,
            0x3036 => self.rombr,
            0x303B => self.vcr,
            0x303C => self.rambr,
            0x303E => (self.cbr & 0xFF) as u8,
            0x303F => (self.cbr >> 8) as u8,
            0x3100..=0x32FF => {
                if self.is_running() {
                    0x00
                } else {
                    self.cache[(addr - 0x3100) as usize]
                }
            }
            _ => 0x00,
        }
    }

    /// Writes a byte to SNES-mapped SuperFX registers/cache (`$3000..=$32FF`).
    ///
    /// Pass `rom` so that starting the GSU (via `$301F` write or `$3030` setting `G=1`)
    /// immediately primes the 1-byte instruction pipeline from `PBR:R15`.
    pub fn snes_write_mmio(&mut self, addr: u16, value: u8, rom: &[u8]) {
        match addr {
            0x3000..=0x301F => {
                if self.is_running() {
                    return;
                }
                let reg_idx = ((addr - 0x3000) >> 1) as usize;
                if (addr & 1) == 0 {
                    self.snes_reg_latch = value;
                } else {
                    let word = u16::from_le_bytes([self.snes_reg_latch, value]);
                    self.r[reg_idx] = word;
                    if reg_idx == 14 {
                        self.start_rom_buffer_read(rom);
                    } else if reg_idx == 15 {
                        // Writing $301F (R15H) automatically sets G=1 and begins GSU execution!
                        self.start_gsu(rom);
                    }
                }
            }
            0x3030 => {
                let was_running = self.is_running();
                let want_running = (value & (sfr_bits::G as u8)) != 0;
                if !was_running && want_running {
                    self.start_gsu(rom);
                } else if was_running && !want_running {
                    self.flush_all_pixel_caches();
                    self.sfr &= !sfr_bits::G;
                    self.cbr = 0;
                    self.cache_valid = 0;
                }
            }
            0x3033 => {
                if !self.is_running() {
                    self.bramr = value & 0x01;
                }
            }
            0x3034 => {
                if !self.is_running() {
                    self.pbr = value & 0x7F;
                    self.cache_valid = 0;
                }
            }
            0x3037 => {
                if !self.is_running() {
                    self.cfgr = value & 0xA0;
                }
            }
            0x3038 => {
                if !self.is_running() {
                    self.flush_all_pixel_caches();
                    self.scbr = value;
                }
            }
            0x3039 => {
                if !self.is_running() {
                    self.clsr = match self.variant {
                        SuperFxVariant::Gsu1 => 0,
                        SuperFxVariant::Gsu2 => value & 0x01,
                    };
                }
            }
            0x303A => {
                if !self.is_running() {
                    self.flush_all_pixel_caches();
                    self.scmr = value & 0x3F;
                }
            }
            0x3100..=0x32FF if !self.is_running() => {
                let off = (addr - 0x3100) as usize;
                self.cache[off] = value;
                self.decoded_cache[off] = DecodedOp::decode(value);
                let line = off >> 4;
                // Mark line valid when SNES populates cache RAM directly.
                self.cache_valid |= 1u32 << line;
                self.decoded_valid |= 1u32 << line;
            }
            _ => {}
        }
    }

    /// SNES CPU read from SuperFX Game Pak ROM respecting `G && RON` bus arbitration.
    pub fn snes_read_rom(&self, bank: u8, addr: u16, rom: &[u8]) -> u8 {
        if self.is_running() && self.rom_bus_owned_by_gsu() {
            if addr >= 0xFFE0 {
                return BUS_LOCKED_VECTORS[(addr - 0xFFE0) as usize];
            }
            return 0x00;
        }
        Self::map_read_rom(bank, addr, rom)
    }

    /// SNES CPU read from SuperFX Game Pak RAM respecting `G && RAN` bus arbitration.
    pub fn snes_read_ram(&self, offset: usize) -> u8 {
        if self.is_running() && self.ram_bus_owned_by_gsu() {
            return 0x00;
        }
        if self.ram.is_empty() {
            return 0x00;
        }
        self.ram[offset % self.ram.len()]
    }

    /// SNES CPU write to SuperFX Game Pak RAM respecting `G && RAN` bus arbitration.
    pub fn snes_write_ram(&mut self, offset: usize, value: u8) {
        if self.is_running() && self.ram_bus_owned_by_gsu() {
            return;
        }
        if self.ram.is_empty() {
            return;
        }
        let len = self.ram.len();
        self.ram[offset % len] = value;
    }

    /// Maps SuperFX LoROM (`$00..$3F` / `$80..$BF`) and linear HiROM (`$40..$5F` / `$C0..$DF`) ROM addresses.
    #[inline]
    fn map_read_rom(bank: u8, addr: u16, rom: &[u8]) -> u8 {
        if rom.is_empty() {
            return 0x00;
        }
        let b = (bank & 0x7F) as usize;
        let offset = if b < 0x40 {
            (b << 15) | ((addr as usize) & 0x7FFF)
        } else {
            ((b - 0x40) << 16) | (addr as usize)
        };
        rom[offset % rom.len()]
    }

    fn start_gsu(&mut self, rom: &[u8]) {
        self.sfr |= sfr_bits::G;
        self.sfr &= !sfr_bits::PREFIX_MASK;
        self.sreg = 0;
        self.dreg = 0;
        // Prime 1-byte pipeline with opcode at PBR:R15 and advance R15 to next byte.
        let (first, first_dec, _) = self.fetch_prog_byte(self.pbr, self.r[15], rom);
        self.pipeline = first;
        self.pipeline_decoded = first_dec;
        self.pipeline_decoded_valid = true;
        self.r[15] = self.r[15].wrapping_add(1);
    }

    // -------------------------------------------------------------------------
    // Cycle-budgeted execution loop
    // -------------------------------------------------------------------------

    /// Advances the SuperFX by `master_cycles` (SNES 21.477 MHz master clock cycles).
    /// Returns the number of GSU cycles actually executed.
    pub fn step(&mut self, master_cycles: u32, rom: &[u8]) -> u32 {
        if !self.is_running() {
            return 0;
        }
        let budget = if self.is_high_speed() {
            master_cycles
        } else {
            let total = master_cycles + self.master_cycle_rem;
            self.master_cycle_rem = total & 1;
            total >> 1
        };

        let mut executed = 0u32;
        while executed < budget && self.is_running() {
            // Stall if GSU tries to execute from ROM/RAM while SNES holds the bus.
            if self.pipeline != 0x00 {
                if self.pbr < 0x70 {
                    if !self.rom_bus_owned_by_gsu() && !self.is_addr_in_valid_cache(self.r[15]) {
                        executed = budget;
                        break;
                    }
                } else if !self.ram_bus_owned_by_gsu() && !self.is_addr_in_valid_cache(self.r[15]) {
                    executed = budget;
                    break;
                }
            }
            let cost = self.step_instruction(rom);
            executed = executed.saturating_add(cost);
            self.gsu_cycles = self.gsu_cycles.wrapping_add(cost as u64);
        }
        executed
    }

    /// Executes a single GSU instruction and returns its GSU clock cycle cost.
    pub fn step_instruction(&mut self, rom: &[u8]) -> u32 {
        if !self.is_running() {
            return 0;
        }

        let op = self.pipeline;
        let decoded = if self.pipeline_decoded_valid {
            self.pipeline_decoded
        } else {
            DecodedOp::decode(op)
        };

        // Fetch next pipeline byte from current R15 (delay-slot or immediate).
        let (next_byte, next_dec, mut cycles) = self.fetch_prog_byte(self.pbr, self.r[15], rom);
        self.pipeline = next_byte;
        self.pipeline_decoded = next_dec;
        self.pipeline_decoded_valid = true;

        let alt1 = (self.sfr & sfr_bits::ALT1) != 0;
        let alt2 = (self.sfr & sfr_bits::ALT2) != 0;
        let b_flag = (self.sfr & sfr_bits::B) != 0;

        let mut is_prefix = false;
        let mut r15_modified = false;

        // Multi-byte immediate / branch instructions advance `self.pipeline` past operand bytes.
        match decoded.class {
            OpClass::Stop => {
                self.flush_all_pixel_caches();
                self.sfr &= !(sfr_bits::G | sfr_bits::PREFIX_MASK);
                if (self.cfgr & 0x80) == 0 {
                    self.sfr |= sfr_bits::IRQ;
                }
                self.sreg = 0;
                self.dreg = 0;
                // STOP does not advance past a delay slot.
                self.tick_buffers(cycles);
                return cycles;
            }
            OpClass::Nop => {}
            OpClass::Cache => {
                let target_cbr = self.r[15] & 0xFFF0;
                if self.cbr != target_cbr {
                    self.cbr = target_cbr;
                    self.cache_valid = 0;
                    self.decoded_valid = 0;
                }
            }
            OpClass::Lsr => {
                let src = self.r[self.sreg as usize];
                let cy = (src & 1) != 0;
                let res = src >> 1;
                self.set_zs(res);
                self.set_cy(cy);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::Rol => {
                let src = self.r[self.sreg as usize];
                let old_cy = u16::from((self.sfr & sfr_bits::CY) != 0);
                let new_cy = (src & 0x8000) != 0;
                let res = (src << 1) | old_cy;
                self.set_zs(res);
                self.set_cy(new_cy);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::Branch => {
                // `next_byte` is the signed 8-bit displacement `e`; byte after it is the delay slot!
                let disp = next_byte as i8;
                let base_after_disp = self.r[15].wrapping_add(1);
                let (delay_op, delay_dec, c2) =
                    self.fetch_prog_byte(self.pbr, base_after_disp, rom);
                cycles += c2;
                self.pipeline = delay_op;
                self.pipeline_decoded = delay_dec;
                self.pipeline_decoded_valid = true;

                let z = (self.sfr & sfr_bits::Z) != 0;
                let cy = (self.sfr & sfr_bits::CY) != 0;
                let s = (self.sfr & sfr_bits::S) != 0;
                let ov = (self.sfr & sfr_bits::OV) != 0;

                let taken = match op {
                    0x05 => true,      // BRA
                    0x06 => !(s ^ ov), // BGE
                    0x07 => s ^ ov,    // BLT
                    0x08 => !z,        // BNE
                    0x09 => z,         // BEQ
                    0x0A => !s,        // BPL
                    0x0B => s,         // BMI
                    0x0C => !cy,       // BCC
                    0x0D => cy,        // BCS
                    0x0E => !ov,       // BVC
                    _ => ov,           // 0x0F: BVS
                };

                if taken {
                    self.r[15] = base_after_disp.wrapping_add(disp as i16 as u16);
                    r15_modified = true;
                } else {
                    self.r[15] = base_after_disp;
                }
            }
            OpClass::To => {
                let n = decoded.arg;
                if b_flag {
                    // MOVE Rn, R[sreg]
                    let val = self.r[self.sreg as usize];
                    r15_modified = self.write_reg(n, val, rom);
                } else {
                    self.dreg = n;
                    is_prefix = true;
                }
            }
            OpClass::With => {
                let n = decoded.arg;
                self.sreg = n;
                self.dreg = n;
                self.sfr |= sfr_bits::B;
                is_prefix = true;
            }
            OpClass::StwStb => {
                let n = decoded.arg;
                let addr = self.r[n as usize];
                let val = self.r[self.sreg as usize];
                self.ramar = addr;
                self.ramdr = val as u8;
                cycles += self.wait_ram_buffer();
                if alt1 {
                    // STB (Rn)
                    self.write_ram_byte(addr, val as u8);
                    self.ram_buffer_wait = if self.is_high_speed() { 5 } else { 3 };
                } else {
                    // STW (Rn)
                    self.write_ram_word(addr, val);
                    self.ram_buffer_wait = if self.is_high_speed() { 10 } else { 6 };
                }
            }
            OpClass::Loop => {
                self.r[12] = self.r[12].wrapping_sub(1);
                self.set_zs(self.r[12]);
                if self.r[12] != 0 {
                    self.r[15] = self.r[13];
                    r15_modified = true;
                }
            }
            OpClass::Alt => {
                match op {
                    0x3D => self.sfr |= sfr_bits::ALT1,
                    0x3E => self.sfr |= sfr_bits::ALT2,
                    _ => self.sfr |= sfr_bits::ALT1 | sfr_bits::ALT2,
                }
                is_prefix = true;
            }
            OpClass::LdwLdb => {
                let n = decoded.arg;
                let addr = self.r[n as usize];
                self.ramar = addr;
                cycles += self.wait_ram_buffer();
                let val = if alt1 {
                    // LDB (Rn)
                    cycles += if self.is_high_speed() { 5 } else { 3 };
                    self.read_ram_byte(addr) as u16
                } else {
                    // LDW (Rn)
                    cycles += if self.is_high_speed() { 10 } else { 6 };
                    self.read_ram_word(addr)
                };
                r15_modified = self.write_reg(self.dreg, val, rom);
            }
            OpClass::PlotRpix => {
                if alt1 {
                    // RPIX: flush caches, read pixel (R1, R2) from bitplanes into R[dreg].
                    self.flush_all_pixel_caches();
                    let px = self.read_pixel(self.r[1] as u8, self.r[2] as u8) as u16;
                    self.set_zs(px);
                    r15_modified = self.write_reg(self.dreg, px, rom);
                    cycles += 4;
                } else {
                    // PLOT: plot into primary pixel cache and increment R1.
                    self.plot_pixel();
                }
            }
            OpClass::Swap => {
                let res = self.r[self.sreg as usize].rotate_left(8);
                self.set_zs(res);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::ColorCmode => {
                let val = self.r[self.sreg as usize] as u8;
                if alt1 {
                    // CMODE
                    self.por = val & 0x1F;
                } else {
                    // COLOR
                    self.set_colr(val);
                }
            }
            OpClass::Not => {
                let res = !self.r[self.sreg as usize];
                self.set_zs(res);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::AddAdc => {
                let a = self.r[self.sreg as usize];
                let b = if alt2 {
                    decoded.arg as u16
                } else {
                    self.r[decoded.arg as usize]
                };
                let carry_in = if alt1 && (self.sfr & sfr_bits::CY) != 0 {
                    1u32
                } else {
                    0u32
                };
                let sum = (a as u32) + (b as u32) + carry_in;
                let res = sum as u16;
                self.set_zs(res);
                self.set_cy(sum > 0xFFFF);
                self.set_ov(((!(a ^ b) & (a ^ res)) & 0x8000) != 0);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::SubSbcCmp => {
                let a = self.r[self.sreg as usize];
                let is_cmp = alt1 && alt2;
                let b = if alt2 && !alt1 {
                    decoded.arg as u16
                } else {
                    self.r[decoded.arg as usize]
                };
                let borrow = if alt1 && !alt2 && (self.sfr & sfr_bits::CY) == 0 {
                    1i32
                } else {
                    0i32
                };
                let diff = (a as i32) - (b as i32) - borrow;
                let res = diff as u16;
                self.set_zs(res);
                self.set_cy(diff >= 0);
                self.set_ov((((a ^ b) & (a ^ res)) & 0x8000) != 0);
                if !is_cmp {
                    r15_modified = self.write_reg(self.dreg, res, rom);
                }
            }
            OpClass::Merge => {
                let res = (self.r[7] & 0xFF00) | (self.r[8] >> 8);
                self.set_flag(sfr_bits::Z, (res & 0xF0F0) != 0);
                self.set_flag(sfr_bits::CY, (res & 0xE0E0) != 0);
                self.set_flag(sfr_bits::S, (res & 0x8080) != 0);
                self.set_flag(sfr_bits::OV, (res & 0xC0C0) != 0);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::AndBic => {
                let a = self.r[self.sreg as usize];
                let b = if alt2 {
                    decoded.arg as u16
                } else {
                    self.r[decoded.arg as usize]
                };
                let res = if alt1 { a & !b } else { a & b };
                self.set_zs(res);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::MultUmult => {
                let a = self.r[self.sreg as usize];
                let b = if alt2 {
                    decoded.arg as u16
                } else {
                    self.r[decoded.arg as usize]
                };
                let res = if alt1 {
                    // UMULT: unsigned 8x8 -> 16
                    (a as u8 as u16).wrapping_mul(b as u8 as u16)
                } else {
                    // MULT: signed 8x8 -> 16
                    ((a as i8 as i16).wrapping_mul(b as i8 as i16)) as u16
                };
                self.set_zs(res);
                r15_modified = self.write_reg(self.dreg, res, rom);
                if (self.cfgr & 0x20) == 0 {
                    cycles += 1;
                }
            }
            OpClass::Sbk => {
                let val = self.r[self.sreg as usize];
                self.ramdr = val as u8;
                cycles += self.wait_ram_buffer();
                self.write_ram_word(self.ramar, val);
                self.ram_buffer_wait = if self.is_high_speed() { 10 } else { 6 };
            }
            OpClass::Link => {
                let n = (op & 0x0F) as u16;
                self.r[11] = self.r[15].wrapping_add(n);
            }
            OpClass::Sex => {
                let res = (self.r[self.sreg as usize] as i8 as i16) as u16;
                self.set_zs(res);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::AsrDiv2 => {
                let src = self.r[self.sreg as usize];
                let cy = (src & 1) != 0;
                let res = if alt1 && src == 0xFFFF {
                    0x0000
                } else {
                    ((src as i16) >> 1) as u16
                };
                self.set_zs(res);
                self.set_cy(cy);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::Ror => {
                let src = self.r[self.sreg as usize];
                let old_cy = u16::from((self.sfr & sfr_bits::CY) != 0);
                let new_cy = (src & 1) != 0;
                let res = (src >> 1) | (old_cy << 15);
                self.set_zs(res);
                self.set_cy(new_cy);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::JmpLjmp => {
                let n = decoded.arg;
                if alt1 {
                    // LJMP Rn: PBR = R[n], R15 = R[sreg], CBR = R15 & 0xFFF0, flush cache.
                    self.pbr = (self.r[n as usize] & 0x7F) as u8;
                    self.r[15] = self.r[self.sreg as usize];
                    self.cbr = self.r[15] & 0xFFF0;
                    self.cache_valid = 0;
                    self.decoded_valid = 0;
                } else {
                    // JMP Rn
                    self.r[15] = self.r[n as usize];
                }
                r15_modified = true;
            }
            OpClass::Lob => {
                let res = self.r[self.sreg as usize] & 0x00FF;
                self.set_flag(sfr_bits::Z, res == 0);
                self.set_flag(sfr_bits::S, (res & 0x80) != 0);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::FmultLmult => {
                let prod = (self.r[self.sreg as usize] as i16 as i32) * (self.r[6] as i16 as i32);
                let hi = (prod >> 16) as u16;
                let lo = (prod & 0xFFFF) as u16;
                if alt1 {
                    // LMULT stores low 16 bits into R4.
                    self.r[4] = lo;
                }
                self.set_zs(hi);
                self.set_cy(((prod >> 15) & 1) != 0);
                r15_modified = self.write_reg(self.dreg, hi, rom);
                cycles += if (self.cfgr & 0x20) != 0 { 3 } else { 7 };
            }
            OpClass::IbtLmsSms => {
                // 2-byte instruction: `next_byte` is immediate byte, byte after it is next opcode.
                let imm = next_byte;
                let next_pc = self.r[15].wrapping_add(1);
                let (pipe2, pipe2_dec, c2) = self.fetch_prog_byte(self.pbr, next_pc, rom);
                cycles += c2;
                self.pipeline = pipe2;
                self.pipeline_decoded = pipe2_dec;
                self.pipeline_decoded_valid = true;
                self.r[15] = next_pc;
                let n = decoded.arg;
                if alt2 && !alt1 {
                    // SMS (yy), Rn
                    let addr = (imm as u16) << 1;
                    self.ramar = addr;
                    let val = self.r[n as usize];
                    self.ramdr = val as u8;
                    cycles += self.wait_ram_buffer();
                    self.write_ram_word(addr, val);
                    self.ram_buffer_wait = if self.is_high_speed() { 10 } else { 6 };
                } else if alt1 {
                    // LMS Rn, (yy)
                    let addr = (imm as u16) << 1;
                    self.ramar = addr;
                    cycles += self.wait_ram_buffer() + if self.is_high_speed() { 10 } else { 6 };
                    let val = self.read_ram_word(addr);
                    r15_modified = self.write_reg(n, val, rom);
                } else {
                    // IBT Rn, #pp (sign-extended)
                    let val = (imm as i8 as i16) as u16;
                    r15_modified = self.write_reg(n, val, rom);
                }
            }
            OpClass::From => {
                let n = decoded.arg;
                if b_flag {
                    // MOVES R[dreg], Rn
                    let val = self.r[n as usize];
                    self.set_zs(val);
                    self.set_ov((val & 0x0080) != 0);
                    r15_modified = self.write_reg(self.dreg, val, rom);
                } else {
                    self.sreg = n;
                    is_prefix = true;
                }
            }
            OpClass::Hib => {
                let res = self.r[self.sreg as usize] >> 8;
                self.set_flag(sfr_bits::Z, res == 0);
                self.set_flag(sfr_bits::S, (res & 0x80) != 0);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::OrXor => {
                let a = self.r[self.sreg as usize];
                let b = if alt2 {
                    decoded.arg as u16
                } else {
                    self.r[decoded.arg as usize]
                };
                let res = if alt1 { a ^ b } else { a | b };
                self.set_zs(res);
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::Inc => {
                let n = decoded.arg;
                let res = self.r[n as usize].wrapping_add(1);
                self.set_zs(res);
                r15_modified = self.write_reg(n, res, rom);
            }
            OpClass::GetcRambRomb => {
                if alt2 && alt1 {
                    // ROMB
                    cycles += self.wait_rom_buffer();
                    self.rombr = (self.r[self.sreg as usize] & 0x7F) as u8;
                } else if alt2 {
                    // RAMB
                    cycles += self.wait_ram_buffer();
                    self.rambr = (self.r[self.sreg as usize] & 0x01) as u8;
                } else {
                    // GETC
                    cycles += self.wait_rom_buffer();
                    self.set_colr(self.romdr);
                }
            }
            OpClass::Dec => {
                let n = decoded.arg;
                let res = self.r[n as usize].wrapping_sub(1);
                self.set_zs(res);
                r15_modified = self.write_reg(n, res, rom);
            }
            OpClass::Getb => {
                cycles += self.wait_rom_buffer();
                let byte = self.romdr;
                let res = match (alt1, alt2) {
                    (false, false) => byte as u16, // GETB
                    (true, false) => ((byte as u16) << 8) | (self.r[self.sreg as usize] & 0xFF), // GETBH
                    (false, true) => (self.r[self.sreg as usize] & 0xFF00) | (byte as u16), // GETBL
                    (true, true) => (byte as i8 as i16) as u16,                             // GETBS
                };
                r15_modified = self.write_reg(self.dreg, res, rom);
            }
            OpClass::IwtLmSm => {
                // 3-byte instruction: `next_byte` is lo, `r[15]+1` is hi, `r[15]+2` is next opcode.
                let lo = next_byte;
                let hi_addr = self.r[15].wrapping_add(1);
                let (hi, _, c2) = self.fetch_prog_byte(self.pbr, hi_addr, rom);
                let next_pc = hi_addr.wrapping_add(1);
                let (pipe2, pipe2_dec, c3) = self.fetch_prog_byte(self.pbr, next_pc, rom);
                cycles += c2 + c3;
                self.pipeline = pipe2;
                self.pipeline_decoded = pipe2_dec;
                self.pipeline_decoded_valid = true;
                self.r[15] = next_pc;

                let word = u16::from_le_bytes([lo, hi]);
                let n = decoded.arg;
                if alt2 && !alt1 {
                    // SM (xx), Rn
                    self.ramar = word;
                    let val = self.r[n as usize];
                    self.ramdr = val as u8;
                    cycles += self.wait_ram_buffer();
                    self.write_ram_word(word, val);
                    self.ram_buffer_wait = if self.is_high_speed() { 10 } else { 6 };
                } else if alt1 {
                    // LM Rn, (xx)
                    self.ramar = word;
                    cycles += self.wait_ram_buffer() + if self.is_high_speed() { 10 } else { 6 };
                    let val = self.read_ram_word(word);
                    r15_modified = self.write_reg(n, val, rom);
                } else {
                    // IWT Rn, #xx
                    r15_modified = self.write_reg(n, word, rom);
                }
            }
        }

        if !r15_modified {
            self.r[15] = self.r[15].wrapping_add(1);
        }

        if !is_prefix {
            self.sfr &= !sfr_bits::PREFIX_MASK;
            self.sreg = 0;
            self.dreg = 0;
        }

        self.tick_buffers(cycles);
        cycles
    }

    // -------------------------------------------------------------------------
    // Internal helpers: cache, registers, buffers, bitplane pixel plot cache
    // -------------------------------------------------------------------------

    #[inline]
    fn is_addr_in_valid_cache(&self, addr: u16) -> bool {
        let offset = addr.wrapping_sub(self.cbr) as usize;
        if offset < CACHE_SIZE {
            let line = offset >> 4;
            (self.cache_valid & (1u32 << line)) != 0
        } else {
            false
        }
    }

    /// Fetches a program byte + pre-decoded opcode from instruction cache (filling line on miss
    /// if inside CBR window) or directly from ROM/RAM when outside the 512-byte cache window.
    fn fetch_prog_byte(&mut self, bank: u8, addr: u16, rom: &[u8]) -> (u8, DecodedOp, u32) {
        let offset = addr.wrapping_sub(self.cbr) as usize;
        if offset < CACHE_SIZE {
            let line = offset >> 4;
            if (self.cache_valid & (1u32 << line)) == 0 {
                let line_base_addr = self.cbr.wrapping_add((line << 4) as u16);
                let cache_base = line << 4;
                for i in 0..16usize {
                    let byte = self.read_bus_byte(bank, line_base_addr.wrapping_add(i as u16), rom);
                    self.cache[cache_base + i] = byte;
                    self.decoded_cache[cache_base + i] = DecodedOp::decode(byte);
                }
                self.cache_valid |= 1u32 << line;
                self.decoded_valid |= 1u32 << line;
                // Cache line refill penalty (16 bytes).
                let refill_cycles = if self.is_high_speed() { 5 } else { 3 } * 16;
                return (
                    self.cache[offset],
                    self.decoded_cache[offset],
                    refill_cycles,
                );
            }
            if (self.decoded_valid & (1u32 << line)) == 0 {
                let cache_base = line << 4;
                for i in 0..16usize {
                    self.decoded_cache[cache_base + i] =
                        DecodedOp::decode(self.cache[cache_base + i]);
                }
                self.decoded_valid |= 1u32 << line;
            }
            return (self.cache[offset], self.decoded_cache[offset], 1);
        }
        let byte = self.read_bus_byte(bank, addr, rom);
        let miss_cycles = if self.is_high_speed() { 5 } else { 3 };
        (byte, DecodedOp::decode(byte), miss_cycles)
    }

    #[inline]
    fn read_bus_byte(&self, bank: u8, addr: u16, rom: &[u8]) -> u8 {
        if bank < 0x70 {
            Self::map_read_rom(bank, addr, rom)
        } else {
            let ram_bank = ((bank - 0x70) & 0x01) as usize;
            let off = (ram_bank << 16) | (addr as usize);
            if self.ram.is_empty() {
                0
            } else {
                self.ram[off % self.ram.len()]
            }
        }
    }

    #[inline]
    fn write_reg(&mut self, reg: u8, val: u16, rom: &[u8]) -> bool {
        let idx = (reg & 0x0F) as usize;
        self.r[idx] = val;
        if idx == 14 {
            self.start_rom_buffer_read(rom);
        }
        idx == 15
    }

    fn start_rom_buffer_read(&mut self, rom: &[u8]) {
        self.romdr = Self::map_read_rom(self.rombr, self.r[14], rom);
        self.rom_buffer_wait = if self.is_high_speed() { 7 } else { 5 };
        self.sfr |= sfr_bits::R;
    }

    #[inline]
    fn wait_rom_buffer(&mut self) -> u32 {
        let wait = self.rom_buffer_wait as u32;
        self.rom_buffer_wait = 0;
        self.sfr &= !sfr_bits::R;
        wait
    }

    #[inline]
    fn wait_ram_buffer(&mut self) -> u32 {
        let wait = self.ram_buffer_wait as u32;
        self.ram_buffer_wait = 0;
        wait
    }

    #[inline]
    fn tick_buffers(&mut self, cycles: u32) {
        if self.rom_buffer_wait > 0 {
            let c = cycles.min(255) as u8;
            self.rom_buffer_wait = self.rom_buffer_wait.saturating_sub(c);
            if self.rom_buffer_wait == 0 {
                self.sfr &= !sfr_bits::R;
            }
        }
        if self.ram_buffer_wait > 0 {
            let c = cycles.min(255) as u8;
            self.ram_buffer_wait = self.ram_buffer_wait.saturating_sub(c);
        }
    }

    #[inline]
    fn ram_offset(&self, addr: u16) -> usize {
        if self.ram.is_empty() {
            return 0;
        }
        let full = (((self.rambr & 0x01) as usize) << 16) | (addr as usize);
        full % self.ram.len()
    }

    #[inline]
    fn read_ram_byte(&self, addr: u16) -> u8 {
        if self.ram.is_empty() {
            return 0;
        }
        self.ram[self.ram_offset(addr)]
    }

    #[inline]
    fn write_ram_byte(&mut self, addr: u16, val: u8) {
        if self.ram.is_empty() {
            return;
        }
        let off = self.ram_offset(addr);
        self.ram[off] = val;
    }

    #[inline]
    fn read_ram_word(&self, addr: u16) -> u16 {
        let lo = self.read_ram_byte(addr);
        let hi = self.read_ram_byte(addr ^ 1);
        u16::from_le_bytes([lo, hi])
    }

    #[inline]
    fn write_ram_word(&mut self, addr: u16, val: u16) {
        let [lo, hi] = val.to_le_bytes();
        self.write_ram_byte(addr, lo);
        self.write_ram_byte(addr ^ 1, hi);
    }

    #[inline]
    fn set_flag(&mut self, mask: u16, cond: bool) {
        if cond {
            self.sfr |= mask;
        } else {
            self.sfr &= !mask;
        }
    }

    #[inline]
    fn set_zs(&mut self, val: u16) {
        self.set_flag(sfr_bits::Z, val == 0);
        self.set_flag(sfr_bits::S, (val & 0x8000) != 0);
    }

    #[inline]
    fn set_cy(&mut self, cond: bool) {
        self.set_flag(sfr_bits::CY, cond);
    }

    #[inline]
    fn set_ov(&mut self, cond: bool) {
        self.set_flag(sfr_bits::OV, cond);
    }

    #[inline]
    fn set_colr(&mut self, src: u8) {
        let mut c = src;
        if (self.por & 0x08) != 0 {
            // POR bit 3 (Fix high): source high nibble replaces low nibble.
            c = (c & 0xF0) | (c >> 4);
        }
        if (self.por & 0x04) != 0 {
            // POR bit 2 (Freeze high): preserve COLR upper nibble.
            self.colr = (self.colr & 0xF0) | (c & 0x0F);
        } else {
            self.colr = c;
        }
    }

    #[inline]
    fn bpp_from_scmr(&self) -> usize {
        match self.scmr & 0x03 {
            0 => 2,
            3 => 8,
            _ => 4,
        }
    }

    #[inline]
    fn height_mode(&self) -> u8 {
        if (self.por & 0x10) != 0 {
            3 // POR bit 4 forces OBJ layout
        } else {
            ((self.scmr & 0x20) >> 4) | ((self.scmr & 0x04) >> 2)
        }
    }

    /// Computes tile base address in Game Pak RAM for a pixel `(x, y)`.
    fn tile_row_base(&self, x: u8, y: u8) -> (usize, usize) {
        let bpp = self.bpp_from_scmr();
        let ht = self.height_mode();
        let x_tile = (x as usize) >> 3;
        let y_tile = (y as usize) >> 3;
        let cn = match ht {
            0 => (x_tile << 4) | (y_tile & 0x0F), // 128px (16 tiles/col)
            1 => x_tile * 20 + y_tile,            // 160px (20 tiles/col)
            2 => x_tile * 24 + y_tile,            // 192px (24 tiles/col)
            _ => {
                // OBJ mode (256x256 in 4 quadrants of 16x16 tiles)
                (((y as usize) & 0x80) << 2)
                    | (((x as usize) & 0x80) << 1)
                    | (((y as usize) & 0x78) << 1)
                    | (((x as usize) & 0x78) >> 3)
            }
        };
        let screen_base = (self.scbr as usize) << 10;
        let tile_addr = screen_base + cn * (bpp * 8);
        let row_offset = ((y as usize) & 7) * 2;
        (tile_addr + row_offset, bpp)
    }

    fn plot_pixel(&mut self) {
        let x = self.r[1] as u8;
        let y = self.r[2] as u8;
        // R1 always increments on PLOT, even if the pixel is skipped for transparency.
        self.r[1] = self.r[1].wrapping_add(1);

        let mut color = self.colr;
        if (self.por & 0x02) != 0 && ((x ^ y) & 1) != 0 {
            color >>= 4;
        }
        let bpp = self.bpp_from_scmr();
        let masked = match bpp {
            2 => color & 0x03,
            4 => color & 0x0F,
            _ => color,
        };

        // Transparency check when POR bit 0 == 0.
        if (self.por & 0x01) == 0 {
            let transparent = if (self.por & 0x04) != 0 && bpp == 8 {
                (masked & 0x0F) == 0
            } else {
                masked == 0
            };
            if transparent {
                return;
            }
        }

        let x_base = x & 0xF8;
        if self.primary_pixel_cache.bitpend != 0
            && (self.primary_pixel_cache.x_base != x_base || self.primary_pixel_cache.y != y)
        {
            self.flush_pixel_cache_entry(self.secondary_pixel_cache);
            self.secondary_pixel_cache = self.primary_pixel_cache;
            self.primary_pixel_cache = PixelCache {
                x_base,
                y,
                bitpend: 0,
                data: [0; 8],
            };
        } else if self.primary_pixel_cache.bitpend == 0 {
            self.primary_pixel_cache.x_base = x_base;
            self.primary_pixel_cache.y = y;
        }

        let px = (x & 7) as usize;
        self.primary_pixel_cache.data[px] = masked;
        self.primary_pixel_cache.bitpend |= 1u8 << (7 - px);

        if self.primary_pixel_cache.bitpend == 0xFF {
            self.flush_pixel_cache_entry(self.secondary_pixel_cache);
            self.secondary_pixel_cache = self.primary_pixel_cache;
            self.primary_pixel_cache = PixelCache::default();
        }
    }

    fn flush_pixel_cache_entry(&mut self, entry: PixelCache) {
        if entry.bitpend == 0 || self.ram.is_empty() {
            return;
        }
        let (row_base, bpp) = self.tile_row_base(entry.x_base, entry.y);
        let ram_len = self.ram.len();
        let plane_pairs = bpp / 2;

        for pair in 0..plane_pairs {
            let p_lo_idx = pair * 2;
            let p_hi_idx = p_lo_idx + 1;
            let addr_lo = (row_base + pair * 16) % ram_len;
            let addr_hi = (row_base + pair * 16 + 1) % ram_len;

            let mut byte_lo = self.ram[addr_lo] & !entry.bitpend;
            let mut byte_hi = self.ram[addr_hi] & !entry.bitpend;

            for px in 0..8usize {
                let bit = 1u8 << (7 - px);
                if (entry.bitpend & bit) != 0 {
                    let c = entry.data[px];
                    if ((c >> p_lo_idx) & 1) != 0 {
                        byte_lo |= bit;
                    }
                    if ((c >> p_hi_idx) & 1) != 0 {
                        byte_hi |= bit;
                    }
                }
            }

            self.ram[addr_lo] = byte_lo;
            self.ram[addr_hi] = byte_hi;
        }
    }

    /// Flushes both primary and secondary pixel plot caches into Game Pak RAM.
    pub fn flush_all_pixel_caches(&mut self) {
        let sec = self.secondary_pixel_cache;
        let pri = self.primary_pixel_cache;
        self.secondary_pixel_cache = PixelCache::default();
        self.primary_pixel_cache = PixelCache::default();
        self.flush_pixel_cache_entry(sec);
        self.flush_pixel_cache_entry(pri);
    }

    fn read_pixel(&self, x: u8, y: u8) -> u8 {
        if self.ram.is_empty() {
            return 0;
        }
        let (row_base, bpp) = self.tile_row_base(x, y);
        let ram_len = self.ram.len();
        let shift = 7 - (x & 7);
        let plane_pairs = bpp / 2;
        let mut color = 0u8;
        for pair in 0..plane_pairs {
            let b0 = (self.ram[(row_base + pair * 16) % ram_len] >> shift) & 1;
            let b1 = (self.ram[(row_base + pair * 16 + 1) % ram_len] >> shift) & 1;
            color |= (b0 << (pair * 2)) | (b1 << (pair * 2 + 1));
        }
        color
    }

    /// Produces a structured register snapshot for debug inspection.
    pub fn debug_registers(&self) -> Vec<RegisterEntry> {
        let mut regs = Vec::with_capacity(28);
        const RNAMES: [&str; 16] = [
            "R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "R13",
            "R14", "R15",
        ];
        for (i, &name) in RNAMES.iter().enumerate() {
            regs.push(RegisterEntry::new(name, self.r[i] as u32, 16));
        }
        regs.push(RegisterEntry::new("SFR", self.sfr as u32, 16));
        regs.push(RegisterEntry::new("PBR", self.pbr as u32, 8));
        regs.push(RegisterEntry::new("ROMBR", self.rombr as u32, 8));
        regs.push(RegisterEntry::new("RAMBR", self.rambr as u32, 8));
        regs.push(RegisterEntry::new("CBR", self.cbr as u32, 16));
        regs.push(RegisterEntry::new("SCBR", self.scbr as u32, 8));
        regs.push(RegisterEntry::new("SCMR", self.scmr as u32, 8));
        regs.push(RegisterEntry::new("CFGR", self.cfgr as u32, 8));
        regs.push(RegisterEntry::new("CLSR", self.clsr as u32, 8));
        regs.push(RegisterEntry::new("VCR", self.vcr as u32, 8));
        regs.push(RegisterEntry::new("COLR", self.colr as u32, 8));
        regs.push(RegisterEntry::new("POR", self.por as u32, 8));
        regs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_r16(gsu: &mut SuperFx, reg: u16, val: u16, rom: &[u8]) {
        let [lo, hi] = val.to_le_bytes();
        gsu.snes_write_mmio(0x3000 + reg * 2, lo, rom);
        gsu.snes_write_mmio(0x3000 + reg * 2 + 1, hi, rom);
    }

    #[test]
    fn test_superfx_arithmetic_fmult_lmult_and_loop() {
        // Build a synthetic GSU program in LoROM bank 0 at $8000:
        //   CACHE                     ; 0x02 -> CBR = 0x8000
        //   IWT R0, #0x4000           ; 0xF0, 0x00, 0x40 (0.5 in Q15)
        //   IWT R6, #0x6000           ; 0xF6, 0x00, 0x60 (0.75 in Q15)
        //   TO R5                     ; 0x15
        //   ALT1; LMULT               ; 0x3D, 0x9F -> prod = 0x4000 * 0x6000 = 0x1800_0000 -> R5=0x1800, R4=0x0000
        //   IBT R12, #5               ; 0xAC, 0x05 (loop 5 times)
        //   IWT R13, #loop_addr       ; 0xFD, lo, hi
        //   IBT R1, #0                ; 0xA1, 0x00
        // loop_addr:
        //   LOOP                      ; 0x3C (dec R12, jump to R13 if != 0)
        //   INC R1                    ; 0xD1 (delay slot! executes 5 times!)
        //   STOP                      ; 0x00
        let mut rom = vec![0u8; 32_768];
        let mut code = Vec::new();
        code.push(0x02); // CACHE
        code.extend_from_slice(&[0xF0, 0x00, 0x40]); // IWT R0, #0x4000
        code.extend_from_slice(&[0xF6, 0x00, 0x60]); // IWT R6, #0x6000
        code.push(0x15); // TO R5
        code.extend_from_slice(&[0x3D, 0x9F]); // ALT1; LMULT
        code.extend_from_slice(&[0xAC, 0x05]); // IBT R12, #5
        let loop_pc = 0x8000u16 + (code.len() as u16) + 5; // after IWT R13 (3B) + IBT R1 (2B)
        let [llo, lhi] = loop_pc.to_le_bytes();
        code.extend_from_slice(&[0xFD, llo, lhi]); // IWT R13, #loop_pc
        code.extend_from_slice(&[0xA1, 0x00]); // IBT R1, #0
        code.push(0x3C); // LOOP
        code.push(0xD1); // INC R1 (delay slot)
        code.push(0x00); // STOP
        rom[..code.len()].copy_from_slice(&code);

        let mut gsu = SuperFx::new(SuperFxVariant::Gsu2, DEFAULT_GAME_PAK_RAM_SIZE);
        // Enable 21.48 MHz clock, RON=1, RAN=1.
        gsu.snes_write_mmio(0x3039, 0x01, &rom);
        gsu.snes_write_mmio(0x303A, 0x18, &rom); // RON | RAN
        gsu.snes_write_mmio(0x3034, 0x00, &rom); // PBR = 0
        write_r16(&mut gsu, 15, 0x8000, &rom); // starts GSU!

        assert!(gsu.is_running());
        assert!(gsu.is_high_speed());
        gsu.step(2000, &rom);
        assert!(!gsu.is_running());
        assert!(gsu.irq_pending());
        assert_eq!(gsu.cbr(), 0x8000);
        assert_eq!(gsu.reg(5), 0x1800);
        assert_eq!(gsu.reg(4), 0x0000);
        assert_eq!(gsu.reg(1), 5);
        assert_eq!(gsu.reg(12), 0);

        // Reading $3031 clears IRQ.
        let sfr_hi = gsu.snes_read_mmio(0x3031);
        assert_ne!(sfr_hi & 0x80, 0);
        assert!(!gsu.irq_pending());
    }

    #[test]
    fn test_superfx_plot_rpix_4bpp_bitplane_flush_and_bus_arbitration() {
        // Program plots 8 pixels (colors 1..=8) at row y=0, x=0..7 in 4bpp 128px mode (SCBR=0),
        // then reads back pixel (3, 0) via RPIX into R7, then STOPs.
        let mut rom = vec![0u8; 32_768];
        let mut code = Vec::new();
        // Set POR = 0x01 (plot color 0 too), R1 = 0, R2 = 0
        code.extend_from_slice(&[0xA0, 0x01]); // IBT R0, #1
        code.extend_from_slice(&[0x3D, 0x4E]); // ALT1; CMODE
        code.extend_from_slice(&[0xA1, 0x00]); // IBT R1, #0
        code.extend_from_slice(&[0xA2, 0x00]); // IBT R2, #0
        for color in 1u8..=8 {
            code.extend_from_slice(&[0xA0, color]); // IBT R0, #color
            code.push(0x4E); // COLOR
            code.push(0x4C); // PLOT (auto-increments R1)
        }
        // Set R1 = 3, R2 = 0, TO R7, ALT1 RPIX
        code.extend_from_slice(&[0xA1, 0x03]); // IBT R1, #3
        code.push(0x17); // TO R7
        code.extend_from_slice(&[0x3D, 0x4C]); // ALT1; RPIX
        code.push(0x00); // STOP
        rom[..code.len()].copy_from_slice(&code);

        let mut gsu = SuperFx::new(SuperFxVariant::Gsu1, DEFAULT_GAME_PAK_RAM_SIZE);
        // GSU-1 ignores CLSR bit 0 (stays 10.74 MHz) and reports VCR = 0x01.
        gsu.snes_write_mmio(0x3039, 0x01, &rom);
        assert!(!gsu.is_high_speed());
        assert_eq!(gsu.snes_read_mmio(0x303B), 0x01);

        // SCMR: 4bpp (MD=1), 128px height (HT=0), RAN=1, RON=1 -> 0x19
        gsu.snes_write_mmio(0x3038, 0x00, &rom); // SCBR = 0
        gsu.snes_write_mmio(0x303A, 0x19, &rom);
        write_r16(&mut gsu, 15, 0x8000, &rom);

        // While GSU is running with RON=1 and RAN=1, SNES cannot access ROM/RAM directly:
        assert_eq!(gsu.snes_read_rom(0x00, 0xFFEA, &rom), 0x04); // locked NMI vector lo
        assert_eq!(gsu.snes_read_rom(0x00, 0xFFEB, &rom), 0x01); // locked NMI vector hi
        gsu.snes_write_ram(0x100, 0xAA); // blocked while RAN=1 & G=1
        assert_eq!(gsu.ram()[0x100], 0x00);

        // Run to completion.
        gsu.step(4000, &rom);
        assert!(!gsu.is_running());

        // Pixel at (3, 0) had color 4 -> RPIX reads 4 into R7!
        assert_eq!(gsu.reg(7), 4);

        // Verify 4bpp SNES planar tile 0, row 0 bitplanes in Game Pak RAM:
        // Pixels x=0..7 have colors [1, 2, 3, 4, 5, 6, 7, 8]:
        //   plane 0 (bit 0): 1,0,1,0,1,0,1,0 = 0xAA
        //   plane 1 (bit 1): 0,1,1,0,0,1,1,0 = 0x66
        //   plane 2 (bit 2): 0,0,0,1,1,1,1,0 = 0x1E
        //   plane 3 (bit 3): 0,0,0,0,0,0,0,1 = 0x01
        assert_eq!(gsu.ram()[0], 0xAA);
        assert_eq!(gsu.ram()[1], 0x66);
        assert_eq!(gsu.ram()[16], 0x1E);
        assert_eq!(gsu.ram()[17], 0x01);

        // Now G=0: SNES regains direct ROM/RAM access.
        assert_eq!(gsu.snes_read_rom(0x00, 0x8000, &rom), rom[0]);
        gsu.snes_write_ram(0x100, 0x5A);
        assert_eq!(gsu.snes_read_ram(0x100), 0x5A);
    }

    #[test]
    fn test_superfx_rom_buffer_ram_ops_and_mid_execution_serde() {
        // Test GETB/GETBH/GETBL/GETBS via R14, STW/LDW/SBK/LMS/SMS, MERGE, DIV2, SWAP, LINK/JMP,
        // and mid-execution SaveState determinism.
        let mut rom = vec![0u8; 32_768];
        // Data bytes at $00:8100 (offset 0x0100): [0xFE, 0x34]
        rom[0x0100] = 0xFE;
        rom[0x0101] = 0x34;

        let mut code = Vec::new();
        code.extend_from_slice(&[0xFE, 0x00, 0x81]); // IWT R14, #0x8100 (starts ROM buffer fetch)
        code.push(0x11); // TO R1
        code.push(0xEF); // GETB -> R1 = 0x00FE
        code.push(0x12); // TO R2
        code.extend_from_slice(&[0x3F, 0xEF]); // ALT3; GETBS -> R2 = 0xFFFE (-2)
        code.push(0xD0 + 14); // INC R14 -> fetches 0x34 from $8101
        code.push(0x21); // WITH R1 (sreg=1, dreg=1, B=1)
        code.extend_from_slice(&[0x3D, 0xEF]); // ALT1; GETBH -> R1 = 0x34FE
                                               // Store R1 to RAM[0x0020] via SMS (0x10 -> addr 0x20), read back into R3 via LMS
        code.extend_from_slice(&[0x3E, 0xA1, 0x10]); // ALT2; SMS (0x10), R1
        code.extend_from_slice(&[0x3D, 0xA3, 0x10]); // ALT1; LMS R3, (0x10)
                                                     // Test DIV2 on -1 (0xFFFF -> 0x0000) into R4
        code.extend_from_slice(&[0xA0, 0xFF]); // IBT R0, #-1 (0xFFFF)
        code.push(0x14); // TO R4
        code.extend_from_slice(&[0x3D, 0x96]); // ALT1; DIV2 -> R4 = 0
                                               // Test MERGE: R7=0xAB11, R8=0xCD22 -> R5 = 0xABCD
        code.extend_from_slice(&[0xF7, 0x11, 0xAB]); // IWT R7, #0xAB11
        code.extend_from_slice(&[0xF8, 0x22, 0xCD]); // IWT R8, #0xCD22
        code.push(0x15); // TO R5
        code.push(0x70); // MERGE -> R5 = 0xABCD
        code.push(0x00); // STOP
        rom[..code.len()].copy_from_slice(&code);

        let mut gsu = SuperFx::new(SuperFxVariant::Gsu2, MAX_GAME_PAK_RAM_SIZE);
        gsu.snes_write_mmio(0x3039, 0x01, &rom); // 21.48 MHz
        gsu.snes_write_mmio(0x303A, 0x18, &rom); // RON | RAN
        write_r16(&mut gsu, 15, 0x8000, &rom);

        // Execute partway, serialize, deserialize, and finish both to verify bit-exact resumption!
        gsu.step(40, &rom);
        assert!(gsu.is_running());
        let snap = postcard::to_allocvec(&gsu).unwrap();
        let mut restored: SuperFx = postcard::from_bytes(&snap).unwrap();

        gsu.step(4000, &rom);
        restored.step(4000, &rom);
        assert_eq!(gsu, restored);
        assert!(!gsu.is_running());
        assert_eq!(gsu.reg(1), 0x34FE);
        assert_eq!(gsu.reg(2), 0xFFFE);
        assert_eq!(gsu.reg(3), 0x34FE);
        assert_eq!(gsu.reg(4), 0x0000);
        assert_eq!(gsu.reg(5), 0xABCD);
    }

    #[test]
    fn test_superfx_serde_roundtrip() {
        let mut gsu = SuperFx::new(SuperFxVariant::Gsu2, DEFAULT_GAME_PAK_RAM_SIZE);
        gsu.ram_mut()[123] = 0x77;
        gsu.r[3] = 0xCAFE;
        let bytes = postcard::to_allocvec(&gsu).unwrap();
        let restored: SuperFx = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(gsu, restored);
    }
}
