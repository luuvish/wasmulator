// SPDX-License-Identifier: MIT
//! Clean-room SNES SA-1 (Super Accelerator 1) coprocessor — 9th v1 enhancement chip.
//!
//! Directly reuses [`wasmulator_cpu_65816::Cpu65816`] running at 10.74 MHz (`3×` SNES 3.58 MHz
//! CPU clock, i.e., 1 SA-1 cycle per 2 SNES master cycles) with zero `dyn` dispatch and zero
//! heap allocations in hot loops.
//!
//! Implements:
//! - 2 KiB shared I-RAM (`$00:3000..=$37FF` SNES, `$0000..=$07FF` & `$3000..=$37FF` SA-1) with
//!   per-256B write protection (`SIWP` `$2229` / `CIWP` `$222A`).
//! - Up to 256 KiB BW-RAM (`$40..=$43:0000..=$FFFF` linear, `$6000..=$7FFF` 8 KiB banked via
//!   `SBM` `$2224` / `BMAP` `$2225`, plus 2bpp/4bpp bitmap virtual view `$60..=$6F:0000..=$FFFF`
//!   and `$6000..=$7FFF` when `BMAP` bit 7 is set) with `SBWE`/`CBWE`/`BWPA` write protection.
//! - 4×1 MiB ROM MMC bank mapper (`CXB`/`DXB`/`EXB`/`FXB` `$2220..=$2223`).
//! - SNES<->SA-1 IRQ/NMI/RDY/Reset/4-bit message control (`$2200..=$220F`, `$2300..=$2301`),
//!   SNES vector override (`NVSW`/`IVSW`), and SA-1 H/V timer (`$2210..=$2215`, `$2302..=$2305`).
//! - Hardware arithmetic unit: 16×16 signed multiply, 16÷16 floored divide, and 40-bit cumulative
//!   sum MAC with overflow detection (`$2250..=$2254`, `$2306..=$230B`).
//! - Variable-length bit-stream processor (`$2258..=$225B`, `$230C..=$230D`, fixed & auto-inc).
//! - Normal DMA + Character Conversion DMA Type 1 (CC1 on-the-fly BW-RAM bitmap -> bitplane) and
//!   Type 2 (CC2 `$2240..=$224F` BRF -> I-RAM 2-tile bitplane ring) (`$2230..=$224F`).

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use wasmulator_core_api::RegisterEntry;
use wasmulator_cpu_65816::{disassemble_at, vectors, Bus65816, Cpu65816, DisassembledInstruction};

use crate::cartridge::mirror_rom_offset;

/// SA-1 internal shared I-RAM size (2 KiB).
pub const SA1_IRAM_BYTES: usize = 2048;
/// SA-1 maximum BW-RAM size (256 KiB).
pub const SA1_MAX_BWRAM_BYTES: usize = 256 * 1024;
/// Default BW-RAM size when a cartridge header omits explicit SRAM sizing (64 KiB).
pub const SA1_DEFAULT_BWRAM_BYTES: usize = 64 * 1024;

/// Compact serde adapter for `[u8; SA1_IRAM_BYTES]` avoiding stack-heavy tuple deserialization.
mod serde_iram {
    use super::*;

    pub fn serialize<S: Serializer>(data: &[u8; SA1_IRAM_BYTES], s: S) -> Result<S::Ok, S::Error> {
        data.as_slice().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; SA1_IRAM_BYTES], D::Error> {
        let v: Vec<u8> = Vec::deserialize(d)?;
        if v.len() != SA1_IRAM_BYTES {
            return Err(serde::de::Error::custom("invalid SA-1 I-RAM length"));
        }
        let mut arr = [0u8; SA1_IRAM_BYTES];
        arr.copy_from_slice(&v);
        Ok(arr)
    }
}

/// Sign-extends a 40-bit unsigned value (`0..=(1<<40)-1`) into `i64`.
#[inline]
const fn sign_extend_40(val: u64) -> i64 {
    let masked = val & 0x0000_00FF_FFFF_FFFF;
    if (masked & (1u64 << 39)) != 0 {
        (masked | 0xFFFF_FF00_0000_0000) as i64
    } else {
        masked as i64
    }
}

/// Internal SA-1 memory, register, arithmetic, VBP, and DMA state separated from [`Cpu65816`]
/// so [`Sa1Bus`] can borrow it cleanly with zero `dyn` dispatch during `Cpu65816::step`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Sa1State {
    /// 2 KiB internal shared I-RAM (`$0000..=$07FF` SA-1, `$3000..=$37FF` SNES & SA-1).
    #[serde(with = "serde_iram")]
    iram: [u8; SA1_IRAM_BYTES],
    /// Up to 256 KiB Battery-Backed Work RAM (`$40..=$43:0000..=$FFFF` & banked `$6000..=$7FFF`).
    bwram: Vec<u8>,
    /// Tracks whether BW-RAM has been modified since load/flush (for persistent battery save).
    bwram_dirty: bool,

    // ---- SNES <-> SA-1 Control, Messages, Vectors, IRQs ($2200..=$220F, $2300..=$2301) ----
    /// `$2200` CCNT (bits 3..0 = SNES->SA-1 msg, bit 5 = reset, bit 6 = wait/RDY).
    ccnt: u8,
    /// `$2201` SIE (bit 7 = SA-1->SNES IRQ en, bit 5 = CC-DMA IRQ en).
    sie: u8,
    /// `$2203/$2204` CRV: SA-1 Reset Vector.
    crv: u16,
    /// `$2205/$2206` CNV: SA-1 NMI Vector.
    cnv: u16,
    /// `$2207/$2208` CIV: SA-1 IRQ Vector.
    civ: u16,
    /// `$2209` SCNT (bits 3..0 = SA-1->SNES msg, bit 4 = NVSW, bit 6 = IVSW).
    scnt: u8,
    /// `$220A` CIE (bit 7 = SNES->SA-1 IRQ, bit 6 = Timer IRQ, bit 5 = DMA IRQ, bit 4 = NMI).
    cie: u8,
    /// `$220C/$220D` SNV: SNES NMI Vector override (when `SCNT` bit 4 == 1).
    snv: u16,
    /// `$220E/$220F` SIV: SNES IRQ Vector override (when `SCNT` bit 6 == 1).
    siv: u16,

    // Latched IRQ/NMI flags (readable via $2300 SFR / $2301 CFR)
    snes_irq_flag: bool,
    cc_dma_irq_flag: bool,
    sa1_irq_flag: bool,
    sa1_timer_irq_flag: bool,
    sa1_dma_irq_flag: bool,
    sa1_nmi_flag: bool,
    /// Pending edge for `Cpu65816::nmi()` when SNES asserts `$2200` bit 4 and `$220A` bit 4 is set.
    sa1_nmi_trigger: bool,
    /// Pending SA-1 reset sequence when `$2200` bit 5 transitions `1 -> 0`.
    sa1_reset_trigger: bool,

    // ---- H/V Timer ($2210..=$2215, $2302..=$2305) ----
    tmc: u8,
    hcnt_target: u16,
    vcnt_target: u16,
    h_counter: u16,
    v_counter: u16,
    h_latch: u16,
    v_latch: u16,
    timer_dot_accum: u32,

    // ---- ROM MMC & RAM Banking / Write Protection ($2220..=$222A) ----
    /// `$2220..=$2223` CXB, DXB, EXB, FXB (bit 7 = LoROM remap enable, bits 2..0 = 1 MiB bank).
    mmc: [u8; 4],
    /// `$2224` SBM: SNES BW-RAM 8 KiB bank at `$6000..=$7FFF`.
    sbm: u8,
    /// `$2225` BMAP: SA-1 BW-RAM 8 KiB bank at `$6000..=$7FFF` (bit 7 = bitmap mode).
    bmap: u8,
    /// `$2226` SBWE: SNES BW-RAM write enable (bit 7).
    sbwe: u8,
    /// `$2227` CBWE: SA-1 BW-RAM write enable (bit 7).
    cbwe: u8,
    /// `$2228` BWPA: BW-RAM protected area size (`256 << (bwpa & 0x0F)`).
    bwpa: u8,
    /// `$2229` SIWP: SNES I-RAM per-256B write enable mask.
    siwp: u8,
    /// `$222A` CIWP: SA-1 I-RAM per-256B write enable mask.
    ciwp: u8,

    // ---- Normal & Character Conversion DMA ($2230..=$224F) ----
    dcnt: u8,
    cdma: u8,
    dsa: u32,
    dda: u32,
    dtc: u16,
    /// `$223F` BBF: BW-RAM bitmap format (bit 7: `0` = 4bpp, `1` = 2bpp).
    bbf: u8,
    /// `$2240..=$224F` BRF: 16-byte Character Conversion Type 2 Bitmap Register File.
    brf: [u8; 16],
    /// Whether CC1 on-the-fly BW-RAM conversion is currently armed for SNES reads.
    cc1_active: bool,
    /// Current tile-row counter (`0..16`, 2-tile ring buffer) for CC2 writes.
    cc2_line: u8,

    // ---- Hardware Arithmetic Unit ($2250..=$2254, $2306..=$230B) ----
    mcnt: u8,
    ma: u16,
    mb: u16,
    /// 40-bit result register (`$2306..=$230A`).
    mr: u64,
    /// Arithmetic overflow flag (`$230B` bit 7).
    mof: bool,

    // ---- Variable-Length Bit Processing ($2258..=$225B, $230C..=$230D) ----
    /// `$2258` VBD (bit 7 = auto-inc mode, bits 3..0 = bit length `1..=16`, `0 => 16`).
    vbd: u8,
    /// `$2259..=$225B` VDA: 24-bit ROM byte address.
    vda: u32,
    /// Current bit offset (`0..=7`) inside byte at `vda`.
    vbit: u8,

    // ---- Timing ----
    /// Master-cycle catch-up budget (`1 SA-1 cycle = 2 master cycles`).
    master_cycle_budget: i32,
    /// Flag indicating MMC or vector-override mappings changed since last bus sync.
    bus_map_dirty: bool,
}

impl Sa1State {
    fn new(bwram_bytes: usize) -> Self {
        let len = if bwram_bytes == 0 {
            SA1_DEFAULT_BWRAM_BYTES
        } else {
            bwram_bytes.clamp(8192, SA1_MAX_BWRAM_BYTES)
        };
        Self {
            iram: [0; SA1_IRAM_BYTES],
            bwram: vec![0; len],
            bwram_dirty: false,
            ccnt: 0x20, // Bit 5 = SA-1 held in reset at power-on!
            sie: 0,
            crv: 0,
            cnv: 0,
            civ: 0,
            scnt: 0,
            cie: 0,
            snv: 0,
            siv: 0,
            snes_irq_flag: false,
            cc_dma_irq_flag: false,
            sa1_irq_flag: false,
            sa1_timer_irq_flag: false,
            sa1_dma_irq_flag: false,
            sa1_nmi_flag: false,
            sa1_nmi_trigger: false,
            sa1_reset_trigger: false,
            tmc: 0,
            hcnt_target: 0,
            vcnt_target: 0,
            h_counter: 0,
            v_counter: 0,
            h_latch: 0,
            v_latch: 0,
            timer_dot_accum: 0,
            mmc: [0, 1, 2, 3],
            sbm: 0,
            bmap: 0,
            sbwe: 0,
            cbwe: 0,
            bwpa: 0,
            siwp: 0,
            ciwp: 0,
            dcnt: 0,
            cdma: 0,
            dsa: 0,
            dda: 0,
            dtc: 0,
            bbf: 0,
            brf: [0; 16],
            cc1_active: false,
            cc2_line: 0,
            mcnt: 0,
            ma: 0,
            mb: 0,
            mr: 0,
            mof: false,
            vbd: 0,
            vda: 0,
            vbit: 0,
            master_cycle_budget: 0,
            bus_map_dirty: true,
        }
    }

    fn reset(&mut self, hard: bool) {
        let bwram_len = self.bwram.len();
        let saved_bwram = if !hard {
            Some(core::mem::take(&mut self.bwram))
        } else {
            None
        };
        *self = Self::new(bwram_len);
        if let Some(prev) = saved_bwram {
            self.bwram = prev;
        }
    }

    #[inline]
    const fn sa1_in_reset(&self) -> bool {
        (self.ccnt & 0x20) != 0
    }

    #[inline]
    const fn sa1_waiting(&self) -> bool {
        (self.ccnt & 0x40) != 0
    }

    #[inline]
    const fn snes_irq_pending(&self) -> bool {
        (self.snes_irq_flag && (self.sie & 0x80) != 0)
            || (self.cc_dma_irq_flag && (self.sie & 0x20) != 0)
    }

    #[inline]
    const fn sa1_irq_pending(&self) -> bool {
        (self.sa1_irq_flag && (self.cie & 0x80) != 0)
            || (self.sa1_timer_irq_flag && (self.cie & 0x40) != 0)
            || (self.sa1_dma_irq_flag && (self.cie & 0x20) != 0)
    }

    #[inline]
    const fn bwram_protected_len(&self) -> usize {
        let raw = self.bwpa & 0x0F;
        let n = if raw > 10 { 10 } else { raw };
        256usize << n
    }

    #[inline]
    const fn snes_can_write_bwram(&self, offset: usize) -> bool {
        (self.sbwe & 0x80) != 0 || offset >= self.bwram_protected_len()
    }

    #[inline]
    const fn sa1_can_write_bwram(&self, offset: usize) -> bool {
        (self.cbwe & 0x80) != 0 || offset >= self.bwram_protected_len()
    }

    #[inline]
    const fn iram_block_writable(mask: u8, offset: usize) -> bool {
        let block = (offset >> 8) & 0x07;
        (mask & (1u8 << block)) != 0
    }

    /// Maps a 24-bit SA-1 / SNES ROM address through `CXB`/`DXB`/`EXB`/`FXB` into a linear ROM byte offset.
    #[inline]
    pub fn map_rom_offset(&self, bank: u8, addr: u16, rom_len: usize) -> usize {
        if rom_len == 0 {
            return 0;
        }
        let linear = match bank {
            0x00..=0x1F => {
                let slot = if (self.mmc[0] & 0x80) != 0 {
                    usize::from(self.mmc[0] & 0x07)
                } else {
                    0
                };
                (slot << 20) | (usize::from(bank & 0x1F) << 15) | usize::from(addr & 0x7FFF)
            }
            0x20..=0x3F => {
                let slot = if (self.mmc[1] & 0x80) != 0 {
                    usize::from(self.mmc[1] & 0x07)
                } else {
                    1
                };
                (slot << 20) | (usize::from(bank & 0x1F) << 15) | usize::from(addr & 0x7FFF)
            }
            0x80..=0x9F => {
                let slot = if (self.mmc[2] & 0x80) != 0 {
                    usize::from(self.mmc[2] & 0x07)
                } else {
                    2
                };
                (slot << 20) | (usize::from(bank & 0x1F) << 15) | usize::from(addr & 0x7FFF)
            }
            0xA0..=0xBF => {
                let slot = if (self.mmc[3] & 0x80) != 0 {
                    usize::from(self.mmc[3] & 0x07)
                } else {
                    3
                };
                (slot << 20) | (usize::from(bank & 0x1F) << 15) | usize::from(addr & 0x7FFF)
            }
            0xC0..=0xCF => {
                let slot = usize::from(self.mmc[0] & 0x07);
                (slot << 20) | (usize::from(bank & 0x0F) << 16) | usize::from(addr)
            }
            0xD0..=0xDF => {
                let slot = usize::from(self.mmc[1] & 0x07);
                (slot << 20) | (usize::from(bank & 0x0F) << 16) | usize::from(addr)
            }
            0xE0..=0xEF => {
                let slot = usize::from(self.mmc[2] & 0x07);
                (slot << 20) | (usize::from(bank & 0x0F) << 16) | usize::from(addr)
            }
            0xF0..=0xFF => {
                let slot = usize::from(self.mmc[3] & 0x07);
                (slot << 20) | (usize::from(bank & 0x0F) << 16) | usize::from(addr)
            }
            _ => 0,
        };
        mirror_rom_offset(linear, rom_len)
    }

    #[inline]
    fn read_rom(&self, bank: u8, addr: u16, rom: &[u8]) -> u8 {
        if rom.is_empty() {
            return 0;
        }
        rom[self.map_rom_offset(bank, addr, rom.len())]
    }

    #[inline]
    fn read_bwram_raw(&self, offset: usize) -> u8 {
        if self.bwram.is_empty() {
            0
        } else {
            self.bwram[offset % self.bwram.len()]
        }
    }

    #[inline]
    fn write_bwram_raw(&mut self, offset: usize, val: u8) {
        if !self.bwram.is_empty() {
            let idx = offset % self.bwram.len();
            if self.bwram[idx] != val {
                self.bwram[idx] = val;
                self.bwram_dirty = true;
            }
        }
    }

    /// Reads one pixel (`0..3` in 2bpp or `0..15` in 4bpp) from the BW-RAM virtual bitmap view.
    #[inline]
    fn read_bwram_bitmap(&self, virtual_pixel_addr: usize) -> u8 {
        let is_2bpp = (self.bbf & 0x80) != 0;
        if is_2bpp {
            let byte = self.read_bwram_raw(virtual_pixel_addr >> 2);
            let shift = (virtual_pixel_addr & 3) * 2;
            (byte >> shift) & 0x03
        } else {
            let byte = self.read_bwram_raw(virtual_pixel_addr >> 1);
            let shift = (virtual_pixel_addr & 1) * 4;
            (byte >> shift) & 0x0F
        }
    }

    /// Writes one pixel into the BW-RAM virtual bitmap view (respecting SA-1 BW-RAM protection).
    #[inline]
    fn write_bwram_bitmap(&mut self, virtual_pixel_addr: usize, val: u8) {
        let is_2bpp = (self.bbf & 0x80) != 0;
        if is_2bpp {
            let byte_off = virtual_pixel_addr >> 2;
            if !self.sa1_can_write_bwram(byte_off) {
                return;
            }
            let shift = (virtual_pixel_addr & 3) * 2;
            let cur = self.read_bwram_raw(byte_off);
            let next = (cur & !(0x03 << shift)) | ((val & 0x03) << shift);
            self.write_bwram_raw(byte_off, next);
        } else {
            let byte_off = virtual_pixel_addr >> 1;
            if !self.sa1_can_write_bwram(byte_off) {
                return;
            }
            let shift = (virtual_pixel_addr & 1) * 4;
            let cur = self.read_bwram_raw(byte_off);
            let next = (cur & !(0x0F << shift)) | ((val & 0x0F) << shift);
            self.write_bwram_raw(byte_off, next);
        }
    }

    /// On-the-fly Character Conversion Type 1 (CC1): converts packed BW-RAM bitmap pixels into
    /// SNES 2bpp/4bpp/8bpp bitplane tile bytes when read by the SNES CPU/DMA.
    fn read_cc1_converted(&self, bwram_offset: usize) -> u8 {
        let bpp: usize = match self.cdma & 0x03 {
            0 => 8,
            1 => 4,
            2 => 2,
            _ => return self.read_bwram_raw(bwram_offset),
        };
        let bytes_per_tile = bpp * 8;
        let size_pow = ((self.cdma >> 2) & 0x07).min(5);
        let tiles_per_row = 1usize << size_pow;
        let pixels_per_row = tiles_per_row * 8;

        let base_off = (self.dsa & 0x3_FFFF) as usize;
        let rel = bwram_offset.wrapping_sub(base_off);
        let tile_num = rel / bytes_per_tile;
        let in_tile = rel % bytes_per_tile;

        let plane_pair = in_tile >> 4;
        let row = (in_tile >> 1) & 7;
        let plane = (plane_pair << 1) | (in_tile & 1);

        let tx = tile_num % tiles_per_row;
        let ty = tile_num / tiles_per_row;
        let py = ty * 8 + row;
        let row_pixel_base = py * pixels_per_row + tx * 8;

        let mut out_byte = 0u8;
        for x in 0..8usize {
            let pix_idx = row_pixel_base + x;
            let pixel = match bpp {
                8 => self.read_bwram_raw(base_off.wrapping_add(pix_idx)),
                4 => {
                    let b = self.read_bwram_raw(base_off.wrapping_add(pix_idx >> 1));
                    (b >> ((pix_idx & 1) * 4)) & 0x0F
                }
                _ => {
                    let b = self.read_bwram_raw(base_off.wrapping_add(pix_idx >> 2));
                    (b >> ((pix_idx & 3) * 2)) & 0x03
                }
            };
            let bit = (pixel >> plane) & 1;
            out_byte |= bit << (7 - x);
        }
        out_byte
    }

    /// Executes one Character Conversion Type 2 (CC2) 8-pixel row conversion from `BRF[half]`
    /// into the 2-tile I-RAM ring buffer addressed by `DDA`.
    fn run_cc2_row(&mut self, upper_half: bool) {
        if (self.dcnt & 0xB0) != 0xB0 {
            // Requires DMAEN=1 (bit 7), CDEN=1 (bit 5), CDSEL=1 (bit 4).
            return;
        }
        let bpp: usize = match self.cdma & 0x03 {
            0 => 8,
            1 => 4,
            2 => 2,
            _ => return,
        };
        let src_start = if upper_half { 8 } else { 0 };
        let line = usize::from(self.cc2_line & 0x0F);
        let tile_slot = (line >> 3) & 1;
        let row = line & 7;
        let dda = (self.dda as usize) & 0x07FF;

        let tile_base = match bpp {
            2 => (dda & 0x07E0) + tile_slot * 16,
            4 => (dda & 0x07C0) + tile_slot * 32,
            _ => (dda & 0x0780) + tile_slot * 64,
        };

        for plane in 0..bpp {
            let mut byte = 0u8;
            for x in 0..8usize {
                let bit = (self.brf[src_start + x] >> plane) & 1;
                byte |= bit << (7 - x);
            }
            let pair_off = (plane >> 1) * 16;
            let dst = (tile_base + pair_off + row * 2 + (plane & 1)) & (SA1_IRAM_BYTES - 1);
            self.iram[dst] = byte;
        }

        self.cc2_line = (self.cc2_line + 1) & 0x0F;
    }

    /// Executes a Normal SA-1 DMA transfer (`$2230` `DMAEN=1, CDEN=0`).
    fn run_normal_dma(&mut self, rom: &[u8]) {
        if (self.dcnt & 0x80) == 0 || (self.dcnt & 0x20) != 0 {
            return;
        }
        let src_dev = self.dcnt & 0x03;
        let dst_bwram = (self.dcnt & 0x04) != 0;
        let count = usize::from(self.dtc);
        if count == 0 {
            self.sa1_dma_irq_flag = true;
            return;
        }

        let mut src = self.dsa;
        let mut dst = self.dda;
        for _ in 0..count {
            let val = match src_dev {
                0 => self.read_rom((src >> 16) as u8, src as u16, rom),
                1 => self.read_bwram_raw((src & 0x3_FFFF) as usize),
                2 => self.iram[(src as usize) & (SA1_IRAM_BYTES - 1)],
                _ => 0,
            };
            if dst_bwram {
                let off = (dst & 0x3_FFFF) as usize;
                self.write_bwram_raw(off, val);
            } else {
                let off = (dst as usize) & (SA1_IRAM_BYTES - 1);
                self.iram[off] = val;
            }
            src = src.wrapping_add(1) & 0x00FF_FFFF;
            dst = dst.wrapping_add(1) & 0x00FF_FFFF;
        }
        self.dsa = src;
        self.dda = dst;
        self.dtc = 0;
        self.sa1_dma_irq_flag = true;
    }

    /// Executes the hardware arithmetic operation on `$2254` (`MBH`) write.
    fn execute_arithmetic(&mut self) {
        match self.mcnt & 0x03 {
            // Mode 0: 16×16 signed multiply
            0 => {
                let prod = i64::from(self.ma as i16) * i64::from(self.mb as i16);
                self.mr = (prod as u64) & 0x0000_00FF_FFFF_FFFF;
                self.mof = false;
            }
            // Mode 1: 16÷16 signed dividend / unsigned divisor (floored division)
            1 => {
                let dividend = i32::from(self.ma as i16);
                let divisor = i32::from(self.mb);
                let (quot, rem) = if divisor == 0 {
                    (0u16, 0u16)
                } else {
                    let mut q = dividend / divisor;
                    let mut r = dividend % divisor;
                    if dividend < 0 && r != 0 {
                        q -= 1;
                        r += divisor;
                    }
                    (q as u16, r as u16)
                };
                self.mr = u64::from(quot) | (u64::from(rem) << 16);
                self.mof = false;
            }
            // Mode 2 (and 3): 40-bit cumulative sum (MAC)
            _ => {
                let prod = i64::from(self.ma as i16) * i64::from(self.mb as i16);
                let prev = sign_extend_40(self.mr);
                let sum = prev + prod;
                const MIN_40: i64 = -(1i64 << 39);
                const MAX_40: i64 = (1i64 << 39) - 1;
                if !(MIN_40..=MAX_40).contains(&sum) {
                    self.mof = true;
                }
                self.mr = (sum as u64) & 0x0000_00FF_FFFF_FFFF;
            }
        }
    }

    #[inline]
    const fn vbp_bit_length(&self) -> u32 {
        let n = (self.vbd & 0x0F) as u32;
        if n == 0 {
            16
        } else {
            n
        }
    }

    fn vbp_advance(&mut self) {
        let total = u32::from(self.vbit) + self.vbp_bit_length();
        self.vda = self.vda.wrapping_add(total >> 3) & 0x00FF_FFFF;
        self.vbit = (total & 7) as u8;
    }

    /// Reads 16 bits from the variable-length bit stream at `(vda, vbit)`.
    fn vbp_read_word(&self, rom: &[u8]) -> u16 {
        let a0 = self.vda;
        let a1 = a0.wrapping_add(1) & 0x00FF_FFFF;
        let a2 = a0.wrapping_add(2) & 0x00FF_FFFF;
        let b0 = u32::from(self.read_rom((a0 >> 16) as u8, a0 as u16, rom));
        let b1 = u32::from(self.read_rom((a1 >> 16) as u8, a1 as u16, rom));
        let b2 = u32::from(self.read_rom((a2 >> 16) as u8, a2 as u16, rom));
        let raw24 = b0 | (b1 << 8) | (b2 << 16);
        ((raw24 >> self.vbit) & 0xFFFF) as u16
    }

    /// Advances the internal SA-1 H/V timer counter by `master_cycles`.
    fn tick_timer(&mut self, master_cycles: u32) {
        self.timer_dot_accum = self.timer_dot_accum.saturating_add(master_cycles);
        while self.timer_dot_accum >= 4 {
            self.timer_dot_accum -= 4;
            let linear = (self.tmc & 0x80) != 0;
            if linear {
                let full = ((u32::from(self.v_counter) << 9) | u32::from(self.h_counter))
                    .wrapping_add(1)
                    & 0x3_FFFF;
                self.h_counter = (full & 0x01FF) as u16;
                self.v_counter = ((full >> 9) & 0x01FF) as u16;
            } else {
                self.h_counter += 1;
                if self.h_counter >= 341 {
                    self.h_counter = 0;
                    self.v_counter += 1;
                    if self.v_counter >= 262 {
                        self.v_counter = 0;
                    }
                }
            }

            let h_en = (self.tmc & 0x01) != 0;
            let v_en = (self.tmc & 0x02) != 0;
            if h_en || v_en {
                let h_match = !h_en || self.h_counter == self.hcnt_target;
                let v_match = !v_en || self.v_counter == self.vcnt_target;
                if h_match && v_match && (h_en || self.h_counter == 0) {
                    self.sa1_timer_irq_flag = true;
                }
            }
        }
    }

    // ---- Shared & Side-Specific MMIO Handlers ($2200..=$23FF) ----

    fn read_mmio(&mut self, addr: u16, rom: &[u8], from_sa1: bool) -> u8 {
        match addr {
            // $2300 SFR (SNES CPU Flag Read)
            0x2300 => {
                (u8::from(self.snes_irq_flag) << 7)
                    | (self.scnt & 0x40)
                    | (u8::from(self.cc_dma_irq_flag) << 5)
                    | (self.scnt & 0x10)
                    | (self.scnt & 0x0F)
            }
            // $2301 CFR (SA-1 CPU Flag Read)
            0x2301 => {
                (u8::from(self.sa1_irq_flag) << 7)
                    | (u8::from(self.sa1_timer_irq_flag) << 6)
                    | (u8::from(self.sa1_dma_irq_flag) << 5)
                    | (u8::from(self.sa1_nmi_flag) << 4)
                    | (self.ccnt & 0x0F)
            }
            // $2302..=$2305 HCR / VCR (SA-1 H/V Timer Read; reading $2302 latches both)
            0x2302 => {
                self.h_latch = self.h_counter;
                self.v_latch = self.v_counter;
                (self.h_latch & 0xFF) as u8
            }
            0x2303 => ((self.h_latch >> 8) & 0x01) as u8,
            0x2304 => (self.v_latch & 0xFF) as u8,
            0x2305 => ((self.v_latch >> 8) & 0x01) as u8,
            // $2306..=$230A MR0..MR4 (40-bit arithmetic result)
            0x2306 => (self.mr & 0xFF) as u8,
            0x2307 => ((self.mr >> 8) & 0xFF) as u8,
            0x2308 => ((self.mr >> 16) & 0xFF) as u8,
            0x2309 => ((self.mr >> 24) & 0xFF) as u8,
            0x230A => ((self.mr >> 32) & 0xFF) as u8,
            // $230B OF (Arithmetic overflow flag)
            0x230B => u8::from(self.mof) << 7,
            // $230C/$230D VDP (Variable-length bit data read)
            0x230C => (self.vbp_read_word(rom) & 0xFF) as u8,
            0x230D => {
                let hi = ((self.vbp_read_word(rom) >> 8) & 0xFF) as u8;
                if from_sa1 && (self.vbd & 0x80) != 0 {
                    self.vbp_advance();
                }
                hi
            }
            // $230E VC (Version code)
            0x230E => 0x23,
            _ => 0x00,
        }
    }

    fn peek_mmio(&self, addr: u16, rom: &[u8]) -> u8 {
        match addr {
            0x2300 => {
                (u8::from(self.snes_irq_flag) << 7)
                    | (self.scnt & 0x40)
                    | (u8::from(self.cc_dma_irq_flag) << 5)
                    | (self.scnt & 0x10)
                    | (self.scnt & 0x0F)
            }
            0x2301 => {
                (u8::from(self.sa1_irq_flag) << 7)
                    | (u8::from(self.sa1_timer_irq_flag) << 6)
                    | (u8::from(self.sa1_dma_irq_flag) << 5)
                    | (u8::from(self.sa1_nmi_flag) << 4)
                    | (self.ccnt & 0x0F)
            }
            0x2302 => (self.h_latch & 0xFF) as u8,
            0x2303 => ((self.h_latch >> 8) & 0x01) as u8,
            0x2304 => (self.v_latch & 0xFF) as u8,
            0x2305 => ((self.v_latch >> 8) & 0x01) as u8,
            0x2306 => (self.mr & 0xFF) as u8,
            0x2307 => ((self.mr >> 8) & 0xFF) as u8,
            0x2308 => ((self.mr >> 16) & 0xFF) as u8,
            0x2309 => ((self.mr >> 24) & 0xFF) as u8,
            0x230A => ((self.mr >> 32) & 0xFF) as u8,
            0x230B => u8::from(self.mof) << 7,
            0x230C => (self.vbp_read_word(rom) & 0xFF) as u8,
            0x230D => ((self.vbp_read_word(rom) >> 8) & 0xFF) as u8,
            0x230E => 0x23,
            _ => 0x00,
        }
    }

    fn write_mmio(&mut self, addr: u16, val: u8, rom: &[u8]) {
        match addr {
            // $2200 CCNT (SNES -> SA-1 control)
            0x2200 => {
                let was_reset = self.sa1_in_reset();
                self.ccnt = val;
                if was_reset && !self.sa1_in_reset() {
                    self.sa1_reset_trigger = true;
                }
                if (val & 0x80) != 0 {
                    self.sa1_irq_flag = true;
                }
                if (val & 0x10) != 0 {
                    self.sa1_nmi_flag = true;
                    if (self.cie & 0x10) != 0 {
                        self.sa1_nmi_trigger = true;
                    }
                }
            }
            // $2201 SIE (SNES IRQ enable)
            0x2201 => self.sie = val & 0xA0,
            // $2202 SIC (SNES IRQ clear)
            0x2202 => {
                if (val & 0x80) != 0 {
                    self.snes_irq_flag = false;
                }
                if (val & 0x20) != 0 {
                    self.cc_dma_irq_flag = false;
                }
            }
            // $2203/$2204 CRV
            0x2203 => self.crv = (self.crv & 0xFF00) | u16::from(val),
            0x2204 => self.crv = (self.crv & 0x00FF) | (u16::from(val) << 8),
            // $2205/$2206 CNV
            0x2205 => self.cnv = (self.cnv & 0xFF00) | u16::from(val),
            0x2206 => self.cnv = (self.cnv & 0x00FF) | (u16::from(val) << 8),
            // $2207/$2208 CIV
            0x2207 => self.civ = (self.civ & 0xFF00) | u16::from(val),
            0x2208 => self.civ = (self.civ & 0x00FF) | (u16::from(val) << 8),
            // $2209 SCNT (SA-1 -> SNES control)
            0x2209 => {
                let prev_sw = self.scnt & 0x50;
                self.scnt = val;
                if (val & 0x50) != prev_sw {
                    self.bus_map_dirty = true;
                }
                if (val & 0x80) != 0 {
                    self.snes_irq_flag = true;
                }
            }
            // $220A CIE (SA-1 IRQ/NMI enable)
            0x220A => self.cie = val & 0xF0,
            // $220B CIC (SA-1 IRQ/NMI clear)
            0x220B => {
                if (val & 0x80) != 0 {
                    self.sa1_irq_flag = false;
                }
                if (val & 0x40) != 0 {
                    self.sa1_timer_irq_flag = false;
                }
                if (val & 0x20) != 0 {
                    self.sa1_dma_irq_flag = false;
                }
                if (val & 0x10) != 0 {
                    self.sa1_nmi_flag = false;
                }
            }
            // $220C/$220D SNV (SNES NMI vector override)
            0x220C => self.snv = (self.snv & 0xFF00) | u16::from(val),
            0x220D => self.snv = (self.snv & 0x00FF) | (u16::from(val) << 8),
            // $220E/$220F SIV (SNES IRQ vector override)
            0x220E => self.siv = (self.siv & 0xFF00) | u16::from(val),
            0x220F => self.siv = (self.siv & 0x00FF) | (u16::from(val) << 8),

            // $2210..=$2215 Timer control
            0x2210 => self.tmc = val & 0x83,
            0x2211 => {
                self.h_counter = 0;
                self.v_counter = 0;
                self.timer_dot_accum = 0;
            }
            0x2212 => self.hcnt_target = (self.hcnt_target & 0x0100) | u16::from(val),
            0x2213 => self.hcnt_target = (self.hcnt_target & 0x00FF) | (u16::from(val & 1) << 8),
            0x2214 => self.vcnt_target = (self.vcnt_target & 0x0100) | u16::from(val),
            0x2215 => self.vcnt_target = (self.vcnt_target & 0x00FF) | (u16::from(val & 1) << 8),

            // $2220..=$2223 MMC ROM bank registers
            0x2220..=0x2223 => {
                let idx = usize::from(addr - 0x2220);
                let masked = val & 0x87;
                if self.mmc[idx] != masked {
                    self.mmc[idx] = masked;
                    self.bus_map_dirty = true;
                }
            }
            // $2224..=$222A RAM banking & write protection
            0x2224 => self.sbm = val & 0x1F,
            0x2225 => self.bmap = val,
            0x2226 => self.sbwe = val & 0x80,
            0x2227 => self.cbwe = val & 0x80,
            0x2228 => self.bwpa = val & 0x0F,
            0x2229 => self.siwp = val,
            0x222A => self.ciwp = val,

            // $2230..=$223F DMA & Character Conversion
            0x2230 => {
                self.dcnt = val;
                if (val & 0x80) == 0 {
                    self.cc1_active = false;
                }
            }
            0x2231 => {
                self.cdma = val & 0x1F;
                if (val & 0x80) != 0 {
                    self.cc1_active = false;
                }
            }
            0x2232 => self.dsa = (self.dsa & 0xFFFF00) | u32::from(val),
            0x2233 => self.dsa = (self.dsa & 0xFF00FF) | (u32::from(val) << 8),
            0x2234 => self.dsa = (self.dsa & 0x00FFFF) | (u32::from(val) << 16),
            0x2235 => {
                self.dda = (self.dda & 0xFFFF00) | u32::from(val);
                self.cc2_line = 0;
            }
            0x2236 => {
                self.dda = (self.dda & 0xFF00FF) | (u32::from(val) << 8);
                self.cc2_line = 0;
                if (self.dcnt & 0x80) != 0 {
                    if (self.dcnt & 0x20) != 0 {
                        // Character Conversion DMA
                        if (self.dcnt & 0x10) == 0 {
                            // CC1: armed! Notify SNES via CC-DMA IRQ flag.
                            self.cc1_active = true;
                            self.cc_dma_irq_flag = true;
                        }
                    } else if (self.dcnt & 0x04) == 0 {
                        // Normal DMA to I-RAM triggers on $2236 write!
                        self.run_normal_dma(rom);
                    }
                }
            }
            0x2237 => {
                self.dda = (self.dda & 0x00FFFF) | (u32::from(val) << 16);
                if (self.dcnt & 0xA4) == 0x84 {
                    // Normal DMA to BW-RAM triggers on $2237 write!
                    self.run_normal_dma(rom);
                }
            }
            0x2238 => self.dtc = (self.dtc & 0xFF00) | u16::from(val),
            0x2239 => self.dtc = (self.dtc & 0x00FF) | (u16::from(val) << 8),
            0x223F => self.bbf = val & 0x80,
            // $2240..=$224F BRF (CC2 Bitmap Register File)
            0x2240..=0x224F => {
                let idx = usize::from(addr - 0x2240);
                self.brf[idx] = val;
                if addr == 0x2247 {
                    self.run_cc2_row(false);
                } else if addr == 0x224F {
                    self.run_cc2_row(true);
                }
            }

            // $2250..=$2254 Hardware Arithmetic
            0x2250 => {
                self.mcnt = val & 0x03;
                if (val & 0x02) != 0 {
                    // Selecting cumulative sum mode resets the 40-bit accumulator & overflow flag.
                    self.mr = 0;
                    self.mof = false;
                }
            }
            0x2251 => self.ma = (self.ma & 0xFF00) | u16::from(val),
            0x2252 => self.ma = (self.ma & 0x00FF) | (u16::from(val) << 8),
            0x2253 => self.mb = (self.mb & 0xFF00) | u16::from(val),
            0x2254 => {
                self.mb = (self.mb & 0x00FF) | (u16::from(val) << 8);
                self.execute_arithmetic();
            }

            // $2258..=$225B Variable-Length Bit Processing
            0x2258 => {
                self.vbd = val & 0x8F;
                if (val & 0x80) == 0 {
                    // Fixed mode: writing $2258 advances the bit pointer immediately.
                    self.vbp_advance();
                }
            }
            0x2259 => self.vda = (self.vda & 0xFFFF00) | u32::from(val),
            0x225A => self.vda = (self.vda & 0xFF00FF) | (u32::from(val) << 8),
            0x225B => {
                self.vda = (self.vda & 0x00FFFF) | (u32::from(val) << 16);
                self.vbit = 0;
            }
            _ => {}
        }
    }
}

/// Zero-cost monomorphized 24-bit [`Bus65816`] adapter for the SA-1's internal 10.74 MHz 65C816 CPU.
struct Sa1Bus<'a> {
    state: &'a mut Sa1State,
    rom: &'a [u8],
}

impl Bus65816 for Sa1Bus<'_> {
    #[inline]
    fn read(&mut self, addr: u32) -> u8 {
        let bank = ((addr >> 16) & 0xFF) as u8;
        let off = (addr & 0xFFFF) as u16;
        match bank {
            0x00..=0x3F | 0x80..=0xBF => match off {
                0x0000..=0x07FF => self.state.iram[usize::from(off)],
                0x2200..=0x23FF => self.state.read_mmio(off, self.rom, true),
                0x3000..=0x37FF => self.state.iram[usize::from(off - 0x3000)],
                0x6000..=0x7FFF => {
                    if (self.state.bmap & 0x80) != 0 {
                        let v_addr =
                            (usize::from(self.state.bmap & 0x7F) << 13) | usize::from(off & 0x1FFF);
                        self.state.read_bwram_bitmap(v_addr)
                    } else {
                        let b_addr =
                            (usize::from(self.state.bmap & 0x1F) << 13) | usize::from(off & 0x1FFF);
                        self.state.read_bwram_raw(b_addr)
                    }
                }
                0x8000..=0xFFFF => self.state.read_rom(bank, off, self.rom),
                _ => 0x00,
            },
            0x40..=0x43 => {
                let b_addr = (usize::from(bank - 0x40) << 16) | usize::from(off);
                self.state.read_bwram_raw(b_addr)
            }
            0x60..=0x6F => {
                let v_addr = (usize::from(bank - 0x60) << 16) | usize::from(off);
                self.state.read_bwram_bitmap(v_addr)
            }
            0xC0..=0xFF => self.state.read_rom(bank, off, self.rom),
            _ => 0x00,
        }
    }

    #[inline]
    fn write(&mut self, addr: u32, val: u8) {
        let bank = ((addr >> 16) & 0xFF) as u8;
        let off = (addr & 0xFFFF) as u16;
        match bank {
            0x00..=0x3F | 0x80..=0xBF => match off {
                0x0000..=0x07FF => {
                    let idx = usize::from(off);
                    if Sa1State::iram_block_writable(self.state.ciwp, idx) {
                        self.state.iram[idx] = val;
                    }
                }
                0x2200..=0x23FF => self.state.write_mmio(off, val, self.rom),
                0x3000..=0x37FF => {
                    let idx = usize::from(off - 0x3000);
                    if Sa1State::iram_block_writable(self.state.ciwp, idx) {
                        self.state.iram[idx] = val;
                    }
                }
                0x6000..=0x7FFF => {
                    if (self.state.bmap & 0x80) != 0 {
                        let v_addr =
                            (usize::from(self.state.bmap & 0x7F) << 13) | usize::from(off & 0x1FFF);
                        self.state.write_bwram_bitmap(v_addr, val);
                    } else {
                        let b_addr =
                            (usize::from(self.state.bmap & 0x1F) << 13) | usize::from(off & 0x1FFF);
                        if self.state.sa1_can_write_bwram(b_addr) {
                            self.state.write_bwram_raw(b_addr, val);
                        }
                    }
                }
                _ => {}
            },
            0x40..=0x43 => {
                let b_addr = (usize::from(bank - 0x40) << 16) | usize::from(off);
                if self.state.sa1_can_write_bwram(b_addr) {
                    self.state.write_bwram_raw(b_addr, val);
                }
            }
            0x60..=0x6F => {
                let v_addr = (usize::from(bank - 0x60) << 16) | usize::from(off);
                self.state.write_bwram_bitmap(v_addr, val);
            }
            _ => {}
        }
    }

    #[inline]
    fn peek(&self, addr: u32) -> u8 {
        let bank = ((addr >> 16) & 0xFF) as u8;
        let off = (addr & 0xFFFF) as u16;
        match bank {
            0x00..=0x3F | 0x80..=0xBF => match off {
                0x0000..=0x07FF => self.state.iram[usize::from(off)],
                0x2200..=0x23FF => self.state.peek_mmio(off, self.rom),
                0x3000..=0x37FF => self.state.iram[usize::from(off - 0x3000)],
                0x6000..=0x7FFF => {
                    if (self.state.bmap & 0x80) != 0 {
                        let v_addr =
                            (usize::from(self.state.bmap & 0x7F) << 13) | usize::from(off & 0x1FFF);
                        self.state.read_bwram_bitmap(v_addr)
                    } else {
                        let b_addr =
                            (usize::from(self.state.bmap & 0x1F) << 13) | usize::from(off & 0x1FFF);
                        self.state.read_bwram_raw(b_addr)
                    }
                }
                0x8000..=0xFFFF => self.state.read_rom(bank, off, self.rom),
                _ => 0x00,
            },
            0x40..=0x43 => {
                let b_addr = (usize::from(bank - 0x40) << 16) | usize::from(off);
                self.state.read_bwram_raw(b_addr)
            }
            0x60..=0x6F => {
                let v_addr = (usize::from(bank - 0x60) << 16) | usize::from(off);
                self.state.read_bwram_bitmap(v_addr)
            }
            0xC0..=0xFF => self.state.read_rom(bank, off, self.rom),
            _ => 0x00,
        }
    }

    #[inline]
    fn read_vector(&mut self, addr: u32) -> u8 {
        match addr as u16 {
            vectors::RESET => (self.state.crv & 0xFF) as u8,
            0xFFFD => (self.state.crv >> 8) as u8,
            vectors::NATIVE_NMI | vectors::EMUL_NMI => (self.state.cnv & 0xFF) as u8,
            0xFFEB | 0xFFFB => (self.state.cnv >> 8) as u8,
            vectors::NATIVE_IRQ | vectors::EMUL_IRQ => (self.state.civ & 0xFF) as u8,
            0xFFEF | 0xFFFF => (self.state.civ >> 8) as u8,
            _ => self.read(addr),
        }
    }
}

/// Read-only peek bus for side-effect-free SA-1 disassembly.
struct Sa1PeekBus<'a> {
    state: &'a Sa1State,
    rom: &'a [u8],
}

impl Bus65816 for Sa1PeekBus<'_> {
    fn read(&mut self, addr: u32) -> u8 {
        self.peek(addr)
    }

    fn write(&mut self, _addr: u32, _val: u8) {}

    fn peek(&self, addr: u32) -> u8 {
        let bank = ((addr >> 16) & 0xFF) as u8;
        let off = (addr & 0xFFFF) as u16;
        match bank {
            0x00..=0x3F | 0x80..=0xBF => match off {
                0x0000..=0x07FF => self.state.iram[usize::from(off)],
                0x2200..=0x23FF => self.state.peek_mmio(off, self.rom),
                0x3000..=0x37FF => self.state.iram[usize::from(off - 0x3000)],
                0x6000..=0x7FFF => {
                    if (self.state.bmap & 0x80) != 0 {
                        let v_addr =
                            (usize::from(self.state.bmap & 0x7F) << 13) | usize::from(off & 0x1FFF);
                        self.state.read_bwram_bitmap(v_addr)
                    } else {
                        let b_addr =
                            (usize::from(self.state.bmap & 0x1F) << 13) | usize::from(off & 0x1FFF);
                        self.state.read_bwram_raw(b_addr)
                    }
                }
                0x8000..=0xFFFF => self.state.read_rom(bank, off, self.rom),
                _ => 0x00,
            },
            0x40..=0x43 => {
                let b_addr = (usize::from(bank - 0x40) << 16) | usize::from(off);
                self.state.read_bwram_raw(b_addr)
            }
            0x60..=0x6F => {
                let v_addr = (usize::from(bank - 0x60) << 16) | usize::from(off);
                self.state.read_bwram_bitmap(v_addr)
            }
            0xC0..=0xFF => self.state.read_rom(bank, off, self.rom),
            _ => 0x00,
        }
    }
}

/// Complete SNES SA-1 Coprocessor reusing [`wasmulator_cpu_65816::Cpu65816`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sa1 {
    /// SA-1 internal 10.74 MHz WDC 65C816 CPU core.
    pub cpu: Cpu65816,
    state: Sa1State,
}

impl Default for Sa1 {
    fn default() -> Self {
        Self::new(SA1_DEFAULT_BWRAM_BYTES)
    }
}

impl Sa1 {
    /// Constructs a new SA-1 coprocessor with `bwram_bytes` of BW-RAM (clamped to `8 KiB..=256 KiB`).
    pub fn new(bwram_bytes: usize) -> Self {
        Self {
            cpu: Cpu65816::new(),
            state: Sa1State::new(bwram_bytes),
        }
    }

    /// Resets SA-1 CPU and control registers (`hard` also clears BW-RAM; soft preserves BW-RAM).
    pub fn reset(&mut self, hard: bool) {
        self.cpu = Cpu65816::new();
        self.state.reset(hard);
    }

    /// Advances the SA-1 coprocessor by `master_cycles` (21.477 MHz SNES master clock).
    ///
    /// Runs the internal 65C816 at 10.74 MHz (1 SA-1 cycle = 2 master cycles, 3× SNES CPU)
    /// whenever SA-1 is not held in reset (`CCNT` bit 5) or wait (`CCNT` bit 6).
    #[inline]
    pub fn step(&mut self, master_cycles: u32, rom: &[u8]) {
        self.state.tick_timer(master_cycles);

        if self.state.sa1_reset_trigger {
            self.state.sa1_reset_trigger = false;
            let mut bus = Sa1Bus {
                state: &mut self.state,
                rom,
            };
            self.cpu.reset(&mut bus);
            self.state.master_cycle_budget = 0;
        }

        if self.state.sa1_nmi_trigger {
            self.state.sa1_nmi_trigger = false;
            self.cpu.nmi();
        }

        if self.state.sa1_in_reset() || self.state.sa1_waiting() {
            self.state.master_cycle_budget = 0;
            return;
        }

        self.state.master_cycle_budget = self
            .state
            .master_cycle_budget
            .saturating_add(master_cycles as i32);

        let mut bus = Sa1Bus {
            state: &mut self.state,
            rom,
        };
        while bus.state.master_cycle_budget >= 2 {
            self.cpu.set_irq_line(bus.state.sa1_irq_pending());
            let cyc = u32::from(self.cpu.step(&mut bus));
            bus.state.master_cycle_budget -= (cyc as i32) * 2;
            if bus.state.sa1_in_reset() || bus.state.sa1_waiting() {
                bus.state.master_cycle_budget = 0;
                break;
            }
        }
        self.cpu.set_irq_line(bus.state.sa1_irq_pending());
    }

    /// Returns `true` when SA-1 is asserting an IRQ line to the SNES main 5A22 CPU.
    #[inline]
    pub const fn snes_irq_pending(&self) -> bool {
        self.state.snes_irq_pending()
    }

    /// Returns `true` if SNES `$00:FFEA..=$00:FFEB` (NMI) or `$00:FFEE..=$00:FFEF` (IRQ) vector
    /// override is currently enabled via `SCNT` (`$2209`).
    #[inline]
    pub const fn snes_vector_override(&self, addr: u16) -> Option<u8> {
        match addr {
            0xFFEA if (self.state.scnt & 0x10) != 0 => Some((self.state.snv & 0xFF) as u8),
            0xFFEB if (self.state.scnt & 0x10) != 0 => Some((self.state.snv >> 8) as u8),
            0xFFEE if (self.state.scnt & 0x40) != 0 => Some((self.state.siv & 0xFF) as u8),
            0xFFEF if (self.state.scnt & 0x40) != 0 => Some((self.state.siv >> 8) as u8),
            _ => None,
        }
    }

    /// Returns `true` when either `NVSW` or `IVSW` SNES vector override is active.
    #[inline]
    pub const fn any_snes_vector_override(&self) -> bool {
        (self.state.scnt & 0x50) != 0
    }

    /// Consumes and returns whether MMC or vector-override mappings changed since last bus rebuild.
    #[inline]
    pub fn take_bus_map_dirty(&mut self) -> bool {
        let d = self.state.bus_map_dirty;
        self.state.bus_map_dirty = false;
        d
    }

    /// Maps a 24-bit SNES/SA-1 ROM address through `CXB`/`DXB`/`EXB`/`FXB`.
    #[inline]
    pub fn map_rom_offset(&self, bank: u8, addr: u16, rom_len: usize) -> usize {
        self.state.map_rom_offset(bank, addr, rom_len)
    }

    // ---- SNES-Side Bus Accessors ----

    /// SNES CPU read from SA-1 MMIO (`$2200..=$23FF`).
    #[inline]
    pub fn snes_read_mmio(&mut self, addr: u16, rom: &[u8]) -> u8 {
        self.state.read_mmio(addr, rom, false)
    }

    /// Side-effect-free peek of SA-1 MMIO (`$2200..=$23FF`).
    #[inline]
    pub fn peek_mmio(&self, addr: u16, rom: &[u8]) -> u8 {
        self.state.peek_mmio(addr, rom)
    }

    /// SNES CPU write to SA-1 MMIO (`$2200..=$23FF`).
    #[inline]
    pub fn snes_write_mmio(&mut self, addr: u16, val: u8, rom: &[u8]) {
        self.state.write_mmio(addr, val, rom);
        if self.state.sa1_reset_trigger {
            self.state.sa1_reset_trigger = false;
            let mut bus = Sa1Bus {
                state: &mut self.state,
                rom,
            };
            self.cpu.reset(&mut bus);
            self.state.master_cycle_budget = 0;
        }
        if self.state.sa1_nmi_trigger {
            self.state.sa1_nmi_trigger = false;
            self.cpu.nmi();
        }
    }

    /// SNES CPU read from 2 KiB shared I-RAM (`$3000..=$37FF`, offset `0..2048`).
    #[inline]
    pub fn snes_read_iram(&self, offset: usize) -> u8 {
        self.state.iram[offset & (SA1_IRAM_BYTES - 1)]
    }

    /// SNES CPU write to 2 KiB shared I-RAM (gated by `SIWP` `$2229`).
    #[inline]
    pub fn snes_write_iram(&mut self, offset: usize, val: u8) {
        let idx = offset & (SA1_IRAM_BYTES - 1);
        if Sa1State::iram_block_writable(self.state.siwp, idx) {
            self.state.iram[idx] = val;
        }
    }

    /// SNES CPU read from linear BW-RAM (`$40..=$43:0000..=$FFFF`), intercepting CC1 when active.
    #[inline]
    pub fn snes_read_bwram_linear(&self, offset: usize) -> u8 {
        if self.state.cc1_active {
            self.state.read_cc1_converted(offset)
        } else {
            self.state.read_bwram_raw(offset)
        }
    }

    /// SNES CPU write to linear BW-RAM (gated by `SBWE`/`BWPA`).
    #[inline]
    pub fn snes_write_bwram_linear(&mut self, offset: usize, val: u8) {
        if self.state.snes_can_write_bwram(offset) {
            self.state.write_bwram_raw(offset, val);
        }
    }

    /// SNES CPU read from banked 8 KiB BW-RAM window (`$6000..=$7FFF`, bank from `SBM` `$2224`).
    #[inline]
    pub fn snes_read_bwram_window(&self, addr: u16) -> u8 {
        let offset = (usize::from(self.state.sbm & 0x1F) << 13) | usize::from(addr & 0x1FFF);
        self.snes_read_bwram_linear(offset)
    }

    /// SNES CPU write to banked 8 KiB BW-RAM window (`$6000..=$7FFF`).
    #[inline]
    pub fn snes_write_bwram_window(&mut self, addr: u16, val: u8) {
        let offset = (usize::from(self.state.sbm & 0x1F) << 13) | usize::from(addr & 0x1FFF);
        self.snes_write_bwram_linear(offset, val);
    }

    // ---- Direct RAM & Persistence Accessors ----

    #[inline]
    pub const fn iram(&self) -> &[u8; SA1_IRAM_BYTES] {
        &self.state.iram
    }

    #[inline]
    pub fn bwram(&self) -> &[u8] {
        &self.state.bwram
    }

    #[inline]
    pub fn bwram_mut(&mut self) -> &mut [u8] {
        self.state.bwram_dirty = true;
        &mut self.state.bwram
    }

    #[inline]
    pub const fn bwram_dirty(&self) -> bool {
        self.state.bwram_dirty
    }

    #[inline]
    pub fn clear_bwram_dirty(&mut self) {
        self.state.bwram_dirty = false;
    }

    pub fn load_bwram(&mut self, data: &[u8]) {
        self.state.bwram.fill(0);
        let n = data.len().min(self.state.bwram.len());
        self.state.bwram[..n].copy_from_slice(&data[..n]);
        self.state.bwram_dirty = false;
    }

    /// Side-effect-free SA-1 65C816 disassembly at `(pbr, pc)`.
    pub fn disassemble_at(&self, pbr: u8, pc: u16, rom: &[u8]) -> DisassembledInstruction {
        let peek = Sa1PeekBus {
            state: &self.state,
            rom,
        };
        disassemble_at(&peek, pbr, pc, self.cpu.flag_m(), self.cpu.flag_x())
    }

    /// Produces structured SA-1 CPU & hardware register entries for `DebugInspector`.
    pub fn debug_registers(&self) -> Vec<RegisterEntry> {
        vec![
            RegisterEntry::new("SA1_PC", self.cpu.pc24(), 24),
            RegisterEntry::new("SA1_A", u32::from(self.cpu.a()), 16),
            RegisterEntry::new("SA1_X", u32::from(self.cpu.x()), 16),
            RegisterEntry::new("SA1_Y", u32::from(self.cpu.y()), 16),
            RegisterEntry::new("SA1_S", u32::from(self.cpu.s()), 16),
            RegisterEntry::new("SA1_D", u32::from(self.cpu.d()), 16),
            RegisterEntry::new("SA1_DBR", u32::from(self.cpu.dbr()), 8),
            RegisterEntry::new("SA1_P", u32::from(self.cpu.p()), 8),
            RegisterEntry::new("SA1_E", u32::from(self.cpu.emulation()), 1),
            RegisterEntry::new("CCNT", u32::from(self.state.ccnt), 8),
            RegisterEntry::new("SCNT", u32::from(self.state.scnt), 8),
            RegisterEntry::new("CXB", u32::from(self.state.mmc[0]), 8),
            RegisterEntry::new("DXB", u32::from(self.state.mmc[1]), 8),
            RegisterEntry::new("EXB", u32::from(self.state.mmc[2]), 8),
            RegisterEntry::new("FXB", u32::from(self.state.mmc[3]), 8),
            RegisterEntry::new("SBM", u32::from(self.state.sbm), 8),
            RegisterEntry::new("BMAP", u32::from(self.state.bmap), 8),
            RegisterEntry::new("MR_LO", (self.state.mr & 0xFFFF_FFFF) as u32, 32),
            RegisterEntry::new("MR_HI", ((self.state.mr >> 32) & 0xFF) as u32, 8),
            RegisterEntry::new("VDA", self.state.vda, 24),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sa1_arithmetic_mul_div_and_40bit_cumulative_sum() {
        let mut sa1 = Sa1::new(65536);
        let rom = vec![0u8; 0x8000];

        // 1. 16x16 signed multiply: -1234 * 567 = -699_678
        sa1.snes_write_mmio(0x2250, 0x00, &rom);
        sa1.snes_write_mmio(0x2251, (-1234i16 as u16) as u8, &rom);
        sa1.snes_write_mmio(0x2252, ((-1234i16 as u16) >> 8) as u8, &rom);
        sa1.snes_write_mmio(0x2253, (567u16) as u8, &rom);
        sa1.snes_write_mmio(0x2254, (567u16 >> 8) as u8, &rom);
        let res = u32::from_le_bytes([
            sa1.snes_read_mmio(0x2306, &rom),
            sa1.snes_read_mmio(0x2307, &rom),
            sa1.snes_read_mmio(0x2308, &rom),
            sa1.snes_read_mmio(0x2309, &rom),
        ]) as i32;
        assert_eq!(res, -1234 * 567);
        assert_eq!(sa1.snes_read_mmio(0x230A, &rom), 0xFF);

        // 2. 16/16 floored divide: -7 / 3 -> q = -3, r = 2
        sa1.snes_write_mmio(0x2250, 0x01, &rom);
        sa1.snes_write_mmio(0x2251, (-7i16 as u16) as u8, &rom);
        sa1.snes_write_mmio(0x2252, ((-7i16 as u16) >> 8) as u8, &rom);
        sa1.snes_write_mmio(0x2253, 3, &rom);
        sa1.snes_write_mmio(0x2254, 0, &rom);
        let quot = i16::from_le_bytes([
            sa1.snes_read_mmio(0x2306, &rom),
            sa1.snes_read_mmio(0x2307, &rom),
        ]);
        let rem = u16::from_le_bytes([
            sa1.snes_read_mmio(0x2308, &rom),
            sa1.snes_read_mmio(0x2309, &rom),
        ]);
        assert_eq!(quot, -3);
        assert_eq!(rem, 2);

        // 3. 40-bit cumulative sum (MAC)
        sa1.snes_write_mmio(0x2250, 0x02, &rom); // Clears MR=0
        for &(a, b) in &[(1000i16, 2000i16), (30000, 30000), (-500, 100)] {
            sa1.snes_write_mmio(0x2251, (a as u16) as u8, &rom);
            sa1.snes_write_mmio(0x2252, ((a as u16) >> 8) as u8, &rom);
            sa1.snes_write_mmio(0x2253, (b as u16) as u8, &rom);
            sa1.snes_write_mmio(0x2254, ((b as u16) >> 8) as u8, &rom);
        }
        let mut mr_bytes = [0u8; 8];
        for (i, slot) in mr_bytes.iter_mut().enumerate().take(5) {
            *slot = sa1.snes_read_mmio(0x2306 + i as u16, &rom);
        }
        let got = sign_extend_40(u64::from_le_bytes(mr_bytes));
        assert_eq!(got, 1000 * 2000 + 30000 * 30000 - 500 * 100);
        assert_eq!(sa1.snes_read_mmio(0x230B, &rom), 0x00);
    }

    #[test]
    fn sa1_variable_length_bit_processing_and_cc1_cc2_dma() {
        let mut sa1 = Sa1::new(65536);
        let mut rom = vec![0u8; 0x8000];
        // Put recognizable bit pattern at $C0:0000 (ROM offset 0): 0xD5, 0x3A, 0x9F, 0x01
        rom[0..4].copy_from_slice(&[0xD5, 0x3A, 0x9F, 0x01]);

        // Set VDA = $C0:0000
        sa1.snes_write_mmio(0x2259, 0x00, &rom);
        sa1.snes_write_mmio(0x225A, 0x00, &rom);
        sa1.snes_write_mmio(0x225B, 0xC0, &rom);
        // Read initial 16 bits = 0x3AD5
        let w0 = u16::from_le_bytes([
            sa1.snes_read_mmio(0x230C, &rom),
            sa1.snes_read_mmio(0x230D, &rom),
        ]);
        assert_eq!(w0, 0x3AD5);
        // Fixed mode shift by 4 bits -> (0x9F3AD5 >> 4) & 0xFFFF = 0xF3AD
        sa1.snes_write_mmio(0x2258, 0x04, &rom);
        let w1 = u16::from_le_bytes([
            sa1.snes_read_mmio(0x230C, &rom),
            sa1.snes_read_mmio(0x230D, &rom),
        ]);
        assert_eq!(w1, 0xF3AD);

        // CC2 2bpp test: 8 pixels [0,1,2,3,3,2,1,0] -> plane0 = 0b0101_1010 (0x5A), plane1 = 0b0011_1100 (0x3C)
        sa1.snes_write_mmio(0x2230, 0xB0, &rom); // DMAEN=1, CDEN=1, CDSEL=1 (CC2)
        sa1.snes_write_mmio(0x2231, 0x02, &rom); // 2bpp
        sa1.snes_write_mmio(0x2235, 0x00, &rom);
        sa1.snes_write_mmio(0x2236, 0x01, &rom); // DDA = $0100 in I-RAM
        let row_pixels = [0u8, 1, 2, 3, 3, 2, 1, 0];
        for (i, &p) in row_pixels.iter().enumerate() {
            sa1.snes_write_mmio(0x2240 + i as u16, p, &rom);
        }
        assert_eq!(sa1.snes_read_iram(0x0100), 0x5A);
        assert_eq!(sa1.snes_read_iram(0x0101), 0x3C);

        // CC1 4bpp test: write 8x8 tile row 0 in BW-RAM at offset 0 (4bpp: 2 pixels/byte -> 4 bytes)
        sa1.snes_write_mmio(0x2226, 0x80, &rom); // SBWE enable
        for x in 0..4usize {
            let lo = row_pixels[x * 2];
            let hi = row_pixels[x * 2 + 1];
            sa1.snes_write_bwram_linear(x, lo | (hi << 4));
        }
        sa1.snes_write_mmio(0x2230, 0xA0, &rom); // DMAEN=1, CDEN=1, CDSEL=0 (CC1)
        sa1.snes_write_mmio(0x2231, 0x01, &rom); // 4bpp, 1 tile/row
        sa1.snes_write_mmio(0x2232, 0x00, &rom);
        sa1.snes_write_mmio(0x2233, 0x00, &rom);
        sa1.snes_write_mmio(0x2234, 0x40, &rom); // DSA = $40:0000
        sa1.snes_write_mmio(0x2235, 0x00, &rom);
        sa1.snes_write_mmio(0x2236, 0x00, &rom); // Trigger CC1
        assert_eq!(sa1.snes_read_bwram_linear(0), 0x5A); // plane 0
        assert_eq!(sa1.snes_read_bwram_linear(1), 0x3C); // plane 1
        assert_eq!(sa1.snes_read_bwram_linear(16), 0x00); // plane 2
        assert_eq!(sa1.snes_read_bwram_linear(17), 0x00); // plane 3
        sa1.snes_write_mmio(0x2231, 0x80, &rom); // Terminate CC1
    }

    #[test]
    fn sa1_dual_65816_execution_iram_bwram_bitmap_and_serde() {
        let mut sa1 = Sa1::new(65536);
        let mut rom = vec![0xEAu8; 0x8000];
        // SA-1 program at $00:8000:
        //   LDA #$FF; STA $222A (CIWP=FF); LDA #$80; STA $2227 (CBWE=80)
        //   LDA #$42; STA $0010 (I-RAM $10 = $42)
        //   LDA #$0B; STA $600001 (4bpp bitmap pixel 1 = $B -> BW-RAM[0] high nibble = $B)
        //   LDA #$85; STA $2209 (SCNT: S-IRQ + msg 5)
        //   STP ($DB)
        let prog: &[u8] = &[
            0xA9, 0xFF, 0x8D, 0x2A, 0x22, // LDA #$FF; STA $222A
            0xA9, 0x80, 0x8D, 0x27, 0x22, // LDA #$80; STA $2227
            0xA9, 0x42, 0x8D, 0x10, 0x00, // LDA #$42; STA $0010
            0xA9, 0x0B, 0x8F, 0x01, 0x00, 0x60, // LDA #$0B; STA $600001
            0xA9, 0x85, 0x8D, 0x09, 0x22, // LDA #$85; STA $2209
            0xDB, // STP
        ];
        rom[0..prog.len()].copy_from_slice(prog);

        // SNES configures CRV = $8000, enables SIE bit 7, releases SA-1 reset.
        sa1.snes_write_mmio(0x2203, 0x00, &rom);
        sa1.snes_write_mmio(0x2204, 0x80, &rom);
        sa1.snes_write_mmio(0x2201, 0x80, &rom);
        sa1.snes_write_mmio(0x2200, 0x00, &rom); // Release reset!

        sa1.step(400, &rom);
        assert_eq!(sa1.snes_read_iram(0x0010), 0x42);
        assert_eq!(sa1.snes_read_bwram_linear(0), 0xB0);
        assert!(sa1.snes_irq_pending());
        assert_eq!(sa1.snes_read_mmio(0x2300, &rom), 0x85);
        assert!(!sa1.debug_registers().is_empty());

        let enc = postcard::to_allocvec(&sa1).unwrap();
        let dec: Sa1 = postcard::from_bytes(&enc).unwrap();
        assert_eq!(dec, sa1);
    }
}
