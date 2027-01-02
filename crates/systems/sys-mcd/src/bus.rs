// SPDX-License-Identifier: MIT
//! Sega Mega-CD / Sega CD Dual-68k System Bus Composition:
//! - [`McdExpansion`] implements `wasmulator_md::MdExpansionBus` (zero-overhead monomorphized
//!   hook over `MdExpandedBus` / `MdExpandedZ80BusView` with `$000000..=$3FFFFF` BIOS/PRG-RAM/
//!   Word-RAM, `$400000..=$7FFFFF` Backup RAM Cart, `$A12000..=$A1203F` Main Gate Array,
//!   authentic 1-word VDP DMA Word-RAM latency, and RF5C164 + CD-DA external audio latching).
//! - [`McdSubBus`] implements `wasmulator_cpu_m68k::BusM68k` for the `12.5 MHz` Sub-CPU
//!   (`tas_allows_write() -> true`), routing `512 KiB` PRG-RAM with `WP` write-protect,
//!   `256 KiB` `2M` / `1M` Word RAM + Dot Image Priority Mode, Internal `8 KiB` BRAM,
//!   Ricoh RF5C164 8-ch PCM (`$FF0000..=$FF3FFF`), and Sub Gate Array (`$FF8000..=$FF81FF`).
//! - Contiguous `904 KiB` (`226` × `4 KiB` pages) Dirty-Page tracking layout for `RewindBuffer`.

use wasmulator_cpu_m68k::BusM68k;
use wasmulator_md::{
    MdAudio, MdBus, MdExpandedBus, MdExpandedPeekBus, MdExpansionBus, MCD_GATE_ARRAY_END,
    MCD_GATE_ARRAY_START, MD_MASTER_CYCLES_PER_FM_SAMPLE, MD_WRAM_BYTES, MD_Z80_RAM_BYTES,
};
use wasmulator_runtime::DirtyPageBitset;
use wasmulator_sound_rf5c68::{Rf5c68, RF5C68_BUS_WAVE_OFFSET};

use crate::asic::{swizzle_1m_cell_to_linear, write_pixel_nibble, McdAsic, PriorityMode};
use crate::bios_hle::{build_hle_main_boot_rom, McdBiosSet, MCD_HLE_TRAP_ADDR};
use crate::bram::McdBram;
use crate::cdc::McdCdc;
use crate::cdd::McdCdd;
use crate::gate_array::{sub_irq, McdGateArray};
use crate::profile::{
    MCD_BIOS_BYTES, MCD_CDDA_SAMPLE_RATE_HZ, MCD_PCM_RAM_BYTES, MCD_PRG_RAM_BANK_BYTES,
    MCD_PRG_RAM_BYTES, MCD_WORD_RAM_BANK_BYTES, MCD_WORD_RAM_BYTES,
};

/// Contiguous `"MAIN_RAM"` byte size tracked by `RewindBuffer`'s Dirty-Page XOR+`lz4` fast path:
/// - Main 68k WRAM: `64 KiB` (`16` pages)
/// - Sub 68k PRG-RAM: `512 KiB` (`128` pages)
/// - Shared Word RAM: `256 KiB` (`64` pages)
/// - RF5C164 PCM Wave RAM: `64 KiB` (`16` pages)
/// - Z80 Sound RAM: `8 KiB` (`2` pages)
///
/// Total: `904 KiB` (`226` × `4 KiB` pages).
pub const MCD_MAIN_RAM_TOTAL_BYTES: usize =
    MD_WRAM_BYTES + MCD_PRG_RAM_BYTES + MCD_WORD_RAM_BYTES + MCD_PCM_RAM_BYTES + MD_Z80_RAM_BYTES;

/// Starting 4 KiB page indices inside the contiguous `"MAIN_RAM"` rewind bitset.
pub mod dirty_page_base {
    pub const MAIN_WRAM: usize = 0; // 16 pages (0..16)
    pub const PRG_RAM: usize = 16; // 128 pages (16..144)
    pub const WORD_RAM: usize = 144; // 64 pages (144..208)
    pub const PCM_RAM: usize = 208; // 16 pages (208..224)
    pub const Z80_RAM: usize = 224; // 2 pages (224..226)
}

/// Relative mix gains balancing RF5C164 PCM and Red Book CD-DA cleanly alongside YM2612 + PSG.
const PCM_MIX_GAIN: f32 = 0.55;
const CDDA_MIX_GAIN: f32 = 0.50;

/// Complete Mega-CD expansion hardware paired with `wasmulator_md::MdBus`.
pub struct McdExpansion {
    /// Active `128 KiB` BIOS ROM visible to Main 68k at `$000000..=$01FFFF` (either BYO or HLE).
    pub active_bios: Box<[u8; MCD_BIOS_BYTES]>,
    /// Optional regional BYO BIOS collection (`mcd-bios-jp`, `mcd-bios-us`, `mcd-bios-eu`).
    pub bios_set: McdBiosSet,
    /// `true` when `active_bios` comes from a mounted BYO BIOS rather than Clean-Room HLE.
    pub using_byo_bios: bool,

    /// `512 KiB` Sub-CPU Program RAM (`$000000..=$07FFFF` Sub; `128 KiB` banked `$020000..$03FFFF` Main).
    pub prg_ram: Box<[u8; MCD_PRG_RAM_BYTES]>,
    /// `256 KiB` Shared Word RAM (`2M` single bank or `1M` dual `128 KiB` banks).
    pub word_ram: Box<[u8; MCD_WORD_RAM_BYTES]>,

    /// Gate Array IPC, Word RAM arbitration, Stopwatch, Timer (`INT3`), and Level 1–6 Sub IRQs.
    pub gate: McdGateArray,
    /// Gate Array Graphics ASIC (Affine Stamp Blitter & 1bpp->4bpp Font Color Expansion).
    pub asic: McdAsic,
    /// Sanyo LC89510 CDC (`16 KiB` ring buffer + DMA).
    pub cdc: McdCdc,
    /// Clean-room CDD serial drive controller, Red Book CD-DA streamer, hardware fader, Subcode.
    pub cdd: McdCdd,
    /// Reused Phase 19 Ricoh RF5C164 8-channel PCM synthesizer @ `12.5 MHz` (`64 KiB` Wave RAM).
    pub rf5c68: Rf5c68,
    /// Internal `8 KiB` BRAM + optional `128 KiB` Backup RAM Cartridge.
    pub bram: McdBram,

    /// Exact integer Bresenham accumulator stepping `44,100 Hz` CD-DA against native FM rate.
    pub cdda_bresenham_accum: u64,
    /// Most recently mixed external stereo `(RF5C164 + CD-DA)` sample for mid-slice latch.
    pub last_ext_stereo: (f32, f32),

    /// Pending clean-room HLE Sub-CPU BIOS trap ID written to `$FF80FE`.
    pub hle_trap_pending: Option<u16>,

    /// 4 KiB dirty-page bitsets for Adaptive Dirty-Page Rewind.
    pub prg_dirty: DirtyPageBitset,
    pub word_dirty: DirtyPageBitset,
    pub pcm_dirty: DirtyPageBitset,
    pub z80_dirty_pages: u8,

    /// Debug memory-watchpoint tracking for Sub 68k (`cpu_id = 1`).
    pub track_sub_mem_access: bool,
    pub sub_step_mem_accesses: Vec<(u8, u32, u32, bool)>,
}

impl McdExpansion {
    pub fn new(bram_cart_enabled: bool) -> Self {
        Self {
            active_bios: build_hle_main_boot_rom(0),
            bios_set: McdBiosSet::new(),
            using_byo_bios: false,
            prg_ram: Box::new([0u8; MCD_PRG_RAM_BYTES]),
            word_ram: Box::new([0u8; MCD_WORD_RAM_BYTES]),
            gate: McdGateArray::new(),
            asic: McdAsic::new(),
            cdc: McdCdc::new(),
            cdd: McdCdd::new(),
            rf5c68: Rf5c68::new_mcd(),
            bram: McdBram::new(bram_cart_enabled),
            cdda_bresenham_accum: 0,
            last_ext_stereo: (0.0, 0.0),
            hle_trap_pending: None,
            prg_dirty: DirtyPageBitset::for_byte_len(MCD_PRG_RAM_BYTES),
            word_dirty: DirtyPageBitset::for_byte_len(MCD_WORD_RAM_BYTES),
            pcm_dirty: DirtyPageBitset::for_byte_len(MCD_PCM_RAM_BYTES),
            z80_dirty_pages: 0,
            track_sub_mem_access: false,
            sub_step_mem_accesses: Vec::new(),
        }
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.prg_ram.fill(0);
            self.word_ram.fill(0);
            self.rf5c68.reset();
        } else {
            self.rf5c68.soft_reset();
        }
        self.gate.reset();
        self.asic.reset();
        self.cdc.reset();
        self.cdd.reset();
        self.bram.reset();
        self.cdda_bresenham_accum = 0;
        self.last_ext_stereo = (0.0, 0.0);
        self.hle_trap_pending = None;
        self.prg_dirty.clear();
        self.word_dirty.clear();
        self.pcm_dirty.clear();
        self.z80_dirty_pages = 0;
        self.sub_step_mem_accesses.clear();
    }

    /// Synchronizes Gate Array `sub_irq::CDC` (`INT5`) with the live LC89510 `cdc.irq_pending()`
    /// output across all CDC register reads/writes (`IFCTRL`, `STAT3`, `DTACK`, `RESET`, host port).
    #[inline]
    pub fn sync_cdc_irq(&mut self) {
        if self.cdc.irq_pending() {
            self.gate.raise_sub_irq(sub_irq::CDC);
        } else {
            self.gate.clear_sub_irq(sub_irq::CDC);
        }
    }

    /// Steps RF5C164 (`12.5 MHz` via `step_external_cycles_hold(1008, master_clock_hz)`) and
    /// Red Book CD-DA (`44,100 Hz` via exact rational `(44_100 * 1008) / master_clock_hz`) by one
    /// native MD FM audio sample (`1008` master cycles) with zero PAL/NTSC clock drift.
    #[inline]
    pub fn step_external_audio_for_fm_sample(&mut self, master_clock_hz: u32) -> (f32, f32) {
        let master_hz = master_clock_hz.max(1);
        let _ = self
            .rf5c68
            .step_external_cycles_hold(MD_MASTER_CYCLES_PER_FM_SAMPLE, master_hz);
        let (pcm_l, pcm_r) = self.rf5c68.current_sample_f32();

        // Advance Red Book CD-DA (`44,100 Hz`) by exact rational `(44_100 * 1008) / master_hz`.
        let step_num =
            u64::from(MCD_CDDA_SAMPLE_RATE_HZ) * u64::from(MD_MASTER_CYCLES_PER_FM_SAMPLE);
        let denom = u64::from(master_hz);
        self.cdda_bresenham_accum = self.cdda_bresenham_accum.saturating_add(step_num);
        let (cd_l, cd_r) = if self.cdda_bresenham_accum >= denom {
            let mut out_cd = self.cdd.current_cdda_f32();
            while self.cdda_bresenham_accum >= denom {
                self.cdda_bresenham_accum -= denom;
                out_cd = self.cdd.step_cdda_sample_f32();
            }
            out_cd
        } else {
            self.cdd.current_cdda_f32()
        };

        let out = (
            (pcm_l * PCM_MIX_GAIN + cd_l * CDDA_MIX_GAIN).clamp(-1.0, 1.0),
            (pcm_r * PCM_MIX_GAIN + cd_r * CDDA_MIX_GAIN).clamp(-1.0, 1.0),
        );
        self.last_ext_stereo = out;
        out
    }

    // ---- Internal Main-Bus Memory Helpers ----

    #[inline]
    fn read_bios8(&self, offset: usize) -> u8 {
        let off = offset & (MCD_BIOS_BYTES - 1);
        // Authentic Mega-CD hardware override: `$000072..=$000073` ALWAYS returns Gate Array
        // `hint_vector` (`$A12006`), even when written to `0x0000` (`$00FF0000`).
        if off == 0x0072 {
            (self.gate.hint_vector >> 8) as u8
        } else if off == 0x0073 {
            (self.gate.hint_vector & 0xFF) as u8
        } else {
            self.active_bios[off]
        }
    }

    #[inline]
    fn read_main_word_ram8(&self, addr: u32) -> u8 {
        let rel = (addr & 0x03_FFFF) as usize;
        if !self.gate.word_ram_1m {
            // 2M Mode: Main accesses all 256 KiB when `RET == 1`.
            if self.gate.ret {
                self.word_ram[rel & (MCD_WORD_RAM_BYTES - 1)]
            } else {
                0xFF
            }
        } else {
            // 1M Mode: `$200000..=$21FFFF` direct bank; `$220000..=$23FFFF` VDP cell-remap swizzle!
            let bank_base = self.gate.main_1m_bank_offset();
            if rel < MCD_WORD_RAM_BANK_BYTES {
                self.word_ram[bank_base + rel]
            } else {
                let lin = swizzle_1m_cell_to_linear(rel - MCD_WORD_RAM_BANK_BYTES);
                self.word_ram[bank_base + lin]
            }
        }
    }

    #[inline]
    fn write_main_word_ram8(&mut self, addr: u32, val: u8) {
        let rel = (addr & 0x03_FFFF) as usize;
        if !self.gate.word_ram_1m {
            if self.gate.ret {
                let off = rel & (MCD_WORD_RAM_BYTES - 1);
                self.word_ram[off] = val;
                self.word_dirty.mark_addr_dirty(off as u32);
            }
        } else {
            let bank_base = self.gate.main_1m_bank_offset();
            let off = if rel < MCD_WORD_RAM_BANK_BYTES {
                bank_base + rel
            } else {
                bank_base + swizzle_1m_cell_to_linear(rel - MCD_WORD_RAM_BANK_BYTES)
            };
            self.word_ram[off] = val;
            self.word_dirty.mark_addr_dirty(off as u32);
        }
    }

    fn read_main_gate16(&mut self, reg: u32) -> u16 {
        let off = reg & 0x3E;
        match off {
            0x00 => self.gate.read_main_ctrl16(),
            0x02 => self.gate.read_main_mem_mode16(),
            0x04 => self.cdc.read_mode16() & 0xFF00,
            0x06 => self.gate.hint_vector,
            0x08 => {
                let (word, _) = self.cdc.read_host_data16(true);
                self.sync_cdc_irq();
                word
            }
            0x0C => self.gate.stopwatch & 0x0FFF,
            0x0E => (u16::from(self.gate.com_flag_main) << 8) | u16::from(self.gate.com_flag_sub),
            0x10..=0x1E => self.gate.com_cmd[((off - 0x10) >> 1) as usize],
            0x20..=0x2E => self.gate.com_stat[((off - 0x20) >> 1) as usize],
            _ => 0x0000,
        }
    }

    fn peek_main_gate16(&self, reg: u32) -> u16 {
        let off = reg & 0x3E;
        match off {
            0x00 => self.gate.read_main_ctrl16(),
            0x02 => self.gate.read_main_mem_mode16(),
            0x04 => self.cdc.read_mode16() & 0xFF00,
            0x06 => self.gate.hint_vector,
            0x08 => self.cdc.host_fifo_word,
            0x0C => self.gate.stopwatch & 0x0FFF,
            0x0E => (u16::from(self.gate.com_flag_main) << 8) | u16::from(self.gate.com_flag_sub),
            0x10..=0x1E => self.gate.com_cmd[((off - 0x10) >> 1) as usize],
            0x20..=0x2E => self.gate.com_stat[((off - 0x20) >> 1) as usize],
            _ => 0x0000,
        }
    }

    fn write_main_gate8(&mut self, addr: u32, val: u8) {
        let off = addr & 0x3F;
        match off {
            0x00 => self.gate.write_main_ctrl_hi(val),
            0x01 => self.gate.write_main_ctrl_lo(val),
            0x02 => self.gate.write_main_wp(val),
            0x03 => self.gate.write_main_mem_mode_lo(val),
            0x06 => {
                self.gate.hint_vector = (self.gate.hint_vector & 0x00FF) | (u16::from(val) << 8);
            }
            0x07 => {
                self.gate.hint_vector = (self.gate.hint_vector & 0xFF00) | u16::from(val);
            }
            0x0E | 0x0F => {
                // Real 68k `MOVE.B` duplicates the byte onto both halves of the data bus and Gate
                // Array ignores /UDS & /LDS on COMFLAGS: both `$A1200E` and `$A1200F` write Main's flag!
                self.gate.com_flag_main = val;
                self.gate.comm_yield_hint = true;
            }
            0x10..=0x1F => {
                let idx = ((off - 0x10) >> 1) as usize;
                if (off & 1) == 0 {
                    self.gate.com_cmd[idx] =
                        (self.gate.com_cmd[idx] & 0x00FF) | (u16::from(val) << 8);
                } else {
                    self.gate.com_cmd[idx] = (self.gate.com_cmd[idx] & 0xFF00) | u16::from(val);
                }
                self.gate.comm_yield_hint = true;
            }
            _ => {}
        }
    }

    fn write_main_gate16(&mut self, addr: u32, val: u16) {
        let off = addr & 0x3E;
        let [hi, lo] = val.to_be_bytes();
        match off {
            0x00 => {
                self.gate.write_main_ctrl_hi(hi);
                self.gate.write_main_ctrl_lo(lo);
            }
            0x02 => {
                self.gate.write_main_wp(hi);
                self.gate.write_main_mem_mode_lo(lo);
            }
            0x06 => {
                self.gate.hint_vector = val;
            }
            0x0E => {
                // Authentic Mega-CD hardware quirk: 16-bit Main write to `$A1200E` writes ONLY the
                // high byte into Main's `COMFLAGS` byte (`$A1200E`), leaving Sub's `$A1200F` intact!
                self.gate.com_flag_main = hi;
                self.gate.comm_yield_hint = true;
            }
            0x10..=0x1E => {
                let idx = ((off - 0x10) >> 1) as usize;
                self.gate.com_cmd[idx] = val;
                self.gate.comm_yield_hint = true;
            }
            _ => {}
        }
    }
}

impl MdExpansionBus for McdExpansion {
    /// Claims `$000000..=$3FFFFF` (BIOS / PRG-RAM / Word RAM), `$400000..=$7FFFFF` (Backup RAM
    /// Cartridge), and `$A12000..=$A1203F` (Main Gate Array).
    #[inline]
    fn handles_m68k_addr(&self, addr: u32) -> bool {
        let a = addr & 0x00FF_FFFF;
        a <= 0x007F_FFFF || (MCD_GATE_ARRAY_START..=MCD_GATE_ARRAY_END).contains(&a)
    }

    #[inline]
    fn read_expansion8(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        match a {
            // `$000000..=$1FFFFF` mirrors 256 KiB BIOS (`bit 17 == 0`) / PRG-RAM (`bit 17 == 1`).
            0x00_0000..=0x1F_FFFF => {
                if (a & 0x02_0000) == 0 {
                    self.read_bios8((a & 0x01_FFFF) as usize)
                } else if self.gate.main_owns_prg_window() {
                    let bank_base = usize::from(self.gate.prg_bank & 0x03) * MCD_PRG_RAM_BANK_BYTES;
                    self.prg_ram[bank_base + ((a & 0x01_FFFF) as usize)]
                } else {
                    0xFF
                }
            }
            // `$200000..=$3FFFFF` mirrors 256 KiB Shared Word RAM.
            0x20_0000..=0x3F_FFFF => self.read_main_word_ram8(a),
            0x40_0000..=0x7F_FFFF => self.bram.read_cart8(a),
            MCD_GATE_ARRAY_START..=MCD_GATE_ARRAY_END => match a & 0x3F {
                // Even-byte read of `$A12008` returns high byte without popping the host FIFO.
                0x08 => (self.cdc.host_fifo_word >> 8) as u8,
                // Odd-byte read of `$A12009` pops the host FIFO once and returns the low byte.
                0x09 => {
                    let (word, _) = self.cdc.read_host_data16(true);
                    self.sync_cdc_irq();
                    word as u8
                }
                _ => {
                    let w = self.read_main_gate16(a & !1);
                    if (a & 1) == 0 {
                        (w >> 8) as u8
                    } else {
                        w as u8
                    }
                }
            },
            _ => 0xFF,
        }
    }

    #[inline]
    fn read_expansion16(&mut self, addr: u32) -> u16 {
        let a = addr & 0x00FF_FFFE;
        if MdBus::is_mcd_gate_array_addr(a) {
            return self.read_main_gate16(a);
        }
        let hi = self.read_expansion8(a);
        let lo = self.read_expansion8(a.wrapping_add(1));
        u16::from_be_bytes([hi, lo])
    }

    #[inline]
    fn write_expansion8(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        match a {
            0x00_0000..=0x1F_FFFF => {
                if (a & 0x02_0000) != 0 && self.gate.main_owns_prg_window() {
                    let off = usize::from(self.gate.prg_bank & 0x03) * MCD_PRG_RAM_BANK_BYTES
                        + ((a & 0x01_FFFF) as usize);
                    self.prg_ram[off] = val;
                    self.prg_dirty.mark_addr_dirty(off as u32);
                }
            }
            0x20_0000..=0x3F_FFFF => self.write_main_word_ram8(a, val),
            0x40_0000..=0x7F_FFFF => self.bram.write_cart8(a, val),
            MCD_GATE_ARRAY_START..=MCD_GATE_ARRAY_END => self.write_main_gate8(a, val),
            _ => {}
        }
    }

    #[inline]
    fn write_expansion16(&mut self, addr: u32, val: u16) {
        let a = addr & 0x00FF_FFFE;
        if MdBus::is_mcd_gate_array_addr(a) {
            self.write_main_gate16(a, val);
            return;
        }
        let [hi, lo] = val.to_be_bytes();
        self.write_expansion8(a, hi);
        self.write_expansion8(a.wrapping_add(1), lo);
    }

    fn peek_expansion8(&self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        match a {
            0x00_0000..=0x1F_FFFF => {
                if (a & 0x02_0000) == 0 {
                    self.read_bios8((a & 0x01_FFFF) as usize)
                } else {
                    let bank_base = usize::from(self.gate.prg_bank & 0x03) * MCD_PRG_RAM_BANK_BYTES;
                    self.prg_ram[bank_base + ((a & 0x01_FFFF) as usize)]
                }
            }
            0x20_0000..=0x3F_FFFF => self.read_main_word_ram8(a),
            0x40_0000..=0x7F_FFFF => self.bram.read_cart8(a),
            MCD_GATE_ARRAY_START..=MCD_GATE_ARRAY_END => {
                let w = self.peek_main_gate16(a & !1);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            _ => 0xFF,
        }
    }

    #[inline]
    fn read_vdp_dma16(&self, addr: u32) -> Option<u16> {
        let a = addr & 0x00FF_FFFE;
        match a {
            0x00_0000..=0x1F_FFFF => {
                if (a & 0x02_0000) == 0 {
                    let base = (a & 0x01_FFFF) as usize;
                    let hi = self.read_bios8(base);
                    let lo = self.read_bios8(base + 1);
                    Some(u16::from_be_bytes([hi, lo]))
                } else {
                    let bank_base = usize::from(self.gate.prg_bank & 0x03) * MCD_PRG_RAM_BANK_BYTES;
                    let off = bank_base + ((a & 0x01_FFFF) as usize);
                    Some(u16::from_be_bytes([
                        self.prg_ram[off],
                        self.prg_ram[off + 1],
                    ]))
                }
            }
            0x20_0000..=0x3F_FFFF => {
                let hi = self.read_main_word_ram8(a);
                let lo = self.read_main_word_ram8(a + 1);
                Some(u16::from_be_bytes([hi, lo]))
            }
            _ => None, // Fall back seamlessly to MdBus WRAM / Z80 RAM!
        }
    }

    /// Authentic Sega Mega-CD hardware quirk: 68k → VDP DMA sourced from Word RAM
    /// (`$200000..=$3FFFFF`) incurs a 1-word bus latch delay.
    #[inline]
    fn vdp_dma_one_word_delay(&self, src_addr: u32) -> bool {
        (0x20_0000..=0x3F_FFFF).contains(&(src_addr & 0x00FF_FFFF))
    }

    #[inline]
    fn before_md_audio_catch_up(&mut self, audio: &mut MdAudio) {
        audio.set_external_stereo_f32(self.last_ext_stereo.0, self.last_ext_stereo.1);
    }

    #[inline]
    fn on_z80_ram_write(&mut self, z80_offset: u16) {
        self.z80_dirty_pages |= 1u8 << ((z80_offset >> 12) & 1);
    }

    #[inline]
    fn should_yield_m68k(&self) -> bool {
        self.gate.comm_yield_hint
    }
}

// ============================================================================
// Sub-CPU (12.5 MHz Motorola 68000) Bus Implementation
// ============================================================================

/// Mutable zero-overhead [`BusM68k`] view for the Mega-CD `12.5 MHz` Sub-CPU.
pub struct McdSubBus<'a> {
    pub exp: &'a mut McdExpansion,
}

impl McdSubBus<'_> {
    fn read_sub_word_ram8(&self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        if !self.exp.gate.word_ram_1m {
            // 2M Mode: `$080000..=$0BFFFF` accessible when `RET == 0` (Sub owns Word RAM).
            if (0x08_0000..=0x0B_FFFF).contains(&a) && !self.exp.gate.ret {
                self.exp.word_ram[(a - 0x08_0000) as usize]
            } else {
                0xFF
            }
        } else {
            let bank_base = self.exp.gate.sub_1m_bank_offset();
            match a {
                // 1M Dot Image (`$080000..=$0BFFFF`): each byte expands one 4bpp pixel nibble!
                0x08_0000..=0x0B_FFFF => {
                    let nib = (a - 0x08_0000) as usize;
                    let b = self.exp.word_ram[bank_base + (nib >> 1)];
                    if (nib & 1) == 0 {
                        b >> 4
                    } else {
                        b & 0x0F
                    }
                }
                // 1M Direct Bank (`$0C0000..=$0DFFFF`): direct 128 KiB view of Sub's bank.
                0x0C_0000..=0x0D_FFFF => self.exp.word_ram[bank_base + ((a - 0x0C_0000) as usize)],
                _ => 0xFF,
            }
        }
    }

    fn write_sub_word_ram8(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        if !self.exp.gate.word_ram_1m {
            if (0x08_0000..=0x0B_FFFF).contains(&a) && !self.exp.gate.ret {
                let off = (a - 0x08_0000) as usize;
                self.exp.word_ram[off] = val;
                self.exp.word_dirty.mark_addr_dirty(off as u32);
            }
        } else {
            let bank_base = self.exp.gate.sub_1m_bank_offset();
            match a {
                // 1M Dot Image (`$080000..=$0BFFFF`): honors Priority Mode `PM1:PM0`!
                0x08_0000..=0x0B_FFFF => {
                    let nib = (a - 0x08_0000) as usize;
                    let off = bank_base + (nib >> 1);
                    let is_hi = (nib & 1) == 0;
                    if write_pixel_nibble(
                        self.exp.word_ram.as_mut_slice(),
                        off,
                        is_hi,
                        val & 0x0F,
                        self.exp.gate.priority_mode,
                    ) {
                        self.exp.word_dirty.mark_addr_dirty(off as u32);
                    }
                }
                0x0C_0000..=0x0D_FFFF => {
                    let off = bank_base + ((a - 0x0C_0000) as usize);
                    let prio = self.exp.gate.priority_mode;
                    if matches!(prio, PriorityMode::Off | PriorityMode::Invalid) {
                        self.exp.word_ram[off] = val;
                        self.exp.word_dirty.mark_addr_dirty(off as u32);
                    } else {
                        let hi_wrote = write_pixel_nibble(
                            self.exp.word_ram.as_mut_slice(),
                            off,
                            true,
                            val >> 4,
                            prio,
                        );
                        let lo_wrote = write_pixel_nibble(
                            self.exp.word_ram.as_mut_slice(),
                            off,
                            false,
                            val & 0x0F,
                            prio,
                        );
                        if hi_wrote || lo_wrote {
                            self.exp.word_dirty.mark_addr_dirty(off as u32);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn read_sub_gate16(&mut self, reg: u32) -> u16 {
        if (0xFF_8100..=0xFF_81FF).contains(&reg) {
            return self
                .exp
                .cdd
                .read_subcode_word(((reg - 0xFF_8100) >> 1) as usize);
        }
        let off = reg & 0xFE;
        match off {
            0x00 => self.exp.gate.read_sub_ctrl16(),
            0x02 => self.exp.gate.read_sub_mem_mode16(),
            0x04 => self.exp.cdc.read_mode16(),
            0x06 => {
                let v = u16::from(self.exp.cdc.read_reg_data());
                self.exp.sync_cdc_irq();
                v
            }
            0x08 => {
                let (word, _) = self.exp.cdc.read_host_data16(false);
                self.exp.sync_cdc_irq();
                word
            }
            0x0A => self.exp.cdc.dma_addr,
            0x0C => self.exp.gate.stopwatch & 0x0FFF,
            0x0E => {
                (u16::from(self.exp.gate.com_flag_main) << 8)
                    | u16::from(self.exp.gate.com_flag_sub)
            }
            0x10..=0x1E => self.exp.gate.com_cmd[((off - 0x10) >> 1) as usize],
            0x20..=0x2E => self.exp.gate.com_stat[((off - 0x20) >> 1) as usize],
            0x30 => u16::from(self.exp.gate.timer_reload),
            0x32 => u16::from(self.exp.gate.irq_mask),
            0x34 => self.exp.cdd.read_fader16(),
            0x36 => self.exp.cdd.read_control16(),
            0x38..=0x40 => self.exp.cdd.read_rs16(((off - 0x38) >> 1) as usize),
            0x42..=0x4A => self.exp.cdd.read_tc16(((off - 0x42) >> 1) as usize),
            0x4C => u16::from(self.exp.asic.font_color),
            0x4E => self.exp.asic.font_bits,
            0x50 => self.exp.asic.read_font_data(0),
            0x52 => self.exp.asic.read_font_data(1),
            0x54 => self.exp.asic.read_font_data(2),
            0x56 => self.exp.asic.read_font_data(3),
            0x58 => self.exp.asic.read_stamp_size(),
            0x5A => self.exp.asic.stamp_map_addr,
            0x5C => self.exp.asic.img_vcell_size,
            0x5E => self.exp.asic.img_start_addr,
            0x60 => self.exp.asic.img_offset,
            0x62 => self.exp.asic.img_hdots,
            0x64 => self.exp.asic.img_vdots,
            0x66 => self.exp.asic.trace_vector_addr,
            0x68 => self.exp.cdd.read_subcode_addr16(),
            0x6A => u16::from(self.exp.cdd.subcode_irq_enabled) << 7,
            _ => 0x0000,
        }
    }

    fn write_sub_gate8(&mut self, addr: u32, val: u8) {
        let off = addr & 0xFF;
        match off {
            0x00 => self.exp.gate.led_ctrl = val & 0x03,
            0x01 => {
                if (val & 0x01) == 0 {
                    self.exp.cdc.soft_reset();
                    self.exp.sync_cdc_irq();
                }
            }
            0x03 => self.exp.gate.write_sub_mem_mode_lo(val),
            0x04 => {
                self.exp.cdc.write_mode_hi(val);
                self.exp.sync_cdc_irq();
            }
            0x05 => {
                self.exp.cdc.write_mode_lo(val);
                self.exp.sync_cdc_irq();
            }
            0x07 => self.trigger_cdc_reg_write(val),
            0x0A => {
                self.exp.cdc.dma_addr = (self.exp.cdc.dma_addr & 0x00FF) | (u16::from(val) << 8);
            }
            0x0B => {
                self.exp.cdc.dma_addr = (self.exp.cdc.dma_addr & 0xFF00) | u16::from(val);
            }
            0x0C | 0x0D => {
                self.exp.gate.stopwatch = 0;
            }
            0x0E | 0x0F => {
                // Real 68k `MOVE.B` duplicates the byte onto both halves of the data bus and Gate
                // Array ignores /UDS & /LDS on COMFLAGS: both `$FF800E` and `$FF800F` write Sub's flag!
                self.exp.gate.com_flag_sub = val;
            }
            0x20..=0x2F => {
                let idx = ((off - 0x20) >> 1) as usize;
                if (off & 1) == 0 {
                    self.exp.gate.com_stat[idx] =
                        (self.exp.gate.com_stat[idx] & 0x00FF) | (u16::from(val) << 8);
                } else {
                    self.exp.gate.com_stat[idx] =
                        (self.exp.gate.com_stat[idx] & 0xFF00) | u16::from(val);
                }
            }
            0x31 => self.exp.gate.write_timer_reload(val),
            0x33 => self.exp.gate.write_irq_mask(val),
            0x34 => {
                let next = (self.exp.cdd.fader_reg & 0x00FF) | (u16::from(val) << 8);
                self.exp.cdd.write_fader16(next);
            }
            0x35 => {
                let next = (self.exp.cdd.fader_reg & 0xFF00) | u16::from(val);
                self.exp.cdd.write_fader16(next);
            }
            0x37 => self.exp.cdd.write_control16(u16::from(val)),
            0x42..=0x4B => self.exp.cdd.write_tc_byte((off - 0x42) as usize, val),
            0x4D => self.exp.asic.font_color = val,
            0x4E => {
                self.exp.asic.font_bits =
                    (self.exp.asic.font_bits & 0x00FF) | (u16::from(val) << 8);
            }
            0x4F => {
                self.exp.asic.font_bits = (self.exp.asic.font_bits & 0xFF00) | u16::from(val);
            }
            0x59 => self.exp.asic.stamp_size = u16::from(val & 0x07),
            0x5A => {
                self.exp.asic.stamp_map_addr =
                    (self.exp.asic.stamp_map_addr & 0x00FF) | (u16::from(val) << 8);
            }
            0x5B => {
                self.exp.asic.stamp_map_addr =
                    (self.exp.asic.stamp_map_addr & 0xFF00) | u16::from(val);
            }
            0x5D => self.exp.asic.img_vcell_size = u16::from(val & 0x1F),
            0x5E => {
                self.exp.asic.img_start_addr =
                    (self.exp.asic.img_start_addr & 0x00FF) | (u16::from(val) << 8);
            }
            0x5F => {
                self.exp.asic.img_start_addr =
                    (self.exp.asic.img_start_addr & 0xFF00) | u16::from(val);
            }
            0x61 => self.exp.asic.img_offset = u16::from(val & 0x3F),
            0x62 => {
                self.exp.asic.img_hdots =
                    ((self.exp.asic.img_hdots & 0x00FF) | (u16::from(val) << 8)) & 0x01FF;
            }
            0x63 => {
                self.exp.asic.img_hdots = (self.exp.asic.img_hdots & 0x0100) | u16::from(val);
            }
            0x65 => self.exp.asic.img_vdots = u16::from(val),
            0x66 => {
                self.exp.asic.trace_vector_addr =
                    (self.exp.asic.trace_vector_addr & 0x00FF) | (u16::from(val) << 8);
            }
            0x67 => {
                let tv = (self.exp.asic.trace_vector_addr & 0xFF00) | u16::from(val);
                let in_2m = !self.exp.gate.word_ram_1m;
                let sub_owns = !self.exp.gate.ret;
                let prio = self.exp.gate.priority_mode;
                self.exp.asic.start_render(
                    tv,
                    &mut self.exp.word_ram,
                    &mut self.exp.word_dirty,
                    prio,
                    in_2m,
                    sub_owns,
                );
            }
            0x6B => self.exp.cdd.write_subcode_ctrl16(u16::from(val)),
            _ => {}
        }
    }

    fn write_sub_gate16(&mut self, addr: u32, val: u16) {
        if addr == MCD_HLE_TRAP_ADDR && !self.exp.using_byo_bios {
            self.exp.hle_trap_pending = Some(val);
            return;
        }
        let off = addr & 0xFE;
        let [hi, lo] = val.to_be_bytes();
        match off {
            0x00 => {
                self.exp.gate.led_ctrl = hi & 0x03;
                if (lo & 0x01) == 0 {
                    self.exp.cdc.soft_reset();
                    self.exp.sync_cdc_irq();
                }
            }
            0x02 => self.exp.gate.write_sub_mem_mode_lo(lo),
            0x04 => {
                self.exp.cdc.write_mode_hi(hi);
                self.exp.cdc.write_mode_lo(lo);
                self.exp.sync_cdc_irq();
            }
            0x06 => self.trigger_cdc_reg_write(lo),
            0x0A => self.exp.cdc.dma_addr = val,
            0x0C => self.exp.gate.stopwatch = 0,
            0x0E => {
                // Authentic Mega-CD hardware quirk: 16-bit Sub write to `$FF800E` writes ONLY the
                // low byte into Sub's `COMFLAGS` byte (`$FF800F`)!
                self.exp.gate.com_flag_sub = lo;
            }
            0x20..=0x2E => {
                let idx = ((off - 0x20) >> 1) as usize;
                self.exp.gate.com_stat[idx] = val;
            }
            0x30 => self.exp.gate.write_timer_reload(lo),
            0x32 => self.exp.gate.write_irq_mask(lo),
            0x34 => self.exp.cdd.write_fader16(val),
            0x36 => self.exp.cdd.write_control16(val),
            0x42..=0x4A => {
                let base = (off - 0x42) as usize;
                self.exp.cdd.write_tc_byte(base, hi);
                self.exp.cdd.write_tc_byte(base + 1, lo);
            }
            0x4C => self.exp.asic.font_color = lo,
            0x4E => self.exp.asic.font_bits = val,
            0x58 => self.exp.asic.stamp_size = val & 0x0007,
            0x5A => self.exp.asic.stamp_map_addr = val,
            0x5C => self.exp.asic.img_vcell_size = val & 0x001F,
            0x5E => self.exp.asic.img_start_addr = val,
            0x60 => self.exp.asic.img_offset = val & 0x003F,
            0x62 => self.exp.asic.img_hdots = val & 0x01FF,
            0x64 => self.exp.asic.img_vdots = val & 0x00FF,
            0x66 => {
                let in_2m = !self.exp.gate.word_ram_1m;
                let sub_owns = !self.exp.gate.ret;
                let prio = self.exp.gate.priority_mode;
                self.exp.asic.start_render(
                    val,
                    &mut self.exp.word_ram,
                    &mut self.exp.word_dirty,
                    prio,
                    in_2m,
                    sub_owns,
                );
            }
            0x6A => self.exp.cdd.write_subcode_ctrl16(val),
            _ => {}
        }
    }

    fn trigger_cdc_reg_write(&mut self, val: u8) {
        if self.exp.cdc.write_reg_data(val) {
            let in_1m = self.exp.gate.word_ram_1m;
            let sub_owns_2m = !self.exp.gate.ret;
            let sub_bank = self.exp.gate.sub_1m_bank_offset();
            let _ = self.exp.cdc.execute_dma(
                &mut self.exp.prg_ram,
                &mut self.exp.prg_dirty,
                &mut self.exp.word_ram,
                &mut self.exp.word_dirty,
                in_1m,
                sub_owns_2m,
                sub_bank,
                &mut self.exp.rf5c68,
                &mut self.exp.pcm_dirty,
            );
        }
        self.exp.sync_cdc_irq();
    }
}

impl BusM68k for McdSubBus<'_> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let val = match a {
            0x00_0000..=0x07_FFFF => self.exp.prg_ram[a as usize],
            0x08_0000..=0x0D_FFFF => self.read_sub_word_ram8(a),
            0xFE_0000..=0xFE_FFFF => self.exp.bram.read_internal8(a),
            0xFF_0000..=0xFF_3FFF => {
                if (a & 1) == 1 {
                    self.exp.rf5c68.read_bus(((a & 0x3FFF) >> 1) as u16)
                } else {
                    0x00
                }
            }
            0xFF_8000..=0xFF_81FF => match a {
                // Even-byte `$FF8006` read has no CDC side effect (does not advance AR / ack STAT3).
                0xFF_8006 => 0x00,
                0xFF_8007 => {
                    let v = self.exp.cdc.read_reg_data();
                    self.exp.sync_cdc_irq();
                    v
                }
                // Even-byte `$FF8008` returns high byte without popping the host FIFO.
                0xFF_8008 => (self.exp.cdc.host_fifo_word >> 8) as u8,
                // Odd-byte `$FF8009` pops the host FIFO once and returns the low byte.
                0xFF_8009 => {
                    let (word, _) = self.exp.cdc.read_host_data16(false);
                    self.exp.sync_cdc_irq();
                    word as u8
                }
                _ => {
                    let w = self.read_sub_gate16(a & !1);
                    if (a & 1) == 0 {
                        (w >> 8) as u8
                    } else {
                        w as u8
                    }
                }
            },
            _ => 0xFF,
        };
        if self.exp.track_sub_mem_access {
            self.exp
                .sub_step_mem_accesses
                .push((1, a, u32::from(val), false));
        }
        val
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & 0x00FF_FFFE;
        let val = match a {
            0x00_0000..=0x07_FFFE => {
                let off = a as usize;
                u16::from_be_bytes([self.exp.prg_ram[off], self.exp.prg_ram[off + 1]])
            }
            0x08_0000..=0x0D_FFFE => {
                let hi = self.read_sub_word_ram8(a);
                let lo = self.read_sub_word_ram8(a + 1);
                u16::from_be_bytes([hi, lo])
            }
            0xFE_0000..=0xFE_FFFE => u16::from(self.exp.bram.read_internal8(a + 1)),
            0xFF_0000..=0xFF_3FFE => {
                u16::from(self.exp.rf5c68.read_bus((((a + 1) & 0x3FFF) >> 1) as u16))
            }
            0xFF_8000..=0xFF_81FE => self.read_sub_gate16(a),
            _ => 0xFFFF,
        };
        if self.exp.track_sub_mem_access {
            self.exp
                .sub_step_mem_accesses
                .push((1, a, u32::from(val), false));
        }
        val
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        if self.exp.track_sub_mem_access {
            self.exp
                .sub_step_mem_accesses
                .push((1, a, u32::from(val), true));
        }
        match a {
            0x00_0000..=0x07_FFFF => {
                // Authentic Gate Array PRG-RAM write-protect (`0 .. WP * 512`).
                if a >= self.exp.gate.prg_write_protect_bytes() {
                    self.exp.prg_ram[a as usize] = val;
                    self.exp.prg_dirty.mark_addr_dirty(a);
                }
            }
            0x08_0000..=0x0D_FFFF => self.write_sub_word_ram8(a, val),
            0xFE_0000..=0xFE_FFFF => self.exp.bram.write_internal8(a, val),
            0xFF_0000..=0xFF_3FFF => {
                if (a & 1) == 1 {
                    let chip_addr = ((a & 0x3FFF) >> 1) as u16;
                    if (chip_addr & RF5C68_BUS_WAVE_OFFSET) != 0 {
                        let abs = (usize::from(self.exp.rf5c68.current_wave_bank() & 0x0F) << 12)
                            | (usize::from(chip_addr) & 0x0FFF);
                        self.exp.pcm_dirty.mark_addr_dirty(abs as u32);
                    }
                    self.exp.rf5c68.write_bus(chip_addr, val);
                }
            }
            0xFF_8000..=0xFF_81FF => self.write_sub_gate8(a, val),
            _ => {}
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        let a = addr & 0x00FF_FFFE;
        if self.exp.track_sub_mem_access {
            self.exp
                .sub_step_mem_accesses
                .push((1, a, u32::from(val), true));
        }
        match a {
            0x00_0000..=0x07_FFFE => {
                let wp = self.exp.gate.prg_write_protect_bytes();
                let [hi, lo] = val.to_be_bytes();
                if a >= wp {
                    self.exp.prg_ram[a as usize] = hi;
                    self.exp.prg_dirty.mark_addr_dirty(a);
                }
                if a + 1 >= wp {
                    self.exp.prg_ram[(a + 1) as usize] = lo;
                    self.exp.prg_dirty.mark_addr_dirty(a + 1);
                }
            }
            0x08_0000..=0x0D_FFFE => {
                let [hi, lo] = val.to_be_bytes();
                self.write_sub_word_ram8(a, hi);
                self.write_sub_word_ram8(a + 1, lo);
            }
            0xFE_0000..=0xFE_FFFE => self.exp.bram.write_internal8(a + 1, val as u8),
            0xFF_0000..=0xFF_3FFE => {
                let chip_addr = (((a + 1) & 0x3FFF) >> 1) as u16;
                if (chip_addr & RF5C68_BUS_WAVE_OFFSET) != 0 {
                    let abs = (usize::from(self.exp.rf5c68.current_wave_bank() & 0x0F) << 12)
                        | (usize::from(chip_addr) & 0x0FFF);
                    self.exp.pcm_dirty.mark_addr_dirty(abs as u32);
                }
                self.exp.rf5c68.write_bus(chip_addr, val as u8);
            }
            0xFF_8000..=0xFF_81FE => self.write_sub_gate16(a, val),
            _ => {}
        }
    }

    fn peek8(&self, addr: u32) -> u8 {
        peek_sub8(self.exp, addr)
    }

    #[inline]
    fn irq_level(&self) -> u8 {
        self.exp.gate.sub_irq_level()
    }

    #[inline]
    fn ack_irq(&mut self, level: u8) -> Option<u8> {
        self.exp.gate.ack_sub_irq(level);
        None // Standard 68000 autovectors (vectors 25..30 = Level 1..6)
    }

    /// Sub 68000 has normal `TAS` read-modify-write semantics (unlike Main MD 68000).
    #[inline]
    fn tas_allows_write(&self) -> bool {
        true
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.exp.hle_trap_pending.is_some()
    }
}

/// Unified zero-`dyn` [`BusM68k`] dispatch enum sharing a single `CpuM68k::step` monomorphization
/// between the Main 68000 (`MdExpandedBus<McdExpansion>`) and Sub 68000 (`McdSubBus`) so
/// `wasmulator-mcd.wasm` stays compact while remaining 100% statically dispatched.
pub enum McdM68kBus<'a> {
    Main(MdExpandedBus<'a, McdExpansion>),
    Sub(McdSubBus<'a>),
}

impl BusM68k for McdM68kBus<'_> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        match self {
            Self::Main(b) => b.read8(addr),
            Self::Sub(b) => b.read8(addr),
        }
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        match self {
            Self::Main(b) => b.read16(addr),
            Self::Sub(b) => b.read16(addr),
        }
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        match self {
            Self::Main(b) => b.write8(addr, val),
            Self::Sub(b) => b.write8(addr, val),
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        match self {
            Self::Main(b) => b.write16(addr, val),
            Self::Sub(b) => b.write16(addr, val),
        }
    }

    #[inline]
    fn peek8(&self, addr: u32) -> u8 {
        match self {
            Self::Main(b) => b.peek8(addr),
            Self::Sub(b) => b.peek8(addr),
        }
    }

    #[inline]
    fn irq_level(&self) -> u8 {
        match self {
            Self::Main(b) => b.irq_level(),
            Self::Sub(b) => b.irq_level(),
        }
    }

    #[inline]
    fn ack_irq(&mut self, level: u8) -> Option<u8> {
        match self {
            Self::Main(b) => b.ack_irq(level),
            Self::Sub(b) => b.ack_irq(level),
        }
    }

    #[inline]
    fn tas_allows_write(&self) -> bool {
        match self {
            Self::Main(b) => b.tas_allows_write(),
            Self::Sub(b) => b.tas_allows_write(),
        }
    }

    #[inline]
    fn should_yield(&self) -> bool {
        match self {
            Self::Main(b) => b.should_yield(),
            Self::Sub(b) => b.should_yield(),
        }
    }

    #[inline]
    fn on_cycles(&mut self, cycles: u32) {
        match self {
            Self::Main(b) => b.on_cycles(cycles),
            Self::Sub(b) => b.on_cycles(cycles),
        }
    }
}

/// Unified zero-`dyn` immutable [`BusM68k`] view sharing a single `disassemble_at`
/// monomorphization across Main 68000 and Sub 68000 buses.
pub enum McdM68kPeekBus<'a> {
    Main(MdExpandedPeekBus<'a, McdExpansion>),
    Sub(McdSubPeekBus<'a>),
}

impl BusM68k for McdM68kPeekBus<'_> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        self.peek8(addr)
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & 0x00FF_FFFE;
        u16::from_be_bytes([self.peek8(a), self.peek8(a.wrapping_add(1))])
    }

    fn write8(&mut self, _addr: u32, _val: u8) {}
    fn write16(&mut self, _addr: u32, _val: u16) {}

    #[inline]
    fn peek8(&self, addr: u32) -> u8 {
        match self {
            Self::Main(b) => b.peek8(addr),
            Self::Sub(b) => b.peek8(addr),
        }
    }
}

/// Side-effect-free immutable [`BusM68k`] view over the Mega-CD Sub 68000 bus for disassembly.
pub struct McdSubPeekBus<'a> {
    pub exp: &'a McdExpansion,
}

impl BusM68k for McdSubPeekBus<'_> {
    fn read8(&mut self, addr: u32) -> u8 {
        self.peek8(addr)
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & 0x00FF_FFFE;
        u16::from_be_bytes([self.peek8(a), self.peek8(a.wrapping_add(1))])
    }

    fn write8(&mut self, _addr: u32, _val: u8) {}
    fn write16(&mut self, _addr: u32, _val: u16) {}

    fn peek8(&self, addr: u32) -> u8 {
        peek_sub8(self.exp, addr)
    }
}

/// Side-effect-free Sub 68k 8-bit peek shared by `McdSubBus` and `McdSubPeekBus`.
pub fn peek_sub8(exp: &McdExpansion, addr: u32) -> u8 {
    let a = addr & 0x00FF_FFFF;
    match a {
        0x00_0000..=0x07_FFFF => exp.prg_ram[a as usize],
        0x08_0000..=0x0B_FFFF => {
            if !exp.gate.word_ram_1m {
                exp.word_ram[(a - 0x08_0000) as usize]
            } else {
                let bank_base = exp.gate.sub_1m_bank_offset();
                let nib = (a - 0x08_0000) as usize;
                let b = exp.word_ram[bank_base + (nib >> 1)];
                if (nib & 1) == 0 {
                    b >> 4
                } else {
                    b & 0x0F
                }
            }
        }
        0x0C_0000..=0x0D_FFFF => {
            let bank_base = exp.gate.sub_1m_bank_offset();
            exp.word_ram[bank_base + ((a - 0x0C_0000) as usize)]
        }
        0xFE_0000..=0xFE_FFFF => exp.bram.read_internal8(a),
        0xFF_0000..=0xFF_3FFF => {
            if (a & 1) == 1 {
                exp.rf5c68.read_bus(((a & 0x3FFF) >> 1) as u16)
            } else {
                0x00
            }
        }
        0xFF_8100..=0xFF_81FF => {
            let w = exp.cdd.read_subcode_word(((a - 0xFF_8100) >> 1) as usize);
            if (a & 1) == 0 {
                (w >> 8) as u8
            } else {
                w as u8
            }
        }
        0xFF_8000..=0xFF_807F => {
            let off = a & 0xFE;
            let w = match off {
                0x00 => exp.gate.read_sub_ctrl16(),
                0x02 => exp.gate.read_sub_mem_mode16(),
                0x04 => exp.cdc.read_mode16(),
                0x08 => exp.cdc.host_fifo_word,
                0x0A => exp.cdc.dma_addr,
                0x0C => exp.gate.stopwatch & 0x0FFF,
                0x0E => (u16::from(exp.gate.com_flag_main) << 8) | u16::from(exp.gate.com_flag_sub),
                0x10..=0x1E => exp.gate.com_cmd[((off - 0x10) >> 1) as usize],
                0x20..=0x2E => exp.gate.com_stat[((off - 0x20) >> 1) as usize],
                0x30 => u16::from(exp.gate.timer_reload),
                0x32 => u16::from(exp.gate.irq_mask),
                0x34 => exp.cdd.read_fader16(),
                0x36 => exp.cdd.read_control16(),
                0x38..=0x40 => exp.cdd.read_rs16(((off - 0x38) >> 1) as usize),
                0x42..=0x4A => exp.cdd.read_tc16(((off - 0x42) >> 1) as usize),
                0x4C => u16::from(exp.asic.font_color),
                0x4E => exp.asic.font_bits,
                0x50 => exp.asic.read_font_data(0),
                0x52 => exp.asic.read_font_data(1),
                0x54 => exp.asic.read_font_data(2),
                0x56 => exp.asic.read_font_data(3),
                0x58 => exp.asic.read_stamp_size(),
                0x5A => exp.asic.stamp_map_addr,
                0x5C => exp.asic.img_vcell_size,
                0x5E => exp.asic.img_start_addr,
                0x60 => exp.asic.img_offset,
                0x62 => exp.asic.img_hdots,
                0x64 => exp.asic.img_vdots,
                0x66 => exp.asic.trace_vector_addr,
                0x68 => exp.cdd.read_subcode_addr16(),
                _ => 0x0000,
            };
            if (a & 1) == 0 {
                (w >> 8) as u8
            } else {
                w as u8
            }
        }
        _ => 0xFF,
    }
}
