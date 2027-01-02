// SPDX-License-Identifier: MIT
//! Sanyo LC89510 CD-ROM Data Controller (CDC) & DMA Engine for Sega Mega-CD / Sega CD:
//! - `16 KiB` (`16,384` bytes) circular sector ring buffer (`ram`)
//! - Full internal register bank (`AR 0..=15`) accessed via Gate Array `$FF8004` (`CDC_MODE`)
//!   and `$FF8006` (`CDC_REG_DATA`), with automatic `AR` post-increment (`AR != 0`)
//! - Sector decode pipeline capturing BCD `HEAD0..HEAD3` (`M:S:F:Mode`), `PT`/`WA` ring pointers,
//!   `STAT0..STAT3` (`CRCOK`, `VALST`), and `DECI` (`INT5` CDC IRQ)
//! - Hardware DMA targeting:
//!   - `DD = 2`: Main-CPU Host Read (`$A12008`)
//!   - `DD = 3`: Sub-CPU Host Read (`$FF8008`)
//!   - `DD = 4`: Ricoh RF5C164 PCM Wave RAM (`4 KiB` active bank via `Rf5c68::write_wave_window`)
//!   - `DD = 5`: Sub-CPU `512 KiB` PRG-RAM (`(dma_addr << 3)`)
//!   - `DD = 7`: Shared Word RAM (`2M` `256 KiB` or Sub's `1M` `128 KiB` bank via `(dma_addr << 3)`)

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::RAW_SECTOR_SIZE;
use wasmulator_runtime::DirtyPageBitset;
use wasmulator_sound_rf5c68::{Rf5c68, RF5C68_BANK_MASK};

use crate::profile::{
    MCD_CDC_RAM_BYTES, MCD_PRG_RAM_BYTES, MCD_WORD_RAM_BANK_BYTES, MCD_WORD_RAM_BYTES,
};

/// CDC DMA destination codes (`CDC_MODE` bits `10..8` / `$FF8004` bits `2..0`).
pub mod dma_dest {
    pub const NONE: u8 = 0;
    pub const MAIN_HOST: u8 = 2;
    pub const SUB_HOST: u8 = 3;
    pub const PCM_RAM: u8 = 4;
    pub const PRG_RAM: u8 = 5;
    pub const WORD_RAM: u8 = 7;
}

/// LC89510 `IFCTRL` (Write Reg 1) bit masks.
pub mod ifctrl {
    pub const DOUTEN: u8 = 0x02;
    pub const DTEIEN: u8 = 0x40;
    pub const DECIEN: u8 = 0x20;
    pub const CMDIEN: u8 = 0x80;
}

/// LC89510 `IFSTAT` (Read Reg 1, active-low flags) bit masks.
pub mod ifstat {
    pub const CMDI_N: u8 = 0x80;
    pub const DTEI_N: u8 = 0x40;
    pub const DECI_N: u8 = 0x20;
    pub const DTBSY_N: u8 = 0x08;
    pub const DTEN_N: u8 = 0x02;
    pub const IDLE: u8 = 0xFF;
}

/// LC89510 `CTRL0` (Write Reg 10) bit masks.
pub mod ctrl0 {
    pub const DECEN: u8 = 0x80;
    pub const WRRQ: u8 = 0x04;
    pub const AUTORQ: u8 = 0x10;
}

/// Serializable SaveState snapshot of [`McdCdc`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McdCdcSaveState {
    pub ram: Vec<u8>,
    pub ar: u8,
    pub dma_dest: u8,
    pub edt: bool,
    pub dsr: bool,
    pub dma_addr: u16,
    pub ifctrl: u8,
    pub ifstat: u8,
    pub dbc: u16,
    pub dac: u16,
    pub pt: u16,
    pub wa: u16,
    pub head: [u8; 4],
    pub ctrl0: u8,
    pub ctrl1: u8,
    pub stat: [u8; 4],
    pub host_fifo_word: u16,
    pub sectors_decoded: u64,
    pub dma_bytes_transferred: u64,
}

/// Sanyo LC89510 CD-ROM Data Controller (CDC) + `16 KiB` Ring Buffer.
pub struct McdCdc {
    /// `16 KiB` circular sector ring buffer (`0x0000..=0x3FFF`).
    pub ram: Box<[u8; MCD_CDC_RAM_BYTES]>,
    /// Internal register pointer (`AR[3:0]` in `$FF8005`).
    pub ar: u8,
    /// DMA destination (`DD[2:0]` in `$FF8004`).
    pub dma_dest: u8,
    /// End of Data Transfer flag (`$FF8004` bit 7 / word bit 15).
    pub edt: bool,
    /// Data Set Ready flag (`$FF8004` bit 6 / word bit 14, set when host port has a word ready).
    pub dsr: bool,
    /// 16-bit DMA target address register (`$FF800A`).
    pub dma_addr: u16,

    /// Internal LC89510 registers.
    pub ifctrl: u8,
    pub ifstat: u8,
    /// 12-bit Data Byte Counter (`DBCH:DBCL`).
    pub dbc: u16,
    /// 16-bit Data Address Counter (`DACH:DACL`, masked to 14-bit `0x3FFF`).
    pub dac: u16,
    /// 16-bit Block Pointer (`PT.H:PT.L`, points to start of last decoded sector header).
    pub pt: u16,
    /// 16-bit Write Address (`WAH:WAL`, next ring buffer write position).
    pub wa: u16,
    /// Decoded sector header bytes (`HEAD0..HEAD3`: Minute, Second, Frame, Mode).
    pub head: [u8; 4],
    /// Decoder control registers `CTRL0` and `CTRL1`.
    pub ctrl0: u8,
    pub ctrl1: u8,
    /// Decoder status registers `STAT0..STAT3`.
    pub stat: [u8; 4],
    /// Cached host read word for `$A12008` / `$FF8008`.
    pub host_fifo_word: u16,

    /// Telemetry counters for `DebugInspector` & tests.
    pub sectors_decoded: u64,
    pub dma_bytes_transferred: u64,
}

impl Default for McdCdc {
    fn default() -> Self {
        Self::new()
    }
}

impl McdCdc {
    pub fn new() -> Self {
        let mut cdc = Self {
            ram: Box::new([0u8; MCD_CDC_RAM_BYTES]),
            ar: 0,
            dma_dest: dma_dest::NONE,
            edt: false,
            dsr: false,
            dma_addr: 0,
            ifctrl: 0,
            ifstat: ifstat::IDLE,
            dbc: 0x0FFF,
            dac: 0,
            pt: 0,
            wa: 0,
            head: [0; 4],
            ctrl0: 0,
            ctrl1: 0,
            stat: [0x00, 0x00, 0x00, 0x80],
            host_fifo_word: 0,
            sectors_decoded: 0,
            dma_bytes_transferred: 0,
        };
        cdc.soft_reset();
        cdc
    }

    pub fn reset(&mut self) {
        self.ram.fill(0);
        self.ar = 0;
        self.dma_dest = dma_dest::NONE;
        self.dma_addr = 0;
        self.sectors_decoded = 0;
        self.dma_bytes_transferred = 0;
        self.soft_reset();
    }

    /// LC89510 internal reset (`Reg 15` write or hardware reset).
    pub fn soft_reset(&mut self) {
        self.edt = false;
        self.dsr = false;
        self.ifctrl = 0;
        self.ifstat = ifstat::IDLE;
        self.dbc = 0x0FFF;
        self.dac = 0;
        self.pt = 0;
        self.wa = 2352 * 2;
        self.head = [0; 4];
        self.ctrl0 = 0;
        self.ctrl1 = 0;
        self.stat = [0x00, 0x00, 0x00, 0x80];
        self.host_fifo_word = 0;
    }

    /// Returns Gate Array `$FF8004` (`CDC_MODE`) 16-bit value (`EDT`/`DSR`/`DD` in high byte,
    /// `AR[3:0]` in low byte).
    #[inline]
    pub const fn read_mode16(&self) -> u16 {
        let hi = (if self.edt { 0x80 } else { 0 })
            | (if self.dsr { 0x40 } else { 0 })
            | (self.dma_dest & 0x07);
        let lo = self.ar & 0x0F;
        ((hi as u16) << 8) | (lo as u16)
    }

    /// Writes `$FF8004` high byte (`DD[2:0]`, resetting `EDT`/`DSR` and terminating active host DMA).
    #[inline]
    pub fn write_mode_hi(&mut self, val: u8) {
        self.dma_dest = val & 0x07;
        self.edt = false;
        self.dsr = false;
        self.ifstat |= ifstat::DTBSY_N | ifstat::DTEN_N;
    }

    /// Writes `$FF8005` low byte (`AR[3:0]`).
    #[inline]
    pub fn write_mode_lo(&mut self, val: u8) {
        self.ar = val & 0x0F;
    }

    /// Returns `true` if `INT5` (`CDC` IRQ) should currently be asserted by `DECI` or `DTEI`.
    #[inline]
    pub const fn irq_pending(&self) -> bool {
        let deci = (self.ifstat & ifstat::DECI_N) == 0 && (self.ifctrl & ifctrl::DECIEN) != 0;
        let dtei = (self.ifstat & ifstat::DTEI_N) == 0 && (self.ifctrl & ifctrl::DTEIEN) != 0;
        deci || dtei
    }

    /// Reads the currently addressed LC89510 register (`$FF8007` / `$FF8006` low byte) and
    /// post-increments `AR` (when `AR != 0`).
    pub fn read_reg_data(&mut self) -> u8 {
        let val = match self.ar & 0x0F {
            0 => 0xFF, // COMIN
            1 => self.ifstat,
            2 => (self.dbc & 0xFF) as u8,
            3 => {
                // DBCH: bits 3..0 = DBC[11:8]; bits 7..4 = 0xF only on DBC underflow (`edt`), else 0.
                (((self.dbc >> 8) & 0x0F) as u8) | if self.edt { 0xF0 } else { 0x00 }
            }
            4 => self.head[0],
            5 => self.head[1],
            6 => self.head[2],
            7 => self.head[3],
            8 => (self.pt & 0xFF) as u8,
            9 => (self.pt >> 8) as u8,
            10 => (self.wa & 0xFF) as u8,
            11 => (self.wa >> 8) as u8,
            12 => self.stat[0],
            13 => self.stat[1],
            14 => self.stat[2],
            15 => {
                // Reading STAT3 acknowledges DECI (Decoder Interrupt) and sets VALST=1.
                let v = self.stat[3];
                self.ifstat |= ifstat::DECI_N;
                self.stat[3] |= 0x80;
                v
            }
            _ => 0xFF,
        };
        if self.ar != 0 {
            self.ar = (self.ar + 1) & 0x0F;
        }
        val
    }

    /// Writes the currently addressed LC89510 register (`$FF8007` / `$FF8006` low byte),
    /// post-increments `AR` (when `AR != 0`), and returns `true` when `DTTRG` (`Reg 6`) requests
    /// an immediate DMA transfer.
    pub fn write_reg_data(&mut self, val: u8) -> bool {
        let mut trigger_dma = false;
        match self.ar & 0x0F {
            0 => {} // SBOUT
            1 => {
                self.ifctrl = val;
                if (val & ifctrl::DOUTEN) == 0 {
                    self.dsr = false;
                    self.ifstat |= ifstat::DTBSY_N | ifstat::DTEN_N;
                }
            }
            2 => {
                self.dbc = (self.dbc & 0x0F00) | u16::from(val);
            }
            3 => {
                self.dbc = (self.dbc & 0x00FF) | (u16::from(val & 0x0F) << 8);
            }
            4 => {
                self.dac = (self.dac & 0x3F00) | u16::from(val);
            }
            5 => {
                self.dac = (self.dac & 0x00FF) | (u16::from(val & 0x3F) << 8);
            }
            6 => {
                // DTTRG: start data transfer from 16 KiB CDC ring buffer!
                if (self.ifctrl & ifctrl::DOUTEN) != 0 {
                    trigger_dma = true;
                }
            }
            7 => {
                // DTACK: acknowledge Data Transfer End Interrupt
                self.ifstat |= ifstat::DTEI_N;
            }
            8 => {
                self.wa = (self.wa & 0x3F00) | u16::from(val);
            }
            9 => {
                self.wa = (self.wa & 0x00FF) | (u16::from(val & 0x3F) << 8);
            }
            10 => {
                self.ctrl0 = val;
            }
            11 => {
                self.ctrl1 = val;
            }
            12 => {
                self.pt = (self.pt & 0x3F00) | u16::from(val);
            }
            13 => {
                self.pt = (self.pt & 0x00FF) | (u16::from(val & 0x3F) << 8);
            }
            14 => {} // PCTRL
            15 => {
                self.soft_reset();
            }
            _ => {}
        }
        if self.ar != 0 {
            self.ar = (self.ar + 1) & 0x0F;
        }
        trigger_dma
    }

    /// Feeds one raw 2352-byte CD-ROM data sector from the CDD into the LC89510 decoder and
    /// `16 KiB` circular ring buffer. Returns `true` if `DECI` asserts Sub 68k `INT5` (`CDC`).
    pub fn receive_data_sector(&mut self, raw_sector: &[u8; RAW_SECTOR_SIZE]) -> bool {
        if (self.ctrl0 & ctrl0::DECEN) == 0 {
            return false;
        }

        // Capture 4-byte BCD header (`M`, `S`, `F`, `Mode`) from raw sector bytes `12..16`.
        self.head.copy_from_slice(&raw_sector[12..16]);

        if (self.ctrl0 & (ctrl0::WRRQ | ctrl0::AUTORQ)) != 0 {
            // Advance ring pointers: `PT` marks the start of this sector's header inside the 16 KiB
            // buffer so `(PT + 4) & 0x3FFF` addresses the 2048-byte Mode 1 user payload directly.
            self.pt = self.wa & 0x3FFF;
            let mut pos = usize::from(self.pt);
            // Copy 2340 bytes (4-byte header + 2048-byte user data + 288-byte EDC/ECC).
            let payload = &raw_sector[12..RAW_SECTOR_SIZE];
            let first = payload.len().min(MCD_CDC_RAM_BYTES - pos);
            self.ram[pos..pos + first].copy_from_slice(&payload[..first]);
            let rem = payload.len() - first;
            if rem > 0 {
                self.ram[..rem].copy_from_slice(&payload[first..]);
            }
            pos = (pos + RAW_SECTOR_SIZE) & (MCD_CDC_RAM_BYTES - 1);
            self.wa = pos as u16;
        }

        // Mark CRC OK (`STAT0` bit 7 = 1) and valid decoded status (`STAT3` bit 7 = 0).
        self.stat[0] = 0x80;
        self.stat[1] = 0x00;
        self.stat[2] = 0x00;
        self.stat[3] = 0x00;
        self.ifstat &= !ifstat::DECI_N;
        self.sectors_decoded = self.sectors_decoded.wrapping_add(1);

        (self.ifctrl & ifctrl::DECIEN) != 0
    }

    /// Executes a `DTTRG`-initiated CDC DMA transfer from the `16 KiB` ring buffer into the
    /// active `dma_dest` target (`MAIN_HOST`, `SUB_HOST`, `PCM_RAM`, `PRG_RAM`, or `WORD_RAM`).
    /// Returns `true` if `DTEI` asserts Sub 68k `INT5` (`CDC`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_dma(
        &mut self,
        prg_ram: &mut [u8; MCD_PRG_RAM_BYTES],
        prg_dirty: &mut DirtyPageBitset,
        word_ram: &mut [u8; MCD_WORD_RAM_BYTES],
        word_dirty: &mut DirtyPageBitset,
        in_1m_mode: bool,
        sub_owns_word_ram_2m: bool,
        sub_word_bank_offset: usize,
        rf5c68: &mut Rf5c68,
        pcm_dirty: &mut DirtyPageBitset,
    ) -> bool {
        let count = usize::from(self.dbc & 0x0FFF) + 1;
        let mask = MCD_CDC_RAM_BYTES - 1;

        match self.dma_dest {
            dma_dest::MAIN_HOST | dma_dest::SUB_HOST => {
                // Stage the first big-endian 16-bit word for host port readback (`$A12008` / `$FF8008`).
                let p0 = usize::from(self.dac) & mask;
                let p1 = (p0 + 1) & mask;
                self.host_fifo_word = u16::from_be_bytes([self.ram[p0], self.ram[p1]]);
                self.edt = false;
                self.dsr = true;
                self.ifstat &= !(ifstat::DTBSY_N | ifstat::DTEN_N);
                false
            }
            dma_dest::PCM_RAM => {
                let bank_base = usize::from(rf5c68.current_wave_bank() & 0x0F) << 12;
                let mut dst_off = (usize::from(self.dma_addr) << 2) & RF5C68_BANK_MASK;
                let mut src = usize::from(self.dac) & mask;
                for _ in 0..count {
                    let b = self.ram[src];
                    rf5c68.write_wave_window(dst_off as u16, b);
                    pcm_dirty.mark_addr_dirty((bank_base + dst_off) as u32);
                    src = (src + 1) & mask;
                    dst_off = (dst_off + 1) & RF5C68_BANK_MASK;
                }
                self.dac = src as u16;
                self.dma_addr = self.dma_addr.wrapping_add((count >> 2) as u16);
                self.finish_dma_transfer(count)
            }
            dma_dest::PRG_RAM => {
                let mut dst = (usize::from(self.dma_addr) << 3) & (MCD_PRG_RAM_BYTES - 1);
                let mut src = usize::from(self.dac) & mask;
                for _ in 0..count {
                    prg_ram[dst] = self.ram[src];
                    prg_dirty.mark_addr_dirty(dst as u32);
                    src = (src + 1) & mask;
                    dst = (dst + 1) & (MCD_PRG_RAM_BYTES - 1);
                }
                self.dac = src as u16;
                self.dma_addr = self.dma_addr.wrapping_add((count >> 3) as u16);
                self.finish_dma_transfer(count)
            }
            dma_dest::WORD_RAM => {
                if !in_1m_mode && !sub_owns_word_ram_2m {
                    // Sub does not own 2M Word RAM (`RET == 1`): do not corrupt Main's Word RAM.
                    return self.finish_dma_transfer(0);
                }
                let (base, region_mask) = if in_1m_mode {
                    (sub_word_bank_offset, MCD_WORD_RAM_BANK_BYTES - 1)
                } else {
                    (0, MCD_WORD_RAM_BYTES - 1)
                };
                let mut dst_rel = (usize::from(self.dma_addr) << 3) & region_mask;
                let mut src = usize::from(self.dac) & mask;
                for _ in 0..count {
                    let abs = base + dst_rel;
                    word_ram[abs] = self.ram[src];
                    word_dirty.mark_addr_dirty(abs as u32);
                    src = (src + 1) & mask;
                    dst_rel = (dst_rel + 1) & region_mask;
                }
                self.dac = src as u16;
                self.dma_addr = self.dma_addr.wrapping_add((count >> 3) as u16);
                self.finish_dma_transfer(count)
            }
            _ => {
                self.finish_dma_transfer(0);
                false
            }
        }
    }

    fn finish_dma_transfer(&mut self, bytes: usize) -> bool {
        self.dbc = 0x0FFF;
        self.dsr = false;
        self.edt = true;
        self.ifstat |= ifstat::DTBSY_N | ifstat::DTEN_N;
        self.ifstat &= !ifstat::DTEI_N;
        self.dma_bytes_transferred = self.dma_bytes_transferred.wrapping_add(bytes as u64);
        (self.ifctrl & ifctrl::DTEIEN) != 0
    }

    /// Reads one big-endian 16-bit word from the CDC Host Data port (`$A12008` for Main CPU when
    /// `for_main == true`, or `$FF8008` for Sub CPU when `for_main == false`).
    /// Returns `(word, assert_cdc_int5)`.
    pub fn read_host_data16(&mut self, for_main: bool) -> (u16, bool) {
        let expected_dest = if for_main {
            dma_dest::MAIN_HOST
        } else {
            dma_dest::SUB_HOST
        };
        if !self.dsr || self.dma_dest != expected_dest {
            return (self.host_fifo_word, false);
        }

        let word = self.host_fifo_word;
        let mask = MCD_CDC_RAM_BYTES - 1;
        self.dac = ((usize::from(self.dac) + 2) & mask) as u16;
        self.dma_bytes_transferred = self.dma_bytes_transferred.wrapping_add(2);

        if self.dbc < 2 {
            self.dbc = 0x0FFF;
            self.dsr = false;
            self.edt = true;
            self.ifstat |= ifstat::DTBSY_N | ifstat::DTEN_N;
            self.ifstat &= !ifstat::DTEI_N;
            let irq = (self.ifctrl & ifctrl::DTEIEN) != 0;
            (word, irq)
        } else {
            self.dbc -= 2;
            let p0 = usize::from(self.dac) & mask;
            let p1 = (p0 + 1) & mask;
            self.host_fifo_word = u16::from_be_bytes([self.ram[p0], self.ram[p1]]);
            (word, false)
        }
    }

    /// Copies `len` bytes starting at `ring_offset` out of the `16 KiB` CDC ring buffer
    /// (used by clean-room HLE `_CDBIOS` `CDCTRN` transfers).
    pub fn read_ring_slice(&self, ring_offset: usize, dst: &mut [u8]) {
        let mask = MCD_CDC_RAM_BYTES - 1;
        let mut pos = ring_offset & mask;
        for b in dst.iter_mut() {
            *b = self.ram[pos];
            pos = (pos + 1) & mask;
        }
    }

    // ---- SaveState ----

    pub fn save_state(&self) -> McdCdcSaveState {
        McdCdcSaveState {
            ram: self.ram.to_vec(),
            ar: self.ar,
            dma_dest: self.dma_dest,
            edt: self.edt,
            dsr: self.dsr,
            dma_addr: self.dma_addr,
            ifctrl: self.ifctrl,
            ifstat: self.ifstat,
            dbc: self.dbc,
            dac: self.dac,
            pt: self.pt,
            wa: self.wa,
            head: self.head,
            ctrl0: self.ctrl0,
            ctrl1: self.ctrl1,
            stat: self.stat,
            host_fifo_word: self.host_fifo_word,
            sectors_decoded: self.sectors_decoded,
            dma_bytes_transferred: self.dma_bytes_transferred,
        }
    }

    pub fn load_state(&mut self, st: &McdCdcSaveState) {
        self.ram.fill(0);
        let n = st.ram.len().min(MCD_CDC_RAM_BYTES);
        self.ram[..n].copy_from_slice(&st.ram[..n]);
        self.ar = st.ar & 0x0F;
        self.dma_dest = st.dma_dest & 0x07;
        self.edt = st.edt;
        self.dsr = st.dsr;
        self.dma_addr = st.dma_addr;
        self.ifctrl = st.ifctrl;
        self.ifstat = st.ifstat;
        self.dbc = st.dbc & 0x0FFF;
        self.dac = st.dac & 0x3FFF;
        self.pt = st.pt & 0x3FFF;
        self.wa = st.wa & 0x3FFF;
        self.head = st.head;
        self.ctrl0 = st.ctrl0;
        self.ctrl1 = st.ctrl1;
        self.stat = st.stat;
        self.host_fifo_word = st.host_fifo_word;
        self.sectors_decoded = st.sectors_decoded;
        self.dma_bytes_transferred = st.dma_bytes_transferred;
    }
}
