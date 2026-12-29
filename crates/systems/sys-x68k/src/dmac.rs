// SPDX-License-Identifier: MIT
//! Clean-room Hitachi HD63450 4-Channel Direct Memory Access Controller (`$E84000..$E840FF`).
//!
//! Sharp X68000 channel assignments:
//! - Channel 0 (`$E84000`): Floppy Disk Controller (μPD765A)
//! - Channel 1 (`$E84040`): SASI / SCSI Hard Disk Controller
//! - Channel 2 (`$E84080`): Expansion / User Memory-to-Memory
//! - Channel 3 (`$E840C0`): OKI MSM6258 ADPCM Voice Synthesizer (`$E92003`)
//!
//! Supports Normal, Array Chaining (`CHAIN = 10`), and Linked-Array Chaining (`CHAIN = 11`),
//! 8/16/32-bit operand sizes, auto-request & external-request transfer pacing, and vectored
//! Level-3 Normal (`NIV`) & Error (`EIV`) interrupts.

use serde::{Deserialize, Serialize};

/// Channel Status Register (`CSR`, `+$00`) bitmasks.
pub mod csr {
    /// Channel Operation Complete (bit 7).
    pub const COC: u8 = 0x80;
    /// Block Transfer Complete (bit 6).
    pub const BTC: u8 = 0x40;
    /// Normal Device Termination (bit 5).
    pub const NDT: u8 = 0x20;
    /// Error Flag (bit 4).
    pub const ERR: u8 = 0x10;
    /// Channel Active (bit 3).
    pub const ACT: u8 = 0x08;
    /// Peripheral Control Transition (bit 1).
    pub const PCT: u8 = 0x02;
    /// Peripheral Control State (bit 0).
    pub const PCS: u8 = 0x01;
}

/// Channel Control Register (`CCR`, `+$07`) bitmasks.
pub mod ccr {
    /// Start Operation (bit 7).
    pub const STR: u8 = 0x80;
    /// Continue Operation (bit 6).
    pub const CNT: u8 = 0x40;
    /// Halt Operation (bit 5).
    pub const HLT: u8 = 0x20;
    /// Software Abort (bit 4).
    pub const SAB: u8 = 0x10;
    /// Interrupt Enable (bit 3).
    pub const INT: u8 = 0x08;
}

/// Operation Control Register (`OCR`, `+$05`) bitmasks.
pub mod ocr {
    /// Direction: `0` = Memory -> Device (`MAR -> DAR`), `1` = Device -> Memory (`DAR -> MAR`).
    pub const DIR_DEV_TO_MEM: u8 = 0x80;
    /// Operand size mask (`bits 5..4`: `00` = 8-bit, `01` = 16-bit, `10` = 32-bit, `11` = 8-bit packed).
    pub const SIZE_MASK: u8 = 0x30;
    /// Chain mode mask (`bits 3..2`: `00` = none, `10` = array, `11` = linked-array).
    pub const CHAIN_MASK: u8 = 0x0C;
    /// Request generation mask (`bits 1..0`: `00/01` = auto-request, `10/11` = external request).
    pub const REQG_MASK: u8 = 0x03;
}

/// Channel Error Register (`CER`, `+$01`) codes.
pub mod cer {
    pub const NONE: u8 = 0x00;
    pub const CONFIG_ERROR: u8 = 0x01;
    pub const COUNT_ERROR: u8 = 0x0F;
    pub const SOFTWARE_ABORT: u8 = 0x11;
}

/// Single HD63450 DMA channel (`$40`-byte register window).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmacChannel {
    pub csr: u8,
    pub cer: u8,
    pub dcr: u8,
    pub ocr: u8,
    pub scr: u8,
    pub ccr: u8,
    pub mtc: u16,
    pub mar: u32,
    pub dar: u32,
    pub btc: u16,
    pub bar: u32,
    pub niv: u8,
    pub eiv: u8,
    pub mfc: u8,
    pub cpr: u8,
    pub dfc: u8,
    pub bfc: u8,
    pub irq_pending: bool,
    pub irq_is_error: bool,
}

impl Default for DmacChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl DmacChannel {
    pub const fn new() -> Self {
        Self {
            csr: 0,
            cer: 0,
            dcr: 0,
            ocr: 0,
            scr: 0,
            ccr: 0,
            mtc: 0,
            mar: 0,
            dar: 0,
            btc: 0,
            bar: 0,
            niv: 0x0F,
            eiv: 0x0F,
            mfc: 0,
            cpr: 0,
            dfc: 0,
            bfc: 0,
            irq_pending: false,
            irq_is_error: false,
        }
    }

    #[inline]
    pub const fn is_active(&self) -> bool {
        (self.csr & csr::ACT) != 0 && (self.ccr & ccr::HLT) == 0
    }

    #[inline]
    pub const fn is_auto_request(&self) -> bool {
        (self.ocr & ocr::REQG_MASK) <= 1
    }

    #[inline]
    pub const fn is_dev_to_mem(&self) -> bool {
        (self.ocr & ocr::DIR_DEV_TO_MEM) != 0
    }

    #[inline]
    pub const fn chain_mode(&self) -> u8 {
        (self.ocr & ocr::CHAIN_MASK) >> 2
    }

    #[inline]
    pub const fn operand_bytes(&self) -> u32 {
        match (self.ocr & ocr::SIZE_MASK) >> 4 {
            0 | 3 => 1,
            1 => 2,
            _ => 4,
        }
    }

    /// Steps `MAR` according to `SCR` bits `3..2` (`MAC`: `00` = fixed, `01` = inc, `10` = dec).
    #[inline]
    pub fn advance_mar(&mut self, bytes: u32) {
        match (self.scr >> 2) & 0x03 {
            1 => self.mar = self.mar.wrapping_add(bytes),
            2 => self.mar = self.mar.wrapping_sub(bytes),
            _ => {}
        }
    }

    /// Steps `DAR` according to `SCR` bits `1..0` (`DAC`: `00` = fixed, `01` = inc, `10` = dec).
    #[inline]
    pub fn advance_dar(&mut self, bytes: u32) {
        // On X68000, 8-bit peripherals sit on odd bytes so DAR increments by 2 when device port is 8-bit.
        let step = if bytes == 1 && (self.dcr & 0x08) == 0 {
            2
        } else {
            bytes
        };
        match self.scr & 0x03 {
            1 => self.dar = self.dar.wrapping_add(step),
            2 => self.dar = self.dar.wrapping_sub(step),
            _ => {}
        }
    }

    /// Finishes the current channel operation cleanly and raises Normal IRQ if enabled.
    pub fn complete_normal(&mut self) {
        self.csr &= !csr::ACT;
        self.csr |= csr::COC;
        self.ccr &= !(ccr::STR | ccr::CNT);
        if (self.ccr & ccr::INT) != 0 {
            self.irq_pending = true;
            self.irq_is_error = false;
        }
    }

    /// Terminates the channel with an error code and raises Error IRQ if enabled.
    pub fn complete_error(&mut self, err: u8) {
        self.csr &= !csr::ACT;
        self.csr |= csr::COC | csr::ERR;
        self.cer = err;
        self.ccr &= !(ccr::STR | ccr::CNT | ccr::SAB);
        if (self.ccr & ccr::INT) != 0 {
            self.irq_pending = true;
            self.irq_is_error = true;
        }
    }

    /// Reads one byte from channel register offset `reg` (`0x00..=0x3F`).
    pub const fn read8(&self, reg: u8) -> u8 {
        match reg {
            0x00 => self.csr,
            0x01 => self.cer,
            0x04 => self.dcr,
            0x05 => self.ocr,
            0x06 => self.scr,
            0x07 => self.ccr,
            0x0A => (self.mtc >> 8) as u8,
            0x0B => self.mtc as u8,
            0x0C => (self.mar >> 24) as u8,
            0x0D => (self.mar >> 16) as u8,
            0x0E => (self.mar >> 8) as u8,
            0x0F => self.mar as u8,
            0x14 => (self.dar >> 24) as u8,
            0x15 => (self.dar >> 16) as u8,
            0x16 => (self.dar >> 8) as u8,
            0x17 => self.dar as u8,
            0x1A => (self.btc >> 8) as u8,
            0x1B => self.btc as u8,
            0x1C => (self.bar >> 24) as u8,
            0x1D => (self.bar >> 16) as u8,
            0x1E => (self.bar >> 8) as u8,
            0x1F => self.bar as u8,
            0x25 => self.niv,
            0x27 => self.eiv,
            0x29 => self.mfc,
            0x2D => self.cpr,
            0x31 => self.dfc,
            0x39 => self.bfc,
            _ => 0x00,
        }
    }

    /// Writes one byte to channel register offset `reg` (`0x00..=0x3F`).
    /// Returns `true` if a new transfer was started via `CCR.STR`.
    pub fn write8(&mut self, reg: u8, val: u8) -> bool {
        match reg {
            0x00 => {
                // Writing 1-bits clears COC/BTC/NDT/ERR/PCT; ACT and PCS are hardware-owned.
                let clear_mask = val & (csr::COC | csr::BTC | csr::NDT | csr::ERR | csr::PCT);
                self.csr &= !clear_mask;
                if (clear_mask & csr::ERR) != 0 {
                    self.cer = 0;
                }
                if (clear_mask & (csr::COC | csr::BTC | csr::NDT | csr::ERR)) != 0 {
                    self.irq_pending = false;
                }
            }
            0x04 => self.dcr = val,
            0x05 => self.ocr = val,
            0x06 => self.scr = val & 0x0F,
            0x07 => {
                self.ccr = val & 0xF8;
                if (val & ccr::SAB) != 0 {
                    self.complete_error(cer::SOFTWARE_ABORT);
                    return false;
                }
                if (val & ccr::STR) != 0 {
                    if (self.csr & (csr::COC | csr::ERR)) != 0 {
                        self.complete_error(cer::CONFIG_ERROR);
                        return false;
                    }
                    self.cer = 0;
                    self.csr |= csr::ACT;
                    return true;
                }
            }
            0x0A => self.mtc = (self.mtc & 0x00FF) | (u16::from(val) << 8),
            0x0B => self.mtc = (self.mtc & 0xFF00) | u16::from(val),
            0x0C => self.mar = (self.mar & 0x00FF_FFFF) | (u32::from(val) << 24),
            0x0D => self.mar = (self.mar & 0xFF00_FFFF) | (u32::from(val) << 16),
            0x0E => self.mar = (self.mar & 0xFFFF_00FF) | (u32::from(val) << 8),
            0x0F => self.mar = (self.mar & 0xFFFF_FF00) | u32::from(val),
            0x14 => self.dar = (self.dar & 0x00FF_FFFF) | (u32::from(val) << 24),
            0x15 => self.dar = (self.dar & 0xFF00_FFFF) | (u32::from(val) << 16),
            0x16 => self.dar = (self.dar & 0xFFFF_00FF) | (u32::from(val) << 8),
            0x17 => self.dar = (self.dar & 0xFFFF_FF00) | u32::from(val),
            0x1A => self.btc = (self.btc & 0x00FF) | (u16::from(val) << 8),
            0x1B => self.btc = (self.btc & 0xFF00) | u16::from(val),
            0x1C => self.bar = (self.bar & 0x00FF_FFFF) | (u32::from(val) << 24),
            0x1D => self.bar = (self.bar & 0xFF00_FFFF) | (u32::from(val) << 16),
            0x1E => self.bar = (self.bar & 0xFFFF_00FF) | (u32::from(val) << 8),
            0x1F => self.bar = (self.bar & 0xFFFF_FF00) | u32::from(val),
            0x25 => self.niv = val,
            0x27 => self.eiv = val,
            0x29 => self.mfc = val & 0x07,
            0x2D => self.cpr = val & 0x03,
            0x31 => self.dfc = val & 0x07,
            0x39 => self.bfc = val & 0x07,
            _ => {}
        }
        false
    }
}

/// Complete Hitachi HD63450 4-Channel DMAC controller.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hd63450Dmac {
    pub channels: [DmacChannel; 4],
    /// Global Control Register (`$E840FF`).
    pub gcr: u8,
}

impl Default for Hd63450Dmac {
    fn default() -> Self {
        Self::new()
    }
}

impl Hd63450Dmac {
    pub const fn new() -> Self {
        Self {
            channels: [DmacChannel::new(); 4],
            gcr: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Reads an 8-bit register in `$E84000..=$E840FF` (`offset = addr & 0xFF`).
    #[inline]
    pub const fn read8(&self, offset: u8) -> u8 {
        if offset == 0xFF {
            return self.gcr;
        }
        let ch = ((offset >> 6) & 0x03) as usize;
        self.channels[ch].read8(offset & 0x3F)
    }

    /// Writes an 8-bit register in `$E84000..=$E840FF` (`offset = addr & 0xFF`).
    /// Returns `Some(channel_index)` if a channel was started by this write.
    #[inline]
    pub fn write8(&mut self, offset: u8, val: u8) -> Option<usize> {
        if offset == 0xFF {
            self.gcr = val & 0x0F;
            return None;
        }
        let ch = ((offset >> 6) & 0x03) as usize;
        if self.channels[ch].write8(offset & 0x3F, val) {
            Some(ch)
        } else {
            None
        }
    }

    /// Loads the next chain descriptor from guest memory for channel `ch` when `MTC == 0`.
    /// Returns `true` if another block was loaded, or `false` if the chain finished.
    pub fn load_next_chain_block<F>(&mut self, ch_idx: usize, mut read_u16: F) -> bool
    where
        F: FnMut(u32) -> u16,
    {
        let ch = &mut self.channels[ch_idx];
        match ch.chain_mode() {
            2 => {
                // Array chaining: 6-byte entries [MAR: u32][MTC: u16] at BAR, count = BTC.
                if ch.btc == 0 {
                    return false;
                }
                let base = ch.bar;
                let mar_hi = u32::from(read_u16(base));
                let mar_lo = u32::from(read_u16(base.wrapping_add(2)));
                let mtc = read_u16(base.wrapping_add(4));
                ch.mar = (mar_hi << 16) | mar_lo;
                ch.mtc = mtc;
                ch.bar = base.wrapping_add(6);
                ch.btc = ch.btc.wrapping_sub(1);
                ch.csr |= csr::BTC;
                true
            }
            3 => {
                // Linked-array chaining: 10-byte entries [MAR: u32][MTC: u16][NEXT_BAR: u32] at BAR.
                if ch.bar == 0 {
                    return false;
                }
                let base = ch.bar;
                let mar_hi = u32::from(read_u16(base));
                let mar_lo = u32::from(read_u16(base.wrapping_add(2)));
                let mtc = read_u16(base.wrapping_add(4));
                let next_hi = u32::from(read_u16(base.wrapping_add(6)));
                let next_lo = u32::from(read_u16(base.wrapping_add(8)));
                ch.mar = (mar_hi << 16) | mar_lo;
                ch.mtc = mtc;
                ch.bar = (next_hi << 16) | next_lo;
                ch.csr |= csr::BTC;
                true
            }
            _ => {
                // Continue mode (CNT): reload MAR/MTC from BAR/BTC once.
                if (ch.ccr & ccr::CNT) != 0 {
                    ch.mar = ch.bar;
                    ch.mtc = ch.btc;
                    ch.ccr &= !ccr::CNT;
                    ch.csr |= csr::BTC;
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Returns `true` when any DMA channel is asserting Level-3 IRQ.
    #[inline]
    pub fn irq_active(&self) -> bool {
        self.channels.iter().any(|c| c.irq_pending)
    }

    /// Acknowledges the highest-priority pending DMAC interrupt and returns its 8-bit vector
    /// (`NIV` or `EIV`).
    pub fn acknowledge_irq(&mut self) -> Option<u8> {
        // Channel 0 has highest default priority; CPR 0..=3 lowers priority when higher.
        let mut best: Option<(u8, usize)> = None;
        for (idx, ch) in self.channels.iter().enumerate() {
            if ch.irq_pending {
                let key = ch.cpr;
                if best.is_none_or(|(best_key, _)| key < best_key) {
                    best = Some((key, idx));
                }
            }
        }
        let (_, idx) = best?;
        let ch = &mut self.channels[idx];
        ch.irq_pending = false;
        Some(if ch.irq_is_error { ch.eiv } else { ch.niv })
    }
}
