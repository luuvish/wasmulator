// SPDX-License-Identifier: MIT
//! Toshiba TLCS-900/H register file, register-code decoding, and control register indices.
//!
//! The TLCS-900/H provides:
//! - 4 selectable register banks (`RFP = 0..=3`), each containing 4 × 32-bit general-purpose
//!   registers (`XWA`, `XBC`, `XDE`, `XHL`).
//! - 4 bank-independent 32-bit index/stack registers (`XIX`, `XIY`, `XIZ`, `XSP`).
//! - Unified 8-bit extended register codes (`0x00..=0x3F` explicit banks, `0xD0..=0xDF`
//!   previous bank `(RFP - 1) & 3`, `0xE0..=0xEF` current bank `RFP`, `0xF0..=0xFF`
//!   dedicated `XIX`/`XIY`/`XIZ`/`XSP`) plus 3-bit short codes for 8/16/32-bit operands.

/// Operand width for TLCS-900/H register and memory instructions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Width {
    /// 8-bit byte operand (`.B`).
    Byte = 1,
    /// 16-bit word operand (`.W`).
    Word = 2,
    /// 32-bit long-word operand (`.L`).
    Long = 4,
}

impl Width {
    /// Size in bytes (`1`, `2`, or `4`).
    #[inline]
    pub const fn bytes(self) -> u32 {
        match self {
            Self::Byte => 1,
            Self::Word => 2,
            Self::Long => 4,
        }
    }

    /// Bit width (`8`, `16`, or `32`).
    #[inline]
    pub const fn bits(self) -> u32 {
        match self {
            Self::Byte => 8,
            Self::Word => 16,
            Self::Long => 32,
        }
    }
}

/// Control Register (`cr`) indices accessed via `LDC cr, R` (`0x2E`) and `LDC R, cr` (`0x2F`).
pub mod cr {
    /// MicroDMA Channel 0 Source Address (24-bit, stored in 32-bit slot).
    pub const DMAS0: u8 = 0x00;
    /// MicroDMA Channel 1 Source Address.
    pub const DMAS1: u8 = 0x04;
    /// MicroDMA Channel 2 Source Address.
    pub const DMAS2: u8 = 0x08;
    /// MicroDMA Channel 3 Source Address.
    pub const DMAS3: u8 = 0x0C;
    /// MicroDMA Channel 0 Destination Address (24-bit, stored in 32-bit slot).
    pub const DMAD0: u8 = 0x10;
    /// MicroDMA Channel 1 Destination Address.
    pub const DMAD1: u8 = 0x14;
    /// MicroDMA Channel 2 Destination Address.
    pub const DMAD2: u8 = 0x18;
    /// MicroDMA Channel 3 Destination Address.
    pub const DMAD3: u8 = 0x1C;
    /// MicroDMA Channel 0 Transfer Counter (16-bit; `0` = 65,536 transfers).
    pub const DMAC0: u8 = 0x20;
    /// MicroDMA Channel 0 Transfer Mode (8-bit).
    pub const DMAM0: u8 = 0x22;
    /// MicroDMA Channel 1 Transfer Counter (16-bit).
    pub const DMAC1: u8 = 0x24;
    /// MicroDMA Channel 1 Transfer Mode (8-bit).
    pub const DMAM1: u8 = 0x26;
    /// MicroDMA Channel 2 Transfer Counter (16-bit).
    pub const DMAC2: u8 = 0x28;
    /// MicroDMA Channel 2 Transfer Mode (8-bit).
    pub const DMAM2: u8 = 0x2A;
    /// MicroDMA Channel 3 Transfer Counter (16-bit).
    pub const DMAC3: u8 = 0x2C;
    /// MicroDMA Channel 3 Transfer Mode (8-bit).
    pub const DMAM3: u8 = 0x2E;
    /// Interrupt Nesting Counter (16-bit).
    pub const INTNEST: u8 = 0x3C;
}

/// Well-known 8-bit register codes in the current bank (`0xE0..=0xFF`).
pub mod reg_code {
    /// Current-bank `A` (low byte of `WA`).
    pub const A: u8 = 0xE0;
    /// Current-bank `W` (high byte of `WA`).
    pub const W: u8 = 0xE1;
    /// Current-bank `C` (low byte of `BC`).
    pub const C: u8 = 0xE4;
    /// Current-bank `B` (high byte of `BC`).
    pub const B: u8 = 0xE5;
    /// Current-bank `E` (low byte of `DE`).
    pub const E: u8 = 0xE8;
    /// Current-bank `D` (high byte of `DE`).
    pub const D: u8 = 0xE9;
    /// Current-bank `L` (low byte of `HL`).
    pub const L: u8 = 0xEC;
    /// Current-bank `H` (high byte of `HL`).
    pub const H: u8 = 0xED;

    /// Current-bank `WA` / `XWA`.
    pub const XWA: u8 = 0xE0;
    /// Current-bank `BC` / `XBC`.
    pub const XBC: u8 = 0xE4;
    /// Current-bank `DE` / `XDE`.
    pub const XDE: u8 = 0xE8;
    /// Current-bank `HL` / `XHL`.
    pub const XHL: u8 = 0xEC;
    /// Bank-independent `IX` / `XIX`.
    pub const XIX: u8 = 0xF0;
    /// Bank-independent `IY` / `XIY`.
    pub const XIY: u8 = 0xF4;
    /// Bank-independent `IZ` / `XIZ`.
    pub const XIZ: u8 = 0xF8;
    /// Bank-independent `SP` / `XSP`.
    pub const XSP: u8 = 0xFC;
}

/// General-purpose 4-bank register file plus bank-independent index/stack registers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RegisterFile {
    /// 4 register banks (`RFP = 0..=3`) × 4 × 32-bit registers (`[XWA, XBC, XDE, XHL]`).
    pub banks: [[u32; 4]; 4],
    /// 4 bank-independent 32-bit registers (`[XIX, XIY, XIZ, XSP]`).
    pub index_regs: [u32; 4],
}

/// Convert a 3-bit short 8-bit register specifier (`0..=7`: `W, A, B, C, D, E, H, L`)
/// into its unified 8-bit current-bank register code (`0xE0..=0xED`).
#[inline]
pub const fn short_reg8_to_code(r: u8) -> u8 {
    0xE0 | ((r & 0x06) << 1) | ((r & 0x01) ^ 0x01)
}

/// Convert a 3-bit short 16-bit register specifier (`0..=7`: `WA, BC, DE, HL, IX, IY, IZ, SP`)
/// into its unified 8-bit register code (`0xE0..=0xFC`).
#[inline]
pub const fn short_reg16_to_code(rr: u8) -> u8 {
    0xE0 | ((rr & 0x07) << 2)
}

/// Convert a 3-bit short 32-bit register specifier (`0..=7`: `XWA..XSP`)
/// into its unified 8-bit register code (`0xE0..=0xFC`).
#[inline]
pub const fn short_reg32_to_code(xrr: u8) -> u8 {
    0xE0 | ((xrr & 0x07) << 2)
}

/// Resolve an 8-bit register code and `rfp` (`0..=3`) into a mutable/shared storage target.
/// Returns `Some((is_index, bank_idx, reg_idx))` or `None` for reserved codes (`0x40..=0xCF`).
#[inline]
const fn decode_reg_slot(code: u8, rfp: u8) -> Option<(bool, usize, usize)> {
    let reg = ((code >> 2) & 0x03) as usize;
    match code & 0xF0 {
        0x00 | 0x10 | 0x20 | 0x30 => Some((false, ((code >> 4) & 0x03) as usize, reg)),
        0xD0 => Some((false, (rfp.wrapping_sub(1) & 0x03) as usize, reg)),
        0xE0 => Some((false, (rfp & 0x03) as usize, reg)),
        0xF0 => Some((true, 0, reg)),
        _ => None,
    }
}

impl RegisterFile {
    /// Create a zeroed register file.
    pub const fn new() -> Self {
        Self {
            banks: [[0; 4]; 4],
            index_regs: [0; 4],
        }
    }

    /// Clear all banks and index/stack registers to zero.
    pub fn reset(&mut self) {
        self.banks = [[0; 4]; 4];
        self.index_regs = [0; 4];
    }

    /// Read a 32-bit register via its unified 8-bit register code (low 2 bits ignored).
    #[inline]
    pub fn read32(&self, code: u8, rfp: u8) -> u32 {
        match decode_reg_slot(code, rfp) {
            Some((false, bank, reg)) => self.banks[bank][reg],
            Some((true, _, reg)) => self.index_regs[reg],
            None => 0,
        }
    }

    /// Write a 32-bit register via its unified 8-bit register code (low 2 bits ignored).
    #[inline]
    pub fn write32(&mut self, code: u8, rfp: u8, val: u32) {
        match decode_reg_slot(code, rfp) {
            Some((false, bank, reg)) => self.banks[bank][reg] = val,
            Some((true, _, reg)) => self.index_regs[reg] = val,
            None => {}
        }
    }

    /// Read a 16-bit register via its unified 8-bit register code (bit 1 selects low/high half).
    #[inline]
    pub fn read16(&self, code: u8, rfp: u8) -> u16 {
        let full = self.read32(code, rfp);
        let shift = u32::from((code >> 1) & 0x01) * 16;
        (full >> shift) as u16
    }

    /// Write a 16-bit register via its unified 8-bit register code (bit 1 selects low/high half).
    #[inline]
    pub fn write16(&mut self, code: u8, rfp: u8, val: u16) {
        let shift = u32::from((code >> 1) & 0x01) * 16;
        let mask = !(0xFFFFu32 << shift);
        let inserted = u32::from(val) << shift;
        match decode_reg_slot(code, rfp) {
            Some((false, bank, reg)) => {
                self.banks[bank][reg] = (self.banks[bank][reg] & mask) | inserted;
            }
            Some((true, _, reg)) => {
                self.index_regs[reg] = (self.index_regs[reg] & mask) | inserted;
            }
            None => {}
        }
    }

    /// Read an 8-bit register via its unified 8-bit register code (bits 1..0 select byte lane).
    #[inline]
    pub fn read8(&self, code: u8, rfp: u8) -> u8 {
        let full = self.read32(code, rfp);
        let shift = u32::from(code & 0x03) * 8;
        (full >> shift) as u8
    }

    /// Write an 8-bit register via its unified 8-bit register code (bits 1..0 select byte lane).
    #[inline]
    pub fn write8(&mut self, code: u8, rfp: u8, val: u8) {
        let shift = u32::from(code & 0x03) * 8;
        let mask = !(0xFFu32 << shift);
        let inserted = u32::from(val) << shift;
        match decode_reg_slot(code, rfp) {
            Some((false, bank, reg)) => {
                self.banks[bank][reg] = (self.banks[bank][reg] & mask) | inserted;
            }
            Some((true, _, reg)) => {
                self.index_regs[reg] = (self.index_regs[reg] & mask) | inserted;
            }
            None => {}
        }
    }

    /// Read a register of the given [`Width`] using its unified 8-bit register code.
    #[inline]
    pub fn read(&self, width: Width, code: u8, rfp: u8) -> u32 {
        match width {
            Width::Byte => u32::from(self.read8(code, rfp)),
            Width::Word => u32::from(self.read16(code, rfp)),
            Width::Long => self.read32(code, rfp),
        }
    }

    /// Write a register of the given [`Width`] using its unified 8-bit register code.
    #[inline]
    pub fn write(&mut self, width: Width, code: u8, rfp: u8, val: u32) {
        match width {
            Width::Byte => self.write8(code, rfp, val as u8),
            Width::Word => self.write16(code, rfp, val as u16),
            Width::Long => self.write32(code, rfp, val),
        }
    }

    /// Read a 3-bit short 8-bit register (`W, A, B, C, D, E, H, L`) in bank `rfp`.
    #[inline]
    pub fn read_short8(&self, r: u8, rfp: u8) -> u8 {
        self.read8(short_reg8_to_code(r), rfp)
    }

    /// Write a 3-bit short 8-bit register (`W, A, B, C, D, E, H, L`) in bank `rfp`.
    #[inline]
    pub fn write_short8(&mut self, r: u8, rfp: u8, val: u8) {
        self.write8(short_reg8_to_code(r), rfp, val);
    }

    /// Read a 3-bit short 16-bit register (`WA, BC, DE, HL, IX, IY, IZ, SP`) in bank `rfp`.
    #[inline]
    pub fn read_short16(&self, rr: u8, rfp: u8) -> u16 {
        self.read16(short_reg16_to_code(rr), rfp)
    }

    /// Write a 3-bit short 16-bit register (`WA, BC, DE, HL, IX, IY, IZ, SP`) in bank `rfp`.
    #[inline]
    pub fn write_short16(&mut self, rr: u8, rfp: u8, val: u16) {
        self.write16(short_reg16_to_code(rr), rfp, val);
    }

    /// Read a 3-bit short 32-bit register (`XWA..XSP`) in bank `rfp`.
    #[inline]
    pub fn read_short32(&self, xrr: u8, rfp: u8) -> u32 {
        self.read32(short_reg32_to_code(xrr), rfp)
    }

    /// Write a 3-bit short 32-bit register (`XWA..XSP`) in bank `rfp`.
    #[inline]
    pub fn write_short32(&mut self, xrr: u8, rfp: u8, val: u32) {
        self.write32(short_reg32_to_code(xrr), rfp, val);
    }

    /// Read a 3-bit short register of the given [`Width`].
    #[inline]
    pub fn read_short(&self, width: Width, r3: u8, rfp: u8) -> u32 {
        match width {
            Width::Byte => u32::from(self.read_short8(r3, rfp)),
            Width::Word => u32::from(self.read_short16(r3, rfp)),
            Width::Long => self.read_short32(r3, rfp),
        }
    }

    /// Write a 3-bit short register of the given [`Width`].
    #[inline]
    pub fn write_short(&mut self, width: Width, r3: u8, rfp: u8, val: u32) {
        match width {
            Width::Byte => self.write_short8(r3, rfp, val as u8),
            Width::Word => self.write_short16(r3, rfp, val as u16),
            Width::Long => self.write_short32(r3, rfp, val),
        }
    }

    /// Return `XSP` (index register 3).
    #[inline]
    pub const fn xsp(&self) -> u32 {
        self.index_regs[3]
    }

    /// Set `XSP` (index register 3).
    #[inline]
    pub fn set_xsp(&mut self, val: u32) {
        self.index_regs[3] = val;
    }

    /// Return `XIX` (index register 0).
    #[inline]
    pub const fn xix(&self) -> u32 {
        self.index_regs[0]
    }

    /// Return `XIY` (index register 1).
    #[inline]
    pub const fn xiy(&self) -> u32 {
        self.index_regs[1]
    }

    /// Return `XIZ` (index register 2).
    #[inline]
    pub const fn xiz(&self) -> u32 {
        self.index_regs[2]
    }
}

/// Static display name of a 3-bit short 8-bit register (`0..=7`).
pub const SHORT_REG8_NAMES: [&str; 8] = ["W", "A", "B", "C", "D", "E", "H", "L"];

/// Static display name of a 3-bit short 16-bit register (`0..=7`).
pub const SHORT_REG16_NAMES: [&str; 8] = ["WA", "BC", "DE", "HL", "IX", "IY", "IZ", "SP"];

/// Static display name of a 3-bit short 32-bit register (`0..=7`).
pub const SHORT_REG32_NAMES: [&str; 8] = ["XWA", "XBC", "XDE", "XHL", "XIX", "XIY", "XIZ", "XSP"];

/// Human-readable name for a unified 8-bit register code and width (used by disassembler).
pub const fn reg_code_name(width: Width, code: u8) -> &'static str {
    match width {
        Width::Byte => match code {
            0x00 => "RA0",
            0x01 => "RW0",
            0x02 => "QA0",
            0x03 => "QW0",
            0x04 => "RC0",
            0x05 => "RB0",
            0x06 => "QC0",
            0x07 => "QB0",
            0x08 => "RE0",
            0x09 => "RD0",
            0x0A => "QE0",
            0x0B => "QD0",
            0x0C => "RL0",
            0x0D => "RH0",
            0x0E => "QL0",
            0x0F => "QH0",
            0x10 => "RA1",
            0x11 => "RW1",
            0x12 => "QA1",
            0x13 => "QW1",
            0x14 => "RC1",
            0x15 => "RB1",
            0x16 => "QC1",
            0x17 => "QB1",
            0x18 => "RE1",
            0x19 => "RD1",
            0x1A => "QE1",
            0x1B => "QD1",
            0x1C => "RL1",
            0x1D => "RH1",
            0x1E => "QL1",
            0x1F => "QH1",
            0x20 => "RA2",
            0x21 => "RW2",
            0x22 => "QA2",
            0x23 => "QW2",
            0x24 => "RC2",
            0x25 => "RB2",
            0x26 => "QC2",
            0x27 => "QB2",
            0x28 => "RE2",
            0x29 => "RD2",
            0x2A => "QE2",
            0x2B => "QD2",
            0x2C => "RL2",
            0x2D => "RH2",
            0x2E => "QL2",
            0x2F => "QH2",
            0x30 => "RA3",
            0x31 => "RW3",
            0x32 => "QA3",
            0x33 => "QW3",
            0x34 => "RC3",
            0x35 => "RB3",
            0x36 => "QC3",
            0x37 => "QB3",
            0x38 => "RE3",
            0x39 => "RD3",
            0x3A => "QE3",
            0x3B => "QD3",
            0x3C => "RL3",
            0x3D => "RH3",
            0x3E => "QL3",
            0x3F => "QH3",
            0xD0 => "A'",
            0xD1 => "W'",
            0xD2 => "QA'",
            0xD3 => "QW'",
            0xD4 => "C'",
            0xD5 => "B'",
            0xD6 => "QC'",
            0xD7 => "QB'",
            0xD8 => "E'",
            0xD9 => "D'",
            0xDA => "QE'",
            0xDB => "QD'",
            0xDC => "L'",
            0xDD => "H'",
            0xDE => "QL'",
            0xDF => "QH'",
            0xE0 => "A",
            0xE1 => "W",
            0xE2 => "QA",
            0xE3 => "QW",
            0xE4 => "C",
            0xE5 => "B",
            0xE6 => "QC",
            0xE7 => "QB",
            0xE8 => "E",
            0xE9 => "D",
            0xEA => "QE",
            0xEB => "QD",
            0xEC => "L",
            0xED => "H",
            0xEE => "QL",
            0xEF => "QH",
            0xF0 => "IXL",
            0xF1 => "IXH",
            0xF2 => "QIXL",
            0xF3 => "QIXH",
            0xF4 => "IYL",
            0xF5 => "IYH",
            0xF6 => "QIYL",
            0xF7 => "QIYH",
            0xF8 => "IZL",
            0xF9 => "IZH",
            0xFA => "QIZL",
            0xFB => "QIZH",
            0xFC => "SPL",
            0xFD => "SPH",
            0xFE => "QSPL",
            0xFF => "QSPH",
            _ => "R?",
        },
        Width::Word => match code & 0xFE {
            0x00 => "WA0",
            0x02 => "QWA0",
            0x04 => "BC0",
            0x06 => "QBC0",
            0x08 => "DE0",
            0x0A => "QDE0",
            0x0C => "HL0",
            0x0E => "QHL0",
            0x10 => "WA1",
            0x12 => "QWA1",
            0x14 => "BC1",
            0x16 => "QBC1",
            0x18 => "DE1",
            0x1A => "QDE1",
            0x1C => "HL1",
            0x1E => "QHL1",
            0x20 => "WA2",
            0x22 => "QWA2",
            0x24 => "BC2",
            0x26 => "QBC2",
            0x28 => "DE2",
            0x2A => "QDE2",
            0x2C => "HL2",
            0x2E => "QHL2",
            0x30 => "WA3",
            0x32 => "QWA3",
            0x34 => "BC3",
            0x36 => "QBC3",
            0x38 => "DE3",
            0x3A => "QDE3",
            0x3C => "HL3",
            0x3E => "QHL3",
            0xD0 => "WA'",
            0xD2 => "QWA'",
            0xD4 => "BC'",
            0xD6 => "QBC'",
            0xD8 => "DE'",
            0xDA => "QDE'",
            0xDC => "HL'",
            0xDE => "QHL'",
            0xE0 => "WA",
            0xE2 => "QWA",
            0xE4 => "BC",
            0xE6 => "QBC",
            0xE8 => "DE",
            0xEA => "QDE",
            0xEC => "HL",
            0xEE => "QHL",
            0xF0 => "IX",
            0xF2 => "QIX",
            0xF4 => "IY",
            0xF6 => "QIY",
            0xF8 => "IZ",
            0xFA => "QIZ",
            0xFC => "SP",
            0xFE => "QSP",
            _ => "RR?",
        },
        Width::Long => match code & 0xFC {
            0x00 => "XWA0",
            0x04 => "XBC0",
            0x08 => "XDE0",
            0x0C => "XHL0",
            0x10 => "XWA1",
            0x14 => "XBC1",
            0x18 => "XDE1",
            0x1C => "XHL1",
            0x20 => "XWA2",
            0x24 => "XBC2",
            0x28 => "XDE2",
            0x2C => "XHL2",
            0x30 => "XWA3",
            0x34 => "XBC3",
            0x38 => "XDE3",
            0x3C => "XHL3",
            0xD0 => "XWA'",
            0xD4 => "XBC'",
            0xD8 => "XDE'",
            0xDC => "XHL'",
            0xE0 => "XWA",
            0xE4 => "XBC",
            0xE8 => "XDE",
            0xEC => "XHL",
            0xF0 => "XIX",
            0xF4 => "XIY",
            0xF8 => "XIZ",
            0xFC => "XSP",
            _ => "XRR?",
        },
    }
}

/// Human-readable name for a control register index (`cr`).
pub const fn control_reg_name(code: u8) -> &'static str {
    match code {
        cr::DMAS0 => "DMAS0",
        cr::DMAS1 => "DMAS1",
        cr::DMAS2 => "DMAS2",
        cr::DMAS3 => "DMAS3",
        cr::DMAD0 => "DMAD0",
        cr::DMAD1 => "DMAD1",
        cr::DMAD2 => "DMAD2",
        cr::DMAD3 => "DMAD3",
        cr::DMAC0 => "DMAC0",
        cr::DMAM0 => "DMAM0",
        cr::DMAC1 => "DMAC1",
        cr::DMAM1 => "DMAM1",
        cr::DMAC2 => "DMAC2",
        cr::DMAM2 => "DMAM2",
        cr::DMAC3 => "DMAC3",
        cr::DMAM3 => "DMAM3",
        cr::INTNEST => "INTNEST",
        _ => "CR?",
    }
}
