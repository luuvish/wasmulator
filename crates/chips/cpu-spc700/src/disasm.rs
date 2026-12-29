// SPDX-License-Identifier: MIT
//! Lightweight, side-effect-free Sony SPC700 disassembler.

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::spc700::BusSpc700;

/// SPC700 instruction operand formatting category.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SpcOperandKind {
    Implied,
    Rel,
    Dp,
    DpX,
    DpY,
    Abs,
    AbsX,
    AbsY,
    Imm,
    IndX,
    IndXInc,
    IndDpX,
    IndDpY,
    DpDp,
    DpImm,
    IndXIndY,
    MemBit,
    MemBitNot,
    DpBit(u8),
    DpBitRel(u8),
    DpRel,
    DpXRel,
    Up,
    AbsXInd,
    TCall(u8),
}

/// Decoded single Sony SPC700 instruction produced by [`disassemble_at`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// Start address of the instruction.
    pub addr: u16,
    /// Primary opcode byte.
    pub opcode: u8,
    /// Raw encoded instruction bytes (indices `len..3` are 0).
    pub bytes: [u8; 3],
    /// Instruction length in bytes (`1..=3`).
    pub len: u8,
    /// Primary assembly mnemonic (e.g. `"MOV"`, `"ADC"`, `"DIV"`).
    pub mnemonic: &'static str,
    /// Destination/fixed operand prefix if applicable (e.g. `"A"`, `"YA"`, `"C"`).
    pub dst: &'static str,
    /// True when the destination comes second (store / reverse forms like `MOV dp, A`).
    pub mem_first: bool,
    /// Operand formatting mode.
    pub kind: SpcOperandKind,
}

impl DisassembledInstruction {
    /// Format the disassembled instruction as an owned `String` (e.g. `"MOV A, #$42"`).
    #[cfg(feature = "alloc")]
    pub fn format_text(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for DisassembledInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let b1 = self.bytes[1];
        let b2 = self.bytes[2];
        let word = u16::from_le_bytes([b1, b2]);
        let rel_target = |offset_byte: u8, inst_len: u16| -> u16 {
            self.addr
                .wrapping_add(inst_len)
                .wrapping_add(i16::from(offset_byte as i8) as u16)
        };

        let m = self.mnemonic;
        let d = self.dst;

        match self.kind {
            SpcOperandKind::Implied => {
                if d.is_empty() {
                    write!(f, "{m}")
                } else {
                    write!(f, "{m} {d}")
                }
            }
            SpcOperandKind::TCall(n) => write!(f, "TCALL {n}"),
            SpcOperandKind::Rel => {
                let target = rel_target(b1, 2);
                if d.is_empty() {
                    write!(f, "{m} ${target:04X}")
                } else {
                    write!(f, "{m} {d}, ${target:04X}")
                }
            }
            SpcOperandKind::Dp => {
                if d.is_empty() {
                    write!(f, "{m} ${b1:02X}")
                } else if self.mem_first {
                    write!(f, "{m} ${b1:02X}, {d}")
                } else {
                    write!(f, "{m} {d}, ${b1:02X}")
                }
            }
            SpcOperandKind::DpX => {
                if d.is_empty() {
                    write!(f, "{m} ${b1:02X}+X")
                } else if self.mem_first {
                    write!(f, "{m} ${b1:02X}+X, {d}")
                } else {
                    write!(f, "{m} {d}, ${b1:02X}+X")
                }
            }
            SpcOperandKind::DpY => {
                if self.mem_first {
                    write!(f, "{m} ${b1:02X}+Y, {d}")
                } else {
                    write!(f, "{m} {d}, ${b1:02X}+Y")
                }
            }
            SpcOperandKind::Abs => {
                if d.is_empty() {
                    write!(f, "{m} !${word:04X}")
                } else if self.mem_first {
                    write!(f, "{m} !${word:04X}, {d}")
                } else {
                    write!(f, "{m} {d}, !${word:04X}")
                }
            }
            SpcOperandKind::AbsX => {
                if self.mem_first {
                    write!(f, "{m} !${word:04X}+X, {d}")
                } else {
                    write!(f, "{m} {d}, !${word:04X}+X")
                }
            }
            SpcOperandKind::AbsY => {
                if self.mem_first {
                    write!(f, "{m} !${word:04X}+Y, {d}")
                } else {
                    write!(f, "{m} {d}, !${word:04X}+Y")
                }
            }
            SpcOperandKind::Imm => write!(f, "{m} {d}, #${b1:02X}"),
            SpcOperandKind::IndX => {
                if self.mem_first {
                    write!(f, "{m} (X), {d}")
                } else {
                    write!(f, "{m} {d}, (X)")
                }
            }
            SpcOperandKind::IndXInc => {
                if self.mem_first {
                    write!(f, "{m} (X)+, {d}")
                } else {
                    write!(f, "{m} {d}, (X)+")
                }
            }
            SpcOperandKind::IndDpX => {
                if self.mem_first {
                    write!(f, "{m} [${b1:02X}+X], {d}")
                } else {
                    write!(f, "{m} {d}, [${b1:02X}+X]")
                }
            }
            SpcOperandKind::IndDpY => {
                if self.mem_first {
                    write!(f, "{m} [${b1:02X}]+Y, {d}")
                } else {
                    write!(f, "{m} {d}, [${b1:02X}]+Y")
                }
            }
            SpcOperandKind::DpDp => write!(f, "{m} ${b2:02X}, ${b1:02X}"),
            SpcOperandKind::DpImm => write!(f, "{m} ${b2:02X}, #${b1:02X}"),
            SpcOperandKind::IndXIndY => write!(f, "{m} (X), (Y)"),
            SpcOperandKind::MemBit => {
                let addr13 = word & 0x1FFF;
                let bit = word >> 13;
                if d.is_empty() {
                    write!(f, "{m} ${addr13:04X}.{bit}")
                } else if self.mem_first {
                    write!(f, "{m} ${addr13:04X}.{bit}, {d}")
                } else {
                    write!(f, "{m} {d}, ${addr13:04X}.{bit}")
                }
            }
            SpcOperandKind::MemBitNot => {
                let addr13 = word & 0x1FFF;
                let bit = word >> 13;
                write!(f, "{m} {d}, /${addr13:04X}.{bit}")
            }
            SpcOperandKind::DpBit(bit) => write!(f, "{m} ${b1:02X}.{bit}"),
            SpcOperandKind::DpBitRel(bit) => {
                let target = rel_target(b2, 3);
                write!(f, "{m} ${b1:02X}.{bit}, ${target:04X}")
            }
            SpcOperandKind::DpRel => {
                let target = rel_target(b2, 3);
                write!(f, "{m} ${b1:02X}, ${target:04X}")
            }
            SpcOperandKind::DpXRel => {
                let target = rel_target(b2, 3);
                write!(f, "{m} ${b1:02X}+X, ${target:04X}")
            }
            SpcOperandKind::Up => write!(f, "{m} ${b1:02X}"),
            SpcOperandKind::AbsXInd => write!(f, "{m} [!${word:04X}+X]"),
        }
    }
}

/// Static opcode metadata used by [`disassemble_at`].
struct OpMeta {
    len: u8,
    mnemonic: &'static str,
    dst: &'static str,
    mem_first: bool,
    kind: SpcOperandKind,
}

const fn op_meta(opcode: u8) -> OpMeta {
    use SpcOperandKind::*;

    // Regular column patterns first:
    let lo = opcode & 0x0F;
    let hi = opcode >> 4;

    if lo == 0x01 {
        return OpMeta {
            len: 1,
            mnemonic: "TCALL",
            dst: "",
            mem_first: false,
            kind: TCall(hi),
        };
    }
    if lo == 0x02 {
        let bit = opcode >> 5;
        let mn = if (opcode & 0x10) == 0 { "SET1" } else { "CLR1" };
        return OpMeta {
            len: 2,
            mnemonic: mn,
            dst: "",
            mem_first: false,
            kind: DpBit(bit),
        };
    }
    if lo == 0x03 {
        let bit = opcode >> 5;
        let mn = if (opcode & 0x10) == 0 { "BBS" } else { "BBC" };
        return OpMeta {
            len: 3,
            mnemonic: mn,
            dst: "",
            mem_first: false,
            kind: DpBitRel(bit),
        };
    }

    // ALU columns 4..=9 for rows 0..=B
    if lo >= 4 && lo <= 9 && hi <= 0x0B {
        let mn = match hi >> 1 {
            0 => "OR",
            1 => "AND",
            2 => "EOR",
            3 => "CMP",
            4 => "ADC",
            _ => "SBC",
        };
        let odd = (hi & 1) != 0;
        return match (odd, lo) {
            (false, 4) => OpMeta {
                len: 2,
                mnemonic: mn,
                dst: "A",
                mem_first: false,
                kind: Dp,
            },
            (false, 5) => OpMeta {
                len: 3,
                mnemonic: mn,
                dst: "A",
                mem_first: false,
                kind: Abs,
            },
            (false, 6) => OpMeta {
                len: 1,
                mnemonic: mn,
                dst: "A",
                mem_first: false,
                kind: IndX,
            },
            (false, 7) => OpMeta {
                len: 2,
                mnemonic: mn,
                dst: "A",
                mem_first: false,
                kind: IndDpX,
            },
            (false, 8) => OpMeta {
                len: 2,
                mnemonic: mn,
                dst: "A",
                mem_first: false,
                kind: Imm,
            },
            (false, 9) => OpMeta {
                len: 3,
                mnemonic: mn,
                dst: "",
                mem_first: false,
                kind: DpDp,
            },
            (true, 4) => OpMeta {
                len: 2,
                mnemonic: mn,
                dst: "A",
                mem_first: false,
                kind: DpX,
            },
            (true, 5) => OpMeta {
                len: 3,
                mnemonic: mn,
                dst: "A",
                mem_first: false,
                kind: AbsX,
            },
            (true, 6) => OpMeta {
                len: 3,
                mnemonic: mn,
                dst: "A",
                mem_first: false,
                kind: AbsY,
            },
            (true, 7) => OpMeta {
                len: 2,
                mnemonic: mn,
                dst: "A",
                mem_first: false,
                kind: IndDpY,
            },
            (true, 8) => OpMeta {
                len: 3,
                mnemonic: mn,
                dst: "",
                mem_first: false,
                kind: DpImm,
            },
            _ => OpMeta {
                len: 1,
                mnemonic: mn,
                dst: "",
                mem_first: false,
                kind: IndXIndY,
            },
        };
    }

    // Shift/RMW columns B..=C for rows 0..=B
    if (lo == 0x0B || lo == 0x0C) && hi <= 0x0B {
        let mn = match hi >> 1 {
            0 => "ASL",
            1 => "ROL",
            2 => "LSR",
            3 => "ROR",
            4 => "DEC",
            _ => "INC",
        };
        let odd = (hi & 1) != 0;
        return match (lo, odd) {
            (0x0B, false) => OpMeta {
                len: 2,
                mnemonic: mn,
                dst: "",
                mem_first: false,
                kind: Dp,
            },
            (0x0B, true) => OpMeta {
                len: 2,
                mnemonic: mn,
                dst: "",
                mem_first: false,
                kind: DpX,
            },
            (0x0C, false) => OpMeta {
                len: 3,
                mnemonic: mn,
                dst: "",
                mem_first: false,
                kind: Abs,
            },
            _ => OpMeta {
                len: 1,
                mnemonic: mn,
                dst: "A",
                mem_first: false,
                kind: Implied,
            },
        };
    }

    match opcode {
        // Column 0
        0x00 => OpMeta {
            len: 1,
            mnemonic: "NOP",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0x10 => OpMeta {
            len: 2,
            mnemonic: "BPL",
            dst: "",
            mem_first: false,
            kind: Rel,
        },
        0x20 => OpMeta {
            len: 1,
            mnemonic: "CLRP",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0x30 => OpMeta {
            len: 2,
            mnemonic: "BMI",
            dst: "",
            mem_first: false,
            kind: Rel,
        },
        0x40 => OpMeta {
            len: 1,
            mnemonic: "SETP",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0x50 => OpMeta {
            len: 2,
            mnemonic: "BVC",
            dst: "",
            mem_first: false,
            kind: Rel,
        },
        0x60 => OpMeta {
            len: 1,
            mnemonic: "CLRC",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0x70 => OpMeta {
            len: 2,
            mnemonic: "BVS",
            dst: "",
            mem_first: false,
            kind: Rel,
        },
        0x80 => OpMeta {
            len: 1,
            mnemonic: "SETC",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0x90 => OpMeta {
            len: 2,
            mnemonic: "BCC",
            dst: "",
            mem_first: false,
            kind: Rel,
        },
        0xA0 => OpMeta {
            len: 1,
            mnemonic: "EI",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0xB0 => OpMeta {
            len: 2,
            mnemonic: "BCS",
            dst: "",
            mem_first: false,
            kind: Rel,
        },
        0xC0 => OpMeta {
            len: 1,
            mnemonic: "DI",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0xD0 => OpMeta {
            len: 2,
            mnemonic: "BNE",
            dst: "",
            mem_first: false,
            kind: Rel,
        },
        0xE0 => OpMeta {
            len: 1,
            mnemonic: "CLRV",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0xF0 => OpMeta {
            len: 2,
            mnemonic: "BEQ",
            dst: "",
            mem_first: false,
            kind: Rel,
        },

        // Rows C..F, Columns 4..9
        0xC4 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "A",
            mem_first: true,
            kind: Dp,
        },
        0xC5 => OpMeta {
            len: 3,
            mnemonic: "MOV",
            dst: "A",
            mem_first: true,
            kind: Abs,
        },
        0xC6 => OpMeta {
            len: 1,
            mnemonic: "MOV",
            dst: "A",
            mem_first: true,
            kind: IndX,
        },
        0xC7 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "A",
            mem_first: true,
            kind: IndDpX,
        },
        0xC8 => OpMeta {
            len: 2,
            mnemonic: "CMP",
            dst: "X",
            mem_first: false,
            kind: Imm,
        },
        0xC9 => OpMeta {
            len: 3,
            mnemonic: "MOV",
            dst: "X",
            mem_first: true,
            kind: Abs,
        },
        0xD4 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "A",
            mem_first: true,
            kind: DpX,
        },
        0xD5 => OpMeta {
            len: 3,
            mnemonic: "MOV",
            dst: "A",
            mem_first: true,
            kind: AbsX,
        },
        0xD6 => OpMeta {
            len: 3,
            mnemonic: "MOV",
            dst: "A",
            mem_first: true,
            kind: AbsY,
        },
        0xD7 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "A",
            mem_first: true,
            kind: IndDpY,
        },
        0xD8 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "X",
            mem_first: true,
            kind: Dp,
        },
        0xD9 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "X",
            mem_first: true,
            kind: DpY,
        },
        0xE4 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "A",
            mem_first: false,
            kind: Dp,
        },
        0xE5 => OpMeta {
            len: 3,
            mnemonic: "MOV",
            dst: "A",
            mem_first: false,
            kind: Abs,
        },
        0xE6 => OpMeta {
            len: 1,
            mnemonic: "MOV",
            dst: "A",
            mem_first: false,
            kind: IndX,
        },
        0xE7 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "A",
            mem_first: false,
            kind: IndDpX,
        },
        0xE8 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "A",
            mem_first: false,
            kind: Imm,
        },
        0xE9 => OpMeta {
            len: 3,
            mnemonic: "MOV",
            dst: "X",
            mem_first: false,
            kind: Abs,
        },
        0xF4 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "A",
            mem_first: false,
            kind: DpX,
        },
        0xF5 => OpMeta {
            len: 3,
            mnemonic: "MOV",
            dst: "A",
            mem_first: false,
            kind: AbsX,
        },
        0xF6 => OpMeta {
            len: 3,
            mnemonic: "MOV",
            dst: "A",
            mem_first: false,
            kind: AbsY,
        },
        0xF7 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "A",
            mem_first: false,
            kind: IndDpY,
        },
        0xF8 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "X",
            mem_first: false,
            kind: Dp,
        },
        0xF9 => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "X",
            mem_first: false,
            kind: DpY,
        },

        // Column A
        0x0A => OpMeta {
            len: 3,
            mnemonic: "OR1",
            dst: "C",
            mem_first: false,
            kind: MemBit,
        },
        0x1A => OpMeta {
            len: 2,
            mnemonic: "DECW",
            dst: "",
            mem_first: false,
            kind: Dp,
        },
        0x2A => OpMeta {
            len: 3,
            mnemonic: "OR1",
            dst: "C",
            mem_first: false,
            kind: MemBitNot,
        },
        0x3A => OpMeta {
            len: 2,
            mnemonic: "INCW",
            dst: "",
            mem_first: false,
            kind: Dp,
        },
        0x4A => OpMeta {
            len: 3,
            mnemonic: "AND1",
            dst: "C",
            mem_first: false,
            kind: MemBit,
        },
        0x5A => OpMeta {
            len: 2,
            mnemonic: "CMPW",
            dst: "YA",
            mem_first: false,
            kind: Dp,
        },
        0x6A => OpMeta {
            len: 3,
            mnemonic: "AND1",
            dst: "C",
            mem_first: false,
            kind: MemBitNot,
        },
        0x7A => OpMeta {
            len: 2,
            mnemonic: "ADDW",
            dst: "YA",
            mem_first: false,
            kind: Dp,
        },
        0x8A => OpMeta {
            len: 3,
            mnemonic: "EOR1",
            dst: "C",
            mem_first: false,
            kind: MemBit,
        },
        0x9A => OpMeta {
            len: 2,
            mnemonic: "SUBW",
            dst: "YA",
            mem_first: false,
            kind: Dp,
        },
        0xAA => OpMeta {
            len: 3,
            mnemonic: "MOV1",
            dst: "C",
            mem_first: false,
            kind: MemBit,
        },
        0xBA => OpMeta {
            len: 2,
            mnemonic: "MOVW",
            dst: "YA",
            mem_first: false,
            kind: Dp,
        },
        0xCA => OpMeta {
            len: 3,
            mnemonic: "MOV1",
            dst: "C",
            mem_first: true,
            kind: MemBit,
        },
        0xDA => OpMeta {
            len: 2,
            mnemonic: "MOVW",
            dst: "YA",
            mem_first: true,
            kind: Dp,
        },
        0xEA => OpMeta {
            len: 3,
            mnemonic: "NOT1",
            dst: "",
            mem_first: false,
            kind: MemBit,
        },
        0xFA => OpMeta {
            len: 3,
            mnemonic: "MOV",
            dst: "",
            mem_first: false,
            kind: DpDp,
        },

        // Rows C..F, Columns B..C
        0xCB => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "Y",
            mem_first: true,
            kind: Dp,
        },
        0xDB => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "Y",
            mem_first: true,
            kind: DpX,
        },
        0xEB => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "Y",
            mem_first: false,
            kind: Dp,
        },
        0xFB => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "Y",
            mem_first: false,
            kind: DpX,
        },
        0xCC => OpMeta {
            len: 3,
            mnemonic: "MOV",
            dst: "Y",
            mem_first: true,
            kind: Abs,
        },
        0xDC => OpMeta {
            len: 1,
            mnemonic: "DEC",
            dst: "Y",
            mem_first: false,
            kind: Implied,
        },
        0xEC => OpMeta {
            len: 3,
            mnemonic: "MOV",
            dst: "Y",
            mem_first: false,
            kind: Abs,
        },
        0xFC => OpMeta {
            len: 1,
            mnemonic: "INC",
            dst: "Y",
            mem_first: false,
            kind: Implied,
        },

        // Column D
        0x0D => OpMeta {
            len: 1,
            mnemonic: "PUSH",
            dst: "PSW",
            mem_first: false,
            kind: Implied,
        },
        0x1D => OpMeta {
            len: 1,
            mnemonic: "DEC",
            dst: "X",
            mem_first: false,
            kind: Implied,
        },
        0x2D => OpMeta {
            len: 1,
            mnemonic: "PUSH",
            dst: "A",
            mem_first: false,
            kind: Implied,
        },
        0x3D => OpMeta {
            len: 1,
            mnemonic: "INC",
            dst: "X",
            mem_first: false,
            kind: Implied,
        },
        0x4D => OpMeta {
            len: 1,
            mnemonic: "PUSH",
            dst: "X",
            mem_first: false,
            kind: Implied,
        },
        0x5D => OpMeta {
            len: 1,
            mnemonic: "MOV",
            dst: "X, A",
            mem_first: false,
            kind: Implied,
        },
        0x6D => OpMeta {
            len: 1,
            mnemonic: "PUSH",
            dst: "Y",
            mem_first: false,
            kind: Implied,
        },
        0x7D => OpMeta {
            len: 1,
            mnemonic: "MOV",
            dst: "A, X",
            mem_first: false,
            kind: Implied,
        },
        0x8D => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "Y",
            mem_first: false,
            kind: Imm,
        },
        0x9D => OpMeta {
            len: 1,
            mnemonic: "MOV",
            dst: "X, SP",
            mem_first: false,
            kind: Implied,
        },
        0xAD => OpMeta {
            len: 2,
            mnemonic: "CMP",
            dst: "Y",
            mem_first: false,
            kind: Imm,
        },
        0xBD => OpMeta {
            len: 1,
            mnemonic: "MOV",
            dst: "SP, X",
            mem_first: false,
            kind: Implied,
        },
        0xCD => OpMeta {
            len: 2,
            mnemonic: "MOV",
            dst: "X",
            mem_first: false,
            kind: Imm,
        },
        0xDD => OpMeta {
            len: 1,
            mnemonic: "MOV",
            dst: "A, Y",
            mem_first: false,
            kind: Implied,
        },
        0xED => OpMeta {
            len: 1,
            mnemonic: "NOTC",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0xFD => OpMeta {
            len: 1,
            mnemonic: "MOV",
            dst: "Y, A",
            mem_first: false,
            kind: Implied,
        },

        // Column E
        0x0E => OpMeta {
            len: 3,
            mnemonic: "TSET1",
            dst: "",
            mem_first: false,
            kind: Abs,
        },
        0x1E => OpMeta {
            len: 3,
            mnemonic: "CMP",
            dst: "X",
            mem_first: false,
            kind: Abs,
        },
        0x2E => OpMeta {
            len: 3,
            mnemonic: "CBNE",
            dst: "",
            mem_first: false,
            kind: DpRel,
        },
        0x3E => OpMeta {
            len: 2,
            mnemonic: "CMP",
            dst: "X",
            mem_first: false,
            kind: Dp,
        },
        0x4E => OpMeta {
            len: 3,
            mnemonic: "TCLR1",
            dst: "",
            mem_first: false,
            kind: Abs,
        },
        0x5E => OpMeta {
            len: 3,
            mnemonic: "CMP",
            dst: "Y",
            mem_first: false,
            kind: Abs,
        },
        0x6E => OpMeta {
            len: 3,
            mnemonic: "DBNZ",
            dst: "",
            mem_first: false,
            kind: DpRel,
        },
        0x7E => OpMeta {
            len: 2,
            mnemonic: "CMP",
            dst: "Y",
            mem_first: false,
            kind: Dp,
        },
        0x8E => OpMeta {
            len: 1,
            mnemonic: "POP",
            dst: "PSW",
            mem_first: false,
            kind: Implied,
        },
        0x9E => OpMeta {
            len: 1,
            mnemonic: "DIV",
            dst: "YA, X",
            mem_first: false,
            kind: Implied,
        },
        0xAE => OpMeta {
            len: 1,
            mnemonic: "POP",
            dst: "A",
            mem_first: false,
            kind: Implied,
        },
        0xBE => OpMeta {
            len: 1,
            mnemonic: "DAS",
            dst: "A",
            mem_first: false,
            kind: Implied,
        },
        0xCE => OpMeta {
            len: 1,
            mnemonic: "POP",
            dst: "X",
            mem_first: false,
            kind: Implied,
        },
        0xDE => OpMeta {
            len: 3,
            mnemonic: "CBNE",
            dst: "",
            mem_first: false,
            kind: DpXRel,
        },
        0xEE => OpMeta {
            len: 1,
            mnemonic: "POP",
            dst: "Y",
            mem_first: false,
            kind: Implied,
        },
        0xFE => OpMeta {
            len: 2,
            mnemonic: "DBNZ",
            dst: "Y",
            mem_first: false,
            kind: Rel,
        },

        // Column F
        0x0F => OpMeta {
            len: 1,
            mnemonic: "BRK",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0x1F => OpMeta {
            len: 3,
            mnemonic: "JMP",
            dst: "",
            mem_first: false,
            kind: AbsXInd,
        },
        0x2F => OpMeta {
            len: 2,
            mnemonic: "BRA",
            dst: "",
            mem_first: false,
            kind: Rel,
        },
        0x3F => OpMeta {
            len: 3,
            mnemonic: "CALL",
            dst: "",
            mem_first: false,
            kind: Abs,
        },
        0x4F => OpMeta {
            len: 2,
            mnemonic: "PCALL",
            dst: "",
            mem_first: false,
            kind: Up,
        },
        0x5F => OpMeta {
            len: 3,
            mnemonic: "JMP",
            dst: "",
            mem_first: false,
            kind: Abs,
        },
        0x6F => OpMeta {
            len: 1,
            mnemonic: "RET",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0x7F => OpMeta {
            len: 1,
            mnemonic: "RETI",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0x8F => OpMeta {
            len: 3,
            mnemonic: "MOV",
            dst: "",
            mem_first: false,
            kind: DpImm,
        },
        0x9F => OpMeta {
            len: 1,
            mnemonic: "XCN",
            dst: "A",
            mem_first: false,
            kind: Implied,
        },
        0xAF => OpMeta {
            len: 1,
            mnemonic: "MOV",
            dst: "A",
            mem_first: true,
            kind: IndXInc,
        },
        0xBF => OpMeta {
            len: 1,
            mnemonic: "MOV",
            dst: "A",
            mem_first: false,
            kind: IndXInc,
        },
        0xCF => OpMeta {
            len: 1,
            mnemonic: "MUL",
            dst: "YA",
            mem_first: false,
            kind: Implied,
        },
        0xDF => OpMeta {
            len: 1,
            mnemonic: "DAA",
            dst: "A",
            mem_first: false,
            kind: Implied,
        },
        0xEF => OpMeta {
            len: 1,
            mnemonic: "SLEEP",
            dst: "",
            mem_first: false,
            kind: Implied,
        },
        0xFF => OpMeta {
            len: 1,
            mnemonic: "STOP",
            dst: "",
            mem_first: false,
            kind: Implied,
        },

        // Exhaustive: all 256 opcodes are handled above.
        _ => unreachable!(),
    }
}

/// Disassemble one Sony SPC700 instruction at `addr` using side-effect-free [`BusSpc700::peek`].
pub fn disassemble_at<B: BusSpc700>(bus: &B, addr: u16) -> DisassembledInstruction {
    let opcode = bus.peek(addr);
    let meta = op_meta(opcode);
    let mut bytes = [0u8; 3];
    bytes[0] = opcode;
    if meta.len >= 2 {
        bytes[1] = bus.peek(addr.wrapping_add(1));
    }
    if meta.len >= 3 {
        bytes[2] = bus.peek(addr.wrapping_add(2));
    }
    DisassembledInstruction {
        addr,
        opcode,
        bytes,
        len: meta.len,
        mnemonic: meta.mnemonic,
        dst: meta.dst,
        mem_first: meta.mem_first,
        kind: meta.kind,
    }
}
