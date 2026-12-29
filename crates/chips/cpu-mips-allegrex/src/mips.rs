// SPDX-License-Identifier: MIT
//! MIPS32 R2 + Sony Allegrex ISA decoder and single-instruction executor.
//!
//! Decodes every 32-bit instruction into a compact [`DecodedOp`] and executes
//! it identically for single-step interpretation and cached basic blocks.

use crate::cp0::ExceptionCode;
use crate::ir::{
    DecodedOp, ExecResult, OpKind, StoreSpan, FLAG_BRANCH, FLAG_BRANCH_LIKELY, FLAG_JIT_SUPPORTED,
    FLAG_STORE, FLAG_TERMINATOR,
};
use crate::{AllegrexState, BusMips, SyscallAction};

#[inline(always)]
const fn sext16(v: u32) -> u32 {
    ((v & 0xFFFF) as i16) as i32 as u32
}

/// Decode one 32-bit MIPS32 / Allegrex / COP1 / COP2 instruction word into a
/// compact [`DecodedOp`].
pub const fn decode_mips(raw: u32) -> DecodedOp {
    if raw == 0 {
        return DecodedOp::empty();
    }

    let op = (raw >> 26) & 0x3F;
    let rs = ((raw >> 21) & 0x1F) as u8;
    let rt = ((raw >> 16) & 0x1F) as u8;
    let rd = ((raw >> 11) & 0x1F) as u8;
    let sa = ((raw >> 6) & 0x1F) as u8;
    let funct = (raw & 0x3F) as u8;

    match op {
        // ---- SPECIAL (0x00) ----
        0x00 => match funct {
            0x00 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Sll,
                a: rs,
                b: rt,
                c: rd,
                sub: sa,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x01 => {
                let kind = if (rt & 1) == 0 {
                    OpKind::Movf
                } else {
                    OpKind::Movt
                };
                DecodedOp {
                    raw,
                    imm: 0,
                    kind,
                    a: rs,
                    b: rt,
                    c: rd,
                    sub: (rt >> 2) & 7,
                    flags: 0,
                }
            }
            0x02 => {
                let kind = if (rs & 1) == 0 {
                    OpKind::Srl
                } else {
                    OpKind::Rotr
                };
                DecodedOp {
                    raw,
                    imm: 0,
                    kind,
                    a: rs,
                    b: rt,
                    c: rd,
                    sub: sa,
                    flags: FLAG_JIT_SUPPORTED,
                }
            }
            0x03 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Sra,
                a: rs,
                b: rt,
                c: rd,
                sub: sa,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x04 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Sllv,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x06 => {
                let kind = if (sa & 1) == 0 {
                    OpKind::Srlv
                } else {
                    OpKind::Rotrv
                };
                DecodedOp {
                    raw,
                    imm: 0,
                    kind,
                    a: rs,
                    b: rt,
                    c: rd,
                    sub: sa,
                    flags: FLAG_JIT_SUPPORTED,
                }
            }
            0x07 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Srav,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x08 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Jr,
                a: rs,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_BRANCH | FLAG_JIT_SUPPORTED,
            },
            0x09 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Jalr,
                a: rs,
                b: 0,
                c: rd,
                sub: 0,
                flags: FLAG_BRANCH | FLAG_JIT_SUPPORTED,
            },
            0x0A => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Movz,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x0B => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Movn,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x0C => DecodedOp {
                raw,
                imm: (raw >> 6) & 0x000F_FFFF,
                kind: OpKind::Syscall,
                a: 0,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_TERMINATOR,
            },
            0x0D => DecodedOp {
                raw,
                imm: (raw >> 6) & 0x000F_FFFF,
                kind: OpKind::Break,
                a: 0,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_TERMINATOR,
            },
            0x0F => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Sync,
                a: 0,
                b: 0,
                c: 0,
                sub: sa,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x10 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mfhi,
                a: 0,
                b: 0,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x11 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mthi,
                a: rs,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x12 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mflo,
                a: 0,
                b: 0,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x13 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mtlo,
                a: rs,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            // Allegrex CLZ / CLO in SPECIAL
            0x16 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Clz,
                a: rs,
                b: 0,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x17 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Clo,
                a: rs,
                b: 0,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x18 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mult,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x19 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Multu,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x1A => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Div,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: 0,
            },
            0x1B => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Divu,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: 0,
            },
            // Allegrex MADD / MADDU in SPECIAL
            0x1C => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Madd,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x1D => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Maddu,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x20 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Add,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x21 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Addu,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x22 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Sub,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x23 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Subu,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x24 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::And,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x25 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Or,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x26 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Xor,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x27 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Nor,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x2A => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Slt,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x2B => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Sltu,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            // Allegrex MAX / MIN / MSUB / MSUBU in SPECIAL
            0x2C => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Max,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x2D => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Min,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x2E => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Msub,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x2F => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Msubu,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x30..=0x34 | 0x36 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::TrapReg,
                a: rs,
                b: rt,
                c: 0,
                sub: funct,
                flags: FLAG_TERMINATOR,
            },
            _ => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Reserved,
                a: 0,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_TERMINATOR,
            },
        },

        // ---- REGIMM (0x01) ----
        0x01 => {
            let off = sext16(raw) << 2;
            match rt {
                0x00 => DecodedOp {
                    raw,
                    imm: off,
                    kind: OpKind::Bltz,
                    a: rs,
                    b: 0,
                    c: 0,
                    sub: 0,
                    flags: FLAG_BRANCH | FLAG_JIT_SUPPORTED,
                },
                0x01 => DecodedOp {
                    raw,
                    imm: off,
                    kind: OpKind::Bgez,
                    a: rs,
                    b: 0,
                    c: 0,
                    sub: 0,
                    flags: FLAG_BRANCH | FLAG_JIT_SUPPORTED,
                },
                0x02 => DecodedOp {
                    raw,
                    imm: off,
                    kind: OpKind::Bltzl,
                    a: rs,
                    b: 0,
                    c: 0,
                    sub: 0,
                    flags: FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
                },
                0x03 => DecodedOp {
                    raw,
                    imm: off,
                    kind: OpKind::Bgezl,
                    a: rs,
                    b: 0,
                    c: 0,
                    sub: 0,
                    flags: FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
                },
                0x08..=0x0C | 0x0E => DecodedOp {
                    raw,
                    imm: sext16(raw),
                    kind: OpKind::TrapImm,
                    a: rs,
                    b: 0,
                    c: 0,
                    sub: rt,
                    flags: FLAG_TERMINATOR,
                },
                0x10 => DecodedOp {
                    raw,
                    imm: off,
                    kind: OpKind::Bltzal,
                    a: rs,
                    b: 0,
                    c: 31,
                    sub: 0,
                    flags: FLAG_BRANCH | FLAG_JIT_SUPPORTED,
                },
                0x11 => DecodedOp {
                    raw,
                    imm: off,
                    kind: OpKind::Bgezal,
                    a: rs,
                    b: 0,
                    c: 31,
                    sub: 0,
                    flags: FLAG_BRANCH | FLAG_JIT_SUPPORTED,
                },
                0x12 => DecodedOp {
                    raw,
                    imm: off,
                    kind: OpKind::Bltzall,
                    a: rs,
                    b: 0,
                    c: 31,
                    sub: 0,
                    flags: FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
                },
                0x13 => DecodedOp {
                    raw,
                    imm: off,
                    kind: OpKind::Bgezall,
                    a: rs,
                    b: 0,
                    c: 31,
                    sub: 0,
                    flags: FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
                },
                _ => DecodedOp {
                    raw,
                    imm: 0,
                    kind: OpKind::Reserved,
                    a: 0,
                    b: 0,
                    c: 0,
                    sub: 0,
                    flags: FLAG_TERMINATOR,
                },
            }
        }

        // ---- Jumps & Branches ----
        0x02 => DecodedOp {
            raw,
            imm: (raw & 0x03FF_FFFF) << 2,
            kind: OpKind::J,
            a: 0,
            b: 0,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH | FLAG_JIT_SUPPORTED,
        },
        0x03 => DecodedOp {
            raw,
            imm: (raw & 0x03FF_FFFF) << 2,
            kind: OpKind::Jal,
            a: 0,
            b: 0,
            c: 31,
            sub: 0,
            flags: FLAG_BRANCH | FLAG_JIT_SUPPORTED,
        },
        0x04 => DecodedOp {
            raw,
            imm: sext16(raw) << 2,
            kind: OpKind::Beq,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH | FLAG_JIT_SUPPORTED,
        },
        0x05 => DecodedOp {
            raw,
            imm: sext16(raw) << 2,
            kind: OpKind::Bne,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH | FLAG_JIT_SUPPORTED,
        },
        0x06 => DecodedOp {
            raw,
            imm: sext16(raw) << 2,
            kind: OpKind::Blez,
            a: rs,
            b: 0,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH | FLAG_JIT_SUPPORTED,
        },
        0x07 => DecodedOp {
            raw,
            imm: sext16(raw) << 2,
            kind: OpKind::Bgtz,
            a: rs,
            b: 0,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH | FLAG_JIT_SUPPORTED,
        },

        // ---- ALU Immediates ----
        0x08 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Addi,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x09 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Addiu,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        },
        0x0A => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Slti,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        },
        0x0B => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Sltiu,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        },
        0x0C => DecodedOp {
            raw,
            imm: raw & 0xFFFF,
            kind: OpKind::Andi,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        },
        0x0D => DecodedOp {
            raw,
            imm: raw & 0xFFFF,
            kind: OpKind::Ori,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        },
        0x0E => DecodedOp {
            raw,
            imm: raw & 0xFFFF,
            kind: OpKind::Xori,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        },
        0x0F => DecodedOp {
            raw,
            imm: (raw & 0xFFFF) << 16,
            kind: OpKind::Lui,
            a: 0,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        },

        // ---- COP0 (0x10) ----
        0x10 => match rs {
            0x00 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mfc0,
                a: 0,
                b: rt,
                c: rd,
                sub: (raw & 7) as u8,
                flags: 0,
            },
            0x04 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mtc0,
                a: 0,
                b: rt,
                c: rd,
                sub: (raw & 7) as u8,
                flags: FLAG_TERMINATOR,
            },
            0x10..=0x1F => match funct {
                0x18 => DecodedOp {
                    raw,
                    imm: 0,
                    kind: OpKind::Eret,
                    a: 0,
                    b: 0,
                    c: 0,
                    sub: 0,
                    flags: FLAG_TERMINATOR,
                },
                0x20 => DecodedOp {
                    raw,
                    imm: 0,
                    kind: OpKind::Wait,
                    a: 0,
                    b: 0,
                    c: 0,
                    sub: 0,
                    flags: FLAG_TERMINATOR,
                },
                _ => DecodedOp {
                    raw,
                    imm: 0,
                    kind: OpKind::Reserved,
                    a: 0,
                    b: 0,
                    c: 0,
                    sub: 0,
                    flags: FLAG_TERMINATOR,
                },
            },
            _ => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Reserved,
                a: 0,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_TERMINATOR,
            },
        },

        // ---- COP1 FPU (0x11) ----
        0x11 => match rs {
            0x00 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mfc1,
                a: 0,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x02 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Cfc1,
                a: 0,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x04 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mtc1,
                a: 0,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x06 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Ctc1,
                a: 0,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x08 => {
                let likely = (rt & 2) != 0;
                DecodedOp {
                    raw,
                    imm: sext16(raw) << 2,
                    kind: OpKind::Bc1,
                    a: 0,
                    b: 0,
                    c: 0,
                    sub: rt & 3,
                    flags: if likely {
                        FLAG_BRANCH | FLAG_BRANCH_LIKELY
                    } else {
                        FLAG_BRANCH
                    },
                }
            }
            0x10 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Cop1FmtS,
                a: rd,
                b: rt,
                c: sa,
                sub: funct,
                flags: 0,
            },
            0x14 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Cop1FmtW,
                a: rd,
                b: rt,
                c: sa,
                sub: funct,
                flags: 0,
            },
            _ => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Reserved,
                a: 0,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_TERMINATOR,
            },
        },

        // ---- COP2 VFPU move/control/branch (0x12) ----
        0x12 => match rs {
            0x03 => {
                let kind = if (raw & 0x80) == 0 {
                    OpKind::Mfv
                } else {
                    OpKind::Mfvc
                };
                DecodedOp {
                    raw,
                    imm: 0,
                    kind,
                    a: (raw & 0x7F) as u8,
                    b: rt,
                    c: 0,
                    sub: 0,
                    flags: 0,
                }
            }
            0x07 => {
                let kind = if (raw & 0x80) == 0 {
                    OpKind::Mtv
                } else {
                    OpKind::Mtvc
                };
                DecodedOp {
                    raw,
                    imm: 0,
                    kind,
                    a: (raw & 0x7F) as u8,
                    b: rt,
                    c: 0,
                    sub: 0,
                    flags: 0,
                }
            }
            0x08 => {
                let likely = (rt & 2) != 0;
                DecodedOp {
                    raw,
                    imm: sext16(raw) << 2,
                    kind: OpKind::Bv,
                    a: 0,
                    b: 0,
                    c: 0,
                    sub: rt,
                    flags: if likely {
                        FLAG_BRANCH | FLAG_BRANCH_LIKELY
                    } else {
                        FLAG_BRANCH
                    },
                }
            }
            _ => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Reserved,
                a: 0,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_TERMINATOR,
            },
        },

        // ---- Branch-Likely ----
        0x14 => DecodedOp {
            raw,
            imm: sext16(raw) << 2,
            kind: OpKind::Beql,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
        },
        0x15 => DecodedOp {
            raw,
            imm: sext16(raw) << 2,
            kind: OpKind::Bnel,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
        },
        0x16 => DecodedOp {
            raw,
            imm: sext16(raw) << 2,
            kind: OpKind::Blezl,
            a: rs,
            b: 0,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
        },
        0x17 => DecodedOp {
            raw,
            imm: sext16(raw) << 2,
            kind: OpKind::Bgtzl,
            a: rs,
            b: 0,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
        },

        // ---- VFPU0 / VFPU1 / VFPU3 ----
        0x18 => DecodedOp {
            raw,
            imm: 0,
            kind: OpKind::Vfpu0,
            a: 0,
            b: 0,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x19 => DecodedOp {
            raw,
            imm: 0,
            kind: OpKind::Vfpu1,
            a: 0,
            b: 0,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x1B => DecodedOp {
            raw,
            imm: 0,
            kind: OpKind::Vfpu3,
            a: 0,
            b: 0,
            c: 0,
            sub: 0,
            flags: 0,
        },

        // ---- SPECIAL2 (0x1C) ----
        0x1C => match funct {
            0x00 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Madd,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x01 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Maddu,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x02 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mul,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x04 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Msub,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x05 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Msubu,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x20 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Clz,
                a: rs,
                b: 0,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x21 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Clo,
                a: rs,
                b: 0,
                c: rd,
                sub: 0,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x24 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mfic,
                a: 0,
                b: rt,
                c: 0,
                sub: 0,
                flags: FLAG_TERMINATOR,
            },
            0x26 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mtic,
                a: 0,
                b: rt,
                c: 0,
                sub: 0,
                flags: FLAG_TERMINATOR,
            },
            _ => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Reserved,
                a: 0,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_TERMINATOR,
            },
        },

        // ---- SPECIAL3 (0x1F) ----
        0x1F => match funct {
            0x00 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Ext,
                a: rs,
                b: rt,
                c: sa,
                sub: rd + 1,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x04 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Ins,
                a: rs,
                b: rt,
                c: sa,
                sub: rd,
                flags: FLAG_JIT_SUPPORTED,
            },
            0x20 => match sa {
                0x02 => DecodedOp {
                    raw,
                    imm: 0,
                    kind: OpKind::Wsbh,
                    a: 0,
                    b: rt,
                    c: rd,
                    sub: 0,
                    flags: FLAG_JIT_SUPPORTED,
                },
                0x03 => DecodedOp {
                    raw,
                    imm: 0,
                    kind: OpKind::Wsbw,
                    a: 0,
                    b: rt,
                    c: rd,
                    sub: 0,
                    flags: FLAG_JIT_SUPPORTED,
                },
                0x10 => DecodedOp {
                    raw,
                    imm: 0,
                    kind: OpKind::Seb,
                    a: 0,
                    b: rt,
                    c: rd,
                    sub: 0,
                    flags: FLAG_JIT_SUPPORTED,
                },
                0x14 => DecodedOp {
                    raw,
                    imm: 0,
                    kind: OpKind::Bitrev,
                    a: 0,
                    b: rt,
                    c: rd,
                    sub: 0,
                    flags: 0,
                },
                0x18 => DecodedOp {
                    raw,
                    imm: 0,
                    kind: OpKind::Seh,
                    a: 0,
                    b: rt,
                    c: rd,
                    sub: 0,
                    flags: FLAG_JIT_SUPPORTED,
                },
                _ => DecodedOp {
                    raw,
                    imm: 0,
                    kind: OpKind::Reserved,
                    a: 0,
                    b: 0,
                    c: 0,
                    sub: 0,
                    flags: FLAG_TERMINATOR,
                },
            },
            0x3B => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Rdhwr,
                a: 0,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            _ => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Reserved,
                a: 0,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_TERMINATOR,
            },
        },

        // ---- Loads & Stores ----
        0x20 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Lb,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        },
        0x21 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Lh,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        },
        0x22 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Lwl,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x23 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Lw,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        },
        0x24 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Lbu,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        },
        0x25 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Lhu,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_JIT_SUPPORTED,
        },
        0x26 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Lwr,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x28 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Sb,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE | FLAG_JIT_SUPPORTED,
        },
        0x29 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Sh,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE | FLAG_JIT_SUPPORTED,
        },
        0x2A => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Swl,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },
        0x2B => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Sw,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE | FLAG_JIT_SUPPORTED,
        },
        0x2E => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Swr,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },
        0x2F => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Cache,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_TERMINATOR,
        },
        0x30 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Ll,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x31 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Lwc1,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x32 => DecodedOp {
            raw,
            imm: sext16(raw & 0xFFFC),
            kind: OpKind::Lvs,
            a: rs,
            b: (((raw & 3) << 5) | ((raw >> 16) & 0x1F)) as u8,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x34 => DecodedOp {
            raw,
            imm: 0,
            kind: OpKind::Vfpu4,
            a: 0,
            b: 0,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x35 => DecodedOp {
            raw,
            imm: sext16(raw & 0xFFFC),
            kind: if (raw & 2) == 0 {
                OpKind::Lvlq
            } else {
                OpKind::Lvrq
            },
            a: rs,
            b: (((raw & 1) << 5) | ((raw >> 16) & 0x1F)) as u8,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x36 => DecodedOp {
            raw,
            imm: sext16(raw & 0xFFFC),
            kind: OpKind::Lvq,
            a: rs,
            b: (((raw & 1) << 5) | ((raw >> 16) & 0x1F)) as u8,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x37 => DecodedOp {
            raw,
            imm: 0,
            kind: OpKind::Vfpu5,
            a: 0,
            b: 0,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x38 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Sc,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },
        0x39 => DecodedOp {
            raw,
            imm: sext16(raw),
            kind: OpKind::Swc1,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },
        0x3A => DecodedOp {
            raw,
            imm: sext16(raw & 0xFFFC),
            kind: OpKind::Svs,
            a: rs,
            b: (((raw & 3) << 5) | ((raw >> 16) & 0x1F)) as u8,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },
        0x3C => DecodedOp {
            raw,
            imm: 0,
            kind: OpKind::Vfpu6,
            a: 0,
            b: 0,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x3D => DecodedOp {
            raw,
            imm: sext16(raw & 0xFFFC),
            kind: if (raw & 2) == 0 {
                OpKind::Svlq
            } else {
                OpKind::Svrq
            },
            a: rs,
            b: (((raw & 1) << 5) | ((raw >> 16) & 0x1F)) as u8,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },
        0x3E => DecodedOp {
            raw,
            imm: sext16(raw & 0xFFFC),
            kind: OpKind::Svq,
            a: rs,
            b: (((raw & 1) << 5) | ((raw >> 16) & 0x1F)) as u8,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },
        0x3F => DecodedOp {
            raw,
            imm: 0,
            kind: OpKind::Vfpu7,
            a: 0,
            b: 0,
            c: 0,
            sub: 0,
            flags: 0,
        },
        _ => DecodedOp {
            raw,
            imm: 0,
            kind: OpKind::Reserved,
            a: 0,
            b: 0,
            c: 0,
            sub: 0,
            flags: FLAG_TERMINATOR,
        },
    }
}

/// Execute one pre-decoded [`DecodedOp`] on `state` against `bus`.
#[inline]
pub fn execute_op<B: BusMips>(state: &mut AllegrexState, bus: &mut B, op: DecodedOp) -> ExecResult {
    let insn_pc = state.pc;
    let was_delay_slot = state.in_delay_slot;
    let delay_target = state.delay_slot_pc;
    let default_next_pc = if was_delay_slot {
        delay_target
    } else {
        insn_pc.wrapping_add(4)
    };
    state.in_delay_slot = false;
    state.delay_slot_pc = 0;

    let mut store: Option<StoreSpan> = None;

    match op.kind {
        OpKind::Nop | OpKind::Sync | OpKind::Vfpu7 => {
            state.pc = default_next_pc;
        }
        OpKind::Reserved => {
            state.raise_exception(ExceptionCode::ReservedInstruction, insn_pc, was_delay_slot);
            state.advance_cycles(1);
            return ExecResult::control(false);
        }

        // ---- ALU Immediates ----
        OpKind::Addi => {
            let lhs = state.gpr[op.a as usize] as i32;
            let rhs = op.imm as i32;
            match lhs.checked_add(rhs) {
                Some(res) => {
                    state.write_gpr(op.b, res as u32);
                    state.pc = default_next_pc;
                }
                None => {
                    state.raise_exception(ExceptionCode::Overflow, insn_pc, was_delay_slot);
                    state.advance_cycles(1);
                    return ExecResult::control(false);
                }
            }
        }
        OpKind::Addiu => {
            let res = state.gpr[op.a as usize].wrapping_add(op.imm);
            state.write_gpr(op.b, res);
            state.pc = default_next_pc;
        }
        OpKind::Slti => {
            let res = u32::from((state.gpr[op.a as usize] as i32) < (op.imm as i32));
            state.write_gpr(op.b, res);
            state.pc = default_next_pc;
        }
        OpKind::Sltiu => {
            let res = u32::from(state.gpr[op.a as usize] < op.imm);
            state.write_gpr(op.b, res);
            state.pc = default_next_pc;
        }
        OpKind::Andi => {
            let res = state.gpr[op.a as usize] & op.imm;
            state.write_gpr(op.b, res);
            state.pc = default_next_pc;
        }
        OpKind::Ori => {
            let res = state.gpr[op.a as usize] | op.imm;
            state.write_gpr(op.b, res);
            state.pc = default_next_pc;
        }
        OpKind::Xori => {
            let res = state.gpr[op.a as usize] ^ op.imm;
            state.write_gpr(op.b, res);
            state.pc = default_next_pc;
        }
        OpKind::Lui => {
            state.write_gpr(op.b, op.imm);
            state.pc = default_next_pc;
        }

        // ---- ALU Register ----
        OpKind::Add => {
            let lhs = state.gpr[op.a as usize] as i32;
            let rhs = state.gpr[op.b as usize] as i32;
            match lhs.checked_add(rhs) {
                Some(res) => {
                    state.write_gpr(op.c, res as u32);
                    state.pc = default_next_pc;
                }
                None => {
                    state.raise_exception(ExceptionCode::Overflow, insn_pc, was_delay_slot);
                    state.advance_cycles(1);
                    return ExecResult::control(false);
                }
            }
        }
        OpKind::Addu => {
            let res = state.gpr[op.a as usize].wrapping_add(state.gpr[op.b as usize]);
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Sub => {
            let lhs = state.gpr[op.a as usize] as i32;
            let rhs = state.gpr[op.b as usize] as i32;
            match lhs.checked_sub(rhs) {
                Some(res) => {
                    state.write_gpr(op.c, res as u32);
                    state.pc = default_next_pc;
                }
                None => {
                    state.raise_exception(ExceptionCode::Overflow, insn_pc, was_delay_slot);
                    state.advance_cycles(1);
                    return ExecResult::control(false);
                }
            }
        }
        OpKind::Subu => {
            let res = state.gpr[op.a as usize].wrapping_sub(state.gpr[op.b as usize]);
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::And => {
            let res = state.gpr[op.a as usize] & state.gpr[op.b as usize];
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Or => {
            let res = state.gpr[op.a as usize] | state.gpr[op.b as usize];
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Xor => {
            let res = state.gpr[op.a as usize] ^ state.gpr[op.b as usize];
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Nor => {
            let res = !(state.gpr[op.a as usize] | state.gpr[op.b as usize]);
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Slt => {
            let res =
                u32::from((state.gpr[op.a as usize] as i32) < (state.gpr[op.b as usize] as i32));
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Sltu => {
            let res = u32::from(state.gpr[op.a as usize] < state.gpr[op.b as usize]);
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Min => {
            let a = state.gpr[op.a as usize] as i32;
            let b = state.gpr[op.b as usize] as i32;
            state.write_gpr(op.c, if a < b { a } else { b } as u32);
            state.pc = default_next_pc;
        }
        OpKind::Max => {
            let a = state.gpr[op.a as usize] as i32;
            let b = state.gpr[op.b as usize] as i32;
            state.write_gpr(op.c, if a > b { a } else { b } as u32);
            state.pc = default_next_pc;
        }

        // ---- Shifts & Rotates ----
        OpKind::Sll => {
            let res = state.gpr[op.b as usize].wrapping_shl(u32::from(op.sub));
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Srl => {
            let res = state.gpr[op.b as usize].wrapping_shr(u32::from(op.sub));
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Rotr => {
            let res = state.gpr[op.b as usize].rotate_right(u32::from(op.sub));
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Sra => {
            let res = ((state.gpr[op.b as usize] as i32).wrapping_shr(u32::from(op.sub))) as u32;
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Sllv => {
            let sh = state.gpr[op.a as usize] & 31;
            let res = state.gpr[op.b as usize].wrapping_shl(sh);
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Srlv => {
            let sh = state.gpr[op.a as usize] & 31;
            let res = state.gpr[op.b as usize].wrapping_shr(sh);
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Rotrv => {
            let sh = state.gpr[op.a as usize] & 31;
            let res = state.gpr[op.b as usize].rotate_right(sh);
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Srav => {
            let sh = state.gpr[op.a as usize] & 31;
            let res = ((state.gpr[op.b as usize] as i32).wrapping_shr(sh)) as u32;
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }

        // ---- Conditional Moves & Bit Ops ----
        OpKind::Movz => {
            if state.gpr[op.b as usize] == 0 {
                state.write_gpr(op.c, state.gpr[op.a as usize]);
            }
            state.pc = default_next_pc;
        }
        OpKind::Movn => {
            if state.gpr[op.b as usize] != 0 {
                state.write_gpr(op.c, state.gpr[op.a as usize]);
            }
            state.pc = default_next_pc;
        }
        OpKind::Movf => {
            if !state.fpu.cond() {
                state.write_gpr(op.c, state.gpr[op.a as usize]);
            }
            state.pc = default_next_pc;
        }
        OpKind::Movt => {
            if state.fpu.cond() {
                state.write_gpr(op.c, state.gpr[op.a as usize]);
            }
            state.pc = default_next_pc;
        }
        OpKind::Clz => {
            let res = state.gpr[op.a as usize].leading_zeros();
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Clo => {
            let res = state.gpr[op.a as usize].leading_ones();
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Seb => {
            let res = (state.gpr[op.b as usize] as i8) as i32 as u32;
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Seh => {
            let res = (state.gpr[op.b as usize] as i16) as i32 as u32;
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Wsbh => {
            let v = state.gpr[op.b as usize];
            let res = ((v & 0x00FF_00FF) << 8) | ((v & 0xFF00_FF00) >> 8);
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Wsbw => {
            let res = state.gpr[op.b as usize].swap_bytes();
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Bitrev => {
            let res = state.gpr[op.b as usize].reverse_bits();
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }
        OpKind::Ext => {
            let pos = u32::from(op.c);
            let size = u32::from(op.sub);
            let mask = if size >= 32 {
                u32::MAX
            } else {
                (1u32 << size) - 1
            };
            let res = (state.gpr[op.a as usize] >> pos) & mask;
            state.write_gpr(op.b, res);
            state.pc = default_next_pc;
        }
        OpKind::Ins => {
            let pos = u32::from(op.c);
            let msb = u32::from(op.sub);
            if msb >= pos {
                let size = msb - pos + 1;
                let mask = if size >= 32 {
                    u32::MAX
                } else {
                    ((1u32 << size) - 1) << pos
                };
                let src = state.gpr[op.a as usize];
                let dst = state.gpr[op.b as usize];
                let res = (dst & !mask) | ((src << pos) & mask);
                state.write_gpr(op.b, res);
            }
            state.pc = default_next_pc;
        }

        // ---- Multiply / Divide / HI / LO ----
        OpKind::Mfhi => {
            state.write_gpr(op.c, state.hi);
            state.pc = default_next_pc;
        }
        OpKind::Mthi => {
            state.hi = state.gpr[op.a as usize];
            state.pc = default_next_pc;
        }
        OpKind::Mflo => {
            state.write_gpr(op.c, state.lo);
            state.pc = default_next_pc;
        }
        OpKind::Mtlo => {
            state.lo = state.gpr[op.a as usize];
            state.pc = default_next_pc;
        }
        OpKind::Mult => {
            let p = i64::from(state.gpr[op.a as usize] as i32)
                .wrapping_mul(i64::from(state.gpr[op.b as usize] as i32))
                as u64;
            state.lo = p as u32;
            state.hi = (p >> 32) as u32;
            state.pc = default_next_pc;
        }
        OpKind::Multu => {
            let p = u64::from(state.gpr[op.a as usize])
                .wrapping_mul(u64::from(state.gpr[op.b as usize]));
            state.lo = p as u32;
            state.hi = (p >> 32) as u32;
            state.pc = default_next_pc;
        }
        OpKind::Div => {
            let num = state.gpr[op.a as usize] as i32;
            let den = state.gpr[op.b as usize] as i32;
            if den == 0 {
                state.lo = if num >= 0 { u32::MAX } else { 1 };
                state.hi = num as u32;
            } else if num == i32::MIN && den == -1 {
                state.lo = i32::MIN as u32;
                state.hi = 0;
            } else {
                state.lo = (num / den) as u32;
                state.hi = (num % den) as u32;
            }
            state.pc = default_next_pc;
        }
        OpKind::Divu => {
            let num = state.gpr[op.a as usize];
            let den = state.gpr[op.b as usize];
            if let Some(q) = num.checked_div(den) {
                state.lo = q;
                state.hi = num % den;
            } else {
                state.lo = u32::MAX;
                state.hi = num;
            }
            state.pc = default_next_pc;
        }
        OpKind::Madd => {
            let acc = ((u64::from(state.hi) << 32) | u64::from(state.lo)) as i64;
            let prod = i64::from(state.gpr[op.a as usize] as i32)
                .wrapping_mul(i64::from(state.gpr[op.b as usize] as i32));
            let res = acc.wrapping_add(prod) as u64;
            state.lo = res as u32;
            state.hi = (res >> 32) as u32;
            state.pc = default_next_pc;
        }
        OpKind::Maddu => {
            let acc = (u64::from(state.hi) << 32) | u64::from(state.lo);
            let prod = u64::from(state.gpr[op.a as usize])
                .wrapping_mul(u64::from(state.gpr[op.b as usize]));
            let res = acc.wrapping_add(prod);
            state.lo = res as u32;
            state.hi = (res >> 32) as u32;
            state.pc = default_next_pc;
        }
        OpKind::Msub => {
            let acc = ((u64::from(state.hi) << 32) | u64::from(state.lo)) as i64;
            let prod = i64::from(state.gpr[op.a as usize] as i32)
                .wrapping_mul(i64::from(state.gpr[op.b as usize] as i32));
            let res = acc.wrapping_sub(prod) as u64;
            state.lo = res as u32;
            state.hi = (res >> 32) as u32;
            state.pc = default_next_pc;
        }
        OpKind::Msubu => {
            let acc = (u64::from(state.hi) << 32) | u64::from(state.lo);
            let prod = u64::from(state.gpr[op.a as usize])
                .wrapping_mul(u64::from(state.gpr[op.b as usize]));
            let res = acc.wrapping_sub(prod);
            state.lo = res as u32;
            state.hi = (res >> 32) as u32;
            state.pc = default_next_pc;
        }
        OpKind::Mul => {
            let res = state.gpr[op.a as usize].wrapping_mul(state.gpr[op.b as usize]);
            state.write_gpr(op.c, res);
            state.pc = default_next_pc;
        }

        // ---- Jumps & Branches ----
        OpKind::J => {
            let next_pc = insn_pc.wrapping_add(4);
            let target = (next_pc & 0xF000_0000) | op.imm;
            state.pc = next_pc;
            state.in_delay_slot = true;
            state.delay_slot_pc = target;
        }
        OpKind::Jal => {
            let next_pc = insn_pc.wrapping_add(4);
            let target = (next_pc & 0xF000_0000) | op.imm;
            state.write_gpr(31, insn_pc.wrapping_add(8));
            state.pc = next_pc;
            state.in_delay_slot = true;
            state.delay_slot_pc = target;
        }
        OpKind::Jr => {
            let target = state.gpr[op.a as usize];
            state.pc = insn_pc.wrapping_add(4);
            state.in_delay_slot = true;
            state.delay_slot_pc = target;
        }
        OpKind::Jalr => {
            let target = state.gpr[op.a as usize];
            state.write_gpr(op.c, insn_pc.wrapping_add(8));
            state.pc = insn_pc.wrapping_add(4);
            state.in_delay_slot = true;
            state.delay_slot_pc = target;
        }
        OpKind::Beq => {
            branch(
                state,
                insn_pc,
                op.imm,
                state.gpr[op.a as usize] == state.gpr[op.b as usize],
                false,
            );
        }
        OpKind::Bne => {
            branch(
                state,
                insn_pc,
                op.imm,
                state.gpr[op.a as usize] != state.gpr[op.b as usize],
                false,
            );
        }
        OpKind::Blez => {
            branch(
                state,
                insn_pc,
                op.imm,
                (state.gpr[op.a as usize] as i32) <= 0,
                false,
            );
        }
        OpKind::Bgtz => {
            branch(
                state,
                insn_pc,
                op.imm,
                (state.gpr[op.a as usize] as i32) > 0,
                false,
            );
        }
        OpKind::Bltz => {
            branch(
                state,
                insn_pc,
                op.imm,
                (state.gpr[op.a as usize] as i32) < 0,
                false,
            );
        }
        OpKind::Bgez => {
            branch(
                state,
                insn_pc,
                op.imm,
                (state.gpr[op.a as usize] as i32) >= 0,
                false,
            );
        }
        OpKind::Bltzal => {
            let taken = (state.gpr[op.a as usize] as i32) < 0;
            state.write_gpr(31, insn_pc.wrapping_add(8));
            branch(state, insn_pc, op.imm, taken, false);
        }
        OpKind::Bgezal => {
            let taken = (state.gpr[op.a as usize] as i32) >= 0;
            state.write_gpr(31, insn_pc.wrapping_add(8));
            branch(state, insn_pc, op.imm, taken, false);
        }
        OpKind::Beql => {
            branch(
                state,
                insn_pc,
                op.imm,
                state.gpr[op.a as usize] == state.gpr[op.b as usize],
                true,
            );
        }
        OpKind::Bnel => {
            branch(
                state,
                insn_pc,
                op.imm,
                state.gpr[op.a as usize] != state.gpr[op.b as usize],
                true,
            );
        }
        OpKind::Blezl => {
            branch(
                state,
                insn_pc,
                op.imm,
                (state.gpr[op.a as usize] as i32) <= 0,
                true,
            );
        }
        OpKind::Bgtzl => {
            branch(
                state,
                insn_pc,
                op.imm,
                (state.gpr[op.a as usize] as i32) > 0,
                true,
            );
        }
        OpKind::Bltzl => {
            branch(
                state,
                insn_pc,
                op.imm,
                (state.gpr[op.a as usize] as i32) < 0,
                true,
            );
        }
        OpKind::Bgezl => {
            branch(
                state,
                insn_pc,
                op.imm,
                (state.gpr[op.a as usize] as i32) >= 0,
                true,
            );
        }
        OpKind::Bltzall => {
            let taken = (state.gpr[op.a as usize] as i32) < 0;
            state.write_gpr(31, insn_pc.wrapping_add(8));
            branch(state, insn_pc, op.imm, taken, true);
        }
        OpKind::Bgezall => {
            let taken = (state.gpr[op.a as usize] as i32) >= 0;
            state.write_gpr(31, insn_pc.wrapping_add(8));
            branch(state, insn_pc, op.imm, taken, true);
        }

        // ---- Integer Loads & Stores ----
        OpKind::Lb => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm);
            let v = (bus.read8(addr) as i8) as i32 as u32;
            state.write_gpr(op.b, v);
            state.pc = default_next_pc;
        }
        OpKind::Lbu => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm);
            let v = u32::from(bus.read8(addr));
            state.write_gpr(op.b, v);
            state.pc = default_next_pc;
        }
        OpKind::Lh => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm);
            let v = (bus.read16(addr & !1) as i16) as i32 as u32;
            state.write_gpr(op.b, v);
            state.pc = default_next_pc;
        }
        OpKind::Lhu => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm);
            let v = u32::from(bus.read16(addr & !1));
            state.write_gpr(op.b, v);
            state.pc = default_next_pc;
        }
        OpKind::Lw => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm);
            let v = bus.read32(addr & !3);
            state.write_gpr(op.b, v);
            state.pc = default_next_pc;
        }
        OpKind::Lwl => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm);
            let aligned = addr & !3;
            let mem = bus.read32(aligned);
            let cur = state.gpr[op.b as usize];
            let merged = match addr & 3 {
                0 => (mem << 24) | (cur & 0x00FF_FFFF),
                1 => (mem << 16) | (cur & 0x0000_FFFF),
                2 => (mem << 8) | (cur & 0x0000_00FF),
                _ => mem,
            };
            state.write_gpr(op.b, merged);
            state.pc = default_next_pc;
        }
        OpKind::Lwr => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm);
            let aligned = addr & !3;
            let mem = bus.read32(aligned);
            let cur = state.gpr[op.b as usize];
            let merged = match addr & 3 {
                0 => mem,
                1 => (mem >> 8) | (cur & 0xFF00_0000),
                2 => (mem >> 16) | (cur & 0xFFFF_0000),
                _ => (mem >> 24) | (cur & 0xFFFF_FF00),
            };
            state.write_gpr(op.b, merged);
            state.pc = default_next_pc;
        }
        OpKind::Ll => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm);
            let v = bus.read32(addr & !3);
            state.write_gpr(op.b, v);
            state.ll_bit = true;
            state.pc = default_next_pc;
        }
        OpKind::Sb => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm);
            bus.write8(addr, state.gpr[op.b as usize] as u8);
            store = Some(StoreSpan::single(addr));
            state.pc = default_next_pc;
        }
        OpKind::Sh => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !1;
            bus.write16(addr, state.gpr[op.b as usize] as u16);
            store = Some(StoreSpan::range(addr, addr.wrapping_add(1)));
            state.pc = default_next_pc;
        }
        OpKind::Sw => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !3;
            bus.write32(addr, state.gpr[op.b as usize]);
            store = Some(StoreSpan::range(addr, addr.wrapping_add(3)));
            state.pc = default_next_pc;
        }
        OpKind::Swl => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm);
            let aligned = addr & !3;
            let mem = bus.read32(aligned);
            let reg = state.gpr[op.b as usize];
            let next = match addr & 3 {
                0 => (mem & 0xFFFF_FF00) | (reg >> 24),
                1 => (mem & 0xFFFF_0000) | (reg >> 16),
                2 => (mem & 0xFF00_0000) | (reg >> 8),
                _ => reg,
            };
            bus.write32(aligned, next);
            store = Some(StoreSpan::range(aligned, aligned.wrapping_add(3)));
            state.pc = default_next_pc;
        }
        OpKind::Swr => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm);
            let aligned = addr & !3;
            let mem = bus.read32(aligned);
            let reg = state.gpr[op.b as usize];
            let next = match addr & 3 {
                0 => reg,
                1 => (mem & 0x0000_00FF) | (reg << 8),
                2 => (mem & 0x0000_FFFF) | (reg << 16),
                _ => (mem & 0x00FF_FFFF) | (reg << 24),
            };
            bus.write32(aligned, next);
            store = Some(StoreSpan::range(aligned, aligned.wrapping_add(3)));
            state.pc = default_next_pc;
        }
        OpKind::Sc => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !3;
            if state.ll_bit {
                bus.write32(addr, state.gpr[op.b as usize]);
                store = Some(StoreSpan::range(addr, addr.wrapping_add(3)));
                state.write_gpr(op.b, 1);
            } else {
                state.write_gpr(op.b, 0);
            }
            state.ll_bit = false;
            state.pc = default_next_pc;
        }

        // ---- System / Traps / CP0 ----
        OpKind::Syscall => {
            state.pc = default_next_pc;
            state.advance_cycles(1);
            match bus.on_syscall(op.imm, state) {
                SyscallAction::Continue => return ExecResult::control(false),
                SyscallAction::Yield => return ExecResult::control(true),
                SyscallAction::Halt => {
                    state.halted = true;
                    return ExecResult::control(true);
                }
                SyscallAction::Exception => {
                    state.raise_exception(ExceptionCode::Syscall, insn_pc, was_delay_slot);
                    return ExecResult::control(false);
                }
            }
        }
        OpKind::Break => {
            state.pc = default_next_pc;
            state.advance_cycles(1);
            match bus.on_break(op.imm, state) {
                SyscallAction::Continue => return ExecResult::control(false),
                SyscallAction::Yield => return ExecResult::control(true),
                SyscallAction::Halt => {
                    state.halted = true;
                    return ExecResult::control(true);
                }
                SyscallAction::Exception => {
                    state.raise_exception(ExceptionCode::Breakpoint, insn_pc, was_delay_slot);
                    return ExecResult::control(false);
                }
            }
        }
        OpKind::Cache => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm);
            bus.on_cache_op(op.b, addr);
            // Any I-cache maintenance op (`op[1:0] == 0`) invalidates decoded/JIT caches.
            if (op.b & 3) == 0 {
                state.icache_epoch = state.icache_epoch.wrapping_add(1);
            }
            state.pc = default_next_pc;
            state.advance_cycles(1);
            return ExecResult::control(false);
        }
        OpKind::TrapReg => {
            let a = state.gpr[op.a as usize];
            let b = state.gpr[op.b as usize];
            let trap = match op.sub {
                0x30 => (a as i32) >= (b as i32), // TGE
                0x31 => a >= b,                   // TGEU
                0x32 => (a as i32) < (b as i32),  // TLT
                0x33 => a < b,                    // TLTU
                0x34 => a == b,                   // TEQ
                0x36 => a != b,                   // TNE
                _ => false,
            };
            if trap {
                state.raise_exception(ExceptionCode::Trap, insn_pc, was_delay_slot);
            } else {
                state.pc = default_next_pc;
            }
            state.advance_cycles(1);
            return ExecResult::control(false);
        }
        OpKind::TrapImm => {
            let a = state.gpr[op.a as usize];
            let b = op.imm;
            let trap = match op.sub {
                0x08 => (a as i32) >= (b as i32), // TGEI
                0x09 => a >= b,                   // TGEIU
                0x0A => (a as i32) < (b as i32),  // TLTI
                0x0B => a < b,                    // TLTIU
                0x0C => a == b,                   // TEQI
                0x0E => a != b,                   // TNEI
                _ => false,
            };
            if trap {
                state.raise_exception(ExceptionCode::Trap, insn_pc, was_delay_slot);
            } else {
                state.pc = default_next_pc;
            }
            state.advance_cycles(1);
            return ExecResult::control(false);
        }
        OpKind::Mfc0 => {
            let v = state.cp0.read(op.c, op.sub);
            state.write_gpr(op.b, v);
            state.pc = default_next_pc;
        }
        OpKind::Mtc0 => {
            let v = state.gpr[op.b as usize];
            state.cp0.write(op.c, op.sub, v);
            state.pc = default_next_pc;
            state.advance_cycles(1);
            return ExecResult::control(false);
        }
        OpKind::Eret => {
            state.pc = state.cp0.eret();
            state.ll_bit = false;
            state.advance_cycles(1);
            return ExecResult::control(false);
        }
        OpKind::Wait => {
            state.pc = default_next_pc;
            state.halted = true;
            state.advance_cycles(1);
            return ExecResult::control(false);
        }
        OpKind::Mfic => {
            let v = state.cp0.ic;
            state.write_gpr(op.b, v);
            state.pc = default_next_pc;
            state.advance_cycles(1);
            return ExecResult::control(false);
        }
        OpKind::Mtic => {
            state.cp0.ic = state.gpr[op.b as usize];
            state.pc = default_next_pc;
            state.advance_cycles(1);
            return ExecResult::control(false);
        }
        OpKind::Rdhwr => {
            let v = match op.c {
                2 => state.cp0.count(),
                3 => 1,
                _ => 0,
            };
            state.write_gpr(op.b, v);
            state.pc = default_next_pc;
        }

        // ---- COP1 FPU ----
        OpKind::Lwc1 => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !3;
            let v = bus.read32(addr);
            state.fpu.write_bits(op.b as usize, v);
            state.pc = default_next_pc;
        }
        OpKind::Swc1 => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !3;
            let v = state.fpu.read_bits(op.b as usize);
            bus.write32(addr, v);
            store = Some(StoreSpan::range(addr, addr.wrapping_add(3)));
            state.pc = default_next_pc;
        }
        OpKind::Mfc1 => {
            let v = state.fpu.read_bits(op.c as usize);
            state.write_gpr(op.b, v);
            state.pc = default_next_pc;
        }
        OpKind::Cfc1 => {
            let v = state.fpu.read_fcr(op.c as usize);
            state.write_gpr(op.b, v);
            state.pc = default_next_pc;
        }
        OpKind::Mtc1 => {
            let v = state.gpr[op.b as usize];
            state.fpu.write_bits(op.c as usize, v);
            state.pc = default_next_pc;
        }
        OpKind::Ctc1 => {
            let v = state.gpr[op.b as usize];
            state.fpu.write_fcr(op.c as usize, v);
            state.pc = default_next_pc;
        }
        OpKind::Bc1 => {
            let want = (op.sub & 1) != 0;
            let likely = (op.sub & 2) != 0;
            let taken = state.fpu.cond() == want;
            branch(state, insn_pc, op.imm, taken, likely);
        }
        OpKind::Cop1FmtS => {
            let gpr_rt = state.gpr[op.b as usize];
            if !state
                .fpu
                .exec_fmt_s(op.sub, op.c as usize, op.a as usize, op.b as usize, gpr_rt)
            {
                state.raise_exception(ExceptionCode::ReservedInstruction, insn_pc, was_delay_slot);
                state.advance_cycles(1);
                return ExecResult::control(false);
            }
            state.pc = default_next_pc;
        }
        OpKind::Cop1FmtW => {
            if !state.fpu.exec_fmt_w(op.sub, op.c as usize, op.a as usize) {
                state.raise_exception(ExceptionCode::ReservedInstruction, insn_pc, was_delay_slot);
                state.advance_cycles(1);
                return ExecResult::control(false);
            }
            state.pc = default_next_pc;
        }

        // ---- COP2 VFPU ----
        OpKind::Mfv => {
            let v = state.vfpu.read_s_bits(op.a);
            state.write_gpr(op.b, v);
            state.pc = default_next_pc;
        }
        OpKind::Mfvc => {
            let v = state.vfpu.read_vcr(op.a);
            state.write_gpr(op.b, v);
            state.pc = default_next_pc;
        }
        OpKind::Mtv => {
            let v = state.gpr[op.b as usize];
            state.vfpu.write_s_bits(op.a, v);
            state.pc = default_next_pc;
        }
        OpKind::Mtvc => {
            let v = state.gpr[op.b as usize];
            state.vfpu.write_vcr(op.a, v);
            state.pc = default_next_pc;
        }
        OpKind::Bv => {
            let imm3 = (op.sub >> 2) & 7;
            let likely = (op.sub & 2) != 0;
            let want = (op.sub & 1) != 0;
            let taken = state.vfpu.cc_bit(imm3) == want;
            branch(state, insn_pc, op.imm, taken, likely);
        }
        OpKind::Lvs => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !3;
            let v = bus.read32(addr);
            state.vfpu.write_s_bits(op.b, v);
            state.pc = default_next_pc;
        }
        OpKind::Svs => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !3;
            let v = state.vfpu.read_s_bits(op.b);
            bus.write32(addr, v);
            store = Some(StoreSpan::range(addr, addr.wrapping_add(3)));
            state.pc = default_next_pc;
        }
        OpKind::Lvq => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !0xF;
            let vals = [
                bus.read32(addr),
                bus.read32(addr.wrapping_add(4)),
                bus.read32(addr.wrapping_add(8)),
                bus.read32(addr.wrapping_add(12)),
            ];
            state.vfpu.write_vec_bits(op.b, 4, vals, [false; 4]);
            state.pc = default_next_pc;
        }
        OpKind::Svq => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !0xF;
            let vals = state.vfpu.read_vec_bits(op.b, 4);
            bus.write32(addr, vals[0]);
            bus.write32(addr.wrapping_add(4), vals[1]);
            bus.write32(addr.wrapping_add(8), vals[2]);
            bus.write32(addr.wrapping_add(12), vals[3]);
            store = Some(StoreSpan::range(addr, addr.wrapping_add(15)));
            state.pc = default_next_pc;
        }
        OpKind::Lvlq => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !3;
            let base = addr & !0xF;
            let k = ((addr >> 2) & 3) as usize;
            let mut vals = state.vfpu.read_vec_bits(op.b, 4);
            for j in 0..=k {
                vals[3 - k + j] = bus.read32(base.wrapping_add((j as u32) * 4));
            }
            state.vfpu.write_vec_bits(op.b, 4, vals, [false; 4]);
            state.pc = default_next_pc;
        }
        OpKind::Lvrq => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !3;
            let k = ((addr >> 2) & 3) as usize;
            let mut vals = state.vfpu.read_vec_bits(op.b, 4);
            for (j, slot) in vals.iter_mut().enumerate().take(4 - k) {
                *slot = bus.read32(addr.wrapping_add((j as u32) * 4));
            }
            state.vfpu.write_vec_bits(op.b, 4, vals, [false; 4]);
            state.pc = default_next_pc;
        }
        OpKind::Svlq => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !3;
            let base = addr & !0xF;
            let k = ((addr >> 2) & 3) as usize;
            let vals = state.vfpu.read_vec_bits(op.b, 4);
            for j in 0..=k {
                bus.write32(base.wrapping_add((j as u32) * 4), vals[3 - k + j]);
            }
            store = Some(StoreSpan::range(base, addr.wrapping_add(3)));
            state.pc = default_next_pc;
        }
        OpKind::Svrq => {
            let addr = state.gpr[op.a as usize].wrapping_add(op.imm) & !3;
            let k = ((addr >> 2) & 3) as usize;
            let vals = state.vfpu.read_vec_bits(op.b, 4);
            for (j, &val) in vals.iter().enumerate().take(4 - k) {
                bus.write32(addr.wrapping_add((j as u32) * 4), val);
            }
            let last = addr.wrapping_add(((4 - k) as u32) * 4 - 1);
            store = Some(StoreSpan::range(addr, last));
            state.pc = default_next_pc;
        }
        OpKind::Vfpu0 => {
            if !state.vfpu.exec_vfpu0(op.raw) {
                state.raise_exception(ExceptionCode::ReservedInstruction, insn_pc, was_delay_slot);
                state.advance_cycles(1);
                return ExecResult::control(false);
            }
            state.pc = default_next_pc;
        }
        OpKind::Vfpu1 => {
            if !state.vfpu.exec_vfpu1(op.raw) {
                state.raise_exception(ExceptionCode::ReservedInstruction, insn_pc, was_delay_slot);
                state.advance_cycles(1);
                return ExecResult::control(false);
            }
            state.pc = default_next_pc;
        }
        OpKind::Vfpu3 => {
            if !state.vfpu.exec_vfpu3(op.raw) {
                state.raise_exception(ExceptionCode::ReservedInstruction, insn_pc, was_delay_slot);
                state.advance_cycles(1);
                return ExecResult::control(false);
            }
            state.pc = default_next_pc;
        }
        OpKind::Vfpu4 => {
            if !state.vfpu.exec_vfpu4(op.raw) {
                state.raise_exception(ExceptionCode::ReservedInstruction, insn_pc, was_delay_slot);
                state.advance_cycles(1);
                return ExecResult::control(false);
            }
            state.pc = default_next_pc;
        }
        OpKind::Vfpu5 => {
            state.vfpu.exec_vfpu5(op.raw);
            state.pc = default_next_pc;
        }
        OpKind::Vfpu6 => {
            if !state.vfpu.exec_vfpu6(op.raw) {
                state.raise_exception(ExceptionCode::ReservedInstruction, insn_pc, was_delay_slot);
                state.advance_cycles(1);
                return ExecResult::control(false);
            }
            state.pc = default_next_pc;
        }
    }

    state.advance_cycles(1);
    ExecResult::normal(store)
}

#[inline(always)]
fn branch(state: &mut AllegrexState, insn_pc: u32, byte_offset: u32, taken: bool, likely: bool) {
    let delay_pc = insn_pc.wrapping_add(4);
    if taken {
        state.pc = delay_pc;
        state.in_delay_slot = true;
        state.delay_slot_pc = delay_pc.wrapping_add(byte_offset);
    } else if likely {
        // Branch-likely not taken: nullify delay slot!
        state.pc = insn_pc.wrapping_add(8);
        state.in_delay_slot = false;
    } else {
        state.pc = delay_pc;
        state.in_delay_slot = false;
    }
}
