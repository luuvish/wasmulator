// SPDX-License-Identifier: MIT
//! Compact pre-decoded IR micro-op representation for the MIPS I R3000A CPU.
//!
//! Decoding every 32-bit instruction once into a 16-byte [`DecodedOp`] removes
//! opcode/funct bitfield extraction from hot basic-block execution loops while
//! guaranteeing bit-exact parity between single-step [`crate::CpuR3000a::step`]
//! and [`crate::DecodedBlockCache`].

/// Pre-decoded MIPS I R3000A + COP0 + COP2 (GTE) micro-operation kind.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OpKind {
    // ---- No-op & Faulting ----
    Nop = 0,
    Reserved,
    CopUnusable,
    /// `COP0` `CO=1` (`rs >= 0x10`) non-`RFE` opcodes: `CpU(0)` if unusable, else NOP on PS1 R3000A.
    Cop0Nop,
    /// Invalid sub-opcode on COP0 (`sub=0`) or COP2 (`sub=2`): checks usability before `ReservedInstruction`.
    CopReserved,

    // ---- Integer ALU Immediate ----
    Addi,
    Addiu,
    Slti,
    Sltiu,
    Andi,
    Ori,
    Xori,
    Lui,

    // ---- Integer ALU Register ----
    Add,
    Addu,
    Sub,
    Subu,
    And,
    Or,
    Xor,
    Nor,
    Slt,
    Sltu,

    // ---- Shifts ----
    Sll,
    Srl,
    Sra,
    Sllv,
    Srlv,
    Srav,

    // ---- Multiply / Divide / HI / LO ----
    Mfhi,
    Mthi,
    Mflo,
    Mtlo,
    Mult,
    Multu,
    Div,
    Divu,

    // ---- Branches & Jumps ----
    J,
    Jal,
    Jr,
    Jalr,
    Beq,
    Bne,
    Blez,
    Bgtz,
    /// `REGIMM` (`BLTZ`, `BGEZ`, `BLTZAL`, `BGEZAL` — including R3000A bit-16 / bits-20..17 decode).
    Bcondz,

    // ---- Loads & Stores ----
    Lb,
    Lh,
    Lwl,
    Lw,
    Lbu,
    Lhu,
    Lwr,
    Sb,
    Sh,
    Swl,
    Sw,
    Swr,

    // ---- System / COP0 ----
    Syscall,
    Break,
    Mfc0,
    Mtc0,
    Rfe,

    // ---- COP2 (GTE) ----
    Mfc2,
    Cfc2,
    Mtc2,
    Ctc2,
    Lwc2,
    Swc2,
    GteCmd,
}

/// Flag bit: instruction terminates a basic block immediately (non-branch).
pub const FLAG_TERMINATOR: u8 = 0x01;
/// Flag bit: instruction is a branch or jump with an architectural delay slot.
pub const FLAG_BRANCH: u8 = 0x02;
/// Flag bit: instruction performs a guest memory store (may invalidate SMC/I-Cache).
pub const FLAG_STORE: u8 = 0x04;

/// Compact 16-byte pre-decoded R3000A instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedOp {
    /// Raw 32-bit instruction word (used for I-Cache verification and COP2 command bits).
    pub raw: u32,
    /// Pre-decoded immediate: sign/zero-extended 32-bit immediate, signed branch byte offset,
    /// or shifted 26-bit jump target (`(raw & 0x03FF_FFFF) << 2`).
    pub imm: u32,
    /// Micro-operation kind.
    pub kind: OpKind,
    /// First register operand (`rs` / `base`).
    pub a: u8,
    /// Second register operand (`rt`).
    pub b: u8,
    /// Third register operand (`rd` / shift amount / coprocessor number).
    pub c: u8,
    /// Extra sub-code (e.g., `REGIMM` flags, GTE funct, or `CE` coprocessor index).
    pub sub: u8,
    /// Basic-block classification flags (`FLAG_*`).
    pub flags: u8,
}

impl DecodedOp {
    /// Empty NOP slot used to initialize fixed block arrays.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            raw: 0,
            imm: 0,
            kind: OpKind::Nop,
            a: 0,
            b: 0,
            c: 0,
            sub: 0,
            flags: 0,
        }
    }

    /// True if this instruction is a branch or jump with an architectural delay slot.
    #[inline(always)]
    pub const fn is_branch(self) -> bool {
        (self.flags & FLAG_BRANCH) != 0
    }

    /// True if this instruction terminates a basic block immediately.
    #[inline(always)]
    pub const fn is_terminator(self) -> bool {
        (self.flags & FLAG_TERMINATOR) != 0
    }

    /// True if this instruction performs a memory store.
    #[inline(always)]
    pub const fn is_store(self) -> bool {
        (self.flags & FLAG_STORE) != 0
    }
}

/// Optional guest memory write address span emitted by store instructions
/// for O(1) 4 KiB page invalidation in [`crate::DecodedBlockCache`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StoreSpan {
    pub first_addr: u32,
    pub last_addr: u32,
}

impl StoreSpan {
    #[inline(always)]
    pub const fn single(addr: u32) -> Self {
        Self {
            first_addr: addr,
            last_addr: addr,
        }
    }

    #[inline(always)]
    pub const fn range(first_addr: u32, last_addr: u32) -> Self {
        Self {
            first_addr,
            last_addr,
        }
    }
}

/// Outcome of executing a single [`DecodedOp`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExecResult {
    /// Elapsed CPU cycles (`>= 1`).
    pub cycles: u32,
    /// Guest memory write span, if the instruction wrote to the bus (not isolated I-Cache).
    pub store: Option<StoreSpan>,
    /// True if execution must yield immediately out of the current block/quantum.
    pub yielded: bool,
    /// True if control flow terminated or architectural state requires exiting the current block
    /// (e.g., exception, `MTC0`, `RFE`, `SYSCALL`, `BREAK`, I-Cache write).
    pub broke_block: bool,
}

impl ExecResult {
    #[inline(always)]
    pub const fn normal(cycles: u32, store: Option<StoreSpan>) -> Self {
        Self {
            cycles,
            store,
            yielded: false,
            broke_block: false,
        }
    }

    #[inline(always)]
    pub const fn control(cycles: u32, yielded: bool) -> Self {
        Self {
            cycles,
            store: None,
            yielded,
            broke_block: true,
        }
    }
}

/// Decode one 32-bit MIPS I R3000A instruction word into a compact [`DecodedOp`].
#[inline]
pub const fn decode_r3000a(raw: u32) -> DecodedOp {
    if raw == 0 {
        return DecodedOp::empty();
    }

    let op = (raw >> 26) & 0x3F;
    let rs = ((raw >> 21) & 0x1F) as u8;
    let rt = ((raw >> 16) & 0x1F) as u8;
    let rd = ((raw >> 11) & 0x1F) as u8;
    let sa = ((raw >> 6) & 0x1F) as u8;
    let funct = (raw & 0x3F) as u8;
    let uimm = raw & 0xFFFF;
    let simm = (uimm as i16) as i32 as u32;
    let branch_off = simm.wrapping_shl(2);
    let jump_target = (raw & 0x03FF_FFFF).wrapping_shl(2);

    match op {
        // SPECIAL
        0x00 => match funct {
            0x00 => DecodedOp {
                raw,
                imm: 0,
                kind: if rd == 0 { OpKind::Nop } else { OpKind::Sll },
                a: rs,
                b: rt,
                c: rd,
                sub: sa,
                flags: 0,
            },
            0x02 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Srl,
                a: rs,
                b: rt,
                c: rd,
                sub: sa,
                flags: 0,
            },
            0x03 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Sra,
                a: rs,
                b: rt,
                c: rd,
                sub: sa,
                flags: 0,
            },
            0x04 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Sllv,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x06 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Srlv,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x07 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Srav,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x08 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Jr,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_BRANCH,
            },
            0x09 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Jalr,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: FLAG_BRANCH,
            },
            0x0C => DecodedOp {
                raw,
                imm: (raw >> 6) & 0xF_FFFF,
                kind: OpKind::Syscall,
                a: 0,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_TERMINATOR,
            },
            0x0D => DecodedOp {
                raw,
                imm: (raw >> 6) & 0xF_FFFF,
                kind: OpKind::Break,
                a: 0,
                b: 0,
                c: 0,
                sub: 0,
                flags: FLAG_TERMINATOR,
            },
            0x10 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mfhi,
                a: 0,
                b: 0,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x11 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mthi,
                a: rs,
                b: 0,
                c: 0,
                sub: 0,
                flags: 0,
            },
            0x12 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mflo,
                a: 0,
                b: 0,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x13 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mtlo,
                a: rs,
                b: 0,
                c: 0,
                sub: 0,
                flags: 0,
            },
            0x18 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Mult,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: 0,
            },
            0x19 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Multu,
                a: rs,
                b: rt,
                c: 0,
                sub: 0,
                flags: 0,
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
                flags: 0,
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
                flags: 0,
            },
            0x24 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::And,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x25 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Or,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x26 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Xor,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x27 => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Nor,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x2A => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Slt,
                a: rs,
                b: rt,
                c: rd,
                sub: 0,
                flags: 0,
            },
            0x2B => DecodedOp {
                raw,
                imm: 0,
                kind: OpKind::Sltu,
                a: rs,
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

        // REGIMM (BcondZ): R3000A decodes bit 16 (bgez) and bits 20..17 == 0x10 (link).
        0x01 => {
            let bgez = rt & 1;
            let link = if (rt & 0x1E) == 0x10 { 2 } else { 0 };
            DecodedOp {
                raw,
                imm: branch_off,
                kind: OpKind::Bcondz,
                a: rs,
                b: rt,
                c: 0,
                sub: bgez | link,
                flags: FLAG_BRANCH,
            }
        }

        // Jumps & Branches
        0x02 => DecodedOp {
            raw,
            imm: jump_target,
            kind: OpKind::J,
            a: 0,
            b: 0,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH,
        },
        0x03 => DecodedOp {
            raw,
            imm: jump_target,
            kind: OpKind::Jal,
            a: 0,
            b: 0,
            c: 31,
            sub: 0,
            flags: FLAG_BRANCH,
        },
        0x04 => DecodedOp {
            raw,
            imm: branch_off,
            kind: OpKind::Beq,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH,
        },
        0x05 => DecodedOp {
            raw,
            imm: branch_off,
            kind: OpKind::Bne,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH,
        },
        0x06 => DecodedOp {
            raw,
            imm: branch_off,
            kind: OpKind::Blez,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH,
        },
        0x07 => DecodedOp {
            raw,
            imm: branch_off,
            kind: OpKind::Bgtz,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_BRANCH,
        },

        // ALU Immediate
        0x08 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Addi,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x09 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Addiu,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x0A => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Slti,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x0B => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Sltiu,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x0C => DecodedOp {
            raw,
            imm: uimm,
            kind: OpKind::Andi,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x0D => DecodedOp {
            raw,
            imm: uimm,
            kind: OpKind::Ori,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x0E => DecodedOp {
            raw,
            imm: uimm,
            kind: OpKind::Xori,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x0F => DecodedOp {
            raw,
            imm: uimm << 16,
            kind: OpKind::Lui,
            a: 0,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },

        // COP0
        0x10 => {
            if (rs & 0x10) != 0 {
                if funct == 0x10 {
                    DecodedOp {
                        raw,
                        imm: 0,
                        kind: OpKind::Rfe,
                        a: 0,
                        b: 0,
                        c: 0,
                        sub: 0,
                        flags: FLAG_TERMINATOR,
                    }
                } else {
                    DecodedOp {
                        raw,
                        imm: 0,
                        kind: OpKind::Cop0Nop,
                        a: 0,
                        b: 0,
                        c: 0,
                        sub: 0,
                        flags: FLAG_TERMINATOR,
                    }
                }
            } else {
                match rs {
                    0x00 => DecodedOp {
                        raw,
                        imm: 0,
                        kind: OpKind::Mfc0,
                        a: rs,
                        b: rt,
                        c: rd,
                        sub: 0,
                        flags: 0,
                    },
                    0x04 => DecodedOp {
                        raw,
                        imm: 0,
                        kind: OpKind::Mtc0,
                        a: rs,
                        b: rt,
                        c: rd,
                        sub: 0,
                        flags: FLAG_TERMINATOR,
                    },
                    _ => DecodedOp {
                        raw,
                        imm: 0,
                        kind: OpKind::CopReserved,
                        a: 0,
                        b: 0,
                        c: 0,
                        sub: 0,
                        flags: FLAG_TERMINATOR,
                    },
                }
            }
        }

        // COP1 / COP3 (absent on PSX R3000A)
        0x11 => DecodedOp {
            raw,
            imm: 0,
            kind: OpKind::CopUnusable,
            a: 0,
            b: 0,
            c: 1,
            sub: 1,
            flags: FLAG_TERMINATOR,
        },
        0x13 => DecodedOp {
            raw,
            imm: 0,
            kind: OpKind::CopUnusable,
            a: 0,
            b: 0,
            c: 3,
            sub: 3,
            flags: FLAG_TERMINATOR,
        },

        // COP2 (GTE)
        0x12 => {
            if (rs & 0x10) != 0 {
                DecodedOp {
                    raw,
                    imm: raw & 0x01FF_FFFF,
                    kind: OpKind::GteCmd,
                    a: 0,
                    b: 0,
                    c: 0,
                    sub: funct,
                    flags: 0,
                }
            } else {
                match rs {
                    0x00 => DecodedOp {
                        raw,
                        imm: 0,
                        kind: OpKind::Mfc2,
                        a: rs,
                        b: rt,
                        c: rd,
                        sub: 0,
                        flags: 0,
                    },
                    0x02 => DecodedOp {
                        raw,
                        imm: 0,
                        kind: OpKind::Cfc2,
                        a: rs,
                        b: rt,
                        c: rd,
                        sub: 0,
                        flags: 0,
                    },
                    0x04 => DecodedOp {
                        raw,
                        imm: 0,
                        kind: OpKind::Mtc2,
                        a: rs,
                        b: rt,
                        c: rd,
                        sub: 0,
                        flags: 0,
                    },
                    0x06 => DecodedOp {
                        raw,
                        imm: 0,
                        kind: OpKind::Ctc2,
                        a: rs,
                        b: rt,
                        c: rd,
                        sub: 0,
                        flags: 0,
                    },
                    _ => DecodedOp {
                        raw,
                        imm: 0,
                        kind: OpKind::CopReserved,
                        a: 0,
                        b: 0,
                        c: 2,
                        sub: 2,
                        flags: FLAG_TERMINATOR,
                    },
                }
            }
        }

        // Loads
        0x20 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Lb,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x21 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Lh,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x22 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Lwl,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x23 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Lw,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x24 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Lbu,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x25 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Lhu,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x26 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Lwr,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },

        // Stores
        0x28 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Sb,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },
        0x29 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Sh,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },
        0x2A => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Swl,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },
        0x2B => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Sw,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },
        0x2E => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Swr,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },

        // Coprocessor Loads & Stores
        0x30 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::CopUnusable,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_TERMINATOR,
        },
        0x31 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::CopUnusable,
            a: rs,
            b: rt,
            c: 1,
            sub: 1,
            flags: FLAG_TERMINATOR,
        },
        0x32 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Lwc2,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: 0,
        },
        0x33 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::CopUnusable,
            a: rs,
            b: rt,
            c: 3,
            sub: 3,
            flags: FLAG_TERMINATOR,
        },
        0x38 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::CopUnusable,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_TERMINATOR,
        },
        0x39 => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::CopUnusable,
            a: rs,
            b: rt,
            c: 1,
            sub: 1,
            flags: FLAG_TERMINATOR,
        },
        0x3A => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::Swc2,
            a: rs,
            b: rt,
            c: 0,
            sub: 0,
            flags: FLAG_STORE,
        },
        0x3B => DecodedOp {
            raw,
            imm: simm,
            kind: OpKind::CopUnusable,
            a: rs,
            b: rt,
            c: 3,
            sub: 3,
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
    }
}
