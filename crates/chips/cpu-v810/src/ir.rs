// SPDX-License-Identifier: MIT
//! Compact 16-byte pre-decoded IR micro-operation representation and NEC V810 decoder.

/// Pre-decoded NEC V810 (NVC) instruction micro-operation kind.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OpKind {
    // ---- Format I (16-bit Register-Register) ----
    MovReg = 0,
    AddReg,
    SubReg,
    CmpReg,
    ShlReg,
    ShrReg,
    Jmp,
    SarReg,
    Mul,
    Div,
    Mulu,
    Divu,
    OrReg,
    AndReg,
    XorReg,
    NotReg,

    // ---- Format II (16-bit Imm5 / System / Bitstring) ----
    MovImm,
    AddImm,
    Setf,
    CmpImm,
    ShlImm,
    ShrImm,
    Cli,
    SarImm,
    Trap,
    Reti,
    Halt,
    Ldsr,
    Stsr,
    Sei,
    /// Bitstring instruction (`opcode 0x1F`, subop in `a`: `0x00..=0x03`, `0x08..=0x0F`).
    Bitstring,

    // ---- Format III (16-bit Conditional Branch) ----
    Bcond,
    /// `Bcond` with `cond == 0xD` (`NOP`).
    Nop,

    // ---- Format IV (32-bit PC-Relative Jump) ----
    Jr,
    Jal,

    // ---- Format V (32-bit 3-Operand Imm16 ALU) ----
    Movea,
    Addi,
    Ori,
    Andi,
    Xori,
    Movhi,

    // ---- Format VI (32-bit Load / Store / In / Out / CAXI) ----
    LdB,
    LdH,
    LdW,
    StB,
    StH,
    StW,
    InB,
    InH,
    InW,
    OutB,
    OutH,
    OutW,
    Caxi,

    // ---- Format VII (32-bit IEEE-754 FPU & Nintendo VB Extended, opcode 0x3E) ----
    CmpfS,
    CvtWs,
    CvtSw,
    AddfS,
    SubfS,
    MulfS,
    DivfS,
    TrncSw,
    Xb,
    Xh,
    Rev,
    Mpyhw,

    // ---- Faulting ----
    Invalid,
}

/// Bitstring sub-opcode constants (`opcode == 0x1F`, `subop = hw0 & 0x1F`).
pub mod bs_subop {
    pub const SCH0BSU: u8 = 0x00;
    pub const SCH0BSD: u8 = 0x01;
    pub const SCH1BSU: u8 = 0x02;
    pub const SCH1BSD: u8 = 0x03;
    pub const ORBSU: u8 = 0x08;
    pub const ANDBSU: u8 = 0x09;
    pub const XORBSU: u8 = 0x0A;
    pub const MOVBSU: u8 = 0x0B;
    pub const ORNBSU: u8 = 0x0C;
    pub const ANDNBSU: u8 = 0x0D;
    pub const XORNBSU: u8 = 0x0E;
    pub const NOTBSU: u8 = 0x0F;
}

/// Format VII (`opcode == 0x3E`) sub-opcode constants (`subop = (hw1 >> 10) & 0x3F`).
pub mod ext_subop {
    pub const CMPF_S: u8 = 0x00;
    pub const CVT_WS: u8 = 0x02;
    pub const CVT_SW: u8 = 0x03;
    pub const ADDF_S: u8 = 0x04;
    pub const SUBF_S: u8 = 0x05;
    pub const MULF_S: u8 = 0x06;
    pub const DIVF_S: u8 = 0x07;
    pub const XB: u8 = 0x08;
    pub const XH: u8 = 0x09;
    pub const REV: u8 = 0x0A;
    pub const TRNC_SW: u8 = 0x0B;
    pub const MPYHW: u8 = 0x0C;
}

/// Block flag: instruction terminates a basic block (branch, jump, system control, trap, bitstring).
pub const FLAG_TERMINATOR: u8 = 0x01;
/// Block flag: instruction performs a guest memory write (may trigger SMC page invalidation).
pub const FLAG_STORE: u8 = 0x02;

/// Compact 16-byte pre-decoded NEC V810 instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedOp {
    /// Pre-decoded 32-bit immediate or signed PC-relative displacement.
    pub imm: u32,
    /// First 16-bit halfword at `PC`.
    pub hw0: u16,
    /// Second 16-bit halfword at `PC + 2` (`0` for 16-bit instructions).
    pub hw1: u16,
    /// Decoded micro-operation kind.
    pub kind: OpKind,
    /// First operand (`reg1`, `imm5`, `cond`, `regID`, `vector`, or bitstring `subop`).
    pub a: u8,
    /// Second operand (`reg2`).
    pub b: u8,
    /// Instruction length in bytes (`2` or `4`).
    pub len: u8,
    /// Basic-block classification flags (`FLAG_*`).
    pub flags: u8,
}

impl DecodedOp {
    /// Empty NOP slot used to initialize fixed block arrays.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            imm: 0,
            hw0: 0,
            hw1: 0,
            kind: OpKind::Nop,
            a: 0,
            b: 0,
            len: 2,
            flags: 0,
        }
    }

    /// True if this instruction terminates a basic block.
    #[inline(always)]
    pub const fn is_terminator(self) -> bool {
        (self.flags & FLAG_TERMINATOR) != 0
    }

    /// True if this instruction may write to guest memory.
    #[inline(always)]
    pub const fn is_store(self) -> bool {
        (self.flags & FLAG_STORE) != 0
    }

    /// Number of 16-bit instruction fetches performed (`1` for 16-bit, `2` for 32-bit).
    #[inline(always)]
    pub const fn halfword_count(self) -> u64 {
        (self.len >> 1) as u64
    }
}

/// Guest memory write address span emitted by store instructions for O(1) page invalidation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StoreSpan {
    /// Lowest byte address written.
    pub first_addr: u32,
    /// Highest byte address written (inclusive).
    pub last_addr: u32,
}

impl StoreSpan {
    /// Single-byte store span.
    #[inline(always)]
    pub const fn single(addr: u32) -> Self {
        Self {
            first_addr: addr,
            last_addr: addr,
        }
    }

    /// Contiguous store span `[first_addr..=last_addr]`.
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
    /// Optional memory write span for block-cache SMC invalidation.
    pub store: Option<StoreSpan>,
    /// True if `CHCW` changed I-Cache contents or enablement.
    pub chcw_changed: bool,
    /// True if execution requested yielding early out of `step_block`.
    pub yielded: bool,
    /// True if PC changed non-sequentially (branch taken, jump, exception, RETI, HALT, paused bitstring).
    pub exited_block: bool,
}

/// Return `true` if `hw0` begins a 32-bit (4-byte) NEC V810 instruction (Formats IV–VII).
#[inline(always)]
pub const fn is_32bit_opcode(hw0: u16) -> bool {
    let op = (hw0 >> 10) & 0x3F;
    op >= 0x28 && op != 0x32 && op != 0x36
}

/// Sign-extend a 5-bit immediate (`0..=31`) to `u32`.
#[inline(always)]
pub const fn sign_ext5(v: u8) -> u32 {
    (((v as i8) << 3) >> 3) as i32 as u32
}

/// Sign-extend a 9-bit `Bcond` displacement (clearing bit 0) to `u32`.
#[inline(always)]
pub const fn sign_ext9_even(hw0: u16) -> u32 {
    let disp = (((hw0 & 0x01FF) as i32) << 23) >> 23;
    (disp as u32) & !1
}

/// Sign-extend a 16-bit immediate / displacement to `u32`.
#[inline(always)]
pub const fn sign_ext16(v: u16) -> u32 {
    (v as i16) as i32 as u32
}

/// Sign-extend a 26-bit `JR`/`JAL` displacement (clearing bit 0) to `u32`.
#[inline(always)]
pub const fn sign_ext26_even(hw0: u16, hw1: u16) -> u32 {
    let raw26 = ((hw0 as u32 & 0x03FF) << 16) | (hw1 as u32);
    let disp = ((raw26 as i32) << 6) >> 6;
    (disp as u32) & !1
}

/// Decode one NEC V810 (NVC) instruction from `(hw0, hw1)` into a 16-byte [`DecodedOp`].
#[inline]
pub const fn decode_v810(hw0: u16, hw1: u16) -> DecodedOp {
    let op = ((hw0 >> 10) & 0x3F) as u8;
    let reg2 = ((hw0 >> 5) & 0x1F) as u8;
    let reg1 = (hw0 & 0x1F) as u8;

    // Format III: Conditional Branch (`100 | cond(4) | disp9(9)`), op in 0x20..=0x27.
    if (op & 0x38) == 0x20 {
        let cond = ((hw0 >> 9) & 0x0F) as u8;
        if cond == 0x0D {
            return DecodedOp {
                imm: 0,
                hw0,
                hw1: 0,
                kind: OpKind::Nop,
                a: cond,
                b: 0,
                len: 2,
                flags: 0,
            };
        }
        return DecodedOp {
            imm: sign_ext9_even(hw0),
            hw0,
            hw1: 0,
            kind: OpKind::Bcond,
            a: cond,
            b: 0,
            len: 2,
            flags: FLAG_TERMINATOR,
        };
    }

    match op {
        // ---- Format I (16-bit Register-Register) ----
        0x00 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::MovReg,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x01 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::AddReg,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x02 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::SubReg,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x03 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::CmpReg,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x04 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::ShlReg,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x05 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::ShrReg,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x06 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Jmp,
            a: reg1,
            b: reg2,
            len: 2,
            flags: FLAG_TERMINATOR,
        },
        0x07 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::SarReg,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x08 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Mul,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x09 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Div,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x0A => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Mulu,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x0B => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Divu,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x0C => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::OrReg,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x0D => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::AndReg,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x0E => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::XorReg,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x0F => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::NotReg,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },

        // ---- Format II (16-bit Imm5 / System / Bitstring) ----
        0x10 => DecodedOp {
            imm: sign_ext5(reg1),
            hw0,
            hw1: 0,
            kind: OpKind::MovImm,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x11 => DecodedOp {
            imm: sign_ext5(reg1),
            hw0,
            hw1: 0,
            kind: OpKind::AddImm,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x12 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Setf,
            a: reg1 & 0x0F,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x13 => DecodedOp {
            imm: sign_ext5(reg1),
            hw0,
            hw1: 0,
            kind: OpKind::CmpImm,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x14 => DecodedOp {
            imm: reg1 as u32,
            hw0,
            hw1: 0,
            kind: OpKind::ShlImm,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x15 => DecodedOp {
            imm: reg1 as u32,
            hw0,
            hw1: 0,
            kind: OpKind::ShrImm,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x16 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Cli,
            a: 0,
            b: 0,
            len: 2,
            flags: FLAG_TERMINATOR,
        },
        0x17 => DecodedOp {
            imm: reg1 as u32,
            hw0,
            hw1: 0,
            kind: OpKind::SarImm,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x18 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Trap,
            a: reg1,
            b: 0,
            len: 2,
            flags: FLAG_TERMINATOR,
        },
        0x19 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Reti,
            a: 0,
            b: 0,
            len: 2,
            flags: FLAG_TERMINATOR,
        },
        0x1A => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Halt,
            a: 0,
            b: 0,
            len: 2,
            flags: FLAG_TERMINATOR,
        },
        0x1B => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Invalid,
            a: 0,
            b: 0,
            len: 2,
            flags: FLAG_TERMINATOR,
        },
        0x1C => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Ldsr,
            a: reg1,
            b: reg2,
            len: 2,
            flags: FLAG_TERMINATOR,
        },
        0x1D => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Stsr,
            a: reg1,
            b: reg2,
            len: 2,
            flags: 0,
        },
        0x1E => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Sei,
            a: 0,
            b: 0,
            len: 2,
            flags: 0,
        },
        0x1F => match reg1 {
            bs_subop::SCH0BSU..=bs_subop::SCH1BSD => DecodedOp {
                imm: 0,
                hw0,
                hw1: 0,
                kind: OpKind::Bitstring,
                a: reg1,
                b: 0,
                len: 2,
                flags: FLAG_TERMINATOR,
            },
            bs_subop::ORBSU..=bs_subop::NOTBSU => DecodedOp {
                imm: 0,
                hw0,
                hw1: 0,
                kind: OpKind::Bitstring,
                a: reg1,
                b: 0,
                len: 2,
                flags: FLAG_TERMINATOR | FLAG_STORE,
            },
            _ => DecodedOp {
                imm: 0,
                hw0,
                hw1: 0,
                kind: OpKind::Invalid,
                a: 0,
                b: 0,
                len: 2,
                flags: FLAG_TERMINATOR,
            },
        },

        // ---- Format IV & V (32-bit Jumps & 3-Operand Imm16 ALU) ----
        0x28 => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::Movea,
            a: reg1,
            b: reg2,
            len: 4,
            flags: 0,
        },
        0x29 => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::Addi,
            a: reg1,
            b: reg2,
            len: 4,
            flags: 0,
        },
        0x2A => DecodedOp {
            imm: sign_ext26_even(hw0, hw1),
            hw0,
            hw1,
            kind: OpKind::Jr,
            a: 0,
            b: 0,
            len: 4,
            flags: FLAG_TERMINATOR,
        },
        0x2B => DecodedOp {
            imm: sign_ext26_even(hw0, hw1),
            hw0,
            hw1,
            kind: OpKind::Jal,
            a: 0,
            b: 0,
            len: 4,
            flags: FLAG_TERMINATOR,
        },
        0x2C => DecodedOp {
            imm: hw1 as u32,
            hw0,
            hw1,
            kind: OpKind::Ori,
            a: reg1,
            b: reg2,
            len: 4,
            flags: 0,
        },
        0x2D => DecodedOp {
            imm: hw1 as u32,
            hw0,
            hw1,
            kind: OpKind::Andi,
            a: reg1,
            b: reg2,
            len: 4,
            flags: 0,
        },
        0x2E => DecodedOp {
            imm: hw1 as u32,
            hw0,
            hw1,
            kind: OpKind::Xori,
            a: reg1,
            b: reg2,
            len: 4,
            flags: 0,
        },
        0x2F => DecodedOp {
            imm: (hw1 as u32) << 16,
            hw0,
            hw1,
            kind: OpKind::Movhi,
            a: reg1,
            b: reg2,
            len: 4,
            flags: 0,
        },

        // ---- Format VI (32-bit Load / Store / In / Out / CAXI) ----
        0x30 => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::LdB,
            a: reg1,
            b: reg2,
            len: 4,
            flags: 0,
        },
        0x31 => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::LdH,
            a: reg1,
            b: reg2,
            len: 4,
            flags: 0,
        },
        0x32 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Invalid,
            a: 0,
            b: 0,
            len: 2,
            flags: FLAG_TERMINATOR,
        },
        0x33 => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::LdW,
            a: reg1,
            b: reg2,
            len: 4,
            flags: 0,
        },
        0x34 => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::StB,
            a: reg1,
            b: reg2,
            len: 4,
            flags: FLAG_STORE,
        },
        0x35 => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::StH,
            a: reg1,
            b: reg2,
            len: 4,
            flags: FLAG_STORE,
        },
        0x36 => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Invalid,
            a: 0,
            b: 0,
            len: 2,
            flags: FLAG_TERMINATOR,
        },
        0x37 => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::StW,
            a: reg1,
            b: reg2,
            len: 4,
            flags: FLAG_STORE,
        },
        0x38 => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::InB,
            a: reg1,
            b: reg2,
            len: 4,
            flags: 0,
        },
        0x39 => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::InH,
            a: reg1,
            b: reg2,
            len: 4,
            flags: 0,
        },
        0x3A => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::Caxi,
            a: reg1,
            b: reg2,
            len: 4,
            flags: FLAG_STORE,
        },
        0x3B => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::InW,
            a: reg1,
            b: reg2,
            len: 4,
            flags: 0,
        },
        0x3C => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::OutB,
            a: reg1,
            b: reg2,
            len: 4,
            flags: FLAG_STORE,
        },
        0x3D => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::OutH,
            a: reg1,
            b: reg2,
            len: 4,
            flags: FLAG_STORE,
        },

        // ---- Format VII (32-bit FPU & Nintendo Virtual Boy Extended) ----
        0x3E => {
            let sub = ((hw1 >> 10) & 0x3F) as u8;
            let (kind, flags) = match sub {
                ext_subop::CMPF_S => (OpKind::CmpfS, 0),
                ext_subop::CVT_WS => (OpKind::CvtWs, 0),
                ext_subop::CVT_SW => (OpKind::CvtSw, 0),
                ext_subop::ADDF_S => (OpKind::AddfS, 0),
                ext_subop::SUBF_S => (OpKind::SubfS, 0),
                ext_subop::MULF_S => (OpKind::MulfS, 0),
                ext_subop::DIVF_S => (OpKind::DivfS, 0),
                ext_subop::XB => (OpKind::Xb, 0),
                ext_subop::XH => (OpKind::Xh, 0),
                ext_subop::REV => (OpKind::Rev, 0),
                ext_subop::TRNC_SW => (OpKind::TrncSw, 0),
                ext_subop::MPYHW => (OpKind::Mpyhw, 0),
                _ => (OpKind::Invalid, FLAG_TERMINATOR),
            };
            DecodedOp {
                imm: 0,
                hw0,
                hw1,
                kind,
                a: reg1,
                b: reg2,
                len: 4,
                flags,
            }
        }

        0x3F => DecodedOp {
            imm: sign_ext16(hw1),
            hw0,
            hw1,
            kind: OpKind::OutW,
            a: reg1,
            b: reg2,
            len: 4,
            flags: FLAG_STORE,
        },

        _ => DecodedOp {
            imm: 0,
            hw0,
            hw1: 0,
            kind: OpKind::Invalid,
            a: 0,
            b: 0,
            len: 2,
            flags: FLAG_TERMINATOR,
        },
    }
}
