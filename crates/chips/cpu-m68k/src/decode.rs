// SPDX-License-Identifier: MIT
//! Complete 65,536-entry static Motorola 68000 instruction decode table.
//!
//! Zero heap allocations and O(1) dispatch: every possible 16-bit opcode word
//! maps directly to a compact [`OpKind`] discriminant computed at compile time.

/// Operand size for Motorola 68000 instructions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Size {
    /// 8-bit byte (`.B`).
    Byte = 1,
    /// 16-bit word (`.W`).
    Word = 2,
    /// 32-bit longword (`.L`).
    Long = 4,
}

impl Size {
    /// Size in bytes (`1`, `2`, or `4`).
    #[inline]
    pub const fn bytes(self) -> u32 {
        self as u32
    }

    /// Size in bits (`8`, `16`, or `32`).
    #[inline]
    pub const fn bits(self) -> u32 {
        (self as u32) * 8
    }

    /// Bit mask for this operand width (`0xFF`, `0xFFFF`, `0xFFFF_FFFF`).
    #[inline]
    pub const fn mask(self) -> u32 {
        match self {
            Self::Byte => 0x0000_00FF,
            Self::Word => 0x0000_FFFF,
            Self::Long => 0xFFFF_FFFF,
        }
    }

    /// Sign bit mask for this operand width (`0x80`, `0x8000`, `0x8000_0000`).
    #[inline]
    pub const fn sign_bit(self) -> u32 {
        match self {
            Self::Byte => 0x0000_0080,
            Self::Word => 0x0000_8000,
            Self::Long => 0x8000_0000,
        }
    }

    /// Assembly suffix (`"B"`, `"W"`, `"L"`).
    #[inline]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Byte => "B",
            Self::Word => "W",
            Self::Long => "L",
        }
    }

    /// Decode standard 2-bit size encoding (`0 = Byte`, `1 = Word`, `2 = Long`).
    #[inline]
    pub const fn from_bits(bits: u16) -> Option<Self> {
        match bits & 3 {
            0 => Some(Self::Byte),
            1 => Some(Self::Word),
            2 => Some(Self::Long),
            _ => None,
        }
    }
}

/// Motorola 68000 condition codes (`0..=15`) used by `Bcc`, `Scc`, and `DBcc`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Condition {
    /// True (always).
    T = 0,
    /// False (never).
    F = 1,
    /// High (`!C && !Z`).
    Hi = 2,
    /// Low or Same (`C || Z`).
    Ls = 3,
    /// Carry Clear (`!C`, also `HS`).
    Cc = 4,
    /// Carry Set (`C`, also `LO`).
    Cs = 5,
    /// Not Equal (`!Z`).
    Ne = 6,
    /// Equal (`Z`).
    Eq = 7,
    /// Overflow Clear (`!V`).
    Vc = 8,
    /// Overflow Set (`V`).
    Vs = 9,
    /// Plus (`!N`).
    Pl = 10,
    /// Minus (`N`).
    Mi = 11,
    /// Greater or Equal (`N == V`).
    Ge = 12,
    /// Less Than (`N != V`).
    Lt = 13,
    /// Greater Than (`!Z && N == V`).
    Gt = 14,
    /// Less or Equal (`Z || N != V`).
    Le = 15,
}

impl Condition {
    /// Decode 4-bit condition code (`0..=15`).
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        match bits & 0xF {
            0 => Self::T,
            1 => Self::F,
            2 => Self::Hi,
            3 => Self::Ls,
            4 => Self::Cc,
            5 => Self::Cs,
            6 => Self::Ne,
            7 => Self::Eq,
            8 => Self::Vc,
            9 => Self::Vs,
            10 => Self::Pl,
            11 => Self::Mi,
            12 => Self::Ge,
            13 => Self::Lt,
            14 => Self::Gt,
            _ => Self::Le,
        }
    }

    /// Evaluate this condition against the CCR bits of `sr`.
    #[inline]
    pub const fn eval(self, sr: u16) -> bool {
        let c = (sr & 0x01) != 0;
        let v = (sr & 0x02) != 0;
        let z = (sr & 0x04) != 0;
        let n = (sr & 0x08) != 0;
        match self {
            Self::T => true,
            Self::F => false,
            Self::Hi => !c && !z,
            Self::Ls => c || z,
            Self::Cc => !c,
            Self::Cs => c,
            Self::Ne => !z,
            Self::Eq => z,
            Self::Vc => !v,
            Self::Vs => v,
            Self::Pl => !n,
            Self::Mi => n,
            Self::Ge => n == v,
            Self::Lt => n != v,
            Self::Gt => !z && (n == v),
            Self::Le => z || (n != v),
        }
    }

    /// Standard Motorola mnemonic suffix (`"T"`, `"F"`, `"HI"`, ..., `"LE"`).
    #[inline]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::T => "T",
            Self::F => "F",
            Self::Hi => "HI",
            Self::Ls => "LS",
            Self::Cc => "CC",
            Self::Cs => "CS",
            Self::Ne => "NE",
            Self::Eq => "EQ",
            Self::Vc => "VC",
            Self::Vs => "VS",
            Self::Pl => "PL",
            Self::Mi => "MI",
            Self::Ge => "GE",
            Self::Lt => "LT",
            Self::Gt => "GT",
            Self::Le => "LE",
        }
    }
}

/// Decoded Motorola 68000 instruction family in the 65,536-entry static table.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OpKind {
    // Unmapped / trap lines
    Illegal = 0,
    LineA,
    LineF,

    // Group 0: Immediate / Bit / MOVEP
    Ori,
    OriCcr,
    OriSr,
    Andi,
    AndiCcr,
    AndiSr,
    Subi,
    Addi,
    Eori,
    EoriCcr,
    EoriSr,
    Cmpi,
    BtstDyn,
    BchgDyn,
    BclrDyn,
    BsetDyn,
    BtstStatic,
    BchgStatic,
    BclrStatic,
    BsetStatic,
    Movep,

    // Groups 1, 2, 3: MOVE / MOVEA
    Move,
    Movea,

    // Group 4: Misc
    Negx,
    MoveFromSr,
    Clr,
    Neg,
    MoveToCcr,
    Not,
    MoveToSr,
    Nbcd,
    Swap,
    Pea,
    Ext,
    MovemToMem,
    MovemToReg,
    Tst,
    Tas,
    Trap,
    Link,
    Unlk,
    MoveToUsp,
    MoveFromUsp,
    Reset,
    Nop,
    Stop,
    Rte,
    Rts,
    Trapv,
    Rtr,
    Jsr,
    Jmp,
    Chk,
    Lea,

    // Group 5: ADDQ / SUBQ / Scc / DBcc
    Addq,
    Subq,
    Scc,
    Dbcc,

    // Group 6: BRA / BSR / Bcc
    Bra,
    Bsr,
    Bcc,

    // Group 7: MOVEQ
    Moveq,

    // Group 8: OR / DIVU / DIVS / SBCD
    Or,
    Divu,
    Divs,
    Sbcd,

    // Group 9: SUB / SUBA / SUBX
    Sub,
    Suba,
    Subx,

    // Group B: CMP / CMPA / EOR / CMPM
    Cmp,
    Cmpa,
    Eor,
    Cmpm,

    // Group C: AND / MULU / MULS / ABCD / EXG
    And,
    Mulu,
    Muls,
    Abcd,
    Exg,

    // Group D: ADD / ADDA / ADDX
    Add,
    Adda,
    Addx,

    // Group E: Shifts & Rotates
    ShiftReg,
    ShiftMem,

    // MC68010 / MC68020 / MC68030 ISA Extensions
    MoveFromCcr,
    Movec,
    Moves,
    Rtd,
    Bkpt,
    LinkLong,
    Extb,
    MulLong,
    DivLong,
    Chk2Cmp2,
    Cas,
    Cas2,
    Callm,
    Rtm,
    Pack,
    Unpk,
    Trapcc,
    Bitfield,

    // MC68030 On-Chip PMMU (Line-F CpID 0, 0xF0xx) & MC68881/68882 FPU (CpID 1, 0xF2xx..0xF37F)
    Pmmu,
    Fpu,
}

#[inline]
const fn is_valid_ea(mode: u16, reg: u16) -> bool {
    mode <= 6 || reg <= 4
}

#[inline]
const fn is_data_ea(mode: u16, reg: u16) -> bool {
    mode != 1 && is_valid_ea(mode, reg)
}

#[inline]
const fn is_alterable_ea(mode: u16, reg: u16) -> bool {
    mode <= 6 || reg <= 1
}

#[inline]
const fn is_data_alterable_ea(mode: u16, reg: u16) -> bool {
    mode != 1 && is_alterable_ea(mode, reg)
}

#[inline]
const fn is_memory_alterable_ea(mode: u16, reg: u16) -> bool {
    (mode >= 2 && mode <= 6) || (mode == 7 && reg <= 1)
}

#[inline]
const fn is_control_ea(mode: u16, reg: u16) -> bool {
    mode == 2 || mode == 5 || mode == 6 || (mode == 7 && reg <= 3)
}

#[inline]
const fn is_control_alterable_ea(mode: u16, reg: u16) -> bool {
    mode == 2 || mode == 5 || mode == 6 || (mode == 7 && reg <= 1)
}

#[inline]
const fn is_movem_to_mem_ea(mode: u16, reg: u16) -> bool {
    mode == 2 || mode == 4 || mode == 5 || mode == 6 || (mode == 7 && reg <= 1)
}

#[inline]
const fn is_movem_to_reg_ea(mode: u16, reg: u16) -> bool {
    mode == 2 || mode == 3 || mode == 5 || mode == 6 || (mode == 7 && reg <= 3)
}

#[inline]
const fn is_btst_static_ea(mode: u16, reg: u16) -> bool {
    mode != 1 && (mode <= 6 || reg <= 3)
}

/// Pure compile-time decoder for a single 16-bit Motorola 68000 opcode word.
pub const fn decode_opcode(op: u16) -> OpKind {
    let group = (op >> 12) & 0xF;
    let mode = (op >> 3) & 7;
    let reg = op & 7;

    match group {
        0x0 => {
            if (op & 0x0100) != 0 {
                if mode == 1 {
                    return OpKind::Movep;
                }
                match (op >> 6) & 3 {
                    0 => {
                        if is_data_ea(mode, reg) {
                            OpKind::BtstDyn
                        } else {
                            OpKind::Illegal
                        }
                    }
                    1 => {
                        if is_data_alterable_ea(mode, reg) {
                            OpKind::BchgDyn
                        } else {
                            OpKind::Illegal
                        }
                    }
                    2 => {
                        if is_data_alterable_ea(mode, reg) {
                            OpKind::BclrDyn
                        } else {
                            OpKind::Illegal
                        }
                    }
                    _ => {
                        if is_data_alterable_ea(mode, reg) {
                            OpKind::BsetDyn
                        } else {
                            OpKind::Illegal
                        }
                    }
                }
            } else {
                let sub = (op >> 9) & 7;
                let size = (op >> 6) & 3;
                match sub {
                    0 => {
                        if op == 0x003C {
                            OpKind::OriCcr
                        } else if op == 0x007C {
                            OpKind::OriSr
                        } else if size <= 2 && is_data_alterable_ea(mode, reg) {
                            OpKind::Ori
                        } else {
                            OpKind::Illegal
                        }
                    }
                    1 => {
                        if op == 0x023C {
                            OpKind::AndiCcr
                        } else if op == 0x027C {
                            OpKind::AndiSr
                        } else if size <= 2 && is_data_alterable_ea(mode, reg) {
                            OpKind::Andi
                        } else {
                            OpKind::Illegal
                        }
                    }
                    2 => {
                        if size <= 2 && is_data_alterable_ea(mode, reg) {
                            OpKind::Subi
                        } else {
                            OpKind::Illegal
                        }
                    }
                    3 => {
                        if size <= 2 && is_data_alterable_ea(mode, reg) {
                            OpKind::Addi
                        } else {
                            OpKind::Illegal
                        }
                    }
                    4 => match size {
                        0 => {
                            if is_btst_static_ea(mode, reg) {
                                OpKind::BtstStatic
                            } else {
                                OpKind::Illegal
                            }
                        }
                        1 => {
                            if is_data_alterable_ea(mode, reg) {
                                OpKind::BchgStatic
                            } else {
                                OpKind::Illegal
                            }
                        }
                        2 => {
                            if is_data_alterable_ea(mode, reg) {
                                OpKind::BclrStatic
                            } else {
                                OpKind::Illegal
                            }
                        }
                        _ => {
                            if is_data_alterable_ea(mode, reg) {
                                OpKind::BsetStatic
                            } else {
                                OpKind::Illegal
                            }
                        }
                    },
                    5 => {
                        if op == 0x0A3C {
                            OpKind::EoriCcr
                        } else if op == 0x0A7C {
                            OpKind::EoriSr
                        } else if size <= 2 && is_data_alterable_ea(mode, reg) {
                            OpKind::Eori
                        } else {
                            OpKind::Illegal
                        }
                    }
                    6 => {
                        if size <= 2 && is_data_alterable_ea(mode, reg) {
                            OpKind::Cmpi
                        } else {
                            OpKind::Illegal
                        }
                    }
                    _ => OpKind::Illegal,
                }
            }
        }
        0x1 => {
            let dst_mode = (op >> 6) & 7;
            let dst_reg = (op >> 9) & 7;
            if is_data_ea(mode, reg) && is_data_alterable_ea(dst_mode, dst_reg) {
                OpKind::Move
            } else {
                OpKind::Illegal
            }
        }
        0x2 | 0x3 => {
            let dst_mode = (op >> 6) & 7;
            let dst_reg = (op >> 9) & 7;
            if !is_valid_ea(mode, reg) {
                OpKind::Illegal
            } else if dst_mode == 1 {
                OpKind::Movea
            } else if is_data_alterable_ea(dst_mode, dst_reg) {
                OpKind::Move
            } else {
                OpKind::Illegal
            }
        }
        0x4 => {
            if (op & 0x0100) != 0 {
                match (op >> 6) & 7 {
                    6 => {
                        if is_data_ea(mode, reg) {
                            OpKind::Chk
                        } else {
                            OpKind::Illegal
                        }
                    }
                    7 => {
                        if is_control_ea(mode, reg) {
                            OpKind::Lea
                        } else {
                            OpKind::Illegal
                        }
                    }
                    _ => OpKind::Illegal,
                }
            } else {
                let sub = (op >> 9) & 7;
                let size = (op >> 6) & 3;
                match sub {
                    0 => {
                        if size == 3 {
                            if is_data_alterable_ea(mode, reg) {
                                OpKind::MoveFromSr
                            } else {
                                OpKind::Illegal
                            }
                        } else if is_data_alterable_ea(mode, reg) {
                            OpKind::Negx
                        } else {
                            OpKind::Illegal
                        }
                    }
                    1 => {
                        if size <= 2 && is_data_alterable_ea(mode, reg) {
                            OpKind::Clr
                        } else {
                            OpKind::Illegal
                        }
                    }
                    2 => {
                        if size == 3 {
                            if is_data_ea(mode, reg) {
                                OpKind::MoveToCcr
                            } else {
                                OpKind::Illegal
                            }
                        } else if is_data_alterable_ea(mode, reg) {
                            OpKind::Neg
                        } else {
                            OpKind::Illegal
                        }
                    }
                    3 => {
                        if size == 3 {
                            if is_data_ea(mode, reg) {
                                OpKind::MoveToSr
                            } else {
                                OpKind::Illegal
                            }
                        } else if is_data_alterable_ea(mode, reg) {
                            OpKind::Not
                        } else {
                            OpKind::Illegal
                        }
                    }
                    4 => match size {
                        0 => {
                            if is_data_alterable_ea(mode, reg) {
                                OpKind::Nbcd
                            } else {
                                OpKind::Illegal
                            }
                        }
                        1 => {
                            if mode == 0 {
                                OpKind::Swap
                            } else if is_control_ea(mode, reg) {
                                OpKind::Pea
                            } else {
                                OpKind::Illegal
                            }
                        }
                        2 | 3 => {
                            if mode == 0 {
                                OpKind::Ext
                            } else if is_movem_to_mem_ea(mode, reg) {
                                OpKind::MovemToMem
                            } else {
                                OpKind::Illegal
                            }
                        }
                        _ => OpKind::Illegal,
                    },
                    5 => {
                        if size == 3 {
                            if is_data_alterable_ea(mode, reg) {
                                OpKind::Tas
                            } else {
                                OpKind::Illegal
                            }
                        } else if is_data_alterable_ea(mode, reg) {
                            OpKind::Tst
                        } else {
                            OpKind::Illegal
                        }
                    }
                    6 => {
                        if (size == 2 || size == 3) && is_movem_to_reg_ea(mode, reg) {
                            OpKind::MovemToReg
                        } else {
                            OpKind::Illegal
                        }
                    }
                    _ => match size {
                        1 => {
                            if (op & 0x0030) == 0x0000 {
                                OpKind::Trap
                            } else if (op & 0x0038) == 0x0010 {
                                OpKind::Link
                            } else if (op & 0x0038) == 0x0018 {
                                OpKind::Unlk
                            } else if (op & 0x0038) == 0x0020 {
                                OpKind::MoveToUsp
                            } else if (op & 0x0038) == 0x0028 {
                                OpKind::MoveFromUsp
                            } else {
                                match op {
                                    0x4E70 => OpKind::Reset,
                                    0x4E71 => OpKind::Nop,
                                    0x4E72 => OpKind::Stop,
                                    0x4E73 => OpKind::Rte,
                                    0x4E75 => OpKind::Rts,
                                    0x4E76 => OpKind::Trapv,
                                    0x4E77 => OpKind::Rtr,
                                    _ => OpKind::Illegal,
                                }
                            }
                        }
                        2 => {
                            if is_control_ea(mode, reg) {
                                OpKind::Jsr
                            } else {
                                OpKind::Illegal
                            }
                        }
                        3 => {
                            if is_control_ea(mode, reg) {
                                OpKind::Jmp
                            } else {
                                OpKind::Illegal
                            }
                        }
                        _ => OpKind::Illegal,
                    },
                }
            }
        }
        0x5 => {
            let size = (op >> 6) & 3;
            if size == 3 {
                if mode == 1 {
                    OpKind::Dbcc
                } else if is_data_alterable_ea(mode, reg) {
                    OpKind::Scc
                } else {
                    OpKind::Illegal
                }
            } else if !is_alterable_ea(mode, reg) || (size == 0 && mode == 1) {
                OpKind::Illegal
            } else if (op & 0x0100) == 0 {
                OpKind::Addq
            } else {
                OpKind::Subq
            }
        }
        0x6 => match (op >> 8) & 0xF {
            0 => OpKind::Bra,
            1 => OpKind::Bsr,
            _ => OpKind::Bcc,
        },
        0x7 => {
            if (op & 0x0100) == 0 {
                OpKind::Moveq
            } else {
                OpKind::Illegal
            }
        }
        0x8 => {
            let opmode = (op >> 6) & 7;
            match opmode {
                3 => {
                    if is_data_ea(mode, reg) {
                        OpKind::Divu
                    } else {
                        OpKind::Illegal
                    }
                }
                7 => {
                    if is_data_ea(mode, reg) {
                        OpKind::Divs
                    } else {
                        OpKind::Illegal
                    }
                }
                0..=2 => {
                    if is_data_ea(mode, reg) {
                        OpKind::Or
                    } else {
                        OpKind::Illegal
                    }
                }
                4 if mode <= 1 => OpKind::Sbcd,
                _ => {
                    if is_memory_alterable_ea(mode, reg) {
                        OpKind::Or
                    } else {
                        OpKind::Illegal
                    }
                }
            }
        }
        0x9 => {
            let opmode = (op >> 6) & 7;
            match opmode {
                3 | 7 => {
                    if is_valid_ea(mode, reg) {
                        OpKind::Suba
                    } else {
                        OpKind::Illegal
                    }
                }
                0 => {
                    if is_data_ea(mode, reg) {
                        OpKind::Sub
                    } else {
                        OpKind::Illegal
                    }
                }
                1 | 2 => {
                    if is_valid_ea(mode, reg) {
                        OpKind::Sub
                    } else {
                        OpKind::Illegal
                    }
                }
                _ => {
                    if mode <= 1 {
                        OpKind::Subx
                    } else if is_memory_alterable_ea(mode, reg) {
                        OpKind::Sub
                    } else {
                        OpKind::Illegal
                    }
                }
            }
        }
        0xA => OpKind::LineA,
        0xB => {
            let opmode = (op >> 6) & 7;
            match opmode {
                3 | 7 => {
                    if is_valid_ea(mode, reg) {
                        OpKind::Cmpa
                    } else {
                        OpKind::Illegal
                    }
                }
                0 => {
                    if is_data_ea(mode, reg) {
                        OpKind::Cmp
                    } else {
                        OpKind::Illegal
                    }
                }
                1 | 2 => {
                    if is_valid_ea(mode, reg) {
                        OpKind::Cmp
                    } else {
                        OpKind::Illegal
                    }
                }
                _ => {
                    if mode == 1 {
                        OpKind::Cmpm
                    } else if is_data_alterable_ea(mode, reg) {
                        OpKind::Eor
                    } else {
                        OpKind::Illegal
                    }
                }
            }
        }
        0xC => {
            let opmode = (op >> 6) & 7;
            match opmode {
                3 => {
                    if is_data_ea(mode, reg) {
                        OpKind::Mulu
                    } else {
                        OpKind::Illegal
                    }
                }
                7 => {
                    if is_data_ea(mode, reg) {
                        OpKind::Muls
                    } else {
                        OpKind::Illegal
                    }
                }
                0..=2 => {
                    if is_data_ea(mode, reg) {
                        OpKind::And
                    } else {
                        OpKind::Illegal
                    }
                }
                4 if mode <= 1 => OpKind::Abcd,
                5 if mode <= 1 => OpKind::Exg,
                6 if mode == 1 => OpKind::Exg,
                _ => {
                    if is_memory_alterable_ea(mode, reg) {
                        OpKind::And
                    } else {
                        OpKind::Illegal
                    }
                }
            }
        }
        0xD => {
            let opmode = (op >> 6) & 7;
            match opmode {
                3 | 7 => {
                    if is_valid_ea(mode, reg) {
                        OpKind::Adda
                    } else {
                        OpKind::Illegal
                    }
                }
                0 => {
                    if is_data_ea(mode, reg) {
                        OpKind::Add
                    } else {
                        OpKind::Illegal
                    }
                }
                1 | 2 => {
                    if is_valid_ea(mode, reg) {
                        OpKind::Add
                    } else {
                        OpKind::Illegal
                    }
                }
                _ => {
                    if mode <= 1 {
                        OpKind::Addx
                    } else if is_memory_alterable_ea(mode, reg) {
                        OpKind::Add
                    } else {
                        OpKind::Illegal
                    }
                }
            }
        }
        0xE => {
            let size = (op >> 6) & 3;
            if size == 3 {
                if (op & 0x0800) == 0 && is_memory_alterable_ea(mode, reg) {
                    OpKind::ShiftMem
                } else {
                    OpKind::Illegal
                }
            } else {
                OpKind::ShiftReg
            }
        }
        _ => OpKind::LineF,
    }
}

const fn build_opcode_table() -> [OpKind; 65_536] {
    let mut table = [OpKind::Illegal; 65_536];
    let mut op: usize = 0;
    while op < 65_536 {
        table[op] = decode_opcode(op as u16);
        op += 1;
    }
    table
}

/// Complete 65,536-entry compile-time Motorola 68000 opcode dispatch table.
pub static OPCODE_TABLE: [OpKind; 65_536] = build_opcode_table();

/// Pure compile-time decoder for a single 16-bit Motorola MC68030 (+ PMMU + MC68881/68882 FPU) opcode word.
pub const fn decode_opcode_68030(op: u16) -> OpKind {
    let group = (op >> 12) & 0xF;
    let mode = (op >> 3) & 7;
    let reg = op & 7;

    match group {
        0x0 => {
            if (op & 0x0100) == 0 {
                let sub = (op >> 9) & 7;
                let size = (op >> 6) & 3;
                match (sub, size) {
                    (0..=2, 3) => {
                        return if is_control_ea(mode, reg) {
                            OpKind::Chk2Cmp2
                        } else {
                            OpKind::Illegal
                        };
                    }
                    (3, 3) => {
                        return if mode <= 1 {
                            OpKind::Rtm
                        } else if is_control_ea(mode, reg) {
                            OpKind::Callm
                        } else {
                            OpKind::Illegal
                        };
                    }
                    (5..=7, 3) => {
                        return if op == 0x0CFC || op == 0x0EFC {
                            OpKind::Cas2
                        } else if is_memory_alterable_ea(mode, reg) {
                            OpKind::Cas
                        } else {
                            OpKind::Illegal
                        };
                    }
                    (6, 0..=2) => {
                        // CMPI on 68020+ also allows PC-relative EA (modes 7/2, 7/3).
                        return if is_btst_static_ea(mode, reg) {
                            OpKind::Cmpi
                        } else {
                            OpKind::Illegal
                        };
                    }
                    (7, 0..=2) => {
                        return if is_memory_alterable_ea(mode, reg) {
                            OpKind::Moves
                        } else {
                            OpKind::Illegal
                        };
                    }
                    _ => {}
                }
            }
            decode_opcode(op)
        }
        0x4 => {
            // EXTB.L Dn (0x49C0..0x49C7)
            if (op & 0xFFF8) == 0x49C0 {
                return OpKind::Extb;
            }
            if (op & 0x0100) != 0 {
                // CHK.L <ea>, Dn (opmode = 4)
                if ((op >> 6) & 7) == 4 {
                    return if is_data_ea(mode, reg) {
                        OpKind::Chk
                    } else {
                        OpKind::Illegal
                    };
                }
                return decode_opcode(op);
            }
            let sub = (op >> 9) & 7;
            let size = (op >> 6) & 3;
            match (sub, size) {
                // MOVE CCR, <ea> (0x42C0..0x42FF)
                (1, 3) => {
                    if is_data_alterable_ea(mode, reg) {
                        OpKind::MoveFromCcr
                    } else {
                        OpKind::Illegal
                    }
                }
                // LINK.L An, #disp32 (0x4808..0x480F)
                (4, 0) if mode == 1 => OpKind::LinkLong,
                // BKPT #vector (0x4848..0x484F)
                (4, 1) if mode == 1 => OpKind::Bkpt,
                // TST on 68020+ allows PC-rel & immediate (and An for .W/.L)
                (5, 0) => {
                    if is_data_ea(mode, reg) {
                        OpKind::Tst
                    } else {
                        OpKind::Illegal
                    }
                }
                (5, 1 | 2) => {
                    if is_valid_ea(mode, reg) {
                        OpKind::Tst
                    } else {
                        OpKind::Illegal
                    }
                }
                // MULU.L / MULS.L (0x4C00..0x4C3F)
                (6, 0) => {
                    if is_data_ea(mode, reg) {
                        OpKind::MulLong
                    } else {
                        OpKind::Illegal
                    }
                }
                // DIVU.L / DIVS.L / DIVUL.L / DIVSL.L (0x4C40..0x4C7F)
                (6, 1) => {
                    if is_data_ea(mode, reg) {
                        OpKind::DivLong
                    } else {
                        OpKind::Illegal
                    }
                }
                // RTD (0x4E74) & MOVEC (0x4E7A / 0x4E7B)
                (7, 1) => match op {
                    0x4E74 => OpKind::Rtd,
                    0x4E7A | 0x4E7B => OpKind::Movec,
                    _ => decode_opcode(op),
                },
                _ => decode_opcode(op),
            }
        }
        0x5 => {
            let size = (op >> 6) & 3;
            if size == 3 && mode == 7 && (reg == 2 || reg == 3 || reg == 4) {
                OpKind::Trapcc
            } else {
                decode_opcode(op)
            }
        }
        0x8 => {
            let opmode = (op >> 6) & 7;
            if opmode == 5 && mode <= 1 {
                OpKind::Pack
            } else if opmode == 6 && mode <= 1 {
                OpKind::Unpk
            } else {
                decode_opcode(op)
            }
        }
        0xE => {
            let size = (op >> 6) & 3;
            if size == 3 && (op & 0x0800) != 0 {
                let bf_op = (op >> 8) & 7;
                let ea_ok = match bf_op {
                    // BFTST (0), BFEXTU (1), BFEXTS (3), BFFFO (5): Dn or control EA
                    0 | 1 | 3 | 5 => mode == 0 || is_control_ea(mode, reg),
                    // BFCHG (2), BFCLR (4), BFSET (6), BFINS (7): Dn or control alterable EA
                    _ => mode == 0 || is_control_alterable_ea(mode, reg),
                };
                if ea_ok {
                    OpKind::Bitfield
                } else {
                    OpKind::Illegal
                }
            } else {
                decode_opcode(op)
            }
        }
        0xF => {
            let cp_id = (op >> 9) & 7;
            let cp_type = (op >> 6) & 7;
            match cp_id {
                // On-chip MC68030 PMMU (CpID = 0, 0xF000..0xF0FF)
                0 if cp_type <= 3 => OpKind::Pmmu,
                // MC68881 / MC68882 FPU (CpID = 1, 0xF200..0xF37F)
                1 if cp_type <= 3 => OpKind::Fpu,
                // FSAVE: control alterable or -(An)
                1 if cp_type == 4 && is_movem_to_mem_ea(mode, reg) => OpKind::Fpu,
                // FRESTORE: control or (An)+
                1 if cp_type == 5 && is_movem_to_reg_ea(mode, reg) => OpKind::Fpu,
                _ => OpKind::LineF,
            }
        }
        _ => decode_opcode(op),
    }
}

const fn build_opcode_table_68030() -> [OpKind; 65_536] {
    let mut table = [OpKind::Illegal; 65_536];
    let mut op: usize = 0;
    while op < 65_536 {
        table[op] = decode_opcode_68030(op as u16);
        op += 1;
    }
    table
}

/// Complete 65,536-entry compile-time Motorola MC68030 (+ PMMU + MC68881/68882 FPU) opcode table.
pub static OPCODE_TABLE_68030: [OpKind; 65_536] = build_opcode_table_68030();
