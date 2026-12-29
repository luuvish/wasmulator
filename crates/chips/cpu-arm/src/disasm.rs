// SPDX-License-Identifier: MIT
//! Side-effect-free ARM (32-bit) and Thumb (16-bit) disassembler for ARMv4T & ARMv5TE.

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::shifter::decode_rot_imm;
use crate::{ArmArch, BlockExecutor, BusArm, CpuArm};

const COND_NAMES: [&str; 16] = [
    "EQ", "NE", "CS", "CC", "MI", "PL", "VS", "VC", "HI", "LS", "GE", "LT", "GT", "LE", "", "NV",
];

const REG_NAMES: [&str; 16] = [
    "R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "SP", "LR",
    "PC",
];

const ALU_NAMES: [&str; 16] = [
    "AND", "EOR", "SUB", "RSB", "ADD", "ADC", "SBC", "RSC", "TST", "TEQ", "CMP", "CMN", "ORR",
    "MOV", "BIC", "MVN",
];

const THUMB_ALU_NAMES: [&str; 16] = [
    "AND", "EOR", "LSL", "LSR", "ASR", "ADC", "SBC", "ROR", "TST", "NEG", "CMP", "CMN", "ORR",
    "MUL", "BIC", "MVN",
];

const SHIFT_NAMES: [&str; 4] = ["LSL", "LSR", "ASR", "ROR"];

/// Decoded single ARM (32-bit) or Thumb (16-bit) instruction produced by
/// [`disassemble_at`] or [`disassemble`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// Start address of the instruction.
    pub addr: u32,
    /// Raw encoded instruction word (lower 16 bits used in Thumb state).
    pub raw: u32,
    /// True if decoded as 16-bit Thumb, false if 32-bit ARM.
    pub thumb: bool,
    /// Encoded instruction length in bytes (`2` for Thumb, `4` for ARM).
    pub len: u8,
    /// Whether ARMv5TE extensions are enabled during disassembly.
    pub is_v5: bool,
}

impl DisassembledInstruction {
    /// Format this instruction into an owned `String` (e.g., `"ADD R0, R1, #4"`).
    #[cfg(feature = "alloc")]
    pub fn format_text(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for DisassembledInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.thumb {
            fmt_thumb(f, self.addr, self.raw as u16, self.is_v5)
        } else {
            fmt_arm(f, self.addr, self.raw, self.is_v5)
        }
    }
}

/// Disassemble one raw 32-bit ARM instruction word at `addr`.
#[inline]
pub const fn disassemble_arm_word(addr: u32, opcode: u32, is_v5: bool) -> DisassembledInstruction {
    DisassembledInstruction {
        addr,
        raw: opcode,
        thumb: false,
        len: 4,
        is_v5,
    }
}

/// Disassemble one raw 16-bit Thumb instruction halfword at `addr`.
#[inline]
pub const fn disassemble_thumb_halfword(
    addr: u32,
    opcode: u16,
    is_v5: bool,
) -> DisassembledInstruction {
    DisassembledInstruction {
        addr,
        raw: opcode as u32,
        thumb: true,
        len: 2,
        is_v5,
    }
}

/// Disassemble one instruction at `addr` using side-effect-free [`BusArm::peek32`]/[`BusArm::peek16`].
pub fn disassemble_at<B: BusArm>(
    bus: &B,
    addr: u32,
    thumb: bool,
    is_v5: bool,
) -> DisassembledInstruction {
    if thumb {
        let aligned = addr & !1;
        disassemble_thumb_halfword(aligned, bus.peek16(aligned), is_v5)
    } else {
        let aligned = addr & !3;
        disassemble_arm_word(aligned, bus.peek32(aligned), is_v5)
    }
}

/// Disassemble the instruction at `cpu`'s current `PC` and `Thumb` state.
pub fn disassemble<A: ArmArch, B: BusArm, E: BlockExecutor>(
    cpu: &CpuArm<A, E>,
    bus: &B,
) -> DisassembledInstruction {
    disassemble_at(bus, cpu.pc(), cpu.thumb(), A::IS_V5)
}

fn reg(r: u32) -> &'static str {
    REG_NAMES[(r & 0xF) as usize]
}

fn fmt_reg_list(f: &mut fmt::Formatter<'_>, rlist: u16) -> fmt::Result {
    write!(f, "{{")?;
    let mut first = true;
    let mut r = 0u32;
    while r < 16 {
        if (rlist & (1u16 << r)) != 0 {
            if !first {
                write!(f, ", ")?;
            }
            first = false;
            let start = r;
            while r + 1 < 16 && (rlist & (1u16 << (r + 1))) != 0 {
                r += 1;
            }
            if r > start {
                write!(f, "{}-{}", reg(start), reg(r))?;
            } else {
                write!(f, "{}", reg(start))?;
            }
        }
        r += 1;
    }
    write!(f, "}}")
}

fn fmt_imm_shift(f: &mut fmt::Formatter<'_>, rm: u32, shift_type: u32, imm5: u32) -> fmt::Result {
    write!(f, "{}", reg(rm))?;
    match (shift_type & 3, imm5 & 0x1F) {
        (0, 0) => Ok(()),
        (1, 0) => write!(f, ", LSR #32"),
        (2, 0) => write!(f, ", ASR #32"),
        (3, 0) => write!(f, ", RRX"),
        (st, amt) => write!(f, ", {} #{}", SHIFT_NAMES[st as usize], amt),
    }
}

fn fmt_psr_fields(f: &mut fmt::Formatter<'_>, mask: u32) -> fmt::Result {
    if (mask & 1) != 0 {
        write!(f, "c")?;
    }
    if (mask & 2) != 0 {
        write!(f, "x")?;
    }
    if (mask & 4) != 0 {
        write!(f, "s")?;
    }
    if (mask & 8) != 0 {
        write!(f, "f")?;
    }
    Ok(())
}

fn fmt_arm(f: &mut fmt::Formatter<'_>, addr: u32, op: u32, is_v5: bool) -> fmt::Result {
    let cond_idx = ((op >> 28) & 0xF) as usize;
    let cond = COND_NAMES[cond_idx];

    if cond_idx == 0xF {
        if !is_v5 {
            return write!(f, "NOPNV ; {op:#010X}");
        }
        if (op & 0x0E00_0000) == 0x0A00_0000 {
            let h = (op >> 24) & 1;
            let off = (((op << 8) as i32) >> 6) as u32;
            let target = addr.wrapping_add(8).wrapping_add(off).wrapping_add(h << 1);
            return write!(f, "BLX {target:#010X}");
        }
        if (op & 0x0D70_F000) == 0x0550_F000 {
            return write!(f, "PLD [{}]", reg((op >> 16) & 0xF));
        }
        return write!(f, "DCD {op:#010X}");
    }

    match (op >> 25) & 7 {
        0b000 => fmt_arm_000(f, op, cond, is_v5),
        0b001 => {
            let (imm_val, _) = decode_rot_imm((op & 0xFF) as u8, ((op >> 8) & 0xF) as u8);
            if (op & 0x0FB0_F000) == 0x0320_F000 {
                let psr = if (op & (1 << 22)) != 0 {
                    "SPSR"
                } else {
                    "CPSR"
                };
                write!(f, "MSR{cond} {psr}_")?;
                fmt_psr_fields(f, (op >> 16) & 0xF)?;
                return write!(f, ", #{imm_val:#X}");
            }
            if (op & 0x0190_0000) == 0x0100_0000 {
                return write!(f, "UND {op:#010X}");
            }
            let alu = ((op >> 21) & 0xF) as usize;
            let s = if (op & (1 << 20)) != 0 && !(8..=11).contains(&alu) {
                "S"
            } else {
                ""
            };
            let rn = (op >> 16) & 0xF;
            let rd = (op >> 12) & 0xF;
            if alu == 0xD || alu == 0xF {
                write!(f, "{}{cond}{s} {}, #{imm_val:#X}", ALU_NAMES[alu], reg(rd))
            } else if (8..=11).contains(&alu) {
                write!(f, "{}{cond} {}, #{imm_val:#X}", ALU_NAMES[alu], reg(rn))
            } else {
                write!(
                    f,
                    "{}{cond}{s} {}, {}, #{imm_val:#X}",
                    ALU_NAMES[alu],
                    reg(rd),
                    reg(rn)
                )
            }
        }
        0b010 | 0b011 => {
            if ((op >> 25) & 7) == 0b011 && (op & (1 << 4)) != 0 {
                return write!(f, "UND {op:#010X}");
            }
            let is_reg = ((op >> 25) & 1) != 0;
            let p = (op & (1 << 24)) != 0;
            let u = (op & (1 << 23)) != 0;
            let b = (op & (1 << 22)) != 0;
            let w = (op & (1 << 21)) != 0;
            let l = (op & (1 << 20)) != 0;
            let rn = (op >> 16) & 0xF;
            let rd = (op >> 12) & 0xF;
            let mnem = if l { "LDR" } else { "STR" };
            let bsuf = if b { "B" } else { "" };
            let sign = if u { "" } else { "-" };
            write!(f, "{mnem}{cond}{bsuf} {}, [{}", reg(rd), reg(rn))?;
            if p {
                if is_reg {
                    write!(f, ", {sign}")?;
                    fmt_imm_shift(f, op & 0xF, (op >> 5) & 3, (op >> 7) & 0x1F)?;
                } else {
                    let off = op & 0xFFF;
                    if off != 0 {
                        write!(f, ", #{sign}{off:#X}")?;
                    }
                }
                write!(f, "]")?;
                if w {
                    write!(f, "!")?;
                }
                Ok(())
            } else {
                write!(f, "], ")?;
                if is_reg {
                    write!(f, "{sign}")?;
                    fmt_imm_shift(f, op & 0xF, (op >> 5) & 3, (op >> 7) & 0x1F)
                } else {
                    write!(f, "#{sign}{:#X}", op & 0xFFF)
                }
            }
        }
        0b100 => {
            let p = (op & (1 << 24)) != 0;
            let u = (op & (1 << 23)) != 0;
            let s = (op & (1 << 22)) != 0;
            let w = (op & (1 << 21)) != 0;
            let l = (op & (1 << 20)) != 0;
            let rn = (op >> 16) & 0xF;
            let mode = match (u, p) {
                (false, false) => "DA",
                (false, true) => "DB",
                (true, false) => "IA",
                (true, true) => "IB",
            };
            let mnem = if l { "LDM" } else { "STM" };
            let bang = if w { "!" } else { "" };
            let caret = if s { "^" } else { "" };
            write!(f, "{mnem}{cond}{mode} {}{bang}, ", reg(rn))?;
            fmt_reg_list(f, (op & 0xFFFF) as u16)?;
            write!(f, "{caret}")
        }
        0b101 => {
            let link = if (op & (1 << 24)) != 0 { "L" } else { "" };
            let off = (((op << 8) as i32) >> 6) as u32;
            let target = addr.wrapping_add(8).wrapping_add(off);
            write!(f, "B{link}{cond} {target:#010X}")
        }
        0b110 => write!(f, "UND {op:#010X}"),
        _ => {
            if (op & (1 << 24)) != 0 {
                write!(f, "SWI{cond} {:#X}", op & 0x00FF_FFFF)
            } else if (op & (1 << 4)) != 0 {
                let mnem = if (op & (1 << 20)) != 0 { "MRC" } else { "MCR" };
                let cp = (op >> 8) & 0xF;
                let opc1 = (op >> 21) & 7;
                let crn = (op >> 16) & 0xF;
                let rd = (op >> 12) & 0xF;
                let opc2 = (op >> 5) & 7;
                let crm = op & 0xF;
                write!(
                    f,
                    "{mnem}{cond} p{cp}, {opc1}, {}, c{crn}, c{crm}, {opc2}",
                    reg(rd)
                )
            } else {
                write!(f, "UND {op:#010X}")
            }
        }
    }
}

fn fmt_arm_000(f: &mut fmt::Formatter<'_>, op: u32, cond: &str, is_v5: bool) -> fmt::Result {
    let bits7_4 = (op >> 4) & 0xF;
    if bits7_4 == 0b1001 {
        if (op & 0x0FC0_00F0) == 0x0000_0090 {
            let s = if (op & (1 << 20)) != 0 { "S" } else { "" };
            let a = (op & (1 << 21)) != 0;
            let rd = (op >> 16) & 0xF;
            let rn = (op >> 12) & 0xF;
            let rs = (op >> 8) & 0xF;
            let rm = op & 0xF;
            return if a {
                write!(
                    f,
                    "MLA{cond}{s} {}, {}, {}, {}",
                    reg(rd),
                    reg(rm),
                    reg(rs),
                    reg(rn)
                )
            } else {
                write!(f, "MUL{cond}{s} {}, {}, {}", reg(rd), reg(rm), reg(rs))
            };
        }
        if (op & 0x0F80_00F0) == 0x0080_0090 {
            let s = if (op & (1 << 20)) != 0 { "S" } else { "" };
            let mnem = match ((op >> 22) & 1, (op >> 21) & 1) {
                (0, 0) => "UMULL",
                (0, 1) => "UMLAL",
                (1, 0) => "SMULL",
                _ => "SMLAL",
            };
            let rd_hi = (op >> 16) & 0xF;
            let rd_lo = (op >> 12) & 0xF;
            let rs = (op >> 8) & 0xF;
            let rm = op & 0xF;
            return write!(
                f,
                "{mnem}{cond}{s} {}, {}, {}, {}",
                reg(rd_lo),
                reg(rd_hi),
                reg(rm),
                reg(rs)
            );
        }
        if (op & 0x0FB0_0FF0) == 0x0100_0090 {
            let b = if (op & (1 << 22)) != 0 { "B" } else { "" };
            let rn = (op >> 16) & 0xF;
            let rd = (op >> 12) & 0xF;
            let rm = op & 0xF;
            return write!(f, "SWP{cond}{b} {}, {}, [{}]", reg(rd), reg(rm), reg(rn));
        }
        return write!(f, "UND {op:#010X}");
    }

    if (bits7_4 & 0b1001) == 0b1001 {
        let sh = (op >> 5) & 3;
        let l = (op & (1 << 20)) != 0;
        let w = (op & (1 << 21)) != 0;
        let i = (op & (1 << 22)) != 0;
        let u = (op & (1 << 23)) != 0;
        let p = (op & (1 << 24)) != 0;
        let rn = (op >> 16) & 0xF;
        let rd = (op >> 12) & 0xF;
        let rm = op & 0xF;
        let imm8 = ((op >> 4) & 0xF0) | (op & 0xF);
        let mnem = match (l, sh) {
            (false, 1) => "STRH",
            (false, 2) if is_v5 => "LDRD",
            (false, 3) if is_v5 => "STRD",
            (true, 1) => "LDRH",
            (true, 2) => "LDRSB",
            (true, 3) => "LDRSH",
            _ => return write!(f, "UND {op:#010X}"),
        };
        let sign = if u { "" } else { "-" };
        write!(f, "{mnem}{cond} {}, [{}", reg(rd), reg(rn))?;
        return if p {
            if i {
                if imm8 != 0 {
                    write!(f, ", #{sign}{imm8:#X}")?;
                }
            } else {
                write!(f, ", {sign}{}", reg(rm))?;
            }
            write!(f, "]")?;
            if w {
                write!(f, "!")?;
            }
            Ok(())
        } else if i {
            write!(f, "], #{sign}{imm8:#X}")
        } else {
            write!(f, "], {sign}{}", reg(rm))
        };
    }

    if (op & 0x0190_0000) == 0x0100_0000 {
        if (op & 0x0FBF_0FFF) == 0x010F_0000 {
            let psr = if (op & (1 << 22)) != 0 {
                "SPSR"
            } else {
                "CPSR"
            };
            return write!(f, "MRS{cond} {}, {psr}", reg((op >> 12) & 0xF));
        }
        if (op & 0x0FB0_FFF0) == 0x0120_F000 {
            let psr = if (op & (1 << 22)) != 0 {
                "SPSR"
            } else {
                "CPSR"
            };
            write!(f, "MSR{cond} {psr}_")?;
            fmt_psr_fields(f, (op >> 16) & 0xF)?;
            return write!(f, ", {}", reg(op & 0xF));
        }
        if (op & 0x0FFF_FFF0) == 0x012F_FF10 {
            return write!(f, "BX{cond} {}", reg(op & 0xF));
        }
        if is_v5 {
            if (op & 0x0FFF_FFF0) == 0x012F_FF30 {
                return write!(f, "BLX{cond} {}", reg(op & 0xF));
            }
            if (op & 0x0FFF_0FF0) == 0x016F_0F10 {
                return write!(f, "CLZ{cond} {}, {}", reg((op >> 12) & 0xF), reg(op & 0xF));
            }
            if (op & 0x0FF0_00F0) == 0x0120_0070 {
                let imm16 = ((op >> 4) & 0xFFF0) | (op & 0xF);
                return write!(f, "BKPT #{imm16:#X}");
            }
            if (op & 0x0F90_0FF0) == 0x0100_0050 {
                let mnem = match (op >> 21) & 3 {
                    0 => "QADD",
                    1 => "QSUB",
                    2 => "QDADD",
                    _ => "QDSUB",
                };
                return write!(
                    f,
                    "{mnem}{cond} {}, {}, {}",
                    reg((op >> 12) & 0xF),
                    reg(op & 0xF),
                    reg((op >> 16) & 0xF)
                );
            }
            if (op & 0x0F90_0090) == 0x0100_0080 {
                let sub = (op >> 21) & 3;
                let x = if (op & (1 << 5)) != 0 { "T" } else { "B" };
                let y = if (op & (1 << 6)) != 0 { "T" } else { "B" };
                let rd = (op >> 16) & 0xF;
                let rn = (op >> 12) & 0xF;
                let rs = (op >> 8) & 0xF;
                let rm = op & 0xF;
                return match sub {
                    0 => write!(
                        f,
                        "SMLA{x}{y}{cond} {}, {}, {}, {}",
                        reg(rd),
                        reg(rm),
                        reg(rs),
                        reg(rn)
                    ),
                    1 if (op & (1 << 5)) == 0 => write!(
                        f,
                        "SMLAW{y}{cond} {}, {}, {}, {}",
                        reg(rd),
                        reg(rm),
                        reg(rs),
                        reg(rn)
                    ),
                    1 => write!(f, "SMULW{y}{cond} {}, {}, {}", reg(rd), reg(rm), reg(rs)),
                    2 => write!(
                        f,
                        "SMLAL{x}{y}{cond} {}, {}, {}, {}",
                        reg(rn),
                        reg(rd),
                        reg(rm),
                        reg(rs)
                    ),
                    _ => write!(f, "SMUL{x}{y}{cond} {}, {}, {}", reg(rd), reg(rm), reg(rs)),
                };
            }
        }
        return write!(f, "UND {op:#010X}");
    }

    let alu = ((op >> 21) & 0xF) as usize;
    let s = if (op & (1 << 20)) != 0 && !(8..=11).contains(&alu) {
        "S"
    } else {
        ""
    };
    let rn = (op >> 16) & 0xF;
    let rd = (op >> 12) & 0xF;
    let rm = op & 0xF;
    let shift_type = (op >> 5) & 3;

    if alu == 0xD || alu == 0xF {
        write!(f, "{}{cond}{s} {}, ", ALU_NAMES[alu], reg(rd))?;
    } else if (8..=11).contains(&alu) {
        write!(f, "{}{cond} {}, ", ALU_NAMES[alu], reg(rn))?;
    } else {
        write!(f, "{}{cond}{s} {}, {}, ", ALU_NAMES[alu], reg(rd), reg(rn))?;
    }

    if (op & (1 << 4)) == 0 {
        fmt_imm_shift(f, rm, shift_type, (op >> 7) & 0x1F)
    } else {
        let rs = (op >> 8) & 0xF;
        write!(
            f,
            "{}, {} {}",
            reg(rm),
            SHIFT_NAMES[shift_type as usize],
            reg(rs)
        )
    }
}

fn fmt_thumb(f: &mut fmt::Formatter<'_>, addr: u32, op: u16, is_v5: bool) -> fmt::Result {
    match (op >> 13) & 7 {
        0b000 => {
            if (op & 0x1800) == 0x1800 {
                let mnem = if (op & (1 << 9)) != 0 { "SUB" } else { "ADD" };
                let rd = u32::from(op & 7);
                let rs = u32::from((op >> 3) & 7);
                let rn = u32::from((op >> 6) & 7);
                if (op & (1 << 10)) != 0 {
                    write!(f, "{mnem} {}, {}, #{rn}", reg(rd), reg(rs))
                } else {
                    write!(f, "{mnem} {}, {}, {}", reg(rd), reg(rs), reg(rn))
                }
            } else {
                let st = usize::from((op >> 11) & 3);
                let amt = (op >> 6) & 0x1F;
                let rs = u32::from((op >> 3) & 7);
                let rd = u32::from(op & 7);
                let eff_amt = if amt == 0 && st != 0 { 32 } else { amt };
                write!(
                    f,
                    "{} {}, {}, #{eff_amt}",
                    SHIFT_NAMES[st],
                    reg(rd),
                    reg(rs)
                )
            }
        }
        0b001 => {
            let mnem = match (op >> 11) & 3 {
                0 => "MOV",
                1 => "CMP",
                2 => "ADD",
                _ => "SUB",
            };
            let rd = u32::from((op >> 8) & 7);
            let imm = op & 0xFF;
            write!(f, "{mnem} {}, #{imm:#X}", reg(rd))
        }
        0b010 => match (op >> 10) & 7 {
            0b000 => {
                let alu = usize::from((op >> 6) & 0xF);
                let rs = u32::from((op >> 3) & 7);
                let rd = u32::from(op & 7);
                write!(f, "{} {}, {}", THUMB_ALU_NAMES[alu], reg(rd), reg(rs))
            }
            0b001 => {
                let sub = (op >> 8) & 3;
                let h1 = (op >> 7) & 1;
                let h2 = (op >> 6) & 1;
                let rs = u32::from((h2 << 3) | ((op >> 3) & 7));
                let rd = u32::from((h1 << 3) | (op & 7));
                match sub {
                    0 => write!(f, "ADD {}, {}", reg(rd), reg(rs)),
                    1 => write!(f, "CMP {}, {}", reg(rd), reg(rs)),
                    2 => write!(f, "MOV {}, {}", reg(rd), reg(rs)),
                    _ if h1 == 0 => write!(f, "BX {}", reg(rs)),
                    _ if is_v5 => write!(f, "BLX {}", reg(rs)),
                    _ => write!(f, "UND {op:#06X}"),
                }
            }
            0b010 | 0b011 => {
                let rd = u32::from((op >> 8) & 7);
                let off = u32::from(op & 0xFF) << 2;
                let ea = (addr.wrapping_add(4) & !3).wrapping_add(off);
                write!(f, "LDR {}, [PC, #{off:#X}] ; ={ea:#010X}", reg(rd))
            }
            _ => {
                let ro = u32::from((op >> 6) & 7);
                let rb = u32::from((op >> 3) & 7);
                let rd = u32::from(op & 7);
                let mnem = if (op & (1 << 9)) == 0 {
                    match (op >> 10) & 3 {
                        0 => "STR",
                        1 => "STRB",
                        2 => "LDR",
                        _ => "LDRB",
                    }
                } else {
                    match (op >> 10) & 3 {
                        0 => "STRH",
                        1 => "LDRSB",
                        2 => "LDRH",
                        _ => "LDRSH",
                    }
                };
                write!(f, "{mnem} {}, [{}, {}]", reg(rd), reg(rb), reg(ro))
            }
        },
        0b011 => {
            let b = (op & (1 << 12)) != 0;
            let l = (op & (1 << 11)) != 0;
            let off5 = u32::from((op >> 6) & 0x1F);
            let off = if b { off5 } else { off5 << 2 };
            let rb = u32::from((op >> 3) & 7);
            let rd = u32::from(op & 7);
            let mnem = match (l, b) {
                (false, false) => "STR",
                (false, true) => "STRB",
                (true, false) => "LDR",
                (true, true) => "LDRB",
            };
            write!(f, "{mnem} {}, [{}, #{off:#X}]", reg(rd), reg(rb))
        }
        0b100 => {
            if (op & 0x1000) == 0 {
                let mnem = if (op & (1 << 11)) != 0 {
                    "LDRH"
                } else {
                    "STRH"
                };
                let off = u32::from((op >> 6) & 0x1F) << 1;
                let rb = u32::from((op >> 3) & 7);
                let rd = u32::from(op & 7);
                write!(f, "{mnem} {}, [{}, #{off:#X}]", reg(rd), reg(rb))
            } else {
                let mnem = if (op & (1 << 11)) != 0 { "LDR" } else { "STR" };
                let rd = u32::from((op >> 8) & 7);
                let off = u32::from(op & 0xFF) << 2;
                write!(f, "{mnem} {}, [SP, #{off:#X}]", reg(rd))
            }
        }
        0b101 => {
            if (op & 0x1000) == 0 {
                let base = if (op & (1 << 11)) != 0 { "SP" } else { "PC" };
                let rd = u32::from((op >> 8) & 7);
                let off = u32::from(op & 0xFF) << 2;
                write!(f, "ADD {}, {base}, #{off:#X}", reg(rd))
            } else if (op & 0x0F00) == 0x0000 {
                let mnem = if (op & (1 << 7)) != 0 { "SUB" } else { "ADD" };
                let off = u32::from(op & 0x7F) << 2;
                write!(f, "{mnem} SP, #{off:#X}")
            } else if (op & 0x0600) == 0x0400 {
                let is_pop = (op & (1 << 11)) != 0;
                let rbit = (op & (1 << 8)) != 0;
                let mut list = op & 0xFF;
                if rbit {
                    list |= if is_pop { 1 << 15 } else { 1 << 14 };
                }
                write!(f, "{} ", if is_pop { "POP" } else { "PUSH" })?;
                fmt_reg_list(f, list)
            } else if (op & 0x0F00) == 0x0E00 && is_v5 {
                write!(f, "BKPT #{:#X}", op & 0xFF)
            } else {
                write!(f, "UND {op:#06X}")
            }
        }
        0b110 => {
            if (op & 0x1000) == 0 {
                let mnem = if (op & (1 << 11)) != 0 {
                    "LDMIA"
                } else {
                    "STMIA"
                };
                let rb = u32::from((op >> 8) & 7);
                write!(f, "{mnem} {}!, ", reg(rb))?;
                fmt_reg_list(f, op & 0xFF)
            } else {
                let cond = usize::from((op >> 8) & 0xF);
                if cond == 0xF {
                    write!(f, "SWI {:#X}", op & 0xFF)
                } else if cond == 0xE {
                    write!(f, "UND {op:#06X}")
                } else {
                    let off = (i32::from((op & 0xFF) as i8) << 1) as u32;
                    let target = addr.wrapping_add(4).wrapping_add(off);
                    write!(f, "B{} {target:#010X}", COND_NAMES[cond])
                }
            }
        }
        _ => {
            let h = (op >> 11) & 3;
            let off11 = u32::from(op & 0x7FF);
            match h {
                0 => {
                    let off = (((off11 as i32) << 21) >> 20) as u32;
                    let target = addr.wrapping_add(4).wrapping_add(off);
                    write!(f, "B {target:#010X}")
                }
                1 if is_v5 => write!(f, "BLX (suffix) +{:#X}", off11 << 1),
                1 => write!(f, "UND {op:#06X}"),
                2 => {
                    let off = (((off11 as i32) << 21) >> 9) as u32;
                    write!(f, "BL (prefix) {:#X}", off as i32)
                }
                _ => write!(f, "BL (suffix) +{:#X}", off11 << 1),
            }
        }
    }
}
