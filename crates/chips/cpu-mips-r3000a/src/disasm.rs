// SPDX-License-Identifier: MIT
//! Side-effect-free MIPS I R3000A + COP0 + COP2 (GTE) disassembler for TUI and GDB.

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::{BlockExecutor, BusR3000a, CpuR3000a};

/// Canonical MIPS I GPR ABI register names (`$zero..$ra`).
pub const GPR_NAMES: [&str; 32] = [
    "$zero", "$at", "$v0", "$v1", "$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3", "$t4",
    "$t5", "$t6", "$t7", "$s0", "$s1", "$s2", "$s3", "$s4", "$s5", "$s6", "$s7", "$t8", "$t9",
    "$k0", "$k1", "$gp", "$sp", "$fp", "$ra",
];

/// PS1 R3000A COP0 register names (`0..31`).
pub const COP0_REG_NAMES: [&str; 32] = [
    "$cop0_0",
    "$cop0_1",
    "$cop0_2",
    "$bpc",
    "$cop0_4",
    "$bda",
    "$jumpdest",
    "$dcic",
    "$badvaddr",
    "$bdam",
    "$cop0_10",
    "$bpcm",
    "$sr",
    "$cause",
    "$epc",
    "$prid",
    "$cop0_16",
    "$cop0_17",
    "$cop0_18",
    "$cop0_19",
    "$cop0_20",
    "$cop0_21",
    "$cop0_22",
    "$cop0_23",
    "$cop0_24",
    "$cop0_25",
    "$cop0_26",
    "$cop0_27",
    "$cop0_28",
    "$cop0_29",
    "$cop0_30",
    "$cop0_31",
];

/// PS1 COP2 GTE data register names (`0..31`).
pub const GTE_DATA_REG_NAMES: [&str; 32] = [
    "vxy0", "vz0", "vxy1", "vz1", "vxy2", "vz2", "rgbc", "otz", "ir0", "ir1", "ir2", "ir3", "sxy0",
    "sxy1", "sxy2", "sxyp", "sz0", "sz1", "sz2", "sz3", "rgb0", "rgb1", "rgb2", "res1", "mac0",
    "mac1", "mac2", "mac3", "irgb", "orgb", "lzcs", "lzcr",
];

/// PS1 COP2 GTE control register names (`0..31`).
pub const GTE_CTRL_REG_NAMES: [&str; 32] = [
    "rt11rt12", "rt13rt21", "rt22rt23", "rt31rt32", "rt33", "trx", "try", "trz", "l11l12",
    "l13l21", "l22l23", "l31l32", "l33", "rbk", "gbk", "bbk", "lr1lr2", "lr3lg1", "lg2lg3",
    "lb1lb2", "lb3", "rfc", "gfc", "bfc", "ofx", "ofy", "h", "dqa", "dqb", "zsf3", "zsf4", "flag",
];

/// Decoded 32-bit R3000A instruction ready for display formatting.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// Virtual address of the instruction.
    pub addr: u32,
    /// Raw 32-bit MIPS I instruction word.
    pub raw: u32,
}

impl DisassembledInstruction {
    /// Format this instruction into an owned `String` (e.g. `"addiu $v0, $a0, 4"`).
    #[cfg(feature = "alloc")]
    pub fn format_text(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for DisassembledInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_r3000a(f, self.addr, self.raw)
    }
}

/// Disassemble one raw 32-bit R3000A instruction word at `addr`.
#[inline]
pub const fn disassemble_word(addr: u32, raw: u32) -> DisassembledInstruction {
    DisassembledInstruction { addr, raw }
}

/// Disassemble one instruction at `addr` using side-effect-free [`BusR3000a::peek32`].
#[inline]
pub fn disassemble_at<B: BusR3000a>(bus: &B, addr: u32) -> DisassembledInstruction {
    let aligned = addr & !3;
    disassemble_word(aligned, bus.peek32(aligned))
}

/// Disassemble the instruction at `cpu`'s current `PC` (honoring hardware I-Cache).
#[inline]
pub fn disassemble<B: BusR3000a, E: BlockExecutor>(
    cpu: &CpuR3000a<E>,
    bus: &B,
) -> DisassembledInstruction {
    let aligned = cpu.pc() & !3;
    disassemble_word(aligned, cpu.state().peek_insn(bus, aligned))
}

#[inline]
fn gpr(r: u32) -> &'static str {
    GPR_NAMES[(r & 31) as usize]
}

#[inline]
fn cop0_reg(r: u32) -> &'static str {
    COP0_REG_NAMES[(r & 31) as usize]
}

#[inline]
fn gte_data(r: u32) -> &'static str {
    GTE_DATA_REG_NAMES[(r & 31) as usize]
}

#[inline]
fn gte_ctrl(r: u32) -> &'static str {
    GTE_CTRL_REG_NAMES[(r & 31) as usize]
}

#[inline]
fn branch_target(addr: u32, raw: u32) -> u32 {
    let off = (i32::from((raw & 0xFFFF) as i16) as u32).wrapping_shl(2);
    addr.wrapping_add(4).wrapping_add(off)
}

#[inline]
fn fmt_signed_offset(f: &mut fmt::Formatter<'_>, imm: i16, rs: u32) -> fmt::Result {
    if imm < 0 {
        write!(f, "-0x{:X}({})", imm.unsigned_abs(), gpr(rs))
    } else {
        write!(f, "0x{:X}({})", imm as u16, gpr(rs))
    }
}

fn fmt_gte_cmd(f: &mut fmt::Formatter<'_>, raw: u32) -> fmt::Result {
    let funct = raw & 0x3F;
    let sf = (raw >> 19) & 1;
    let lm = (raw >> 10) & 1;
    let name = match funct {
        0x01 => "rtps",
        0x06 => "nclip",
        0x0C => "op",
        0x10 => "dpcs",
        0x11 => "intpl",
        0x12 => {
            let mx = match (raw >> 17) & 3 {
                0 => "rt",
                1 => "llm",
                2 => "lcm",
                _ => "res",
            };
            let mv = match (raw >> 15) & 3 {
                0 => "v0",
                1 => "v1",
                2 => "v2",
                _ => "ir",
            };
            let cv = match (raw >> 13) & 3 {
                0 => "tr",
                1 => "bk",
                2 => "fc",
                _ => "none",
            };
            return write!(f, "mvmva {mx}, {mv}, {cv} (sf={sf}, lm={lm})");
        }
        0x13 => "ncds",
        0x14 => "cdp",
        0x16 => "ncdt",
        0x1A | 0x29 => "dcpl",
        0x1B => "nccs",
        0x1C => "cc",
        0x1E => "ncs",
        0x20 => "nct",
        0x28 => "sqr",
        0x2A => "dpct",
        0x2D => "avsz3",
        0x2E => "avsz4",
        0x30 => "rtpt",
        0x3D => "gpf",
        0x3E => "gpl",
        0x3F => "ncct",
        _ => return write!(f, "cop2 0x{:07X}", raw & 0x01FF_FFFF),
    };
    write!(f, "{name} (sf={sf}, lm={lm})")
}

fn fmt_r3000a(f: &mut fmt::Formatter<'_>, addr: u32, raw: u32) -> fmt::Result {
    if raw == 0 {
        return write!(f, "nop");
    }

    let op = (raw >> 26) & 0x3F;
    let rs = (raw >> 21) & 0x1F;
    let rt = (raw >> 16) & 0x1F;
    let rd = (raw >> 11) & 0x1F;
    let sa = (raw >> 6) & 0x1F;
    let funct = raw & 0x3F;
    let imm = (raw & 0xFFFF) as i16;
    let uimm = raw & 0xFFFF;

    match op {
        0x00 => match funct {
            0x00 => {
                if rd == 0 {
                    write!(f, "nop")
                } else {
                    write!(f, "sll {}, {}, {sa}", gpr(rd), gpr(rt))
                }
            }
            0x02 => write!(f, "srl {}, {}, {sa}", gpr(rd), gpr(rt)),
            0x03 => write!(f, "sra {}, {}, {sa}", gpr(rd), gpr(rt)),
            0x04 => write!(f, "sllv {}, {}, {}", gpr(rd), gpr(rt), gpr(rs)),
            0x06 => write!(f, "srlv {}, {}, {}", gpr(rd), gpr(rt), gpr(rs)),
            0x07 => write!(f, "srav {}, {}, {}", gpr(rd), gpr(rt), gpr(rs)),
            0x08 => write!(f, "jr {}", gpr(rs)),
            0x09 => {
                if rd == 31 {
                    write!(f, "jalr {}", gpr(rs))
                } else {
                    write!(f, "jalr {}, {}", gpr(rd), gpr(rs))
                }
            }
            0x0C => write!(f, "syscall 0x{:05X}", (raw >> 6) & 0xF_FFFF),
            0x0D => write!(f, "break 0x{:05X}", (raw >> 6) & 0xF_FFFF),
            0x10 => write!(f, "mfhi {}", gpr(rd)),
            0x11 => write!(f, "mthi {}", gpr(rs)),
            0x12 => write!(f, "mflo {}", gpr(rd)),
            0x13 => write!(f, "mtlo {}", gpr(rs)),
            0x18 => write!(f, "mult {}, {}", gpr(rs), gpr(rt)),
            0x19 => write!(f, "multu {}, {}", gpr(rs), gpr(rt)),
            0x1A => write!(f, "div {}, {}", gpr(rs), gpr(rt)),
            0x1B => write!(f, "divu {}, {}", gpr(rs), gpr(rt)),
            0x20 => write!(f, "add {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x21 => write!(f, "addu {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x22 => write!(f, "sub {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x23 => write!(f, "subu {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x24 => write!(f, "and {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x25 => write!(f, "or {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x26 => write!(f, "xor {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x27 => write!(f, "nor {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x2A => write!(f, "slt {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x2B => write!(f, "sltu {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            _ => write!(f, ".word 0x{raw:08X}"),
        },
        0x01 => {
            let bgez = (rt & 1) != 0;
            let link = (rt & 0x1E) == 0x10;
            let mn = match (bgez, link) {
                (false, false) => "bltz",
                (true, false) => "bgez",
                (false, true) => "bltzal",
                (true, true) => "bgezal",
            };
            write!(f, "{mn} {}, 0x{:08X}", gpr(rs), branch_target(addr, raw))
        }
        0x02 => {
            let target = (addr.wrapping_add(4) & 0xF000_0000) | ((raw & 0x03FF_FFFF) << 2);
            write!(f, "j 0x{target:08X}")
        }
        0x03 => {
            let target = (addr.wrapping_add(4) & 0xF000_0000) | ((raw & 0x03FF_FFFF) << 2);
            write!(f, "jal 0x{target:08X}")
        }
        0x04 => write!(
            f,
            "beq {}, {}, 0x{:08X}",
            gpr(rs),
            gpr(rt),
            branch_target(addr, raw)
        ),
        0x05 => write!(
            f,
            "bne {}, {}, 0x{:08X}",
            gpr(rs),
            gpr(rt),
            branch_target(addr, raw)
        ),
        0x06 => write!(f, "blez {}, 0x{:08X}", gpr(rs), branch_target(addr, raw)),
        0x07 => write!(f, "bgtz {}, 0x{:08X}", gpr(rs), branch_target(addr, raw)),
        0x08 => write!(f, "addi {}, {}, {imm}", gpr(rt), gpr(rs)),
        0x09 => write!(f, "addiu {}, {}, {imm}", gpr(rt), gpr(rs)),
        0x0A => write!(f, "slti {}, {}, {imm}", gpr(rt), gpr(rs)),
        0x0B => write!(f, "sltiu {}, {}, {imm}", gpr(rt), gpr(rs)),
        0x0C => write!(f, "andi {}, {}, 0x{uimm:04X}", gpr(rt), gpr(rs)),
        0x0D => write!(f, "ori {}, {}, 0x{uimm:04X}", gpr(rt), gpr(rs)),
        0x0E => write!(f, "xori {}, {}, 0x{uimm:04X}", gpr(rt), gpr(rs)),
        0x0F => write!(f, "lui {}, 0x{uimm:04X}", gpr(rt)),
        0x10 => {
            if (rs & 0x10) != 0 && funct == 0x10 {
                write!(f, "rfe")
            } else {
                match rs {
                    0x00 => write!(f, "mfc0 {}, {}", gpr(rt), cop0_reg(rd)),
                    0x04 => write!(f, "mtc0 {}, {}", gpr(rt), cop0_reg(rd)),
                    _ => write!(f, ".word 0x{raw:08X}"),
                }
            }
        }
        0x12 => {
            if (rs & 0x10) != 0 {
                fmt_gte_cmd(f, raw)
            } else {
                match rs {
                    0x00 => write!(f, "mfc2 {}, {}", gpr(rt), gte_data(rd)),
                    0x02 => write!(f, "cfc2 {}, {}", gpr(rt), gte_ctrl(rd)),
                    0x04 => write!(f, "mtc2 {}, {}", gpr(rt), gte_data(rd)),
                    0x06 => write!(f, "ctc2 {}, {}", gpr(rt), gte_ctrl(rd)),
                    _ => write!(f, ".word 0x{raw:08X}"),
                }
            }
        }
        0x20 => {
            write!(f, "lb {}, ", gpr(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x21 => {
            write!(f, "lh {}, ", gpr(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x22 => {
            write!(f, "lwl {}, ", gpr(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x23 => {
            write!(f, "lw {}, ", gpr(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x24 => {
            write!(f, "lbu {}, ", gpr(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x25 => {
            write!(f, "lhu {}, ", gpr(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x26 => {
            write!(f, "lwr {}, ", gpr(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x28 => {
            write!(f, "sb {}, ", gpr(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x29 => {
            write!(f, "sh {}, ", gpr(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x2A => {
            write!(f, "swl {}, ", gpr(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x2B => {
            write!(f, "sw {}, ", gpr(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x2E => {
            write!(f, "swr {}, ", gpr(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x32 => {
            write!(f, "lwc2 {}, ", gte_data(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        0x3A => {
            write!(f, "swc2 {}, ", gte_data(rt))?;
            fmt_signed_offset(f, imm, rs)
        }
        _ => write!(f, ".word 0x{raw:08X}"),
    }
}
