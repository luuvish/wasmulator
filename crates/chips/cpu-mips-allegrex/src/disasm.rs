// SPDX-License-Identifier: MIT
//! Side-effect-free disassembler for MIPS32 R2, Allegrex custom instructions,
//! COP1 FPU, and COP2 VFPU.

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::{BlockExecutor, BusMips, CpuMips};

/// Canonical MIPS32 GPR ABI register names (`$zero..$ra`).
pub const GPR_NAMES: [&str; 32] = [
    "$zero", "$at", "$v0", "$v1", "$a0", "$a1", "$a2", "$a3", "$t0", "$t1", "$t2", "$t3", "$t4",
    "$t5", "$t6", "$t7", "$s0", "$s1", "$s2", "$s3", "$s4", "$s5", "$s6", "$s7", "$t8", "$t9",
    "$k0", "$k1", "$gp", "$sp", "$fp", "$ra",
];

const FPU_COND_NAMES: [&str; 16] = [
    "f", "un", "eq", "ueq", "olt", "ult", "ole", "ule", "sf", "ngle", "seq", "ngl", "lt", "nge",
    "le", "ngt",
];

const VFPU_COND_NAMES: [&str; 16] = [
    "FL", "EQ", "LT", "LE", "TR", "NE", "GE", "GT", "EZ", "EN", "EI", "ES", "NZ", "NN", "NI", "NS",
];

const VFPU_SIZE_SUFFIX: [&str; 4] = ["s", "p", "t", "q"];

/// Decoded 32-bit Allegrex instruction for disassembly formatting.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// Virtual address of the instruction.
    pub addr: u32,
    /// Raw 32-bit MIPS instruction word.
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
        fmt_mips(f, self.addr, self.raw)
    }
}

/// Disassemble one raw 32-bit Allegrex instruction word at `addr`.
#[inline]
pub const fn disassemble_word(addr: u32, raw: u32) -> DisassembledInstruction {
    DisassembledInstruction { addr, raw }
}

/// Disassemble one instruction at `addr` using side-effect-free [`BusMips::peek32`].
#[inline]
pub fn disassemble_at<B: BusMips>(bus: &B, addr: u32) -> DisassembledInstruction {
    let aligned = addr & !3;
    disassemble_word(aligned, bus.peek32(aligned))
}

/// Disassemble the instruction at `cpu`'s current `PC`.
#[inline]
pub fn disassemble<B: BusMips, E: BlockExecutor>(
    cpu: &CpuMips<E>,
    bus: &B,
) -> DisassembledInstruction {
    disassemble_at(bus, cpu.pc())
}

#[inline]
fn gpr(r: u32) -> &'static str {
    GPR_NAMES[(r & 31) as usize]
}

#[inline]
fn branch_target(addr: u32, raw: u32) -> u32 {
    let off = (((raw & 0xFFFF) as i16) as i32 as u32) << 2;
    addr.wrapping_add(4).wrapping_add(off)
}

fn fmt_vfpu_reg(f: &mut fmt::Formatter<'_>, reg: u32, size: usize) -> fmt::Result {
    let mtx = (reg >> 2) & 7;
    let idx = reg & 3;
    let transpose = (reg & 0x20) != 0;
    match size {
        1 => {
            let row = (reg >> 5) & 3;
            write!(f, "S{mtx}{idx}{row}")
        }
        2 => {
            let off = (reg >> 5) & 2;
            if transpose {
                write!(f, "R{mtx}{off}{idx}.p")
            } else {
                write!(f, "C{mtx}{idx}{off}.p")
            }
        }
        3 => {
            let off = (reg >> 6) & 1;
            if transpose {
                write!(f, "R{mtx}{off}{idx}.t")
            } else {
                write!(f, "C{mtx}{idx}{off}.t")
            }
        }
        _ => {
            if transpose {
                write!(f, "R{mtx}0{idx}.q")
            } else {
                write!(f, "C{mtx}{idx}0.q")
            }
        }
    }
}

fn fmt_vfpu_mtx(f: &mut fmt::Formatter<'_>, reg: u32, size: usize) -> fmt::Result {
    let mtx = (reg >> 2) & 7;
    let idx = reg & 3;
    let transpose = (reg & 0x20) != 0;
    let off = match size {
        2 => (reg >> 5) & 2,
        3 => (reg >> 6) & 1,
        _ => 0,
    };
    let prefix = if transpose { 'E' } else { 'M' };
    let sfx = VFPU_SIZE_SUFFIX[size.saturating_sub(1).min(3)];
    write!(f, "{prefix}{mtx}{idx}{off}.{sfx}")
}

fn fmt_mips(f: &mut fmt::Formatter<'_>, addr: u32, raw: u32) -> fmt::Result {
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
            0x00 => write!(f, "sll {}, {}, {sa}", gpr(rd), gpr(rt)),
            0x01 => {
                let mn = if (rt & 1) == 0 { "movf" } else { "movt" };
                write!(f, "{mn} {}, {}, {}", gpr(rd), gpr(rs), (rt >> 2) & 7)
            }
            0x02 => {
                let mn = if (rs & 1) == 0 { "srl" } else { "rotr" };
                write!(f, "{mn} {}, {}, {sa}", gpr(rd), gpr(rt))
            }
            0x03 => write!(f, "sra {}, {}, {sa}", gpr(rd), gpr(rt)),
            0x04 => write!(f, "sllv {}, {}, {}", gpr(rd), gpr(rt), gpr(rs)),
            0x06 => {
                let mn = if (sa & 1) == 0 { "srlv" } else { "rotrv" };
                write!(f, "{mn} {}, {}, {}", gpr(rd), gpr(rt), gpr(rs))
            }
            0x07 => write!(f, "srav {}, {}, {}", gpr(rd), gpr(rt), gpr(rs)),
            0x08 => write!(f, "jr {}", gpr(rs)),
            0x09 => {
                if rd == 31 {
                    write!(f, "jalr {}", gpr(rs))
                } else {
                    write!(f, "jalr {}, {}", gpr(rd), gpr(rs))
                }
            }
            0x0A => write!(f, "movz {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x0B => write!(f, "movn {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x0C => write!(f, "syscall 0x{:05X}", (raw >> 6) & 0xF_FFFF),
            0x0D => write!(f, "break 0x{:05X}", (raw >> 6) & 0xF_FFFF),
            0x0F => write!(f, "sync"),
            0x10 => write!(f, "mfhi {}", gpr(rd)),
            0x11 => write!(f, "mthi {}", gpr(rs)),
            0x12 => write!(f, "mflo {}", gpr(rd)),
            0x13 => write!(f, "mtlo {}", gpr(rs)),
            0x16 => write!(f, "clz {}, {}", gpr(rd), gpr(rs)),
            0x17 => write!(f, "clo {}, {}", gpr(rd), gpr(rs)),
            0x18 => write!(f, "mult {}, {}", gpr(rs), gpr(rt)),
            0x19 => write!(f, "multu {}, {}", gpr(rs), gpr(rt)),
            0x1A => write!(f, "div {}, {}", gpr(rs), gpr(rt)),
            0x1B => write!(f, "divu {}, {}", gpr(rs), gpr(rt)),
            0x1C => write!(f, "madd {}, {}", gpr(rs), gpr(rt)),
            0x1D => write!(f, "maddu {}, {}", gpr(rs), gpr(rt)),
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
            0x2C => write!(f, "max {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x2D => write!(f, "min {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x2E => write!(f, "msub {}, {}", gpr(rs), gpr(rt)),
            0x2F => write!(f, "msubu {}, {}", gpr(rs), gpr(rt)),
            0x30 => write!(f, "tge {}, {}", gpr(rs), gpr(rt)),
            0x31 => write!(f, "tgeu {}, {}", gpr(rs), gpr(rt)),
            0x32 => write!(f, "tlt {}, {}", gpr(rs), gpr(rt)),
            0x33 => write!(f, "tltu {}, {}", gpr(rs), gpr(rt)),
            0x34 => write!(f, "teq {}, {}", gpr(rs), gpr(rt)),
            0x36 => write!(f, "tne {}, {}", gpr(rs), gpr(rt)),
            _ => write!(f, ".word 0x{raw:08X}"),
        },
        0x01 => {
            let tgt = branch_target(addr, raw);
            match rt {
                0x00 => write!(f, "bltz {}, 0x{tgt:08X}", gpr(rs)),
                0x01 => write!(f, "bgez {}, 0x{tgt:08X}", gpr(rs)),
                0x02 => write!(f, "bltzl {}, 0x{tgt:08X}", gpr(rs)),
                0x03 => write!(f, "bgezl {}, 0x{tgt:08X}", gpr(rs)),
                0x08 => write!(f, "tgei {}, {imm}", gpr(rs)),
                0x09 => write!(f, "tgeiu {}, {imm}", gpr(rs)),
                0x0A => write!(f, "tlti {}, {imm}", gpr(rs)),
                0x0B => write!(f, "tltiu {}, {imm}", gpr(rs)),
                0x0C => write!(f, "teqi {}, {imm}", gpr(rs)),
                0x0E => write!(f, "tnei {}, {imm}", gpr(rs)),
                0x10 => write!(f, "bltzal {}, 0x{tgt:08X}", gpr(rs)),
                0x11 => write!(f, "bgezal {}, 0x{tgt:08X}", gpr(rs)),
                0x12 => write!(f, "bltzall {}, 0x{tgt:08X}", gpr(rs)),
                0x13 => write!(f, "bgezall {}, 0x{tgt:08X}", gpr(rs)),
                _ => write!(f, ".word 0x{raw:08X}"),
            }
        }
        0x02 => {
            let tgt = (addr.wrapping_add(4) & 0xF000_0000) | ((raw & 0x03FF_FFFF) << 2);
            write!(f, "j 0x{tgt:08X}")
        }
        0x03 => {
            let tgt = (addr.wrapping_add(4) & 0xF000_0000) | ((raw & 0x03FF_FFFF) << 2);
            write!(f, "jal 0x{tgt:08X}")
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
        0x10 => match rs {
            0x00 => write!(f, "mfc0 {}, ${rd}, {}", gpr(rt), raw & 7),
            0x04 => write!(f, "mtc0 {}, ${rd}, {}", gpr(rt), raw & 7),
            0x10..=0x1F => match funct {
                0x18 => write!(f, "eret"),
                0x20 => write!(f, "wait"),
                _ => write!(f, ".word 0x{raw:08X}"),
            },
            _ => write!(f, ".word 0x{raw:08X}"),
        },
        0x11 => fmt_cop1(f, addr, raw),
        0x12 => fmt_cop2(f, addr, raw),
        0x14 => write!(
            f,
            "beql {}, {}, 0x{:08X}",
            gpr(rs),
            gpr(rt),
            branch_target(addr, raw)
        ),
        0x15 => write!(
            f,
            "bnel {}, {}, 0x{:08X}",
            gpr(rs),
            gpr(rt),
            branch_target(addr, raw)
        ),
        0x16 => write!(f, "blezl {}, 0x{:08X}", gpr(rs), branch_target(addr, raw)),
        0x17 => write!(f, "bgtzl {}, 0x{:08X}", gpr(rs), branch_target(addr, raw)),
        0x18 => fmt_vfpu0(f, raw),
        0x19 => fmt_vfpu1(f, raw),
        0x1B => fmt_vfpu3(f, raw),
        0x1C => match funct {
            0x00 => write!(f, "madd {}, {}", gpr(rs), gpr(rt)),
            0x01 => write!(f, "maddu {}, {}", gpr(rs), gpr(rt)),
            0x02 => write!(f, "mul {}, {}, {}", gpr(rd), gpr(rs), gpr(rt)),
            0x04 => write!(f, "msub {}, {}", gpr(rs), gpr(rt)),
            0x05 => write!(f, "msubu {}, {}", gpr(rs), gpr(rt)),
            0x20 => write!(f, "clz {}, {}", gpr(rd), gpr(rs)),
            0x21 => write!(f, "clo {}, {}", gpr(rd), gpr(rs)),
            0x24 => write!(f, "mfic {}", gpr(rt)),
            0x26 => write!(f, "mtic {}", gpr(rt)),
            _ => write!(f, ".word 0x{raw:08X}"),
        },
        0x1F => match funct {
            0x00 => write!(f, "ext {}, {}, {sa}, {}", gpr(rt), gpr(rs), rd + 1),
            0x04 => write!(
                f,
                "ins {}, {}, {sa}, {}",
                gpr(rt),
                gpr(rs),
                rd.saturating_sub(sa) + 1
            ),
            0x20 => match sa {
                0x02 => write!(f, "wsbh {}, {}", gpr(rd), gpr(rt)),
                0x03 => write!(f, "wsbw {}, {}", gpr(rd), gpr(rt)),
                0x10 => write!(f, "seb {}, {}", gpr(rd), gpr(rt)),
                0x14 => write!(f, "bitrev {}, {}", gpr(rd), gpr(rt)),
                0x18 => write!(f, "seh {}, {}", gpr(rd), gpr(rt)),
                _ => write!(f, ".word 0x{raw:08X}"),
            },
            0x3B => write!(f, "rdhwr {}, ${rd}", gpr(rt)),
            _ => write!(f, ".word 0x{raw:08X}"),
        },
        0x20 => write!(f, "lb {}, {imm}({})", gpr(rt), gpr(rs)),
        0x21 => write!(f, "lh {}, {imm}({})", gpr(rt), gpr(rs)),
        0x22 => write!(f, "lwl {}, {imm}({})", gpr(rt), gpr(rs)),
        0x23 => write!(f, "lw {}, {imm}({})", gpr(rt), gpr(rs)),
        0x24 => write!(f, "lbu {}, {imm}({})", gpr(rt), gpr(rs)),
        0x25 => write!(f, "lhu {}, {imm}({})", gpr(rt), gpr(rs)),
        0x26 => write!(f, "lwr {}, {imm}({})", gpr(rt), gpr(rs)),
        0x28 => write!(f, "sb {}, {imm}({})", gpr(rt), gpr(rs)),
        0x29 => write!(f, "sh {}, {imm}({})", gpr(rt), gpr(rs)),
        0x2A => write!(f, "swl {}, {imm}({})", gpr(rt), gpr(rs)),
        0x2B => write!(f, "sw {}, {imm}({})", gpr(rt), gpr(rs)),
        0x2E => write!(f, "swr {}, {imm}({})", gpr(rt), gpr(rs)),
        0x2F => write!(f, "cache 0x{rt:02X}, {imm}({})", gpr(rs)),
        0x30 => write!(f, "ll {}, {imm}({})", gpr(rt), gpr(rs)),
        0x31 => write!(f, "lwc1 $f{rt}, {imm}({})", gpr(rs)),
        0x32 => {
            let vt = ((raw & 3) << 5) | rt;
            let off = (raw & 0xFFFC) as i16;
            write!(f, "lv.s ")?;
            fmt_vfpu_reg(f, vt, 1)?;
            write!(f, ", {off}({})", gpr(rs))
        }
        0x34 => fmt_vfpu4(f, raw),
        0x35 => {
            let vt = ((raw & 1) << 5) | rt;
            let off = (raw & 0xFFFC) as i16;
            let mn = if (raw & 2) == 0 { "lvl.q" } else { "lvr.q" };
            write!(f, "{mn} ")?;
            fmt_vfpu_reg(f, vt, 4)?;
            write!(f, ", {off}({})", gpr(rs))
        }
        0x36 => {
            let vt = ((raw & 1) << 5) | rt;
            let off = (raw & 0xFFFC) as i16;
            write!(f, "lv.q ")?;
            fmt_vfpu_reg(f, vt, 4)?;
            write!(f, ", {off}({})", gpr(rs))
        }
        0x37 => fmt_vfpu5(f, raw),
        0x38 => write!(f, "sc {}, {imm}({})", gpr(rt), gpr(rs)),
        0x39 => write!(f, "swc1 $f{rt}, {imm}({})", gpr(rs)),
        0x3A => {
            let vt = ((raw & 3) << 5) | rt;
            let off = (raw & 0xFFFC) as i16;
            write!(f, "sv.s ")?;
            fmt_vfpu_reg(f, vt, 1)?;
            write!(f, ", {off}({})", gpr(rs))
        }
        0x3C => fmt_vfpu6(f, raw),
        0x3D => {
            let vt = ((raw & 1) << 5) | rt;
            let off = (raw & 0xFFFC) as i16;
            let mn = if (raw & 2) == 0 { "svl.q" } else { "svr.q" };
            write!(f, "{mn} ")?;
            fmt_vfpu_reg(f, vt, 4)?;
            write!(f, ", {off}({})", gpr(rs))
        }
        0x3E => {
            let vt = ((raw & 1) << 5) | rt;
            let off = (raw & 0xFFFC) as i16;
            write!(f, "sv.q ")?;
            fmt_vfpu_reg(f, vt, 4)?;
            write!(f, ", {off}({})", gpr(rs))
        }
        0x3F => match raw {
            0xFFFF_0000 => write!(f, "vnop"),
            0xFFFF_0320 => write!(f, "vsync"),
            0xFFFF_040D => write!(f, "vflush"),
            _ => write!(f, "vsync 0x{:04X}", raw & 0xFFFF),
        },
        _ => write!(f, ".word 0x{raw:08X}"),
    }
}

fn fmt_cop1(f: &mut fmt::Formatter<'_>, addr: u32, raw: u32) -> fmt::Result {
    let rs = (raw >> 21) & 0x1F;
    let ft = (raw >> 16) & 0x1F;
    let fs = (raw >> 11) & 0x1F;
    let fd = (raw >> 6) & 0x1F;
    let funct = raw & 0x3F;

    match rs {
        0x00 => write!(f, "mfc1 {}, $f{fs}", gpr(ft)),
        0x02 => write!(f, "cfc1 {}, $fcr{fs}", gpr(ft)),
        0x04 => write!(f, "mtc1 {}, $f{fs}", gpr(ft)),
        0x06 => write!(f, "ctc1 {}, $fcr{fs}", gpr(ft)),
        0x08 => {
            let mn = match ft & 3 {
                0 => "bc1f",
                1 => "bc1t",
                2 => "bc1fl",
                _ => "bc1tl",
            };
            write!(f, "{mn} 0x{:08X}", branch_target(addr, raw))
        }
        0x10 => match funct {
            0x00 => write!(f, "add.s $f{fd}, $f{fs}, $f{ft}"),
            0x01 => write!(f, "sub.s $f{fd}, $f{fs}, $f{ft}"),
            0x02 => write!(f, "mul.s $f{fd}, $f{fs}, $f{ft}"),
            0x03 => write!(f, "div.s $f{fd}, $f{fs}, $f{ft}"),
            0x04 => write!(f, "sqrt.s $f{fd}, $f{fs}"),
            0x05 => write!(f, "abs.s $f{fd}, $f{fs}"),
            0x06 => write!(f, "mov.s $f{fd}, $f{fs}"),
            0x07 => write!(f, "neg.s $f{fd}, $f{fs}"),
            0x0C => write!(f, "round.w.s $f{fd}, $f{fs}"),
            0x0D => write!(f, "trunc.w.s $f{fd}, $f{fs}"),
            0x0E => write!(f, "ceil.w.s $f{fd}, $f{fs}"),
            0x0F => write!(f, "floor.w.s $f{fd}, $f{fs}"),
            0x11 => {
                let mn = if (ft & 1) == 0 { "movf.s" } else { "movt.s" };
                write!(f, "{mn} $f{fd}, $f{fs}, {}", (ft >> 2) & 7)
            }
            0x12 => write!(f, "movz.s $f{fd}, $f{fs}, {}", gpr(ft)),
            0x13 => write!(f, "movn.s $f{fd}, $f{fs}, {}", gpr(ft)),
            0x24 => write!(f, "cvt.w.s $f{fd}, $f{fs}"),
            0x30..=0x3F => write!(
                f,
                "c.{}.s $f{fs}, $f{ft}",
                FPU_COND_NAMES[(funct & 15) as usize]
            ),
            _ => write!(f, ".word 0x{raw:08X}"),
        },
        0x14 if funct == 0x20 => write!(f, "cvt.s.w $f{fd}, $f{fs}"),
        _ => write!(f, ".word 0x{raw:08X}"),
    }
}

fn fmt_cop2(f: &mut fmt::Formatter<'_>, addr: u32, raw: u32) -> fmt::Result {
    let rs = (raw >> 21) & 0x1F;
    let rt = (raw >> 16) & 0x1F;
    match rs {
        0x03 => {
            if (raw & 0x80) == 0 {
                write!(f, "mfv {}, ", gpr(rt))?;
                fmt_vfpu_reg(f, raw & 0x7F, 1)
            } else {
                write!(f, "mfvc {}, vcr[{}]", gpr(rt), raw & 0x7F)
            }
        }
        0x07 => {
            if (raw & 0x80) == 0 {
                write!(f, "mtv {}, ", gpr(rt))?;
                fmt_vfpu_reg(f, raw & 0x7F, 1)
            } else {
                write!(f, "mtvc {}, vcr[{}]", gpr(rt), raw & 0x7F)
            }
        }
        0x08 => {
            let imm3 = (rt >> 2) & 7;
            let mn = match rt & 3 {
                0 => "bvf",
                1 => "bvt",
                2 => "bvfl",
                _ => "bvtl",
            };
            write!(f, "{mn} {imm3}, 0x{:08X}", branch_target(addr, raw))
        }
        _ => write!(f, ".word 0x{raw:08X}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn fmt_vfpu_3op(
    f: &mut fmt::Formatter<'_>,
    mn: &str,
    vd: u32,
    vs: u32,
    vt: u32,
    d_sz: usize,
    s_sz: usize,
    t_sz: usize,
    sfx_sz: usize,
) -> fmt::Result {
    write!(f, "{mn}.{} ", VFPU_SIZE_SUFFIX[sfx_sz - 1])?;
    fmt_vfpu_reg(f, vd, d_sz)?;
    write!(f, ", ")?;
    fmt_vfpu_reg(f, vs, s_sz)?;
    write!(f, ", ")?;
    fmt_vfpu_reg(f, vt, t_sz)
}

fn fmt_vfpu0(f: &mut fmt::Formatter<'_>, raw: u32) -> fmt::Result {
    let sub = (raw >> 23) & 7;
    let sz = crate::vfpu::VfpuState::decode_size(raw);
    let vd = raw & 0x7F;
    let vs = (raw >> 8) & 0x7F;
    let vt = (raw >> 16) & 0x7F;
    let mn = match sub {
        0 => "vadd",
        1 => "vsub",
        2 => "vsbn",
        7 => "vdiv",
        _ => return write!(f, ".word 0x{raw:08X}"),
    };
    fmt_vfpu_3op(f, mn, vd, vs, vt, sz, sz, sz, sz)
}

fn fmt_vfpu1(f: &mut fmt::Formatter<'_>, raw: u32) -> fmt::Result {
    let sub = (raw >> 23) & 7;
    let sz = crate::vfpu::VfpuState::decode_size(raw);
    let vd = raw & 0x7F;
    let vs = (raw >> 8) & 0x7F;
    let vt = (raw >> 16) & 0x7F;
    match sub {
        0 => fmt_vfpu_3op(f, "vmul", vd, vs, vt, sz, sz, sz, sz),
        1 => fmt_vfpu_3op(f, "vdot", vd, vs, vt, 1, sz, sz, sz),
        2 => fmt_vfpu_3op(f, "vscl", vd, vs, vt, sz, sz, 1, sz),
        4 => fmt_vfpu_3op(f, "vhdp", vd, vs, vt, 1, sz, sz, sz),
        5 => fmt_vfpu_3op(f, "vcrs", vd, vs, vt, 3, 3, 3, 3),
        6 => fmt_vfpu_3op(f, "vdet", vd, vs, vt, 1, 2, 2, 2),
        _ => write!(f, ".word 0x{raw:08X}"),
    }
}

fn fmt_vfpu3(f: &mut fmt::Formatter<'_>, raw: u32) -> fmt::Result {
    let sub = (raw >> 23) & 7;
    let sz = crate::vfpu::VfpuState::decode_size(raw);
    let vd = raw & 0x7F;
    let vs = (raw >> 8) & 0x7F;
    let vt = (raw >> 16) & 0x7F;
    match sub {
        0 => {
            let cond = VFPU_COND_NAMES[(raw & 15) as usize];
            write!(f, "vcmp.{} {cond}, ", VFPU_SIZE_SUFFIX[sz - 1])?;
            fmt_vfpu_reg(f, vs, sz)?;
            write!(f, ", ")?;
            fmt_vfpu_reg(f, vt, sz)
        }
        2 => fmt_vfpu_3op(f, "vmin", vd, vs, vt, sz, sz, sz, sz),
        3 => fmt_vfpu_3op(f, "vmax", vd, vs, vt, sz, sz, sz, sz),
        5 => fmt_vfpu_3op(f, "vscmp", vd, vs, vt, sz, sz, sz, sz),
        6 => fmt_vfpu_3op(f, "vsge", vd, vs, vt, sz, sz, sz, sz),
        7 => fmt_vfpu_3op(f, "vslt", vd, vs, vt, sz, sz, sz, sz),
        _ => write!(f, ".word 0x{raw:08X}"),
    }
}

fn fmt_vfpu4(f: &mut fmt::Formatter<'_>, raw: u32) -> fmt::Result {
    let rs = (raw >> 21) & 0x1F;
    let rt = (raw >> 16) & 0x1F;
    let sz = crate::vfpu::VfpuState::decode_size(raw);
    let sfx = VFPU_SIZE_SUFFIX[sz - 1];
    let vd = raw & 0x7F;
    let vs = (raw >> 8) & 0x7F;

    match rs {
        0x00 => {
            let mn = match rt {
                0x00 => "vmov",
                0x01 => "vabs",
                0x02 => "vneg",
                0x03 => {
                    write!(f, "vidt.{sfx} ")?;
                    return fmt_vfpu_reg(f, vd, sz);
                }
                0x04 => "vsat0",
                0x05 => "vsat1",
                0x06 => {
                    write!(f, "vzero.{sfx} ")?;
                    return fmt_vfpu_reg(f, vd, sz);
                }
                0x07 => {
                    write!(f, "vone.{sfx} ")?;
                    return fmt_vfpu_reg(f, vd, sz);
                }
                0x10 => "vrcp",
                0x11 => "vrsq",
                0x12 => "vsin",
                0x13 => "vcos",
                0x14 => "vexp2",
                0x15 => "vlog2",
                0x16 => "vsqrt",
                0x17 => "vasin",
                0x18 => "vnrcp",
                0x1A => "vnsin",
                0x1C => "vrexp2",
                _ => return write!(f, ".word 0x{raw:08X}"),
            };
            write!(f, "{mn}.{sfx} ")?;
            fmt_vfpu_reg(f, vd, sz)?;
            write!(f, ", ")?;
            fmt_vfpu_reg(f, vs, sz)
        }
        0x01 => match rt {
            0x00 => {
                write!(f, "vrnds.s ")?;
                fmt_vfpu_reg(f, vs, 1)
            }
            0x01..=0x03 => {
                let mn = match rt {
                    0x01 => "vrndi",
                    0x02 => "vrndf1",
                    _ => "vrndf2",
                };
                write!(f, "{mn}.{sfx} ")?;
                fmt_vfpu_reg(f, vd, sz)
            }
            _ => write!(f, ".word 0x{raw:08X}"),
        },
        0x02 => {
            let (mn, d_sz) = match rt {
                0x02 => ("vbfy1", sz),
                0x03 => ("vbfy2", sz),
                0x04 => ("vocp", sz),
                0x05 => ("vsocp", (sz * 2).min(4)),
                0x06 => ("vfad", 1),
                0x07 => ("vavg", 1),
                0x08 => ("vsrt1", 4),
                0x09 => ("vsrt2", 4),
                0x0A => ("vsrt3", 4),
                0x0B => ("vsrt4", 4),
                0x0C => ("vsgn", sz),
                0x10 => {
                    write!(f, "vmfvc ")?;
                    fmt_vfpu_reg(f, vd, 1)?;
                    return write!(f, ", vcr[{}]", (raw >> 8) & 0x7F);
                }
                0x11 => {
                    write!(f, "vmtvc vcr[{}], ", raw & 0x7F)?;
                    return fmt_vfpu_reg(f, vs, 1);
                }
                _ => return write!(f, ".word 0x{raw:08X}"),
            };
            write!(f, "{mn}.{sfx} ")?;
            fmt_vfpu_reg(f, vd, d_sz)?;
            write!(f, ", ")?;
            fmt_vfpu_reg(f, vs, sz)
        }
        0x03 => {
            write!(f, "vcst.{sfx} ")?;
            fmt_vfpu_reg(f, vd, sz)?;
            write!(f, ", {rt}")
        }
        0x10..=0x14 => {
            let mn = match rs {
                0x10 => "vf2in",
                0x11 => "vf2iz",
                0x12 => "vf2iu",
                0x13 => "vf2id",
                _ => "vi2f",
            };
            write!(f, "{mn}.{sfx} ")?;
            fmt_vfpu_reg(f, vd, sz)?;
            write!(f, ", ")?;
            fmt_vfpu_reg(f, vs, sz)?;
            write!(f, ", {rt}")
        }
        0x15 => {
            let mn = if ((raw >> 19) & 1) == 0 {
                "vcmovt"
            } else {
                "vcmovf"
            };
            let imm3 = (raw >> 16) & 7;
            write!(f, "{mn}.{sfx} ")?;
            fmt_vfpu_reg(f, vd, sz)?;
            write!(f, ", ")?;
            fmt_vfpu_reg(f, vs, sz)?;
            write!(f, ", {imm3}")
        }
        _ => write!(f, ".word 0x{raw:08X}"),
    }
}

fn fmt_vfpu5(f: &mut fmt::Formatter<'_>, raw: u32) -> fmt::Result {
    match (raw >> 24) & 3 {
        0 => write!(f, "vpfxs 0x{:05X}", raw & 0xF_FFFF),
        1 => write!(f, "vpfxt 0x{:05X}", raw & 0xF_FFFF),
        2 => write!(f, "vpfxd 0x{:03X}", raw & 0xFFF),
        _ => {
            let vt = (raw >> 16) & 0x7F;
            let imm16 = (raw & 0xFFFF) as u16;
            if ((raw >> 23) & 1) == 0 {
                write!(f, "viim.s ")?;
                fmt_vfpu_reg(f, vt, 1)?;
                write!(f, ", {}", imm16 as i16)
            } else {
                write!(f, "vfim.s ")?;
                fmt_vfpu_reg(f, vt, 1)?;
                write!(f, ", 0x{imm16:04X}")
            }
        }
    }
}

fn fmt_vfpu6(f: &mut fmt::Formatter<'_>, raw: u32) -> fmt::Result {
    let sub = (raw >> 23) & 7;
    let sz = crate::vfpu::VfpuState::decode_size(raw);
    let sfx = VFPU_SIZE_SUFFIX[sz - 1];
    let vd = raw & 0x7F;
    let vs = (raw >> 8) & 0x7F;
    let vt = (raw >> 16) & 0x7F;

    match sub {
        0 => {
            // `vmmul` hardware quirk inverts bit 5 on `vs`.
            write!(f, "vmmul.{sfx} ")?;
            fmt_vfpu_mtx(f, vd, sz)?;
            write!(f, ", ")?;
            fmt_vfpu_mtx(f, vs ^ 0x20, sz)?;
            write!(f, ", ")?;
            fmt_vfpu_mtx(f, vt, sz)
        }
        1..=3 => {
            let dim = (sub + 1) as usize;
            let is_hom = sz < dim;
            let mn = match (dim, is_hom) {
                (2, true) => "vhtfm2.p",
                (2, false) => "vtfm2.p",
                (3, true) => "vhtfm3.t",
                (3, false) => "vtfm3.t",
                (4, true) => "vhtfm4.q",
                _ => "vtfm4.q",
            };
            write!(f, "{mn} ")?;
            fmt_vfpu_reg(f, vd, dim)?;
            write!(f, ", ")?;
            fmt_vfpu_mtx(f, vs, dim)?;
            write!(f, ", ")?;
            fmt_vfpu_reg(f, vt, sz)
        }
        4 => {
            write!(f, "vmscl.{sfx} ")?;
            fmt_vfpu_mtx(f, vd, sz)?;
            write!(f, ", ")?;
            fmt_vfpu_mtx(f, vs, sz)?;
            write!(f, ", ")?;
            fmt_vfpu_reg(f, vt, 1)
        }
        5 => {
            if sz == 3 {
                fmt_vfpu_3op(f, "vcrsp", vd, vs, vt, 3, 3, 3, 3)
            } else {
                fmt_vfpu_3op(f, "vqmul", vd, vs, vt, 4, 4, 4, 4)
            }
        }
        7 => {
            let op_hi = (raw >> 21) & 3;
            if op_hi == 0 {
                match vt & 0x1F {
                    0x00 => {
                        write!(f, "vmmov.{sfx} ")?;
                        fmt_vfpu_mtx(f, vd, sz)?;
                        write!(f, ", ")?;
                        fmt_vfpu_mtx(f, vs, sz)
                    }
                    0x03 => {
                        write!(f, "vmidt.{sfx} ")?;
                        fmt_vfpu_mtx(f, vd, sz)
                    }
                    0x06 => {
                        write!(f, "vmzero.{sfx} ")?;
                        fmt_vfpu_mtx(f, vd, sz)
                    }
                    0x07 => {
                        write!(f, "vmone.{sfx} ")?;
                        fmt_vfpu_mtx(f, vd, sz)
                    }
                    _ => write!(f, ".word 0x{raw:08X}"),
                }
            } else if op_hi == 1 {
                let imm5 = (raw >> 16) & 0x1F;
                write!(f, "vrot.{sfx} ")?;
                fmt_vfpu_reg(f, vd, sz)?;
                write!(f, ", ")?;
                fmt_vfpu_reg(f, vs, 1)?;
                write!(f, ", 0x{imm5:02X}")
            } else {
                write!(f, ".word 0x{raw:08X}")
            }
        }
        _ => write!(f, ".word 0x{raw:08X}"),
    }
}
