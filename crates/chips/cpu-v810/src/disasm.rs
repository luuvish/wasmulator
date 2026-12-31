// SPDX-License-Identifier: MIT
//! Side-effect-free NEC V810 (NVC) disassembler for TUI, `DebugInspector`, and tracing.

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::cache::BlockExecutor;
use crate::ir::{bs_subop, decode_v810, is_32bit_opcode, DecodedOp, OpKind};
use crate::{CpuV810, V810Bus};

/// Canonical NEC V810 GPR names (`r0..r31`).
pub const GPR_NAMES: [&str; 32] = [
    "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "r13", "r14",
    "r15", "r16", "r17", "r18", "r19", "r20", "r21", "r22", "r23", "r24", "r25", "r26", "r27",
    "r28", "r29", "r30", "r31",
];

/// Canonical NEC V810 `Bcond` branch mnemonics (`0x0..=0xF`).
pub const BCOND_NAMES: [&str; 16] = [
    "bv", "bl", "be", "bnh", "bn", "br", "blt", "ble", "bnv", "bnl", "bne", "bh", "bp", "nop",
    "bge", "bgt",
];

/// Canonical NEC V810 `SETF` condition codes (`0x0..=0xF`).
pub const SETF_COND_NAMES: [&str; 16] = [
    "v", "l", "e", "nh", "n", "t", "lt", "le", "nv", "nl", "ne", "h", "p", "f", "ge", "gt",
];

/// Canonical NEC V810 System Register names (`0..31`).
pub const SYS_REG_NAMES: [&str; 32] = [
    "eipc", "eipsw", "fepc", "fepsw", "ecr", "psw", "pir", "tkcw", "sr8", "sr9", "sr10", "sr11",
    "sr12", "sr13", "sr14", "sr15", "sr16", "sr17", "sr18", "sr19", "sr20", "sr21", "sr22", "sr23",
    "chcw", "adtre", "sr26", "sr27", "sr28", "sr29", "sr30", "sr31",
];

/// Decoded NEC V810 instruction ready for formatting and inspection.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// Halfword-aligned instruction address.
    pub addr: u32,
    /// First 16-bit halfword at `addr`.
    pub hw0: u16,
    /// Second 16-bit halfword at `addr + 2` (`0` for 16-bit instructions).
    pub hw1: u16,
    /// Instruction length in bytes (`2` or `4`).
    pub len: u8,
}

impl DisassembledInstruction {
    /// Format this instruction into an owned `String` (e.g. `"addi 0x10, r1, r2"`).
    #[cfg(feature = "alloc")]
    pub fn format_text(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for DisassembledInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_v810(f, self.addr, self.hw0, self.hw1)
    }
}

/// Disassemble one NEC V810 instruction from raw halfwords `(hw0, hw1)` at `addr`.
#[inline]
pub const fn disassemble_halfwords(addr: u32, hw0: u16, hw1: u16) -> DisassembledInstruction {
    let aligned = addr & !1;
    let is_32 = is_32bit_opcode(hw0);
    DisassembledInstruction {
        addr: aligned,
        hw0,
        hw1: if is_32 { hw1 } else { 0 },
        len: if is_32 { 4 } else { 2 },
    }
}

/// Disassemble one instruction at `addr` using side-effect-free [`V810Bus::peek16`].
#[inline]
pub fn disassemble_at<B: V810Bus>(bus: &B, addr: u32) -> DisassembledInstruction {
    let aligned = addr & !1;
    let hw0 = bus.peek16(aligned);
    let hw1 = if is_32bit_opcode(hw0) {
        bus.peek16(aligned.wrapping_add(2))
    } else {
        0
    };
    disassemble_halfwords(aligned, hw0, hw1)
}

/// Disassemble the instruction at `cpu`'s current `PC` (respecting the 1 KiB I-Cache).
#[inline]
pub fn disassemble<B: V810Bus, E: BlockExecutor>(
    cpu: &CpuV810<E>,
    bus: &B,
) -> DisassembledInstruction {
    let aligned = cpu.pc() & !1;
    let hw0 = cpu.state().peek_code16(bus, aligned);
    let hw1 = if is_32bit_opcode(hw0) {
        cpu.state().peek_code16(bus, aligned.wrapping_add(2))
    } else {
        0
    };
    disassemble_halfwords(aligned, hw0, hw1)
}

#[inline]
fn gpr(r: u8) -> &'static str {
    GPR_NAMES[(r & 31) as usize]
}

#[inline]
fn sys_reg_name(id: u8) -> &'static str {
    SYS_REG_NAMES[(id & 31) as usize]
}

#[inline]
fn fmt_signed_imm(f: &mut fmt::Formatter<'_>, val: i32) -> fmt::Result {
    if val < 0 {
        write!(f, "-0x{:X}", val.unsigned_abs())
    } else {
        write!(f, "0x{:X}", val as u32)
    }
}

#[inline]
fn fmt_disp_addr(f: &mut fmt::Formatter<'_>, disp: i32, base: u8) -> fmt::Result {
    if disp < 0 {
        write!(f, "-0x{:X}[{}]", disp.unsigned_abs(), gpr(base))
    } else {
        write!(f, "0x{:X}[{}]", disp as u32, gpr(base))
    }
}

fn fmt_bitstring(f: &mut fmt::Formatter<'_>, subop: u8) -> fmt::Result {
    let name = match subop {
        bs_subop::SCH0BSU => "sch0bsu",
        bs_subop::SCH0BSD => "sch0bsd",
        bs_subop::SCH1BSU => "sch1bsu",
        bs_subop::SCH1BSD => "sch1bsd",
        bs_subop::ORBSU => "orbsu",
        bs_subop::ANDBSU => "andbsu",
        bs_subop::XORBSU => "xorbsu",
        bs_subop::MOVBSU => "movbsu",
        bs_subop::ORNBSU => "ornbsu",
        bs_subop::ANDNBSU => "andnbsu",
        bs_subop::XORNBSU => "xornbsu",
        bs_subop::NOTBSU => "notbsu",
        _ => return write!(f, ".half 0x{:04X}", (0x1Fu16 << 10) | u16::from(subop)),
    };
    f.write_str(name)
}

/// Format a decoded NEC V810 instruction into `f`.
pub fn fmt_v810(f: &mut fmt::Formatter<'_>, addr: u32, hw0: u16, hw1: u16) -> fmt::Result {
    let op: DecodedOp = decode_v810(hw0, hw1);
    let r1 = gpr(op.a);
    let r2 = gpr(op.b);

    match op.kind {
        // Format I
        OpKind::MovReg => write!(f, "mov {r1}, {r2}"),
        OpKind::AddReg => write!(f, "add {r1}, {r2}"),
        OpKind::SubReg => write!(f, "sub {r1}, {r2}"),
        OpKind::CmpReg => write!(f, "cmp {r1}, {r2}"),
        OpKind::ShlReg => write!(f, "shl {r1}, {r2}"),
        OpKind::ShrReg => write!(f, "shr {r1}, {r2}"),
        OpKind::Jmp => write!(f, "jmp [{r1}]"),
        OpKind::SarReg => write!(f, "sar {r1}, {r2}"),
        OpKind::Mul => write!(f, "mul {r1}, {r2}"),
        OpKind::Div => write!(f, "div {r1}, {r2}"),
        OpKind::Mulu => write!(f, "mulu {r1}, {r2}"),
        OpKind::Divu => write!(f, "divu {r1}, {r2}"),
        OpKind::OrReg => write!(f, "or {r1}, {r2}"),
        OpKind::AndReg => write!(f, "and {r1}, {r2}"),
        OpKind::XorReg => write!(f, "xor {r1}, {r2}"),
        OpKind::NotReg => write!(f, "not {r1}, {r2}"),

        // Format II
        OpKind::MovImm => {
            write!(f, "mov ")?;
            fmt_signed_imm(f, op.imm as i32)?;
            write!(f, ", {r2}")
        }
        OpKind::AddImm => {
            write!(f, "add ")?;
            fmt_signed_imm(f, op.imm as i32)?;
            write!(f, ", {r2}")
        }
        OpKind::Setf => write!(f, "setf {}, {r2}", SETF_COND_NAMES[(op.a & 0x0F) as usize]),
        OpKind::CmpImm => {
            write!(f, "cmp ")?;
            fmt_signed_imm(f, op.imm as i32)?;
            write!(f, ", {r2}")
        }
        OpKind::ShlImm => write!(f, "shl {}, {r2}", op.a),
        OpKind::ShrImm => write!(f, "shr {}, {r2}", op.a),
        OpKind::Cli => f.write_str("cli"),
        OpKind::SarImm => write!(f, "sar {}, {r2}", op.a),
        OpKind::Trap => write!(f, "trap {}", op.a),
        OpKind::Reti => f.write_str("reti"),
        OpKind::Halt => f.write_str("halt"),
        OpKind::Ldsr => write!(f, "ldsr {r2}, {}", sys_reg_name(op.a)),
        OpKind::Stsr => write!(f, "stsr {}, {r2}", sys_reg_name(op.a)),
        OpKind::Sei => f.write_str("sei"),
        OpKind::Bitstring => fmt_bitstring(f, op.a),

        // Format III
        OpKind::Nop => f.write_str("nop"),
        OpKind::Bcond => {
            let target = (addr & !1).wrapping_add(op.imm) & !1;
            write!(
                f,
                "{} 0x{:08X}",
                BCOND_NAMES[(op.a & 0x0F) as usize],
                target
            )
        }

        // Format IV
        OpKind::Jr => {
            let target = (addr & !1).wrapping_add(op.imm) & !1;
            write!(f, "jr 0x{:08X}", target)
        }
        OpKind::Jal => {
            let target = (addr & !1).wrapping_add(op.imm) & !1;
            write!(f, "jal 0x{:08X}", target)
        }

        // Format V
        OpKind::Movea => {
            write!(f, "movea ")?;
            fmt_signed_imm(f, op.imm as i32)?;
            write!(f, ", {r1}, {r2}")
        }
        OpKind::Addi => {
            write!(f, "addi ")?;
            fmt_signed_imm(f, op.imm as i32)?;
            write!(f, ", {r1}, {r2}")
        }
        OpKind::Ori => write!(f, "ori 0x{:04X}, {r1}, {r2}", op.imm),
        OpKind::Andi => write!(f, "andi 0x{:04X}, {r1}, {r2}", op.imm),
        OpKind::Xori => write!(f, "xori 0x{:04X}, {r1}, {r2}", op.imm),
        OpKind::Movhi => write!(f, "movhi 0x{:04X}, {r1}, {r2}", op.hw1),

        // Format VI
        OpKind::LdB => {
            write!(f, "ld.b ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)?;
            write!(f, ", {r2}")
        }
        OpKind::LdH => {
            write!(f, "ld.h ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)?;
            write!(f, ", {r2}")
        }
        OpKind::LdW => {
            write!(f, "ld.w ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)?;
            write!(f, ", {r2}")
        }
        OpKind::StB => {
            write!(f, "st.b {r2}, ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)
        }
        OpKind::StH => {
            write!(f, "st.h {r2}, ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)
        }
        OpKind::StW => {
            write!(f, "st.w {r2}, ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)
        }
        OpKind::InB => {
            write!(f, "in.b ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)?;
            write!(f, ", {r2}")
        }
        OpKind::InH => {
            write!(f, "in.h ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)?;
            write!(f, ", {r2}")
        }
        OpKind::InW => {
            write!(f, "in.w ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)?;
            write!(f, ", {r2}")
        }
        OpKind::OutB => {
            write!(f, "out.b {r2}, ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)
        }
        OpKind::OutH => {
            write!(f, "out.h {r2}, ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)
        }
        OpKind::OutW => {
            write!(f, "out.w {r2}, ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)
        }
        OpKind::Caxi => {
            write!(f, "caxi ")?;
            fmt_disp_addr(f, op.imm as i32, op.a)?;
            write!(f, ", {r2}")
        }

        // Format VII: IEEE-754 FPU & Nintendo Virtual Boy Extended
        OpKind::CmpfS => write!(f, "cmpf.s {r1}, {r2}"),
        OpKind::CvtWs => write!(f, "cvt.ws {r1}, {r2}"),
        OpKind::CvtSw => write!(f, "cvt.sw {r1}, {r2}"),
        OpKind::AddfS => write!(f, "addf.s {r1}, {r2}"),
        OpKind::SubfS => write!(f, "subf.s {r1}, {r2}"),
        OpKind::MulfS => write!(f, "mulf.s {r1}, {r2}"),
        OpKind::DivfS => write!(f, "divf.s {r1}, {r2}"),
        OpKind::TrncSw => write!(f, "trnc.sw {r1}, {r2}"),
        OpKind::Xb => write!(f, "xb {r2}"),
        OpKind::Xh => write!(f, "xh {r2}"),
        OpKind::Rev => write!(f, "rev {r1}, {r2}"),
        OpKind::Mpyhw => write!(f, "mpyhw {r1}, {r2}"),

        OpKind::Invalid => {
            if is_32bit_opcode(hw0) {
                write!(f, ".word 0x{:04X}{:04X}", hw1, hw0)
            } else {
                write!(f, ".half 0x{:04X}", hw0)
            }
        }
    }
}
