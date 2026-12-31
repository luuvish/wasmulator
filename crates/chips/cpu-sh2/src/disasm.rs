// SPDX-License-Identifier: MIT
//! Complete `#![no_std]` Hitachi SH-2 (SH7604) 16-bit instruction disassembler
//! for CLI, TUI `DebugInspector`, and GDB stub integration.

use core::fmt::{self, Write};

use crate::ir::{ctrl_reg, sys_reg, OpKind};
use crate::isa::decode_sh2;
use crate::Sh2Bus;

/// Fixed-capacity `#![no_std]` formatted SH-2 disassembly line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// 32-bit PC of this 16-bit instruction.
    pub pc: u32,
    /// Raw 16-bit instruction word.
    pub opcode: u16,
    buf: [u8; 48],
    len: u8,
}

impl DisassembledInstruction {
    #[inline]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..usize::from(self.len)]).unwrap_or("")
    }
}

impl fmt::Display for DisassembledInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

struct StackWriter<'a> {
    buf: &'a mut [u8; 48],
    len: usize,
}

impl fmt::Write for StackWriter<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let avail = self.buf.len().saturating_sub(self.len);
        let copy = bytes.len().min(avail);
        self.buf[self.len..self.len + copy].copy_from_slice(&bytes[..copy]);
        self.len += copy;
        Ok(())
    }
}

const fn ctrl_reg_name(sel: u8) -> &'static str {
    match sel {
        ctrl_reg::SR => "SR",
        ctrl_reg::GBR => "GBR",
        ctrl_reg::VBR => "VBR",
        _ => "CTRL?",
    }
}

const fn sys_reg_name(sel: u8) -> &'static str {
    match sel {
        sys_reg::MACH => "MACH",
        sys_reg::MACL => "MACL",
        sys_reg::PR => "PR",
        _ => "SYS?",
    }
}

/// Disassemble one 16-bit Hitachi SH-2 instruction word `op` at address `pc`.
pub fn disasm_sh2(pc: u32, opcode: u16) -> DisassembledInstruction {
    let op = decode_sh2(opcode);
    let n = op.n;
    let m = op.m;

    let mut buf = [0u8; 48];
    let len = {
        let mut w = StackWriter {
            buf: &mut buf,
            len: 0,
        };
        match op.kind {
            // ---- Data Transfer ----
            OpKind::MovImm => {
                let _ = write!(w, "MOV #{}, R{}", op.imm, n);
            }
            OpKind::MovReg => {
                let _ = write!(w, "MOV R{}, R{}", m, n);
            }
            OpKind::MovBLoad => {
                let _ = write!(w, "MOV.B @R{}, R{}", m, n);
            }
            OpKind::MovWLoad => {
                let _ = write!(w, "MOV.W @R{}, R{}", m, n);
            }
            OpKind::MovLLoad => {
                let _ = write!(w, "MOV.L @R{}, R{}", m, n);
            }
            OpKind::MovBLoadPost => {
                let _ = write!(w, "MOV.B @R{}+, R{}", m, n);
            }
            OpKind::MovWLoadPost => {
                let _ = write!(w, "MOV.W @R{}+, R{}", m, n);
            }
            OpKind::MovLLoadPost => {
                let _ = write!(w, "MOV.L @R{}+, R{}", m, n);
            }
            OpKind::MovBStore => {
                let _ = write!(w, "MOV.B R{}, @R{}", m, n);
            }
            OpKind::MovWStore => {
                let _ = write!(w, "MOV.W R{}, @R{}", m, n);
            }
            OpKind::MovLStore => {
                let _ = write!(w, "MOV.L R{}, @R{}", m, n);
            }
            OpKind::MovBStorePre => {
                let _ = write!(w, "MOV.B R{}, @-R{}", m, n);
            }
            OpKind::MovWStorePre => {
                let _ = write!(w, "MOV.W R{}, @-R{}", m, n);
            }
            OpKind::MovLStorePre => {
                let _ = write!(w, "MOV.L R{}, @-R{}", m, n);
            }
            OpKind::MovBLoadR0 => {
                let _ = write!(w, "MOV.B @(R0,R{}), R{}", m, n);
            }
            OpKind::MovWLoadR0 => {
                let _ = write!(w, "MOV.W @(R0,R{}), R{}", m, n);
            }
            OpKind::MovLLoadR0 => {
                let _ = write!(w, "MOV.L @(R0,R{}), R{}", m, n);
            }
            OpKind::MovBStoreR0 => {
                let _ = write!(w, "MOV.B R{}, @(R0,R{})", m, n);
            }
            OpKind::MovWStoreR0 => {
                let _ = write!(w, "MOV.W R{}, @(R0,R{})", m, n);
            }
            OpKind::MovLStoreR0 => {
                let _ = write!(w, "MOV.L R{}, @(R0,R{})", m, n);
            }
            OpKind::MovBLoadDisp => {
                let _ = write!(w, "MOV.B @({},R{}), R0", op.imm, m);
            }
            OpKind::MovWLoadDisp => {
                let _ = write!(w, "MOV.W @({},R{}), R0", op.imm * 2, m);
            }
            OpKind::MovLLoadDisp => {
                let _ = write!(w, "MOV.L @({},R{}), R{}", op.imm * 4, m, n);
            }
            OpKind::MovBStoreDisp => {
                let _ = write!(w, "MOV.B R0, @({},R{})", op.imm, n);
            }
            OpKind::MovWStoreDisp => {
                let _ = write!(w, "MOV.W R0, @({},R{})", op.imm * 2, n);
            }
            OpKind::MovLStoreDisp => {
                let _ = write!(w, "MOV.L R{}, @({},R{})", m, op.imm * 4, n);
            }
            OpKind::MovBLoadGbr => {
                let _ = write!(w, "MOV.B @({},GBR), R0", op.imm);
            }
            OpKind::MovWLoadGbr => {
                let _ = write!(w, "MOV.W @({},GBR), R0", op.imm * 2);
            }
            OpKind::MovLLoadGbr => {
                let _ = write!(w, "MOV.L @({},GBR), R0", op.imm * 4);
            }
            OpKind::MovBStoreGbr => {
                let _ = write!(w, "MOV.B R0, @({},GBR)", op.imm);
            }
            OpKind::MovWStoreGbr => {
                let _ = write!(w, "MOV.W R0, @({},GBR)", op.imm * 2);
            }
            OpKind::MovLStoreGbr => {
                let _ = write!(w, "MOV.L R0, @({},GBR)", op.imm * 4);
            }
            OpKind::MovWLoadPc => {
                let ea = pc.wrapping_add(4).wrapping_add((op.imm as u16 as u32) << 1);
                let _ = write!(w, "MOV.W @(0x{:08X}), R{}", ea, n);
            }
            OpKind::MovLLoadPc => {
                let ea = (pc.wrapping_add(4) & !3).wrapping_add((op.imm as u16 as u32) << 2);
                let _ = write!(w, "MOV.L @(0x{:08X}), R{}", ea, n);
            }
            OpKind::Mova => {
                let ea = (pc.wrapping_add(4) & !3).wrapping_add((op.imm as u16 as u32) << 2);
                let _ = write!(w, "MOVA @(0x{:08X}), R0", ea);
            }
            OpKind::Movt => {
                let _ = write!(w, "MOVT R{}", n);
            }
            OpKind::SwapB => {
                let _ = write!(w, "SWAP.B R{}, R{}", m, n);
            }
            OpKind::SwapW => {
                let _ = write!(w, "SWAP.W R{}, R{}", m, n);
            }
            OpKind::Xtrct => {
                let _ = write!(w, "XTRCT R{}, R{}", m, n);
            }

            // ---- Arithmetic, Multiply & Divide ----
            OpKind::Add => {
                let _ = write!(w, "ADD R{}, R{}", m, n);
            }
            OpKind::AddImm => {
                let _ = write!(w, "ADD #{}, R{}", op.imm, n);
            }
            OpKind::Addc => {
                let _ = write!(w, "ADDC R{}, R{}", m, n);
            }
            OpKind::Addv => {
                let _ = write!(w, "ADDV R{}, R{}", m, n);
            }
            OpKind::Sub => {
                let _ = write!(w, "SUB R{}, R{}", m, n);
            }
            OpKind::Subc => {
                let _ = write!(w, "SUBC R{}, R{}", m, n);
            }
            OpKind::Subv => {
                let _ = write!(w, "SUBV R{}, R{}", m, n);
            }
            OpKind::Neg => {
                let _ = write!(w, "NEG R{}, R{}", m, n);
            }
            OpKind::Negc => {
                let _ = write!(w, "NEGC R{}, R{}", m, n);
            }
            OpKind::Dt => {
                let _ = write!(w, "DT R{}", n);
            }
            OpKind::MulL => {
                let _ = write!(w, "MUL.L R{}, R{}", m, n);
            }
            OpKind::MuluW => {
                let _ = write!(w, "MULU.W R{}, R{}", m, n);
            }
            OpKind::MulsW => {
                let _ = write!(w, "MULS.W R{}, R{}", m, n);
            }
            OpKind::DmulsL => {
                let _ = write!(w, "DMULS.L R{}, R{}", m, n);
            }
            OpKind::DmuluL => {
                let _ = write!(w, "DMULU.L R{}, R{}", m, n);
            }
            OpKind::MacL => {
                let _ = write!(w, "MAC.L @R{}+, @R{}+", m, n);
            }
            OpKind::MacW => {
                let _ = write!(w, "MAC.W @R{}+, @R{}+", m, n);
            }
            OpKind::Div0U => {
                let _ = write!(w, "DIV0U");
            }
            OpKind::Div0S => {
                let _ = write!(w, "DIV0S R{}, R{}", m, n);
            }
            OpKind::Div1 => {
                let _ = write!(w, "DIV1 R{}, R{}", m, n);
            }
            OpKind::ExtuB => {
                let _ = write!(w, "EXTU.B R{}, R{}", m, n);
            }
            OpKind::ExtuW => {
                let _ = write!(w, "EXTU.W R{}, R{}", m, n);
            }
            OpKind::ExtsB => {
                let _ = write!(w, "EXTS.B R{}, R{}", m, n);
            }
            OpKind::ExtsW => {
                let _ = write!(w, "EXTS.W R{}, R{}", m, n);
            }

            // ---- Comparisons ----
            OpKind::CmpEq => {
                let _ = write!(w, "CMP/EQ R{}, R{}", m, n);
            }
            OpKind::CmpEqImm => {
                let _ = write!(w, "CMP/EQ #{}, R0", op.imm);
            }
            OpKind::CmpHs => {
                let _ = write!(w, "CMP/HS R{}, R{}", m, n);
            }
            OpKind::CmpGe => {
                let _ = write!(w, "CMP/GE R{}, R{}", m, n);
            }
            OpKind::CmpHi => {
                let _ = write!(w, "CMP/HI R{}, R{}", m, n);
            }
            OpKind::CmpGt => {
                let _ = write!(w, "CMP/GT R{}, R{}", m, n);
            }
            OpKind::CmpPz => {
                let _ = write!(w, "CMP/PZ R{}", n);
            }
            OpKind::CmpPl => {
                let _ = write!(w, "CMP/PL R{}", n);
            }
            OpKind::CmpStr => {
                let _ = write!(w, "CMP/STR R{}, R{}", m, n);
            }

            // ---- Logical ----
            OpKind::And => {
                let _ = write!(w, "AND R{}, R{}", m, n);
            }
            OpKind::AndImm => {
                let _ = write!(w, "AND #0x{:02X}, R0", op.imm as u8);
            }
            OpKind::AndB => {
                let _ = write!(w, "AND.B #0x{:02X}, @(R0,GBR)", op.imm as u8);
            }
            OpKind::Or => {
                let _ = write!(w, "OR R{}, R{}", m, n);
            }
            OpKind::OrImm => {
                let _ = write!(w, "OR #0x{:02X}, R0", op.imm as u8);
            }
            OpKind::OrB => {
                let _ = write!(w, "OR.B #0x{:02X}, @(R0,GBR)", op.imm as u8);
            }
            OpKind::Xor => {
                let _ = write!(w, "XOR R{}, R{}", m, n);
            }
            OpKind::XorImm => {
                let _ = write!(w, "XOR #0x{:02X}, R0", op.imm as u8);
            }
            OpKind::XorB => {
                let _ = write!(w, "XOR.B #0x{:02X}, @(R0,GBR)", op.imm as u8);
            }
            OpKind::Not => {
                let _ = write!(w, "NOT R{}, R{}", m, n);
            }
            OpKind::Tst => {
                let _ = write!(w, "TST R{}, R{}", m, n);
            }
            OpKind::TstImm => {
                let _ = write!(w, "TST #0x{:02X}, R0", op.imm as u8);
            }
            OpKind::TstB => {
                let _ = write!(w, "TST.B #0x{:02X}, @(R0,GBR)", op.imm as u8);
            }

            // ---- Shifts & Rotates ----
            OpKind::Shll => {
                let _ = write!(w, "SHLL R{}", n);
            }
            OpKind::Shlr => {
                let _ = write!(w, "SHLR R{}", n);
            }
            OpKind::Shal => {
                let _ = write!(w, "SHAL R{}", n);
            }
            OpKind::Shar => {
                let _ = write!(w, "SHAR R{}", n);
            }
            OpKind::Rotl => {
                let _ = write!(w, "ROTL R{}", n);
            }
            OpKind::Rotr => {
                let _ = write!(w, "ROTR R{}", n);
            }
            OpKind::Rotcl => {
                let _ = write!(w, "ROTCL R{}", n);
            }
            OpKind::Rotcr => {
                let _ = write!(w, "ROTCR R{}", n);
            }
            OpKind::Shll2 => {
                let _ = write!(w, "SHLL2 R{}", n);
            }
            OpKind::Shlr2 => {
                let _ = write!(w, "SHLR2 R{}", n);
            }
            OpKind::Shll8 => {
                let _ = write!(w, "SHLL8 R{}", n);
            }
            OpKind::Shlr8 => {
                let _ = write!(w, "SHLR8 R{}", n);
            }
            OpKind::Shll16 => {
                let _ = write!(w, "SHLL16 R{}", n);
            }
            OpKind::Shlr16 => {
                let _ = write!(w, "SHLR16 R{}", n);
            }

            // ---- Branches & Flow Control ----
            OpKind::Bt => {
                let target = pc.wrapping_add(4).wrapping_add(((op.imm as i32) << 1) as u32);
                let _ = write!(w, "BT 0x{:08X}", target);
            }
            OpKind::Bf => {
                let target = pc.wrapping_add(4).wrapping_add(((op.imm as i32) << 1) as u32);
                let _ = write!(w, "BF 0x{:08X}", target);
            }
            OpKind::Bts => {
                let target = pc.wrapping_add(4).wrapping_add(((op.imm as i32) << 1) as u32);
                let _ = write!(w, "BT/S 0x{:08X}", target);
            }
            OpKind::Bfs => {
                let target = pc.wrapping_add(4).wrapping_add(((op.imm as i32) << 1) as u32);
                let _ = write!(w, "BF/S 0x{:08X}", target);
            }
            OpKind::Bra => {
                let target = pc.wrapping_add(4).wrapping_add(((op.imm as i32) << 1) as u32);
                let _ = write!(w, "BRA 0x{:08X}", target);
            }
            OpKind::Bsr => {
                let target = pc.wrapping_add(4).wrapping_add(((op.imm as i32) << 1) as u32);
                let _ = write!(w, "BSR 0x{:08X}", target);
            }
            OpKind::Braf => {
                let _ = write!(w, "BRAF R{}", n);
            }
            OpKind::Bsrf => {
                let _ = write!(w, "BSRF R{}", n);
            }
            OpKind::Jmp => {
                let _ = write!(w, "JMP @R{}", n);
            }
            OpKind::Jsr => {
                let _ = write!(w, "JSR @R{}", n);
            }
            OpKind::Rts => {
                let _ = write!(w, "RTS");
            }
            OpKind::Rte => {
                let _ = write!(w, "RTE");
            }
            OpKind::Trapa => {
                let _ = write!(w, "TRAPA #0x{:02X}", op.imm as u8);
            }
            OpKind::Sleep => {
                let _ = write!(w, "SLEEP");
            }

            // ---- System & Control ----
            OpKind::Nop => {
                let _ = write!(w, "NOP");
            }
            OpKind::Clrt => {
                let _ = write!(w, "CLRT");
            }
            OpKind::Sett => {
                let _ = write!(w, "SETT");
            }
            OpKind::Clrmac => {
                let _ = write!(w, "CLRMAC");
            }
            OpKind::TasB => {
                let _ = write!(w, "TAS.B @R{}", n);
            }
            OpKind::Stc => {
                let _ = write!(w, "STC {}, R{}", ctrl_reg_name(m), n);
            }
            OpKind::StcL => {
                let _ = write!(w, "STC.L {}, @-R{}", ctrl_reg_name(m), n);
            }
            OpKind::Ldc => {
                let _ = write!(w, "LDC R{}, {}", m, ctrl_reg_name(n));
            }
            OpKind::LdcL => {
                let _ = write!(w, "LDC.L @R{}+, {}", m, ctrl_reg_name(n));
            }
            OpKind::Sts => {
                let _ = write!(w, "STS {}, R{}", sys_reg_name(m), n);
            }
            OpKind::StsL => {
                let _ = write!(w, "STS.L {}, @-R{}", sys_reg_name(m), n);
            }
            OpKind::Lds => {
                let _ = write!(w, "LDS R{}, {}", m, sys_reg_name(n));
            }
            OpKind::LdsL => {
                let _ = write!(w, "LDS.L @R{}+, {}", m, sys_reg_name(n));
            }
            OpKind::Illegal => {
                let _ = write!(w, ".word 0x{:04X}", opcode);
            }
        }
        w.len
    };

    DisassembledInstruction {
        pc,
        opcode,
        buf,
        len: len as u8,
    }
}

/// Alias of [`disasm_sh2`] matching sibling CPU crates.
#[inline]
pub fn disassemble_word(pc: u32, opcode: u16) -> DisassembledInstruction {
    disasm_sh2(pc, opcode)
}

/// Disassemble one SH-2 instruction fetched side-effect-free from `bus` at `pc`.
#[inline]
pub fn disassemble_at<B: Sh2Bus>(bus: &B, pc: u32) -> DisassembledInstruction {
    disasm_sh2(pc, bus.read_code16(pc & 0x1FFF_FFFF))
}

/// Convenience allocating disassembly helper returning a `String`.
#[cfg(feature = "alloc")]
pub fn disassemble(pc: u32, opcode: u16) -> alloc::string::String {
    alloc::string::String::from(disasm_sh2(pc, opcode).as_str())
}
