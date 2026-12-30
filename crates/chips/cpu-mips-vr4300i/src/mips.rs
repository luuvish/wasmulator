// SPDX-License-Identifier: MIT
//! Complete NEC VR4300i (64-bit MIPS III + COP0/TLB + COP1 FPU) instruction
//! decoder ([`decode_vr4300`]) and bit-exact single-instruction executor
//! ([`execute_op`]).

use crate::cop0::{AccessType, ExceptionCode, ExceptionVectorKind};
use crate::fpu::FpuExecOutcome;
use crate::ir::{
    DecodedOp, ExecResult, OpKind, StoreSpan, FLAG_BRANCH, FLAG_BRANCH_LIKELY, FLAG_JIT_SUPPORTED,
    FLAG_MEM_OP, FLAG_STORE, FLAG_TERMINATOR,
};
use crate::{BusVr4300, Vr4300State};

/// Sign-extend a 32-bit value to 64 bits (canonical MIPS III 32-bit result rule).
#[inline(always)]
pub const fn sext32(v: u32) -> u64 {
    (v as i32 as i64) as u64
}

/// Sign-extend a 16-bit immediate to 32 bits.
#[inline(always)]
const fn sext16_u32(imm: u16) -> u32 {
    (imm as i16 as i32) as u32
}

/// Sign-extend a 16-bit branch offset shifted left by 2 to 32 bits.
#[inline(always)]
const fn branch_offset_u32(imm: u16) -> u32 {
    ((imm as i16 as i32) << 2) as u32
}

/// Decode a raw 32-bit NEC VR4300i instruction word into a compact [`DecodedOp`].
#[inline]
pub const fn decode_vr4300(raw: u32) -> DecodedOp {
    if raw == 0 {
        return DecodedOp::empty();
    }

    let op = (raw >> 26) as u8;
    let rs = ((raw >> 21) & 0x1F) as u8;
    let rt = ((raw >> 16) & 0x1F) as u8;
    let rd = ((raw >> 11) & 0x1F) as u8;
    let sa = ((raw >> 6) & 0x1F) as u8;
    let funct = (raw & 0x3F) as u8;
    let imm16 = (raw & 0xFFFF) as u16;

    macro_rules! make {
        ($kind:expr, $a:expr, $b:expr, $c:expr, $sub:expr, $imm:expr, $flags:expr $(,)?) => {
            DecodedOp {
                raw,
                imm: $imm,
                kind: $kind,
                a: $a,
                b: $b,
                c: $c,
                sub: $sub,
                flags: $flags,
            }
        };
    }

    match op {
        // ---- SPECIAL (`0x00`) ----
        0x00 => match funct {
            0x00 => make!(OpKind::Sll, rs, rt, rd, sa, 0, FLAG_JIT_SUPPORTED),
            0x02 => make!(OpKind::Srl, rs, rt, rd, sa, 0, FLAG_JIT_SUPPORTED),
            0x03 => make!(OpKind::Sra, rs, rt, rd, sa, 0, FLAG_JIT_SUPPORTED),
            0x04 => make!(OpKind::Sllv, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x06 => make!(OpKind::Srlv, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x07 => make!(OpKind::Srav, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x08 => make!(OpKind::Jr, rs, 0, 0, 0, 0, FLAG_BRANCH | FLAG_JIT_SUPPORTED),
            0x09 => make!(
                OpKind::Jalr,
                rs,
                0,
                rd,
                0,
                0,
                FLAG_BRANCH | FLAG_JIT_SUPPORTED,
            ),
            0x0C => make!(
                OpKind::Syscall,
                0,
                0,
                0,
                0,
                (raw >> 6) & 0xFFFFF,
                FLAG_TERMINATOR,
            ),
            0x0D => make!(
                OpKind::Break,
                0,
                0,
                0,
                0,
                (raw >> 6) & 0xFFFFF,
                FLAG_TERMINATOR,
            ),
            0x0F => make!(OpKind::Sync, 0, 0, 0, sa, 0, FLAG_JIT_SUPPORTED),
            0x10 => make!(OpKind::Mfhi, 0, 0, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x11 => make!(OpKind::Mthi, rs, 0, 0, 0, 0, FLAG_JIT_SUPPORTED),
            0x12 => make!(OpKind::Mflo, 0, 0, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x13 => make!(OpKind::Mtlo, rs, 0, 0, 0, 0, FLAG_JIT_SUPPORTED),
            0x14 => make!(OpKind::Dsllv, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x16 => make!(OpKind::Dsrlv, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x17 => make!(OpKind::Dsrav, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x18 => make!(OpKind::Mult, rs, rt, 0, 0, 0, FLAG_JIT_SUPPORTED),
            0x19 => make!(OpKind::Multu, rs, rt, 0, 0, 0, FLAG_JIT_SUPPORTED),
            0x1A => make!(OpKind::Div, rs, rt, 0, 0, 0, FLAG_JIT_SUPPORTED),
            0x1B => make!(OpKind::Divu, rs, rt, 0, 0, 0, FLAG_JIT_SUPPORTED),
            0x1C => make!(OpKind::Dmult, rs, rt, 0, 0, 0, FLAG_JIT_SUPPORTED),
            0x1D => make!(OpKind::Dmultu, rs, rt, 0, 0, 0, FLAG_JIT_SUPPORTED),
            0x1E => make!(OpKind::Ddiv, rs, rt, 0, 0, 0, FLAG_JIT_SUPPORTED),
            0x1F => make!(OpKind::Ddivu, rs, rt, 0, 0, 0, FLAG_JIT_SUPPORTED),
            0x20 => make!(OpKind::Add, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x21 => make!(OpKind::Addu, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x22 => make!(OpKind::Sub, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x23 => make!(OpKind::Subu, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x24 => make!(OpKind::And, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x25 => make!(OpKind::Or, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x26 => make!(OpKind::Xor, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x27 => make!(OpKind::Nor, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x2A => make!(OpKind::Slt, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x2B => make!(OpKind::Sltu, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x2C => make!(OpKind::Dadd, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x2D => make!(OpKind::Daddu, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x2E => make!(OpKind::Dsub, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x2F => make!(OpKind::Dsubu, rs, rt, rd, 0, 0, FLAG_JIT_SUPPORTED),
            0x30..=0x34 | 0x36 => {
                make!(OpKind::TrapReg, rs, rt, 0, funct, 0, FLAG_JIT_SUPPORTED)
            }
            0x38 => make!(OpKind::Dsll, rs, rt, rd, sa, 0, FLAG_JIT_SUPPORTED),
            0x3A => make!(OpKind::Dsrl, rs, rt, rd, sa, 0, FLAG_JIT_SUPPORTED),
            0x3B => make!(OpKind::Dsra, rs, rt, rd, sa, 0, FLAG_JIT_SUPPORTED),
            0x3C => make!(OpKind::Dsll32, rs, rt, rd, sa, 0, FLAG_JIT_SUPPORTED),
            0x3E => make!(OpKind::Dsrl32, rs, rt, rd, sa, 0, FLAG_JIT_SUPPORTED),
            0x3F => make!(OpKind::Dsra32, rs, rt, rd, sa, 0, FLAG_JIT_SUPPORTED),
            _ => make!(OpKind::Reserved, 0, 0, 0, 0, 0, FLAG_TERMINATOR),
        },

        // ---- REGIMM (`0x01`) ----
        0x01 => match rt {
            0x00 => make!(
                OpKind::Bltz,
                rs,
                0,
                0,
                0,
                branch_offset_u32(imm16),
                FLAG_BRANCH | FLAG_JIT_SUPPORTED,
            ),
            0x01 => make!(
                OpKind::Bgez,
                rs,
                0,
                0,
                0,
                branch_offset_u32(imm16),
                FLAG_BRANCH | FLAG_JIT_SUPPORTED,
            ),
            0x02 => make!(
                OpKind::Bltzl,
                rs,
                0,
                0,
                0,
                branch_offset_u32(imm16),
                FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
            ),
            0x03 => make!(
                OpKind::Bgezl,
                rs,
                0,
                0,
                0,
                branch_offset_u32(imm16),
                FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
            ),
            0x08..=0x0C | 0x0E => make!(
                OpKind::TrapImm,
                rs,
                0,
                0,
                rt,
                sext16_u32(imm16),
                FLAG_JIT_SUPPORTED,
            ),
            0x10 => make!(
                OpKind::Bltzal,
                rs,
                0,
                0,
                0,
                branch_offset_u32(imm16),
                FLAG_BRANCH | FLAG_JIT_SUPPORTED,
            ),
            0x11 => make!(
                OpKind::Bgezal,
                rs,
                0,
                0,
                0,
                branch_offset_u32(imm16),
                FLAG_BRANCH | FLAG_JIT_SUPPORTED,
            ),
            0x12 => make!(
                OpKind::Bltzall,
                rs,
                0,
                0,
                0,
                branch_offset_u32(imm16),
                FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
            ),
            0x13 => make!(
                OpKind::Bgezall,
                rs,
                0,
                0,
                0,
                branch_offset_u32(imm16),
                FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
            ),
            _ => make!(OpKind::Reserved, 0, 0, 0, 0, 0, FLAG_TERMINATOR),
        },

        // ---- Jumps & Branches ----
        0x02 => make!(
            OpKind::J,
            0,
            0,
            0,
            0,
            (raw & 0x03FF_FFFF) << 2,
            FLAG_BRANCH | FLAG_JIT_SUPPORTED,
        ),
        0x03 => make!(
            OpKind::Jal,
            0,
            0,
            0,
            0,
            (raw & 0x03FF_FFFF) << 2,
            FLAG_BRANCH | FLAG_JIT_SUPPORTED,
        ),
        0x04 => make!(
            OpKind::Beq,
            rs,
            rt,
            0,
            0,
            branch_offset_u32(imm16),
            FLAG_BRANCH | FLAG_JIT_SUPPORTED,
        ),
        0x05 => make!(
            OpKind::Bne,
            rs,
            rt,
            0,
            0,
            branch_offset_u32(imm16),
            FLAG_BRANCH | FLAG_JIT_SUPPORTED,
        ),
        0x06 => make!(
            OpKind::Blez,
            rs,
            0,
            0,
            0,
            branch_offset_u32(imm16),
            FLAG_BRANCH | FLAG_JIT_SUPPORTED,
        ),
        0x07 => make!(
            OpKind::Bgtz,
            rs,
            0,
            0,
            0,
            branch_offset_u32(imm16),
            FLAG_BRANCH | FLAG_JIT_SUPPORTED,
        ),

        // ---- Immediate Integer ALU ----
        0x08 => make!(
            OpKind::Addi,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_JIT_SUPPORTED,
        ),
        0x09 => make!(
            OpKind::Addiu,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_JIT_SUPPORTED,
        ),
        0x0A => make!(
            OpKind::Slti,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_JIT_SUPPORTED,
        ),
        0x0B => make!(
            OpKind::Sltiu,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_JIT_SUPPORTED,
        ),
        0x0C => make!(
            OpKind::Andi,
            rs,
            rt,
            0,
            0,
            imm16 as u32,
            FLAG_JIT_SUPPORTED,
        ),
        0x0D => make!(
            OpKind::Ori,
            rs,
            rt,
            0,
            0,
            imm16 as u32,
            FLAG_JIT_SUPPORTED,
        ),
        0x0E => make!(
            OpKind::Xori,
            rs,
            rt,
            0,
            0,
            imm16 as u32,
            FLAG_JIT_SUPPORTED,
        ),
        0x0F => make!(
            OpKind::Lui,
            0,
            rt,
            0,
            0,
            (imm16 as u32) << 16,
            FLAG_JIT_SUPPORTED,
        ),

        // ---- COP0 (`0x10`) ----
        0x10 => {
            if (rs & 0x10) != 0 {
                match funct {
                    0x01 => make!(OpKind::Tlbr, 0, 0, 0, 0, 0, FLAG_TERMINATOR),
                    0x02 => make!(OpKind::Tlbwi, 0, 0, 0, 0, 0, FLAG_TERMINATOR),
                    0x06 => make!(OpKind::Tlbwr, 0, 0, 0, 0, 0, FLAG_TERMINATOR),
                    0x08 => make!(OpKind::Tlbp, 0, 0, 0, 0, 0, 0),
                    0x18 => make!(OpKind::Eret, 0, 0, 0, 0, 0, FLAG_TERMINATOR),
                    _ => make!(OpKind::Reserved, 0, 0, 0, 0, 0, FLAG_TERMINATOR),
                }
            } else {
                match rs {
                    0x00 => make!(OpKind::Mfc0, 0, rt, rd, 0, 0, 0),
                    0x01 => make!(OpKind::Dmfc0, 0, rt, rd, 0, 0, 0),
                    0x04 => make!(OpKind::Mtc0, 0, rt, rd, 0, 0, FLAG_TERMINATOR),
                    0x05 => make!(OpKind::Dmtc0, 0, rt, rd, 0, 0, FLAG_TERMINATOR),
                    _ => make!(OpKind::Reserved, 0, 0, 0, 0, 0, FLAG_TERMINATOR),
                }
            }
        }

        // ---- COP1 FPU (`0x11`) ----
        0x11 => match rs {
            0x00 => make!(OpKind::Mfc1, rd, rt, 0, 0, 0, 0),
            0x01 => make!(OpKind::Dmfc1, rd, rt, 0, 0, 0, 0),
            0x02 => make!(OpKind::Cfc1, rd, rt, 0, 0, 0, 0),
            0x04 => make!(OpKind::Mtc1, rd, rt, 0, 0, 0, 0),
            0x05 => make!(OpKind::Dmtc1, rd, rt, 0, 0, 0, 0),
            0x06 => make!(OpKind::Ctc1, rd, rt, 0, 0, 0, FLAG_TERMINATOR),
            0x08 => {
                let likely = (rt & 2) != 0;
                let flags = if likely {
                    FLAG_BRANCH | FLAG_BRANCH_LIKELY
                } else {
                    FLAG_BRANCH
                };
                make!(OpKind::Bc1, 0, rt, 0, rt & 3, branch_offset_u32(imm16), flags)
            }
            0x10 => make!(OpKind::Cop1FmtS, rd, rt, sa, funct, 0, 0),
            0x11 => make!(OpKind::Cop1FmtD, rd, rt, sa, funct, 0, 0),
            0x14 => make!(OpKind::Cop1FmtW, rd, rt, sa, funct, 0, 0),
            0x15 => make!(OpKind::Cop1FmtL, rd, rt, sa, funct, 0, 0),
            _ => make!(OpKind::Reserved, 0, 0, 0, 0, 0, FLAG_TERMINATOR),
        },

        // ---- COP2 (`0x12`) ----
        0x12 => make!(OpKind::Cop2, rs, rt, rd, funct, 0, FLAG_TERMINATOR),

        // ---- Branch-Likely (`0x14..=0x17`) ----
        0x14 => make!(
            OpKind::Beql,
            rs,
            rt,
            0,
            0,
            branch_offset_u32(imm16),
            FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
        ),
        0x15 => make!(
            OpKind::Bnel,
            rs,
            rt,
            0,
            0,
            branch_offset_u32(imm16),
            FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
        ),
        0x16 => make!(
            OpKind::Blezl,
            rs,
            0,
            0,
            0,
            branch_offset_u32(imm16),
            FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
        ),
        0x17 => make!(
            OpKind::Bgtzl,
            rs,
            0,
            0,
            0,
            branch_offset_u32(imm16),
            FLAG_BRANCH | FLAG_BRANCH_LIKELY | FLAG_JIT_SUPPORTED,
        ),

        // ---- 64-bit Immediate ALU & Unaligned 64-bit Loads ----
        0x18 => make!(
            OpKind::Daddi,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_JIT_SUPPORTED,
        ),
        0x19 => make!(
            OpKind::Daddiu,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_JIT_SUPPORTED,
        ),
        0x1A => make!(
            OpKind::Ldl,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x1B => make!(
            OpKind::Ldr,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),

        // ---- Integer Loads ----
        0x20 => make!(
            OpKind::Lb,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x21 => make!(
            OpKind::Lh,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x22 => make!(
            OpKind::Lwl,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x23 => make!(
            OpKind::Lw,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x24 => make!(
            OpKind::Lbu,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x25 => make!(
            OpKind::Lhu,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x26 => make!(
            OpKind::Lwr,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x27 => make!(
            OpKind::Lwu,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),

        // ---- Integer Stores & CACHE ----
        0x28 => make!(
            OpKind::Sb,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_STORE | FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x29 => make!(
            OpKind::Sh,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_STORE | FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x2A => make!(
            OpKind::Swl,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_STORE | FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x2B => make!(
            OpKind::Sw,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_STORE | FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x2C => make!(
            OpKind::Sdl,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_STORE | FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x2D => make!(
            OpKind::Sdr,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_STORE | FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x2E => make!(
            OpKind::Swr,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_STORE | FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),
        0x2F => make!(
            OpKind::Cache,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_TERMINATOR,
        ),

        // ---- LL / LLD / LD / FPU Loads ----
        0x30 => make!(OpKind::Ll, rs, rt, 0, 0, sext16_u32(imm16), FLAG_MEM_OP),
        0x31 => make!(OpKind::Lwc1, rs, rt, 0, 0, sext16_u32(imm16), FLAG_MEM_OP),
        0x34 => make!(OpKind::Lld, rs, rt, 0, 0, sext16_u32(imm16), FLAG_MEM_OP),
        0x35 => make!(OpKind::Ldc1, rs, rt, 0, 0, sext16_u32(imm16), FLAG_MEM_OP),
        0x37 => make!(
            OpKind::Ld,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),

        // ---- SC / SCD / SD / FPU Stores ----
        0x38 => make!(
            OpKind::Sc,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_STORE | FLAG_MEM_OP,
        ),
        0x39 => make!(
            OpKind::Swc1,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_STORE | FLAG_MEM_OP,
        ),
        0x3C => make!(
            OpKind::Scd,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_STORE | FLAG_MEM_OP,
        ),
        0x3D => make!(
            OpKind::Sdc1,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_STORE | FLAG_MEM_OP,
        ),
        0x3F => make!(
            OpKind::Sd,
            rs,
            rt,
            0,
            0,
            sext16_u32(imm16),
            FLAG_STORE | FLAG_MEM_OP | FLAG_JIT_SUPPORTED,
        ),

        _ => make!(OpKind::Reserved, 0, 0, 0, 0, 0, FLAG_TERMINATOR),
    }
}

/// Helper: raise an address/TLB translation fault and finish the cycle.
#[inline]
fn raise_translation_fault(
    cpu: &mut Vr4300State,
    fault: crate::cop0::TranslationFault,
    insn_pc: u64,
    in_delay_slot: bool,
) -> ExecResult {
    cpu.cop0.record_bad_vaddr(fault.vaddr, fault.update_entry_hi);
    cpu.raise_exception_full(fault.code, fault.vector, insn_pc, in_delay_slot, 0);
    cpu.advance_cycles(1);
    ExecResult::control(false)
}

/// Helper: raise an alignment `AdEL` / `AdES` exception and finish the cycle.
#[inline]
fn raise_addr_error(
    cpu: &mut Vr4300State,
    vaddr: u64,
    is_store: bool,
    insn_pc: u64,
    in_delay_slot: bool,
) -> ExecResult {
    let code = if is_store {
        ExceptionCode::AddressErrorStore
    } else {
        ExceptionCode::AddressErrorLoad
    };
    cpu.cop0.record_bad_vaddr(vaddr, false);
    cpu.raise_exception_full(code, ExceptionVectorKind::General, insn_pc, in_delay_slot, 0);
    cpu.advance_cycles(1);
    ExecResult::control(false)
}

/// Helper: compute effective virtual address `GPR[base] + sign_extend(imm16)`.
#[inline(always)]
fn eff_vaddr(cpu: &Vr4300State, op: DecodedOp) -> u64 {
    cpu.read_gpr(op.a).wrapping_add(sext32(op.imm))
}

/// Helper: advance PC after a non-branch instruction (completing any delay slot).
#[inline(always)]
fn finish_sequential(cpu: &mut Vr4300State, next_pc: u64, in_delay_slot: bool, store: Option<StoreSpan>) -> ExecResult {
    if in_delay_slot {
        cpu.pc = cpu.delay_slot_pc;
        cpu.in_delay_slot = false;
        cpu.delay_slot_pc = 0;
    } else {
        cpu.pc = next_pc;
    }
    cpu.advance_cycles(1);
    ExecResult::normal(store)
}

/// Helper: finish a standard branch instruction (executes delay slot regardless of taken).
#[inline(always)]
fn finish_branch(
    cpu: &mut Vr4300State,
    delay_pc: u64,
    target: u64,
    taken: bool,
) -> ExecResult {
    cpu.pc = delay_pc;
    if taken {
        cpu.in_delay_slot = true;
        cpu.delay_slot_pc = target;
    } else {
        cpu.in_delay_slot = false;
        cpu.delay_slot_pc = 0;
    }
    cpu.advance_cycles(1);
    ExecResult::normal(None)
}

/// Helper: finish a branch-likely instruction (nullifies delay slot when not taken).
#[inline(always)]
fn finish_branch_likely(
    cpu: &mut Vr4300State,
    delay_pc: u64,
    target: u64,
    taken: bool,
) -> ExecResult {
    if taken {
        cpu.pc = delay_pc;
        cpu.in_delay_slot = true;
        cpu.delay_slot_pc = target;
    } else {
        cpu.pc = delay_pc.wrapping_add(4);
        cpu.in_delay_slot = false;
        cpu.delay_slot_pc = 0;
    }
    cpu.advance_cycles(1);
    ExecResult::normal(None)
}

/// Execute one pre-decoded VR4300i micro-op against `cpu` and `bus`.
pub fn execute_op<B: BusVr4300>(
    cpu: &mut Vr4300State,
    bus: &mut B,
    op: DecodedOp,
) -> ExecResult {
    let insn_pc = cpu.pc;
    let next_pc = insn_pc.wrapping_add(4);
    let in_delay_slot = cpu.in_delay_slot;
    let branch_delay_pc = if in_delay_slot {
        cpu.delay_slot_pc
    } else {
        next_pc
    };

    // Helper closure for raising a general exception cleanly.
    macro_rules! trap_general {
        ($code:expr) => {{
            cpu.raise_exception($code, insn_pc, in_delay_slot);
            cpu.advance_cycles(1);
            return ExecResult::control(false);
        }};
        ($code:expr, $ce:expr) => {{
            cpu.raise_exception_full($code, ExceptionVectorKind::General, insn_pc, in_delay_slot, $ce);
            cpu.advance_cycles(1);
            return ExecResult::control(false);
        }};
    }

    macro_rules! require_64bit {
        () => {
            if !cpu.cop0.is_64bit_ops_enabled() {
                trap_general!(ExceptionCode::ReservedInstruction);
            }
        };
    }

    macro_rules! require_cop0 {
        () => {
            if !cpu.cop0.cop0_usable() {
                trap_general!(ExceptionCode::CoprocessorUnusable, 0);
            }
        };
    }

    macro_rules! require_cop1 {
        () => {
            if !cpu.cop0.cop1_usable() {
                trap_general!(ExceptionCode::CoprocessorUnusable, 1);
            }
        };
    }

    match op.kind {
        OpKind::Nop | OpKind::Sync => finish_sequential(cpu, next_pc, in_delay_slot, None),

        OpKind::Reserved => trap_general!(ExceptionCode::ReservedInstruction),

        OpKind::Cop2 => {
            if (cpu.cop0.status() & crate::cop0::status::CU2) == 0 {
                trap_general!(ExceptionCode::CoprocessorUnusable, 2);
            }
            trap_general!(ExceptionCode::ReservedInstruction);
        }

        // ---- 32-bit ALU Immediate ----
        OpKind::Addi => {
            let a = cpu.read_gpr(op.a) as i32;
            let b = op.imm as i32;
            match a.checked_add(b) {
                Some(sum) => {
                    cpu.write_gpr(op.b, sext32(sum as u32));
                    finish_sequential(cpu, next_pc, in_delay_slot, None)
                }
                None => trap_general!(ExceptionCode::Overflow),
            }
        }
        OpKind::Addiu => {
            let a = cpu.read_gpr(op.a) as u32;
            let sum = a.wrapping_add(op.imm);
            cpu.write_gpr(op.b, sext32(sum));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Slti => {
            let a = cpu.read_gpr(op.a) as i64;
            let b = sext32(op.imm) as i64;
            cpu.write_gpr(op.b, u64::from(a < b));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Sltiu => {
            let a = cpu.read_gpr(op.a);
            let b = sext32(op.imm);
            cpu.write_gpr(op.b, u64::from(a < b));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Andi => {
            let res = cpu.read_gpr(op.a) & u64::from(op.imm);
            cpu.write_gpr(op.b, res);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Ori => {
            let res = cpu.read_gpr(op.a) | u64::from(op.imm);
            cpu.write_gpr(op.b, res);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Xori => {
            let res = cpu.read_gpr(op.a) ^ u64::from(op.imm);
            cpu.write_gpr(op.b, res);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Lui => {
            cpu.write_gpr(op.b, sext32(op.imm));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }

        // ---- 64-bit ALU Immediate ----
        OpKind::Daddi => {
            require_64bit!();
            let a = cpu.read_gpr(op.a) as i64;
            let b = sext32(op.imm) as i64;
            match a.checked_add(b) {
                Some(sum) => {
                    cpu.write_gpr(op.b, sum as u64);
                    finish_sequential(cpu, next_pc, in_delay_slot, None)
                }
                None => trap_general!(ExceptionCode::Overflow),
            }
        }
        OpKind::Daddiu => {
            require_64bit!();
            let a = cpu.read_gpr(op.a);
            let b = sext32(op.imm);
            cpu.write_gpr(op.b, a.wrapping_add(b));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }

        // ---- 32-bit & Logical ALU Register ----
        OpKind::Add => {
            let a = cpu.read_gpr(op.a) as i32;
            let b = cpu.read_gpr(op.b) as i32;
            match a.checked_add(b) {
                Some(sum) => {
                    cpu.write_gpr(op.c, sext32(sum as u32));
                    finish_sequential(cpu, next_pc, in_delay_slot, None)
                }
                None => trap_general!(ExceptionCode::Overflow),
            }
        }
        OpKind::Addu => {
            let a = cpu.read_gpr(op.a) as u32;
            let b = cpu.read_gpr(op.b) as u32;
            cpu.write_gpr(op.c, sext32(a.wrapping_add(b)));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Sub => {
            let a = cpu.read_gpr(op.a) as i32;
            let b = cpu.read_gpr(op.b) as i32;
            match a.checked_sub(b) {
                Some(diff) => {
                    cpu.write_gpr(op.c, sext32(diff as u32));
                    finish_sequential(cpu, next_pc, in_delay_slot, None)
                }
                None => trap_general!(ExceptionCode::Overflow),
            }
        }
        OpKind::Subu => {
            let a = cpu.read_gpr(op.a) as u32;
            let b = cpu.read_gpr(op.b) as u32;
            cpu.write_gpr(op.c, sext32(a.wrapping_sub(b)));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::And => {
            let res = cpu.read_gpr(op.a) & cpu.read_gpr(op.b);
            cpu.write_gpr(op.c, res);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Or => {
            let res = cpu.read_gpr(op.a) | cpu.read_gpr(op.b);
            cpu.write_gpr(op.c, res);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Xor => {
            let res = cpu.read_gpr(op.a) ^ cpu.read_gpr(op.b);
            cpu.write_gpr(op.c, res);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Nor => {
            let res = !(cpu.read_gpr(op.a) | cpu.read_gpr(op.b));
            cpu.write_gpr(op.c, res);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Slt => {
            let a = cpu.read_gpr(op.a) as i64;
            let b = cpu.read_gpr(op.b) as i64;
            cpu.write_gpr(op.c, u64::from(a < b));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Sltu => {
            let a = cpu.read_gpr(op.a);
            let b = cpu.read_gpr(op.b);
            cpu.write_gpr(op.c, u64::from(a < b));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }

        // ---- 64-bit ALU Register ----
        OpKind::Dadd => {
            require_64bit!();
            let a = cpu.read_gpr(op.a) as i64;
            let b = cpu.read_gpr(op.b) as i64;
            match a.checked_add(b) {
                Some(sum) => {
                    cpu.write_gpr(op.c, sum as u64);
                    finish_sequential(cpu, next_pc, in_delay_slot, None)
                }
                None => trap_general!(ExceptionCode::Overflow),
            }
        }
        OpKind::Daddu => {
            require_64bit!();
            let a = cpu.read_gpr(op.a);
            let b = cpu.read_gpr(op.b);
            cpu.write_gpr(op.c, a.wrapping_add(b));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dsub => {
            require_64bit!();
            let a = cpu.read_gpr(op.a) as i64;
            let b = cpu.read_gpr(op.b) as i64;
            match a.checked_sub(b) {
                Some(diff) => {
                    cpu.write_gpr(op.c, diff as u64);
                    finish_sequential(cpu, next_pc, in_delay_slot, None)
                }
                None => trap_general!(ExceptionCode::Overflow),
            }
        }
        OpKind::Dsubu => {
            require_64bit!();
            let a = cpu.read_gpr(op.a);
            let b = cpu.read_gpr(op.b);
            cpu.write_gpr(op.c, a.wrapping_sub(b));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }

        // ---- 32-bit Shifts ----
        OpKind::Sll => {
            let v = (cpu.read_gpr(op.b) as u32).wrapping_shl(u32::from(op.sub));
            cpu.write_gpr(op.c, sext32(v));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Srl => {
            let v = (cpu.read_gpr(op.b) as u32).wrapping_shr(u32::from(op.sub));
            cpu.write_gpr(op.c, sext32(v));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Sra => {
            let v = ((cpu.read_gpr(op.b) as i32).wrapping_shr(u32::from(op.sub))) as u32;
            cpu.write_gpr(op.c, sext32(v));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Sllv => {
            let sh = (cpu.read_gpr(op.a) as u32) & 31;
            let v = (cpu.read_gpr(op.b) as u32).wrapping_shl(sh);
            cpu.write_gpr(op.c, sext32(v));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Srlv => {
            let sh = (cpu.read_gpr(op.a) as u32) & 31;
            let v = (cpu.read_gpr(op.b) as u32).wrapping_shr(sh);
            cpu.write_gpr(op.c, sext32(v));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Srav => {
            let sh = (cpu.read_gpr(op.a) as u32) & 31;
            let v = ((cpu.read_gpr(op.b) as i32).wrapping_shr(sh)) as u32;
            cpu.write_gpr(op.c, sext32(v));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }

        // ---- 64-bit Shifts ----
        OpKind::Dsll => {
            require_64bit!();
            let v = cpu.read_gpr(op.b).wrapping_shl(u32::from(op.sub));
            cpu.write_gpr(op.c, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dsrl => {
            require_64bit!();
            let v = cpu.read_gpr(op.b).wrapping_shr(u32::from(op.sub));
            cpu.write_gpr(op.c, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dsra => {
            require_64bit!();
            let v = ((cpu.read_gpr(op.b) as i64).wrapping_shr(u32::from(op.sub))) as u64;
            cpu.write_gpr(op.c, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dsll32 => {
            require_64bit!();
            let v = cpu.read_gpr(op.b).wrapping_shl(u32::from(op.sub) + 32);
            cpu.write_gpr(op.c, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dsrl32 => {
            require_64bit!();
            let v = cpu.read_gpr(op.b).wrapping_shr(u32::from(op.sub) + 32);
            cpu.write_gpr(op.c, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dsra32 => {
            require_64bit!();
            let v = ((cpu.read_gpr(op.b) as i64).wrapping_shr(u32::from(op.sub) + 32)) as u64;
            cpu.write_gpr(op.c, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dsllv => {
            require_64bit!();
            let sh = (cpu.read_gpr(op.a) as u32) & 63;
            let v = cpu.read_gpr(op.b).wrapping_shl(sh);
            cpu.write_gpr(op.c, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dsrlv => {
            require_64bit!();
            let sh = (cpu.read_gpr(op.a) as u32) & 63;
            let v = cpu.read_gpr(op.b).wrapping_shr(sh);
            cpu.write_gpr(op.c, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dsrav => {
            require_64bit!();
            let sh = (cpu.read_gpr(op.a) as u32) & 63;
            let v = ((cpu.read_gpr(op.b) as i64).wrapping_shr(sh)) as u64;
            cpu.write_gpr(op.c, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }

        // ---- HI / LO / Multiply / Divide ----
        OpKind::Mfhi => {
            cpu.write_gpr(op.c, cpu.hi);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Mthi => {
            cpu.hi = cpu.read_gpr(op.a);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Mflo => {
            cpu.write_gpr(op.c, cpu.lo);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Mtlo => {
            cpu.lo = cpu.read_gpr(op.a);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Mult => {
            let a = cpu.read_gpr(op.a) as i32 as i64;
            let b = cpu.read_gpr(op.b) as i32 as i64;
            let prod = a.wrapping_mul(b) as u64;
            cpu.lo = sext32(prod as u32);
            cpu.hi = sext32((prod >> 32) as u32);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Multu => {
            let a = u64::from(cpu.read_gpr(op.a) as u32);
            let b = u64::from(cpu.read_gpr(op.b) as u32);
            let prod = a.wrapping_mul(b);
            cpu.lo = sext32(prod as u32);
            cpu.hi = sext32((prod >> 32) as u32);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Div => {
            let num = cpu.read_gpr(op.a) as i32;
            let den = cpu.read_gpr(op.b) as i32;
            if den == 0 {
                cpu.lo = if num < 0 { 1 } else { u64::MAX };
                cpu.hi = sext32(num as u32);
            } else if num == i32::MIN && den == -1 {
                cpu.lo = sext32(i32::MIN as u32);
                cpu.hi = 0;
            } else {
                cpu.lo = sext32((num / den) as u32);
                cpu.hi = sext32((num % den) as u32);
            }
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Divu => {
            let num = cpu.read_gpr(op.a) as u32;
            let den = cpu.read_gpr(op.b) as u32;
            if let Some(q) = num.checked_div(den) {
                cpu.lo = sext32(q);
                cpu.hi = sext32(num % den);
            } else {
                cpu.lo = u64::MAX;
                cpu.hi = sext32(num);
            }
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dmult => {
            require_64bit!();
            let a = cpu.read_gpr(op.a) as i64 as i128;
            let b = cpu.read_gpr(op.b) as i64 as i128;
            let prod = a.wrapping_mul(b) as u128;
            cpu.lo = prod as u64;
            cpu.hi = (prod >> 64) as u64;
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dmultu => {
            require_64bit!();
            let a = u128::from(cpu.read_gpr(op.a));
            let b = u128::from(cpu.read_gpr(op.b));
            let prod = a.wrapping_mul(b);
            cpu.lo = prod as u64;
            cpu.hi = (prod >> 64) as u64;
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Ddiv => {
            require_64bit!();
            let num = cpu.read_gpr(op.a) as i64;
            let den = cpu.read_gpr(op.b) as i64;
            if den == 0 {
                cpu.lo = if num < 0 { 1 } else { u64::MAX };
                cpu.hi = num as u64;
            } else if num == i64::MIN && den == -1 {
                cpu.lo = i64::MIN as u64;
                cpu.hi = 0;
            } else {
                cpu.lo = (num / den) as u64;
                cpu.hi = (num % den) as u64;
            }
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Ddivu => {
            require_64bit!();
            let num = cpu.read_gpr(op.a);
            let den = cpu.read_gpr(op.b);
            if let Some(q) = num.checked_div(den) {
                cpu.lo = q;
                cpu.hi = num % den;
            } else {
                cpu.lo = u64::MAX;
                cpu.hi = num;
            }
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }

        // ---- Jumps & Branches ----
        OpKind::J => {
            let target = (branch_delay_pc & 0xFFFF_FFFF_F000_0000) | u64::from(op.imm);
            finish_branch(cpu, branch_delay_pc, target, true)
        }
        OpKind::Jal => {
            let target = (branch_delay_pc & 0xFFFF_FFFF_F000_0000) | u64::from(op.imm);
            cpu.write_gpr(31, insn_pc.wrapping_add(8));
            finish_branch(cpu, branch_delay_pc, target, true)
        }
        OpKind::Jr => {
            let target = cpu.read_gpr(op.a);
            finish_branch(cpu, branch_delay_pc, target, true)
        }
        OpKind::Jalr => {
            let target = cpu.read_gpr(op.a);
            cpu.write_gpr(op.c, insn_pc.wrapping_add(8));
            finish_branch(cpu, branch_delay_pc, target, true)
        }
        OpKind::Beq => {
            let taken = cpu.read_gpr(op.a) == cpu.read_gpr(op.b);
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Bne => {
            let taken = cpu.read_gpr(op.a) != cpu.read_gpr(op.b);
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Blez => {
            let taken = (cpu.read_gpr(op.a) as i64) <= 0;
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Bgtz => {
            let taken = (cpu.read_gpr(op.a) as i64) > 0;
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Bltz => {
            let taken = (cpu.read_gpr(op.a) as i64) < 0;
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Bgez => {
            let taken = (cpu.read_gpr(op.a) as i64) >= 0;
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Bltzal => {
            let taken = (cpu.read_gpr(op.a) as i64) < 0;
            cpu.write_gpr(31, insn_pc.wrapping_add(8));
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Bgezal => {
            let taken = (cpu.read_gpr(op.a) as i64) >= 0;
            cpu.write_gpr(31, insn_pc.wrapping_add(8));
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Beql => {
            let taken = cpu.read_gpr(op.a) == cpu.read_gpr(op.b);
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch_likely(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Bnel => {
            let taken = cpu.read_gpr(op.a) != cpu.read_gpr(op.b);
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch_likely(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Blezl => {
            let taken = (cpu.read_gpr(op.a) as i64) <= 0;
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch_likely(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Bgtzl => {
            let taken = (cpu.read_gpr(op.a) as i64) > 0;
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch_likely(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Bltzl => {
            let taken = (cpu.read_gpr(op.a) as i64) < 0;
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch_likely(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Bgezl => {
            let taken = (cpu.read_gpr(op.a) as i64) >= 0;
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch_likely(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Bltzall => {
            let taken = (cpu.read_gpr(op.a) as i64) < 0;
            cpu.write_gpr(31, insn_pc.wrapping_add(8));
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch_likely(cpu, branch_delay_pc, target, taken)
        }
        OpKind::Bgezall => {
            let taken = (cpu.read_gpr(op.a) as i64) >= 0;
            cpu.write_gpr(31, insn_pc.wrapping_add(8));
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            finish_branch_likely(cpu, branch_delay_pc, target, taken)
        }

        // ---- Integer Loads ----
        OpKind::Lb => {
            let vaddr = eff_vaddr(cpu, op);
            let tr = match cpu.cop0.translate(vaddr, AccessType::Load) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let v = (bus.read8(tr.paddr) as i8 as i64) as u64;
            cpu.write_gpr(op.b, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Lbu => {
            let vaddr = eff_vaddr(cpu, op);
            let tr = match cpu.cop0.translate(vaddr, AccessType::Load) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let v = u64::from(bus.read8(tr.paddr));
            cpu.write_gpr(op.b, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Lh => {
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 1) != 0 {
                return raise_addr_error(cpu, vaddr, false, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Load) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let v = (bus.read16(tr.paddr) as i16 as i64) as u64;
            cpu.write_gpr(op.b, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Lhu => {
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 1) != 0 {
                return raise_addr_error(cpu, vaddr, false, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Load) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let v = u64::from(bus.read16(tr.paddr));
            cpu.write_gpr(op.b, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Lw => {
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 3) != 0 {
                return raise_addr_error(cpu, vaddr, false, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Load) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let v = sext32(bus.read32(tr.paddr));
            cpu.write_gpr(op.b, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Lwu => {
            require_64bit!();
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 3) != 0 {
                return raise_addr_error(cpu, vaddr, false, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Load) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let v = u64::from(bus.read32(tr.paddr));
            cpu.write_gpr(op.b, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Ld => {
            require_64bit!();
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 7) != 0 {
                return raise_addr_error(cpu, vaddr, false, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Load) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let v = bus.read64(tr.paddr);
            cpu.write_gpr(op.b, v);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }

        // ---- Unaligned Big-Endian Loads (`LWL`, `LWR`, `LDL`, `LDR`) ----
        OpKind::Lwl => {
            let vaddr = eff_vaddr(cpu, op);
            let tr = match cpu.cop0.translate(vaddr & !3, AccessType::Load) {
                Ok(t) => t,
                Err(f) => {
                    let mut f = f;
                    f.vaddr = vaddr;
                    return raise_translation_fault(cpu, f, insn_pc, in_delay_slot);
                }
            };
            let word = bus.read32(tr.paddr);
            let rt32 = cpu.read_gpr(op.b) as u32;
            let shift = ((vaddr & 3) as u32) * 8;
            let mask = if shift == 0 {
                0
            } else {
                (1u32 << shift) - 1
            };
            let res32 = (rt32 & mask) | (word << shift);
            cpu.write_gpr(op.b, sext32(res32));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Lwr => {
            let vaddr = eff_vaddr(cpu, op);
            let tr = match cpu.cop0.translate(vaddr & !3, AccessType::Load) {
                Ok(t) => t,
                Err(f) => {
                    let mut f = f;
                    f.vaddr = vaddr;
                    return raise_translation_fault(cpu, f, insn_pc, in_delay_slot);
                }
            };
            let word = bus.read32(tr.paddr);
            let rt32 = cpu.read_gpr(op.b) as u32;
            let off = (vaddr & 3) as u32;
            let shift = (3 - off) * 8;
            let mask = if off == 3 {
                0
            } else {
                u32::MAX << ((off + 1) * 8)
            };
            let res32 = (rt32 & mask) | (word >> shift);
            cpu.write_gpr(op.b, sext32(res32));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Ldl => {
            require_64bit!();
            let vaddr = eff_vaddr(cpu, op);
            let tr = match cpu.cop0.translate(vaddr & !7, AccessType::Load) {
                Ok(t) => t,
                Err(f) => {
                    let mut f = f;
                    f.vaddr = vaddr;
                    return raise_translation_fault(cpu, f, insn_pc, in_delay_slot);
                }
            };
            let dword = bus.read64(tr.paddr);
            let rt64 = cpu.read_gpr(op.b);
            let shift = ((vaddr & 7) as u32) * 8;
            let mask = if shift == 0 {
                0
            } else {
                (1u64 << shift) - 1
            };
            cpu.write_gpr(op.b, (rt64 & mask) | (dword << shift));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Ldr => {
            require_64bit!();
            let vaddr = eff_vaddr(cpu, op);
            let tr = match cpu.cop0.translate(vaddr & !7, AccessType::Load) {
                Ok(t) => t,
                Err(f) => {
                    let mut f = f;
                    f.vaddr = vaddr;
                    return raise_translation_fault(cpu, f, insn_pc, in_delay_slot);
                }
            };
            let dword = bus.read64(tr.paddr);
            let rt64 = cpu.read_gpr(op.b);
            let off = (vaddr & 7) as u32;
            let shift = (7 - off) * 8;
            let mask = if off == 7 {
                0
            } else {
                u64::MAX << ((off + 1) * 8)
            };
            cpu.write_gpr(op.b, (rt64 & mask) | (dword >> shift));
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }

        // ---- Load-Linked (`LL`, `LLD`) ----
        OpKind::Ll => {
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 3) != 0 {
                return raise_addr_error(cpu, vaddr, false, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Load) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let v = sext32(bus.read32(tr.paddr));
            cpu.write_gpr(op.b, v);
            cpu.ll_bit = true;
            cpu.cop0.regs[crate::cop0::reg::LL_ADDR as usize] = u64::from(tr.paddr >> 4);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Lld => {
            require_64bit!();
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 7) != 0 {
                return raise_addr_error(cpu, vaddr, false, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Load) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let v = bus.read64(tr.paddr);
            cpu.write_gpr(op.b, v);
            cpu.ll_bit = true;
            cpu.cop0.regs[crate::cop0::reg::LL_ADDR as usize] = u64::from(tr.paddr >> 4);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }

        // ---- Integer Stores ----
        OpKind::Sb => {
            let vaddr = eff_vaddr(cpu, op);
            let tr = match cpu.cop0.translate(vaddr, AccessType::Store) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            bus.write8(tr.paddr, cpu.read_gpr(op.b) as u8);
            finish_sequential(cpu, next_pc, in_delay_slot, Some(StoreSpan::single(tr.paddr)))
        }
        OpKind::Sh => {
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 1) != 0 {
                return raise_addr_error(cpu, vaddr, true, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Store) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            bus.write16(tr.paddr, cpu.read_gpr(op.b) as u16);
            finish_sequential(
                cpu,
                next_pc,
                in_delay_slot,
                Some(StoreSpan::range(tr.paddr, tr.paddr.wrapping_add(1))),
            )
        }
        OpKind::Sw => {
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 3) != 0 {
                return raise_addr_error(cpu, vaddr, true, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Store) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            bus.write32(tr.paddr, cpu.read_gpr(op.b) as u32);
            finish_sequential(
                cpu,
                next_pc,
                in_delay_slot,
                Some(StoreSpan::range(tr.paddr, tr.paddr.wrapping_add(3))),
            )
        }
        OpKind::Sd => {
            require_64bit!();
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 7) != 0 {
                return raise_addr_error(cpu, vaddr, true, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Store) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            bus.write64(tr.paddr, cpu.read_gpr(op.b));
            finish_sequential(
                cpu,
                next_pc,
                in_delay_slot,
                Some(StoreSpan::range(tr.paddr, tr.paddr.wrapping_add(7))),
            )
        }

        // ---- Unaligned Big-Endian Stores (`SWL`, `SWR`, `SDL`, `SDR`) ----
        OpKind::Swl => {
            let vaddr = eff_vaddr(cpu, op);
            let tr = match cpu.cop0.translate(vaddr & !3, AccessType::Store) {
                Ok(t) => t,
                Err(f) => {
                    let mut f = f;
                    f.vaddr = vaddr;
                    return raise_translation_fault(cpu, f, insn_pc, in_delay_slot);
                }
            };
            let word = bus.read32(tr.paddr);
            let rt32 = cpu.read_gpr(op.b) as u32;
            let shift = ((vaddr & 3) as u32) * 8;
            let mask = if shift == 0 {
                0
            } else {
                u32::MAX << (32 - shift)
            };
            bus.write32(tr.paddr, (word & mask) | (rt32 >> shift));
            finish_sequential(
                cpu,
                next_pc,
                in_delay_slot,
                Some(StoreSpan::range(tr.paddr, tr.paddr.wrapping_add(3))),
            )
        }
        OpKind::Swr => {
            let vaddr = eff_vaddr(cpu, op);
            let tr = match cpu.cop0.translate(vaddr & !3, AccessType::Store) {
                Ok(t) => t,
                Err(f) => {
                    let mut f = f;
                    f.vaddr = vaddr;
                    return raise_translation_fault(cpu, f, insn_pc, in_delay_slot);
                }
            };
            let word = bus.read32(tr.paddr);
            let rt32 = cpu.read_gpr(op.b) as u32;
            let off = (vaddr & 3) as u32;
            let shift = (3 - off) * 8;
            let mask = if shift == 0 {
                0
            } else {
                (1u32 << shift) - 1
            };
            bus.write32(tr.paddr, (word & mask) | (rt32 << shift));
            finish_sequential(
                cpu,
                next_pc,
                in_delay_slot,
                Some(StoreSpan::range(tr.paddr, tr.paddr.wrapping_add(3))),
            )
        }
        OpKind::Sdl => {
            require_64bit!();
            let vaddr = eff_vaddr(cpu, op);
            let tr = match cpu.cop0.translate(vaddr & !7, AccessType::Store) {
                Ok(t) => t,
                Err(f) => {
                    let mut f = f;
                    f.vaddr = vaddr;
                    return raise_translation_fault(cpu, f, insn_pc, in_delay_slot);
                }
            };
            let dword = bus.read64(tr.paddr);
            let rt64 = cpu.read_gpr(op.b);
            let shift = ((vaddr & 7) as u32) * 8;
            let mask = if shift == 0 {
                0
            } else {
                u64::MAX << (64 - shift)
            };
            bus.write64(tr.paddr, (dword & mask) | (rt64 >> shift));
            finish_sequential(
                cpu,
                next_pc,
                in_delay_slot,
                Some(StoreSpan::range(tr.paddr, tr.paddr.wrapping_add(7))),
            )
        }
        OpKind::Sdr => {
            require_64bit!();
            let vaddr = eff_vaddr(cpu, op);
            let tr = match cpu.cop0.translate(vaddr & !7, AccessType::Store) {
                Ok(t) => t,
                Err(f) => {
                    let mut f = f;
                    f.vaddr = vaddr;
                    return raise_translation_fault(cpu, f, insn_pc, in_delay_slot);
                }
            };
            let dword = bus.read64(tr.paddr);
            let rt64 = cpu.read_gpr(op.b);
            let off = (vaddr & 7) as u32;
            let shift = (7 - off) * 8;
            let mask = if shift == 0 {
                0
            } else {
                (1u64 << shift) - 1
            };
            bus.write64(tr.paddr, (dword & mask) | (rt64 << shift));
            finish_sequential(
                cpu,
                next_pc,
                in_delay_slot,
                Some(StoreSpan::range(tr.paddr, tr.paddr.wrapping_add(7))),
            )
        }

        // ---- Store-Conditional (`SC`, `SCD`) ----
        OpKind::Sc => {
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 3) != 0 {
                return raise_addr_error(cpu, vaddr, true, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Store) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let span = if cpu.ll_bit {
                bus.write32(tr.paddr, cpu.read_gpr(op.b) as u32);
                cpu.write_gpr(op.b, 1);
                cpu.ll_bit = false;
                Some(StoreSpan::range(tr.paddr, tr.paddr.wrapping_add(3)))
            } else {
                cpu.write_gpr(op.b, 0);
                None
            };
            finish_sequential(cpu, next_pc, in_delay_slot, span)
        }
        OpKind::Scd => {
            require_64bit!();
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 7) != 0 {
                return raise_addr_error(cpu, vaddr, true, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Store) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let span = if cpu.ll_bit {
                bus.write64(tr.paddr, cpu.read_gpr(op.b));
                cpu.write_gpr(op.b, 1);
                cpu.ll_bit = false;
                Some(StoreSpan::range(tr.paddr, tr.paddr.wrapping_add(7)))
            } else {
                cpu.write_gpr(op.b, 0);
                None
            };
            finish_sequential(cpu, next_pc, in_delay_slot, span)
        }

        // ---- System / Traps / Cache / COP0 / TLB ----
        OpKind::Syscall => trap_general!(ExceptionCode::Syscall),
        OpKind::Break => trap_general!(ExceptionCode::Breakpoint),

        OpKind::TrapReg => {
            let a = cpu.read_gpr(op.a);
            let b = cpu.read_gpr(op.b);
            let triggered = match op.sub {
                0x30 => (a as i64) >= (b as i64), // TGE
                0x31 => a >= b,                   // TGEU
                0x32 => (a as i64) < (b as i64),  // TLT
                0x33 => a < b,                    // TLTU
                0x34 => a == b,                   // TEQ
                0x36 => a != b,                   // TNE
                _ => false,
            };
            if triggered {
                trap_general!(ExceptionCode::Trap);
            }
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::TrapImm => {
            let a = cpu.read_gpr(op.a);
            let b = sext32(op.imm);
            let triggered = match op.sub {
                0x08 => (a as i64) >= (b as i64), // TGEI
                0x09 => a >= b,                   // TGEIU
                0x0A => (a as i64) < (b as i64),  // TLTI
                0x0B => a < b,                    // TLTIU
                0x0C => a == b,                   // TEQI
                0x0E => a != b,                   // TNEI
                _ => false,
            };
            if triggered {
                trap_general!(ExceptionCode::Trap);
            }
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }

        OpKind::Cache => {
            require_cop0!();
            let vaddr = eff_vaddr(cpu, op);
            let cache_op = op.b;
            let action = (cache_op >> 2) & 7;
            // Hit-based cache operations (actions 3..=6) translate vaddr; index-based (0..=2) use index directly.
            let paddr = if action >= 3 {
                match cpu.cop0.translate(vaddr, AccessType::Load) {
                    Ok(t) => t.paddr,
                    Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
                }
            } else {
                (vaddr as u32) & 0x1FFF_FFFF
            };
            if cpu.cop0.apply_cache_op(cache_op, vaddr, paddr) {
                cpu.icache_epoch = cpu.icache_epoch.wrapping_add(1);
            }
            bus.on_cache_op(cache_op, vaddr, paddr);
            let mut res = finish_sequential(cpu, next_pc, in_delay_slot, None);
            res.broke_block = true;
            res
        }

        OpKind::Mfc0 => {
            require_cop0!();
            let val = sext32(cpu.cop0.read32(op.c));
            cpu.write_gpr(op.b, val);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dmfc0 => {
            require_cop0!();
            require_64bit!();
            let val = cpu.cop0.read64(op.c);
            cpu.write_gpr(op.b, val);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Mtc0 => {
            require_cop0!();
            let prev_tlb_epoch = cpu.cop0.tlb_epoch;
            let val = cpu.read_gpr(op.b) as u32;
            cpu.cop0.write32(op.c, val);
            if cpu.cop0.tlb_epoch != prev_tlb_epoch {
                bus.on_tlb_change(cpu.cop0.tlb_epoch);
            }
            let mut res = finish_sequential(cpu, next_pc, in_delay_slot, None);
            res.broke_block = true;
            res
        }
        OpKind::Dmtc0 => {
            require_cop0!();
            require_64bit!();
            let prev_tlb_epoch = cpu.cop0.tlb_epoch;
            let val = cpu.read_gpr(op.b);
            cpu.cop0.write64(op.c, val);
            if cpu.cop0.tlb_epoch != prev_tlb_epoch {
                bus.on_tlb_change(cpu.cop0.tlb_epoch);
            }
            let mut res = finish_sequential(cpu, next_pc, in_delay_slot, None);
            res.broke_block = true;
            res
        }

        OpKind::Tlbr => {
            require_cop0!();
            cpu.cop0.tlb_read();
            let mut res = finish_sequential(cpu, next_pc, in_delay_slot, None);
            res.broke_block = true;
            res
        }
        OpKind::Tlbwi => {
            require_cop0!();
            cpu.cop0.tlb_write_indexed();
            bus.on_tlb_change(cpu.cop0.tlb_epoch);
            let mut res = finish_sequential(cpu, next_pc, in_delay_slot, None);
            res.broke_block = true;
            res
        }
        OpKind::Tlbwr => {
            require_cop0!();
            cpu.cop0.tlb_write_random();
            bus.on_tlb_change(cpu.cop0.tlb_epoch);
            let mut res = finish_sequential(cpu, next_pc, in_delay_slot, None);
            res.broke_block = true;
            res
        }
        OpKind::Tlbp => {
            require_cop0!();
            cpu.cop0.tlb_probe();
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Eret => {
            require_cop0!();
            cpu.pc = cpu.cop0.eret();
            cpu.in_delay_slot = false;
            cpu.delay_slot_pc = 0;
            cpu.ll_bit = false;
            cpu.advance_cycles(1);
            ExecResult::control(false)
        }

        // ---- COP1 FPU Loads / Stores / Transfers / Branches / Ops ----
        OpKind::Lwc1 => {
            require_cop1!();
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 3) != 0 {
                return raise_addr_error(cpu, vaddr, false, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Load) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let word = bus.read32(tr.paddr);
            let fr = cpu.cop0.fr_mode();
            cpu.cop1.write_f32_bits(op.b as usize, fr, word);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Ldc1 => {
            require_cop1!();
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 7) != 0 {
                return raise_addr_error(cpu, vaddr, false, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Load) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let dword = bus.read64(tr.paddr);
            let fr = cpu.cop0.fr_mode();
            cpu.cop1.write_f64_bits(op.b as usize, fr, dword);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Swc1 => {
            require_cop1!();
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 3) != 0 {
                return raise_addr_error(cpu, vaddr, true, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Store) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let fr = cpu.cop0.fr_mode();
            let word = cpu.cop1.read_f32_bits(op.b as usize, fr);
            bus.write32(tr.paddr, word);
            finish_sequential(
                cpu,
                next_pc,
                in_delay_slot,
                Some(StoreSpan::range(tr.paddr, tr.paddr.wrapping_add(3))),
            )
        }
        OpKind::Sdc1 => {
            require_cop1!();
            let vaddr = eff_vaddr(cpu, op);
            if (vaddr & 7) != 0 {
                return raise_addr_error(cpu, vaddr, true, insn_pc, in_delay_slot);
            }
            let tr = match cpu.cop0.translate(vaddr, AccessType::Store) {
                Ok(t) => t,
                Err(f) => return raise_translation_fault(cpu, f, insn_pc, in_delay_slot),
            };
            let fr = cpu.cop0.fr_mode();
            let dword = cpu.cop1.read_f64_bits(op.b as usize, fr);
            bus.write64(tr.paddr, dword);
            finish_sequential(
                cpu,
                next_pc,
                in_delay_slot,
                Some(StoreSpan::range(tr.paddr, tr.paddr.wrapping_add(7))),
            )
        }
        OpKind::Mfc1 => {
            require_cop1!();
            let fr = cpu.cop0.fr_mode();
            let val = sext32(cpu.cop1.read_f32_bits(op.a as usize, fr));
            cpu.write_gpr(op.b, val);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dmfc1 => {
            require_cop1!();
            require_64bit!();
            let fr = cpu.cop0.fr_mode();
            let val = cpu.cop1.read_f64_bits(op.a as usize, fr);
            cpu.write_gpr(op.b, val);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Cfc1 => {
            require_cop1!();
            let val = sext32(cpu.cop1.read_fcr(op.a as usize));
            cpu.write_gpr(op.b, val);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Mtc1 => {
            require_cop1!();
            let fr = cpu.cop0.fr_mode();
            let val = cpu.read_gpr(op.b) as u32;
            cpu.cop1.write_f32_bits(op.a as usize, fr, val);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Dmtc1 => {
            require_cop1!();
            require_64bit!();
            let fr = cpu.cop0.fr_mode();
            let val = cpu.read_gpr(op.b);
            cpu.cop1.write_f64_bits(op.a as usize, fr, val);
            finish_sequential(cpu, next_pc, in_delay_slot, None)
        }
        OpKind::Ctc1 => {
            require_cop1!();
            let val = cpu.read_gpr(op.b) as u32;
            if cpu.cop1.write_fcr(op.a as usize, val) {
                trap_general!(ExceptionCode::FloatingPoint);
            }
            let mut res = finish_sequential(cpu, next_pc, in_delay_slot, None);
            res.broke_block = true;
            res
        }
        OpKind::Bc1 => {
            require_cop1!();
            let want_true = (op.sub & 1) != 0;
            let likely = (op.sub & 2) != 0;
            let taken = cpu.cop1.cond() == want_true;
            let target = branch_delay_pc.wrapping_add(sext32(op.imm));
            if likely {
                finish_branch_likely(cpu, branch_delay_pc, target, taken)
            } else {
                finish_branch(cpu, branch_delay_pc, target, taken)
            }
        }
        OpKind::Cop1FmtS => {
            require_cop1!();
            let fr = cpu.cop0.fr_mode();
            match cpu
                .cop1
                .exec_fmt_s(op.sub, op.c as usize, op.a as usize, op.b as usize, fr)
            {
                FpuExecOutcome::Ok => finish_sequential(cpu, next_pc, in_delay_slot, None),
                FpuExecOutcome::Trap => trap_general!(ExceptionCode::FloatingPoint),
                FpuExecOutcome::Reserved => trap_general!(ExceptionCode::ReservedInstruction),
            }
        }
        OpKind::Cop1FmtD => {
            require_cop1!();
            let fr = cpu.cop0.fr_mode();
            match cpu
                .cop1
                .exec_fmt_d(op.sub, op.c as usize, op.a as usize, op.b as usize, fr)
            {
                FpuExecOutcome::Ok => finish_sequential(cpu, next_pc, in_delay_slot, None),
                FpuExecOutcome::Trap => trap_general!(ExceptionCode::FloatingPoint),
                FpuExecOutcome::Reserved => trap_general!(ExceptionCode::ReservedInstruction),
            }
        }
        OpKind::Cop1FmtW => {
            require_cop1!();
            let fr = cpu.cop0.fr_mode();
            match cpu
                .cop1
                .exec_fmt_w(op.sub, op.c as usize, op.a as usize, fr)
            {
                FpuExecOutcome::Ok => finish_sequential(cpu, next_pc, in_delay_slot, None),
                FpuExecOutcome::Trap => trap_general!(ExceptionCode::FloatingPoint),
                FpuExecOutcome::Reserved => trap_general!(ExceptionCode::ReservedInstruction),
            }
        }
        OpKind::Cop1FmtL => {
            require_cop1!();
            let fr = cpu.cop0.fr_mode();
            match cpu
                .cop1
                .exec_fmt_l(op.sub, op.c as usize, op.a as usize, fr)
            {
                FpuExecOutcome::Ok => finish_sequential(cpu, next_pc, in_delay_slot, None),
                FpuExecOutcome::Trap => trap_general!(ExceptionCode::FloatingPoint),
                FpuExecOutcome::Reserved => trap_general!(ExceptionCode::ReservedInstruction),
            }
        }
    }
}
