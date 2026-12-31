// SPDX-License-Identifier: MIT
//! Complete 8086/8088, NEC V30, 80286, and 80386DX + x87 variable-length
//! instruction decoder producing compact [`DecodedInsn`] records shared across
//! single-step execution, Stage 1 [`crate::DecodedBlockCache`], and [`crate::disasm`].

use crate::mmu::{CpuResult, X86Fault};
use crate::state::{seg, CpuModel};

/// Prefix bitflags captured inside [`DecodedInsn::prefixes`].
pub mod pfx {
    pub const LOCK: u8 = 1 << 0;
    pub const REPNE: u8 = 1 << 1;
    pub const REPE: u8 = 1 << 2;
    pub const SEG_OVERRIDE: u8 = 1 << 3;
    pub const OP_SIZE: u8 = 1 << 4;
    pub const ADDR_SIZE: u8 = 1 << 5;
    /// NEC V30 `REPNC` (`0x64`) / `REPC` (`0x65`).
    pub const V30_REPNC: u8 = 1 << 6;
    pub const V30_REPC: u8 = 1 << 7;
}

/// Decoded instruction classification flags for Stage 1 block cache & JIT lowering.
pub mod insn_flag {
    /// Terminates a basic block (control transfer, mode change, HLT, INT, IRET, REP, I/O).
    pub const TERMINATOR: u8 = 1 << 0;
    /// Instruction may write guest memory (requires SMC dirty-page check).
    pub const MAY_STORE: u8 = 1 << 1;
    /// Two-byte `0x0F` opcode space.
    pub const EXT_0F: u8 = 1 << 2;
    /// Instruction has a valid ModR/M byte.
    pub const HAS_MODRM: u8 = 1 << 3;
    /// Instruction has a valid 32-bit SIB byte.
    pub const HAS_SIB: u8 = 1 << 4;
    /// Eligible for direct Stage 2 `jit-wasm` integer lowering.
    pub const JIT_SUPPORTED: u8 = 1 << 5;
}

/// Compact pre-decoded x86 instruction shared by interpreter, Stage 1 block cache,
/// JIT lowering, and disassembler.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedInsn {
    /// Total encoded length in bytes (`1..=15`).
    pub len: u8,
    /// Primary opcode byte (or second byte when `insn_flag::EXT_0F` is set).
    pub opcode: u8,
    /// Prefix flags (`pfx::*`).
    pub prefixes: u8,
    /// Segment override index (`seg::ES..seg::GS`) when `pfx::SEG_OVERRIDE` is set.
    pub seg_override: u8,
    /// Effective operand size is 32-bit (`false` = 16-bit).
    pub op32: bool,
    /// Effective address size is 32-bit (`false` = 16-bit).
    pub addr32: bool,
    /// ModR/M byte (valid if `insn_flag::HAS_MODRM`).
    pub modrm: u8,
    /// SIB byte (valid if `insn_flag::HAS_SIB`).
    pub sib: u8,
    /// Classification flags (`insn_flag::*`).
    pub flags: u8,
    /// Sign-extended or direct displacement (`disp8` / `disp16` / `disp32`).
    pub disp: u32,
    /// Primary immediate operand (or near/far jump offset).
    pub imm: u32,
    /// Secondary immediate operand (far pointer segment selector, `ENTER` nesting level, etc.).
    pub imm2: u16,
}

impl DecodedInsn {
    /// Empty NOP placeholder for fixed-size block arrays.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            len: 1,
            opcode: 0x90,
            prefixes: 0,
            seg_override: 0,
            op32: false,
            addr32: false,
            modrm: 0,
            sib: 0,
            flags: insn_flag::JIT_SUPPORTED,
            disp: 0,
            imm: 0,
            imm2: 0,
        }
    }

    #[inline(always)]
    pub const fn is_0f(self) -> bool {
        (self.flags & insn_flag::EXT_0F) != 0
    }

    #[inline(always)]
    pub const fn has_modrm(self) -> bool {
        (self.flags & insn_flag::HAS_MODRM) != 0
    }

    #[inline(always)]
    pub const fn has_sib(self) -> bool {
        (self.flags & insn_flag::HAS_SIB) != 0
    }

    #[inline(always)]
    pub const fn is_terminator(self) -> bool {
        (self.flags & insn_flag::TERMINATOR) != 0
    }

    #[inline(always)]
    pub const fn may_store(self) -> bool {
        (self.flags & insn_flag::MAY_STORE) != 0
    }

    #[inline(always)]
    pub const fn is_jit_supported(self) -> bool {
        (self.flags & insn_flag::JIT_SUPPORTED) != 0
    }

    #[inline(always)]
    pub const fn seg_override_opt(self) -> Option<usize> {
        if (self.prefixes & pfx::SEG_OVERRIDE) != 0 {
            Some(self.seg_override as usize)
        } else {
            None
        }
    }

    /// True if this instruction is a pure unconditional self-jump (`JMP rel8/16/32` with offset `-len`).
    #[inline]
    pub const fn is_self_spin_jmp(self) -> bool {
        if self.is_0f() || self.prefixes != 0 {
            return false;
        }
        match self.opcode {
            0xEB => (self.imm as i32) == -(self.len as i32),
            0xE9 => {
                if self.op32 {
                    (self.imm as i32) == -(self.len as i32)
                } else {
                    (self.imm as i16 as i32) == -(self.len as i32)
                }
            }
            _ => false,
        }
    }
}

/// Helper reader tracking byte length limit (15 bytes on 386+).
struct Fetcher<F> {
    f: F,
    offset: u32,
    count: u8,
    max_len: u8,
    mask16: bool,
}

impl<F: FnMut(u32) -> CpuResult<u8>> Fetcher<F> {
    #[inline]
    fn next_u8(&mut self) -> CpuResult<u8> {
        if self.count >= self.max_len {
            return Err(X86Fault::GeneralProtection(0));
        }
        let off = if self.mask16 {
            self.offset & 0xFFFF
        } else {
            self.offset
        };
        let b = (self.f)(off)?;
        self.offset = self.offset.wrapping_add(1);
        self.count += 1;
        Ok(b)
    }

    #[inline]
    fn next_u16(&mut self) -> CpuResult<u16> {
        let lo = self.next_u8()?;
        let hi = self.next_u8()?;
        Ok(u16::from_le_bytes([lo, hi]))
    }

    #[inline]
    fn next_u32(&mut self) -> CpuResult<u32> {
        let b0 = self.next_u8()?;
        let b1 = self.next_u8()?;
        let b2 = self.next_u8()?;
        let b3 = self.next_u8()?;
        Ok(u32::from_le_bytes([b0, b1, b2, b3]))
    }
}

/// Decode one complete x86 instruction starting at `start_eip`.
pub fn decode_insn<F: FnMut(u32) -> CpuResult<u8>>(
    model: CpuModel,
    default_32: bool,
    start_eip: u32,
    fetch: F,
) -> CpuResult<DecodedInsn> {
    let mut r = Fetcher {
        f: fetch,
        offset: start_eip,
        count: 0,
        max_len: if model.has_pm() { 15 } else { 64 },
        mask16: !default_32,
    };

    let mut prefixes = 0u8;
    let mut seg_override = 0u8;
    let mut op_override = false;
    let mut addr_override = false;

    // 1. Consume prefix bytes.
    let first_op = loop {
        let b = r.next_u8()?;
        match b {
            0x26 => {
                prefixes |= pfx::SEG_OVERRIDE;
                seg_override = seg::ES as u8;
            }
            0x2E => {
                prefixes |= pfx::SEG_OVERRIDE;
                seg_override = seg::CS as u8;
            }
            0x36 => {
                prefixes |= pfx::SEG_OVERRIDE;
                seg_override = seg::SS as u8;
            }
            0x3E => {
                prefixes |= pfx::SEG_OVERRIDE;
                seg_override = seg::DS as u8;
            }
            0x64 if model.is_386() => {
                prefixes |= pfx::SEG_OVERRIDE;
                seg_override = seg::FS as u8;
            }
            0x65 if model.is_386() => {
                prefixes |= pfx::SEG_OVERRIDE;
                seg_override = seg::GS as u8;
            }
            0x64 if model.is_v30() => {
                prefixes |= pfx::V30_REPNC;
            }
            0x65 if model.is_v30() => {
                prefixes |= pfx::V30_REPC;
            }
            0x66 if model.is_386() => {
                prefixes |= pfx::OP_SIZE;
                op_override = true;
            }
            0x67 if model.is_386() => {
                prefixes |= pfx::ADDR_SIZE;
                addr_override = true;
            }
            0xF0 => {
                prefixes |= pfx::LOCK;
            }
            0xF2 => {
                prefixes = (prefixes & !pfx::REPE) | pfx::REPNE;
            }
            0xF3 => {
                prefixes = (prefixes & !pfx::REPNE) | pfx::REPE;
            }
            _ => break b,
        }
    };

    let op32 = model.is_386() && (default_32 ^ op_override);
    let addr32 = model.is_386() && (default_32 ^ addr_override);

    let mut insn = DecodedInsn {
        len: 0,
        opcode: first_op,
        prefixes,
        seg_override,
        op32,
        addr32,
        modrm: 0,
        sib: 0,
        flags: 0,
        disp: 0,
        imm: 0,
        imm2: 0,
    };

    // 2. Two-byte `0x0F` prefix (legacy V30, 286, 386 — on 8086/8088, `0x0F` is 1-byte `POP CS`;
    // on NEC V30MZ, legacy V30 `0x0F` extensions do not exist and `0x0F` faults `#UD`).
    if first_op == 0x0F && (model.is_v30() || model.has_pm()) {
        insn.flags |= insn_flag::EXT_0F;
        let op2 = r.next_u8()?;
        insn.opcode = op2;
        if model.is_v30() {
            decode_v30_0f(&mut r, &mut insn)?;
        } else {
            decode_286_386_0f(&mut r, model, &mut insn)?;
        }
        insn.len = r.count;
        return Ok(insn);
    }

    // 3. One-byte opcode decode (`0x00..=0xFF`).
    decode_primary(&mut r, model, &mut insn)?;
    insn.len = r.count;
    Ok(insn)
}

fn decode_modrm<F: FnMut(u32) -> CpuResult<u8>>(
    r: &mut Fetcher<F>,
    insn: &mut DecodedInsn,
) -> CpuResult<()> {
    let modrm = r.next_u8()?;
    insn.modrm = modrm;
    insn.flags |= insn_flag::HAS_MODRM;

    let m = modrm >> 6;
    let rm = modrm & 7;
    if m == 3 {
        return Ok(());
    }

    if insn.addr32 {
        if rm == 4 {
            let sib = r.next_u8()?;
            insn.sib = sib;
            insn.flags |= insn_flag::HAS_SIB;
            let base = sib & 7;
            match m {
                0 if base == 5 => {
                    insn.disp = r.next_u32()?;
                }
                1 => {
                    insn.disp = (r.next_u8()? as i8 as i32) as u32;
                }
                2 => {
                    insn.disp = r.next_u32()?;
                }
                _ => {}
            }
        } else {
            match m {
                0 if rm == 5 => {
                    insn.disp = r.next_u32()?;
                }
                1 => {
                    insn.disp = (r.next_u8()? as i8 as i32) as u32;
                }
                2 => {
                    insn.disp = r.next_u32()?;
                }
                _ => {}
            }
        }
    } else {
        match m {
            0 if rm == 6 => {
                insn.disp = u32::from(r.next_u16()?);
            }
            1 => {
                insn.disp = (r.next_u8()? as i8 as i32) as u32;
            }
            2 => {
                insn.disp = u32::from(r.next_u16()?);
            }
            _ => {}
        }
    }
    Ok(())
}

#[inline]
fn read_imm_op<F: FnMut(u32) -> CpuResult<u8>>(r: &mut Fetcher<F>, op32: bool) -> CpuResult<u32> {
    if op32 {
        r.next_u32()
    } else {
        Ok(u32::from(r.next_u16()?))
    }
}

#[inline]
fn read_disp_addr<F: FnMut(u32) -> CpuResult<u8>>(
    r: &mut Fetcher<F>,
    addr32: bool,
) -> CpuResult<u32> {
    if addr32 {
        r.next_u32()
    } else {
        Ok(u32::from(r.next_u16()?))
    }
}

fn decode_primary<F: FnMut(u32) -> CpuResult<u8>>(
    r: &mut Fetcher<F>,
    model: CpuModel,
    insn: &mut DecodedInsn,
) -> CpuResult<()> {
    let op = insn.opcode;
    let op32 = insn.op32;
    let addr32 = insn.addr32;

    // REP prefix on string ops terminates block cleanly so interrupt/restart semantics stay exact.
    if (insn.prefixes & (pfx::REPE | pfx::REPNE | pfx::V30_REPC | pfx::V30_REPNC)) != 0 {
        insn.flags |= insn_flag::TERMINATOR;
    }

    match op {
        // ALU r/m, r and r, r/m
        0x00 | 0x01 | 0x08 | 0x09 | 0x10 | 0x11 | 0x18 | 0x19 | 0x20 | 0x21 | 0x28 | 0x29
        | 0x30 | 0x31 | 0x38 | 0x39 => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 && (op & 0xF8) != 0x38 {
                insn.flags |= insn_flag::MAY_STORE;
            }
            if (insn.modrm >> 6) == 3 {
                insn.flags |= insn_flag::JIT_SUPPORTED;
            }
        }
        0x02 | 0x03 | 0x0A | 0x0B | 0x12 | 0x13 | 0x1A | 0x1B | 0x22 | 0x23 | 0x2A | 0x2B
        | 0x32 | 0x33 | 0x3A | 0x3B => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) == 3 {
                insn.flags |= insn_flag::JIT_SUPPORTED;
            }
        }
        // ALU AL, imm8
        0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
            insn.imm = u32::from(r.next_u8()?);
            insn.flags |= insn_flag::JIT_SUPPORTED;
        }
        // ALU AX/EAX, imm16/32
        0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
            insn.imm = read_imm_op(r, op32)?;
            insn.flags |= insn_flag::JIT_SUPPORTED;
        }
        // PUSH/POP ES, CS, SS, DS
        0x06 | 0x0E | 0x16 | 0x1E => {
            insn.flags |= insn_flag::MAY_STORE;
        }
        0x07 | 0x1F => {}
        0x17 => {
            // POP SS inhibits IRQ for 1 instruction -> terminate block!
            insn.flags |= insn_flag::TERMINATOR;
        }
        0x0F => {
            // 8086/8088 POP CS!
            insn.flags |= insn_flag::TERMINATOR;
        }
        // DAA, DAS, AAA, AAS
        0x27 | 0x2F | 0x37 | 0x3F => {}
        // INC / DEC r16/32
        0x40..=0x4F => {
            insn.flags |= insn_flag::JIT_SUPPORTED;
        }
        // PUSH r16/32
        0x50..=0x57 => {
            insn.flags |= insn_flag::MAY_STORE;
        }
        // POP r16/32
        0x58..=0x5F => {}
        // 0x60..=0x6F: 8086 Jcc aliases vs 186+/V30/286/386 extensions!
        0x60..=0x6F if model.is_8086_class() => {
            insn.imm = (r.next_u8()? as i8 as i32) as u32;
            insn.flags |= insn_flag::TERMINATOR;
        }
        0x60 => {
            // PUSHA/PUSHAD
            insn.flags |= insn_flag::MAY_STORE;
        }
        0x61 => {} // POPA/POPAD
        0x62 => {
            // BOUND r, m
            decode_modrm(r, insn)?;
            insn.flags |= insn_flag::TERMINATOR;
        }
        0x63..=0x67 if model.is_v30mz() => {
            // NEC V30MZ executes 0x63..=0x67 as 1-byte, 1-cycle NOPs.
        }
        0x63 => {
            // ARPL r/m16, r16 (286/386; on V30 0x63 is undefined/NOP)
            if model.has_pm() {
                decode_modrm(r, insn)?;
                if (insn.modrm >> 6) != 3 {
                    insn.flags |= insn_flag::MAY_STORE;
                }
            }
        }
        0x64..=0x67 => {
            // Invalid on 286/V30 (handled as #UD in exec).
            insn.flags |= insn_flag::TERMINATOR;
        }
        0x68 => {
            // PUSH imm16/32
            insn.imm = read_imm_op(r, op32)?;
            insn.flags |= insn_flag::MAY_STORE;
        }
        0x69 => {
            // IMUL r, r/m, imm16/32
            decode_modrm(r, insn)?;
            insn.imm = read_imm_op(r, op32)?;
        }
        0x6A => {
            // PUSH imm8 (sign-extended)
            insn.imm = (r.next_u8()? as i8 as i32) as u32;
            insn.flags |= insn_flag::MAY_STORE;
        }
        0x6B => {
            // IMUL r, r/m, imm8 (sign-extended)
            decode_modrm(r, insn)?;
            insn.imm = (r.next_u8()? as i8 as i32) as u32;
        }
        0x6C | 0x6D => {
            // INSB / INSW / INSD
            insn.flags |= insn_flag::MAY_STORE | insn_flag::TERMINATOR;
        }
        0x6E | 0x6F => {
            // OUTSB / OUTSW / OUTSD
            insn.flags |= insn_flag::TERMINATOR;
        }
        // Jcc rel8
        0x70..=0x7F => {
            insn.imm = (r.next_u8()? as i8 as i32) as u32;
            insn.flags |= insn_flag::TERMINATOR;
        }
        // Group 1: ALU r/m, imm
        0x80 | 0x82 => {
            decode_modrm(r, insn)?;
            insn.imm = u32::from(r.next_u8()?);
            if (insn.modrm >> 6) != 3 && ((insn.modrm >> 3) & 7) != 7 {
                insn.flags |= insn_flag::MAY_STORE;
            }
            if (insn.modrm >> 6) == 3 {
                insn.flags |= insn_flag::JIT_SUPPORTED;
            }
        }
        0x81 => {
            decode_modrm(r, insn)?;
            insn.imm = read_imm_op(r, op32)?;
            if (insn.modrm >> 6) != 3 && ((insn.modrm >> 3) & 7) != 7 {
                insn.flags |= insn_flag::MAY_STORE;
            }
            if (insn.modrm >> 6) == 3 {
                insn.flags |= insn_flag::JIT_SUPPORTED;
            }
        }
        0x83 => {
            decode_modrm(r, insn)?;
            insn.imm = (r.next_u8()? as i8 as i32) as u32;
            if (insn.modrm >> 6) != 3 && ((insn.modrm >> 3) & 7) != 7 {
                insn.flags |= insn_flag::MAY_STORE;
            }
            if (insn.modrm >> 6) == 3 {
                insn.flags |= insn_flag::JIT_SUPPORTED;
            }
        }
        // TEST r/m, r
        0x84 | 0x85 => {
            decode_modrm(r, insn)?;
        }
        // XCHG r/m, r
        0x86 | 0x87 => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // MOV r/m, r
        0x88 | 0x89 => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            } else {
                insn.flags |= insn_flag::JIT_SUPPORTED;
            }
        }
        // MOV r, r/m
        0x8A | 0x8B => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) == 3 {
                insn.flags |= insn_flag::JIT_SUPPORTED;
            }
        }
        // MOV r/m16, Sreg
        0x8C => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // LEA r, m
        0x8D => {
            decode_modrm(r, insn)?;
        }
        // MOV Sreg, r/m16
        0x8E => {
            decode_modrm(r, insn)?;
            // Loading SS inhibits IRQ; loading CS on 8086 changes code stream.
            if ((insn.modrm >> 3) & 7) == (seg::SS as u8)
                || ((insn.modrm >> 3) & 7) == (seg::CS as u8)
            {
                insn.flags |= insn_flag::TERMINATOR;
            }
        }
        // POP r/m16/32
        0x8F => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // NOP / XCHG AX/EAX, r
        0x90..=0x97 => {
            insn.flags |= insn_flag::JIT_SUPPORTED;
        }
        // CBW/CWDE, CWD/CDQ
        0x98 | 0x99 => {}
        // CALL ptr16:16/32
        0x9A => {
            insn.imm = read_imm_op(r, op32)?;
            insn.imm2 = r.next_u16()?;
            insn.flags |= insn_flag::TERMINATOR | insn_flag::MAY_STORE;
        }
        // WAIT / FWAIT
        0x9B => {}
        // PUSHF / PUSHFD
        0x9C => {
            insn.flags |= insn_flag::MAY_STORE;
        }
        // POPF / POPFD (can modify IF/TF/VM -> terminate block!)
        0x9D => {
            insn.flags |= insn_flag::TERMINATOR;
        }
        // SAHF / LAHF
        0x9E | 0x9F => {}
        // MOV AL/AX/EAX, moffs
        0xA0 | 0xA1 => {
            insn.disp = read_disp_addr(r, addr32)?;
        }
        // MOV moffs, AL/AX/EAX
        0xA2 | 0xA3 => {
            insn.disp = read_disp_addr(r, addr32)?;
            insn.flags |= insn_flag::MAY_STORE;
        }
        // String ops: MOVS, CMPS, STOS, LODS, SCAS
        0xA4 | 0xA5 | 0xAA | 0xAB => {
            insn.flags |= insn_flag::MAY_STORE;
        }
        0xA6 | 0xA7 | 0xAC | 0xAD | 0xAE | 0xAF => {}
        // TEST AL/AX/EAX, imm
        0xA8 => {
            insn.imm = u32::from(r.next_u8()?);
        }
        0xA9 => {
            insn.imm = read_imm_op(r, op32)?;
        }
        // MOV r8, imm8
        0xB0..=0xB7 => {
            insn.imm = u32::from(r.next_u8()?);
            insn.flags |= insn_flag::JIT_SUPPORTED;
        }
        // MOV r16/32, imm16/32
        0xB8..=0xBF => {
            insn.imm = read_imm_op(r, op32)?;
            insn.flags |= insn_flag::JIT_SUPPORTED;
        }
        // 0xC0 / 0xC1: Shift/Rotate r/m, imm8 (186+/V30/286/386; on 8086 aliases for C2/C3!)
        0xC0 if model.is_8086_class() => {
            insn.imm = u32::from(r.next_u16()?);
            insn.flags |= insn_flag::TERMINATOR;
        }
        0xC1 if model.is_8086_class() => {
            insn.flags |= insn_flag::TERMINATOR;
        }
        0xC0 | 0xC1 => {
            decode_modrm(r, insn)?;
            insn.imm = u32::from(r.next_u8()?);
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // RET imm16 / RET
        0xC2 => {
            insn.imm = u32::from(r.next_u16()?);
            insn.flags |= insn_flag::TERMINATOR;
        }
        0xC3 => {
            insn.flags |= insn_flag::TERMINATOR;
        }
        // LES / LDS (`0xC4` with `mod == 3` is `#UD` or clean-room HLE BIOS ROM trap -> terminate block!)
        0xC4 | 0xC5 => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) == 3 {
                insn.flags |= insn_flag::TERMINATOR;
            }
        }
        // MOV r/m, imm
        0xC6 => {
            decode_modrm(r, insn)?;
            insn.imm = u32::from(r.next_u8()?);
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        0xC7 => {
            decode_modrm(r, insn)?;
            insn.imm = read_imm_op(r, op32)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // ENTER / LEAVE (8086 aliases for CA/CB!)
        0xC8 if model.is_8086_class() => {
            insn.imm = u32::from(r.next_u16()?);
            insn.flags |= insn_flag::TERMINATOR;
        }
        0xC9 if model.is_8086_class() => {
            insn.flags |= insn_flag::TERMINATOR;
        }
        0xC8 => {
            insn.imm = u32::from(r.next_u16()?);
            insn.imm2 = u16::from(r.next_u8()?);
            insn.flags |= insn_flag::MAY_STORE;
        }
        0xC9 => {}
        // RETF imm16 / RETF
        0xCA => {
            insn.imm = u32::from(r.next_u16()?);
            insn.flags |= insn_flag::TERMINATOR;
        }
        0xCB => {
            insn.flags |= insn_flag::TERMINATOR;
        }
        // INT 3 / INT imm8 / INTO / IRET
        0xCC | 0xCE | 0xCF => {
            insn.flags |= insn_flag::TERMINATOR | insn_flag::MAY_STORE;
        }
        0xCD => {
            insn.imm = u32::from(r.next_u8()?);
            insn.flags |= insn_flag::TERMINATOR | insn_flag::MAY_STORE;
        }
        // Shift/Rotate r/m, 1 or CL
        0xD0..=0xD3 => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // AAM / AAD
        0xD4 | 0xD5 => {
            insn.imm = u32::from(r.next_u8()?);
        }
        // SALC / XLAT
        0xD6 | 0xD7 => {}
        // x87 FPU Escapes D8..DF
        0xD8..=0xDF => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // LOOPNE / LOOPE / LOOP / JCXZ
        0xE0..=0xE3 => {
            insn.imm = (r.next_u8()? as i8 as i32) as u32;
            insn.flags |= insn_flag::TERMINATOR;
        }
        // IN / OUT imm8
        0xE4..=0xE7 => {
            insn.imm = u32::from(r.next_u8()?);
            insn.flags |= insn_flag::TERMINATOR;
        }
        // CALL rel16/32
        0xE8 => {
            insn.imm = read_imm_op(r, op32)?;
            insn.flags |= insn_flag::TERMINATOR | insn_flag::MAY_STORE;
        }
        // JMP rel16/32
        0xE9 => {
            insn.imm = read_imm_op(r, op32)?;
            insn.flags |= insn_flag::TERMINATOR;
        }
        // JMP ptr16:16/32
        0xEA => {
            insn.imm = read_imm_op(r, op32)?;
            insn.imm2 = r.next_u16()?;
            insn.flags |= insn_flag::TERMINATOR;
        }
        // JMP rel8
        0xEB => {
            insn.imm = (r.next_u8()? as i8 as i32) as u32;
            insn.flags |= insn_flag::TERMINATOR;
        }
        // IN / OUT DX
        0xEC..=0xEF => {
            insn.flags |= insn_flag::TERMINATOR;
        }
        // ICEBP / HLT / Flag ops
        0xF1 | 0xF4 => {
            insn.flags |= insn_flag::TERMINATOR;
        }
        0xF5 | 0xF8 | 0xF9 | 0xFC | 0xFD => {}
        // CLI / STI (interrupt flag mutation -> terminate block!)
        0xFA | 0xFB => {
            insn.flags |= insn_flag::TERMINATOR;
        }
        // Group 3: TEST/NOT/NEG/MUL/IMUL/DIV/IDIV
        0xF6 => {
            decode_modrm(r, insn)?;
            let sub = (insn.modrm >> 3) & 7;
            if sub == 0 || sub == 1 {
                insn.imm = u32::from(r.next_u8()?);
            }
            if (insn.modrm >> 6) != 3 && (sub == 2 || sub == 3) {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        0xF7 => {
            decode_modrm(r, insn)?;
            let sub = (insn.modrm >> 3) & 7;
            if sub == 0 || sub == 1 {
                insn.imm = read_imm_op(r, op32)?;
            }
            if (insn.modrm >> 6) != 3 && (sub == 2 || sub == 3) {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // Group 4: INC/DEC r/m8
        0xFE => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
            if ((insn.modrm >> 3) & 7) >= 2 {
                insn.flags |= insn_flag::TERMINATOR;
            }
        }
        // Group 5: INC/DEC/CALL/CALLF/JMP/JMPF/PUSH r/m16/32
        0xFF => {
            decode_modrm(r, insn)?;
            let sub = (insn.modrm >> 3) & 7;
            if sub >= 2 {
                insn.flags |= insn_flag::TERMINATOR;
            }
            if (insn.modrm >> 6) != 3 || sub == 2 || sub == 3 || sub == 6 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        _ => {}
    }

    Ok(())
}

/// Decode NEC V30 (`uPD70116`) `0x0F` extension instructions.
fn decode_v30_0f<F: FnMut(u32) -> CpuResult<u8>>(
    r: &mut Fetcher<F>,
    insn: &mut DecodedInsn,
) -> CpuResult<()> {
    match insn.opcode {
        // TEST1/CLR1/SET1/NOT1 r/m, CL
        0x10..=0x17 => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 && insn.opcode >= 0x12 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // TEST1/CLR1/SET1/NOT1 r/m, imm8
        0x18..=0x1F => {
            decode_modrm(r, insn)?;
            insn.imm = u32::from(r.next_u8()?);
            if (insn.modrm >> 6) != 3 && insn.opcode >= 0x1A {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // ADD4S, SUB4S, CMP4S (BCD string ops)
        0x20 | 0x22 => {
            insn.flags |= insn_flag::MAY_STORE | insn_flag::TERMINATOR;
        }
        0x26 => {
            insn.flags |= insn_flag::TERMINATOR;
        }
        // ROL4 / ROR4 r/m8
        0x28 | 0x2A => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // INS r8, r8 / EXT r8, r8
        0x31 | 0x33 => {
            decode_modrm(r, insn)?;
            if insn.opcode == 0x31 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // INS r8, imm4 / EXT r8, imm4
        0x39 | 0x3B => {
            decode_modrm(r, insn)?;
            insn.imm = u32::from(r.next_u8()?);
            if insn.opcode == 0x39 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // BRKEM imm8
        0xFF => {
            insn.imm = u32::from(r.next_u8()?);
            insn.flags |= insn_flag::TERMINATOR | insn_flag::MAY_STORE;
        }
        _ => {
            insn.flags |= insn_flag::TERMINATOR;
        }
    }
    Ok(())
}

/// Decode Intel 80286 & 80386 `0x0F` two-byte opcodes.
fn decode_286_386_0f<F: FnMut(u32) -> CpuResult<u8>>(
    r: &mut Fetcher<F>,
    model: CpuModel,
    insn: &mut DecodedInsn,
) -> CpuResult<()> {
    let op2 = insn.opcode;
    match op2 {
        // Group 6 (SLDT/STR/LLDT/LTR/VERR/VERW) & Group 7 (SGDT/SIDT/LGDT/LIDT/SMSW/LMSW/INVLPG)
        0x00 | 0x01 => {
            decode_modrm(r, insn)?;
            insn.flags |= insn_flag::TERMINATOR | insn_flag::MAY_STORE;
        }
        // LAR / LSL
        0x02 | 0x03 => {
            decode_modrm(r, insn)?;
        }
        // 80286 LOADALL (0F 05) / CLTS (0F 06) / INVD/WBINVD (0F 08/09)
        0x05 | 0x06 | 0x08 | 0x09 => {
            insn.flags |= insn_flag::TERMINATOR;
        }
        // MOV CRn / DRn / TRn (386 only)
        0x20..=0x26 if model.is_386() => {
            decode_modrm(r, insn)?;
            insn.flags |= insn_flag::TERMINATOR;
        }
        // Jcc rel16/rel32 (386)
        0x80..=0x8F if model.is_386() => {
            insn.imm = read_imm_op(r, insn.op32)?;
            insn.flags |= insn_flag::TERMINATOR;
        }
        // SETcc r/m8 (386)
        0x90..=0x9F if model.is_386() => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // PUSH/POP FS, GS (386)
        0xA0 | 0xA8 if model.is_386() => {
            insn.flags |= insn_flag::MAY_STORE;
        }
        0xA1 | 0xA9 if model.is_386() => {}
        // BT, BTS, BTR, BTC r/m, r (386)
        0xA3 | 0xAB | 0xB3 | 0xBB if model.is_386() => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 && op2 != 0xA3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // SHLD/SHRD r/m, r, imm8 (386)
        0xA4 | 0xAC if model.is_386() => {
            decode_modrm(r, insn)?;
            insn.imm = u32::from(r.next_u8()?);
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // SHLD/SHRD r/m, r, CL (386)
        0xA5 | 0xAD if model.is_386() => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // IMUL r, r/m (386)
        0xAF if model.is_386() => {
            decode_modrm(r, insn)?;
        }
        // CMPXCHG r/m, r (clean 386/486 extension)
        0xB0 | 0xB1 if model.is_386() => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // LSS, LFS, LGS (386)
        0xB2 | 0xB4 | 0xB5 if model.is_386() => {
            decode_modrm(r, insn)?;
            if op2 == 0xB2 {
                insn.flags |= insn_flag::TERMINATOR;
            }
        }
        // MOVZX / MOVSX (386)
        0xB6 | 0xB7 | 0xBE | 0xBF if model.is_386() => {
            decode_modrm(r, insn)?;
        }
        // Group 8: BT/BTS/BTR/BTC r/m, imm8 (386)
        0xBA if model.is_386() => {
            decode_modrm(r, insn)?;
            insn.imm = u32::from(r.next_u8()?);
            if (insn.modrm >> 6) != 3 && ((insn.modrm >> 3) & 7) >= 5 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // BSF / BSR (386)
        0xBC | 0xBD if model.is_386() => {
            decode_modrm(r, insn)?;
        }
        // XADD r/m, r (clean 386/486 extension)
        0xC0 | 0xC1 if model.is_386() => {
            decode_modrm(r, insn)?;
            if (insn.modrm >> 6) != 3 {
                insn.flags |= insn_flag::MAY_STORE;
            }
        }
        // BSWAP r32 (clean 386/486 extension)
        0xC8..=0xCF if model.is_386() => {}
        _ => {
            insn.flags |= insn_flag::TERMINATOR;
        }
    }
    Ok(())
}
