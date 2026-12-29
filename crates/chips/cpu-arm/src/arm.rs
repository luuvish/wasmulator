// SPDX-License-Identifier: MIT
//! Complete ARM (32-bit) instruction decoder and executor for ARMv4T (ARM7TDMI)
//! and ARMv5TE (ARM946E-S).

use crate::ir::{DecodedOp, ExecResult, OpKind, StoreSpan, AUX_ENDS_BLOCK};
use crate::shifter::{
    adc_with_flags, add_with_flags, cond_passed, decode_rot_imm, mul_arm9e_cycles_signed,
    mul_arm9e_cycles_unsigned, mul_booth_cycles_signed, mul_booth_cycles_unsigned, sat_add32,
    sat_double32, sat_sub32, sbc_with_flags, shift_imm, shift_reg, sub_with_flags,
};
use crate::{cpsr, ArmArch, BusArm, CpuCore, Exception, Mode};

/// Decode a 32-bit ARM opcode into a compact [`DecodedOp`] for architecture `A`.
pub fn decode_arm<A: ArmArch>(op: u32) -> DecodedOp {
    let cond = ((op >> 28) & 0xF) as u8;

    // Handle `cond == 0xF`: NV (NOP) on ARMv4T; unconditional extension space on ARMv5TE.
    if cond == 0xF {
        if !A::IS_V5 {
            return DecodedOp {
                kind: OpKind::ArmNop,
                cond: 0xF,
                ..DecodedOp::empty()
            };
        }
        // ARMv5TE BLX immediate: 1111 101 H offset24
        if (op & 0x0E00_0000) == 0x0A00_0000 {
            let h = (op >> 24) & 1;
            let signed_off = (((op << 8) as i32) >> 6) as u32;
            let offset = signed_off.wrapping_add(h << 1);
            return DecodedOp {
                kind: OpKind::ArmBlxImm,
                cond: 0xE,
                aux: AUX_ENDS_BLOCK,
                imm: offset,
                ..DecodedOp::empty()
            };
        }
        // ARMv5TE PLD (cache preload): 1111 01 I 1 U 1 0 1 Rn 1111 offset12 -> NOP
        if (op & 0x0D70_F000) == 0x0550_F000 && ((op & (1 << 25)) == 0 || (op & (1 << 4)) == 0) {
            return DecodedOp {
                kind: OpKind::ArmNop,
                cond: 0xE,
                ..DecodedOp::empty()
            };
        }
        return DecodedOp {
            kind: OpKind::ArmUndef,
            cond: 0xE,
            aux: AUX_ENDS_BLOCK,
            imm: op,
            ..DecodedOp::empty()
        };
    }

    let bits27_25 = (op >> 25) & 7;
    match bits27_25 {
        0b000 => decode_arm_000::<A>(op, cond),
        0b001 => decode_arm_001(op, cond),
        0b010 => decode_arm_single_imm(op, cond),
        0b011 => {
            if (op & (1 << 4)) != 0 {
                DecodedOp {
                    kind: OpKind::ArmUndef,
                    cond,
                    aux: AUX_ENDS_BLOCK,
                    imm: op,
                    ..DecodedOp::empty()
                }
            } else {
                decode_arm_single_reg(op, cond)
            }
        }
        0b100 => decode_arm_block_transfer(op, cond),
        0b101 => {
            let link = ((op >> 24) & 1) as u8;
            let offset = (((op << 8) as i32) >> 6) as u32;
            DecodedOp {
                kind: OpKind::ArmBranch,
                cond,
                flags: link,
                aux: AUX_ENDS_BLOCK,
                imm: offset,
                ..DecodedOp::empty()
            }
        }
        0b110 => {
            // Coprocessor LDC/STC: no supporting coprocessor on ARM7TDMI/ARM946E-S -> Undef
            DecodedOp {
                kind: OpKind::ArmUndef,
                cond,
                aux: AUX_ENDS_BLOCK,
                imm: op,
                ..DecodedOp::empty()
            }
        }
        _ => {
            // 0b111: SWI or Coprocessor (MRC/MCR/CDP)
            if (op & (1 << 24)) != 0 {
                DecodedOp {
                    kind: OpKind::ArmSwi,
                    cond,
                    aux: AUX_ENDS_BLOCK,
                    imm: op & 0x00FF_FFFF,
                    ..DecodedOp::empty()
                }
            } else if (op & (1 << 4)) != 0 {
                let cp_num = ((op >> 8) & 0xF) as u8;
                let is_mrc = ((op >> 20) & 1) as u8;
                let opc1 = ((op >> 21) & 7) as u8;
                let crn = ((op >> 16) & 0xF) as u8;
                let rd = ((op >> 12) & 0xF) as u8;
                let opc2 = ((op >> 5) & 7) as u8;
                let crm = (op & 0xF) as u8;
                DecodedOp {
                    kind: OpKind::ArmCpTransfer,
                    cond,
                    rd,
                    rn: crn,
                    rm: crm,
                    rs_shift: (opc1 << 3) | opc2,
                    flags: (is_mrc << 4) | cp_num,
                    aux: AUX_ENDS_BLOCK,
                    imm: op,
                }
            } else {
                // CDP: unsupported -> Undef
                DecodedOp {
                    kind: OpKind::ArmUndef,
                    cond,
                    aux: AUX_ENDS_BLOCK,
                    imm: op,
                    ..DecodedOp::empty()
                }
            }
        }
    }
}

fn decode_arm_000<A: ArmArch>(op: u32, cond: u8) -> DecodedOp {
    let bits7_4 = (op >> 4) & 0xF;

    // Group 1: bits[7:4] == 1001 -> Multiply, Multiply Long, SWP/SWPB
    if bits7_4 == 0b1001 {
        if (op & 0x0FC0_00F0) == 0x0000_0090 {
            let rd = ((op >> 16) & 0xF) as u8;
            let rn = ((op >> 12) & 0xF) as u8;
            let rs = ((op >> 8) & 0xF) as u8;
            let rm = (op & 0xF) as u8;
            let s = ((op >> 20) & 1) as u8;
            let a = ((op >> 21) & 1) as u8;
            let aux = if rd == 15 { AUX_ENDS_BLOCK } else { 0 };
            return DecodedOp {
                kind: OpKind::ArmMul,
                cond,
                rd,
                rn,
                rm,
                rs_shift: rs,
                flags: (a << 1) | s,
                aux,
                imm: 0,
            };
        }
        if (op & 0x0F80_00F0) == 0x0080_0090 {
            let rd_hi = ((op >> 16) & 0xF) as u8;
            let rd_lo = ((op >> 12) & 0xF) as u8;
            let rs = ((op >> 8) & 0xF) as u8;
            let rm = (op & 0xF) as u8;
            let s = ((op >> 20) & 1) as u8;
            let a = ((op >> 21) & 1) as u8;
            let signed = ((op >> 22) & 1) as u8;
            let aux = if rd_hi == 15 || rd_lo == 15 {
                AUX_ENDS_BLOCK
            } else {
                0
            };
            return DecodedOp {
                kind: OpKind::ArmMulLong,
                cond,
                rd: rd_hi,
                rn: rd_lo,
                rm,
                rs_shift: rs,
                flags: (signed << 2) | (a << 1) | s,
                aux,
                imm: 0,
            };
        }
        if (op & 0x0FB0_0FF0) == 0x0100_0090 {
            let rn = ((op >> 16) & 0xF) as u8;
            let rd = ((op >> 12) & 0xF) as u8;
            let rm = (op & 0xF) as u8;
            let byte = ((op >> 22) & 1) as u8;
            let aux = if rd == 15 { AUX_ENDS_BLOCK } else { 0 };
            return DecodedOp {
                kind: OpKind::ArmSwp,
                cond,
                rd,
                rn,
                rm,
                rs_shift: 0,
                flags: byte,
                aux,
                imm: 0,
            };
        }
        return DecodedOp {
            kind: OpKind::ArmUndef,
            cond,
            aux: AUX_ENDS_BLOCK,
            imm: op,
            ..DecodedOp::empty()
        };
    }

    // Group 2: bit7 == 1 && bit4 == 1 (1011, 1101, 1111) -> Extra Load/Store
    // (STRH, LDRH, LDRSB, LDRSH, and ARMv5TE LDRD/STRD)
    if (bits7_4 & 0b1001) == 0b1001 {
        let sh = ((op >> 5) & 3) as u8; // 1=H, 2=SB/LDRD, 3=SH/STRD
        let l = ((op >> 20) & 1) as u8;
        let w = ((op >> 21) & 1) as u8;
        let i = ((op >> 22) & 1) as u8;
        let u = ((op >> 23) & 1) as u8;
        let p = ((op >> 24) & 1) as u8;
        let rn = ((op >> 16) & 0xF) as u8;
        let rd = ((op >> 12) & 0xF) as u8;
        let rm = (op & 0xF) as u8;
        let imm8 = ((op >> 4) & 0xF0) | (op & 0xF);

        // LDRD (L=0, sh=2) and STRD (L=0, sh=3) are ARMv5TE only and require even Rd != 14.
        if l == 0 && sh >= 2 && (!A::IS_V5 || (rd & 1) != 0 || rd == 14) {
            return DecodedOp {
                kind: OpKind::ArmUndef,
                cond,
                aux: AUX_ENDS_BLOCK,
                imm: op,
                ..DecodedOp::empty()
            };
        }

        let writes_pc = (l == 1 && rd == 15) || ((p == 0 || w == 1) && rn == 15);
        let aux = if writes_pc { AUX_ENDS_BLOCK } else { 0 };
        return DecodedOp {
            kind: OpKind::ArmHalfword,
            cond,
            rd,
            rn,
            rm,
            rs_shift: sh,
            flags: (p << 4) | (u << 3) | (i << 2) | (w << 1) | l,
            aux,
            imm: imm8,
        };
    }

    // Group 3: Miscellaneous instructions (op_dp = 10xx with S = 0)
    if (op & 0x0190_0000) == 0x0100_0000 {
        // MRS: cond 0001 0 R 00 1111 Rd 0000 0000 0000
        if (op & 0x0FBF_0FFF) == 0x010F_0000 {
            let rd = ((op >> 12) & 0xF) as u8;
            let spsr = ((op >> 22) & 1) as u8;
            let aux = if rd == 15 { AUX_ENDS_BLOCK } else { 0 };
            return DecodedOp {
                kind: OpKind::ArmMrs,
                cond,
                rd,
                flags: spsr,
                aux,
                ..DecodedOp::empty()
            };
        }
        // MSR (register): cond 0001 0 R 10 mask 1111 0000 0000 Rm
        if (op & 0x0FB0_FFF0) == 0x0120_F000 {
            let spsr = ((op >> 22) & 1) as u8;
            let mask = ((op >> 16) & 0xF) as u8;
            let rm = (op & 0xF) as u8;
            let aux = if spsr == 0 { AUX_ENDS_BLOCK } else { 0 };
            return DecodedOp {
                kind: OpKind::ArmMsrReg,
                cond,
                rm,
                flags: (spsr << 4) | mask,
                aux,
                ..DecodedOp::empty()
            };
        }
        // BX: cond 0001 0010 1111 1111 1111 0001 Rm
        if (op & 0x0FFF_FFF0) == 0x012F_FF10 {
            return DecodedOp {
                kind: OpKind::ArmBx,
                cond,
                rm: (op & 0xF) as u8,
                aux: AUX_ENDS_BLOCK,
                ..DecodedOp::empty()
            };
        }
        // ARMv5TE-only miscellaneous instructions
        if A::IS_V5 {
            // BLX (register): cond 0001 0010 1111 1111 1111 0011 Rm
            if (op & 0x0FFF_FFF0) == 0x012F_FF30 {
                return DecodedOp {
                    kind: OpKind::ArmBlxReg,
                    cond,
                    rm: (op & 0xF) as u8,
                    aux: AUX_ENDS_BLOCK,
                    ..DecodedOp::empty()
                };
            }
            // CLZ: cond 0001 0110 1111 Rd 1111 0001 Rm
            if (op & 0x0FFF_0FF0) == 0x016F_0F10 {
                let rd = ((op >> 12) & 0xF) as u8;
                let rm = (op & 0xF) as u8;
                let aux = if rd == 15 { AUX_ENDS_BLOCK } else { 0 };
                return DecodedOp {
                    kind: OpKind::ArmClz,
                    cond,
                    rd,
                    rm,
                    aux,
                    ..DecodedOp::empty()
                };
            }
            // BKPT: 1110 0001 0010 imm12 0111 imm4
            if (op & 0x0FF0_00F0) == 0x0120_0070 {
                let imm16 = ((op >> 4) & 0xFFF0) | (op & 0xF);
                return DecodedOp {
                    kind: OpKind::ArmBkpt,
                    cond,
                    aux: AUX_ENDS_BLOCK,
                    imm: imm16,
                    ..DecodedOp::empty()
                };
            }
            // DSP Saturating Add/Sub: cond 0001 0 op[1:0] 0 0 Rn Rd 0000 0101 Rm
            if (op & 0x0F90_0FF0) == 0x0100_0050 {
                let subop = ((op >> 21) & 3) as u8;
                let rn = ((op >> 16) & 0xF) as u8;
                let rd = ((op >> 12) & 0xF) as u8;
                let rm = (op & 0xF) as u8;
                let aux = if rd == 15 { AUX_ENDS_BLOCK } else { 0 };
                return DecodedOp {
                    kind: OpKind::ArmDspSat,
                    cond,
                    rd,
                    rn,
                    rm,
                    flags: subop,
                    aux,
                    ..DecodedOp::empty()
                };
            }
            // DSP Signed Halfword Multiplies: cond 0001 0 op[1:0] 0 0 Rd/Hi Rn/Lo Rs 1 y x 0 Rm
            if (op & 0x0F90_0090) == 0x0100_0080 {
                let subop = ((op >> 21) & 3) as u8;
                let rd = ((op >> 16) & 0xF) as u8;
                let rn = ((op >> 12) & 0xF) as u8;
                let rs = ((op >> 8) & 0xF) as u8;
                let y = ((op >> 6) & 1) as u8;
                let x = ((op >> 5) & 1) as u8;
                let rm = (op & 0xF) as u8;
                let writes_pc = rd == 15 || (subop == 2 && rn == 15);
                let aux = if writes_pc { AUX_ENDS_BLOCK } else { 0 };
                return DecodedOp {
                    kind: OpKind::ArmDspMul,
                    cond,
                    rd,
                    rn,
                    rm,
                    rs_shift: rs,
                    flags: (subop << 2) | (y << 1) | x,
                    aux,
                    imm: 0,
                };
            }
        }
        return DecodedOp {
            kind: OpKind::ArmUndef,
            cond,
            aux: AUX_ENDS_BLOCK,
            imm: op,
            ..DecodedOp::empty()
        };
    }

    // Group 4: Regular Data Processing (immediate shift or register shift)
    let alu_op = ((op >> 21) & 0xF) as u8;
    let s = ((op >> 20) & 1) as u8;
    let rn = ((op >> 16) & 0xF) as u8;
    let rd = ((op >> 12) & 0xF) as u8;
    let rm = (op & 0xF) as u8;
    let shift_type = ((op >> 5) & 3) as u8;
    let aux = if rd == 15 { AUX_ENDS_BLOCK } else { 0 };

    if (op & (1 << 4)) == 0 {
        let imm5 = ((op >> 7) & 0x1F) as u8;
        DecodedOp {
            kind: OpKind::ArmDpImmShift,
            cond,
            rd,
            rn,
            rm,
            rs_shift: (shift_type << 5) | imm5,
            flags: (alu_op << 1) | s,
            aux,
            imm: 0,
        }
    } else {
        let rs = ((op >> 8) & 0xF) as u8;
        DecodedOp {
            kind: OpKind::ArmDpRegShift,
            cond,
            rd,
            rn,
            rm,
            rs_shift: (shift_type << 4) | rs,
            flags: (alu_op << 1) | s,
            aux,
            imm: 0,
        }
    }
}

fn decode_arm_001(op: u32, cond: u8) -> DecodedOp {
    let imm8 = (op & 0xFF) as u8;
    let rot4 = ((op >> 8) & 0xF) as u8;
    let (imm_val, rot_nz) = decode_rot_imm(imm8, rot4);

    // MSR (immediate): cond 0011 0 R 10 mask 1111 rot imm8
    if (op & 0x0FB0_F000) == 0x0320_F000 {
        let spsr = ((op >> 22) & 1) as u8;
        let mask = ((op >> 16) & 0xF) as u8;
        let aux = if spsr == 0 { AUX_ENDS_BLOCK } else { 0 };
        return DecodedOp {
            kind: OpKind::ArmMsrImm,
            cond,
            flags: (spsr << 4) | mask,
            aux,
            imm: imm_val,
            ..DecodedOp::empty()
        };
    }

    // Undefined space inside 001: op_dp = 10xx with S = 0 (other than MSR imm)
    if (op & 0x0190_0000) == 0x0100_0000 {
        return DecodedOp {
            kind: OpKind::ArmUndef,
            cond,
            aux: AUX_ENDS_BLOCK,
            imm: op,
            ..DecodedOp::empty()
        };
    }

    let alu_op = ((op >> 21) & 0xF) as u8;
    let s = ((op >> 20) & 1) as u8;
    let rn = ((op >> 16) & 0xF) as u8;
    let rd = ((op >> 12) & 0xF) as u8;
    let aux = if rd == 15 { AUX_ENDS_BLOCK } else { 0 };

    DecodedOp {
        kind: OpKind::ArmDpImm,
        cond,
        rd,
        rn,
        rm: alu_op,
        rs_shift: 0,
        flags: ((rot_nz as u8) << 1) | s,
        aux,
        imm: imm_val,
    }
}

fn decode_arm_single_imm(op: u32, cond: u8) -> DecodedOp {
    let l = ((op >> 20) & 1) as u8;
    let w = ((op >> 21) & 1) as u8;
    let b = ((op >> 22) & 1) as u8;
    let u = ((op >> 23) & 1) as u8;
    let p = ((op >> 24) & 1) as u8;
    let rn = ((op >> 16) & 0xF) as u8;
    let rd = ((op >> 12) & 0xF) as u8;
    let offset = op & 0xFFF;
    let writes_pc = (l == 1 && rd == 15) || ((p == 0 || w == 1) && rn == 15);
    let aux = if writes_pc { AUX_ENDS_BLOCK } else { 0 };
    DecodedOp {
        kind: OpKind::ArmSingleImm,
        cond,
        rd,
        rn,
        rm: 0,
        rs_shift: 0,
        flags: (p << 4) | (u << 3) | (b << 2) | (w << 1) | l,
        aux,
        imm: offset,
    }
}

fn decode_arm_single_reg(op: u32, cond: u8) -> DecodedOp {
    let l = ((op >> 20) & 1) as u8;
    let w = ((op >> 21) & 1) as u8;
    let b = ((op >> 22) & 1) as u8;
    let u = ((op >> 23) & 1) as u8;
    let p = ((op >> 24) & 1) as u8;
    let rn = ((op >> 16) & 0xF) as u8;
    let rd = ((op >> 12) & 0xF) as u8;
    let rm = (op & 0xF) as u8;
    let shift_type = ((op >> 5) & 3) as u8;
    let imm5 = ((op >> 7) & 0x1F) as u8;
    let writes_pc = (l == 1 && rd == 15) || ((p == 0 || w == 1) && rn == 15);
    let aux = if writes_pc { AUX_ENDS_BLOCK } else { 0 };
    DecodedOp {
        kind: OpKind::ArmSingleReg,
        cond,
        rd,
        rn,
        rm,
        rs_shift: (shift_type << 5) | imm5,
        flags: (p << 4) | (u << 3) | (b << 2) | (w << 1) | l,
        aux,
        imm: 0,
    }
}

fn decode_arm_block_transfer(op: u32, cond: u8) -> DecodedOp {
    let l = ((op >> 20) & 1) as u8;
    let w = ((op >> 21) & 1) as u8;
    let s = ((op >> 22) & 1) as u8;
    let u = ((op >> 23) & 1) as u8;
    let p = ((op >> 24) & 1) as u8;
    let rn = ((op >> 16) & 0xF) as u8;
    let rlist = op & 0xFFFF;
    let writes_pc = (l == 1 && ((rlist & (1 << 15)) != 0 || rlist == 0)) || (w == 1 && rn == 15);
    let aux = if writes_pc { AUX_ENDS_BLOCK } else { 0 };
    DecodedOp {
        kind: OpKind::ArmBlockTransfer,
        cond,
        rd: 0,
        rn,
        rm: 0,
        rs_shift: 0,
        flags: (p << 4) | (u << 3) | (s << 2) | (w << 1) | l,
        aux,
        imm: rlist,
    }
}

/// Execute one pre-decoded 32-bit ARM [`DecodedOp`].
#[inline]
pub fn exec_arm_op<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    // Fast path: check condition code (`0xE` = AL passes unconditionally).
    if op.cond != 0xE && !cond_passed(op.cond, core.cpsr) {
        core.regs[15] = core.regs[15].wrapping_add(4);
        core.cycles = core.cycles.wrapping_add(u64::from(fetch_cycles));
        return ExecResult::new(fetch_cycles, None);
    }

    let res = match op.kind {
        OpKind::ArmNop => {
            core.regs[15] = core.regs[15].wrapping_add(4);
            ExecResult::new(fetch_cycles, None)
        }
        OpKind::ArmUndef => {
            let cyc = fetch_cycles + core.take_exception(bus, Exception::Undefined, 4);
            ExecResult::new(cyc, None)
        }
        OpKind::ArmDpImm => exec_dp_imm(core, bus, op, fetch_cycles),
        OpKind::ArmDpImmShift => exec_dp_imm_shift(core, bus, op, fetch_cycles),
        OpKind::ArmDpRegShift => exec_dp_reg_shift(core, bus, op, fetch_cycles),
        OpKind::ArmMul => exec_mul(core, bus, op, fetch_cycles),
        OpKind::ArmMulLong => exec_mul_long(core, bus, op, fetch_cycles),
        OpKind::ArmDspMul => exec_dsp_mul(core, bus, op, fetch_cycles),
        OpKind::ArmDspSat => exec_dsp_sat(core, op, fetch_cycles),
        OpKind::ArmClz => exec_clz(core, op, fetch_cycles),
        OpKind::ArmBx => exec_bx(core, bus, op, fetch_cycles),
        OpKind::ArmBlxReg => exec_blx_reg(core, bus, op, fetch_cycles),
        OpKind::ArmBranch => exec_branch(core, bus, op, fetch_cycles),
        OpKind::ArmBlxImm => exec_blx_imm(core, bus, op, fetch_cycles),
        OpKind::ArmSwp => exec_swp(core, bus, op, fetch_cycles),
        OpKind::ArmSingleImm => exec_single(core, bus, op, fetch_cycles, false),
        OpKind::ArmSingleReg => exec_single(core, bus, op, fetch_cycles, true),
        OpKind::ArmHalfword => exec_halfword(core, bus, op, fetch_cycles),
        OpKind::ArmBlockTransfer => exec_block_transfer(core, bus, op, fetch_cycles),
        OpKind::ArmMrs => exec_mrs(core, op, fetch_cycles),
        OpKind::ArmMsrReg => exec_msr(core, op.flags, core.read_reg_arm(op.rm, 8), fetch_cycles),
        OpKind::ArmMsrImm => exec_msr(core, op.flags, op.imm, fetch_cycles),
        OpKind::ArmSwi => exec_swi(core, bus, op, fetch_cycles),
        OpKind::ArmBkpt => {
            let cyc = fetch_cycles + core.take_exception(bus, Exception::PrefetchAbort, 4);
            ExecResult::new(cyc, None)
        }
        OpKind::ArmCpTransfer => exec_cp_transfer(core, bus, op, fetch_cycles),
        _ => {
            core.regs[15] = core.regs[15].wrapping_add(4);
            ExecResult::new(fetch_cycles, None)
        }
    };

    core.cycles = core.cycles.wrapping_add(u64::from(res.cycles));
    res
}

#[inline]
fn exec_dp_imm<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let alu_op = op.rm;
    let s = (op.flags & 1) != 0;
    let rot_nz = (op.flags & 2) != 0;
    let carry_in = core.flag_c();
    let shift_carry = if rot_nz {
        (op.imm >> 31) != 0
    } else {
        carry_in
    };
    let lhs = core.read_reg_arm(op.rn, 8);
    let cyc = exec_alu_core(
        core,
        bus,
        alu_op,
        s,
        op.rd,
        lhs,
        op.imm,
        shift_carry,
        fetch_cycles,
    );
    ExecResult::new(cyc, None)
}

#[inline]
fn exec_dp_imm_shift<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let alu_op = op.flags >> 1;
    let s = (op.flags & 1) != 0;
    let shift_type = op.rs_shift >> 5;
    let imm5 = op.rs_shift & 0x1F;
    let lhs = core.read_reg_arm(op.rn, 8);
    let rm_val = core.read_reg_arm(op.rm, 8);
    let (rhs, shift_carry) = shift_imm(rm_val, shift_type, imm5, core.flag_c());
    let cyc = exec_alu_core(
        core,
        bus,
        alu_op,
        s,
        op.rd,
        lhs,
        rhs,
        shift_carry,
        fetch_cycles,
    );
    ExecResult::new(cyc, None)
}

#[inline]
fn exec_dp_reg_shift<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let alu_op = op.flags >> 1;
    let s = (op.flags & 1) != 0;
    let shift_type = op.rs_shift >> 4;
    let rs = op.rs_shift & 0xF;
    // Register-specified shift reads Rs first (R15 = PC + 8), then takes 1 internal
    // cycle during which R15 advances so Rn and Rm observe PC + 12.
    let amount = (core.read_reg_arm(rs, 8) & 0xFF) as u8;
    bus.idle_cycles(1);
    let lhs = core.read_reg_arm(op.rn, 12);
    let rm_val = core.read_reg_arm(op.rm, 12);
    let (rhs, shift_carry) = shift_reg(rm_val, shift_type, amount, core.flag_c());
    let cyc = exec_alu_core(
        core,
        bus,
        alu_op,
        s,
        op.rd,
        lhs,
        rhs,
        shift_carry,
        fetch_cycles + 1,
    );
    ExecResult::new(cyc, None)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn exec_alu_core<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    alu_op: u8,
    s: bool,
    rd: u8,
    lhs: u32,
    rhs: u32,
    shift_carry: bool,
    mut cycles: u32,
) -> u32 {
    let carry_in = core.flag_c();
    let mut write_rd = true;
    let (result, new_c, new_v, is_arith) = match alu_op {
        0x0 => (lhs & rhs, shift_carry, false, false), // AND
        0x1 => (lhs ^ rhs, shift_carry, false, false), // EOR
        0x2 => {
            let (r, c, v) = sub_with_flags(lhs, rhs);
            (r, c, v, true)
        } // SUB
        0x3 => {
            let (r, c, v) = sub_with_flags(rhs, lhs);
            (r, c, v, true)
        } // RSB
        0x4 => {
            let (r, c, v) = add_with_flags(lhs, rhs);
            (r, c, v, true)
        } // ADD
        0x5 => {
            let (r, c, v) = adc_with_flags(lhs, rhs, carry_in);
            (r, c, v, true)
        } // ADC
        0x6 => {
            let (r, c, v) = sbc_with_flags(lhs, rhs, carry_in);
            (r, c, v, true)
        } // SBC
        0x7 => {
            let (r, c, v) = sbc_with_flags(rhs, lhs, carry_in);
            (r, c, v, true)
        } // RSC
        0x8 => {
            write_rd = false;
            (lhs & rhs, shift_carry, false, false)
        } // TST
        0x9 => {
            write_rd = false;
            (lhs ^ rhs, shift_carry, false, false)
        } // TEQ
        0xA => {
            write_rd = false;
            let (r, c, v) = sub_with_flags(lhs, rhs);
            (r, c, v, true)
        } // CMP
        0xB => {
            write_rd = false;
            let (r, c, v) = add_with_flags(lhs, rhs);
            (r, c, v, true)
        } // CMN
        0xC => (lhs | rhs, shift_carry, false, false), // ORR
        0xD => (rhs, shift_carry, false, false),       // MOV
        0xE => (lhs & !rhs, shift_carry, false, false), // BIC
        _ => (!rhs, shift_carry, false, false),        // MVN
    };

    if rd == 15 {
        if s {
            if let Some(saved) = core.spsr() {
                core.write_cpsr(saved);
            } else if is_arith {
                core.set_nzcv(result, new_c, new_v);
            } else {
                core.set_nzc(result, new_c);
            }
        }
        if write_rd {
            core.set_pc_aligned(result);
            bus.idle_cycles(2);
            cycles += 2;
        } else {
            core.regs[15] = core.regs[15].wrapping_add(4);
        }
        return cycles;
    }

    if s {
        if is_arith {
            core.set_nzcv(result, new_c, new_v);
        } else {
            core.set_nzc(result, new_c);
        }
    }

    if write_rd {
        core.regs[usize::from(rd)] = result;
    }
    core.regs[15] = core.regs[15].wrapping_add(4);
    cycles
}

fn exec_mul<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let s = (op.flags & 1) != 0;
    let acc = (op.flags & 2) != 0;
    let rm_val = core.read_reg_arm(op.rm, 12);
    let rs_val = core.read_reg_arm(op.rs_shift, 12);
    let mut res = rm_val.wrapping_mul(rs_val);
    let mut idle = if A::IS_V5 {
        mul_arm9e_cycles_signed(rs_val)
    } else {
        mul_booth_cycles_signed(rs_val)
    };
    if acc {
        res = res.wrapping_add(core.read_reg_arm(op.rn, 12));
        if !A::IS_V5 {
            idle += 1;
        }
    }
    bus.idle_cycles(idle);
    if s {
        core.set_nz(res);
    }
    if op.rd == 15 {
        core.set_pc_aligned(res);
    } else {
        core.regs[usize::from(op.rd)] = res;
        core.regs[15] = core.regs[15].wrapping_add(4);
    }
    ExecResult::new(fetch_cycles + idle, None)
}

fn exec_mul_long<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let s = (op.flags & 1) != 0;
    let acc = (op.flags & 2) != 0;
    let signed = (op.flags & 4) != 0;
    let rm_val = core.read_reg_arm(op.rm, 12);
    let rs_val = core.read_reg_arm(op.rs_shift, 12);

    let mut prod: u64 = if signed {
        (i64::from(rm_val as i32)).wrapping_mul(i64::from(rs_val as i32)) as u64
    } else {
        u64::from(rm_val).wrapping_mul(u64::from(rs_val))
    };

    let mut idle = 1 + if A::IS_V5 {
        if signed {
            mul_arm9e_cycles_signed(rs_val)
        } else {
            mul_arm9e_cycles_unsigned(rs_val)
        }
    } else if signed {
        mul_booth_cycles_signed(rs_val)
    } else {
        mul_booth_cycles_unsigned(rs_val)
    };

    if acc {
        let lo = u64::from(core.read_reg_arm(op.rn, 12));
        let hi = u64::from(core.read_reg_arm(op.rd, 12));
        prod = prod.wrapping_add((hi << 32) | lo);
        if !A::IS_V5 {
            idle += 1;
        }
    }

    bus.idle_cycles(idle);

    let res_lo = prod as u32;
    let res_hi = (prod >> 32) as u32;
    if s {
        core.set_nz_64(prod);
    }

    if op.rn != 15 {
        core.regs[usize::from(op.rn)] = res_lo;
    }
    if op.rd != 15 {
        core.regs[usize::from(op.rd)] = res_hi;
    }
    if op.rd == 15 {
        core.set_pc_aligned(res_hi);
    } else if op.rn == 15 {
        core.set_pc_aligned(res_lo);
    } else {
        core.regs[15] = core.regs[15].wrapping_add(4);
    }
    ExecResult::new(fetch_cycles + idle, None)
}

fn exec_dsp_mul<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let subop = (op.flags >> 2) & 3;
    let y = (op.flags >> 1) & 1;
    let x = op.flags & 1;
    let rm_val = core.read_reg_arm(op.rm, 8);
    let rs_val = core.read_reg_arm(op.rs_shift, 8);

    let rm_half = if x != 0 {
        (rm_val >> 16) as i16
    } else {
        rm_val as i16
    };
    let rs_half = if y != 0 {
        (rs_val >> 16) as i16
    } else {
        rs_val as i16
    };

    let mut idle = 0u32;
    match subop {
        // SMLAxy: Rd = (Rm_x * Rs_y) + Rn; Q |= signed_overflow
        0 => {
            let prod = i32::from(rm_half).wrapping_mul(i32::from(rs_half));
            let acc = core.read_reg_arm(op.rn, 8) as i32;
            let (res, overflow) = prod.overflowing_add(acc);
            if overflow {
                core.cpsr |= cpsr::Q;
            }
            if op.rd == 15 {
                core.set_pc_aligned(res as u32);
            } else {
                core.regs[usize::from(op.rd)] = res as u32;
                core.regs[15] = core.regs[15].wrapping_add(4);
            }
        }
        // SMLAWy (x == 0) / SMULWy (x == 1)
        1 => {
            let prod = ((i64::from(rm_val as i32) * i64::from(rs_half)) >> 16) as i32;
            let res = if x == 0 {
                let acc = core.read_reg_arm(op.rn, 8) as i32;
                let (sum, overflow) = prod.overflowing_add(acc);
                if overflow {
                    core.cpsr |= cpsr::Q;
                }
                sum
            } else {
                prod
            };
            if op.rd == 15 {
                core.set_pc_aligned(res as u32);
            } else {
                core.regs[usize::from(op.rd)] = res as u32;
                core.regs[15] = core.regs[15].wrapping_add(4);
            }
        }
        // SMLALxy: RdHi:RdLo += Rm_x * Rs_y (flags/Q unaffected)
        2 => {
            idle = 1;
            bus.idle_cycles(1);
            let prod = i64::from(rm_half) * i64::from(rs_half);
            let lo = u64::from(core.read_reg_arm(op.rn, 8));
            let hi = u64::from(core.read_reg_arm(op.rd, 8));
            let acc = ((hi << 32) | lo) as i64;
            let sum = acc.wrapping_add(prod) as u64;
            if op.rn != 15 {
                core.regs[usize::from(op.rn)] = sum as u32;
            }
            if op.rd != 15 {
                core.regs[usize::from(op.rd)] = (sum >> 32) as u32;
            }
            core.regs[15] = core.regs[15].wrapping_add(4);
        }
        // SMULxy: Rd = Rm_x * Rs_y (flags/Q unaffected)
        _ => {
            let prod = i32::from(rm_half).wrapping_mul(i32::from(rs_half));
            if op.rd == 15 {
                core.set_pc_aligned(prod as u32);
            } else {
                core.regs[usize::from(op.rd)] = prod as u32;
                core.regs[15] = core.regs[15].wrapping_add(4);
            }
        }
    }
    ExecResult::new(fetch_cycles + idle, None)
}

fn exec_dsp_sat<A: ArmArch>(core: &mut CpuCore<A>, op: DecodedOp, fetch_cycles: u32) -> ExecResult {
    let rm = core.read_reg_arm(op.rm, 8) as i32;
    let rn = core.read_reg_arm(op.rn, 8) as i32;
    let (res, sat) = match op.flags & 3 {
        // QADD: sat(Rm + Rn)
        0 => sat_add32(rm, rn),
        // QSUB: sat(Rm - Rn)
        1 => sat_sub32(rm, rn),
        // QDADD: sat(Rm + sat(2 * Rn))
        2 => {
            let (dbl, s1) = sat_double32(rn);
            let (sum, s2) = sat_add32(rm, dbl);
            (sum, s1 || s2)
        }
        // QDSUB: sat(Rm - sat(2 * Rn))
        _ => {
            let (dbl, s1) = sat_double32(rn);
            let (diff, s2) = sat_sub32(rm, dbl);
            (diff, s1 || s2)
        }
    };
    if sat {
        core.cpsr |= cpsr::Q;
    }
    if op.rd == 15 {
        core.set_pc_aligned(res);
    } else {
        core.regs[usize::from(op.rd)] = res;
        core.regs[15] = core.regs[15].wrapping_add(4);
    }
    ExecResult::new(fetch_cycles, None)
}

fn exec_clz<A: ArmArch>(core: &mut CpuCore<A>, op: DecodedOp, fetch_cycles: u32) -> ExecResult {
    let val = core.read_reg_arm(op.rm, 8);
    let res = val.leading_zeros();
    if op.rd == 15 {
        core.set_pc_aligned(res);
    } else {
        core.regs[usize::from(op.rd)] = res;
        core.regs[15] = core.regs[15].wrapping_add(4);
    }
    ExecResult::new(fetch_cycles, None)
}

fn exec_bx<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let target = core.read_reg_arm(op.rm, 8);
    core.branch_exchange(target);
    bus.idle_cycles(2);
    ExecResult::new(fetch_cycles + 2, None)
}

fn exec_blx_reg<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    // Read target before overwriting LR (handles `BLX LR`).
    let target = core.read_reg_arm(op.rm, 8);
    core.regs[14] = core.regs[15].wrapping_add(4);
    core.branch_exchange(target);
    bus.idle_cycles(2);
    ExecResult::new(fetch_cycles + 2, None)
}

fn exec_branch<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    if (op.flags & 1) != 0 {
        core.regs[14] = core.regs[15].wrapping_add(4);
    }
    let target = core.regs[15].wrapping_add(8).wrapping_add(op.imm);
    core.regs[15] = target & !3;
    bus.idle_cycles(2);
    ExecResult::new(fetch_cycles + 2, None)
}

fn exec_blx_imm<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    core.regs[14] = core.regs[15].wrapping_add(4);
    let target = core.regs[15].wrapping_add(8).wrapping_add(op.imm);
    core.cpsr |= cpsr::T;
    core.regs[15] = target & !1;
    bus.idle_cycles(2);
    ExecResult::new(fetch_cycles + 2, None)
}

fn exec_swp<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let byte = (op.flags & 1) != 0;
    let addr = core.read_reg_arm(op.rn, 12);
    let store_val = core.read_reg_arm(op.rm, 12);

    let (old_val, mem_cyc, written_addr) = if byte {
        let (v, c1) = bus.read8(addr);
        let c2 = bus.write8(addr, store_val as u8);
        (u32::from(v), c1 + c2, addr)
    } else {
        let aligned = addr & !3;
        let (word, c1) = bus.read32(aligned);
        let rotated = word.rotate_right((addr & 3) * 8);
        let c2 = bus.write32(aligned, store_val);
        (rotated, c1 + c2, aligned)
    };

    bus.idle_cycles(1);
    if op.rd == 15 {
        core.set_pc_aligned(old_val);
    } else {
        core.regs[usize::from(op.rd)] = old_val;
        core.regs[15] = core.regs[15].wrapping_add(4);
    }
    ExecResult::new(
        fetch_cycles + mem_cyc + 1,
        Some(StoreSpan::single(written_addr)),
    )
}

fn exec_single<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
    reg_offset: bool,
) -> ExecResult {
    let p = (op.flags & 0x10) != 0;
    let u = (op.flags & 0x08) != 0;
    let b = (op.flags & 0x04) != 0;
    let w = (op.flags & 0x02) != 0;
    let l = (op.flags & 0x01) != 0;

    let base = core.read_reg_arm(op.rn, 8);
    let offset = if reg_offset {
        let shift_type = op.rs_shift >> 5;
        let imm5 = op.rs_shift & 0x1F;
        let rm_val = core.read_reg_arm(op.rm, 8);
        shift_imm(rm_val, shift_type, imm5, core.flag_c()).0
    } else {
        op.imm
    };

    let updated_base = if u {
        base.wrapping_add(offset)
    } else {
        base.wrapping_sub(offset)
    };
    let ea = if p { updated_base } else { base };
    let do_writeback = !p || w;

    if l {
        let (val, mem_cyc) = if b {
            let (v, c) = bus.read8(ea);
            (u32::from(v), c)
        } else {
            let (word, c) = bus.read32(ea & !3);
            (word.rotate_right((ea & 3) * 8), c)
        };
        // Writeback happens before Rd write so `LDR Rn, [Rn, #off]!` keeps the loaded value.
        if do_writeback && op.rn != op.rd {
            core.regs[usize::from(op.rn)] = updated_base;
        }
        let mut cyc = if A::IS_V5 {
            fetch_cycles.max(mem_cyc)
        } else {
            bus.idle_cycles(1);
            fetch_cycles + mem_cyc + 1
        };
        if op.rd == 15 {
            if !b {
                core.load_pc_interwork(val);
            } else {
                core.set_pc_aligned(val);
            }
            bus.idle_cycles(2);
            cyc += 2;
        } else {
            core.regs[usize::from(op.rd)] = val;
            core.regs[15] = core.regs[15].wrapping_add(4);
        }
        ExecResult::new(cyc, None)
    } else {
        // STR / STRB: R15 stores PC + 12.
        let store_val = core.read_reg_arm(op.rd, 12);
        let (mem_cyc, written_addr) = if b {
            (bus.write8(ea, store_val as u8), ea)
        } else {
            let aligned = ea & !3;
            (bus.write32(aligned, store_val), aligned)
        };
        if do_writeback {
            core.regs[usize::from(op.rn)] = updated_base;
        }
        core.regs[15] = core.regs[15].wrapping_add(4);
        let cyc = if A::IS_V5 {
            fetch_cycles.max(mem_cyc)
        } else {
            fetch_cycles + mem_cyc
        };
        ExecResult::new(cyc, Some(StoreSpan::single(written_addr)))
    }
}

fn exec_halfword<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let p = (op.flags & 0x10) != 0;
    let u = (op.flags & 0x08) != 0;
    let i = (op.flags & 0x04) != 0;
    let w = (op.flags & 0x02) != 0;
    let l = (op.flags & 0x01) != 0;
    let sh = op.rs_shift; // 1 = H, 2 = SB / LDRD, 3 = SH / STRD

    let base = core.read_reg_arm(op.rn, 8);
    let offset = if i {
        op.imm
    } else {
        core.read_reg_arm(op.rm, 8)
    };
    let updated_base = if u {
        base.wrapping_add(offset)
    } else {
        base.wrapping_sub(offset)
    };
    let ea = if p { updated_base } else { base };
    let do_writeback = !p || w;

    match (l, sh) {
        // STRH
        (false, 1) => {
            let val = core.read_reg_arm(op.rd, 12) as u16;
            let aligned = ea & !1;
            let mem_cyc = bus.write16(aligned, val);
            if do_writeback {
                core.regs[usize::from(op.rn)] = updated_base;
            }
            core.regs[15] = core.regs[15].wrapping_add(4);
            let cyc = if A::IS_V5 {
                fetch_cycles.max(mem_cyc)
            } else {
                fetch_cycles + mem_cyc
            };
            ExecResult::new(cyc, Some(StoreSpan::single(aligned)))
        }
        // LDRD (ARMv5TE)
        (false, 2) => {
            let aligned = ea & !3;
            let (lo, c1) = bus.read32(aligned);
            let (hi, c2) = bus.read32(aligned.wrapping_add(4));
            if do_writeback {
                core.regs[usize::from(op.rn)] = updated_base;
            }
            let rd = usize::from(op.rd);
            core.regs[rd] = lo;
            core.regs[rd + 1] = hi;
            let pc_affected = do_writeback && op.rn == 15;
            if !pc_affected {
                core.regs[15] = core.regs[15].wrapping_add(4);
            }
            let cyc = if A::IS_V5 {
                if pc_affected {
                    bus.idle_cycles(2);
                    fetch_cycles.max(c1 + c2) + 2
                } else {
                    fetch_cycles.max(c1 + c2)
                }
            } else {
                bus.idle_cycles(1);
                fetch_cycles + c1 + c2 + 1
            };
            ExecResult::new(cyc, None)
        }
        // STRD (ARMv5TE)
        (false, 3) => {
            let rd = usize::from(op.rd);
            let lo = core.regs[rd];
            let hi = core.regs[rd + 1];
            let aligned = ea & !3;
            let addr_hi = aligned.wrapping_add(4);
            let c1 = bus.write32(aligned, lo);
            let c2 = bus.write32(addr_hi, hi);
            if do_writeback {
                core.regs[usize::from(op.rn)] = updated_base;
            }
            let pc_affected = do_writeback && op.rn == 15;
            if !pc_affected {
                core.regs[15] = core.regs[15].wrapping_add(4);
            }
            let cyc = if A::IS_V5 {
                if pc_affected {
                    bus.idle_cycles(2);
                    fetch_cycles.max(c1 + c2) + 2
                } else {
                    fetch_cycles.max(c1 + c2)
                }
            } else {
                fetch_cycles + c1 + c2
            };
            ExecResult::new(cyc, Some(StoreSpan::range(aligned, addr_hi)))
        }
        // LDRH
        (true, 1) => {
            let (raw, mem_cyc) = bus.read16(ea & !1);
            // ARMv4T rotates odd-aligned LDRH right by 8; ARMv5TE force-aligns.
            let val = if !A::IS_V5 && (ea & 1) != 0 {
                u32::from(raw).rotate_right(8)
            } else {
                u32::from(raw)
            };
            finish_load(
                core,
                bus,
                op.rd,
                op.rn,
                do_writeback,
                updated_base,
                val,
                fetch_cycles,
                mem_cyc,
            )
        }
        // LDRSB
        (true, 2) => {
            let (raw, mem_cyc) = bus.read8(ea);
            let val = (raw as i8 as i32) as u32;
            finish_load(
                core,
                bus,
                op.rd,
                op.rn,
                do_writeback,
                updated_base,
                val,
                fetch_cycles,
                mem_cyc,
            )
        }
        // LDRSH
        (true, 3) => {
            let (raw, mem_cyc) = bus.read16(ea & !1);
            let val = if !A::IS_V5 && (ea & 1) != 0 {
                // ARMv4T odd-aligned LDRSH still performs a 16-bit read and sign-extends the high byte.
                ((raw >> 8) as i8 as i32) as u32
            } else {
                (raw as i16 as i32) as u32
            };
            finish_load(
                core,
                bus,
                op.rd,
                op.rn,
                do_writeback,
                updated_base,
                val,
                fetch_cycles,
                mem_cyc,
            )
        }
        _ => {
            let cyc = fetch_cycles + core.take_exception(bus, Exception::Undefined, 4);
            ExecResult::new(cyc, None)
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn finish_load<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    rd: u8,
    rn: u8,
    do_writeback: bool,
    updated_base: u32,
    val: u32,
    fetch_cycles: u32,
    mem_cyc: u32,
) -> ExecResult {
    if do_writeback && rn != rd {
        core.regs[usize::from(rn)] = updated_base;
    }
    let mut cyc = if A::IS_V5 {
        fetch_cycles.max(mem_cyc)
    } else {
        bus.idle_cycles(1);
        fetch_cycles + mem_cyc + 1
    };
    if rd == 15 {
        core.set_pc_aligned(val);
        bus.idle_cycles(2);
        cyc += 2;
    } else {
        core.regs[usize::from(rd)] = val;
        core.regs[15] = core.regs[15].wrapping_add(4);
    }
    ExecResult::new(cyc, None)
}

fn exec_block_transfer<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let p = (op.flags & 0x10) != 0;
    let u = (op.flags & 0x08) != 0;
    let s = (op.flags & 0x04) != 0;
    let w = (op.flags & 0x02) != 0;
    let l = (op.flags & 0x01) != 0;
    let rn = usize::from(op.rn);
    let rlist = op.imm as u16;
    let old_base = core.read_reg_arm(op.rn, 8);

    // Empty register list quirk:
    // - ARMv4T: transfers R15 and adjusts Rn by +/- 0x40 (if W=1)
    // - ARMv5TE: transfers nothing, adjusts Rn by +/- 0x40 (if W=1)
    if rlist == 0 {
        let final_base = if u {
            old_base.wrapping_add(0x40)
        } else {
            old_base.wrapping_sub(0x40)
        };
        if !A::IS_V5 {
            let addr = match (u, p) {
                (true, false) => old_base,
                (true, true) => old_base.wrapping_add(4),
                (false, false) => old_base.wrapping_sub(0x3C),
                (false, true) => old_base.wrapping_sub(0x40),
            } & !3;
            if l {
                let (val, mem_cyc) = bus.read32(addr);
                if w && rn != 15 {
                    core.regs[rn] = final_base;
                }
                if s {
                    core.restore_cpsr_from_spsr();
                }
                core.set_pc_aligned(val);
                bus.idle_cycles(3);
                return ExecResult::new(fetch_cycles + mem_cyc + 3, None);
            } else {
                let pc12 = core.regs[15].wrapping_add(12);
                let mem_cyc = bus.write32(addr, pc12);
                if w {
                    core.regs[rn] = final_base;
                }
                if !(w && rn == 15) {
                    core.regs[15] = core.regs[15].wrapping_add(4);
                }
                return ExecResult::new(fetch_cycles + mem_cyc, Some(StoreSpan::single(addr)));
            }
        } else {
            if w {
                core.regs[rn] = final_base;
            }
            if !(w && rn == 15) {
                core.regs[15] = core.regs[15].wrapping_add(4);
            }
            return ExecResult::new(fetch_cycles, None);
        }
    }

    let count = rlist.count_ones();
    let bytes = count * 4;
    let final_base = if u {
        old_base.wrapping_add(bytes)
    } else {
        old_base.wrapping_sub(bytes)
    };
    let start_addr = match (u, p) {
        (true, false) => old_base,
        (true, true) => old_base.wrapping_add(4),
        (false, false) => old_base.wrapping_sub(bytes).wrapping_add(4),
        (false, true) => old_base.wrapping_sub(bytes),
    } & !3;

    let mut addr = start_addr;
    let mut mem_cyc = 0u32;

    if l {
        let load_pc = (rlist & (1u16 << 15)) != 0;
        let use_user_bank = s && !load_pc;
        let restore_cpsr = s && load_pc;
        let rn_in_rlist = (rlist & (1u16 << rn)) != 0;

        // Exact ARMv4T vs ARMv5TE LDM base writeback rule when Rn is in rlist:
        // - ARMv4T: NO writeback if Rn is in rlist.
        // - ARMv5TE: writeback iff Rn is the ONLY register in rlist OR Rn is NOT the LAST register.
        let do_writeback = if !w {
            false
        } else if !rn_in_rlist {
            true
        } else if !A::IS_V5 {
            false
        } else {
            let only_reg = rlist == (1u16 << rn);
            let not_last = (rlist >> (rn + 1)) != 0;
            only_reg || not_last
        };

        for r in 0..15usize {
            if (rlist & (1u16 << r)) != 0 {
                let (val, c) = bus.read32(addr);
                mem_cyc += c;
                if use_user_bank {
                    core.write_user_reg(r, val);
                } else {
                    core.regs[r] = val;
                }
                addr = addr.wrapping_add(4);
            }
        }

        if load_pc {
            let (pc_val, c) = bus.read32(addr);
            mem_cyc += c;
            // Apply writeback to pre-exception-return bank before restoring SPSR -> CPSR.
            if do_writeback && rn != 15 {
                core.regs[rn] = final_base;
            }
            if restore_cpsr {
                core.restore_cpsr_from_spsr();
                core.set_pc_aligned(pc_val);
            } else {
                core.load_pc_interwork(pc_val);
            }
            let cyc = if A::IS_V5 {
                bus.idle_cycles(2);
                fetch_cycles.max(mem_cyc) + 2
            } else {
                bus.idle_cycles(3);
                fetch_cycles + mem_cyc + 3
            };
            ExecResult::new(cyc, None)
        } else {
            if do_writeback {
                if use_user_bank {
                    core.write_user_reg(rn, final_base);
                } else {
                    core.regs[rn] = final_base;
                }
            }
            if !(do_writeback && rn == 15) {
                core.regs[15] = core.regs[15].wrapping_add(4);
            }
            let cyc = if A::IS_V5 {
                fetch_cycles.max(mem_cyc)
            } else {
                bus.idle_cycles(1);
                fetch_cycles + mem_cyc + 1
            };
            ExecResult::new(cyc, None)
        }
    } else {
        // STM
        let use_user_bank = s;
        let rn_is_first = (rlist & ((1u16 << rn) - 1)) == 0;
        let mut last_addr = start_addr;

        for r in 0..16usize {
            if (rlist & (1u16 << r)) != 0 {
                let val = if r == rn && w && !A::IS_V5 && !rn_is_first {
                    // ARMv4T STM base-in-rlist (not first): writeback has already updated
                    // the target register bank (including R15 and S=1 User bank).
                    final_base
                } else if r == 15 {
                    core.regs[15].wrapping_add(12)
                } else if r == rn && w && (!use_user_bank || core.user_reg_aliases_active(r)) {
                    // ARMv4T (when Rn is first) & ARMv5TE (always): store OLD base.
                    old_base
                } else if use_user_bank {
                    core.read_user_reg(r)
                } else {
                    core.regs[r]
                };
                mem_cyc += bus.write32(addr, val);
                last_addr = addr;
                addr = addr.wrapping_add(4);
            }
        }

        if w {
            if use_user_bank {
                core.write_user_reg(rn, final_base);
            } else {
                core.regs[rn] = final_base;
            }
        }
        if !(w && rn == 15) {
            core.regs[15] = core.regs[15].wrapping_add(4);
        }
        let cyc = if A::IS_V5 {
            fetch_cycles.max(mem_cyc)
        } else {
            fetch_cycles + mem_cyc
        };
        ExecResult::new(cyc, Some(StoreSpan::range(start_addr, last_addr)))
    }
}

fn exec_mrs<A: ArmArch>(core: &mut CpuCore<A>, op: DecodedOp, fetch_cycles: u32) -> ExecResult {
    let use_spsr = (op.flags & 1) != 0;
    let val = if use_spsr {
        core.spsr().unwrap_or(core.cpsr)
    } else {
        core.cpsr
    };
    if op.rd == 15 {
        // MRS R15 writes the PSR into pipelined R15 without flushing the pipeline,
        // so R15 advances by +4 (resulting in pipelined PC = val + 4).
        core.regs[15] = val.wrapping_sub(4);
    } else {
        core.regs[usize::from(op.rd)] = val;
        core.regs[15] = core.regs[15].wrapping_add(4);
    }
    ExecResult::new(fetch_cycles, None)
}

fn exec_msr<A: ArmArch>(
    core: &mut CpuCore<A>,
    flags: u8,
    val: u32,
    fetch_cycles: u32,
) -> ExecResult {
    let use_spsr = (flags & 0x10) != 0;
    let field_mask = flags & 0xF;
    let privileged = core.mode() != Mode::User;
    let was_thumb = core.thumb();

    let mut byte_mask = 0u32;
    if (field_mask & 1) != 0 && (use_spsr || privileged) {
        byte_mask |= 0x0000_00FF;
    }
    if (field_mask & 2) != 0 && (use_spsr || privileged) {
        byte_mask |= 0x0000_FF00;
    }
    if (field_mask & 4) != 0 && (use_spsr || privileged) {
        byte_mask |= 0x00FF_0000;
    }
    if (field_mask & 8) != 0 {
        byte_mask |= 0xFF00_0000;
    }

    let arch_mask = core.psr_mask();
    let effective_mask = byte_mask & arch_mask;

    if use_spsr {
        if let Some(cur_spsr) = core.spsr() {
            let next = (cur_spsr & !effective_mask) | (val & effective_mask);
            core.set_spsr(next);
        }
    } else {
        // Bit 4 (M[4]) is hardwired to 1 in CPSR on 32-bit ARMv4T/ARMv5TE cores.
        let next = ((core.cpsr & !effective_mask) | (val & effective_mask)) | 0x10;
        core.write_cpsr(next);
    }

    // MSR does not flush the pipeline; if an ARM MSR sets CPSR.T = 1, pipelined R15
    // still advances by +4 from PC+8 to PC+12 (which is regs[15] + 4 in Thumb view).
    let step = if !use_spsr && !was_thumb && core.thumb() {
        8
    } else {
        4
    };
    core.regs[15] = core.regs[15].wrapping_add(step);
    ExecResult::new(fetch_cycles, None)
}

fn exec_swi<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let next_pc = core.regs[15].wrapping_add(4);
    core.regs[15] = next_pc;
    let handled = bus.on_swi_with_state(op.imm, &mut core.regs, &mut core.cpsr, &mut core.halted);
    if handled {
        let extra = bus.take_swi_extra_cycles();
        if extra > 0 {
            bus.idle_cycles(extra);
        }
        ExecResult::new(fetch_cycles.saturating_add(extra), None)
    } else {
        // Restore instr_addr so `take_exception` saves `LR_svc = instr_addr + 4`.
        core.regs[15] = next_pc.wrapping_sub(4);
        let cyc = fetch_cycles + core.take_exception(bus, Exception::Swi, 4);
        ExecResult::new(cyc, None)
    }
}

fn exec_cp_transfer<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let cp_num = op.flags & 0xF;
    let is_mrc = (op.flags & 0x10) != 0;
    let crn = op.rn;
    let crm = op.rm;
    let opc2 = op.rs_shift & 7;

    if !A::HAS_CP15 || cp_num != 15 || core.mode() == Mode::User {
        let cyc = fetch_cycles + core.take_exception(bus, Exception::Undefined, 4);
        return ExecResult::new(cyc, None);
    }

    if is_mrc {
        let val = bus
            .on_cp15_read(crn, crm, opc2)
            .unwrap_or_else(|| core.cp15.read(crn, crm, opc2));
        if op.rd == 15 {
            // `MRC` with `Rd = R15` transfers bits 31..28 into CPSR N,Z,C,V flags.
            core.cpsr = (core.cpsr & !cpsr::NZCV) | (val & cpsr::NZCV);
        } else {
            core.regs[usize::from(op.rd)] = val;
        }
    } else {
        // `MCR` with `Rd = R15` transfers `PC + 12`.
        let val = core.read_reg_arm(op.rd, 12);
        let effect = core.cp15.write(crn, crm, opc2, val);
        let _ = bus.on_cp15_write(crn, crm, opc2, val);
        if effect.invalidate_icache {
            core.cp15_cache_epoch = core.cp15_cache_epoch.wrapping_add(1);
        }
        if effect.halt {
            core.halted = true;
        }
    }

    bus.idle_cycles(1);
    core.regs[15] = core.regs[15].wrapping_add(4);
    ExecResult::new(fetch_cycles + 1, None)
}
