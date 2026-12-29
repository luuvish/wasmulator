// SPDX-License-Identifier: MIT
//! Complete Thumb (16-bit) instruction decoder and executor (Formats 1–19 plus
//! ARMv5TE `BLX` register/immediate and `BKPT`).

use crate::ir::{DecodedOp, ExecResult, OpKind, StoreSpan, AUX_ENDS_BLOCK, AUX_THUMB};
use crate::shifter::{
    adc_with_flags, add_with_flags, cond_passed, mul_arm9e_cycles_signed, mul_booth_cycles_signed,
    sbc_with_flags, shift_imm, shift_reg, sub_with_flags,
};
use crate::{cpsr, ArmArch, BusArm, CpuCore, Exception};

/// Decode a 16-bit Thumb opcode into a compact [`DecodedOp`] for architecture `A`.
pub fn decode_thumb<A: ArmArch>(op: u16) -> DecodedOp {
    let top3 = (op >> 13) & 7;
    match top3 {
        // Formats 1 & 2
        0b000 => {
            if (op & 0x1800) == 0x1800 {
                // Format 2: Add/subtract (00011 I op Rn/imm3 Rs Rd)
                let imm_flag = ((op >> 10) & 1) as u8;
                let sub_flag = ((op >> 9) & 1) as u8;
                let rn_or_imm = ((op >> 6) & 7) as u8;
                let rs = ((op >> 3) & 7) as u8;
                let rd = (op & 7) as u8;
                DecodedOp {
                    kind: OpKind::ThumbAddSub,
                    cond: 0xE,
                    rd,
                    rn: rs,
                    rm: rn_or_imm,
                    flags: (imm_flag << 1) | sub_flag,
                    aux: AUX_THUMB,
                    imm: u32::from(rn_or_imm),
                    rs_shift: 0,
                }
            } else {
                // Format 1: Move shifted register (000 op offset5 Rs Rd)
                let shift_type = ((op >> 11) & 3) as u8;
                let imm5 = ((op >> 6) & 0x1F) as u8;
                let rs = ((op >> 3) & 7) as u8;
                let rd = (op & 7) as u8;
                DecodedOp {
                    kind: OpKind::ThumbShiftImm,
                    cond: 0xE,
                    rd,
                    rn: rs,
                    rs_shift: (shift_type << 5) | imm5,
                    aux: AUX_THUMB,
                    ..DecodedOp::empty()
                }
            }
        }
        // Format 3: Move/compare/add/subtract immediate (001 op Rd offset8)
        0b001 => {
            let subop = ((op >> 11) & 3) as u8;
            let rd = ((op >> 8) & 7) as u8;
            let imm8 = u32::from(op & 0xFF);
            DecodedOp {
                kind: OpKind::ThumbImm8,
                cond: 0xE,
                rd,
                flags: subop,
                aux: AUX_THUMB,
                imm: imm8,
                ..DecodedOp::empty()
            }
        }
        // Formats 4, 5, 6, 7, 8
        0b010 => {
            let bits12_10 = (op >> 10) & 7;
            match bits12_10 {
                // Format 4: ALU operations (010000 op Rs Rd)
                0b000 => {
                    let alu_op = ((op >> 6) & 0xF) as u8;
                    let rs = ((op >> 3) & 7) as u8;
                    let rd = (op & 7) as u8;
                    DecodedOp {
                        kind: OpKind::ThumbAlu,
                        cond: 0xE,
                        rd,
                        rm: rs,
                        flags: alu_op,
                        aux: AUX_THUMB,
                        ..DecodedOp::empty()
                    }
                }
                // Format 5: Hi register operations / BX / ARMv5TE BLX (010001 op H1 H2 Rs Rd)
                0b001 => {
                    let subop = ((op >> 8) & 3) as u8;
                    let h1 = ((op >> 7) & 1) as u8;
                    let h2 = ((op >> 6) & 1) as u8;
                    let rs = (h2 << 3) | (((op >> 3) & 7) as u8);
                    let rd = (h1 << 3) | ((op & 7) as u8);

                    if subop == 3 && h1 == 1 && !A::IS_V5 {
                        return DecodedOp {
                            kind: OpKind::ThumbUndef,
                            cond: 0xE,
                            aux: AUX_THUMB | AUX_ENDS_BLOCK,
                            imm: u32::from(op),
                            ..DecodedOp::empty()
                        };
                    }

                    let ends = subop == 3 || (subop != 1 && rd == 15);
                    DecodedOp {
                        kind: OpKind::ThumbHiReg,
                        cond: 0xE,
                        rd,
                        rm: rs,
                        flags: (subop << 1) | h1,
                        aux: AUX_THUMB | if ends { AUX_ENDS_BLOCK } else { 0 },
                        ..DecodedOp::empty()
                    }
                }
                // Format 6: PC-relative load (01001 Rd word8)
                0b010 | 0b011 => {
                    let rd = ((op >> 8) & 7) as u8;
                    let imm = u32::from(op & 0xFF) << 2;
                    DecodedOp {
                        kind: OpKind::ThumbPcRelLoad,
                        cond: 0xE,
                        rd,
                        aux: AUX_THUMB,
                        imm,
                        ..DecodedOp::empty()
                    }
                }
                // Formats 7 & 8: Load/store with register offset (0101 op[11:10] bit9 Ro Rb Rd)
                _ => {
                    let ro = ((op >> 6) & 7) as u8;
                    let rb = ((op >> 3) & 7) as u8;
                    let rd = (op & 7) as u8;
                    let sub = ((op >> 10) & 3) as u8;
                    if (op & (1 << 9)) == 0 {
                        // Format 7: 00=STR, 01=STRB, 10=LDR, 11=LDRB
                        DecodedOp {
                            kind: OpKind::ThumbLdrStrReg,
                            cond: 0xE,
                            rd,
                            rn: rb,
                            rm: ro,
                            flags: sub,
                            aux: AUX_THUMB,
                            ..DecodedOp::empty()
                        }
                    } else {
                        // Format 8: 00=STRH, 01=LDSB, 10=LDRH, 11=LDSH
                        DecodedOp {
                            kind: OpKind::ThumbHalfwordReg,
                            cond: 0xE,
                            rd,
                            rn: rb,
                            rm: ro,
                            flags: sub,
                            aux: AUX_THUMB,
                            ..DecodedOp::empty()
                        }
                    }
                }
            }
        }
        // Format 9: Load/store with immediate offset (011 B L offset5 Rb Rd)
        0b011 => {
            let b = ((op >> 12) & 1) as u8;
            let l = ((op >> 11) & 1) as u8;
            let off5 = u32::from((op >> 6) & 0x1F);
            let offset = if b != 0 { off5 } else { off5 << 2 };
            let rb = ((op >> 3) & 7) as u8;
            let rd = (op & 7) as u8;
            DecodedOp {
                kind: OpKind::ThumbLdrStrImm,
                cond: 0xE,
                rd,
                rn: rb,
                flags: (b << 1) | l,
                aux: AUX_THUMB,
                imm: offset,
                ..DecodedOp::empty()
            }
        }
        // Formats 10 & 11
        0b100 => {
            if (op & 0x1000) == 0 {
                // Format 10: Load/store halfword (1000 L offset5 Rb Rd)
                let l = ((op >> 11) & 1) as u8;
                let offset = u32::from((op >> 6) & 0x1F) << 1;
                let rb = ((op >> 3) & 7) as u8;
                let rd = (op & 7) as u8;
                DecodedOp {
                    kind: OpKind::ThumbHalfwordImm,
                    cond: 0xE,
                    rd,
                    rn: rb,
                    flags: l,
                    aux: AUX_THUMB,
                    imm: offset,
                    ..DecodedOp::empty()
                }
            } else {
                // Format 11: SP-relative load/store (1001 L Rd word8)
                let l = ((op >> 11) & 1) as u8;
                let rd = ((op >> 8) & 7) as u8;
                let offset = u32::from(op & 0xFF) << 2;
                DecodedOp {
                    kind: OpKind::ThumbSpRel,
                    cond: 0xE,
                    rd,
                    flags: l,
                    aux: AUX_THUMB,
                    imm: offset,
                    ..DecodedOp::empty()
                }
            }
        }
        // Formats 12, 13, 14, and ARMv5TE BKPT
        0b101 => {
            if (op & 0x1000) == 0 {
                // Format 12: Load address (1010 SP Rd word8)
                let use_sp = ((op >> 11) & 1) as u8;
                let rd = ((op >> 8) & 7) as u8;
                let offset = u32::from(op & 0xFF) << 2;
                DecodedOp {
                    kind: OpKind::ThumbLoadAddr,
                    cond: 0xE,
                    rd,
                    flags: use_sp,
                    aux: AUX_THUMB,
                    imm: offset,
                    ..DecodedOp::empty()
                }
            } else if (op & 0x0F00) == 0x0000 {
                // Format 13: Add offset to Stack Pointer (1011 0000 S sword7)
                let sub = ((op >> 7) & 1) as u8;
                let offset = u32::from(op & 0x7F) << 2;
                DecodedOp {
                    kind: OpKind::ThumbAddSp,
                    cond: 0xE,
                    flags: sub,
                    aux: AUX_THUMB,
                    imm: offset,
                    ..DecodedOp::empty()
                }
            } else if (op & 0x0600) == 0x0400 {
                // Format 14: Push/pop registers (1011 L 10 R rlist)
                let l = ((op >> 11) & 1) as u8;
                let r = ((op >> 8) & 1) as u8;
                let rlist = u32::from(op & 0xFF);
                let ends = l == 1 && (r == 1 || rlist == 0);
                DecodedOp {
                    kind: OpKind::ThumbPushPop,
                    cond: 0xE,
                    flags: (l << 1) | r,
                    aux: AUX_THUMB | if ends { AUX_ENDS_BLOCK } else { 0 },
                    imm: rlist,
                    ..DecodedOp::empty()
                }
            } else if (op & 0x0F00) == 0x0E00 && A::IS_V5 {
                // ARMv5TE BKPT: 1011 1110 imm8
                DecodedOp {
                    kind: OpKind::ThumbBkpt,
                    cond: 0xE,
                    aux: AUX_THUMB | AUX_ENDS_BLOCK,
                    imm: u32::from(op & 0xFF),
                    ..DecodedOp::empty()
                }
            } else {
                DecodedOp {
                    kind: OpKind::ThumbUndef,
                    cond: 0xE,
                    aux: AUX_THUMB | AUX_ENDS_BLOCK,
                    imm: u32::from(op),
                    ..DecodedOp::empty()
                }
            }
        }
        // Formats 15, 16, 17
        0b110 => {
            if (op & 0x1000) == 0 {
                // Format 15: Multiple load/store (1100 L Rb rlist)
                let l = ((op >> 11) & 1) as u8;
                let rb = ((op >> 8) & 7) as u8;
                let rlist = u32::from(op & 0xFF);
                let ends = l == 1 && rlist == 0;
                DecodedOp {
                    kind: OpKind::ThumbLdmStm,
                    cond: 0xE,
                    rn: rb,
                    flags: l,
                    aux: AUX_THUMB | if ends { AUX_ENDS_BLOCK } else { 0 },
                    imm: rlist,
                    ..DecodedOp::empty()
                }
            } else {
                let cond = ((op >> 8) & 0xF) as u8;
                if cond == 0xF {
                    // Format 17: SWI (1101 1111 imm8)
                    DecodedOp {
                        kind: OpKind::ThumbSwi,
                        cond: 0xE,
                        aux: AUX_THUMB | AUX_ENDS_BLOCK,
                        imm: u32::from(op & 0xFF),
                        ..DecodedOp::empty()
                    }
                } else if cond == 0xE {
                    // Permanently undefined space in Format 16 (cond == 0xE)
                    DecodedOp {
                        kind: OpKind::ThumbUndef,
                        cond: 0xE,
                        aux: AUX_THUMB | AUX_ENDS_BLOCK,
                        imm: u32::from(op),
                        ..DecodedOp::empty()
                    }
                } else {
                    // Format 16: Conditional branch (1101 cond soffset8)
                    let off = ((i32::from((op & 0xFF) as i8)) << 1) as u32;
                    DecodedOp {
                        kind: OpKind::ThumbBranchCond,
                        cond,
                        aux: AUX_THUMB | AUX_ENDS_BLOCK,
                        imm: off,
                        ..DecodedOp::empty()
                    }
                }
            }
        }
        // Formats 18 & 19 (and ARMv5TE BLX suffix)
        _ => {
            let h = ((op >> 11) & 3) as u8;
            let off11 = u32::from(op & 0x7FF);
            match h {
                // Format 18: Unconditional branch (11100 offset11)
                0 => {
                    let off = (((off11 as i32) << 21) >> 20) as u32;
                    DecodedOp {
                        kind: OpKind::ThumbBranch,
                        cond: 0xE,
                        aux: AUX_THUMB | AUX_ENDS_BLOCK,
                        imm: off,
                        ..DecodedOp::empty()
                    }
                }
                // Format 19c: ARMv5TE BLX suffix (11101 offset11)
                1 => {
                    if A::IS_V5 {
                        DecodedOp {
                            kind: OpKind::ThumbBlxSuffix,
                            cond: 0xE,
                            aux: AUX_THUMB | AUX_ENDS_BLOCK,
                            imm: off11 << 1,
                            ..DecodedOp::empty()
                        }
                    } else {
                        DecodedOp {
                            kind: OpKind::ThumbUndef,
                            cond: 0xE,
                            aux: AUX_THUMB | AUX_ENDS_BLOCK,
                            imm: u32::from(op),
                            ..DecodedOp::empty()
                        }
                    }
                }
                // Format 19a: BL/BLX prefix (11110 offset11)
                2 => {
                    let off = (((off11 as i32) << 21) >> 9) as u32;
                    DecodedOp {
                        kind: OpKind::ThumbBlPrefix,
                        cond: 0xE,
                        aux: AUX_THUMB,
                        imm: off,
                        ..DecodedOp::empty()
                    }
                }
                // Format 19b: BL suffix (11111 offset11)
                _ => DecodedOp {
                    kind: OpKind::ThumbBlSuffix,
                    cond: 0xE,
                    aux: AUX_THUMB | AUX_ENDS_BLOCK,
                    imm: off11 << 1,
                    ..DecodedOp::empty()
                },
            }
        }
    }
}

/// Execute one pre-decoded 16-bit Thumb [`DecodedOp`].
#[inline]
pub fn exec_thumb_op<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let res = match op.kind {
        OpKind::ThumbUndef => {
            let cyc = fetch_cycles + core.take_exception(bus, Exception::Undefined, 2);
            ExecResult::new(cyc, None)
        }
        OpKind::ThumbShiftImm => exec_shift_imm(core, op, fetch_cycles),
        OpKind::ThumbAddSub => exec_add_sub(core, op, fetch_cycles),
        OpKind::ThumbImm8 => exec_imm8(core, op, fetch_cycles),
        OpKind::ThumbAlu => exec_alu(core, bus, op, fetch_cycles),
        OpKind::ThumbHiReg => exec_hi_reg(core, bus, op, fetch_cycles),
        OpKind::ThumbPcRelLoad => exec_pc_rel_load(core, bus, op, fetch_cycles),
        OpKind::ThumbLdrStrReg => exec_ldr_str_reg(core, bus, op, fetch_cycles),
        OpKind::ThumbHalfwordReg => exec_halfword_reg(core, bus, op, fetch_cycles),
        OpKind::ThumbLdrStrImm => exec_ldr_str_imm(core, bus, op, fetch_cycles),
        OpKind::ThumbHalfwordImm => exec_halfword_imm(core, bus, op, fetch_cycles),
        OpKind::ThumbSpRel => exec_sp_rel(core, bus, op, fetch_cycles),
        OpKind::ThumbLoadAddr => exec_load_addr(core, op, fetch_cycles),
        OpKind::ThumbAddSp => exec_add_sp(core, op, fetch_cycles),
        OpKind::ThumbPushPop => exec_push_pop(core, bus, op, fetch_cycles),
        OpKind::ThumbLdmStm => exec_ldm_stm(core, bus, op, fetch_cycles),
        OpKind::ThumbBranchCond => exec_branch_cond(core, bus, op, fetch_cycles),
        OpKind::ThumbSwi => exec_thumb_swi(core, bus, op, fetch_cycles),
        OpKind::ThumbBranch => {
            let target = core.regs[15].wrapping_add(4).wrapping_add(op.imm);
            core.regs[15] = target & !1;
            bus.idle_cycles(2);
            ExecResult::new(fetch_cycles + 2, None)
        }
        OpKind::ThumbBlPrefix => {
            core.regs[14] = core.regs[15].wrapping_add(4).wrapping_add(op.imm);
            core.regs[15] = core.regs[15].wrapping_add(2);
            ExecResult::new(fetch_cycles, None)
        }
        OpKind::ThumbBlSuffix => {
            let target = core.regs[14].wrapping_add(op.imm);
            core.regs[14] = core.regs[15].wrapping_add(2) | 1;
            core.regs[15] = target & !1;
            bus.idle_cycles(2);
            ExecResult::new(fetch_cycles + 2, None)
        }
        OpKind::ThumbBlxSuffix => {
            let target = core.regs[14].wrapping_add(op.imm);
            core.regs[14] = core.regs[15].wrapping_add(2) | 1;
            core.cpsr &= !cpsr::T;
            core.regs[15] = target & !3;
            bus.idle_cycles(2);
            ExecResult::new(fetch_cycles + 2, None)
        }
        OpKind::ThumbBkpt => {
            // Prefetch Abort saves `LR_abt = instr_addr + 4` in both ARM and Thumb states.
            let cyc = fetch_cycles + core.take_exception(bus, Exception::PrefetchAbort, 4);
            ExecResult::new(cyc, None)
        }
        _ => {
            core.regs[15] = core.regs[15].wrapping_add(2);
            ExecResult::new(fetch_cycles, None)
        }
    };

    core.cycles = core.cycles.wrapping_add(u64::from(res.cycles));
    res
}

fn exec_shift_imm<A: ArmArch>(
    core: &mut CpuCore<A>,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let shift_type = op.rs_shift >> 5;
    let imm5 = op.rs_shift & 0x1F;
    let src = core.regs[usize::from(op.rn)];
    let (res, c) = shift_imm(src, shift_type, imm5, core.flag_c());
    core.regs[usize::from(op.rd)] = res;
    core.set_nzc(res, c);
    core.regs[15] = core.regs[15].wrapping_add(2);
    ExecResult::new(fetch_cycles, None)
}

fn exec_add_sub<A: ArmArch>(core: &mut CpuCore<A>, op: DecodedOp, fetch_cycles: u32) -> ExecResult {
    let is_imm = (op.flags & 2) != 0;
    let is_sub = (op.flags & 1) != 0;
    let lhs = core.regs[usize::from(op.rn)];
    let rhs = if is_imm {
        op.imm
    } else {
        core.regs[usize::from(op.rm)]
    };
    let (res, c, v) = if is_sub {
        sub_with_flags(lhs, rhs)
    } else {
        add_with_flags(lhs, rhs)
    };
    core.regs[usize::from(op.rd)] = res;
    core.set_nzcv(res, c, v);
    core.regs[15] = core.regs[15].wrapping_add(2);
    ExecResult::new(fetch_cycles, None)
}

fn exec_imm8<A: ArmArch>(core: &mut CpuCore<A>, op: DecodedOp, fetch_cycles: u32) -> ExecResult {
    let rd = usize::from(op.rd);
    let imm = op.imm;
    match op.flags & 3 {
        // MOV
        0 => {
            core.regs[rd] = imm;
            core.set_nz(imm);
        }
        // CMP
        1 => {
            let (res, c, v) = sub_with_flags(core.regs[rd], imm);
            core.set_nzcv(res, c, v);
        }
        // ADD
        2 => {
            let (res, c, v) = add_with_flags(core.regs[rd], imm);
            core.regs[rd] = res;
            core.set_nzcv(res, c, v);
        }
        // SUB
        _ => {
            let (res, c, v) = sub_with_flags(core.regs[rd], imm);
            core.regs[rd] = res;
            core.set_nzcv(res, c, v);
        }
    }
    core.regs[15] = core.regs[15].wrapping_add(2);
    ExecResult::new(fetch_cycles, None)
}

fn exec_alu<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let rd = usize::from(op.rd);
    let lhs = core.regs[rd];
    let rhs = core.regs[usize::from(op.rm)];
    let mut extra_cyc = 0u32;

    match op.flags & 0xF {
        0x0 => {
            let r = lhs & rhs;
            core.regs[rd] = r;
            core.set_nz(r);
        } // AND
        0x1 => {
            let r = lhs ^ rhs;
            core.regs[rd] = r;
            core.set_nz(r);
        } // EOR
        0x2 => {
            extra_cyc = 1;
            bus.idle_cycles(1);
            let (r, c) = shift_reg(lhs, 0, (rhs & 0xFF) as u8, core.flag_c());
            core.regs[rd] = r;
            core.set_nzc(r, c);
        } // LSL
        0x3 => {
            extra_cyc = 1;
            bus.idle_cycles(1);
            let (r, c) = shift_reg(lhs, 1, (rhs & 0xFF) as u8, core.flag_c());
            core.regs[rd] = r;
            core.set_nzc(r, c);
        } // LSR
        0x4 => {
            extra_cyc = 1;
            bus.idle_cycles(1);
            let (r, c) = shift_reg(lhs, 2, (rhs & 0xFF) as u8, core.flag_c());
            core.regs[rd] = r;
            core.set_nzc(r, c);
        } // ASR
        0x5 => {
            let (r, c, v) = adc_with_flags(lhs, rhs, core.flag_c());
            core.regs[rd] = r;
            core.set_nzcv(r, c, v);
        } // ADC
        0x6 => {
            let (r, c, v) = sbc_with_flags(lhs, rhs, core.flag_c());
            core.regs[rd] = r;
            core.set_nzcv(r, c, v);
        } // SBC
        0x7 => {
            extra_cyc = 1;
            bus.idle_cycles(1);
            let (r, c) = shift_reg(lhs, 3, (rhs & 0xFF) as u8, core.flag_c());
            core.regs[rd] = r;
            core.set_nzc(r, c);
        } // ROR
        0x8 => {
            core.set_nz(lhs & rhs);
        } // TST
        0x9 => {
            let (r, c, v) = sub_with_flags(0, rhs);
            core.regs[rd] = r;
            core.set_nzcv(r, c, v);
        } // NEG
        0xA => {
            let (r, c, v) = sub_with_flags(lhs, rhs);
            core.set_nzcv(r, c, v);
        } // CMP
        0xB => {
            let (r, c, v) = add_with_flags(lhs, rhs);
            core.set_nzcv(r, c, v);
        } // CMN
        0xC => {
            let r = lhs | rhs;
            core.regs[rd] = r;
            core.set_nz(r);
        } // ORR
        0xD => {
            extra_cyc = if A::IS_V5 {
                mul_arm9e_cycles_signed(lhs)
            } else {
                mul_booth_cycles_signed(lhs)
            };
            bus.idle_cycles(extra_cyc);
            let r = lhs.wrapping_mul(rhs);
            core.regs[rd] = r;
            core.set_nz(r);
        } // MUL
        0xE => {
            let r = lhs & !rhs;
            core.regs[rd] = r;
            core.set_nz(r);
        } // BIC
        _ => {
            let r = !rhs;
            core.regs[rd] = r;
            core.set_nz(r);
        } // MVN
    }

    core.regs[15] = core.regs[15].wrapping_add(2);
    ExecResult::new(fetch_cycles + extra_cyc, None)
}

fn exec_hi_reg<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let subop = op.flags >> 1;
    let h1 = (op.flags & 1) != 0;
    let lhs = core.read_reg_thumb(op.rd);
    let rhs = core.read_reg_thumb(op.rm);

    match subop {
        // ADD (no flags)
        0 => {
            let res = lhs.wrapping_add(rhs);
            if op.rd == 15 {
                core.regs[15] = res & !1;
                bus.idle_cycles(2);
                ExecResult::new(fetch_cycles + 2, None)
            } else {
                core.regs[usize::from(op.rd)] = res;
                core.regs[15] = core.regs[15].wrapping_add(2);
                ExecResult::new(fetch_cycles, None)
            }
        }
        // CMP (sets flags)
        1 => {
            let (res, c, v) = sub_with_flags(lhs, rhs);
            core.set_nzcv(res, c, v);
            core.regs[15] = core.regs[15].wrapping_add(2);
            ExecResult::new(fetch_cycles, None)
        }
        // MOV (no flags)
        2 => {
            if op.rd == 15 {
                core.regs[15] = rhs & !1;
                bus.idle_cycles(2);
                ExecResult::new(fetch_cycles + 2, None)
            } else {
                core.regs[usize::from(op.rd)] = rhs;
                core.regs[15] = core.regs[15].wrapping_add(2);
                ExecResult::new(fetch_cycles, None)
            }
        }
        // BX (h1 == 0) / ARMv5TE BLX Rm (h1 == 1)
        _ => {
            // In Thumb BX/BLX with Rm == R15, bit 1 is cleared (`(PC + 4) & !3`, ARM target).
            let target = if op.rm == 15 { rhs & !3 } else { rhs };
            if h1 {
                core.regs[14] = core.regs[15].wrapping_add(2) | 1;
            }
            core.branch_exchange(target);
            bus.idle_cycles(2);
            ExecResult::new(fetch_cycles + 2, None)
        }
    }
}

fn exec_pc_rel_load<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let addr = (core.regs[15].wrapping_add(4) & !3).wrapping_add(op.imm);
    let (val, mem_cyc) = bus.read32(addr);
    core.regs[usize::from(op.rd)] = val;
    core.regs[15] = core.regs[15].wrapping_add(2);
    let cyc = if A::IS_V5 {
        fetch_cycles.max(mem_cyc)
    } else {
        bus.idle_cycles(1);
        fetch_cycles + mem_cyc + 1
    };
    ExecResult::new(cyc, None)
}

fn exec_ldr_str_reg<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let addr = core.regs[usize::from(op.rn)].wrapping_add(core.regs[usize::from(op.rm)]);
    let rd = usize::from(op.rd);
    core.regs[15] = core.regs[15].wrapping_add(2);

    match op.flags & 3 {
        // STR
        0 => {
            let aligned = addr & !3;
            let c = bus.write32(aligned, core.regs[rd]);
            let cyc = if A::IS_V5 {
                fetch_cycles.max(c)
            } else {
                fetch_cycles + c
            };
            ExecResult::new(cyc, Some(StoreSpan::single(aligned)))
        }
        // STRB
        1 => {
            let c = bus.write8(addr, core.regs[rd] as u8);
            let cyc = if A::IS_V5 {
                fetch_cycles.max(c)
            } else {
                fetch_cycles + c
            };
            ExecResult::new(cyc, Some(StoreSpan::single(addr)))
        }
        // LDR
        2 => {
            let (word, c) = bus.read32(addr & !3);
            core.regs[rd] = word.rotate_right((addr & 3) * 8);
            let cyc = if A::IS_V5 {
                fetch_cycles.max(c)
            } else {
                bus.idle_cycles(1);
                fetch_cycles + c + 1
            };
            ExecResult::new(cyc, None)
        }
        // LDRB
        _ => {
            let (b, c) = bus.read8(addr);
            core.regs[rd] = u32::from(b);
            let cyc = if A::IS_V5 {
                fetch_cycles.max(c)
            } else {
                bus.idle_cycles(1);
                fetch_cycles + c + 1
            };
            ExecResult::new(cyc, None)
        }
    }
}

fn exec_halfword_reg<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let addr = core.regs[usize::from(op.rn)].wrapping_add(core.regs[usize::from(op.rm)]);
    let rd = usize::from(op.rd);
    core.regs[15] = core.regs[15].wrapping_add(2);

    match op.flags & 3 {
        // STRH
        0 => {
            let aligned = addr & !1;
            let c = bus.write16(aligned, core.regs[rd] as u16);
            let cyc = if A::IS_V5 {
                fetch_cycles.max(c)
            } else {
                fetch_cycles + c
            };
            ExecResult::new(cyc, Some(StoreSpan::single(aligned)))
        }
        // LDSB / LDRSB
        1 => {
            let (b, c) = bus.read8(addr);
            core.regs[rd] = (b as i8 as i32) as u32;
            let cyc = if A::IS_V5 {
                fetch_cycles.max(c)
            } else {
                bus.idle_cycles(1);
                fetch_cycles + c + 1
            };
            ExecResult::new(cyc, None)
        }
        // LDRH
        2 => {
            let (raw, c) = bus.read16(addr & !1);
            core.regs[rd] = if !A::IS_V5 && (addr & 1) != 0 {
                u32::from(raw).rotate_right(8)
            } else {
                u32::from(raw)
            };
            let cyc = if A::IS_V5 {
                fetch_cycles.max(c)
            } else {
                bus.idle_cycles(1);
                fetch_cycles + c + 1
            };
            ExecResult::new(cyc, None)
        }
        // LDSH / LDRSH
        _ => {
            let (raw, c) = bus.read16(addr & !1);
            let val = if !A::IS_V5 && (addr & 1) != 0 {
                ((raw >> 8) as i8 as i32) as u32
            } else {
                (raw as i16 as i32) as u32
            };
            core.regs[rd] = val;
            let cyc = if A::IS_V5 {
                fetch_cycles.max(c)
            } else {
                bus.idle_cycles(1);
                fetch_cycles + c + 1
            };
            ExecResult::new(cyc, None)
        }
    }
}

fn exec_ldr_str_imm<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let addr = core.regs[usize::from(op.rn)].wrapping_add(op.imm);
    let rd = usize::from(op.rd);
    let b = (op.flags & 2) != 0;
    let l = (op.flags & 1) != 0;
    core.regs[15] = core.regs[15].wrapping_add(2);

    if l {
        let (val, c) = if b {
            let (v, c) = bus.read8(addr);
            (u32::from(v), c)
        } else {
            let (word, c) = bus.read32(addr & !3);
            (word.rotate_right((addr & 3) * 8), c)
        };
        core.regs[rd] = val;
        let cyc = if A::IS_V5 {
            fetch_cycles.max(c)
        } else {
            bus.idle_cycles(1);
            fetch_cycles + c + 1
        };
        ExecResult::new(cyc, None)
    } else if b {
        let c = bus.write8(addr, core.regs[rd] as u8);
        let cyc = if A::IS_V5 {
            fetch_cycles.max(c)
        } else {
            fetch_cycles + c
        };
        ExecResult::new(cyc, Some(StoreSpan::single(addr)))
    } else {
        let aligned = addr & !3;
        let c = bus.write32(aligned, core.regs[rd]);
        let cyc = if A::IS_V5 {
            fetch_cycles.max(c)
        } else {
            fetch_cycles + c
        };
        ExecResult::new(cyc, Some(StoreSpan::single(aligned)))
    }
}

fn exec_halfword_imm<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let addr = core.regs[usize::from(op.rn)].wrapping_add(op.imm);
    let rd = usize::from(op.rd);
    let l = (op.flags & 1) != 0;
    core.regs[15] = core.regs[15].wrapping_add(2);

    if l {
        let (raw, c) = bus.read16(addr & !1);
        core.regs[rd] = if !A::IS_V5 && (addr & 1) != 0 {
            u32::from(raw).rotate_right(8)
        } else {
            u32::from(raw)
        };
        let cyc = if A::IS_V5 {
            fetch_cycles.max(c)
        } else {
            bus.idle_cycles(1);
            fetch_cycles + c + 1
        };
        ExecResult::new(cyc, None)
    } else {
        let aligned = addr & !1;
        let c = bus.write16(aligned, core.regs[rd] as u16);
        let cyc = if A::IS_V5 {
            fetch_cycles.max(c)
        } else {
            fetch_cycles + c
        };
        ExecResult::new(cyc, Some(StoreSpan::single(aligned)))
    }
}

fn exec_sp_rel<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let addr = core.regs[13].wrapping_add(op.imm);
    let rd = usize::from(op.rd);
    let l = (op.flags & 1) != 0;
    core.regs[15] = core.regs[15].wrapping_add(2);

    if l {
        let (word, c) = bus.read32(addr & !3);
        core.regs[rd] = word.rotate_right((addr & 3) * 8);
        let cyc = if A::IS_V5 {
            fetch_cycles.max(c)
        } else {
            bus.idle_cycles(1);
            fetch_cycles + c + 1
        };
        ExecResult::new(cyc, None)
    } else {
        let aligned = addr & !3;
        let c = bus.write32(aligned, core.regs[rd]);
        let cyc = if A::IS_V5 {
            fetch_cycles.max(c)
        } else {
            fetch_cycles + c
        };
        ExecResult::new(cyc, Some(StoreSpan::single(aligned)))
    }
}

fn exec_load_addr<A: ArmArch>(
    core: &mut CpuCore<A>,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let use_sp = (op.flags & 1) != 0;
    let base = if use_sp {
        core.regs[13]
    } else {
        core.regs[15].wrapping_add(4) & !3
    };
    core.regs[usize::from(op.rd)] = base.wrapping_add(op.imm);
    core.regs[15] = core.regs[15].wrapping_add(2);
    ExecResult::new(fetch_cycles, None)
}

fn exec_add_sp<A: ArmArch>(core: &mut CpuCore<A>, op: DecodedOp, fetch_cycles: u32) -> ExecResult {
    let is_sub = (op.flags & 1) != 0;
    if is_sub {
        core.regs[13] = core.regs[13].wrapping_sub(op.imm);
    } else {
        core.regs[13] = core.regs[13].wrapping_add(op.imm);
    }
    core.regs[15] = core.regs[15].wrapping_add(2);
    ExecResult::new(fetch_cycles, None)
}

fn exec_push_pop<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let is_pop = (op.flags & 2) != 0;
    let has_lr_pc = (op.flags & 1) != 0;
    let rlist = op.imm as u8;

    // Empty PUSH/POP list edge case (mirrors ARM STMDB/LDMIA empty rlist):
    if rlist == 0 && !has_lr_pc {
        if is_pop {
            let old_sp = core.regs[13];
            core.regs[13] = old_sp.wrapping_add(0x40);
            if !A::IS_V5 {
                let (val, c) = bus.read32(old_sp & !3);
                core.regs[15] = val;
                bus.idle_cycles(3);
                return ExecResult::new(fetch_cycles + c + 3, None);
            }
            core.regs[15] = core.regs[15].wrapping_add(2);
            return ExecResult::new(fetch_cycles, None);
        } else {
            let new_sp = core.regs[13].wrapping_sub(0x40);
            core.regs[13] = new_sp;
            if !A::IS_V5 {
                let aligned = new_sp & !3;
                let c = bus.write32(aligned, core.regs[15].wrapping_add(6));
                core.regs[15] = core.regs[15].wrapping_add(2);
                return ExecResult::new(fetch_cycles + c, Some(StoreSpan::single(aligned)));
            }
            core.regs[15] = core.regs[15].wrapping_add(2);
            return ExecResult::new(fetch_cycles, None);
        }
    }

    let count = rlist.count_ones() + u32::from(has_lr_pc);
    let mut mem_cyc = 0u32;

    if is_pop {
        let mut addr = core.regs[13] & !3;
        core.regs[13] = core.regs[13].wrapping_add(count * 4);
        for r in 0..8usize {
            if (rlist & (1u8 << r)) != 0 {
                let (val, c) = bus.read32(addr);
                mem_cyc += c;
                core.regs[r] = val;
                addr = addr.wrapping_add(4);
            }
        }
        if has_lr_pc {
            let (pc_val, c) = bus.read32(addr);
            mem_cyc += c;
            core.load_pc_interwork(pc_val);
            let cyc = if A::IS_V5 {
                bus.idle_cycles(2);
                fetch_cycles.max(mem_cyc) + 2
            } else {
                bus.idle_cycles(3);
                fetch_cycles + mem_cyc + 3
            };
            ExecResult::new(cyc, None)
        } else {
            core.regs[15] = core.regs[15].wrapping_add(2);
            let cyc = if A::IS_V5 {
                fetch_cycles.max(mem_cyc)
            } else {
                bus.idle_cycles(1);
                fetch_cycles + mem_cyc + 1
            };
            ExecResult::new(cyc, None)
        }
    } else {
        let new_sp = core.regs[13].wrapping_sub(count * 4);
        let start_addr = new_sp & !3;
        let mut addr = start_addr;
        let mut last_addr = start_addr;
        for r in 0..8usize {
            if (rlist & (1u8 << r)) != 0 {
                mem_cyc += bus.write32(addr, core.regs[r]);
                last_addr = addr;
                addr = addr.wrapping_add(4);
            }
        }
        if has_lr_pc {
            mem_cyc += bus.write32(addr, core.regs[14]);
            last_addr = addr;
        }
        core.regs[13] = new_sp;
        core.regs[15] = core.regs[15].wrapping_add(2);
        let cyc = if A::IS_V5 {
            fetch_cycles.max(mem_cyc)
        } else {
            fetch_cycles + mem_cyc
        };
        ExecResult::new(cyc, Some(StoreSpan::range(start_addr, last_addr)))
    }
}

fn exec_ldm_stm<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let is_ldm = (op.flags & 1) != 0;
    let rb = usize::from(op.rn);
    let rlist = op.imm as u8;
    let old_base = core.regs[rb];

    if rlist == 0 {
        core.regs[rb] = old_base.wrapping_add(0x40);
        if !A::IS_V5 {
            let aligned = old_base & !3;
            if is_ldm {
                let (val, c) = bus.read32(aligned);
                core.regs[15] = val;
                bus.idle_cycles(3);
                return ExecResult::new(fetch_cycles + c + 3, None);
            } else {
                let c = bus.write32(aligned, core.regs[15].wrapping_add(6));
                core.regs[15] = core.regs[15].wrapping_add(2);
                return ExecResult::new(fetch_cycles + c, Some(StoreSpan::single(aligned)));
            }
        }
        core.regs[15] = core.regs[15].wrapping_add(2);
        return ExecResult::new(fetch_cycles, None);
    }

    let count = rlist.count_ones();
    let final_base = old_base.wrapping_add(count * 4);
    let start_addr = old_base & !3;
    let mut addr = start_addr;
    let mut mem_cyc = 0u32;

    if is_ldm {
        // Thumb LDMIA has no W bit: writeback occurs iff Rb is NOT in rlist on both ARMv4T & ARMv5TE.
        let do_writeback = (rlist & (1u8 << rb)) == 0;

        for r in 0..8usize {
            if (rlist & (1u8 << r)) != 0 {
                let (val, c) = bus.read32(addr);
                mem_cyc += c;
                core.regs[r] = val;
                addr = addr.wrapping_add(4);
            }
        }
        if do_writeback {
            core.regs[rb] = final_base;
        }
        core.regs[15] = core.regs[15].wrapping_add(2);
        let cyc = if A::IS_V5 {
            fetch_cycles.max(mem_cyc)
        } else {
            bus.idle_cycles(1);
            fetch_cycles + mem_cyc + 1
        };
        ExecResult::new(cyc, None)
    } else {
        let rb_is_first = (rlist & ((1u8 << rb) - 1)) == 0;
        let mut last_addr = start_addr;
        for r in 0..8usize {
            if (rlist & (1u8 << r)) != 0 {
                let val = if r == rb {
                    if !A::IS_V5 && !rb_is_first {
                        final_base
                    } else {
                        old_base
                    }
                } else {
                    core.regs[r]
                };
                mem_cyc += bus.write32(addr, val);
                last_addr = addr;
                addr = addr.wrapping_add(4);
            }
        }
        core.regs[rb] = final_base;
        core.regs[15] = core.regs[15].wrapping_add(2);
        let cyc = if A::IS_V5 {
            fetch_cycles.max(mem_cyc)
        } else {
            fetch_cycles + mem_cyc
        };
        ExecResult::new(cyc, Some(StoreSpan::range(start_addr, last_addr)))
    }
}

fn exec_branch_cond<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    if cond_passed(op.cond, core.cpsr) {
        let target = core.regs[15].wrapping_add(4).wrapping_add(op.imm);
        core.regs[15] = target & !1;
        bus.idle_cycles(2);
        ExecResult::new(fetch_cycles + 2, None)
    } else {
        core.regs[15] = core.regs[15].wrapping_add(2);
        ExecResult::new(fetch_cycles, None)
    }
}

fn exec_thumb_swi<A: ArmArch, B: BusArm>(
    core: &mut CpuCore<A>,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let next_pc = core.regs[15].wrapping_add(2);
    core.regs[15] = next_pc;
    let handled = bus.on_swi_with_state(op.imm, &mut core.regs, &mut core.cpsr, &mut core.halted);
    if handled {
        let extra = bus.take_swi_extra_cycles();
        if extra > 0 {
            bus.idle_cycles(extra);
        }
        ExecResult::new(fetch_cycles.saturating_add(extra), None)
    } else {
        core.regs[15] = next_pc.wrapping_sub(2);
        let cyc = fetch_cycles + core.take_exception(bus, Exception::Swi, 2);
        ExecResult::new(cyc, None)
    }
}
