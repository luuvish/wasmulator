// SPDX-License-Identifier: MIT
//! Intel 80286 & 80386 `0x0F` two-byte instruction execution:
//! system descriptor/protection instructions (`SGDT`/`LGDT`/`SIDT`/`LIDT`,
//! `SLDT`/`LLDT`/`STR`/`LTR`, `SMSW`/`LMSW`, `LAR`/`LSL`/`VERR`/`VERW`,
//! `CLTS`, 286 `LOADALL`, `INVLPG`), `MOV CRn/DRn/TRn`, `Jcc rel16/32`,
//! `SETcc`, `BT`/`BTS`/`BTR`/`BTC`, `SHLD`/`SHRD`, `BSF`/`BSR`, `MOVZX`/`MOVSX`,
//! `IMUL r, r/m`, `LSS`/`LFS`/`LGS`, `CMPXCHG`, `XADD`, and `BSWAP`.

use crate::alu;
use crate::bus::X86Bus;
use crate::decode::DecodedInsn;
use crate::mmu::{CpuResult, X86Fault};
use crate::state::{cr0, eflags, reg, seg, DescriptorTableReg, SegmentReg, X86State};

pub fn exec_0f<B: X86Bus>(cpu: &mut X86State, bus: &mut B, insn: DecodedInsn) -> CpuResult<u32> {
    let op2 = insn.opcode;
    let op32 = insn.op32;
    let reg_field = ((insn.modrm >> 3) & 7) as usize;
    let rm_field = (insn.modrm & 7) as usize;

    match op2 {
        // ---- Group 6: SLDT, STR, LLDT, LTR, VERR, VERW ----
        0x00 => {
            if !cpu.is_pm() || cpu.is_v86() {
                return Err(X86Fault::InvalidOpcode);
            }
            match reg_field {
                0 => {
                    // SLDT r/m16
                    let sel = cpu.ldtr.selector;
                    if (insn.modrm >> 6) == 3 && op32 {
                        cpu.set_reg32(rm_field, u32::from(sel));
                    } else {
                        cpu.write_rm16(bus, insn, sel)?;
                    }
                    Ok(6)
                }
                1 => {
                    // STR r/m16
                    let sel = cpu.tr.selector;
                    if (insn.modrm >> 6) == 3 && op32 {
                        cpu.set_reg32(rm_field, u32::from(sel));
                    } else {
                        cpu.write_rm16(bus, insn, sel)?;
                    }
                    Ok(6)
                }
                2 => {
                    // LLDT r/m16 (CPL == 0)
                    if cpu.cpl != 0 {
                        return Err(X86Fault::GeneralProtection(0));
                    }
                    let sel = cpu.read_rm16(bus, insn)?;
                    cpu.load_ldtr(bus, sel)?;
                    Ok(18)
                }
                3 => {
                    // LTR r/m16 (CPL == 0)
                    if cpu.cpl != 0 {
                        return Err(X86Fault::GeneralProtection(0));
                    }
                    let sel = cpu.read_rm16(bus, insn)?;
                    cpu.load_tr(bus, sel)?;
                    Ok(22)
                }
                4 => {
                    // VERR r/m16
                    let sel = cpu.read_rm16(bus, insn)?;
                    let ok = verify_segment_access(cpu, bus, sel, false);
                    cpu.set_flag(eflags::ZF, ok);
                    Ok(14)
                }
                5 => {
                    // VERW r/m16
                    let sel = cpu.read_rm16(bus, insn)?;
                    let ok = verify_segment_access(cpu, bus, sel, true);
                    cpu.set_flag(eflags::ZF, ok);
                    Ok(14)
                }
                _ => Err(X86Fault::InvalidOpcode),
            }
        }

        // ---- Group 7: SGDT, SIDT, LGDT, LIDT, SMSW, LMSW, INVLPG ----
        0x01 => match reg_field {
            0 | 1 => {
                // SGDT / SIDT m16&32
                if (insn.modrm >> 6) == 3 {
                    return Err(X86Fault::InvalidOpcode);
                }
                let (s, off) = cpu.compute_ea(insn);
                let dt = if reg_field == 0 { cpu.gdtr } else { cpu.idtr };
                let base_out = if cpu.model.is_286() {
                    dt.base | 0xFF00_0000
                } else if !op32 {
                    dt.base & 0x00FF_FFFF
                } else {
                    dt.base
                };
                cpu.write_mem16(bus, s, off, dt.limit)?;
                cpu.write_mem32(bus, s, off.wrapping_add(2), base_out)?;
                Ok(10)
            }
            2 | 3 => {
                // LGDT / LIDT m16&32 (privileged in PM / V86!)
                if (insn.modrm >> 6) == 3 {
                    return Err(X86Fault::InvalidOpcode);
                }
                if cpu.is_pm() && cpu.cpl != 0 {
                    return Err(X86Fault::GeneralProtection(0));
                }
                let (s, off) = cpu.compute_ea(insn);
                let limit = cpu.read_mem16(bus, s, off)?;
                let mut base = cpu.read_mem32(bus, s, off.wrapping_add(2))?;
                if cpu.model.is_286() || !op32 {
                    base &= 0x00FF_FFFF;
                }
                if reg_field == 2 {
                    cpu.gdtr = DescriptorTableReg::new(base, limit);
                } else {
                    cpu.idtr = DescriptorTableReg::new(base, limit);
                }
                Ok(12)
            }
            4 => {
                // SMSW r/m16
                let msw = cpu.cr0 as u16;
                if (insn.modrm >> 6) == 3 && op32 {
                    cpu.set_reg32(rm_field, cpu.cr0);
                } else {
                    cpu.write_rm16(bus, insn, msw)?;
                }
                Ok(4)
            }
            6 => {
                // LMSW r/m16 (privileged; cannot clear PE once set!)
                if cpu.is_pm() && cpu.cpl != 0 {
                    return Err(X86Fault::GeneralProtection(0));
                }
                let was_pm = cpu.is_pm();
                let val = cpu.read_rm16(bus, insn)?;
                let pe_sticky = cpu.cr0 & cr0::PE;
                let new_lo = (u32::from(val) & 0x000F) | pe_sticky;
                cpu.cr0 = (cpu.cr0 & !0x000F) | new_lo;
                if !was_pm && cpu.is_pm() {
                    // Real-mode CS remains executable until reloaded via far jump.
                    cpu.segs[seg::CS].access |= 0x08;
                }
                Ok(10)
            }
            7 => {
                // INVLPG m (386+/486 clean TLB entry flush)
                if !cpu.model.is_386() || (insn.modrm >> 6) == 3 {
                    return Err(X86Fault::InvalidOpcode);
                }
                if cpu.is_pm() && cpu.cpl != 0 {
                    return Err(X86Fault::GeneralProtection(0));
                }
                let (s, off) = cpu.compute_ea(insn);
                let lin = cpu.segs[s].base.wrapping_add(off);
                cpu.tlb.invlpg(lin);
                Ok(12)
            }
            _ => Err(X86Fault::InvalidOpcode),
        },

        // ---- LAR r, r/m16 ----
        0x02 => {
            if !cpu.is_pm() || cpu.is_v86() {
                return Err(X86Fault::InvalidOpcode);
            }
            let sel = cpu.read_rm16(bus, insn)?;
            if let Some(ar) = load_access_rights(cpu, bus, sel) {
                if op32 {
                    cpu.set_reg32(reg_field, ar);
                } else {
                    cpu.set_reg16(reg_field, (ar & 0xFF00) as u16);
                }
                cpu.set_flag(eflags::ZF, true);
            } else {
                cpu.set_flag(eflags::ZF, false);
            }
            Ok(16)
        }

        // ---- LSL r, r/m16 ----
        0x03 => {
            if !cpu.is_pm() || cpu.is_v86() {
                return Err(X86Fault::InvalidOpcode);
            }
            let sel = cpu.read_rm16(bus, insn)?;
            if let Some(limit) = load_segment_limit(cpu, bus, sel) {
                if op32 {
                    cpu.set_reg32(reg_field, limit);
                } else {
                    cpu.set_reg16(reg_field, limit as u16);
                }
                cpu.set_flag(eflags::ZF, true);
            } else {
                cpu.set_flag(eflags::ZF, false);
            }
            Ok(16)
        }

        // ---- 80286 LOADALL (0F 05) ----
        0x05 => {
            if !cpu.model.is_286() {
                return Err(X86Fault::InvalidOpcode);
            }
            cpu.exec_loadall_286(bus)?;
            Ok(195)
        }

        // ---- CLTS (0F 06) ----
        0x06 => {
            if cpu.is_pm() && cpu.cpl != 0 {
                return Err(X86Fault::GeneralProtection(0));
            }
            cpu.cr0 &= !cr0::TS;
            Ok(5)
        }

        // ---- INVD / WBINVD (clean no-ops in privilege ring 0) ----
        0x08 | 0x09 if cpu.model.is_386() => {
            if cpu.is_pm() && cpu.cpl != 0 {
                return Err(X86Fault::GeneralProtection(0));
            }
            Ok(10)
        }

        // ---- MOV r32, CRn / DRn / TRn and MOV CRn / DRn / TRn, r32 ----
        0x20..=0x26 if cpu.model.is_386() => {
            if cpu.is_pm() && cpu.cpl != 0 {
                return Err(X86Fault::GeneralProtection(0));
            }
            match op2 {
                0x20 => {
                    // MOV r32, CRn
                    let v = match reg_field {
                        0 => cpu.cr0,
                        2 => cpu.cr2,
                        3 => cpu.cr3,
                        _ => return Err(X86Fault::InvalidOpcode),
                    };
                    cpu.set_reg32(rm_field, v);
                    Ok(6)
                }
                0x22 => {
                    // MOV CRn, r32
                    let v = cpu.reg32(rm_field);
                    match reg_field {
                        0 => {
                            // PG=1 with PE=0 raises #GP(0) on 386!
                            if (v & cr0::PG) != 0 && (v & cr0::PE) == 0 {
                                return Err(X86Fault::GeneralProtection(0));
                            }
                            let was_pm = cpu.is_pm();
                            let old_pg = (cpu.cr0 & cr0::PG) != 0;
                            let old_wp = (cpu.cr0 & cr0::WP) != 0;
                            cpu.cr0 = (v
                                & (cr0::PE
                                    | cr0::MP
                                    | cr0::EM
                                    | cr0::TS
                                    | cr0::NE
                                    | cr0::WP
                                    | cr0::AM
                                    | cr0::PG))
                                | cr0::ET;
                            if !was_pm && cpu.is_pm() {
                                cpu.segs[seg::CS].access |= 0x08;
                            }
                            let new_pg = (cpu.cr0 & cr0::PG) != 0;
                            let new_wp = (cpu.cr0 & cr0::WP) != 0;
                            if old_pg != new_pg || old_wp != new_wp {
                                cpu.tlb.flush_all();
                            }
                            if (cpu.cr0 & cr0::PE) == 0 {
                                cpu.cpl = 0;
                            }
                        }
                        2 => cpu.cr2 = v,
                        3 => {
                            cpu.cr3 = v & 0xFFFF_F000;
                            cpu.tlb.flush_all();
                        }
                        _ => return Err(X86Fault::InvalidOpcode),
                    }
                    Ok(10)
                }
                0x21 => {
                    // MOV r32, DRn
                    let idx = match reg_field {
                        4 => 6,
                        5 => 7,
                        n => n,
                    };
                    cpu.set_reg32(rm_field, cpu.dr[idx]);
                    Ok(14)
                }
                0x23 => {
                    // MOV DRn, r32
                    let idx = match reg_field {
                        4 => 6,
                        5 => 7,
                        n => n,
                    };
                    cpu.dr[idx] = cpu.reg32(rm_field);
                    Ok(14)
                }
                0x24 => {
                    // MOV r32, TR6/TR7
                    let v = match reg_field {
                        6 => cpu.tr_reg[0],
                        7 => cpu.tr_reg[1],
                        _ => return Err(X86Fault::InvalidOpcode),
                    };
                    cpu.set_reg32(rm_field, v);
                    Ok(12)
                }
                0x26 => {
                    // MOV TR6/TR7, r32
                    let v = cpu.reg32(rm_field);
                    match reg_field {
                        6 => cpu.tr_reg[0] = v,
                        7 => cpu.tr_reg[1] = v,
                        _ => return Err(X86Fault::InvalidOpcode),
                    }
                    Ok(12)
                }
                _ => Err(X86Fault::InvalidOpcode),
            }
        }

        // ---- Jcc rel16 / rel32 ----
        0x80..=0x8F if cpu.model.is_386() => {
            if alu::eval_cc(op2 & 0x0F, cpu.eflags) {
                let target = if op32 {
                    cpu.eip.wrapping_add(insn.imm)
                } else {
                    cpu.eip.wrapping_add(insn.imm) & 0xFFFF
                };
                if cpu.is_pm() && !cpu.is_v86() && target > cpu.segs[seg::CS].limit {
                    return Err(X86Fault::GeneralProtection(0));
                }
                cpu.eip = target;
                Ok(8)
            } else {
                Ok(3)
            }
        }

        // ---- SETcc r/m8 ----
        0x90..=0x9F if cpu.model.is_386() => {
            let val = u8::from(alu::eval_cc(op2 & 0x0F, cpu.eflags));
            cpu.write_rm8(bus, insn, val)?;
            Ok(4)
        }

        // ---- PUSH / POP FS & GS ----
        0xA0 | 0xA8 if cpu.model.is_386() => {
            let s = if op2 == 0xA0 { seg::FS } else { seg::GS };
            let sel = cpu.segs[s].selector;
            if op32 {
                cpu.push32(bus, u32::from(sel))?;
            } else {
                cpu.push16(bus, sel)?;
            }
            Ok(4)
        }
        0xA1 | 0xA9 if cpu.model.is_386() => {
            let s = if op2 == 0xA1 { seg::FS } else { seg::GS };
            let sel = if op32 {
                cpu.pop32(bus)? as u16
            } else {
                cpu.pop16(bus)?
            };
            cpu.load_seg_reg(bus, s, sel)?;
            Ok(8)
        }

        // ---- BT, BTS, BTR, BTC r/m, r ----
        0xA3 | 0xAB | 0xB3 | 0xBB if cpu.model.is_386() => {
            let kind = match op2 {
                0xA3 => 4, // BT
                0xAB => 5, // BTS
                0xB3 => 6, // BTR
                _ => 7,    // BTC
            };
            let bit_index = if op32 {
                cpu.reg32(reg_field) as i32
            } else {
                i32::from(cpu.reg16(reg_field) as i16)
            };
            exec_bit_op(cpu, bus, insn, kind, bit_index, false)?;
            Ok(6)
        }

        // ---- Group 8: BT, BTS, BTR, BTC r/m, imm8 ----
        0xBA if cpu.model.is_386() => {
            if reg_field < 4 {
                return Err(X86Fault::InvalidOpcode);
            }
            exec_bit_op(cpu, bus, insn, reg_field as u8, insn.imm as i32, true)?;
            Ok(6)
        }

        // ---- SHLD / SHRD ----
        0xA4 | 0xA5 | 0xAC | 0xAD if cpu.model.is_386() => {
            let count = if op2 == 0xA4 || op2 == 0xAC {
                insn.imm as u8
            } else {
                cpu.reg8(1)
            };
            let is_left = op2 == 0xA4 || op2 == 0xA5;
            if op32 {
                let dst = cpu.read_rm32(bus, insn)?;
                let src = cpu.reg32(reg_field);
                let (res, fl) = if is_left {
                    alu::shld32(dst, src, count, cpu.eflags)
                } else {
                    alu::shrd32(dst, src, count, cpu.eflags)
                };
                cpu.write_rm32(bus, insn, res)?;
                cpu.eflags = cpu.normalize_eflags(fl);
            } else {
                let dst = cpu.read_rm16(bus, insn)?;
                let src = cpu.reg16(reg_field);
                let (res, fl) = if is_left {
                    alu::shld16(dst, src, count, cpu.eflags)
                } else {
                    alu::shrd16(dst, src, count, cpu.eflags)
                };
                cpu.write_rm16(bus, insn, res)?;
                cpu.eflags = cpu.normalize_eflags(fl);
            }
            Ok(5)
        }

        // ---- IMUL r, r/m ----
        0xAF if cpu.model.is_386() => {
            if op32 {
                let a = i64::from(cpu.reg32(reg_field) as i32);
                let b = i64::from(cpu.read_rm32(bus, insn)? as i32);
                let prod = a * b;
                let res = prod as i32 as u32;
                let ov = prod != i64::from(res as i32);
                cpu.set_reg32(reg_field, res);
                cpu.set_flag(eflags::CF, ov);
                cpu.set_flag(eflags::OF, ov);
            } else {
                let a = i32::from(cpu.reg16(reg_field) as i16);
                let b = i32::from(cpu.read_rm16(bus, insn)? as i16);
                let prod = a * b;
                let res = prod as i16 as u16;
                let ov = prod != i32::from(res as i16);
                cpu.set_reg16(reg_field, res);
                cpu.set_flag(eflags::CF, ov);
                cpu.set_flag(eflags::OF, ov);
            }
            Ok(20)
        }

        // ---- CMPXCHG r/m, r ----
        0xB0 if cpu.model.is_386() => {
            let dst = cpu.read_rm8(bus, insn)?;
            let al = cpu.reg8(0);
            let (_, fl) = alu::sub8(al, dst, false, cpu.eflags);
            cpu.eflags = cpu.normalize_eflags(fl);
            if al == dst {
                cpu.write_rm8(bus, insn, cpu.reg8(reg_field as u8))?;
            } else {
                cpu.set_reg8(0, dst);
            }
            Ok(6)
        }
        0xB1 if cpu.model.is_386() => {
            if op32 {
                let dst = cpu.read_rm32(bus, insn)?;
                let eax = cpu.reg32(reg::EAX);
                let (_, fl) = alu::sub32(eax, dst, false, cpu.eflags);
                cpu.eflags = cpu.normalize_eflags(fl);
                if eax == dst {
                    cpu.write_rm32(bus, insn, cpu.reg32(reg_field))?;
                } else {
                    cpu.set_reg32(reg::EAX, dst);
                }
            } else {
                let dst = cpu.read_rm16(bus, insn)?;
                let ax = cpu.reg16(reg::AX);
                let (_, fl) = alu::sub16(ax, dst, false, cpu.eflags);
                cpu.eflags = cpu.normalize_eflags(fl);
                if ax == dst {
                    cpu.write_rm16(bus, insn, cpu.reg16(reg_field))?;
                } else {
                    cpu.set_reg16(reg::AX, dst);
                }
            }
            Ok(6)
        }

        // ---- LSS, LFS, LGS ----
        0xB2 | 0xB4 | 0xB5 if cpu.model.is_386() => {
            if (insn.modrm >> 6) == 3 {
                return Err(X86Fault::InvalidOpcode);
            }
            let target_seg = match op2 {
                0xB2 => seg::SS,
                0xB4 => seg::FS,
                _ => seg::GS,
            };
            let (s, off) = cpu.compute_ea(insn);
            if op32 {
                let new_off = cpu.read_mem32(bus, s, off)?;
                let new_sel = cpu.read_mem16(bus, s, off.wrapping_add(4))?;
                cpu.load_seg_reg(bus, target_seg, new_sel)?;
                cpu.set_reg32(reg_field, new_off);
            } else {
                let new_off = cpu.read_mem16(bus, s, off)?;
                let new_sel = cpu.read_mem16(bus, s, off.wrapping_add(2))?;
                cpu.load_seg_reg(bus, target_seg, new_sel)?;
                cpu.set_reg16(reg_field, new_off);
            }
            if target_seg == seg::SS {
                cpu.inhibit_irq = 2;
            }
            Ok(10)
        }

        // ---- MOVZX r16/32, r/m8 or r/m16 ----
        0xB6 if cpu.model.is_386() => {
            let v = cpu.read_rm8(bus, insn)?;
            if op32 {
                cpu.set_reg32(reg_field, u32::from(v));
            } else {
                cpu.set_reg16(reg_field, u16::from(v));
            }
            Ok(3)
        }
        0xB7 if cpu.model.is_386() => {
            let v = cpu.read_rm16(bus, insn)?;
            if op32 {
                cpu.set_reg32(reg_field, u32::from(v));
            } else {
                cpu.set_reg16(reg_field, v);
            }
            Ok(3)
        }

        // ---- MOVSX r16/32, r/m8 or r/m16 ----
        0xBE if cpu.model.is_386() => {
            let v = cpu.read_rm8(bus, insn)? as i8;
            if op32 {
                cpu.set_reg32(reg_field, i32::from(v) as u32);
            } else {
                cpu.set_reg16(reg_field, i16::from(v) as u16);
            }
            Ok(3)
        }
        0xBF if cpu.model.is_386() => {
            let v = cpu.read_rm16(bus, insn)? as i16;
            if op32 {
                cpu.set_reg32(reg_field, i32::from(v) as u32);
            } else {
                cpu.set_reg16(reg_field, v as u16);
            }
            Ok(3)
        }

        // ---- BSF / BSR ----
        0xBC | 0xBD if cpu.model.is_386() => {
            let is_bsr = op2 == 0xBD;
            if op32 {
                let src = cpu.read_rm32(bus, insn)?;
                if src == 0 {
                    cpu.set_flag(eflags::ZF, true);
                } else {
                    cpu.set_flag(eflags::ZF, false);
                    let idx = if is_bsr {
                        31 - src.leading_zeros()
                    } else {
                        src.trailing_zeros()
                    };
                    cpu.set_reg32(reg_field, idx);
                }
            } else {
                let src = cpu.read_rm16(bus, insn)?;
                if src == 0 {
                    cpu.set_flag(eflags::ZF, true);
                } else {
                    cpu.set_flag(eflags::ZF, false);
                    let idx = if is_bsr {
                        15 - src.leading_zeros()
                    } else {
                        src.trailing_zeros()
                    };
                    cpu.set_reg16(reg_field, idx as u16);
                }
            }
            Ok(10)
        }

        // ---- XADD r/m, r ----
        0xC0 if cpu.model.is_386() => {
            let dst = cpu.read_rm8(bus, insn)?;
            let src = cpu.reg8(reg_field as u8);
            let (sum, fl) = alu::add8(dst, src, false, cpu.eflags);
            cpu.write_rm8(bus, insn, sum)?;
            cpu.set_reg8(reg_field as u8, dst);
            cpu.eflags = cpu.normalize_eflags(fl);
            Ok(4)
        }
        0xC1 if cpu.model.is_386() => {
            if op32 {
                let dst = cpu.read_rm32(bus, insn)?;
                let src = cpu.reg32(reg_field);
                let (sum, fl) = alu::add32(dst, src, false, cpu.eflags);
                cpu.write_rm32(bus, insn, sum)?;
                cpu.set_reg32(reg_field, dst);
                cpu.eflags = cpu.normalize_eflags(fl);
            } else {
                let dst = cpu.read_rm16(bus, insn)?;
                let src = cpu.reg16(reg_field);
                let (sum, fl) = alu::add16(dst, src, false, cpu.eflags);
                cpu.write_rm16(bus, insn, sum)?;
                cpu.set_reg16(reg_field, dst);
                cpu.eflags = cpu.normalize_eflags(fl);
            }
            Ok(4)
        }

        // ---- BSWAP r32 ----
        0xC8..=0xCF if cpu.model.is_386() => {
            let r = (op2 & 7) as usize;
            let v = cpu.reg32(r).swap_bytes();
            cpu.set_reg32(r, v);
            Ok(2)
        }

        _ => Err(X86Fault::InvalidOpcode),
    }
}

/// Shared bit-test/set/reset/complement helper handling both register operands and
/// signed memory bit-offset addressing for `BT`/`BTS`/`BTR`/`BTC`.
fn exec_bit_op<B: X86Bus>(
    cpu: &mut X86State,
    bus: &mut B,
    insn: DecodedInsn,
    kind: u8,
    bit_index: i32,
    is_imm: bool,
) -> CpuResult<()> {
    let op32 = insn.op32;
    let is_reg = (insn.modrm >> 6) == 3;
    let width = if op32 { 32 } else { 16 };
    let bit_pos = (bit_index.rem_euclid(width)) as u32;

    if is_reg {
        let rm = (insn.modrm & 7) as usize;
        if op32 {
            let mut val = cpu.reg32(rm);
            let old = ((val >> bit_pos) & 1) != 0;
            cpu.set_flag(eflags::CF, old);
            match kind {
                5 => val |= 1u32 << bit_pos,
                6 => val &= !(1u32 << bit_pos),
                7 => val ^= 1u32 << bit_pos,
                _ => {}
            }
            cpu.set_reg32(rm, val);
        } else {
            let mut val = cpu.reg16(rm);
            let old = ((val >> bit_pos) & 1) != 0;
            cpu.set_flag(eflags::CF, old);
            match kind {
                5 => val |= 1u16 << bit_pos,
                6 => val &= !(1u16 << bit_pos),
                7 => val ^= 1u16 << bit_pos,
                _ => {}
            }
            cpu.set_reg16(rm, val);
        }
        return Ok(());
    }

    // Memory operand: immediate forms mask bit offset within single word/dword;
    // register forms add signed word/dword offset to the effective address!
    let (seg_idx, base_off) = cpu.compute_ea(insn);
    let elem_bytes = if op32 { 4i32 } else { 2i32 };
    let byte_delta = if is_imm {
        0i32
    } else {
        bit_index.div_euclid(width).wrapping_mul(elem_bytes)
    };
    let eff_off = if insn.addr32 {
        base_off.wrapping_add(byte_delta as u32)
    } else {
        base_off.wrapping_add(byte_delta as u32) & 0xFFFF
    };

    if op32 {
        let mut val = cpu.read_mem32(bus, seg_idx, eff_off)?;
        let old = ((val >> bit_pos) & 1) != 0;
        cpu.set_flag(eflags::CF, old);
        match kind {
            5 => {
                val |= 1u32 << bit_pos;
                cpu.write_mem32(bus, seg_idx, eff_off, val)?;
            }
            6 => {
                val &= !(1u32 << bit_pos);
                cpu.write_mem32(bus, seg_idx, eff_off, val)?;
            }
            7 => {
                val ^= 1u32 << bit_pos;
                cpu.write_mem32(bus, seg_idx, eff_off, val)?;
            }
            _ => {}
        }
    } else {
        let mut val = cpu.read_mem16(bus, seg_idx, eff_off)?;
        let old = ((val >> bit_pos) & 1) != 0;
        cpu.set_flag(eflags::CF, old);
        match kind {
            5 => {
                val |= 1u16 << bit_pos;
                cpu.write_mem16(bus, seg_idx, eff_off, val)?;
            }
            6 => {
                val &= !(1u16 << bit_pos);
                cpu.write_mem16(bus, seg_idx, eff_off, val)?;
            }
            7 => {
                val ^= 1u16 << bit_pos;
                cpu.write_mem16(bus, seg_idx, eff_off, val)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// `VERR` / `VERW` helper.
fn verify_segment_access<B: X86Bus>(
    cpu: &mut X86State,
    bus: &mut B,
    selector: u16,
    write: bool,
) -> bool {
    if (selector & 0xFFFC) == 0 {
        return false;
    }
    let Ok((_, raw)) = cpu.read_descriptor(bus, selector) else {
        return false;
    };
    let s = SegmentReg::from_descriptor(selector, raw, cpu.model.is_386());
    if !s.is_code_or_data() {
        return false;
    }
    let rpl = (selector & 3) as u8;
    if write {
        s.is_writable() && s.dpl() >= cpu.cpl && s.dpl() >= rpl
    } else {
        s.is_readable() && (s.is_conforming() || (s.dpl() >= cpu.cpl && s.dpl() >= rpl))
    }
}

/// `LAR` helper returning access-rights dword (`bytes 5..6` masked `0x00FF_FF00`) if valid.
fn load_access_rights<B: X86Bus>(cpu: &mut X86State, bus: &mut B, selector: u16) -> Option<u32> {
    if (selector & 0xFFFC) == 0 {
        return None;
    }
    let (_, raw) = cpu.read_descriptor(bus, selector).ok()?;
    let s = SegmentReg::from_descriptor(selector, raw, cpu.model.is_386());
    let rpl = (selector & 3) as u8;
    let valid_type = if s.is_code_or_data() {
        true
    } else {
        matches!(s.sys_type(), 1 | 2 | 3 | 4 | 5 | 9 | 11 | 12)
    };
    if !valid_type {
        return None;
    }
    if !s.is_conforming() && (s.dpl() < cpu.cpl || s.dpl() < rpl) {
        return None;
    }
    let hi_dword = (raw >> 32) as u32;
    Some(hi_dword & 0x00FF_FF00)
}

/// `LSL` helper returning byte-granular segment limit if valid.
fn load_segment_limit<B: X86Bus>(cpu: &mut X86State, bus: &mut B, selector: u16) -> Option<u32> {
    if (selector & 0xFFFC) == 0 {
        return None;
    }
    let (_, raw) = cpu.read_descriptor(bus, selector).ok()?;
    let s = SegmentReg::from_descriptor(selector, raw, cpu.model.is_386());
    let rpl = (selector & 3) as u8;
    let valid_type = if s.is_code_or_data() {
        true
    } else {
        matches!(s.sys_type(), 1 | 2 | 3 | 9 | 11)
    };
    if !valid_type {
        return None;
    }
    if !s.is_conforming() && (s.dpl() < cpu.cpl || s.dpl() < rpl) {
        return None;
    }
    Some(s.limit)
}
