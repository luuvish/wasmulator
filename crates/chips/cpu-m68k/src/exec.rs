// SPDX-License-Identifier: MIT
//! Complete Motorola 68000 instruction execution engine.

use crate::alu::{self, DivResult, ShiftKind};
use crate::cpu::{AddressError, CpuM68k};
use crate::decode::{Condition, OpKind, Size};
use crate::ea::{ea_cycles, stack_aligned_step, ResolvedEa};
use crate::{sr, vectors, BusM68k, M68kArch};

impl<A: M68kArch> CpuM68k<A> {
    /// Execute one decoded instruction `op` (`kind = OPCODE_TABLE[op]`).
    ///
    /// Returns `Ok((cycles, took_exception))` or `Err(AddressError)` if an odd word/long
    /// access aborted execution mid-instruction.
    pub(crate) fn execute_op<B: BusM68k>(
        &mut self,
        bus: &mut B,
        kind: OpKind,
        op: u16,
    ) -> Result<(u32, bool), AddressError> {
        let mode = (op >> 3) & 7;
        let reg = op & 7;
        let rx = ((op >> 9) & 7) as usize;
        let ry = reg as usize;

        match kind {
            // ---- Unmapped / Line-A / Line-F ----
            OpKind::Illegal => {
                let c = self.take_exception(bus, vectors::ILLEGAL_INSTRUCTION, self.pc, None, 34);
                Ok((c, true))
            }
            OpKind::LineA => {
                let c = self.take_exception(bus, vectors::LINE_A, self.pc, None, 34);
                Ok((c, true))
            }
            OpKind::LineF => {
                let c = self.take_exception(bus, vectors::LINE_F, self.pc, None, 34);
                Ok((c, true))
            }

            // ---- Group 0: Immediate ALU & SR/CCR ----
            OpKind::Ori | OpKind::Andi | OpKind::Subi | OpKind::Addi | OpKind::Eori => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let imm = self.fetch_immediate(bus, size)?;
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let dst = self.read_ea(bus, ea, size)?;
                let (res, ccr) = match kind {
                    OpKind::Ori => {
                        let v = (dst | imm) & size.mask();
                        (v, alu::nz_flags(v, size, self.sr))
                    }
                    OpKind::Andi => {
                        let v = (dst & imm) & size.mask();
                        (v, alu::nz_flags(v, size, self.sr))
                    }
                    OpKind::Eori => {
                        let v = (dst ^ imm) & size.mask();
                        (v, alu::nz_flags(v, size, self.sr))
                    }
                    OpKind::Addi => {
                        let r = alu::add(dst, imm, size);
                        (r.value, r.ccr)
                    }
                    _ => {
                        let r = alu::sub(dst, imm, size);
                        (r.value, r.ccr)
                    }
                };
                self.set_ccr(ccr);
                self.write_ea(bus, ea, size, res)?;
                self.advance_prefetch(bus)?;
                let cycles = match (ea, size, kind) {
                    (ResolvedEa::DataReg(_), Size::Long, OpKind::Andi) => 14,
                    (ResolvedEa::DataReg(_), Size::Long, _) => 16,
                    (ResolvedEa::DataReg(_), _, _) => 8,
                    (_, Size::Long, _) => 20 + ea_cycles(mode, reg, size, false),
                    _ => 12 + ea_cycles(mode, reg, size, false),
                };
                Ok((cycles, false))
            }
            OpKind::Cmpi => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let imm = self.fetch_immediate(bus, size)?;
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let dst = self.read_ea(bus, ea, size)?;
                let ccr = alu::cmp(dst, imm, size, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                let cycles = match (ea, size) {
                    (ResolvedEa::DataReg(_), Size::Long) => 14,
                    (ResolvedEa::DataReg(_), _) => 8,
                    (_, Size::Long) => 12 + ea_cycles(mode, reg, size, false),
                    _ => 8 + ea_cycles(mode, reg, size, false),
                };
                Ok((cycles, false))
            }
            OpKind::OriCcr | OpKind::AndiCcr | OpKind::EoriCcr => {
                let imm = self.fetch_ext_word(bus)? & sr::CCR_MASK;
                let cur = self.sr & sr::CCR_MASK;
                let next = match kind {
                    OpKind::OriCcr => cur | imm,
                    OpKind::AndiCcr => cur & imm,
                    _ => cur ^ imm,
                };
                self.set_ccr(next);
                self.advance_prefetch(bus)?;
                Ok((20, false))
            }
            OpKind::OriSr | OpKind::AndiSr | OpKind::EoriSr => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, self.pc, None, 34);
                    return Ok((c, true));
                }
                let imm = self.fetch_ext_word(bus)?;
                let next = match kind {
                    OpKind::OriSr => self.sr | imm,
                    OpKind::AndiSr => self.sr & imm,
                    _ => self.sr ^ imm,
                };
                self.set_sr(next);
                self.advance_prefetch(bus)?;
                Ok((20, false))
            }

            // ---- Group 0: Bit Manipulation (Dynamic & Static) ----
            OpKind::BtstDyn
            | OpKind::BchgDyn
            | OpKind::BclrDyn
            | OpKind::BsetDyn
            | OpKind::BtstStatic
            | OpKind::BchgStatic
            | OpKind::BclrStatic
            | OpKind::BsetStatic => {
                let is_static = matches!(
                    kind,
                    OpKind::BtstStatic
                        | OpKind::BchgStatic
                        | OpKind::BclrStatic
                        | OpKind::BsetStatic
                );
                let bit_num = if is_static {
                    u32::from(self.fetch_ext_word(bus)? & 0x00FF)
                } else {
                    self.d[rx]
                };
                let is_btst = matches!(kind, OpKind::BtstDyn | OpKind::BtstStatic);
                let is_bclr = matches!(kind, OpKind::BclrDyn | OpKind::BclrStatic);
                let is_bchg = matches!(kind, OpKind::BchgDyn | OpKind::BchgStatic);

                let cycles = if mode == 0 {
                    let bit = bit_num & 31;
                    let mask = 1u32 << bit;
                    let val = self.d[ry];
                    if (val & mask) == 0 {
                        self.sr |= sr::Z;
                    } else {
                        self.sr &= !sr::Z;
                    }
                    if !is_btst {
                        self.d[ry] = if is_bchg {
                            val ^ mask
                        } else if is_bclr {
                            val & !mask
                        } else {
                            val | mask
                        };
                    }
                    let base = if is_btst {
                        6
                    } else if is_bclr {
                        if bit >= 16 {
                            10
                        } else {
                            8
                        }
                    } else if bit >= 16 {
                        8
                    } else {
                        6
                    };
                    if is_static {
                        base + 4
                    } else {
                        base
                    }
                } else {
                    let bit = bit_num & 7;
                    let mask = 1u8 << bit;
                    let ea = self.resolve_ea(bus, mode, reg, Size::Byte)?;
                    let val = self.read_ea(bus, ea, Size::Byte)? as u8;
                    if (val & mask) == 0 {
                        self.sr |= sr::Z;
                    } else {
                        self.sr &= !sr::Z;
                    }
                    if !is_btst {
                        let next = if is_bchg {
                            val ^ mask
                        } else if is_bclr {
                            val & !mask
                        } else {
                            val | mask
                        };
                        self.write_ea(bus, ea, Size::Byte, u32::from(next))?;
                    }
                    let base = if is_btst { 4 } else { 8 } + if is_static { 4 } else { 0 };
                    base + ea_cycles(mode, reg, Size::Byte, false)
                };
                self.advance_prefetch(bus)?;
                Ok((cycles, false))
            }

            // ---- Group 0: MOVEP ----
            OpKind::Movep => {
                let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                let base = self.a[ry].wrapping_add(disp);
                let opmode = (op >> 6) & 7;
                let cycles = match opmode {
                    4 => {
                        let b0 = self.read_data8(bus, base);
                        let b1 = self.read_data8(bus, base.wrapping_add(2));
                        let val = u32::from(u16::from_be_bytes([b0, b1]));
                        self.write_d(rx, Size::Word, val);
                        16
                    }
                    5 => {
                        let b0 = self.read_data8(bus, base);
                        let b1 = self.read_data8(bus, base.wrapping_add(2));
                        let b2 = self.read_data8(bus, base.wrapping_add(4));
                        let b3 = self.read_data8(bus, base.wrapping_add(6));
                        self.d[rx] = u32::from_be_bytes([b0, b1, b2, b3]);
                        24
                    }
                    6 => {
                        let v = self.d[rx];
                        self.write_data8(bus, base, (v >> 8) as u8);
                        self.write_data8(bus, base.wrapping_add(2), v as u8);
                        16
                    }
                    _ => {
                        let v = self.d[rx];
                        self.write_data8(bus, base, (v >> 24) as u8);
                        self.write_data8(bus, base.wrapping_add(2), (v >> 16) as u8);
                        self.write_data8(bus, base.wrapping_add(4), (v >> 8) as u8);
                        self.write_data8(bus, base.wrapping_add(6), v as u8);
                        24
                    }
                };
                self.advance_prefetch(bus)?;
                Ok((cycles, false))
            }

            // ---- Groups 1, 2, 3: MOVE / MOVEA ----
            OpKind::Move | OpKind::Movea => {
                let size = match (op >> 12) & 0xF {
                    1 => Size::Byte,
                    3 => Size::Word,
                    _ => Size::Long,
                };
                let dst_mode = (op >> 6) & 7;
                let dst_reg = (op >> 9) & 7;
                let src_ea = self.resolve_ea(bus, mode, reg, size)?;
                let val = self.read_ea(bus, src_ea, size)?;
                if kind == OpKind::Movea {
                    self.a[dst_reg as usize] = match size {
                        Size::Word => ((val as i16) as i32) as u32,
                        _ => val,
                    };
                } else {
                    let dst_ea = self.resolve_ea(bus, dst_mode, dst_reg, size)?;
                    let ccr = alu::nz_flags(val, size, self.sr);
                    self.set_ccr(ccr);
                    self.write_ea(bus, dst_ea, size, val)?;
                }
                self.advance_prefetch(bus)?;
                let cycles = 4
                    + ea_cycles(mode, reg, size, false)
                    + ea_cycles(dst_mode, dst_reg, size, true);
                Ok((cycles, false))
            }

            // ---- Group 4: Misc ----
            OpKind::Negx | OpKind::Neg | OpKind::Not => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let val = self.read_ea(bus, ea, size)?;
                let (res, ccr) = match kind {
                    OpKind::Negx => {
                        let r = alu::negx(val, size, self.sr);
                        (r.value, r.ccr)
                    }
                    OpKind::Neg => {
                        let r = alu::neg(val, size);
                        (r.value, r.ccr)
                    }
                    _ => {
                        let v = (!val) & size.mask();
                        (v, alu::nz_flags(v, size, self.sr))
                    }
                };
                self.set_ccr(ccr);
                self.write_ea(bus, ea, size, res)?;
                self.advance_prefetch(bus)?;
                let cycles = unary_cycles(ea, mode, reg, size);
                Ok((cycles, false))
            }
            OpKind::Clr => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                if A::DUMMY_READ_ON_CLR_AND_MOVE_SR && matches!(ea, ResolvedEa::Memory { .. }) {
                    let _ = self.read_ea(bus, ea, size)?;
                }
                let ccr = (self.sr & sr::X) | sr::Z;
                self.set_ccr(ccr);
                self.write_ea(bus, ea, size, 0)?;
                self.advance_prefetch(bus)?;
                let cycles = unary_cycles(ea, mode, reg, size);
                Ok((cycles, false))
            }
            OpKind::Tst => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let val = self.read_ea(bus, ea, size)?;
                let ccr = alu::nz_flags(val, size, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                let cycles = 4 + ea_cycles(mode, reg, size, false);
                Ok((cycles, false))
            }
            OpKind::Tas => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Byte)?;
                let val = self.read_ea(bus, ea, Size::Byte)?;
                let ccr = alu::nz_flags(val, Size::Byte, self.sr);
                self.set_ccr(ccr);
                let set_val = (val | 0x80) & 0xFF;
                let cycles = match ea {
                    ResolvedEa::DataReg(r) => {
                        self.write_d(r, Size::Byte, set_val);
                        4
                    }
                    _ => {
                        if bus.tas_allows_write() {
                            self.write_ea(bus, ea, Size::Byte, set_val)?;
                        }
                        14 + ea_cycles(mode, reg, Size::Byte, false)
                    }
                };
                self.advance_prefetch(bus)?;
                Ok((cycles, false))
            }
            OpKind::Nbcd => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Byte)?;
                let val = self.read_ea(bus, ea, Size::Byte)? as u8;
                let r = alu::nbcd(val, self.sr);
                self.set_ccr(r.ccr);
                self.write_ea(bus, ea, Size::Byte, r.value)?;
                self.advance_prefetch(bus)?;
                let cycles = match ea {
                    ResolvedEa::DataReg(_) => 6,
                    _ => 8 + ea_cycles(mode, reg, Size::Byte, false),
                };
                Ok((cycles, false))
            }
            OpKind::Swap => {
                let v = self.d[ry].rotate_right(16);
                self.d[ry] = v;
                let ccr = alu::nz_flags(v, Size::Long, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                Ok((4, false))
            }
            OpKind::Ext => {
                let (size, val) = if (op & 0x0040) == 0 {
                    (Size::Word, ((self.d[ry] as i8) as i16) as u16 as u32)
                } else {
                    (Size::Long, ((self.d[ry] as i16) as i32) as u32)
                };
                self.write_d(ry, size, val);
                let ccr = alu::nz_flags(val, size, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                Ok((4, false))
            }
            OpKind::MoveFromSr => {
                if A::MOVE_FROM_SR_PRIVILEGED && !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, self.pc, None, 34);
                    return Ok((c, true));
                }
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                if A::DUMMY_READ_ON_CLR_AND_MOVE_SR && matches!(ea, ResolvedEa::Memory { .. }) {
                    let _ = self.read_ea(bus, ea, Size::Word)?;
                }
                self.write_ea(bus, ea, Size::Word, u32::from(self.sr))?;
                self.advance_prefetch(bus)?;
                let cycles = match ea {
                    ResolvedEa::DataReg(_) => 6,
                    _ => 8 + ea_cycles(mode, reg, Size::Word, false),
                };
                Ok((cycles, false))
            }
            OpKind::MoveToCcr => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                let val = self.read_ea(bus, ea, Size::Word)? as u16;
                self.set_ccr(val);
                self.advance_prefetch(bus)?;
                Ok((12 + ea_cycles(mode, reg, Size::Word, false), false))
            }
            OpKind::MoveToSr => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, self.pc, None, 34);
                    return Ok((c, true));
                }
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                let val = self.read_ea(bus, ea, Size::Word)? as u16;
                self.set_sr(val);
                self.advance_prefetch(bus)?;
                Ok((12 + ea_cycles(mode, reg, Size::Word, false), false))
            }
            OpKind::Lea => {
                let addr = self.resolve_control_ea(bus, mode, reg)?;
                self.a[rx] = addr;
                self.advance_prefetch(bus)?;
                Ok((lea_cycles(mode, reg), false))
            }
            OpKind::Pea => {
                let addr = self.resolve_control_ea(bus, mode, reg)?;
                self.push32(bus, addr)?;
                self.advance_prefetch(bus)?;
                Ok((lea_cycles(mode, reg) + 8, false))
            }
            OpKind::MovemToMem => self.exec_movem_to_mem(bus, op, mode, reg),
            OpKind::MovemToReg => self.exec_movem_to_reg(bus, op, mode, reg),
            OpKind::Chk => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                let bound = self.read_ea(bus, ea, Size::Word)? as i16;
                let dn = self.d[rx] as i16;
                let x = self.sr & sr::X;
                let ea_c = ea_cycles(mode, reg, Size::Word, false);
                if dn < 0 {
                    self.set_ccr(x | sr::N);
                    let c = self.take_exception(
                        bus,
                        vectors::CHK,
                        self.pc.wrapping_add(2),
                        None,
                        40 + ea_c,
                    );
                    Ok((c, true))
                } else if dn > bound {
                    let z = if dn == 0 { sr::Z } else { 0 };
                    self.set_ccr(x | z);
                    let c = self.take_exception(
                        bus,
                        vectors::CHK,
                        self.pc.wrapping_add(2),
                        None,
                        40 + ea_c,
                    );
                    Ok((c, true))
                } else {
                    let z = if dn == 0 { sr::Z } else { 0 };
                    self.set_ccr(x | z);
                    self.advance_prefetch(bus)?;
                    Ok((10 + ea_c, false))
                }
            }
            OpKind::Trap => {
                let vec = vectors::TRAP_BASE + ((op & 0x000F) as u8);
                let c = self.take_exception(bus, vec, self.pc.wrapping_add(2), None, 34);
                Ok((c, true))
            }
            OpKind::Trapv => {
                if (self.sr & sr::V) != 0 {
                    let c =
                        self.take_exception(bus, vectors::TRAPV, self.pc.wrapping_add(2), None, 34);
                    Ok((c, true))
                } else {
                    self.advance_prefetch(bus)?;
                    Ok((4, false))
                }
            }
            OpKind::Link => {
                let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                let sp = self.a[7].wrapping_sub(4);
                self.a[7] = sp;
                // On MC68000, LINK A7 pushes the decremented A7 value.
                let pushed = self.a[ry];
                self.write_data32_predec(bus, sp, pushed)?;
                self.a[ry] = sp;
                self.a[7] = sp.wrapping_add(disp);
                self.advance_prefetch(bus)?;
                Ok((16, false))
            }
            OpKind::Unlk => {
                let sp = self.a[ry];
                let restored = self.read_data32(bus, sp)?;
                self.a[7] = sp.wrapping_add(4);
                self.a[ry] = restored;
                self.advance_prefetch(bus)?;
                Ok((12, false))
            }
            OpKind::MoveToUsp => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, self.pc, None, 34);
                    return Ok((c, true));
                }
                self.usp = self.a[ry];
                self.advance_prefetch(bus)?;
                Ok((4, false))
            }
            OpKind::MoveFromUsp => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, self.pc, None, 34);
                    return Ok((c, true));
                }
                self.a[ry] = self.usp;
                self.advance_prefetch(bus)?;
                Ok((4, false))
            }
            OpKind::Reset => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, self.pc, None, 34);
                    return Ok((c, true));
                }
                bus.on_reset();
                self.advance_prefetch(bus)?;
                Ok((132, false))
            }
            OpKind::Nop => {
                self.advance_prefetch(bus)?;
                Ok((4, false))
            }
            OpKind::Stop => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, self.pc, None, 34);
                    return Ok((c, true));
                }
                let imm = self.fetch_ext_word(bus)?;
                self.set_sr(imm);
                self.stopped = true;
                self.advance_prefetch(bus)?;
                Ok((4, false))
            }
            OpKind::Rte => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, self.pc, None, 34);
                    return Ok((c, true));
                }
                let new_sr = self.pop16(bus)?;
                let new_pc = self.pop32(bus)?;
                self.set_sr(new_sr);
                self.pc = new_pc;
                self.refill_prefetch(bus, false)?;
                Ok((20, false))
            }
            OpKind::Rts => {
                let new_pc = self.pop32(bus)?;
                self.pc = new_pc;
                self.refill_prefetch(bus, false)?;
                Ok((16, false))
            }
            OpKind::Rtr => {
                let new_ccr = self.pop16(bus)?;
                let new_pc = self.pop32(bus)?;
                self.set_ccr(new_ccr);
                self.pc = new_pc;
                self.refill_prefetch(bus, false)?;
                Ok((20, false))
            }
            OpKind::Jmp => {
                let (target, _) = self.resolve_jump_ea(bus, mode, reg)?;
                self.pc = target;
                self.refill_prefetch(bus, false)?;
                Ok((jmp_cycles(mode, reg), false))
            }
            OpKind::Jsr => {
                let (target, ret_pc) = self.resolve_jump_ea(bus, mode, reg)?;
                // MC68000 fetches first word at target (checking odd PC) before pushing ret_pc.
                let first_word = self.read_prog16(bus, target)?;
                self.push32(bus, ret_pc)?;
                let second_word = self.read_prog16(bus, target.wrapping_add(2))?;
                self.pc = target;
                self.ird = first_word;
                self.irc = second_word;
                Ok((jmp_cycles(mode, reg) + 8, false))
            }

            // ---- Group 5: ADDQ / SUBQ / Scc / DBcc ----
            OpKind::Addq | OpKind::Subq => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let imm = if rx == 0 { 8u32 } else { rx as u32 };
                let is_sub = kind == OpKind::Subq;
                if mode == 1 {
                    // ADDQ/SUBQ on An always affects all 32 bits and never alters CCR.
                    self.a[ry] = if is_sub {
                        self.a[ry].wrapping_sub(imm)
                    } else {
                        self.a[ry].wrapping_add(imm)
                    };
                    self.advance_prefetch(bus)?;
                    Ok((8, false))
                } else {
                    let ea = self.resolve_ea(bus, mode, reg, size)?;
                    let dst = self.read_ea(bus, ea, size)?;
                    let r = if is_sub {
                        alu::sub(dst, imm, size)
                    } else {
                        alu::add(dst, imm, size)
                    };
                    self.set_ccr(r.ccr);
                    self.write_ea(bus, ea, size, r.value)?;
                    self.advance_prefetch(bus)?;
                    let cycles = match (ea, size) {
                        (ResolvedEa::DataReg(_), Size::Long) => 8,
                        (ResolvedEa::DataReg(_), _) => 4,
                        (_, Size::Long) => 12 + ea_cycles(mode, reg, size, false),
                        _ => 8 + ea_cycles(mode, reg, size, false),
                    };
                    Ok((cycles, false))
                }
            }
            OpKind::Scc => {
                let cond = Condition::from_bits(op >> 8).eval(self.sr);
                let ea = self.resolve_ea(bus, mode, reg, Size::Byte)?;
                if A::DUMMY_READ_ON_CLR_AND_MOVE_SR && matches!(ea, ResolvedEa::Memory { .. }) {
                    let _ = self.read_ea(bus, ea, Size::Byte)?;
                }
                let val = if cond { 0xFF } else { 0x00 };
                self.write_ea(bus, ea, Size::Byte, val)?;
                self.advance_prefetch(bus)?;
                let cycles = match ea {
                    ResolvedEa::DataReg(_) => {
                        if cond {
                            6
                        } else {
                            4
                        }
                    }
                    _ => 8 + ea_cycles(mode, reg, Size::Byte, false),
                };
                Ok((cycles, false))
            }
            OpKind::Dbcc => {
                let cond = Condition::from_bits(op >> 8).eval(self.sr);
                if cond {
                    let _ = self.fetch_ext_word(bus)?;
                    self.advance_prefetch(bus)?;
                    Ok((12, false))
                } else {
                    let next = (self.d[ry] as u16).wrapping_sub(1);
                    self.write_d(ry, Size::Word, u32::from(next));
                    if next != 0xFFFF {
                        let base = self.pc.wrapping_add(2);
                        let disp = (self.irc as i16) as i32 as u32;
                        self.pc = base.wrapping_add(disp);
                        self.refill_prefetch(bus, false)?;
                        Ok((10, false))
                    } else {
                        let _ = self.fetch_ext_word(bus)?;
                        self.advance_prefetch(bus)?;
                        Ok((14, false))
                    }
                }
            }

            // ---- Group 6: BRA / BSR / Bcc ----
            OpKind::Bra | OpKind::Bsr | OpKind::Bcc => {
                let disp8 = (op & 0x00FF) as i8;
                let taken = match kind {
                    OpKind::Bra | OpKind::Bsr => true,
                    _ => Condition::from_bits(op >> 8).eval(self.sr),
                };
                if taken {
                    let base = self.pc.wrapping_add(2);
                    let (disp, ret_pc) = if disp8 == 0 {
                        ((self.irc as i16) as i32 as u32, self.pc.wrapping_add(4))
                    } else {
                        (i32::from(disp8) as u32, base)
                    };
                    let target = base.wrapping_add(disp);
                    if kind == OpKind::Bsr {
                        self.push32(bus, ret_pc)?;
                    }
                    self.pc = target;
                    self.refill_prefetch(bus, false)?;
                    let cycles = if kind == OpKind::Bsr { 18 } else { 10 };
                    Ok((cycles, false))
                } else if disp8 == 0 {
                    let _ = self.fetch_ext_word(bus)?;
                    self.advance_prefetch(bus)?;
                    Ok((12, false))
                } else {
                    self.advance_prefetch(bus)?;
                    Ok((8, false))
                }
            }

            // ---- Group 7: MOVEQ ----
            OpKind::Moveq => {
                let val = i32::from((op & 0x00FF) as i8) as u32;
                self.d[rx] = val;
                let ccr = alu::nz_flags(val, Size::Long, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                Ok((4, false))
            }

            // ---- Group 8 / C: MULU / MULS / DIVU / DIVS ----
            OpKind::Mulu | OpKind::Muls => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                let src = self.read_ea(bus, ea, Size::Word)? as u16;
                let (prod, ccr, base_cycles) = if kind == OpKind::Mulu {
                    alu::mulu(self.d[rx], src, self.sr)
                } else {
                    alu::muls(self.d[rx], src, self.sr)
                };
                self.d[rx] = prod;
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                Ok((base_cycles + ea_cycles(mode, reg, Size::Word, false), false))
            }
            OpKind::Divu | OpKind::Divs => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                let divisor = self.read_ea(bus, ea, Size::Word)? as u16;
                let ea_c = ea_cycles(mode, reg, Size::Word, false);
                let result = if kind == OpKind::Divu {
                    alu::divu(self.d[rx], divisor, self.sr)
                } else {
                    alu::divs(self.d[rx], divisor, self.sr)
                };
                match result {
                    DivResult::Ok { dn, ccr, cycles } => {
                        self.d[rx] = dn;
                        self.set_ccr(ccr);
                        self.advance_prefetch(bus)?;
                        Ok((cycles + ea_c, false))
                    }
                    DivResult::Overflow { ccr, cycles } => {
                        self.set_ccr(ccr);
                        self.advance_prefetch(bus)?;
                        Ok((cycles + ea_c, false))
                    }
                    DivResult::ZeroDivide { ccr } => {
                        self.set_ccr(ccr);
                        let c = self.take_exception(
                            bus,
                            vectors::ZERO_DIVIDE,
                            self.pc.wrapping_add(2),
                            None,
                            38 + ea_c,
                        );
                        Ok((c, true))
                    }
                }
            }

            // ---- Group 8 / C: ABCD / SBCD ----
            OpKind::Abcd | OpKind::Sbcd => {
                let is_mem = (op & 0x0008) != 0;
                let is_abcd = kind == OpKind::Abcd;
                let cycles = if is_mem {
                    let src_addr = self.a[ry].wrapping_sub(stack_aligned_step(ry, Size::Byte));
                    self.a[ry] = src_addr;
                    let src = self.read_data8(bus, src_addr);
                    let dst_addr = self.a[rx].wrapping_sub(stack_aligned_step(rx, Size::Byte));
                    self.a[rx] = dst_addr;
                    let dst = self.read_data8(bus, dst_addr);
                    let r = if is_abcd {
                        alu::abcd(dst, src, self.sr)
                    } else {
                        alu::sbcd(dst, src, self.sr)
                    };
                    self.set_ccr(r.ccr);
                    self.write_data8(bus, dst_addr, r.value as u8);
                    18
                } else {
                    let src = self.d[ry] as u8;
                    let dst = self.d[rx] as u8;
                    let r = if is_abcd {
                        alu::abcd(dst, src, self.sr)
                    } else {
                        alu::sbcd(dst, src, self.sr)
                    };
                    self.set_ccr(r.ccr);
                    self.write_d(rx, Size::Byte, r.value);
                    6
                };
                self.advance_prefetch(bus)?;
                Ok((cycles, false))
            }

            // ---- Group C: EXG ----
            OpKind::Exg => {
                match (op >> 3) & 0x1F {
                    0x08 => self.d.swap(rx, ry),
                    0x09 => self.a.swap(rx, ry),
                    _ => core::mem::swap(&mut self.d[rx], &mut self.a[ry]),
                }
                self.advance_prefetch(bus)?;
                Ok((6, false))
            }

            // ---- Groups 8, 9, B, C, D: OR / AND / EOR / ADD / SUB / CMP ----
            OpKind::Or | OpKind::And | OpKind::Add | OpKind::Sub => {
                let opmode = (op >> 6) & 7;
                let to_mem = opmode >= 4;
                let size = Size::from_bits(opmode & 3).unwrap_or(Size::Word);
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let ea_val = self.read_ea(bus, ea, size)?;
                let dn_val = self.d[rx] & size.mask();
                let (dst, src) = if to_mem {
                    (ea_val, dn_val)
                } else {
                    (dn_val, ea_val)
                };
                let (res, ccr) = match kind {
                    OpKind::Or => {
                        let v = (dst | src) & size.mask();
                        (v, alu::nz_flags(v, size, self.sr))
                    }
                    OpKind::And => {
                        let v = (dst & src) & size.mask();
                        (v, alu::nz_flags(v, size, self.sr))
                    }
                    OpKind::Add => {
                        let r = alu::add(dst, src, size);
                        (r.value, r.ccr)
                    }
                    _ => {
                        let r = alu::sub(dst, src, size);
                        (r.value, r.ccr)
                    }
                };
                self.set_ccr(ccr);
                if to_mem {
                    self.write_ea(bus, ea, size, res)?;
                } else {
                    self.write_d(rx, size, res);
                }
                self.advance_prefetch(bus)?;
                let ea_c = ea_cycles(mode, reg, size, false);
                let cycles = if to_mem {
                    if size == Size::Long {
                        12 + ea_c
                    } else {
                        8 + ea_c
                    }
                } else if size == Size::Long {
                    if matches!(
                        ea,
                        ResolvedEa::DataReg(_) | ResolvedEa::AddrReg(_) | ResolvedEa::Immediate(_)
                    ) {
                        8 + ea_c
                    } else {
                        6 + ea_c
                    }
                } else {
                    4 + ea_c
                };
                Ok((cycles, false))
            }
            OpKind::Eor => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let dst = self.read_ea(bus, ea, size)?;
                let src = self.d[rx] & size.mask();
                let res = (dst ^ src) & size.mask();
                let ccr = alu::nz_flags(res, size, self.sr);
                self.set_ccr(ccr);
                self.write_ea(bus, ea, size, res)?;
                self.advance_prefetch(bus)?;
                let cycles = match (ea, size) {
                    (ResolvedEa::DataReg(_), Size::Long) => 8,
                    (ResolvedEa::DataReg(_), _) => 4,
                    (_, Size::Long) => 12 + ea_cycles(mode, reg, size, false),
                    _ => 8 + ea_cycles(mode, reg, size, false),
                };
                Ok((cycles, false))
            }
            OpKind::Cmp => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let src = self.read_ea(bus, ea, size)?;
                let ccr = alu::cmp(self.d[rx], src, size, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                let base = if size == Size::Long { 6 } else { 4 };
                Ok((base + ea_cycles(mode, reg, size, false), false))
            }
            OpKind::Adda | OpKind::Suba | OpKind::Cmpa => {
                let size = if (op & 0x0100) == 0 {
                    Size::Word
                } else {
                    Size::Long
                };
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let raw = self.read_ea(bus, ea, size)?;
                let src = match size {
                    Size::Word => ((raw as i16) as i32) as u32,
                    _ => raw,
                };
                match kind {
                    OpKind::Adda => self.a[rx] = self.a[rx].wrapping_add(src),
                    OpKind::Suba => self.a[rx] = self.a[rx].wrapping_sub(src),
                    _ => {
                        let ccr = alu::cmp(self.a[rx], src, Size::Long, self.sr);
                        self.set_ccr(ccr);
                    }
                }
                self.advance_prefetch(bus)?;
                let ea_c = ea_cycles(mode, reg, size, false);
                let cycles = if kind == OpKind::Cmpa {
                    6 + ea_c
                } else if size == Size::Word
                    || matches!(
                        ea,
                        ResolvedEa::DataReg(_) | ResolvedEa::AddrReg(_) | ResolvedEa::Immediate(_)
                    )
                {
                    8 + ea_c
                } else {
                    6 + ea_c
                };
                Ok((cycles, false))
            }
            OpKind::Addx | OpKind::Subx => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let is_mem = (op & 0x0008) != 0;
                let is_add = kind == OpKind::Addx;
                let cycles = if is_mem {
                    let src_ea = self.resolve_ea(bus, 4, ry as u16, size)?;
                    let src = self.read_ea(bus, src_ea, size)?;
                    let dst_ea = self.resolve_ea(bus, 4, rx as u16, size)?;
                    let dst = self.read_ea(bus, dst_ea, size)?;
                    let r = if is_add {
                        alu::addx(dst, src, size, self.sr)
                    } else {
                        alu::subx(dst, src, size, self.sr)
                    };
                    self.set_ccr(r.ccr);
                    self.write_ea(bus, dst_ea, size, r.value)?;
                    if size == Size::Long {
                        30
                    } else {
                        18
                    }
                } else {
                    let src = self.d[ry];
                    let dst = self.d[rx];
                    let r = if is_add {
                        alu::addx(dst, src, size, self.sr)
                    } else {
                        alu::subx(dst, src, size, self.sr)
                    };
                    self.set_ccr(r.ccr);
                    self.write_d(rx, size, r.value);
                    if size == Size::Long {
                        8
                    } else {
                        4
                    }
                };
                self.advance_prefetch(bus)?;
                Ok((cycles, false))
            }
            OpKind::Cmpm => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let src_ea = self.resolve_ea(bus, 3, ry as u16, size)?;
                let src = self.read_ea(bus, src_ea, size)?;
                let dst_ea = self.resolve_ea(bus, 3, rx as u16, size)?;
                let dst = self.read_ea(bus, dst_ea, size)?;
                let ccr = alu::cmp(dst, src, size, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                let cycles = if size == Size::Long { 20 } else { 12 };
                Ok((cycles, false))
            }

            // ---- Group E: Shifts & Rotates ----
            OpKind::ShiftReg => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let left = (op & 0x0100) != 0;
                let kind_bits = ShiftKind::from_bits(op >> 3);
                let is_reg_count = (op & 0x0020) != 0;
                let count = if is_reg_count {
                    self.d[rx] & 63
                } else if rx == 0 {
                    8
                } else {
                    rx as u32
                };
                let r = alu::shift_rotate(kind_bits, left, self.d[ry], size, count, self.sr);
                self.write_d(ry, size, r.value);
                self.set_ccr(r.ccr);
                self.advance_prefetch(bus)?;
                let base = if size == Size::Long { 8 } else { 6 };
                Ok((base + 2 * count, false))
            }
            OpKind::ShiftMem => {
                let left = (op & 0x0100) != 0;
                let kind_bits = ShiftKind::from_bits(op >> 9);
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                let val = self.read_ea(bus, ea, Size::Word)?;
                let r = alu::shift_rotate(kind_bits, left, val, Size::Word, 1, self.sr);
                self.set_ccr(r.ccr);
                self.write_ea(bus, ea, Size::Word, r.value)?;
                self.advance_prefetch(bus)?;
                Ok((8 + ea_cycles(mode, reg, Size::Word, false), false))
            }
        }
    }

    #[inline]
    fn fetch_immediate<B: BusM68k>(
        &mut self,
        bus: &mut B,
        size: Size,
    ) -> Result<u32, AddressError> {
        match size {
            Size::Byte => Ok(u32::from(self.fetch_ext_word(bus)? & 0x00FF)),
            Size::Word => Ok(u32::from(self.fetch_ext_word(bus)?)),
            Size::Long => {
                let hi = self.fetch_ext_word(bus)?;
                let lo = self.fetch_ext_word(bus)?;
                Ok((u32::from(hi) << 16) | u32::from(lo))
            }
        }
    }

    /// Execute `MOVEM.W/L <list>, <ea>` (register-to-memory) with exact MC68000
    /// pre-decrement mask order (`A7..A0, D7..D0`) and initial-`An` self-store semantics.
    fn exec_movem_to_mem<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
        mode: u16,
        reg: u16,
    ) -> Result<(u32, bool), AddressError> {
        let size = if (op & 0x0040) == 0 {
            Size::Word
        } else {
            Size::Long
        };
        let mask = self.fetch_ext_word(bus)?;
        let start_addr = self.resolve_control_ea(bus, mode, reg)?;
        let mut count = 0u32;

        if mode == 4 {
            // Pre-decrement: bit 0 = A7 .. bit 7 = A0, bit 8 = D7 .. bit 15 = D0.
            // MC68000 stores the initial unmodified An if An is included in the register list.
            let mut cur = start_addr;
            for i in 0..16usize {
                if (mask & (1u16 << i)) != 0 {
                    let val = if i < 8 { self.a[7 - i] } else { self.d[15 - i] };
                    match size {
                        Size::Word => {
                            cur = cur.wrapping_sub(2);
                            self.write_data16(bus, cur, val as u16)?;
                        }
                        _ => {
                            cur = cur.wrapping_sub(4);
                            self.write_data32_predec(bus, cur, val)?;
                        }
                    }
                    count += 1;
                }
            }
            self.a[reg as usize] = cur;
        } else {
            // Control alterable: bit 0 = D0 .. bit 7 = D7, bit 8 = A0 .. bit 15 = A7.
            let mut cur = start_addr;
            for i in 0..16usize {
                if (mask & (1u16 << i)) != 0 {
                    let val = if i < 8 { self.d[i] } else { self.a[i - 8] };
                    match size {
                        Size::Word => {
                            self.write_data16(bus, cur, val as u16)?;
                            cur = cur.wrapping_add(2);
                        }
                        _ => {
                            self.write_data32(bus, cur, val)?;
                            cur = cur.wrapping_add(4);
                        }
                    }
                    count += 1;
                }
            }
        }

        self.advance_prefetch(bus)?;
        let base = match mode {
            2 | 4 => 8,
            5 => 12,
            6 => 14,
            7 if reg == 0 => 12,
            _ => 16,
        };
        let per_reg = if size == Size::Long { 8 } else { 4 };
        Ok((base + count * per_reg, false))
    }

    /// Execute `MOVEM.W/L <ea>, <list>` (memory-to-register) with exact MC68000 sign-extension,
    /// `(An)+` self-load precedence, and extra trailing word read.
    fn exec_movem_to_reg<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
        mode: u16,
        reg: u16,
    ) -> Result<(u32, bool), AddressError> {
        let size = if (op & 0x0040) == 0 {
            Size::Word
        } else {
            Size::Long
        };
        let mask = self.fetch_ext_word(bus)?;
        let mut cur = self.resolve_control_ea(bus, mode, reg)?;
        let mut count = 0u32;

        for i in 0..16usize {
            if (mask & (1u16 << i)) != 0 {
                let val = match size {
                    Size::Word => {
                        let w = self.read_data16(bus, cur)?;
                        cur = cur.wrapping_add(2);
                        ((w as i16) as i32) as u32
                    }
                    _ => {
                        let l = self.read_data32(bus, cur)?;
                        cur = cur.wrapping_add(4);
                        l
                    }
                };
                if i < 8 {
                    self.d[i] = val;
                } else {
                    self.a[i - 8] = val;
                }
                count += 1;
            }
        }

        // MC68000 always performs one extra trailing word read after the last transferred register.
        let _ = self.read_data16(bus, cur)?;

        // For (An)+, update An ONLY if An itself was not loaded from the register list.
        if mode == 3 && (mask & (1u16 << (8 + reg))) == 0 {
            self.a[reg as usize] = cur;
        }

        self.advance_prefetch(bus)?;
        let base = match mode {
            2 | 3 => 12,
            5 => 16,
            6 => 18,
            7 if reg == 0 || reg == 2 => 16,
            7 if reg == 3 => 18,
            _ => 20,
        };
        let per_reg = if size == Size::Long { 8 } else { 4 };
        Ok((base + count * per_reg, false))
    }
}

#[inline]
const fn unary_cycles(ea: ResolvedEa, mode: u16, reg: u16, size: Size) -> u32 {
    match (ea, size) {
        (ResolvedEa::DataReg(_), Size::Long) => 6,
        (ResolvedEa::DataReg(_), _) => 4,
        (_, Size::Long) => 12 + ea_cycles(mode, reg, size, false),
        _ => 8 + ea_cycles(mode, reg, size, false),
    }
}

#[inline]
const fn lea_cycles(mode: u16, reg: u16) -> u32 {
    match mode {
        2 => 4,
        5 => 8,
        6 => 12,
        7 => match reg {
            0 | 2 => 8,
            1 | 3 => 12,
            _ => 4,
        },
        _ => 4,
    }
}

#[inline]
const fn jmp_cycles(mode: u16, reg: u16) -> u32 {
    match mode {
        2 => 8,
        5 => 10,
        6 => 14,
        7 => match reg {
            0 | 2 => 10,
            1 => 12,
            3 => 14,
            _ => 8,
        },
        _ => 8,
    }
}
