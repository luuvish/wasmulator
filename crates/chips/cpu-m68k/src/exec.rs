// SPDX-License-Identifier: MIT
//! Complete Motorola 68000 / MC68030 (+ On-Chip PMMU & MC68881/68882 FPU) execution engine.

use crate::alu::{self, DivLongResult, DivResult, ShiftKind};
use crate::cpu::{CpuFault, CpuM68k};
use crate::decode::{Condition, OpKind, Size};
use crate::ea::{ea_cycles, stack_aligned_step, ResolvedEa};
use crate::fpu::{ExtFloat, FpuState};
use crate::mmu::PmmuState;
use crate::{sr, vectors, BusM68k, M68kArch};

impl<A: M68kArch> CpuM68k<A> {
    /// Execute one decoded instruction `op` (`kind = OPCODE_TABLE[op]` or `OPCODE_TABLE_68030[op]`).
    ///
    /// Returns `Ok((cycles, took_exception, changed_flow))` or `Err(CpuFault)` if an
    /// Address Error or PMMU Bus Error aborted execution mid-instruction.
    pub(crate) fn execute_op<B: BusM68k>(
        &mut self,
        bus: &mut B,
        kind: OpKind,
        op: u16,
        inst_pc: u32,
    ) -> Result<(u32, bool, bool), CpuFault> {
        let mode = (op >> 3) & 7;
        let reg = op & 7;
        let rx = ((op >> 9) & 7) as usize;
        let ry = reg as usize;

        match kind {
            // ---- Unmapped / Line-A / Line-F / MC68020 Module Call/Return ----
            OpKind::Illegal | OpKind::Bkpt => {
                let c = self.take_exception(bus, vectors::ILLEGAL_INSTRUCTION, inst_pc, None, 34);
                Ok((c, true, false))
            }
            OpKind::Callm => self.exec_callm(bus, mode, reg, inst_pc),
            OpKind::Rtm => self.exec_rtm(bus, op, inst_pc),
            OpKind::LineA => {
                let c = self.take_exception(bus, vectors::LINE_A, inst_pc, None, 34);
                Ok((c, true, false))
            }
            OpKind::LineF => {
                let c = self.take_exception(bus, vectors::LINE_F, inst_pc, None, 34);
                Ok((c, true, false))
            }

            // ---- Group 0: Immediate ALU & SR/CCR ----
            OpKind::Ori | OpKind::Andi | OpKind::Subi | OpKind::Addi | OpKind::Eori => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let imm = self.fetch_immediate(bus, size)?;
                let pc_before_ea = self.pc;
                let imm_cycles = if size == Size::Long { 8 } else { 4 };
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let dst =
                    self.read_ea_checked(bus, ea, size, pc_before_ea, imm_cycles, mode, reg)?;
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
                if !A::IS_68030 && matches!(ea, ResolvedEa::Memory { .. }) {
                    self.advance_prefetch(bus)?;
                    self.write_ea_rmw_68000(bus, ea, size, res)?;
                } else {
                    self.write_ea(bus, ea, size, res)?;
                    self.advance_prefetch(bus)?;
                }
                let cycles = match (ea, size) {
                    (ResolvedEa::DataReg(_), Size::Long) => 16,
                    (ResolvedEa::DataReg(_), _) => 8,
                    (_, Size::Long) => 20 + ea_cycles(mode, reg, size, false),
                    _ => 12 + ea_cycles(mode, reg, size, false),
                };
                Ok((cycles, false, false))
            }
            OpKind::Cmpi => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let imm = self.fetch_immediate(bus, size)?;
                let pc_before_ea = self.pc;
                let imm_cycles = if size == Size::Long { 8 } else { 4 };
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let dst =
                    self.read_ea_checked(bus, ea, size, pc_before_ea, imm_cycles, mode, reg)?;
                let ccr = alu::cmp(dst, imm, size, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                let cycles = match (ea, size) {
                    (ResolvedEa::DataReg(_), Size::Long) => 14,
                    (ResolvedEa::DataReg(_), _) => 8,
                    (_, Size::Long) => 12 + ea_cycles(mode, reg, size, false),
                    _ => 8 + ea_cycles(mode, reg, size, false),
                };
                Ok((cycles, false, false))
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
                Ok((20, false, false))
            }
            OpKind::OriSr | OpKind::AndiSr | OpKind::EoriSr => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
                let imm = self.fetch_ext_word(bus)?;
                let next = match kind {
                    OpKind::OriSr => self.sr | imm,
                    OpKind::AndiSr => self.sr & imm,
                    _ => self.sr ^ imm,
                };
                self.set_sr(next);
                if A::IS_68030 && !self.in_supervisor() {
                    self.pc = self.pc.wrapping_add(2);
                    self.refill_prefetch(bus, false)?;
                } else {
                    self.advance_prefetch(bus)?;
                }
                Ok((20, false, false))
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
                        if !A::IS_68030 {
                            self.advance_prefetch(bus)?;
                            self.write_ea(bus, ea, Size::Byte, u32::from(next))?;
                        } else {
                            self.write_ea(bus, ea, Size::Byte, u32::from(next))?;
                        }
                    }
                    let base = if is_btst {
                        if !is_static && mode == 7 && reg == 4 {
                            6
                        } else {
                            4
                        }
                    } else {
                        8
                    } + if is_static { 4 } else { 0 };
                    base + ea_cycles(mode, reg, Size::Byte, false)
                };
                if A::IS_68030 || mode == 0 || is_btst {
                    self.advance_prefetch(bus)?;
                }
                Ok((cycles, false, false))
            }

            // ---- Group 0: MOVEP ----
            OpKind::Movep => {
                let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                let base = self.a[ry].wrapping_add(disp);
                let opmode = (op >> 6) & 7;
                let cycles = match opmode {
                    4 => {
                        let b0 = self.read_data8(bus, base)?;
                        let b1 = self.read_data8(bus, base.wrapping_add(2))?;
                        let val = u32::from(u16::from_be_bytes([b0, b1]));
                        self.write_d(rx, Size::Word, val);
                        16
                    }
                    5 => {
                        let b0 = self.read_data8(bus, base)?;
                        let b1 = self.read_data8(bus, base.wrapping_add(2))?;
                        let b2 = self.read_data8(bus, base.wrapping_add(4))?;
                        let b3 = self.read_data8(bus, base.wrapping_add(6))?;
                        self.d[rx] = u32::from_be_bytes([b0, b1, b2, b3]);
                        24
                    }
                    6 => {
                        let v = self.d[rx];
                        self.write_data8(bus, base, (v >> 8) as u8)?;
                        self.write_data8(bus, base.wrapping_add(2), v as u8)?;
                        16
                    }
                    _ => {
                        let v = self.d[rx];
                        self.write_data8(bus, base, (v >> 24) as u8)?;
                        self.write_data8(bus, base.wrapping_add(2), (v >> 16) as u8)?;
                        self.write_data8(bus, base.wrapping_add(4), (v >> 8) as u8)?;
                        self.write_data8(bus, base.wrapping_add(6), v as u8)?;
                        24
                    }
                };
                self.advance_prefetch(bus)?;
                Ok((cycles, false, false))
            }

            // ---- Group 0 (MC68030): CHK2/CMP2, CAS, CAS2, MOVES ----
            OpKind::Chk2Cmp2 => self.exec_chk2_cmp2(bus, op, mode, reg, inst_pc),
            OpKind::Cas => self.exec_cas(bus, op, mode, reg),
            OpKind::Cas2 => self.exec_cas2(bus, op),
            OpKind::Moves => self.exec_moves(bus, op, mode, reg, inst_pc),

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
                let val = self.read_ea_checked(bus, src_ea, size, inst_pc, 0, mode, reg)?;
                if kind == OpKind::Movea {
                    self.a[dst_reg as usize] = match size {
                        Size::Word => ((val as i16) as i32) as u32,
                        _ => val,
                    };
                    self.advance_prefetch(bus)?;
                } else if !A::IS_68030 && dst_mode != 0 {
                    self.exec_move_mem_dst_68000(
                        bus, inst_pc, mode, reg, dst_mode, dst_reg, size, val,
                    )?;
                } else {
                    let dst_ea = self.resolve_ea(bus, dst_mode, dst_reg, size)?;
                    let ccr = alu::nz_flags(val, size, self.sr);
                    self.set_ccr(ccr);
                    self.write_ea(bus, dst_ea, size, val)?;
                    self.advance_prefetch(bus)?;
                }
                let cycles = 4
                    + ea_cycles(mode, reg, size, false)
                    + ea_cycles(dst_mode, dst_reg, size, true);
                Ok((cycles, false, false))
            }

            // ---- Group 4: Misc ----
            OpKind::Negx | OpKind::Neg | OpKind::Not => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let val = self.read_ea_checked(bus, ea, size, inst_pc, 0, mode, reg)?;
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
                if !A::IS_68030 && matches!(ea, ResolvedEa::Memory { .. }) {
                    self.advance_prefetch(bus)?;
                    self.write_ea_rmw_68000(bus, ea, size, res)?;
                } else {
                    self.write_ea(bus, ea, size, res)?;
                    self.advance_prefetch(bus)?;
                }
                let cycles = unary_cycles(ea, mode, reg, size);
                Ok((cycles, false, false))
            }
            OpKind::Clr => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                if A::DUMMY_READ_ON_CLR_AND_MOVE_SR && matches!(ea, ResolvedEa::Memory { .. }) {
                    let _ = self.read_ea_checked(bus, ea, size, inst_pc, 0, mode, reg)?;
                }
                let ccr = (self.sr & sr::X) | sr::Z;
                self.set_ccr(ccr);
                if !A::IS_68030 && matches!(ea, ResolvedEa::Memory { .. }) {
                    self.advance_prefetch(bus)?;
                    self.write_ea_rmw_68000(bus, ea, size, 0)?;
                } else {
                    self.write_ea(bus, ea, size, 0)?;
                    self.advance_prefetch(bus)?;
                }
                let cycles = unary_cycles(ea, mode, reg, size);
                Ok((cycles, false, false))
            }
            OpKind::Tst => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let val = self.read_ea_checked(bus, ea, size, inst_pc, 0, mode, reg)?;
                let ccr = alu::nz_flags(val, size, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                let cycles = 4 + ea_cycles(mode, reg, size, false);
                Ok((cycles, false, false))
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
                Ok((cycles, false, false))
            }
            OpKind::Nbcd => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Byte)?;
                let val = self.read_ea(bus, ea, Size::Byte)? as u8;
                let r = alu::nbcd(val, self.sr);
                self.set_ccr(r.ccr);
                if !A::IS_68030 && matches!(ea, ResolvedEa::Memory { .. }) {
                    self.advance_prefetch(bus)?;
                    self.write_ea(bus, ea, Size::Byte, r.value)?;
                } else {
                    self.write_ea(bus, ea, Size::Byte, r.value)?;
                    self.advance_prefetch(bus)?;
                }
                let cycles = match ea {
                    ResolvedEa::DataReg(_) => 6,
                    _ => 8 + ea_cycles(mode, reg, Size::Byte, false),
                };
                Ok((cycles, false, false))
            }
            OpKind::Swap => {
                let v = self.d[ry].rotate_right(16);
                self.d[ry] = v;
                let ccr = alu::nz_flags(v, Size::Long, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                Ok((4, false, false))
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
                Ok((4, false, false))
            }
            OpKind::Extb => {
                let val = i32::from(self.d[ry] as i8) as u32;
                self.d[ry] = val;
                let ccr = alu::nz_flags(val, Size::Long, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                Ok((4, false, false))
            }
            OpKind::MoveFromSr => {
                if A::MOVE_FROM_SR_PRIVILEGED && !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                if A::DUMMY_READ_ON_CLR_AND_MOVE_SR && matches!(ea, ResolvedEa::Memory { .. }) {
                    let _ = self.read_ea_checked(bus, ea, Size::Word, inst_pc, 0, mode, reg)?;
                }
                if !A::IS_68030 && matches!(ea, ResolvedEa::Memory { .. }) {
                    self.advance_prefetch(bus)?;
                    self.write_ea(bus, ea, Size::Word, u32::from(self.sr))?;
                } else {
                    self.write_ea(bus, ea, Size::Word, u32::from(self.sr))?;
                    self.advance_prefetch(bus)?;
                }
                let cycles = match ea {
                    ResolvedEa::DataReg(_) => 6,
                    _ => 8 + ea_cycles(mode, reg, Size::Word, false),
                };
                Ok((cycles, false, false))
            }
            OpKind::MoveFromCcr => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                self.write_ea(bus, ea, Size::Word, u32::from(self.sr & sr::CCR_MASK))?;
                self.advance_prefetch(bus)?;
                let cycles = match ea {
                    ResolvedEa::DataReg(_) => 4,
                    _ => 6 + ea_cycles(mode, reg, Size::Word, false),
                };
                Ok((cycles, false, false))
            }
            OpKind::MoveToCcr => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                let val = self.read_ea_checked(bus, ea, Size::Word, inst_pc, 0, mode, reg)? as u16;
                self.set_ccr(val);
                self.advance_prefetch(bus)?;
                Ok((12 + ea_cycles(mode, reg, Size::Word, false), false, false))
            }
            OpKind::MoveToSr => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                let val = self.read_ea_checked(bus, ea, Size::Word, inst_pc, 0, mode, reg)? as u16;
                self.set_sr(val);
                if !A::IS_68030 || !self.in_supervisor() {
                    // Re-fetch both prefetch words under the new privilege/FC level (and PMMU CRP
                    // on MC68030 when transitioning Supervisor -> User).
                    self.pc = self.pc.wrapping_add(2);
                    self.refill_prefetch(bus, false)?;
                } else {
                    self.advance_prefetch(bus)?;
                }
                Ok((12 + ea_cycles(mode, reg, Size::Word, false), false, false))
            }
            OpKind::Lea => {
                let addr = self.resolve_control_ea(bus, mode, reg)?;
                self.a[rx] = addr;
                self.advance_prefetch(bus)?;
                Ok((lea_cycles(mode, reg), false, false))
            }
            OpKind::Pea => {
                let addr = self.resolve_control_ea(bus, mode, reg)?;
                if !A::IS_68030 {
                    let abs_mode = mode == 7 && (reg == 0 || reg == 1);
                    if !abs_mode {
                        self.advance_prefetch(bus)?;
                    }
                    let sp = self.a[7].wrapping_sub(4);
                    self.a[7] = sp;
                    self.write_data32(bus, sp, addr)?;
                    if abs_mode {
                        self.advance_prefetch(bus)?;
                    }
                } else {
                    self.push32(bus, addr)?;
                    self.advance_prefetch(bus)?;
                }
                Ok((lea_cycles(mode, reg) + 8, false, false))
            }
            OpKind::MovemToMem => self.exec_movem_to_mem(bus, op, mode, reg),
            OpKind::MovemToReg => self.exec_movem_to_reg(bus, op, mode, reg),
            OpKind::MulLong => self.exec_mul_long(bus, mode, reg),
            OpKind::DivLong => self.exec_div_long(bus, mode, reg, inst_pc),
            OpKind::Chk => {
                let is_long = A::IS_68030 && ((op >> 6) & 7) == 4;
                let size = if is_long { Size::Long } else { Size::Word };
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let raw_bound = self.read_ea_checked(bus, ea, size, inst_pc, 0, mode, reg)?;
                let (dn, bound) = if is_long {
                    (self.d[rx] as i32, raw_bound as i32)
                } else {
                    (i32::from(self.d[rx] as i16), i32::from(raw_bound as i16))
                };
                let x = self.sr & sr::X;
                let ea_c = ea_cycles(mode, reg, size, false);
                let sub_ovf = if is_long {
                    dn.overflowing_sub(bound).1
                } else {
                    (dn as i16).overflowing_sub(bound as i16).1
                };
                if dn < 0 {
                    self.set_ccr(x | sr::N);
                    let base = if dn > bound || sub_ovf { 38 } else { 40 };
                    let c = self.take_format2_exception(
                        bus,
                        vectors::CHK,
                        self.pc.wrapping_add(2),
                        inst_pc,
                        base + ea_c,
                    );
                    Ok((c, true, false))
                } else if dn > bound {
                    let z = if dn == 0 { sr::Z } else { 0 };
                    self.set_ccr(x | z);
                    let c = self.take_format2_exception(
                        bus,
                        vectors::CHK,
                        self.pc.wrapping_add(2),
                        inst_pc,
                        38 + ea_c,
                    );
                    Ok((c, true, false))
                } else {
                    let z = if dn == 0 { sr::Z } else { 0 };
                    self.set_ccr(x | z);
                    self.advance_prefetch(bus)?;
                    Ok((10 + ea_c, false, false))
                }
            }
            OpKind::Trap => {
                let vec = vectors::TRAP_BASE + ((op & 0x000F) as u8);
                let c = self.take_exception(bus, vec, self.pc.wrapping_add(2), None, 34);
                Ok((c, true, false))
            }
            OpKind::Trapv => {
                if (self.sr & sr::V) != 0 {
                    let c = self.take_format2_exception(
                        bus,
                        vectors::TRAPV,
                        self.pc.wrapping_add(2),
                        inst_pc,
                        34,
                    );
                    Ok((c, true, false))
                } else {
                    self.advance_prefetch(bus)?;
                    Ok((4, false, false))
                }
            }
            OpKind::Link => {
                let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                let sp = self.a[7].wrapping_sub(4);
                // On MC68000, LINK A7 pushes the original (pre-decrement) A7 and writes high word first.
                // On MC68020/MC68030, LINK A7 pushes the decremented A7 value.
                let pushed = if A::IS_68030 {
                    self.a[7] = sp;
                    self.a[ry]
                } else {
                    let orig = self.a[ry];
                    self.a[7] = sp;
                    orig
                };
                self.write_data32(bus, sp, pushed)?;
                self.a[ry] = sp;
                self.a[7] = sp.wrapping_add(disp);
                self.advance_prefetch(bus)?;
                Ok((16, false, false))
            }
            OpKind::LinkLong => {
                let hi = self.fetch_ext_word(bus)?;
                let lo = self.fetch_ext_word(bus)?;
                let disp = (u32::from(hi) << 16) | u32::from(lo);
                let sp = self.a[7].wrapping_sub(4);
                self.a[7] = sp;
                let pushed = self.a[ry];
                self.write_data32_predec(bus, sp, pushed)?;
                self.a[ry] = sp;
                self.a[7] = sp.wrapping_add(disp);
                self.advance_prefetch(bus)?;
                Ok((20, false, false))
            }
            OpKind::Unlk => {
                let sp = self.a[ry];
                let restored = self
                    .read_data32(bus, sp)
                    .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(4), 4))?;
                self.a[7] = sp.wrapping_add(4);
                self.a[ry] = restored;
                self.advance_prefetch(bus)?;
                Ok((12, false, false))
            }
            OpKind::MoveToUsp => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
                self.usp = self.a[ry];
                self.advance_prefetch(bus)?;
                Ok((4, false, false))
            }
            OpKind::MoveFromUsp => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
                self.a[ry] = self.usp;
                self.advance_prefetch(bus)?;
                Ok((4, false, false))
            }
            OpKind::Movec => self.exec_movec(bus, op, inst_pc),
            OpKind::Reset => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
                bus.on_reset();
                self.advance_prefetch(bus)?;
                Ok((132, false, false))
            }
            OpKind::Nop => {
                self.advance_prefetch(bus)?;
                Ok((4, false, false))
            }
            OpKind::Stop => {
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
                let imm = self.fetch_ext_word(bus)?;
                self.set_sr(imm);
                self.stopped = true;
                self.advance_prefetch(bus)?;
                Ok((4, false, false))
            }
            OpKind::Rte => self.exec_rte(bus, inst_pc),
            OpKind::Rtd => {
                let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                let new_pc = self.pop32(bus)?;
                self.a[7] = self.a[7].wrapping_add(disp);
                self.pc = new_pc;
                self.refill_prefetch(bus, false)?;
                Ok((16, false, true))
            }
            OpKind::Rts => {
                let new_pc = self.pop32(bus)?;
                self.pc = new_pc;
                self.refill_prefetch(bus, false)
                    .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(2), 12))?;
                Ok((16, false, true))
            }
            OpKind::Rtr => {
                let new_ccr = self.pop16(bus)?;
                let new_pc = self.pop32(bus)?;
                self.set_ccr(new_ccr);
                self.pc = new_pc;
                self.refill_prefetch(bus, false)
                    .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(2), 16))?;
                Ok((20, false, true))
            }
            OpKind::Jmp => {
                let (target, ret_pc) = self.resolve_jump_ea(bus, mode, reg)?;
                self.pc = target;
                self.refill_prefetch(bus, false)
                    .map_err(|f| f.with_addr_ctx(ret_pc, jmp_cycles(mode, reg) - 4))?;
                Ok((jmp_cycles(mode, reg), false, true))
            }
            OpKind::Jsr => {
                let (target, ret_pc) = self.resolve_jump_ea(bus, mode, reg)?;
                // Fetch first word at target (checking odd PC) before pushing ret_pc.
                let first_word = self
                    .read_prog16(bus, target)
                    .map_err(|f| f.with_addr_ctx(ret_pc, jmp_cycles(mode, reg) - 4))?;
                // Real MC68000 pushes JSR return address high word first at SP-4, then low at SP-2.
                let sp = self.a[7].wrapping_sub(4);
                self.a[7] = sp;
                self.write_data32(bus, sp, ret_pc)?;
                let second_word = self.read_prog16(bus, target.wrapping_add(2))?;
                self.pc = target;
                self.ird = first_word;
                self.irc = second_word;
                Ok((jmp_cycles(mode, reg) + 8, false, true))
            }

            // ---- Group 5: ADDQ / SUBQ / Scc / DBcc / TRAPcc ----
            OpKind::Addq | OpKind::Subq => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let imm = if rx == 0 { 8u32 } else { rx as u32 };
                let is_sub = kind == OpKind::Subq;
                if mode == 1 {
                    self.a[ry] = if is_sub {
                        self.a[ry].wrapping_sub(imm)
                    } else {
                        self.a[ry].wrapping_add(imm)
                    };
                    self.advance_prefetch(bus)?;
                    Ok((8, false, false))
                } else {
                    let ea = self.resolve_ea(bus, mode, reg, size)?;
                    let dst = self.read_ea_checked(bus, ea, size, inst_pc, 0, mode, reg)?;
                    let r = if is_sub {
                        alu::sub(dst, imm, size)
                    } else {
                        alu::add(dst, imm, size)
                    };
                    self.set_ccr(r.ccr);
                    if !A::IS_68030 && matches!(ea, ResolvedEa::Memory { .. }) {
                        self.advance_prefetch(bus)?;
                        self.write_ea_rmw_68000(bus, ea, size, r.value)?;
                    } else {
                        self.write_ea(bus, ea, size, r.value)?;
                        self.advance_prefetch(bus)?;
                    }
                    let cycles = match (ea, size) {
                        (ResolvedEa::DataReg(_), Size::Long) => 8,
                        (ResolvedEa::DataReg(_), _) => 4,
                        (_, Size::Long) => 12 + ea_cycles(mode, reg, size, false),
                        _ => 8 + ea_cycles(mode, reg, size, false),
                    };
                    Ok((cycles, false, false))
                }
            }
            OpKind::Scc => {
                let cond = Condition::from_bits(op >> 8).eval(self.sr);
                let ea = self.resolve_ea(bus, mode, reg, Size::Byte)?;
                if A::DUMMY_READ_ON_CLR_AND_MOVE_SR && matches!(ea, ResolvedEa::Memory { .. }) {
                    let _ = self.read_ea(bus, ea, Size::Byte)?;
                }
                let val = if cond { 0xFF } else { 0x00 };
                if !A::IS_68030 && matches!(ea, ResolvedEa::Memory { .. }) {
                    self.advance_prefetch(bus)?;
                    self.write_ea(bus, ea, Size::Byte, val)?;
                } else {
                    self.write_ea(bus, ea, Size::Byte, val)?;
                    self.advance_prefetch(bus)?;
                }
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
                Ok((cycles, false, false))
            }
            OpKind::Dbcc => {
                let cond = Condition::from_bits(op >> 8).eval(self.sr);
                if cond {
                    let _ = self.fetch_ext_word(bus)?;
                    self.advance_prefetch(bus)?;
                    Ok((12, false, false))
                } else {
                    let base = self.pc.wrapping_add(2);
                    let disp = (self.irc as i16) as i32 as u32;
                    let target = base.wrapping_add(disp);
                    let next = (self.d[ry] as u16).wrapping_sub(1);
                    if !A::IS_68030 {
                        // MC68000 speculatively fetches target word before committing Dn - 1.
                        let first_word = self
                            .read_prog16(bus, target)
                            .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(4), 6))?;
                        self.write_d(ry, Size::Word, u32::from(next));
                        if next != 0xFFFF {
                            let second_word = self.read_prog16(bus, target.wrapping_add(2))?;
                            self.pc = target;
                            self.ird = first_word;
                            self.irc = second_word;
                            Ok((10, false, true))
                        } else {
                            let _ = self.fetch_ext_word(bus)?;
                            self.advance_prefetch(bus)?;
                            Ok((14, false, false))
                        }
                    } else {
                        self.write_d(ry, Size::Word, u32::from(next));
                        if next != 0xFFFF {
                            self.pc = target;
                            self.refill_prefetch(bus, false)?;
                            Ok((10, false, true))
                        } else {
                            let _ = self.fetch_ext_word(bus)?;
                            self.advance_prefetch(bus)?;
                            Ok((14, false, false))
                        }
                    }
                }
            }
            OpKind::Trapcc => {
                if reg == 2 {
                    let _ = self.fetch_ext_word(bus)?;
                } else if reg == 3 {
                    let _ = self.fetch_ext_word(bus)?;
                    let _ = self.fetch_ext_word(bus)?;
                }
                if Condition::from_bits(op >> 8).eval(self.sr) {
                    let c = self.take_format2_exception(
                        bus,
                        vectors::TRAPV,
                        self.pc.wrapping_add(2),
                        inst_pc,
                        34,
                    );
                    Ok((c, true, false))
                } else {
                    self.advance_prefetch(bus)?;
                    Ok((4, false, false))
                }
            }

            // ---- Group 6: BRA / BSR / Bcc (.S / .W / MC68030 .L) ----
            OpKind::Bra | OpKind::Bsr | OpKind::Bcc => {
                let disp8_raw = (op & 0x00FF) as u8;
                let disp8 = disp8_raw as i8;
                let taken = match kind {
                    OpKind::Bra | OpKind::Bsr => true,
                    _ => Condition::from_bits(op >> 8).eval(self.sr),
                };
                if A::IS_68030 && disp8_raw == 0xFF {
                    let base = inst_pc.wrapping_add(2);
                    let hi = self.fetch_ext_word(bus)?;
                    let lo = self.fetch_ext_word(bus)?;
                    let disp32 = (u32::from(hi) << 16) | u32::from(lo);
                    if taken {
                        if kind == OpKind::Bsr {
                            self.push32(bus, inst_pc.wrapping_add(6))?;
                        }
                        self.pc = base.wrapping_add(disp32);
                        self.refill_prefetch(bus, false)?;
                        let cycles = if kind == OpKind::Bsr { 18 } else { 10 };
                        return Ok((cycles, false, true));
                    }
                    self.advance_prefetch(bus)?;
                    return Ok((12, false, false));
                }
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
                    self.refill_prefetch(bus, false)
                        .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(2), 6))?;
                    let cycles = if kind == OpKind::Bsr { 18 } else { 10 };
                    Ok((cycles, false, true))
                } else if disp8 == 0 {
                    let _ = self.fetch_ext_word(bus)?;
                    self.advance_prefetch(bus)?;
                    Ok((12, false, false))
                } else {
                    self.advance_prefetch(bus)?;
                    Ok((8, false, false))
                }
            }

            // ---- Group 7: MOVEQ ----
            OpKind::Moveq => {
                let val = i32::from((op & 0x00FF) as i8) as u32;
                self.d[rx] = val;
                let ccr = alu::nz_flags(val, Size::Long, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                Ok((4, false, false))
            }

            // ---- Group 8 / C: MULU / MULS / DIVU / DIVS ----
            OpKind::Mulu | OpKind::Muls => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                let src = self.read_ea_checked(bus, ea, Size::Word, inst_pc, 0, mode, reg)? as u16;
                let (prod, ccr, base_cycles) = if kind == OpKind::Mulu {
                    alu::mulu(self.d[rx], src, self.sr)
                } else {
                    alu::muls(self.d[rx], src, self.sr)
                };
                self.d[rx] = prod;
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                Ok((
                    base_cycles + ea_cycles(mode, reg, Size::Word, false),
                    false,
                    false,
                ))
            }
            OpKind::Divu | OpKind::Divs => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                let divisor =
                    self.read_ea_checked(bus, ea, Size::Word, inst_pc, 0, mode, reg)? as u16;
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
                        Ok((cycles + ea_c, false, false))
                    }
                    DivResult::Overflow { ccr, cycles } => {
                        self.set_ccr(ccr);
                        self.advance_prefetch(bus)?;
                        Ok((cycles + ea_c, false, false))
                    }
                    DivResult::ZeroDivide { ccr } => {
                        self.set_ccr(ccr);
                        let c = self.take_format2_exception(
                            bus,
                            vectors::ZERO_DIVIDE,
                            self.pc.wrapping_add(2),
                            inst_pc,
                            38 + ea_c,
                        );
                        Ok((c, true, false))
                    }
                }
            }

            // ---- Group 8 / C: ABCD / SBCD / PACK / UNPK ----
            OpKind::Abcd | OpKind::Sbcd => {
                let is_mem = (op & 0x0008) != 0;
                let is_abcd = kind == OpKind::Abcd;
                let cycles = if is_mem {
                    let src_addr = self.a[ry].wrapping_sub(stack_aligned_step(ry, Size::Byte));
                    self.a[ry] = src_addr;
                    let src = self.read_data8(bus, src_addr)?;
                    let dst_addr = self.a[rx].wrapping_sub(stack_aligned_step(rx, Size::Byte));
                    self.a[rx] = dst_addr;
                    let dst = self.read_data8(bus, dst_addr)?;
                    let r = if is_abcd {
                        alu::abcd(dst, src, self.sr)
                    } else {
                        alu::sbcd(dst, src, self.sr)
                    };
                    self.set_ccr(r.ccr);
                    if !A::IS_68030 {
                        self.advance_prefetch(bus)?;
                        self.write_data8(bus, dst_addr, r.value as u8)?;
                    } else {
                        self.write_data8(bus, dst_addr, r.value as u8)?;
                        self.advance_prefetch(bus)?;
                    }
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
                    self.advance_prefetch(bus)?;
                    6
                };
                Ok((cycles, false, false))
            }
            OpKind::Pack => {
                let adj = self.fetch_ext_word(bus)?;
                let is_mem = (op & 0x0008) != 0;
                let cycles = if is_mem {
                    // Per MC68020 UM p. 4-150, source -(Ay) is a contiguous 16-bit word (always
                    // decrements Ay by 2, including when Ay == A7); dest -(Ax) is a 1-byte operand.
                    let src_addr = self.a[ry].wrapping_sub(2);
                    self.a[ry] = src_addr;
                    let src_word = self.read_data16(bus, src_addr)?;
                    let packed = alu::pack_bcd(src_word, adj);
                    let dst_addr = self.a[rx].wrapping_sub(stack_aligned_step(rx, Size::Byte));
                    self.a[rx] = dst_addr;
                    self.write_data8(bus, dst_addr, packed)?;
                    14
                } else {
                    let packed = alu::pack_bcd(self.d[ry] as u16, adj);
                    self.write_d(rx, Size::Byte, u32::from(packed));
                    6
                };
                self.advance_prefetch(bus)?;
                Ok((cycles, false, false))
            }
            OpKind::Unpk => {
                let adj = self.fetch_ext_word(bus)?;
                let is_mem = (op & 0x0008) != 0;
                let cycles = if is_mem {
                    // Per MC68020 UM p. 4-194, source -(Ay) is a 1-byte operand; dest -(Ax) is a
                    // contiguous 16-bit word (always decrements Ax by 2, including when Ax == A7).
                    let src_addr = self.a[ry].wrapping_sub(stack_aligned_step(ry, Size::Byte));
                    self.a[ry] = src_addr;
                    let src = self.read_data8(bus, src_addr)?;
                    let unpacked = alu::unpk_bcd(src, adj);
                    let dst_addr = self.a[rx].wrapping_sub(2);
                    self.a[rx] = dst_addr;
                    self.write_data16(bus, dst_addr, unpacked)?;
                    14
                } else {
                    let unpacked = alu::unpk_bcd(self.d[ry] as u8, adj);
                    self.write_d(rx, Size::Word, u32::from(unpacked));
                    8
                };
                self.advance_prefetch(bus)?;
                Ok((cycles, false, false))
            }

            // ---- Group C: EXG ----
            OpKind::Exg => {
                match (op >> 3) & 0x1F {
                    0x08 => self.d.swap(rx, ry),
                    0x09 => self.a.swap(rx, ry),
                    _ => core::mem::swap(&mut self.d[rx], &mut self.a[ry]),
                }
                self.advance_prefetch(bus)?;
                Ok((6, false, false))
            }

            // ---- Groups 8, 9, B, C, D: OR / AND / EOR / ADD / SUB / CMP ----
            OpKind::Or | OpKind::And | OpKind::Add | OpKind::Sub => {
                let opmode = (op >> 6) & 7;
                let to_mem = opmode >= 4;
                let size = Size::from_bits(opmode & 3).unwrap_or(Size::Word);
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let ea_val = self.read_ea_checked(bus, ea, size, inst_pc, 0, mode, reg)?;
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
                    if !A::IS_68030 {
                        self.advance_prefetch(bus)?;
                        self.write_ea_rmw_68000(bus, ea, size, res)?;
                    } else {
                        self.write_ea(bus, ea, size, res)?;
                        self.advance_prefetch(bus)?;
                    }
                } else {
                    self.write_d(rx, size, res);
                    self.advance_prefetch(bus)?;
                }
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
                Ok((cycles, false, false))
            }
            OpKind::Eor => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let dst = self.read_ea_checked(bus, ea, size, inst_pc, 0, mode, reg)?;
                let src = self.d[rx] & size.mask();
                let res = (dst ^ src) & size.mask();
                let ccr = alu::nz_flags(res, size, self.sr);
                self.set_ccr(ccr);
                if !A::IS_68030 && matches!(ea, ResolvedEa::Memory { .. }) {
                    self.advance_prefetch(bus)?;
                    self.write_ea_rmw_68000(bus, ea, size, res)?;
                } else {
                    self.write_ea(bus, ea, size, res)?;
                    self.advance_prefetch(bus)?;
                }
                let cycles = match (ea, size) {
                    (ResolvedEa::DataReg(_), Size::Long) => 8,
                    (ResolvedEa::DataReg(_), _) => 4,
                    (_, Size::Long) => 12 + ea_cycles(mode, reg, size, false),
                    _ => 8 + ea_cycles(mode, reg, size, false),
                };
                Ok((cycles, false, false))
            }
            OpKind::Cmp => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let src = self.read_ea_checked(bus, ea, size, inst_pc, 0, mode, reg)?;
                let ccr = alu::cmp(self.d[rx], src, size, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                let base = if size == Size::Long { 6 } else { 4 };
                Ok((base + ea_cycles(mode, reg, size, false), false, false))
            }
            OpKind::Adda | OpKind::Suba | OpKind::Cmpa => {
                let size = if (op & 0x0100) == 0 {
                    Size::Word
                } else {
                    Size::Long
                };
                let ea = self.resolve_ea(bus, mode, reg, size)?;
                let raw = self.read_ea_checked(bus, ea, size, inst_pc, 0, mode, reg)?;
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
                Ok((cycles, false, false))
            }
            OpKind::Addx | OpKind::Subx => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let is_mem = (op & 0x0008) != 0;
                let is_add = kind == OpKind::Addx;
                let cycles = if is_mem {
                    if !A::IS_68030 && size == Size::Long {
                        // MC68000 ADDX.L/SUBX.L -(Ay), -(Ax) reads low words first (at An-2)
                        // and leaves An unchanged if the initial low-word read faults.
                        let src_lo_addr = self.a[ry].wrapping_sub(2);
                        let src_lo = self
                            .read_data16(bus, src_lo_addr)
                            .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(4), 6))?;
                        let src_hi_addr = src_lo_addr.wrapping_sub(2);
                        let src_hi = self.read_data16(bus, src_hi_addr)?;
                        self.a[ry] = src_hi_addr;
                        let src = (u32::from(src_hi) << 16) | u32::from(src_lo);

                        let dst_lo_addr = self.a[rx].wrapping_sub(2);
                        let dst_lo = self
                            .read_data16(bus, dst_lo_addr)
                            .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(4), 14))?;
                        let dst_hi_addr = dst_lo_addr.wrapping_sub(2);
                        let dst_hi = self.read_data16(bus, dst_hi_addr)?;
                        self.a[rx] = dst_hi_addr;
                        let dst = (u32::from(dst_hi) << 16) | u32::from(dst_lo);

                        let r = if is_add {
                            alu::addx(dst, src, Size::Long, self.sr)
                        } else {
                            alu::subx(dst, src, Size::Long, self.sr)
                        };
                        self.set_ccr(r.ccr);
                        // MC68000 ADDX.L/SUBX.L writes low word, prefetches next word, then writes high word.
                        self.write_data16(bus, dst_hi_addr.wrapping_add(2), r.value as u16)?;
                        self.advance_prefetch(bus)?;
                        self.write_data16(bus, dst_hi_addr, (r.value >> 16) as u16)?;
                        return Ok((30, false, false));
                    } else {
                        let src_ea = self.resolve_ea(bus, 4, ry as u16, size)?;
                        let src = self
                            .read_ea(bus, src_ea, size)
                            .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(4), 6))?;
                        let dst_ea = self.resolve_ea(bus, 4, rx as u16, size)?;
                        let dst = self
                            .read_ea(bus, dst_ea, size)
                            .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(4), 10))?;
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
                Ok((cycles, false, false))
            }
            OpKind::Cmpm => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let (src, dst) = if !A::IS_68030 && size == Size::Long {
                    // MC68000 CMPM.L increments Ay/Ax by +2 per word read (even on fault).
                    let src_hi_addr = self.a[ry];
                    self.a[ry] = src_hi_addr.wrapping_add(2);
                    let src_hi = self
                        .read_data16(bus, src_hi_addr)
                        .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(4), 4))?;
                    let src_lo_addr = self.a[ry];
                    self.a[ry] = src_lo_addr.wrapping_add(2);
                    let src_lo = self.read_data16(bus, src_lo_addr)?;

                    let dst_hi_addr = self.a[rx];
                    let dst_hi = self
                        .read_data16(bus, dst_hi_addr)
                        .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(4), 12))?;
                    let dst_lo = self.read_data16(bus, dst_hi_addr.wrapping_add(2))?;
                    self.a[rx] = dst_hi_addr.wrapping_add(4);

                    (
                        (u32::from(src_hi) << 16) | u32::from(src_lo),
                        (u32::from(dst_hi) << 16) | u32::from(dst_lo),
                    )
                } else {
                    let src_ea = self.resolve_ea(bus, 3, ry as u16, size)?;
                    let src = self
                        .read_ea(bus, src_ea, size)
                        .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(4), 4))?;
                    let dst_ea = self.resolve_ea(bus, 3, rx as u16, size)?;
                    let dst = self
                        .read_ea(bus, dst_ea, size)
                        .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(4), 8))?;
                    (src, dst)
                };
                let ccr = alu::cmp(dst, src, size, self.sr);
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                let cycles = if size == Size::Long { 20 } else { 12 };
                Ok((cycles, false, false))
            }

            // ---- Group E: Shifts, Rotates & MC68020/MC68030 Bitfields ----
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
                Ok((base + 2 * count, false, false))
            }
            OpKind::ShiftMem => {
                let left = (op & 0x0100) != 0;
                let kind_bits = ShiftKind::from_bits(op >> 9);
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                let val = self.read_ea_checked(bus, ea, Size::Word, inst_pc, 0, mode, reg)?;
                let r = alu::shift_rotate(kind_bits, left, val, Size::Word, 1, self.sr);
                self.set_ccr(r.ccr);
                if !A::IS_68030 && matches!(ea, ResolvedEa::Memory { .. }) {
                    self.advance_prefetch(bus)?;
                    self.write_ea(bus, ea, Size::Word, r.value)?;
                } else {
                    self.write_ea(bus, ea, Size::Word, r.value)?;
                    self.advance_prefetch(bus)?;
                }
                Ok((8 + ea_cycles(mode, reg, Size::Word, false), false, false))
            }
            OpKind::Bitfield => self.exec_bitfield(bus, op, mode, reg),

            // ---- Group F (MC68030): On-Chip PMMU (CpID 0) & MC68881/68882 FPU (CpID 1) ----
            OpKind::Pmmu => self.exec_pmmu(bus, op, inst_pc),
            OpKind::Fpu => self.exec_fpu(bus, op, inst_pc),
        }
    }

    #[inline]
    fn fetch_immediate<B: BusM68k>(&mut self, bus: &mut B, size: Size) -> Result<u32, CpuFault> {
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

    /// Execute `RTE` (MC68000 6-byte frame, or MC68030 Format 0/1/2/4/6/9/A/B frames).
    fn exec_rte<B: BusM68k>(
        &mut self,
        bus: &mut B,
        inst_pc: u32,
    ) -> Result<(u32, bool, bool), CpuFault> {
        if !self.in_supervisor() {
            let c = self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
            return Ok((c, true, false));
        }
        if !A::IS_68030 {
            let new_sr = self.pop16(bus)?;
            let new_pc = self.pop32(bus)?;
            self.set_sr(new_sr);
            self.pc = new_pc;
            self.refill_prefetch(bus, false)
                .map_err(|f| f.with_addr_ctx(inst_pc.wrapping_add(2), 16))?;
            return Ok((20, false, true));
        }

        // MC68020/MC68030 RTE: valid formats are strictly $0, $1 (throwaway -> loop), $2, $9, $A, $B.
        // Formats $4/$6 (68040/nonexistent) and all others trap to Vector 14 (Format Error).
        const MAX_THROWAWAY_CHAIN: usize = 64;
        let orig_sr = self.sr;
        let orig_usp = self.usp();
        let orig_ssp = self.ssp();
        let orig_msp = self.msp();
        let orig_a7 = self.a[7];

        for _ in 0..=MAX_THROWAWAY_CHAIN {
            let sp = self.a[7];
            let new_sr = self.read_data16(bus, sp)?;
            let new_pc = self.read_data32(bus, sp.wrapping_add(2))?;
            let fmt_vec = self.read_data16(bus, sp.wrapping_add(6))?;
            let format = (fmt_vec >> 12) & 0xF;
            let frame_bytes: u32 = match format {
                0 | 1 => 8,
                2 => 12,
                9 => 20,
                0xA => 32,
                0xB => 92,
                _ => {
                    let c = self.take_exception(bus, vectors::FORMAT_ERROR, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
            };
            self.a[7] = sp.wrapping_add(frame_bytes);
            self.sync_stack_pointers();
            self.set_sr(new_sr);
            if format == 1 {
                // Throwaway frame popped; SR restored (switching ISP/MSP if M changed); repeat RTE.
                continue;
            }
            self.pc = new_pc;
            self.refill_prefetch(bus, false)?;
            return Ok((20, false, true));
        }

        // Guard against malformed infinite Format $1 loops without corrupting pre-fault state.
        self.sr = orig_sr;
        self.usp = orig_usp;
        self.ssp = orig_ssp;
        self.msp = orig_msp;
        self.a[7] = orig_a7;
        let c = self.take_exception(bus, vectors::FORMAT_ERROR, inst_pc, None, 34);
        Ok((c, true, false))
    }

    /// Execute `MOVEC Rc, Rn` (`0x4E7A`) or `MOVEC Rn, Rc` (`0x4E7B`).
    fn exec_movec<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
        inst_pc: u32,
    ) -> Result<(u32, bool, bool), CpuFault> {
        if !self.in_supervisor() {
            let c = self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
            return Ok((c, true, false));
        }
        let ext = self.fetch_ext_word(bus)?;
        let is_a = (ext & 0x8000) != 0;
        let rn = ((ext >> 12) & 7) as usize;
        let rc = ext & 0x0FFF;
        let to_ctrl = (op & 1) != 0;

        if to_ctrl {
            let val = if is_a { self.a[rn] } else { self.d[rn] };
            match rc {
                0x000 => self.sfc = (val & 7) as u8,
                0x001 => self.dfc = (val & 7) as u8,
                0x002 => self.write_cacr(bus, val),
                0x800 => self.set_usp(val),
                0x801 => self.vbr = val,
                0x802 => self.caar = val,
                0x803 => self.set_msp(val),
                0x804 => self.set_isp(val),
                _ => {
                    let c =
                        self.take_exception(bus, vectors::ILLEGAL_INSTRUCTION, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
            }
        } else {
            let val = match rc {
                0x000 => u32::from(self.sfc & 7),
                0x001 => u32::from(self.dfc & 7),
                0x002 => self.cacr,
                0x800 => self.usp(),
                0x801 => self.vbr,
                0x802 => self.caar,
                0x803 => self.msp(),
                0x804 => self.isp(),
                _ => {
                    let c =
                        self.take_exception(bus, vectors::ILLEGAL_INSTRUCTION, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
            };
            if is_a {
                self.a[rn] = val;
            } else {
                self.d[rn] = val;
            }
        }

        self.advance_prefetch(bus)?;
        Ok((12, false, false))
    }

    /// Execute privileged `MOVES.<size> Rn, <ea>` / `MOVES.<size> <ea>, Rn` using `DFC`/`SFC`.
    fn exec_moves<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
        mode: u16,
        reg: u16,
        inst_pc: u32,
    ) -> Result<(u32, bool, bool), CpuFault> {
        if !self.in_supervisor() {
            let c = self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
            return Ok((c, true, false));
        }
        let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
        let ext = self.fetch_ext_word(bus)?;
        let is_a = (ext & 0x8000) != 0;
        let rn = ((ext >> 12) & 7) as usize;
        let to_mem = (ext & 0x0800) != 0;

        let ea = self.resolve_ea(bus, mode, reg, size)?;
        let addr = match ea {
            ResolvedEa::Memory { addr, .. } => addr,
            _ => 0,
        };

        if to_mem {
            let fc_code = self.dfc & 7;
            let val = if is_a { self.a[rn] } else { self.d[rn] };
            match size {
                Size::Byte => self.write_fc_data8(bus, fc_code, addr, val as u8)?,
                Size::Word => {
                    self.write_fc_data8(bus, fc_code, addr, (val >> 8) as u8)?;
                    self.write_fc_data8(bus, fc_code, addr.wrapping_add(1), val as u8)?;
                }
                Size::Long => {
                    self.write_fc_data8(bus, fc_code, addr, (val >> 24) as u8)?;
                    self.write_fc_data8(bus, fc_code, addr.wrapping_add(1), (val >> 16) as u8)?;
                    self.write_fc_data8(bus, fc_code, addr.wrapping_add(2), (val >> 8) as u8)?;
                    self.write_fc_data8(bus, fc_code, addr.wrapping_add(3), val as u8)?;
                }
            }
        } else {
            let fc_code = self.sfc & 7;
            let val = match size {
                Size::Byte => u32::from(self.read_fc_data8(bus, fc_code, addr)?),
                Size::Word => {
                    let b0 = self.read_fc_data8(bus, fc_code, addr)?;
                    let b1 = self.read_fc_data8(bus, fc_code, addr.wrapping_add(1))?;
                    u32::from(u16::from_be_bytes([b0, b1]))
                }
                Size::Long => {
                    let b0 = self.read_fc_data8(bus, fc_code, addr)?;
                    let b1 = self.read_fc_data8(bus, fc_code, addr.wrapping_add(1))?;
                    let b2 = self.read_fc_data8(bus, fc_code, addr.wrapping_add(2))?;
                    let b3 = self.read_fc_data8(bus, fc_code, addr.wrapping_add(3))?;
                    u32::from_be_bytes([b0, b1, b2, b3])
                }
            };
            if is_a {
                self.a[rn] = match size {
                    Size::Byte => i32::from(val as i8) as u32,
                    Size::Word => i32::from(val as i16) as u32,
                    Size::Long => val,
                };
            } else {
                self.write_d(rn, size, val);
            }
        }

        self.advance_prefetch(bus)?;
        Ok((12 + ea_cycles(mode, reg, size, false), false, false))
    }

    /// Execute `MULU.L` / `MULS.L` (32×32→32 or 32×32→64).
    fn exec_mul_long<B: BusM68k>(
        &mut self,
        bus: &mut B,
        mode: u16,
        reg: u16,
    ) -> Result<(u32, bool, bool), CpuFault> {
        let ext = self.fetch_ext_word(bus)?;
        let dl = ((ext >> 12) & 7) as usize;
        let signed = (ext & 0x0800) != 0;
        let is_64 = (ext & 0x0400) != 0;
        let dh = (ext & 7) as usize;

        let ea = self.resolve_ea(bus, mode, reg, Size::Long)?;
        let src = self.read_ea(bus, ea, Size::Long)?;
        let dst = self.d[dl];

        let (hi, lo, ccr) = if signed {
            alu::muls_l(dst, src, is_64, self.sr)
        } else {
            alu::mulu_l(dst, src, is_64, self.sr)
        };
        // Write Dh first, then Dl so when Dh == Dl the low 32 bits win (MC68020 UM pp. 4-135/4-138).
        if is_64 {
            self.d[dh] = hi;
        }
        self.d[dl] = lo;
        self.set_ccr(ccr);
        self.advance_prefetch(bus)?;
        Ok((28 + ea_cycles(mode, reg, Size::Long, false), false, false))
    }

    /// Execute `DIVU.L` / `DIVS.L` / `DIVUL.L` / `DIVSL.L` (32÷32 or 64÷32).
    fn exec_div_long<B: BusM68k>(
        &mut self,
        bus: &mut B,
        mode: u16,
        reg: u16,
        inst_pc: u32,
    ) -> Result<(u32, bool, bool), CpuFault> {
        let ext = self.fetch_ext_word(bus)?;
        let dq = ((ext >> 12) & 7) as usize;
        let signed = (ext & 0x0800) != 0;
        let size_64 = (ext & 0x0400) != 0;
        let dr = (ext & 7) as usize;

        let ea = self.resolve_ea(bus, mode, reg, Size::Long)?;
        let divisor = self.read_ea(bus, ea, Size::Long)?;
        let ea_c = ea_cycles(mode, reg, Size::Long, false);

        let result = if signed {
            let dividend = if size_64 {
                ((i64::from(self.d[dr] as i32)) << 32) | i64::from(self.d[dq])
            } else {
                i64::from(self.d[dq] as i32)
            };
            alu::divs_l(dividend, divisor as i32, self.sr)
        } else {
            let dividend = if size_64 {
                (u64::from(self.d[dr]) << 32) | u64::from(self.d[dq])
            } else {
                u64::from(self.d[dq])
            };
            alu::divu_l(dividend, divisor, self.sr)
        };

        match result {
            DivLongResult::Ok { quot, rem, ccr } => {
                // Write Dr first, then Dq so when Dr == Dq (32/32 -> quotient only), quotient wins.
                if size_64 || dr != dq {
                    self.d[dr] = rem;
                }
                self.d[dq] = quot;
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                Ok((44 + ea_c, false, false))
            }
            DivLongResult::Overflow { ccr } => {
                self.set_ccr(ccr);
                self.advance_prefetch(bus)?;
                Ok((32 + ea_c, false, false))
            }
            DivLongResult::ZeroDivide { ccr } => {
                self.set_ccr(ccr);
                let c = self.take_format2_exception(
                    bus,
                    vectors::ZERO_DIVIDE,
                    self.pc.wrapping_add(2),
                    inst_pc,
                    38 + ea_c,
                );
                Ok((c, true, false))
            }
        }
    }

    /// Execute `CMP2.<size> <ea>, Rn` and `CHK2.<size> <ea>, Rn`.
    fn exec_chk2_cmp2<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
        mode: u16,
        reg: u16,
        inst_pc: u32,
    ) -> Result<(u32, bool, bool), CpuFault> {
        let size = Size::from_bits(op >> 9).unwrap_or(Size::Word);
        let ext = self.fetch_ext_word(bus)?;
        let is_a = (ext & 0x8000) != 0;
        let rn = ((ext >> 12) & 7) as usize;
        let is_chk2 = (ext & 0x0800) != 0;

        let addr = self.resolve_control_ea(bus, mode, reg)?;
        let raw_lo = match size {
            Size::Byte => u32::from(self.read_data8(bus, addr)?),
            Size::Word => u32::from(self.read_data16(bus, addr)?),
            Size::Long => self.read_data32(bus, addr)?,
        };
        let addr_hi = addr.wrapping_add(size.bytes());
        let raw_hi = match size {
            Size::Byte => u32::from(self.read_data8(bus, addr_hi)?),
            Size::Word => u32::from(self.read_data16(bus, addr_hi)?),
            Size::Long => self.read_data32(bus, addr_hi)?,
        };

        let (out_of_bounds, ccr) = if is_a {
            let lo = match size {
                Size::Byte => i32::from(raw_lo as i8) as u32,
                Size::Word => i32::from(raw_lo as i16) as u32,
                Size::Long => raw_lo,
            };
            let hi = match size {
                Size::Byte => i32::from(raw_hi as i8) as u32,
                Size::Word => i32::from(raw_hi as i16) as u32,
                Size::Long => raw_hi,
            };
            alu::cmp2_bounds(self.a[rn], lo, hi, Size::Long, self.sr)
        } else {
            alu::cmp2_bounds(self.d[rn], raw_lo, raw_hi, size, self.sr)
        };
        self.set_ccr(ccr);

        if is_chk2 && out_of_bounds {
            let c = self.take_format2_exception(
                bus,
                vectors::CHK,
                self.pc.wrapping_add(2),
                inst_pc,
                40 + ea_cycles(mode, reg, size, false),
            );
            return Ok((c, true, false));
        }

        self.advance_prefetch(bus)?;
        Ok((18 + ea_cycles(mode, reg, size, false), false, false))
    }

    /// Execute MC68020 `CALLM #arg_count, <ea>` (Type `$00` module call; Illegal Instruction on
    /// MC68000 / MC68030 where `A::HAS_CALLM_RTM == false`).
    fn exec_callm<B: BusM68k>(
        &mut self,
        bus: &mut B,
        mode: u16,
        reg: u16,
        inst_pc: u32,
    ) -> Result<(u32, bool, bool), CpuFault> {
        if !A::HAS_CALLM_RTM {
            let c = self.take_exception(bus, vectors::ILLEGAL_INSTRUCTION, inst_pc, None, 34);
            return Ok((c, true, false));
        }

        let ext = self.fetch_ext_word(bus)?;
        let ea = self.resolve_ea(bus, mode, reg, Size::Long)?;
        let ResolvedEa::Memory {
            addr: desc_addr, ..
        } = ea
        else {
            let c = self.take_exception(bus, vectors::ILLEGAL_INSTRUCTION, inst_pc, None, 34);
            return Ok((c, true, false));
        };

        // Upper byte of CALLM argument-count word must be 0 per MC68020 UM.
        if (ext & 0xFF00) != 0 {
            let c = self.take_exception(bus, vectors::FORMAT_ERROR, inst_pc, None, 34);
            return Ok((c, true, false));
        }
        let arg_count = u32::from(ext & 0x00FF);

        // Read Type $00 Module Descriptor:
        // +0x00: [OPT(31..29) | TYPE(28..24) | ACCESS_LEVEL(23..16) | 0(15..0)]
        // +0x04: Module Entry Word Pointer
        // +0x08: Module Data Area Pointer
        let desc0 = self.read_data32(bus, desc_addr)?;
        let opt = (desc0 >> 29) & 7;
        let mod_type = (desc0 >> 24) & 0x1F;
        let access_level = (desc0 >> 16) & 0xFF;
        if opt != 0 || mod_type != 0 {
            let c = self.take_exception(bus, vectors::FORMAT_ERROR, inst_pc, None, 34);
            return Ok((c, true, false));
        }

        let entry_word_ptr = self.read_data32(bus, desc_addr.wrapping_add(4))?;
        let mod_data_ptr = self.read_data32(bus, desc_addr.wrapping_add(8))?;
        let entry_word = self.read_prog16(bus, entry_word_ptr)?;
        let is_a = (entry_word & 0x8000) != 0;
        let reg_idx = ((entry_word >> 12) & 7) as usize;

        let saved_mod_data = if is_a {
            self.a[reg_idx]
        } else {
            self.d[reg_idx]
        };
        let return_pc = self.pc.wrapping_add(2);
        let saved_ccr = u32::from(self.sr & sr::CCR_MASK);

        // Push 20-byte Type $00 Module Stack Frame (MC68020 UM Fig. 9-4):
        // +0: OPT|TYPE|ACCESS|CCR, +4: ARG_COUNT|0, +8: Saved PC, +12: Descriptor Ptr, +16: Mod Data.
        let sp = self.a[7].wrapping_sub(20);
        let hdr = (opt << 29) | (mod_type << 24) | (access_level << 16) | saved_ccr;
        self.write_data32(bus, sp, hdr)?;
        self.write_data32(bus, sp.wrapping_add(4), arg_count << 16)?;
        self.write_data32(bus, sp.wrapping_add(8), return_pc)?;
        self.write_data32(bus, sp.wrapping_add(12), desc_addr)?;
        self.write_data32(bus, sp.wrapping_add(16), saved_mod_data)?;
        self.a[7] = sp;

        if is_a {
            self.a[reg_idx] = mod_data_ptr;
        } else {
            self.d[reg_idx] = mod_data_ptr;
        }
        self.sync_stack_pointers();

        self.pc = entry_word_ptr.wrapping_add(2);
        self.refill_prefetch(bus, false)?;
        Ok((40, false, true))
    }

    /// Execute MC68020 `RTM Rn` (Return from Type `$00` module; Illegal Instruction on
    /// MC68000 / MC68030 where `A::HAS_CALLM_RTM == false`).
    fn exec_rtm<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
        inst_pc: u32,
    ) -> Result<(u32, bool, bool), CpuFault> {
        if !A::HAS_CALLM_RTM {
            let c = self.take_exception(bus, vectors::ILLEGAL_INSTRUCTION, inst_pc, None, 34);
            return Ok((c, true, false));
        }

        let sp = self.a[7];
        let hdr = self.read_data32(bus, sp)?;
        let opt = (hdr >> 29) & 7;
        let mod_type = (hdr >> 24) & 0x1F;
        if opt != 0 || mod_type != 0 {
            let c = self.take_exception(bus, vectors::FORMAT_ERROR, inst_pc, None, 34);
            return Ok((c, true, false));
        }

        let saved_ccr = (hdr as u16) & sr::CCR_MASK;
        let arg_count = u32::from(self.read_data16(bus, sp.wrapping_add(4))? & 0x00FF);
        let saved_pc = self.read_data32(bus, sp.wrapping_add(8))?;
        let saved_mod_data = self.read_data32(bus, sp.wrapping_add(16))?;

        self.a[7] = sp.wrapping_add(20).wrapping_add(arg_count);

        let is_a = (op & 0x0008) != 0;
        let reg_idx = (op & 7) as usize;
        if is_a {
            self.a[reg_idx] = saved_mod_data;
        } else {
            self.d[reg_idx] = saved_mod_data;
        }
        self.sync_stack_pointers();
        self.set_ccr(saved_ccr);

        self.pc = saved_pc;
        self.refill_prefetch(bus, false)?;
        Ok((28, false, true))
    }

    /// Execute `CAS.<size> Dc, Du, <ea>`.
    fn exec_cas<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
        mode: u16,
        reg: u16,
    ) -> Result<(u32, bool, bool), CpuFault> {
        let size = match (op >> 9) & 3 {
            1 => Size::Byte,
            2 => Size::Word,
            _ => Size::Long,
        };
        let ext = self.fetch_ext_word(bus)?;
        let du = ((ext >> 6) & 7) as usize;
        let dc = (ext & 7) as usize;

        let ea = self.resolve_ea(bus, mode, reg, size)?;
        let mem_val = self.read_ea(bus, ea, size)?;
        let ccr = alu::cmp(mem_val, self.d[dc], size, self.sr);
        self.set_ccr(ccr);

        if (ccr & sr::Z) != 0 {
            self.write_ea(bus, ea, size, self.d[du])?;
        } else {
            self.write_d(dc, size, mem_val);
        }

        self.advance_prefetch(bus)?;
        Ok((16 + ea_cycles(mode, reg, size, false), false, false))
    }

    /// Execute `CAS2.W/L Dc1:Dc2, Du1:Du2, (Rn1):(Rn2)`.
    fn exec_cas2<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
    ) -> Result<(u32, bool, bool), CpuFault> {
        let size = if (op & 0x0200) != 0 {
            Size::Long
        } else {
            Size::Word
        };
        let ext1 = self.fetch_ext_word(bus)?;
        let ext2 = self.fetch_ext_word(bus)?;

        let rn1 = ((ext1 >> 12) & 7) as usize;
        let addr1 = if (ext1 & 0x8000) != 0 {
            self.a[rn1]
        } else {
            self.d[rn1]
        };
        let du1 = ((ext1 >> 6) & 7) as usize;
        let dc1 = (ext1 & 7) as usize;

        let rn2 = ((ext2 >> 12) & 7) as usize;
        let addr2 = if (ext2 & 0x8000) != 0 {
            self.a[rn2]
        } else {
            self.d[rn2]
        };
        let du2 = ((ext2 >> 6) & 7) as usize;
        let dc2 = (ext2 & 7) as usize;

        let v1 = match size {
            Size::Word => u32::from(self.read_data16(bus, addr1)?),
            _ => self.read_data32(bus, addr1)?,
        };
        let v2 = match size {
            Size::Word => u32::from(self.read_data16(bus, addr2)?),
            _ => self.read_data32(bus, addr2)?,
        };

        let ccr1 = alu::cmp(v1, self.d[dc1], size, self.sr);
        if (ccr1 & sr::Z) != 0 {
            let ccr2 = alu::cmp(v2, self.d[dc2], size, self.sr);
            self.set_ccr(ccr2);
            if (ccr2 & sr::Z) != 0 {
                match size {
                    Size::Word => {
                        self.write_data16(bus, addr1, self.d[du1] as u16)?;
                        self.write_data16(bus, addr2, self.d[du2] as u16)?;
                    }
                    _ => {
                        self.write_data32(bus, addr1, self.d[du1])?;
                        self.write_data32(bus, addr2, self.d[du2])?;
                    }
                }
            } else {
                self.write_d(dc1, size, v1);
                self.write_d(dc2, size, v2);
            }
        } else {
            self.set_ccr(ccr1);
            self.write_d(dc1, size, v1);
            self.write_d(dc2, size, v2);
        }

        self.advance_prefetch(bus)?;
        Ok((28, false, false))
    }

    /// Execute all 8 MC68020/MC68030 Bitfield instructions (`BFTST`, `BFEXTU`, `BFCHG`,
    /// `BFEXTS`, `BFCLR`, `BFFFO`, `BFSET`, `BFINS`) for both register and memory operands.
    fn exec_bitfield<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
        mode: u16,
        reg: u16,
    ) -> Result<(u32, bool, bool), CpuFault> {
        let bf_op = (op >> 8) & 7;
        let ext = self.fetch_ext_word(bus)?;
        let dn_reg = ((ext >> 12) & 7) as usize;

        let raw_offset: i32 = if (ext & 0x0800) != 0 {
            self.d[((ext >> 6) & 7) as usize] as i32
        } else {
            i32::from((ext >> 6) & 31)
        };
        let raw_width: u32 = if (ext & 0x0020) != 0 {
            self.d[(ext & 7) as usize] & 31
        } else {
            u32::from(ext & 31)
        };
        let width: u32 = if raw_width == 0 { 32 } else { raw_width };
        let top_mask: u32 = u32::MAX << (32 - width);

        let (ccr_top, cycles) = if mode == 0 {
            // Data register bitfield (wraps modulo 32).
            let ry = (reg & 7) as usize;
            let off = (raw_offset as u32) & 31;
            let rot = self.d[ry].rotate_left(off);
            let field_top = rot & top_mask;

            let ccr_bits = match bf_op {
                0 => field_top, // BFTST
                1 => {
                    // BFEXTU
                    self.d[dn_reg] = field_top >> (32 - width);
                    field_top
                }
                2 => {
                    // BFCHG
                    self.d[ry] = (rot ^ top_mask).rotate_right(off);
                    field_top
                }
                3 => {
                    // BFEXTS
                    self.d[dn_reg] = ((field_top as i32) >> (32 - width)) as u32;
                    field_top
                }
                4 => {
                    // BFCLR
                    self.d[ry] = (rot & !top_mask).rotate_right(off);
                    field_top
                }
                5 => {
                    // BFFFO
                    let idx = if field_top == 0 {
                        width
                    } else {
                        field_top.leading_zeros()
                    };
                    self.d[dn_reg] = raw_offset.wrapping_add(idx as i32) as u32;
                    field_top
                }
                6 => {
                    // BFSET
                    self.d[ry] = (rot | top_mask).rotate_right(off);
                    field_top
                }
                _ => {
                    // BFINS: CCR reflects the INSERTED bitfield.
                    let ins_top = self.d[dn_reg].wrapping_shl(32 - width) & top_mask;
                    self.d[ry] = ((rot & !top_mask) | ins_top).rotate_right(off);
                    ins_top
                }
            };
            (ccr_bits, 10)
        } else {
            // Memory bitfield: signed 32-bit bit offset from MSB (bit 7) of EA byte.
            let ea_addr = self.resolve_control_ea(bus, mode, reg)?;
            let byte_delta = raw_offset >> 3;
            let bit_in_byte = (raw_offset & 7) as u32;
            let start_addr = ea_addr.wrapping_add(byte_delta as u32);
            let num_bytes = (bit_in_byte + width).div_ceil(8);

            let mut buf64 = 0u64;
            for i in 0..num_bytes {
                let b = self.read_data8(bus, start_addr.wrapping_add(i))?;
                buf64 |= u64::from(b) << (56 - i * 8);
            }
            let field_top = (((buf64 << bit_in_byte) >> 32) as u32) & top_mask;
            let mask64 = (u64::from(top_mask) << 32) >> bit_in_byte;

            let (ccr_bits, write_back) = match bf_op {
                0 => (field_top, None), // BFTST
                1 => {
                    self.d[dn_reg] = field_top >> (32 - width);
                    (field_top, None)
                }
                2 => (field_top, Some(buf64 ^ mask64)), // BFCHG
                3 => {
                    self.d[dn_reg] = ((field_top as i32) >> (32 - width)) as u32;
                    (field_top, None)
                }
                4 => (field_top, Some(buf64 & !mask64)), // BFCLR
                5 => {
                    let idx = if field_top == 0 {
                        width
                    } else {
                        field_top.leading_zeros()
                    };
                    self.d[dn_reg] = raw_offset.wrapping_add(idx as i32) as u32;
                    (field_top, None)
                }
                6 => (field_top, Some(buf64 | mask64)), // BFSET
                _ => {
                    let ins_top = self.d[dn_reg].wrapping_shl(32 - width) & top_mask;
                    let new_buf = (buf64 & !mask64) | ((u64::from(ins_top) << 32) >> bit_in_byte);
                    (ins_top, Some(new_buf))
                }
            };

            if let Some(new_buf) = write_back {
                for i in 0..num_bytes {
                    let b = (new_buf >> (56 - i * 8)) as u8;
                    self.write_data8(bus, start_addr.wrapping_add(i), b)?;
                }
            }
            (ccr_bits, 16 + ea_cycles(mode, reg, Size::Long, false))
        };

        // Update N, Z from bitfield; V=0, C=0; preserve X.
        let mut ccr = self.sr & sr::X;
        if (ccr_top & 0x8000_0000) != 0 {
            ccr |= sr::N;
        }
        if ccr_top == 0 {
            ccr |= sr::Z;
        }
        self.set_ccr(ccr);

        self.advance_prefetch(bus)?;
        Ok((cycles, false, false))
    }

    // ========================================================================
    // MC68030 On-Chip PMMU Execution (Line-F CpID 0, 0xF0xx)
    // ========================================================================

    #[inline]
    fn resolve_pmmu_fc(&self, fc_field: u16) -> u8 {
        match fc_field & 0x1F {
            0x00 => self.sfc & 7,
            0x01 => self.dfc & 7,
            v if (v & 0x18) == 0x08 => (self.d[(v & 7) as usize] & 7) as u8,
            v if (v & 0x18) == 0x10 => (v & 7) as u8,
            _ => 0,
        }
    }

    fn exec_pmmu<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
        inst_pc: u32,
    ) -> Result<(u32, bool, bool), CpuFault> {
        if !A::HAS_PMMU {
            let c = self.take_exception(bus, vectors::LINE_F, inst_pc, None, 34);
            return Ok((c, true, false));
        }
        if !self.in_supervisor() {
            let c = self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
            return Ok((c, true, false));
        }

        let cp_type = (op >> 6) & 7;
        let mode = (op >> 3) & 7;
        let reg = op & 7;

        match cp_type {
            // General PMMU: PMOVE, PFLUSH/PFLUSHA, PLOAD, PTEST
            0 => {
                let cmd = self.fetch_ext_word(bus)?;
                let opclass = (cmd >> 13) & 7;
                match opclass {
                    // PMOVE TT0 (preg=2) / TT1 (preg=3)
                    0 => {
                        let preg = (cmd >> 10) & 7;
                        let to_mem = (cmd & 0x0200) != 0;
                        let flush_disable = (cmd & 0x0100) != 0;
                        if preg != 2 && preg != 3 {
                            let c = self.take_exception(bus, vectors::LINE_F, inst_pc, None, 34);
                            return Ok((c, true, false));
                        }
                        let ea = self.resolve_ea(bus, mode, reg, Size::Long)?;
                        if to_mem {
                            let val = if preg == 2 {
                                self.mmu.tt0
                            } else {
                                self.mmu.tt1
                            };
                            self.write_ea(bus, ea, Size::Long, val)?;
                            self.advance_prefetch(bus)?;
                        } else {
                            let val = self.read_ea(bus, ea, Size::Long)?;
                            if preg == 2 {
                                self.mmu.tt0 = val;
                            } else {
                                self.mmu.tt1 = val;
                            }
                            if !flush_disable {
                                self.mmu.flush_all();
                                bus.on_mmu_invalidate();
                            }
                            self.pc = self.pc.wrapping_add(2);
                            self.refill_prefetch(bus, false)?;
                        }
                        Ok((16, false, false))
                    }
                    // PLOAD / PFLUSHA / PFLUSH
                    1 => {
                        let sub = (cmd >> 10) & 7;
                        match sub {
                            // PLOADR (bit 9=1) / PLOADW (bit 9=0)
                            0 => {
                                let is_write = (cmd & 0x0200) == 0;
                                let fc_val = self.resolve_pmmu_fc(cmd);
                                let addr = self.resolve_control_ea(bus, mode, reg)?;
                                self.mmu.pload(bus, addr, fc_val, is_write);
                                self.advance_prefetch(bus)?;
                                Ok((24, false, false))
                            }
                            // PFLUSHA
                            1 => {
                                self.mmu.flush_all();
                                bus.on_mmu_invalidate();
                                self.pc = self.pc.wrapping_add(2);
                                self.refill_prefetch(bus, false)?;
                                Ok((16, false, false))
                            }
                            // PFLUSH fc, #mask
                            4 => {
                                let mask = ((cmd >> 5) & 7) as u8;
                                let fc_val = self.resolve_pmmu_fc(cmd);
                                self.mmu.flush_fc(fc_val, mask);
                                bus.on_mmu_invalidate();
                                self.pc = self.pc.wrapping_add(2);
                                self.refill_prefetch(bus, false)?;
                                Ok((18, false, false))
                            }
                            // PFLUSH fc, #mask, <ea>
                            6 => {
                                let mask = ((cmd >> 5) & 7) as u8;
                                let fc_val = self.resolve_pmmu_fc(cmd);
                                let addr = self.resolve_control_ea(bus, mode, reg)?;
                                self.mmu.flush_fc_addr(fc_val, mask, addr);
                                bus.on_mmu_invalidate();
                                self.pc = self.pc.wrapping_add(2);
                                self.refill_prefetch(bus, false)?;
                                Ok((20, false, false))
                            }
                            _ => {
                                let c =
                                    self.take_exception(bus, vectors::LINE_F, inst_pc, None, 34);
                                Ok((c, true, false))
                            }
                        }
                    }
                    // PMOVE TC (preg=0) / SRP (preg=2) / CRP (preg=3)
                    2 => {
                        let preg = (cmd >> 10) & 7;
                        let to_mem = (cmd & 0x0200) != 0;
                        let flush_disable = (cmd & 0x0100) != 0;
                        match preg {
                            0 => {
                                // TC (32-bit)
                                let ea = self.resolve_ea(bus, mode, reg, Size::Long)?;
                                if to_mem {
                                    self.write_ea(bus, ea, Size::Long, self.mmu.tc)?;
                                    self.advance_prefetch(bus)?;
                                } else {
                                    let val = self.read_ea(bus, ea, Size::Long)?;
                                    if !PmmuState::is_valid_tc(val) {
                                        let c = self.take_format2_exception(
                                            bus,
                                            vectors::MMU_CONFIGURATION_ERROR,
                                            self.pc.wrapping_add(2),
                                            inst_pc,
                                            40,
                                        );
                                        return Ok((c, true, false));
                                    }
                                    self.mmu.tc = val;
                                    if !flush_disable {
                                        self.mmu.flush_all();
                                        bus.on_mmu_invalidate();
                                    }
                                    self.pc = self.pc.wrapping_add(2);
                                    self.refill_prefetch(bus, false)?;
                                }
                                Ok((18, false, false))
                            }
                            2 | 3 => {
                                // SRP (2) or CRP (3): 64-bit (2 big-endian longs).
                                if mode <= 1 || (to_mem && mode == 7 && reg == 4) {
                                    let c = self.take_exception(
                                        bus,
                                        vectors::LINE_F,
                                        inst_pc,
                                        None,
                                        34,
                                    );
                                    return Ok((c, true, false));
                                }
                                if to_mem {
                                    let addr = self.resolve_mem_ea_bytes(bus, mode, reg, 8)?;
                                    let val = if preg == 2 {
                                        self.mmu.srp
                                    } else {
                                        self.mmu.crp
                                    };
                                    self.write_data32(bus, addr, (val >> 32) as u32)?;
                                    self.write_data32(bus, addr.wrapping_add(4), val as u32)?;
                                    self.advance_prefetch(bus)?;
                                } else {
                                    let (hi, lo) = if mode == 7 && reg == 4 {
                                        let w0 = self.fetch_ext_word(bus)?;
                                        let w1 = self.fetch_ext_word(bus)?;
                                        let w2 = self.fetch_ext_word(bus)?;
                                        let w3 = self.fetch_ext_word(bus)?;
                                        (
                                            (u32::from(w0) << 16) | u32::from(w1),
                                            (u32::from(w2) << 16) | u32::from(w3),
                                        )
                                    } else {
                                        let addr = self.resolve_mem_ea_bytes(bus, mode, reg, 8)?;
                                        (
                                            self.read_data32(bus, addr)?,
                                            self.read_data32(bus, addr.wrapping_add(4))?,
                                        )
                                    };
                                    let val = (u64::from(hi) << 32) | u64::from(lo);
                                    if (hi & 3) == 0 {
                                        let c = self.take_format2_exception(
                                            bus,
                                            vectors::MMU_CONFIGURATION_ERROR,
                                            self.pc.wrapping_add(2),
                                            inst_pc,
                                            40,
                                        );
                                        return Ok((c, true, false));
                                    }
                                    if preg == 2 {
                                        self.mmu.srp = val;
                                    } else {
                                        self.mmu.crp = val;
                                    }
                                    if !flush_disable {
                                        self.mmu.flush_all();
                                        bus.on_mmu_invalidate();
                                    }
                                    self.pc = self.pc.wrapping_add(2);
                                    self.refill_prefetch(bus, false)?;
                                }
                                Ok((20, false, false))
                            }
                            _ => {
                                let c =
                                    self.take_exception(bus, vectors::LINE_F, inst_pc, None, 34);
                                Ok((c, true, false))
                            }
                        }
                    }
                    // PMOVE MMUSR (16-bit)
                    3 => {
                        let to_mem = (cmd & 0x0200) != 0;
                        let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                        if to_mem {
                            self.write_ea(bus, ea, Size::Word, u32::from(self.mmu.mmusr))?;
                        } else {
                            let val = self.read_ea(bus, ea, Size::Word)? as u16;
                            self.mmu.mmusr = val;
                        }
                        self.advance_prefetch(bus)?;
                        Ok((14, false, false))
                    }
                    // PTEST (PTESTR / PTESTW)
                    4 => {
                        let level = ((cmd >> 10) & 7) as u8;
                        let is_write = (cmd & 0x0200) == 0;
                        let save_an = (cmd & 0x0100) != 0;
                        let an = ((cmd >> 5) & 7) as usize;
                        let fc_val = self.resolve_pmmu_fc(cmd);
                        let addr = self.resolve_control_ea(bus, mode, reg)?;
                        let (_, desc_addr) = self.mmu.ptest(bus, addr, fc_val, is_write, level);
                        if save_an {
                            self.a[an] = desc_addr;
                        }
                        self.advance_prefetch(bus)?;
                        Ok((28, false, false))
                    }
                    _ => {
                        let c = self.take_exception(bus, vectors::LINE_F, inst_pc, None, 34);
                        Ok((c, true, false))
                    }
                }
            }
            // PScc / PDBcc / PTRAPcc
            1 => {
                let cond_word = self.fetch_ext_word(bus)?;
                let cond = self.mmu.eval_condition((cond_word & 0xF) as u8);
                if mode == 1 {
                    // PDBcc Dn, <disp16>
                    let ry = reg as usize;
                    let base = self.pc.wrapping_add(2);
                    let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                    if !cond {
                        let next = (self.d[ry] as u16).wrapping_sub(1);
                        self.write_d(ry, Size::Word, u32::from(next));
                        if next != 0xFFFF {
                            self.pc = base.wrapping_add(disp);
                            self.refill_prefetch(bus, false)?;
                            return Ok((14, false, true));
                        }
                    }
                    self.advance_prefetch(bus)?;
                    Ok((14, false, false))
                } else if mode == 7 && (reg == 2 || reg == 3 || reg == 4) {
                    // PTRAPcc
                    if reg == 2 {
                        let _ = self.fetch_ext_word(bus)?;
                    } else if reg == 3 {
                        let _ = self.fetch_ext_word(bus)?;
                        let _ = self.fetch_ext_word(bus)?;
                    }
                    if cond {
                        let c = self.take_format2_exception(
                            bus,
                            vectors::TRAPV,
                            self.pc.wrapping_add(2),
                            inst_pc,
                            34,
                        );
                        Ok((c, true, false))
                    } else {
                        self.advance_prefetch(bus)?;
                        Ok((8, false, false))
                    }
                } else {
                    // PScc <ea>
                    let ea = self.resolve_ea(bus, mode, reg, Size::Byte)?;
                    self.write_ea(bus, ea, Size::Byte, if cond { 0xFF } else { 0x00 })?;
                    self.advance_prefetch(bus)?;
                    Ok((10 + ea_cycles(mode, reg, Size::Byte, false), false, false))
                }
            }
            // PBcc.W
            2 => {
                let cond = self.mmu.eval_condition((op & 0xF) as u8);
                let base = inst_pc.wrapping_add(2);
                let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                if cond {
                    self.pc = base.wrapping_add(disp);
                    self.refill_prefetch(bus, false)?;
                    Ok((12, false, true))
                } else {
                    self.advance_prefetch(bus)?;
                    Ok((10, false, false))
                }
            }
            // PBcc.L
            3 => {
                let cond = self.mmu.eval_condition((op & 0xF) as u8);
                let base = inst_pc.wrapping_add(2);
                let hi = self.fetch_ext_word(bus)?;
                let lo = self.fetch_ext_word(bus)?;
                let disp = (u32::from(hi) << 16) | u32::from(lo);
                if cond {
                    self.pc = base.wrapping_add(disp);
                    self.refill_prefetch(bus, false)?;
                    Ok((14, false, true))
                } else {
                    self.advance_prefetch(bus)?;
                    Ok((12, false, false))
                }
            }
            _ => {
                let c = self.take_exception(bus, vectors::LINE_F, inst_pc, None, 34);
                Ok((c, true, false))
            }
        }
    }

    // ========================================================================
    // MC68881 / MC68882 FPU Execution (Line-F CpID 1, 0xF2xx..0xF37F)
    // ========================================================================

    /// Read an FPU source operand from `<ea>` in MC68881 source format `fmt` (`0..=6`).
    fn read_fpu_src<B: BusM68k>(
        &mut self,
        bus: &mut B,
        mode: u16,
        reg: u16,
        fmt: u16,
    ) -> Result<ExtFloat, CpuFault> {
        match fmt {
            // 0: .L (32-bit signed integer)
            0 => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Long)?;
                let v = self.read_ea(bus, ea, Size::Long)? as i32;
                Ok(ExtFloat::from_i32(v))
            }
            // 1: .S (32-bit IEEE single)
            1 => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Long)?;
                let bits = self.read_ea(bus, ea, Size::Long)?;
                Ok(ExtFloat::from_f32_bits(bits))
            }
            // 2: .X (96-bit extended)
            2 => {
                let mut bytes = [0u8; 12];
                if mode == 7 && reg == 4 {
                    for chunk in bytes.chunks_exact_mut(2) {
                        let w = self.fetch_ext_word(bus)?;
                        chunk.copy_from_slice(&w.to_be_bytes());
                    }
                } else {
                    let addr = self.resolve_mem_ea_bytes(bus, mode, reg, 12)?;
                    for (i, b) in bytes.iter_mut().enumerate() {
                        *b = self.read_data8(bus, addr.wrapping_add(i as u32))?;
                    }
                }
                Ok(ExtFloat::from_ext96_bytes(bytes))
            }
            // 3: .P (96-bit packed BCD)
            3 => {
                let mut bytes = [0u8; 12];
                if mode == 7 && reg == 4 {
                    for chunk in bytes.chunks_exact_mut(2) {
                        let w = self.fetch_ext_word(bus)?;
                        chunk.copy_from_slice(&w.to_be_bytes());
                    }
                } else {
                    let addr = self.resolve_mem_ea_bytes(bus, mode, reg, 12)?;
                    for (i, b) in bytes.iter_mut().enumerate() {
                        *b = self.read_data8(bus, addr.wrapping_add(i as u32))?;
                    }
                }
                Ok(ExtFloat::from_packed_bcd(bytes))
            }
            // 4: .W (16-bit signed integer)
            4 => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                let v = i32::from(self.read_ea(bus, ea, Size::Word)? as i16);
                Ok(ExtFloat::from_i32(v))
            }
            // 5: .D (64-bit IEEE double)
            5 => {
                let bits = if mode == 7 && reg == 4 {
                    let w0 = u64::from(self.fetch_ext_word(bus)?);
                    let w1 = u64::from(self.fetch_ext_word(bus)?);
                    let w2 = u64::from(self.fetch_ext_word(bus)?);
                    let w3 = u64::from(self.fetch_ext_word(bus)?);
                    (w0 << 48) | (w1 << 32) | (w2 << 16) | w3
                } else {
                    let addr = self.resolve_mem_ea_bytes(bus, mode, reg, 8)?;
                    let hi = u64::from(self.read_data32(bus, addr)?);
                    let lo = u64::from(self.read_data32(bus, addr.wrapping_add(4))?);
                    (hi << 32) | lo
                };
                Ok(ExtFloat::from_f64_bits(bits))
            }
            // 6: .B (8-bit signed integer)
            _ => {
                let ea = self.resolve_ea(bus, mode, reg, Size::Byte)?;
                let v = i32::from(self.read_ea(bus, ea, Size::Byte)? as i8);
                Ok(ExtFloat::from_i32(v))
            }
        }
    }

    /// Write `val` to `<ea>` in MC68881 destination format `fmt` (`0..=7`).
    fn write_fpu_dst<B: BusM68k>(
        &mut self,
        bus: &mut B,
        mode: u16,
        reg: u16,
        fmt: u16,
        cmd: u16,
        val: ExtFloat,
    ) -> Result<(), CpuFault> {
        let rmode = self.fpu.round_mode();
        match fmt {
            // 0: .L
            0 => {
                let (v, operr) = val.to_signed_int(rmode, i32::MIN, i32::MAX);
                if operr {
                    self.fpu.raise_exc(crate::fpu::fpsr::EXC_OPERR);
                }
                let ea = self.resolve_ea(bus, mode, reg, Size::Long)?;
                self.write_ea(bus, ea, Size::Long, v as u32)
            }
            // 1: .S
            1 => {
                let bits = val.to_f32_bits(rmode);
                let ea = self.resolve_ea(bus, mode, reg, Size::Long)?;
                self.write_ea(bus, ea, Size::Long, bits)
            }
            // 2: .X (96-bit extended)
            2 => {
                let bytes = val.to_ext96_bytes();
                let addr = self.resolve_mem_ea_bytes(bus, mode, reg, 12)?;
                for (i, &b) in bytes.iter().enumerate() {
                    self.write_data8(bus, addr.wrapping_add(i as u32), b)?;
                }
                Ok(())
            }
            // 3: .P (static 7-bit signed k-factor in cmd[6:0]) / 7: .P (dynamic k-factor in D[cmd[6:4]])
            3 | 7 => {
                let raw_k = if fmt == 3 {
                    (cmd & 0x7F) as u8
                } else {
                    (self.d[((cmd >> 4) & 7) as usize] & 0x7F) as u8
                };
                // Sign-extend 7-bit k-factor (-64..=+63).
                let k_factor = ((raw_k << 1) as i8) >> 1;
                let bytes = val.to_packed_bcd(k_factor);
                let addr = self.resolve_mem_ea_bytes(bus, mode, reg, 12)?;
                for (i, &b) in bytes.iter().enumerate() {
                    self.write_data8(bus, addr.wrapping_add(i as u32), b)?;
                }
                Ok(())
            }
            // 4: .W
            4 => {
                let (v, operr) = val.to_signed_int(rmode, i32::from(i16::MIN), i32::from(i16::MAX));
                if operr {
                    self.fpu.raise_exc(crate::fpu::fpsr::EXC_OPERR);
                }
                let ea = self.resolve_ea(bus, mode, reg, Size::Word)?;
                self.write_ea(bus, ea, Size::Word, (v as i16) as u16 as u32)
            }
            // 5: .D (64-bit IEEE double)
            5 => {
                let bits = val.to_f64_bits(rmode);
                let addr = self.resolve_mem_ea_bytes(bus, mode, reg, 8)?;
                self.write_data32(bus, addr, (bits >> 32) as u32)?;
                self.write_data32(bus, addr.wrapping_add(4), bits as u32)
            }
            // 6: .B
            _ => {
                let (v, operr) = val.to_signed_int(rmode, i32::from(i8::MIN), i32::from(i8::MAX));
                if operr {
                    self.fpu.raise_exc(crate::fpu::fpsr::EXC_OPERR);
                }
                let ea = self.resolve_ea(bus, mode, reg, Size::Byte)?;
                self.write_ea(bus, ea, Size::Byte, (v as i8) as u8 as u32)
            }
        }
    }

    fn exec_fpu<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
        inst_pc: u32,
    ) -> Result<(u32, bool, bool), CpuFault> {
        if !A::HAS_FPU || !self.fpu_enabled {
            let c = self.take_exception(bus, vectors::LINE_F, inst_pc, None, 34);
            return Ok((c, true, false));
        }

        let cp_type = (op >> 6) & 7;
        let mode = (op >> 3) & 7;
        let reg = op & 7;

        match cp_type {
            // General FPU instructions (0xF200..0xF23F)
            0 => {
                let cmd = self.fetch_ext_word(bus)?;
                let opclass = (cmd >> 13) & 7;
                match opclass {
                    // 000: Register-to-Register arithmetic
                    0 => {
                        let src_idx = ((cmd >> 10) & 7) as usize;
                        let dst_idx = ((cmd >> 7) & 7) as usize;
                        let fop = (cmd & 0x7F) as u8;
                        let src = self.fpu.fp[src_idx];
                        let trap = self.fpu.exec_arith(fop, src, dst_idx, inst_pc);
                        if let Some(vec) = trap {
                            let c =
                                self.take_exception(bus, vec, self.pc.wrapping_add(2), None, 40);
                            return Ok((c, true, false));
                        }
                        self.advance_prefetch(bus)?;
                        Ok((24, false, false))
                    }
                    // 010: EA-to-Register arithmetic OR FMOVECR (src_fmt == 7)
                    2 => {
                        let src_fmt = (cmd >> 10) & 7;
                        let dst_idx = ((cmd >> 7) & 7) as usize;
                        let fop = (cmd & 0x7F) as u8;
                        let trap = if src_fmt == 7 {
                            let src = FpuState::rom_constant(fop);
                            self.fpu.exec_arith(0x00, src, dst_idx, inst_pc)
                        } else {
                            let src = self.read_fpu_src(bus, mode, reg, src_fmt)?;
                            self.fpu.exec_arith(fop, src, dst_idx, inst_pc)
                        };
                        if let Some(vec) = trap {
                            let c =
                                self.take_exception(bus, vec, self.pc.wrapping_add(2), None, 40);
                            return Ok((c, true, false));
                        }
                        self.advance_prefetch(bus)?;
                        Ok((28, false, false))
                    }
                    // 011: FMOVE FPn, <ea>
                    3 => {
                        let dst_fmt = (cmd >> 10) & 7;
                        let src_idx = ((cmd >> 7) & 7) as usize;
                        self.fpu.null_state = false;
                        self.fpu.fpiar = inst_pc;
                        self.fpu.fpsr &= !crate::fpu::fpsr::EXC_MASK;
                        let val = self.fpu.fp[src_idx];
                        if val.is_snan() {
                            self.fpu.raise_exc(crate::fpu::fpsr::EXC_SNAN);
                        }
                        self.write_fpu_dst(bus, mode, reg, dst_fmt, cmd, val)?;
                        if let Some(vec) = self.fpu.check_enabled_trap() {
                            let c =
                                self.take_exception(bus, vec, self.pc.wrapping_add(2), None, 40);
                            return Ok((c, true, false));
                        }
                        self.advance_prefetch(bus)?;
                        Ok((24, false, false))
                    }
                    // 100 / 101: FMOVE / FMOVEM Control Registers (FPCR, FPSR, FPIAR)
                    4 | 5 => {
                        let to_mem = opclass == 5;
                        let reg_mask = (cmd >> 10) & 7; // bit2=FPCR, bit1=FPSR, bit0=FPIAR
                        let count = reg_mask.count_ones();
                        self.fpu.null_state = false;

                        if count == 0 {
                            self.advance_prefetch(bus)?;
                            return Ok((12, false, false));
                        }

                        if mode == 0 || mode == 1 {
                            // Single control register to/from Dn or An.
                            let r = reg as usize;
                            if to_mem {
                                let val = if (reg_mask & 4) != 0 {
                                    self.fpu.fpcr
                                } else if (reg_mask & 2) != 0 {
                                    self.fpu.fpsr
                                } else {
                                    self.fpu.fpiar
                                };
                                if mode == 0 {
                                    self.d[r] = val;
                                } else {
                                    self.a[r] = val;
                                }
                            } else {
                                let val = if mode == 0 { self.d[r] } else { self.a[r] };
                                if (reg_mask & 4) != 0 {
                                    self.fpu.fpcr = val & crate::fpu::fpcr::MASK;
                                } else if (reg_mask & 2) != 0 {
                                    self.fpu.fpsr = val & crate::fpu::fpsr::MASK;
                                } else {
                                    self.fpu.fpiar = val;
                                }
                            }
                        } else if !to_mem && mode == 7 && reg == 4 {
                            // Immediate #imm32 for each selected control register (FPCR, FPSR, FPIAR).
                            if (reg_mask & 4) != 0 {
                                let v = self.fetch_immediate(bus, Size::Long)?;
                                self.fpu.fpcr = v & crate::fpu::fpcr::MASK;
                            }
                            if (reg_mask & 2) != 0 {
                                let v = self.fetch_immediate(bus, Size::Long)?;
                                self.fpu.fpsr = v & crate::fpu::fpsr::MASK;
                            }
                            if (reg_mask & 1) != 0 {
                                self.fpu.fpiar = self.fetch_immediate(bus, Size::Long)?;
                            }
                        } else {
                            let total_bytes = count * 4;
                            let mut addr =
                                self.resolve_mem_ea_bytes(bus, mode, reg, total_bytes)?;
                            if to_mem {
                                if (reg_mask & 4) != 0 {
                                    self.write_data32(bus, addr, self.fpu.fpcr)?;
                                    addr = addr.wrapping_add(4);
                                }
                                if (reg_mask & 2) != 0 {
                                    self.write_data32(bus, addr, self.fpu.fpsr)?;
                                    addr = addr.wrapping_add(4);
                                }
                                if (reg_mask & 1) != 0 {
                                    self.write_data32(bus, addr, self.fpu.fpiar)?;
                                }
                            } else {
                                if (reg_mask & 4) != 0 {
                                    let v = self.read_data32(bus, addr)?;
                                    self.fpu.fpcr = v & crate::fpu::fpcr::MASK;
                                    addr = addr.wrapping_add(4);
                                }
                                if (reg_mask & 2) != 0 {
                                    let v = self.read_data32(bus, addr)?;
                                    self.fpu.fpsr = v & crate::fpu::fpsr::MASK;
                                    addr = addr.wrapping_add(4);
                                }
                                if (reg_mask & 1) != 0 {
                                    self.fpu.fpiar = self.read_data32(bus, addr)?;
                                }
                            }
                        }
                        self.advance_prefetch(bus)?;
                        Ok((14 + count * 4, false, false))
                    }
                    // 110 / 111: FMOVEM.X FP0..FP7 to/from memory
                    6 | 7 => {
                        let to_mem = opclass == 7;
                        let is_dyn = (cmd & 0x0800) != 0;
                        let is_postinc_order = (cmd & 0x1000) != 0;
                        let mask = if is_dyn {
                            (self.d[((cmd >> 4) & 7) as usize] & 0xFF) as u8
                        } else {
                            (cmd & 0xFF) as u8
                        };
                        self.fpu.null_state = false;
                        let count = mask.count_ones();

                        if to_mem {
                            if mode == 4 {
                                // Pre-decrement -(An): push FP7..FP0 downward so lowest addr is FP0.
                                let r = reg as usize;
                                let mut cur = self.a[r];
                                for k in 0..8usize {
                                    let fp_idx = 7 - k;
                                    let bit = if is_postinc_order { 7 - fp_idx } else { fp_idx };
                                    if (mask & (1u8 << bit)) != 0 {
                                        cur = cur.wrapping_sub(12);
                                        let bytes = self.fpu.fp[fp_idx].to_ext96_bytes();
                                        for (i, &b) in bytes.iter().enumerate() {
                                            self.write_data8(bus, cur.wrapping_add(i as u32), b)?;
                                        }
                                    }
                                }
                                self.a[r] = cur;
                            } else {
                                let mut cur = self.resolve_control_ea(bus, mode, reg)?;
                                for fp_idx in 0..8usize {
                                    let bit = if is_postinc_order { 7 - fp_idx } else { fp_idx };
                                    if (mask & (1u8 << bit)) != 0 {
                                        let bytes = self.fpu.fp[fp_idx].to_ext96_bytes();
                                        for (i, &b) in bytes.iter().enumerate() {
                                            self.write_data8(bus, cur.wrapping_add(i as u32), b)?;
                                        }
                                        cur = cur.wrapping_add(12);
                                    }
                                }
                                if mode == 3 {
                                    self.a[reg as usize] = cur;
                                }
                            }
                        } else {
                            let mut cur = self.resolve_control_ea(bus, mode, reg)?;
                            for fp_idx in 0..8usize {
                                let bit = if is_postinc_order { 7 - fp_idx } else { fp_idx };
                                if (mask & (1u8 << bit)) != 0 {
                                    let mut bytes = [0u8; 12];
                                    for (i, b) in bytes.iter_mut().enumerate() {
                                        *b = self.read_data8(bus, cur.wrapping_add(i as u32))?;
                                    }
                                    self.fpu.fp[fp_idx] = ExtFloat::from_ext96_bytes(bytes);
                                    cur = cur.wrapping_add(12);
                                }
                            }
                            if mode == 3 {
                                self.a[reg as usize] = cur;
                            }
                        }

                        self.advance_prefetch(bus)?;
                        Ok((16 + count * 12, false, false))
                    }
                    _ => {
                        let c = self.take_exception(bus, vectors::LINE_F, inst_pc, None, 34);
                        Ok((c, true, false))
                    }
                }
            }
            // FScc / FDBcc / FTRAPcc (0xF240..0xF27F)
            1 => {
                let pred_word = self.fetch_ext_word(bus)?;
                let pred = (pred_word & 0x3F) as u8;
                let (cond, bsun_trap) = self.fpu.eval_predicate(pred);
                if bsun_trap {
                    let c = self.take_exception(bus, vectors::FPU_BSUN, inst_pc, None, 40);
                    return Ok((c, true, false));
                }
                if mode == 1 {
                    // FDBcc Dn, <disp16>
                    let ry = reg as usize;
                    let base = self.pc.wrapping_add(2);
                    let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                    if !cond {
                        let next = (self.d[ry] as u16).wrapping_sub(1);
                        self.write_d(ry, Size::Word, u32::from(next));
                        if next != 0xFFFF {
                            self.pc = base.wrapping_add(disp);
                            self.refill_prefetch(bus, false)?;
                            return Ok((16, false, true));
                        }
                    }
                    self.advance_prefetch(bus)?;
                    Ok((16, false, false))
                } else if mode == 7 && (reg == 2 || reg == 3 || reg == 4) {
                    // FTRAPcc
                    if reg == 2 {
                        let _ = self.fetch_ext_word(bus)?;
                    } else if reg == 3 {
                        let _ = self.fetch_ext_word(bus)?;
                        let _ = self.fetch_ext_word(bus)?;
                    }
                    if cond {
                        let c = self.take_format2_exception(
                            bus,
                            vectors::TRAPV,
                            self.pc.wrapping_add(2),
                            inst_pc,
                            34,
                        );
                        Ok((c, true, false))
                    } else {
                        self.advance_prefetch(bus)?;
                        Ok((10, false, false))
                    }
                } else {
                    // FScc <ea>
                    let ea = self.resolve_ea(bus, mode, reg, Size::Byte)?;
                    self.write_ea(bus, ea, Size::Byte, if cond { 0xFF } else { 0x00 })?;
                    self.advance_prefetch(bus)?;
                    Ok((12 + ea_cycles(mode, reg, Size::Byte, false), false, false))
                }
            }
            // FBcc.W / FNOP (0xF280..0xF2BF)
            2 => {
                let pred = (op & 0x3F) as u8;
                let base = inst_pc.wrapping_add(2);
                let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                let (cond, bsun_trap) = self.fpu.eval_predicate(pred);
                if bsun_trap {
                    let c = self.take_exception(bus, vectors::FPU_BSUN, inst_pc, None, 40);
                    return Ok((c, true, false));
                }
                if cond {
                    self.pc = base.wrapping_add(disp);
                    self.refill_prefetch(bus, false)?;
                    Ok((14, false, true))
                } else {
                    self.advance_prefetch(bus)?;
                    Ok((12, false, false))
                }
            }
            // FBcc.L (0xF2C0..0xF2FF)
            3 => {
                let pred = (op & 0x3F) as u8;
                let base = inst_pc.wrapping_add(2);
                let hi = self.fetch_ext_word(bus)?;
                let lo = self.fetch_ext_word(bus)?;
                let disp = (u32::from(hi) << 16) | u32::from(lo);
                let (cond, bsun_trap) = self.fpu.eval_predicate(pred);
                if bsun_trap {
                    let c = self.take_exception(bus, vectors::FPU_BSUN, inst_pc, None, 40);
                    return Ok((c, true, false));
                }
                if cond {
                    self.pc = base.wrapping_add(disp);
                    self.refill_prefetch(bus, false)?;
                    Ok((16, false, true))
                } else {
                    self.advance_prefetch(bus)?;
                    Ok((14, false, false))
                }
            }
            // FSAVE <ea> (0xF300..0xF33F, privileged; control alterable or -(An))
            4 => {
                let valid_ea =
                    mode == 2 || mode == 4 || mode == 5 || mode == 6 || (mode == 7 && reg <= 1);
                if !valid_ea {
                    let c = self.take_exception(bus, vectors::LINE_F, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
                if self.fpu.null_state {
                    let addr = self.resolve_mem_ea_bytes(bus, mode, reg, 4)?;
                    self.write_data32(bus, addr, 0x0000_0000)?;
                } else {
                    // MC68881 Idle Frame: 28 bytes (format 0x1F18_0000 + 6 state longwords).
                    let addr = self.resolve_mem_ea_bytes(bus, mode, reg, 28)?;
                    self.write_data32(bus, addr, 0x1F18_0000)?;
                    for i in 1..7u32 {
                        self.write_data32(bus, addr.wrapping_add(i * 4), 0)?;
                    }
                }
                self.advance_prefetch(bus)?;
                Ok((28, false, false))
            }
            // FRESTORE <ea> (0xF340..0xF37F, privileged; control or (An)+)
            5 => {
                let valid_ea =
                    mode == 2 || mode == 3 || mode == 5 || mode == 6 || (mode == 7 && reg <= 3);
                if !valid_ea {
                    let c = self.take_exception(bus, vectors::LINE_F, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
                if !self.in_supervisor() {
                    let c =
                        self.take_exception(bus, vectors::PRIVILEGE_VIOLATION, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
                let addr = self.resolve_control_ea(bus, mode, reg)?;
                let fmt_word = self.read_data32(bus, addr)?;
                let version = (fmt_word >> 24) as u8;
                let body_size = (fmt_word >> 16) & 0xFF;

                if version == 0x00 {
                    // Null Frame (4 bytes): reset FPU to idle null state.
                    self.fpu.reset();
                    if mode == 3 {
                        self.a[reg as usize] = addr.wrapping_add(4);
                    }
                } else if matches!(body_size, 0x18 | 0x38 | 0xB4 | 0xD4) {
                    // MC68881 / MC68882 Idle or Busy frame.
                    self.fpu.null_state = false;
                    if mode == 3 {
                        self.a[reg as usize] = addr.wrapping_add(4 + body_size);
                    }
                } else {
                    let c = self.take_exception(bus, vectors::FORMAT_ERROR, inst_pc, None, 34);
                    return Ok((c, true, false));
                }
                self.advance_prefetch(bus)?;
                Ok((28, false, false))
            }
            _ => {
                let c = self.take_exception(bus, vectors::LINE_F, inst_pc, None, 34);
                Ok((c, true, false))
            }
        }
    }

    /// Write back an MC68000 RMW memory result: byte/word normally, longword low-word-first.
    #[inline]
    fn write_ea_rmw_68000<B: BusM68k>(
        &mut self,
        bus: &mut B,
        ea: ResolvedEa,
        size: Size,
        val: u32,
    ) -> Result<(), CpuFault> {
        match (ea, size) {
            (ResolvedEa::Memory { addr, .. }, Size::Long) => {
                self.write_data32_predec(bus, addr, val)
            }
            _ => self.write_ea(bus, ea, size, val),
        }
    }

    /// Exact MC68000 `MOVE.B` / `MOVE.W` / `MOVE.L` memory destination write with authentic
    /// hardware prefetch ordering, intermediate CCR visibility, `(An)+` / `-(An)` register commit
    /// timing, and Group 0 Address Error `saved_pc` / pre-fault cycle counts.
    #[allow(clippy::too_many_arguments)]
    fn exec_move_mem_dst_68000<B: BusM68k>(
        &mut self,
        bus: &mut B,
        inst_pc: u32,
        src_mode: u16,
        src_reg: u16,
        dst_mode: u16,
        dst_reg: u16,
        size: Size,
        val: u32,
    ) -> Result<(), CpuFault> {
        let src_is_reg = src_mode <= 1;
        let src_is_imm = src_mode == 7 && src_reg == 4;
        let src_is_mem = !src_is_reg && !src_is_imm;
        let src_ext_bytes = self.pc.wrapping_sub(inst_pc);
        let src_cycles = ea_cycles(src_mode, src_reg, size, false);
        let dreg = (dst_reg & 7) as usize;

        if dst_mode == 4 {
            let saved_pc = inst_pc.wrapping_add(4).wrapping_add(src_ext_bytes);
            let pre_cycles = src_cycles + 8;
            match size {
                Size::Byte => {
                    self.set_ccr(alu::nz_flags(val, Size::Byte, self.sr));
                    self.advance_prefetch(bus)?;
                    let addr = self.a[dreg].wrapping_sub(stack_aligned_step(dreg, Size::Byte));
                    self.a[dreg] = addr;
                    self.write_data8(bus, addr, val as u8)?;
                }
                Size::Word => {
                    // MOVE.W <ea>, -(An): sets CCR and advances prefetch (updating IRD!) BEFORE
                    // decrementing An and writing the destination word.
                    self.set_ccr(alu::nz_flags(val, Size::Word, self.sr));
                    self.advance_prefetch(bus)?;
                    let addr = self.a[dreg].wrapping_sub(2);
                    self.a[dreg] = addr;
                    self.write_data16(bus, addr, val as u16)
                        .map_err(|f| f.with_addr_ctx(saved_pc, pre_cycles))?;
                }
                Size::Long => {
                    // MOVE.L <ea>, -(An): prefetches next IRC (keeping IRD = MOVE opcode), sets full
                    // 32-bit CCR, then writes low word at An-2 before committing An -= 4.
                    let next_irc = self.read_prog16(bus, self.pc.wrapping_add(4))?;
                    self.set_ccr(alu::nz_flags(val, Size::Long, self.sr));
                    let addr_lo = self.a[dreg].wrapping_sub(2);
                    self.write_data16(bus, addr_lo, val as u16)
                        .map_err(|f| f.with_addr_ctx(saved_pc, pre_cycles))?;
                    let addr_hi = addr_lo.wrapping_sub(2);
                    self.write_data16(bus, addr_hi, (val >> 16) as u16)?;
                    self.a[dreg] = addr_hi;
                    self.ird = self.irc;
                    self.pc = self.pc.wrapping_add(2);
                    self.irc = next_irc;
                }
            }
            return Ok(());
        }

        // Non-predec memory destinations: resolve address without incrementing (An)+ yet.
        // Memory-source MOVE to (xxx).l avoids prefetching past the low address word before write.
        let dst_is_absl_mem_src = dst_mode == 7 && dst_reg == 1 && src_is_mem;
        let addr = if dst_is_absl_mem_src {
            let hi = self.irc;
            let lo = self.read_prog16(bus, self.pc.wrapping_add(4))?;
            (u32::from(hi) << 16) | u32::from(lo)
        } else {
            match dst_mode & 7 {
                2 | 3 => self.a[dreg],
                5 => {
                    let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                    self.a[dreg].wrapping_add(disp)
                }
                6 => {
                    let ext = self.fetch_ext_word(bus)?;
                    self.compute_brief_indexed_ea(self.a[dreg], ext)
                }
                7 => match dreg {
                    0 => (self.fetch_ext_word(bus)? as i16) as i32 as u32,
                    1 => {
                        let hi = self.fetch_ext_word(bus)?;
                        let lo = self.fetch_ext_word(bus)?;
                        (u32::from(hi) << 16) | u32::from(lo)
                    }
                    _ => 0,
                },
                _ => 0,
            }
        };

        let dst_pre = match (dst_mode, dst_reg) {
            (2 | 3, _) => 4,
            (5, _) | (7, 0) => 8,
            (6, _) => 10,
            (7, 1) => {
                if src_is_mem {
                    8
                } else {
                    12
                }
            }
            _ => 4,
        };
        let saved_pc = inst_pc
            .wrapping_add(4)
            .wrapping_add(src_ext_bytes)
            .wrapping_add(if !src_is_mem && dst_mode == 7 && dst_reg == 1 {
                2
            } else {
                0
            });
        let pre_cycles = src_cycles + dst_pre;

        match size {
            Size::Byte => {
                self.set_ccr(alu::nz_flags(val, Size::Byte, self.sr));
                self.write_data8(bus, addr, val as u8)?;
                if dst_mode == 3 {
                    self.a[dreg] = self.a[dreg].wrapping_add(stack_aligned_step(dreg, Size::Byte));
                }
            }
            Size::Word => {
                self.set_ccr(alu::nz_flags(val, Size::Word, self.sr));
                self.write_data16(bus, addr, val as u16)
                    .map_err(|f| f.with_addr_ctx(saved_pc, pre_cycles))?;
                if dst_mode == 3 {
                    self.a[dreg] = self.a[dreg].wrapping_add(2);
                }
            }
            Size::Long => {
                // Apply intermediate MC68000 MOVE.L CCR state visible if destination write faults.
                if (src_is_reg || src_is_imm) && (dst_mode == 2 || dst_mode == 3) {
                    // CCR remains unchanged on high-word write fault.
                } else if (src_is_reg || src_is_imm) && (dst_mode == 5 || dst_mode == 6) {
                    // N and Z updated from 32-bit value, V and C preserved until write finishes.
                    let mut ccr = self.sr & (sr::X | sr::V | sr::C);
                    if (val & 0x8000_0000) != 0 {
                        ccr |= sr::N;
                    }
                    if val == 0 {
                        ccr |= sr::Z;
                    }
                    self.set_ccr(ccr);
                } else if src_is_mem
                    && (dst_mode == 2 || dst_mode == 3 || (dst_mode == 7 && dst_reg == 1))
                {
                    // Low-word ALU flags temporarily held in CCR before high-word write.
                    self.set_ccr(alu::nz_flags(val & 0xFFFF, Size::Word, self.sr));
                } else {
                    self.set_ccr(alu::nz_flags(val, Size::Long, self.sr));
                }

                self.write_data16(bus, addr, (val >> 16) as u16)
                    .map_err(|f| f.with_addr_ctx(saved_pc, pre_cycles))?;
                self.write_data16(bus, addr.wrapping_add(2), val as u16)?;
                self.set_ccr(alu::nz_flags(val, Size::Long, self.sr));
                if dst_mode == 3 {
                    self.a[dreg] = self.a[dreg].wrapping_add(4);
                }
            }
        }

        if dst_is_absl_mem_src {
            self.pc = self.pc.wrapping_add(6);
            self.refill_prefetch(bus, false)?;
        } else {
            self.advance_prefetch(bus)?;
        }
        Ok(())
    }

    /// Execute `MOVEM.W/L <list>, <ea>` (register-to-memory) with exact MC68000
    /// pre-decrement mask order (`A7..A0, D7..D0`) and initial-`An` self-store semantics.
    fn exec_movem_to_mem<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
        mode: u16,
        reg: u16,
    ) -> Result<(u32, bool, bool), CpuFault> {
        let size = if (op & 0x0040) == 0 {
            Size::Word
        } else {
            Size::Long
        };
        let mask = self.fetch_ext_word(bus)?;
        let start_addr = self.resolve_control_ea(bus, mode, reg)?;
        let fault_pc = self.pc.wrapping_add(4);
        let base = match mode {
            2 | 4 => 8,
            5 => 12,
            6 => 14,
            7 if reg == 0 => 12,
            _ => 16,
        };
        let mut count = 0u32;

        if mode == 4 {
            let mut cur = start_addr;
            for i in 0..16usize {
                if (mask & (1u16 << i)) != 0 {
                    // On MC68000, self-storing An writes initial An; on MC68020/030 (UM p. 4-131),
                    // it writes An decremented by the operation size (2 for .W, 4 for .L).
                    let val = if i < 8 {
                        let a_idx = 7 - i;
                        if A::IS_68030 && a_idx == reg as usize {
                            self.a[a_idx].wrapping_sub(size.bytes())
                        } else {
                            self.a[a_idx]
                        }
                    } else {
                        self.d[15 - i]
                    };
                    match size {
                        Size::Word => {
                            cur = cur.wrapping_sub(2);
                            self.write_data16(bus, cur, val as u16)
                                .map_err(|f| f.with_addr_ctx(fault_pc, base))?;
                        }
                        _ => {
                            cur = cur.wrapping_sub(4);
                            self.write_data32_predec(bus, cur, val)
                                .map_err(|f| f.with_addr_ctx(fault_pc, base))?;
                        }
                    }
                    count += 1;
                }
            }
            self.a[reg as usize] = cur;
        } else {
            let mut cur = start_addr;
            for i in 0..16usize {
                if (mask & (1u16 << i)) != 0 {
                    let val = if i < 8 { self.d[i] } else { self.a[i - 8] };
                    match size {
                        Size::Word => {
                            self.write_data16(bus, cur, val as u16)
                                .map_err(|f| f.with_addr_ctx(fault_pc, base))?;
                            cur = cur.wrapping_add(2);
                        }
                        _ => {
                            self.write_data32(bus, cur, val)
                                .map_err(|f| f.with_addr_ctx(fault_pc, base))?;
                            cur = cur.wrapping_add(4);
                        }
                    }
                    count += 1;
                }
            }
        }

        self.advance_prefetch(bus)?;
        let per_reg = if size == Size::Long { 8 } else { 4 };
        Ok((base + count * per_reg, false, false))
    }

    /// Execute `MOVEM.W/L <ea>, <list>` (memory-to-register) with exact MC68000 sign-extension,
    /// `(An)+` final pointer update, and extra trailing word read.
    fn exec_movem_to_reg<B: BusM68k>(
        &mut self,
        bus: &mut B,
        op: u16,
        mode: u16,
        reg: u16,
    ) -> Result<(u32, bool, bool), CpuFault> {
        let size = if (op & 0x0040) == 0 {
            Size::Word
        } else {
            Size::Long
        };
        let mask = self.fetch_ext_word(bus)?;
        let mut cur = self.resolve_control_ea(bus, mode, reg)?;
        let fault_pc = self.pc.wrapping_add(4);
        let is_prog = mode == 7 && (reg == 2 || reg == 3);
        let base = match mode {
            2 | 3 => 12,
            5 => 16,
            6 => 18,
            7 if reg == 0 || reg == 2 => 16,
            7 if reg == 3 => 18,
            _ => 20,
        };
        let fault_pre = base - 4;
        let mut count = 0u32;

        for i in 0..16usize {
            if (mask & (1u16 << i)) != 0 {
                let val = match size {
                    Size::Word => {
                        let w = self.read_data16(bus, cur).map_err(|f| {
                            f.with_is_program(is_prog)
                                .with_addr_ctx(fault_pc, fault_pre)
                        })?;
                        cur = cur.wrapping_add(2);
                        ((w as i16) as i32) as u32
                    }
                    _ => {
                        let l = self.read_data32(bus, cur).map_err(|f| {
                            f.with_is_program(is_prog)
                                .with_addr_ctx(fault_pc, fault_pre)
                        })?;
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

        // MC68000 performs one extra trailing word read after the last transferred register.
        if !A::IS_68030 {
            let _ = self.read_data16(bus, cur).map_err(|f| {
                f.with_is_program(is_prog)
                    .with_addr_ctx(fault_pc, fault_pre)
            })?;
        }

        // On MC68000, (An)+ always updates An to the final incremented address at the end
        // of MOVEM (overwriting An even if An appeared in the register list).
        if mode == 3 && (!A::IS_68030 || (mask & (1u16 << (8 + reg))) == 0) {
            self.a[reg as usize] = cur;
        }

        self.advance_prefetch(bus)?;
        let per_reg = if size == Size::Long { 8 } else { 4 };
        Ok((base + count * per_reg, false, false))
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
