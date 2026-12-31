// SPDX-License-Identifier: MIT
//! Complete NEC V810 (NVC) micro-operation executor shared by both the single-step
//! interpreter and the Stage 1 pre-decoded IR superblock cache.

use crate::bitstring::execute_bitstring;
use crate::fpu::{self, FpuOutcome};
use crate::ir::{DecodedOp, ExecResult, OpKind, StoreSpan};
use crate::state::{ecode, psw_bit, reg, vec_addr, V810State};
use crate::{AccessWidth, V810Bus};

/// Apply an [`FpuOutcome`] to `state`, updating `PSW`, writing `reg2` when non-trapping,
/// or entering the NEC V810 FPU exception handler (`0xFFFF_FF60`) on trap.
#[inline]
fn apply_fpu_outcome(
    state: &mut V810State,
    outcome: FpuOutcome,
    dst_reg: u8,
    old_pc: u32,
    base_cycles: u32,
) -> (u32, bool) {
    state.psw |= outcome.fp_flags;
    if let Some(trap) = outcome.trap {
        state.enter_exception(trap.ecode(), trap.vector(), old_pc);
        return (base_cycles.saturating_add(15), true);
    }

    if let Some(val) = outcome.result {
        state.write_gpr(dst_reg, val);
    }
    match outcome.cy {
        Some(cy) => state.set_znoc(outcome.z, outcome.s, false, cy),
        None => state.set_zno(outcome.z, outcome.s, false),
    }
    state.pc = old_pc.wrapping_add(4);
    (base_cycles, false)
}

/// Execute one pre-decoded NEC V810 [`DecodedOp`] against `state` and `bus`.
///
/// Guarantees 100% identical behavior between single-step [`crate::CpuV810::step`] and
/// Stage 1 [`crate::V810BlockCache`].
#[inline]
pub fn execute_op<B: V810Bus>(state: &mut V810State, bus: &mut B, op: DecodedOp) -> ExecResult {
    let old_pc = state.pc & !1;
    let old_ae = (state.psw & psw_bit::AE) != 0;
    let next_pc = old_pc.wrapping_add(u32::from(op.len));

    let mut cycles = 1u32;
    let mut store: Option<StoreSpan> = None;
    let mut chcw_changed = false;
    let mut exited_block = false;
    let mut trapped = false;

    if op.kind != OpKind::Bitstring && op.kind != OpKind::Reti {
        if let Some(bs_pc) = state.bitstring_resume_pc {
            if bs_pc != state.eipc && bs_pc != state.fepc {
                state.bitstring_resume_pc = None;
            }
        }
    }

    match op.kind {
        // ---- Format I: Register-Register ----
        OpKind::MovReg => {
            let val = state.read_gpr(op.a);
            state.write_gpr(op.b, val);
            state.pc = next_pc;
        }
        OpKind::AddReg => {
            let lhs = state.read_gpr(op.b);
            let rhs = state.read_gpr(op.a);
            let (res, cy) = lhs.overflowing_add(rhs);
            let ov = (lhs as i32).overflowing_add(rhs as i32).1;
            state.write_gpr(op.b, res);
            state.set_znoc(res == 0, (res as i32) < 0, ov, cy);
            state.pc = next_pc;
        }
        OpKind::SubReg => {
            let lhs = state.read_gpr(op.b);
            let rhs = state.read_gpr(op.a);
            let (res, cy) = lhs.overflowing_sub(rhs);
            let ov = (lhs as i32).overflowing_sub(rhs as i32).1;
            state.write_gpr(op.b, res);
            state.set_znoc(res == 0, (res as i32) < 0, ov, cy);
            state.pc = next_pc;
        }
        OpKind::CmpReg => {
            let lhs = state.read_gpr(op.b);
            let rhs = state.read_gpr(op.a);
            let (res, cy) = lhs.overflowing_sub(rhs);
            let ov = (lhs as i32).overflowing_sub(rhs as i32).1;
            state.set_znoc(res == 0, (res as i32) < 0, ov, cy);
            state.pc = next_pc;
        }
        OpKind::ShlReg => {
            let val = state.read_gpr(op.b);
            let shift = state.read_gpr(op.a) & 31;
            let (res, cy) = if shift == 0 {
                (val, false)
            } else {
                (val << shift, ((val >> (32 - shift)) & 1) != 0)
            };
            state.write_gpr(op.b, res);
            state.set_znoc(res == 0, (res as i32) < 0, false, cy);
            state.pc = next_pc;
        }
        OpKind::ShrReg => {
            let val = state.read_gpr(op.b);
            let shift = state.read_gpr(op.a) & 31;
            let (res, cy) = if shift == 0 {
                (val, false)
            } else {
                (val >> shift, ((val >> (shift - 1)) & 1) != 0)
            };
            state.write_gpr(op.b, res);
            state.set_znoc(res == 0, (res as i32) < 0, false, cy);
            state.pc = next_pc;
        }
        OpKind::Jmp => {
            let target = state.read_gpr(op.a) & !1;
            state.pc = target;
            cycles = 3;
            exited_block = true;
        }
        OpKind::SarReg => {
            let val = state.read_gpr(op.b);
            let shift = state.read_gpr(op.a) & 31;
            let (res, cy) = if shift == 0 {
                (val, false)
            } else {
                (
                    ((val as i32) >> shift) as u32,
                    ((val >> (shift - 1)) & 1) != 0,
                )
            };
            state.write_gpr(op.b, res);
            state.set_znoc(res == 0, (res as i32) < 0, false, cy);
            state.pc = next_pc;
        }
        OpKind::Mul => {
            let lhs = state.read_gpr(op.b) as i32 as i64;
            let rhs = state.read_gpr(op.a) as i32 as i64;
            let prod = lhs.wrapping_mul(rhs);
            let lo = prod as u32;
            let hi = (prod >> 32) as u32;
            let ov = prod != (lo as i32 as i64);
            // NEC V810 writes r30 first, then reg2 (so reg2 == 30 yields lo in r30).
            state.write_gpr(reg::R30 as u8, hi);
            state.write_gpr(op.b, lo);
            state.set_zno(lo == 0, (lo as i32) < 0, ov);
            state.pc = next_pc;
            cycles = 13;
        }
        OpKind::Div => {
            let denom = state.read_gpr(op.a) as i32;
            if denom == 0 {
                state.enter_exception(ecode::ZERO_DIVIDE, vec_addr::ZERO_DIVIDE, old_pc);
                cycles = 15;
                exited_block = true;
                trapped = true;
            } else {
                let numer = state.read_gpr(op.b) as i32;
                if numer == i32::MIN && denom == -1 {
                    state.write_gpr(reg::R30 as u8, 0);
                    state.write_gpr(op.b, i32::MIN as u32);
                    state.set_zno(false, true, true);
                } else {
                    let quot = numer / denom;
                    let rem = numer % denom;
                    state.write_gpr(reg::R30 as u8, rem as u32);
                    state.write_gpr(op.b, quot as u32);
                    state.set_zno(quot == 0, quot < 0, false);
                }
                state.pc = next_pc;
                cycles = 38;
            }
        }
        OpKind::Mulu => {
            let lhs = u64::from(state.read_gpr(op.b));
            let rhs = u64::from(state.read_gpr(op.a));
            let prod = lhs.wrapping_mul(rhs);
            let lo = prod as u32;
            let hi = (prod >> 32) as u32;
            state.write_gpr(reg::R30 as u8, hi);
            state.write_gpr(op.b, lo);
            state.set_zno(lo == 0, (lo as i32) < 0, hi != 0);
            state.pc = next_pc;
            cycles = 13;
        }
        OpKind::Divu => {
            let numer = state.read_gpr(op.b);
            let denom = state.read_gpr(op.a);
            if let Some(quot) = numer.checked_div(denom) {
                let rem = numer % denom;
                state.write_gpr(reg::R30 as u8, rem);
                state.write_gpr(op.b, quot);
                state.set_zno(quot == 0, (quot as i32) < 0, false);
                state.pc = next_pc;
                cycles = 36;
            } else {
                state.enter_exception(ecode::ZERO_DIVIDE, vec_addr::ZERO_DIVIDE, old_pc);
                cycles = 15;
                exited_block = true;
                trapped = true;
            }
        }
        OpKind::OrReg => {
            let res = state.read_gpr(op.b) | state.read_gpr(op.a);
            state.write_gpr(op.b, res);
            state.set_zno(res == 0, (res as i32) < 0, false);
            state.pc = next_pc;
        }
        OpKind::AndReg => {
            let res = state.read_gpr(op.b) & state.read_gpr(op.a);
            state.write_gpr(op.b, res);
            state.set_zno(res == 0, (res as i32) < 0, false);
            state.pc = next_pc;
        }
        OpKind::XorReg => {
            let res = state.read_gpr(op.b) ^ state.read_gpr(op.a);
            state.write_gpr(op.b, res);
            state.set_zno(res == 0, (res as i32) < 0, false);
            state.pc = next_pc;
        }
        OpKind::NotReg => {
            let res = !state.read_gpr(op.a);
            state.write_gpr(op.b, res);
            state.set_zno(res == 0, (res as i32) < 0, false);
            state.pc = next_pc;
        }

        // ---- Format II: Imm5 / System / Bitstring ----
        OpKind::MovImm => {
            state.write_gpr(op.b, op.imm);
            state.pc = next_pc;
        }
        OpKind::AddImm => {
            let lhs = state.read_gpr(op.b);
            let rhs = op.imm;
            let (res, cy) = lhs.overflowing_add(rhs);
            let ov = (lhs as i32).overflowing_add(rhs as i32).1;
            state.write_gpr(op.b, res);
            state.set_znoc(res == 0, (res as i32) < 0, ov, cy);
            state.pc = next_pc;
        }
        OpKind::Setf => {
            let val = u32::from(state.eval_cond(op.a));
            state.write_gpr(op.b, val);
            state.pc = next_pc;
        }
        OpKind::CmpImm => {
            let lhs = state.read_gpr(op.b);
            let rhs = op.imm;
            let (res, cy) = lhs.overflowing_sub(rhs);
            let ov = (lhs as i32).overflowing_sub(rhs as i32).1;
            state.set_znoc(res == 0, (res as i32) < 0, ov, cy);
            state.pc = next_pc;
        }
        OpKind::ShlImm => {
            let val = state.read_gpr(op.b);
            let shift = op.imm & 31;
            let (res, cy) = if shift == 0 {
                (val, false)
            } else {
                (val << shift, ((val >> (32 - shift)) & 1) != 0)
            };
            state.write_gpr(op.b, res);
            state.set_znoc(res == 0, (res as i32) < 0, false, cy);
            state.pc = next_pc;
        }
        OpKind::ShrImm => {
            let val = state.read_gpr(op.b);
            let shift = op.imm & 31;
            let (res, cy) = if shift == 0 {
                (val, false)
            } else {
                (val >> shift, ((val >> (shift - 1)) & 1) != 0)
            };
            state.write_gpr(op.b, res);
            state.set_znoc(res == 0, (res as i32) < 0, false, cy);
            state.pc = next_pc;
        }
        OpKind::Cli => {
            state.psw &= !psw_bit::ID;
            state.pc = next_pc;
            exited_block = true;
        }
        OpKind::SarImm => {
            let val = state.read_gpr(op.b);
            let shift = op.imm & 31;
            let (res, cy) = if shift == 0 {
                (val, false)
            } else {
                (
                    ((val as i32) >> shift) as u32,
                    ((val >> (shift - 1)) & 1) != 0,
                )
            };
            state.write_gpr(op.b, res);
            state.set_znoc(res == 0, (res as i32) < 0, false, cy);
            state.pc = next_pc;
        }
        OpKind::Trap => {
            let vec = op.a & 0x1F;
            let (cause, handler) = if vec < 16 {
                (ecode::TRAP_LOW_BASE | u16::from(vec), vec_addr::TRAP_LOW)
            } else {
                (
                    ecode::TRAP_HIGH_BASE | u16::from(vec & 0x0F),
                    vec_addr::TRAP_HIGH,
                )
            };
            state.enter_exception(cause, handler, next_pc);
            cycles = 15;
            exited_block = true;
            trapped = true;
        }
        OpKind::Reti => {
            if (state.psw & psw_bit::NP) != 0 {
                state.pc = state.fepc & !1;
                state.psw = state.fepsw & psw_bit::VALID_MASK;
            } else {
                state.pc = state.eipc & !1;
                state.psw = state.eipsw & psw_bit::VALID_MASK;
            }
            cycles = 10;
            exited_block = true;
        }
        OpKind::Halt => {
            state.halted = true;
            state.pc = next_pc;
            exited_block = true;
        }
        OpKind::Ldsr => {
            let val = state.read_gpr(op.b);
            chcw_changed = state.write_sys_reg(op.a, val);
            state.pc = next_pc;
            cycles = 8;
            exited_block = true;
        }
        OpKind::Stsr => {
            let val = state.read_sys_reg(op.a);
            state.write_gpr(op.b, val);
            state.pc = next_pc;
            cycles = 8;
        }
        OpKind::Sei => {
            state.psw |= psw_bit::ID;
            state.pc = next_pc;
        }
        OpKind::Bitstring => {
            let res = execute_bitstring(state, bus, op.a, old_pc);
            if !res.exited_block && old_ae && old_pc == state.adtre {
                let save_pc = state.pc;
                state.enter_exception(ecode::ADDRESS_TRAP, vec_addr::ADDRESS_TRAP, save_pc);
                return ExecResult {
                    cycles: res.cycles.saturating_add(15),
                    store: res.store,
                    chcw_changed: false,
                    yielded: res.yielded,
                    exited_block: true,
                };
            }
            return res;
        }

        // ---- Format III: Conditional Branch & NOP ----
        OpKind::Nop => {
            state.pc = next_pc;
        }
        OpKind::Bcond => {
            if state.eval_cond(op.a) {
                state.pc = old_pc.wrapping_add(op.imm) & !1;
                cycles = 3;
                exited_block = true;
            } else {
                state.pc = next_pc;
            }
        }

        // ---- Format IV: 32-bit PC-Relative Jumps ----
        OpKind::Jr => {
            state.pc = old_pc.wrapping_add(op.imm) & !1;
            cycles = 3;
            exited_block = true;
        }
        OpKind::Jal => {
            state.write_gpr(reg::LP as u8, next_pc);
            state.pc = old_pc.wrapping_add(op.imm) & !1;
            cycles = 3;
            exited_block = true;
        }

        // ---- Format V: 32-bit 3-Operand Imm16 ALU ----
        OpKind::Movea => {
            let res = state.read_gpr(op.a).wrapping_add(op.imm);
            state.write_gpr(op.b, res);
            state.pc = next_pc;
        }
        OpKind::Addi => {
            let lhs = state.read_gpr(op.a);
            let rhs = op.imm;
            let (res, cy) = lhs.overflowing_add(rhs);
            let ov = (lhs as i32).overflowing_add(rhs as i32).1;
            state.write_gpr(op.b, res);
            state.set_znoc(res == 0, (res as i32) < 0, ov, cy);
            state.pc = next_pc;
        }
        OpKind::Ori => {
            let res = state.read_gpr(op.a) | op.imm;
            state.write_gpr(op.b, res);
            state.set_zno(res == 0, (res as i32) < 0, false);
            state.pc = next_pc;
        }
        OpKind::Andi => {
            let res = state.read_gpr(op.a) & op.imm;
            state.write_gpr(op.b, res);
            state.set_zno(res == 0, (res as i32) < 0, false);
            state.pc = next_pc;
        }
        OpKind::Xori => {
            let res = state.read_gpr(op.a) ^ op.imm;
            state.write_gpr(op.b, res);
            state.set_zno(res == 0, (res as i32) < 0, false);
            state.pc = next_pc;
        }
        OpKind::Movhi => {
            let res = state.read_gpr(op.a).wrapping_add(op.imm);
            state.write_gpr(op.b, res);
            state.pc = next_pc;
        }

        // ---- Format VI: Load / Store / In / Out / CAXI ----
        OpKind::LdB => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm);
            let wait = bus.wait_cycles(ea, AccessWidth::Byte, false);
            let val = bus.read8(ea) as i8 as i32 as u32;
            state.write_gpr(op.b, val);
            state.pc = next_pc;
            cycles = 1u32.saturating_add(wait);
        }
        OpKind::LdH => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm) & !1;
            let wait = bus.wait_cycles(ea, AccessWidth::Halfword, false);
            let val = bus.read16(ea) as i16 as i32 as u32;
            state.write_gpr(op.b, val);
            state.pc = next_pc;
            cycles = 1u32.saturating_add(wait);
        }
        OpKind::LdW => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm) & !3;
            let wait = bus.wait_cycles(ea, AccessWidth::Word, false);
            let val = bus.read32(ea);
            state.write_gpr(op.b, val);
            state.pc = next_pc;
            cycles = 1u32.saturating_add(wait);
        }
        OpKind::StB => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm);
            let val = state.read_gpr(op.b) as u8;
            let wait = bus.wait_cycles(ea, AccessWidth::Byte, true);
            bus.on_store_cycles(state.cycles);
            bus.write8(ea, val);
            store = Some(StoreSpan::single(ea));
            state.pc = next_pc;
            cycles = 1u32.saturating_add(wait);
        }
        OpKind::StH => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm) & !1;
            let val = state.read_gpr(op.b) as u16;
            let wait = bus.wait_cycles(ea, AccessWidth::Halfword, true);
            bus.on_store_cycles(state.cycles);
            bus.write16(ea, val);
            store = Some(StoreSpan::range(ea, ea.wrapping_add(1)));
            state.pc = next_pc;
            cycles = 1u32.saturating_add(wait);
        }
        OpKind::StW => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm) & !3;
            let val = state.read_gpr(op.b);
            let wait = bus.wait_cycles(ea, AccessWidth::Word, true);
            bus.on_store_cycles(state.cycles);
            bus.write32(ea, val);
            store = Some(StoreSpan::range(ea, ea.wrapping_add(3)));
            state.pc = next_pc;
            cycles = 1u32.saturating_add(wait);
        }
        OpKind::InB => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm);
            let wait = bus.wait_cycles(ea, AccessWidth::Byte, false);
            let val = u32::from(bus.in8(ea));
            state.write_gpr(op.b, val);
            state.pc = next_pc;
            cycles = 1u32.saturating_add(wait);
        }
        OpKind::InH => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm) & !1;
            let wait = bus.wait_cycles(ea, AccessWidth::Halfword, false);
            let val = u32::from(bus.in16(ea));
            state.write_gpr(op.b, val);
            state.pc = next_pc;
            cycles = 1u32.saturating_add(wait);
        }
        OpKind::InW => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm) & !3;
            let wait = bus.wait_cycles(ea, AccessWidth::Word, false);
            let val = bus.in32(ea);
            state.write_gpr(op.b, val);
            state.pc = next_pc;
            cycles = 1u32.saturating_add(wait);
        }
        OpKind::OutB => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm);
            let val = state.read_gpr(op.b) as u8;
            let wait = bus.wait_cycles(ea, AccessWidth::Byte, true);
            bus.on_store_cycles(state.cycles);
            bus.out8(ea, val);
            store = Some(StoreSpan::single(ea));
            state.pc = next_pc;
            cycles = 1u32.saturating_add(wait);
        }
        OpKind::OutH => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm) & !1;
            let val = state.read_gpr(op.b) as u16;
            let wait = bus.wait_cycles(ea, AccessWidth::Halfword, true);
            bus.on_store_cycles(state.cycles);
            bus.out16(ea, val);
            store = Some(StoreSpan::range(ea, ea.wrapping_add(1)));
            state.pc = next_pc;
            cycles = 1u32.saturating_add(wait);
        }
        OpKind::OutW => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm) & !3;
            let val = state.read_gpr(op.b);
            let wait = bus.wait_cycles(ea, AccessWidth::Word, true);
            bus.on_store_cycles(state.cycles);
            bus.out32(ea, val);
            store = Some(StoreSpan::range(ea, ea.wrapping_add(3)));
            state.pc = next_pc;
            cycles = 1u32.saturating_add(wait);
        }
        OpKind::Caxi => {
            let ea = state.read_gpr(op.a).wrapping_add(op.imm) & !3;
            let rwait = bus.wait_cycles(ea, AccessWidth::Word, false);
            let token = bus.read32(ea);
            let expected = state.read_gpr(op.b);
            let (diff, cy) = expected.overflowing_sub(token);
            let ov = (expected as i32).overflowing_sub(token as i32).1;
            state.set_znoc(diff == 0, (diff as i32) < 0, ov, cy);

            let write_val = if diff == 0 {
                state.read_gpr(reg::R30 as u8)
            } else {
                token
            };
            let wwait = bus.wait_cycles(ea, AccessWidth::Word, true);
            bus.write32(ea, write_val);
            state.write_gpr(op.b, token);
            store = Some(StoreSpan::range(ea, ea.wrapping_add(3)));
            state.pc = next_pc;
            cycles = 26u32.saturating_add(rwait).saturating_add(wwait);
        }

        // ---- Format VII: IEEE-754 Single-Precision FPU ----
        OpKind::CmpfS => {
            let a = state.read_gpr(op.b);
            let b = state.read_gpr(op.a);
            let outcome = fpu::cmpf_s(a, b);
            let (c, t) = apply_fpu_outcome(state, outcome, op.b, old_pc, 7);
            cycles = c;
            trapped = t;
            exited_block = t;
        }
        OpKind::CvtWs => {
            let outcome = fpu::cvt_ws(state.read_gpr(op.a));
            let (c, t) = apply_fpu_outcome(state, outcome, op.b, old_pc, 5);
            cycles = c;
            trapped = t;
            exited_block = t;
        }
        OpKind::CvtSw => {
            let outcome = fpu::cvt_sw(state.read_gpr(op.a), false);
            let (c, t) = apply_fpu_outcome(state, outcome, op.b, old_pc, 9);
            cycles = c;
            trapped = t;
            exited_block = t;
        }
        OpKind::AddfS => {
            let outcome = fpu::add_subf_s(state.read_gpr(op.b), state.read_gpr(op.a), false);
            let (c, t) = apply_fpu_outcome(state, outcome, op.b, old_pc, 9);
            cycles = c;
            trapped = t;
            exited_block = t;
        }
        OpKind::SubfS => {
            let outcome = fpu::add_subf_s(state.read_gpr(op.b), state.read_gpr(op.a), true);
            let (c, t) = apply_fpu_outcome(state, outcome, op.b, old_pc, 12);
            cycles = c;
            trapped = t;
            exited_block = t;
        }
        OpKind::MulfS => {
            let outcome = fpu::mulf_s(state.read_gpr(op.b), state.read_gpr(op.a));
            let (c, t) = apply_fpu_outcome(state, outcome, op.b, old_pc, 8);
            cycles = c;
            trapped = t;
            exited_block = t;
        }
        OpKind::DivfS => {
            let outcome = fpu::divf_s(state.read_gpr(op.b), state.read_gpr(op.a));
            let (c, t) = apply_fpu_outcome(state, outcome, op.b, old_pc, 44);
            cycles = c;
            trapped = t;
            exited_block = t;
        }
        OpKind::TrncSw => {
            let outcome = fpu::cvt_sw(state.read_gpr(op.a), true);
            let (c, t) = apply_fpu_outcome(state, outcome, op.b, old_pc, 8);
            cycles = c;
            trapped = t;
            exited_block = t;
        }

        // ---- Format VII: Nintendo Virtual Boy Extended Opcodes ----
        OpKind::Xb => {
            let v = state.read_gpr(op.b);
            let res = (v & 0xFFFF_0000) | ((v & 0x00FF) << 8) | ((v & 0xFF00) >> 8);
            state.write_gpr(op.b, res);
            state.pc = next_pc;
        }
        OpKind::Xh => {
            let v = state.read_gpr(op.b);
            state.write_gpr(op.b, v.rotate_left(16));
            state.pc = next_pc;
        }
        OpKind::Rev => {
            let v = state.read_gpr(op.a);
            state.write_gpr(op.b, v.reverse_bits());
            state.pc = next_pc;
            cycles = 22;
        }
        OpKind::Mpyhw => {
            // Hardware NVC Booth multiplier sign-extends low 17 bits of reg1 * signed 32-bit reg2.
            let a = ((state.read_gpr(op.a) as i32) << 15) >> 15;
            let b = state.read_gpr(op.b) as i32;
            state.write_gpr(op.b, b.wrapping_mul(a) as u32);
            state.pc = next_pc;
            cycles = 9;
        }

        // ---- Invalid / Reserved Opcode ----
        OpKind::Invalid => {
            state.enter_exception(ecode::INVALID_OPCODE, vec_addr::INVALID_OPCODE, old_pc);
            cycles = 15;
            exited_block = true;
            trapped = true;
        }
    }

    // Execution Address Trap (`PSW.AE == 1` and executed instruction at `ADTRE`).
    if !trapped && old_ae && old_pc == state.adtre {
        let save_pc = state.pc;
        state.enter_exception(ecode::ADDRESS_TRAP, vec_addr::ADDRESS_TRAP, save_pc);
        cycles = cycles.saturating_add(15);
        exited_block = true;
    }

    ExecResult {
        cycles,
        store,
        chcw_changed,
        yielded: false,
        exited_block,
    }
}
