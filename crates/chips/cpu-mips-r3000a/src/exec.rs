// SPDX-License-Identifier: MIT
//! MIPS I R3000A + COP0 + COP2 (GTE) instruction executor.
//!
//! Shared directly between single-step [`crate::CpuR3000a::step`] and
//! [`crate::DecodedBlockCache`] to guarantee 100% bit-exact parity across
//! branch delay slots, 1-instruction load delay slots (including load-delay
//! cancellation and `LWL`/`LWR` chaining), COP0 exceptions/`RFE`/`SR.IsC`,
//! and COP2 GTE commands.

use crate::cpu::{cop0, is_cached_segment, ExceptionCode, ExceptionContext, R3000aState};
use crate::ir::{DecodedOp, ExecResult, OpKind, StoreSpan};
use crate::BusR3000a;

/// Commit any non-cancelled pending load-delay slot into `state.gpr`.
#[inline(always)]
fn commit_load_delay(state: &mut R3000aState, pending_reg: u8, pending_val: u32) {
    if pending_reg != 0 {
        state.gpr[(pending_reg & 31) as usize] = pending_val;
    }
}

/// Write a GPR directly, cancelling any pending load-delay targeting the same register.
#[inline(always)]
fn write_gpr(state: &mut R3000aState, pending_reg: &mut u8, reg: u8, val: u32) {
    let r = reg & 31;
    if r != 0 {
        state.gpr[r as usize] = val;
        if *pending_reg == r {
            *pending_reg = 0;
        }
    }
}

/// Schedule a 1-instruction delayed load into `rt`, cancelling any earlier pending load
/// targeting the same register (matching R3000A pipeline writeback suppression).
#[inline(always)]
fn schedule_load(state: &mut R3000aState, pending_reg: &mut u8, rt: u8, val: u32) {
    let r = rt & 31;
    if r != 0 {
        if *pending_reg == r {
            *pending_reg = 0;
        }
        state.load_delay_reg = r;
        state.load_delay_val = val;
    }
}

/// Advance PC after a non-branching instruction completes normally.
#[inline(always)]
fn advance_normal(state: &mut R3000aState, cur_next_pc: u32) {
    state.pc = cur_next_pc;
    state.next_pc = cur_next_pc.wrapping_add(4);
    state.in_delay_slot = false;
    state.branch_taken = false;
}

/// Advance PC after a branch/jump instruction, entering a branch delay slot.
#[inline(always)]
fn advance_branch(state: &mut R3000aState, cur_next_pc: u32, taken: bool, target: u32) {
    state.pc = cur_next_pc;
    state.next_pc = if taken {
        target
    } else {
        cur_next_pc.wrapping_add(4)
    };
    state.in_delay_slot = true;
    state.branch_taken = taken;
}

/// Helper to raise a synchronous instruction exception, committing any pending load-delay.
#[cold]
#[inline(never)]
fn fault(
    state: &mut R3000aState,
    pending_reg: u8,
    pending_val: u32,
    code: ExceptionCode,
    ctx: ExceptionContext,
    cycles: u32,
) -> ExecResult {
    commit_load_delay(state, pending_reg, pending_val);
    state.raise_exception(code, ctx);
    state.advance_cycles(cycles);
    ExecResult::control(cycles, false)
}

/// Read an isolated I-Cache word or fall back to normal `bus.read*` on uncached segments.
#[inline(always)]
fn load_is_isolated(state: &R3000aState, addr: u32) -> bool {
    state.cop0.is_cache_isolated() && is_cached_segment(addr)
}

/// Fast combined check: true when kernel mode (`KUc == 0`), cache not isolated (`IsC == 0`),
/// and no `DCIC` data-access breakpoint is armed (`DA_EN == 0`).
#[inline(always)]
const fn mem_access_fast_ok(state: &R3000aState) -> bool {
    ((state.cop0.sr & (cop0::sr::KUC | cop0::sr::ISC)) | (state.cop0.dcic & cop0::dcic::DA_EN)) == 0
}

/// Cold path for less-frequent MIPS I, COP0, and COP2 (GTE) instructions so the hot
/// ALU/branch/load/store dispatch stays compact and inlines cleanly into `DecodedBlockCache`.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_op_cold<B: BusR3000a>(
    state: &mut R3000aState,
    bus: &mut B,
    op: DecodedOp,
    cur_pc: u32,
    cur_in_delay: bool,
    cur_branch_taken: bool,
    cur_next_pc: u32,
    mut pending_reg: u8,
    pending_val: u32,
    fetch_cycles: u32,
) -> ExecResult {
    let mut store_span: Option<StoreSpan> = None;
    let mut broke_block = false;
    let mut cycles = fetch_cycles;

    macro_rules! raise {
        ($code:expr, $ce:expr, $dbg:expr) => {
            return fault(
                state,
                pending_reg,
                pending_val,
                $code,
                ExceptionContext {
                    fault_pc: cur_pc,
                    in_delay_slot: cur_in_delay,
                    branch_taken: cur_branch_taken,
                    jumpdest: cur_next_pc,
                    ce: $ce,
                    is_debug_break: $dbg,
                },
                cycles,
            )
        };
    }

    match op.kind {
        OpKind::Reserved => {
            raise!(ExceptionCode::ReservedInstruction, 0, false);
        }
        OpKind::CopUnusable => {
            raise!(ExceptionCode::CoprocessorUnusable, op.sub, false);
        }
        OpKind::Addi => {
            let rs = state.read_gpr(op.a) as i32;
            let imm = op.imm as i32;
            match rs.checked_add(imm) {
                Some(sum) => {
                    write_gpr(state, &mut pending_reg, op.b, sum as u32);
                    advance_normal(state, cur_next_pc);
                }
                None => raise!(ExceptionCode::Overflow, 0, false),
            }
        }
        OpKind::Add => {
            let rs = state.read_gpr(op.a) as i32;
            let rt = state.read_gpr(op.b) as i32;
            match rs.checked_add(rt) {
                Some(sum) => {
                    write_gpr(state, &mut pending_reg, op.c, sum as u32);
                    advance_normal(state, cur_next_pc);
                }
                None => raise!(ExceptionCode::Overflow, 0, false),
            }
        }
        OpKind::Sub => {
            let rs = state.read_gpr(op.a) as i32;
            let rt = state.read_gpr(op.b) as i32;
            match rs.checked_sub(rt) {
                Some(diff) => {
                    write_gpr(state, &mut pending_reg, op.c, diff as u32);
                    advance_normal(state, cur_next_pc);
                }
                None => raise!(ExceptionCode::Overflow, 0, false),
            }
        }
        OpKind::Mult => {
            let a = i64::from(state.read_gpr(op.a) as i32);
            let b = i64::from(state.read_gpr(op.b) as i32);
            let prod = a.wrapping_mul(b) as u64;
            state.lo = prod as u32;
            state.hi = (prod >> 32) as u32;
            advance_normal(state, cur_next_pc);
        }
        OpKind::Multu => {
            let a = u64::from(state.read_gpr(op.a));
            let b = u64::from(state.read_gpr(op.b));
            let prod = a.wrapping_mul(b);
            state.lo = prod as u32;
            state.hi = (prod >> 32) as u32;
            advance_normal(state, cur_next_pc);
        }
        OpKind::Div => {
            let n = state.read_gpr(op.a) as i32;
            let d = state.read_gpr(op.b) as i32;
            if d == 0 {
                state.lo = if n >= 0 { 0xFFFF_FFFF } else { 1 };
                state.hi = n as u32;
            } else if n == i32::MIN && d == -1 {
                state.lo = 0x8000_0000;
                state.hi = 0;
            } else {
                state.lo = n.wrapping_div(d) as u32;
                state.hi = n.wrapping_rem(d) as u32;
            }
            advance_normal(state, cur_next_pc);
        }
        OpKind::Divu => {
            let n = state.read_gpr(op.a);
            let d = state.read_gpr(op.b);
            if let Some(q) = n.checked_div(d) {
                state.lo = q;
                state.hi = n.wrapping_rem(d);
            } else {
                state.lo = 0xFFFF_FFFF;
                state.hi = n;
            }
            advance_normal(state, cur_next_pc);
        }
        OpKind::Lwl => {
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            if state.cop0.in_user_mode() && addr >= 0x8000_0000 {
                state.cop0.bad_vaddr = addr;
                raise!(ExceptionCode::AddressErrorLoad, 0, false);
            }
            let aligned = addr & !3;
            if state.cop0.check_data_breakpoint(aligned, false) {
                raise!(ExceptionCode::Breakpoint, 0, true);
            }
            let mem = if load_is_isolated(state, aligned) {
                state.icache.read_isolated(aligned, state.tag_test_mode)
            } else {
                bus.read32(aligned)
            };
            let cur = if op.b != 0 && pending_reg == op.b {
                pending_val
            } else {
                state.read_gpr(op.b)
            };
            let merged = match addr & 3 {
                0 => (cur & 0x00FF_FFFF) | (mem << 24),
                1 => (cur & 0x0000_FFFF) | (mem << 16),
                2 => (cur & 0x0000_00FF) | (mem << 8),
                _ => mem,
            };
            schedule_load(state, &mut pending_reg, op.b, merged);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Lwr => {
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            if state.cop0.in_user_mode() && addr >= 0x8000_0000 {
                state.cop0.bad_vaddr = addr;
                raise!(ExceptionCode::AddressErrorLoad, 0, false);
            }
            let aligned = addr & !3;
            if state.cop0.check_data_breakpoint(aligned, false) {
                raise!(ExceptionCode::Breakpoint, 0, true);
            }
            let mem = if load_is_isolated(state, aligned) {
                state.icache.read_isolated(aligned, state.tag_test_mode)
            } else {
                bus.read32(aligned)
            };
            let cur = if op.b != 0 && pending_reg == op.b {
                pending_val
            } else {
                state.read_gpr(op.b)
            };
            let merged = match addr & 3 {
                0 => mem,
                1 => (cur & 0xFF00_0000) | (mem >> 8),
                2 => (cur & 0xFFFF_0000) | (mem >> 16),
                _ => (cur & 0xFFFF_FF00) | (mem >> 24),
            };
            schedule_load(state, &mut pending_reg, op.b, merged);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Swl => {
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            if state.cop0.in_user_mode() && addr >= 0x8000_0000 {
                state.cop0.bad_vaddr = addr;
                raise!(ExceptionCode::AddressErrorStore, 0, false);
            }
            let aligned = addr & !3;
            if state.cop0.check_data_breakpoint(aligned, true) {
                raise!(ExceptionCode::Breakpoint, 0, true);
            }
            let rt = state.read_gpr(op.b);
            let (mask, shifted) = match addr & 3 {
                0 => (0x0000_00FFu32, rt >> 24),
                1 => (0x0000_FFFFu32, rt >> 16),
                2 => (0x00FF_FFFFu32, rt >> 8),
                _ => (0xFFFF_FFFFu32, rt),
            };
            if load_is_isolated(state, aligned) {
                state
                    .icache
                    .write_isolated(aligned, shifted, mask, state.tag_test_mode);
                state.icache_epoch = state.icache_epoch.wrapping_add(1);
                broke_block = true;
            } else {
                let mem = bus.read32(aligned);
                let out = (mem & !mask) | shifted;
                bus.write32(aligned, out);
                store_span = Some(StoreSpan::range(aligned, aligned.wrapping_add(3)));
            }
            advance_normal(state, cur_next_pc);
        }
        OpKind::Swr => {
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            if state.cop0.in_user_mode() && addr >= 0x8000_0000 {
                state.cop0.bad_vaddr = addr;
                raise!(ExceptionCode::AddressErrorStore, 0, false);
            }
            let aligned = addr & !3;
            if state.cop0.check_data_breakpoint(aligned, true) {
                raise!(ExceptionCode::Breakpoint, 0, true);
            }
            let rt = state.read_gpr(op.b);
            let (mask, shifted) = match addr & 3 {
                0 => (0xFFFF_FFFFu32, rt),
                1 => (0xFFFF_FF00u32, rt << 8),
                2 => (0xFFFF_0000u32, rt << 16),
                _ => (0xFF00_0000u32, rt << 24),
            };
            if load_is_isolated(state, aligned) {
                state
                    .icache
                    .write_isolated(aligned, shifted, mask, state.tag_test_mode);
                state.icache_epoch = state.icache_epoch.wrapping_add(1);
                broke_block = true;
            } else {
                let mem = bus.read32(aligned);
                let out = (mem & !mask) | shifted;
                bus.write32(aligned, out);
                store_span = Some(StoreSpan::range(aligned, aligned.wrapping_add(3)));
            }
            advance_normal(state, cur_next_pc);
        }
        OpKind::Syscall => {
            commit_load_delay(state, pending_reg, pending_val);
            advance_normal(state, cur_next_pc);
            if bus.on_syscall(op.imm, state) {
                state.advance_cycles(cycles);
                return ExecResult::control(cycles, false);
            }
            state.cop0.update_irq_line(bus.irq_pending());
            state.raise_exception(
                ExceptionCode::Syscall,
                ExceptionContext {
                    fault_pc: cur_pc,
                    in_delay_slot: cur_in_delay,
                    branch_taken: cur_branch_taken,
                    jumpdest: cur_next_pc,
                    ce: 0,
                    is_debug_break: false,
                },
            );
            state.advance_cycles(cycles);
            return ExecResult::control(cycles, false);
        }
        OpKind::Break => {
            state.cop0.update_irq_line(bus.irq_pending());
            raise!(ExceptionCode::Breakpoint, 0, false);
        }
        OpKind::Mfc0 => {
            if !state.cop0.cop0_usable() {
                raise!(ExceptionCode::CoprocessorUnusable, 0, false);
            }
            if op.c == cop0::reg::CAUSE {
                state.cop0.update_irq_line(bus.irq_pending());
            }
            let val = state.cop0.read(op.c);
            schedule_load(state, &mut pending_reg, op.b, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Mtc0 => {
            if !state.cop0.cop0_usable() {
                raise!(ExceptionCode::CoprocessorUnusable, 0, false);
            }
            let val = state.read_gpr(op.b);
            state.cop0.write(op.c, val);
            advance_normal(state, cur_next_pc);
            broke_block = true;
        }
        OpKind::Rfe => {
            if !state.cop0.cop0_usable() {
                raise!(ExceptionCode::CoprocessorUnusable, 0, false);
            }
            state.cop0.rfe();
            advance_normal(state, cur_next_pc);
            broke_block = true;
        }
        OpKind::Mfc2 => {
            if !state.cop0.cop2_usable() {
                raise!(ExceptionCode::CoprocessorUnusable, 2, false);
            }
            let val = state.gte.read_data(op.c);
            schedule_load(state, &mut pending_reg, op.b, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Cfc2 => {
            if !state.cop0.cop2_usable() {
                raise!(ExceptionCode::CoprocessorUnusable, 2, false);
            }
            let val = state.gte.read_control(op.c);
            schedule_load(state, &mut pending_reg, op.b, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Mtc2 => {
            if !state.cop0.cop2_usable() {
                raise!(ExceptionCode::CoprocessorUnusable, 2, false);
            }
            let val = state.read_gpr(op.b);
            state.gte.write_data(op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Ctc2 => {
            if !state.cop0.cop2_usable() {
                raise!(ExceptionCode::CoprocessorUnusable, 2, false);
            }
            let val = state.read_gpr(op.b);
            state.gte.write_control(op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Lwc2 => {
            if !state.cop0.cop2_usable() {
                raise!(ExceptionCode::CoprocessorUnusable, 2, false);
            }
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            if (addr & 3) != 0 || (state.cop0.in_user_mode() && addr >= 0x8000_0000) {
                state.cop0.bad_vaddr = addr;
                raise!(ExceptionCode::AddressErrorLoad, 0, false);
            }
            if state.cop0.check_data_breakpoint(addr, false) {
                raise!(ExceptionCode::Breakpoint, 0, true);
            }
            let word = if load_is_isolated(state, addr) {
                state.icache.read_isolated(addr, state.tag_test_mode)
            } else {
                bus.read32(addr)
            };
            state.gte.write_data(op.b, word);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Swc2 => {
            if !state.cop0.cop2_usable() {
                raise!(ExceptionCode::CoprocessorUnusable, 2, false);
            }
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            if (addr & 3) != 0 || (state.cop0.in_user_mode() && addr >= 0x8000_0000) {
                state.cop0.bad_vaddr = addr;
                raise!(ExceptionCode::AddressErrorStore, 0, false);
            }
            if state.cop0.check_data_breakpoint(addr, true) {
                raise!(ExceptionCode::Breakpoint, 0, true);
            }
            let val = state.gte.read_data(op.b);
            if load_is_isolated(state, addr) {
                state
                    .icache
                    .write_isolated(addr, val, 0xFFFF_FFFF, state.tag_test_mode);
                state.icache_epoch = state.icache_epoch.wrapping_add(1);
                broke_block = true;
            } else {
                bus.write32(addr, val);
                store_span = Some(StoreSpan::range(addr, addr.wrapping_add(3)));
            }
            advance_normal(state, cur_next_pc);
        }
        OpKind::GteCmd => {
            if !state.cop0.cop2_usable() {
                raise!(ExceptionCode::CoprocessorUnusable, 2, false);
            }
            let gte_cycles = state.gte.execute(op.imm);
            cycles = fetch_cycles.saturating_sub(1).saturating_add(gte_cycles);
            advance_normal(state, cur_next_pc);
        }
        _ => unreachable!(),
    }

    commit_load_delay(state, pending_reg, pending_val);
    state.advance_cycles(cycles);

    ExecResult {
        cycles,
        store: store_span,
        yielded: false,
        broke_block,
    }
}

/// Execute one pre-decoded [`DecodedOp`] against `state` and `bus`.
#[inline(always)]
pub fn execute_op<B: BusR3000a>(
    state: &mut R3000aState,
    bus: &mut B,
    op: DecodedOp,
    fetch_cycles: u32,
) -> ExecResult {
    let cur_pc = state.pc;
    let cur_in_delay = state.in_delay_slot;
    let cur_branch_taken = state.branch_taken;
    let cur_next_pc = state.next_pc;

    let mut pending_reg = state.load_delay_reg;
    let pending_val = state.load_delay_val;
    state.load_delay_reg = 0;
    state.load_delay_val = 0;

    let mut store_span: Option<StoreSpan> = None;
    let mut broke_block = false;
    let cycles = fetch_cycles;

    macro_rules! raise {
        ($code:expr, $ce:expr, $dbg:expr) => {
            return fault(
                state,
                pending_reg,
                pending_val,
                $code,
                ExceptionContext {
                    fault_pc: cur_pc,
                    in_delay_slot: cur_in_delay,
                    branch_taken: cur_branch_taken,
                    jumpdest: cur_next_pc,
                    ce: $ce,
                    is_debug_break: $dbg,
                },
                cycles,
            )
        };
    }

    match op.kind {
        OpKind::Nop => {
            advance_normal(state, cur_next_pc);
        }

        // ---- Integer ALU Immediate ----
        OpKind::Addiu => {
            let val = state.read_gpr(op.a).wrapping_add(op.imm);
            write_gpr(state, &mut pending_reg, op.b, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Slti => {
            let res = u32::from((state.read_gpr(op.a) as i32) < (op.imm as i32));
            write_gpr(state, &mut pending_reg, op.b, res);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Sltiu => {
            let res = u32::from(state.read_gpr(op.a) < op.imm);
            write_gpr(state, &mut pending_reg, op.b, res);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Andi => {
            let val = state.read_gpr(op.a) & op.imm;
            write_gpr(state, &mut pending_reg, op.b, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Ori => {
            let val = state.read_gpr(op.a) | op.imm;
            write_gpr(state, &mut pending_reg, op.b, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Xori => {
            let val = state.read_gpr(op.a) ^ op.imm;
            write_gpr(state, &mut pending_reg, op.b, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Lui => {
            write_gpr(state, &mut pending_reg, op.b, op.imm);
            advance_normal(state, cur_next_pc);
        }

        // ---- Integer ALU Register ----
        OpKind::Addu => {
            let val = state.read_gpr(op.a).wrapping_add(state.read_gpr(op.b));
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Subu => {
            let val = state.read_gpr(op.a).wrapping_sub(state.read_gpr(op.b));
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::And => {
            let val = state.read_gpr(op.a) & state.read_gpr(op.b);
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Or => {
            let val = state.read_gpr(op.a) | state.read_gpr(op.b);
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Xor => {
            let val = state.read_gpr(op.a) ^ state.read_gpr(op.b);
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Nor => {
            let val = !(state.read_gpr(op.a) | state.read_gpr(op.b));
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Slt => {
            let res = u32::from((state.read_gpr(op.a) as i32) < (state.read_gpr(op.b) as i32));
            write_gpr(state, &mut pending_reg, op.c, res);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Sltu => {
            let res = u32::from(state.read_gpr(op.a) < state.read_gpr(op.b));
            write_gpr(state, &mut pending_reg, op.c, res);
            advance_normal(state, cur_next_pc);
        }

        // ---- Shifts ----
        OpKind::Sll => {
            let val = state.read_gpr(op.b) << (op.sub & 31);
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Srl => {
            let val = state.read_gpr(op.b) >> (op.sub & 31);
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Sra => {
            let val = ((state.read_gpr(op.b) as i32) >> (op.sub & 31)) as u32;
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Sllv => {
            let sh = state.read_gpr(op.a) & 31;
            let val = state.read_gpr(op.b) << sh;
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Srlv => {
            let sh = state.read_gpr(op.a) & 31;
            let val = state.read_gpr(op.b) >> sh;
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Srav => {
            let sh = state.read_gpr(op.a) & 31;
            let val = ((state.read_gpr(op.b) as i32) >> sh) as u32;
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }

        // ---- HI / LO ----
        OpKind::Mfhi => {
            let val = state.hi;
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Mthi => {
            state.hi = state.read_gpr(op.a);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Mflo => {
            let val = state.lo;
            write_gpr(state, &mut pending_reg, op.c, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Mtlo => {
            state.lo = state.read_gpr(op.a);
            advance_normal(state, cur_next_pc);
        }

        // ---- Branches & Jumps ----
        OpKind::J => {
            let target = (cur_pc.wrapping_add(4) & 0xF000_0000) | op.imm;
            advance_branch(state, cur_next_pc, true, target);
        }
        OpKind::Jal => {
            let target = (cur_pc.wrapping_add(4) & 0xF000_0000) | op.imm;
            let link = cur_pc.wrapping_add(8);
            write_gpr(state, &mut pending_reg, 31, link);
            advance_branch(state, cur_next_pc, true, target);
        }
        OpKind::Jr => {
            let target = state.read_gpr(op.a);
            advance_branch(state, cur_next_pc, true, target);
        }
        OpKind::Jalr => {
            let target = state.read_gpr(op.a);
            let link = cur_pc.wrapping_add(8);
            write_gpr(state, &mut pending_reg, op.c, link);
            advance_branch(state, cur_next_pc, true, target);
        }
        OpKind::Beq => {
            let taken = state.read_gpr(op.a) == state.read_gpr(op.b);
            let target = cur_pc.wrapping_add(4).wrapping_add(op.imm);
            advance_branch(state, cur_next_pc, taken, target);
        }
        OpKind::Bne => {
            let taken = state.read_gpr(op.a) != state.read_gpr(op.b);
            let target = cur_pc.wrapping_add(4).wrapping_add(op.imm);
            advance_branch(state, cur_next_pc, taken, target);
        }
        OpKind::Blez => {
            let taken = (state.read_gpr(op.a) as i32) <= 0;
            let target = cur_pc.wrapping_add(4).wrapping_add(op.imm);
            advance_branch(state, cur_next_pc, taken, target);
        }
        OpKind::Bgtz => {
            let taken = (state.read_gpr(op.a) as i32) > 0;
            let target = cur_pc.wrapping_add(4).wrapping_add(op.imm);
            advance_branch(state, cur_next_pc, taken, target);
        }
        OpKind::Bcondz => {
            let rs_val = state.read_gpr(op.a) as i32;
            let bgez = (op.sub & 1) != 0;
            let link = (op.sub & 2) != 0;
            let taken = if bgez { rs_val >= 0 } else { rs_val < 0 };
            if link {
                let ret = cur_pc.wrapping_add(8);
                write_gpr(state, &mut pending_reg, 31, ret);
            }
            let target = cur_pc.wrapping_add(4).wrapping_add(op.imm);
            advance_branch(state, cur_next_pc, taken, target);
        }

        // ---- Aligned Loads (1-instruction load delay slot) ----
        OpKind::Lb => {
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            let byte = if mem_access_fast_ok(state) {
                bus.read8(addr)
            } else {
                if state.cop0.in_user_mode() && addr >= 0x8000_0000 {
                    state.cop0.bad_vaddr = addr;
                    raise!(ExceptionCode::AddressErrorLoad, 0, false);
                }
                if state.cop0.check_data_breakpoint(addr, false) {
                    raise!(ExceptionCode::Breakpoint, 0, true);
                }
                if load_is_isolated(state, addr) {
                    let w = state.icache.read_isolated(addr, state.tag_test_mode);
                    (w >> ((addr & 3) * 8)) as u8
                } else {
                    bus.read8(addr)
                }
            };
            let val = i32::from(byte as i8) as u32;
            schedule_load(state, &mut pending_reg, op.b, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Lbu => {
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            let byte = if mem_access_fast_ok(state) {
                bus.read8(addr)
            } else {
                if state.cop0.in_user_mode() && addr >= 0x8000_0000 {
                    state.cop0.bad_vaddr = addr;
                    raise!(ExceptionCode::AddressErrorLoad, 0, false);
                }
                if state.cop0.check_data_breakpoint(addr, false) {
                    raise!(ExceptionCode::Breakpoint, 0, true);
                }
                if load_is_isolated(state, addr) {
                    let w = state.icache.read_isolated(addr, state.tag_test_mode);
                    (w >> ((addr & 3) * 8)) as u8
                } else {
                    bus.read8(addr)
                }
            };
            schedule_load(state, &mut pending_reg, op.b, u32::from(byte));
            advance_normal(state, cur_next_pc);
        }
        OpKind::Lh => {
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            let half = if (addr & 1) == 0 && mem_access_fast_ok(state) {
                bus.read16(addr)
            } else {
                if (addr & 1) != 0 || (state.cop0.in_user_mode() && addr >= 0x8000_0000) {
                    state.cop0.bad_vaddr = addr;
                    raise!(ExceptionCode::AddressErrorLoad, 0, false);
                }
                if state.cop0.check_data_breakpoint(addr, false) {
                    raise!(ExceptionCode::Breakpoint, 0, true);
                }
                if load_is_isolated(state, addr) {
                    let w = state.icache.read_isolated(addr, state.tag_test_mode);
                    (w >> ((addr & 2) * 8)) as u16
                } else {
                    bus.read16(addr)
                }
            };
            let val = i32::from(half as i16) as u32;
            schedule_load(state, &mut pending_reg, op.b, val);
            advance_normal(state, cur_next_pc);
        }
        OpKind::Lhu => {
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            let half = if (addr & 1) == 0 && mem_access_fast_ok(state) {
                bus.read16(addr)
            } else {
                if (addr & 1) != 0 || (state.cop0.in_user_mode() && addr >= 0x8000_0000) {
                    state.cop0.bad_vaddr = addr;
                    raise!(ExceptionCode::AddressErrorLoad, 0, false);
                }
                if state.cop0.check_data_breakpoint(addr, false) {
                    raise!(ExceptionCode::Breakpoint, 0, true);
                }
                if load_is_isolated(state, addr) {
                    let w = state.icache.read_isolated(addr, state.tag_test_mode);
                    (w >> ((addr & 2) * 8)) as u16
                } else {
                    bus.read16(addr)
                }
            };
            schedule_load(state, &mut pending_reg, op.b, u32::from(half));
            advance_normal(state, cur_next_pc);
        }
        OpKind::Lw => {
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            let word = if (addr & 3) == 0 && mem_access_fast_ok(state) {
                bus.read32(addr)
            } else {
                if (addr & 3) != 0 || (state.cop0.in_user_mode() && addr >= 0x8000_0000) {
                    state.cop0.bad_vaddr = addr;
                    raise!(ExceptionCode::AddressErrorLoad, 0, false);
                }
                if state.cop0.check_data_breakpoint(addr, false) {
                    raise!(ExceptionCode::Breakpoint, 0, true);
                }
                if load_is_isolated(state, addr) {
                    state.icache.read_isolated(addr, state.tag_test_mode)
                } else {
                    bus.read32(addr)
                }
            };
            schedule_load(state, &mut pending_reg, op.b, word);
            advance_normal(state, cur_next_pc);
        }

        // ---- Aligned Stores ----
        OpKind::Sb => {
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            let val = state.read_gpr(op.b) as u8;
            if mem_access_fast_ok(state) {
                bus.write8(addr, val);
                store_span = Some(StoreSpan::single(addr));
            } else {
                if state.cop0.in_user_mode() && addr >= 0x8000_0000 {
                    state.cop0.bad_vaddr = addr;
                    raise!(ExceptionCode::AddressErrorStore, 0, false);
                }
                if state.cop0.check_data_breakpoint(addr, true) {
                    raise!(ExceptionCode::Breakpoint, 0, true);
                }
                if load_is_isolated(state, addr) {
                    let sh = (addr & 3) * 8;
                    state.icache.write_isolated(
                        addr,
                        u32::from(val) << sh,
                        0xFFu32 << sh,
                        state.tag_test_mode,
                    );
                    state.icache_epoch = state.icache_epoch.wrapping_add(1);
                    broke_block = true;
                } else {
                    bus.write8(addr, val);
                    store_span = Some(StoreSpan::single(addr));
                }
            }
            advance_normal(state, cur_next_pc);
        }
        OpKind::Sh => {
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            let val = state.read_gpr(op.b) as u16;
            if (addr & 1) == 0 && mem_access_fast_ok(state) {
                bus.write16(addr, val);
                store_span = Some(StoreSpan::range(addr, addr.wrapping_add(1)));
            } else {
                if (addr & 1) != 0 || (state.cop0.in_user_mode() && addr >= 0x8000_0000) {
                    state.cop0.bad_vaddr = addr;
                    raise!(ExceptionCode::AddressErrorStore, 0, false);
                }
                if state.cop0.check_data_breakpoint(addr, true) {
                    raise!(ExceptionCode::Breakpoint, 0, true);
                }
                if load_is_isolated(state, addr) {
                    let sh = (addr & 2) * 8;
                    state.icache.write_isolated(
                        addr,
                        u32::from(val) << sh,
                        0xFFFFu32 << sh,
                        state.tag_test_mode,
                    );
                    state.icache_epoch = state.icache_epoch.wrapping_add(1);
                    broke_block = true;
                } else {
                    bus.write16(addr, val);
                    store_span = Some(StoreSpan::range(addr, addr.wrapping_add(1)));
                }
            }
            advance_normal(state, cur_next_pc);
        }
        OpKind::Sw => {
            let addr = state.read_gpr(op.a).wrapping_add(op.imm);
            let val = state.read_gpr(op.b);
            if (addr & 3) == 0 && mem_access_fast_ok(state) {
                bus.write32(addr, val);
                store_span = Some(StoreSpan::range(addr, addr.wrapping_add(3)));
            } else {
                if (addr & 3) != 0 || (state.cop0.in_user_mode() && addr >= 0x8000_0000) {
                    state.cop0.bad_vaddr = addr;
                    raise!(ExceptionCode::AddressErrorStore, 0, false);
                }
                if state.cop0.check_data_breakpoint(addr, true) {
                    raise!(ExceptionCode::Breakpoint, 0, true);
                }
                if load_is_isolated(state, addr) {
                    state
                        .icache
                        .write_isolated(addr, val, 0xFFFF_FFFF, state.tag_test_mode);
                    state.icache_epoch = state.icache_epoch.wrapping_add(1);
                    broke_block = true;
                } else {
                    bus.write32(addr, val);
                    store_span = Some(StoreSpan::range(addr, addr.wrapping_add(3)));
                }
            }
            advance_normal(state, cur_next_pc);
        }

        // ---- Rare / Complex / Coprocessor Ops (out-of-line cold path) ----
        _ => {
            return execute_op_cold(
                state,
                bus,
                op,
                cur_pc,
                cur_in_delay,
                cur_branch_taken,
                cur_next_pc,
                pending_reg,
                pending_val,
                fetch_cycles,
            );
        }
    }

    commit_load_delay(state, pending_reg, pending_val);
    state.advance_cycles(cycles);

    ExecResult {
        cycles,
        store: store_span,
        yielded: false,
        broke_block,
    }
}
