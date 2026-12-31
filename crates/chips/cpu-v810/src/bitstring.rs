// SPDX-License-Identifier: MIT
//! Complete NEC V810 Bitstring Instruction engine (`opcode 0x1F`, all 12 sub-ops).
//!
//! Implements:
//! - Search instructions: `SCH0BSU` (`0x00`), `SCH0BSD` (`0x01`), `SCH1BSU` (`0x02`),
//!   `SCH1BSD` (`0x03`) with exact `r27`/`r28`/`r29`/`r30` updates and `PSW.Z` semantics.
//! - Transfer / logical instructions: `ORBSU` (`0x08`), `ANDBSU` (`0x09`), `XORBSU` (`0x0A`),
//!   `MOVBSU` (`0x0B`), `ORNBSU` (`0x0C`), `ANDNBSU` (`0x0D`), `XORNBSU` (`0x0E`),
//!   `NOTBSU` (`0x0F`) with exact `r26..r30` updates and word-aligned chunking.
//!
//! All 12 instructions are cleanly interruptible and resumable between word chunks when
//! a deliverable interrupt/NMI is asserted on the bus.

use crate::ir::{bs_subop, ExecResult, StoreSpan};
use crate::state::{psw_bit, reg, V810State};
use crate::{AccessWidth, V810Bus};

/// Execute one of the 12 NEC V810 Bitstring instructions (`subop` in `0x00..=0x03` or `0x08..=0x0F`).
pub fn execute_bitstring<B: V810Bus>(
    state: &mut V810State,
    bus: &mut B,
    subop: u8,
    old_pc: u32,
) -> ExecResult {
    match subop {
        bs_subop::SCH0BSU => execute_search(state, bus, false, true, old_pc),
        bs_subop::SCH0BSD => execute_search(state, bus, false, false, old_pc),
        bs_subop::SCH1BSU => execute_search(state, bus, true, true, old_pc),
        bs_subop::SCH1BSD => execute_search(state, bus, true, false, old_pc),
        bs_subop::ORBSU..=bs_subop::NOTBSU => execute_transfer(state, bus, subop, old_pc),
        _ => unreachable!(),
    }
}

/// Execute `SCH0BSU`, `SCH0BSD`, `SCH1BSU`, or `SCH1BSD`.
fn execute_search<B: V810Bus>(
    state: &mut V810State,
    bus: &mut B,
    search_one: bool,
    upward: bool,
    old_pc: u32,
) -> ExecResult {
    let mut len = state.gpr[reg::R28];
    if len == 0 {
        state.bitstring_resume_pc = None;
        state.psw |= psw_bit::Z;
        state.pc = old_pc.wrapping_add(2);
        return ExecResult {
            cycles: 5,
            store: None,
            chcw_changed: false,
            yielded: false,
            exited_block: false,
        };
    }

    let resuming = state.bitstring_resume_pc == Some(old_pc);
    let mut skipped = if resuming { state.gpr[reg::R29] } else { 0 };
    let mut off = state.gpr[reg::R27] & 31;
    let mut addr = state.gpr[reg::R30] & !3;
    let mut cycles = 5u32;

    loop {
        let wait = bus.wait_cycles(addr, AccessWidth::Word, false);
        let raw_word = bus.read32(addr);
        cycles = cycles.saturating_add(9u32.saturating_add(wait));

        let word = if search_one { raw_word } else { !raw_word };

        if upward {
            let max_in_word = 32 - off;
            let rem = if len < max_in_word { len } else { max_in_word };
            let mask = if rem == 32 {
                u32::MAX
            } else {
                (1u32 << rem) - 1
            };
            let masked = (word >> off) & mask;

            if masked != 0 {
                let skip = masked.trailing_zeros();
                let consumed = skip + 1;
                skipped = skipped.wrapping_add(skip);
                len -= consumed;
                let next_off = off + consumed;
                if next_off < 32 {
                    off = next_off;
                } else {
                    off = 0;
                    addr = addr.wrapping_add(4);
                }

                state.gpr[reg::R27] = off;
                state.gpr[reg::R28] = len;
                state.gpr[reg::R29] = skipped;
                state.gpr[reg::R30] = addr;
                state.psw &= !psw_bit::Z;
                state.bitstring_resume_pc = None;
                state.pc = old_pc.wrapping_add(2);
                return ExecResult {
                    cycles,
                    store: None,
                    chcw_changed: false,
                    yielded: false,
                    exited_block: false,
                };
            }

            skipped = skipped.wrapping_add(rem);
            len -= rem;
            let next_off = off + rem;
            if next_off < 32 {
                off = next_off;
            } else {
                off = 0;
                addr = addr.wrapping_add(4);
            }
        } else {
            let max_in_word = off + 1;
            let rem = if len < max_in_word { len } else { max_in_word };
            let mask = if rem == 32 {
                u32::MAX
            } else {
                u32::MAX << (32 - rem)
            };
            let masked = (word << (31 - off)) & mask;

            if masked != 0 {
                let skip = masked.leading_zeros();
                let consumed = skip + 1;
                skipped = skipped.wrapping_add(skip);
                len -= consumed;
                if consumed <= off {
                    off -= consumed;
                } else {
                    off = 31;
                    addr = addr.wrapping_sub(4);
                }

                state.gpr[reg::R27] = off;
                state.gpr[reg::R28] = len;
                state.gpr[reg::R29] = skipped;
                state.gpr[reg::R30] = addr;
                state.psw &= !psw_bit::Z;
                state.bitstring_resume_pc = None;
                state.pc = old_pc.wrapping_add(2);
                return ExecResult {
                    cycles,
                    store: None,
                    chcw_changed: false,
                    yielded: false,
                    exited_block: false,
                };
            }

            skipped = skipped.wrapping_add(rem);
            len -= rem;
            if rem <= off {
                off -= rem;
            } else {
                off = 31;
                addr = addr.wrapping_sub(4);
            }
        }

        if len == 0 {
            state.gpr[reg::R27] = off;
            state.gpr[reg::R28] = 0;
            state.gpr[reg::R29] = skipped;
            state.gpr[reg::R30] = addr;
            state.psw |= psw_bit::Z;
            state.bitstring_resume_pc = None;
            state.pc = old_pc.wrapping_add(2);
            return ExecResult {
                cycles,
                store: None,
                chcw_changed: false,
                yielded: false,
                exited_block: false,
            };
        }

        // Check for mid-instruction interruptibility between word chunks.
        if state.has_deliverable_interrupt(bus) {
            state.gpr[reg::R27] = off;
            state.gpr[reg::R28] = len;
            state.gpr[reg::R29] = skipped;
            state.gpr[reg::R30] = addr;
            state.bitstring_resume_pc = Some(old_pc);
            state.pc = old_pc;
            return ExecResult {
                cycles,
                store: None,
                chcw_changed: false,
                yielded: false,
                exited_block: true,
            };
        }
    }
}

/// Execute `ORBSU`, `ANDBSU`, `XORBSU`, `MOVBSU`, `ORNBSU`, `ANDNBSU`, `XORNBSU`, or `NOTBSU`.
fn execute_transfer<B: V810Bus>(
    state: &mut V810State,
    bus: &mut B,
    subop: u8,
    old_pc: u32,
) -> ExecResult {
    let mut len = state.gpr[reg::R28];
    if len == 0 {
        state.bitstring_resume_pc = None;
        state.pc = old_pc.wrapping_add(2);
        return ExecResult {
            cycles: 5,
            store: None,
            chcw_changed: false,
            yielded: false,
            exited_block: false,
        };
    }

    let mut dst_off = state.gpr[reg::R26] & 31;
    let mut src_off = state.gpr[reg::R27] & 31;
    let mut dst_addr = state.gpr[reg::R29] & !3;
    let mut src_addr = state.gpr[reg::R30] & !3;
    let mut cycles = 5u32;

    let mut min_written = u32::MAX;
    let mut max_written = 0u32;

    let needs_dst_bits = !matches!(subop, bs_subop::MOVBSU | bs_subop::NOTBSU);

    loop {
        let src_avail = 32 - src_off;
        let dst_avail = 32 - dst_off;
        let min_avail = if src_avail < dst_avail {
            src_avail
        } else {
            dst_avail
        };
        let chunk = if len < min_avail { len } else { min_avail };
        let mask = if chunk == 32 {
            u32::MAX
        } else {
            (1u32 << chunk) - 1
        };

        let src_wait = bus.wait_cycles(src_addr, AccessWidth::Word, false);
        let src_word = bus.read32(src_addr);

        let dst_word = if chunk < 32 || needs_dst_bits {
            let dst_rwait = bus.wait_cycles(dst_addr, AccessWidth::Word, false);
            cycles = cycles.saturating_add(dst_rwait);
            bus.read32(dst_addr)
        } else {
            0
        };

        let src_bits = (src_word >> src_off) & mask;
        let dst_bits = (dst_word >> dst_off) & mask;

        let out_bits = match subop {
            bs_subop::ORBSU => dst_bits | src_bits,
            bs_subop::ANDBSU => dst_bits & src_bits,
            bs_subop::XORBSU => dst_bits ^ src_bits,
            bs_subop::MOVBSU => src_bits,
            bs_subop::ORNBSU => dst_bits | (!src_bits & mask),
            bs_subop::ANDNBSU => dst_bits & (!src_bits & mask),
            bs_subop::XORNBSU => dst_bits ^ (!src_bits & mask),
            bs_subop::NOTBSU => !src_bits & mask,
            _ => unreachable!(),
        };

        let new_dst = if chunk == 32 {
            out_bits
        } else {
            (dst_word & !(mask << dst_off)) | (out_bits << dst_off)
        };

        let dst_wwait = bus.wait_cycles(dst_addr, AccessWidth::Word, true);
        bus.write32(dst_addr, new_dst);
        cycles = cycles.saturating_add(12u32.saturating_add(src_wait).saturating_add(dst_wwait));

        let end_byte = dst_addr.wrapping_add(3);
        if dst_addr < min_written {
            min_written = dst_addr;
        }
        if end_byte > max_written {
            max_written = end_byte;
        }

        len -= chunk;
        src_off += chunk;
        if src_off == 32 {
            src_off = 0;
            src_addr = src_addr.wrapping_add(4);
        }
        dst_off += chunk;
        if dst_off == 32 {
            dst_off = 0;
            dst_addr = dst_addr.wrapping_add(4);
        }

        if len == 0 {
            state.gpr[reg::R26] = dst_off;
            state.gpr[reg::R27] = src_off;
            state.gpr[reg::R28] = 0;
            state.gpr[reg::R29] = dst_addr;
            state.gpr[reg::R30] = src_addr;
            state.bitstring_resume_pc = None;
            state.pc = old_pc.wrapping_add(2);
            return ExecResult {
                cycles,
                store: Some(StoreSpan::range(min_written, max_written)),
                chcw_changed: false,
                yielded: false,
                exited_block: false,
            };
        }

        // Check for mid-instruction interruptibility between chunks.
        if state.has_deliverable_interrupt(bus) {
            state.gpr[reg::R26] = dst_off;
            state.gpr[reg::R27] = src_off;
            state.gpr[reg::R28] = len;
            state.gpr[reg::R29] = dst_addr;
            state.gpr[reg::R30] = src_addr;
            state.bitstring_resume_pc = Some(old_pc);
            state.pc = old_pc;
            return ExecResult {
                cycles,
                store: Some(StoreSpan::range(min_written, max_written)),
                chcw_changed: false,
                yielded: false,
                exited_block: true,
            };
        }
    }
}
