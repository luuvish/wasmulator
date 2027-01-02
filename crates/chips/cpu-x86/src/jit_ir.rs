// SPDX-License-Identifier: MIT
//! Shared x86 -> ISA-agnostic [`JitIrBlock`] lowerer and context ABI helpers
//! powering BOTH Stage 2A (`wasmulator-jit-wasm`) and Stage 2B Cranelift native
//! JIT (`wasmulator-jit-native`) with 100% bit-exact parity against
//! [`crate::InterpreterExecutor`] and Stage 1 [`crate::DecodedBlockCache`].
//!
//! Preserves `#![forbid(unsafe_code)]` and `#![no_std]` (with `alloc`).

#![cfg(any(feature = "jit-wasm", feature = "native-jit"))]

#[cfg(all(not(feature = "jit-wasm"), feature = "native-jit"))]
pub(crate) use wasmulator_jit_native::{JitContextLayout, JitIrBlock, JitMemoryBus, JitOp, VReg};
#[cfg(feature = "jit-wasm")]
pub(crate) use wasmulator_jit_wasm::{JitContextLayout, JitIrBlock, JitMemoryBus, JitOp, VReg};

use crate::bus::X86Bus;
use crate::decode::DecodedInsn;
use crate::ir::DecodedBlock;
use crate::jit_lower::{ctx_off, lower_single_insn, JitIrOp, JitWidth};
use crate::state::{eflags, reg, seg, CpuModel, X86State};

/// Linear-memory ABI layout shared between [`crate::X86JitContext`],
/// `wasmulator-jit-wasm`, and `wasmulator-jit-native`.
pub const X86_JIT_LAYOUT: JitContextLayout = JitContextLayout {
    ctx_size: ctx_off::SIZE,
    pc_off: ctx_off::EIP,
    store_flag_off: ctx_off::STORE_FLAG,
    store_min_off: ctx_off::STORE_MIN,
    store_max_off: ctx_off::STORE_MAX,
    block_page_off: ctx_off::BLOCK_PAGE,
};

// Virtual register allocation for x86 -> JitIrBlock lowering (14 of 16 VRegs used).
const R_A: VReg = VReg(0);
const R_B: VReg = VReg(1);
const R_RES: VReg = VReg(2);
const R_FL: VReg = VReg(3);
const R_T0: VReg = VReg(4);
const R_T1: VReg = VReg(5);
const R_T2: VReg = VReg(6);
const R_T3: VReg = VReg(7);
const R_T4: VReg = VReg(8);
const R_T5: VReg = VReg(9);
const R_T6: VReg = VReg(10);
const R_ADDR: VReg = VReg(11);
const R_EA_TMP: VReg = VReg(12);
const R_EA_TMP2: VReg = VReg(13);

/// Static-dispatch adapter bridging [`X86Bus`] to [`JitMemoryBus`].
pub(crate) struct X86JitBusAdapter<'a, B: X86Bus>(pub(crate) &'a mut B);

impl<B: X86Bus> JitMemoryBus for X86JitBusAdapter<'_, B> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        self.0.read8(addr)
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        self.0.read16(addr)
    }

    #[inline]
    fn read32(&mut self, addr: u32) -> u32 {
        self.0.read32(addr)
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        self.0.write8(addr, val);
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        self.0.write16(addr, val);
    }

    #[inline]
    fn write32(&mut self, addr: u32, val: u32) {
        self.0.write32(addr, val);
    }
}

/// Per-slot metadata ensuring exact virtual-EIP, mode, segment-limit, segment-permission,
/// and cycle-budget parity before invoking a cached Stage 2A or Stage 2B compiled block.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct JitSlotMeta {
    pub(crate) valid: bool,
    pub(crate) phys_pc: u32,
    pub(crate) start_eip: u32,
    pub(crate) mode_key: u32,
    pub(crate) cs_limit: u32,
    /// Minimum remaining cycle budget strictly required so every instruction in
    /// the compiled block would also execute in [`crate::InterpreterExecutor`].
    pub(crate) min_budget_required: u32,
    /// Bitmask of segments (`0..6`) read by guest memory ops inside this block.
    pub(crate) read_seg_mask: u8,
    /// Bitmask of segments (`0..6`) written by guest memory ops inside this block.
    pub(crate) write_seg_mask: u8,
}

impl JitSlotMeta {
    #[inline(always)]
    pub(crate) const fn uses_memory(self) -> bool {
        (self.read_seg_mask | self.write_seg_mask) != 0
    }
}

/// Result of lowering a Stage 1 [`DecodedBlock`] to a shared [`JitIrBlock`].
pub(crate) struct LoweredJitBlock {
    pub(crate) ir: JitIrBlock,
    pub(crate) min_budget_required: u32,
    pub(crate) read_seg_mask: u8,
    pub(crate) write_seg_mask: u8,
    #[cfg_attr(not(feature = "native-jit"), allow(dead_code))]
    pub(crate) code_len_bytes: u16,
}

/// Returns the effective segment byte limit for `seg_idx` in the current CPU mode.
#[inline(always)]
pub(crate) const fn effective_seg_limit(state: &X86State, seg_idx: usize) -> u32 {
    if (!state.is_pm() && state.model.is_real_mode_only()) || state.is_v86() {
        0xFFFF
    } else {
        state.segs[seg_idx].limit
    }
}

/// Checks whether all segments touched by a compiled JIT block (`read_seg_mask`,
/// `write_seg_mask`) satisfy non-faulting preconditions (paging off, valid, present,
/// non-expand-down, readable/writable as required, and effective limit `>= 3`).
#[inline]
pub(crate) fn segments_eligible_for_jit(
    state: &X86State,
    read_seg_mask: u8,
    write_seg_mask: u8,
) -> bool {
    let all = read_seg_mask | write_seg_mask;
    if all == 0 {
        return true;
    }
    if state.is_paging() {
        return false;
    }
    let pm_strict = state.is_pm() && !state.is_v86();
    for s_idx in 0..6usize {
        let bit = 1u8 << s_idx;
        if (all & bit) == 0 {
            continue;
        }
        let s = state.segs[s_idx];
        let lim = effective_seg_limit(state, s_idx);
        if lim < 3 {
            return false;
        }
        if pm_strict {
            if !s.valid || !s.is_present() || s.is_expand_down() {
                return false;
            }
            if (read_seg_mask & bit) != 0 && !s.is_readable() {
                return false;
            }
            if (write_seg_mask & bit) != 0 && !s.is_writable() {
                return false;
            }
        }
    }
    true
}

/// Synchronizes active CPU registers (and segment bases/limits when `include_segs`
/// is `true`) into `ctx_buf`.
#[inline]
pub(crate) fn pack_state_to_ctx(
    state: &X86State,
    ctx_buf: &mut [u8; ctx_off::SIZE],
    include_segs: bool,
) {
    for (i, &g) in state.gpr.iter().enumerate() {
        let off = i * 4;
        ctx_buf[off..off + 4].copy_from_slice(&g.to_le_bytes());
    }
    ctx_buf[32..36].copy_from_slice(&state.eip.to_le_bytes());
    ctx_buf[36..40].copy_from_slice(&state.eflags.to_le_bytes());
    if include_segs {
        for s_idx in 0..6usize {
            let b_off = (ctx_off::SEG_BASE as usize) + s_idx * 4;
            let l_off = (ctx_off::SEG_LIMIT as usize) + s_idx * 4;
            ctx_buf[b_off..b_off + 4].copy_from_slice(&state.segs[s_idx].base.to_le_bytes());
            let lim = effective_seg_limit(state, s_idx);
            ctx_buf[l_off..l_off + 4].copy_from_slice(&lim.to_le_bytes());
        }
    }
}

/// Commits modified GPRs, `EIP`, `EFLAGS`, and `cycles` back into [`X86State`].
#[inline]
pub(crate) fn unpack_ctx_to_state(
    ctx_buf: &[u8; ctx_off::SIZE],
    state: &mut X86State,
    next_pc: u32,
    cycles: u32,
) {
    for (i, g) in state.gpr.iter_mut().enumerate() {
        let off = i * 4;
        *g = u32::from_le_bytes([
            ctx_buf[off],
            ctx_buf[off + 1],
            ctx_buf[off + 2],
            ctx_buf[off + 3],
        ]);
    }
    let out_eflags = u32::from_le_bytes([ctx_buf[36], ctx_buf[37], ctx_buf[38], ctx_buf[39]]);
    state.eip = next_pc;
    state.eflags = state.normalize_eflags(out_eflags & !eflags::RF);
    state.cycles = state.cycles.wrapping_add(u64::from(cycles));
}

// ============================================================================
// Virtual-Register Load / Store & Flag Computation Primitives
// ============================================================================

/// Emits a read of x86 GPR `reg` at `width` into virtual register `dst`.
fn emit_load_gpr(ir: &mut JitIrBlock, dst: VReg, reg_idx: u8, width: JitWidth) {
    match width {
        JitWidth::U8 => {
            let off = if reg_idx < 4 {
                ctx_off::GPR_BASE + u32::from(reg_idx) * 4
            } else {
                ctx_off::GPR_BASE + u32::from(reg_idx - 4) * 4 + 1
            };
            ir.push(JitOp::LoadCtx8U { dst, offset: off });
        }
        JitWidth::U16 => {
            ir.push(JitOp::LoadCtx16U {
                dst,
                offset: ctx_off::GPR_BASE + u32::from(reg_idx & 7) * 4,
            });
        }
        JitWidth::U32 => {
            ir.push(JitOp::LoadCtx32 {
                dst,
                offset: ctx_off::GPR_BASE + u32::from(reg_idx & 7) * 4,
            });
        }
    }
}

/// Emits a write of virtual register `src` into x86 GPR `reg` at `width`.
fn emit_store_gpr(ir: &mut JitIrBlock, reg_idx: u8, width: JitWidth, src: VReg) {
    match width {
        JitWidth::U8 => {
            let off = if reg_idx < 4 {
                ctx_off::GPR_BASE + u32::from(reg_idx) * 4
            } else {
                ctx_off::GPR_BASE + u32::from(reg_idx - 4) * 4 + 1
            };
            ir.push(JitOp::StoreCtx8 { offset: off, src });
        }
        JitWidth::U16 => {
            ir.push(JitOp::StoreCtx16 {
                offset: ctx_off::GPR_BASE + u32::from(reg_idx & 7) * 4,
                src,
            });
        }
        JitWidth::U32 => {
            ir.push(JitOp::StoreCtx32 {
                offset: ctx_off::GPR_BASE + u32::from(reg_idx & 7) * 4,
                src,
            });
        }
    }
}

/// Computes `SF | ZF | PF` for `R_RES` (already masked to `width`) into `R_T0`.
/// Clobbers `R_T0`, `R_T1`, `R_T2`. Preserves `R_T3..=R_T6`.
fn emit_szp(ir: &mut JitIrBlock, width: JitWidth) {
    // SF (bit 7 = 0x80)
    match width {
        JitWidth::U8 => {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0x80,
            });
            ir.push(JitOp::And32 {
                dst: R_T0,
                lhs: R_RES,
                rhs: R_T1,
            });
        }
        JitWidth::U16 => {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 8,
            });
            ir.push(JitOp::ShrU32 {
                dst: R_T0,
                lhs: R_RES,
                rhs: R_T1,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0x80,
            });
            ir.push(JitOp::And32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T1,
            });
        }
        JitWidth::U32 => {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 24,
            });
            ir.push(JitOp::ShrU32 {
                dst: R_T0,
                lhs: R_RES,
                rhs: R_T1,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0x80,
            });
            ir.push(JitOp::And32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T1,
            });
        }
    }

    // ZF (bit 6 = 0x40)
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 0,
    });
    ir.push(JitOp::Eq32 {
        dst: R_T2,
        lhs: R_RES,
        rhs: R_T1,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 6,
    });
    ir.push(JitOp::Shl32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_T0,
        lhs: R_T0,
        rhs: R_T2,
    });

    // PF (bit 2 = 0x04): even parity of low 8 bits
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 0xFF,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_RES,
        rhs: R_T1,
    });
    ir.push(JitOp::Popcnt32 {
        dst: R_T2,
        src: R_T2,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 1,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 2,
    });
    ir.push(JitOp::Shl32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_T0,
        lhs: R_T0,
        rhs: R_T2,
    });
}

/// Replaces arithmetic flags (`ARITH_MASK`) in `R_FL` with `R_T0`.
fn emit_replace_arith(ir: &mut JitIrBlock) {
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: !eflags::ARITH_MASK,
    });
    ir.push(JitOp::And32 {
        dst: R_FL,
        lhs: R_FL,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_FL,
        lhs: R_FL,
        rhs: R_T0,
    });
}

/// Emits x86 `ADD`/`ADC`/`INC` on `R_A` and `R_B` at `width`, writing masked result to `R_RES`
/// and updating `R_FL` (optionally preserving `CF` for `INC`).
fn emit_add_flags(ir: &mut JitIrBlock, width: JitWidth, with_carry: bool, preserve_cf: bool) {
    if preserve_cf {
        ir.push(JitOp::Const32 {
            dst: R_T1,
            value: eflags::CF,
        });
        ir.push(JitOp::And32 {
            dst: R_T6,
            lhs: R_FL,
            rhs: R_T1,
        });
    }

    let (sign_shift, cf_reg) = match width {
        JitWidth::U8 => {
            ir.push(JitOp::Add32 {
                dst: R_T5,
                lhs: R_A,
                rhs: R_B,
            });
            if with_carry {
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_FL,
                    rhs: R_T1,
                });
                ir.push(JitOp::Add32 {
                    dst: R_T5,
                    lhs: R_T5,
                    rhs: R_T4,
                });
            }
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0xFF,
            });
            ir.push(JitOp::And32 {
                dst: R_RES,
                lhs: R_T5,
                rhs: R_T1,
            });
            ir.push(JitOp::GtU32 {
                dst: R_T4,
                lhs: R_T5,
                rhs: R_T1,
            });
            (7u32, R_T4)
        }
        JitWidth::U16 => {
            ir.push(JitOp::Add32 {
                dst: R_T5,
                lhs: R_A,
                rhs: R_B,
            });
            if with_carry {
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_FL,
                    rhs: R_T1,
                });
                ir.push(JitOp::Add32 {
                    dst: R_T5,
                    lhs: R_T5,
                    rhs: R_T4,
                });
            }
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0xFFFF,
            });
            ir.push(JitOp::And32 {
                dst: R_RES,
                lhs: R_T5,
                rhs: R_T1,
            });
            ir.push(JitOp::GtU32 {
                dst: R_T4,
                lhs: R_T5,
                rhs: R_T1,
            });
            (15u32, R_T4)
        }
        JitWidth::U32 => {
            ir.push(JitOp::ExtendU32To64 {
                dst: R_T1,
                src: R_A,
            });
            ir.push(JitOp::ExtendU32To64 {
                dst: R_T2,
                src: R_B,
            });
            ir.push(JitOp::Add64 {
                dst: R_T3,
                lhs: R_T1,
                rhs: R_T2,
            });
            if with_carry {
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_FL,
                    rhs: R_T1,
                });
                ir.push(JitOp::ExtendU32To64 {
                    dst: R_T2,
                    src: R_T4,
                });
                ir.push(JitOp::Add64 {
                    dst: R_T3,
                    lhs: R_T3,
                    rhs: R_T2,
                });
            }
            ir.push(JitOp::Wrap64To32 {
                dst: R_RES,
                src: R_T3,
            });
            ir.push(JitOp::Const64 {
                dst: R_T2,
                value: 32,
            });
            ir.push(JitOp::ShrU64 {
                dst: R_T3,
                lhs: R_T3,
                rhs: R_T2,
            });
            ir.push(JitOp::Wrap64To32 {
                dst: R_T4,
                src: R_T3,
            });
            (31u32, R_T4)
        }
    };

    emit_szp(ir, width);

    if preserve_cf {
        ir.push(JitOp::Or32 {
            dst: R_T0,
            lhs: R_T0,
            rhs: R_T6,
        });
    } else {
        ir.push(JitOp::Or32 {
            dst: R_T0,
            lhs: R_T0,
            rhs: cf_reg,
        });
    }

    // AF = (a ^ b ^ res) & 0x10
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_A,
        rhs: R_B,
    });
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_RES,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 0x10,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_T0,
        lhs: R_T0,
        rhs: R_T2,
    });

    // OF = ((((a ^ res) & (b ^ res)) >> sign_shift) & 1) << 11
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_A,
        rhs: R_RES,
    });
    ir.push(JitOp::Xor32 {
        dst: R_T3,
        lhs: R_B,
        rhs: R_RES,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T3,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: sign_shift,
    });
    ir.push(JitOp::ShrU32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 1,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 11,
    });
    ir.push(JitOp::Shl32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_T0,
        lhs: R_T0,
        rhs: R_T2,
    });

    emit_replace_arith(ir);
}

/// Emits x86 `SUB`/`SBB`/`CMP`/`DEC`/`NEG` on `R_A` and `R_B` at `width`.
fn emit_sub_flags(ir: &mut JitIrBlock, width: JitWidth, with_borrow: bool, preserve_cf: bool) {
    if preserve_cf {
        ir.push(JitOp::Const32 {
            dst: R_T1,
            value: eflags::CF,
        });
        ir.push(JitOp::And32 {
            dst: R_T6,
            lhs: R_FL,
            rhs: R_T1,
        });
    }

    let (sign_shift, cf_reg) = match width {
        JitWidth::U8 => {
            ir.push(JitOp::Sub32 {
                dst: R_T5,
                lhs: R_A,
                rhs: R_B,
            });
            if with_borrow {
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_FL,
                    rhs: R_T1,
                });
                ir.push(JitOp::Sub32 {
                    dst: R_T5,
                    lhs: R_T5,
                    rhs: R_T4,
                });
            }
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0xFF,
            });
            ir.push(JitOp::And32 {
                dst: R_RES,
                lhs: R_T5,
                rhs: R_T1,
            });
            ir.push(JitOp::GtU32 {
                dst: R_T4,
                lhs: R_T5,
                rhs: R_T1,
            });
            (7u32, R_T4)
        }
        JitWidth::U16 => {
            ir.push(JitOp::Sub32 {
                dst: R_T5,
                lhs: R_A,
                rhs: R_B,
            });
            if with_borrow {
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_FL,
                    rhs: R_T1,
                });
                ir.push(JitOp::Sub32 {
                    dst: R_T5,
                    lhs: R_T5,
                    rhs: R_T4,
                });
            }
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0xFFFF,
            });
            ir.push(JitOp::And32 {
                dst: R_RES,
                lhs: R_T5,
                rhs: R_T1,
            });
            ir.push(JitOp::GtU32 {
                dst: R_T4,
                lhs: R_T5,
                rhs: R_T1,
            });
            (15u32, R_T4)
        }
        JitWidth::U32 => {
            ir.push(JitOp::ExtendU32To64 {
                dst: R_T1,
                src: R_A,
            });
            ir.push(JitOp::ExtendU32To64 {
                dst: R_T2,
                src: R_B,
            });
            ir.push(JitOp::Sub64 {
                dst: R_T3,
                lhs: R_T1,
                rhs: R_T2,
            });
            if with_borrow {
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_FL,
                    rhs: R_T1,
                });
                ir.push(JitOp::ExtendU32To64 {
                    dst: R_T2,
                    src: R_T4,
                });
                ir.push(JitOp::Sub64 {
                    dst: R_T3,
                    lhs: R_T3,
                    rhs: R_T2,
                });
            }
            ir.push(JitOp::Wrap64To32 {
                dst: R_RES,
                src: R_T3,
            });
            ir.push(JitOp::Const64 {
                dst: R_T1,
                value: 32,
            });
            ir.push(JitOp::ShrU64 {
                dst: R_T3,
                lhs: R_T3,
                rhs: R_T1,
            });
            ir.push(JitOp::Wrap64To32 {
                dst: R_T4,
                src: R_T3,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 0,
            });
            ir.push(JitOp::Ne32 {
                dst: R_T4,
                lhs: R_T4,
                rhs: R_T1,
            });
            (31u32, R_T4)
        }
    };

    emit_szp(ir, width);

    if preserve_cf {
        ir.push(JitOp::Or32 {
            dst: R_T0,
            lhs: R_T0,
            rhs: R_T6,
        });
    } else {
        ir.push(JitOp::Or32 {
            dst: R_T0,
            lhs: R_T0,
            rhs: cf_reg,
        });
    }

    // AF = (a ^ b ^ res) & 0x10
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_A,
        rhs: R_B,
    });
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_RES,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 0x10,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_T0,
        lhs: R_T0,
        rhs: R_T2,
    });

    // OF = ((((a ^ b) & (a ^ res)) >> sign_shift) & 1) << 11
    ir.push(JitOp::Xor32 {
        dst: R_T2,
        lhs: R_A,
        rhs: R_B,
    });
    ir.push(JitOp::Xor32 {
        dst: R_T3,
        lhs: R_A,
        rhs: R_RES,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T3,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: sign_shift,
    });
    ir.push(JitOp::ShrU32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 1,
    });
    ir.push(JitOp::And32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 11,
    });
    ir.push(JitOp::Shl32 {
        dst: R_T2,
        lhs: R_T2,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_T0,
        lhs: R_T0,
        rhs: R_T2,
    });

    emit_replace_arith(ir);
}

/// Emits x86 ALU op (`0=ADD, 1=OR, 2=ADC, 3=SBB, 4=AND, 5=SUB, 6=XOR, 7=CMP`) on `R_A`, `R_B`.
fn emit_alu_op(ir: &mut JitIrBlock, alu_op: u8, width: JitWidth) {
    match alu_op {
        0 => emit_add_flags(ir, width, false, false),
        1 => {
            ir.push(JitOp::Or32 {
                dst: R_RES,
                lhs: R_A,
                rhs: R_B,
            });
            emit_szp(ir, width);
            emit_replace_arith(ir);
        }
        2 => emit_add_flags(ir, width, true, false),
        3 => emit_sub_flags(ir, width, true, false),
        4 => {
            ir.push(JitOp::And32 {
                dst: R_RES,
                lhs: R_A,
                rhs: R_B,
            });
            emit_szp(ir, width);
            emit_replace_arith(ir);
        }
        5 | 7 => emit_sub_flags(ir, width, false, false),
        _ => {
            ir.push(JitOp::Xor32 {
                dst: R_RES,
                lhs: R_A,
                rhs: R_B,
            });
            emit_szp(ir, width);
            emit_replace_arith(ir);
        }
    }
}

/// Evaluates x86 4-bit condition code `cc` (`0..=15`) from `R_FL` into `R_T0` (`0` or `1`).
fn emit_eval_cc(ir: &mut JitIrBlock, cc: u8) {
    let shift_bit = |ir: &mut JitIrBlock, dst: VReg, bit: u32| {
        if bit > 0 {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: bit,
            });
            ir.push(JitOp::ShrU32 {
                dst,
                lhs: R_FL,
                rhs: R_T1,
            });
        } else {
            ir.push(JitOp::Mov32 { dst, src: R_FL });
        }
        ir.push(JitOp::Const32 {
            dst: R_T1,
            value: 1,
        });
        ir.push(JitOp::And32 {
            dst,
            lhs: dst,
            rhs: R_T1,
        });
    };

    match cc & 0x0E {
        0x0 => shift_bit(ir, R_T0, 11), // OF
        0x2 => shift_bit(ir, R_T0, 0),  // CF
        0x4 => shift_bit(ir, R_T0, 6),  // ZF
        0x6 => {
            shift_bit(ir, R_T0, 0);
            shift_bit(ir, R_T2, 6);
            ir.push(JitOp::Or32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T2,
            });
        }
        0x8 => shift_bit(ir, R_T0, 7), // SF
        0xA => shift_bit(ir, R_T0, 2), // PF
        0xC => {
            shift_bit(ir, R_T0, 7);
            shift_bit(ir, R_T2, 11);
            ir.push(JitOp::Xor32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T2,
            });
        }
        _ => {
            shift_bit(ir, R_T0, 7);
            shift_bit(ir, R_T2, 11);
            ir.push(JitOp::Xor32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T2,
            });
            shift_bit(ir, R_T2, 6);
            ir.push(JitOp::Or32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T2,
            });
        }
    }

    if (cc & 1) != 0 {
        ir.push(JitOp::Const32 {
            dst: R_T1,
            value: 1,
        });
        ir.push(JitOp::Xor32 {
            dst: R_T0,
            lhs: R_T0,
            rhs: R_T1,
        });
    }
}

// ============================================================================
// Effective Address & Guarded Segment-to-Physical Translation Helpers
// ============================================================================

/// Computes `(seg_idx, offset_in_R_ADDR)` matching [`X86State::compute_ea`] bit-for-bit.
/// Uses `R_ADDR` and `R_EA_TMP` only.
fn emit_compute_ea(ir: &mut JitIrBlock, insn: DecodedInsn) -> usize {
    let m = insn.modrm >> 6;
    let rm = insn.modrm & 7;

    let default_seg = if insn.addr32 {
        if rm == 4 {
            let scale = insn.sib >> 6;
            let index = (insn.sib >> 3) & 7;
            let base = insn.sib & 7;
            let dseg = if base == 5 && m == 0 {
                ir.push(JitOp::Const32 {
                    dst: R_ADDR,
                    value: insn.disp,
                });
                seg::DS
            } else {
                emit_load_gpr(ir, R_ADDR, base, JitWidth::U32);
                if insn.disp != 0 {
                    ir.push(JitOp::Const32 {
                        dst: R_EA_TMP,
                        value: insn.disp,
                    });
                    ir.push(JitOp::Add32 {
                        dst: R_ADDR,
                        lhs: R_ADDR,
                        rhs: R_EA_TMP,
                    });
                }
                if base == 4 || base == 5 {
                    seg::SS
                } else {
                    seg::DS
                }
            };
            if index != 4 {
                emit_load_gpr(ir, R_EA_TMP, index, JitWidth::U32);
                if scale != 0 {
                    ir.push(JitOp::Const32 {
                        dst: R_EA_TMP2,
                        value: u32::from(scale),
                    });
                    ir.push(JitOp::Shl32 {
                        dst: R_EA_TMP,
                        lhs: R_EA_TMP,
                        rhs: R_EA_TMP2,
                    });
                }
                ir.push(JitOp::Add32 {
                    dst: R_ADDR,
                    lhs: R_ADDR,
                    rhs: R_EA_TMP,
                });
            }
            dseg
        } else if rm == 5 && m == 0 {
            ir.push(JitOp::Const32 {
                dst: R_ADDR,
                value: insn.disp,
            });
            seg::DS
        } else {
            emit_load_gpr(ir, R_ADDR, rm, JitWidth::U32);
            if insn.disp != 0 {
                ir.push(JitOp::Const32 {
                    dst: R_EA_TMP,
                    value: insn.disp,
                });
                ir.push(JitOp::Add32 {
                    dst: R_ADDR,
                    lhs: R_ADDR,
                    rhs: R_EA_TMP,
                });
            }
            if rm == 4 || rm == 5 {
                seg::SS
            } else {
                seg::DS
            }
        }
    } else {
        let dseg = match rm {
            0 => {
                emit_load_gpr(ir, R_ADDR, reg::BX as u8, JitWidth::U16);
                emit_load_gpr(ir, R_EA_TMP, reg::SI as u8, JitWidth::U16);
                ir.push(JitOp::Add32 {
                    dst: R_ADDR,
                    lhs: R_ADDR,
                    rhs: R_EA_TMP,
                });
                seg::DS
            }
            1 => {
                emit_load_gpr(ir, R_ADDR, reg::BX as u8, JitWidth::U16);
                emit_load_gpr(ir, R_EA_TMP, reg::DI as u8, JitWidth::U16);
                ir.push(JitOp::Add32 {
                    dst: R_ADDR,
                    lhs: R_ADDR,
                    rhs: R_EA_TMP,
                });
                seg::DS
            }
            2 => {
                emit_load_gpr(ir, R_ADDR, reg::BP as u8, JitWidth::U16);
                emit_load_gpr(ir, R_EA_TMP, reg::SI as u8, JitWidth::U16);
                ir.push(JitOp::Add32 {
                    dst: R_ADDR,
                    lhs: R_ADDR,
                    rhs: R_EA_TMP,
                });
                seg::SS
            }
            3 => {
                emit_load_gpr(ir, R_ADDR, reg::BP as u8, JitWidth::U16);
                emit_load_gpr(ir, R_EA_TMP, reg::DI as u8, JitWidth::U16);
                ir.push(JitOp::Add32 {
                    dst: R_ADDR,
                    lhs: R_ADDR,
                    rhs: R_EA_TMP,
                });
                seg::SS
            }
            4 => {
                emit_load_gpr(ir, R_ADDR, reg::SI as u8, JitWidth::U16);
                seg::DS
            }
            5 => {
                emit_load_gpr(ir, R_ADDR, reg::DI as u8, JitWidth::U16);
                seg::DS
            }
            6 => {
                if m == 0 {
                    ir.push(JitOp::Const32 {
                        dst: R_ADDR,
                        value: 0,
                    });
                    seg::DS
                } else {
                    emit_load_gpr(ir, R_ADDR, reg::BP as u8, JitWidth::U16);
                    seg::SS
                }
            }
            _ => {
                emit_load_gpr(ir, R_ADDR, reg::BX as u8, JitWidth::U16);
                seg::DS
            }
        };
        let disp16 = insn.disp & 0xFFFF;
        if disp16 != 0 {
            ir.push(JitOp::Const32 {
                dst: R_EA_TMP,
                value: disp16,
            });
            ir.push(JitOp::Add32 {
                dst: R_ADDR,
                lhs: R_ADDR,
                rhs: R_EA_TMP,
            });
        }
        ir.push(JitOp::Const32 {
            dst: R_EA_TMP,
            value: 0xFFFF,
        });
        ir.push(JitOp::And32 {
            dst: R_ADDR,
            lhs: R_ADDR,
            rhs: R_EA_TMP,
        });
        dseg
    };

    insn.seg_override_opt().unwrap_or(default_seg)
}

/// Validates segment limit and bus/A20 wraparound for `[seg_idx : R_ADDR]` of `width`
/// bytes, exiting cleanly to `cur_eip` on any boundary/fault case, and translates
/// `R_ADDR` into the exact physical address ready for `GuestRead*` / `GuestWrite*`.
fn emit_guard_and_translate_addr(
    ir: &mut JitIrBlock,
    seg_idx: usize,
    width: JitWidth,
    phys_mask: u32,
    cur_eip: u32,
) {
    let size = width as u32;
    let lim_off = ctx_off::SEG_LIMIT + (seg_idx as u32) * 4;
    let base_off = ctx_off::SEG_BASE + (seg_idx as u32) * 4;

    // Flush live EFLAGS before any guard exit so partial-block exits preserve exact flags.
    ir.push(JitOp::StoreCtx32 {
        offset: ctx_off::EFLAGS,
        src: R_FL,
    });

    // 1. Segment limit check: `R_ADDR <= eff_limit - (size - 1)` (dispatch ensures eff_limit >= 3).
    ir.push(JitOp::LoadCtx32 {
        dst: R_EA_TMP,
        offset: lim_off,
    });
    if size > 1 {
        ir.push(JitOp::Const32 {
            dst: R_EA_TMP2,
            value: size - 1,
        });
        ir.push(JitOp::Sub32 {
            dst: R_EA_TMP,
            lhs: R_EA_TMP,
            rhs: R_EA_TMP2,
        });
    }
    ir.push(JitOp::LeU32 {
        dst: R_EA_TMP2,
        lhs: R_ADDR,
        rhs: R_EA_TMP,
    });
    ir.push(JitOp::ExitIfZero {
        cond: R_EA_TMP2,
        next_pc: cur_eip,
    });

    // 2. Linear = seg_base.wrapping_add(offset).
    ir.push(JitOp::LoadCtx32 {
        dst: R_EA_TMP,
        offset: base_off,
    });
    ir.push(JitOp::Add32 {
        dst: R_ADDR,
        lhs: R_ADDR,
        rhs: R_EA_TMP,
    });

    // 3. Apply physical bus / A20 mask and guard multi-byte wraparound across mask boundaries.
    if phys_mask == 0xFFFF_FFFF {
        if size > 1 {
            ir.push(JitOp::Const32 {
                dst: R_EA_TMP,
                value: u32::MAX - (size - 1),
            });
            ir.push(JitOp::LeU32 {
                dst: R_EA_TMP2,
                lhs: R_ADDR,
                rhs: R_EA_TMP,
            });
            ir.push(JitOp::ExitIfZero {
                cond: R_EA_TMP2,
                next_pc: cur_eip,
            });
        }
    } else if size == 1 {
        ir.push(JitOp::Const32 {
            dst: R_EA_TMP,
            value: phys_mask,
        });
        ir.push(JitOp::And32 {
            dst: R_ADDR,
            lhs: R_ADDR,
            rhs: R_EA_TMP,
        });
    } else {
        // Verify `(linear & phys_mask) + (size - 1) == ((linear + (size - 1)) & phys_mask)`.
        ir.push(JitOp::Const32 {
            dst: R_EA_TMP2,
            value: phys_mask,
        });
        ir.push(JitOp::And32 {
            dst: R_EA_TMP,
            lhs: R_ADDR,
            rhs: R_EA_TMP2,
        });
        // Check `p0 <= u32::MAX - (size - 1)` is automatic since phys_mask != u32::MAX!
        ir.push(JitOp::Const32 {
            dst: R_T1,
            value: size - 1,
        });
        ir.push(JitOp::Add32 {
            dst: R_ADDR,
            lhs: R_ADDR,
            rhs: R_T1,
        });
        ir.push(JitOp::And32 {
            dst: R_ADDR,
            lhs: R_ADDR,
            rhs: R_EA_TMP2,
        });
        ir.push(JitOp::Add32 {
            dst: R_T2,
            lhs: R_EA_TMP,
            rhs: R_T1,
        });
        ir.push(JitOp::Eq32 {
            dst: R_EA_TMP2,
            lhs: R_T2,
            rhs: R_ADDR,
        });
        ir.push(JitOp::ExitIfZero {
            cond: R_EA_TMP2,
            next_pc: cur_eip,
        });
        ir.push(JitOp::Mov32 {
            dst: R_ADDR,
            src: R_EA_TMP,
        });
    }
}

#[inline]
fn emit_guest_read(ir: &mut JitIrBlock, dst: VReg, addr: VReg, width: JitWidth) {
    match width {
        JitWidth::U8 => ir.push(JitOp::GuestRead8 { dst, addr }),
        JitWidth::U16 => ir.push(JitOp::GuestRead16 { dst, addr }),
        JitWidth::U32 => ir.push(JitOp::GuestRead32 { dst, addr }),
    }
}

#[inline]
fn emit_guest_write(ir: &mut JitIrBlock, addr: VReg, val: VReg, width: JitWidth) {
    match width {
        JitWidth::U8 => ir.push(JitOp::GuestWrite8 { addr, val }),
        JitWidth::U16 => ir.push(JitOp::GuestWrite16 { addr, val }),
        JitWidth::U32 => ir.push(JitOp::GuestWrite32 { addr, val }),
    }
}

// ============================================================================
// Shift & Rotate Lowering (100% Bit-Exact with `crate::alu::shift8/16/32`)
// ============================================================================

/// Replaces ONLY `CF | OF` in `R_FL` with `cf_reg | of_reg`.
fn emit_replace_cf_of(ir: &mut JitIrBlock, cf_reg: VReg, of_reg: VReg) {
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: !(eflags::CF | eflags::OF),
    });
    ir.push(JitOp::And32 {
        dst: R_FL,
        lhs: R_FL,
        rhs: R_T1,
    });
    ir.push(JitOp::Or32 {
        dst: R_FL,
        lhs: R_FL,
        rhs: cf_reg,
    });
    ir.push(JitOp::Or32 {
        dst: R_FL,
        lhs: R_FL,
        rhs: of_reg,
    });
}

/// Emits constant-count (`1..=31`) shift/rotate (`0=ROL,1=ROR,4|6=SHL,5=SHR,7=SAR`)
/// for 8/16/32-bit non-8086 register operands. Reads `R_A`, writes `R_RES` and `R_FL`.
fn emit_const_shift(ir: &mut JitIrBlock, sub: u8, width: JitWidth, count: u32) {
    let c = count & 0x1F;
    if c == 0 {
        ir.push(JitOp::Mov32 {
            dst: R_RES,
            src: R_A,
        });
        return;
    }

    match width {
        JitWidth::U32 => match sub & 7 {
            0 => {
                // ROL r32, c
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: c,
                });
                ir.push(JitOp::Rotl32 {
                    dst: R_RES,
                    lhs: R_A,
                    rhs: R_T1,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T3,
                    lhs: R_RES,
                    rhs: R_T1,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T2,
                    value: 31,
                });
                ir.push(JitOp::ShrU32 {
                    dst: R_T4,
                    lhs: R_RES,
                    rhs: R_T2,
                });
                ir.push(JitOp::Xor32 {
                    dst: R_T4,
                    lhs: R_T4,
                    rhs: R_T3,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T2,
                    value: 11,
                });
                ir.push(JitOp::Shl32 {
                    dst: R_T4,
                    lhs: R_T4,
                    rhs: R_T2,
                });
                emit_replace_cf_of(ir, R_T3, R_T4);
            }
            1 => {
                // ROR r32, c
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: c,
                });
                ir.push(JitOp::Rotr32 {
                    dst: R_RES,
                    lhs: R_A,
                    rhs: R_T1,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T2,
                    value: 31,
                });
                ir.push(JitOp::ShrU32 {
                    dst: R_T3,
                    lhs: R_RES,
                    rhs: R_T2,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T2,
                    value: 30,
                });
                ir.push(JitOp::ShrU32 {
                    dst: R_T4,
                    lhs: R_RES,
                    rhs: R_T2,
                });
                ir.push(JitOp::Xor32 {
                    dst: R_T4,
                    lhs: R_T4,
                    rhs: R_T3,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T4,
                    lhs: R_T4,
                    rhs: R_T1,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T2,
                    value: 11,
                });
                ir.push(JitOp::Shl32 {
                    dst: R_T4,
                    lhs: R_T4,
                    rhs: R_T2,
                });
                emit_replace_cf_of(ir, R_T3, R_T4);
            }
            4 | 6 => {
                // SHL / SAL r32, c
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: c,
                });
                ir.push(JitOp::Shl32 {
                    dst: R_RES,
                    lhs: R_A,
                    rhs: R_T1,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 32 - c,
                });
                ir.push(JitOp::ShrU32 {
                    dst: R_T3,
                    lhs: R_A,
                    rhs: R_T1,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T3,
                    lhs: R_T3,
                    rhs: R_T1,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T2,
                    value: 31,
                });
                ir.push(JitOp::ShrU32 {
                    dst: R_T4,
                    lhs: R_RES,
                    rhs: R_T2,
                });
                ir.push(JitOp::Xor32 {
                    dst: R_T4,
                    lhs: R_T4,
                    rhs: R_T3,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T2,
                    value: 11,
                });
                ir.push(JitOp::Shl32 {
                    dst: R_T4,
                    lhs: R_T4,
                    rhs: R_T2,
                });
                emit_szp(ir, JitWidth::U32);
                ir.push(JitOp::Or32 {
                    dst: R_T0,
                    lhs: R_T0,
                    rhs: R_T3,
                });
                ir.push(JitOp::Or32 {
                    dst: R_T0,
                    lhs: R_T0,
                    rhs: R_T4,
                });
                emit_replace_arith(ir);
            }
            5 => {
                // SHR r32, c
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: c,
                });
                ir.push(JitOp::ShrU32 {
                    dst: R_RES,
                    lhs: R_A,
                    rhs: R_T1,
                });
                if c > 1 {
                    ir.push(JitOp::Const32 {
                        dst: R_T1,
                        value: c - 1,
                    });
                    ir.push(JitOp::ShrU32 {
                        dst: R_T3,
                        lhs: R_A,
                        rhs: R_T1,
                    });
                } else {
                    ir.push(JitOp::Mov32 {
                        dst: R_T3,
                        src: R_A,
                    });
                }
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T3,
                    lhs: R_T3,
                    rhs: R_T1,
                });
                emit_szp(ir, JitWidth::U32);
                ir.push(JitOp::Or32 {
                    dst: R_T0,
                    lhs: R_T0,
                    rhs: R_T3,
                });
                if c == 1 {
                    ir.push(JitOp::Const32 {
                        dst: R_T1,
                        value: 31,
                    });
                    ir.push(JitOp::ShrU32 {
                        dst: R_T4,
                        lhs: R_A,
                        rhs: R_T1,
                    });
                    ir.push(JitOp::Const32 {
                        dst: R_T1,
                        value: 11,
                    });
                    ir.push(JitOp::Shl32 {
                        dst: R_T4,
                        lhs: R_T4,
                        rhs: R_T1,
                    });
                    ir.push(JitOp::Or32 {
                        dst: R_T0,
                        lhs: R_T0,
                        rhs: R_T4,
                    });
                }
                emit_replace_arith(ir);
            }
            _ => {
                // SAR r32, c
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: c,
                });
                ir.push(JitOp::ShrS32 {
                    dst: R_RES,
                    lhs: R_A,
                    rhs: R_T1,
                });
                if c > 1 {
                    ir.push(JitOp::Const32 {
                        dst: R_T1,
                        value: c - 1,
                    });
                    ir.push(JitOp::ShrU32 {
                        dst: R_T3,
                        lhs: R_A,
                        rhs: R_T1,
                    });
                } else {
                    ir.push(JitOp::Mov32 {
                        dst: R_T3,
                        src: R_A,
                    });
                }
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 1,
                });
                ir.push(JitOp::And32 {
                    dst: R_T3,
                    lhs: R_T3,
                    rhs: R_T1,
                });
                emit_szp(ir, JitWidth::U32);
                ir.push(JitOp::Or32 {
                    dst: R_T0,
                    lhs: R_T0,
                    rhs: R_T3,
                });
                emit_replace_arith(ir);
            }
        },
        JitWidth::U8 | JitWidth::U16 => {
            let (bits, mask) = match width {
                JitWidth::U8 => (8u32, 0xFFu32),
                _ => (16u32, 0xFFFFu32),
            };
            match sub & 7 {
                0 => {
                    // ROL
                    let rot = c & (bits - 1);
                    if rot == 0 {
                        ir.push(JitOp::Mov32 {
                            dst: R_RES,
                            src: R_A,
                        });
                    } else {
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: rot,
                        });
                        ir.push(JitOp::Shl32 {
                            dst: R_RES,
                            lhs: R_A,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: bits - rot,
                        });
                        ir.push(JitOp::ShrU32 {
                            dst: R_T2,
                            lhs: R_A,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Or32 {
                            dst: R_RES,
                            lhs: R_RES,
                            rhs: R_T2,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: mask,
                        });
                        ir.push(JitOp::And32 {
                            dst: R_RES,
                            lhs: R_RES,
                            rhs: R_T1,
                        });
                    }
                    ir.push(JitOp::Const32 {
                        dst: R_T1,
                        value: 1,
                    });
                    ir.push(JitOp::And32 {
                        dst: R_T3,
                        lhs: R_RES,
                        rhs: R_T1,
                    });
                    ir.push(JitOp::Const32 {
                        dst: R_T2,
                        value: bits - 1,
                    });
                    ir.push(JitOp::ShrU32 {
                        dst: R_T4,
                        lhs: R_RES,
                        rhs: R_T2,
                    });
                    ir.push(JitOp::Xor32 {
                        dst: R_T4,
                        lhs: R_T4,
                        rhs: R_T3,
                    });
                    ir.push(JitOp::And32 {
                        dst: R_T4,
                        lhs: R_T4,
                        rhs: R_T1,
                    });
                    ir.push(JitOp::Const32 {
                        dst: R_T2,
                        value: 11,
                    });
                    ir.push(JitOp::Shl32 {
                        dst: R_T4,
                        lhs: R_T4,
                        rhs: R_T2,
                    });
                    emit_replace_cf_of(ir, R_T3, R_T4);
                }
                1 => {
                    // ROR
                    let rot = c & (bits - 1);
                    if rot == 0 {
                        ir.push(JitOp::Mov32 {
                            dst: R_RES,
                            src: R_A,
                        });
                    } else {
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: rot,
                        });
                        ir.push(JitOp::ShrU32 {
                            dst: R_RES,
                            lhs: R_A,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: bits - rot,
                        });
                        ir.push(JitOp::Shl32 {
                            dst: R_T2,
                            lhs: R_A,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Or32 {
                            dst: R_RES,
                            lhs: R_RES,
                            rhs: R_T2,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: mask,
                        });
                        ir.push(JitOp::And32 {
                            dst: R_RES,
                            lhs: R_RES,
                            rhs: R_T1,
                        });
                    }
                    ir.push(JitOp::Const32 {
                        dst: R_T2,
                        value: bits - 1,
                    });
                    ir.push(JitOp::ShrU32 {
                        dst: R_T3,
                        lhs: R_RES,
                        rhs: R_T2,
                    });
                    ir.push(JitOp::Const32 {
                        dst: R_T1,
                        value: 1,
                    });
                    ir.push(JitOp::And32 {
                        dst: R_T3,
                        lhs: R_T3,
                        rhs: R_T1,
                    });
                    ir.push(JitOp::Const32 {
                        dst: R_T2,
                        value: bits - 2,
                    });
                    ir.push(JitOp::ShrU32 {
                        dst: R_T4,
                        lhs: R_RES,
                        rhs: R_T2,
                    });
                    ir.push(JitOp::Xor32 {
                        dst: R_T4,
                        lhs: R_T4,
                        rhs: R_T3,
                    });
                    ir.push(JitOp::And32 {
                        dst: R_T4,
                        lhs: R_T4,
                        rhs: R_T1,
                    });
                    ir.push(JitOp::Const32 {
                        dst: R_T2,
                        value: 11,
                    });
                    ir.push(JitOp::Shl32 {
                        dst: R_T4,
                        lhs: R_T4,
                        rhs: R_T2,
                    });
                    emit_replace_cf_of(ir, R_T3, R_T4);
                }
                4 | 6 => {
                    // SHL / SAL
                    if c < bits {
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: c,
                        });
                        ir.push(JitOp::Shl32 {
                            dst: R_RES,
                            lhs: R_A,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: mask,
                        });
                        ir.push(JitOp::And32 {
                            dst: R_RES,
                            lhs: R_RES,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: bits - c,
                        });
                        ir.push(JitOp::ShrU32 {
                            dst: R_T3,
                            lhs: R_A,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: 1,
                        });
                        ir.push(JitOp::And32 {
                            dst: R_T3,
                            lhs: R_T3,
                            rhs: R_T1,
                        });
                    } else if c == bits {
                        ir.push(JitOp::Const32 {
                            dst: R_RES,
                            value: 0,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: 1,
                        });
                        ir.push(JitOp::And32 {
                            dst: R_T3,
                            lhs: R_A,
                            rhs: R_T1,
                        });
                    } else {
                        ir.push(JitOp::Const32 {
                            dst: R_RES,
                            value: 0,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T3,
                            value: 0,
                        });
                    }
                    ir.push(JitOp::Const32 {
                        dst: R_T2,
                        value: bits - 1,
                    });
                    ir.push(JitOp::ShrU32 {
                        dst: R_T4,
                        lhs: R_RES,
                        rhs: R_T2,
                    });
                    ir.push(JitOp::Xor32 {
                        dst: R_T4,
                        lhs: R_T4,
                        rhs: R_T3,
                    });
                    ir.push(JitOp::Const32 {
                        dst: R_T1,
                        value: 1,
                    });
                    ir.push(JitOp::And32 {
                        dst: R_T4,
                        lhs: R_T4,
                        rhs: R_T1,
                    });
                    ir.push(JitOp::Const32 {
                        dst: R_T2,
                        value: 11,
                    });
                    ir.push(JitOp::Shl32 {
                        dst: R_T4,
                        lhs: R_T4,
                        rhs: R_T2,
                    });
                    emit_szp(ir, width);
                    ir.push(JitOp::Or32 {
                        dst: R_T0,
                        lhs: R_T0,
                        rhs: R_T3,
                    });
                    ir.push(JitOp::Or32 {
                        dst: R_T0,
                        lhs: R_T0,
                        rhs: R_T4,
                    });
                    emit_replace_arith(ir);
                }
                5 => {
                    // SHR
                    if c < bits {
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: c,
                        });
                        ir.push(JitOp::ShrU32 {
                            dst: R_RES,
                            lhs: R_A,
                            rhs: R_T1,
                        });
                        if c > 1 {
                            ir.push(JitOp::Const32 {
                                dst: R_T1,
                                value: c - 1,
                            });
                            ir.push(JitOp::ShrU32 {
                                dst: R_T3,
                                lhs: R_A,
                                rhs: R_T1,
                            });
                        } else {
                            ir.push(JitOp::Mov32 {
                                dst: R_T3,
                                src: R_A,
                            });
                        }
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: 1,
                        });
                        ir.push(JitOp::And32 {
                            dst: R_T3,
                            lhs: R_T3,
                            rhs: R_T1,
                        });
                    } else if c == bits {
                        ir.push(JitOp::Const32 {
                            dst: R_RES,
                            value: 0,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: bits - 1,
                        });
                        ir.push(JitOp::ShrU32 {
                            dst: R_T3,
                            lhs: R_A,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: 1,
                        });
                        ir.push(JitOp::And32 {
                            dst: R_T3,
                            lhs: R_T3,
                            rhs: R_T1,
                        });
                    } else {
                        ir.push(JitOp::Const32 {
                            dst: R_RES,
                            value: 0,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T3,
                            value: 0,
                        });
                    }
                    if c == 1 {
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: bits - 1,
                        });
                        ir.push(JitOp::ShrU32 {
                            dst: R_T4,
                            lhs: R_A,
                            rhs: R_T1,
                        });
                    } else {
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: bits - 1,
                        });
                        ir.push(JitOp::ShrU32 {
                            dst: R_T4,
                            lhs: R_RES,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: bits - 2,
                        });
                        ir.push(JitOp::ShrU32 {
                            dst: R_T2,
                            lhs: R_RES,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Xor32 {
                            dst: R_T4,
                            lhs: R_T4,
                            rhs: R_T2,
                        });
                    }
                    ir.push(JitOp::Const32 {
                        dst: R_T1,
                        value: 1,
                    });
                    ir.push(JitOp::And32 {
                        dst: R_T4,
                        lhs: R_T4,
                        rhs: R_T1,
                    });
                    ir.push(JitOp::Const32 {
                        dst: R_T2,
                        value: 11,
                    });
                    ir.push(JitOp::Shl32 {
                        dst: R_T4,
                        lhs: R_T4,
                        rhs: R_T2,
                    });
                    emit_szp(ir, width);
                    ir.push(JitOp::Or32 {
                        dst: R_T0,
                        lhs: R_T0,
                        rhs: R_T3,
                    });
                    ir.push(JitOp::Or32 {
                        dst: R_T0,
                        lhs: R_T0,
                        rhs: R_T4,
                    });
                    emit_replace_arith(ir);
                }
                _ => {
                    // SAR
                    match width {
                        JitWidth::U8 => ir.push(JitOp::SignExt8To32 {
                            dst: R_T4,
                            src: R_A,
                        }),
                        _ => ir.push(JitOp::SignExt16To32 {
                            dst: R_T4,
                            src: R_A,
                        }),
                    }
                    if c < bits {
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: c,
                        });
                        ir.push(JitOp::ShrS32 {
                            dst: R_RES,
                            lhs: R_T4,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: mask,
                        });
                        ir.push(JitOp::And32 {
                            dst: R_RES,
                            lhs: R_RES,
                            rhs: R_T1,
                        });
                        if c > 1 {
                            ir.push(JitOp::Const32 {
                                dst: R_T1,
                                value: c - 1,
                            });
                            ir.push(JitOp::ShrU32 {
                                dst: R_T3,
                                lhs: R_A,
                                rhs: R_T1,
                            });
                        } else {
                            ir.push(JitOp::Mov32 {
                                dst: R_T3,
                                src: R_A,
                            });
                        }
                    } else {
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: 31,
                        });
                        ir.push(JitOp::ShrS32 {
                            dst: R_RES,
                            lhs: R_T4,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: mask,
                        });
                        ir.push(JitOp::And32 {
                            dst: R_RES,
                            lhs: R_RES,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: bits - 1,
                        });
                        ir.push(JitOp::ShrU32 {
                            dst: R_T3,
                            lhs: R_A,
                            rhs: R_T1,
                        });
                    }
                    ir.push(JitOp::Const32 {
                        dst: R_T1,
                        value: 1,
                    });
                    ir.push(JitOp::And32 {
                        dst: R_T3,
                        lhs: R_T3,
                        rhs: R_T1,
                    });
                    emit_szp(ir, width);
                    ir.push(JitOp::Or32 {
                        dst: R_T0,
                        lhs: R_T0,
                        rhs: R_T3,
                    });
                    emit_replace_arith(ir);
                }
            }
        }
    }
}

/// Emits variable-`CL` 32-bit shift/rotate (`0=ROL,1=ROR,4|6=SHL,5=SHR,7=SAR`)
/// with exact `count == 0` flag preservation via branchless `Select32`.
fn emit_var_shift32(ir: &mut JitIrBlock, sub: u8) {
    // Load CL & 0x1F into R_B; save original flags in R_T6; R_T5 = (R_B != 0).
    emit_load_gpr(ir, R_B, 1, JitWidth::U8);
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 0x1F,
    });
    ir.push(JitOp::And32 {
        dst: R_B,
        lhs: R_B,
        rhs: R_T1,
    });
    ir.push(JitOp::Mov32 {
        dst: R_T6,
        src: R_FL,
    });
    ir.push(JitOp::Const32 {
        dst: R_T1,
        value: 0,
    });
    ir.push(JitOp::Ne32 {
        dst: R_T5,
        lhs: R_B,
        rhs: R_T1,
    });

    match sub & 7 {
        0 => {
            // ROL r32, CL
            ir.push(JitOp::Rotl32 {
                dst: R_RES,
                lhs: R_A,
                rhs: R_B,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 1,
            });
            ir.push(JitOp::And32 {
                dst: R_T3,
                lhs: R_RES,
                rhs: R_T1,
            });
            ir.push(JitOp::Const32 {
                dst: R_T2,
                value: 31,
            });
            ir.push(JitOp::ShrU32 {
                dst: R_T4,
                lhs: R_RES,
                rhs: R_T2,
            });
            ir.push(JitOp::Xor32 {
                dst: R_T4,
                lhs: R_T4,
                rhs: R_T3,
            });
            ir.push(JitOp::Const32 {
                dst: R_T2,
                value: 11,
            });
            ir.push(JitOp::Shl32 {
                dst: R_T4,
                lhs: R_T4,
                rhs: R_T2,
            });
            emit_replace_cf_of(ir, R_T3, R_T4);
        }
        1 => {
            // ROR r32, CL
            ir.push(JitOp::Rotr32 {
                dst: R_RES,
                lhs: R_A,
                rhs: R_B,
            });
            ir.push(JitOp::Const32 {
                dst: R_T2,
                value: 31,
            });
            ir.push(JitOp::ShrU32 {
                dst: R_T3,
                lhs: R_RES,
                rhs: R_T2,
            });
            ir.push(JitOp::Const32 {
                dst: R_T2,
                value: 30,
            });
            ir.push(JitOp::ShrU32 {
                dst: R_T4,
                lhs: R_RES,
                rhs: R_T2,
            });
            ir.push(JitOp::Xor32 {
                dst: R_T4,
                lhs: R_T4,
                rhs: R_T3,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 1,
            });
            ir.push(JitOp::And32 {
                dst: R_T4,
                lhs: R_T4,
                rhs: R_T1,
            });
            ir.push(JitOp::Const32 {
                dst: R_T2,
                value: 11,
            });
            ir.push(JitOp::Shl32 {
                dst: R_T4,
                lhs: R_T4,
                rhs: R_T2,
            });
            emit_replace_cf_of(ir, R_T3, R_T4);
        }
        4 | 6 => {
            // SHL / SAL r32, CL
            ir.push(JitOp::Shl32 {
                dst: R_RES,
                lhs: R_A,
                rhs: R_B,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 32,
            });
            ir.push(JitOp::Sub32 {
                dst: R_T1,
                lhs: R_T1,
                rhs: R_B,
            });
            ir.push(JitOp::ShrU32 {
                dst: R_T3,
                lhs: R_A,
                rhs: R_T1,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 1,
            });
            ir.push(JitOp::And32 {
                dst: R_T3,
                lhs: R_T3,
                rhs: R_T1,
            });
            ir.push(JitOp::Const32 {
                dst: R_T2,
                value: 31,
            });
            ir.push(JitOp::ShrU32 {
                dst: R_T4,
                lhs: R_RES,
                rhs: R_T2,
            });
            ir.push(JitOp::Xor32 {
                dst: R_T4,
                lhs: R_T4,
                rhs: R_T3,
            });
            ir.push(JitOp::Const32 {
                dst: R_T2,
                value: 11,
            });
            ir.push(JitOp::Shl32 {
                dst: R_T4,
                lhs: R_T4,
                rhs: R_T2,
            });
            emit_szp(ir, JitWidth::U32);
            ir.push(JitOp::Or32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T3,
            });
            ir.push(JitOp::Or32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T4,
            });
            emit_replace_arith(ir);
        }
        5 => {
            // SHR r32, CL
            ir.push(JitOp::ShrU32 {
                dst: R_RES,
                lhs: R_A,
                rhs: R_B,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 1,
            });
            ir.push(JitOp::Sub32 {
                dst: R_T2,
                lhs: R_B,
                rhs: R_T1,
            });
            ir.push(JitOp::ShrU32 {
                dst: R_T3,
                lhs: R_A,
                rhs: R_T2,
            });
            ir.push(JitOp::And32 {
                dst: R_T3,
                lhs: R_T3,
                rhs: R_T1,
            });
            // OF = ((R_A >> 31) & (R_B == 1)) << 11
            ir.push(JitOp::Eq32 {
                dst: R_T2,
                lhs: R_B,
                rhs: R_T1,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 31,
            });
            ir.push(JitOp::ShrU32 {
                dst: R_T4,
                lhs: R_A,
                rhs: R_T1,
            });
            ir.push(JitOp::And32 {
                dst: R_T4,
                lhs: R_T4,
                rhs: R_T2,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 11,
            });
            ir.push(JitOp::Shl32 {
                dst: R_T4,
                lhs: R_T4,
                rhs: R_T1,
            });
            emit_szp(ir, JitWidth::U32);
            ir.push(JitOp::Or32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T3,
            });
            ir.push(JitOp::Or32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T4,
            });
            emit_replace_arith(ir);
        }
        _ => {
            // SAR r32, CL
            ir.push(JitOp::ShrS32 {
                dst: R_RES,
                lhs: R_A,
                rhs: R_B,
            });
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: 1,
            });
            ir.push(JitOp::Sub32 {
                dst: R_T2,
                lhs: R_B,
                rhs: R_T1,
            });
            ir.push(JitOp::ShrU32 {
                dst: R_T3,
                lhs: R_A,
                rhs: R_T2,
            });
            ir.push(JitOp::And32 {
                dst: R_T3,
                lhs: R_T3,
                rhs: R_T1,
            });
            emit_szp(ir, JitWidth::U32);
            ir.push(JitOp::Or32 {
                dst: R_T0,
                lhs: R_T0,
                rhs: R_T3,
            });
            emit_replace_arith(ir);
        }
    }

    // Preserve R_A and R_T6 (old EFLAGS) when masked CL == 0.
    ir.push(JitOp::Select32 {
        dst: R_RES,
        cond: R_T5,
        if_true: R_RES,
        if_false: R_A,
    });
    ir.push(JitOp::Select32 {
        dst: R_FL,
        cond: R_T5,
        if_true: R_FL,
        if_false: R_T6,
    });
}

// ============================================================================
// Block-Level x86 -> Shared `JitIrBlock` Lowerer
// ============================================================================

/// Outcome of attempting to lower one non-terminator instruction.
enum OpLowerResult {
    /// Instruction lowered cleanly and block may continue.
    Continue { cycles: u32 },
    /// Instruction performed a guest memory store and cleanly terminates the block.
    StoreTerminate { cycles: u32 },
    /// Instruction cannot be lowered (caller should bail out or reject block).
    Unsupported,
}

/// Lowers one non-branch instruction (register ALU, shifts, LEA, flags, extensions,
/// or guarded non-paging memory loads/stores).
#[allow(clippy::too_many_arguments)]
fn try_lower_body_insn(
    ir: &mut JitIrBlock,
    insn: DecodedInsn,
    model: CpuModel,
    can_use_mem: bool,
    phys_mask: u32,
    cur_eip: u32,
    read_seg_mask: &mut u8,
    write_seg_mask: &mut u8,
) -> OpLowerResult {
    let op = insn.opcode;
    let width = if insn.op32 {
        JitWidth::U32
    } else {
        JitWidth::U16
    };
    let is_reg = (insn.modrm >> 6) == 3;
    let reg_f = (insn.modrm >> 3) & 7;
    let rm_f = insn.modrm & 7;

    // 1. Standard pure-register straight-line ops from `jit_lower::lower_single_insn`.
    if let Some((ir_op, cycles)) = lower_single_insn(insn) {
        match ir_op {
            JitIrOp::Nop { .. } => {}
            JitIrOp::MovImm {
                dst, width, imm, ..
            } => {
                let masked = match width {
                    JitWidth::U8 => imm & 0xFF,
                    JitWidth::U16 => imm & 0xFFFF,
                    JitWidth::U32 => imm,
                };
                ir.push(JitOp::Const32 {
                    dst: R_RES,
                    value: masked,
                });
                emit_store_gpr(ir, dst, width, R_RES);
            }
            JitIrOp::MovReg {
                dst, src, width, ..
            } => {
                emit_load_gpr(ir, R_RES, src, width);
                emit_store_gpr(ir, dst, width, R_RES);
            }
            JitIrOp::XchgReg { a, b, width, .. } => {
                emit_load_gpr(ir, R_A, a, width);
                emit_load_gpr(ir, R_B, b, width);
                emit_store_gpr(ir, a, width, R_B);
                emit_store_gpr(ir, b, width, R_A);
            }
            JitIrOp::IncDec {
                dst, is_dec, width, ..
            } => {
                emit_load_gpr(ir, R_A, dst, width);
                ir.push(JitOp::Const32 { dst: R_B, value: 1 });
                if is_dec {
                    emit_sub_flags(ir, width, false, true);
                } else {
                    emit_add_flags(ir, width, false, true);
                }
                emit_store_gpr(ir, dst, width, R_RES);
            }
            JitIrOp::AluReg {
                alu_op,
                dst,
                src,
                width,
                ..
            } => {
                emit_load_gpr(ir, R_A, dst, width);
                emit_load_gpr(ir, R_B, src, width);
                emit_alu_op(ir, alu_op, width);
                if alu_op != 7 {
                    emit_store_gpr(ir, dst, width, R_RES);
                }
            }
            JitIrOp::AluImm {
                alu_op,
                dst,
                imm,
                width,
                ..
            } => {
                emit_load_gpr(ir, R_A, dst, width);
                let masked = match width {
                    JitWidth::U8 => imm & 0xFF,
                    JitWidth::U16 => imm & 0xFFFF,
                    JitWidth::U32 => imm,
                };
                ir.push(JitOp::Const32 {
                    dst: R_B,
                    value: masked,
                });
                emit_alu_op(ir, alu_op, width);
                if alu_op != 7 {
                    emit_store_gpr(ir, dst, width, R_RES);
                }
            }
            JitIrOp::AdvanceEip { .. } | JitIrOp::InterpreterBailout { .. } => unreachable!(),
        }
        return OpLowerResult::Continue {
            cycles: u32::from(cycles),
        };
    }

    // 2. Two-byte `0x0F` instructions (80386+ only).
    if insn.is_0f() {
        if !model.is_386() {
            return OpLowerResult::Unsupported;
        }
        match op {
            // SETcc r/m8 (`0x0F 0x90..=0x9F`, 4 cyc)
            0x90..=0x9F => {
                if is_reg {
                    emit_eval_cc(ir, op & 0x0F);
                    emit_store_gpr(ir, rm_f, JitWidth::U8, R_T0);
                    return OpLowerResult::Continue { cycles: 4 };
                } else if can_use_mem {
                    let s = emit_compute_ea(ir, insn);
                    *write_seg_mask |= 1u8 << s;
                    emit_guard_and_translate_addr(ir, s, JitWidth::U8, phys_mask, cur_eip);
                    emit_eval_cc(ir, op & 0x0F);
                    emit_guest_write(ir, R_ADDR, R_T0, JitWidth::U8);
                    return OpLowerResult::StoreTerminate { cycles: 4 };
                }
            }
            // MOVZX / MOVSX (`0x0F 0xB6/0xB7/0xBE/0xBF`, 3 cyc)
            0xB6 | 0xB7 | 0xBE | 0xBF => {
                let src_w = if op == 0xB6 || op == 0xBE {
                    JitWidth::U8
                } else {
                    JitWidth::U16
                };
                let is_sx = op == 0xBE || op == 0xBF;
                if is_reg {
                    emit_load_gpr(ir, R_RES, rm_f, src_w);
                } else if can_use_mem {
                    let s = emit_compute_ea(ir, insn);
                    *read_seg_mask |= 1u8 << s;
                    emit_guard_and_translate_addr(ir, s, src_w, phys_mask, cur_eip);
                    emit_guest_read(ir, R_RES, R_ADDR, src_w);
                } else {
                    return OpLowerResult::Unsupported;
                }
                if is_sx {
                    match src_w {
                        JitWidth::U8 => ir.push(JitOp::SignExt8To32 {
                            dst: R_RES,
                            src: R_RES,
                        }),
                        _ => ir.push(JitOp::SignExt16To32 {
                            dst: R_RES,
                            src: R_RES,
                        }),
                    }
                }
                emit_store_gpr(ir, reg_f, width, R_RES);
                return OpLowerResult::Continue { cycles: 3 };
            }
            // BSWAP r32 (`0x0F 0xC8..=0xCF`, 2 cyc)
            0xC8..=0xCF => {
                let r = op & 7;
                emit_load_gpr(ir, R_A, r, JitWidth::U32);
                // b0 = (v & 0xFF) << 24
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 0xFF,
                });
                ir.push(JitOp::And32 {
                    dst: R_RES,
                    lhs: R_A,
                    rhs: R_T1,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 24,
                });
                ir.push(JitOp::Shl32 {
                    dst: R_RES,
                    lhs: R_RES,
                    rhs: R_T1,
                });
                // b1 = (v & 0xFF00) << 8
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 0xFF00,
                });
                ir.push(JitOp::And32 {
                    dst: R_T0,
                    lhs: R_A,
                    rhs: R_T1,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 8,
                });
                ir.push(JitOp::Shl32 {
                    dst: R_T0,
                    lhs: R_T0,
                    rhs: R_T1,
                });
                ir.push(JitOp::Or32 {
                    dst: R_RES,
                    lhs: R_RES,
                    rhs: R_T0,
                });
                // b2 = (v >> 8) & 0xFF00
                ir.push(JitOp::ShrU32 {
                    dst: R_T0,
                    lhs: R_A,
                    rhs: R_T1,
                });
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 0xFF00,
                });
                ir.push(JitOp::And32 {
                    dst: R_T0,
                    lhs: R_T0,
                    rhs: R_T1,
                });
                ir.push(JitOp::Or32 {
                    dst: R_RES,
                    lhs: R_RES,
                    rhs: R_T0,
                });
                // b3 = v >> 24
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 24,
                });
                ir.push(JitOp::ShrU32 {
                    dst: R_T0,
                    lhs: R_A,
                    rhs: R_T1,
                });
                ir.push(JitOp::Or32 {
                    dst: R_RES,
                    lhs: R_RES,
                    rhs: R_T0,
                });
                emit_store_gpr(ir, r, JitWidth::U32, R_RES);
                return OpLowerResult::Continue { cycles: 2 };
            }
            _ => {}
        }
        return OpLowerResult::Unsupported;
    }

    // 3. One-byte extended integer, shift, LEA, flag, and memory instructions.
    match op {
        // ALU [mem], r (8/16/32-bit; 7 cyc)
        0x00 | 0x01 | 0x08 | 0x09 | 0x10 | 0x11 | 0x18 | 0x19 | 0x20 | 0x21 | 0x28 | 0x29
        | 0x30 | 0x31 | 0x38 | 0x39
            if !is_reg && can_use_mem =>
        {
            let alu_op = (op >> 3) & 7;
            let w = if (op & 1) == 0 { JitWidth::U8 } else { width };
            let s = emit_compute_ea(ir, insn);
            *read_seg_mask |= 1u8 << s;
            if alu_op != 7 {
                *write_seg_mask |= 1u8 << s;
            }
            emit_guard_and_translate_addr(ir, s, w, phys_mask, cur_eip);
            emit_guest_read(ir, R_A, R_ADDR, w);
            emit_load_gpr(ir, R_B, reg_f, w);
            emit_alu_op(ir, alu_op, w);
            if alu_op == 7 {
                OpLowerResult::Continue { cycles: 7 }
            } else {
                emit_guest_write(ir, R_ADDR, R_RES, w);
                OpLowerResult::StoreTerminate { cycles: 7 }
            }
        }
        // ALU r, [mem] (8/16/32-bit; 6 cyc)
        0x02 | 0x03 | 0x0A | 0x0B | 0x12 | 0x13 | 0x1A | 0x1B | 0x22 | 0x23 | 0x2A | 0x2B
        | 0x32 | 0x33 | 0x3A | 0x3B
            if !is_reg && can_use_mem =>
        {
            let alu_op = (op >> 3) & 7;
            let w = if (op & 1) == 0 { JitWidth::U8 } else { width };
            let s = emit_compute_ea(ir, insn);
            *read_seg_mask |= 1u8 << s;
            emit_guard_and_translate_addr(ir, s, w, phys_mask, cur_eip);
            emit_load_gpr(ir, R_A, reg_f, w);
            emit_guest_read(ir, R_B, R_ADDR, w);
            emit_alu_op(ir, alu_op, w);
            if alu_op != 7 {
                emit_store_gpr(ir, reg_f, w, R_RES);
            }
            OpLowerResult::Continue { cycles: 6 }
        }
        // Group 1 ALU [mem], imm (8/16/32-bit; 7 cyc)
        0x80..=0x83 if !is_reg && can_use_mem => {
            let w = if op == 0x80 || op == 0x82 {
                JitWidth::U8
            } else {
                width
            };
            let s = emit_compute_ea(ir, insn);
            *read_seg_mask |= 1u8 << s;
            if reg_f != 7 {
                *write_seg_mask |= 1u8 << s;
            }
            emit_guard_and_translate_addr(ir, s, w, phys_mask, cur_eip);
            emit_guest_read(ir, R_A, R_ADDR, w);
            let masked = match w {
                JitWidth::U8 => insn.imm & 0xFF,
                JitWidth::U16 => insn.imm & 0xFFFF,
                JitWidth::U32 => insn.imm,
            };
            ir.push(JitOp::Const32 {
                dst: R_B,
                value: masked,
            });
            emit_alu_op(ir, reg_f, w);
            if reg_f == 7 {
                OpLowerResult::Continue { cycles: 7 }
            } else {
                emit_guest_write(ir, R_ADDR, R_RES, w);
                OpLowerResult::StoreTerminate { cycles: 7 }
            }
        }
        // TEST r/m, r (`0x84`/`0x85`, 2 cyc)
        0x84 | 0x85 => {
            let w = if op == 0x84 { JitWidth::U8 } else { width };
            if is_reg {
                emit_load_gpr(ir, R_A, rm_f, w);
                emit_load_gpr(ir, R_B, reg_f, w);
                emit_alu_op(ir, 4, w);
                OpLowerResult::Continue { cycles: 2 }
            } else if can_use_mem {
                let s = emit_compute_ea(ir, insn);
                *read_seg_mask |= 1u8 << s;
                emit_guard_and_translate_addr(ir, s, w, phys_mask, cur_eip);
                emit_guest_read(ir, R_A, R_ADDR, w);
                emit_load_gpr(ir, R_B, reg_f, w);
                emit_alu_op(ir, 4, w);
                OpLowerResult::Continue { cycles: 2 }
            } else {
                OpLowerResult::Unsupported
            }
        }
        // XCHG r, r (`0x86`/`0x87` reg form, 5 cyc)
        0x86 | 0x87 if is_reg => {
            let w = if op == 0x86 { JitWidth::U8 } else { width };
            emit_load_gpr(ir, R_A, rm_f, w);
            emit_load_gpr(ir, R_B, reg_f, w);
            emit_store_gpr(ir, rm_f, w, R_B);
            emit_store_gpr(ir, reg_f, w, R_A);
            OpLowerResult::Continue { cycles: 5 }
        }
        // MOV [mem], r (`0x88`/`0x89` mem form, 2 cyc)
        0x88 | 0x89 if !is_reg && can_use_mem => {
            let w = if op == 0x88 { JitWidth::U8 } else { width };
            let s = emit_compute_ea(ir, insn);
            *write_seg_mask |= 1u8 << s;
            emit_guard_and_translate_addr(ir, s, w, phys_mask, cur_eip);
            emit_load_gpr(ir, R_RES, reg_f, w);
            emit_guest_write(ir, R_ADDR, R_RES, w);
            OpLowerResult::StoreTerminate { cycles: 2 }
        }
        // MOV r, [mem] (`0x8A`/`0x8B` mem form, 2 cyc)
        0x8A | 0x8B if !is_reg && can_use_mem => {
            let w = if op == 0x8A { JitWidth::U8 } else { width };
            let s = emit_compute_ea(ir, insn);
            *read_seg_mask |= 1u8 << s;
            emit_guard_and_translate_addr(ir, s, w, phys_mask, cur_eip);
            emit_guest_read(ir, R_RES, R_ADDR, w);
            emit_store_gpr(ir, reg_f, w, R_RES);
            OpLowerResult::Continue { cycles: 2 }
        }
        // LEA r16/32, [mem] (`0x8D`, 2 cyc — pure arithmetic, zero memory access!)
        0x8D if !is_reg => {
            let _ = emit_compute_ea(ir, insn);
            emit_store_gpr(ir, reg_f, width, R_ADDR);
            OpLowerResult::Continue { cycles: 2 }
        }
        // CBW / CWDE (`0x98`, 3 cyc)
        0x98 => {
            if insn.op32 {
                emit_load_gpr(ir, R_RES, 0, JitWidth::U16);
                ir.push(JitOp::SignExt16To32 {
                    dst: R_RES,
                    src: R_RES,
                });
                emit_store_gpr(ir, 0, JitWidth::U32, R_RES);
            } else {
                emit_load_gpr(ir, R_RES, 0, JitWidth::U8);
                ir.push(JitOp::SignExt8To32 {
                    dst: R_RES,
                    src: R_RES,
                });
                emit_store_gpr(ir, 0, JitWidth::U16, R_RES);
            }
            OpLowerResult::Continue { cycles: 3 }
        }
        // CWD / CDQ (`0x99`, 2 cyc)
        0x99 => {
            if insn.op32 {
                emit_load_gpr(ir, R_A, 0, JitWidth::U32);
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 31,
                });
                ir.push(JitOp::ShrS32 {
                    dst: R_RES,
                    lhs: R_A,
                    rhs: R_T1,
                });
                emit_store_gpr(ir, 2, JitWidth::U32, R_RES);
            } else {
                emit_load_gpr(ir, R_A, 0, JitWidth::U16);
                ir.push(JitOp::SignExt16To32 { dst: R_A, src: R_A });
                ir.push(JitOp::Const32 {
                    dst: R_T1,
                    value: 31,
                });
                ir.push(JitOp::ShrS32 {
                    dst: R_RES,
                    lhs: R_A,
                    rhs: R_T1,
                });
                emit_store_gpr(ir, 2, JitWidth::U16, R_RES);
            }
            OpLowerResult::Continue { cycles: 2 }
        }
        // MOV AL/AX/EAX, [moffs] (`0xA0`/`0xA1`, 4 cyc)
        0xA0 | 0xA1 if can_use_mem => {
            let w = if op == 0xA0 { JitWidth::U8 } else { width };
            let s = insn.seg_override_opt().unwrap_or(seg::DS);
            *read_seg_mask |= 1u8 << s;
            ir.push(JitOp::Const32 {
                dst: R_ADDR,
                value: insn.disp,
            });
            emit_guard_and_translate_addr(ir, s, w, phys_mask, cur_eip);
            emit_guest_read(ir, R_RES, R_ADDR, w);
            emit_store_gpr(ir, 0, w, R_RES);
            OpLowerResult::Continue { cycles: 4 }
        }
        // MOV [moffs], AL/AX/EAX (`0xA2`/`0xA3`, 4 cyc)
        0xA2 | 0xA3 if can_use_mem => {
            let w = if op == 0xA2 { JitWidth::U8 } else { width };
            let s = insn.seg_override_opt().unwrap_or(seg::DS);
            *write_seg_mask |= 1u8 << s;
            ir.push(JitOp::Const32 {
                dst: R_ADDR,
                value: insn.disp,
            });
            emit_guard_and_translate_addr(ir, s, w, phys_mask, cur_eip);
            emit_load_gpr(ir, R_RES, 0, w);
            emit_guest_write(ir, R_ADDR, R_RES, w);
            OpLowerResult::StoreTerminate { cycles: 4 }
        }
        // TEST AL/AX/EAX, imm (`0xA8`/`0xA9`, 2 cyc)
        0xA8 => {
            emit_load_gpr(ir, R_A, 0, JitWidth::U8);
            ir.push(JitOp::Const32 {
                dst: R_B,
                value: insn.imm & 0xFF,
            });
            emit_alu_op(ir, 4, JitWidth::U8);
            OpLowerResult::Continue { cycles: 2 }
        }
        0xA9 => {
            emit_load_gpr(ir, R_A, 0, width);
            let masked = if insn.op32 {
                insn.imm
            } else {
                insn.imm & 0xFFFF
            };
            ir.push(JitOp::Const32 {
                dst: R_B,
                value: masked,
            });
            emit_alu_op(ir, 4, width);
            OpLowerResult::Continue { cycles: 2 }
        }
        // Shift/Rotate r, imm8 (`0xC0`/`0xC1`, non-8086, reg form, ROL/ROR/SHL/SHR/SAR, 5 cyc)
        0xC0 | 0xC1
            if !model.is_8086_class() && is_reg && matches!(reg_f, 0 | 1 | 4 | 5 | 6 | 7) =>
        {
            let w = if op == 0xC0 { JitWidth::U8 } else { width };
            emit_load_gpr(ir, R_A, rm_f, w);
            emit_const_shift(ir, reg_f, w, insn.imm);
            emit_store_gpr(ir, rm_f, w, R_RES);
            OpLowerResult::Continue { cycles: 5 }
        }
        // MOV r/m, imm (`0xC6`/`0xC7` /0, 3 cyc)
        0xC6 | 0xC7 if reg_f == 0 => {
            let w = if op == 0xC6 { JitWidth::U8 } else { width };
            let masked = match w {
                JitWidth::U8 => insn.imm & 0xFF,
                JitWidth::U16 => insn.imm & 0xFFFF,
                JitWidth::U32 => insn.imm,
            };
            if is_reg {
                ir.push(JitOp::Const32 {
                    dst: R_RES,
                    value: masked,
                });
                emit_store_gpr(ir, rm_f, w, R_RES);
                OpLowerResult::Continue { cycles: 3 }
            } else if can_use_mem {
                let s = emit_compute_ea(ir, insn);
                *write_seg_mask |= 1u8 << s;
                emit_guard_and_translate_addr(ir, s, w, phys_mask, cur_eip);
                ir.push(JitOp::Const32 {
                    dst: R_RES,
                    value: masked,
                });
                emit_guest_write(ir, R_ADDR, R_RES, w);
                OpLowerResult::StoreTerminate { cycles: 3 }
            } else {
                OpLowerResult::Unsupported
            }
        }
        // Shift/Rotate r, 1 (`0xD0`/`0xD1`, non-8086, reg form, 4 cyc)
        0xD0 | 0xD1
            if !model.is_8086_class() && is_reg && matches!(reg_f, 0 | 1 | 4 | 5 | 6 | 7) =>
        {
            let w = if op == 0xD0 { JitWidth::U8 } else { width };
            emit_load_gpr(ir, R_A, rm_f, w);
            emit_const_shift(ir, reg_f, w, 1);
            emit_store_gpr(ir, rm_f, w, R_RES);
            OpLowerResult::Continue { cycles: 4 }
        }
        // Shift/Rotate r32, CL (`0xD3`, 32-bit reg form, 4 cyc)
        0xD3 if insn.op32
            && !model.is_8086_class()
            && is_reg
            && matches!(reg_f, 0 | 1 | 4 | 5 | 6 | 7) =>
        {
            emit_load_gpr(ir, R_A, rm_f, JitWidth::U32);
            emit_var_shift32(ir, reg_f);
            emit_store_gpr(ir, rm_f, JitWidth::U32, R_RES);
            OpLowerResult::Continue { cycles: 4 }
        }
        // Flag ops: CMC, CLC, STC, CLD, STD (`0xF5`/`0xF8`/`0xF9`/`0xFC`/`0xFD`, 2 cyc)
        0xF5 => {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: eflags::CF,
            });
            ir.push(JitOp::Xor32 {
                dst: R_FL,
                lhs: R_FL,
                rhs: R_T1,
            });
            OpLowerResult::Continue { cycles: 2 }
        }
        0xF8 => {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: !eflags::CF,
            });
            ir.push(JitOp::And32 {
                dst: R_FL,
                lhs: R_FL,
                rhs: R_T1,
            });
            OpLowerResult::Continue { cycles: 2 }
        }
        0xF9 => {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: eflags::CF,
            });
            ir.push(JitOp::Or32 {
                dst: R_FL,
                lhs: R_FL,
                rhs: R_T1,
            });
            OpLowerResult::Continue { cycles: 2 }
        }
        0xFC => {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: !eflags::DF,
            });
            ir.push(JitOp::And32 {
                dst: R_FL,
                lhs: R_FL,
                rhs: R_T1,
            });
            OpLowerResult::Continue { cycles: 2 }
        }
        0xFD => {
            ir.push(JitOp::Const32 {
                dst: R_T1,
                value: eflags::DF,
            });
            ir.push(JitOp::Or32 {
                dst: R_FL,
                lhs: R_FL,
                rhs: R_T1,
            });
            OpLowerResult::Continue { cycles: 2 }
        }
        // Group 3 TEST (/0,/1), NOT (/2), NEG (/3) (`0xF6`/`0xF7`, reg form, 3 cyc)
        0xF6 | 0xF7 if is_reg && reg_f <= 3 => {
            let w = if op == 0xF6 { JitWidth::U8 } else { width };
            let mask = match w {
                JitWidth::U8 => 0xFF,
                JitWidth::U16 => 0xFFFF,
                JitWidth::U32 => 0xFFFF_FFFF,
            };
            match reg_f {
                0 | 1 => {
                    emit_load_gpr(ir, R_A, rm_f, w);
                    ir.push(JitOp::Const32 {
                        dst: R_B,
                        value: insn.imm & mask,
                    });
                    emit_alu_op(ir, 4, w);
                }
                2 => {
                    emit_load_gpr(ir, R_A, rm_f, w);
                    ir.push(JitOp::Const32 {
                        dst: R_T1,
                        value: mask,
                    });
                    ir.push(JitOp::Xor32 {
                        dst: R_RES,
                        lhs: R_A,
                        rhs: R_T1,
                    });
                    emit_store_gpr(ir, rm_f, w, R_RES);
                }
                _ => {
                    ir.push(JitOp::Const32 { dst: R_A, value: 0 });
                    emit_load_gpr(ir, R_B, rm_f, w);
                    emit_sub_flags(ir, w, false, false);
                    emit_store_gpr(ir, rm_f, w, R_RES);
                }
            }
            OpLowerResult::Continue { cycles: 3 }
        }
        // Group 4/5 INC/DEC r/m (`0xFE`/`0xFF` /0,/1, 3 cyc)
        0xFE | 0xFF if reg_f <= 1 => {
            let w = if op == 0xFE { JitWidth::U8 } else { width };
            let is_dec = reg_f == 1;
            if is_reg {
                emit_load_gpr(ir, R_A, rm_f, w);
                ir.push(JitOp::Const32 { dst: R_B, value: 1 });
                if is_dec {
                    emit_sub_flags(ir, w, false, true);
                } else {
                    emit_add_flags(ir, w, false, true);
                }
                emit_store_gpr(ir, rm_f, w, R_RES);
                OpLowerResult::Continue { cycles: 3 }
            } else if can_use_mem {
                let s = emit_compute_ea(ir, insn);
                *read_seg_mask |= 1u8 << s;
                *write_seg_mask |= 1u8 << s;
                emit_guard_and_translate_addr(ir, s, w, phys_mask, cur_eip);
                emit_guest_read(ir, R_A, R_ADDR, w);
                ir.push(JitOp::Const32 { dst: R_B, value: 1 });
                if is_dec {
                    emit_sub_flags(ir, w, false, true);
                } else {
                    emit_add_flags(ir, w, false, true);
                }
                emit_guest_write(ir, R_ADDR, R_RES, w);
                OpLowerResult::StoreTerminate { cycles: 3 }
            } else {
                OpLowerResult::Unsupported
            }
        }
        _ => OpLowerResult::Unsupported,
    }
}

/// Lowers a Stage 1 [`DecodedBlock`] into a shared [`JitIrBlock`] consumable by
/// BOTH Stage 2A `wasmulator-jit-wasm` and Stage 2B Cranelift `wasmulator-jit-native`.
///
/// Returns `None` if zero leading instructions can be lowered (avoiding zero-progress bailouts).
#[allow(clippy::too_many_arguments)]
pub(crate) fn lower_decoded_block_to_jit_ir(
    block: &DecodedBlock,
    model: CpuModel,
    start_eip: u32,
    cs_is_32: bool,
    cs_limit: u32,
    is_pm_non_v86: bool,
    can_use_mem: bool,
    phys_mask: u32,
) -> Option<LoweredJitBlock> {
    if block.is_empty() || block.is_idle_loop() {
        return None;
    }

    let mut ir = JitIrBlock::new(block.key().phys_pc);
    ir.push(JitOp::LoadCtx32 {
        dst: R_FL,
        offset: ctx_off::EFLAGS,
    });

    let mut cur_eip = start_eip;
    let mut emitted_insns = 0u32;
    let mut code_len_bytes = 0u32;
    let mut total_prefix_cycles = 0u32;
    let mut last_op_cycles = 0u32;
    let mut terminated = false;
    let mut read_seg_mask = 0u8;
    let mut write_seg_mask = 0u8;

    for &insn in block.insns() {
        let next_eip = if cs_is_32 {
            cur_eip.wrapping_add(u32::from(insn.len))
        } else {
            cur_eip.wrapping_add(u32::from(insn.len)) & 0xFFFF
        };

        // 1. Try body (ALU / MOV / shift / LEA / flags / extensions / memory load / memory store).
        match try_lower_body_insn(
            &mut ir,
            insn,
            model,
            can_use_mem,
            phys_mask,
            cur_eip,
            &mut read_seg_mask,
            &mut write_seg_mask,
        ) {
            OpLowerResult::Continue { cycles } => {
                ir.push(JitOp::AddCycles(cycles));
                total_prefix_cycles = total_prefix_cycles.saturating_add(cycles);
                last_op_cycles = cycles;
                emitted_insns += 1;
                code_len_bytes = code_len_bytes.saturating_add(u32::from(insn.len));
                cur_eip = next_eip;
                continue;
            }
            OpLowerResult::StoreTerminate { cycles } => {
                ir.push(JitOp::StoreCtx32 {
                    offset: ctx_off::EFLAGS,
                    src: R_FL,
                });
                ir.push(JitOp::AddCycles(cycles));
                ir.push(JitOp::Exit { next_pc: next_eip });
                total_prefix_cycles = total_prefix_cycles.saturating_add(cycles);
                last_op_cycles = cycles;
                emitted_insns += 1;
                code_len_bytes = code_len_bytes.saturating_add(u32::from(insn.len));
                terminated = true;
                break;
            }
            OpLowerResult::Unsupported => {}
        }

        // 2. Check branch terminators (`Jcc rel8`, `0F Jcc rel16/32`, `JMP rel8/16/32`, `LOOP*`, `JCXZ/JECXZ`).
        if insn.is_0f() && model.is_386() && (0x80..=0x8F).contains(&insn.opcode) {
            let target = next_eip.wrapping_add(insn.imm);
            let taken_eip = if insn.op32 { target } else { target & 0xFFFF };
            if !is_pm_non_v86 || taken_eip <= cs_limit {
                ir.push(JitOp::StoreCtx32 {
                    offset: ctx_off::EFLAGS,
                    src: R_FL,
                });
                emit_eval_cc(&mut ir, insn.opcode & 0x0F);
                ir.push(JitOp::AddCycles(3));
                ir.push(JitOp::ExitIfZero {
                    cond: R_T0,
                    next_pc: next_eip,
                });
                ir.push(JitOp::AddCycles(5));
                ir.push(JitOp::Exit { next_pc: taken_eip });
                total_prefix_cycles = total_prefix_cycles.saturating_add(3);
                last_op_cycles = 3;
                emitted_insns += 1;
                code_len_bytes = code_len_bytes.saturating_add(u32::from(insn.len));
                terminated = true;
                break;
            }
        } else if !insn.is_0f() {
            match insn.opcode {
                0x70..=0x7F => {
                    let target = next_eip.wrapping_add(insn.imm);
                    let taken_eip = if insn.op32 { target } else { target & 0xFFFF };
                    if !is_pm_non_v86 || taken_eip <= cs_limit {
                        ir.push(JitOp::StoreCtx32 {
                            offset: ctx_off::EFLAGS,
                            src: R_FL,
                        });
                        emit_eval_cc(&mut ir, insn.opcode & 0x0F);
                        ir.push(JitOp::AddCycles(3));
                        ir.push(JitOp::ExitIfZero {
                            cond: R_T0,
                            next_pc: next_eip,
                        });
                        ir.push(JitOp::AddCycles(5));
                        ir.push(JitOp::Exit { next_pc: taken_eip });
                        total_prefix_cycles = total_prefix_cycles.saturating_add(3);
                        last_op_cycles = 3;
                        emitted_insns += 1;
                        code_len_bytes = code_len_bytes.saturating_add(u32::from(insn.len));
                        terminated = true;
                        break;
                    }
                }
                0xE9 | 0xEB => {
                    let target = next_eip.wrapping_add(insn.imm);
                    let taken_eip = if insn.op32 { target } else { target & 0xFFFF };
                    if !is_pm_non_v86 || taken_eip <= cs_limit {
                        ir.push(JitOp::StoreCtx32 {
                            offset: ctx_off::EFLAGS,
                            src: R_FL,
                        });
                        ir.push(JitOp::AddCycles(8));
                        ir.push(JitOp::Exit { next_pc: taken_eip });
                        total_prefix_cycles = total_prefix_cycles.saturating_add(8);
                        last_op_cycles = 8;
                        emitted_insns += 1;
                        code_len_bytes = code_len_bytes.saturating_add(u32::from(insn.len));
                        terminated = true;
                        break;
                    }
                }
                0xE0..=0xE2 => {
                    let target = next_eip.wrapping_add(insn.imm);
                    let taken_eip = if insn.op32 { target } else { target & 0xFFFF };
                    if !is_pm_non_v86 || taken_eip <= cs_limit {
                        ir.push(JitOp::StoreCtx32 {
                            offset: ctx_off::EFLAGS,
                            src: R_FL,
                        });
                        let cx_width = if insn.addr32 {
                            JitWidth::U32
                        } else {
                            JitWidth::U16
                        };
                        emit_load_gpr(&mut ir, R_T0, 1, cx_width);
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: 1,
                        });
                        ir.push(JitOp::Sub32 {
                            dst: R_T0,
                            lhs: R_T0,
                            rhs: R_T1,
                        });
                        if !insn.addr32 {
                            ir.push(JitOp::Const32 {
                                dst: R_T1,
                                value: 0xFFFF,
                            });
                            ir.push(JitOp::And32 {
                                dst: R_T0,
                                lhs: R_T0,
                                rhs: R_T1,
                            });
                        }
                        emit_store_gpr(&mut ir, 1, cx_width, R_T0);
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: 0,
                        });
                        ir.push(JitOp::Ne32 {
                            dst: R_T0,
                            lhs: R_T0,
                            rhs: R_T1,
                        });
                        if insn.opcode == 0xE0 || insn.opcode == 0xE1 {
                            ir.push(JitOp::Const32 {
                                dst: R_T1,
                                value: 6,
                            });
                            ir.push(JitOp::ShrU32 {
                                dst: R_T2,
                                lhs: R_FL,
                                rhs: R_T1,
                            });
                            ir.push(JitOp::Const32 {
                                dst: R_T1,
                                value: 1,
                            });
                            ir.push(JitOp::And32 {
                                dst: R_T2,
                                lhs: R_T2,
                                rhs: R_T1,
                            });
                            if insn.opcode == 0xE0 {
                                ir.push(JitOp::Xor32 {
                                    dst: R_T2,
                                    lhs: R_T2,
                                    rhs: R_T1,
                                });
                            }
                            ir.push(JitOp::And32 {
                                dst: R_T0,
                                lhs: R_T0,
                                rhs: R_T2,
                            });
                        }
                        ir.push(JitOp::AddCycles(5));
                        ir.push(JitOp::ExitIfZero {
                            cond: R_T0,
                            next_pc: next_eip,
                        });
                        ir.push(JitOp::AddCycles(6));
                        ir.push(JitOp::Exit { next_pc: taken_eip });
                        total_prefix_cycles = total_prefix_cycles.saturating_add(5);
                        last_op_cycles = 5;
                        emitted_insns += 1;
                        code_len_bytes = code_len_bytes.saturating_add(u32::from(insn.len));
                        terminated = true;
                        break;
                    }
                }
                0xE3 => {
                    let target = next_eip.wrapping_add(insn.imm);
                    let taken_eip = if insn.op32 { target } else { target & 0xFFFF };
                    if !is_pm_non_v86 || taken_eip <= cs_limit {
                        ir.push(JitOp::StoreCtx32 {
                            offset: ctx_off::EFLAGS,
                            src: R_FL,
                        });
                        let cx_width = if insn.addr32 {
                            JitWidth::U32
                        } else {
                            JitWidth::U16
                        };
                        emit_load_gpr(&mut ir, R_T0, 1, cx_width);
                        ir.push(JitOp::Const32 {
                            dst: R_T1,
                            value: 0,
                        });
                        ir.push(JitOp::Eq32 {
                            dst: R_T0,
                            lhs: R_T0,
                            rhs: R_T1,
                        });
                        ir.push(JitOp::AddCycles(5));
                        ir.push(JitOp::ExitIfZero {
                            cond: R_T0,
                            next_pc: next_eip,
                        });
                        ir.push(JitOp::AddCycles(4));
                        ir.push(JitOp::Exit { next_pc: taken_eip });
                        total_prefix_cycles = total_prefix_cycles.saturating_add(5);
                        last_op_cycles = 5;
                        emitted_insns += 1;
                        code_len_bytes = code_len_bytes.saturating_add(u32::from(insn.len));
                        terminated = true;
                        break;
                    }
                }
                _ => {}
            }
        }

        // Unsupported instruction -> emit clean Bailout if we already lowered >= 1 op!
        if emitted_insns == 0 {
            return None;
        }
        ir.push(JitOp::StoreCtx32 {
            offset: ctx_off::EFLAGS,
            src: R_FL,
        });
        let reason = u32::from(insn.opcode) | (u32::from(insn.is_0f()) << 8);
        ir.push(JitOp::Bailout {
            pc: cur_eip,
            reason,
        });
        terminated = true;
        break;
    }

    if emitted_insns == 0 {
        return None;
    }

    if !terminated {
        ir.push(JitOp::StoreCtx32 {
            offset: ctx_off::EFLAGS,
            src: R_FL,
        });
        ir.push(JitOp::Exit { next_pc: cur_eip });
    }

    ir.guest_cycles = total_prefix_cycles;
    ir.guest_insns = emitted_insns;

    // Exact cycle-stopping parity condition with InterpreterExecutor:
    // Before the final instruction executes, `elapsed` must still be `< max_cycles`,
    // i.e. `remaining_budget > (total_prefix_cycles - last_op_cycles)`.
    let min_budget_required = total_prefix_cycles
        .saturating_sub(last_op_cycles)
        .saturating_add(1);

    Some(LoweredJitBlock {
        ir,
        min_budget_required,
        read_seg_mask,
        write_seg_mask,
        code_len_bytes: code_len_bytes.clamp(1, 4096) as u16,
    })
}
