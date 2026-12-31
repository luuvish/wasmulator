// SPDX-License-Identifier: MIT
//! Shared Hitachi SH-2 (SH7604) `DecodedBlock` -> `wasmulator_jit_wasm::JitIrBlock`
//! lowerer and linear guest-context ABI shared by BOTH Stage 2A
//! ([`crate::wasm_jit::Sh2WasmJitBackend`]) and Stage 2B
//! ([`crate::native_jit::Sh2NativeJitBackend`]).
//!
//! Features:
//! - Block-local 32-bit GPR register cache (`VReg(7..=13)`) + cached `SR` (`VReg(14)`)
//! - Base-register guard coalescing (`<= 4 KiB` window) across aligned loads/stores
//! - Bounded multi-store continuation (`<= 32 KiB` / `<= 9` pages, strictly below
//!   `NativeBlockCodeCache`'s 16-page threshold for zero false arena resets)
//! - Tight conditional self-loop unrolling (`4×` for `len <= 8`, `2×` for `9..=16`)
//!   covering both non-delayed (`BT`/`BF`) and delayed (`BT/S`/`BF/S`) SH-2 loops
//! - Exact SH-2 multi-cycle accounting (`1`/`2`/`3` cycles including taken vs not-taken
//!   `BT`/`BF` & `BT/S`/`BF/S`)
//! - Guard-before-commit memory ops in branch delay slots and full `Sh2Cache`
//!   coherence (`CCR.CE == 0` AND `CCR.CE == 1`) via [`Sh2BusAdapter`].

#![cfg(feature = "jit-wasm")]

use wasmulator_jit_wasm::{JitContextLayout, JitIrBlock, JitMemoryBus, JitOp, VReg};

use crate::cache::{DecodedBlock, DecodedBlockCache, PAGE_MASK};
use crate::ir::{ctrl_reg, sys_reg, DecodedOp, OpKind};
use crate::sh2_cache::Sh2Cache;
use crate::{sr_bit, Sh2Bus, Sh2State};

/// Linear byte offsets within the 112-byte SH-2 JIT guest context buffer.
pub mod jit_ctx_off {
    /// General-purpose registers `R0..R15` (`16 × u32` = 64 bytes at offsets `0..64`).
    pub const GPR_BASE: u32 = 0;
    /// Global Base Register `GBR` (`u32` at offset `64`).
    pub const GBR: u32 = 64;
    /// Multiply-and-Accumulate High `MACH` (`u32` at offset `68`).
    pub const MACH: u32 = 68;
    /// Multiply-and-Accumulate Low `MACL` (`u32` at offset `72`).
    pub const MACL: u32 = 72;
    /// Procedure Register `PR` (`u32` at offset `76`).
    pub const PR: u32 = 76;
    /// Status Register `SR` (`u32` at offset `80`).
    pub const SR: u32 = 80;
    /// Guest Program Counter `PC` (`u32` at offset `84`).
    pub const PC: u32 = 84;
    /// Store / bailout bitflags (`u32` at offset `88`).
    pub const STORE_FLAG: u32 = 88;
    /// Lowest inclusive guest byte address written (`u32` at offset `92`).
    pub const STORE_MIN: u32 = 92;
    /// Highest inclusive guest byte address written (`u32` at offset `96`).
    pub const STORE_MAX: u32 = 96;
    /// Physical 4 KiB page base / bailout reason (`u32` at offset `100`).
    pub const BLOCK_PAGE: u32 = 100;
    /// Vector Base Register `VBR` (`u32` at offset `104`).
    pub const VBR: u32 = 104;
    /// Total byte size of the guest context buffer (`112` bytes, 8-byte aligned).
    pub const SIZE: usize = 112;
}

/// Shared [`JitContextLayout`] describing [`jit_ctx_off`] for both Stage 2A
/// `wasmulator-jit-wasm` and Stage 2B `wasmulator-jit-native`.
pub const SH2_JIT_LAYOUT: JitContextLayout = JitContextLayout {
    ctx_size: jit_ctx_off::SIZE,
    pc_off: jit_ctx_off::PC,
    store_flag_off: jit_ctx_off::STORE_FLAG,
    store_min_off: jit_ctx_off::STORE_MIN,
    store_max_off: jit_ctx_off::STORE_MAX,
    block_page_off: jit_ctx_off::BLOCK_PAGE,
};

/// Maximum byte span between stores in a single JIT block (`32 KiB`, at most
/// 9 physical 4 KiB pages — strictly below `NativeBlockCodeCache`'s 16-page threshold).
const MAX_MULTI_STORE_SPAN: i64 = 32_768;

/// Maximum byte span for coalesced base-register load/store guards (`4 KiB`).
const MAX_COALESCED_GUARD_SPAN: i64 = 4_096;

/// Scratch virtual registers (`VReg(0..=5)` — independent `i32` & `i64` lanes).
const T0: VReg = VReg(0);
const T1: VReg = VReg(1);
const T2: VReg = VReg(2);
const T3: VReg = VReg(3);
const T4: VReg = VReg(4);
const T5: VReg = VReg(5);
/// Reserved 32-bit virtual register holding resolved branch target or taken flag across delay slots.
const V_NEXT_PC: VReg = VReg(6);
/// Block-local 32-bit SH-2 GPR cache (`VReg(7..=13)` = 7 slots).
const GPR_CACHE_BASE: u8 = 7;
const GPR_CACHE_SLOTS: usize = 7;
/// Block-local cached `SR` register (`VReg(14)`).
const V_SR: VReg = VReg(14);
/// Permanently zero-initialized virtual register (`0u32` & `0u64`).
const V_ZERO: VReg = VReg(15);

#[inline(always)]
const fn gpr_off(reg: u8) -> u32 {
    jit_ctx_off::GPR_BASE + ((reg & 15) as u32) * 4
}

/// True if `pc` is a 2-byte aligned external code address (`0x0000_0000..=0x3FFF_FFFF`)
/// eligible for Stage 2A/2B JIT execution.
#[inline(always)]
pub(crate) const fn is_direct_jit_pc(pc: u32) -> bool {
    (pc & 1) == 0 && pc < 0x4000_0000
}

/// True if `state` is ready for direct Stage 2A/2B JIT block execution.
#[inline(always)]
pub(crate) const fn is_direct_jit_mode(state: &Sh2State) -> bool {
    !state.in_delay_slot && !state.sleeping && is_direct_jit_pc(state.pc)
}

/// Returns `true` if `op` can be lowered directly to `wasmulator_jit_wasm::JitOp`
/// with 100% bit-exact parity against [`crate::execute_op`].
#[inline]
pub(crate) const fn is_jit_op_supported(op: DecodedOp) -> bool {
    match op.kind {
        OpKind::Nop
        | OpKind::Clrt
        | OpKind::Sett
        | OpKind::Clrmac
        | OpKind::MovImm
        | OpKind::MovReg
        | OpKind::MovBLoad
        | OpKind::MovWLoad
        | OpKind::MovLLoad
        | OpKind::MovBLoadPost
        | OpKind::MovWLoadPost
        | OpKind::MovLLoadPost
        | OpKind::MovBStore
        | OpKind::MovWStore
        | OpKind::MovLStore
        | OpKind::MovBStorePre
        | OpKind::MovWStorePre
        | OpKind::MovLStorePre
        | OpKind::MovBLoadR0
        | OpKind::MovWLoadR0
        | OpKind::MovLLoadR0
        | OpKind::MovBStoreR0
        | OpKind::MovWStoreR0
        | OpKind::MovLStoreR0
        | OpKind::MovBLoadDisp
        | OpKind::MovWLoadDisp
        | OpKind::MovLLoadDisp
        | OpKind::MovBStoreDisp
        | OpKind::MovWStoreDisp
        | OpKind::MovLStoreDisp
        | OpKind::MovBLoadGbr
        | OpKind::MovWLoadGbr
        | OpKind::MovLLoadGbr
        | OpKind::MovBStoreGbr
        | OpKind::MovWStoreGbr
        | OpKind::MovLStoreGbr
        | OpKind::MovWLoadPc
        | OpKind::MovLLoadPc
        | OpKind::Mova
        | OpKind::Movt
        | OpKind::SwapB
        | OpKind::SwapW
        | OpKind::Xtrct
        | OpKind::Add
        | OpKind::AddImm
        | OpKind::Addc
        | OpKind::Addv
        | OpKind::Sub
        | OpKind::Subc
        | OpKind::Subv
        | OpKind::Neg
        | OpKind::Negc
        | OpKind::Dt
        | OpKind::MulL
        | OpKind::MuluW
        | OpKind::MulsW
        | OpKind::DmulsL
        | OpKind::DmuluL
        | OpKind::Div0U
        | OpKind::Div0S
        | OpKind::Div1
        | OpKind::ExtuB
        | OpKind::ExtuW
        | OpKind::ExtsB
        | OpKind::ExtsW
        | OpKind::CmpEq
        | OpKind::CmpEqImm
        | OpKind::CmpHs
        | OpKind::CmpGe
        | OpKind::CmpHi
        | OpKind::CmpGt
        | OpKind::CmpPz
        | OpKind::CmpPl
        | OpKind::CmpStr
        | OpKind::And
        | OpKind::AndImm
        | OpKind::Or
        | OpKind::OrImm
        | OpKind::Xor
        | OpKind::XorImm
        | OpKind::Not
        | OpKind::Tst
        | OpKind::TstImm
        | OpKind::Shll
        | OpKind::Shlr
        | OpKind::Shal
        | OpKind::Shar
        | OpKind::Rotl
        | OpKind::Rotr
        | OpKind::Rotcl
        | OpKind::Rotcr
        | OpKind::Shll2
        | OpKind::Shlr2
        | OpKind::Shll8
        | OpKind::Shlr8
        | OpKind::Shll16
        | OpKind::Shlr16
        | OpKind::Bt
        | OpKind::Bf
        | OpKind::Bts
        | OpKind::Bfs
        | OpKind::Bra
        | OpKind::Bsr
        | OpKind::Braf
        | OpKind::Bsrf
        | OpKind::Jmp
        | OpKind::Jsr
        | OpKind::Rts => true,
        OpKind::Sts => matches!(op.m, sys_reg::MACH | sys_reg::MACL | sys_reg::PR),
        OpKind::Lds => matches!(op.n, sys_reg::MACH | sys_reg::MACL | sys_reg::PR),
        OpKind::Stc => matches!(op.m, ctrl_reg::SR | ctrl_reg::GBR | ctrl_reg::VBR),
        OpKind::Ldc => matches!(op.n, ctrl_reg::GBR | ctrl_reg::VBR),
        _ => false,
    }
}

#[inline]
const fn modified_gprs(op: DecodedOp) -> (Option<u8>, Option<u8>) {
    match op.kind {
        OpKind::MovImm
        | OpKind::MovReg
        | OpKind::MovBLoad
        | OpKind::MovWLoad
        | OpKind::MovLLoad
        | OpKind::MovBLoadR0
        | OpKind::MovWLoadR0
        | OpKind::MovLLoadR0
        | OpKind::MovLLoadDisp
        | OpKind::MovWLoadPc
        | OpKind::MovLLoadPc
        | OpKind::Movt
        | OpKind::SwapB
        | OpKind::SwapW
        | OpKind::Xtrct
        | OpKind::Add
        | OpKind::AddImm
        | OpKind::Addc
        | OpKind::Addv
        | OpKind::Sub
        | OpKind::Subc
        | OpKind::Subv
        | OpKind::Neg
        | OpKind::Negc
        | OpKind::Dt
        | OpKind::Div1
        | OpKind::ExtuB
        | OpKind::ExtuW
        | OpKind::ExtsB
        | OpKind::ExtsW
        | OpKind::And
        | OpKind::Or
        | OpKind::Xor
        | OpKind::Not
        | OpKind::Shll
        | OpKind::Shlr
        | OpKind::Shal
        | OpKind::Shar
        | OpKind::Rotl
        | OpKind::Rotr
        | OpKind::Rotcl
        | OpKind::Rotcr
        | OpKind::Shll2
        | OpKind::Shlr2
        | OpKind::Shll8
        | OpKind::Shlr8
        | OpKind::Shll16
        | OpKind::Shlr16
        | OpKind::Sts
        | OpKind::Stc
        | OpKind::MovBStorePre
        | OpKind::MovWStorePre
        | OpKind::MovLStorePre => (Some(op.n), None),
        OpKind::MovBLoadPost | OpKind::MovWLoadPost | OpKind::MovLLoadPost => {
            if op.n != op.m {
                (Some(op.n), Some(op.m))
            } else {
                (Some(op.n), None)
            }
        }
        OpKind::MovBLoadDisp
        | OpKind::MovWLoadDisp
        | OpKind::MovBLoadGbr
        | OpKind::MovWLoadGbr
        | OpKind::MovLLoadGbr
        | OpKind::Mova
        | OpKind::AndImm
        | OpKind::OrImm
        | OpKind::XorImm => (Some(0), None),
        _ => (None, None),
    }
}

#[inline]
const fn op_modifies_gpr(op: DecodedOp, reg: u8) -> bool {
    let (a, b) = modified_gprs(op);
    matches!(a, Some(x) if x == reg) || matches!(b, Some(x) if x == reg)
}

#[inline]
const fn simple_base_mem_info(op: DecodedOp) -> Option<(u8, i64, u32, i64)> {
    match op.kind {
        OpKind::MovBLoad => Some((op.m, 0, 0, 1)),
        OpKind::MovWLoad => Some((op.m, 0, 1, 2)),
        OpKind::MovLLoad => Some((op.m, 0, 3, 4)),
        OpKind::MovBLoadDisp => Some((op.m, op.imm as i64, 0, 1)),
        OpKind::MovWLoadDisp => Some((op.m, (op.imm as i64) * 2, 1, 2)),
        OpKind::MovLLoadDisp => Some((op.m, (op.imm as i64) * 4, 3, 4)),
        OpKind::MovBStore => Some((op.n, 0, 0, 1)),
        OpKind::MovWStore => Some((op.n, 0, 1, 2)),
        OpKind::MovLStore => Some((op.n, 0, 3, 4)),
        OpKind::MovBStoreDisp => Some((op.n, op.imm as i64, 0, 1)),
        OpKind::MovWStoreDisp => Some((op.n, (op.imm as i64) * 2, 1, 2)),
        OpKind::MovLStoreDisp => Some((op.n, (op.imm as i64) * 4, 3, 4)),
        _ => None,
    }
}

#[inline]
const fn store_span_info(op: DecodedOp) -> Option<(u8, i64, i64)> {
    match op.kind {
        OpKind::MovBStore => Some((op.n, 0, 0)),
        OpKind::MovWStore => Some((op.n, 0, 0)),
        OpKind::MovLStore => Some((op.n, 0, 0)),
        OpKind::MovBStoreDisp => Some((op.n, op.imm as i64, 0)),
        OpKind::MovWStoreDisp => Some((op.n, (op.imm as i64) * 2, 0)),
        OpKind::MovLStoreDisp => Some((op.n, (op.imm as i64) * 4, 0)),
        OpKind::MovBStorePre => Some((op.n, -1, -1)),
        OpKind::MovWStorePre => Some((op.n, -2, -2)),
        OpKind::MovLStorePre => Some((op.n, -4, -4)),
        _ => None,
    }
}

// ============================================================================
// Block-Local 32-bit GPR + SR Register Cache
// ============================================================================

#[derive(Copy, Clone, Default)]
struct RegSlot {
    reg: u8,
    valid: bool,
    dirty: bool,
    stamp: u32,
}

struct RegCache32 {
    slots: [RegSlot; GPR_CACHE_SLOTS],
    clock: u32,
    sr_loaded: bool,
    sr_dirty: bool,
}

impl RegCache32 {
    const fn new() -> Self {
        Self {
            slots: [RegSlot {
                reg: 0,
                valid: false,
                dirty: false,
                stamp: 0,
            }; GPR_CACHE_SLOTS],
            clock: 0,
            sr_loaded: false,
            sr_dirty: false,
        }
    }

    #[inline]
    fn find(&self, reg: u8) -> Option<usize> {
        let mut i = 0;
        while i < GPR_CACHE_SLOTS {
            if self.slots[i].valid && self.slots[i].reg == reg {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    #[inline]
    fn alloc_slot(&mut self, ir: &mut JitIrBlock, avoid: Option<u8>) -> usize {
        for i in 0..GPR_CACHE_SLOTS {
            if !self.slots[i].valid {
                return i;
            }
        }
        let mut victim = 0usize;
        let mut best_stamp = u32::MAX;
        for i in 0..GPR_CACHE_SLOTS {
            if Some(self.slots[i].reg) == avoid {
                continue;
            }
            if self.slots[i].stamp < best_stamp {
                best_stamp = self.slots[i].stamp;
                victim = i;
            }
        }
        if self.slots[victim].valid && self.slots[victim].dirty {
            let vreg = VReg(GPR_CACHE_BASE + victim as u8);
            ir.push(JitOp::StoreCtx32 {
                offset: gpr_off(self.slots[victim].reg),
                src: vreg,
            });
        }
        self.slots[victim].valid = false;
        self.slots[victim].dirty = false;
        victim
    }

    #[inline]
    fn read(&mut self, ir: &mut JitIrBlock, reg: u8, avoid: Option<u8>) -> VReg {
        self.clock = self.clock.wrapping_add(1);
        if let Some(idx) = self.find(reg) {
            self.slots[idx].stamp = self.clock;
            return VReg(GPR_CACHE_BASE + idx as u8);
        }
        let idx = self.alloc_slot(ir, avoid);
        let vreg = VReg(GPR_CACHE_BASE + idx as u8);
        ir.push(JitOp::LoadCtx32 {
            dst: vreg,
            offset: gpr_off(reg),
        });
        self.slots[idx] = RegSlot {
            reg,
            valid: true,
            dirty: false,
            stamp: self.clock,
        };
        vreg
    }

    #[inline]
    fn read_pair(&mut self, ir: &mut JitIrBlock, a: u8, b: u8) -> (VReg, VReg) {
        let va = self.read(ir, a, Some(b));
        let vb = self.read(ir, b, Some(a));
        (va, vb)
    }

    #[inline]
    fn write_dest(&mut self, ir: &mut JitIrBlock, reg: u8, avoid: Option<u8>) -> VReg {
        self.clock = self.clock.wrapping_add(1);
        if let Some(idx) = self.find(reg) {
            self.slots[idx].dirty = true;
            self.slots[idx].stamp = self.clock;
            return VReg(GPR_CACHE_BASE + idx as u8);
        }
        let idx = self.alloc_slot(ir, avoid);
        self.slots[idx] = RegSlot {
            reg,
            valid: true,
            dirty: true,
            stamp: self.clock,
        };
        VReg(GPR_CACHE_BASE + idx as u8)
    }

    #[inline]
    fn write_val(&mut self, ir: &mut JitIrBlock, reg: u8, src: VReg) {
        let dst = self.write_dest(ir, reg, None);
        if dst != src {
            ir.push(JitOp::Mov32 { dst, src });
        }
    }

    #[inline]
    fn read_sr(&mut self, ir: &mut JitIrBlock) -> VReg {
        if !self.sr_loaded {
            ir.push(JitOp::LoadCtx32 {
                dst: V_SR,
                offset: jit_ctx_off::SR,
            });
            self.sr_loaded = true;
        }
        V_SR
    }

    #[inline]
    fn mark_sr_dirty(&mut self) {
        self.sr_loaded = true;
        self.sr_dirty = true;
    }

    fn flush_dirty(&mut self, ir: &mut JitIrBlock) {
        for i in 0..GPR_CACHE_SLOTS {
            if self.slots[i].valid && self.slots[i].dirty {
                ir.push(JitOp::StoreCtx32 {
                    offset: gpr_off(self.slots[i].reg),
                    src: VReg(GPR_CACHE_BASE + i as u8),
                });
                self.slots[i].dirty = false;
            }
        }
        if self.sr_loaded && self.sr_dirty {
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::SR,
                src: V_SR,
            });
            self.sr_dirty = false;
        }
    }
}

#[derive(Copy, Clone, Default)]
struct ProvenBase {
    valid: bool,
    min_off: i64,
    max_end: i64,
    align_mask: u32,
    ram_non_smc: bool,
}

// ============================================================================
// Block Planning & Self-Loop Unrolling Analysis
// ============================================================================

struct BlockPlan {
    straight_count: usize,
    include_branch: bool,
    unroll_factor: u32,
    unroll_non_delayed: bool,
}

fn plan_block(block: &DecodedBlock) -> BlockPlan {
    let ops = block.ops();
    let len = ops.len();
    let straight_limit = if block.has_branch_pair() {
        len - 2
    } else {
        len
    };

    let mut store_base: Option<(u8, i64, i64)> = None;
    let mut store_base_delta: i64 = 0;
    let mut store_base_clobbered = false;
    let mut straight_count = 0usize;

    for &insn in ops.iter().take(straight_limit) {
        if insn.is_delayed_branch() || !is_jit_op_supported(insn) {
            break;
        }
        if insn.is_store() {
            match store_span_info(insn) {
                Some((base, rel_off, pre_step)) => {
                    let eff_off = store_base_delta + rel_off;
                    match store_base {
                        None => {
                            store_base = Some((base, rel_off, rel_off));
                            store_base_delta = pre_step;
                        }
                        Some((sb, min_o, max_o)) => {
                            if store_base_clobbered || base != sb {
                                break;
                            }
                            let nmin = min_o.min(eff_off);
                            let nmax = max_o.max(eff_off);
                            if (nmax - nmin) > MAX_MULTI_STORE_SPAN {
                                break;
                            }
                            store_base = Some((sb, nmin, nmax));
                            store_base_delta += pre_step;
                        }
                    }
                }
                None => {
                    if store_base.is_some() {
                        break;
                    }
                    store_base = Some((0xFF, 0, 0));
                    store_base_clobbered = true;
                }
            }
        } else if let Some((sb, _, _)) = store_base {
            if sb < 16 && op_modifies_gpr(insn, sb) {
                if insn.kind == OpKind::AddImm && insn.n == sb {
                    store_base_delta += insn.imm as i64;
                    if store_base_delta.abs() > MAX_MULTI_STORE_SPAN {
                        store_base_clobbered = true;
                    }
                } else {
                    store_base_clobbered = true;
                }
            }
        }

        straight_count += 1;

        if matches!(insn.kind, OpKind::Bt | OpKind::Bf) {
            break;
        }
    }

    let mut include_branch = false;
    if straight_count == straight_limit && block.has_branch_pair() {
        let branch_op = ops[len - 2];
        let delay_op = ops[len - 1];
        if is_jit_op_supported(branch_op)
            && is_jit_op_supported(delay_op)
            && !delay_op.is_slot_illegal()
        {
            let delay_store_ok = if delay_op.is_store() {
                match (store_base, store_span_info(delay_op)) {
                    (None, _) => true,
                    (Some((sb, min_o, max_o)), Some((base, rel_off, _))) if sb < 16 => {
                        let eff = store_base_delta + rel_off;
                        !store_base_clobbered
                            && base == sb
                            && (max_o.max(eff) - min_o.min(eff)) <= MAX_MULTI_STORE_SPAN
                    }
                    _ => false,
                }
            } else {
                true
            };
            include_branch = delay_store_ok;
        }
    }

    // Tight conditional self-loop unrolling (`4×` for `len <= 8`, `2×` for `9..=16`).
    let mut unroll_factor = 1u32;
    let mut unroll_non_delayed = false;
    let start_pc = block.start_pc();

    if include_branch && len <= 16 {
        let branch_op = ops[len - 2];
        if matches!(branch_op.kind, OpKind::Bts | OpKind::Bfs) {
            let branch_pc = start_pc.wrapping_add(((len - 2) as u32) * 2);
            let target = branch_pc
                .wrapping_add(4)
                .wrapping_add(((branch_op.imm as i32) << 1) as u32);
            if target == start_pc {
                let cand = if len <= 8 { 4 } else { 2 };
                if self_loop_stores_safe_to_unroll(ops, cand) {
                    unroll_factor = cand;
                }
            }
        }
    } else if !block.has_branch_pair() && straight_count == len && (2..=16).contains(&len) {
        let branch_op = ops[len - 1];
        if matches!(branch_op.kind, OpKind::Bt | OpKind::Bf) {
            let branch_pc = start_pc.wrapping_add(((len - 1) as u32) * 2);
            let target = branch_pc
                .wrapping_add(4)
                .wrapping_add(((branch_op.imm as i32) << 1) as u32);
            if target == start_pc {
                let cand = if len <= 8 { 4 } else { 2 };
                if self_loop_stores_safe_to_unroll(ops, cand) {
                    unroll_factor = cand;
                    unroll_non_delayed = true;
                }
            }
        }
    }

    BlockPlan {
        straight_count,
        include_branch,
        unroll_factor,
        unroll_non_delayed,
    }
}

fn self_loop_stores_safe_to_unroll(ops: &[DecodedOp], factor: u32) -> bool {
    let mut store_base: Option<u8> = None;
    let mut min_off = i64::MAX;
    let mut max_off = i64::MIN;
    let mut iter_delta = 0i64;

    for &op in ops {
        if op.is_store() {
            let Some((base, rel_off, pre_step)) = store_span_info(op) else {
                return false;
            };
            match store_base {
                None => store_base = Some(base),
                Some(b) if b == base => {}
                Some(_) => return false,
            }
            let eff = iter_delta + rel_off;
            min_off = min_off.min(eff);
            max_off = max_off.max(eff);
            iter_delta += pre_step;
        }
    }

    let Some(base) = store_base else {
        return true;
    };

    let mut net_delta = 0i64;
    for &op in ops {
        if op_modifies_gpr(op, base) {
            match op.kind {
                OpKind::AddImm if op.n == base => net_delta += op.imm as i64,
                OpKind::MovBStorePre if op.n == base => net_delta -= 1,
                OpKind::MovWStorePre if op.n == base => net_delta -= 2,
                OpKind::MovLStorePre if op.n == base => net_delta -= 4,
                _ => return false,
            }
        }
    }
    let total_stride = net_delta.abs() * i64::from(factor.saturating_sub(1));
    ((max_off - min_off) + total_stride) <= 4_096
}

// ============================================================================
// Public Lowerer Entry Point
// ============================================================================

/// Lowers a pre-decoded SH-2 [`DecodedBlock`] into a shared
/// [`wasmulator_jit_wasm::JitIrBlock`] consumable by BOTH Stage 2A `jit-wasm`
/// and Stage 2B `jit-native` (Cranelift).
pub fn lower_sh2_block_to_ir(block: &DecodedBlock) -> Option<JitIrBlock> {
    if block.is_empty() || block.is_idle_loop() || !is_direct_jit_pc(block.start_pc()) {
        return None;
    }

    let plan = plan_block(block);
    if plan.straight_count == 0 && !plan.include_branch {
        return None;
    }

    let ops = block.ops();
    let len = ops.len();
    let start_pc = block.start_pc();
    let block_phys_page = block.phys_page();

    let mut ir = JitIrBlock::new(start_pc);
    // Tag with normalized 29-bit physical 4 KiB page so cached (`0x0xxx`) and
    // cache-through (`0x2xxx`) aliases share exact SMC invalidation.
    ir.block_page = block_phys_page;

    let mut regs = RegCache32::new();
    let mut emitted_insns = 0u32;
    let mut cycles_emitted = 0u32;
    let mut cycles_accounted = 0u32;

    if plan.unroll_factor > 1 {
        if plan.unroll_non_delayed {
            let branch_idx = len - 1;
            let branch_op = ops[branch_idx];
            let branch_pc = start_pc.wrapping_add((branch_idx as u32) * 2);
            let fallthrough = branch_pc.wrapping_add(2);

            for iter in 0..plan.unroll_factor {
                let is_last = iter + 1 == plan.unroll_factor;
                let mut proven = [ProvenBase::default(); 16];
                lower_straight_slice(
                    &mut ir,
                    &mut regs,
                    &mut proven,
                    &ops[..branch_idx],
                    start_pc,
                    block_phys_page,
                    true,
                    &mut emitted_insns,
                    &mut cycles_emitted,
                    &mut cycles_accounted,
                );
                // Non-delayed BT/BF: 1 cycle if not taken, 3 cycles if taken!
                emit_t_branch_cond(&mut ir, &mut regs, branch_op.kind, T0);
                emitted_insns += 1;
                regs.flush_dirty(&mut ir);
                let delta_not_taken = (cycles_emitted + 1) - cycles_accounted;
                if delta_not_taken > 0 {
                    ir.push(JitOp::AddCycles(delta_not_taken));
                }
                ir.push(JitOp::ExitIfZero {
                    cond: T0,
                    next_pc: fallthrough,
                });
                // Taken path: +2 extra cycles (total +3 for taken BT/BF).
                ir.push(JitOp::AddCycles(2));
                cycles_emitted += 3;
                cycles_accounted = cycles_emitted;
                if is_last {
                    ir.push(JitOp::Exit { next_pc: start_pc });
                }
            }
        } else {
            let branch_idx = len - 2;
            let branch_op = ops[branch_idx];
            let delay_op = ops[len - 1];
            let branch_pc = start_pc.wrapping_add((branch_idx as u32) * 2);
            let fallthrough = branch_pc.wrapping_add(4);

            for iter in 0..plan.unroll_factor {
                let is_last = iter + 1 == plan.unroll_factor;
                let mut proven = [ProvenBase::default(); 16];
                lower_straight_slice(
                    &mut ir,
                    &mut regs,
                    &mut proven,
                    &ops[..branch_idx],
                    start_pc,
                    block_phys_page,
                    true,
                    &mut emitted_insns,
                    &mut cycles_emitted,
                    &mut cycles_accounted,
                );
                if !is_last {
                    lower_unrolled_delayed_self_branch(
                        &mut ir,
                        &mut regs,
                        branch_op,
                        delay_op,
                        branch_pc,
                        start_pc,
                        fallthrough,
                        block_phys_page,
                        &mut emitted_insns,
                        &mut cycles_emitted,
                        &mut cycles_accounted,
                    );
                } else {
                    lower_final_delayed_branch_pair(
                        &mut ir,
                        &mut regs,
                        branch_op,
                        delay_op,
                        branch_pc,
                        fallthrough,
                        &mut emitted_insns,
                        &mut cycles_emitted,
                        &mut cycles_accounted,
                    );
                }
            }
        }

        ir.guest_cycles = cycles_emitted;
        ir.guest_insns = emitted_insns;
        return Some(ir);
    }

    // Standard single-pass block lowering.
    let mut proven = [ProvenBase::default(); 16];
    let last_is_non_delayed_branch = !plan.include_branch
        && plan.straight_count > 0
        && matches!(ops[plan.straight_count - 1].kind, OpKind::Bt | OpKind::Bf);

    let straight_body_len = if last_is_non_delayed_branch {
        plan.straight_count - 1
    } else {
        plan.straight_count
    };

    lower_straight_slice(
        &mut ir,
        &mut regs,
        &mut proven,
        &ops[..straight_body_len],
        start_pc,
        block_phys_page,
        plan.include_branch || last_is_non_delayed_branch,
        &mut emitted_insns,
        &mut cycles_emitted,
        &mut cycles_accounted,
    );

    if last_is_non_delayed_branch {
        let branch_op = ops[straight_body_len];
        let branch_pc = start_pc.wrapping_add((straight_body_len as u32) * 2);
        let target = branch_pc
            .wrapping_add(4)
            .wrapping_add(((branch_op.imm as i32) << 1) as u32);
        let fallthrough = branch_pc.wrapping_add(2);
        emit_t_branch_cond(&mut ir, &mut regs, branch_op.kind, T0);
        emitted_insns += 1;
        regs.flush_dirty(&mut ir);
        let rem_not_taken = (cycles_emitted + 1) - cycles_accounted;
        if rem_not_taken > 0 {
            ir.push(JitOp::AddCycles(rem_not_taken));
        }
        ir.push(JitOp::ExitIfZero {
            cond: T0,
            next_pc: fallthrough,
        });
        ir.push(JitOp::AddCycles(2));
        ir.push(JitOp::Exit { next_pc: target });
        ir.guest_cycles = cycles_emitted + 3;
        ir.guest_insns = emitted_insns;
        return Some(ir);
    }

    if !plan.include_branch {
        let next_pc = start_pc.wrapping_add((plan.straight_count as u32) * 2);
        regs.flush_dirty(&mut ir);
        let rem = cycles_emitted - cycles_accounted;
        if rem > 0 {
            ir.push(JitOp::AddCycles(rem));
        }
        ir.push(JitOp::Exit { next_pc });
        ir.guest_cycles = cycles_emitted;
        ir.guest_insns = emitted_insns;
        return Some(ir);
    }

    let branch_idx = len - 2;
    let branch_op = ops[branch_idx];
    let delay_op = ops[len - 1];
    let branch_pc = start_pc.wrapping_add((branch_idx as u32) * 2);
    let fallthrough = branch_pc.wrapping_add(4);

    lower_final_delayed_branch_pair(
        &mut ir,
        &mut regs,
        branch_op,
        delay_op,
        branch_pc,
        fallthrough,
        &mut emitted_insns,
        &mut cycles_emitted,
        &mut cycles_accounted,
    );

    ir.guest_cycles = cycles_emitted;
    ir.guest_insns = emitted_insns;
    Some(ir)
}

// ============================================================================
// Straight-Line Lowering, Coalesced Guards & Multi-Store Continuation
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn lower_straight_slice(
    ir: &mut JitIrBlock,
    regs: &mut RegCache32,
    proven: &mut [ProvenBase; 16],
    ops: &[DecodedOp],
    start_pc: u32,
    block_phys_page: u32,
    followed_by_branch: bool,
    emitted_insns: &mut u32,
    cycles_emitted: &mut u32,
    cycles_accounted: &mut u32,
) {
    let slice_len = ops.len();
    for (idx, &insn) in ops.iter().enumerate() {
        let insn_pc = start_pc.wrapping_add((idx as u32) * 2);
        let has_more_after = (idx + 1 < slice_len) || followed_by_branch;
        let cyc = insn.base_cycles();

        if insn.is_mem_op() {
            lower_straight_mem_op(
                ir,
                regs,
                proven,
                ops,
                idx,
                insn_pc,
                block_phys_page,
                has_more_after,
                *cycles_emitted,
                cycles_accounted,
            );
            *emitted_insns += 1;
            *cycles_emitted += cyc;
        } else {
            lower_non_mem_op(ir, regs, insn, insn_pc);
            *emitted_insns += 1;
            *cycles_emitted += cyc;
        }

        let (m0, m1) = modified_gprs(insn);
        if let Some(r) = m0 {
            proven[r as usize].valid = false;
        }
        if let Some(r) = m1 {
            proven[r as usize].valid = false;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_straight_mem_op(
    ir: &mut JitIrBlock,
    regs: &mut RegCache32,
    proven: &mut [ProvenBase; 16],
    ops: &[DecodedOp],
    idx: usize,
    insn_pc: u32,
    block_phys_page: u32,
    has_more_after: bool,
    cycles_before: u32,
    cycles_accounted: &mut u32,
) {
    let op = ops[idx];

    // Compile-time constant PC-relative loads (`MOV.W/L @(disp, PC), Rn`).
    if matches!(op.kind, OpKind::MovWLoadPc | OpKind::MovLLoadPc) {
        let vaddr = if op.kind == OpKind::MovWLoadPc {
            insn_pc
                .wrapping_add(4)
                .wrapping_add((op.imm as u16 as u32) << 1)
        } else {
            (insn_pc.wrapping_add(4) & !3).wrapping_add((op.imm as u16 as u32) << 2)
        };
        if vaddr < 0x4000_0000 {
            ir.push(JitOp::Const32 {
                dst: T0,
                value: vaddr,
            });
            emit_mem_access_body(ir, regs, op);
            return;
        }
        regs.flush_dirty(ir);
        let delta = cycles_before - *cycles_accounted;
        if delta > 0 {
            ir.push(JitOp::AddCycles(delta));
            *cycles_accounted = cycles_before;
        }
        ir.push(JitOp::Exit { next_pc: insn_pc });
        return;
    }

    // Coalesced base-register proof fast-path for simple disp/indirect ops.
    if let Some((base, off, align_mask, width)) = simple_base_mem_info(op) {
        let pb = proven[base as usize];
        let need_ram_non_smc = op.is_store() && has_more_after;
        if pb.valid
            && ((off as u32) & align_mask) == 0
            && align_mask <= pb.align_mask
            && off >= pb.min_off
            && (off + width) <= pb.max_end
            && (!need_ram_non_smc || pb.ram_non_smc)
        {
            emit_unchecked_vaddr32(ir, regs, base, off as i32 as u32);
            emit_mem_access_body(ir, regs, op);
            return;
        }

        if ((off as u32) & align_mask) == 0 {
            if let Some(group) =
                scan_coalesced_base_group(ops, idx, base, has_more_after || idx + 1 < ops.len())
            {
                emit_coalesced_base_guard(
                    ir,
                    regs,
                    base,
                    group.min_off,
                    group.max_end,
                    group.align_mask,
                    group.need_ram_non_smc,
                    block_phys_page,
                    insn_pc,
                    cycles_before,
                    cycles_accounted,
                );
                proven[base as usize] = ProvenBase {
                    valid: true,
                    min_off: group.min_off,
                    max_end: group.max_end,
                    align_mask: group.align_mask,
                    ram_non_smc: group.need_ram_non_smc,
                };
                emit_unchecked_vaddr32(ir, regs, base, off as i32 as u32);
                emit_mem_access_body(ir, regs, op);
                return;
            }
        }
    }

    // Standard single-op guard -> computes `T0 = vaddr` (`< 0x4000_0000`) and `T3 = guard_failed`.
    emit_single_mem_guard(ir, regs, op);
    regs.flush_dirty(ir);
    let delta = cycles_before - *cycles_accounted;
    if delta > 0 {
        ir.push(JitOp::AddCycles(delta));
        *cycles_accounted = cycles_before;
    }
    ir.push(JitOp::ExitIfNonZero {
        cond: T3,
        next_pc: insn_pc,
    });

    emit_mem_access_body(ir, regs, op);

    // For stores followed by more instructions, exit if store touched potential MMIO or self code page (SMC).
    if op.is_store() && has_more_after {
        emit_post_store_mmio_or_smc_check(ir, block_phys_page);
        regs.flush_dirty(ir);
        let after_cycles = cycles_before + op.base_cycles();
        let delta_after = after_cycles - *cycles_accounted;
        if delta_after > 0 {
            ir.push(JitOp::AddCycles(delta_after));
            *cycles_accounted = after_cycles;
        }
        ir.push(JitOp::ExitIfNonZero {
            cond: T3,
            next_pc: insn_pc.wrapping_add(2),
        });
    }
}

struct CoalescedBaseGroup {
    min_off: i64,
    max_end: i64,
    align_mask: u32,
    need_ram_non_smc: bool,
}

fn scan_coalesced_base_group(
    ops: &[DecodedOp],
    start_idx: usize,
    base: u8,
    block_continues_past_slice: bool,
) -> Option<CoalescedBaseGroup> {
    let mut min_off = i64::MAX;
    let mut max_end = i64::MIN;
    let mut align_mask = 0u32;
    let mut need_ram_non_smc = false;
    let mut count = 0usize;

    for (j, &op) in ops.iter().enumerate().skip(start_idx) {
        if let Some((b, off, am, width)) = simple_base_mem_info(op) {
            if b == base && ((off as u32) & am) == 0 {
                let cmin = min_off.min(off);
                let cend = max_end.max(off + width);
                if (cend - cmin) <= MAX_COALESCED_GUARD_SPAN {
                    min_off = cmin;
                    max_end = cend;
                    align_mask |= am;
                    if op.is_store() && (j + 1 < ops.len() || block_continues_past_slice) {
                        need_ram_non_smc = true;
                    }
                    count += 1;
                }
            }
        }
        if op_modifies_gpr(op, base) {
            break;
        }
    }

    if count >= 2 {
        Some(CoalescedBaseGroup {
            min_off,
            max_end,
            align_mask,
            need_ram_non_smc,
        })
    } else {
        None
    }
}

/// Emits ONE coalesced guard proving `[base + min_off, base + max_end)` lies strictly
/// within a single SH-2 external area (`0x0000_0000..0x2000_0000` OR `0x2000_0000..0x4000_0000`)
/// with required alignment, and (when `need_ram_non_smc`) stays inside guaranteed
/// non-MMIO RAM for both Saturn & 32X (`0x0020_0000..0x0030_0000`, `0x0400_0000..0x0410_0000`,
/// or `0x0600_0000..0x0700_0000`) without overlapping `block_phys_page`.
#[allow(clippy::too_many_arguments)]
fn emit_coalesced_base_guard(
    ir: &mut JitIrBlock,
    regs: &mut RegCache32,
    base: u8,
    min_off: i64,
    max_end: i64,
    align_mask: u32,
    need_ram_non_smc: bool,
    block_phys_page: u32,
    insn_pc: u32,
    cycles_before: u32,
    cycles_accounted: &mut u32,
) {
    let span = (max_end - min_off) as u32;
    let vbase = regs.read(ir, base, None);

    // T0 = start_vaddr = base + min_off
    if min_off != 0 {
        ir.push(JitOp::Const32 {
            dst: T1,
            value: min_off as i32 as u32,
        });
        ir.push(JitOp::Add32 {
            dst: T0,
            lhs: vbase,
            rhs: T1,
        });
    } else {
        ir.push(JitOp::Mov32 { dst: T0, src: vbase });
    }

    // 1. Check alignment on `vbase`.
    if align_mask != 0 {
        ir.push(JitOp::Const32 {
            dst: T1,
            value: align_mask,
        });
        ir.push(JitOp::And32 {
            dst: T3,
            lhs: vbase,
            rhs: T1,
        });
    } else {
        ir.push(JitOp::Const32 { dst: T3, value: 0 });
    }

    // 2. Check `start_vaddr < 0x4000_0000` (cached or cache-through external memory).
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x4000_0000,
    });
    ir.push(JitOp::GeU32 {
        dst: T2,
        lhs: T0,
        rhs: T1,
    });
    ir.push(JitOp::Or32 {
        dst: T3,
        lhs: T3,
        rhs: T2,
    });

    // 3. Extract 29-bit physical start `T0 = start_vaddr & 0x1FFF_FFFF` and verify
    //    `T0 + span <= 0x2000_0000` (so span never crosses `0x2000_0000` or `0x4000_0000`).
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x1FFF_FFFF,
    });
    ir.push(JitOp::And32 {
        dst: T0,
        lhs: T0,
        rhs: T1,
    });
    let safe_limit = 0x2000_0000u32.saturating_sub(span);
    ir.push(JitOp::Const32 {
        dst: T1,
        value: safe_limit,
    });
    ir.push(JitOp::GtU32 {
        dst: T2,
        lhs: T0,
        rhs: T1,
    });
    ir.push(JitOp::Or32 {
        dst: T3,
        lhs: T3,
        rhs: T2,
    });

    // 4. If stores continue past this group, verify `[T0, T0 + span)` stays in pure
    //    Saturn/32X Work RAM / SDRAM / Framebuffer AND never overlaps `block_phys_page`.
    if need_ram_non_smc {
        ir.push(JitOp::Const32 {
            dst: T1,
            value: span.saturating_sub(1),
        });
        ir.push(JitOp::Add32 {
            dst: T4,
            lhs: T0,
            rhs: T1,
        });

        emit_pure_ram_range_ok(ir, T0, T4, T5);
        ir.push(JitOp::Eq32 {
            dst: T2,
            lhs: T5,
            rhs: V_ZERO,
        });
        ir.push(JitOp::Or32 {
            dst: T3,
            lhs: T3,
            rhs: T2,
        });

        // Self-page SMC check (span <= 4 KiB touches at most 2 pages).
        ir.push(JitOp::Const32 {
            dst: T1,
            value: PAGE_MASK,
        });
        ir.push(JitOp::And32 {
            dst: T2,
            lhs: T0,
            rhs: T1,
        });
        ir.push(JitOp::And32 {
            dst: T4,
            lhs: T4,
            rhs: T1,
        });
        ir.push(JitOp::Const32 {
            dst: T1,
            value: block_phys_page,
        });
        ir.push(JitOp::Eq32 {
            dst: T2,
            lhs: T2,
            rhs: T1,
        });
        ir.push(JitOp::Or32 {
            dst: T3,
            lhs: T3,
            rhs: T2,
        });
        ir.push(JitOp::Eq32 {
            dst: T4,
            lhs: T4,
            rhs: T1,
        });
        ir.push(JitOp::Or32 {
            dst: T3,
            lhs: T3,
            rhs: T4,
        });
    }

    regs.flush_dirty(ir);
    let delta = cycles_before - *cycles_accounted;
    if delta > 0 {
        ir.push(JitOp::AddCycles(delta));
        *cycles_accounted = cycles_before;
    }
    ir.push(JitOp::ExitIfNonZero {
        cond: T3,
        next_pc: insn_pc,
    });
}

/// Sets `dst = 1` iff `[lo_paddr, hi_paddr]` lies completely inside guaranteed
/// non-MMIO RAM for BOTH Sega Saturn and Sega 32X:
/// - `0x0600_0000..0x0700_0000` (Saturn Work RAM High & 32X SDRAM)
/// - `0x0020_0000..0x0030_0000` (Saturn Work RAM Low)
/// - `0x0400_0000..0x0410_0000` (32X Framebuffer / Overwrite Image)
///
/// Clobbers `T1`, `T2`.
fn emit_pure_ram_range_ok(ir: &mut JitIrBlock, lo: VReg, hi: VReg, dst: VReg) {
    // Region A: 0x0600_0000 <= lo && hi < 0x0700_0000
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x0600_0000,
    });
    ir.push(JitOp::GeU32 {
        dst,
        lhs: lo,
        rhs: T1,
    });
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x0700_0000,
    });
    ir.push(JitOp::LtU32 {
        dst: T2,
        lhs: hi,
        rhs: T1,
    });
    ir.push(JitOp::And32 {
        dst,
        lhs: dst,
        rhs: T2,
    });

    // Region B: 0x0020_0000 <= lo && hi < 0x0030_0000
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x0020_0000,
    });
    ir.push(JitOp::GeU32 {
        dst: T2,
        lhs: lo,
        rhs: T1,
    });
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x0030_0000,
    });
    ir.push(JitOp::LtU32 {
        dst: T1,
        lhs: hi,
        rhs: T1,
    });
    ir.push(JitOp::And32 {
        dst: T2,
        lhs: T2,
        rhs: T1,
    });
    ir.push(JitOp::Or32 {
        dst,
        lhs: dst,
        rhs: T2,
    });

    // Region C: 0x0400_0000 <= lo && hi < 0x0410_0000
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x0400_0000,
    });
    ir.push(JitOp::GeU32 {
        dst: T2,
        lhs: lo,
        rhs: T1,
    });
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x0410_0000,
    });
    ir.push(JitOp::LtU32 {
        dst: T1,
        lhs: hi,
        rhs: T1,
    });
    ir.push(JitOp::And32 {
        dst: T2,
        lhs: T2,
        rhs: T1,
    });
    ir.push(JitOp::Or32 {
        dst,
        lhs: dst,
        rhs: T2,
    });
}

#[inline]
fn emit_unchecked_vaddr32(ir: &mut JitIrBlock, regs: &mut RegCache32, base: u8, disp: u32) {
    let vb = regs.read(ir, base, None);
    if disp != 0 {
        ir.push(JitOp::Const32 {
            dst: T1,
            value: disp,
        });
        ir.push(JitOp::Add32 {
            dst: T0,
            lhs: vb,
            rhs: T1,
        });
    } else {
        ir.push(JitOp::Mov32 { dst: T0, src: vb });
    }
}

/// Computes effective 32-bit virtual address into `T4` and `T0`, and non-zero failure
/// flag into `T3` if misaligned or outside `0x0000_0000..0x4000_0000`.
fn emit_single_mem_guard(ir: &mut JitIrBlock, regs: &mut RegCache32, op: DecodedOp) {
    let align_mask: u32 = match op.kind {
        OpKind::MovBLoad | OpKind::MovBLoadPost => {
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::Mov32 { dst: T4, src: vm });
            0
        }
        OpKind::MovWLoad | OpKind::MovWLoadPost => {
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::Mov32 { dst: T4, src: vm });
            1
        }
        OpKind::MovLLoad | OpKind::MovLLoadPost => {
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::Mov32 { dst: T4, src: vm });
            3
        }
        OpKind::MovBStore => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Mov32 { dst: T4, src: vn });
            0
        }
        OpKind::MovWStore => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Mov32 { dst: T4, src: vn });
            1
        }
        OpKind::MovLStore => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Mov32 { dst: T4, src: vn });
            3
        }
        OpKind::MovBStorePre => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 { dst: T1, value: 1 });
            ir.push(JitOp::Sub32 {
                dst: T4,
                lhs: vn,
                rhs: T1,
            });
            0
        }
        OpKind::MovWStorePre => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 { dst: T1, value: 2 });
            ir.push(JitOp::Sub32 {
                dst: T4,
                lhs: vn,
                rhs: T1,
            });
            1
        }
        OpKind::MovLStorePre => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 { dst: T1, value: 4 });
            ir.push(JitOp::Sub32 {
                dst: T4,
                lhs: vn,
                rhs: T1,
            });
            3
        }
        OpKind::MovBLoadR0 | OpKind::MovWLoadR0 | OpKind::MovLLoadR0 => {
            let (vr0, vm) = regs.read_pair(ir, 0, op.m);
            ir.push(JitOp::Add32 {
                dst: T4,
                lhs: vr0,
                rhs: vm,
            });
            match op.kind {
                OpKind::MovBLoadR0 => 0,
                OpKind::MovWLoadR0 => 1,
                _ => 3,
            }
        }
        OpKind::MovBStoreR0 | OpKind::MovWStoreR0 | OpKind::MovLStoreR0 => {
            let (vr0, vn) = regs.read_pair(ir, 0, op.n);
            ir.push(JitOp::Add32 {
                dst: T4,
                lhs: vr0,
                rhs: vn,
            });
            match op.kind {
                OpKind::MovBStoreR0 => 0,
                OpKind::MovWStoreR0 => 1,
                _ => 3,
            }
        }
        OpKind::MovBLoadDisp => {
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::Const32 {
                dst: T1,
                value: op.imm as u16 as u32,
            });
            ir.push(JitOp::Add32 {
                dst: T4,
                lhs: vm,
                rhs: T1,
            });
            0
        }
        OpKind::MovWLoadDisp => {
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::Const32 {
                dst: T1,
                value: (op.imm as u16 as u32) << 1,
            });
            ir.push(JitOp::Add32 {
                dst: T4,
                lhs: vm,
                rhs: T1,
            });
            1
        }
        OpKind::MovLLoadDisp => {
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::Const32 {
                dst: T1,
                value: (op.imm as u16 as u32) << 2,
            });
            ir.push(JitOp::Add32 {
                dst: T4,
                lhs: vm,
                rhs: T1,
            });
            3
        }
        OpKind::MovBStoreDisp => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 {
                dst: T1,
                value: op.imm as u16 as u32,
            });
            ir.push(JitOp::Add32 {
                dst: T4,
                lhs: vn,
                rhs: T1,
            });
            0
        }
        OpKind::MovWStoreDisp => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 {
                dst: T1,
                value: (op.imm as u16 as u32) << 1,
            });
            ir.push(JitOp::Add32 {
                dst: T4,
                lhs: vn,
                rhs: T1,
            });
            1
        }
        OpKind::MovLStoreDisp => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 {
                dst: T1,
                value: (op.imm as u16 as u32) << 2,
            });
            ir.push(JitOp::Add32 {
                dst: T4,
                lhs: vn,
                rhs: T1,
            });
            3
        }
        OpKind::MovBLoadGbr | OpKind::MovBStoreGbr => {
            ir.push(JitOp::LoadCtx32 {
                dst: T1,
                offset: jit_ctx_off::GBR,
            });
            ir.push(JitOp::Const32 {
                dst: T2,
                value: op.imm as u16 as u32,
            });
            ir.push(JitOp::Add32 {
                dst: T4,
                lhs: T1,
                rhs: T2,
            });
            0
        }
        OpKind::MovWLoadGbr | OpKind::MovWStoreGbr => {
            ir.push(JitOp::LoadCtx32 {
                dst: T1,
                offset: jit_ctx_off::GBR,
            });
            ir.push(JitOp::Const32 {
                dst: T2,
                value: (op.imm as u16 as u32) << 1,
            });
            ir.push(JitOp::Add32 {
                dst: T4,
                lhs: T1,
                rhs: T2,
            });
            1
        }
        OpKind::MovLLoadGbr | OpKind::MovLStoreGbr => {
            ir.push(JitOp::LoadCtx32 {
                dst: T1,
                offset: jit_ctx_off::GBR,
            });
            ir.push(JitOp::Const32 {
                dst: T2,
                value: (op.imm as u16 as u32) << 2,
            });
            ir.push(JitOp::Add32 {
                dst: T4,
                lhs: T1,
                rhs: T2,
            });
            3
        }
        other => unreachable!("unsupported mem op in SH-2 guard: {other:?}"),
    };

    // Guard: alignment check + `T4 < 0x4000_0000` (cached or cache-through external memory).
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x4000_0000,
    });
    ir.push(JitOp::GeU32 {
        dst: T3,
        lhs: T4,
        rhs: T1,
    });
    if align_mask != 0 {
        ir.push(JitOp::Const32 {
            dst: T1,
            value: align_mask,
        });
        ir.push(JitOp::And32 {
            dst: T2,
            lhs: T4,
            rhs: T1,
        });
        ir.push(JitOp::Or32 {
            dst: T3,
            lhs: T3,
            rhs: T2,
        });
    }
    ir.push(JitOp::Mov32 { dst: T0, src: T4 });
}

/// Checks whether the just-executed store to `T0` (`vaddr < 0x4000_0000`) touched
/// potential MMIO or the currently executing `block_phys_page`; sets `T3 != 0` to exit.
fn emit_post_store_mmio_or_smc_check(ir: &mut JitIrBlock, block_phys_page: u32) {
    // Normalize to 29-bit physical address in `T4`.
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x1FFF_FFFF,
    });
    ir.push(JitOp::And32 {
        dst: T4,
        lhs: T0,
        rhs: T1,
    });

    // T5 = 1 iff `T4` is in guaranteed non-MMIO Saturn/32X RAM.
    emit_pure_ram_range_ok(ir, T4, T4, T5);
    ir.push(JitOp::Eq32 {
        dst: T3,
        lhs: T5,
        rhs: V_ZERO,
    });

    // Check self-page SMC: `(T4 & PAGE_MASK) == block_phys_page`.
    ir.push(JitOp::Const32 {
        dst: T1,
        value: PAGE_MASK,
    });
    ir.push(JitOp::And32 {
        dst: T2,
        lhs: T4,
        rhs: T1,
    });
    ir.push(JitOp::Const32 {
        dst: T1,
        value: block_phys_page,
    });
    ir.push(JitOp::Eq32 {
        dst: T2,
        lhs: T2,
        rhs: T1,
    });
    ir.push(JitOp::Or32 {
        dst: T3,
        lhs: T3,
        rhs: T2,
    });
}

/// Executes the memory load/store body assuming `T0` holds the guarded `vaddr` (`< 0x4000_0000`)
/// and (for pre-decrement stores) `T4` holds the decremented effective address `R[n] - step`.
fn emit_mem_access_body(ir: &mut JitIrBlock, regs: &mut RegCache32, op: DecodedOp) {
    match op.kind {
        OpKind::MovBLoad | OpKind::MovBLoadR0 => {
            ir.push(JitOp::GuestRead8 { dst: T1, addr: T0 });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::SignExt8To32 { dst, src: T1 });
        }
        OpKind::MovWLoad | OpKind::MovWLoadR0 | OpKind::MovWLoadPc => {
            ir.push(JitOp::GuestRead16 { dst: T1, addr: T0 });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::SignExt16To32 { dst, src: T1 });
        }
        OpKind::MovLLoad | OpKind::MovLLoadR0 | OpKind::MovLLoadDisp | OpKind::MovLLoadPc => {
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::GuestRead32 { dst, addr: T0 });
        }
        OpKind::MovBLoadDisp | OpKind::MovBLoadGbr => {
            ir.push(JitOp::GuestRead8 { dst: T1, addr: T0 });
            let dst = regs.write_dest(ir, 0, None);
            ir.push(JitOp::SignExt8To32 { dst, src: T1 });
        }
        OpKind::MovWLoadDisp | OpKind::MovWLoadGbr => {
            ir.push(JitOp::GuestRead16 { dst: T1, addr: T0 });
            let dst = regs.write_dest(ir, 0, None);
            ir.push(JitOp::SignExt16To32 { dst, src: T1 });
        }
        OpKind::MovLLoadGbr => {
            let dst = regs.write_dest(ir, 0, None);
            ir.push(JitOp::GuestRead32 { dst, addr: T0 });
        }
        OpKind::MovBLoadPost => {
            ir.push(JitOp::GuestRead8 { dst: T1, addr: T0 });
            if op.n != op.m {
                let vm = regs.read(ir, op.m, Some(op.n));
                ir.push(JitOp::Const32 { dst: T2, value: 1 });
                let dm = regs.write_dest(ir, op.m, Some(op.n));
                ir.push(JitOp::Add32 {
                    dst: dm,
                    lhs: vm,
                    rhs: T2,
                });
            }
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::SignExt8To32 { dst, src: T1 });
        }
        OpKind::MovWLoadPost => {
            ir.push(JitOp::GuestRead16 { dst: T1, addr: T0 });
            if op.n != op.m {
                let vm = regs.read(ir, op.m, Some(op.n));
                ir.push(JitOp::Const32 { dst: T2, value: 2 });
                let dm = regs.write_dest(ir, op.m, Some(op.n));
                ir.push(JitOp::Add32 {
                    dst: dm,
                    lhs: vm,
                    rhs: T2,
                });
            }
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::SignExt16To32 { dst, src: T1 });
        }
        OpKind::MovLLoadPost => {
            ir.push(JitOp::GuestRead32 { dst: T1, addr: T0 });
            if op.n != op.m {
                let vm = regs.read(ir, op.m, Some(op.n));
                ir.push(JitOp::Const32 { dst: T2, value: 4 });
                let dm = regs.write_dest(ir, op.m, Some(op.n));
                ir.push(JitOp::Add32 {
                    dst: dm,
                    lhs: vm,
                    rhs: T2,
                });
            }
            regs.write_val(ir, op.n, T1);
        }
        OpKind::MovBStore | OpKind::MovBStoreR0 => {
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::GuestWrite8 { addr: T0, val: vm });
        }
        OpKind::MovWStore | OpKind::MovWStoreR0 => {
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::GuestWrite16 { addr: T0, val: vm });
        }
        OpKind::MovLStore | OpKind::MovLStoreR0 | OpKind::MovLStoreDisp => {
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::GuestWrite32 { addr: T0, val: vm });
        }
        OpKind::MovBStoreDisp | OpKind::MovBStoreGbr => {
            let vr0 = regs.read(ir, 0, None);
            ir.push(JitOp::GuestWrite8 { addr: T0, val: vr0 });
        }
        OpKind::MovWStoreDisp | OpKind::MovWStoreGbr => {
            let vr0 = regs.read(ir, 0, None);
            ir.push(JitOp::GuestWrite16 { addr: T0, val: vr0 });
        }
        OpKind::MovLStoreGbr => {
            let vr0 = regs.read(ir, 0, None);
            ir.push(JitOp::GuestWrite32 { addr: T0, val: vr0 });
        }
        OpKind::MovBStorePre => {
            let val = if op.m == op.n {
                T4
            } else {
                regs.read(ir, op.m, Some(op.n))
            };
            ir.push(JitOp::GuestWrite8 { addr: T0, val });
            regs.write_val(ir, op.n, T4);
        }
        OpKind::MovWStorePre => {
            let val = if op.m == op.n {
                T4
            } else {
                regs.read(ir, op.m, Some(op.n))
            };
            ir.push(JitOp::GuestWrite16 { addr: T0, val });
            regs.write_val(ir, op.n, T4);
        }
        OpKind::MovLStorePre => {
            let val = if op.m == op.n {
                T4
            } else {
                regs.read(ir, op.m, Some(op.n))
            };
            ir.push(JitOp::GuestWrite32 { addr: T0, val });
            regs.write_val(ir, op.n, T4);
        }
        other => unreachable!("unsupported mem op body in SH-2 JIT: {other:?}"),
    }
}

// ============================================================================
// Delayed Branch Lowering (Guard-Before-Commit + Exact SH-2 Cycles)
// ============================================================================

#[inline]
fn emit_t_branch_cond(ir: &mut JitIrBlock, regs: &mut RegCache32, kind: OpKind, dst: VReg) {
    let vsr = regs.read_sr(ir);
    ir.push(JitOp::Const32 {
        dst: T1,
        value: sr_bit::T,
    });
    ir.push(JitOp::And32 {
        dst,
        lhs: vsr,
        rhs: T1,
    });
    if matches!(kind, OpKind::Bf | OpKind::Bfs) {
        ir.push(JitOp::Eq32 {
            dst,
            lhs: dst,
            rhs: V_ZERO,
        });
    }
}

/// Lowers an intermediate (non-final) iteration of an unrolled `BT/S` or `BF/S`
/// self-loop targeting `loop_pc`, preserving exact `1 + delay_cyc` (not-taken)
/// vs `2 + delay_cyc` (taken) SH-2 cycles.
#[allow(clippy::too_many_arguments)]
fn lower_unrolled_delayed_self_branch(
    ir: &mut JitIrBlock,
    regs: &mut RegCache32,
    branch_op: DecodedOp,
    delay_op: DecodedOp,
    branch_pc: u32,
    loop_pc: u32,
    fallthrough: u32,
    block_phys_page: u32,
    emitted_insns: &mut u32,
    cycles_emitted: &mut u32,
    cycles_accounted: &mut u32,
) {
    let delay_pc = branch_pc.wrapping_add(2);
    let delay_cyc = delay_op.base_cycles();

    // 1. Capture pre-delay-slot `taken` (`0` or `1`) in `V_NEXT_PC` (no guest state modified yet).
    emit_t_branch_cond(ir, regs, branch_op.kind, V_NEXT_PC);

    // 2. Execute delay slot (guard-before-commit if mem op -> bail cleanly at `branch_pc`).
    if delay_op.is_mem_op() {
        if matches!(delay_op.kind, OpKind::MovWLoadPc | OpKind::MovLLoadPc) {
            regs.flush_dirty(ir);
            let delta = *cycles_emitted - *cycles_accounted;
            if delta > 0 {
                ir.push(JitOp::AddCycles(delta));
                *cycles_accounted = *cycles_emitted;
            }
            ir.push(JitOp::Exit { next_pc: branch_pc });
            return;
        }
        emit_single_mem_guard(ir, regs, delay_op);
        regs.flush_dirty(ir);
        let delta = *cycles_emitted - *cycles_accounted;
        if delta > 0 {
            ir.push(JitOp::AddCycles(delta));
            *cycles_accounted = *cycles_emitted;
        }
        ir.push(JitOp::ExitIfNonZero {
            cond: T3,
            next_pc: branch_pc,
        });
        emit_mem_access_body(ir, regs, delay_op);
    } else {
        lower_non_mem_op(ir, regs, delay_op, delay_pc);
    }

    *emitted_insns += 2;
    regs.flush_dirty(ir);

    // 3. Account NOT-taken cycles (`1 + delay_cyc`), exit if not taken (`V_NEXT_PC == 0`).
    let delta_not_taken = (*cycles_emitted + 1 + delay_cyc) - *cycles_accounted;
    if delta_not_taken > 0 {
        ir.push(JitOp::AddCycles(delta_not_taken));
    }
    ir.push(JitOp::ExitIfZero {
        cond: V_NEXT_PC,
        next_pc: fallthrough,
    });

    // 4. Taken path: add +1 extra cycle (total `2 + delay_cyc` for taken `BT/S`/`BF/S`).
    ir.push(JitOp::AddCycles(1));
    *cycles_emitted += 2 + delay_cyc;
    *cycles_accounted = *cycles_emitted;

    // 5. If delay slot stored to memory, check post-store MMIO/SMC before next unrolled iter.
    if delay_op.is_store() {
        emit_post_store_mmio_or_smc_check(ir, block_phys_page);
        ir.push(JitOp::ExitIfNonZero {
            cond: T3,
            next_pc: loop_pc,
        });
    }
}

/// Lowers the final `(delayed_branch, delay_slot)` pair of a block with exact
/// guard-before-commit semantics and exact SH-2 cycle counts.
#[allow(clippy::too_many_arguments)]
fn lower_final_delayed_branch_pair(
    ir: &mut JitIrBlock,
    regs: &mut RegCache32,
    branch_op: DecodedOp,
    delay_op: DecodedOp,
    branch_pc: u32,
    fallthrough: u32,
    emitted_insns: &mut u32,
    cycles_emitted: &mut u32,
    cycles_accounted: &mut u32,
) {
    let delay_pc = branch_pc.wrapping_add(2);
    let delay_cyc = delay_op.base_cycles();

    if matches!(branch_op.kind, OpKind::Bts | OpKind::Bfs) {
        let target = branch_pc
            .wrapping_add(4)
            .wrapping_add(((branch_op.imm as i32) << 1) as u32);

        // 1. Capture pre-delay-slot `taken` (`0` or `1`) into `V_NEXT_PC`.
        emit_t_branch_cond(ir, regs, branch_op.kind, V_NEXT_PC);

        // 2. Guard + execute delay slot (if guard fails, exit cleanly at `branch_pc`).
        if delay_op.is_mem_op() {
            emit_single_mem_guard(ir, regs, delay_op);
            regs.flush_dirty(ir);
            let delta = *cycles_emitted - *cycles_accounted;
            if delta > 0 {
                ir.push(JitOp::AddCycles(delta));
                *cycles_accounted = *cycles_emitted;
            }
            ir.push(JitOp::ExitIfNonZero {
                cond: T3,
                next_pc: branch_pc,
            });
            emit_mem_access_body(ir, regs, delay_op);
        } else {
            lower_non_mem_op(ir, regs, delay_op, delay_pc);
        }

        *emitted_insns += 2;
        regs.flush_dirty(ir);

        // 3. Not-taken exits with `body + 1 + delay_cyc`; taken adds +1 and exits to `target`.
        let delta_not_taken = (*cycles_emitted + 1 + delay_cyc) - *cycles_accounted;
        if delta_not_taken > 0 {
            ir.push(JitOp::AddCycles(delta_not_taken));
        }
        ir.push(JitOp::ExitIfZero {
            cond: V_NEXT_PC,
            next_pc: fallthrough,
        });
        ir.push(JitOp::AddCycles(1));
        ir.push(JitOp::Exit { next_pc: target });
        *cycles_emitted += 2 + delay_cyc;
        *cycles_accounted = *cycles_emitted;
        return;
    }

    // Unconditional delayed branches (`BRA`, `BSR`, `BRAF`, `BSRF`, `JMP`, `JSR`, `RTS`):
    // 2 cycles for the branch + `delay_cyc` for the delay slot.
    let static_target: Option<u32> = match branch_op.kind {
        OpKind::Bra | OpKind::Bsr => Some(
            branch_pc
                .wrapping_add(4)
                .wrapping_add(((branch_op.imm as i32) << 1) as u32),
        ),
        OpKind::Braf | OpKind::Bsrf => {
            let vn = regs.read(ir, branch_op.n, None);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: branch_pc.wrapping_add(4),
            });
            ir.push(JitOp::Add32 {
                dst: V_NEXT_PC,
                lhs: T0,
                rhs: vn,
            });
            None
        }
        OpKind::Jmp | OpKind::Jsr => {
            let vn = regs.read(ir, branch_op.n, None);
            ir.push(JitOp::Mov32 {
                dst: V_NEXT_PC,
                src: vn,
            });
            None
        }
        OpKind::Rts => {
            ir.push(JitOp::LoadCtx32 {
                dst: V_NEXT_PC,
                offset: jit_ctx_off::PR,
            });
            None
        }
        other => unreachable!("unsupported delayed branch in SH-2 JIT: {other:?}"),
    };

    // Guard delay-slot memory op BEFORE committing `PR` for `BSR`/`BSRF`/`JSR`!
    if delay_op.is_mem_op() {
        emit_single_mem_guard(ir, regs, delay_op);
        regs.flush_dirty(ir);
        let delta = *cycles_emitted - *cycles_accounted;
        if delta > 0 {
            ir.push(JitOp::AddCycles(delta));
            *cycles_accounted = *cycles_emitted;
        }
        ir.push(JitOp::ExitIfNonZero {
            cond: T3,
            next_pc: branch_pc,
        });
    }

    // Commit `PR = branch_pc + 4` for call instructions BEFORE executing delay slot
    // (so `STS PR, Rn` in delay slot reads the newly linked `PR`).
    if matches!(branch_op.kind, OpKind::Bsr | OpKind::Bsrf | OpKind::Jsr) {
        ir.push(JitOp::Const32 {
            dst: T1,
            value: branch_pc.wrapping_add(4),
        });
        ir.push(JitOp::StoreCtx32 {
            offset: jit_ctx_off::PR,
            src: T1,
        });
    }

    if delay_op.is_mem_op() {
        emit_mem_access_body(ir, regs, delay_op);
    } else {
        lower_non_mem_op(ir, regs, delay_op, delay_pc);
    }

    *emitted_insns += 2;
    *cycles_emitted += 2 + delay_cyc;
    regs.flush_dirty(ir);
    let rem = *cycles_emitted - *cycles_accounted;
    if rem > 0 {
        ir.push(JitOp::AddCycles(rem));
        *cycles_accounted = *cycles_emitted;
    }

    match static_target {
        Some(target) => ir.push(JitOp::Exit { next_pc: target }),
        None => ir.push(JitOp::ExitIndirect { target: V_NEXT_PC }),
    }
}

// ============================================================================
// Non-Memory SH-2 Instruction Lowering
// ============================================================================

#[inline]
fn emit_set_t_from(ir: &mut JitIrBlock, regs: &mut RegCache32, cond_01: VReg) {
    let vsr = regs.read_sr(ir);
    ir.push(JitOp::Const32 {
        dst: T5,
        value: !sr_bit::T,
    });
    ir.push(JitOp::And32 {
        dst: vsr,
        lhs: vsr,
        rhs: T5,
    });
    ir.push(JitOp::Or32 {
        dst: vsr,
        lhs: vsr,
        rhs: cond_01,
    });
    regs.mark_sr_dirty();
}

fn lower_non_mem_op(ir: &mut JitIrBlock, regs: &mut RegCache32, op: DecodedOp, insn_pc: u32) {
    match op.kind {
        OpKind::Nop => {}
        OpKind::Clrt => {
            let vsr = regs.read_sr(ir);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: !sr_bit::T,
            });
            ir.push(JitOp::And32 {
                dst: vsr,
                lhs: vsr,
                rhs: T0,
            });
            regs.mark_sr_dirty();
        }
        OpKind::Sett => {
            let vsr = regs.read_sr(ir);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: sr_bit::T,
            });
            ir.push(JitOp::Or32 {
                dst: vsr,
                lhs: vsr,
                rhs: T0,
            });
            regs.mark_sr_dirty();
        }
        OpKind::Clrmac => {
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::MACH,
                src: V_ZERO,
            });
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::MACL,
                src: V_ZERO,
            });
        }

        // ---- Register Transfers & Swaps ----
        OpKind::MovImm => {
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Const32 {
                dst,
                value: (op.imm as i32) as u32,
            });
        }
        OpKind::MovReg => {
            let vm = regs.read(ir, op.m, Some(op.n));
            regs.write_val(ir, op.n, vm);
        }
        OpKind::Mova => {
            let ea = (insn_pc.wrapping_add(4) & !3).wrapping_add((op.imm as u16 as u32) << 2);
            let dst = regs.write_dest(ir, 0, None);
            ir.push(JitOp::Const32 { dst, value: ea });
        }
        OpKind::Movt => {
            let vsr = regs.read_sr(ir);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: sr_bit::T,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::And32 {
                dst,
                lhs: vsr,
                rhs: T0,
            });
        }
        OpKind::SwapB => {
            let vm = regs.read(ir, op.m, Some(op.n));
            ir.push(JitOp::Const32 {
                dst: T0,
                value: 0xFFFF_0000,
            });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: vm,
                rhs: T0,
            });
            ir.push(JitOp::Const32 {
                dst: T1,
                value: 0x00FF,
            });
            ir.push(JitOp::And32 {
                dst: T2,
                lhs: vm,
                rhs: T1,
            });
            ir.push(JitOp::Const32 { dst: T3, value: 8 });
            ir.push(JitOp::Shl32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            });
            ir.push(JitOp::ShrU32 {
                dst: T4,
                lhs: vm,
                rhs: T3,
            });
            ir.push(JitOp::And32 {
                dst: T4,
                lhs: T4,
                rhs: T1,
            });
            ir.push(JitOp::Or32 {
                dst: T0,
                lhs: T0,
                rhs: T2,
            });
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::Or32 {
                dst,
                lhs: T0,
                rhs: T4,
            });
        }
        OpKind::SwapW => {
            let vm = regs.read(ir, op.m, Some(op.n));
            ir.push(JitOp::Const32 { dst: T0, value: 16 });
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::Rotl32 {
                dst,
                lhs: vm,
                rhs: T0,
            });
        }
        OpKind::Xtrct => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::Const32 { dst: T0, value: 16 });
            ir.push(JitOp::Shl32 {
                dst: T1,
                lhs: vm,
                rhs: T0,
            });
            ir.push(JitOp::ShrU32 {
                dst: T2,
                lhs: vn,
                rhs: T0,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Or32 {
                dst,
                lhs: T1,
                rhs: T2,
            });
        }

        // ---- Arithmetic & Multiply / Divide ----
        OpKind::Add => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::Add32 {
                dst,
                lhs: vn,
                rhs: vm,
            });
        }
        OpKind::AddImm => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: (op.imm as i32) as u32,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Add32 {
                dst,
                lhs: vn,
                rhs: T0,
            });
        }
        OpKind::Addc => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            let vsr = regs.read_sr(ir);
            ir.push(JitOp::Const32 { dst: T0, value: 1 });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: vsr,
                rhs: T0,
            });
            ir.push(JitOp::Add32 {
                dst: T1,
                lhs: vn,
                rhs: vm,
            });
            ir.push(JitOp::GtU32 {
                dst: T2,
                lhs: vn,
                rhs: T1,
            });
            ir.push(JitOp::Add32 {
                dst: T3,
                lhs: T1,
                rhs: T0,
            });
            ir.push(JitOp::GtU32 {
                dst: T4,
                lhs: T1,
                rhs: T3,
            });
            ir.push(JitOp::Or32 {
                dst: T2,
                lhs: T2,
                rhs: T4,
            });
            regs.write_val(ir, op.n, T3);
            emit_set_t_from(ir, regs, T2);
        }
        OpKind::Addv => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::Add32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            ir.push(JitOp::Xor32 {
                dst: T1,
                lhs: T0,
                rhs: vn,
            });
            ir.push(JitOp::Xor32 {
                dst: T2,
                lhs: T0,
                rhs: vm,
            });
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::Const32 { dst: T2, value: 31 });
            ir.push(JitOp::ShrU32 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            regs.write_val(ir, op.n, T0);
            emit_set_t_from(ir, regs, T1);
        }
        OpKind::Sub => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::Sub32 {
                dst,
                lhs: vn,
                rhs: vm,
            });
        }
        OpKind::Subc => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            let vsr = regs.read_sr(ir);
            ir.push(JitOp::Const32 { dst: T0, value: 1 });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: vsr,
                rhs: T0,
            });
            ir.push(JitOp::Sub32 {
                dst: T1,
                lhs: vn,
                rhs: vm,
            });
            ir.push(JitOp::LtU32 {
                dst: T2,
                lhs: vn,
                rhs: T1,
            });
            ir.push(JitOp::Sub32 {
                dst: T3,
                lhs: T1,
                rhs: T0,
            });
            ir.push(JitOp::LtU32 {
                dst: T4,
                lhs: T1,
                rhs: T3,
            });
            ir.push(JitOp::Or32 {
                dst: T2,
                lhs: T2,
                rhs: T4,
            });
            regs.write_val(ir, op.n, T3);
            emit_set_t_from(ir, regs, T2);
        }
        OpKind::Subv => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::Sub32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            ir.push(JitOp::Xor32 {
                dst: T1,
                lhs: vn,
                rhs: vm,
            });
            ir.push(JitOp::Xor32 {
                dst: T2,
                lhs: vn,
                rhs: T0,
            });
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::Const32 { dst: T2, value: 31 });
            ir.push(JitOp::ShrU32 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            regs.write_val(ir, op.n, T0);
            emit_set_t_from(ir, regs, T1);
        }
        OpKind::Neg => {
            let vm = regs.read(ir, op.m, Some(op.n));
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::Sub32 {
                dst,
                lhs: V_ZERO,
                rhs: vm,
            });
        }
        OpKind::Negc => {
            let vm = regs.read(ir, op.m, Some(op.n));
            let vsr = regs.read_sr(ir);
            ir.push(JitOp::Const32 { dst: T0, value: 1 });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: vsr,
                rhs: T0,
            });
            ir.push(JitOp::Sub32 {
                dst: T1,
                lhs: V_ZERO,
                rhs: vm,
            });
            ir.push(JitOp::LtU32 {
                dst: T2,
                lhs: V_ZERO,
                rhs: T1,
            });
            ir.push(JitOp::Sub32 {
                dst: T3,
                lhs: T1,
                rhs: T0,
            });
            ir.push(JitOp::LtU32 {
                dst: T4,
                lhs: T1,
                rhs: T3,
            });
            ir.push(JitOp::Or32 {
                dst: T2,
                lhs: T2,
                rhs: T4,
            });
            regs.write_val(ir, op.n, T3);
            emit_set_t_from(ir, regs, T2);
        }
        OpKind::Dt => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 { dst: T0, value: 1 });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Sub32 {
                dst,
                lhs: vn,
                rhs: T0,
            });
            ir.push(JitOp::Eq32 {
                dst: T1,
                lhs: dst,
                rhs: V_ZERO,
            });
            emit_set_t_from(ir, regs, T1);
        }
        OpKind::MulL => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::Mul32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::MACL,
                src: T0,
            });
        }
        OpKind::MuluW => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: 0xFFFF,
            });
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: vn,
                rhs: T0,
            });
            ir.push(JitOp::And32 {
                dst: T2,
                lhs: vm,
                rhs: T0,
            });
            ir.push(JitOp::Mul32 {
                dst: T0,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::MACL,
                src: T0,
            });
        }
        OpKind::MulsW => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::SignExt16To32 { dst: T1, src: vn });
            ir.push(JitOp::SignExt16To32 { dst: T2, src: vm });
            ir.push(JitOp::Mul32 {
                dst: T0,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::MACL,
                src: T0,
            });
        }
        OpKind::DmulsL | OpKind::DmuluL => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            if op.kind == OpKind::DmulsL {
                ir.push(JitOp::ExtendS32To64 { dst: T0, src: vn });
                ir.push(JitOp::ExtendS32To64 { dst: T1, src: vm });
            } else {
                ir.push(JitOp::ExtendU32To64 { dst: T0, src: vn });
                ir.push(JitOp::ExtendU32To64 { dst: T1, src: vm });
            }
            ir.push(JitOp::Mul64 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            ir.push(JitOp::Wrap64To32 { dst: T2, src: T0 });
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::MACL,
                src: T2,
            });
            ir.push(JitOp::Const64 { dst: T1, value: 32 });
            ir.push(JitOp::ShrU64 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            ir.push(JitOp::Wrap64To32 { dst: T2, src: T0 });
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::MACH,
                src: T2,
            });
        }
        OpKind::Div0U => {
            let vsr = regs.read_sr(ir);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: !(sr_bit::M | sr_bit::Q | sr_bit::T),
            });
            ir.push(JitOp::And32 {
                dst: vsr,
                lhs: vsr,
                rhs: T0,
            });
            regs.mark_sr_dirty();
        }
        OpKind::Div0S => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            let vsr = regs.read_sr(ir);
            ir.push(JitOp::Const32 { dst: T3, value: 31 });
            ir.push(JitOp::ShrU32 {
                dst: T0,
                lhs: vn,
                rhs: T3,
            }); // q
            ir.push(JitOp::ShrU32 {
                dst: T1,
                lhs: vm,
                rhs: T3,
            }); // mf
            ir.push(JitOp::Xor32 {
                dst: T2,
                lhs: T0,
                rhs: T1,
            }); // t = q ^ mf
            ir.push(JitOp::Const32 {
                dst: T3,
                value: !(sr_bit::M | sr_bit::Q | sr_bit::T),
            });
            ir.push(JitOp::And32 {
                dst: vsr,
                lhs: vsr,
                rhs: T3,
            });
            ir.push(JitOp::Const32 { dst: T3, value: 8 });
            ir.push(JitOp::Shl32 {
                dst: T0,
                lhs: T0,
                rhs: T3,
            });
            ir.push(JitOp::Const32 { dst: T3, value: 9 });
            ir.push(JitOp::Shl32 {
                dst: T1,
                lhs: T1,
                rhs: T3,
            });
            ir.push(JitOp::Or32 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            ir.push(JitOp::Or32 {
                dst: T0,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::Or32 {
                dst: vsr,
                lhs: vsr,
                rhs: T0,
            });
            regs.mark_sr_dirty();
        }
        OpKind::Div1 => {
            // Renesas spec: snapshot `vm` into `T5` BEFORE writing `dst` so `DIV1 Rn, Rn`
            // (m == n) uses the pre-shift divisor and never clobbers `V_NEXT_PC`!
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::Mov32 { dst: T5, src: vm });
            let vsr = regs.read_sr(ir);

            // T0 = old_q = (sr >> 8) & 1; T1 = mf = (sr >> 9) & 1
            ir.push(JitOp::Const32 { dst: T1, value: 8 });
            ir.push(JitOp::ShrU32 {
                dst: T0,
                lhs: vsr,
                rhs: T1,
            });
            ir.push(JitOp::Const32 { dst: T2, value: 1 });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::Const32 { dst: T3, value: 9 });
            ir.push(JitOp::ShrU32 {
                dst: T1,
                lhs: vsr,
                rhs: T3,
            });
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });

            // T4 = shifted = (vn << 1) | (sr & 1)
            ir.push(JitOp::And32 {
                dst: T3,
                lhs: vsr,
                rhs: T2,
            });
            ir.push(JitOp::Shl32 {
                dst: T4,
                lhs: vn,
                rhs: T2,
            });
            ir.push(JitOp::Or32 {
                dst: T4,
                lhs: T4,
                rhs: T3,
            });

            // T2 = msb = vn >> 31; T3 = is_sub = (old_q == mf)
            ir.push(JitOp::Const32 { dst: T3, value: 31 });
            ir.push(JitOp::ShrU32 {
                dst: T2,
                lhs: vn,
                rhs: T3,
            });
            ir.push(JitOp::Eq32 {
                dst: T3,
                lhs: T0,
                rhs: T1,
            });

            // Compute `dst = is_sub ? (shifted - tmp2) : (shifted + tmp2)`.
            ir.push(JitOp::Sub32 {
                dst: T0,
                lhs: T4,
                rhs: T5,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Add32 {
                dst,
                lhs: T4,
                rhs: T5,
            });
            ir.push(JitOp::Select32 {
                dst,
                cond: T3,
                if_true: T0,
                if_false: dst,
            });

            // T0 = carry_or_borrow = is_sub ? (dst > shifted) : (dst < shifted)
            ir.push(JitOp::GtU32 {
                dst: T0,
                lhs: dst,
                rhs: T4,
            });
            ir.push(JitOp::LtU32 {
                dst: T5,
                lhs: dst,
                rhs: T4,
            });
            ir.push(JitOp::Select32 {
                dst: T0,
                cond: T3,
                if_true: T0,
                if_false: T5,
            });

            // T2 = new_q = msb ^ carry_or_borrow ^ mf; T3 = new_t = (new_q == mf)
            ir.push(JitOp::Xor32 {
                dst: T2,
                lhs: T2,
                rhs: T0,
            });
            ir.push(JitOp::Xor32 {
                dst: T2,
                lhs: T2,
                rhs: T1,
            });
            ir.push(JitOp::Eq32 {
                dst: T3,
                lhs: T2,
                rhs: T1,
            });

            // Commit `new_q` (bit 8) and `new_t` (bit 0) into cached `V_SR`.
            ir.push(JitOp::Const32 {
                dst: T0,
                value: !(sr_bit::Q | sr_bit::T),
            });
            ir.push(JitOp::And32 {
                dst: vsr,
                lhs: vsr,
                rhs: T0,
            });
            ir.push(JitOp::Const32 { dst: T0, value: 8 });
            ir.push(JitOp::Shl32 {
                dst: T2,
                lhs: T2,
                rhs: T0,
            });
            ir.push(JitOp::Or32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            });
            ir.push(JitOp::Or32 {
                dst: vsr,
                lhs: vsr,
                rhs: T2,
            });
            regs.mark_sr_dirty();
        }
        OpKind::ExtuB => {
            let vm = regs.read(ir, op.m, Some(op.n));
            ir.push(JitOp::Const32 {
                dst: T0,
                value: 0xFF,
            });
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::And32 {
                dst,
                lhs: vm,
                rhs: T0,
            });
        }
        OpKind::ExtuW => {
            let vm = regs.read(ir, op.m, Some(op.n));
            ir.push(JitOp::Const32 {
                dst: T0,
                value: 0xFFFF,
            });
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::And32 {
                dst,
                lhs: vm,
                rhs: T0,
            });
        }
        OpKind::ExtsB => {
            let vm = regs.read(ir, op.m, Some(op.n));
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::SignExt8To32 { dst, src: vm });
        }
        OpKind::ExtsW => {
            let vm = regs.read(ir, op.m, Some(op.n));
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::SignExt16To32 { dst, src: vm });
        }

        // ---- Comparisons ----
        OpKind::CmpEq => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::Eq32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::CmpEqImm => {
            let vr0 = regs.read(ir, 0, None);
            ir.push(JitOp::Const32 {
                dst: T1,
                value: (op.imm as i32) as u32,
            });
            ir.push(JitOp::Eq32 {
                dst: T0,
                lhs: vr0,
                rhs: T1,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::CmpHs => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::GeU32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::CmpGe => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::GeS32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::CmpHi => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::GtU32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::CmpGt => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::GtS32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::CmpPz => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::GeS32 {
                dst: T0,
                lhs: vn,
                rhs: V_ZERO,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::CmpPl => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::GtS32 {
                dst: T0,
                lhs: vn,
                rhs: V_ZERO,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::CmpStr => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::Xor32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            ir.push(JitOp::Const32 {
                dst: T1,
                value: 0x0000_00FF,
            });
            ir.push(JitOp::And32 {
                dst: T2,
                lhs: T0,
                rhs: T1,
            });
            ir.push(JitOp::Eq32 {
                dst: T3,
                lhs: T2,
                rhs: V_ZERO,
            });
            for mask in [0x0000_FF00u32, 0x00FF_0000, 0xFF00_0000] {
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: mask,
                });
                ir.push(JitOp::And32 {
                    dst: T2,
                    lhs: T0,
                    rhs: T1,
                });
                ir.push(JitOp::Eq32 {
                    dst: T2,
                    lhs: T2,
                    rhs: V_ZERO,
                });
                ir.push(JitOp::Or32 {
                    dst: T3,
                    lhs: T3,
                    rhs: T2,
                });
            }
            emit_set_t_from(ir, regs, T3);
        }

        // ---- Logical ----
        OpKind::And => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::And32 {
                dst,
                lhs: vn,
                rhs: vm,
            });
        }
        OpKind::AndImm => {
            let vr0 = regs.read(ir, 0, None);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: op.imm as u16 as u32,
            });
            let dst = regs.write_dest(ir, 0, None);
            ir.push(JitOp::And32 {
                dst,
                lhs: vr0,
                rhs: T0,
            });
        }
        OpKind::Or => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::Or32 {
                dst,
                lhs: vn,
                rhs: vm,
            });
        }
        OpKind::OrImm => {
            let vr0 = regs.read(ir, 0, None);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: op.imm as u16 as u32,
            });
            let dst = regs.write_dest(ir, 0, None);
            ir.push(JitOp::Or32 {
                dst,
                lhs: vr0,
                rhs: T0,
            });
        }
        OpKind::Xor => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::Xor32 {
                dst,
                lhs: vn,
                rhs: vm,
            });
        }
        OpKind::XorImm => {
            let vr0 = regs.read(ir, 0, None);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: op.imm as u16 as u32,
            });
            let dst = regs.write_dest(ir, 0, None);
            ir.push(JitOp::Xor32 {
                dst,
                lhs: vr0,
                rhs: T0,
            });
        }
        OpKind::Not => {
            let vm = regs.read(ir, op.m, Some(op.n));
            ir.push(JitOp::Const32 {
                dst: T0,
                value: u32::MAX,
            });
            let dst = regs.write_dest(ir, op.n, Some(op.m));
            ir.push(JitOp::Xor32 {
                dst,
                lhs: vm,
                rhs: T0,
            });
        }
        OpKind::Tst => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            ir.push(JitOp::Eq32 {
                dst: T0,
                lhs: T0,
                rhs: V_ZERO,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::TstImm => {
            let vr0 = regs.read(ir, 0, None);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: op.imm as u16 as u32,
            });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: vr0,
                rhs: T0,
            });
            ir.push(JitOp::Eq32 {
                dst: T0,
                lhs: T0,
                rhs: V_ZERO,
            });
            emit_set_t_from(ir, regs, T0);
        }

        // ---- Shifts & Rotates ----
        OpKind::Shll | OpKind::Shal => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 { dst: T1, value: 31 });
            ir.push(JitOp::ShrU32 {
                dst: T0,
                lhs: vn,
                rhs: T1,
            });
            ir.push(JitOp::Const32 { dst: T1, value: 1 });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Shl32 {
                dst,
                lhs: vn,
                rhs: T1,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::Shlr => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 { dst: T1, value: 1 });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: vn,
                rhs: T1,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::ShrU32 {
                dst,
                lhs: vn,
                rhs: T1,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::Shar => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 { dst: T1, value: 1 });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: vn,
                rhs: T1,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::ShrS32 {
                dst,
                lhs: vn,
                rhs: T1,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::Rotl => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 { dst: T1, value: 31 });
            ir.push(JitOp::ShrU32 {
                dst: T0,
                lhs: vn,
                rhs: T1,
            });
            ir.push(JitOp::Const32 { dst: T1, value: 1 });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Rotl32 {
                dst,
                lhs: vn,
                rhs: T1,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::Rotr => {
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 { dst: T1, value: 1 });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: vn,
                rhs: T1,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Rotr32 {
                dst,
                lhs: vn,
                rhs: T1,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::Rotcl => {
            let vn = regs.read(ir, op.n, None);
            let vsr = regs.read_sr(ir);
            ir.push(JitOp::Const32 { dst: T2, value: 31 });
            ir.push(JitOp::ShrU32 {
                dst: T0,
                lhs: vn,
                rhs: T2,
            });
            ir.push(JitOp::Const32 { dst: T2, value: 1 });
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: vsr,
                rhs: T2,
            });
            ir.push(JitOp::Shl32 {
                dst: T3,
                lhs: vn,
                rhs: T2,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Or32 {
                dst,
                lhs: T3,
                rhs: T1,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::Rotcr => {
            let vn = regs.read(ir, op.n, None);
            let vsr = regs.read_sr(ir);
            ir.push(JitOp::Const32 { dst: T2, value: 1 });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: vn,
                rhs: T2,
            });
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: vsr,
                rhs: T2,
            });
            ir.push(JitOp::ShrU32 {
                dst: T3,
                lhs: vn,
                rhs: T2,
            });
            ir.push(JitOp::Const32 { dst: T2, value: 31 });
            ir.push(JitOp::Shl32 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Or32 {
                dst,
                lhs: T3,
                rhs: T1,
            });
            emit_set_t_from(ir, regs, T0);
        }
        OpKind::Shll2 | OpKind::Shll8 | OpKind::Shll16 => {
            let amt = match op.kind {
                OpKind::Shll2 => 2,
                OpKind::Shll8 => 8,
                _ => 16,
            };
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: amt,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Shl32 {
                dst,
                lhs: vn,
                rhs: T0,
            });
        }
        OpKind::Shlr2 | OpKind::Shlr8 | OpKind::Shlr16 => {
            let amt = match op.kind {
                OpKind::Shlr2 => 2,
                OpKind::Shlr8 => 8,
                _ => 16,
            };
            let vn = regs.read(ir, op.n, None);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: amt,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::ShrU32 {
                dst,
                lhs: vn,
                rhs: T0,
            });
        }

        // ---- System & Control Regs ----
        OpKind::Sts => {
            let off = match op.m {
                sys_reg::MACH => jit_ctx_off::MACH,
                sys_reg::MACL => jit_ctx_off::MACL,
                sys_reg::PR => jit_ctx_off::PR,
                other => unreachable!("unsupported STS reg in SH-2 JIT: {other}"),
            };
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::LoadCtx32 { dst, offset: off });
        }
        OpKind::Lds => {
            let off = match op.n {
                sys_reg::MACH => jit_ctx_off::MACH,
                sys_reg::MACL => jit_ctx_off::MACL,
                sys_reg::PR => jit_ctx_off::PR,
                other => unreachable!("unsupported LDS reg in SH-2 JIT: {other}"),
            };
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::StoreCtx32 {
                offset: off,
                src: vm,
            });
        }
        OpKind::Stc => match op.m {
            ctrl_reg::SR => {
                let vsr = regs.read_sr(ir);
                let dst = regs.write_dest(ir, op.n, None);
                ir.push(JitOp::Const32 {
                    dst: T0,
                    value: sr_bit::VALID_MASK,
                });
                ir.push(JitOp::And32 {
                    dst,
                    lhs: vsr,
                    rhs: T0,
                });
            }
            ctrl_reg::GBR => {
                let dst = regs.write_dest(ir, op.n, None);
                ir.push(JitOp::LoadCtx32 {
                    dst,
                    offset: jit_ctx_off::GBR,
                });
            }
            ctrl_reg::VBR => {
                let dst = regs.write_dest(ir, op.n, None);
                ir.push(JitOp::LoadCtx32 {
                    dst,
                    offset: jit_ctx_off::VBR,
                });
            }
            other => unreachable!("unsupported STC reg in SH-2 JIT: {other}"),
        },
        OpKind::Ldc => {
            let off = match op.n {
                ctrl_reg::GBR => jit_ctx_off::GBR,
                ctrl_reg::VBR => jit_ctx_off::VBR,
                other => unreachable!("unsupported LDC reg in SH-2 JIT: {other}"),
            };
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::StoreCtx32 {
                offset: off,
                src: vm,
            });
        }

        other => unreachable!("unsupported non-mem op in SH-2 JIT lowerer: {other:?}"),
    }
}

// ============================================================================
// `Sh2Bus` + `Sh2Cache` -> `JitMemoryBus` Adapter & Guest Context Pack/Unpack
// ============================================================================

/// Static-dispatch adapter bridging [`Sh2Bus`] and [`Sh2Cache`] to [`JitMemoryBus`].
///
/// Preserves 100% bit-exact cache coherence for BOTH `CCR.CE == 0` AND `CCR.CE == 1`
/// (cached `0x0000_0000..=0x1FFF_FFFF` vs cache-through `0x2000_0000..=0x3FFF_FFFF`).
pub(crate) struct Sh2BusAdapter<'a, B: Sh2Bus> {
    pub(crate) cache: &'a mut Sh2Cache,
    pub(crate) bus: &'a mut B,
}

impl<B: Sh2Bus> JitMemoryBus for Sh2BusAdapter<'_, B> {
    #[inline(always)]
    fn read8(&mut self, vaddr: u32) -> u8 {
        if vaddr < 0x2000_0000 && self.cache.enabled() {
            self.cache.read8(vaddr, self.bus)
        } else {
            self.bus.read8(vaddr & 0x1FFF_FFFF)
        }
    }

    #[inline(always)]
    fn read16(&mut self, vaddr: u32) -> u16 {
        if vaddr < 0x2000_0000 && self.cache.enabled() {
            self.cache.read16(vaddr, self.bus)
        } else {
            self.bus.read16(vaddr & 0x1FFF_FFFF)
        }
    }

    #[inline(always)]
    fn read32(&mut self, vaddr: u32) -> u32 {
        if vaddr < 0x2000_0000 && self.cache.enabled() {
            self.cache.read32(vaddr, self.bus)
        } else {
            self.bus.read32(vaddr & 0x1FFF_FFFF)
        }
    }

    #[inline(always)]
    fn write8(&mut self, vaddr: u32, val: u8) {
        if vaddr < 0x2000_0000 && self.cache.enabled() {
            self.cache.write8(vaddr, val, self.bus);
        } else {
            self.bus.write8(vaddr & 0x1FFF_FFFF, val);
        }
    }

    #[inline(always)]
    fn write16(&mut self, vaddr: u32, val: u16) {
        if vaddr < 0x2000_0000 && self.cache.enabled() {
            self.cache.write16(vaddr, val, self.bus);
        } else {
            self.bus.write16(vaddr & 0x1FFF_FFFF, val);
        }
    }

    #[inline(always)]
    fn write32(&mut self, vaddr: u32, val: u32) {
        if vaddr < 0x2000_0000 && self.cache.enabled() {
            self.cache.write32(vaddr, val, self.bus);
        } else {
            self.bus.write32(vaddr & 0x1FFF_FFFF, val);
        }
    }
}

#[inline(always)]
fn read_ctx_u32(ctx: &[u8; jit_ctx_off::SIZE], offset: u32) -> u32 {
    let o = offset as usize;
    u32::from_le_bytes([ctx[o], ctx[o + 1], ctx[o + 2], ctx[o + 3]])
}

#[inline(always)]
fn write_ctx_u32(ctx: &mut [u8; jit_ctx_off::SIZE], offset: u32, val: u32) {
    let o = offset as usize;
    ctx[o..o + 4].copy_from_slice(&val.to_le_bytes());
}

/// Pack `Sh2State` architectural registers into linear JIT `ctx`.
#[inline]
pub(crate) fn pack_state_to_ctx(state: &Sh2State, ctx: &mut [u8; jit_ctx_off::SIZE]) {
    for r in 0..16 {
        write_ctx_u32(ctx, (r as u32) * 4, state.r[r]);
    }
    write_ctx_u32(ctx, jit_ctx_off::GBR, state.gbr);
    write_ctx_u32(ctx, jit_ctx_off::MACH, state.mach);
    write_ctx_u32(ctx, jit_ctx_off::MACL, state.macl);
    write_ctx_u32(ctx, jit_ctx_off::PR, state.pr);
    write_ctx_u32(ctx, jit_ctx_off::SR, state.sr);
    write_ctx_u32(ctx, jit_ctx_off::PC, state.pc);
    write_ctx_u32(ctx, jit_ctx_off::VBR, state.vbr);
}

/// Unpack linear JIT `ctx` back into `Sh2State`.
#[inline]
pub(crate) fn unpack_ctx_to_state(ctx: &[u8; jit_ctx_off::SIZE], state: &mut Sh2State) {
    for r in 0..16 {
        state.r[r] = read_ctx_u32(ctx, (r as u32) * 4);
    }
    state.gbr = read_ctx_u32(ctx, jit_ctx_off::GBR);
    state.mach = read_ctx_u32(ctx, jit_ctx_off::MACH);
    state.macl = read_ctx_u32(ctx, jit_ctx_off::MACL);
    state.pr = read_ctx_u32(ctx, jit_ctx_off::PR);
    state.sr = read_ctx_u32(ctx, jit_ctx_off::SR) & sr_bit::VALID_MASK;
    state.pc = read_ctx_u32(ctx, jit_ctx_off::PC);
    state.vbr = read_ctx_u32(ctx, jit_ctx_off::VBR);
}

/// Invalidate Stage 1 IR cache blocks overlapping physical byte span `[min, max]`.
#[inline]
pub(crate) fn invalidate_ir_range(ir_cache: &mut DecodedBlockCache, min: u32, max: u32) {
    ir_cache.invalidate_range(min, max);
}
