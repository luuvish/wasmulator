// SPDX-License-Identifier: MIT
//! Shared Hitachi SH-4 `DecodedBlock` -> `wasmulator_jit_wasm::JitIrBlock`
//! lowerer and linear guest-context ABI shared by BOTH Stage 2A
//! ([`crate::wasm_jit::Sh4WasmJitBackend`]) and Stage 2B
//! ([`crate::native_jit::Sh4NativeJitBackend`]).
//!
//! Applies Phase 14 `cpu-mips-vr4300i` JIT throughput lessons from day one:
//! - Block-local 32-bit GPR register cache (`VReg(7..=13)`) + cached `SR` (`VReg(14)`)
//! - Base-register guard coalescing (`<= 4 KiB` window) across aligned loads/stores
//! - Bounded multi-store continuation (`<= 32 KiB` / `<= 9` pages, strictly below
//!   `NativeBlockCodeCache`'s 16-page threshold so `invalidate_range` never triggers
//!   false arena resets), with post-store MMIO and self-page SMC early exits
//! - Tight conditional self-loop unrolling (`4×` for `len <= 8`, `2×` for `9..=16`)
//!   covering both non-delayed (`BT`/`BF`) and delayed (`BT/S`/`BF/S`) SH-4 loops
//! - Guard-before-commit memory ops in branch delay slots (`BRA`/`BSR`/`BT/S`/`BF/S`/
//!   `JMP`/`JSR`/`RTS`/`BRAF`/`BSRF`) guaranteeing 100% bit-exact 4-way parity across
//!   Interpreter, Stage 1 IR, Stage 2A `jit-wasm`, and Stage 2B Cranelift `native-jit`.

#![cfg(feature = "jit-wasm")]

use wasmulator_jit_wasm::{JitContextLayout, JitIrBlock, JitMemoryBus, JitOp, VReg};

use crate::cache::{BlockExecutor, DecodedBlock, DecodedBlockCache, PAGE_MASK, PAGE_SHIFT};
use crate::ir::{ctrl_reg, sys_reg, DecodedOp, OpKind};
use crate::{sr_bit, BusSh4, Sh4State};

/// Linear byte offsets within the 112-byte SH-4 JIT guest context buffer.
pub mod jit_ctx_off {
    /// Active foreground registers `R0..R15` (`16 × u32` = 64 bytes at offsets `0..64`).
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
    /// Lowest inclusive physical guest byte address written (`u32` at offset `92`).
    pub const STORE_MIN: u32 = 92;
    /// Highest inclusive physical guest byte address written (`u32` at offset `96`).
    pub const STORE_MAX: u32 = 96;
    /// Physical 4 KiB page base / bailout reason (`u32` at offset `100`).
    pub const BLOCK_PAGE: u32 = 100;
    /// Total byte size of the guest context buffer (`112` bytes, 8-byte aligned).
    pub const SIZE: usize = 112;
}

/// Shared [`JitContextLayout`] describing [`jit_ctx_off`] for both Stage 2A
/// `wasmulator-jit-wasm` and Stage 2B `wasmulator-jit-native`.
pub const SH4_JIT_LAYOUT: JitContextLayout = JitContextLayout {
    ctx_size: jit_ctx_off::SIZE,
    pc_off: jit_ctx_off::PC,
    store_flag_off: jit_ctx_off::STORE_FLAG,
    store_min_off: jit_ctx_off::STORE_MIN,
    store_max_off: jit_ctx_off::STORE_MAX,
    block_page_off: jit_ctx_off::BLOCK_PAGE,
};

/// Maximum byte span between stores in a single JIT block (`32 KiB`, at most
/// 9 physical 4 KiB pages — strictly below `NativeBlockCodeCache`'s 16-page threshold
/// so `invalidate_range` never escalates to an arena-resetting `invalidate_all`).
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
/// Reserved 32-bit virtual register holding resolved branch target or loop condition across delay slots.
const V_NEXT_PC: VReg = VReg(6);
/// Block-local 32-bit SH-4 GPR cache (`VReg(7..=13)` = 7 slots).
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

/// True if `pc` is a direct-mapped non-P4, non-OC-RAM, 2-byte-aligned address
/// eligible for fast Stage 2A/2B JIT execution when `SR.MD == 1 && MMUCR.AT == 0`.
#[inline(always)]
pub(crate) const fn is_direct_jit_pc(pc: u32) -> bool {
    (pc & 1) == 0
        && (pc & 0xE000_0000) != 0xE000_0000
        && (pc & 0xFC00_0000) != 0x7C00_0000
        && (pc & 0x1FFF_FFFF) < 0x1C00_0000
}

/// True if `state` is in direct-mapped privileged mode with MMU disabled
/// (the standard fast mode for Dreamcast games & homebrew).
#[inline(always)]
pub(crate) const fn is_direct_jit_mode(state: &Sh4State) -> bool {
    state.is_privileged() && !state.mmu.mmu_enabled() && is_direct_jit_pc(state.pc)
}

/// Returns `true` if `op` can be lowered directly to `wasmulator_jit_wasm::JitOp`
/// with 100% bit-exact parity against [`crate::execute_op`].
#[inline]
pub(crate) const fn is_jit_op_supported(op: DecodedOp) -> bool {
    match op.kind {
        OpKind::Nop
        | OpKind::Clrt
        | OpKind::Sett
        | OpKind::Clrs
        | OpKind::Sets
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
        | OpKind::Shad
        | OpKind::Shld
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
        OpKind::Stc => op.m == ctrl_reg::GBR,
        OpKind::Ldc => op.n == ctrl_reg::GBR,
        _ => false,
    }
}

/// Returns up to two GPRs modified by `op` (`Some(r)` in `0..16`).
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
        | OpKind::Shad
        | OpKind::Shld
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

/// For single-base disp/reg-indirect memory ops eligible for coalesced guards or
/// bounded multi-store spans, returns `(base_reg, byte_offset, align_mask, width_bytes)`.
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

/// For any JIT-supported store op, returns `(base_reg_if_simple, byte_offset, pre_dec_step)`.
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

    /// Flush all dirty cached GPRs and `SR` to linear `ctx` without evicting slots
    /// (so subsequent fall-through paths still reuse cached `VReg`s!).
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

/// Coalesced proof that `[base + min_off, base + max_end)` lies inside safe
/// direct-mapped external physical space with required alignment.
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
    /// True if the unrolled self-loop ends with non-delayed `BT`/`BF` instead of `BT/S`/`BF/S`.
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
                    // Indexed (`@(R0, Rn)`) or GBR store: permit only as the first store,
                    // then stop before a second store so `[store_min, store_max]` stays tight.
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

        // Non-delayed `BT`/`BF` ends the straight slice.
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

/// Ensures unrolling a self-loop `factor` times keeps `[store_min, store_max]`
/// within `4 KiB` (at most 2 pages, strictly below the 16-page arena-reset threshold).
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

/// Lowers a pre-decoded direct-mapped SH-4 [`DecodedBlock`] into a shared
/// [`wasmulator_jit_wasm::JitIrBlock`] consumable by BOTH Stage 2A `jit-wasm`
/// and Stage 2B `jit-native` (Cranelift).
pub fn lower_sh4_block_to_ir(block: &DecodedBlock) -> Option<JitIrBlock> {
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
    // Tag with physical 4 KiB page so P0/P1/P2 physical aliases share SMC invalidation.
    ir.block_page = block_phys_page;

    let mut regs = RegCache32::new();
    let mut emitted_insns = 0u32;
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
                    &mut cycles_accounted,
                );
                // Evaluate BT / BF condition into T0 (`1` = take loop back to start_pc).
                emit_t_branch_cond(&mut ir, &mut regs, branch_op.kind, T0);
                emitted_insns += 1;
                if !is_last {
                    // Flush only on exit path — wait: linear IR executes sequentially,
                    // so flush dirty regs before conditional exit!
                    regs.flush_dirty(&mut ir);
                    let delta = emitted_insns - cycles_accounted;
                    if delta > 0 {
                        ir.push(JitOp::AddCycles(delta));
                        cycles_accounted = emitted_insns;
                    }
                    ir.push(JitOp::ExitIfZero {
                        cond: T0,
                        next_pc: fallthrough,
                    });
                } else {
                    regs.flush_dirty(&mut ir);
                    let delta = emitted_insns - cycles_accounted;
                    if delta > 0 {
                        ir.push(JitOp::AddCycles(delta));
                        cycles_accounted = emitted_insns;
                    }
                    ir.push(JitOp::Const32 {
                        dst: T1,
                        value: start_pc,
                    });
                    ir.push(JitOp::Const32 {
                        dst: T2,
                        value: fallthrough,
                    });
                    ir.push(JitOp::Select32 {
                        dst: T1,
                        cond: T0,
                        if_true: T1,
                        if_false: T2,
                    });
                    ir.push(JitOp::ExitIndirect { target: T1 });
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
                    &mut cycles_accounted,
                );
                if !is_last {
                    lower_unrolled_delayed_self_branch(
                        &mut ir,
                        &mut regs,
                        branch_op,
                        delay_op,
                        branch_pc,
                        fallthrough,
                        block_phys_page,
                        &mut emitted_insns,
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
                        &mut cycles_accounted,
                    );
                }
            }
        }

        ir.guest_cycles = emitted_insns;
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
        let rem = emitted_insns - cycles_accounted;
        if rem > 0 {
            ir.push(JitOp::AddCycles(rem));
        }
        ir.push(JitOp::Const32 {
            dst: T1,
            value: target,
        });
        ir.push(JitOp::Const32 {
            dst: T2,
            value: fallthrough,
        });
        ir.push(JitOp::Select32 {
            dst: T1,
            cond: T0,
            if_true: T1,
            if_false: T2,
        });
        ir.push(JitOp::ExitIndirect { target: T1 });
        ir.guest_cycles = emitted_insns;
        ir.guest_insns = emitted_insns;
        return Some(ir);
    }

    if !plan.include_branch {
        let next_pc = start_pc.wrapping_add((plan.straight_count as u32) * 2);
        regs.flush_dirty(&mut ir);
        let rem = emitted_insns - cycles_accounted;
        if rem > 0 {
            ir.push(JitOp::AddCycles(rem));
        }
        ir.push(JitOp::Exit { next_pc });
        ir.guest_cycles = emitted_insns;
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
        &mut cycles_accounted,
    );

    ir.guest_cycles = emitted_insns;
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
    cycles_accounted: &mut u32,
) {
    let slice_len = ops.len();
    for (idx, &insn) in ops.iter().enumerate() {
        let insn_pc = start_pc.wrapping_add((idx as u32) * 2);
        let has_more_after = (idx + 1 < slice_len) || followed_by_branch;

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
                *emitted_insns,
                cycles_accounted,
            );
            *emitted_insns += 1;
        } else {
            lower_non_mem_op(ir, regs, insn, insn_pc);
            *emitted_insns += 1;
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
    emitted_before: u32,
    cycles_accounted: &mut u32,
) {
    let op = ops[idx];

    // Compile-time constant PC-relative loads (`MOV.W/L @(disp, PC), Rn`).
    if matches!(op.kind, OpKind::MovWLoadPc | OpKind::MovLLoadPc) {
        let vaddr = if op.kind == OpKind::MovWLoadPc {
            insn_pc.wrapping_add(4).wrapping_add((op.imm as u16 as u32) << 1)
        } else {
            (insn_pc.wrapping_add(4) & !3).wrapping_add((op.imm as u16 as u32) << 2)
        };
        if is_direct_jit_pc(vaddr) {
            ir.push(JitOp::Const32 {
                dst: T0,
                value: vaddr & 0x1FFF_FFFF,
            });
            emit_mem_access_body(ir, regs, op);
            return;
        }
        // Fallback exit if PC-relative literal pool ever lands outside direct external RAM.
        regs.flush_dirty(ir);
        let delta = emitted_before - *cycles_accounted;
        if delta > 0 {
            ir.push(JitOp::AddCycles(delta));
            *cycles_accounted = emitted_before;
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
            emit_unchecked_paddr32(ir, regs, base, off as i32 as u32);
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
                    emitted_before,
                    cycles_accounted,
                );
                proven[base as usize] = ProvenBase {
                    valid: true,
                    min_off: group.min_off,
                    max_end: group.max_end,
                    align_mask: group.align_mask,
                    ram_non_smc: group.need_ram_non_smc,
                };
                emit_unchecked_paddr32(ir, regs, base, off as i32 as u32);
                emit_mem_access_body(ir, regs, op);
                return;
            }
        }
    }

    // Standard single-op guard -> computes `T0 = paddr32` and `T3 = guard_failed`.
    emit_single_mem_guard(ir, regs, op);
    regs.flush_dirty(ir);
    let delta = emitted_before - *cycles_accounted;
    if delta > 0 {
        ir.push(JitOp::AddCycles(delta));
        *cycles_accounted = emitted_before;
    }
    ir.push(JitOp::ExitIfNonZero {
        cond: T3,
        next_pc: insn_pc,
    });

    emit_mem_access_body(ir, regs, op);

    // For stores followed by more instructions, exit if store touched MMIO or self code page (SMC).
    if op.is_store() && has_more_after {
        emit_post_store_mmio_or_smc_check(ir, block_phys_page);
        regs.flush_dirty(ir);
        let after_insns = emitted_before + 1;
        let delta_after = after_insns - *cycles_accounted;
        if delta_after > 0 {
            ir.push(JitOp::AddCycles(delta_after));
            *cycles_accounted = after_insns;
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
/// inside direct-mapped external physical memory without crossing into P4, OC RAM,
/// on-chip peripherals (`>= 0x1C00_0000`), and (when `need_ram_non_smc`) stays inside
/// safe non-MMIO RAM without touching `block_phys_page`.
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
    emitted_before: u32,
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

    // 2. Check start_vaddr is NOT P4 (`>= 0xE000_0000`) and NOT OC RAM (`0x7C00_0000..=0x7FFF_FFFF`).
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0xE000_0000,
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

    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0xFC00_0000,
    });
    ir.push(JitOp::And32 {
        dst: T1,
        lhs: T0,
        rhs: T1,
    });
    ir.push(JitOp::Const32 {
        dst: T2,
        value: 0x7C00_0000,
    });
    ir.push(JitOp::Eq32 {
        dst: T2,
        lhs: T1,
        rhs: T2,
    });
    ir.push(JitOp::Or32 {
        dst: T3,
        lhs: T3,
        rhs: T2,
    });

    // 3. Extract 29-bit physical start `T0 = start_vaddr & 0x1FFF_FFFF` and check span does
    //    not cross `0x1C00_0000` (on-chip alias) or 512 MiB region boundary.
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x1FFF_FFFF,
    });
    ir.push(JitOp::And32 {
        dst: T0,
        lhs: T0,
        rhs: T1,
    });
    let safe_limit = 0x1C00_0000u32.saturating_sub(span);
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

    // 4. If stores continue past this group, verify `[T0, T0 + span)` stays in pure RAM
    //    (`p < 0x0050_0000` OR `0x0400_0000 <= p < 0x0E00_0000`) AND never overlaps `block_phys_page`.
    if need_ram_non_smc {
        // Compute inclusive last address `T4 = T0 + span - 1`.
        ir.push(JitOp::Const32 {
            dst: T1,
            value: span.saturating_sub(1),
        });
        ir.push(JitOp::Add32 {
            dst: T4,
            lhs: T0,
            rhs: T1,
        });

        // Safe pure-RAM check: `(T4 < 0x0050_0000) || (T0 >= 0x0400_0000 && T4 < 0x0E00_0000)`.
        ir.push(JitOp::Const32 {
            dst: T1,
            value: 0x0050_0000,
        });
        ir.push(JitOp::LtU32 {
            dst: T5,
            lhs: T4,
            rhs: T1,
        });
        ir.push(JitOp::Const32 {
            dst: T1,
            value: 0x0400_0000,
        });
        ir.push(JitOp::GeU32 {
            dst: T2,
            lhs: T0,
            rhs: T1,
        });
        ir.push(JitOp::Const32 {
            dst: T1,
            value: 0x0E00_0000,
        });
        ir.push(JitOp::LtU32 {
            dst: T1,
            lhs: T4,
            rhs: T1,
        });
        ir.push(JitOp::And32 {
            dst: T1,
            lhs: T2,
            rhs: T1,
        });
        ir.push(JitOp::Or32 {
            dst: T5,
            lhs: T5,
            rhs: T1,
        });
        // Fail if `T5 == 0`.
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

        // Self-page SMC check (span <= 4 KiB touches at most 2 pages: `T0 & PAGE_MASK` and `T4 & PAGE_MASK`).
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
    let delta = emitted_before - *cycles_accounted;
    if delta > 0 {
        ir.push(JitOp::AddCycles(delta));
        *cycles_accounted = emitted_before;
    }
    ir.push(JitOp::ExitIfNonZero {
        cond: T3,
        next_pc: insn_pc,
    });
}

#[inline]
fn emit_unchecked_paddr32(ir: &mut JitIrBlock, regs: &mut RegCache32, base: u8, disp: u32) {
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
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x1FFF_FFFF,
    });
    ir.push(JitOp::And32 {
        dst: T0,
        lhs: T0,
        rhs: T1,
    });
}

/// Computes effective virtual address into `T4`, physical address into `T0`, and
/// non-zero failure flag into `T3` if misaligned, in P4 (`>= 0xE000_0000`), in OC RAM
/// (`0x7C00_0000..=0x7FFF_FFFF`), or in physical on-chip alias (`>= 0x1C00_0000`).
fn emit_single_mem_guard(ir: &mut JitIrBlock, regs: &mut RegCache32, op: DecodedOp) {
    // 1. Compute effective 32-bit virtual address into `T4` and determine `align_mask`.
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
        OpKind::MovBLoadDisp | OpKind::MovWLoadDisp | OpKind::MovLLoadDisp => {
            let vm = regs.read(ir, op.m, None);
            let (shift, am) = match op.kind {
                OpKind::MovBLoadDisp => (0u32, 0u32),
                OpKind::MovWLoadDisp => (1, 1),
                _ => (2, 3),
            };
            let disp = (op.imm as u16 as u32) << shift;
            if disp != 0 {
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: disp,
                });
                ir.push(JitOp::Add32 {
                    dst: T4,
                    lhs: vm,
                    rhs: T1,
                });
            } else {
                ir.push(JitOp::Mov32 { dst: T4, src: vm });
            }
            am
        }
        OpKind::MovBStoreDisp | OpKind::MovWStoreDisp | OpKind::MovLStoreDisp => {
            let vn = regs.read(ir, op.n, None);
            let (shift, am) = match op.kind {
                OpKind::MovBStoreDisp => (0u32, 0u32),
                OpKind::MovWStoreDisp => (1, 1),
                _ => (2, 3),
            };
            let disp = (op.imm as u16 as u32) << shift;
            if disp != 0 {
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: disp,
                });
                ir.push(JitOp::Add32 {
                    dst: T4,
                    lhs: vn,
                    rhs: T1,
                });
            } else {
                ir.push(JitOp::Mov32 { dst: T4, src: vn });
            }
            am
        }
        OpKind::MovBLoadGbr
        | OpKind::MovWLoadGbr
        | OpKind::MovLLoadGbr
        | OpKind::MovBStoreGbr
        | OpKind::MovWStoreGbr
        | OpKind::MovLStoreGbr => {
            ir.push(JitOp::LoadCtx32 {
                dst: T4,
                offset: jit_ctx_off::GBR,
            });
            let (shift, am) = match op.kind {
                OpKind::MovBLoadGbr | OpKind::MovBStoreGbr => (0u32, 0u32),
                OpKind::MovWLoadGbr | OpKind::MovWStoreGbr => (1, 1),
                _ => (2, 3),
            };
            let disp = (op.imm as u16 as u32) << shift;
            if disp != 0 {
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: disp,
                });
                ir.push(JitOp::Add32 {
                    dst: T4,
                    lhs: T4,
                    rhs: T1,
                });
            }
            am
        }
        other => unreachable!("unsupported mem op in guard: {other:?}"),
    };

    // 2. Check alignment on `T4`.
    if align_mask != 0 {
        ir.push(JitOp::Const32 {
            dst: T1,
            value: align_mask,
        });
        ir.push(JitOp::And32 {
            dst: T3,
            lhs: T4,
            rhs: T1,
        });
    } else {
        ir.push(JitOp::Const32 { dst: T3, value: 0 });
    }

    // 3. Reject P4 (`T4 >= 0xE000_0000`).
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0xE000_0000,
    });
    ir.push(JitOp::GeU32 {
        dst: T2,
        lhs: T4,
        rhs: T1,
    });
    ir.push(JitOp::Or32 {
        dst: T3,
        lhs: T3,
        rhs: T2,
    });

    // 4. Reject OC RAM (`(T4 & 0xFC00_0000) == 0x7C00_0000`).
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0xFC00_0000,
    });
    ir.push(JitOp::And32 {
        dst: T1,
        lhs: T4,
        rhs: T1,
    });
    ir.push(JitOp::Const32 {
        dst: T2,
        value: 0x7C00_0000,
    });
    ir.push(JitOp::Eq32 {
        dst: T2,
        lhs: T1,
        rhs: T2,
    });
    ir.push(JitOp::Or32 {
        dst: T3,
        lhs: T3,
        rhs: T2,
    });

    // 5. Mask to 29-bit physical address `T0 = T4 & 0x1FFF_FFFF` and reject `>= 0x1C00_0000`.
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x1FFF_FFFF,
    });
    ir.push(JitOp::And32 {
        dst: T0,
        lhs: T4,
        rhs: T1,
    });
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x1C00_0000,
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
}

/// After a store to `T0` (physical address), sets `T3 != 0` if `T0` is outside pure
/// non-MMIO RAM OR resides on `block_phys_page` (SMC).
fn emit_post_store_mmio_or_smc_check(ir: &mut JitIrBlock, block_phys_page: u32) {
    // Pure RAM: `T0 < 0x0050_0000 || (T0 >= 0x0400_0000 && T0 < 0x0E00_0000)`.
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x0050_0000,
    });
    ir.push(JitOp::LtU32 {
        dst: T2,
        lhs: T0,
        rhs: T1,
    });
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x0400_0000,
    });
    ir.push(JitOp::GeU32 {
        dst: T3,
        lhs: T0,
        rhs: T1,
    });
    ir.push(JitOp::Const32 {
        dst: T1,
        value: 0x0E00_0000,
    });
    ir.push(JitOp::LtU32 {
        dst: T1,
        lhs: T0,
        rhs: T1,
    });
    ir.push(JitOp::And32 {
        dst: T1,
        lhs: T3,
        rhs: T1,
    });
    ir.push(JitOp::Or32 {
        dst: T2,
        lhs: T2,
        rhs: T1,
    });
    // `T3 = !pure_ram`
    ir.push(JitOp::Eq32 {
        dst: T3,
        lhs: T2,
        rhs: V_ZERO,
    });

    // OR with `(T0 & PAGE_MASK) == block_phys_page` (self-page SMC).
    ir.push(JitOp::Const32 {
        dst: T1,
        value: PAGE_MASK,
    });
    ir.push(JitOp::And32 {
        dst: T2,
        lhs: T0,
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

/// Executes the memory read/write body assuming `T0` already holds validated 29-bit `paddr`
/// (and `T4` holds the effective virtual address for `@-Rn` pre-decrement stores).
fn emit_mem_access_body(ir: &mut JitIrBlock, regs: &mut RegCache32, op: DecodedOp) {
    match op.kind {
        OpKind::MovBLoad | OpKind::MovBLoadR0 | OpKind::MovBLoadDisp | OpKind::MovBLoadGbr => {
            ir.push(JitOp::GuestRead8 { dst: T1, addr: T0 });
            ir.push(JitOp::SignExt8To32 { dst: T1, src: T1 });
            let dst_reg = match op.kind {
                OpKind::MovBLoadDisp | OpKind::MovBLoadGbr => 0,
                _ => op.n,
            };
            regs.write_val(ir, dst_reg, T1);
        }
        OpKind::MovWLoad
        | OpKind::MovWLoadR0
        | OpKind::MovWLoadDisp
        | OpKind::MovWLoadGbr
        | OpKind::MovWLoadPc => {
            ir.push(JitOp::GuestRead16 { dst: T1, addr: T0 });
            ir.push(JitOp::SignExt16To32 { dst: T1, src: T1 });
            let dst_reg = match op.kind {
                OpKind::MovWLoadDisp | OpKind::MovWLoadGbr => 0,
                _ => op.n,
            };
            regs.write_val(ir, dst_reg, T1);
        }
        OpKind::MovLLoad
        | OpKind::MovLLoadR0
        | OpKind::MovLLoadDisp
        | OpKind::MovLLoadGbr
        | OpKind::MovLLoadPc => {
            ir.push(JitOp::GuestRead32 { dst: T1, addr: T0 });
            let dst_reg = if op.kind == OpKind::MovLLoadGbr {
                0
            } else {
                op.n
            };
            regs.write_val(ir, dst_reg, T1);
        }
        OpKind::MovBLoadPost | OpKind::MovWLoadPost | OpKind::MovLLoadPost => {
            let step = match op.kind {
                OpKind::MovBLoadPost => {
                    ir.push(JitOp::GuestRead8 { dst: T1, addr: T0 });
                    ir.push(JitOp::SignExt8To32 { dst: T1, src: T1 });
                    1u32
                }
                OpKind::MovWLoadPost => {
                    ir.push(JitOp::GuestRead16 { dst: T1, addr: T0 });
                    ir.push(JitOp::SignExt16To32 { dst: T1, src: T1 });
                    2u32
                }
                _ => {
                    ir.push(JitOp::GuestRead32 { dst: T1, addr: T0 });
                    4u32
                }
            };
            if op.n != op.m {
                let vm = regs.read(ir, op.m, None);
                ir.push(JitOp::Const32 {
                    dst: T2,
                    value: step,
                });
                ir.push(JitOp::Add32 {
                    dst: T2,
                    lhs: vm,
                    rhs: T2,
                });
                regs.write_val(ir, op.m, T2);
            }
            regs.write_val(ir, op.n, T1);
        }
        OpKind::MovBStore | OpKind::MovBStoreR0 | OpKind::MovBStoreDisp | OpKind::MovBStoreGbr => {
            let src_reg = match op.kind {
                OpKind::MovBStoreDisp | OpKind::MovBStoreGbr => 0,
                _ => op.m,
            };
            let val = regs.read(ir, src_reg, None);
            ir.push(JitOp::GuestWrite8 { addr: T0, val });
        }
        OpKind::MovWStore | OpKind::MovWStoreR0 | OpKind::MovWStoreDisp | OpKind::MovWStoreGbr => {
            let src_reg = match op.kind {
                OpKind::MovWStoreDisp | OpKind::MovWStoreGbr => 0,
                _ => op.m,
            };
            let val = regs.read(ir, src_reg, None);
            ir.push(JitOp::GuestWrite16 { addr: T0, val });
        }
        OpKind::MovLStore | OpKind::MovLStoreR0 | OpKind::MovLStoreDisp | OpKind::MovLStoreGbr => {
            let src_reg = if op.kind == OpKind::MovLStoreGbr {
                0
            } else {
                op.m
            };
            let val = regs.read(ir, src_reg, None);
            ir.push(JitOp::GuestWrite32 { addr: T0, val });
        }
        OpKind::MovBStorePre | OpKind::MovWStorePre | OpKind::MovLStorePre => {
            // `T4` holds decremented virtual address `R[n] - size`.
            let val = if op.m == op.n {
                T4
            } else {
                regs.read(ir, op.m, None)
            };
            match op.kind {
                OpKind::MovBStorePre => ir.push(JitOp::GuestWrite8 { addr: T0, val }),
                OpKind::MovWStorePre => ir.push(JitOp::GuestWrite16 { addr: T0, val }),
                _ => ir.push(JitOp::GuestWrite32 { addr: T0, val }),
            }
            regs.write_val(ir, op.n, T4);
        }
        other => unreachable!("unsupported mem op body: {other:?}"),
    }
}

// ============================================================================
// Branch & Delay-Slot Lowering
// ============================================================================

/// Writes `1` into `dst` if `BT`/`BT/S`/`BF`/`BF/S` condition is taken, else `0`.
#[inline]
fn emit_t_branch_cond(ir: &mut JitIrBlock, regs: &mut RegCache32, kind: OpKind, dst: VReg) {
    let vsr = regs.read_sr(ir);
    ir.push(JitOp::Const32 {
        dst: T5,
        value: sr_bit::T,
    });
    ir.push(JitOp::And32 {
        dst,
        lhs: vsr,
        rhs: T5,
    });
    if matches!(kind, OpKind::Bf | OpKind::Bfs) {
        ir.push(JitOp::Eq32 {
            dst,
            lhs: dst,
            rhs: V_ZERO,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_unrolled_delayed_self_branch(
    ir: &mut JitIrBlock,
    regs: &mut RegCache32,
    branch_op: DecodedOp,
    delay_op: DecodedOp,
    branch_pc: u32,
    fallthrough: u32,
    block_phys_page: u32,
    emitted_insns: &mut u32,
    cycles_accounted: &mut u32,
) {
    let delay_pc = branch_pc.wrapping_add(2);

    // 1. If delay slot is a memory op, validate its guard BEFORE committing branch!
    if delay_op.is_mem_op() {
        emit_single_mem_guard(ir, regs, delay_op);
        regs.flush_dirty(ir);
        let delta = *emitted_insns - *cycles_accounted;
        if delta > 0 {
            ir.push(JitOp::AddCycles(delta));
            *cycles_accounted = *emitted_insns;
        }
        ir.push(JitOp::ExitIfNonZero {
            cond: T3,
            next_pc: branch_pc,
        });
    }

    // 2. Capture branch condition (`1` = loop back, `0` = fallthrough) into `V_NEXT_PC` BEFORE delay slot!
    emit_t_branch_cond(ir, regs, branch_op.kind, V_NEXT_PC);
    *emitted_insns += 1;

    // 3. Execute delay slot.
    if delay_op.is_mem_op() {
        emit_mem_access_body(ir, regs, delay_op);
        *emitted_insns += 1;
        if delay_op.is_store() {
            emit_post_store_mmio_or_smc_check(ir, block_phys_page);
            regs.flush_dirty(ir);
            let delta = *emitted_insns - *cycles_accounted;
            if delta > 0 {
                ir.push(JitOp::AddCycles(delta));
                *cycles_accounted = *emitted_insns;
            }
            // If post-store MMIO/SMC exit triggers, exit to resolved target (`start_pc` or `fallthrough`).
            let target = branch_pc
                .wrapping_add(4)
                .wrapping_add(((branch_op.imm as i32) << 1) as u32);
            // If `T3 != 0`, branch to fallthrough if `V_NEXT_PC == 0` else `target`:
            // simpler: if `V_NEXT_PC == 0` exit to `fallthrough` first, then if `T3 != 0` exit to `target`!
            ir.push(JitOp::ExitIfZero {
                cond: V_NEXT_PC,
                next_pc: fallthrough,
            });
            ir.push(JitOp::ExitIfNonZero {
                cond: T3,
                next_pc: target,
            });
            return;
        }
    } else {
        lower_non_mem_op(ir, regs, delay_op, delay_pc);
        *emitted_insns += 1;
    }

    // 4. Exit loop if condition was false (`V_NEXT_PC == 0`), else continue to next unrolled iteration!
    regs.flush_dirty(ir);
    let delta = *emitted_insns - *cycles_accounted;
    if delta > 0 {
        ir.push(JitOp::AddCycles(delta));
        *cycles_accounted = *emitted_insns;
    }
    ir.push(JitOp::ExitIfZero {
        cond: V_NEXT_PC,
        next_pc: fallthrough,
    });
}

#[allow(clippy::too_many_arguments)]
fn lower_final_delayed_branch_pair(
    ir: &mut JitIrBlock,
    regs: &mut RegCache32,
    branch_op: DecodedOp,
    delay_op: DecodedOp,
    branch_pc: u32,
    fallthrough: u32,
    emitted_insns: &mut u32,
    cycles_accounted: &mut u32,
) {
    let delay_pc = branch_pc.wrapping_add(2);

    // 1. Guard delay-slot memory op BEFORE committing branch / `PR`!
    if delay_op.is_mem_op() {
        emit_single_mem_guard(ir, regs, delay_op);
        regs.flush_dirty(ir);
        let delta = *emitted_insns - *cycles_accounted;
        if delta > 0 {
            ir.push(JitOp::AddCycles(delta));
            *cycles_accounted = *emitted_insns;
        }
        ir.push(JitOp::ExitIfNonZero {
            cond: T3,
            next_pc: branch_pc,
        });
    }

    // 2. Compute branch target into `V_NEXT_PC` and commit `PR` if link branch.
    //    Preserve `T0` / `T4` if `delay_op.is_mem_op()`!
    match branch_op.kind {
        OpKind::Bra => {
            let target = fallthrough.wrapping_add(((branch_op.imm as i32) << 1) as u32);
            ir.push(JitOp::Const32 {
                dst: V_NEXT_PC,
                value: target,
            });
        }
        OpKind::Bsr => {
            let target = fallthrough.wrapping_add(((branch_op.imm as i32) << 1) as u32);
            ir.push(JitOp::Const32 {
                dst: T1,
                value: fallthrough,
            });
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::PR,
                src: T1,
            });
            ir.push(JitOp::Const32 {
                dst: V_NEXT_PC,
                value: target,
            });
        }
        OpKind::Braf => {
            let vn = regs.read(ir, branch_op.n, None);
            ir.push(JitOp::Const32 {
                dst: T1,
                value: fallthrough,
            });
            ir.push(JitOp::Add32 {
                dst: V_NEXT_PC,
                lhs: T1,
                rhs: vn,
            });
        }
        OpKind::Bsrf => {
            let vn = regs.read(ir, branch_op.n, None);
            ir.push(JitOp::Const32 {
                dst: T1,
                value: fallthrough,
            });
            ir.push(JitOp::Add32 {
                dst: V_NEXT_PC,
                lhs: T1,
                rhs: vn,
            });
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::PR,
                src: T1,
            });
        }
        OpKind::Jmp => {
            let vn = regs.read(ir, branch_op.n, None);
            ir.push(JitOp::Mov32 {
                dst: V_NEXT_PC,
                src: vn,
            });
        }
        OpKind::Jsr => {
            let vn = regs.read(ir, branch_op.n, None);
            ir.push(JitOp::Mov32 {
                dst: V_NEXT_PC,
                src: vn,
            });
            ir.push(JitOp::Const32 {
                dst: T1,
                value: fallthrough,
            });
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::PR,
                src: T1,
            });
        }
        OpKind::Rts => {
            ir.push(JitOp::LoadCtx32 {
                dst: V_NEXT_PC,
                offset: jit_ctx_off::PR,
            });
        }
        OpKind::Bts | OpKind::Bfs => {
            let target = fallthrough.wrapping_add(((branch_op.imm as i32) << 1) as u32);
            emit_t_branch_cond(ir, regs, branch_op.kind, T3);
            ir.push(JitOp::Const32 {
                dst: T1,
                value: target,
            });
            ir.push(JitOp::Const32 {
                dst: T2,
                value: fallthrough,
            });
            ir.push(JitOp::Select32 {
                dst: V_NEXT_PC,
                cond: T3,
                if_true: T1,
                if_false: T2,
            });
        }
        other => unreachable!("unsupported delayed branch in JIT: {other:?}"),
    }
    *emitted_insns += 1;

    // 3. Execute delay slot (notice `T0` and `T4` were strictly untouched by step 2!).
    if delay_op.is_mem_op() {
        emit_mem_access_body(ir, regs, delay_op);
    } else {
        lower_non_mem_op(ir, regs, delay_op, delay_pc);
    }
    *emitted_insns += 1;

    // 4. Flush dirty state, account remaining cycles, and exit to `V_NEXT_PC`.
    regs.flush_dirty(ir);
    let rem = *emitted_insns - *cycles_accounted;
    if rem > 0 {
        ir.push(JitOp::AddCycles(rem));
        *cycles_accounted = *emitted_insns;
    }
    ir.push(JitOp::ExitIndirect { target: V_NEXT_PC });
}

// ============================================================================
// Non-Memory SH-4 Instruction Lowering
// ============================================================================

/// Helper: replace `SR.T` (bit 0) with `cond` (`0` or `1`).
#[inline]
fn emit_set_t_from(ir: &mut JitIrBlock, regs: &mut RegCache32, cond: VReg) {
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
        rhs: cond,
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
        OpKind::Clrs => {
            let vsr = regs.read_sr(ir);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: !sr_bit::S,
            });
            ir.push(JitOp::And32 {
                dst: vsr,
                lhs: vsr,
                rhs: T0,
            });
            regs.mark_sr_dirty();
        }
        OpKind::Sets => {
            let vsr = regs.read_sr(ir);
            ir.push(JitOp::Const32 {
                dst: T0,
                value: sr_bit::S,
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
        OpKind::MovImm => {
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Const32 {
                dst,
                value: (op.imm as i32) as u32,
            });
        }
        OpKind::MovReg => {
            if op.n != op.m {
                let vm = regs.read(ir, op.m, Some(op.n));
                let dst = regs.write_dest(ir, op.n, Some(op.m));
                ir.push(JitOp::Mov32 { dst, src: vm });
            }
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
                dst: T1,
                lhs: vm,
                rhs: T1,
            });
            ir.push(JitOp::Const32 { dst: T2, value: 8 });
            ir.push(JitOp::Shl32 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::ShrU32 {
                dst: T3,
                lhs: vm,
                rhs: T2,
            });
            ir.push(JitOp::Const32 {
                dst: T2,
                value: 0x00FF,
            });
            ir.push(JitOp::And32 {
                dst: T3,
                lhs: T3,
                rhs: T2,
            });
            ir.push(JitOp::Or32 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Or32 {
                dst,
                lhs: T0,
                rhs: T3,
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

        // ---- Arithmetic ----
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
            ir.push(JitOp::Const32 {
                dst: T0,
                value: sr_bit::T,
            });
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
            ir.push(JitOp::Add32 {
                dst: T2,
                lhs: T1,
                rhs: T0,
            });
            ir.push(JitOp::LtU32 {
                dst: T3,
                lhs: T1,
                rhs: vn,
            });
            ir.push(JitOp::LtU32 {
                dst: T4,
                lhs: T2,
                rhs: T1,
            });
            ir.push(JitOp::Or32 {
                dst: T3,
                lhs: T3,
                rhs: T4,
            });
            regs.write_val(ir, op.n, T2);
            emit_set_t_from(ir, regs, T3);
        }
        OpKind::Addv => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::Add32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            // Signed overflow: `((res ^ vn) & (res ^ vm)) >> 31`.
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
            ir.push(JitOp::Const32 {
                dst: T0,
                value: sr_bit::T,
            });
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
            ir.push(JitOp::Sub32 {
                dst: T2,
                lhs: T1,
                rhs: T0,
            });
            ir.push(JitOp::LtU32 {
                dst: T3,
                lhs: vn,
                rhs: T1,
            });
            ir.push(JitOp::LtU32 {
                dst: T4,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::Or32 {
                dst: T3,
                lhs: T3,
                rhs: T4,
            });
            regs.write_val(ir, op.n, T2);
            emit_set_t_from(ir, regs, T3);
        }
        OpKind::Subv => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::Sub32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            // Signed overflow: `((vn ^ vm) & (vn ^ res)) >> 31`.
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
            ir.push(JitOp::Const32 {
                dst: T0,
                value: sr_bit::T,
            });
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
            ir.push(JitOp::Sub32 {
                dst: T2,
                lhs: T1,
                rhs: T0,
            });
            ir.push(JitOp::LtU32 {
                dst: T3,
                lhs: V_ZERO,
                rhs: T1,
            });
            ir.push(JitOp::LtU32 {
                dst: T4,
                lhs: T1,
                rhs: T2,
            });
            ir.push(JitOp::Or32 {
                dst: T3,
                lhs: T3,
                rhs: T4,
            });
            regs.write_val(ir, op.n, T2);
            emit_set_t_from(ir, regs, T3);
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
                dst: T2,
                value: 0xFFFF,
            });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: vn,
                rhs: T2,
            });
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: vm,
                rhs: T2,
            });
            ir.push(JitOp::Mul32 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::MACL,
                src: T0,
            });
        }
        OpKind::MulsW => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            ir.push(JitOp::SignExt16To32 { dst: T0, src: vn });
            ir.push(JitOp::SignExt16To32 { dst: T1, src: vm });
            ir.push(JitOp::Mul32 {
                dst: T0,
                lhs: T0,
                rhs: T1,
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
            ir.push(JitOp::Wrap64To32 { dst: T1, src: T0 });
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::MACL,
                src: T1,
            });
            ir.push(JitOp::Const64 { dst: T2, value: 32 });
            ir.push(JitOp::ShrU64 {
                dst: T0,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::Wrap64To32 { dst: T1, src: T0 });
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::MACH,
                src: T1,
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
            }); // Q = vn[31]
            ir.push(JitOp::ShrU32 {
                dst: T1,
                lhs: vm,
                rhs: T3,
            }); // M = vm[31]
            ir.push(JitOp::Xor32 {
                dst: T2,
                lhs: T0,
                rhs: T1,
            }); // T = Q ^ M
            ir.push(JitOp::Const32 {
                dst: T4,
                value: !(sr_bit::M | sr_bit::Q | sr_bit::T),
            });
            ir.push(JitOp::And32 {
                dst: vsr,
                lhs: vsr,
                rhs: T4,
            });
            ir.push(JitOp::Const32 { dst: T4, value: 8 });
            ir.push(JitOp::Shl32 {
                dst: T0,
                lhs: T0,
                rhs: T4,
            });
            ir.push(JitOp::Const32 { dst: T4, value: 9 });
            ir.push(JitOp::Shl32 {
                dst: T1,
                lhs: T1,
                rhs: T4,
            });
            ir.push(JitOp::Or32 {
                dst: vsr,
                lhs: vsr,
                rhs: T0,
            });
            ir.push(JitOp::Or32 {
                dst: vsr,
                lhs: vsr,
                rhs: T1,
            });
            ir.push(JitOp::Or32 {
                dst: vsr,
                lhs: vsr,
                rhs: T2,
            });
            regs.mark_sr_dirty();
        }
        OpKind::Div1 => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            let vsr = regs.read_sr(ir);
            // T0 = old_t = sr & 1; T1 = shifted = (vn << 1) | old_t; T5 = msb = vn >> 31
            ir.push(JitOp::Const32 { dst: T2, value: 1 });
            ir.push(JitOp::And32 {
                dst: T0,
                lhs: vsr,
                rhs: T2,
            });
            ir.push(JitOp::Shl32 {
                dst: T1,
                lhs: vn,
                rhs: T2,
            });
            ir.push(JitOp::Or32 {
                dst: T1,
                lhs: T1,
                rhs: T0,
            });
            ir.push(JitOp::Const32 { dst: T3, value: 31 });
            ir.push(JitOp::ShrU32 {
                dst: T5,
                lhs: vn,
                rhs: T3,
            });

            // T2 = old_q = (sr >> 8) & 1; T3 = mf = (sr >> 9) & 1; T0 = (old_q == mf)
            ir.push(JitOp::Const32 { dst: T4, value: 8 });
            ir.push(JitOp::ShrU32 {
                dst: T2,
                lhs: vsr,
                rhs: T4,
            });
            ir.push(JitOp::Const32 { dst: T4, value: 1 });
            ir.push(JitOp::And32 {
                dst: T2,
                lhs: T2,
                rhs: T4,
            });
            ir.push(JitOp::Const32 { dst: T4, value: 9 });
            ir.push(JitOp::ShrU32 {
                dst: T3,
                lhs: vsr,
                rhs: T4,
            });
            ir.push(JitOp::Const32 { dst: T4, value: 1 });
            ir.push(JitOp::And32 {
                dst: T3,
                lhs: T3,
                rhs: T4,
            });
            ir.push(JitOp::Eq32 {
                dst: T0,
                lhs: T2,
                rhs: T3,
            });

            // sub_v = T1 - vm -> T2; add_v = T1 + vm -> T4
            ir.push(JitOp::Sub32 {
                dst: T2,
                lhs: T1,
                rhs: vm,
            });
            ir.push(JitOp::Add32 {
                dst: T4,
                lhs: T1,
                rhs: vm,
            });
            // val = same ? sub_v : add_v -> write into R[n] (save in T2? Wait: compute borrow/carry first!)
            // sub_c = (sub_v > T1)
            ir.push(JitOp::GtU32 {
                dst: T5, // wait: T5 has msb! Do NOT clobber T5!
                lhs: T2,
                rhs: T1,
            });
            // Oops: save msb cleanly! Let's re-compute msb AFTER writing `val`, OR use `T2`/`T4` carefully!
            // Actually `T5` is STILL safe if we compute `val` first and keep `msb` in `T5` by NOT writing `T5`!
            // Let's undo that: we didn't emit yet; let's pop that last op and compute `cb` cleanly!
            ir.ops.pop();
            // Compute `val` directly into `R[n]` ONLY AFTER we no longer need `vn`:
            // Notice we need: `sub_c = T2 > T1`, `add_c = T4 < T1`, `cb = Select(T0, sub_c, add_c)`.
            // We have `T0=same, T1=shifted, T2=sub_v, T3=mf, T4=add_v, T5=msb`.
            // Write `val = Select(T0, T2, T4)` directly to `dst = regs.write_dest(op.n)`? Careful if `op.n == op.m`!
            // `vm` is already consumed! So `dst` is safe to write NOW!
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Select32 {
                dst,
                cond: T0,
                if_true: T2,
                if_false: T4,
            });
            // Now `T2` and `T4` can hold `sub_c` and `add_c`!
            ir.push(JitOp::GtU32 {
                dst: T2,
                lhs: T2,
                rhs: T1,
            });
            ir.push(JitOp::LtU32 {
                dst: T4,
                lhs: T4,
                rhs: T1,
            });
            ir.push(JitOp::Select32 {
                dst: T0,
                cond: T0,
                if_true: T2,
                if_false: T4,
            }); // T0 = carry_or_borrow
            // new_q = msb (T5) ^ cb (T0) ^ mf (T3)
            ir.push(JitOp::Xor32 {
                dst: T5,
                lhs: T5,
                rhs: T0,
            });
            ir.push(JitOp::Xor32 {
                dst: T5,
                lhs: T5,
                rhs: T3,
            }); // T5 = new_q
            // new_t = (new_q == mf)
            ir.push(JitOp::Eq32 {
                dst: T0,
                lhs: T5,
                rhs: T3,
            });
            // Update SR: clear Q and T, OR `(new_q << 8) | new_t`.
            ir.push(JitOp::Const32 {
                dst: T1,
                value: !(sr_bit::Q | sr_bit::T),
            });
            ir.push(JitOp::And32 {
                dst: vsr,
                lhs: vsr,
                rhs: T1,
            });
            ir.push(JitOp::Const32 { dst: T1, value: 8 });
            ir.push(JitOp::Shl32 {
                dst: T5,
                lhs: T5,
                rhs: T1,
            });
            ir.push(JitOp::Or32 {
                dst: vsr,
                lhs: vsr,
                rhs: T5,
            });
            ir.push(JitOp::Or32 {
                dst: vsr,
                lhs: vsr,
                rhs: T0,
            });
            regs.mark_sr_dirty();
        }
        OpKind::ExtuB => {
            let vm = regs.read(ir, op.m, Some(op.n));
            ir.push(JitOp::Const32 {
                dst: T0,
                value: 0x00FF,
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
            }); // new_t
            ir.push(JitOp::Const32 { dst: T2, value: 1 });
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: vsr,
                rhs: T2,
            }); // old_t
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
            }); // new_t
            ir.push(JitOp::And32 {
                dst: T1,
                lhs: vsr,
                rhs: T2,
            }); // old_t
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
        OpKind::Shad | OpKind::Shld => {
            let (vn, vm) = regs.read_pair(ir, op.n, op.m);
            // Left shift result: `T0 = vn << (vm & 31)`.
            ir.push(JitOp::Shl32 {
                dst: T0,
                lhs: vn,
                rhs: vm,
            });
            // Right shift amount: `T1 = (0 - vm) & 31` (`32 - (vm & 31)` when `vm & 31 != 0`).
            ir.push(JitOp::Sub32 {
                dst: T1,
                lhs: V_ZERO,
                rhs: vm,
            });
            if op.kind == OpKind::Shad {
                ir.push(JitOp::ShrS32 {
                    dst: T2,
                    lhs: vn,
                    rhs: T1,
                });
                ir.push(JitOp::Const32 { dst: T3, value: 31 });
                ir.push(JitOp::ShrS32 {
                    dst: T3,
                    lhs: vn,
                    rhs: T3,
                }); // sign fill (`0` or `0xFFFF_FFFF`) when `s < 0 && (s & 31) == 0`
            } else {
                ir.push(JitOp::ShrU32 {
                    dst: T2,
                    lhs: vn,
                    rhs: T1,
                });
                ir.push(JitOp::Const32 { dst: T3, value: 0 });
            }
            // Select right-shift result vs `-32` fill based on `(vm & 31) == 0`.
            ir.push(JitOp::Const32 { dst: T4, value: 31 });
            ir.push(JitOp::And32 {
                dst: T4,
                lhs: vm,
                rhs: T4,
            });
            ir.push(JitOp::Select32 {
                dst: T2,
                cond: T4,
                if_true: T2,
                if_false: T3,
            });
            // Select left vs right based on `(vm as i32) >= 0`.
            ir.push(JitOp::GeS32 {
                dst: T4,
                lhs: vm,
                rhs: V_ZERO,
            });
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::Select32 {
                dst,
                cond: T4,
                if_true: T0,
                if_false: T2,
            });
        }

        // ---- Non-Privileged System & Control Regs ----
        OpKind::Sts => {
            let off = match op.m {
                sys_reg::MACH => jit_ctx_off::MACH,
                sys_reg::MACL => jit_ctx_off::MACL,
                sys_reg::PR => jit_ctx_off::PR,
                other => unreachable!("unsupported STS reg in JIT: {other}"),
            };
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::LoadCtx32 { dst, offset: off });
        }
        OpKind::Lds => {
            let off = match op.n {
                sys_reg::MACH => jit_ctx_off::MACH,
                sys_reg::MACL => jit_ctx_off::MACL,
                sys_reg::PR => jit_ctx_off::PR,
                other => unreachable!("unsupported LDS reg in JIT: {other}"),
            };
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::StoreCtx32 {
                offset: off,
                src: vm,
            });
        }
        OpKind::Stc => {
            debug_assert_eq!(op.m, ctrl_reg::GBR);
            let dst = regs.write_dest(ir, op.n, None);
            ir.push(JitOp::LoadCtx32 {
                dst,
                offset: jit_ctx_off::GBR,
            });
        }
        OpKind::Ldc => {
            debug_assert_eq!(op.n, ctrl_reg::GBR);
            let vm = regs.read(ir, op.m, None);
            ir.push(JitOp::StoreCtx32 {
                offset: jit_ctx_off::GBR,
                src: vm,
            });
        }

        other => unreachable!("unsupported non-mem op in SH-4 JIT lowerer: {other:?}"),
    }
}

// ============================================================================
// `BusSh4` -> `JitMemoryBus` Adapter & Guest Context Pack/Unpack
// ============================================================================

/// Static-dispatch adapter bridging [`BusSh4`] (29-bit physical Little-Endian)
/// to [`JitMemoryBus`].
pub(crate) struct Sh4BusAdapter<'a, B: BusSh4> {
    pub(crate) bus: &'a mut B,
}

impl<B: BusSh4> JitMemoryBus for Sh4BusAdapter<'_, B> {
    #[inline(always)]
    fn read8(&mut self, addr: u32) -> u8 {
        self.bus.read8(addr)
    }

    #[inline(always)]
    fn read16(&mut self, addr: u32) -> u16 {
        self.bus.read16(addr)
    }

    #[inline(always)]
    fn read32(&mut self, addr: u32) -> u32 {
        self.bus.read32(addr)
    }

    #[inline(always)]
    fn write8(&mut self, addr: u32, val: u8) {
        self.bus.write8(addr, val);
    }

    #[inline(always)]
    fn write16(&mut self, addr: u32, val: u16) {
        self.bus.write16(addr, val);
    }

    #[inline(always)]
    fn write32(&mut self, addr: u32, val: u32) {
        self.bus.write32(addr, val);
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

/// Pack `Sh4State` foreground GPRs, `GBR`, `MACH`, `MACL`, `PR`, `SR`, and `PC` into `ctx`.
#[inline]
pub(crate) fn pack_state_to_ctx(state: &Sh4State, ctx: &mut [u8; jit_ctx_off::SIZE]) {
    for r in 0..16 {
        write_ctx_u32(ctx, (r as u32) * 4, state.r[r]);
    }
    write_ctx_u32(ctx, jit_ctx_off::GBR, state.gbr);
    write_ctx_u32(ctx, jit_ctx_off::MACH, state.mach);
    write_ctx_u32(ctx, jit_ctx_off::MACL, state.macl);
    write_ctx_u32(ctx, jit_ctx_off::PR, state.pr);
    write_ctx_u32(ctx, jit_ctx_off::SR, state.sr);
    write_ctx_u32(ctx, jit_ctx_off::PC, state.pc);
}

/// Unpack foreground GPRs, `GBR`, `MACH`, `MACL`, `PR`, `SR`, and `PC` from `ctx` back into `Sh4State`.
#[inline]
pub(crate) fn unpack_ctx_to_state(ctx: &[u8; jit_ctx_off::SIZE], state: &mut Sh4State) {
    for r in 0..16 {
        state.r[r] = read_ctx_u32(ctx, (r as u32) * 4);
    }
    state.gbr = read_ctx_u32(ctx, jit_ctx_off::GBR);
    state.mach = read_ctx_u32(ctx, jit_ctx_off::MACH);
    state.macl = read_ctx_u32(ctx, jit_ctx_off::MACL);
    state.pr = read_ctx_u32(ctx, jit_ctx_off::PR);
    // Note: JIT only ever modifies SR.T, SR.S, SR.Q, SR.M (never RB/MD/BL/IMASK/FD).
    state.sr = read_ctx_u32(ctx, jit_ctx_off::SR);
    state.pc = read_ctx_u32(ctx, jit_ctx_off::PC);
}

/// Invalidate Stage 1 IR cache pages covering physical byte span `[min, max]`.
pub(crate) fn invalidate_ir_range(ir_cache: &mut DecodedBlockCache, min: u32, max: u32) {
    if min > max {
        ir_cache.invalidate_all();
        return;
    }
    let p0 = min & PAGE_MASK;
    let p1 = max & PAGE_MASK;
    let span_pages = p1.wrapping_sub(p0) >> PAGE_SHIFT;
    if span_pages <= 16 {
        let mut p = p0;
        loop {
            ir_cache.invalidate_page(p);
            if p == p1 {
                break;
            }
            p = p.wrapping_add(1u32 << PAGE_SHIFT);
        }
    } else {
        ir_cache.invalidate_all();
    }
}
