// SPDX-License-Identifier: MIT
//! Stage 2B Native Cranelift JIT [`BlockExecutor`] backend for PSP Allegrex.
//!
//! Lowers hot pre-decoded Allegrex [`DecodedBlock`] integer, ALU, shift/rotate,
//! bit-manipulation, HI/LO multiply/divide, load/store, and branch/delay-slot
//! basic blocks into the shared ISA-agnostic [`wasmulator_runtime_jit::JitIrBlock`]
//! representation and compiles/executes them to native `x86_64` / `aarch64`
//! machine code through [`wasmulator_runtime_native_jit::NativeBlockCodeCache`].
//!
//! All `unsafe` machine-code allocation and C-ABI invocation remain strictly
//! encapsulated inside `crates/runtime-native-jit`; this crate preserves
//! `#![forbid(unsafe_code)]`.
//!
//! Instructions outside the fast integer subset (`SYSCALL`, `BREAK`, `CACHE`,
//! overflow-trapping `ADD`/`ADDI`/`SUB`, CP0, COP1 FPU, COP2 VFPU, unaligned
//! `LWL`/`LWR`/`SWL`/`SWR`, `LL`/`SC`, `BITREV`) fall back transparently to
//! Stage 1 [`DecodedBlockCache`] for 100% bit-exact ISA parity.

#![cfg(feature = "native-jit")]

use core::fmt;

use wasmulator_runtime_jit::{JitContextLayout, JitIrBlock, JitMemoryBus, JitOp, VReg};
use wasmulator_runtime_native_jit::{
    is_native_jit_supported, NativeBlockCodeCache, NativeCacheProbe, NativeJitStats,
    DEFAULT_HOT_THRESHOLD,
};

use crate::cache::{
    decode_block_into, BlockExecutor, DecodedBlock, DecodedBlockCache, PAGE_MASK, PAGE_SHIFT,
};
use crate::ir::{DecodedOp, OpKind};
use crate::{AllegrexState, BusMips};

/// Linear byte offsets within the 156-byte Allegrex native JIT guest context.
pub mod native_ctx_off {
    /// `gpr[0..32]` (`32 × u32` = 128 bytes at offsets `0..128`).
    pub const GPR_BASE: u32 = 0;
    /// Guest `PC` (`u32` at offset `128`).
    pub const PC: u32 = 128;
    /// `HI` multiply/divide register (`u32` at offset `132`).
    pub const HI: u32 = 132;
    /// `LO` multiply/divide register (`u32` at offset `136`).
    pub const LO: u32 = 136;
    /// Store / bailout bitflags (`u32` at offset `140`).
    pub const STORE_FLAG: u32 = 140;
    /// Lowest inclusive guest byte address written (`u32` at offset `144`).
    pub const STORE_MIN: u32 = 144;
    /// Highest inclusive guest byte address written (`u32` at offset `148`).
    pub const STORE_MAX: u32 = 148;
    /// 4 KiB page base (and bailout reason scratch) (`u32` at offset `152`).
    pub const BLOCK_PAGE: u32 = 152;
    /// Total byte size of the guest context buffer (`156` bytes).
    pub const SIZE: usize = 156;
}

/// Shared [`JitContextLayout`] describing [`native_ctx_off`] for `runtime-native-jit`.
pub const ALLEGREX_JIT_LAYOUT: JitContextLayout = JitContextLayout {
    ctx_size: native_ctx_off::SIZE,
    pc_off: native_ctx_off::PC,
    store_flag_off: native_ctx_off::STORE_FLAG,
    store_min_off: native_ctx_off::STORE_MIN,
    store_max_off: native_ctx_off::STORE_MAX,
    block_page_off: native_ctx_off::BLOCK_PAGE,
};

/// Combined runtime telemetry reported by [`AllegrexNativeJitBackend`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AllegrexNativeJitStats {
    /// Total block executions served by Cranelift-compiled native machine code.
    pub jit_hits: u64,
    /// Total block executions served by Stage 1 [`DecodedBlockCache`] fallback.
    pub ir_hits: u64,
    /// Underlying `runtime-native-jit` code cache statistics.
    pub native_cache: NativeJitStats,
}

// ============================================================================
// Allegrex `DecodedBlock` -> Shared `wasmulator_runtime_jit::JitIrBlock` Lowerer
// ============================================================================

/// Scratch virtual registers reserved for instruction lowering (`VReg(0..=3)`).
const T0: VReg = VReg(0);
const T1: VReg = VReg(1);
const T2: VReg = VReg(2);
const T3: VReg = VReg(3);
/// Reserved virtual register holding resolved branch target PC across delay slots.
const V_NEXT_PC: VReg = VReg(4);
/// Block-local MIPS GPR cache starts at `VReg(5)` (10 slots: `VReg(5..=14)`).
const GPR_CACHE_BASE: u8 = 5;
const GPR_CACHE_SLOTS: usize = 10;
/// Permanently zero-initialized virtual register representing MIPS `$zero`.
const V_ZERO: VReg = VReg(15);

#[inline(always)]
const fn gpr_off(reg: u8) -> u32 {
    native_ctx_off::GPR_BASE + (reg as u32) * 4
}

/// Returns `true` if `op` can be lowered directly to `wasmulator_runtime_jit::JitOp`
/// with 100% bit-exact parity against [`crate::execute_op`].
#[inline]
const fn is_native_jit_op_supported(op: DecodedOp) -> bool {
    matches!(
        op.kind,
        OpKind::Nop
            | OpKind::Sync
            | OpKind::Addiu
            | OpKind::Slti
            | OpKind::Sltiu
            | OpKind::Andi
            | OpKind::Ori
            | OpKind::Xori
            | OpKind::Lui
            | OpKind::Addu
            | OpKind::Subu
            | OpKind::And
            | OpKind::Or
            | OpKind::Xor
            | OpKind::Nor
            | OpKind::Slt
            | OpKind::Sltu
            | OpKind::Min
            | OpKind::Max
            | OpKind::Sll
            | OpKind::Srl
            | OpKind::Rotr
            | OpKind::Sra
            | OpKind::Sllv
            | OpKind::Srlv
            | OpKind::Rotrv
            | OpKind::Srav
            | OpKind::Movz
            | OpKind::Movn
            | OpKind::Clz
            | OpKind::Clo
            | OpKind::Seb
            | OpKind::Seh
            | OpKind::Wsbh
            | OpKind::Wsbw
            | OpKind::Ext
            | OpKind::Ins
            | OpKind::Mfhi
            | OpKind::Mthi
            | OpKind::Mflo
            | OpKind::Mtlo
            | OpKind::Mult
            | OpKind::Multu
            | OpKind::Div
            | OpKind::Divu
            | OpKind::Madd
            | OpKind::Maddu
            | OpKind::Msub
            | OpKind::Msubu
            | OpKind::Mul
            | OpKind::J
            | OpKind::Jal
            | OpKind::Jr
            | OpKind::Jalr
            | OpKind::Beq
            | OpKind::Bne
            | OpKind::Blez
            | OpKind::Bgtz
            | OpKind::Bltz
            | OpKind::Bgez
            | OpKind::Bltzal
            | OpKind::Bgezal
            | OpKind::Beql
            | OpKind::Bnel
            | OpKind::Blezl
            | OpKind::Bgtzl
            | OpKind::Bltzl
            | OpKind::Bgezl
            | OpKind::Bltzall
            | OpKind::Bgezall
            | OpKind::Lb
            | OpKind::Lbu
            | OpKind::Lh
            | OpKind::Lhu
            | OpKind::Lw
            | OpKind::Sb
            | OpKind::Sh
            | OpKind::Sw
    )
}

/// Block-local register cache mapping hot MIPS GPRs (`$1..=$31`) into `VReg(5..=14)`
/// so loops execute purely in native CPU registers with minimal context memory traffic.
struct GprCache {
    slots: [Option<u8>; GPR_CACHE_SLOTS],
    dirty: [bool; GPR_CACHE_SLOTS],
    next_evict: usize,
}

impl GprCache {
    const fn new() -> Self {
        Self {
            slots: [None; GPR_CACHE_SLOTS],
            dirty: [false; GPR_CACHE_SLOTS],
            next_evict: 0,
        }
    }

    #[inline]
    fn find(&self, reg: u8) -> Option<usize> {
        let mut i = 0;
        while i < GPR_CACHE_SLOTS {
            if self.slots[i] == Some(reg) {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn alloc_slot(
        &mut self,
        ir: &mut JitIrBlock,
        avoid_a: Option<VReg>,
        avoid_b: Option<VReg>,
    ) -> usize {
        // Prefer an empty slot first.
        for s in 0..GPR_CACHE_SLOTS {
            if self.slots[s].is_none() {
                return s;
            }
        }
        // Round-robin eviction skipping pinned operands of the current instruction.
        loop {
            let s = self.next_evict;
            self.next_evict = (self.next_evict + 1) % GPR_CACHE_SLOTS;
            let vr = VReg(GPR_CACHE_BASE + s as u8);
            if avoid_a == Some(vr) || avoid_b == Some(vr) {
                continue;
            }
            if self.dirty[s] {
                if let Some(old_reg) = self.slots[s] {
                    ir.push(JitOp::StoreCtx32 {
                        offset: gpr_off(old_reg),
                        src: vr,
                    });
                }
                self.dirty[s] = false;
            }
            self.slots[s] = None;
            return s;
        }
    }

    fn read(&mut self, ir: &mut JitIrBlock, reg: u8, avoid: Option<VReg>) -> VReg {
        if reg == 0 {
            return V_ZERO;
        }
        if let Some(s) = self.find(reg) {
            return VReg(GPR_CACHE_BASE + s as u8);
        }
        let s = self.alloc_slot(ir, avoid, None);
        let vr = VReg(GPR_CACHE_BASE + s as u8);
        ir.push(JitOp::LoadCtx32 {
            dst: vr,
            offset: gpr_off(reg),
        });
        self.slots[s] = Some(reg);
        self.dirty[s] = false;
        vr
    }

    fn read_pair(&mut self, ir: &mut JitIrBlock, r1: u8, r2: u8) -> (VReg, VReg) {
        let v1 = self.read(ir, r1, None);
        let v2 = self.read(ir, r2, Some(v1));
        (v1, v2)
    }

    fn write(&mut self, ir: &mut JitIrBlock, reg: u8, src: VReg) {
        if reg == 0 {
            return;
        }
        let s = if let Some(existing) = self.find(reg) {
            existing
        } else {
            let slot = self.alloc_slot(ir, Some(src), None);
            self.slots[slot] = Some(reg);
            slot
        };
        let dst = VReg(GPR_CACHE_BASE + s as u8);
        if dst != src {
            ir.push(JitOp::Mov32 { dst, src });
        }
        self.dirty[s] = true;
    }

    fn write_const(&mut self, ir: &mut JitIrBlock, reg: u8, value: u32) {
        if reg == 0 {
            return;
        }
        let s = if let Some(existing) = self.find(reg) {
            existing
        } else {
            let slot = self.alloc_slot(ir, None, None);
            self.slots[slot] = Some(reg);
            slot
        };
        let dst = VReg(GPR_CACHE_BASE + s as u8);
        ir.push(JitOp::Const32 { dst, value });
        self.dirty[s] = true;
    }

    fn flush_dirty(&mut self, ir: &mut JitIrBlock) {
        for s in 0..GPR_CACHE_SLOTS {
            if self.dirty[s] {
                if let Some(reg) = self.slots[s] {
                    ir.push(JitOp::StoreCtx32 {
                        offset: gpr_off(reg),
                        src: VReg(GPR_CACHE_BASE + s as u8),
                    });
                }
                self.dirty[s] = false;
            }
        }
    }
}

/// Lowers a pre-decoded Allegrex [`DecodedBlock`] into a shared
/// [`wasmulator_runtime_jit::JitIrBlock`].
///
/// Returns `None` if the block is empty, is a pure idle spin loop (handled in
/// O(1) directly by [`AllegrexNativeJitBackend`]), or starts with an operation
/// that must fall back to Stage 1 IR (`SYSCALL`, `CP0`, `FPU`, `VFPU`, etc.).
///
/// ## Invariants Preserved for 100% Bit-Exact Parity
/// - Every lowered block begins and ends with `in_delay_slot == false`.
/// - Any guest memory store (`SB`/`SH`/`SW`) terminates the lowered block
///   immediately afterward so the host checks 4 KiB SMC page invalidation,
///   `bus.should_yield()`, and `bus.irq_pending()` at the exact instruction boundary.
/// - `block.guest_cycles` equals the exact maximum cycle count of the lowered block.
pub fn lower_allegrex_block_to_ir(block: &DecodedBlock) -> Option<JitIrBlock> {
    if block.is_empty() || block.is_idle_loop() {
        return None;
    }

    let ops = block.ops();
    let len = ops.len();
    let straight_end = if block.has_branch_pair() {
        len - 2
    } else {
        len
    };

    let mut ir = JitIrBlock::new(block.start_pc());
    let mut gprs = GprCache::new();
    let mut emitted_insns = 0u32;

    // 1. Lower straight-line prefix instructions.
    for (idx, &insn) in ops.iter().enumerate().take(straight_end) {
        if insn.is_branch() {
            // Unbundled branch at 4 KiB page boundary (`0x...FFC`): stop before it
            // so Stage 1 handles the cross-page delay-slot transition cleanly.
            break;
        }
        if !is_native_jit_op_supported(insn) {
            break;
        }

        lower_straight_op(&mut ir, &mut gprs, insn);
        emitted_insns += 1;

        if insn.is_store() {
            // End block immediately after a store so host runs exact SMC/yield/IRQ checks.
            let next_pc = block.start_pc().wrapping_add((idx as u32 + 1) * 4);
            gprs.flush_dirty(&mut ir);
            ir.push(JitOp::AddCycles(emitted_insns));
            ir.push(JitOp::Exit { next_pc });
            ir.guest_cycles = emitted_insns;
            ir.guest_insns = emitted_insns;
            return Some(ir);
        }
    }

    // If we stopped early in the straight-line prefix (unsupported op or unbundled branch):
    if (emitted_insns as usize) < straight_end {
        if emitted_insns == 0 {
            return None;
        }
        let next_pc = block.start_pc().wrapping_add(emitted_insns * 4);
        gprs.flush_dirty(&mut ir);
        ir.push(JitOp::AddCycles(emitted_insns));
        ir.push(JitOp::Exit { next_pc });
        ir.guest_cycles = emitted_insns;
        ir.guest_insns = emitted_insns;
        return Some(ir);
    }

    // 2. If there is no bundled branch pair, terminate straight block cleanly.
    if !block.has_branch_pair() {
        if emitted_insns == 0 {
            return None;
        }
        let next_pc = block.start_pc().wrapping_add(emitted_insns * 4);
        gprs.flush_dirty(&mut ir);
        ir.push(JitOp::AddCycles(emitted_insns));
        ir.push(JitOp::Exit { next_pc });
        ir.guest_cycles = emitted_insns;
        ir.guest_insns = emitted_insns;
        return Some(ir);
    }

    // 3. Bundled `(branch, delay_slot)` pair.
    let branch_idx = len - 2;
    let branch_op = ops[branch_idx];
    let delay_op = ops[len - 1];

    if !is_native_jit_op_supported(branch_op)
        || !is_native_jit_op_supported(delay_op)
        || delay_op.is_branch()
    {
        if emitted_insns == 0 {
            return None;
        }
        let branch_pc = block.start_pc().wrapping_add((branch_idx as u32) * 4);
        gprs.flush_dirty(&mut ir);
        ir.push(JitOp::AddCycles(emitted_insns));
        ir.push(JitOp::Exit { next_pc: branch_pc });
        ir.guest_cycles = emitted_insns;
        ir.guest_insns = emitted_insns;
        return Some(ir);
    }

    let branch_pc = block.start_pc().wrapping_add((branch_idx as u32) * 4);
    let delay_pc = branch_pc.wrapping_add(4);
    let fallthrough_pc = branch_pc.wrapping_add(8);

    if branch_op.is_branch_likely() {
        // Evaluate condition into T0 (and write `$ra` for Bltzall/Bgezall BEFORE checking taken).
        let target = lower_branch_likely_cond(&mut ir, &mut gprs, branch_op, branch_pc);
        let branch_cycles = emitted_insns + 1;
        gprs.flush_dirty(&mut ir);
        ir.push(JitOp::AddCycles(branch_cycles));
        ir.push(JitOp::ExitIfZero {
            cond: T0,
            next_pc: fallthrough_pc,
        });
        // Taken path: execute delay slot, flush newly dirtied GPRs, add 1 cycle, exit to target.
        lower_straight_op(&mut ir, &mut gprs, delay_op);
        gprs.flush_dirty(&mut ir);
        ir.push(JitOp::AddCycles(1));
        ir.push(JitOp::Exit { next_pc: target });

        let total = branch_cycles + 1;
        ir.guest_cycles = total;
        ir.guest_insns = total;
        return Some(ir);
    }

    // Standard branch or jump (delay slot always executes!).
    let static_target = lower_branch_next_pc(&mut ir, &mut gprs, branch_op, branch_pc, delay_pc);
    lower_straight_op(&mut ir, &mut gprs, delay_op);
    let total = emitted_insns + 2;
    gprs.flush_dirty(&mut ir);
    ir.push(JitOp::AddCycles(total));
    if let Some(next_pc) = static_target {
        ir.push(JitOp::Exit { next_pc });
    } else {
        ir.push(JitOp::ExitIndirect { target: V_NEXT_PC });
    }

    ir.guest_cycles = total;
    ir.guest_insns = total;
    Some(ir)
}

/// Evaluates a branch-likely condition into `T0` (`1` = taken, `0` = not taken),
/// updates `$ra` for `Bltzall`/`Bgezall`, and returns the static taken target PC.
fn lower_branch_likely_cond(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache,
    op: DecodedOp,
    branch_pc: u32,
) -> u32 {
    let delay_pc = branch_pc.wrapping_add(4);
    let link_pc = branch_pc.wrapping_add(8);
    let target = delay_pc.wrapping_add(op.imm);

    match op.kind {
        OpKind::Beql => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::Eq32 {
                dst: T0,
                lhs: va,
                rhs: vb,
            });
        }
        OpKind::Bnel => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::Ne32 {
                dst: T0,
                lhs: va,
                rhs: vb,
            });
        }
        OpKind::Blezl => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LeS32 {
                dst: T0,
                lhs: va,
                rhs: V_ZERO,
            });
        }
        OpKind::Bgtzl => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::GtS32 {
                dst: T0,
                lhs: va,
                rhs: V_ZERO,
            });
        }
        OpKind::Bltzl => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LtS32 {
                dst: T0,
                lhs: va,
                rhs: V_ZERO,
            });
        }
        OpKind::Bgezl => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::GeS32 {
                dst: T0,
                lhs: va,
                rhs: V_ZERO,
            });
        }
        OpKind::Bltzall => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::LtS32 {
                dst: T0,
                lhs: va,
                rhs: V_ZERO,
            });
            gprs.write_const(ir, 31, link_pc);
        }
        OpKind::Bgezall => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::GeS32 {
                dst: T0,
                lhs: va,
                rhs: V_ZERO,
            });
            gprs.write_const(ir, 31, link_pc);
        }
        _ => unreachable!("unexpected branch-likely op {:?}", op.kind),
    }

    target
}

/// Evaluates a standard (non-likely) branch or jump, writing any link register
/// before the delay slot and returning `Some(static_target)` for unconditional
/// `J`/`Jal` or `None` after populating `V_NEXT_PC` for dynamic/conditional branches.
fn lower_branch_next_pc(
    ir: &mut JitIrBlock,
    gprs: &mut GprCache,
    op: DecodedOp,
    branch_pc: u32,
    delay_pc: u32,
) -> Option<u32> {
    let link_pc = branch_pc.wrapping_add(8);

    match op.kind {
        OpKind::J => Some((delay_pc & 0xF000_0000) | op.imm),
        OpKind::Jal => {
            gprs.write_const(ir, 31, link_pc);
            Some((delay_pc & 0xF000_0000) | op.imm)
        }
        OpKind::Jr => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::Mov32 {
                dst: V_NEXT_PC,
                src: va,
            });
            None
        }
        OpKind::Jalr => {
            // Read target BEFORE writing link register (handles `jalr $r, $r`).
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::Mov32 {
                dst: V_NEXT_PC,
                src: va,
            });
            gprs.write_const(ir, op.c, link_pc);
            None
        }
        OpKind::Beq
        | OpKind::Bne
        | OpKind::Blez
        | OpKind::Bgtz
        | OpKind::Bltz
        | OpKind::Bgez
        | OpKind::Bltzal
        | OpKind::Bgezal => {
            let target = delay_pc.wrapping_add(op.imm);
            match op.kind {
                OpKind::Beq => {
                    let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                    ir.push(JitOp::Eq32 {
                        dst: T0,
                        lhs: va,
                        rhs: vb,
                    });
                }
                OpKind::Bne => {
                    let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                    ir.push(JitOp::Ne32 {
                        dst: T0,
                        lhs: va,
                        rhs: vb,
                    });
                }
                OpKind::Blez => {
                    let va = gprs.read(ir, op.a, None);
                    ir.push(JitOp::LeS32 {
                        dst: T0,
                        lhs: va,
                        rhs: V_ZERO,
                    });
                }
                OpKind::Bgtz => {
                    let va = gprs.read(ir, op.a, None);
                    ir.push(JitOp::GtS32 {
                        dst: T0,
                        lhs: va,
                        rhs: V_ZERO,
                    });
                }
                OpKind::Bltz => {
                    let va = gprs.read(ir, op.a, None);
                    ir.push(JitOp::LtS32 {
                        dst: T0,
                        lhs: va,
                        rhs: V_ZERO,
                    });
                }
                OpKind::Bgez => {
                    let va = gprs.read(ir, op.a, None);
                    ir.push(JitOp::GeS32 {
                        dst: T0,
                        lhs: va,
                        rhs: V_ZERO,
                    });
                }
                OpKind::Bltzal => {
                    let va = gprs.read(ir, op.a, None);
                    ir.push(JitOp::LtS32 {
                        dst: T0,
                        lhs: va,
                        rhs: V_ZERO,
                    });
                    gprs.write_const(ir, 31, link_pc);
                }
                OpKind::Bgezal => {
                    let va = gprs.read(ir, op.a, None);
                    ir.push(JitOp::GeS32 {
                        dst: T0,
                        lhs: va,
                        rhs: V_ZERO,
                    });
                    gprs.write_const(ir, 31, link_pc);
                }
                _ => unreachable!(),
            }
            ir.push(JitOp::Const32 {
                dst: T1,
                value: target,
            });
            ir.push(JitOp::Const32 {
                dst: T2,
                value: link_pc,
            });
            ir.push(JitOp::Select32 {
                dst: V_NEXT_PC,
                cond: T0,
                if_true: T1,
                if_false: T2,
            });
            None
        }
        _ => unreachable!("unexpected branch op {:?}", op.kind),
    }
}

/// Lowers one straight-line (non-branch) supported Allegrex [`DecodedOp`] into `ir`.
fn lower_straight_op(ir: &mut JitIrBlock, gprs: &mut GprCache, op: DecodedOp) {
    match op.kind {
        OpKind::Nop | OpKind::Sync => {}

        // ---- ALU Immediates ----
        OpKind::Addiu => {
            if op.b != 0 {
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: op.imm,
                });
                ir.push(JitOp::Add32 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
                gprs.write(ir, op.b, T0);
            }
        }
        OpKind::Slti => {
            if op.b != 0 {
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: op.imm,
                });
                ir.push(JitOp::LtS32 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
                gprs.write(ir, op.b, T0);
            }
        }
        OpKind::Sltiu => {
            if op.b != 0 {
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: op.imm,
                });
                ir.push(JitOp::LtU32 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
                gprs.write(ir, op.b, T0);
            }
        }
        OpKind::Andi => {
            if op.b != 0 {
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: op.imm,
                });
                ir.push(JitOp::And32 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
                gprs.write(ir, op.b, T0);
            }
        }
        OpKind::Ori => {
            if op.b != 0 {
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: op.imm,
                });
                ir.push(JitOp::Or32 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
                gprs.write(ir, op.b, T0);
            }
        }
        OpKind::Xori => {
            if op.b != 0 {
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: op.imm,
                });
                ir.push(JitOp::Xor32 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
                gprs.write(ir, op.b, T0);
            }
        }
        OpKind::Lui => {
            if op.b != 0 {
                gprs.write_const(ir, op.b, op.imm);
            }
        }

        // ---- ALU Register ----
        OpKind::Addu
        | OpKind::Subu
        | OpKind::And
        | OpKind::Or
        | OpKind::Xor
        | OpKind::Slt
        | OpKind::Sltu
        | OpKind::Mul => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                let jop = match op.kind {
                    OpKind::Addu => JitOp::Add32 {
                        dst: T0,
                        lhs: va,
                        rhs: vb,
                    },
                    OpKind::Subu => JitOp::Sub32 {
                        dst: T0,
                        lhs: va,
                        rhs: vb,
                    },
                    OpKind::And => JitOp::And32 {
                        dst: T0,
                        lhs: va,
                        rhs: vb,
                    },
                    OpKind::Or => JitOp::Or32 {
                        dst: T0,
                        lhs: va,
                        rhs: vb,
                    },
                    OpKind::Xor => JitOp::Xor32 {
                        dst: T0,
                        lhs: va,
                        rhs: vb,
                    },
                    OpKind::Slt => JitOp::LtS32 {
                        dst: T0,
                        lhs: va,
                        rhs: vb,
                    },
                    OpKind::Sltu => JitOp::LtU32 {
                        dst: T0,
                        lhs: va,
                        rhs: vb,
                    },
                    OpKind::Mul => JitOp::Mul32 {
                        dst: T0,
                        lhs: va,
                        rhs: vb,
                    },
                    _ => unreachable!(),
                };
                ir.push(jop);
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Nor => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::Or32 {
                    dst: T0,
                    lhs: va,
                    rhs: vb,
                });
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: u32::MAX,
                });
                ir.push(JitOp::Xor32 {
                    dst: T0,
                    lhs: T0,
                    rhs: T1,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Min => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::LtS32 {
                    dst: T1,
                    lhs: va,
                    rhs: vb,
                });
                ir.push(JitOp::Select32 {
                    dst: T0,
                    cond: T1,
                    if_true: va,
                    if_false: vb,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Max => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::GtS32 {
                    dst: T1,
                    lhs: va,
                    rhs: vb,
                });
                ir.push(JitOp::Select32 {
                    dst: T0,
                    cond: T1,
                    if_true: va,
                    if_false: vb,
                });
                gprs.write(ir, op.c, T0);
            }
        }

        // ---- Shifts & Rotates ----
        OpKind::Sll | OpKind::Srl | OpKind::Sra | OpKind::Rotr => {
            if op.c != 0 {
                let vb = gprs.read(ir, op.b, None);
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: u32::from(op.sub),
                });
                let jop = match op.kind {
                    OpKind::Sll => JitOp::Shl32 {
                        dst: T0,
                        lhs: vb,
                        rhs: T1,
                    },
                    OpKind::Srl => JitOp::ShrU32 {
                        dst: T0,
                        lhs: vb,
                        rhs: T1,
                    },
                    OpKind::Sra => JitOp::ShrS32 {
                        dst: T0,
                        lhs: vb,
                        rhs: T1,
                    },
                    OpKind::Rotr => JitOp::Rotr32 {
                        dst: T0,
                        lhs: vb,
                        rhs: T1,
                    },
                    _ => unreachable!(),
                };
                ir.push(jop);
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Sllv | OpKind::Srlv | OpKind::Srav | OpKind::Rotrv => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                let jop = match op.kind {
                    OpKind::Sllv => JitOp::Shl32 {
                        dst: T0,
                        lhs: vb,
                        rhs: va,
                    },
                    OpKind::Srlv => JitOp::ShrU32 {
                        dst: T0,
                        lhs: vb,
                        rhs: va,
                    },
                    OpKind::Srav => JitOp::ShrS32 {
                        dst: T0,
                        lhs: vb,
                        rhs: va,
                    },
                    OpKind::Rotrv => JitOp::Rotr32 {
                        dst: T0,
                        lhs: vb,
                        rhs: va,
                    },
                    _ => unreachable!(),
                };
                ir.push(jop);
                gprs.write(ir, op.c, T0);
            }
        }

        // ---- Conditional Moves & Allegrex Bit Manipulation ----
        OpKind::Movz => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                // Read old rd avoiding va and vb.
                let vc = if op.c == op.a {
                    va
                } else if op.c == op.b {
                    vb
                } else {
                    let s = gprs.find(op.c).unwrap_or_else(|| {
                        let s = gprs.alloc_slot(ir, Some(va), Some(vb));
                        let vr = VReg(GPR_CACHE_BASE + s as u8);
                        ir.push(JitOp::LoadCtx32 {
                            dst: vr,
                            offset: gpr_off(op.c),
                        });
                        gprs.slots[s] = Some(op.c);
                        gprs.dirty[s] = false;
                        s
                    });
                    VReg(GPR_CACHE_BASE + s as u8)
                };
                ir.push(JitOp::Eq32 {
                    dst: T1,
                    lhs: vb,
                    rhs: V_ZERO,
                });
                ir.push(JitOp::Select32 {
                    dst: T0,
                    cond: T1,
                    if_true: va,
                    if_false: vc,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Movn => {
            if op.c != 0 {
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                let vc = if op.c == op.a {
                    va
                } else if op.c == op.b {
                    vb
                } else {
                    let s = gprs.find(op.c).unwrap_or_else(|| {
                        let s = gprs.alloc_slot(ir, Some(va), Some(vb));
                        let vr = VReg(GPR_CACHE_BASE + s as u8);
                        ir.push(JitOp::LoadCtx32 {
                            dst: vr,
                            offset: gpr_off(op.c),
                        });
                        gprs.slots[s] = Some(op.c);
                        gprs.dirty[s] = false;
                        s
                    });
                    VReg(GPR_CACHE_BASE + s as u8)
                };
                ir.push(JitOp::Select32 {
                    dst: T0,
                    cond: vb,
                    if_true: va,
                    if_false: vc,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Clz => {
            if op.c != 0 {
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Clz32 { dst: T0, src: va });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Clo => {
            if op.c != 0 {
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: u32::MAX,
                });
                ir.push(JitOp::Xor32 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
                ir.push(JitOp::Clz32 { dst: T0, src: T0 });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Seb => {
            if op.c != 0 {
                let vb = gprs.read(ir, op.b, None);
                ir.push(JitOp::SignExt8To32 { dst: T0, src: vb });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Seh => {
            if op.c != 0 {
                let vb = gprs.read(ir, op.b, None);
                ir.push(JitOp::SignExt16To32 { dst: T0, src: vb });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Wsbh => {
            if op.c != 0 {
                let vb = gprs.read(ir, op.b, None);
                ir.push(JitOp::Const32 { dst: T3, value: 8 });
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: 0x00FF_00FF,
                });
                ir.push(JitOp::And32 {
                    dst: T0,
                    lhs: vb,
                    rhs: T1,
                });
                ir.push(JitOp::Shl32 {
                    dst: T0,
                    lhs: T0,
                    rhs: T3,
                });
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: 0xFF00_FF00,
                });
                ir.push(JitOp::And32 {
                    dst: T2,
                    lhs: vb,
                    rhs: T1,
                });
                ir.push(JitOp::ShrU32 {
                    dst: T2,
                    lhs: T2,
                    rhs: T3,
                });
                ir.push(JitOp::Or32 {
                    dst: T0,
                    lhs: T0,
                    rhs: T2,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Wsbw => {
            if op.c != 0 {
                let vb = gprs.read(ir, op.b, None);
                // Byte swap 32-bit:
                // ((v << 24) | ((v & 0xFF00) << 8) | ((v >> 8) & 0xFF00) | (v >> 24))
                ir.push(JitOp::Const32 { dst: T3, value: 24 });
                ir.push(JitOp::Shl32 {
                    dst: T0,
                    lhs: vb,
                    rhs: T3,
                });
                ir.push(JitOp::ShrU32 {
                    dst: T1,
                    lhs: vb,
                    rhs: T3,
                });
                ir.push(JitOp::Or32 {
                    dst: T0,
                    lhs: T0,
                    rhs: T1,
                });
                ir.push(JitOp::Const32 {
                    dst: T2,
                    value: 0x0000_FF00,
                });
                ir.push(JitOp::Const32 { dst: T3, value: 8 });
                ir.push(JitOp::And32 {
                    dst: T1,
                    lhs: vb,
                    rhs: T2,
                });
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
                ir.push(JitOp::ShrU32 {
                    dst: T1,
                    lhs: vb,
                    rhs: T3,
                });
                ir.push(JitOp::And32 {
                    dst: T1,
                    lhs: T1,
                    rhs: T2,
                });
                ir.push(JitOp::Or32 {
                    dst: T0,
                    lhs: T0,
                    rhs: T1,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Ext => {
            if op.b != 0 {
                let pos = u32::from(op.c);
                let size = u32::from(op.sub);
                let mask = if size >= 32 {
                    u32::MAX
                } else {
                    (1u32 << size) - 1
                };
                let va = gprs.read(ir, op.a, None);
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: pos,
                });
                ir.push(JitOp::ShrU32 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
                ir.push(JitOp::Const32 {
                    dst: T2,
                    value: mask,
                });
                ir.push(JitOp::And32 {
                    dst: T0,
                    lhs: T0,
                    rhs: T2,
                });
                gprs.write(ir, op.b, T0);
            }
        }
        OpKind::Ins => {
            let pos = u32::from(op.c);
            let msb = u32::from(op.sub);
            if op.b != 0 && msb >= pos {
                let size = msb - pos + 1;
                let mask = if size >= 32 {
                    u32::MAX
                } else {
                    ((1u32 << size) - 1) << pos
                };
                let (va, vb) = gprs.read_pair(ir, op.a, op.b);
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: !mask,
                });
                ir.push(JitOp::And32 {
                    dst: T0,
                    lhs: vb,
                    rhs: T1,
                });
                ir.push(JitOp::Const32 {
                    dst: T2,
                    value: pos,
                });
                ir.push(JitOp::Shl32 {
                    dst: T1,
                    lhs: va,
                    rhs: T2,
                });
                ir.push(JitOp::Const32 {
                    dst: T2,
                    value: mask,
                });
                ir.push(JitOp::And32 {
                    dst: T1,
                    lhs: T1,
                    rhs: T2,
                });
                ir.push(JitOp::Or32 {
                    dst: T0,
                    lhs: T0,
                    rhs: T1,
                });
                gprs.write(ir, op.b, T0);
            }
        }

        // ---- HI / LO Multiply & Divide ----
        OpKind::Mfhi => {
            if op.c != 0 {
                ir.push(JitOp::LoadCtx32 {
                    dst: T0,
                    offset: native_ctx_off::HI,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Mflo => {
            if op.c != 0 {
                ir.push(JitOp::LoadCtx32 {
                    dst: T0,
                    offset: native_ctx_off::LO,
                });
                gprs.write(ir, op.c, T0);
            }
        }
        OpKind::Mthi => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::StoreCtx32 {
                offset: native_ctx_off::HI,
                src: va,
            });
        }
        OpKind::Mtlo => {
            let va = gprs.read(ir, op.a, None);
            ir.push(JitOp::StoreCtx32 {
                offset: native_ctx_off::LO,
                src: va,
            });
        }
        OpKind::Mult | OpKind::Multu => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            if op.kind == OpKind::Mult {
                ir.push(JitOp::ExtendS32To64 { dst: T0, src: va });
                ir.push(JitOp::ExtendS32To64 { dst: T1, src: vb });
            } else {
                ir.push(JitOp::ExtendU32To64 { dst: T0, src: va });
                ir.push(JitOp::ExtendU32To64 { dst: T1, src: vb });
            }
            ir.push(JitOp::Mul64 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            emit_store_hilo_from_t0_i64(ir);
        }
        OpKind::Madd | OpKind::Maddu | OpKind::Msub | OpKind::Msubu => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            // acc = (u64(HI) << 32) | u64(LO)
            ir.push(JitOp::LoadCtx32 {
                dst: T0,
                offset: native_ctx_off::HI,
            });
            ir.push(JitOp::ExtendU32To64 { dst: T0, src: T0 });
            ir.push(JitOp::Const64 { dst: T2, value: 32 });
            ir.push(JitOp::Shl64 {
                dst: T0,
                lhs: T0,
                rhs: T2,
            });
            ir.push(JitOp::LoadCtx32 {
                dst: T1,
                offset: native_ctx_off::LO,
            });
            ir.push(JitOp::ExtendU32To64 { dst: T1, src: T1 });
            ir.push(JitOp::Or64 {
                dst: T0,
                lhs: T0,
                rhs: T1,
            });
            // prod = ext(a) * ext(b)
            let signed = matches!(op.kind, OpKind::Madd | OpKind::Msub);
            if signed {
                ir.push(JitOp::ExtendS32To64 { dst: T1, src: va });
                ir.push(JitOp::ExtendS32To64 { dst: T2, src: vb });
            } else {
                ir.push(JitOp::ExtendU32To64 { dst: T1, src: va });
                ir.push(JitOp::ExtendU32To64 { dst: T2, src: vb });
            }
            ir.push(JitOp::Mul64 {
                dst: T1,
                lhs: T1,
                rhs: T2,
            });
            if matches!(op.kind, OpKind::Madd | OpKind::Maddu) {
                ir.push(JitOp::Add64 {
                    dst: T0,
                    lhs: T0,
                    rhs: T1,
                });
            } else {
                ir.push(JitOp::Sub64 {
                    dst: T0,
                    lhs: T0,
                    rhs: T1,
                });
            }
            emit_store_hilo_from_t0_i64(ir);
        }
        OpKind::Div => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::DivS32 {
                dst: T0,
                lhs: va,
                rhs: vb,
            });
            ir.push(JitOp::RemS32 {
                dst: T1,
                lhs: va,
                rhs: vb,
            });
            // MIPS Allegrex div-by-zero semantics: lo = (num >= 0) ? -1 : 1; hi = num.
            // T2 = (va >=s 0) -> T3 = 2 * T2 -> T2 = 1 - T3 => (va >=s 0) ? u32::MAX : 1.
            ir.push(JitOp::GeS32 {
                dst: T2,
                lhs: va,
                rhs: V_ZERO,
            });
            ir.push(JitOp::Add32 {
                dst: T3,
                lhs: T2,
                rhs: T2,
            });
            ir.push(JitOp::Const32 { dst: T2, value: 1 });
            ir.push(JitOp::Sub32 {
                dst: T2,
                lhs: T2,
                rhs: T3,
            });
            ir.push(JitOp::Eq32 {
                dst: T3,
                lhs: vb,
                rhs: V_ZERO,
            });
            ir.push(JitOp::Select32 {
                dst: T0,
                cond: T3,
                if_true: T2,
                if_false: T0,
            });
            ir.push(JitOp::Select32 {
                dst: T1,
                cond: T3,
                if_true: va,
                if_false: T1,
            });
            ir.push(JitOp::StoreCtx32 {
                offset: native_ctx_off::LO,
                src: T0,
            });
            ir.push(JitOp::StoreCtx32 {
                offset: native_ctx_off::HI,
                src: T1,
            });
        }
        OpKind::Divu => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            ir.push(JitOp::DivU32 {
                dst: T0,
                lhs: va,
                rhs: vb,
            });
            ir.push(JitOp::RemU32 {
                dst: T1,
                lhs: va,
                rhs: vb,
            });
            ir.push(JitOp::Eq32 {
                dst: T2,
                lhs: vb,
                rhs: V_ZERO,
            });
            ir.push(JitOp::Const32 {
                dst: T3,
                value: u32::MAX,
            });
            ir.push(JitOp::Select32 {
                dst: T0,
                cond: T2,
                if_true: T3,
                if_false: T0,
            });
            ir.push(JitOp::Select32 {
                dst: T1,
                cond: T2,
                if_true: va,
                if_false: T1,
            });
            ir.push(JitOp::StoreCtx32 {
                offset: native_ctx_off::LO,
                src: T0,
            });
            ir.push(JitOp::StoreCtx32 {
                offset: native_ctx_off::HI,
                src: T1,
            });
        }

        // ---- Loads ----
        OpKind::Lb | OpKind::Lbu | OpKind::Lh | OpKind::Lhu | OpKind::Lw => {
            let va = gprs.read(ir, op.a, None);
            if op.imm != 0 {
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: op.imm,
                });
                ir.push(JitOp::Add32 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
            } else {
                ir.push(JitOp::Mov32 { dst: T0, src: va });
            }
            match op.kind {
                OpKind::Lb => {
                    ir.push(JitOp::GuestRead8 { dst: T0, addr: T0 });
                    ir.push(JitOp::SignExt8To32 { dst: T0, src: T0 });
                }
                OpKind::Lbu => {
                    ir.push(JitOp::GuestRead8 { dst: T0, addr: T0 });
                }
                OpKind::Lh => {
                    ir.push(JitOp::Const32 {
                        dst: T1,
                        value: !1u32,
                    });
                    ir.push(JitOp::And32 {
                        dst: T0,
                        lhs: T0,
                        rhs: T1,
                    });
                    ir.push(JitOp::GuestRead16 { dst: T0, addr: T0 });
                    ir.push(JitOp::SignExt16To32 { dst: T0, src: T0 });
                }
                OpKind::Lhu => {
                    ir.push(JitOp::Const32 {
                        dst: T1,
                        value: !1u32,
                    });
                    ir.push(JitOp::And32 {
                        dst: T0,
                        lhs: T0,
                        rhs: T1,
                    });
                    ir.push(JitOp::GuestRead16 { dst: T0, addr: T0 });
                }
                OpKind::Lw => {
                    ir.push(JitOp::Const32 {
                        dst: T1,
                        value: !3u32,
                    });
                    ir.push(JitOp::And32 {
                        dst: T0,
                        lhs: T0,
                        rhs: T1,
                    });
                    ir.push(JitOp::GuestRead32 { dst: T0, addr: T0 });
                }
                _ => unreachable!(),
            }
            gprs.write(ir, op.b, T0);
        }

        // ---- Stores ----
        OpKind::Sb | OpKind::Sh | OpKind::Sw => {
            let (va, vb) = gprs.read_pair(ir, op.a, op.b);
            if op.imm != 0 {
                ir.push(JitOp::Const32 {
                    dst: T1,
                    value: op.imm,
                });
                ir.push(JitOp::Add32 {
                    dst: T0,
                    lhs: va,
                    rhs: T1,
                });
            } else {
                ir.push(JitOp::Mov32 { dst: T0, src: va });
            }
            match op.kind {
                OpKind::Sb => {
                    ir.push(JitOp::GuestWrite8 { addr: T0, val: vb });
                }
                OpKind::Sh => {
                    ir.push(JitOp::Const32 {
                        dst: T1,
                        value: !1u32,
                    });
                    ir.push(JitOp::And32 {
                        dst: T0,
                        lhs: T0,
                        rhs: T1,
                    });
                    ir.push(JitOp::GuestWrite16 { addr: T0, val: vb });
                }
                OpKind::Sw => {
                    ir.push(JitOp::Const32 {
                        dst: T1,
                        value: !3u32,
                    });
                    ir.push(JitOp::And32 {
                        dst: T0,
                        lhs: T0,
                        rhs: T1,
                    });
                    ir.push(JitOp::GuestWrite32 { addr: T0, val: vb });
                }
                _ => unreachable!(),
            }
        }

        other => unreachable!("unsupported straight op in native JIT lowerer: {other:?}"),
    }
}

#[inline]
fn emit_store_hilo_from_t0_i64(ir: &mut JitIrBlock) {
    ir.push(JitOp::Wrap64To32 { dst: T1, src: T0 });
    ir.push(JitOp::StoreCtx32 {
        offset: native_ctx_off::LO,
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
        offset: native_ctx_off::HI,
        src: T1,
    });
}

// ============================================================================
// `BusMips` -> `JitMemoryBus` Adapter & Context Pack/Unpack
// ============================================================================

struct AllegrexBusAdapter<'a, B: BusMips> {
    bus: &'a mut B,
}

impl<B: BusMips> JitMemoryBus for AllegrexBusAdapter<'_, B> {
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
fn read_ctx_u32(ctx: &[u8; native_ctx_off::SIZE], offset: u32) -> u32 {
    let o = offset as usize;
    u32::from_le_bytes([ctx[o], ctx[o + 1], ctx[o + 2], ctx[o + 3]])
}

#[inline(always)]
fn write_ctx_u32(ctx: &mut [u8; native_ctx_off::SIZE], offset: u32, val: u32) {
    let o = offset as usize;
    ctx[o..o + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn pack_state_to_ctx(state: &AllegrexState, ctx: &mut [u8; native_ctx_off::SIZE]) {
    write_ctx_u32(ctx, 0, 0);
    for r in 1..32 {
        write_ctx_u32(ctx, (r as u32) * 4, state.gpr[r]);
    }
    write_ctx_u32(ctx, native_ctx_off::PC, state.pc);
    write_ctx_u32(ctx, native_ctx_off::HI, state.hi);
    write_ctx_u32(ctx, native_ctx_off::LO, state.lo);
}

#[inline]
fn unpack_ctx_to_state(ctx: &[u8; native_ctx_off::SIZE], state: &mut AllegrexState) {
    state.gpr[0] = 0;
    for r in 1..32 {
        state.gpr[r] = read_ctx_u32(ctx, (r as u32) * 4);
    }
    state.pc = read_ctx_u32(ctx, native_ctx_off::PC);
    state.hi = read_ctx_u32(ctx, native_ctx_off::HI);
    state.lo = read_ctx_u32(ctx, native_ctx_off::LO);
}

fn invalidate_ir_range(ir_cache: &mut DecodedBlockCache, min: u32, max: u32) {
    if min > max {
        ir_cache.invalidate_all();
        return;
    }
    let p0 = min & PAGE_MASK;
    let p1 = max & PAGE_MASK;
    let span_pages = (p1.wrapping_sub(p0)) >> PAGE_SHIFT;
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

// ============================================================================
// Stage 2B `AllegrexNativeJitBackend` implementing `BlockExecutor`
// ============================================================================

/// Stage 2B Native Cranelift JIT [`BlockExecutor`] for PSP Allegrex.
///
/// Compiles hot integer/ALU/shift/mul/div/load/store/branch Allegrex basic blocks
/// to native `x86_64` / `aarch64` machine code via `wasmulator-runtime-native-jit`,
/// while falling back seamlessly to Stage 1 [`DecodedBlockCache`] for syscalls,
/// CP0, FPU, VFPU, and unsupported edge instructions.
///
/// Cloning creates a fresh empty native code cache with the same hot threshold
/// (compiled native caches are ephemeral and never serialized into SaveStates).
pub struct AllegrexNativeJitBackend {
    native_cache: Option<NativeBlockCodeCache>,
    init_failed: bool,
    ir_fallback: DecodedBlockCache,
    scratch_block: DecodedBlock,
    ctx: [u8; native_ctx_off::SIZE],
    hot_threshold: u32,
    last_icache_epoch: u32,
    jit_hits: u64,
    ir_hits: u64,
}

impl Clone for AllegrexNativeJitBackend {
    fn clone(&self) -> Self {
        Self::with_hot_threshold(self.hot_threshold)
    }
}

impl fmt::Debug for AllegrexNativeJitBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AllegrexNativeJitBackend")
            .field("native_active", &self.native_cache.is_some())
            .field("hot_threshold", &self.hot_threshold)
            .field("jit_hits", &self.jit_hits)
            .field("ir_hits", &self.ir_hits)
            .field("native_stats", &self.native_stats())
            .finish()
    }
}

impl Default for AllegrexNativeJitBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl AllegrexNativeJitBackend {
    /// Constructs a new Stage 2B [`AllegrexNativeJitBackend`] using
    /// [`DEFAULT_HOT_THRESHOLD`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_hot_threshold(DEFAULT_HOT_THRESHOLD)
    }

    /// Constructs a new Stage 2B [`AllegrexNativeJitBackend`] with a custom
    /// hot-block promotion threshold (clamped to at least `1`).
    ///
    /// If the host architecture does not support Cranelift JIT, the backend
    /// degrades gracefully to Stage 1 [`DecodedBlockCache`] execution.
    #[must_use]
    pub fn with_hot_threshold(hot_threshold: u32) -> Self {
        let clamped = hot_threshold.max(1);
        Self {
            native_cache: None,
            init_failed: !is_native_jit_supported(),
            ir_fallback: DecodedBlockCache::new(),
            scratch_block: DecodedBlock::empty(),
            ctx: [0u8; native_ctx_off::SIZE],
            hot_threshold: clamped,
            last_icache_epoch: 0,
            jit_hits: 0,
            ir_hits: 0,
        }
    }

    /// Returns `true` if the native Cranelift JIT engine is supported and active on this host.
    #[inline]
    #[must_use]
    pub const fn is_native_active(&self) -> bool {
        !self.init_failed
    }

    /// Lazily initializes the Cranelift [`NativeBlockCodeCache`] on first execution.
    #[inline]
    fn ensure_native_cache(&mut self) -> Option<&mut NativeBlockCodeCache> {
        if self.init_failed {
            return None;
        }
        if self.native_cache.is_none() {
            match NativeBlockCodeCache::with_hot_threshold(self.hot_threshold) {
                Ok(cache) => self.native_cache = Some(cache),
                Err(_) => {
                    self.init_failed = true;
                    return None;
                }
            }
        }
        self.native_cache.as_mut()
    }

    /// Total block executions served by compiled Cranelift native machine code.
    #[inline]
    #[must_use]
    pub const fn jit_hits(&self) -> u64 {
        self.jit_hits
    }

    /// Total block executions served by Stage 1 [`DecodedBlockCache`] fallback.
    #[inline]
    #[must_use]
    pub const fn ir_hits(&self) -> u64 {
        self.ir_hits
    }

    /// Total native Cranelift blocks compiled so far.
    #[inline]
    #[must_use]
    pub fn compilations(&self) -> u64 {
        self.native_stats().blocks_compiled
    }

    /// Returns the underlying `runtime-native-jit` statistics snapshot.
    #[inline]
    #[must_use]
    pub fn native_stats(&self) -> NativeJitStats {
        self.native_cache
            .as_ref()
            .map_or_else(NativeJitStats::default, NativeBlockCodeCache::stats)
    }

    /// Returns combined Stage 2B telemetry.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> AllegrexNativeJitStats {
        AllegrexNativeJitStats {
            jit_hits: self.jit_hits,
            ir_hits: self.ir_hits,
            native_cache: self.native_stats(),
        }
    }

    #[inline(always)]
    fn sync_icache_epoch(&mut self, state: &AllegrexState) {
        if state.icache_epoch != self.last_icache_epoch {
            self.last_icache_epoch = state.icache_epoch;
            self.invalidate_all();
        }
    }
}

impl BlockExecutor for AllegrexNativeJitBackend {
    fn execute_block<B: BusMips>(
        &mut self,
        state: &mut AllegrexState,
        bus: &mut B,
        max_cycles: u32,
    ) -> u32 {
        if max_cycles == 0 {
            return 0;
        }

        let mut elapsed = 0u32;
        let _ = self.ensure_native_cache();

        while elapsed < max_cycles {
            // 1. O(1) halted / WAIT idle cycle skipping.
            if state.halted {
                if state.cp0.interrupt_pending(bus.irq_pending()) {
                    state.halted = false;
                } else {
                    let rem = max_cycles - elapsed;
                    let skip = match state.cp0.cycles_until_timer_irq() {
                        Some(d) => rem.min(d),
                        None => rem,
                    };
                    bus.idle_cycles(skip);
                    state.advance_cycles(skip);
                    elapsed = elapsed.saturating_add(skip);
                    if bus.should_yield() {
                        break;
                    }
                    continue;
                }
            }

            // 2. Sync any `CACHE` I-cache invalidation triggered since last block.
            self.sync_icache_epoch(state);

            // 3. Complete pending delay slot if previous quantum ended mid-pair.
            if state.in_delay_slot {
                let res = state.step_one(bus);
                elapsed = elapsed.saturating_add(res.cycles);
                if let Some(span) = res.store {
                    let p0 = span.first_addr & PAGE_MASK;
                    let p1 = span.last_addr & PAGE_MASK;
                    self.invalidate_page(p0);
                    if p1 != p0 {
                        self.invalidate_page(p1);
                    }
                }
                self.sync_icache_epoch(state);
                if res.yielded || bus.should_yield() {
                    break;
                }
                continue;
            }

            // 4. Service pending interrupts before entering a new basic block.
            if state.check_pending_interrupt(bus) {
                elapsed = elapsed.saturating_add(1);
                if bus.should_yield() {
                    break;
                }
                continue;
            }

            // 5. Compute cycle budget up to quantum end or next CP0 timer IRQ.
            let rem = max_cycles - elapsed;
            let budget = match state.cp0.cycles_until_timer_irq() {
                Some(d) => rem.min(d),
                None => rem,
            };

            let start_pc = state.pc;

            // 6. Hot native Cranelift execution loop: stay inside `self.ctx` across
            //    consecutive compiled blocks to eliminate redundant pack/unpack traffic!
            if (start_pc & 3) == 0 {
                if let Some(cache) = self.native_cache.as_mut() {
                    if let Some((first_slot, first_cycles, _)) = cache.lookup_slot(start_pc) {
                        if first_cycles <= budget {
                            pack_state_to_ctx(state, &mut self.ctx);
                            let mut jit_elapsed = 0u32;
                            let mut cur_slot = first_slot;
                            let mut yielded = false;

                            loop {
                                let rem_budget = budget - jit_elapsed;
                                let mut bus_adapter = AllegrexBusAdapter { bus };
                                let Ok(outcome) = cache.execute_slot(
                                    cur_slot,
                                    &mut self.ctx,
                                    &ALLEGREX_JIT_LAYOUT,
                                    &mut bus_adapter,
                                    rem_budget,
                                ) else {
                                    break;
                                };

                                jit_elapsed = jit_elapsed.saturating_add(outcome.cycles);
                                self.jit_hits = self.jit_hits.wrapping_add(1);

                                if outcome.wrote_memory {
                                    invalidate_ir_range(
                                        &mut self.ir_fallback,
                                        outcome.write_min,
                                        outcome.write_max,
                                    );
                                    if bus.should_yield() {
                                        yielded = true;
                                        break;
                                    }
                                    if bus.irq_pending() {
                                        break;
                                    }
                                }

                                if jit_elapsed >= budget || (outcome.next_pc & 3) != 0 {
                                    break;
                                }

                                let next_rem = budget - jit_elapsed;
                                match cache.lookup_slot(outcome.next_pc) {
                                    Some((next_slot, next_cycles, _))
                                        if next_cycles <= next_rem =>
                                    {
                                        cur_slot = next_slot;
                                    }
                                    _ => break,
                                }
                            }

                            unpack_ctx_to_state(&self.ctx, state);
                            state.advance_cycles(jit_elapsed);
                            elapsed = elapsed.saturating_add(jit_elapsed);
                            if yielded {
                                break;
                            }
                            continue;
                        }
                    }
                }
            }

            // 7. Lookup/decode in Stage 1 cache and profile/promote hot blocks.
            let aligned_pc = start_pc & !3;
            let ir_idx = self.ir_fallback.lookup_or_decode(bus, aligned_pc);

            // Profile block hotness and compile via Cranelift once threshold is reached.
            if (start_pc & 3) == 0 {
                if let Some(cache) = self.native_cache.as_mut() {
                    if let NativeCacheProbe::PromoteNeeded = cache.probe_and_count(start_pc) {
                        decode_block_into(bus, &mut self.scratch_block, start_pc, 0, 0);
                        match lower_allegrex_block_to_ir(&self.scratch_block) {
                            Some(ir_block) => {
                                let max_block_cycles = ir_block.guest_cycles;
                                if cache
                                    .compile_and_insert(&ir_block, &ALLEGREX_JIT_LAYOUT)
                                    .is_ok()
                                    && max_block_cycles <= budget
                                {
                                    // Immediately execute the freshly compiled block via step 6!
                                    continue;
                                }
                            }
                            None => {
                                cache.mark_rejected(start_pc);
                            }
                        }
                    }
                }
            }

            // 8. Stage 1 IR fallback (cold blocks, partial-budget tails, syscalls, CP0/FPU/VFPU).
            self.ir_hits = self.ir_hits.wrapping_add(1);
            let mut dirty_pages = [0u32; 8];
            let mut dirty_len = 0usize;
            let mut dirty_overflow = false;
            let (added, yielded) =
                self.ir_fallback
                    .run_decoded_slot_with_hook(ir_idx, state, bus, budget, |p| {
                        if dirty_len < dirty_pages.len() {
                            dirty_pages[dirty_len] = p;
                            dirty_len += 1;
                        } else {
                            dirty_overflow = true;
                        }
                    });
            elapsed = elapsed.saturating_add(added);
            if dirty_overflow {
                if let Some(cache) = self.native_cache.as_mut() {
                    cache.invalidate_all();
                }
            } else if let Some(cache) = self.native_cache.as_mut() {
                for &p in dirty_pages.iter().take(dirty_len) {
                    cache.invalidate_page(p);
                }
            }
            self.sync_icache_epoch(state);
            if yielded {
                break;
            }
        }

        elapsed
    }

    #[inline]
    fn invalidate_page(&mut self, page_addr: u32) {
        self.ir_fallback.invalidate_page(page_addr);
        if let Some(cache) = self.native_cache.as_mut() {
            cache.invalidate_page(page_addr);
        }
    }

    #[inline]
    fn invalidate_all(&mut self) {
        self.ir_fallback.invalidate_all();
        if let Some(cache) = self.native_cache.as_mut() {
            cache.invalidate_all();
        }
    }
}
